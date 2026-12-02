"""AI client for Ollama and other LLM providers.

Supports:
- Ollama over HTTP API (works with Docker: http://localhost:11434)
- Ollama local CLI (subprocess `ollama run`)
- OpenAI-compatible APIs

Provider selection is explicit via AI_REVIEW__PROVIDER:
- "ollama" (default) -> HTTP API at base_url or http://localhost:11434
- "ollama-cli" -> local `ollama run` subprocess
- "openai-compatible" -> /chat/completions API
"""
import asyncio
import subprocess
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Optional

import httpx
from pydantic import ValidationError

from src.ai_review.config import AIReviewConfig
from src.ai_review.exceptions import ConfigurationError, ModelError
from src.ai_review.logger import logger
from src.ai_review.provider_schemas import (
    AIMetrics,
    AIResponse,
    OllamaTimings,
    OpenAIResponse,
)


def _build_messages(prompt: str, system: Optional[str]) -> list[dict[str, str]]:
    """Build the chat message list shared by HTTP providers."""
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    return messages


def _normalize_model_name(name: str) -> str:
    """Ollama reports 'model:latest' when the tag is omitted."""
    return name if ":" in name else f"{name}:latest"


@dataclass
class EndpointStatus:
    """Result of probing a single AI endpoint for availability."""

    name: str
    url: str
    provider: str
    ok: bool
    model: Optional[str] = None
    latency_ms: Optional[float] = None
    error: Optional[str] = None


class BaseAIClient:
    """Abstract base class for AI clients."""

    provider_label = "AI"

    def __init__(self, config: AIReviewConfig):
        self.config = config
        self.timeout = config.timeout
        self.health_check_timeout = config.health_check_timeout

    async def generate(self, prompt: str, system: Optional[str] = None) -> AIResponse:
        """Generate a response from the AI model."""
        raise NotImplementedError("Subclasses must implement generate()")

    async def health_check(self) -> bool:
        """Check if the AI model service is available."""
        raise NotImplementedError("Subclasses must implement health_check()")

    async def close(self) -> None:
        """Release resources. HTTP clients override this."""


class BaseHttpClient(BaseAIClient):
    """Shared HTTP transport: client ownership, error mapping, JSON parsing."""

    def __init__(self, config: AIReviewConfig, http_client: Optional[httpx.AsyncClient] = None):
        super().__init__(config)
        self._client = http_client
        self._owns_client = http_client is None

    @property
    def client(self) -> httpx.AsyncClient:
        """Lazily create the HTTP client so non-HTTP clients never allocate one."""
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout)
        return self._client

    async def close(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _request(
        self,
        method: str,
        url: str,
        *,
        json: Any = None,
        headers: Optional[dict[str, str]] = None,
        request_timeout: Optional[float] = None,
    ) -> httpx.Response:
        """Send a request and convert transport/HTTP errors into ModelError."""
        try:
            response = await self.client.request(
                method, url, json=json, headers=headers, timeout=request_timeout,
            )
        except httpx.TimeoutException as e:
            raise ModelError(f"{self.provider_label} timeout after {self.timeout}s: {e}") from e
        except httpx.HTTPError as e:
            raise ModelError(f"{self.provider_label} request failed: {e}") from e

        if response.status_code >= 400:
            error_body = response.text[: self.config.error_body_limit]
            raise ModelError(f"{self.provider_label} HTTP {response.status_code}: {error_body}")
        return response

    async def _post_json(
        self, url: str, payload: dict[str, Any], headers: Optional[dict[str, str]] = None,
    ) -> dict[str, Any]:
        response = await self._request("POST", url, json=payload, headers=headers)
        try:
            data = response.json()
        except ValueError as e:
            error_body = response.text[: self.config.error_body_limit]
            raise ModelError(f"{self.provider_label} returned invalid JSON: {error_body}") from e
        if not isinstance(data, dict):
            raise ModelError(f"{self.provider_label} returned unexpected payload: {data!r}")
        return data


class OllamaHttpClient(BaseHttpClient):
    """Ollama client over HTTP API (works with Docker containers)."""

    provider_label = "Ollama API"

    def __init__(self, config: AIReviewConfig, http_client: Optional[httpx.AsyncClient] = None):
        super().__init__(config, http_client)
        self.base_url = (config.base_url or config.default_ollama_url).rstrip("/")
        self.model = config.model_nda
        self.health_url = config.health_check_url or f"{self.base_url}/api/version"

    def _build_payload(self, prompt: str, system: Optional[str]) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": _build_messages(prompt, system),
            "stream": False,
            "keep_alive": self.config.keep_alive,
        }

    async def generate(self, prompt: str, system: Optional[str] = None) -> AIResponse:
        """Generate a response using the Ollama HTTP API."""
        payload = self._build_payload(prompt, system)
        result = await self._post_json(f"{self.base_url}/api/chat", payload)
        content = result.get("message", {}).get("content")
        if content is None:
            raise ModelError(f"Unexpected Ollama response format: {result}")
        return AIResponse(
            text=content,
            metrics=self._extract_metrics(result),
            truncated=result.get("done_reason") == "length",
        )

    @staticmethod
    def _extract_metrics(payload: dict[str, Any]) -> AIMetrics:
        """Normalize Ollama nanosecond counters into AIMetrics."""
        timings = OllamaTimings.model_validate(payload)

        def to_seconds(value: Optional[int]) -> Optional[float]:
            return value / 1e9 if value is not None else None

        eval_seconds = to_seconds(timings.eval_duration)
        load_seconds = to_seconds(timings.load_duration)
        prompt_eval_seconds = to_seconds(timings.prompt_eval_duration)
        time_to_first_token = None
        if load_seconds is not None or prompt_eval_seconds is not None:
            # Time from request to the first generated token.
            time_to_first_token = (load_seconds or 0.0) + (prompt_eval_seconds or 0.0)
        tokens_per_second = None
        if timings.eval_count and eval_seconds:
            tokens_per_second = timings.eval_count / eval_seconds
        return AIMetrics(
            prompt_tokens=timings.prompt_eval_count,
            completion_tokens=timings.eval_count,
            cached_prompt_tokens=timings.prompt_eval_cached_count,
            tokens_per_second=tokens_per_second,
            model_load_seconds=load_seconds,
            prompt_eval_seconds=prompt_eval_seconds,
            time_to_first_token_seconds=time_to_first_token,
            provider_total_seconds=to_seconds(timings.total_duration),
            done_reason=timings.done_reason,
        )

    async def health_check(self) -> bool:
        """Check that the server responds and the configured model is installed."""
        timeout = self.health_check_timeout
        try:
            version = await self.client.get(self.health_url, timeout=timeout)
            version.raise_for_status()
            tags = await self.client.get(f"{self.base_url}/api/tags", timeout=timeout)
            tags.raise_for_status()
            models_raw = tags.json().get("models") or []
            models = [item.get("name") or item.get("model", "") for item in models_raw]
        except httpx.HTTPError as e:
            logger.warning(f"Ollama health check failed: {e}")
            return False
        except ValueError as e:
            logger.warning(f"Ollama health check returned invalid JSON: {e}")
            return False
        if not models:
            logger.warning("Ollama is running but has no models installed")
            return False
        available = {_normalize_model_name(name) for name in models if name}
        if _normalize_model_name(self.model) not in available:
            logger.warning(
                f"Ollama model '{self.model}' is not installed; "
                f"available: {', '.join(sorted(available))}",
            )
            return False
        return True


class OllamaLocalClient(BaseAIClient):
    """Local Ollama client using subprocess (`ollama run`)."""

    provider_label = "Ollama CLI"

    def __init__(self, config: AIReviewConfig):
        super().__init__(config)
        self.model = config.model_nda

    @staticmethod
    def _build_prompt(prompt: str, system: Optional[str]) -> str:
        parts = []
        if system:
            parts.append(f"System: {system}")
        parts.append(f"User: {prompt}")
        parts.append("Assistant:")
        return "\n".join(parts)

    async def _run(self, full_prompt: str) -> str:
        """Run `ollama run` and return stdout."""
        try:
            process = await asyncio.create_subprocess_exec(
                "ollama",
                "run",
                self.model,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except FileNotFoundError as e:
            raise ModelError(
                "Ollama CLI not found. Install Ollama or set "
                "AI_REVIEW__PROVIDER=ollama with AI_REVIEW__BASE_URL.",
            ) from e

        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(input=full_prompt.encode("utf-8")),
                timeout=self.timeout,
            )
        except asyncio.TimeoutError:
            process.kill()
            await process.wait()
            raise ModelError(f"Ollama CLI timeout after {self.timeout}s")

        if process.returncode != 0:
            error_msg = stderr.decode("utf-8", errors="replace")
            raise ModelError(f"Ollama CLI error: {error_msg}")

        return stdout.decode("utf-8", errors="replace").strip()

    async def generate(self, prompt: str, system: Optional[str] = None) -> AIResponse:
        """Generate a response using the Ollama CLI."""
        output = await self._run(self._build_prompt(prompt, system))
        return AIResponse(text=output)

    async def health_check(self) -> bool:
        """Check that the CLI works and the configured model is installed."""
        try:
            process = await asyncio.create_subprocess_exec(
                "ollama",
                "list",
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except FileNotFoundError:
            return False
        timeout = self.health_check_timeout
        try:
            stdout, _ = await asyncio.wait_for(process.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            process.kill()
            await process.wait()
            return False
        if process.returncode != 0:
            return False
        lines = stdout.decode("utf-8", errors="replace").splitlines()[1:]
        available = set()
        for line in lines:
            parts = line.split()
            if parts:
                available.add(_normalize_model_name(parts[0]))
        if _normalize_model_name(self.model) not in available:
            logger.warning(f"Ollama model '{self.model}' is not installed")
            return False
        return True


class OpenAICompatibleClient(BaseHttpClient):
    """Client for OpenAI-compatible APIs (e.g. OpenAI, vLLM, LM Studio)."""

    provider_label = "API"

    def __init__(self, config: AIReviewConfig, http_client: Optional[httpx.AsyncClient] = None):
        super().__init__(config, http_client)
        self.base_url = (config.base_url or config.default_openai_url).rstrip("/")
        self.api_key = config.api_key
        self.model = config.model_nda

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def _build_payload(self, prompt: str, system: Optional[str]) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": _build_messages(prompt, system),
        }

    @staticmethod
    def _parse_response(result: dict[str, Any]) -> AIResponse:
        try:
            payload = OpenAIResponse.model_validate(result)
        except ValidationError as e:
            raise ModelError(f"Unexpected API response format: {e}") from e
        if not payload.choices:
            raise ModelError(f"Unexpected API response format: {result}")
        choice = payload.choices[0]
        usage = payload.usage
        cached_tokens = None
        if usage is not None and usage.prompt_tokens_details is not None:
            cached_tokens = usage.prompt_tokens_details.cached_tokens
        return AIResponse(
            text=choice.message.content,
            metrics=AIMetrics(
                prompt_tokens=usage.prompt_tokens if usage else None,
                completion_tokens=usage.completion_tokens if usage else None,
                cached_prompt_tokens=cached_tokens,
                done_reason=choice.finish_reason,
            ),
            truncated=choice.finish_reason == "length",
        )

    async def generate(self, prompt: str, system: Optional[str] = None) -> AIResponse:
        """Generate a response using the OpenAI-compatible API."""
        payload = self._build_payload(prompt, system)
        result = await self._post_json(
            f"{self.base_url}/chat/completions", payload, headers=self._headers(),
        )
        return self._parse_response(result)

    async def health_check(self) -> bool:
        """Check that the API answers at all."""
        try:
            response = await self.client.get(
                f"{self.base_url}/models",
                headers=self._headers(),
                timeout=self.health_check_timeout,
            )
        except httpx.HTTPError as e:
            logger.warning(f"{self.provider_label} health check failed: {e}")
            return False
        # Any non-5xx answer means the service is reachable; auth/model errors
        # surface as ModelError on the first generate() call.
        return response.status_code < 500


def create_ai_client(
    config: AIReviewConfig, http_client: Optional[httpx.AsyncClient] = None,
) -> BaseAIClient:
    """Create an AI client for config.provider.

    Args:
        config: AI review configuration
        http_client: Optional pre-configured httpx client (tests, custom transport).
            Only used by HTTP providers; `ollama-cli` ignores it.
    """
    provider = config.provider
    if provider == "ollama":
        return OllamaHttpClient(config, http_client=http_client)
    if provider == "ollama-cli":
        return OllamaLocalClient(config)
    if provider == "openai-compatible":
        return OpenAICompatibleClient(config, http_client=http_client)
    raise ConfigurationError(f"Unknown AI provider: {provider}")


async def check_endpoint(
    url: str,
    provider: str = "ollama",
    model: Optional[str] = None,
    timeout: float = 5.0,
    name: Optional[str] = None,
) -> EndpointStatus:
    """Probe a single AI endpoint and return a detailed availability status.

    Args:
        url: Base URL of the endpoint to probe
        provider: Provider kind (ollama | ollama-cli | openai-compatible)
        model: Expected model name (falls back to config default)
        timeout: Probe timeout in seconds
        name: Human-readable endpoint name

    Returns:
        EndpointStatus with availability, latency and error (if any).
    """
    start = perf_counter()
    status_name = name or url
    resolved_model = model

    try:
        config = AIReviewConfig(
            provider=provider,
            base_url=url,
            health_check_timeout=timeout,
        )
        resolved_model = model or config.model_nda
        client = create_ai_client(config)
    except Exception as e:  # pylint: disable=broad-except
        return EndpointStatus(
            name=status_name,
            url=url,
            provider=provider,
            ok=False,
            model=resolved_model,
            latency_ms=round((perf_counter() - start) * 1000, 1),
            error=str(e),
        )

    ok = False
    error: Optional[str] = None
    try:
        ok = await asyncio.wait_for(client.health_check(), timeout=timeout)
    except Exception as e:  # pylint: disable=broad-except
        error = str(e)
    finally:
        await client.close()

    return EndpointStatus(
        name=status_name,
        url=url,
        provider=provider,
        ok=ok,
        model=resolved_model,
        latency_ms=round((perf_counter() - start) * 1000, 1),
        error=error,
    )
