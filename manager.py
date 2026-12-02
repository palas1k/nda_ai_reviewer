"""Manager module for orchestrating the AI code review pipeline.

This module coordinates the end-to-end AI code review pipeline.
"""
import asyncio
import time
import json
from typing import TYPE_CHECKING, Any, Dict, List, Optional

if TYPE_CHECKING:
    import httpx

from src.ai_review.git_client import get_current_branch, get_diff_files, get_diff_stats
from pydantic import ValidationError

from src.ai_review.diff_processor import DiffSanitizer, NDASensitiveDataDetected, DiffProcessingError
from src.ai_review.ai_client import BaseAIClient, create_ai_client
from src.ai_review.provider_schemas import AIMetrics, AIResponse
from src.ai_review.logger import logger
from src.ai_review.benchmarks import start_benchmark_session, finish_benchmark_session
from src.ai_review.config import AIReviewConfig, ReviewStorageConfig
from src.ai_review.domain_models import NDAStatus, ReviewVerdict


class ReviewManager:
    """Manages the end-to-end AI code review pipeline."""

    def __init__(
        self,
        config: AIReviewConfig,
        storage_enabled: bool = True,
        http_client: Optional["httpx.AsyncClient"] = None,
    ):
        """Initialize the review manager.

        Args:
            config: AIReviewConfig instance
            storage_enabled: Whether to save reviews to MongoDB
            http_client: Optional httpx client passed to the AI client factory
        """
        self.config = config
        self.sanitizer = DiffSanitizer(
            exclude_patterns=self._get_exclude_patterns(),
            max_files=self.config.max_files,
            max_lines=self.config.max_lines,
        )
        self.ai_client: BaseAIClient = create_ai_client(config, http_client=http_client)
        self.storage_enabled = storage_enabled
        self._collection_name = ReviewStorageConfig().collection_name

    def _get_exclude_patterns(self) -> List[str]:
        """Get exclude patterns from config (empty means sanitizer defaults)."""
        return [
            p.strip() for p in self.config.exclude_patterns.split(",") if p.strip()
        ]

    async def close(self) -> None:
        """Release the underlying AI client resources."""
        await self.ai_client.close()

    async def review_diff(
        self,
        diff_text: str,
        file_list: Optional[List[str]] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run a complete AI code review on a git diff.

        Args:
            diff_text: The raw git diff text
            file_list: Optional list of file paths in the diff
            session_id: Optional existing benchmark session ID

        Returns:
            Dict with review results
        """
        start_time = time.time()

        # Step 1: Start benchmark tracking
        stats = get_diff_stats(diff_text)
        model = self.config.model_nda
        owns_benchmark_session = session_id is None
        if owns_benchmark_session:
            session_id = start_benchmark_session(
                model=model,
                files_count=stats["file_count"],
                lines_count=stats["added_lines"] + stats["deleted_lines"],
            )

        branch = await asyncio.to_thread(get_current_branch)
        review_files = file_list or get_diff_files(diff_text)
        files_preview = ", ".join(review_files[:10])
        if len(review_files) > 10:
            files_preview += f", ... (+{len(review_files) - 10})"
        logger.info(
            f"AI review started: session={session_id}, model={model}, "
            f"provider={self.config.provider}, branch={branch}, "
            f"files={len(review_files)} [{files_preview}], "
            f"diff=+{stats['added_lines']}/-{stats['deleted_lines']} lines",
        )

        # Step 2: Sanitize the diff (NDA protection)
        try:
            sanitized_diff = self.sanitizer.sanitize(diff_text, file_list)
        except NDASensitiveDataDetected as e:
            # Fail closed: the original diff must never reach the model.
            logger.warning(f"NDA data detected, review blocked: {e}")
            self._finish_benchmark(
                owns_benchmark_session,
                success=False,
                nda_status="blocked",
                error_message=str(e),
            )
            return {
                "success": False,
                "error": f"NDA-sensitive data detected: {e}",
                "nda_status": "blocked",
                "session_id": session_id,
            }
        except DiffProcessingError as e:
            logger.error(f"Diff processing error: {e}")
            self._finish_benchmark(
                owns_benchmark_session,
                success=False,
                nda_status="unknown",
                error_message=str(e),
            )
            return {
                "success": False,
                "error": str(e),
                "nda_status": "unknown",
                "session_id": session_id,
            }

        # Step 3: Generate AI review
        model_start = time.time()
        try:
            response = await self._generate_review(sanitized_diff)
        except Exception as e:
            logger.error(f"AI generation error: {e}")
            self._finish_benchmark(
                owns_benchmark_session,
                success=False,
                nda_status="unknown",
                error_message=str(e),
            )
            return {
                "success": False,
                "error": f"AI generation failed: {e}",
                "nda_status": "unknown",
                "session_id": session_id,
            }
        model_wall_time = time.time() - model_start

        # Step 4: Parse and format the review result
        result = self._parse_review_result(response.text)
        result["nda_status"] = "suspected" if result.get("nda_detected") else "clear"

        # A non-empty model response means the review itself succeeded,
        # even if the model didn't return strict JSON (then parsing_error=True).
        result["success"] = True
        result["raw_response"] = response.text

        # Step 5: Finish benchmarking
        result["wall_time_seconds"] = model_wall_time
        result["total_seconds"] = time.time() - start_time
        result["session_id"] = session_id
        result["model"] = model
        result["metrics"] = response.metrics.model_dump(exclude_none=True)
        result["truncated"] = response.truncated

        self._finish_benchmark(
            owns_benchmark_session,
            success=result["success"],
            nda_status=result["nda_status"],
            wall_time_seconds=model_wall_time,
            metrics=response.metrics,
            truncated=response.truncated,
        )

        # Step 6: Store result if enabled
        if self.storage_enabled:
            await self._store_result(
                session_id=session_id,
                diff_stats=stats,
                result=result,
                model=model,
            )

        return result

    def _finish_benchmark(
        self,
        owns_session: bool,
        *,
        success: bool,
        nda_status: NDAStatus = "unknown",
        wall_time_seconds: Optional[float] = None,
        metrics: Optional[AIMetrics] = None,
        truncated: bool = False,
        error_message: Optional[str] = None,
    ) -> None:
        """Close the benchmark session only if this manager started it."""
        if not owns_session:
            return
        finish_benchmark_session(
            wall_time_seconds=wall_time_seconds,
            metrics=metrics,
            truncated=truncated,
            success=success,
            error_message=error_message,
            nda_status=nda_status,
        )

    async def _generate_review(self, diff_text: str) -> AIResponse:
        """Generate AI review of the diff.

        Args:
            diff_text: Sanitized diff

        Returns:
            Raw AI response text plus provider-reported metrics
        """
        # Build the system prompt based on config requirements
        system_prompt = self._build_system_prompt()

        # Build user prompt with diff
        user_prompt = self._build_user_prompt(diff_text)

        response = await self.ai_client.generate(
            prompt=user_prompt,
            system=system_prompt,
        )

        return response

    def _build_system_prompt(self) -> str:
        """Build the system prompt for the AI reviewer.

        Returns:
            System prompt string
        """
        # Base requirements
        prompt_parts = [
            "You are an expert code reviewer.",
            "",
            " REQUIREMENTS:",
            "1. KISS - Keep solutions simple, don't over-engineer.",
            "2. Check for proper patterns (Router to Manager to Storage where applicable).",
            "3. NDA - Never output secrets, tokens, passwords, or personal data.",
            "4. Language: Russian (respond in Russian).",
            "5. Format output as JSON with keys: summary, issues, suggestions.",
            "",
            "ISSUES to check:",
            "- Naming conventions (snake_case for functions/variables, PascalCase for classes)",
            "- Type annotations for public functions",
            "- Exception handling",
            "- Documentation only for complex logic",
            "- No magic numbers or strings",
        ]

        # Add NDA warning
        nda_warning = (
            "\n⚠️ IMPORTANT: If you detect any NDA-sensitive data "
            "(passwords, tokens, keys, personal data) in the code, "
            "output 'nda_detected: true' in the JSON and do NOT output "
            "the actual sensitive values."
        )

        return "\n".join(prompt_parts) + nda_warning

    def _build_user_prompt(self, diff_text: str) -> str:
        """Build the user prompt with diff.

        Args:
            diff_text: Sanitized diff

        Returns:
            User prompt string
        """
        parts = [
            "Проведи ревью следующего git diff:",
            "",
            "--- DIFF STARTS ---",
            diff_text,
            "--- DIFF ENDS ---",
            "",
            "Вердикт верните в формате JSON с полями:",
            "{",
            "  \"summary\": \"короткое описание\",",
            "  \"issues\": [\"описание проблем\"] или [],",
            "  \"suggestions\": [\"предложения по улучшению\"] или [],",
            "  \"kiss_compliant\": true/false,",
            "  \"patterns_compliant\": true/false,",
            "  \"nda_detected\": true/false",
            "}",
            "",
            "Если в diff есть чувствительные данные (пароли, токены, ключи), ",
            "установите nda_detected: true и не выводьте сами значения.",
        ]

        return "\n".join(parts)

    def _parse_review_result(self, review_text: str) -> Dict[str, Any]:
        """Parse the AI's JSON response.

        Args:
            review_text: Raw text from AI model

        Returns:
            Parsed review result dict
        """

        try:
            # Try to extract JSON from the response
            # Look for JSON block between { and }
            start = review_text.find("{")
            end = review_text.rfind("}") + 1

            if start >= 0 and end > start:
                parsed = json.loads(review_text[start:end])

                if not isinstance(parsed, dict):
                    logger.warning(
                        "AI review JSON is not an object: %s", type(parsed).__name__,
                    )
                    return self._default_review_result()

                try:
                    return ReviewVerdict.model_validate(parsed).model_dump()
                except ValidationError as e:
                    # Keep the raw payload instead of dropping a useful review.
                    logger.warning(f"AI review JSON does not match ReviewVerdict: {e}")
                    parsed.setdefault("severity", "unknown")
                    parsed.setdefault("nda_detected", False)
                    return parsed

        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse AI review JSON: {e}")

        return self._default_review_result()

    @staticmethod
    def _default_review_result() -> Dict[str, Any]:
        """Fallback review result when the model output cannot be parsed."""
        return {
            "severity": "unknown",
            "summary": "",
            "issues": [],
            "suggestions": [],
            "kiss_compliant": False,
            "patterns_compliant": False,
            "nda_detected": False,
            "parsing_error": True,
        }

    async def _store_result(
        self,
        session_id: str,
        diff_stats: Dict[str, Any],
        result: Dict[str, Any],
        model: str,
    ) -> None:
        """Store the review result in MongoDB.

        Args:
            session_id: Benchmark session ID
            diff_stats: Diff statistics
            result: Review result dict
            model: AI model used
        """
        # TODO: Implement MongoDB storage using project's Mongo client
        # This would use the project's MClient and follow the Router→Manager→Storage pattern
        # For now, just log the intent
        logger.info(
            f"Would store review result in MongoDB collection '{self._collection_name}': "
            f"session={session_id}, model={model}, "
            f"issues={len(result.get('issues', []))}, "
            f"nda_status={result.get('nda_status', 'unknown')}",
        )
