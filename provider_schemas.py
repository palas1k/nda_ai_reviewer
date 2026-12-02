"""Pydantic schemas for AI client responses and provider payloads."""
from dataclasses import dataclass, field
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class AIMetrics(BaseModel):
    """Normalized usage and latency metrics reported by the provider."""

    model_config = ConfigDict(extra="ignore", protected_namespaces=())

    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    cached_prompt_tokens: Optional[int] = None
    tokens_per_second: Optional[float] = None
    model_load_seconds: Optional[float] = None
    prompt_eval_seconds: Optional[float] = None
    time_to_first_token_seconds: Optional[float] = None
    provider_total_seconds: Optional[float] = None
    done_reason: Optional[str] = None


@dataclass
class AIResponse:
    """Model response text plus provider-reported metrics."""

    text: str
    metrics: AIMetrics = field(default_factory=AIMetrics)
    truncated: bool = False


class OllamaTimings(BaseModel):
    """Timing counters from a non-streaming /api/chat response (nanoseconds)."""

    model_config = ConfigDict(extra="ignore")

    eval_count: Optional[int] = None
    prompt_eval_count: Optional[int] = None
    prompt_eval_cached_count: Optional[int] = None
    eval_duration: Optional[int] = None
    prompt_eval_duration: Optional[int] = None
    load_duration: Optional[int] = None
    total_duration: Optional[int] = None
    done_reason: Optional[str] = None


class OpenAIPromptDetails(BaseModel):
    """Token details reported by OpenAI-compatible providers."""

    model_config = ConfigDict(extra="ignore")

    cached_tokens: Optional[int] = None


class OpenAIUsage(BaseModel):
    """Token usage block of an OpenAI-compatible response."""

    model_config = ConfigDict(extra="ignore")

    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    prompt_tokens_details: Optional[OpenAIPromptDetails] = None


class OpenAIMessage(BaseModel):
    """Assistant message of an OpenAI-compatible response."""

    model_config = ConfigDict(extra="ignore")

    content: str


class OpenAIChoice(BaseModel):
    """Single completion choice of an OpenAI-compatible response."""

    model_config = ConfigDict(extra="ignore")

    message: OpenAIMessage
    finish_reason: Optional[str] = None


class OpenAIResponse(BaseModel):
    """Top-level payload of an OpenAI-compatible chat completion."""

    model_config = ConfigDict(extra="ignore")

    choices: list[OpenAIChoice] = Field(default_factory=list)
    usage: Optional[OpenAIUsage] = None
