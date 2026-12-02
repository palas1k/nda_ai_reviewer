from typing import Literal, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AIReviewConfig(BaseSettings):
    """Configuration for AI code review module."""

    model_config = SettingsConfigDict(env_prefix="AI_REVIEW__", protected_namespaces=())

    # Provider settings
    provider: Literal["ollama", "ollama-cli", "openai-compatible"] = Field(
        default="ollama",
        description=(
            "LLM provider: ollama (HTTP API), ollama-cli (local subprocess) "
            "or openai-compatible"
        ),
    )
    base_url: Optional[str] = Field(default=None, description="Ollama or OpenAI compatible API base URL")
    api_key: Optional[str] = Field(
        default=None, description="API key for openai-compatible providers",
    )

    # Model settings
    model_nda: str = Field(default="qwen2.5-coder:7b", description="Model for NDA-protected code")
    model_non_nda: Optional[str] = Field(
        default=None, description="Model for non-NDA code (if different from NDA model)",
    )

    # Limits
    max_files: int = Field(default=20, description="Maximum number of files to review per diff")
    max_lines: int = Field(default=500, description="Maximum number of lines of diff to process")

    # Exclusion patterns (comma-separated). Empty means use the sanitizer's
    # built-in defaults (diff_processor.DEFAULT_EXCLUDE_PATTERNS).
    exclude_patterns: str = Field(
        default="",
        description=(
            "Comma-separated list of file patterns to exclude from review; "
            "empty uses built-in defaults"
        ),
    )

    # Timeout for AI model calls (seconds)
    timeout: float = Field(default=300.0, description="Timeout for AI model calls")
    # Default URLs used when base_url is not set
    default_ollama_url: str = Field(
        default="http://localhost:11434",
        description="Default Ollama API URL when base_url is not set",
    )
    default_openai_url: str = Field(
        default="https://api.openai.com/v1",
        description="Default OpenAI-compatible API URL when base_url is not set",
    )
    # Timeout for provider health checks (seconds)
    health_check_timeout: float = Field(
        default=5.0, description="Timeout for AI provider health checks",
    )
    # Max characters of a provider error body kept in exception messages
    error_body_limit: int = Field(
        default=500, description="Max characters of provider error body in messages",
    )
    # How long Ollama keeps the model loaded in memory (e.g. "30m", "1h", "-1" forever)
    keep_alive: str = Field(
        default="30m", description="Ollama keep_alive duration to avoid cold starts",
    )
    # Health check URL for Ollama liveness
    health_check_url: Optional[str] = Field(
        default=None,
        description="Liveness URL for Ollama (defaults to {base_url}/api/version)",
    )
    # Trusted AI endpoints / trust services to probe (comma-separated URLs).
    # Stored as a raw string so any pydantic-settings version can read it from env
    # without JSON decoding; use get_trusted_endpoints() to get the parsed list.
    trusted_endpoints: str = Field(
        default="",
        description="Comma-separated list of trusted AI endpoint URLs to probe",
    )
    # Timeout for probing each AI endpoint (seconds)
    endpoint_check_timeout: float = Field(
        default=5.0, description="Timeout for AI endpoint availability checks",
    )
    # Logging
    log_level: str = Field(default="INFO", description="Logging level")

    def get_trusted_endpoints(self) -> list[str]:
        """Return the comma-separated trusted_endpoints setting as a list."""
        return [item.strip() for item in self.trusted_endpoints.split(",") if item.strip()]

    # Langfuse (optional, self-hosted)
    langfuse_enabled: bool = Field(
        default=False, description="Enable Langfuse tracing (self-hosted only)",
    )
    langfuse_public_key: Optional[str] = Field(
        default=None, description="Langfuse public key",
    )
    langfuse_secret_key: Optional[str] = Field(
        default=None, description="Langfuse secret key",
    )
    langfuse_host: Optional[str] = Field(
        default=None, description="Langfuse host URL (for self-hosted)",
    )

    # Snapshot/backup
    snapshots_path: str = Field(
        default="/ai_review_backups", description="Path for review snapshots (outside git)",
    )


class LinterConfig(BaseSettings):
    """Configuration for linter integration."""

    model_config = SettingsConfigDict(env_prefix="AI_REVIEW_LINT__", protected_namespaces=())

    ruff_enabled: bool = Field(default=True, description="Enable ruff linting")
    mypy_enabled: bool = Field(default=True, description="Enable mypy type checking")
    ruff_args: str = Field(
        default="--select=E,F,W,B,C90", description="Additional ruff arguments",
    )
    mypy_args: str = Field(
        default="--ignore-missing-imports", description="Additional mypy arguments",
    )


class ReviewStorageConfig(BaseSettings):
    """Configuration for review storage in MongoDB."""

    model_config = SettingsConfigDict(env_prefix="AI_REVIEW_STORAGE__", protected_namespaces=())

    enabled: bool = Field(default=True, description="Enable saving reviews to MongoDB")
    collection_name: str = Field(
        default="ai_reviews", description="MongoDB collection name for reviews",
    )
    connection_string: Optional[str] = Field(
        default=None, description="MongoDB connection string (if not using default from project config)",
    )