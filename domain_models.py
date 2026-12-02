from datetime import datetime
from typing import Literal, Optional
from uuid import uuid4

from pydantic import UUID4, BaseModel, ConfigDict, Field

FileStatus = Literal["A", "M", "D", "R", "C", "T", "U"]
Severity = Literal["low", "medium", "high", "critical", "unknown"]
NDAStatus = Literal["clear", "suspected", "blocked", "unknown"]


class DiffFile(BaseModel):
    """Represents a single file in a git diff."""
    path: str = Field(..., description="File path relative to repository root")
    status: FileStatus = Field(..., description="Git status letter")


class DiffHunk(BaseModel):
    """Represents a code hunk (chunk of changes) from git diff."""
    old_start: int = Field(..., description="Starting line number in old version")
    old_count: int = Field(..., description="Number of lines in old version")
    new_start: int = Field(..., description="Starting line number in new version")
    new_count: int = Field(..., description="Number of lines in new version")
    content: str = Field(..., description="The diff hunk content")


class ReviewResult(BaseModel):
    """Result of AI code review for a single file or hunk."""
    file_path: str = Field(..., description="Path of the reviewed file")
    severity: Severity = Field(
        default="unknown", description="Severity: low, medium, high, critical, unknown"
    )
    summary: str = Field(..., description="Brief summary of the review findings")
    issues: list[str] = Field(
        default_factory=list, description="List of identified issues"
    )
    suggestions: list[str] = Field(
        default_factory=list, description="List of suggestions for improvement"
    )
    kiss_compliant: bool = Field(
        default=True, description="Whether the code follows KISS principle"
    )
    patterns_compliant: bool = Field(
        default=True, description="Whether project patterns are followed"
    )


class ReviewVerdict(BaseModel):
    """JSON verdict returned by the model for the whole diff."""
    model_config = ConfigDict(protected_namespaces=())

    severity: Severity = Field(
        default="unknown", description="Severity: low, medium, high, critical, unknown"
    )
    summary: str = Field(default="", description="Brief summary of the review findings")
    issues: list[str] = Field(
        default_factory=list, description="List of identified issues"
    )
    suggestions: list[str] = Field(
        default_factory=list, description="List of suggestions for improvement"
    )
    kiss_compliant: bool = Field(
        default=True, description="Whether the code follows KISS principle"
    )
    patterns_compliant: bool = Field(
        default=True, description="Whether project patterns are followed"
    )
    nda_detected: bool = Field(
        default=False, description="Whether the model detected NDA-sensitive data"
    )


class ReviewSession(BaseModel):
    """Metadata for a complete review session."""
    model_config = ConfigDict(protected_namespaces=())

    id: UUID4 = Field(default_factory=uuid4, description="Unique session ID")
    commit_hash: str = Field(..., description="Git commit hash being reviewed")
    diff_size_lines: int = Field(..., description="Total number of changed lines")
    diff_size_files: int = Field(..., description="Total number of changed files")
    model_used: str = Field(..., description="AI model used for review")
    processing_time_seconds: float = Field(
        default=0.0, description="Total processing time"
    )
    timestamp: datetime = Field(
        default_factory=datetime.now, description="Review session timestamp"
    )
    result: Optional[ReviewResult] = Field(
        default=None, description="Overall review result"
    )
    nda_status: NDAStatus = Field(
        default="unknown", description="NDA status of the reviewed diff"
    )


class BenchmarkRecord(BaseModel):
    """Record for benchmarking AI review performance."""
    model_config = ConfigDict(protected_namespaces=())

    timestamp: datetime = Field(
        default_factory=datetime.now, description="Benchmark timestamp"
    )
    session_id: str = Field(..., description="Benchmark session ID")
    model: str = Field(..., description="Model used")
    files_count: int = Field(..., description="Number of files processed")
    lines_count: int = Field(..., description="Number of diff lines processed")
    wall_time_seconds: Optional[float] = Field(
        default=None, description="Wall-clock time of the model call"
    )
    tokens_per_second: Optional[float] = Field(
        default=None, description="Generated tokens per second"
    )
    prompt_tokens: Optional[int] = Field(
        default=None, description="Tokens in the prompt (if the provider reports them)"
    )
    completion_tokens: Optional[int] = Field(
        default=None, description="Tokens generated (if the provider reports them)"
    )
    model_load_seconds: Optional[float] = Field(
        default=None, description="Model load time (Ollama only)"
    )
    prompt_eval_seconds: Optional[float] = Field(
        default=None, description="Prompt evaluation time (Ollama only)"
    )
    time_to_first_token_seconds: Optional[float] = Field(
        default=None,
        description="Time to the first generated token (model load + prompt eval)",
    )
    provider_total_seconds: Optional[float] = Field(
        default=None, description="Total generation time reported by the provider"
    )
    truncated: bool = Field(
        default=False, description="Whether the model stopped because of a length limit"
    )
    success: bool = Field(default=False, description="Whether the review succeeded")
    error_message: Optional[str] = Field(
        default=None, description="Error message if failed"
    )
    nda_status: NDAStatus = Field(
        default="unknown", description="NDA status: clear, suspected, blocked, unknown"
    )
