"""Custom exceptions for the ai_review module."""


class AIReviewError(Exception):
    """Base exception for ai_review module."""
    pass


class ConfigurationError(AIReviewError):
    """Raised when there's a configuration problem."""
    pass


class ModelError(AIReviewError):
    """Raised when there's a problem with the AI model."""
    pass


class DiffProcessingError(AIReviewError):
    """Raised when there's a problem processing the git diff."""
    pass


class NDASensitiveDataDetected(AIReviewError):
    """Raised when NDA-sensitive data is detected in the diff."""
    pass


class ReviewTimeoutError(AIReviewError):
    """Raised when the AI review exceeds the time limit."""
    pass