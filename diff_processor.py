"""Diff processor for NDA protection and data sanitization.

This module handles:
- Excluding files containing sensitive patterns
- Masking secrets, tokens, and passwords
- Limiting diff size
- Preserving code context while removing sensitive data
"""
import re
from typing import List, Optional, Set, Tuple

from src.ai_review.diff_parsing import parse_diff_git_paths
from src.ai_review.exceptions import NDASensitiveDataDetected, DiffProcessingError
from src.ai_review.logger import logger


# Default patterns to exclude entire files. Single source of truth:
# config.exclude_patterns (when non-empty) overrides this list.
DEFAULT_EXCLUDE_PATTERNS = [
    r"(^|/)\.env($|\.)",  # .env, .env.local, .env.production
    r"\.pem$",
    r"\.key$",
    r"secrets\.py$",
]


# Patterns that must block the review entirely (fail closed).
# Checked against the raw diff BEFORE masking: masking replaces the whole match
# and would otherwise erase the keywords (password=, -----BEGIN ... KEY-----)
# these patterns rely on.
HIGH_RISK_PATTERNS = [
    r"-----BEGIN (RSA |OPENSSH |EC |DSA |ENCRYPTED )*(PRIVATE )?KEY-----",
    r"password\s*=\s*['\"][^'\"]{6,}['\"]?",
]


# Patterns for secrets, tokens, and passwords in code content
SENSITIVE_PATTERN_REGEXES = [
    r"(?i)(api[_-]?key|apikey)\s*=\s*['\"]?[a-zA-Z0-9_-]{16,}['\"]?",
    r"(?i)(token|auth[_-]?token)\s*=\s*['\"]?[a-zA-Z0-9\-_]{16,}['\"]?",
    r"(?i)(sk-[a-zA-Z0-9]{20,})|(pk-[a-zA-Z0-9]{20,})",
    r"(?i)(ghp_[a-zA-Z0-9]{36})|(git_[a-zA-Z0-9]{36})",
    r"(?i)(secret[_-]?key)\s*=\s*['\"]?[^\s]{8,}['\"]?",
    r"(?i)password\s*=\s*['\"][^'\"]{3,}['\"]?",
    r"(?i)passwd\s*=\s*['\"][^'\"]{3,}['\"]?",
    r"(?i)pwd\s*=\s*['\"][^'\"]{3,}['\"]?",
    r"-----BEGIN (RSA |OPENSSH |EC |DSA |ENCRYPTED )*(PRIVATE )?KEY-----",
]


class DiffSanitizer:
    """Handles sanitization of git diff to protect NDA-sensitive data."""

    def __init__(
        self,
        exclude_patterns: Optional[List[str]] = None,
        max_files: int = 20,
        max_lines: int = 500,
    ):
        """Initialize the diff sanitizer.

        Args:
            exclude_patterns: List of regex patterns for files to exclude entirely
            max_files: Maximum number of files to process
            max_lines: Maximum total lines of diff to process
        """
        self.exclude_patterns = exclude_patterns or DEFAULT_EXCLUDE_PATTERNS
        self.max_files = max_files
        self.max_lines = max_lines
        self.compiled_patterns = [re.compile(p) for p in self.exclude_patterns]
        self.sensitive_regexes = [re.compile(p, re.IGNORECASE) for p in SENSITIVE_PATTERN_REGEXES]

    def should_exclude_file(self, file_path: str) -> bool:
        """Check if a file should be excluded based on patterns.

        Args:
            file_path: Path of the file to check

        Returns:
            True if file should be excluded
        """
        for pattern in self.compiled_patterns:
            if pattern.search(file_path):
                return True
        return False

    def sanitize_diff_content(self, diff_text: str) -> Tuple[str, bool]:
        """Sanitize diff content by masking sensitive patterns.

        Args:
            diff_text: Raw git diff text

        Returns:
            Tuple of (sanitized_diff, had_sensitive_data)
        """
        # Fail closed: run high-risk detection on the raw text before masking.
        # Masking replaces whole matches, which would erase the "password=" /
        # "-----BEGIN ... KEY-----" keywords the high-risk patterns depend on.
        self._ensure_no_high_risk(diff_text)

        had_sensitive_data = False
        sanitized = diff_text

        # Mask sensitive patterns using finditer to get the full match (group(0))
        # regardless of capturing groups. Process matches from end to start so
        # slice replacement does not invalidate positions of earlier matches.
        for regex in self.sensitive_regexes:
            matches = list(regex.finditer(sanitized))
            if matches:
                had_sensitive_data = True
                for match in reversed(matches):
                    matched_text = match.group(0)
                    start, end = match.span()
                    if len(matched_text) > 4:
                        masked = matched_text[0] + "*" * (len(matched_text) - 2) + matched_text[-1]
                    else:
                        masked = "*" * len(matched_text)
                    sanitized = sanitized[:start] + masked + sanitized[end:]

        return sanitized, had_sensitive_data

    @staticmethod
    def _ensure_no_high_risk(text: str) -> None:
        """Raise NDASensitiveDataDetected if high-risk patterns are present."""
        for pattern in HIGH_RISK_PATTERNS:
            if re.search(pattern, text, re.IGNORECASE):
                raise NDASensitiveDataDetected(
                    f"High-risk NDA data detected in diff (pattern: {pattern})"
                )

    def check_limits(self, diff_text: str, file_list: Optional[List[str]] = None) -> Tuple[str, bool]:
        """Check if diff is within limits, truncate if necessary.

        Args:
            diff_text: The git diff text
            file_list: Optional list of files in the diff

        Returns:
            Tuple of (possibly truncated diff, was_truncated)
        """
        was_truncated = False

        if file_list and len(file_list) > self.max_files:
            was_truncated = True
            kept_files = set(file_list[:self.max_files])
            diff_text = self._filter_diff_by_files(diff_text, kept_files)

        lines = diff_text.split("\n")
        if len(lines) > self.max_lines:
            was_truncated = True
            kept = lines[: self.max_lines]
            kept.append("... (truncated) ...")
            diff_text = "\n".join(kept)

        return diff_text, was_truncated

    def _filter_diff_by_files(self, diff_text: str, kept_files: Set[str]) -> str:
        """Filter diff to keep only specified files.

        Args:
            diff_text: The git diff text
            kept_files: Set of file paths to keep

        Returns:
            Filtered diff text
        """
        filtered_lines = []
        current_file = None

        for line in diff_text.split("\n"):
            if line.startswith("diff --git "):
                paths = parse_diff_git_paths(line)
                if paths is not None:
                    old_path, new_path = paths
                    # Renames: keep the hunk if either side is whitelisted.
                    current_file = new_path if new_path in kept_files else old_path

            if current_file is not None and current_file not in kept_files:
                continue

            filtered_lines.append(line)

        return "\n".join(filtered_lines)

    def sanitize(self, diff_text: str, file_list: Optional[List[str]] = None) -> str:
        """Full sanitization pipeline.

        Args:
            diff_text: Raw git diff
            file_list: Optional list of files in the diff

        Returns:
            Sanitized diff ready for AI review

        Raises:
            NDASensitiveDataDetected: If highly sensitive data found
            DiffProcessingError: If processing fails
        """
        # Fail closed on the full raw diff before any filtering or truncation,
        # so a high-risk secret anywhere in the diff blocks the review.
        self._ensure_no_high_risk(diff_text)

        effective_files = file_list
        if file_list:
            filtered_files = [
                f for f in file_list
                if not self.should_exclude_file(f)
            ]

            if len(filtered_files) < len(file_list):
                diff_text = self._filter_diff_by_files(diff_text, set(filtered_files))

            # Apply the file-count limit to the retained (non-excluded) files.
            effective_files = filtered_files

        diff_text, _ = self.check_limits(diff_text, effective_files)

        try:
            sanitized, had_sensitive = self.sanitize_diff_content(diff_text)
        except NDASensitiveDataDetected:
            raise
        except Exception as e:
            raise DiffProcessingError(f"Error during diff sanitization: {e}")

        if had_sensitive:
            logger.warning("Sensitive data was masked in the diff")

        return sanitized