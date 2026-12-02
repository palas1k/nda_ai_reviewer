"""Pure helpers for parsing git diff text.

These functions perform no I/O and no subprocess calls, so they can be shared
by both the git client and the diff sanitizer without creating a dependency
cycle.
"""
from typing import Any, Optional, Tuple

_DIFF_GIT_PREFIX = "diff --git "
_NEW_PATH_MARKER = " b/"


def _strip_prefix(path: str) -> str:
    """Strip the git ``a/`` or ``b/`` prefix from a diff path."""
    if path.startswith(("a/", "b/")):
        return path[2:]
    return path


def parse_diff_git_paths(line: str) -> Optional[Tuple[str, str]]:
    """Parse ``(old_path, new_path)`` from a ``diff --git`` header line.

    Handles quoted paths and paths that contain spaces.
    """
    if not line.startswith(_DIFF_GIT_PREFIX):
        return None
    rest = line[len(_DIFF_GIT_PREFIX):]

    # Quoted form: diff --git "a/x y" "b/x y"
    if rest.startswith('"'):
        first_end = rest.find('"', 1)
        if first_end == -1:
            return None
        old_path = _strip_prefix(rest[1:first_end])
        remainder = rest[first_end + 1:].strip()
        if remainder.startswith('"') and remainder.endswith('"'):
            remainder = remainder[1:-1]
        return old_path, _strip_prefix(remainder)

    # Unquoted form: split on the last " b/" so spaces in path names survive.
    idx = rest.rfind(_NEW_PATH_MARKER)
    if idx == -1:
        return None
    old_path = _strip_prefix(rest[:idx])
    new_path = rest[idx + len(_NEW_PATH_MARKER):]
    return old_path, new_path


def iter_diff_files(diff_text: str) -> list[str]:
    """Return new-side file paths in the order they appear in the diff."""
    files: list[str] = []
    for line in diff_text.split("\n"):
        paths = parse_diff_git_paths(line)
        if paths is not None:
            files.append(paths[1])
    return files


def diff_stats(diff_text: str) -> dict[str, Any]:
    """Return added/deleted line counts and the number of changed files."""
    lines = diff_text.split("\n")
    added = sum(1 for line in lines if line.startswith("+") and not line.startswith("+++"))
    deleted = sum(1 for line in lines if line.startswith("-") and not line.startswith("---"))
    return {
        "total_lines": len(diff_text.splitlines()),
        "added_lines": added,
        "deleted_lines": deleted,
        "file_count": len(iter_diff_files(diff_text)),
    }
