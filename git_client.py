"""Git client for retrieving diff and commit information using subprocess."""
import subprocess
from typing import Any

from src.ai_review.diff_parsing import diff_stats, iter_diff_files
from src.ai_review.exceptions import DiffProcessingError


def _validate_ref(ref: str) -> str:
    """Reject refs that could be treated as git options or break argv.

    User-provided branch/tag names flow into git commands as positional
    arguments. subprocess is called without a shell, so this guards against
    argument injection (e.g. ``--output=/path``) rather than shell injection.
    """
    if not ref:
        raise DiffProcessingError("Empty git ref")
    if ref.startswith("-") or any(ch.isspace() or ord(ch) < 32 for ch in ref):
        raise DiffProcessingError(f"Invalid git ref: {ref!r}")
    return ref


def run_git_command(*args: str) -> str:
    """Run a git command and return stdout.
    
    Args:
        *args: Git command arguments (e.g., "diff", "log", "show")
        
    Returns:
        Standard output from the git command
        
    Raises:
        DiffProcessingError: If the git command fails
    """
    try:
        result = subprocess.run(  # noqa: S603 - args are built from code, not user input
            ["git"] + list(args),
            capture_output=True,
            text=True,
            check=True,
            cwd=None,  # Will use current working directory
        )
        return result.stdout.rstrip("\n")
    except subprocess.CalledProcessError as e:
        raise DiffProcessingError(
            f"Git command failed: git {' '.join(args)}\n"
            f"stderr: {e.stderr.strip()}",
        )


def get_diff_staged() -> str:
    """Get the staged (index) diff."""
    return run_git_command("diff", "--cached")


def get_diff_last_commit() -> str:
    """Get the diff of the last commit."""
    return run_git_command("show", "HEAD")


def get_changed_files() -> list[str]:
    """Get list of changed files in the working directory."""
    output = run_git_command("status", "--porcelain")
    files = []
    for line in output.splitlines():
        if not line:
            continue
        path = line[3:]
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        files.append(path.strip().strip('"'))
    return files


def get_diff_between_commits(
    from_commit: str,
    to_commit: str = "HEAD",
) -> str:
    """Get diff between two commits.
    
    Args:
        from_commit: Source commit hash or reference
        to_commit: Target commit hash or reference (default: HEAD)
        
    Returns:
        Git diff string
    """
    _validate_ref(from_commit)
    _validate_ref(to_commit)
    return run_git_command("diff", f"{from_commit}...{to_commit}")


def get_commit_message(commit_hash: str) -> str:
    """Get the commit message for a specific commit."""
    _validate_ref(commit_hash)
    output = run_git_command("log", "-1", "--format=%B", commit_hash)
    return output


def get_commit_info(commit_hash: str) -> dict:
    """Get commit information including message and author."""
    _validate_ref(commit_hash)
    output = run_git_command(
        "show", "--format=%H%n%an <%ae>%n%ad%n%s%n%b", commit_hash,
    )
    lines = output.split("\n", 4)
    return {
        "hash": lines[0] if lines else "",
        "author": lines[1] if len(lines) > 1 else "",
        "date": lines[2] if len(lines) > 2 else "",
        "subject": lines[3] if len(lines) > 3 else "",
        "body": lines[4] if len(lines) > 4 else "",
    }


def get_current_branch() -> str:
    """Get the current git branch name.

    Returns:
        Branch name or "unknown" if git is unavailable (e.g. no .git directory)
    """
    try:
        return run_git_command("rev-parse", "--abbrev-ref", "HEAD")
    except DiffProcessingError:
        return "unknown"


def get_diff_files(diff_text: str) -> list[str]:
    """Extract file paths from a git diff.

    Args:
        diff_text: The git diff text

    Returns:
        List of file paths in the order they appear in the diff
    """
    return iter_diff_files(diff_text)


def get_diff_stats(diff_text: str) -> dict[str, Any]:
    """Get statistics about the diff: added/deleted lines and file count.

    Args:
        diff_text: The git diff text

    Returns:
        Dict with stats: total_lines, added_lines, deleted_lines, file_count
    """
    return diff_stats(diff_text)
