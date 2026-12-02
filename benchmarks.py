"""Benchmarking tools for AI code review performance.

Tracks latency, token rates, and success metrics for review sessions.
Results are stored in JSONL format for analysis.
"""
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from src.ai_review.domain_models import BenchmarkRecord, NDAStatus
from src.ai_review.provider_schemas import AIMetrics

# Metric fields shared between AIMetrics and BenchmarkRecord.
_BENCHMARK_METRIC_FIELDS = (
    "prompt_tokens",
    "completion_tokens",
    "tokens_per_second",
    "model_load_seconds",
    "prompt_eval_seconds",
    "time_to_first_token_seconds",
    "provider_total_seconds",
)


class BenchmarkTracker:
    """Tracks and stores benchmark metrics for AI review sessions."""

    def __init__(self, storage_path: str = ".ai_review_benchmarks"):
        """Initialize the benchmark tracker.

        Args:
            storage_path: Directory path for storing benchmark JSONL files
        """
        self.storage_path = storage_path
        self.current_session: Optional[BenchmarkRecord] = None
        self.session_counter = 0

    def start_session(self, model: str, files_count: int, lines_count: int) -> str:
        """Start a new benchmark session.

        Args:
            model: AI model name used
            files_count: Number of files processed
            lines_count: Number of diff lines processed

        Returns:
            Session ID
        """
        self.session_counter += 1
        session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{self.session_counter}"

        self.current_session = BenchmarkRecord(
            session_id=session_id,
            model=model,
            files_count=files_count,
            lines_count=lines_count,
        )

        return session_id

    def finish_session(
        self,
        wall_time_seconds: Optional[float] = None,
        *,
        metrics: Optional[AIMetrics] = None,
        truncated: bool = False,
        success: bool = True,
        error_message: Optional[str] = None,
        nda_status: NDAStatus = "unknown",
    ) -> BenchmarkRecord:
        """Finish the current benchmark session and save it.

        Args:
            wall_time_seconds: Wall-clock time of the model call
            metrics: Provider metrics (tokens, latency, load time, etc.)
            truncated: Whether the model hit a length limit
            success: Whether the review succeeded
            error_message: Error message if failed
            nda_status: NDA status of the reviewed diff

        Returns:
            The completed BenchmarkRecord
        """
        if self.current_session is None:
            raise ValueError("No active benchmark session")

        self.current_session.wall_time_seconds = wall_time_seconds
        self.current_session.truncated = truncated
        self.current_session.success = success
        self.current_session.error_message = error_message
        self.current_session.nda_status = nda_status

        if metrics is not None:
            for field_name in _BENCHMARK_METRIC_FIELDS:
                value = getattr(metrics, field_name, None)
                if value is not None:
                    setattr(self.current_session, field_name, value)

        self._save_record(self.current_session)
        record = self.current_session
        self.current_session = None
        return record

    def _save_record(self, record: BenchmarkRecord) -> None:
        """Save a benchmark record to the JSONL file.

        Args:
            record: The BenchmarkRecord to save
        """
        os.makedirs(self.storage_path, exist_ok=True)
        filename = os.path.join(
            self.storage_path,
            f"benchmark_{record.timestamp.strftime('%Y%m%d')}.jsonl",
        )

        record_dict = record.model_dump(mode="json")

        with open(filename, "a", encoding="utf-8") as f:
            f.write(json.dumps(record_dict) + "\n")

    def get_recent_reports(self, days: int = 7) -> list:
        """Get benchmark reports from the last N days.

        Args:
            days: Number of days to look back

        Returns:
            List of benchmark records
        """
        reports = []
        cutoff = datetime.now() - timedelta(days=days)

        jsonl_path = Path(self.storage_path)
        if not jsonl_path.exists():
            return reports

        for file in jsonl_path.glob("*.jsonl"):
            try:
                file_time = datetime.fromtimestamp(file.stat().st_mtime)
                if file_time >= cutoff:
                    with open(file, "r", encoding="utf-8") as f:
                        for line in f:
                            line = line.strip()
                            if line:
                                try:
                                    data = json.loads(line)
                                    data["_source_file"] = str(file)
                                    reports.append(data)
                                except json.JSONDecodeError:
                                    continue
            except Exception:
                continue

        return sorted(reports, key=lambda x: x.get("timestamp", ""), reverse=True)


# Global instance for convenience
tracker = BenchmarkTracker()


def start_benchmark_session(model: str, files_count: int, lines_count: int) -> str:
    """Convenience function to start a benchmark session.

    Args:
        model: AI model name used
        files_count: Number of files processed
        lines_count: Number of diff lines processed

    Returns:
        Session ID
    """
    return tracker.start_session(model, files_count, lines_count)


def finish_benchmark_session(
    wall_time_seconds: Optional[float] = None,
    *,
    metrics: Optional[AIMetrics] = None,
    truncated: bool = False,
    success: bool = True,
    error_message: Optional[str] = None,
    nda_status: NDAStatus = "unknown",
) -> BenchmarkRecord:
    """Convenience function to finish a benchmark session.

    Args:
        wall_time_seconds: Wall-clock time of the model call
        metrics: Provider metrics (tokens, latency, load time, etc.)
        truncated: Whether the model hit a length limit
        success: Whether the review succeeded
        error_message: Error message if failed
        nda_status: NDA status of the reviewed diff

    Returns:
        The completed BenchmarkRecord
    """
    return tracker.finish_session(
        wall_time_seconds,
        metrics=metrics,
        truncated=truncated,
        success=success,
        error_message=error_message,
        nda_status=nda_status,
    )