from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime


@dataclass(frozen=True)
class SampleStatusRun:
    sample_id: str
    observed_status: str
    local_file_exists: bool
    checked_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    observed_width: int | None = None
    observed_height: int | None = None
    observed_fps: float | None = None
    observed_frame_count: int | None = None
    validation_errors_json: str = "[]"
