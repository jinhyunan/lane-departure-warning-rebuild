from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from ldw_modern.control_state import (
    LaneControlState,
    WarningDecision,
    measurement_from_detection,
    update_lane_state,
    update_warning_state,
)
from ldw_modern.improved_detector import ImprovedSegmentDetector, MlLanePredictor
from ldw_modern.ml_lane_regressor import load_regressor
from ldw_modern.profile_schema import load_profile
from ldw_modern.segment_detector import DetectionResult, SegmentFirstDetector
from ldw_modern.visualization import annotate_modern_frame


@dataclass(frozen=True)
class ComparisonSummary:
    frames_processed: int
    output_path: Path
    metrics_path: Path | None


def run_comparison_video(
    input_path: Path | str,
    profile_path: Path | str,
    out_path: Path | str,
    *,
    max_frames: int | None = None,
    metrics_path: Path | str | None = None,
    ml_model_path: Path | str | None = None,
) -> ComparisonSummary:
    input_path = Path(input_path)
    profile_path = Path(profile_path)
    out_path = Path(out_path)
    metrics_path = Path(metrics_path) if metrics_path is not None else None
    ml_model_path = Path(ml_model_path) if ml_model_path is not None else None

    profile = load_profile(profile_path)
    ml_model = _load_ml_model(ml_model_path)
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"could not open input video: {input_path}")

    try:
        fps = _capture_fps(capture)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or profile.resolution.width
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or profile.resolution.height
        writer = _open_writer(out_path, fps=fps, width=width * 4, height=height)

        legacy_pipeline, legacy_annotate = _legacy_pipeline()
        first_detector = SegmentFirstDetector()
        improved_detector = ImprovedSegmentDetector(ml_model=ml_model)
        previous_first: DetectionResult | None = None
        previous_improved: DetectionResult | None = None
        improved_state: LaneControlState | None = None
        improved_decision: WarningDecision | None = None
        rows: list[dict[str, str]] = []
        frames_processed = 0

        try:
            while max_frames is None or frames_processed < max_frames:
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                frame = _ensure_bgr_size(frame, width=width, height=height)

                legacy_result = legacy_pipeline.process_frame(frame)
                legacy_panel = legacy_annotate(frame, legacy_result, legacy_pipeline.cfg)
                _label_panel(legacy_panel, "legacy restoration")

                first_result = first_detector.process_frame(
                    frame,
                    profile,
                    frame_index=frames_processed,
                    previous=previous_first,
                )
                first_panel = annotate_modern_frame(
                    frame,
                    first_result,
                    profile,
                    title="first modern",
                )

                improved_result = improved_detector.process_frame(
                    frame,
                    profile,
                    frame_index=frames_processed,
                    previous=previous_improved,
                )
                measurement = measurement_from_detection(improved_result, profile)
                improved_state = update_lane_state(
                    improved_state,
                    measurement,
                    dt=1.0 / fps,
                )
                improved_decision = update_warning_state(
                    improved_state,
                    improved_decision,
                    profile,
                )
                improved_panel = annotate_modern_frame(
                    frame,
                    improved_result,
                    profile,
                    state=improved_state,
                    decision=improved_decision,
                    title="improved modern",
                )

                original_panel = frame.copy()
                _label_panel(original_panel, "original")
                writer.write(cv2.hconcat([original_panel, legacy_panel, first_panel, improved_panel]))

                rows.append(
                    _metrics_row(
                        frame_index=frames_processed,
                        legacy_warning=legacy_result.warning,
                        first_result=first_result,
                        improved_result=improved_result,
                        improved_state=improved_state,
                        improved_decision=improved_decision,
                    )
                )
                previous_first = first_result
                previous_improved = improved_result
                frames_processed += 1
        finally:
            writer.release()
    finally:
        capture.release()

    if frames_processed == 0:
        raise RuntimeError(f"no frames were processed from input video: {input_path}")
    if metrics_path is not None:
        _write_metrics(metrics_path, rows)
    return ComparisonSummary(
        frames_processed=frames_processed,
        output_path=out_path,
        metrics_path=metrics_path,
    )


def _legacy_pipeline() -> tuple[object, Callable[[np.ndarray, object, object], np.ndarray]]:
    repo_root = Path(__file__).resolve().parents[3]
    legacy_src = repo_root / "legacy_rebuild" / "src"
    if str(legacy_src) not in sys.path:
        sys.path.insert(0, str(legacy_src))
    from ldw_rebuild.pipeline import LdwPipeline  # noqa: PLC0415
    from ldw_rebuild.visualize import annotate_frame  # noqa: PLC0415

    return LdwPipeline(), annotate_frame


def _load_ml_model(path: Path | None) -> MlLanePredictor | None:
    model_path = path or Path(__file__).resolve().parents[2] / "data" / "models" / "ml_lane_regressor.json"
    if path is not None and not path.is_file():
        raise FileNotFoundError(path)
    if model_path.suffix == ".pt":
        from ldw_modern.row_cnn import load_row_cnn

        return load_row_cnn(model_path)
    if not model_path.exists():
        return None
    return load_regressor(model_path)


def _open_writer(path: Path, *, fps: float, width: int, height: int) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"could not open output video writer: {path}")
    return writer


def _capture_fps(capture: cv2.VideoCapture) -> float:
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    return fps if fps > 0 else 30.0


def _ensure_bgr_size(frame: np.ndarray, *, width: int, height: int) -> np.ndarray:
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.shape[:2] != (height, width):
        return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    return frame


def _label_panel(frame: np.ndarray, title: str) -> None:
    cv2.putText(
        frame,
        title,
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (245, 245, 245),
        2,
        cv2.LINE_AA,
    )


def _metrics_row(
    *,
    frame_index: int,
    legacy_warning: bool,
    first_result: DetectionResult,
    improved_result: DetectionResult,
    improved_state: LaneControlState,
    improved_decision: WarningDecision,
) -> dict[str, str]:
    ml_used = bool(getattr(improved_result, "ml_used", False))
    return {
        "frame_index": str(frame_index),
        "legacy_warning": str(int(legacy_warning)),
        "first_modern_left_source": first_result.left_lane.source,
        "first_modern_right_source": first_result.right_lane.source,
        "first_modern_fallback": str(int(first_result.fallback_used)),
        "improved_left_source": improved_result.left_lane.source,
        "improved_right_source": improved_result.right_lane.source,
        "improved_fallback": str(int(improved_result.fallback_used)),
        "improved_detector": getattr(improved_result, "detector_name", "segment_control"),
        "ml_used": str(int(ml_used)),
        "ml_accepted": str(int(getattr(improved_result, "ml_accepted", False))),
        "ml_confidence": f"{float(getattr(improved_result, 'ml_confidence', 0.0)):.6f}",
        "improved_warning_state": improved_decision.warning_state,
        "improved_confidence": f"{improved_state.confidence:.6f}",
        "improved_risk_score": f"{improved_decision.risk_score:.6f}",
    }


def _write_metrics(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "frame_index",
        "legacy_warning",
        "first_modern_left_source",
        "first_modern_right_source",
        "first_modern_fallback",
        "improved_left_source",
        "improved_right_source",
        "improved_fallback",
        "improved_detector",
        "ml_used",
        "ml_accepted",
        "ml_confidence",
        "improved_warning_state",
        "improved_confidence",
        "improved_risk_score",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _min_lane_confidence(result: DetectionResult) -> float:
    confidences = [
        lane.confidence
        for lane in (result.left_lane, result.right_lane)
        if lane.source == "detected"
    ]
    return min(confidences) if confidences else 0.0
