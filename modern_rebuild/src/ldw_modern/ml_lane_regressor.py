from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ldw_modern.ml_adapter import LanePointPrediction, LanePrediction
from ldw_modern.profile_schema import LaneAnchors, SampleProfile


AnchorTriple = tuple[float, float, float]
AffineTriple = tuple[tuple[float, float], tuple[float, float], tuple[float, float]]


@dataclass(frozen=True)
class LaneRegressionTrainingSample:
    raw_left: AnchorTriple
    raw_right: AnchorTriple
    golden_left: AnchorTriple
    golden_right: AnchorTriple
    scene_tags: tuple[str, ...]


@dataclass(frozen=True)
class LearnedLaneRegressor:
    left_coefficients: AffineTriple
    right_coefficients: AffineTriple
    min_confidence: float = 0.20

    def predict_frame(
        self,
        *,
        video_path: Path,
        profile: SampleProfile,
        frame_index: int,
    ) -> LanePrediction:
        frame = _read_frame(video_path, frame_index)
        return self.predict(frame, profile)

    def predict(self, frame: np.ndarray, profile: SampleProfile) -> LanePrediction:
        observation = _raw_observation(frame, profile)
        left_confidence = _observation_confidence(observation.left_confidences)
        right_confidence = _observation_confidence(observation.right_confidences)
        left_points = _points_from_anchors(
            _apply_affine(observation.left, self.left_coefficients),
            profile,
        )
        right_points = _points_from_anchors(
            _apply_affine(observation.right, self.right_coefficients),
            profile,
        )
        return LanePrediction(
            left=LanePointPrediction(left_points, left_confidence)
            if left_confidence >= self.min_confidence
            else None,
            right=LanePointPrediction(right_points, right_confidence)
            if right_confidence >= self.min_confidence
            else None,
        )


@dataclass(frozen=True)
class _RawObservation:
    left: AnchorTriple
    right: AnchorTriple
    left_confidences: AnchorTriple
    right_confidences: AnchorTriple


def collect_training_samples(
    *,
    video_path: Path,
    profile: SampleProfile,
) -> list[LaneRegressionTrainingSample]:
    samples: list[LaneRegressionTrainingSample] = []
    for golden in profile.golden_frames:
        if "left_lane_not_rendered" in golden.scene_tags or "right_lane_not_rendered" in golden.scene_tags:
            continue
        frame = _read_frame(video_path, golden.frame_index)
        observation = _raw_observation(frame, profile)
        samples.append(
            LaneRegressionTrainingSample(
                raw_left=observation.left,
                raw_right=observation.right,
                golden_left=_anchors_to_tuple(golden.left_lane),
                golden_right=_anchors_to_tuple(golden.right_lane),
                scene_tags=golden.scene_tags,
            )
        )
    if not samples:
        raise ValueError(f"no visible-lane training samples found for {profile.sample_id}")
    return samples


def train_regressor(samples: list[LaneRegressionTrainingSample]) -> LearnedLaneRegressor:
    if not samples:
        raise ValueError("at least one training sample is required")
    return LearnedLaneRegressor(
        left_coefficients=_fit_side(
            [sample.raw_left for sample in samples],
            [sample.golden_left for sample in samples],
        ),
        right_coefficients=_fit_side(
            [sample.raw_right for sample in samples],
            [sample.golden_right for sample in samples],
        ),
    )


def save_regressor(model: LearnedLaneRegressor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "left_coefficients": model.left_coefficients,
                "right_coefficients": model.right_coefficients,
                "min_confidence": model.min_confidence,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def load_regressor(path: Path) -> LearnedLaneRegressor:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError(f"unsupported ML lane regressor schema: {data.get('schema_version')}")
    return LearnedLaneRegressor(
        left_coefficients=_coefficient_triple(data["left_coefficients"]),
        right_coefficients=_coefficient_triple(data["right_coefficients"]),
        min_confidence=float(data["min_confidence"]),
    )


def _fit_side(raw_values: list[AnchorTriple], golden_values: list[AnchorTriple]) -> AffineTriple:
    coefficients = []
    for index in range(3):
        x_values = np.array([raw[index] for raw in raw_values], dtype=np.float64)
        y_values = np.array([golden[index] for golden in golden_values], dtype=np.float64)
        design = np.column_stack([x_values, np.ones_like(x_values)])
        slope, intercept = np.linalg.lstsq(design, y_values, rcond=None)[0]
        coefficients.append((float(slope), float(intercept)))
    return _coefficient_triple(coefficients)


def _raw_observation(frame: np.ndarray, profile: SampleProfile) -> _RawObservation:
    gray = _to_gray(frame)
    y_values = _anchor_y_values(profile)
    width = profile.resolution.width
    left_values, left_confidences = _scan_side(gray, y_values, 0, round(width * 0.58))
    right_values, right_confidences = _scan_side(
        gray,
        y_values,
        round(width * 0.42),
        width,
    )
    return _RawObservation(
        left=left_values,
        right=right_values,
        left_confidences=left_confidences,
        right_confidences=right_confidences,
    )


def _scan_side(
    gray: np.ndarray,
    y_values: AnchorTriple,
    x_start: int,
    x_end: int,
) -> tuple[AnchorTriple, AnchorTriple]:
    x_positions = []
    confidences = []
    for y_value in y_values:
        y = int(round(y_value))
        band = gray[max(0, y - 4) : min(gray.shape[0], y + 5), x_start:x_end]
        if band.size == 0:
            x_positions.append(float((x_start + x_end) / 2.0))
            confidences.append(0.0)
            continue
        response = band.astype(np.float32).mean(axis=0)
        peak_index = int(np.argmax(response))
        peak = float(response[peak_index])
        baseline = float(np.median(response))
        confidence = max(0.0, min((peak - baseline) / max(peak, 1.0), 1.0))
        x_positions.append(float(x_start + peak_index))
        confidences.append(confidence)
    return _anchor_triple(x_positions), _anchor_triple(confidences)


def _read_frame(video_path: Path, frame_index: int) -> np.ndarray:
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"could not open video for ML regressor: {video_path}")
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok or frame is None:
            raise RuntimeError(f"could not read frame {frame_index} from {video_path}")
        return frame
    finally:
        capture.release()


def _to_gray(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return frame
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def _anchor_y_values(profile: SampleProfile) -> AnchorTriple:
    height = profile.resolution.height
    anchors = profile.golden_evaluation.y_anchors_normalized
    return (
        anchors["bottom"] * height,
        anchors["mid"] * height,
        anchors["top"] * height,
    )


def _apply_affine(raw: AnchorTriple, coefficients: AffineTriple) -> AnchorTriple:
    return _anchor_triple(slope * value + intercept for value, (slope, intercept) in zip(raw, coefficients, strict=True))


def _points_from_anchors(anchors: AnchorTriple, profile: SampleProfile) -> tuple[tuple[float, float], ...]:
    return tuple(zip(anchors, _anchor_y_values(profile), strict=True))


def _observation_confidence(values: AnchorTriple) -> float:
    return min(values)


def _anchors_to_tuple(anchors: LaneAnchors) -> AnchorTriple:
    return anchors.bottom_x, anchors.mid_x, anchors.top_x


def _coefficient_triple(values) -> AffineTriple:
    return tuple((float(item[0]), float(item[1])) for item in values)


def _anchor_triple(values) -> AnchorTriple:
    first, second, third = tuple(float(value) for value in values)
    return first, second, third
