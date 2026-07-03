from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from ldw_modern.profile_schema import LaneAnchors, SampleProfile


LaneColor = tuple[int, int, int]

DETECTED_COLORS: dict[str, LaneColor] = {
    "left": (0, 255, 0),
    "right": (255, 255, 255),
}
ESTIMATED_COLOR: LaneColor = (0, 165, 255)
SUPPORT_COLOR: LaneColor = (180, 180, 0)
TEXT_COLOR: LaneColor = (245, 245, 245)
WARNING_COLOR: LaneColor = (0, 0, 255)


def annotate_modern_frame(
    frame: np.ndarray,
    result: Any,
    profile: SampleProfile,
    state: Any = None,
    decision: Any = None,
    title: str = "",
) -> np.ndarray:
    annotated = frame.copy()
    if annotated.ndim == 2:
        annotated = cv2.cvtColor(annotated, cv2.COLOR_GRAY2BGR)

    cv2.putText(
        annotated,
        title or "modern",
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        TEXT_COLOR,
        2,
        cv2.LINE_AA,
    )

    _draw_lane(annotated, result.left_lane, profile)
    _draw_lane(annotated, result.right_lane, profile)
    _draw_status_text(annotated, result, state, decision)
    return annotated


def _draw_lane(
    frame: np.ndarray,
    lane: Any,
    profile: SampleProfile,
) -> None:
    for segment in getattr(lane, "support_segments", ()):
        cv2.line(
            frame,
            (round(segment.x1), round(segment.y1)),
            (round(segment.x2), round(segment.y2)),
            SUPPORT_COLOR,
            1,
            cv2.LINE_AA,
        )

    anchors = getattr(lane, "anchors", None)
    source = getattr(lane, "source", "missing")
    if anchors is None or source == "missing":
        return

    color = _lane_color(getattr(lane, "side", ""), source)
    points = _polyline_points(anchors, profile)
    cv2.polylines(frame, [points], isClosed=False, color=color, thickness=3, lineType=cv2.LINE_AA)

    label_point = tuple(points[0])
    label = f"{getattr(lane, 'side', '?')} {source} {getattr(lane, 'confidence', 0.0):.2f}"
    cv2.putText(
        frame,
        label,
        (int(label_point[0]) + 6, max(int(label_point[1]) - 8, 18)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        color,
        1,
        cv2.LINE_AA,
    )


def _polyline_points(anchors: LaneAnchors, profile: SampleProfile) -> np.ndarray:
    height = profile.resolution.height
    y_anchors = profile.golden_evaluation.y_anchors_normalized
    return np.array(
        [
            [round(anchors.bottom_x), round(y_anchors["bottom"] * height)],
            [round(anchors.mid_x), round(y_anchors["mid"] * height)],
            [round(anchors.top_x), round(y_anchors["top"] * height)],
        ],
        dtype=np.int32,
    )


def _lane_color(side: str, source: str) -> LaneColor:
    if source == "estimated":
        return ESTIMATED_COLOR
    return DETECTED_COLORS.get(side, (0, 255, 0))


def _draw_status_text(
    frame: np.ndarray,
    result: Any,
    state: Any,
    decision: Any,
) -> None:
    lines = [
        f"frame {getattr(result, 'frame_index', 0)}",
        f"fallback {getattr(result, 'fallback_used', False)}",
    ]
    if bool(getattr(result, "ml_used", False)):
        accepted = bool(getattr(result, "ml_accepted", False))
        confidence = float(getattr(result, "ml_confidence", 0.0))
        status = "accepted" if accepted else "rejected"
        lines.append(f"ml {status} {confidence:.2f}")
    if state is not None:
        lines.append(f"state conf {getattr(state, 'confidence', 0.0):.2f}")
    if decision is not None:
        warning = getattr(decision, "warning_state", "unknown")
        risk = getattr(decision, "risk_score", 0.0)
        lines.append(f"{warning} risk {risk:.2f}")

    y = 52
    for line in lines:
        color = WARNING_COLOR if "warning" in line else TEXT_COLOR
        cv2.putText(
            frame,
            line,
            (16, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            1,
            cv2.LINE_AA,
        )
        y += 18
