from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

from ldw_modern.control_state import LaneControlState, ScalarState, WarningDecision
from ldw_modern.evaluation_metrics import EvaluationSummary
from ldw_modern.evaluation_schema import (
    export_summary_csv,
    initialize_schema,
    insert_decision,
    insert_frame_prediction,
    insert_lane_state,
    read_evaluation_summary,
    table_columns,
    table_names,
    upsert_evaluation_summary,
)
from ldw_modern.profile_schema import LaneAnchors
from ldw_modern.segment_detector import DetectionMetrics, DetectionResult, LaneFit


def test_evaluation_schema_creates_required_tables() -> None:
    conn = sqlite3.connect(":memory:")

    initialize_schema(conn)

    assert table_names(conn) >= {
        "schema_meta",
        "sample_status_runs",
        "samples",
        "profiles",
        "golden_frames",
        "frame_predictions",
        "lane_states",
        "decisions",
        "evaluation_summary",
    }
    version = conn.execute("select value from schema_meta where key = 'schema_version'").fetchone()
    assert version == ("2",)


def test_state_and_decision_schema_contains_phase_c_evidence_columns() -> None:
    conn = sqlite3.connect(":memory:")

    initialize_schema(conn)

    assert table_columns(conn, "lane_states") >= {
        "lane_center_x",
        "center_velocity",
        "heading_proxy",
        "heading_velocity",
        "state_confidence",
        "state_residual",
        "fallback_used",
    }
    assert table_columns(conn, "decisions") >= {
        "risk_score",
        "warning_state",
        "consecutive_high_risk_frames",
    }
    assert table_columns(conn, "frame_predictions") >= {
        "detected_only_pass",
        "usable_state_pass",
        "distractor_rejection_pass",
        "wrong_high_confidence",
    }


def test_insert_frame_prediction_writes_lane_anchor_json() -> None:
    conn = sqlite3.connect(":memory:")
    initialize_schema(conn)
    result = DetectionResult(
        frame_index=4,
        raw_segments=(),
        left_lane=LaneFit(
            side="left",
            source="detected",
            anchors=LaneAnchors(bottom_x=220, mid_x=307, top_x=393),
            confidence=0.81,
        ),
        right_lane=LaneFit(
            side="right",
            source="estimated",
            anchors=LaneAnchors(bottom_x=740, mid_x=653, top_x=567),
            confidence=0.44,
        ),
        fallback_used=True,
        processing_ms=12.5,
        metrics=DetectionMetrics(
            detected_only_both_lane_pass=False,
            usable_state_pass=True,
            fallback_rate_frame=1,
        ),
    )

    insert_frame_prediction(
        conn,
        run_id=7,
        sample_id="sample",
        detector_name="modern",
        result=result,
        detected_only_pass=False,
        usable_state_pass=True,
        distractor_rejection_pass=None,
        wrong_high_confidence=False,
    )

    row = conn.execute(
        """
        select left_lane_json, right_lane_json, left_source, right_source,
               left_confidence, right_confidence, processing_ms,
               detected_only_pass, usable_state_pass, distractor_rejection_pass,
               wrong_high_confidence
        from frame_predictions
        """
    ).fetchone()
    assert json.loads(row[0]) == {"bottom_x": 220, "mid_x": 307, "top_x": 393}
    assert json.loads(row[1]) == {"bottom_x": 740, "mid_x": 653, "top_x": 567}
    assert row[2:] == ("detected", "estimated", 0.81, 0.44, 12.5, 0, 1, None, 0)


def test_insert_lane_state_and_decision_write_control_evidence() -> None:
    conn = sqlite3.connect(":memory:")
    initialize_schema(conn)

    insert_lane_state(
        conn,
        run_id=7,
        sample_id="sample",
        state=LaneControlState(
            frame_index=3,
            center=ScalarState(value=480.0, velocity=1.5),
            heading=ScalarState(value=0.02, velocity=-0.01),
            confidence=0.72,
            residual=0.12,
            measurement_used=True,
            fallback_used=False,
        ),
    )
    insert_decision(
        conn,
        run_id=7,
        sample_id="sample",
        decision=WarningDecision(
            frame_index=3,
            risk_score=0.42,
            warning_state="caution",
            consecutive_high_risk_frames=1,
        ),
    )

    state_row = conn.execute(
        "select lane_center_x, center_velocity, heading_proxy, heading_velocity, state_confidence, state_residual from lane_states"
    ).fetchone()
    decision_row = conn.execute(
        "select risk_score, warning_state, consecutive_high_risk_frames from decisions"
    ).fetchone()
    assert state_row == (480.0, 1.5, 0.02, -0.01, 0.72, 0.12)
    assert decision_row == (0.42, "caution", 1)


def test_summary_upsert_read_and_export_csv(tmp_path: Path) -> None:
    conn = sqlite3.connect(":memory:")
    initialize_schema(conn)
    summary = EvaluationSummary(
        run_id=7,
        sample_id="sample",
        detector_name="modern",
        metrics={
            "golden_both_lane_detected_pass_rate": 0.5,
            "wrong_high_confidence_count": 1.0,
        },
    )

    upsert_evaluation_summary(conn, summary)

    assert read_evaluation_summary(conn, 7, "sample", "modern") == summary.metrics
    csv_path = tmp_path / "summary.csv"
    export_summary_csv(conn, csv_path)
    rows = list(csv.DictReader(csv_path.open(newline="", encoding="utf-8")))
    assert {row["metric_name"] for row in rows} == {
        "golden_both_lane_detected_pass_rate",
        "wrong_high_confidence_count",
    }
