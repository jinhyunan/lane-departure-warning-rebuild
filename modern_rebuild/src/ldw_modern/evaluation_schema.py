from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path
from typing import Any

from ldw_modern.sample_status import SampleStatusRun


SCHEMA_VERSION = 2


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(path)


def initialize_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        create table if not exists schema_meta (
            key text primary key,
            value text not null
        );

        create table if not exists sample_status_runs (
            run_id integer primary key autoincrement,
            sample_id text not null,
            observed_status text not null,
            checked_at text not null,
            local_file_exists integer not null,
            observed_width integer,
            observed_height integer,
            observed_fps real,
            observed_frame_count integer,
            validation_errors_json text not null
        );

        create table if not exists samples (
            sample_id text primary key,
            dataset text not null,
            primary_case text not null,
            secondary_cases_json text not null,
            source_url text not null,
            license text not null,
            download_mode text not null,
            publish_policy text not null
        );

        create table if not exists profiles (
            profile_id text primary key,
            sample_id text not null,
            profile_path text not null,
            roi_policy_json text not null,
            expected_geometry_json text not null
        );

        create table if not exists golden_frames (
            sample_id text not null,
            frame_index integer not null,
            timestamp_sec real not null,
            sampling_type text not null,
            primary_case text not null,
            scene_tags_json text not null,
            left_lane_json text not null,
            right_lane_json text not null,
            primary key (sample_id, frame_index, sampling_type)
        );

        create table if not exists frame_predictions (
            run_id integer not null,
            sample_id text not null,
            frame_index integer not null,
            detector_name text not null,
            left_lane_json text,
            right_lane_json text,
            left_source text,
            right_source text,
            left_confidence real,
            right_confidence real,
            processing_ms real,
            detected_only_pass integer,
            usable_state_pass integer,
            distractor_rejection_pass integer,
            wrong_high_confidence integer,
            primary key (run_id, sample_id, frame_index, detector_name)
        );

        create table if not exists lane_states (
            run_id integer not null,
            sample_id text not null,
            frame_index integer not null,
            lane_center_x real,
            center_velocity real,
            heading_proxy real,
            heading_velocity real,
            state_confidence real,
            state_residual real,
            measurement_used integer not null default 0,
            fallback_used integer not null,
            primary key (run_id, sample_id, frame_index)
        );

        create table if not exists decisions (
            run_id integer not null,
            sample_id text not null,
            frame_index integer not null,
            risk_score real,
            warning_state text not null,
            consecutive_high_risk_frames integer not null default 0,
            primary key (run_id, sample_id, frame_index)
        );

        create table if not exists evaluation_summary (
            run_id integer not null,
            sample_id text not null,
            detector_name text not null,
            metric_name text not null,
            metric_value real not null,
            primary key (run_id, sample_id, detector_name, metric_name)
        );
        """
    )
    conn.execute(
        "insert or replace into schema_meta(key, value) values(?, ?)",
        ("schema_version", str(SCHEMA_VERSION)),
    )
    _ensure_column(conn, "lane_states", "center_velocity", "real")
    _ensure_column(conn, "lane_states", "heading_velocity", "real")
    _ensure_column(conn, "lane_states", "state_residual", "real")
    _ensure_column(conn, "lane_states", "measurement_used", "integer not null default 0")
    _ensure_column(conn, "decisions", "consecutive_high_risk_frames", "integer not null default 0")
    _ensure_column(conn, "frame_predictions", "detected_only_pass", "integer")
    _ensure_column(conn, "frame_predictions", "usable_state_pass", "integer")
    _ensure_column(conn, "frame_predictions", "distractor_rejection_pass", "integer")
    _ensure_column(conn, "frame_predictions", "wrong_high_confidence", "integer")
    conn.commit()


def table_names(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("select name from sqlite_master where type = 'table'").fetchall()
    return {row[0] for row in rows}


def table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    rows = conn.execute(f"pragma table_info({table_name})").fetchall()
    return {row[1] for row in rows}


def insert_sample_status_run(conn: sqlite3.Connection, run: SampleStatusRun) -> None:
    conn.execute(
        """
        insert into sample_status_runs(
            sample_id,
            observed_status,
            checked_at,
            local_file_exists,
            observed_width,
            observed_height,
            observed_fps,
            observed_frame_count,
            validation_errors_json
        )
        values (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            run.sample_id,
            run.observed_status,
            run.checked_at,
            int(run.local_file_exists),
            run.observed_width,
            run.observed_height,
            run.observed_fps,
            run.observed_frame_count,
            run.validation_errors_json,
        ),
    )
    conn.commit()


def insert_frame_prediction(
    conn: sqlite3.Connection,
    run_id: int,
    sample_id: str,
    detector_name: str,
    result: Any,
    detected_only_pass: bool | None = None,
    usable_state_pass: bool | None = None,
    distractor_rejection_pass: bool | None = None,
    wrong_high_confidence: bool | None = None,
) -> None:
    conn.execute(
        """
        insert or replace into frame_predictions(
            run_id,
            sample_id,
            frame_index,
            detector_name,
            left_lane_json,
            right_lane_json,
            left_source,
            right_source,
            left_confidence,
            right_confidence,
            processing_ms,
            detected_only_pass,
            usable_state_pass,
            distractor_rejection_pass,
            wrong_high_confidence
        )
        values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            run_id,
            sample_id,
            result.frame_index,
            detector_name,
            _anchors_json(result.left_lane.anchors),
            _anchors_json(result.right_lane.anchors),
            result.left_lane.source,
            result.right_lane.source,
            result.left_lane.confidence,
            result.right_lane.confidence,
            result.processing_ms,
            _nullable_bool(detected_only_pass),
            _nullable_bool(usable_state_pass),
            _nullable_bool(distractor_rejection_pass),
            _nullable_bool(wrong_high_confidence),
        ),
    )
    conn.commit()


def insert_lane_state(
    conn: sqlite3.Connection,
    run_id: int,
    sample_id: str,
    state: Any,
) -> None:
    conn.execute(
        """
        insert or replace into lane_states(
            run_id,
            sample_id,
            frame_index,
            lane_center_x,
            center_velocity,
            heading_proxy,
            heading_velocity,
            state_confidence,
            state_residual,
            measurement_used,
            fallback_used
        )
        values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            run_id,
            sample_id,
            state.frame_index,
            state.center.value,
            state.center.velocity,
            state.heading.value,
            state.heading.velocity,
            state.confidence,
            state.residual,
            int(state.measurement_used),
            int(state.fallback_used),
        ),
    )
    conn.commit()


def insert_decision(
    conn: sqlite3.Connection,
    run_id: int,
    sample_id: str,
    decision: Any,
) -> None:
    conn.execute(
        """
        insert or replace into decisions(
            run_id,
            sample_id,
            frame_index,
            risk_score,
            warning_state,
            consecutive_high_risk_frames
        )
        values (?, ?, ?, ?, ?, ?)
        """,
        (
            run_id,
            sample_id,
            decision.frame_index,
            decision.risk_score,
            decision.warning_state,
            decision.consecutive_high_risk_frames,
        ),
    )
    conn.commit()


def upsert_evaluation_summary(conn: sqlite3.Connection, summary: Any) -> None:
    for metric_name, metric_value in summary.metrics.items():
        conn.execute(
            """
            insert or replace into evaluation_summary(
                run_id,
                sample_id,
                detector_name,
                metric_name,
                metric_value
            )
            values (?, ?, ?, ?, ?)
            """,
            (
                summary.run_id,
                summary.sample_id,
                summary.detector_name,
                metric_name,
                float(metric_value),
            ),
        )
    conn.commit()


def read_evaluation_summary(
    conn: sqlite3.Connection,
    run_id: int,
    sample_id: str,
    detector_name: str,
) -> dict[str, float]:
    rows = conn.execute(
        """
        select metric_name, metric_value
        from evaluation_summary
        where run_id = ? and sample_id = ? and detector_name = ?
        order by metric_name
        """,
        (run_id, sample_id, detector_name),
    ).fetchall()
    return {metric_name: metric_value for metric_name, metric_value in rows}


def export_summary_csv(conn: sqlite3.Connection, out_path: Path) -> None:
    rows = conn.execute(
        """
        select run_id, sample_id, detector_name, metric_name, metric_value
        from evaluation_summary
        order by run_id, sample_id, detector_name, metric_name
        """
    ).fetchall()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run_id", "sample_id", "detector_name", "metric_name", "metric_value"])
        writer.writerows(rows)


def _anchors_json(anchors: Any) -> str | None:
    if anchors is None:
        return None
    return json.dumps(
        {
            "bottom_x": anchors.bottom_x,
            "mid_x": anchors.mid_x,
            "top_x": anchors.top_x,
        },
        sort_keys=True,
    )


def _nullable_bool(value: bool | None) -> int | None:
    if value is None:
        return None
    return int(value)


def _ensure_column(
    conn: sqlite3.Connection,
    table_name: str,
    column_name: str,
    column_type: str,
) -> None:
    if column_name not in table_columns(conn, table_name):
        conn.execute(f"alter table {table_name} add column {column_name} {column_type}")
