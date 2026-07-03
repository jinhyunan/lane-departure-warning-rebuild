import csv
from pathlib import Path

import cv2
import numpy as np

from ldw_rebuild.cli import main


def test_cli_processes_image(tmp_path: Path):
    image_path = tmp_path / "frame.jpg"
    out_path = tmp_path / "annotated.jpg"
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.line(frame, (220, 475), (310, 220), (255, 255, 255), 8)
    cv2.line(frame, (460, 475), (370, 220), (255, 255, 255), 8)
    assert cv2.imwrite(str(image_path), frame)

    code = main(["image", str(image_path), "--out", str(out_path)])

    assert code == 0
    assert out_path.exists()
    assert cv2.imread(str(out_path)) is not None


def test_cli_processes_short_video_and_writes_metrics(tmp_path: Path):
    video_path = tmp_path / "clip.mp4"
    out_path = tmp_path / "annotated.mp4"
    metrics_path = tmp_path / "metrics.csv"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (640, 480),
    )
    assert writer.isOpened()
    for shift in [0, 4, 8]:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.line(frame, (220 + shift, 475), (310 + shift, 220), (255, 255, 255), 8)
        cv2.line(frame, (460 + shift, 475), (370 + shift, 220), (255, 255, 255), 8)
        writer.write(frame)
    writer.release()

    code = main(["video", str(video_path), "--out", str(out_path), "--metrics", str(metrics_path)])

    assert code == 0
    assert out_path.exists()
    assert metrics_path.exists()
    with metrics_path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3
    assert {
        "frame",
        "detected_lanes",
        "vanishing_x",
        "vanishing_y",
        "direction_slope",
        "warning",
    } <= set(rows[0])
