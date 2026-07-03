import argparse
import csv
from collections.abc import Sequence
from pathlib import Path

import cv2

from ldw_rebuild.config import LdwConfig
from ldw_rebuild.pipeline import LdwPipeline, LdwResult
from ldw_rebuild.visualize import annotate_frame
from ldw_rebuild.warning import direction_slope


METRIC_FIELDS = ["frame", "detected_lanes", "vanishing_x", "vanishing_y", "direction_slope", "warning"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ldw-rebuild",
        description="Run the lane departure warning algorithm rebuild on images or videos.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    image = subparsers.add_parser("image", help="Process one image")
    image.add_argument("input", type=Path)
    image.add_argument("--out", type=Path, required=True)

    video = subparsers.add_parser("video", help="Process one video")
    video.add_argument("input", type=Path)
    video.add_argument("--out", type=Path, required=True)
    video.add_argument("--metrics", type=Path, required=True)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = LdwConfig()
    if args.command == "image":
        return process_image(args.input, args.out, cfg)
    if args.command == "video":
        return process_video(args.input, args.out, args.metrics, cfg)
    return 2


def process_image(input_path: Path, out_path: Path, cfg: LdwConfig) -> int:
    frame = cv2.imread(str(input_path))
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {input_path}")

    pipeline = LdwPipeline(cfg)
    result = pipeline.process_frame(frame)
    annotated = annotate_frame(frame, result, cfg)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_path), annotated):
        raise OSError(f"Could not write image: {out_path}")
    return 0


def process_video(input_path: Path, out_path: Path, metrics_path: Path, cfg: LdwConfig) -> int:
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open video: {input_path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        capture.release()
        raise OSError(f"Could not open video writer: {out_path}")

    pipeline = LdwPipeline(cfg)
    frame_idx = 0
    with metrics_path.open("w", newline="") as f:
        csv_writer = csv.DictWriter(f, fieldnames=METRIC_FIELDS)
        csv_writer.writeheader()
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            result = pipeline.process_frame(frame)
            writer.write(annotate_frame(frame, result, cfg))
            csv_writer.writerow(_metric_row(frame_idx, result, width, height, cfg))
            frame_idx += 1

    writer.release()
    capture.release()
    return 0


def _metric_row(
    frame_idx: int,
    result: LdwResult,
    frame_width: int,
    frame_height: int,
    cfg: LdwConfig,
) -> dict[str, int | str]:
    if result.vanishing_point is None:
        return {
            "frame": frame_idx,
            "detected_lanes": len(result.lanes),
            "vanishing_x": "",
            "vanishing_y": "",
            "direction_slope": "",
            "warning": int(result.warning),
        }

    slope = direction_slope(result.vanishing_point, frame_width, frame_height, cfg)
    return {
        "frame": frame_idx,
        "detected_lanes": len(result.lanes),
        "vanishing_x": f"{result.vanishing_point.x:.3f}",
        "vanishing_y": f"{result.vanishing_point.y:.3f}",
        "direction_slope": f"{slope:.3f}",
        "warning": int(result.warning),
    }


if __name__ == "__main__":
    raise SystemExit(main())

