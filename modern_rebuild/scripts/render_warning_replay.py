"""Replay the two measured warning policies on any forward road video at 10 Hz."""

import argparse
import json
from pathlib import Path

import cv2
import torch

from ldw_modern.lane_heatmap import HEIGHTS, LaneHeatmap, strips
from ldw_modern.proximity_warning import Policy, ProximityWarning, observations


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.resolve() == args.video.resolve():
        parser.error("output must differ from input")
    root = Path(__file__).resolve().parents[1] / "data/experiments"
    weights = root / "heatmap_five/3.pt"
    model = LaneHeatmap().eval()
    model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu")["model"])
    policies = [
        ProximityWarning(Policy()),
        ProximityWarning(
            Policy(**json.loads((root / "warning_replay/report.json").read_text())["selected"])
        ),
    ]
    torch.set_num_threads(2)
    capture = cv2.VideoCapture(str(args.video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not capture.isOpened() or not fps >= 10:
        capture.release()
        raise ValueError("Expected a readable video at 10 fps or above")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1280, 360))
    if not writer.isOpened():
        capture.release()
        raise OSError(args.output)
    source_index = sample = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            current = source_index
            source_index += 1
            if current < round(sample * fps / 10):
                continue
            sample += 1
            decoded = model.decode(model(strips(frame)[None]))[0]
            road = cv2.resize(frame, (640, 360))
            for i in range(26):
                if decoded[i + 26] >= 0.5:
                    cv2.circle(
                        road,
                        (round(float(decoded[i]) * 639), round(HEIGHTS[i % 13] * 359)),
                        4,
                        (185, 245, 94) if i < 13 else (70, 175, 255),
                        -1,
                        cv2.LINE_AA,
                    )
            panels = []
            for label, policy in zip(("BASE", "SELECTED"), policies, strict=True):
                panel = road.copy()
                state = policy.update(observations(decoded))
                msg = "ALERT" if state else "UNKNOWN" if state is None else "CLEAR"
                cv2.rectangle(panel, (0, 0), (640, 30), (25, 35, 36), -1)
                cv2.putText(
                    panel,
                    f"{label}  /  {msg}",
                    (12, 22),
                    0,
                    0.65,
                    (70, 140, 255) if state else (210, 235, 220),
                    2,
                    cv2.LINE_AA,
                )
                panels.append(panel)
            writer.write(cv2.hconcat(panels))
    finally:
        capture.release()
        writer.release()
    if not sample:
        raise ValueError("No decodable frames")


if __name__ == "__main__":
    main()
