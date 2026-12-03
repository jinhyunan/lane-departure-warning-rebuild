"""Draw heatmap and motion-aligned estimates on a forward camera video."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from render_front_camera import panel

from ldw_modern.lane_flow import align, fuse, gray_image
from ldw_modern.lane_heatmap import LaneHeatmap, strips


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("data/models/lane_heatmap.pt"))
    args = parser.parse_args()
    if args.output.resolve() == args.video.resolve():
        parser.error("choose a separate output path")
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
    model = LaneHeatmap().eval()
    model.load_state_dict(checkpoint["model"])
    torch.set_num_threads(2)
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise ValueError(f"unreadable video {args.video}")
    threshold = checkpoint.get("threshold", 0.5)
    use_flow = "weight" in checkpoint
    args.output.parent.mkdir(exist_ok=True, parents=True)
    writer = cv2.VideoWriter(
        str(args.output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        cap.get(cv2.CAP_PROP_FPS),
        (896 if use_flow else 448, 252),
    )
    previous = None
    try:
        if not writer.isOpened():
            raise ValueError(f"cannot open {args.output}")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gray = gray_image(frame)
            pred = model.decode(model(strips(frame)[None]))[0].numpy()
            panels = [panel(frame, "D  learned lane positions", pred, threshold=threshold)]
            if use_flow:
                fused = (
                    pred
                    if previous is None
                    else fuse(pred, align(previous[0], gray, previous[1]), checkpoint["weight"])
                )
                panels.append(panel(frame, "E  motion-aligned history", fused, threshold=threshold))
            writer.write(np.hstack(panels))
            previous = (gray, pred)
    finally:
        cap.release()
        writer.release()


if __name__ == "__main__":
    main()
