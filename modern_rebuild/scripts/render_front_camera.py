"""Overlay the three causal lane predictors on a forward-facing video."""

import argparse
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch

from ldw_modern.front_camera import (
    HEIGHTS,
    N,
    SingleFrame,
    Temporal,
    encoder,
    normalize,
    preprocess,
    track,
)


def panel(frame, title, prediction, truth=None, *, threshold=0.5):
    img = cv2.resize(frame, (448, 252))
    cv2.rectangle(img, (0, 0), (448, 23), (22, 22, 22), -1)
    cv2.putText(
        img, title, (7, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA
    )
    for point, y in enumerate(np.tile(HEIGHTS, 2)):
        if truth is not None and truth[point] >= 0:
            cv2.circle(
                img, (round(float(truth[point]) * 447), round(y * 251)), 4, (30, 200, 255), 1
            )
        if prediction is not None and prediction[N + point] >= threshold:
            cv2.circle(
                img, (round(float(prediction[point]) * 447), round(y * 251)), 2, (240, 230, 30), -1
            )
    return img


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("data/models/front_camera_heads.pt"))
    parser.add_argument("--stride", type=int, default=1, help="Use every nth source frame.")
    args = parser.parse_args()
    if args.stride < 1 or args.out.resolve() == args.video.resolve():
        parser.error("choose a positive stride and a separate output file")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    backbone = encoder().to(device)
    state = torch.load(args.weights, weights_only=True, map_location="cpu")
    single = SingleFrame().eval().to(device)
    single.load_state_dict(state["single"])
    temporal = Temporal(SingleFrame()).eval().to(device)
    temporal.load_state_dict(state["temporal"])
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise ValueError(f"unreadable video {args.video}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(args.out),
        cv2.VideoWriter_fourcc(*"mp4v"),
        capture.get(cv2.CAP_PROP_FPS) / args.stride,
        (1344, 252),
    )
    history = deque(maxlen=4)
    try:
        if not writer.isOpened():
            raise ValueError(f"could not open {args.out}")
        i = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            i += 1
            if (i - 1) % args.stride:
                continue
            history.append(backbone(normalize(preprocess(frame)[None].to(device))))
            features = torch.cat(list(history))
            predictions = single(features).sigmoid()
            a = predictions[-1].cpu()
            b = c = None
            if len(history) == 4:
                b = track(predictions[None], state["weight"])[0].cpu()
                c = temporal(features[None]).sigmoid()[0].cpu()
            writer.write(
                np.hstack(
                    [
                        panel(frame, "A  current", a),
                        panel(frame, "B  coordinate history", b),
                        panel(frame, "C  image history", c),
                    ]
                )
            )
    finally:
        capture.release()
        writer.release()


if __name__ == "__main__":
    main()
