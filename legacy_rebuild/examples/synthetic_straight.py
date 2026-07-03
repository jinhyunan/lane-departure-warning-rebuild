from pathlib import Path

import cv2
import numpy as np


def make_frame(shift: int = 0, missing: str | None = None) -> np.ndarray:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:] = (32, 32, 32)
    cv2.rectangle(frame, (0, 288), (639, 479), (45, 45, 45), -1)
    if missing != "left":
        cv2.line(frame, (220 + shift, 475), (310 + shift, 220), (255, 255, 255), 8)
    if missing != "right":
        cv2.line(frame, (460 + shift, 475), (370 + shift, 220), (255, 255, 255), 8)
    return frame


def main() -> int:
    out_dir = Path(__file__).resolve().parents[1] / "data" / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)

    image_path = out_dir / "synthetic_straight.jpg"
    cv2.imwrite(str(image_path), make_frame())

    video_path = out_dir / "synthetic_straight.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 480))
    if not writer.isOpened():
        raise OSError(f"Could not write {video_path}")
    for i in range(30):
        writer.write(make_frame(shift=(i % 6) - 3))
    writer.release()

    one_lane_path = out_dir / "synthetic_one_lane.mp4"
    writer = cv2.VideoWriter(str(one_lane_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 480))
    if not writer.isOpened():
        raise OSError(f"Could not write {one_lane_path}")
    for i in range(30):
        writer.write(make_frame(shift=(i % 6) - 3, missing="left"))
    writer.release()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
