"""Fine-tune the synthetic row CNN with TuSimple ego-lane boundaries."""

import argparse
import json
from bisect import bisect_left
from collections import Counter
from pathlib import Path

import cv2
import torch
from prepare_tusimple_pilot import DATA, REVISION
from train_row_cnn import evaluate, fit_strips

from ldw_modern.profile_schema import load_profile
from ldw_modern.row_cnn import SIDE_WIDTH, WIDTH, load_row_cnn, row_strips


def x_at(ys, xs, y):
    hi = bisect_left(ys, y)
    if hi < len(ys) and ys[hi] == y:
        return xs[hi] if xs[hi] >= 0 else None
    if hi == 0 or hi == len(ys) or min(xs[hi - 1 : hi + 1]) < 0:
        return None
    fraction = (y - ys[hi - 1]) / (ys[hi] - ys[hi - 1])
    return xs[hi - 1] + fraction * (xs[hi] - xs[hi - 1])


def ego_targets(row, profile):
    width, height = profile.resolution.width, profile.resolution.height
    ys = row["h_samples"]
    lanes = [(x_at(ys, xs, height * 0.82), xs) for xs in row["lanes"]]
    ratios = profile.golden_evaluation.y_anchors_normalized
    for side in ("left", "right"):
        candidates = [
            (abs(x - width / 2), xs)
            for x, xs in lanes
            if x is not None and ((x < width / 2) == (side == "left"))
        ]
        if not candidates:
            yield (None,) * 3
            continue
        _, xs = min(candidates, key=lambda pair: pair[0])
        yield tuple(x_at(ys, xs, height * ratios[name]) for name in ("bottom", "mid", "top"))


def examples(rows, profile):
    for row in rows:
        path = DATA / row["raw_file"]
        frame = cv2.imread(str(path))
        if frame is None or frame.shape[:2] != (720, 1280):
            raise ValueError(f"invalid TuSimple frame: {path}")
        yield frame, list(ego_targets(row, profile))


def batch(rows, profile):
    strips, labels = [], []
    columns = torch.arange(SIDE_WIDTH)
    for frame, targets in examples(rows, profile):
        windows = row_strips(frame, profile)
        for side, points in enumerate(targets):
            for i, x in enumerate(points):
                if x is None:
                    continue
                col = (x + 0.5) * WIDTH / profile.resolution.width - 0.5
                if side:
                    col = WIDTH - 1 - col
                if 0 <= col < SIDE_WIDTH:
                    strips.append(windows[side * 3 + i])
                    labels.append((columns - col).abs() <= 1.5)
    return torch.stack(strips), torch.stack(labels).float()


def score(rows, models, profile):
    scores = {name: Counter() for name in models}
    for frame, targets in examples(rows, profile):
        for name, model in models.items():
            pred = model.predict(frame, profile)
            for points, output in zip(targets, (pred.left, pred.right), strict=True):
                if None in points:
                    key = "unscored_incomplete_reference"
                elif output is None:
                    key = "miss"
                else:
                    errors = [abs(x - p[0]) for x, p in zip(points, output.points, strict=True)]
                    key = "pass" if max(errors) <= 0.03 * profile.resolution.width else "fail"
                scores[name][key] += 1
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("outputs/tusimple_pilot.json"))
    args = parser.parse_args()
    torch.manual_seed(17)
    torch.set_num_threads(1)
    rows = json.loads((DATA / "pilot.json").read_text())
    profile = load_profile(Path("data/profiles/udacity_challenge.json"))
    baseline_path = Path("data/models/row_cnn.pt")
    x, y = batch(rows["train"], profile)
    model = fit_strips(x, y, load_row_cnn(baseline_path))
    checkpoint = Path("data/models/row_cnn_tusimple.pt")
    torch.save(model.state_dict(), checkpoint)
    models = {"synthetic": load_row_cnn(baseline_path), "tusimple": load_row_cnn(checkpoint)}
    white = load_profile(Path("data/profiles/udacity_solidWhiteRight.json"))
    report = {
        "source_revision": REVISION,
        "train_frames": len(rows["train"]),
        "train_strips": len(x),
        "test_frames": len(rows["test"]),
        "tusimple_test": score(rows["test"], models, profile),
        "udacity": evaluate(
            models, [(white, Path("../legacy_rebuild/data/samples/udacity_solidWhiteRight.mp4"))]
        ),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
