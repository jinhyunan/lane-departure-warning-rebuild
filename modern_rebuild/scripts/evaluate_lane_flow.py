"""Select causal fusion on validation videos, then evaluate untouched settings."""

import json

import cv2
import numpy as np
import torch
from train_front_camera import DEVICE, ROOT, windows
from train_lane_heatmap import OUT, dataset, predict, summary

from ldw_modern.front_camera import HEIGHTS, RECT
from ldw_modern.lane_flow import align, fuse, gray_image
from ldw_modern.lane_heatmap import LaneHeatmap


def paired(split, model):
    rows, x, y, occ = dataset(split)
    seq = windows(rows)
    current = seq[:, -1]
    prev = seq[:, -2]
    clean = predict(model, x).numpy()
    blocks = predict(model, x, True).numpy()
    selected = {}
    gray = [gray_image(cv2.imread(str(ROOT / r["raw_file"]))) for r in rows]
    for covered, name in ((False, "original"), (True, "current_covered")):
        prior = []
        for a, b in zip(prev, current, strict=True):
            image = gray[b]
            if covered:
                image = image.copy()
                x1, y1, x2, y2 = RECT
                image[int(y1 * 180) : int(y2 * 180), int(x1 * 320) : int(x2 * 320)] = 110
            prior.append(align(gray[a], image, clean[a]))
        selected[name] = ((blocks if covered else clean)[current], np.stack(prior), clean[prev])
    return selected, y[current], y[seq[:, 0]], occ[current], [rows[i]["raw_file"] for i in current]


def main():
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    model = LaneHeatmap().eval().to(DEVICE)
    model.load_state_dict(
        torch.load(OUT / "lane_heatmap.pt", map_location=DEVICE, weights_only=True)
    )
    validation, y, *_ = paired("val", model)
    scores = {}
    for weight in (0.0, 0.25, 0.5, 0.75, 1.0):
        scores[weight] = np.mean(
            [
                summary(
                    torch.from_numpy(fuse(now, prior, weight)),
                    y,
                    torch.ones_like(y, dtype=torch.bool),
                )["f1_at_3pct"]
                for now, prior, _ in validation.values()
            ]
        )
    chosen = max(scores, key=scores.get)
    data, y, old, occ, files = paired("test", model)
    vertical = torch.tensor(list(HEIGHTS) * 2)
    hidden = (
        (y >= int(0.52 * 224) / 224)
        & (y < int(0.85 * 224) / 224)
        & (vertical >= int(0.55 * 128) / 128)
        & (vertical < int(0.91 * 128) / 128)
    )
    subs = {
        "all": torch.ones_like(y, dtype=torch.bool),
        "native_occluded_lane": occ,
        "inside_rectangle": hidden,
        "moved_over_3pct_in_window": (old >= 0) & (y >= 0) & ((old - y).abs() > 0.03),
    }
    results = {}
    saved = {}
    for mode, (now, prior, unaligned) in data.items():
        results[mode] = {}
        saved[mode] = {}
        for name, p in (
            ("current", now),
            ("aligned", fuse(now, prior, chosen)),
            ("unaligned", fuse(now, unaligned, chosen)),
        ):
            pred = torch.from_numpy(p)
            saved[mode][name] = pred
            results[mode][name] = {k: summary(pred, y, subset) for k, subset in subs.items()}
    torch.save({"model": model.cpu().state_dict(), "weight": chosen}, OUT / "deployment.pt")
    report = {"validation_f1": scores, "weight": chosen, "test": results}
    (OUT / "flow.json").write_text(json.dumps(report, indent=2) + "\n")
    torch.save({"files": files, "predictions": saved, "y": y}, OUT / "flow_evaluation.pt")


if __name__ == "__main__":
    main()
