"""Sweep reporting thresholds and audit unmatched validation predictions against native masks."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from train_front_camera import DEVICE, ROOT, windows
from train_lane_heatmap import dataset, predict

from ldw_modern.front_camera import HEIGHTS, N
from ldw_modern.lane_heatmap import LaneHeatmap


def counts(pred, gold, threshold):
    x, confidence = pred.chunk(2, dim=1)
    reported = confidence >= threshold
    valid = gold >= 0
    hit = reported & valid & ((x - gold).abs() <= 0.03)
    correct = int(hit.sum())
    positives = int(reported.sum())
    labeled = int(valid.sum())
    return {
        "hits": correct,
        "wrong_location": int((reported & valid & ~hit).sum()),
        "without_reference": int((reported & ~valid).sum()),
        "missed": int((~reported & valid).sum()),
        "precision": correct / max(1, positives),
        "recall": correct / max(1, labeled),
        "f1": 2 * correct / max(1, positives + labeled),
    }


def audit_masks(rows, pred, gold, out):
    by_video = {}
    examples = []
    for i, row in enumerate(rows):
        candidates = torch.where((gold[i] < 0) & (pred[i, N:] >= 0.5))[0].tolist()
        if not candidates:
            continue
        with Image.open(ROOT / row["mask_file"]) as image:
            mask = np.array(image)
        height, width = mask.shape
        groups = by_video.setdefault(row["video"], Counter())
        for j in candidates:
            xx = min(width - 1, round(float(pred[i, j]) * width))
            yy = round(HEIGHTS[j % len(HEIGHTS)] * height)
            lane_id = int(mask[yy, xx])
            expected = 1 + j // len(HEIGHTS)
            if lane_id == expected:
                kind = "on_expected_mask"
            elif lane_id in (0, 255):
                kind = "outside_labeled_lane" if lane_id == 0 else "unknown_mask"
            else:
                kind = "on_other_lane_mask"
            groups[kind] += 1
            if not any(e["video"] == row["video"] for e in examples):
                examples.append(
                    {
                        "video": row["video"],
                        "image": row["raw_file"],
                        "x": xx,
                        "y": yy,
                        "mask_id": lane_id,
                        "category": kind,
                    }
                )
    tiles = []
    for e in examples:
        frame = cv2.imread(str(ROOT / e["image"]))
        cv2.circle(frame, (e["x"], e["y"]), 12, (30, 70, 255), 3)
        tile = cv2.resize(frame, (360, 200))
        cv2.putText(tile, e["video"], (5, 18), 0, 0.43, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    if tiles:
        if len(tiles) % 2:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(
            str(out / "review.jpg"),
            np.vstack([np.hstack(tiles[i : i + 2]) for i in range(0, len(tiles), 2)]),
        )
    return {"per_video": by_video, "examples": examples, "total": sum(by_video.values(), Counter())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("data/models/lane_heatmap.pt"))
    parser.add_argument("--out", type=Path, default=Path("outputs/front_camera/validation_audit"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    model = LaneHeatmap().to(DEVICE)
    model.load_state_dict(torch.load(args.weights, map_location=DEVICE, weights_only=True)["model"])
    rows, x, y, _ = dataset("val")
    idx = windows(rows)[:, -1]
    pred = predict(model, x[idx])
    rows = [rows[i] for i in idx]
    y = y[idx]
    sweep = {str(t): counts(pred, y, t) for t in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)}
    report = {
        "dataset": "VIL-100 validation",
        "frames": len(rows),
        "videos": len({r["video"] for r in rows}),
        "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256(
            (ROOT / "resnet18_multisource/val.jsonl").read_bytes()
        ).hexdigest(),
        "thresholds": sweep,
        "audit_at_0.5": audit_masks(rows, pred, y, args.out),
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
