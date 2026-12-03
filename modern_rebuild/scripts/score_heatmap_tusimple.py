"""Score one fixed checkpoint on TuSimple's non-pilot test clips."""

import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import torch
from train_front_camera import DEVICE, ROOT
from train_lane_heatmap import OUT, read, summary

from ldw_modern.lane_heatmap import LaneHeatmap


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    model = LaneHeatmap().to(DEVICE).eval()
    model.load_state_dict(
        torch.load(OUT / "lane_heatmap.pt", weights_only=True, map_location=DEVICE)
    )
    rows = [
        json.loads(line)
        for line in (ROOT / "resnet18_multisource/test.jsonl").read_text().splitlines()
    ]
    rows = [r for r in rows if r["dataset"] == "tusimple" and r["pilot_split"] is None]
    preds, labels = [], []
    with ThreadPoolExecutor(max_workers=5) as pool:
        for i in range(0, len(rows), 64):
            x, y, _ = zip(*pool.map(read, rows[i : i + 64]), strict=True)
            preds.append(model.decode(model(torch.stack(x).to(DEVICE))).cpu())
            labels.extend(y)
    y = torch.stack(labels)
    report = {
        "nonpilot_clips": len(rows),
        **summary(torch.cat(preds), y, torch.ones_like(y, dtype=torch.bool)),
    }
    (OUT / "tusimple.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
