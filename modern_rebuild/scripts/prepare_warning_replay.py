"""Capture image-only predictions and independent reference geometry at 10 Hz."""

import gzip
import hashlib
import json
import sys
from pathlib import Path

import cv2
import torch
from train_tusimple_pilot import x_at

from ldw_modern.lane_heatmap import LaneHeatmap, strips
from ldw_modern.proximity_warning import observations

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "legacy_rebuild/src"))
from ldw_rebuild.pipeline import LdwPipeline


@torch.inference_mode()
def main():
    samples = ROOT / "data/samples"
    weights = ROOT / "data/experiments/heatmap_five/3.pt"
    model = LaneHeatmap().eval()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["model"])
    torch.set_num_threads(2)
    result = {
        "sample_hz": 10,
        "anchor_y": 0.86,
        "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "clips": [],
    }
    roads = set()
    for split in ("val", "test"):
        path = samples / "resnet18_multisource" / (split + ".jsonl")
        grouped = {}
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["dataset"] == "vil100":
                grouped.setdefault(row["video"], []).append(row)
        split_roads = {rows[0]["road"] for rows in grouped.values()}
        assert not roads.intersection(split_roads)
        roads.update(split_roads)
        for video, rows in sorted(grouped.items()):
            clip = {"video": video, "split": split, "road": rows[0]["road"], "frames": []}
            legacy = LdwPipeline()
            previous = None
            for row in sorted(rows, key=lambda r: r["raw_file"]):
                index = int(Path(row["raw_file"]).stem)
                if previous is not None and index != previous + 3:
                    raise ValueError(f"Noncontiguous samples in {video}")
                previous = index
                img = cv2.imread(str(samples / row["raw_file"]))
                if img is None:
                    raise FileNotFoundError(row["raw_file"])
                mapping = dict(zip(row["lane_ids"], row["lanes"], strict=True))
                truth = []
                for side in (1, 2):
                    x = (
                        x_at(row["h_samples"], mapping[side], row["height"] * 0.86)
                        if side in mapping
                        else None
                    )
                    truth.append(None if x is None else x / row["width"])
                pred = model.decode(model(strips(img)[None]))[0]
                clip["frames"].append(
                    [index, truth, observations(pred), bool(legacy.process_frame(img).warning)]
                )
            result["clips"].append(clip)
    out = ROOT / "data/experiments/warning_replay/traces.json.gz"
    out.write_bytes(gzip.compress(json.dumps(result, separators=(",", ":")).encode(), mtime=0))


if __name__ == "__main__":
    main()
