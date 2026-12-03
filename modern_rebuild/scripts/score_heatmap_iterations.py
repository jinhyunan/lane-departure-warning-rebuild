"""Score the validation-selected model and original checkpoint on the same held-out rows."""

import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import torch
from audit_heatmap_validation import counts
from iterate_heatmap import BASE, RUNS, sha
from train_front_camera import DEVICE, ROOT, windows
from train_lane_heatmap import predict, read

from ldw_modern.lane_heatmap import LaneHeatmap


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    winner = BASE
    for i in range(1, 6):
        if json.loads((RUNS / f"{i}.json").read_text())["accepted"]:
            winner = RUNS / f"{i}.pt"
    models = {}
    for name, path in (("original", BASE), ("selected", winner)):
        ck = torch.load(path, map_location=DEVICE, weights_only=True)
        m = LaneHeatmap().to(DEVICE).eval()
        m.load_state_dict(ck["model"])
        models[name] = (m, ck.get("threshold", 0.5))
    manifest = ROOT / "resnet18_multisource/test.jsonl"
    rows = [json.loads(l) for l in manifest.read_text().splitlines()]
    result = {
        "selected": str(winner),
        "selected_sha256": sha(winner),
        "test_manifest_sha256": sha(manifest),
        "sets": {},
    }
    for source in ("vil100", "tusimple"):
        group = [
            r
            for r in rows
            if r["dataset"] == source and (source == "vil100" or r["pilot_split"] is None)
        ]
        idx = windows(group)[:, -1] if source == "vil100" else torch.arange(len(group))
        with ThreadPoolExecutor(max_workers=5) as pool:
            xs, ys, _ = zip(*pool.map(read, group), strict=True)
        x, y = torch.stack(xs)[idx], torch.stack(ys)[idx]
        report = {"frames": len(idx)}
        for name, (m, t) in models.items():
            pred = predict(m, x)
            report[name] = counts(pred, y, t)
            if source == "vil100":
                videos = [group[i]["video"] for i in idx]
                report[name]["videos"] = {}
                for v in sorted(set(videos)):
                    ids = torch.tensor([s == v for s in videos])
                    report[name]["videos"][v] = counts(pred[ids], y[ids], t)
        result["sets"][source] = report
    (RUNS / "final_test.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
