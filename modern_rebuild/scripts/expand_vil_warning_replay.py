"""Score withheld VIL clips with the original image-space reference and frozen policies.

Run from modern_rebuild. Exclude source-trim aliases and any exact JPEG-content overlap.
"""

import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import torch
from evaluate_warning_replay import score
from prepare_vil100_resnet18 import VIL, vil_row
from train_tusimple_pilot import x_at

from ldw_modern.lane_heatmap import LaneHeatmap, strips
from ldw_modern.proximity_warning import Policy, ProximityWarning, observations

EXP = Path("data/experiments")
OUT = EXP / "warning_external"


def summarize(clips):
    report = {}
    for label, cfg in [("immediate", Policy()), ("selected", Policy(0.5, 0.12, 3, 0.005))]:
        metrics = score(clips, cfg)
        neg = unknown = onsets = 0
        from evaluate_warning_replay import reference

        for clip in clips:
            det = ProximityWarning(cfg)
            prev = None
            for _, coords, obs, _ in clip["frames"]:
                truth, pred = reference(coords), det.update(obs)
                if truth is False:
                    neg += 1
                    unknown += int(pred is None)
                    onsets += int(prev == (False, False) and pred is True)
                prev = truth, pred
        metrics.update(
            negative_seconds=neg / 10,
            confirmed_false_onsets=onsets,
            negative_abstention_seconds=unknown / 10,
        )
        report[label] = metrics
    return report


@torch.inference_mode()
def main():
    manifests = Path("data/samples/resnet18_multisource")
    previous = set()
    seen = set()
    for split in ("test", "train", "val"):
        for line in (manifests / f"{split}.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["dataset"] == "vil100":
                previous.add(row["video"].split("_", 1)[1])
                seen.add(
                    hashlib.sha256((Path("data/samples") / row["raw_file"]).read_bytes()).digest()
                )
    paths = defaultdict(list)
    for raw in (manifests / "excluded_vil100.txt").read_text().splitlines():
        path = Path(raw)
        paths[path.parent.name].append(path)
    frozen = gzip.decompress((EXP / "warning_replay/traces.json.gz").read_bytes())
    baseline = json.loads(frozen)
    weights = EXP / "heatmap_five/3.pt"
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == baseline["weights_sha256"]
    model = LaneHeatmap().eval()
    model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu")["model"])
    torch.set_num_threads(2)
    clips = []
    omitted = {}
    for name, items in sorted(paths.items()):
        trim = name.split("_", 1)[1]
        if trim in previous:
            omitted[name] = "source-trim alias"
            continue
        hashes = [hashlib.sha256((VIL / p).read_bytes()).digest() for p in items]
        if seen.intersection(hashes) or len(hashes) != len(set(hashes)):
            omitted[name] = "repeated JPEG content"
            continue
        seen.update(hashes)
        previous.add(trim)
        frames = []
        for p in sorted(items):
            row, _ = vil_row(p)
            idx = int(p.stem)
            if frames and idx != frames[-1][0] + 3:
                raise ValueError(name)
            side = dict(zip(row["lane_ids"], row["lanes"], strict=True))
            truth = []
            for k in (1, 2):
                x = x_at(row["h_samples"], side[k], 0.86 * row["height"]) if k in side else None
                truth.append(None if x is None else x / row["width"])
            img = cv2.imread(str(VIL / p))
            pred = model.decode(model(strips(img)[None]))[0]
            frames.append([idx, truth, observations(pred), None])
        clips.append({"video": name, "road": name.split("_")[1], "frames": frames})
    original = [c for c in baseline["clips"] if c["split"] == "test"]
    report = {
        "omitted": omitted,
        "additional": summarize(clips),
        "original": summarize(original),
        "combined": summarize(original + clips),
        "by_additional_clip": {c["video"]: summarize([c]) for c in clips},
    }
    (OUT / "vil-report.json").write_text(json.dumps(report, indent=2) + "\n")
    (OUT / "vil-extra.json.gz").write_bytes(
        gzip.compress(json.dumps(clips, separators=(",", ":")).encode(), mtime=0)
    )
    print(json.dumps({k: v for k, v in report.items() if k != "by_additional_clip"}, indent=2))


if __name__ == "__main__":
    main()
