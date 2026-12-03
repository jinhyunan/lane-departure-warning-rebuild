"""Build a combined TuSimple/VIL-100 lane-coordinate manifest from local originals."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from prepare_tusimple_pilot import TRAIN
from split_tusimple_resnet18 import split_train

SAMPLES = Path("data/samples")
VIL = SAMPLES / "vil100/dataset/VIL100"
OUT = SAMPLES / "resnet18_multisource"
SPLITS = ("train", "val", "test")
VAL_ROADS = {"Road022", "Road031"}


def road_id(path):
    return re.fullmatch(r"\d+_(Road\d+)_Trim\d+_frames", path.parent.name)[1]


def vil_row(path):
    mask_path = VIL / "Annotations" / path.parent.name / path.with_suffix(".png").name
    frame = cv2.imread(str(VIL / path))
    if frame is None:
        raise ValueError(f"unreadable image {path}")
    height, width = frame.shape[:2]
    annotation_path = VIL / "Json" / path.parent.name / (path.name + ".json")
    source = json.loads(annotation_path.read_text())
    if source["info"]["image_path"] != str(path.relative_to("JPEGImages")):
        raise ValueError(f"mismatched annotation path {annotation_path}")
    # Use original-resolution masks: native JSON dimensions can differ from the JPEG.
    with Image.open(mask_path) as mask:
        if mask.mode != "P" or mask.size != (width, height):
            raise ValueError(f"invalid instance mask {mask_path}")
        ys = list(range(0, height, max(1, round(height / 72))))
        bands = np.asarray(mask)[ys]
    lanes, ids = [], []
    for instance in np.unique(bands):
        if instance in (0, 255):
            continue
        xs = []
        for band in bands:
            positions = np.flatnonzero(band == instance)
            if positions.size and positions[-1] - positions[0] + 1 == positions.size:
                xs.append(int((positions[0] + positions[-1]) // 2))
            else:
                xs.append(-2)
        if sum(x >= 0 for x in xs) >= 2:
            lanes.append(xs)
            ids.append(int(instance))
    return {
        "dataset": "vil100",
        "raw_file": str((VIL / path).relative_to(SAMPLES)),
        "mask_file": str(mask_path.relative_to(SAMPLES)),
        "width": width,
        "height": height,
        "video": path.parent.name,
        "road": road_id(path),
        "h_samples": ys,
        "lanes": lanes,
        "lane_ids": ids,
        "annotation_file": str(annotation_path.relative_to(SAMPLES)),
    }, hashlib.sha256(frame).hexdigest()


def tusimple_splits():
    root = SAMPLES / "tusimple"
    frozen = json.loads(Path("data/splits/tusimple_resnet18.json").read_text())["splits"]
    fixed = {path: split for split, info in frozen.items() for path in info["files"]}
    rows = [json.loads(line) for name in TRAIN for line in (root / name).read_text().splitlines()]
    partitions = split_train([row for row in rows if row["raw_file"] not in fixed])
    for row in rows:
        if row["raw_file"] in fixed:
            partitions[fixed[row["raw_file"]]].append(row)
    partitions["test"] = [
        json.loads(line) for line in (root / "test_label.json").read_text().splitlines()
    ]
    clip_ids = [Path(r["raw_file"]).parent for records in partitions.values() for r in records]
    if len(clip_ids) != len(set(clip_ids)) or len(clip_ids) != 6408:
        raise ValueError("unexpected or duplicate TuSimple clips")
    for records in partitions.values():
        records.sort(key=lambda r: r["raw_file"])
        for r in records:
            r["pilot_split"] = fixed.get(r["raw_file"])
    return partitions


def tusimple_row(r):
    rel = Path("tusimple") / r["raw_file"]
    frame = cv2.imread(str(SAMPLES / rel))
    if frame is None or frame.shape[:2] != (720, 1280):
        raise ValueError(f"invalid TuSimple frame {rel}")
    if any(len(xs) != len(r["h_samples"]) for xs in r["lanes"]):
        raise ValueError(f"invalid TuSimple coordinates for {rel}")
    return dict(
        r, dataset="tusimple", raw_file=str(rel), width=1280, height=720, video=str(rel.parent)
    ), hashlib.sha256(frame).hexdigest()


def main():
    paths = {}
    for source, size in (("train", 8000), ("test", 2000)):
        items = [
            Path(line.strip().lstrip("/"))
            for line in (VIL / "data" / f"{source}.txt").read_text().splitlines()
        ]
        if len(items) != size or len(set(items)) != size:
            raise ValueError(f"invalid upstream {source} list")
        paths[source] = sorted(items)
    test_roads = {road_id(path) for path in paths["test"]}
    if VAL_ROADS & test_roads or set(paths["train"]) & set(paths["test"]):
        raise ValueError("conflicting source partitions")
    buckets = defaultdict(list)
    buckets["test"] = paths["test"]
    for path in paths["train"]:
        road = road_id(path)
        if road in test_roads:
            buckets["excluded"].append(path)
        else:
            buckets["val" if road in VAL_ROADS else "train"].append(path)

    report = {"vil100": {}, "combined": {}, "excluded_vil100_frames": len(buckets["excluded"])}
    tusimple = tusimple_splits()
    report["tusimple"] = {split: len(rows) for split, rows in tusimple.items()}
    manifests = {}
    owners = {}
    timestamps = {}
    omitted = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        # Official test examples take precedence over validation and training aliases.
        for split in reversed(SPLITS):
            rows = list(pool.map(tusimple_row, tusimple[split]))
            rows.extend(pool.map(vil_row, buckets[split]))
            empty = 0
            kept = []
            for r, digest in rows:
                stamp = Path(r["video"]).name.split("_")[0]
                has_stamp = r["dataset"] == "tusimple" and stamp.isdigit() and len(stamp) == 19
                reason = None
                if digest in owners and owners[digest][0] != split:
                    reason = ("identical_pixels", owners[digest])
                elif has_stamp and stamp in timestamps and timestamps[stamp][0] != split:
                    reason = ("same_timestamp", timestamps[stamp])
                if reason:
                    omitted.append(
                        {
                            "path": r["raw_file"],
                            "split": split,
                            "reason": reason[0],
                            "retained": reason[1],
                        }
                    )
                    continue
                owners[digest] = (split, r["raw_file"])
                if has_stamp:
                    timestamps[stamp] = (split, r["raw_file"])
                kept.append((r, digest))
                if r["dataset"] == "vil100" and not r["lanes"]:
                    empty += 1
            rows = kept
            report["tusimple"][split] = sum(r["dataset"] == "tusimple" for r, _ in rows)
            manifests[split] = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r, _ in rows)
            report["combined"][split] = {
                "frames": len(rows),
                "sha256": hashlib.sha256(manifests[split].encode()).hexdigest(),
            }
            report["vil100"][split] = {
                "roads": sorted({road_id(p) for p in buckets[split]}),
                "videos": len({p.parent for p in buckets[split]}),
                "frames": len(buckets[split]),
                "empty_sampled_lane_sets": empty,
            }
    report["excluded_cross_split_aliases"] = omitted
    OUT.mkdir(parents=True, exist_ok=True)
    for split, manifest in manifests.items():
        (OUT / f"{split}.jsonl").write_text(manifest)
    (OUT / "excluded_vil100.txt").write_text("".join(f"{p}\n" for p in buckets["excluded"]))
    report["excluded_by_road"] = dict(
        sorted(Counter(road_id(p) for p in buckets["excluded"]).items())
    )
    Path("data/splits/resnet18_multisource.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["combined"], indent=2))


if __name__ == "__main__":
    main()
