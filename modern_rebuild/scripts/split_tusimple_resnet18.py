"""Build labeled ResNet-18 manifests for the pinned, locally downloaded TuSimple pilot."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
from prepare_tusimple_pilot import DATA, REVISION, TRAIN

OUT = DATA / "resnet18"
INDEX = Path("data/splits/tusimple_resnet18.json")
SEED = "resnet18-v1"


def clip_id(row):
    return Path(row["raw_file"]).parent.as_posix()


def split_train(rows):
    # Reserve about one in five clips from each source folder for validation.
    groups = defaultdict(set)
    for row in rows:
        clip = clip_id(row)
        groups[Path(clip).parent.as_posix()].add(clip)
    validation = set()
    for clips in groups.values():
        ordered = sorted(clips, key=lambda clip: hashlib.sha256(f"{SEED}/{clip}".encode()).digest())
        validation.update(ordered[: round(len(ordered) / 5)])
    return {
        "train": [r for r in rows if clip_id(r) not in validation],
        "val": [r for r in rows if clip_id(r) in validation],
    }


def labels(names):
    return {
        r["raw_file"]: r
        for name in names
        for line in (DATA / name).read_text().splitlines()
        if (r := json.loads(line))
    }


def main():
    pilot = json.loads((DATA / "pilot.json").read_text())
    splits = split_train(pilot["train"])
    splits["test"] = pilot["test"]
    train_labels, test_labels = labels(TRAIN), labels(["test_label.json"])
    if train_labels.keys() & test_labels.keys():
        raise ValueError("official label files share image paths")
    clips, pixels, paths = {}, {}, set()
    index = {"source_revision": REVISION, "split_seed": SEED, "splits": {}}
    manifests = {}
    for split, rows in splits.items():
        official = test_labels if split == "test" else train_labels
        ordered = sorted(rows, key=lambda r: r["raw_file"])
        for row in ordered:
            path = row["raw_file"]
            if path in paths or official.get(path) != row:
                raise ValueError(f"duplicate or inconsistent label: {path}")
            if (
                not row["h_samples"]
                or not row["lanes"]
                or any(len(lane) != len(row["h_samples"]) for lane in row["lanes"])
            ):
                raise ValueError(f"invalid lane coordinates: {path}")
            paths.add(path)
            frame = cv2.imread(str(DATA / path))
            if frame is None or frame.shape != (720, 1280, 3):
                raise ValueError(f"invalid image: {path}")
            digest = hashlib.sha256(frame).hexdigest()
            if (
                pixels.setdefault(digest, split) != split
                or clips.setdefault(clip_id(row), split) != split
            ):
                raise ValueError(f"clip or identical pixels shared across splits: {path}")
        manifests[split] = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in ordered)
        index["splits"][split] = {
            "images": len(rows),
            "clips": len({clip_id(r) for r in rows}),
            "source_folders": dict(
                sorted(Counter(Path(clip_id(r)).parent.name for r in rows).items())
            ),
            "manifest_sha256": hashlib.sha256(manifests[split].encode()).hexdigest(),
            "files": [r["raw_file"] for r in ordered],
        }
    OUT.mkdir(parents=True, exist_ok=True)
    for split, contents in manifests.items():
        (OUT / f"{split}.jsonl").write_text(contents)
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    INDEX.write_text(json.dumps(index, indent=2) + "\n")
    print({name: data["images"] for name, data in index["splits"].items()})


if __name__ == "__main__":
    main()
