"""Download a fixed pilot subset, preserving the upstream train/test assignment."""

import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATA = Path("data/samples/tusimple")
REVISION = "3ab1eb751e3036a83b1e40c33a1da7e77b240c84"
BASE = f"https://huggingface.co/datasets/dotblue/TuSimple/resolve/{REVISION}"
TRAIN = ["label_data_0313.json", "label_data_0531.json", "label_data_0601.json"]


def fetch(name):
    dest = DATA / name
    if dest.exists() and dest.stat().st_size:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".part")
    subprocess.run(["curl", "-fsSL", "--retry", "3", f"{BASE}/{name}", "-o", str(temp)], check=True)
    temp.replace(dest)
    return dest


def main():
    selected = {}
    available = set()
    for folder in ("0313-1", "0313-2", "0530", "0531", "0601"):
        url = f"https://huggingface.co/api/datasets/dotblue/TuSimple/tree/{REVISION}/clips/{folder}?limit=1000"
        entries = json.loads(subprocess.check_output(["curl", "-fsSL", "--retry", "3", url]))
        available.update(
            entry["path"] + "/20.jpg" for entry in entries if entry["type"] == "directory"
        )
    for split, names, count in [("train", TRAIN, 256), ("test", ["test_label.json"], 64)]:
        rows = [json.loads(line) for name in names for line in fetch(name).read_text().splitlines()]
        rows = [r for r in rows if r["raw_file"] in available]
        if len(rows) < count:
            raise ValueError(f"insufficient matched clips for {split}: {len(rows)}")
        selected[split] = sorted(
            rows, key=lambda r: hashlib.sha256(r["raw_file"].encode()).digest()
        )[:count]
    paths = [r["raw_file"] for rows in selected.values() for r in rows]
    if len({Path(p).parent for p in paths}) != len(paths):
        raise ValueError("repeated clip in pilot")
    with ThreadPoolExecutor(max_workers=10) as pool:
        list(pool.map(fetch, paths))
    (DATA / "pilot.json").write_text(json.dumps(selected))


if __name__ == "__main__":
    main()
