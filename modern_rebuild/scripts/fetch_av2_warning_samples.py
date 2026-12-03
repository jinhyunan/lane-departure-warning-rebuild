"""Prepare front-camera inputs and map metadata from public AV2 Sensor log partitions."""

import argparse
import concurrent.futures as cf
import json
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import requests

BUCKET = "https://s3.amazonaws.com/argoverse"
PREFIX = "datasets/av2/sensor/"
local = threading.local()


def get(url, params=None):
    if not hasattr(local, "session"):
        local.session = requests.Session()
    for attempt in range(5):
        try:
            response = local.session.get(url, params=params, timeout=(10, 45))
            response.raise_for_status()
            return response.content
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def listing(prefix, directories=False):
    params = {"list-type": "2", "prefix": prefix, "delimiter": "/"}
    root = ET.fromstring(get(BUCKET, params))
    if root.findtext("{*}IsTruncated") != "false":
        raise ValueError(f"Incomplete object listing: {prefix}")
    return [
        node.text
        for node in root.findall(
            "{*}CommonPrefixes/{*}Prefix" if directories else "{*}Contents/{*}Key"
        )
    ]


def prepare_log(dest, prefix):
    folder = dest / prefix.rstrip("/").split("/")[-1]
    folder.mkdir(exist_ok=True)
    if (folder / "manifest.json").exists():
        return folder
    camera = listing(prefix + "sensors/cameras/ring_front_center/")
    keys = sorted((k for k in camera if k.endswith(".jpg")), key=lambda k: int(Path(k).stem))
    # The ring camera runs at 20 Hz. Select the closest observation to each 100 ms tick.
    stamps = np.array([int(Path(k).stem) for k in keys], dtype=np.int64)
    ticks = np.arange(stamps[0], stamps[-1] + 1, 100_000_000, dtype=np.int64)
    selected = []
    for tick in ticks:
        index = int(np.argmin(np.abs(stamps - tick)))
        if abs(int(stamps[index] - tick)) <= 20_000_000:
            selected.append(keys[index])
    assert len(selected) == len(set(selected))
    meta = [k for k in listing(prefix + "map/") if "log_map_archive" in k]
    if len(meta) != 1:
        raise ValueError(prefix)
    for key in [meta[0], prefix + "city_SE3_egovehicle.feather"]:
        target = folder / Path(key).name
        target.write_bytes(get(BUCKET + "/" + key))
    (folder / "manifest.json").write_text(json.dumps(selected))
    return folder


def image_job(item):
    folder, key = item
    target = folder / (Path(key).stem + ".png")
    if target.exists():
        return
    raw = np.frombuffer(get(BUCKET + "/" + key), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(key)
    h, w = img.shape[:2]
    # Fixed central 16:9 window on the portrait camera; never pick a crop from predictions.
    crop_h = min(h, round(w * 9 / 16))
    top = (h - crop_h) // 2
    small = cv2.resize(img[top : top + crop_h], (192, 128), interpolation=cv2.INTER_AREA)
    temp = target.with_suffix(".tmp.png")
    if not cv2.imwrite(str(temp), small):
        raise OSError(temp)
    temp.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--workers", type=int, default=36)
    parser.add_argument("--split", choices=("val", "train", "test"), default="val")
    parser.add_argument(
        "--scorable-prefix",
        action="store_true",
        help="Only fetch up to the last scorable frame; labels and gating stay unchanged",
    )
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    prefixes = sorted(listing(PREFIX + args.split + "/", directories=True))
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        folders = list(pool.map(lambda prefix: prepare_log(args.cache, prefix), prefixes))
        jobs = []
        for folder in folders:
            keys = json.loads((folder / "manifest.json").read_text())
            if args.scorable_prefix:
                from audit_av2_warnings import references

                stamps = [int(Path(k).stem) for k in keys]
                _, labels, _ = references(folder, stamps)
                cutoff = max(
                    (j + 1 for j, (ref, _) in enumerate(labels) if ref is not None), default=0
                )
                keys = keys[:cutoff]
            jobs.extend((folder, key) for key in keys)
        print(f"{len(folders)} logs, {len(jobs)} samples", flush=True)
        for i, _ in enumerate(pool.map(image_job, jobs), 1):
            if i % 1000 == 0:
                print(f"{i}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
