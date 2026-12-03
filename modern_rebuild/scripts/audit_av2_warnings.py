"""Run a frozen external-domain LDW audit with independent HD map and pose references."""

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import median

import cv2
import numpy as np
import torch
from evaluate_warning_replay import match
from pyarrow import feather
from shapely.geometry import LineString, Point, Polygon
from shapely.strtree import STRtree

from ldw_modern.lane_heatmap import LaneHeatmap, strips
from ldw_modern.proximity_warning import Policy, ProximityWarning, observations

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "data/experiments"


class RoadMap:
    def __init__(self, path):
        self.city = path.name.split("____")[1].split("_")[0]
        polygons = []
        self.lanes = []
        self.marked_neighbors = {}
        for lane in json.loads(path.read_text())["lane_segments"].values():
            if lane["lane_type"] != "VEHICLE":
                continue
            sides = []
            for side in ("left", "right"):
                a = np.array([[p["x"], p["y"], p["z"]] for p in lane[side + "_lane_boundary"]])
                sides.append(
                    (
                        LineString(a[:, :2]),
                        a,
                        lane[side + "_lane_mark_type"] not in ("NONE", "UNKNOWN"),
                    )
                )
            poly = Polygon(np.concatenate([sides[0][1][:, :2], sides[1][1][::-1, :2]]))
            if poly.is_empty or not poly.is_valid:
                continue
            polygons.append(poly)
            lane_id = lane["id"]
            self.lanes.append((lane["is_intersection"], sides, lane_id))
            self.marked_neighbors[lane_id] = {
                lane[side + "_neighbor_id"]
                for idx, side in enumerate(("left", "right"))
                if sides[idx][2] and lane[side + "_neighbor_id"] is not None
            }
        self.tree = STRtree(polygons)

    def classify(self, xyz, heading):
        point = Point(*xyz[:2])
        candidates = []
        for idx in self.tree.query(point, predicate="covered_by"):
            intersection, sides, lane_id = self.lanes[idx]
            distances = []
            for line, pts, paint in sides:
                s = line.project(point)
                a = np.array(line.interpolate(max(0, s - 0.5)).coords[0])
                b = np.array(line.interpolate(min(line.length, s + 0.5)).coords[0])
                tangent = b - a
                nearest = np.argmin(np.sum((pts[:, :2] - xyz[:2]) ** 2, axis=1))
                if abs(pts[nearest, 2] - xyz[2]) > 2 or np.dot(tangent, heading) < math.cos(
                    math.pi / 4
                ) * max(np.linalg.norm(tangent), 1e-8):
                    break
                distances.append((line.distance(point), paint))
            if len(distances) == 2:
                candidates.append((intersection, distances, lane_id))
        if len(candidates) != 1:
            return None, "ambiguous_or_unmapped", None
        intersection, distances, lane_id = candidates[0]
        if intersection:
            return None, "intersection", None
        if any(painted and dist <= 0.90 for dist, painted in distances):
            return True, "near", lane_id
        if all(painted for _, painted in distances):
            return False, "clear", lane_id
        return None, "incomplete_markings", lane_id


def references(folder, stamps):
    road = RoadMap(next(folder.glob("log_map_archive*.json")))
    poses = feather.read_table(folder / "city_SE3_egovehicle.feather").to_pydict()
    times = np.array(poses["timestamp_ns"])
    order = np.argsort(times)
    times = times[order]
    xyz = np.column_stack([poses[key] for key in ("tx_m", "ty_m", "tz_m")])[order]
    q = np.column_stack([poses[key] for key in ("qw", "qx", "qy", "qz")])[order]
    result = []
    for t in stamps:
        idx = int(np.argmin(np.abs(times - t)))
        lo = np.searchsorted(times, t - 200_000_000)
        hi = np.searchsorted(times, t + 200_000_000, side="right") - 1
        if abs(times[idx] - t) > 20_000_000 or hi <= lo:
            result.append((None, "no_pose", None))
            continue
        speed = np.linalg.norm(xyz[hi, :2] - xyz[lo, :2]) / ((times[hi] - times[lo]) * 1e-9)
        if speed < 2:
            result.append((None, "low_speed", None))
            continue
        w, x, y, z = q[idx]
        heading = np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z)])
        result.append(road.classify(xyz[idx], heading / np.linalg.norm(heading)))
    crossings = map_crossings(stamps, result, road.marked_neighbors)
    return road.city, [(label, reason) for label, reason, _ in result], crossings


def map_crossings(stamps, records, neighbors):
    """Require sustained occupancy of reciprocal lateral neighbors across a painted line."""
    crossings = []
    for j in range(3, len(stamps) - 2):
        prev, cur = records[j - 1], records[j]
        if prev[0] is not True or cur[0] is not True or prev[2] == cur[2]:
            continue
        old, new = prev[2], cur[2]
        if new not in neighbors[old] or old not in neighbors[new]:
            continue
        window = records[j - 3 : j + 3]
        if [r[2] for r in window] != [old] * 3 + [new] * 3:
            continue
        if max(np.diff(stamps[j - 3 : j + 3])) <= 150_000_000:
            crossings.append(stamps[j])
    return crossings


def extract(cache, partition):
    weights = EXPERIMENTS / "heatmap_five/3.pt"
    old = json.loads(gzip.decompress((EXPERIMENTS / "warning_replay/traces.json.gz").read_bytes()))
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    if digest != old["weights_sha256"]:
        raise ValueError("Weights differ from the frozen VIL100 experiment")
    model = LaneHeatmap().eval()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["model"])
    torch.set_num_threads(2)
    folders = sorted(p.parent for p in cache.glob("*/manifest.json"))
    expected = 700 if partition == "train" else 150
    if len(folders) != expected:
        raise ValueError(f"Expected {expected} {partition} logs, found {len(folders)}")
    clips = []
    for folder in folders:
        keys = json.loads((folder / "manifest.json").read_text())
        stamps = [int(Path(k).stem) for k in keys]
        if not keys or not all(
            k.startswith(f"datasets/av2/sensor/{partition}/{folder.name}/") for k in keys
        ):
            raise ValueError(f"Source split mismatch: {folder}")
        city, refs, crossings = references(folder, stamps)
        n = max((i + 1 for i, (ref, _) in enumerate(refs) if ref is not None), default=0)
        frames = []
        scored_hashes = []
        for pos in range(0, n, 48):
            batch = stamps[pos : min(pos + 48, n)]
            imgs = [cv2.imread(str(folder / f"{t}.png")) for t in batch]
            if any(a is None or a.shape != (128, 192, 3) for a in imgs):
                raise ValueError(f"Incomplete input cache for {folder.name}")
            with torch.inference_mode():
                pred = model.decode(model(torch.stack([strips(a) for a in imgs])))
            for j, (t, vec) in enumerate(zip(batch, pred, strict=True)):
                label, reason = refs[pos + j]
                frames.append([t, label, reason, observations(vec)])
                if label is not None:
                    scored_hashes.append(hashlib.sha256(imgs[j]).hexdigest())
        for t, (label, reason) in zip(stamps[n:], refs[n:], strict=True):
            assert label is None
            frames.append([t, None, reason, None])
        clips.append(
            {
                "log": folder.name,
                "split": partition,
                "city": city,
                "frames": frames,
                "scored_input_sha256": scored_hashes,
                "map_crossings": crossings,
            }
        )
    return {"weights_sha256": digest, "clips": clips}


def evaluate(clips, policy):
    counts = Counter()
    reasons = Counter()
    delays = []
    for clip in clips:
        gate = ProximityWarning(policy)
        previous = None
        states = []
        crossed = set(clip.get("map_crossings", []))
        for stamp, label, reason, obs in clip["frames"]:
            if previous is not None and stamp - previous > 150_000_000:
                gate = ProximityWarning(policy)
                states.append((None, None))
            pred = gate.update(obs) if obs is not None else None
            if stamp in crossed and label is True:
                counts["map_crossings"] += 1
                counts["active_at_crossing"] += int(pred is True)
            reasons[reason] += 1
            counts["samples"] += 1
            if label is not None:
                counts["scored"] += 1
                counts["abstentions"] += int(pred is None)
            if label is False:
                counts["negative_samples"] += 1
                counts["negative_abstentions"] += int(pred is None)
                counts["negative_alarm_samples"] += int(pred is True)
                # Count all active intervals on negative samples as a sensitivity check,
                # including those already active when a scored window begins.
                if pred is True and (not states or states[-1] != (False, True)):
                    counts["negative_active_runs"] += 1
                if states and states[-1] == (False, False) and pred is True:
                    counts["confirmed_false_onsets"] += 1
            states.append((label, pred))
            previous = stamp
        for known, group in groupby(states, key=lambda row: row[0] is not None):
            if known:
                run = list(group)
                n, fp, ds = match([s[0] for s in run], [s[1] is True for s in run])
                counts["events"] += n
                counts["unmatched"] += fp
                delays.extend(ds)
    negative = counts["negative_samples"]
    return {
        "logs": len(clips),
        "sampled_seconds": counts["samples"] / 10,
        "scored_seconds": counts["scored"] / 10,
        "negative_seconds": negative / 10,
        "confirmed_false_onsets": counts["confirmed_false_onsets"],
        "false_onsets_per_negative_hour": round(
            36000 * counts["confirmed_false_onsets"] / negative, 2
        )
        if negative
        else None,
        "unmatched_episodes": counts["unmatched"],
        "negative_alarm_seconds": counts["negative_alarm_samples"] / 10,
        "negative_active_runs_including_carry_in": counts["negative_active_runs"],
        "negative_abstention_seconds": counts["negative_abstentions"] / 10,
        "scored_abstention_seconds": counts["abstentions"] / 10,
        "hits": len(delays),
        "events": counts["events"],
        "misses": counts["events"] - len(delays),
        "median_matched_delay_seconds": median(delays) / 10 if delays else None,
        "map_crossings": counts["map_crossings"],
        "active_at_crossing": counts["active_at_crossing"],
        "sample_categories": dict(reasons),
    }


def summarize(data):
    selected = Policy(
        **json.loads((EXPERIMENTS / "warning_replay/report.json").read_text())["selected"]
    )
    if selected != Policy(0.5, 0.12, 3, 0.005):
        raise ValueError("Policy changed since original audit")

    def compare(clips):
        return {"immediate": evaluate(clips, Policy()), "selected": evaluate(clips, selected)}

    cities = defaultdict(list)
    for clip in data["clips"]:
        cities[clip["city"]].append(clip)
    logs = {c["log"]: compare([c]) for c in data["clips"]}
    delta = np.array(
        [
            v["selected"]["confirmed_false_onsets"] - v["immediate"]["confirmed_false_onsets"]
            for v in logs.values()
        ]
    )
    exposures = np.array([v["immediate"]["negative_seconds"] for v in logs.values()])
    rng = np.random.default_rng(20261203)
    choices = rng.integers(0, len(logs), size=(4000, len(logs)))

    def interval(numerators, denominators, scale):
        totals = denominators[choices].sum(axis=1)
        good = totals > 0
        if not good.any():
            return None
        values = scale * numerators[choices].sum(axis=1)[good] / totals[good]
        return np.quantile(values, [0.025, 0.975]).round(2).tolist()

    events = np.array([v["immediate"]["events"] for v in logs.values()])
    hits_delta = np.array([v["selected"]["hits"] - v["immediate"]["hits"] for v in logs.values()])
    return {
        "paired_log_bootstrap_rate_change_95pct": interval(delta, exposures, 3600),
        "paired_log_bootstrap_recall_change_pp_95pct": interval(hits_delta, events, 100),
        "overall": compare(data["clips"]),
        "by_source_split": {
            part: compare([c for c in data["clips"] if c["split"] == part])
            for part in sorted({c["split"] for c in data["clips"]})
        },
        "by_city": {k: compare(v) for k, v in sorted(cities.items())},
        "logs_with_negative_exposure": sum(
            v["selected"]["negative_seconds"] > 0 for v in logs.values()
        ),
        "log_comparison": {
            "fewer": int((delta < 0).sum()),
            "equal": int((delta == 0).sum()),
            "more": int((delta > 0).sum()),
        },
        "by_log": logs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Regenerate all traces from downloaded inputs")
    parser.add_argument("--partition", choices=("train", "val", "test"))
    parser.add_argument("--out", type=Path, default=EXPERIMENTS / "warning_external")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.cache:
        if not args.partition:
            parser.error("--cache requires --partition")
        data = extract(args.cache, args.partition)
        target = args.out / f"av2-{args.partition}-traces.json.gz"
        target.write_bytes(gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0))
        return
    clips = []
    hashes = set()
    for part in ("val", "train", "test"):
        data = json.loads(gzip.decompress((args.out / f"av2-{part}-traces.json.gz").read_bytes()))
        if any(c["split"] != part for c in data["clips"]):
            raise ValueError(part)
        clips.extend(data["clips"])
        hashes.add(data["weights_sha256"])
    if len(hashes) != 1 or len({c["log"] for c in clips}) != 1000 or len(clips) != 1000:
        raise ValueError("Incomplete or overlapping corpus")
    # Exclude repeated decoded inputs from scored exposure, preserving causal history.
    # First occurrence wins in a fixed source order before either policy is evaluated.
    seen = set()
    duplicates = 0
    for c in clips:
        fingerprints = iter(c["scored_input_sha256"])
        for fr in c["frames"]:
            if fr[1] is None:
                continue
            fingerprint = next(fingerprints)
            if fingerprint in seen:
                fr[1:3] = [None, "duplicate_input"]
                duplicates += 1
            seen.add(fingerprint)
        if next(fingerprints, None) is not None:
            raise ValueError("Unaligned image fingerprints")
    report = summarize({"clips": clips})
    report["excluded_exact_duplicate_scored_inputs"] = duplicates
    (args.out / "av2-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["overall"], indent=2))


if __name__ == "__main__":
    main()
