"""Select policies on validation clips, then compare once on separate test roads."""

import gzip
import json
from dataclasses import asdict, replace
from itertools import groupby
from pathlib import Path
from statistics import median

from ldw_modern.proximity_warning import REFERENCE_DISTANCE, Policy, ProximityWarning

ROOT = Path(__file__).resolve().parents[1] / "data/experiments/warning_replay"


def reference(xs):
    valid = [x for x in xs if x is not None]
    if any(abs(x - 0.5) <= REFERENCE_DISTANCE for x in valid):
        return True
    return False if len(valid) == 2 else None


def spans(flags):
    offset = 0
    for value, group in groupby(flags):
        end = offset + sum(1 for _ in group)
        if value:
            yield offset, end
        offset = end


def match(truth, alarms):
    """Within a continuously annotated run, one onset per overlapping event.

    An onset can anticipate the annotated interval by up to two 10 Hz samples.
    Intervals touching an annotation boundary are clipped to the available run.
    """
    events = list(spans(truth))
    used = set()
    delays = []
    false = 0
    for start, end in spans(alarms):
        hit = next(
            (
                i
                for i, (lo, hi) in enumerate(events)
                if i not in used and lo - 2 <= start < hi and end > lo
            ),
            None,
        )
        if hit is None:
            false += 1
        else:
            used.add(hit)
            delays.append(start - events[hit][0])
    return len(events), false, delays


def score(clips, policy, reviewed=None):
    total = labeled = unknown = hits = false = events = false_frames = 0
    delays = []
    for clip in clips:
        detector = ProximityWarning(policy or Policy())
        states = []
        for index, xs, obs, legacy in clip["frames"]:
            pred = detector.update(obs) if policy is not None else legacy
            label = reference(xs) if reviewed is None else reviewed[clip["video"]][str(index)]
            states.append((label, pred))
        total += len(states)
        for valid, group in groupby(states, key=lambda pair: pair[0] is not None):
            run = list(group)
            if not valid:
                continue
            labeled += len(run)
            unknown += sum(pred is None for _, pred in run)
            false_frames += sum(not gt and pred is True for gt, pred in run)
            # Clip to annotated exposure. Both paths are re-entered at its first sample.
            n, fp, ds = match([gt for gt, _ in run], [pred is True for _, pred in run])
            events += n
            false += fp
            hits += len(ds)
            delays.extend(ds)
    return {
        "clips": len(clips),
        "total_frames": total,
        "scored_frames": labeled,
        "unlabeled_frames": total - labeled,
        "unknown_scored_frames": unknown,
        "events": events,
        "hits": hits,
        "missed": events - hits,
        "false_episodes": false,
        "false_alarm_seconds": false_frames / 10,
        "scored_seconds": labeled / 10,
        "median_onset_seconds": median(delays) / 10 if delays else None,
        "false_per_scored_hour": round(false * 36000 / labeled, 2) if labeled else None,
    }


def better(a, b):
    return (
        a["hits"] >= b["hits"]
        and a["false_episodes"] <= b["false_episodes"]
        and a["false_alarm_seconds"] <= b["false_alarm_seconds"]
        and (a["hits"], a["false_episodes"], a["false_alarm_seconds"])
        != (b["hits"], b["false_episodes"], b["false_alarm_seconds"])
    )


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviewed", type=Path, help="Per-clip frame labels: true, false or null")
    parser.add_argument("--output", type=Path, help="Destination for a separate evaluation")
    args = parser.parse_args()
    if args.reviewed and not args.output:
        parser.error("--reviewed needs a separate --output")
    if args.reviewed and args.output.resolve() == (ROOT / "report.json").resolve():
        parser.error("use a separate output for reviewed labels")
    reviewed = json.loads(args.reviewed.read_text()) if args.reviewed else None
    data = json.loads(gzip.decompress((ROOT / "traces.json.gz").read_bytes()))
    if reviewed is not None:
        for clip in data["clips"]:
            labels = reviewed[clip["video"]]
            if set(labels) != {str(frame[0]) for frame in clip["frames"]}:
                raise ValueError(f"Incomplete frame alignment for {clip['video']}")
            if any(x is not None and type(x) is not bool for x in labels.values()):
                raise ValueError("Reviewed labels must be boolean or null")
    assert data["sample_hz"] == 10
    val = [c for c in data["clips"] if c["split"] == "val"]
    test = [c for c in data["clips"] if c["split"] == "test"]
    assert val and test and {c["road"] for c in val}.isdisjoint(c["road"] for c in test)
    incumbent = Policy()
    baseline = score(val, incumbent, reviewed)
    best = baseline
    rounds = []
    # Predeclared families; each challenger starts at the last accepted policy.
    for name, variants in [
        ("confidence", [{"confidence": v} for v in (0.60, 0.68, 0.75)]),
        ("persistence", [{"confirm": v} for v in (2, 3, 4)]),
        ("entry distance", [{"enter": v} for v in (0.10, 0.11, 0.13, 0.14)]),
        ("release hysteresis", [{"release_margin": v} for v in (0.005, 0.01, 0.02)]),
        (
            "joint refinement",
            [{"enter": v, "confirm": n} for v in (0.105, 0.115, 0.125, 0.135) for n in (1, 2, 3)],
        ),
    ]:
        parent = incumbent
        results = []
        for changes in variants:
            candidate = replace(parent, **changes)
            metrics = score(val, candidate, reviewed)
            results.append({"policy": asdict(candidate), "metrics": metrics})
        eligible = [r for r in results if better(r["metrics"], best)]
        if eligible:
            picked = min(
                eligible,
                key=lambda r: (
                    -r["metrics"]["hits"],
                    r["metrics"]["false_episodes"],
                    r["metrics"]["false_alarm_seconds"],
                    r["metrics"]["unknown_scored_frames"],
                ),
            )
            incumbent = Policy(**picked["policy"])
            best = picked["metrics"]
        rounds.append(
            {
                "family": name,
                "accepted": bool(eligible),
                "parent": asdict(parent),
                "incumbent": asdict(incumbent),
                "validation": best,
                "candidates": results,
            }
        )
    report = {
        "validation_baseline": baseline,
        "rounds": rounds,
        "selected": asdict(incumbent),
        "test": {
            name: score(test, model, reviewed)
            for name, model in [
                ("legacy", None),
                ("untuned_heatmap", Policy()),
                ("selected", incumbent),
            ]
        },
    }
    report["reference"] = "reviewed" if reviewed is not None else "marking proximity proxy"
    report["test_by_clip"] = {
        c["video"]: {
            name: score([c], pol, reviewed)
            for name, pol in [("untuned", Policy()), ("selected", incumbent)]
        }
        for c in test
    }
    (args.output or ROOT / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "baseline": baseline,
                "rounds": [
                    (
                        r["family"],
                        r["accepted"],
                        r["validation"]["hits"],
                        r["validation"]["false_episodes"],
                    )
                    for r in rounds
                ],
                "test": report["test"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
