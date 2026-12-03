"""Train A/C on causal lane features and compare A/B/C on the same VIL-100 windows."""

import argparse
import copy
import hashlib
import itertools
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import torch
from torch.nn import functional as F
from train_tusimple_pilot import x_at

from ldw_modern.front_camera import (
    HEIGHTS,
    RECT,
    N,
    SingleFrame,
    Temporal,
    cover,
    encoder,
    normalize,
    preprocess,
    track,
)

ROOT = Path("data/samples")
OUT = Path("outputs/front_camera")
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def targets(row):
    ys, lanes = row["h_samples"], row["lanes"]
    w, h = row["width"], row["height"]
    occluded = set()
    if row["dataset"] == "vil100":
        by_id = dict(zip(row["lane_ids"], lanes, strict=True))
        sides = [by_id.get(i) for i in (1, 2)]
        native = json.loads((ROOT / row["annotation_file"]).read_text())
        occluded = {l["lane_id"] for l in native["annotations"]["lane"] if l["occlusion"] == 1}
    else:
        candidates = [(x_at(ys, lane, 0.82 * h), lane) for lane in lanes]
        sides = []
        for left in (True, False):
            visible = [
                (abs(x - w / 2), lane)
                for x, lane in candidates
                if x is not None and (x < w / 2) == left
            ]
            sides.append(min(visible, key=lambda p: p[0])[1] if visible else None)
    coords, flags = [], []
    for side, lane in enumerate(sides, 1):
        for ratio in HEIGHTS:
            x = x_at(ys, lane, ratio * h) if lane is not None else None
            coords.append(-1 if x is None else x / w)
            flags.append(side in occluded)
    return torch.tensor(coords, dtype=torch.float32), torch.tensor(flags)


def read_row(row):
    path = ROOT / row["raw_file"]
    frame = cv2.imread(str(path))
    if frame is None:
        raise ValueError(f"missing image {path}")
    return preprocess(frame), *targets(row)


@torch.no_grad()
def features(rows, backbone):
    clean, masked, labels, occ = [], [], [], []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i in range(0, len(rows), 32):
            batch, y, o = zip(*pool.map(read_row, rows[i : i + 32]), strict=True)
            images = torch.stack(batch).to(DEVICE)
            encoded = backbone(normalize(torch.cat([images, cover(images)]))).cpu().half()
            a, b = encoded.chunk(2)
            clean.append(a)
            masked.append(b)
            labels.extend(y)
            occ.extend(o)
    return torch.cat(clean), torch.cat(masked), torch.stack(labels), torch.stack(occ)


def windows(rows):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        if r["dataset"] == "vil100":
            groups[r["video"]].append((int(Path(r["raw_file"]).stem), i))
    result = []
    for group in groups.values():
        group.sort()
        for end in range(3, len(group)):
            window = group[end - 3 : end + 1]
            if all(b[0] - a[0] == 3 for a, b in itertools.pairwise(window)):
                result.append([i for _, i in window])
    return torch.tensor(result)


def objective(logits, y):
    x, presence = logits.chunk(2, dim=1)
    valid = y >= 0
    loss = F.smooth_l1_loss(x.sigmoid(), y.clamp_min(0), reduction="none", beta=0.025)
    return (loss * valid).sum() / valid.sum().clamp_min(
        1
    ) + 0.15 * F.binary_cross_entropy_with_logits(presence, valid.float())


def inputs(data, index, masked):
    clean, covered = data[:2]
    x = clean[index].float()
    if index.ndim == 1:
        x[masked] = covered[index[masked]].float()
    else:
        x[masked, -1] = covered[index[masked, -1]].float()
    return x.to(DEVICE)


def train(model, train_data, val_data, train_idx, val_idx, epochs):
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.001)
    best = float("inf")
    history = []
    for epoch in range(epochs):
        model.train()
        for index in train_idx[torch.randperm(len(train_idx))].split(64):
            y = train_data[2][index if index.ndim == 1 else index[:, -1]].to(DEVICE)
            x = inputs(train_data, index, torch.rand(len(index)) < 0.25)
            optimizer.zero_grad()
            loss = objective(model(x), y)
            loss.backward()
            optimizer.step()
        losses = []
        model.eval()
        with torch.no_grad():
            for index in val_idx.split(64):
                y = val_data[2][index if index.ndim == 1 else index[:, -1]].to(DEVICE)
                for mask in (False, True):
                    x = inputs(val_data, index, torch.full((len(index),), mask))
                    losses.append((objective(model(x), y).item(), len(index)))
        score = sum(v * n for v, n in losses) / sum(n for _, n in losses)
        history.append(score)
        if score < best:
            best = score
            state = copy.deepcopy(model.state_dict())
        print(f"{type(model).__name__} epoch {epoch + 1} validation {score:.4f}", flush=True)
    model.load_state_dict(state)
    return history


@torch.no_grad()
def predict(single, temporal, data, seq, mask, weight):
    batches = defaultdict(list)
    for ix in seq.split(48):
        x = inputs(data, ix, torch.full((len(ix),), mask))
        a = single(x.flatten(0, 1)).sigmoid().reshape(len(x), 4, 2 * N)
        outputs = {
            "A": a[:, -1],
            "B": track(a, weight),
            "C": temporal(x).sigmoid(),
            "C_repeat_current": temporal(x[:, -1:].expand_as(x)).sigmoid(),
        }
        for name, p in outputs.items():
            batches[name].append(p.cpu())
    return {k: torch.cat(v) for k, v in batches.items()}


def metrics(p, y, subset):
    coords, conf = p.chunk(2, dim=1)
    valid = (y >= 0) & subset
    error = (coords - y).abs()
    detected = (conf >= 0.5) & subset
    return {
        "valid_anchors": int(valid.sum()),
        "mae_percent_width": float(error[valid].mean() * 100),
        "within_3pct_and_reported": float(((error <= 0.03) & detected & valid).sum() / valid.sum()),
        "coverage": float((valid & detected).sum() / valid.sum()),
        "reported_without_reference": int((detected & (y < 0)).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    torch.manual_seed(17)
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    meta, data, seq, hashes = {}, {}, {}, {}
    backbone = encoder().to(DEVICE)
    for split in ("train", "val", "test"):
        path = ROOT / "resnet18_multisource" / f"{split}.jsonl"
        hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest()
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if split == "test":
            rows = [r for r in rows if r["dataset"] == "vil100"]
        cache = OUT / f"{split}_{hashes[split][:12]}_v1.pt"
        if not cache.exists():
            values = features(rows, backbone)
            tmp = cache.with_suffix(".tmp")
            torch.save(values, tmp)
            tmp.replace(cache)
        meta[split] = rows
        data[split] = torch.load(cache, weights_only=True)
        seq[split] = windows(rows)
        print(split, len(rows), len(seq[split]), flush=True)
    single = SingleFrame().to(DEVICE)
    a_hist = train(
        single,
        data["train"],
        data["val"],
        torch.arange(len(meta["train"])),
        torch.arange(len(meta["val"])),
        args.epochs,
    )
    temporal = Temporal(copy.deepcopy(single)).to(DEVICE)
    c_hist = train(temporal, data["train"], data["val"], seq["train"], seq["val"], args.epochs)
    val_seq = seq["val"]
    y = data["val"][2][val_seq[:, -1]]
    weights = {}
    for w in (0.0, 0.25, 0.5, 0.75, 1.0):
        scores = []
        for masked in (False, True):
            pred = predict(single, temporal, data["val"], val_seq, masked, w)["B"]
            scores.append(
                metrics(pred, y, torch.ones_like(y, dtype=torch.bool))["within_3pct_and_reported"]
            )
        weights[w] = sum(scores) / 2
    # B must use history. A is the zero-weight baseline.
    weight = max((w for w in weights if w > 0), key=weights.get)
    ix = seq["test"]
    y = data["test"][2][ix[:, -1]]
    previous_y = data["test"][2][ix[:, 0]]
    moved = (previous_y >= 0) & (y >= 0) & ((previous_y - y).abs() > 0.03)
    occlusion = data["test"][3][ix[:, -1]]
    rows = [meta["test"][i] for i in ix[:, -1].tolist()]
    vertical = torch.tensor(list(HEIGHTS) * 2)
    x1, y1, x2, y2 = RECT
    hidden = (
        (y >= int(x1 * 224) / 224)
        & (y < int(x2 * 224) / 224)
        & (vertical >= int(y1 * 128) / 128)
        & (vertical < int(y2 * 128) / 128)
    )
    result = {}
    by_video = {}
    saved = {}
    for masked in (False, True):
        label = "current_covered" if masked else "original"
        preds = predict(single, temporal, data["test"], ix, masked, weight)
        saved[label] = preds
        subsets = {
            "all": torch.ones_like(y, dtype=torch.bool),
            "inside_rectangle": hidden,
            "native_occluded_lane": occlusion,
            "moved_over_3pct_in_window": moved,
        }
        result[label] = {
            s: {k: metrics(p, y, sub) for k, p in preds.items()} for s, sub in subsets.items()
        }
        by_video[label] = {}
        for video in sorted({r["video"] for r in rows}):
            keep = torch.tensor([r["video"] == video for r in rows])
            by_video[label][video] = {
                k: metrics(p[keep], y[keep], subsets["all"][keep]) for k, p in preds.items()
            }
    report = {
        "seed": 17,
        "device": str(DEVICE),
        "manifest_sha256": hashes,
        "windows": {k: len(v) for k, v in seq.items()},
        "A_frames": len(meta["train"]),
        "validation_objective": {"A": a_hist, "C": c_hist},
        "B_weight": weight,
        "B_validation_scores": weights,
        "test": result,
        "per_video": by_video,
    }
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    torch.save(
        {
            "single": single.cpu().state_dict(),
            "temporal": temporal.cpu().state_dict(),
            "weight": weight,
        },
        OUT / "heads.pt",
    )
    torch.save(
        {"files": [r["raw_file"] for r in rows], "y": y, "predictions": saved},
        OUT / "evaluation.pt",
    )


if __name__ == "__main__":
    main()
