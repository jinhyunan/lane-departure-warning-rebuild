"""Fine-tune a challenger and compare it to the incumbent using validation only."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import torch
from audit_heatmap_validation import counts
from train_front_camera import DEVICE, ROOT, windows
from train_lane_heatmap import augment, dataset, loss_for, predict

from ldw_modern.lane_heatmap import LaneHeatmap

RUNS = Path("data/experiments/heatmap_five")
BASE = Path("data/models/lane_heatmap.pt")
RECIPES = ["low-rate", "unsupported-peaks", "photometric", "slope-consistency", "narrow-location"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit_epoch(model, opt, x, y, recipe, epoch):
    model.train()
    for ids in torch.randperm(len(y)).split(48):
        batch, gold = augment(x[ids], y[ids])
        if recipe == "photometric":
            # Per-image exposure perturbations on grayscale bands only.
            gain = torch.rand(len(batch), 1, 1, 1) * 0.55 + 0.75
            bias = torch.rand(len(batch), 1, 1, 1) * 30 - 15
            batch = batch.clone()
            batch[:, :9] = (batch[:, :9].float() * gain + bias).clamp(0, 255).byte()
        batch, gold = batch.to(DEVICE), gold.to(DEVICE)
        logits = model(batch)
        loss = loss_for(logits, gold)
        if recipe == "unsupported-peaks":
            # Penalize confident reports at anchors lacking a reference.
            missing = gold < 0
            present = 1 - logits.softmax(-1)[..., -1]
            loss = loss + 0.15 * (present.square() * missing).sum() / missing.sum().clamp_min(1)
        if recipe == "slope-consistency":
            # Match the change in lane x between adjacent supervised heights.
            bins = logits.shape[-1] - 1
            grid = torch.arange(bins, device=gold.device) / bins
            expected = (logits[..., :-1].softmax(-1) * grid).sum(-1).reshape(len(gold), 2, -1)
            sides = gold.reshape_as(expected)
            pairs = (sides[:, :, 1:] >= 0) & (sides[:, :, :-1] >= 0)
            difference = (expected.diff(dim=-1) - sides.diff(dim=-1)).abs()
            loss = loss + (difference * pairs).sum() / pairs.sum().clamp_min(1)
        if recipe == "narrow-location":
            # A sharper localization target (0.65 bins versus the original 1 bin).
            grid = torch.arange(logits.shape[-1] - 1, device=gold.device)
            valid = gold >= 0
            offsets = grid - gold.unsqueeze(-1) * len(grid)
            soft = (-offsets.square() / (2 * 0.65**2)).softmax(-1)
            labels = torch.cat((soft * valid.unsqueeze(-1), (~valid).float().unsqueeze(-1)), dim=-1)
            loss = -(labels * logits.log_softmax(-1)).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", type=int, choices=range(1, len(RECIPES) + 1))
    r = parser.parse_args().round
    torch.manual_seed(41)
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    parent = BASE
    threshold = 0.5
    for i in range(1, r):
        prior = json.loads((RUNS / f"{i}.json").read_text())
        if prior["accepted"]:
            parent, threshold = RUNS / f"{i}.pt", prior["threshold"]
    checkpoint = torch.load(parent, map_location="cpu", weights_only=True)
    model = LaneHeatmap().to(DEVICE)
    model.load_state_dict(checkpoint["model"])
    _, x, y, _ = dataset("train")
    rows, val, target, _ = dataset("val")
    ids = windows(rows)[:, -1]
    val, target = val[ids], target[ids]
    original = counts(predict(model, val), target, threshold)
    opt = torch.optim.AdamW(model.parameters(), lr=0.00015)
    best = None
    trials = []
    for epoch in range(1, 5):
        fit_epoch(model, opt, x, y, RECIPES[r - 1], epoch)
        prediction = predict(model, val)
        choices = []
        for n in range(5, 96):
            t = n / 100
            score = counts(prediction, target, t)
            if score["hits"] >= original["hits"]:
                choices.append((score["precision"], score["recall"], t, score))
        if not choices:
            trials.append({"epoch": epoch, "feasible": False})
            continue
        precision, recall, t, score = max(choices, key=lambda item: item[:2])
        trials.append({"epoch": epoch, "threshold": t, **score})
        if best is None or (precision, recall) > (best["precision"], best["recall"]):
            best = trials[-1]
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    accepted = best is not None and best["precision"] > original["precision"]
    if accepted:
        torch.save({"model": state, "threshold": best["threshold"]}, RUNS / f"{r}.pt")
    record = {
        "round": r,
        "recipe": RECIPES[r - 1],
        "parent": str(parent),
        "parent_sha256": sha(parent),
        "train_manifest": sha(ROOT / "resnet18_multisource/train.jsonl"),
        "validation_manifest": sha(ROOT / "resnet18_multisource/val.jsonl"),
        "baseline_threshold": threshold,
        "baseline": original,
        "candidate": best,
        "accepted": accepted,
        "threshold": best["threshold"] if accepted else threshold,
        "trials": trials,
    }
    (RUNS / f"{r}.json").write_text(json.dumps(record, indent=2) + "\n")
    print(r, accepted, best, flush=True)


if __name__ == "__main__":
    main()
