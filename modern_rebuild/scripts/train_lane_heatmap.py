"""Select a lane-location CNN on validation clips, then score the frozen model."""

import copy
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import torch
from train_front_camera import DEVICE, ROOT, metrics, targets, windows

from ldw_modern.front_camera import HEIGHTS, RECT, N
from ldw_modern.lane_heatmap import HEIGHT, OFFSETS, ROWS, WIDTH, LaneHeatmap, strips

OUT = Path("outputs/front_camera/heatmap")


def read(row):
    frame = cv2.imread(str(ROOT / row["raw_file"]))
    if frame is None:
        raise ValueError(row["raw_file"])
    y, occ = targets(row)
    return strips(frame), y, occ


def dataset(split):
    f = ROOT / "resnet18_multisource" / f"{split}.jsonl"
    rows = [json.loads(line) for line in f.read_text().splitlines()]
    if split != "train":
        rows = [r for r in rows if r["dataset"] == "vil100"]
    with ThreadPoolExecutor(max_workers=5) as pool:
        xs, ys, occs = zip(*pool.map(read, rows), strict=True)
    return rows, torch.stack(xs), torch.stack(ys), torch.stack(occs)


def occlude(x):
    out = x.clone()
    lo, top, hi, bottom = RECT
    for ch, offset in enumerate([*OFFSETS, 0]):
        inside = (ROWS + offset >= int(top * HEIGHT)) & (ROWS + offset < int(bottom * HEIGHT))
        out[:, ch, inside, int(lo * WIDTH) : int(hi * WIDTH)] = 0 if ch == 9 else 110
    return out


def augment(x, y):
    if torch.rand(()) < 0.5:
        x = x.flip([-1])
        y = y.reshape(-1, 2, len(ROWS)).flip([1]).reshape(-1, N)
        y = torch.where(y >= 0, 1 - 1 / WIDTH - y, y)
    shift = int(torch.randint(-14, 15, ()).item())
    if shift:
        x = x.roll(shift, -1)
        if shift > 0:
            x[:, :, :, :shift] = x[:, :, :, shift : shift + 1].clone()
        else:
            x[:, :, :, shift:] = x[:, :, :, shift - 1 : shift].clone()
        y = torch.where(y >= 0, y + shift / WIDTH, y)
    y = torch.where((y >= 0) & (y < 1), y, -1.0)
    # A short interruption uses the same geometry as the earlier A/B/C experiment.
    if torch.rand(()) < 0.25:
        x = occlude(x)
    return x, y


def loss_for(logits, y):
    bins = logits.shape[-1] - 1
    grid = torch.arange(bins, device=y.device)
    soft = (-(grid - y.unsqueeze(-1) * bins).square() / 2).softmax(-1)
    valid = y >= 0
    targets = torch.cat((soft * valid.unsqueeze(-1), (~valid).float().unsqueeze(-1)), dim=-1)
    return -(targets * logits.log_softmax(-1)).sum(-1).mean()


@torch.no_grad()
def predict(model, x, covered=False):
    model.eval()
    out = []
    for batch in x.split(64):
        if covered:
            batch = occlude(batch)
        out.append(model.decode(model(batch.to(DEVICE))).cpu())
    return torch.cat(out)


def summary(p, y, sub):
    v = metrics(p, y, sub)
    good = (p[:, N:] >= 0.5) & (y >= 0) & ((p[:, :N] - y).abs() <= 0.03) & sub
    reported = (p[:, N:] >= 0.5) & sub
    v["precision_at_3pct"] = float(good.sum() / reported.sum().clamp_min(1))
    v["f1_at_3pct"] = float(2 * good.sum() / ((sub & (y >= 0)).sum() + reported.sum()).clamp_min(1))
    return v


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(31)
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    _, x, y, _ = dataset("train")
    vr, vx, vy, _ = dataset("val")
    vi = windows(vr)[:, -1]
    vx, vy = vx[vi], vy[vi]
    model = LaneHeatmap().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=16, eta_min=0.0001)
    history = []
    best = -1
    for epoch in range(16):
        model.train()
        for ids in torch.randperm(len(y)).split(48):
            batch, gold = augment(x[ids], y[ids])
            logits = model(batch.to(DEVICE))
            loss = loss_for(logits, gold.to(DEVICE))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        schedule.step()
        v = summary(predict(model, vx), vy, torch.ones_like(vy, dtype=torch.bool))
        history.append(v)
        print(
            f"epoch {epoch + 1:02d}: validation F1 {v['f1_at_3pct']:.3f}, recall {v['within_3pct_and_reported']:.3f}",
            flush=True,
        )
        if v["f1_at_3pct"] > best:
            best = v["f1_at_3pct"]
            chosen = epoch + 1
            state = copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    torch.save(model.cpu().state_dict(), OUT / "lane_heatmap.pt")
    model.to(DEVICE)
    rows, tx, ty, occ = dataset("test")
    seq = windows(rows)
    ids = seq[:, -1]
    prev = ty[seq[:, 0]]
    ty = ty[ids]
    vert = torch.tensor(list(HEIGHTS) * 2)
    hidden = (
        (ty >= int(0.52 * 224) / 224)
        & (ty < int(0.85 * 224) / 224)
        & (vert >= int(0.55 * 128) / 128)
        & (vert < int(0.91 * 128) / 128)
    )
    subsets = {
        "all": torch.ones_like(ty, dtype=torch.bool),
        "inside_rectangle": hidden,
        "native_occluded_lane": occ[ids],
        "moved_over_3pct_in_window": (prev >= 0) & (ty >= 0) & ((prev - ty).abs() > 0.03),
    }
    result = {}
    saved = {}
    per_video = {}
    for covered, name in ((False, "original"), (True, "current_covered")):
        pred = predict(model, tx[ids], covered)
        saved[name] = pred
        result[name] = {k: summary(pred, ty, v) for k, v in subsets.items()}
        videos = [rows[i]["video"] for i in ids]
        per_video[name] = {
            v: summary(pred[keep], ty[keep], subsets["all"][keep])
            for v in sorted(set(videos))
            if (keep := torch.tensor([item == v for item in videos])).any()
        }
    report = {
        "seed": 31,
        "train_images": len(y),
        "validation_windows": len(vy),
        "test_windows": len(ty),
        "selected_epoch": chosen,
        "epochs": history,
        "test": result,
        "per_video": per_video,
    }
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    torch.save(
        {"files": [rows[i]["raw_file"] for i in ids], "predictions": saved, "y": ty},
        OUT / "evaluation.pt",
    )


if __name__ == "__main__":
    main()
