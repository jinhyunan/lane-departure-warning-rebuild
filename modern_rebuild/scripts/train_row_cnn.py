"""Train on one clip per synthetic case and measure the other clip independently."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from torch.nn import functional as F

from ldw_modern.golden_schema import classify_lane_fit
from ldw_modern.ml_adapter import prediction_to_detection
from ldw_modern.ml_lane_regressor import (
    _read_frame,
    collect_training_samples,
    train_regressor,
)
from ldw_modern.profile_schema import load_profile
from ldw_modern.row_cnn import SIDE_WIDTH, WIDTH, RowCNN, load_row_cnn, row_strips


def labeled_frames(profile, video):
    unique = {g.frame_index: g for g in profile.golden_frames}
    for index, golden in sorted(unique.items()):
        yield _read_frame(video, index), golden


def training_batch(clips):
    strips, labels = [], []
    columns = torch.arange(SIDE_WIDTH)
    for profile, video in clips:
        for frame, golden in labeled_frames(profile, video):
            strips.append(row_strips(frame, profile))
            for side in ("left", "right"):
                anchors = getattr(golden, side + "_lane")
                visible = side + "_lane_not_rendered" not in golden.scene_tags
                for x in (anchors.bottom_x, anchors.mid_x, anchors.top_x):
                    col = (x + 0.5) * WIDTH / profile.resolution.width - 0.5
                    if side == "right":
                        col = WIDTH - 1 - col
                    labels.append(((columns - col).abs() <= 1.5) & visible)
    return torch.cat(strips), torch.stack(labels).float()


def fit(clips):
    return fit_strips(*training_batch(clips))


def fit_strips(x, y, model=None):
    model = RowCNN() if model is None else model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    for _ in range(40):
        for indices in torch.randperm(len(x)).split(64):
            logits = model(x[indices])
            loss = F.binary_cross_entropy_with_logits(
                logits, y[indices], pos_weight=x.new_tensor(12)
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()


def evaluate(models, clips):
    results = {}
    for profile, video in clips:
        counts = {name: Counter() for name in models}
        for frame, golden in labeled_frames(profile, video):
            for name, model in models.items():
                detection = prediction_to_detection(model.predict(frame, profile), profile)
                for side in ("left", "right"):
                    predicted = getattr(detection, side + "_lane").anchors
                    visible = side + "_lane_not_rendered" not in golden.scene_tags
                    if not visible:
                        outcome = "false_positive" if predicted else "correct_absence"
                    elif predicted is None:
                        outcome = "miss"
                    else:
                        outcome = classify_lane_fit(
                            predicted,
                            getattr(golden, side + "_lane"),
                            profile.resolution.width,
                            profile.golden_evaluation,
                        )
                    counts[name][outcome] += 1
        results[profile.sample_id] = {
            "labeled_frames": len({g.frame_index for g in profile.golden_frames}),
            "outcomes_per_side": counts,
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-dir", type=Path, default=Path("data/samples"))
    parser.add_argument("--profiles-dir", type=Path, default=Path("data/profiles"))
    parser.add_argument("--real-video", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, default=Path("data/models/row_cnn.pt"))
    parser.add_argument("--report", type=Path, default=Path("outputs/row_cnn_metrics.json"))
    args = parser.parse_args()
    torch.manual_seed(17)
    torch.set_num_threads(1)
    train, held_out = [], []
    for source in sorted(args.profiles_dir.glob("syn_*.json")):
        profile = load_profile(source)
        is_train = source.stem.endswith("_01") and "tusimple_like" not in source.stem
        (train if is_train else held_out).append(
            (profile, args.samples_dir / (source.stem + ".mp4"))
        )
    if not train or not held_out:
        parser.error("expected both training and held-out synthetic profiles")
    affine_samples = []
    for profile, path in train:
        affine_samples.extend(collect_training_samples(video_path=path, profile=profile))
    cnn = fit(train)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cnn.state_dict(), args.out)
    models = {"affine": train_regressor(affine_samples), "cnn": load_row_cnn(args.out)}
    real = [
        (load_profile(args.profiles_dir / (path.stem + ".json")), path) for path in args.real_video
    ]
    report = {
        "seed": 17,
        "training_clips": [profile.sample_id for profile, _ in train],
        "synthetic_holdout": evaluate(models, held_out),
        "real_road": evaluate(models, real),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
