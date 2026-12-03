from pathlib import Path

import pytest

pytest.importorskip("torch")

from ldw_modern.comparison_video import _load_ml_model
from ldw_modern.improved_detector import ImprovedSegmentDetector
from ldw_modern.profile_schema import load_profile
from ldw_modern.synthetic_benchmark import SYNTHETIC_SPECS, GenerationConfig, render_frame

DATA = Path(__file__).resolve().parents[1] / "data"


def test_checkpoint_localizes_visible_side_and_abstains_on_missing_side():
    spec = next(item for item in SYNTHETIC_SPECS if item.sample_id == "syn_weak_02")
    profile = load_profile(DATA / "profiles" / f"{spec.sample_id}.json")
    frame = render_frame(spec, 120, GenerationConfig())
    model = _load_ml_model(DATA / "models" / "row_cnn.pt")
    assert ImprovedSegmentDetector(ml_model=model).detector_name == "row_cnn_hybrid"
    prediction = model.predict(frame, profile)
    assert prediction.right is None
    assert prediction.left is not None
    golden = next(g for g in profile.golden_frames if g.frame_index == 120)
    assert abs(prediction.left.points[0][0] - golden.left_lane.bottom_x) < 10
