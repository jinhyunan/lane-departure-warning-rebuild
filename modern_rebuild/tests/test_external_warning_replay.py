import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("shapely")
pytest.importorskip("pyarrow")
pytest.importorskip("torch")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_av2_warnings import RoadMap, evaluate

from ldw_modern.proximity_warning import Policy


def lane(y, mark="DASHED_WHITE"):
    def side(offset):
        return [{"x": x, "y": y + offset, "z": 0} for x in (0, 10)]

    return {
        "id": y,
        "left_neighbor_id": None,
        "right_neighbor_id": None,
        "lane_type": "VEHICLE",
        "is_intersection": False,
        "left_lane_boundary": side(2),
        "right_lane_boundary": side(-2),
        "left_lane_mark_type": mark,
        "right_lane_mark_type": "SOLID_WHITE",
    }


def test_road_geometry_and_ambiguity(tmp_path):
    p = tmp_path / "log_map_archive_test____PIT_city.json"
    p.write_text(json.dumps({"lane_segments": {"one": lane(0), "two": lane(6, "NONE")}}))
    m = RoadMap(p)

    def at(y, z=0, direction=1):
        return m.classify(np.array([5, y, z]), np.array([direction, 0]))[0]

    assert at(0) is False
    assert at(1.2) is True
    assert at(6) is None
    assert at(4.5) is True
    assert at(0, z=10) is None
    assert at(0, direction=-1) is None


def test_new_alarm_requires_observed_negative_predecessor():
    far = [(0.2, 0.9), (0.8, 0.9)]
    near = [(0.45, 0.9), (0.8, 0.9)]
    obs = [(0, far), (1, near), (2, near), (3, far), (10, near)]
    frames = [[t * 100_000_000, False, "clear", o] for t, o in obs]
    report = evaluate([{"frames": frames}], Policy())
    assert report["negative_seconds"] == 0.5
    assert report["confirmed_false_onsets"] == 1
    assert report["negative_alarm_seconds"] == 0.3
    assert report["negative_active_runs_including_carry_in"] == 2


def test_crossing_requires_painted_lateral_neighbors_and_stable_occupancy():
    from audit_av2_warnings import map_crossings

    stamps = [i * 100_000_000 for i in range(6)]
    records = [(True, "near", n) for n in (1, 1, 1, 2, 2, 2)]
    neighbors = {1: {2}, 2: {1}}
    assert map_crossings(stamps, records, neighbors) == [300_000_000]
    assert map_crossings(stamps, records, {1: set(), 2: set()}) == []
    assert map_crossings(stamps[:-1], records[:-1], neighbors) == []
