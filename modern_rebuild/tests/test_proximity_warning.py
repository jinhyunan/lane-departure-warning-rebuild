import sys
from pathlib import Path

from ldw_modern.proximity_warning import Policy, ProximityWarning

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_warning_replay import match, reference


def test_confirmation_unknown_and_release_hysteresis():
    detector = ProximityWarning(Policy(confirm=3, release_margin=0.005))
    near = [(0.40, 0.90), (0.76, 0.90)]
    far = [(0.28, 0.90), (0.76, 0.90)]
    assert detector.update(near) is False
    assert detector.update([]) is None
    assert [detector.update(near) for _ in range(3)] == [False, False, True]
    assert detector.update([(0.377, 0.9), (0.76, 0.9)]) is True
    assert detector.update(far) is False
    assert reference([None, 0.75]) is None
    assert reference([None, 0.56]) is True


def test_matching_retrigger_and_early_alarm():
    assert match([False, True, True, True], [True, True, False, True]) == (1, 1, [-1])
    assert match([False] * 4 + [True] * 3, [True] * 7) == (1, 1, [])
