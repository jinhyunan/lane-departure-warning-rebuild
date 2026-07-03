from ldw_rebuild.config import LdwConfig
from ldw_rebuild.geometry import Point
from ldw_rebuild.hough import ImageLine
from ldw_rebuild.warning import WarningState, lane_in_center_band, update_warning


def test_warning_requires_two_consecutive_frames():
    cfg = LdwConfig()
    state = WarningState()
    vp = Point(260, 200)
    assert update_warning(state, vp, [], 640, 480, cfg) is False
    assert update_warning(state, vp, [], 640, 480, cfg) is True


def test_center_band_warning_uses_full_line_position():
    cfg = LdwConfig()
    line = ImageLine(300, 475, 330, 260)
    assert lane_in_center_band(line, 640, cfg) is True

