# Lane Departure Warning Python Rebuild Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rebuild the 2013 lane departure warning algorithm as a modern, testable Python/OpenCV portfolio project while preserving the original thesis logic and documenting current limitations honestly.

**Architecture:** The rebuild will be a small Python package with pure geometry/filtering units, OpenCV-based frame processing, a CLI for videos/images, deterministic tests, and reproducible evaluation outputs. The first release will implement the original classical CV pipeline; later work can add inverse perspective mapping or a modern lane-detection comparison without changing the core reproduction.

**Tech Stack:** Python 3.11+, OpenCV, NumPy, pytest, Typer or argparse, Ruff, Matplotlib, optional pandas for metrics export.

---

## Source Findings

Imported artifact:

- `source/2026-04-22_lane_departure_warning_algorithm_final.pdf`
- `source/2026-04-22_lane_departure_warning_algorithm_final.txt`
- `source/SHA256SUMS.txt`

Original PDF metadata:

- Created: 2013-12-25
- Pages: 49
- Original implementation: Windows 7, Visual Studio 2010, OpenCV 2.4.x
- Appendix input video name in code: `road_1.wmv`

Original algorithm pipeline:

1. Convert source frame to grayscale.
2. Crop ROI: width 80%, height 30%, x offset 15%, y offset 60%.
3. Apply Sobel X mask.
4. Apply Canny with thresholds 200 and 300.
5. Apply standard Hough transform with rho 1, theta 1 degree, threshold 50.
6. Convert Hough lines to image-space line segments.
7. Select candidate lane lines using slope and distance from a bottom reference point.
8. If both lanes are detected, compute their vanishing point.
9. If one lane is detected, estimate the missing lane from the assumed vanishing point height and lane width.
10. Stabilize vanishing point with a fading memory filter.
11. Trigger warning when the vehicle direction vector slope is below threshold for at least 2 consecutive detections, or when a lane sits inside the center 20% region.

Original constants to preserve as defaults:

```python
ROI_WIDTH = 0.80
ROI_HEIGHT = 0.30
ROI_X = 0.15
ROI_Y = 0.60
MIN_SLOPE = 0.20
MIDLINE_X = 0.53
LANE_DIF = 0.70
MIDLINE_SLOPE = 4.50
TS_MS = 20
CANNY_LOW = 200
CANNY_HIGH = 300
HOUGH_THRESHOLD = 50
VANISHING_Y_ASSUMPTION_RATIO = 0.5625
BOTTOM_Y_RATIO = 0.99
MISSING_LANE_PIXEL_OFFSET = 380
CENTER_BAND_RATIO = 0.20
VALIDITY_EPSILON_PX = 10
BETA_X = 0.50
BETA_Y = 0.01
```

Known original limitations to carry into documentation:

- Fixed camera position assumptions.
- Fixed ROI and thresholds.
- Straight/flat road assumption.
- Speed bump and non-planar road behavior can fail.
- Curves and severe illumination changes are explicitly left as future work in the thesis.
- The original video file is not present in the imported folder; rebuild must use new sample data or reconstructed fixtures.

## Target Folder Structure

```text
portfolio/lane_departure_warning_algorithm_rebuild/
├─ README.md
├─ docs/
│  ├─ 2026-07-02_python_rebuild_plan.md
│  ├─ algorithm_notes.md
│  ├─ evaluation_protocol.md
│  └─ portfolio_writeup.md
├─ rebuild/
│  ├─ pyproject.toml
│  ├─ README.md
│  ├─ src/ldw_rebuild/
│  │  ├─ __init__.py
│  │  ├─ config.py
│  │  ├─ types.py
│  │  ├─ preprocess.py
│  │  ├─ hough.py
│  │  ├─ geometry.py
│  │  ├─ filtering.py
│  │  ├─ warning.py
│  │  ├─ pipeline.py
│  │  ├─ visualize.py
│  │  └─ cli.py
│  ├─ tests/
│  │  ├─ test_preprocess.py
│  │  ├─ test_geometry.py
│  │  ├─ test_filtering.py
│  │  ├─ test_warning.py
│  │  └─ test_pipeline_synthetic.py
│  ├─ examples/
│  │  ├─ synthetic_straight.py
│  │  └─ run_video.sh
│  ├─ data/
│  │  ├─ README.md
│  │  └─ samples/.gitkeep
│  └─ outputs/.gitkeep
└─ source/
   ├─ 2026-04-22_lane_departure_warning_algorithm_final.pdf
   ├─ 2026-04-22_lane_departure_warning_algorithm_final.txt
   └─ SHA256SUMS.txt
```

## Implementation Tasks

### Task 1: Rebuild Project Skeleton

**Files:**

- Create: `rebuild/pyproject.toml`
- Create: `rebuild/README.md`
- Create: `rebuild/src/ldw_rebuild/__init__.py`
- Create: `rebuild/src/ldw_rebuild/config.py`
- Create: `rebuild/tests/test_config.py`

- [ ] **Step 1: Create package metadata**

```toml
[project]
name = "ldw-rebuild"
version = "0.1.0"
description = "Python rebuild of a classical lane departure warning algorithm based on lane slope and vanishing point estimation."
requires-python = ">=3.11"
dependencies = [
  "numpy>=1.26",
  "opencv-python>=4.9",
  "matplotlib>=3.8",
]

[project.optional-dependencies]
dev = [
  "pytest>=8.0",
  "ruff>=0.5",
]

[project.scripts]
ldw-rebuild = "ldw_rebuild.cli:main"

[tool.pytest.ini_options]
testpaths = ["tests"]

[tool.ruff]
line-length = 100
target-version = "py311"
```

- [ ] **Step 2: Add typed config defaults**

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class LdwConfig:
    roi_width: float = 0.80
    roi_height: float = 0.30
    roi_x: float = 0.15
    roi_y: float = 0.60
    min_slope: float = 0.20
    midline_x: float = 0.53
    lane_dif: float = 0.70
    midline_slope: float = 4.50
    ts_ms: int = 20
    canny_low: int = 200
    canny_high: int = 300
    hough_threshold: int = 50
    vanishing_y_assumption_ratio: float = 0.5625
    bottom_y_ratio: float = 0.99
    missing_lane_pixel_offset: int = 380
    center_band_ratio: float = 0.20
    validity_epsilon_px: float = 10.0
    beta_x: float = 0.50
    beta_y: float = 0.01
```

- [ ] **Step 3: Test config values**

```python
from ldw_rebuild.config import LdwConfig


def test_original_defaults_are_preserved():
    cfg = LdwConfig()
    assert cfg.roi_width == 0.80
    assert cfg.roi_height == 0.30
    assert cfg.roi_x == 0.15
    assert cfg.roi_y == 0.60
    assert cfg.midline_slope == 4.50
    assert cfg.beta_x == 0.50
    assert cfg.beta_y == 0.01
```

- [ ] **Step 4: Verify**

Run:

```bash
cd portfolio/lane_departure_warning_algorithm_rebuild/rebuild
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
pytest -q
ruff check .
```

Expected:

```text
1 passed
All checks passed
```

### Task 2: Frame Types and ROI Preprocessing

**Files:**

- Create: `rebuild/src/ldw_rebuild/types.py`
- Create: `rebuild/src/ldw_rebuild/preprocess.py`
- Create: `rebuild/tests/test_preprocess.py`

- [ ] **Step 1: Define frame-region types**

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    width: int
    height: int
```

- [ ] **Step 2: Implement ROI calculation and preprocessing**

```python
import cv2
import numpy as np

from ldw_rebuild.config import LdwConfig
from ldw_rebuild.types import Rect


def compute_roi_rect(frame_shape: tuple[int, int, int] | tuple[int, int], cfg: LdwConfig) -> Rect:
    height, width = frame_shape[:2]
    return Rect(
        x=int(width * cfg.roi_x),
        y=int(height * cfg.roi_y),
        width=int(width * cfg.roi_width),
        height=int(height * cfg.roi_height),
    )


def to_gray(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return frame
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def crop_roi(gray: np.ndarray, rect: Rect) -> np.ndarray:
    return gray[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width]


def sobel_x(roi_gray: np.ndarray) -> np.ndarray:
    grad = cv2.Sobel(roi_gray, cv2.CV_16S, 1, 0, ksize=3)
    return cv2.convertScaleAbs(grad)


def canny_edges(sobel: np.ndarray, cfg: LdwConfig) -> np.ndarray:
    return cv2.Canny(sobel, cfg.canny_low, cfg.canny_high, apertureSize=3)
```

- [ ] **Step 3: Add deterministic ROI and edge tests**

```python
import numpy as np

from ldw_rebuild.config import LdwConfig
from ldw_rebuild.preprocess import canny_edges, compute_roi_rect, crop_roi, sobel_x, to_gray


def test_compute_roi_rect_matches_original_ratios():
    rect = compute_roi_rect((480, 640, 3), LdwConfig())
    assert rect.x == 96
    assert rect.y == 288
    assert rect.width == 512
    assert rect.height == 144


def test_preprocess_outputs_single_channel_images():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[350:430, 300:306] = 255
    cfg = LdwConfig()
    gray = to_gray(frame)
    roi = crop_roi(gray, compute_roi_rect(frame.shape, cfg))
    sobel = sobel_x(roi)
    edges = canny_edges(sobel, cfg)
    assert gray.shape == (480, 640)
    assert roi.shape == (144, 512)
    assert sobel.shape == roi.shape
    assert edges.shape == roi.shape
```

- [ ] **Step 4: Verify**

Run:

```bash
pytest tests/test_preprocess.py -q
```

Expected: all tests pass.

### Task 3: Hough Lines and Lane Candidate Selection

**Files:**

- Create: `rebuild/src/ldw_rebuild/hough.py`
- Create: `rebuild/src/ldw_rebuild/geometry.py`
- Create: `rebuild/tests/test_geometry.py`

- [ ] **Step 1: Define line data structures**

Add this to `rebuild/src/ldw_rebuild/hough.py`:

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class ImageLine:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def slope(self) -> float:
        dx = self.x2 - self.x1
        if abs(dx) < 1e-9:
            return float("inf")
        return (self.y2 - self.y1) / dx
```

- [ ] **Step 2: Convert Hough standard lines to full-frame image lines**

Append this to `rebuild/src/ldw_rebuild/hough.py`:

```python
import math

import cv2
import numpy as np

from ldw_rebuild.config import LdwConfig
from ldw_rebuild.types import Rect


def hough_lines(edges: np.ndarray, cfg: LdwConfig) -> np.ndarray | None:
    return cv2.HoughLines(edges, 1, np.pi / 180, cfg.hough_threshold)


def hough_to_image_line(rho: float, theta: float, roi: Rect) -> ImageLine:
    a = math.cos(theta)
    b = math.sin(theta)
    x0 = a * rho
    y0 = b * rho
    return ImageLine(
        x1=round(x0 + 1000 * (-b)) + roi.x,
        y1=round(y0 + 1000 * a) + roi.y,
        x2=round(x0 - 1000 * (-b)) + roi.x,
        y2=round(y0 - 1000 * a) + roi.y,
    )
```

- [ ] **Step 3: Select left/right lanes**

Add this to `rebuild/src/ldw_rebuild/geometry.py`:

```python
import math

from ldw_rebuild.config import LdwConfig
from ldw_rebuild.hough import ImageLine


def distance_from_bottom_midline(line: ImageLine, width: int, height: int, cfg: LdwConfig) -> float:
    slope = line.slope
    x_mid = width * cfg.midline_x
    y_mid = height
    return abs(slope * x_mid - y_mid + line.y1 - line.x1 * slope) / math.sqrt(slope * slope + 1)


def select_lane_candidates(
    lines: list[ImageLine],
    frame_width: int,
    frame_height: int,
    cfg: LdwConfig,
    max_distance_px: float = 150.0,
) -> tuple[ImageLine | None, ImageLine | None]:
    left: ImageLine | None = None
    right: ImageLine | None = None
    for line in lines[:100]:
        slope = line.slope
        if not math.isfinite(slope):
            continue
        if distance_from_bottom_midline(line, frame_width, frame_height, cfg) >= max_distance_px:
            continue
        if slope < -cfg.min_slope and (left is None or slope < left.slope):
            left = line
        if slope > cfg.min_slope and (right is None or slope > right.slope):
            right = line
    return left, right
```

- [ ] **Step 4: Test candidate selection**

```python
from ldw_rebuild.config import LdwConfig
from ldw_rebuild.hough import ImageLine
from ldw_rebuild.geometry import select_lane_candidates


def test_select_lane_candidates_rejects_flat_and_far_lines():
    cfg = LdwConfig()
    lines = [
        ImageLine(100, 470, 250, 250),
        ImageLine(540, 470, 390, 250),
        ImageLine(0, 100, 640, 100),
        ImageLine(5, 470, 30, 250),
    ]
    left, right = select_lane_candidates(lines, 640, 480, cfg)
    assert left is not None
    assert right is not None
    assert left.slope < 0
    assert right.slope > 0
```

### Task 4: Vanishing Point and Missing Lane Estimation

**Files:**

- Modify: `rebuild/src/ldw_rebuild/geometry.py`
- Modify: `rebuild/tests/test_geometry.py`

- [ ] **Step 1: Implement line intersection**

```python
from dataclasses import dataclass

from ldw_rebuild.hough import ImageLine


@dataclass(frozen=True)
class Point:
    x: float
    y: float


def line_intersection(a: ImageLine, b: ImageLine) -> Point | None:
    x1, y1, x2, y2 = a.x1, a.y1, a.x2, a.y2
    x3, y3, x4, y4 = b.x1, b.y1, b.x2, b.y2
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < 1e-9:
        return None
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / den
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / den
    return Point(px, py)
```

- [ ] **Step 2: Implement missing-lane estimation**

```python
def x_at_y(line: ImageLine, y: float) -> float:
    slope = line.slope
    if abs(slope) < 1e-9:
        return line.x1
    return (y - line.y1) / slope + line.x1


def estimate_missing_lane(
    detected: ImageLine,
    frame_height: int,
    offset_px: int,
    missing_side: str,
    cfg: LdwConfig,
) -> ImageLine:
    y_top = frame_height * cfg.vanishing_y_assumption_ratio
    y_bottom = frame_height * cfg.bottom_y_ratio
    x_top = x_at_y(detected, y_top)
    x_bottom = x_at_y(detected, y_bottom)
    sign = -1 if missing_side == "left" else 1
    return ImageLine(x_top, y_top, x_bottom + sign * offset_px, y_bottom)
```

- [ ] **Step 3: Test geometry**

```python
from ldw_rebuild.config import LdwConfig
from ldw_rebuild.hough import ImageLine
from ldw_rebuild.geometry import estimate_missing_lane, line_intersection


def test_line_intersection_returns_vanishing_point():
    left = ImageLine(160, 480, 300, 200)
    right = ImageLine(480, 480, 340, 200)
    point = line_intersection(left, right)
    assert point is not None
    assert 315 <= point.x <= 345
    assert 190 <= point.y <= 210


def test_estimate_missing_lane_offsets_bottom_point():
    cfg = LdwConfig()
    right = ImageLine(480, 475, 340, 270)
    missing_left = estimate_missing_lane(right, 480, 380, "left", cfg)
    assert missing_left.y1 == 270.0
    assert missing_left.y2 == 475.2
    assert missing_left.x2 < right.x2
```

### Task 5: Fading Memory Filter

**Files:**

- Create: `rebuild/src/ldw_rebuild/filtering.py`
- Create: `rebuild/tests/test_filtering.py`

- [ ] **Step 1: Implement filter state**

```python
from dataclasses import dataclass


@dataclass
class FadingMemory1D:
    position: float = 0.0
    velocity: float = 0.0

    def predict(self, ts_ms: int) -> float:
        return self.position + self.velocity * ts_ms

    def update(self, measurement: float, beta: float, epsilon: float, ts_ms: int) -> tuple[float, bool]:
        previous_position = self.position
        predicted = self.predict(ts_ms)
        innovation = measurement - predicted
        valid = abs(innovation) <= epsilon
        if valid:
            gain_g = 1 - beta * beta
            gain_h = (1 - beta) * (1 - beta)
            self.position = predicted + gain_g * innovation
            self.velocity = self.velocity + (gain_h / ts_ms) * innovation
        else:
            self.position = measurement
            self.velocity = (measurement - previous_position) / ts_ms
        return self.position, valid
```

- [ ] **Step 2: Test stable measurements**

```python
from ldw_rebuild.filtering import FadingMemory1D


def test_fading_memory_accepts_close_measurements():
    filt = FadingMemory1D(position=100.0, velocity=0.0)
    position, valid = filt.update(measurement=105.0, beta=0.5, epsilon=10.0, ts_ms=20)
    assert valid is True
    assert 100.0 < position < 105.1


def test_fading_memory_reinitializes_large_outlier():
    filt = FadingMemory1D(position=100.0, velocity=0.0)
    position, valid = filt.update(measurement=150.0, beta=0.5, epsilon=10.0, ts_ms=20)
    assert valid is False
    assert position == 150.0
```

Implementation note: before coding, decide whether to reproduce the original C bug exactly or correct it. The appendix validity function labels `abs(est-mes) > std` as valid despite the thesis table saying the opposite. For the portfolio rebuild, use the thesis definition and document the C appendix inconsistency in `docs/algorithm_notes.md`.

### Task 6: Warning Logic

**Files:**

- Create: `rebuild/src/ldw_rebuild/warning.py`
- Create: `rebuild/tests/test_warning.py`

- [ ] **Step 1: Implement warning state**

```python
from dataclasses import dataclass

from ldw_rebuild.config import LdwConfig
from ldw_rebuild.geometry import Point
from ldw_rebuild.hough import ImageLine


@dataclass
class WarningState:
    consecutive_warning_frames: int = 0


def direction_slope(vanishing_point: Point, frame_width: int, frame_height: int, cfg: LdwConfig) -> float:
    baseline_x = frame_width * cfg.midline_x
    dx = baseline_x - vanishing_point.x
    if abs(dx) < 1e-9:
        return float("inf")
    return (frame_height - vanishing_point.y) / dx


def lane_in_center_band(line: ImageLine, frame_width: int, cfg: LdwConfig) -> bool:
    center = frame_width * cfg.midline_x
    half_band = frame_width * cfg.center_band_ratio
    return (
        center - half_band <= line.x1 <= center + half_band
        and center - half_band <= line.x2 <= center + half_band
    )


def update_warning(
    state: WarningState,
    vanishing_point: Point,
    lanes: list[ImageLine],
    frame_width: int,
    frame_height: int,
    cfg: LdwConfig,
) -> bool:
    slope_alarm = abs(direction_slope(vanishing_point, frame_width, frame_height, cfg)) < cfg.midline_slope
    center_alarm = any(lane_in_center_band(line, frame_width, cfg) for line in lanes)
    if slope_alarm or center_alarm:
        state.consecutive_warning_frames += 1
    else:
        state.consecutive_warning_frames = 0
    return state.consecutive_warning_frames > 1
```

- [ ] **Step 2: Test two-frame warning gate**

```python
from ldw_rebuild.config import LdwConfig
from ldw_rebuild.geometry import Point
from ldw_rebuild.warning import WarningState, update_warning


def test_warning_requires_two_consecutive_frames():
    cfg = LdwConfig()
    state = WarningState()
    vp = Point(260, 200)
    assert update_warning(state, vp, [], 640, 480, cfg) is False
    assert update_warning(state, vp, [], 640, 480, cfg) is True
```

### Task 7: End-to-End Pipeline

**Files:**

- Create: `rebuild/src/ldw_rebuild/pipeline.py`
- Create: `rebuild/src/ldw_rebuild/visualize.py`
- Create: `rebuild/tests/test_pipeline_synthetic.py`

- [ ] **Step 1: Implement pipeline result**

```python
from dataclasses import dataclass

import numpy as np

from ldw_rebuild.geometry import Point
from ldw_rebuild.hough import ImageLine


@dataclass(frozen=True)
class LdwResult:
    lanes: list[ImageLine]
    vanishing_point: Point | None
    warning: bool
    edges: np.ndarray
```

- [ ] **Step 2: Implement frame processor**

The frame processor should call the modules in this order:

1. `to_gray`
2. `compute_roi_rect`
3. `crop_roi`
4. `sobel_x`
5. `canny_edges`
6. `hough_lines`
7. `hough_to_image_line`
8. `select_lane_candidates`
9. `line_intersection` or `estimate_missing_lane`
10. fading memory filter update
11. `update_warning`

Keep this function small by delegating each part to the modules above. It should return `LdwResult` and not write files directly.

- [ ] **Step 3: Synthetic image test**

```python
import cv2
import numpy as np

from ldw_rebuild.config import LdwConfig
from ldw_rebuild.pipeline import LdwPipeline


def test_pipeline_detects_synthetic_straight_lanes():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.line(frame, (160, 475), (300, 220), (255, 255, 255), 8)
    cv2.line(frame, (480, 475), (340, 220), (255, 255, 255), 8)
    pipeline = LdwPipeline(LdwConfig())
    result = pipeline.process_frame(frame)
    assert len(result.lanes) >= 2
    assert result.vanishing_point is not None
    assert result.warning is False
```

### Task 8: CLI for Images and Videos

**Files:**

- Create: `rebuild/src/ldw_rebuild/cli.py`
- Create: `rebuild/examples/run_video.sh`
- Create: `rebuild/data/README.md`

- [ ] **Step 1: CLI behavior**

The CLI must support:

```bash
ldw-rebuild image path/to/frame.jpg --out outputs/frame_annotated.jpg
ldw-rebuild video path/to/video.mp4 --out outputs/video_annotated.mp4 --metrics outputs/metrics.csv
```

For each processed frame, metrics CSV should include:

```text
frame,detected_lanes,vanishing_x,vanishing_y,direction_slope,warning
```

- [ ] **Step 2: Video output requirements**

Annotated video should draw:

- Blue detected lanes.
- Green estimated missing lane.
- Yellow direction vector from bottom reference point to vanishing point.
- Red `Warning!` text only when warning gate is active.

- [ ] **Step 3: Data README**

`rebuild/data/README.md` must state:

```markdown
# Data

Do not commit large raw videos. Place local samples under `data/samples/`.

Recommended validation set for the first rebuild:

- 3 synthetic generated clips for deterministic tests.
- 2 short public or self-recorded straight-lane clips.
- 1 clip with worn/occluded lane markings.
- 1 clip with a failure case such as a speed bump, strong shadow, or curved road.

Record source, license, frame count, resolution, and reason for inclusion in this file before using any sample in portfolio screenshots.
```

### Task 9: Evaluation and Portfolio Evidence

**Files:**

- Create: `docs/evaluation_protocol.md`
- Create: `docs/portfolio_writeup.md`
- Modify: `rebuild/README.md`

- [ ] **Step 1: Define evaluation metrics**

Use practical metrics that can be produced without a full pixel-labeled dataset:

- Processing FPS on local machine.
- Lane detection availability: percentage of frames with 0, 1, or 2 detected lanes.
- Warning persistence: number of warning events after two-frame gate.
- Vanishing point stability: mean and standard deviation of x/y coordinates on straight-driving sections.
- Qualitative failure taxonomy: shadow, curved road, speed bump, low contrast, extra road marking.

- [ ] **Step 2: Define acceptance criteria for v0.1**

```text
pytest passes.
ruff check passes.
Synthetic straight-lane test detects 2 lanes.
Synthetic one-lane test estimates missing lane.
CLI processes one image and one short video without crashing.
README contains original algorithm summary, limitations, setup, usage, and reproducibility commands.
Portfolio writeup includes one success case and one failure case.
```

- [ ] **Step 3: Portfolio positioning**

The public writeup should frame the project as:

- "Rebuilt a 2013 classical computer vision LDW algorithm into a modern Python package."
- "Preserved the original decision logic for traceability."
- "Added tests, CLI, metrics, visual overlays, and honest failure analysis."
- "Compared original assumptions with current engineering expectations."

Avoid claiming production ADAS capability. This is a reconstruction and engineering-quality demonstration, not a certified safety system.

### Task 10: Optional v0.2 Enhancements After v0.1

Do not include these in v0.1 unless the core rebuild is already stable:

- Inverse Perspective Mapping for camera geometry normalization.
- Adaptive thresholds for illumination changes.
- Sliding-window or polynomial lane model for curved roads.
- Kalman filter or alpha-beta filter comparison against fading memory filter.
- Deep-learning baseline comparison using a clearly licensed public model.
- Small Streamlit or static HTML demo for portfolio viewing.

## Execution Order

1. Import source and document original algorithm. Done.
2. Build Python package skeleton.
3. Implement pure geometry and filter units first.
4. Add image preprocessing and Hough detection.
5. Wire the end-to-end frame pipeline.
6. Add CLI and visual overlays.
7. Build synthetic fixtures and tests.
8. Run on real clips.
9. Produce metrics, screenshots, and final portfolio writeup.

## Verification Commands

Run from `portfolio/lane_departure_warning_algorithm_rebuild/rebuild`:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
pytest -q
ruff check .
python -m ldw_rebuild.cli image data/samples/example.jpg --out outputs/example_annotated.jpg
python -m ldw_rebuild.cli video data/samples/example.mp4 --out outputs/example_annotated.mp4 --metrics outputs/example_metrics.csv
```

The last two commands require local sample files and should be skipped until data is placed under `data/samples/`.

## Risks and Decisions

- **No original video file:** The appendix references `road_1.wmv`, but only the PDF was found. Use synthetic tests and explicitly documented sample videos.
- **Original C code inconsistencies:** The appendix has line-wrapping artifacts and at least one suspicious validity-test condition. Treat the thesis equations and tables as the source of truth when they conflict with appendix code.
- **Safety claims:** Do not describe the result as production-ready ADAS. Present it as a reproducible classical CV rebuild.
- **Current-standard scope:** The "current" upgrade is engineering quality: package structure, tests, reproducibility, metrics, type clarity, and failure analysis. Deep learning is optional comparison work, not the core rebuild.

## First Implementation Checkpoint

Stop after Task 4 and verify:

```bash
pytest tests/test_config.py tests/test_preprocess.py tests/test_geometry.py -q
ruff check src tests
```

Expected result:

```text
all selected tests pass
All checks passed
```

At that point, the project should have enough deterministic geometry coverage to proceed into OpenCV frame-processing work without guessing.
