#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path


MODERN_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = MODERN_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from ldw_modern.prepare_samples import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
