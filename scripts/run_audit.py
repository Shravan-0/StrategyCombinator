#!/usr/bin/env python
"""Read-only audit convenience wrapper (same as `python sc.py data audit`)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from strategy_combinator.cli.main import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["data", "audit", *sys.argv[1:]]))
