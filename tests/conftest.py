"""Pytest bootstrap: make the `app` package importable.

The gateway source lives under ``Gateway/`` (the Docker build context), so we
add that directory to ``sys.path`` rather than installing the package.
"""

from __future__ import annotations

import pathlib
import sys

GATEWAY_DIR = pathlib.Path(__file__).resolve().parent.parent / "Gateway"
sys.path.insert(0, str(GATEWAY_DIR))
