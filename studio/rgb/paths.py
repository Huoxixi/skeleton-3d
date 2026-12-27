# SPDX-License-Identifier: MIT
# Copyright (c) 2026 RGB MoCap contributors. Adapted for Skeleton 3D Studio.
from __future__ import annotations

import sys
from pathlib import Path

from studio_paths import HOME

__all__ = ["HOME", "ROOT"]

ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1]
