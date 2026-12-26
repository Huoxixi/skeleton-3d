# SPDX-License-Identifier: MIT
# Copyright (c) 2026 RGB MoCap contributors. Adapted for Skeleton 3D Studio.
def saved(key):
    from .resource_safety import path, read_settings
    try:return read_settings(path()).get(key)
    except (OSError, ValueError):return None
