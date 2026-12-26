# SPDX-License-Identifier: MIT
# Copyright (c) 2026 RGB MoCap contributors. Adapted for Skeleton 3D Studio.
"""Local execution preference and the config/local.json it shares, independent of motion/project identities."""
import json
from pathlib import Path

MAX_BYTES = 64 * 1024


def path(root=None):
    if root is None:
        from .paths import HOME
        root = HOME
    return Path(root) / 'config/local.json'


def read_settings(target):
    if not target.exists():return {}
    if target.stat().st_size > MAX_BYTES:raise ValueError('Local settings exceed the size limit.')
    value = json.loads(target.read_text(encoding='utf-8'))
    if not isinstance(value, dict):raise ValueError('Invalid local settings.')
    return value


def update(values, root=None):
    # Shared by every local preference; an unreadable file is kept, not replaced.
    from .storage import atomic_json
    target = path(root);settings = read_settings(target)
    for key, value in values.items():
        if value is None:settings.pop(key, None)  # None removes a preference
        else:settings[key] = value
    if len(json.dumps(settings, ensure_ascii=False, indent=2).encode('utf-8')) > MAX_BYTES:
        raise ValueError('Local settings exceed the size limit.')
    atomic_json(target, settings)
