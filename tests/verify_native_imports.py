# SPDX-License-Identifier: GPL-3.0-only
"""Check the Blender-only source tree without loading any third-party character."""
import importlib
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
folder = root / "tools/native"
sys.path.insert(0, str(folder))
modules = [p.stem for p in sorted(folder.glob("*.py"))
           if p.stem not in ("assemble_solo_dance", "check_dance_frame_clock", "mux_audio", "measure_dance_wrist_tracks")]
for name in modules:
    module = importlib.import_module(name)
    assert Path(module.__file__).resolve() == folder / (name + ".py")
spec = json.loads((root / "configs/native-dance-face-landmarks.json").read_bytes())
for role in sys.modules["render_local_dance_avatar"].PARTS:
    column = spec["fields"].index(role)
    assert len(spec["points"]) == 19
    assert all(0 <= row[column] < spec["vertex_counts"][role] for row in spec["points"])
print("Blender modules loaded:", len(modules))
