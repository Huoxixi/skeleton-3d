# SPDX-License-Identifier: GPL-3.0-only
"""Check the reopened demo project, action, source digest, timing and skinned motion."""

from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import bpy


def verify(motion):
    scene = bpy.context.scene
    rig = bpy.data.objects["Demo"]
    animation = rig.animation_data
    action = animation.action
    data = motion.read_bytes()
    frames = json.loads(data)["frames"]
    assert action["motion_sha256"] == sha256(data).hexdigest()
    assert action["source_frame_count"] == len(frames)
    assert scene.frame_start == 1
    expected = 1 + (frames[-1]["source_seconds"] - frames[0]["source_seconds"]) * scene.render.fps
    assert scene.frame_end == math.ceil(expected - 1e-8)
    curves = action.layers[0].strips[0].channelbag(animation.action_slot).fcurves
    assert len(curves) == 14 * 4
    for curve in curves:
        assert len(curve.keyframe_points) == len(frames)
        for key, sample in zip(curve.keyframe_points, frames, strict=True):
            target = 1 + (sample["source_seconds"] - frames[0]["source_seconds"]) * scene.render.fps
            assert abs(key.co.x - target) < .001 and math.isfinite(key.co.y)
    vertices = []
    for tick in (1, (1 + scene.frame_end) // 2, scene.frame_end):
        scene.frame_set(tick)
        graph = bpy.context.evaluated_depsgraph_get()
        vertices.append([mesh.matrix_world @ mesh.data.vertices[0].co for mesh in
                         (obj.evaluated_get(graph) for obj in rig.children if obj.type == "MESH")])
    assert len(vertices[0]) == 15
    movement = max((a - b).length for row in vertices[1:] for a, b in zip(vertices[0], row, strict=True))
    assert movement > .001
    print(f"Verified {len(frames)} samples, {len(curves)} curves, end frame {scene.frame_end}, "
          f"mesh displacement {movement:.4f}")


if __name__ == "__main__":
    verify(Path(sys.argv[sys.argv.index("--") + 1]))
