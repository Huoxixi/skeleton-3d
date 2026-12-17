# SPDX-License-Identifier: GPL-3.0-only
"""Reopen an animated --detail example in Blender and inspect actual curves and mesh vertices."""

import hashlib
import json
import math
from pathlib import Path
import sys

import bpy


def verify(path):
    raw = path.read_bytes()
    data = json.loads(raw)
    rig = bpy.data.objects["Demo"]
    anim = rig.animation_data
    action = anim.action
    assert action["motion_sha256"] == hashlib.sha256(raw).hexdigest()
    assert action["source_frame_count"] == len(data["frames"])
    curves = action.layers[0].strips[0].channelbag(anim.action_slot).fcurves
    assert len(curves) == 4*45+1
    assert all(len(c.keyframe_points)==len(data["frames"]) for c in curves)
    assert rig["finger_bones"]==30
    scene = bpy.context.scene
    fingers = [b for b in rig.pose.bones if b.name.endswith(("_1","_2","_3"))]
    assert len(fingers)==30
    moving = set()
    errors = []
    keys = {k.name:k for ob in rig.children if ob.data.shape_keys for k in ob.data.shape_keys.key_blocks}
    channels = data["face"]["channels"]
    assert set(channels) == set(rig["face_channels"].split(","))
    for i,frame in enumerate(data["frames"]):
        tick = 1 + scene.render.fps * frame["source_seconds"]
        scene.frame_set(math.floor(tick),subframe=tick-math.floor(tick))
        for bone in fingers:
            q = bone.rotation_quaternion
            assert all(math.isfinite(v) for v in q)
            if abs(q.w)<.99999:
                moving.add(bone.name)
        for name,value in zip(channels,data["face"]["values"][i],strict=True):
            assert abs(keys[name].value-value)<.001, (i,name,keys[name].value,value)
        pose = data["poses"][i]
        contact = data["support"][i]
        if pose and pose.get("torso") and any(contact["seen"]) and not contact["lift_pixels"]:
            graph = bpy.context.evaluated_depsgraph_get()
            meshes = [bpy.data.objects[name].evaluated_get(graph) for name in ("left_foot","right_foot")]
            errors.append(abs(min((obj.matrix_world @ v.co).z for obj in meshes for v in obj.data.vertices)))
    if any(d for row in data["native_hands"] for d in row.values()):
        assert moving, "No finger changed"
    assert max(errors,default=0) < .0002, max(errors)
    print(json.dumps({"source_frames":len(data["frames"]), "moving_finger_bones":len(moving),
                      "matched_shape_key_channels":len(channels), "ground_samples":len(errors),
                      "max_floor_error":max(errors,default=None)}))


if __name__ == "__main__":
    verify(Path(sys.argv[sys.argv.index("--")+1]))
