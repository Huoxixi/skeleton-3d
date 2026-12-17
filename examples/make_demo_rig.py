# SPDX-License-Identifier: GPL-3.0-only
"""Generate a simple skinned FK rig from geometry in a fresh Blender process."""

import argparse
from pathlib import Path
import sys

import bpy
from mathutils import Vector


def layout(scale):
    hips = (0, 0, 1)
    waist = (0, 0, 1.18)
    yield "hips", None, hips, waist, .14
    yield "spine", "hips", waist, (0, 0, 1.58), .16
    yield "head", "spine", (0, 0, 1.61), (0, 0, 1.85), .115
    for side, sign in (("left", 1), ("right", -1)):
        shoulder = (.21 * sign, 0, 1.51)
        elbow = ((.21 + .28 * scale) * sign, 0, 1.51)
        wrist = ((.21 + .54 * scale) * sign, 0, 1.51)
        hand = ((.21 + .69 * scale) * sign, 0, 1.51)
        hip = (.105 * sign, 0, 1)
        knee = (.105 * sign, -.015, .54)
        ankle = (.105 * sign, 0, .08)
        toe = (.105 * sign, -.19, .08)
        yield side + "_upper_arm", "spine", shoulder, elbow, .052
        yield side + "_forearm", side + "_upper_arm", elbow, wrist, .045
        yield side + "_hand", side + "_forearm", wrist, hand, .04
        yield side + "_thigh", "hips", hip, knee, .075
        yield side + "_shin", side + "_thigh", knee, ankle, .055
        yield side + "_foot", side + "_shin", ankle, toe, .06


def build(scale):
    armature = bpy.data.armatures.new("Demo")
    rig = bpy.data.objects.new("Demo", armature)
    bpy.context.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    parts = list(layout(scale))
    bpy.ops.object.mode_set(mode="EDIT")
    for name, parent, start, end, _ in parts:
        bone = armature.edit_bones.new(name)
        bone.head, bone.tail = start, end
        if parent:
            bone.parent = armature.edit_bones[parent]
    bpy.ops.object.mode_set(mode="OBJECT")
    rig.select_set(False)
    for name, _, start, end, radius in parts:
        a, b = Vector(start), Vector(end)
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=1, location=(a + b) / 2)
        mesh = bpy.context.object
        mesh.name = name
        mesh.rotation_euler = (b - a).to_track_quat("Z", "Y").to_euler()
        mesh.scale = (radius, radius, .53 * (b - a).length)
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
        group = mesh.vertex_groups.new(name=name)
        group.add(list(range(len(mesh.data.vertices))), 1.0, "REPLACE")
        mesh.modifiers.new(name="Skin", type="ARMATURE").object = rig
        mesh.parent = rig
        mesh.select_set(False)
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)


def main():
    if not bpy.app.background or bpy.data.filepath:
        raise RuntimeError("Use a fresh background Blender process with --factory-startup")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm-scale", type=float, default=1.0)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    output = args.out.resolve()
    if output.suffix.lower() != ".blend" or not .5 <= args.arm_scale <= 1.5:
        parser.error("Use a .blend file and an arm scale between 0.5 and 1.5")
    if output.exists():
        parser.error(f"Output already exists: {output}")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    build(args.arm_scale)
    with output.open("xb"):
        pass
    try:
        bpy.context.preferences.filepaths.save_version = 0
        result = bpy.ops.wm.save_as_mainfile(filepath=str(output))
        if "FINISHED" not in result or output.stat().st_size == 0:
            raise RuntimeError("Could not save rig")
    except BaseException:
        output.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    main()
