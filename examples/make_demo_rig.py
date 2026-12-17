# SPDX-License-Identifier: GPL-3.0-only
"""Generate a simple skinned FK rig from geometry in a fresh Blender process."""

import argparse
from pathlib import Path
import sys

import bpy
from mathutils import Vector


def layout(scale, detail=False):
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
        if detail:
            for d, digit in enumerate(("thumb","index","middle","ring","little")):
                parent = side+"_hand"
                origin = Vector(wrist)+Vector((sign*(.055 if d==0 else .128)*scale,(d-2.5)*.021,0))
                for j in range(3):
                    key = f"{side}_{digit}_{j+1}"
                    length = (.029,.033,.036,.032,.026)[d] * (1-.12*j)*scale
                    end = origin + Vector((sign*length, -.012 if d == 0 else 0, 0))
                    yield key, parent, tuple(origin), tuple(end), .009
                    origin,parent = end,key
        yield side + "_thigh", "hips", hip, knee, .075
        yield side + "_shin", side + "_thigh", knee, ankle, .055
        yield side + "_foot", side + "_shin", ankle, toe, .06


def face_parts(rig):
    dark = bpy.data.materials.new("Expression")
    dark.diffuse_color = (.04,.11,.18,1)
    for part,z in (("eyes",1.76),("brows",1.798),("mouth",1.695)):
        for sign in ((0,) if part=="mouth" else (-1,1)):
            bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=1, location=(.043*sign,-.104,z))
            mesh = bpy.context.object
            mesh.name = f"{part}.{sign}"
            mesh.scale = {"eyes":(.014,.009,.016),"brows":(.021,.008,.004),"mouth":(.034,.009,.006)}[part]
            bpy.ops.object.transform_apply(location=False,rotation=True,scale=True)
            mesh.data.materials.append(dark)
            group = mesh.vertex_groups.new(name="head")
            group.add(list(range(len(mesh.data.vertices))),1.0,"REPLACE")
            mesh.modifiers.new(name="Skin",type="ARMATURE").object=rig
            mesh.parent=rig
            mesh.shape_key_add(name="Basis")
            for channel in {"eyes":["blink"],"brows":["brow_up","brow_down"],
                            "mouth":["open","smile","round"]}[part]:
                key=mesh.shape_key_add(name=channel,from_mix=False)
                for v in key.data:
                    if channel=="blink": v.co.z *= .12
                    if channel=="brow_up": v.co.z += .019
                    if channel=="brow_down": v.co.z -= .015
                    if channel=="open": v.co.z = v.co.z*3-.008
                    if channel=="smile": v.co.z += (v.co.x/.034)**2*.016
                    if channel=="round":
                        v.co.x *= .5
                        v.co.z *= 2
            mesh.select_set(False)


def build(scale,detail=False):
    armature = bpy.data.armatures.new("Demo")
    rig = bpy.data.objects.new("Demo", armature)
    bpy.context.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    parts = list(layout(scale,detail))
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
    if detail:
        face_parts(rig)
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)


def main():
    if not bpy.app.background or bpy.data.filepath:
        raise RuntimeError("Use a fresh background Blender process with --factory-startup")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--detail", action="store_true", help="Include 30 finger bones and six expression channels")
    parser.add_argument("--arm-scale", type=float, default=1.0)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    output = args.out.resolve()
    if output.suffix.lower() != ".blend" or not .5 <= args.arm_scale <= 1.5:
        parser.error("Use a .blend file and an arm scale between 0.5 and 1.5")
    if output.exists():
        parser.error(f"Output already exists: {output}")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    build(args.arm_scale,args.detail)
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
