# SPDX-License-Identifier: GPL-3.0-only
"""Body-direction, finger, shape-key and weighted sole adapters for Blender FK rigs."""

import json
import math
import bpy
from mathutils import Matrix, Quaternion, Vector

SIDES = ("left", "right")
DIGITS = ("thumb", "index", "middle", "ring", "little")
FINGERS = {f"{side}_{digit}_{n+1}": (side, 1+4*d+n)
           for side in SIDES for d,digit in enumerate(DIGITS) for n in range(3)}
NAMES = {key: side.title()+"Hand"+("Pinky" if digit=="little" else digit.title())+str(n)
         for key in FINGERS for side,digit,n in [key.split("_")]}
PARTS = {"upper_arm":"UpperArm", "forearm":"LowerArm", "thigh":"UpperLeg",
         "shin":"LowerLeg", "foot":"Foot"}
FACE = ("blink","open","smile","round","brow_up","brow_down")
BASIS = Quaternion((1,0,0), math.pi/2)


def validate(detail, count):
    if any(len(detail[k]) != count for k in ("poses","native_hands","support")):
        raise ValueError("Detail tracks must match the body clock")
    face = detail["face"]
    if tuple(face["channels"]) != FACE or any(len(face[k]) != count for k in
                                               ("values","observed","generated_blink")):
        raise ValueError("Face track does not match the body clock")
    if any(len(v)!=6 or not all(math.isfinite(x) and 0 <= x <= 1 for x in v) for v in face["values"]):
        raise ValueError("Bad expression values")
    for hands in detail["native_hands"]:
        for hand in hands.values():
            basis = Matrix(hand["basis"])
            if len(basis) != 3 or not abs(basis.determinant()-1) < .01:
                raise ValueError("Invalid palm basis")
            for ray,weight in hand["directions"].values():
                if len(ray)!=3 or not abs(Vector(ray).length-1)<.01 or not 0 <= weight <= 1:
                    raise ValueError("Invalid finger direction")
    if any(not math.isfinite(s["lift_pixels"]) or s["lift_pixels"]<0 for s in detail["support"]):
        raise ValueError("Invalid ground track")


def palms(mapped):
    output = {}
    for side in SIDES:
        keys = [side+"_"+digit+"_1" for digit in DIGITS[1:]]
        if side+"_hand" not in mapped or not all(key in mapped for key in keys):
            continue
        anchors = [mapped[k].bone.head_local for k in keys]
        across = (anchors[0]-anchors[-1]).normalized()
        forward = sum(anchors, Vector())/4 - mapped[side+"_hand"].bone.head_local
        along = (forward-across*forward.dot(across)).normalized()
        if across.cross(along).length > .99:
            output[side] = Matrix((across, along, across.cross(along))).transposed().to_quaternion()
    return output


def calibrated_directions(detail, i, deltas):
    pose = detail["poses"][i]
    for side in SIDES:
        for part,segment in PARTS.items():
            ray = pose["directions"].get(side+segment) if pose else None
            deltas[side+"_"+part] = (BASIS @ Vector(ray)).normalized() if ray else None
        target = detail["native_hands"][i].get(side)
        if target and target["wrist_weight"] > 0:
            deltas[side+"_hand"] = Matrix(target["basis"]).col[1].copy()


def orientation(key, base, rest, rotation, detail, i, transfer, mapped, palm_rest, shown):
    side = key.split("_")[0]
    contact = detail["support"][i]
    if key == "head":
        q = (detail["poses"][i] or {}).get("rotations",{}).get("head")
        if q:
            x,y,z,w = q
            return transfer @ BASIS @ Quaternion((w,x,y,z)) @ BASIS.inverted() @ rest
    if key.endswith("_foot") and rotation:
        j = SIDES.index(side)
        weight = max(contact.get("flat_weight",contact["flat"])[j], contact["profile"][j])
        if weight and contact["lift_pixels"] == 0:
            up = Vector((0,0,1))
            turn = (rotation @ rest.inverted() @ up).rotation_difference(up)
            rotation = Quaternion(turn.axis,min(turn.angle, math.radians(22))*weight) @ rotation
        return base.slerp(rotation, contact.get("foot_follow",[1,1])[j])
    if side not in palm_rest:
        return rotation
    hand = detail["native_hands"][i].get(side, {})
    if key.endswith("_hand"):
        desired = rotation or base
        if hand:
            target = transfer @ Matrix(hand["basis"]).to_quaternion() @ palm_rest[side].inverted() @ rest
            amount = min(1., .68/max(.001,desired.rotation_difference(target).angle))*hand["wrist_weight"]
            desired = desired.slerp(target,amount)
        shown[side] = desired @ rest.inverted() @ palm_rest[side]
        return desired
    if key in FINGERS and side in shown:
        point = FINGERS[key][1]
        goal = hand.get("directions",{}).get(str(point))
        if not goal:
            return base
        ray,weight = goal
        bone = mapped[key].bone
        axis = base @ rest.inverted() @ (bone.tail_local-bone.head_local)
        swing = axis.rotation_difference(shown[side] @ Vector(ray))
        limit = 1.25 if point % 4 == 1 else 1.65
        return Quaternion(swing.axis, min(swing.angle, limit)*weight) @ base
    return rotation


def apply_face(rig, detail, ticks, face_map):
    face = detail["face"]
    mapping = json.loads(face_map.read_bytes()) if face_map else {key:key for key in FACE}
    if not isinstance(mapping,dict) or mapping.keys()-set(FACE):
        raise ValueError("Face map keys must be one of "+", ".join(FACE))
    used = set()
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH" or not obj.data.shape_keys or not any(
                m.type=="ARMATURE" and m.object==rig for m in obj.modifiers):
            continue
        keys = obj.data.shape_keys
        pairs = []
        for index,channel in enumerate(FACE):
            names = mapping.get(channel,[])
            for name in [names] if isinstance(names,str) else names:
                if name in keys.key_blocks:
                    pairs.append((index,keys.key_blocks[name]))
        if not pairs:
            continue
        for index,key in pairs:
            used.add(FACE[index])
            for tick,v in zip(ticks,face["values"],strict=True):
                key.value = float(v[index])
                key.keyframe_insert("value",frame=tick,group="Expressions")
        animation = keys.animation_data
        changed = {key.path_from_id("value") for _,key in pairs}
        for layer in animation.action.layers:
            for strip in layer.strips:
                bag = strip.channelbag(animation.action_slot)
                if bag:
                    for curve in bag.fcurves:
                        if curve.data_path in changed:
                            for k in curve.keyframe_points:
                                k.interpolation = "LINEAR"
    if face_map and mapping.keys()-used:
        raise ValueError("Unmatched expression channels: "+str(sorted(mapping.keys()-used)))
    rig["face_channels"] = ",".join(sorted(used))
    rig["measured_face_frames"] = sum(face["observed"])
    rig["generated_blink_frames"] = sum(face["generated_blink"])
    print("Expression channels:", sorted(used))


def sole_masks(rig, mapped):
    masks = []
    for side in SIDES:
        candidates = []
        foot = mapped.get(side+"_foot")
        if foot:
            names = {bone.name for bone in [foot]+list(foot.children_recursive)}
            for obj in bpy.context.scene.objects:
                if obj.type != "MESH" or not any(m.type=="ARMATURE" and m.object==rig and m.show_viewport
                                                 for m in obj.modifiers):
                    continue
                groups = {g.index for g in obj.vertex_groups if g.name in names}
                if not groups:
                    continue
                indices = [v.index for v in obj.data.vertices
                           if sum(g.weight for g in v.groups if g.group in groups) >= .5]
                if indices:
                    candidates.append((obj,indices))
        masks.append(candidates)
    return masks


def ground(rig, mapped, detail, ticks):
    """Solve Z from evaluated weighted vertices. Preserve observed jumps and unknown intervals."""
    scene = bpy.context.scene
    groups = sole_masks(rig, mapped)
    if not all(groups):
        print("Ground skipped: both weighted foot meshes are required")
        return
    if rig.parent:
        raise ValueError("Grounding requires a top-level armature. Use --no-ground for a parented rig.")
    base = rig.location.copy()
    height = sum((rig.matrix_world.to_3x3() @ (mapped[k].bone.tail_local-mapped[k].bone.head_local)).length
                 for k in ("left_thigh","left_shin"))
    offsets = []
    for i,tick in enumerate(ticks):
        scene.frame_set(math.floor(tick),subframe=tick-math.floor(tick))
        item = detail["support"][i]
        pose = detail["poses"][i]
        if not pose or not pose.get("torso") or not any(item["seen"]):
            offsets.append(None)
            continue
        graph = bpy.context.evaluated_depsgraph_get()
        z = []
        for meshes in groups:
            low = math.inf
            for obj,indices in meshes:
                evaluated = obj.evaluated_get(graph)
                verts = evaluated.data.vertices
                if len(verts)!=len(obj.data.vertices):
                    raise ValueError("Apply topology-changing modifiers first or use --no-ground")
                row = evaluated.matrix_world[2]
                low = min(low, min(row.xyz.dot(verts[j].co)+row.w for j in indices))
            z.append(low)
        lift = item["lift_pixels"] * (.54*height / max(1.,pose["torso"]))
        offsets.append(lift-min(z))
    # Unknown frames keep the preceding offset inside the current continuous shot.
    previous = 0.
    owners = detail["foot_evidence"]["owners"]
    for i,(tick,offset) in enumerate(zip(ticks,offsets,strict=True)):
        if detail["foot_evidence"]["cuts"][i] or (i and owners[i]!=owners[i-1]):
            previous = 0.
        if offset is not None:
            previous = offset
        rig.location.z = base.z + previous
        rig.keyframe_insert("location",index=2,frame=tick,group="Sole contact")
    rig["sole_frames"] = sum(v is not None for v in offsets)
    print("Weighted sole frames:", rig["sole_frames"])
