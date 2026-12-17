# SPDX-License-Identifier: GPL-3.0-only
"""Apply a skeleton-motion/v1 track to a rigged character in Blender."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rig_detail


CORE = {
    "hips": "Hips", "spine": "Spine",
    "left_upper_arm": "LeftArm", "left_forearm": "LeftForeArm",
    "right_upper_arm": "RightArm", "right_forearm": "RightForeArm",
    "left_thigh": "LeftUpLeg", "left_shin": "LeftLeg",
    "right_thigh": "RightUpLeg", "right_shin": "RightLeg",
}
OPTIONAL = {
    "left_hand": "LeftHand", "right_hand": "RightHand",
    "left_foot": "LeftFoot", "right_foot": "RightFoot",
}
UP = Vector((0, 0, 1))


def unit(vector):
    return vector.normalized() if vector.length > 1e-6 else None


def axis_frame(right, up):
    x = unit(right)
    if x is None:
        return None
    y = unit(up.cross(x))
    if y is None:
        return None
    return Matrix((x, y, x.cross(y))).transposed().to_quaternion()


def directions(points):
    def delta(first, second):
        if points.get(first) is None or points.get(second) is None:
            return None
        return unit(points[second] - points[first])

    result = {}
    for side in ("left", "right"):
        for bone, first, second in (
            ("upper_arm", "shoulder", "elbow"), ("forearm", "elbow", "wrist"),
            ("thigh", "hip", "knee"), ("shin", "knee", "ankle"),
            ("foot", "heel", "foot_index"),
        ):
            result[f"{side}_{bone}"] = delta(f"{side}_{first}", f"{side}_{second}")
        wrist, index, pinky = (points.get(f"{side}_{part}") for part in ("wrist", "index", "pinky"))
        result[f"{side}_hand"] = (
            unit((index + pinky) / 2 - wrist) if None not in (wrist, index, pinky) else None
        )
    return result


def body_axes(points):
    ls, rs, lh, rh = (points.get(name) for name in (
        "left_shoulder", "right_shoulder", "left_hip", "right_hip",
    ))
    if None in (ls, rs, lh, rh):
        return None
    return rh - lh, rs - ls, (ls + rs - lh - rh) / 2


def load_motion(path):
    raw = path.read_bytes()
    data = json.loads(raw)
    if not isinstance(data, dict) or data.get("schema") not in ("skeleton-motion/v1","skeleton-motion/v2"):
        raise ValueError("Expected a skeleton-motion track from the video extractor")
    if data.get("coordinates") != "mediapipe-world-x-right-y-down-z-away":
        raise ValueError("Unsupported motion coordinate convention")
    if not isinstance(data.get("frames"), list) or len(data["frames"]) < 2:
        raise ValueError("A motion file needs at least two frames")

    output = []
    previous = -1.0
    previous_index = -1
    for frame in data["frames"]:
        seconds, index = frame["source_seconds"], frame["frame_id"]
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0 or seconds <= previous:
            raise ValueError("Motion timestamps must be finite, nonnegative and increasing")
        if type(index) is not int or index <= previous_index:
            raise ValueError("Motion frame IDs must increase")
        previous, previous_index = seconds, index
        points = {}
        for name, point in frame["joints"].items():
            if point is None:
                continue
            if (not isinstance(point, list) or len(point) != 3
                    or any(type(value) not in (int, float) or not math.isfinite(value) for value in point)):
                raise ValueError(f"Invalid coordinate in frame {index}: {name}")
            x, y, z = point
            points[name] = Vector((x, z, -y))
        output.append((seconds, points))
    detail = data if data["schema"] == "skeleton-motion/v2" else None
    if detail:
        rig_detail.validate(detail,len(output))
    return output, hashlib.sha256(raw).hexdigest(), detail


def import_character(path):
    if not path.is_file():
        raise ValueError(f"Character file not found: {path}")
    extension = path.suffix.lower()
    if extension == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        if extension == ".fbx":
            bpy.ops.import_scene.fbx(filepath=str(path))
        elif extension in {".glb", ".gltf"}:
            bpy.ops.import_scene.gltf(filepath=str(path))
        else:
            raise ValueError("Use a rigged .blend, .fbx, .glb or .gltf file")
    return [obj for obj in bpy.context.view_layer.objects if obj.type == "ARMATURE"]


def load_rig(path, name):
    rigs = import_character(path)
    if name:
        rigs = [obj for obj in rigs if obj.name == name]
    if len(rigs) != 1:
        raise ValueError("Select one armature with --armature. Use --list-bones to see the available armatures")
    rig = rigs[0]
    geometry = [obj for obj in bpy.context.scene.objects if obj.type == "MESH" and any(
        modifier.type == "ARMATURE" and modifier.object == rig and modifier.show_viewport
        for modifier in obj.modifiers
    )]
    if not geometry:
        raise ValueError("The selected armature has no visible Armature modifier binding it to a mesh")
    return rig


def map_bones(rig, path, detailed=False):
    bones = rig.pose.bones
    known = CORE | OPTIONAL
    if detailed:
        known.update(rig_detail.NAMES,head="Head")
    if path is not None:
        names = json.loads(path.read_bytes())
        if not isinstance(names, dict) or names.keys() - known.keys():
            raise ValueError("Bone map must be an object using the documented semantic keys")
    else:
        # The namespace before a colon can vary across FBX files.
        normalized = {}
        for bone in bones:
            normalized.setdefault(bone.name.rsplit(":", 1)[-1].lower(), []).append(bone.name)
        names = {}
        for key, mixamo in known.items():
            direct = bones.get(key)
            candidates = normalized.get(mixamo.lower(), []) + normalized.get("mixamorig" + mixamo.lower(), [])
            if direct:
                names[key] = direct.name
            elif len(candidates) == 1:
                names[key] = candidates[0]

    missing = CORE.keys() - names.keys()
    if missing:
        raise ValueError(f"Map these bones with --map: {', '.join(sorted(missing))}")
    if any(not isinstance(name, str) or name not in bones for name in names.values()):
        raise ValueError("Bone map contains a name absent from the selected armature")
    if len(set(names.values())) != len(names):
        raise ValueError("A target bone may be mapped only once")

    mapped = {key: bones[name] for key, name in names.items()}
    chains = [("hips", "spine")]
    for side in ("left", "right"):
        chains.extend([
            ("spine", f"{side}_upper_arm"), (f"{side}_upper_arm", f"{side}_forearm"),
            ("hips", f"{side}_thigh"), (f"{side}_thigh", f"{side}_shin"),
            (f"{side}_forearm", f"{side}_hand"), (f"{side}_shin", f"{side}_foot"),
        ])
    for parent, child in chains:
        if child in mapped and mapped[parent] not in mapped[child].parent_recursive:
            raise ValueError(f"The mapped {child} must descend from {parent}")
    for key,(side,_) in rig_detail.FINGERS.items():
        if key in mapped and mapped.get(side+"_hand") not in mapped[key].parent_recursive:
            raise ValueError(f"Map {key} below the corresponding hand")
    influencing = set(mapped.values()) | {p for b in mapped.values() for p in b.parent_recursive}
    for bone in influencing:
        if any(not c.mute and c.influence > 0 for c in bone.constraints):
            raise ValueError(f"Use a deform rig without active control constraints on {bone.name}")
    if any(not c.mute and c.influence > 0 for c in rig.constraints):
        raise ValueError("Use an armature without active object constraints")
    animation = rig.animation_data
    if animation:
        paths = tuple(bone.path_from_id() + "." for bone in influencing)
        transforms = {"location", "rotation_euler", "rotation_quaternion", "rotation_axis_angle", "scale"}
        for driver in animation.drivers:
            if not driver.mute and (driver.data_path in transforms or driver.data_path.startswith(paths)):
                raise ValueError(f"Use an armature without drivers overriding {driver.data_path}")
    return mapped


def rest_axes(mapped):
    points = {
        f"{side}_{joint}": mapped[f"{side}_{bone}"].bone.head_local.copy()
        for side in ("left", "right")
        for joint, bone in (("hip", "thigh"), ("shoulder", "upper_arm"))
    }
    return body_axes(points)


def rest_directions(mapped):
    references = {}
    for side in ("left", "right"):
        for part, following in (
            ("upper_arm", "forearm"), ("forearm", "hand"), ("thigh", "shin"),
            ("shin", "foot"), ("hand", None), ("foot", None),
        ):
            key = f"{side}_{part}"
            if key in mapped:
                bone = mapped[key].bone
                child = mapped.get(f"{side}_{following}")
                tip = child.bone.head_local if child else bone.tail_local
                references[key] = unit(tip - bone.head_local)
                if references[key] is None:
                    raise ValueError(f"Mapped bone has no usable rest direction: {bone.name}")
    return references


def source_to_rig(rig, target_axes, frames):
    transform = rig.matrix_world.to_3x3()
    scales = [axis.length for axis in transform.col]
    if transform.determinant() <= 0 or not math.isclose(min(scales), max(scales), rel_tol=1e-4):
        raise ValueError("The armature needs a positive, uniform object scale")
    rotation = rig.matrix_world.to_quaternion()
    def horizontal(vector):
        return unit(vector - UP * vector.dot(UP))

    target_right = horizontal(rotation @ target_axes[0])
    if target_right is None or (rotation @ target_axes[2]).dot(UP) <= 0:
        raise ValueError("The target armature must be upright in the scene")
    for _, points in frames:
        axes = body_axes(points)
        if axes is not None:
            source_right = horizontal(axes[0])
            if source_right is not None:
                angle = math.atan2(UP.dot(source_right.cross(target_right)), source_right.dot(target_right))
                return rotation.inverted() @ Matrix.Rotation(angle, 3, "Z").to_quaternion()
    raise ValueError("The motion does not have a usable torso orientation")


def torso_rotations(points, mapped, rest_body, transfer):
    desired = {}
    axes = body_axes(points)
    if axes is not None:
        hips, shoulders, up = axes
        for name, side_axis in (("hips", hips), ("spine", shoulders)):
            observed = axis_frame(side_axis, up)
            if observed is not None:
                rest = mapped[name].bone.matrix_local.to_quaternion()
                desired[name] = transfer @ observed @ rest_body[name].inverted() @ rest
    return desired


def bake_motion(rig, mapped, frames, digest, fps, detail=None, face_map=None, no_ground=False):
    context = bpy.context
    scene = context.scene
    target_axes = rest_axes(mapped)
    context.view_layer.update()
    transfer = source_to_rig(rig, target_axes, frames)
    rest_body = {
        "hips": axis_frame(target_axes[0], target_axes[2]),
        "spine": axis_frame(target_axes[1], target_axes[2]),
    }
    if any(q is None for q in rest_body.values()):
        raise ValueError("The mapped rest pose needs separate hips and shoulders")
    references = rest_directions(mapped)
    by_name = {bone.name: key for key, bone in mapped.items()}
    ordered = sorted(rig.pose.bones, key=lambda bone: len(bone.parent_recursive))
    rest = {bone.name: bone.bone.matrix_local.copy() for bone in ordered}
    identity = Matrix.Identity(4)
    previous = {}
    observed_counts = dict.fromkeys(mapped, 0)

    animation = rig.animation_data_create()
    if animation.action:
        animation.action.use_fake_user = True
    animation.action = None
    animation.use_nla = False
    action = bpy.data.actions.new("Video Motion")
    action["motion_sha256"] = digest
    animation.action = action
    rig.data.pose_position = "POSE"
    for bone in ordered:
        bone.matrix_basis = identity
        if bone.name in by_name:
            bone.rotation_mode = "QUATERNION"

    scene.render.fps = fps
    scene.render.fps_base = 1
    scene.frame_start = 1
    scene.frame_end = math.ceil(1 + (frames[-1][0] - frames[0][0]) * fps - 1e-8)
    ticks = []
    palms = rig_detail.palms(mapped) if detail else {}
    for i,(seconds, points) in enumerate(frames):
        frame = 1 + (seconds - frames[0][0]) * fps
        ticks.append(frame)
        target = torso_rotations(points, mapped, rest_body, transfer)
        deltas = directions(points)
        shown = {}
        if detail:
            if i and (detail["foot_evidence"]["cuts"][i] or
                      detail["foot_evidence"]["owners"][i]!=detail["foot_evidence"]["owners"][i-1]):
                previous.clear()
            rig_detail.calibrated_directions(detail,i,deltas)
        pose = {}
        for bone in ordered:
            name = bone.name
            parent = bone.parent
            matrices = {"parent_matrix": pose[parent.name], "parent_matrix_local": rest[parent.name]} if parent else {}
            base = bone.bone.convert_local_to_pose(identity, rest[name], **matrices)
            key = by_name.get(name)
            if key is None:
                pose[name] = base
                continue

            rotation = target.get(key)
            if key in references and deltas[key] is not None:
                baseline = base.to_quaternion()
                bone_rest = rest[name].to_quaternion()
                current = baseline @ bone_rest.inverted() @ references[key]
                rotation = current.rotation_difference(transfer @ deltas[key]) @ baseline

            if detail:
                rotation = rig_detail.orientation(key,base.to_quaternion(),rest[name].to_quaternion(),
                                                   rotation,detail,i,transfer,mapped,palms,shown)
            last = previous.get(key)
            if rotation is not None:
                local = (base.to_quaternion().inverted() @ rotation).normalized()
                if last is not None and local.dot(last) < 0:
                    local.negate()
                observed_counts[key] += 1
            else:
                local = last if last is not None else identity.to_quaternion()
            previous[key] = local
            bone.rotation_quaternion = local
            bone.keyframe_insert(data_path="rotation_quaternion", frame=frame, group=name)
            pose[name] = bone.bone.convert_local_to_pose(local.to_matrix().to_4x4(), rest[name], **matrices)

    if detail:
        rig_detail.apply_face(rig,detail,ticks,face_map)
        if not no_ground:
            rig_detail.ground(rig,mapped,detail,ticks)
        rig["finger_bones"] = sum(key in mapped for key in rig_detail.FINGERS)
        print("Finger bones:", rig["finger_bones"], "palm bindings:", sorted(palms))
    for layer in action.layers:
        for strip in layer.strips:
            bag = strip.channelbag(animation.action_slot)
            if bag is not None:
                for curve in bag.fcurves:
                    for keyframe in curve.keyframe_points:
                        keyframe.interpolation = "LINEAR"

    scene.frame_set(1)
    if rig.visible_get():
        for obj in context.selected_objects:
            obj.select_set(False)
        rig.select_set(True)
        context.view_layer.objects.active = rig
    action["source_frame_count"] = len(frames)
    return observed_counts


def list_bones(path):
    result = {
        rig.name: [bone.name for bone in rig.data.bones]
        for rig in import_character(path)
    }
    if not result:
        raise ValueError("No armature found. Use a character with a human rig and a skinned mesh")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def save_project(output):
    # Install into a filename reserved by this process, so existing projects are safe.
    with output.open("xb"):
        pass
    try:
        bpy.context.preferences.filepaths.save_version = 0
        result = bpy.ops.wm.save_as_mainfile(filepath=str(output), relative_remap=True)
        if "FINISHED" not in result or output.stat().st_size == 0:
            raise RuntimeError("Blender did not write the project")
    except BaseException:
        output.unlink(missing_ok=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--character", required=True, type=Path, help="rigged .blend, .fbx, .glb or .gltf")
    parser.add_argument("--list-bones", action="store_true", help="show armature and bone names")
    parser.add_argument("--motion", type=Path, help="motion JSON from the video extractor")
    parser.add_argument("--map", type=Path, help="optional JSON mapping semantic joints to target bone names")
    parser.add_argument("--face-map", type=Path, help="expression channel to shape key names (v2)")
    parser.add_argument("--no-ground", action="store_true", help="skip weighted foot mesh correction")
    parser.add_argument("--armature", help="exact target armature object name, when there are several")
    parser.add_argument("--fps", type=int, default=30, help="output timeline FPS. Animation keeps source speed")
    parser.add_argument("--out", type=Path, help="new editable Blender project")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if args.list_bones:
        list_bones(args.character.resolve())
        return
    if args.motion is None or args.out is None or args.out.suffix.lower() != ".blend":
        parser.error("--motion and --out (a new .blend file) are required")
    if not 1 <= args.fps <= 120:
        parser.error("--fps must be between 1 and 120")
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")

    output = args.out.resolve()
    frames, digest, detail = load_motion(args.motion)
    rig = load_rig(args.character.resolve(), args.armature)
    mapped = map_bones(rig, args.map, bool(detail))
    counts = bake_motion(rig, mapped, frames, digest, args.fps,detail,args.face_map,args.no_ground)
    save_project(output)
    print(f"Saved {output} with {len(frames)} source samples on {len(mapped)} bones")
    print("Rotation updates per bone (including estimated directions): " + json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"Blender export failed: {error}", file=sys.stderr)
        raise RuntimeError("Could not export motion") from None
