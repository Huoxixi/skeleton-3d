# SPDX-License-Identifier: GPL-3.0-only
"""Restore an observed opening on a previously baked stage without rebinding the dancer."""
import argparse
import json
from pathlib import Path
import struct
import sys

import bpy
import numpy as np
from mathutils import Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from native_anon_contact_geometry import RenderSurfaces, surface
from native_anon_contact_ik import apply_deltas, world_bones
from native_anon_sole import sole_patches
from render_local_dance_avatar import BASIS, LIMBS


def restore(scene, rig, shoe, request_path, recovery_path):
    request = json.loads(Path(request_path).read_bytes())
    recovered = json.loads(Path(recovery_path).read_bytes())
    if 'rows' in recovered:
        if (recovered['source_sha256'] != request['source_sha256'] or
                len(recovered['rows']) != len(request['rows'])):
            raise ValueError("The two passes must use the same clip")
        recovered = {str(i): dict(owner=row['track_id'], observation=row, pose=pose)
                     for i, ((row, _), pose) in enumerate(zip(recovered['rows'], recovered['poses'], strict=True))
                     if row and pose}
    poses = request['poses']
    anchor = next((i for i, pose in enumerate(poses) if pose), None)
    first = scene.frame_start
    if not anchor or not request['rows'][anchor][0]:
        raise ValueError('Expected a missing prefix followed by a tracked pose')
    owner = request['rows'][anchor][0]['track_id']
    if any(str(i) not in recovered or recovered[str(i)]['owner'] != owner for i in range(anchor)):
        raise ValueError('A continuous observed opening from the same person is required')
    reference = poses[anchor]['directions']
    observations = [recovered[str(i)]['observation'] for i in range(anchor)] + [request['rows'][anchor][0]]
    ankles = np.array([np.array(o['kpts_xy'])[[15, 16]] for o in observations])
    legible = np.array([o['joint_eligibility'][15:17] for o in observations]).all(axis=0)
    # Only anchor a shoe that stays low and at rest in the observed opening.
    box_height = np.median([o['box'][3]-o['box'][1] for o in observations]) / 480
    drift = np.max(np.linalg.norm((ankles-ankles[-1])*[640/480, 1], axis=2), axis=0)
    low = np.max(ankles[:, :, 1].max(axis=1, keepdims=True)-ankles[:, :, 1], axis=0)
    stable = legible & (drift < .04*box_height) & (low < .055*box_height)
    stance = int(np.argmin(np.where(stable, drift, np.inf))) if stable.any() else None
    graph = bpy.context.evaluated_depsgraph_get()
    view = RenderSurfaces([shoe])
    root = rig.parent
    if root.parent or root.delta_location.length > 1e-7:
        raise ValueError('Expected a stage root with free world translation')
    try:
        patches = sole_patches(rig, shoe, graph)
        scene.frame_set(first+anchor)
        fixed = surface(shoe, graph)
        contact = fixed[patches[stance][1]].mean(0) if stance is not None else None
        source_basis = rig.matrix_world.to_quaternion() @ BASIS
        for i in range(anchor):
            scene.frame_set(first+i)
            directions = recovered[str(i)]['pose']['directions']
            solutions = []
            for side, suffix in (('left', '.L'), ('right', '.R')):
                for roles in (('UpperArm','LowerArm','Hand'), ('UpperLeg','LowerLeg','Foot')):
                    names = [LIMBS[role]+suffix for role in roles]
                    source = world_bones(rig, names)
                    turns = []
                    for role in roles:
                        key = side+role
                        if key in reference and key in directions:
                            a = source_basis @ Vector(reference[key])
                            b = source_basis @ Vector(directions[key])
                            turns.append(a.rotation_difference(b))
                        else:
                            turns.append(turns[-1] if turns else Quaternion())
                    solutions.append((names, source, turns))
            for names, source, turns in solutions:
                apply_deltas(rig, names, source, turns, first+i)
        offsets = []
        for i in range(anchor):
            scene.frame_set(first+i)
            mesh = surface(shoe, graph)
            shift = np.zeros(3)
            if stance is not None:
                shift[:2] = (contact-mesh[patches[stance][1]].mean(0))[:2]
                shift[2] = fixed[:, 2].min() - mesh[:, 2].min()
            offsets.append(shift)
        for i, delta in enumerate([*offsets, np.zeros(3)]):
            root.delta_location = delta
            root.keyframe_insert('delta_location', frame=first+i, group='Observed opening support')
    finally:
        view.restore()
        scene.frame_set(first)
    return anchor, stance


def rebake_opening_skirt(scene, rig, skirt, anchor, output):
    """Rebake cloth on the recovered legs and join it to the original cache at the seam."""
    from native_anon_hair_contact import points
    from render_local_dance_avatar import clear_cache
    first, last = scene.frame_start, scene.frame_end
    join = first+anchor
    end = min(last, join+1)
    cache = next(m for m in skirt.modifiers if m.type == 'MESH_CACHE' and m.show_render)
    cloth = next(m for m in skirt.modifiers if m.type == 'CLOTH')
    armature = next(m for m in skirt.modifiers if m.type == 'ARMATURE')
    cache_path = Path(bpy.path.abspath(cache.filepath))
    header = struct.Struct('<12siiffi')
    with cache_path.open('rb') as stream:
        tag, version, vertices, start, step, samples = header.unpack(stream.read(header.size))
    if ((tag.rstrip(b'\0'), version, vertices, start, step) !=
            (b'POINTCACHE2', 1, len(skirt.data.vertices), 1., 1.) or samples < end):
        raise ValueError('Expected the native skirt cache sampled once per frame from frame one')
    previous = np.memmap(cache_path, dtype='<f4', mode='r', offset=header.size, shape=(samples, vertices, 3))
    modifiers = list(skirt.modifiers)
    post = [(m,m.show_viewport) for m in modifiers[modifiers.index(cloth)+1:]]
    scene.frame_set(first)
    for name in [LIMBS[part]+side for part in ('UpperLeg','LowerLeg','Foot') for side in ('.L','.R')]:
        rig.pose.bones[name].keyframe_insert('rotation_quaternion', frame=1, group=name)
    clear_cache(cloth.point_cache, end)
    cloth.point_cache.use_disk_cache = False
    cache.show_viewport = cache.show_render = False
    armature.show_viewport = cloth.show_viewport = True
    scene.frame_start, scene.frame_end = 1, end
    graph = bpy.context.evaluated_depsgraph_get()
    try:
        for mod, _ in post:
            mod.show_viewport = False
        scene.frame_set(1)
        with bpy.context.temp_override(point_cache=cloth.point_cache, object=skirt, active_object=skirt):
            result = bpy.ops.ptcache.bake(bake=True)
        if 'FINISHED' not in result or not cloth.point_cache.is_baked:
            raise ValueError('Failed to bake the opening skirt')
        with output.open('wb') as stream:
            stream.write(struct.pack('<12siiffi', b'POINTCACHE2\0', 1, len(skirt.data.vertices), 1., 1., end))
            for f in range(1,end+1):
                scene.frame_set(f)
                cloth_xyz = points(skirt.evaluated_get(graph).data)
                w = np.clip((join-f) / 3, 0, 1)
                w = w*w*(3-2*w)
                xyz = previous[f-1]*(1-w) + cloth_xyz*w
                stream.write(xyz.astype('<f4').tobytes())
    finally:
        scene.frame_start, scene.frame_end = first,last
        for mod, enabled in post:
            mod.show_viewport = enabled
        armature.show_viewport = cloth.show_viewport = False
        cache.show_viewport = cache.show_render = True
        scene.frame_set(first)
    cache.filepath = str(output.resolve())


if __name__ == '__main__':
    from render_dance_subframes import prepare, preserve_subframe_contact
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rig', required=True)
    parser.add_argument('--shoe', required=True)
    parser.add_argument('--skirt', required=True)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--recovery', type=Path, required=True)
    parser.add_argument('--camera-path', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    scene = bpy.context.scene
    rig, shoe = scene.objects[args.rig], scene.objects[args.shoe]
    anchor, _ = restore(scene, rig, shoe, args.request, args.recovery)
    args.output.mkdir(exist_ok=False, parents=True)
    rebake_opening_skirt(scene, rig, scene.objects[args.skirt], anchor, args.output / 'opening-skirt.pc2')
    first, last, _ = prepare(scene, args.camera_path)
    stop = min(last, first+anchor+1)
    preserve_subframe_contact(scene, first, stop, rig.parent, shoe)
    scene.frame_start, scene.frame_end, scene.frame_step = 2*first, 2*stop-1, 1
    scene.render.filepath = str(args.output.resolve() / 'f')
    bpy.ops.render.render(animation=True)
