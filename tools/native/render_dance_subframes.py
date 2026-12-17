# SPDX-License-Identifier: GPL-3.0-only
"""Render the half-frame poses of a baked solo dance from its approved camera."""
import argparse
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_stable_solo_dance import portrait_camera


def continuous_rotation_curves(rig):
    """Join sampled rotation channels with bounded tangents; keep every authored key."""
    action = rig.animation_data.action
    slot = rig.animation_data.action_slot
    count = 0
    for layer in action.layers:
        for strip in layer.strips:
            bag = strip.channelbag(slot)
            if bag is None:
                continue
            for curve in bag.fcurves:
                keys = curve.keyframe_points
                if not curve.data_path.endswith('.rotation_quaternion') or len(keys) < 3:
                    continue
                if any(key.interpolation != 'LINEAR' for key in keys):
                    continue
                xy = np.empty(2 * len(keys), dtype=np.float32)
                keys.foreach_get('co', xy)
                x, y = xy.reshape(-1, 2).astype(float).T
                width = np.diff(x)
                if np.any(width <= 0):
                    continue
                slope = np.diff(y) / width
                if not np.any(slope):
                    continue
                tangent = np.zeros(len(x))
                # A zero at reversals preserves extrema. The harmonic mean limits
                # overshoot either side of a sharp change in angular velocity.
                a, b = slope[:-1], slope[1:]
                same = a * b > 0
                tangent[1:-1][same] = 2 * a[same] * b[same] / (a[same] + b[same])
                tangent[[0, -1]] = slope[[0, -1]]
                left = np.r_[width[0], width] / 3
                right = np.r_[width, width[-1]] / 3
                for key in keys:
                    key.interpolation = 'BEZIER'
                    key.handle_left_type = key.handle_right_type = 'FREE'
                keys.foreach_set('handle_left', np.column_stack((x-left, y-left*tangent)).astype('f').ravel())
                keys.foreach_set('handle_right', np.column_stack((x+right, y+right*tangent)).astype('f').ravel())
                curve.update()
                count += 1
    return count


def prepare(scene, camera_path):
    original = scene.camera
    first, last = scene.frame_start, scene.frame_end
    scene.frame_set(first)
    pose = original.matrix_world.copy()
    image_size = (scene.render.resolution_x, scene.render.resolution_y)
    frame = np.asarray(original.data.view_frame(scene=scene))
    unit = np.ptp(frame[:, 0]) / image_size[0]
    with np.load(camera_path) as track:
        path = [track[key] for key in ('x', 'y', 'width')]
    if any(len(channel) != last-first+1 for channel in path) or original.data.type != 'ORTHO':
        raise ValueError('The portrait camera must match the source timeline and orthographic stage')
    portrait_camera(scene, original, pose, image_size, unit, path, first)
    for obj in scene.objects:
        for modifier in obj.modifiers:
            if modifier.type == 'MESH_CACHE' and modifier.show_render:
                modifier.interpolation = 'LINEAR'
    rigs = [obj for obj in scene.objects if obj.type == 'ARMATURE' and
            obj.animation_data and obj.animation_data.action]
    curves = sum(continuous_rotation_curves(rig) for rig in rigs)
    scene.render.frame_map_old = 1
    scene.render.frame_map_new = 2
    scene.render.fps *= 2
    scene.render.image_settings.file_format = 'JPEG'
    scene.render.image_settings.quality = 97
    scene.eevee.taa_render_samples = 4
    scene.render.use_persistent_data = True
    return first, last, curves


def preserve_subframe_contact(scene, first, last, actor_root, shoe):
    """Keep the interpolated visible sole at the height of the native support path."""
    from native_anon_contact_geometry import RenderSurfaces, surface
    if actor_root.parent is not None or shoe not in actor_root.children_recursive:
        raise ValueError('The shoe must belong to the top-level actor')
    graph = bpy.context.evaluated_depsgraph_get()
    display = RenderSurfaces([shoe])
    bottom, units_per_pixel = [], []
    try:
        for frame in range(2*first, 2*last+1):
            scene.frame_set(frame)
            bottom.append(surface(shoe, graph)[:, 2].min())
            units_per_pixel.append(scene.camera.data.ortho_scale / scene.render.resolution_x)
    finally:
        display.restore()
    bottom = np.asarray(bottom)
    delta = .5*(bottom[:-2:2]+bottom[2::2]) - bottom[1::2]
    corrected = np.abs(delta) > .5*np.asarray(units_per_pixel[1::2])
    support = bpy.data.objects.new('Subframe support height', None)
    scene.collection.objects.link(support)
    actor_root.parent = support
    for index in np.flatnonzero(corrected):
        t = first + int(index)
        for at, offset in ((t, 0.), (t+.5, delta[index]), (t+1, 0.)):
            support.location.z = offset
            support.keyframe_insert('location', index=2, frame=at)
    if support.animation_data:
        # Spline overshoot must not move the actor between two zero corrections.
        anim = support.animation_data
        for layer in anim.action.layers:
            for strip in layer.strips:
                for curve in strip.channelbag(anim.action_slot).fcurves:
                    for key in curve.keyframe_points:
                        key.interpolation = 'LINEAR'
                    curve.update()
    return np.flatnonzero(corrected)*2 + 2*first+1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera-path', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sole', metavar=('ACTOR_ROOT', 'SHOE_MESH'), nargs=2)
    parser.add_argument('--only-ground-changes', action='store_true',
                        help='Render only corrected exposures when the other half frames already exist')
    args = parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    scene = bpy.context.scene
    first, last, curves = prepare(scene, args.camera_path)
    corrections = []
    if args.sole:
        corrections = preserve_subframe_contact(scene, first, last, *[scene.objects[name] for name in args.sole])
    if args.only_ground_changes and not args.sole:
        parser.error('--only-ground-changes requires --sole')
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    scene.frame_start, scene.frame_end, scene.frame_step = 2*first+1, 2*last-1, 2
    scene.render.filepath = str(folder / 'f')
    print('SUBFRAMES', first, last, 'rotation curves', curves, flush=True)
    if args.only_ground_changes:
        frames = corrections
        print('CORRECTED SOLES', len(frames), flush=True)
        for f in frames:
            scene.frame_set(int(f))
            scene.render.filepath = str(folder / f'f{f:04d}.jpg')
            bpy.ops.render.render(write_still=True)
    else:
        frames = range(2*first+1, 2*last, 2)
        bpy.ops.render.render(animation=True)
    if not all((folder / f'f{f:04d}.jpg').is_file() for f in frames):
        raise RuntimeError('Incomplete half-frame render')
