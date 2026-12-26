# SPDX-License-Identifier: GPL-3.0-only
"""Background Blender worker. Build the Studio A-pose, skin and local bone animation."""
from pathlib import Path
import sys

import bpy
from mathutils import Matrix, Vector
import numpy as np


def build(data, path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    fps = float(data['fps'])
    scene.render.fps = max(1, round(fps))
    scene.render.fps_base = scene.render.fps / fps
    scene.frame_start = 0
    scene.frame_end = len(data['root']) - 1
    names = data['names'].tolist()
    parents = data['parents'].tolist()
    # Studio Y-up -> Blender Z-up. FBX metadata explicitly returns to Y-up.
    basis = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
    rest = data['rest_joints'] @ basis.T
    arm = bpy.data.armatures.new('Studio Skeleton')
    actor = bpy.data.objects.new('Studio', arm)
    scene.collection.objects.link(actor)
    bpy.context.view_layer.objects.active = actor
    actor.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    for i, name in enumerate(names):
        bone = arm.edit_bones.new(name)
        bone.head = rest[i]
        if i:
            bone.parent = arm.edit_bones[names[parents[i]]]
        children = [j for j, p in enumerate(parents) if p == i]
        if children:
            # The spine supplies the axis at the pelvis and chest. At the
            # wrists use the middle finger as the palm's visual direction.
            main = next((j for j in children if names[j].startswith('spine')
                         or names[j] == 'neck' or names[j].endswith('_middle1')), children[0])
            bone.tail = rest[main]
        else:
            offset = rest[i] - rest[parents[i]]
            bone.tail = rest[i] + offset * (.75 if np.linalg.norm(offset) < .05 else .4)
        if bone.length < 1e-6:
            bone.tail = bone.head + Vector((0., 0., .01))
    bpy.ops.object.mode_set(mode='OBJECT')

    mesh = bpy.data.meshes.new('Studio Body')
    mesh.from_pydata((data['rest_vertices'] @ basis.T).tolist(), [], data['faces'].tolist())
    mesh.update()
    mesh.polygons.foreach_set('use_smooth', np.ones(len(mesh.polygons), dtype=bool))
    skin = bpy.data.objects.new('Studio Body', mesh)
    scene.collection.objects.link(skin)
    skin.parent = actor
    groups = [skin.vertex_groups.new(name=name) for name in names]
    for v, (ids, weights) in enumerate(zip(data['skin_indices'], data['skin_weights'])):
        for j, value in zip(ids, weights):
            if value > 0.:
                groups[int(j)].add([v], float(value), 'REPLACE')
    deform = skin.modifiers.new('Studio Skin', 'ARMATURE')
    deform.object = actor
    deform.use_deform_preserve_volume = False
    material = bpy.data.materials.new('Studio Neutral')
    material.diffuse_color = (.72, .74, .78, 1.)
    mesh.materials.append(material)

    # Rest axes in Studio are all identity. Blender's bone-local Y instead
    # follows each bone. Conjugate each rotation by that bone's bind basis.
    axes = np.array([arm.bones[name].matrix_local.to_3x3() for name in names])
    to_local = axes.transpose(0, 2, 1) @ basis
    local = to_local @ data['local'] @ to_local.transpose(0, 2, 1)
    delta = (data['root'] - data['rest_joints'][0]) @ to_local[0].T
    for i, name in enumerate(names):
        bone = actor.pose.bones[name]
        bone.rotation_mode = 'QUATERNION'
        previous = None
        for f, values in enumerate(local[:, i]):
            q = Matrix(values.tolist()).to_quaternion()
            if previous is not None and previous.dot(q) < 0:
                q.negate()
            previous = q
            bone.rotation_quaternion = q
            bone.keyframe_insert('rotation_quaternion', frame=f, group=name)
            if i == 0:
                bone.location = delta[f]
                bone.keyframe_insert('location', frame=f, group=name)
    action = actor.animation_data.action
    action.name = 'Studio Motion'
    if hasattr(action, 'layers'):
        curves = action.layers[0].strips[0].channelbag(action.slots[0]).fcurves
    else:
        curves = action.fcurves
    for curve in curves:
        for point in curve.keyframe_points:
            point.interpolation = 'LINEAR'
    scene.frame_set(0)
    status = bpy.ops.export_scene.fbx(
        filepath=str(path), use_selection=False, object_types={'ARMATURE', 'MESH'},
        axis_forward='-Z', axis_up='Y', add_leaf_bones=False,
        bake_anim=True, bake_anim_use_all_bones=True, bake_anim_use_nla_strips=False,
        bake_anim_use_all_actions=False, bake_anim_force_startend_keying=True,
        bake_anim_step=1., bake_anim_simplify_factor=0.)
    if 'FINISHED' not in status:
        raise RuntimeError("FBX exporter did not complete")


if __name__ == '__main__':
    source, output = sys.argv[sys.argv.index('--') + 1:]
    with np.load(source, allow_pickle=False) as archive:
        build(dict(archive), Path(output))
