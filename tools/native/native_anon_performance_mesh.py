# SPDX-License-Identifier: GPL-3.0-only
"""Measure native skinned fingertips and shoe soles in the scene used for export."""
import numpy as np
import bpy
from mathutils import Vector
from native_anon_hair_contact import points, transform_points

DIGITS=('親指','人指','中指','薬指','小指')
SIDES=('L','R')


def hand_bones(rig, side):
    return [[rig.pose.bones[f'{name}{k}.{side}'] for k in ('０１２' if j==0 else '１２３')]
            for j,name in enumerate(DIGITS)]


def camera_axes(camera):
    return np.asarray(camera.matrix_world.to_quaternion().to_matrix()) @ np.diag((1.,-1.,-1.))


def measure(scene,rig,skin,shoe):
    graph=bpy.context.evaluated_depsgraph_get()
    first,last=scene.frame_start,scene.frame_end
    start_pose=rig.data.pose_position
    rig.data.pose_position='REST';scene.frame_set(first)
    # Outline geometry changes topology. Use the same evaluated surface at rest and in motion.
    mesh=skin.evaluated_get(graph); v=transform_points(points(mesh.data),mesh.matrix_world)
    rest_shoe=shoe.evaluated_get(graph)
    shoe_xyz=transform_points(points(rest_shoe.data),rig.matrix_world.inverted()@rest_shoe.matrix_world)
    soles=[]
    for sign in (1,-1):
        chosen=np.flatnonzero(sign*shoe_xyz[:,0]>.01)
        chosen=chosen[shoe_xyz[chosen,2]<np.quantile(shoe_xyz[chosen,2],.35)]
        soles.append(chosen[np.linspace(0,len(chosen)-1,96).astype(int)])
    chosen_tips=[]; bones=[]
    for side in SIDES:
        chains=hand_bones(rig,side);bones.append([rig.pose.bones['手首.'+side]]+[b for chain in chains for b in chain])
        masks=[]
        for chain in chains:
            bone=chain[-1];group=skin.vertex_groups[bone.name].index
            ids=[vertex.index for vertex in mesh.data.vertices if any(g.group==group and g.weight>.24 for g in vertex.groups)]
            axis=(rig.matrix_world.to_3x3() @ (bone.bone.tail_local-bone.bone.head_local)).normalized()
            ids=np.asarray(ids);masks.append(ids[np.argsort(v[ids]@np.asarray(axis))[-6:]])
        chosen_tips.append(masks)
    rig.data.pose_position=start_pose
    xy=[]; mats=[]; soles_series=[]; sole_min=[]; locals_=[]
    for frame in range(first,last+1):
        scene.frame_set(frame)
        mesh=skin.evaluated_get(graph);v=transform_points(points(mesh.data),mesh.matrix_world)
        shoes=shoe.evaluated_get(graph);sv=transform_points(points(shoes.data),shoes.matrix_world)
        axes=camera_axes(scene.camera)
        values=[]; rotations=[]; local=[]
        for j,side in enumerate(SIDES):
            row=[];orientation=[]
            for k,b in enumerate(bones[j]):
                row.append(np.asarray(rig.matrix_world@b.head))
                if k and k%3==0:row.append(v[chosen_tips[j][k//3-1]].mean(0))
                orientation.append(axes.T@np.asarray((rig.matrix_world@b.matrix).to_quaternion().to_matrix()))
            values.append(np.asarray(row)@axes)
            rotations.append(orientation)
            local.append([list(b.rotation_quaternion) for b in bones[j]])
        xy.append(values);mats.append(rotations);locals_.append(local)
        soles_series.append(sv[soles]);sole_min.append(float(sv[:,2].min()))
    scene.frame_set(first)
    return dict(joints=np.asarray(xy), axes=np.asarray(mats), rotations=np.asarray(locals_),
                soles=np.asarray(soles_series), lowest=np.asarray(sole_min))
