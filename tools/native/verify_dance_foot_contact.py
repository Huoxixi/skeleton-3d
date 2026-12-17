# SPDX-License-Identifier: GPL-3.0-only
"""Measure final rig motion before the renderer spends time encoding a defective dance."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from privacy_skeleton.native_dance_foot_audit import recoil_frames


def paired_support(observed, evidence, fps):
    from native_anon_dance_stage import stabilized_feet
    from privacy_skeleton.native_dance_ground import sole_plant_weights
    return sole_plant_weights(stabilized_feet(observed), observed.get('shoe_axes'), observed['camera'],
                              evidence, observed['size'], fps)


def verify_rendered_feet(scene, rig, evidence):
    axes=np.asarray(scene.camera.matrix_world.to_quaternion().to_matrix())[:,:2]
    names=[name+suffix for name in ('足','ひざ','足首') for suffix in ('.L','.R')]
    if any(name not in rig.pose.bones for name in names):
        raise ValueError('The native dance preset is missing a leg bone')
    leg=sum((rig.matrix_world.to_3x3()@(rig.data.bones[n].tail_local-rig.data.bones[n].head_local)).length for n in ('足.L','ひざ.L'))
    track=[]
    try:
        for f in range(scene.frame_start,scene.frame_end+1):
            scene.frame_set(f)
            xy=np.asarray([rig.matrix_world@rig.pose.bones[n].head for n in names])@axes
            track.append(np.vstack((xy[:2].mean(0),xy[2:])))
    finally:
        scene.frame_set(scene.frame_start)
    return recoil_frames(track,leg,evidence,scene.render.fps/scene.render.fps_base)


def stabilize_support_switches(scene,rig,source):
    from privacy_skeleton.native_dance_foot_audit import support_translation
    actor=rig.parent
    if actor is None:
        raise ValueError('Expected a stage root to place the dancer')
    leg=sum((rig.matrix_world.to_3x3()@(rig.data.bones[n].tail_local-rig.data.bones[n].head_local)).length for n in ('足.L','ひざ.L'))
    hips=[];locations=[];inverse=[]
    first=scene.frame_start
    for f in range(first,scene.frame_end+1):
        scene.frame_set(f)
        hips.append(np.asarray(rig.matrix_world@rig.pose.bones['上半身'].head)[:2])
        locations.append(np.asarray(actor.location).copy())
        inverse.append(np.asarray(actor.parent.matrix_world.to_3x3().inverted()) if actor.parent else np.eye(3))
    delta=support_translation(hips,leg,source,scene.render.fps/scene.render.fps_base)
    active=np.flatnonzero(np.linalg.norm(delta,axis=1)>1e-7)
    for i in active:
        scene.frame_set(first+int(i))
        actor.location=locations[i]+inverse[i]@np.r_[delta[i],0.]
        actor.keyframe_insert('location',frame=first+int(i),group='Continuous ground contact')
    scene.frame_set(first)
    return active
