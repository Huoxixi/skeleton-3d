# SPDX-License-Identifier: GPL-3.0-only
"""Anchor the same outsole material points while a source-confirmed foot bears weight."""
import bpy
import numpy as np
from native_anon_contact_geometry import surface, RenderSurfaces
from native_anon_sole import sole_patches
from native_anon_dance_stage import stabilized_feet
from native_anon_contact_ik import world_bones,two_link,apply_deltas
from mathutils import Quaternion


def anchor_path(steps,stance,cuts):
    n=len(steps);occupied=stance>=0
    position=np.where(occupied,.08,.50)
    weight=np.where(occupied,45.,2.)
    weight[0]=0.;weight[cuts]=0.
    diagonal=position+weight+np.r_[weight[1:],0]
    upper=-weight[1:]
    rhs=weight[:,None]*steps-np.vstack((weight[1:,None]*steps[1:],np.zeros((1,2))))
    for i in range(1,n):
        factor=upper[i-1]/diagonal[i-1]
        diagonal[i]-=factor*upper[i-1];rhs[i]-=factor*rhs[i-1]
    delta=np.zeros_like(rhs);delta[-1]=rhs[-1]/diagonal[-1]
    for i in range(n-2,-1,-1):
        delta[i]=(rhs[i]-upper[i]*delta[i+1])/diagonal[i]
    return delta


def seat_planar_contact(scene,rig,shoe,stance,cuts):
    graph=bpy.context.evaluated_depsgraph_get()
    view=RenderSurfaces([shoe])
    try:
        patches=sole_patches(rig,shoe,graph)
        n=scene.frame_end-scene.frame_start+1
        samples=[np.unique(np.concatenate((toe,heel))) for _,_,toe,heel in patches]
        poses=[];steps=np.zeros((n,2))
        root=rig.parent
        for i,j in enumerate(stance):
            scene.frame_set(scene.frame_start+i)
            v=surface(shoe,graph)
            current=[v[ids] for ids in samples]
            poses.append(np.array(root.location))
            if i and j>=0 and not cuts[i]:
                a,b=prev[j],current[j]
                z=np.maximum(a[:,2]-a[:,2].min(),b[:,2]-b[:,2].min())
                stable=np.argsort(z)[:max(8,len(z)//9)]
                steps[i]=-np.median(b[stable,:2]-a[stable,:2],axis=0)
            prev=current
        delta=anchor_path(steps,np.asarray(stance),np.asarray(cuts,bool))
        inverse=np.asarray(root.parent.matrix_world.to_3x3().inverted()) if root.parent else np.eye(3)
        for i,(base,amount) in enumerate(zip(poses,delta)):
            root.location=base+inverse@np.r_[amount,0.]
            root.keyframe_insert('location',frame=scene.frame_start+i,group='Render sole contact')
        return delta,steps
    finally:
        view.restore();scene.frame_set(scene.frame_start)


def pin_stationary_pair(scene, rig, shoe, observed, weights):
    """Keep the same sole material on the floor during a witnessed stationary pair."""
    feet = stabilized_feet(observed)
    runs = np.flatnonzero(np.diff(np.r_[False, weights > 0, False])).reshape(-1, 2)
    if not len(runs):
        return
    deps = bpy.context.evaluated_depsgraph_get()
    view = RenderSurfaces([shoe])
    root = rig.parent
    inverse = np.asarray(root.parent.matrix_world.to_3x3().inverted()) if root.parent else np.eye(3)
    names = [[bone + '.' + side for bone in ('足','ひざ','足首')] for side in ('L','R')]
    first = scene.frame_start
    try:
        patches = sole_patches(rig, shoe, deps)
        for a, b in runs:
            # Motion in the stabilized source distinguishes a planted pair
            # from two shoes slowly travelling together.
            stable = feet[a:b]
            strong = weights[a:b] > .99
            if not strong.any() or not np.isfinite(stable).all():
                continue
            width = np.median(np.linalg.norm(stable[:,0]-stable[:,1], axis=1))
            source_shift = np.linalg.norm(stable-np.median(stable[strong], axis=0), axis=2)
            if width < 1 or np.max(source_shift) > .15*width or np.quantile(source_shift,.90) > .08*width:
                continue
            if observed['cuts'][a+1:b].any() or np.any(observed['owners'][a:b] != observed['owners'][a]):
                continue
            centers = []
            for i in range(a,b):
                scene.frame_set(first+int(i))
                xyz = surface(shoe,deps)
                centers.append([[xyz[part].mean(axis=0) for part in (toe,heel)]
                                for _,_,toe,heel in patches])
            centers = np.asarray(centers)
            # Select the bearing patch once per side, allowing a planted toe
            # to pivot while the heel remains above the floor.
            lowest = np.argmin(np.median(centers[strong,:,:,2],axis=0),axis=1)
            contacts = centers[:,np.arange(2),lowest,:2]
            anchors = np.median(contacts[strong],axis=0)
            for k,i in enumerate(range(a,b)):
                frame = first+int(i)
                scene.frame_set(frame)
                original = surface(shoe,deps)
                clearance = [original[foot,2].min() for foot,_,_,_ in patches]
                chains = [world_bones(rig,limb) for limb in names]
                shift = (anchors-contacts[k])*weights[i]
                base = np.asarray(root.location).copy()
                for limb,chain,horizontal in zip(names,chains,shift):
                    positions = [joint[0] for joint in chain]
                    hip,knee,ankle = positions
                    length = np.linalg.norm(knee-hip)+np.linalg.norm(ankle-knee)
                    # Planar stabilization should keep the pelvis' vertical
                    # dance trajectory. Limit the ankle to its reachable disc
                    # at the existing height before solving its two bones.
                    radius = np.sqrt(max(0., length**2-(ankle[2]-hip[2])**2))
                    planar = ankle[:2]+horizontal-hip[:2]
                    norm = np.linalg.norm(planar)
                    if norm > radius and norm > 0:
                        planar *= radius/norm
                    goal = np.r_[hip[:2]+planar,ankle[2]]
                    hi,lo,_ = two_link(positions,goal)
                    apply_deltas(rig,limb,chain,(hi,lo,Quaternion()),frame)
                scene.frame_set(frame)
                xyz = surface(shoe,deps)
                z = min(xyz[foot,2].min() for foot,_,_,_ in patches)
                root.location = base+inverse@np.array([0.,0.,min(clearance)-z])
                root.keyframe_insert('location',frame=frame,group='Stationary soles')
    finally:
        view.restore()
        scene.frame_set(first)
