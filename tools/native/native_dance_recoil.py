# SPDX-License-Identifier: GPL-3.0-only
"""Repair support-induced torso kicks and poorly observed arm turns on a baked stage."""
import bpy
import numpy as np
from mathutils import Quaternion, Vector

from native_anon_contact_geometry import RenderSurfaces, surface
from native_anon_contact_ik import apply_deltas, two_link, world_bones
from native_anon_performance_mesh import camera_axes


def window(track, sigma, confidence=None):
    result = []
    for i in range(len(track)):
        ids, weight = weights(i, len(track), sigma, confidence)
        result.append(np.average(track[ids], axis=0, weights=weight))
    return np.asarray(result)


def weights(i, size, sigma, confidence=None):
    radius = max(1, int(np.ceil(3*sigma)))
    ids = np.arange(max(0,i-radius), min(size,i+radius+1))
    weight = np.exp(-.5*((ids-i)/sigma)**2)
    if confidence is not None:
        weight *= np.maximum(.008, confidence[ids])
    return ids, weight


def activation(events, fps, amount=.14):
    """Join nearby events and ease each end of the correction into the original curves."""
    ids = np.flatnonzero(events)
    if not len(ids):
        return np.zeros(len(events))
    distance = abs(np.arange(len(events))[:,None]-ids).min(1)
    t = np.clip((distance/fps-.035)/amount,0,1)
    return 1-t*t*(3-2*t)


def wrist_reliability(xy, score, flow, side, size):
    j, other = 9+side, 10-side
    rank = np.clip((score[:,j]/max(1.,np.percentile(score[:,j],80))-.38)/.42,0,1)
    step = np.diff(xy[:,j],axis=0,prepend=xy[:1,j])
    residual = np.linalg.norm(step-flow[:,j],axis=1)/size
    err = np.nan_to_num(residual,nan=.035)
    trust = rank**2 * np.exp(-.5*(err/.105)**2)
    coincident = np.linalg.norm(xy[:,j]-xy[:,other],axis=1)<.23*size
    trust[coincident & (score[:,j]<.85*score[:,other])] *= .025
    # A jump onto the body can continue for another sample before it jumps back.
    bad = (err>.28) & (rank<.76)
    trust[bad | np.r_[False,bad[:-1]]] *= .025
    return np.clip(trust,.008,1.), bad


def arm_solution(scene, rig, frames, observations, axes, fps):
    xy,score,flow = (observations[k][frames-scene.frame_start] for k in ('xy','scores','step'))
    size = np.linalg.norm(xy[:,5:7].mean(1)-xy[:,11:13].mean(1),axis=1)
    plans = []
    for side,suffix in enumerate(('.L','.R')):
        names = [n+suffix for n in ('腕','ひじ','手首')]
        chains = []
        chest = []
        for f in frames:
            scene.frame_set(int(f))
            chains.append(world_bones(rig,names))
            chest.append((rig.matrix_world@rig.pose.bones['上半身2'].matrix).to_quaternion())
        xyz = np.array([[b[0] for b in chain] for chain in chains])
        quats = np.array([[list(b[1]) for b in chain] for chain in chains])
        angle = np.rad2deg(2*np.arccos(np.clip(abs((quats[1:]*quats[:-1]).sum(2)),0,1)))
        trust,bad = wrist_reliability(xy,score,flow,side,size)
        rays = np.diff(xyz,axis=1)
        rays /= np.maximum(1.e-8,np.linalg.norm(rays,axis=2,keepdims=True))
        depth = (rays@axes)[:,:,2]
        depth_change = np.max(np.abs(np.diff(depth,axis=0)),axis=1)
        events = ((angle.max(1)>48) & ((depth_change>.25) | (trust[1:]<.44))) | (depth_change>.78)
        gate = activation(bad | np.r_[False,events] | np.r_[events,False],fps)
        image = xy[:,[5+side,7+side,9+side]]
        image_rays = np.diff(image,axis=1)
        # A lower-scoring wrist can remain stuck on the torso or the other hand
        # for several frames. Bridge that whole interval in chest space.
        wrist_scores=score[:,9+side]
        weak=(wrist_scores < .66*np.percentile(wrist_scores,85)) | bad
        bounds=np.flatnonzero(np.diff(np.r_[False,weak,False])).reshape(-1,2)
        bridge={}
        for start,end in bounds:
            if start and end<len(frames) and end-start<.85*fps and np.any(bad[start:end]):
                gate=np.maximum(gate,activation((np.arange(len(frames))>=start)&(np.arange(len(frames))<end),fps,.11))
                for k in range(start,end):
                    bridge[k]=(start-1,end)
        edge=np.minimum(np.arange(len(gate)),np.arange(len(gate))[::-1])
        gate*=np.sin(.5*np.pi*np.clip((edge-1)/(.14*fps),0,1))**2
        for k in range(1,len(quats)):
            flip=(quats[k-1]*quats[k]).sum(1)<0
            quats[k,flip]*=-1
        full_length=np.maximum(1.e-6,np.percentile(np.linalg.norm(image_rays,axis=2)/size[:,None],90,axis=0))
        # Localise visible bearings across adjacent frames. During a turn even
        # the unobstructed near wrist can briefly receive a low detector score.
        filtered_image=window(image_rays,.025*fps,np.maximum(trust,.14))
        targets = []
        for i, chain in enumerate(chains):
            turns = []
            for j in range(3):
                ids,w = weights(i,len(frames),(.084 if j==0 else .098)*fps,trust)
                samples = quats[ids,j]
                smooth = Quaternion(np.average(samples,axis=0,weights=w).tolist()).normalized()
                if i in bridge:
                    left,right=bridge[i]
                    qa=chest[left].inverted()@chains[left][j][1]
                    qb=chest[right].inverted()@chains[right][j][1]
                    t=(i-left)/(right-left)
                    smooth=chest[i]@qa.slerp(qb,t*t*(3-2*t))
                old = chain[j][1]
                if smooth.dot(old)<0:
                    smooth.negate()
                turn = smooth @ old.inverted()
                if j<2:
                    ray = np.asarray(turn @ Vector(rays[i,j]))@axes
                    # Reliable image bearings constrain the swing. The smooth
                    # native trajectory supplies depth during foreshortening.
                    bearing = .70*image_rays[i,j]+.30*filtered_image[i,j]
                    length = np.linalg.norm(bearing)
                    if length>1.e-6 and i not in bridge:
                        # Apparent limb length also constrains foreshortening.
                        # With a forearm aimed at the camera, preserving a tiny
                        # projected length can send its wrist to the wrong side.
                        extent=np.clip(length/(size[i]*full_length[j]),.06,.97)
                        projected=bearing/length*max(np.linalg.norm(ray[:2]),extent*.85)
                        mix=np.clip((length/size[i]-.045)/.12,0,1)
                        if bad[i]:
                            mix*=.25
                        ray[:2] = (1-mix)*ray[:2]+mix*projected
                        desired = Vector(axes@ray).normalized()
                        turn = (turn @ Vector(rays[i,j])).rotation_difference(desired) @ turn
                turns.append(Quaternion().slerp(turn,float(gate[i])))
            targets.append(turns)
        plans.append((names,chains,targets,gate))
    for names,chains,targets,gate in plans:
        for i in np.flatnonzero(gate>1.e-8):
            apply_deltas(rig,names,chains[i],targets[i],int(frames[i]))
    return np.maximum(plans[0][-1],plans[1][-1])


def stable_support(scene, rig, shoe, frames, observations, axes, fps):
    graph = bpy.context.evaluated_depsgraph_get()
    display = RenderSurfaces([shoe])
    root = rig.parent
    names = [[b+s for b in ('足','ひざ','足首')] for s in ('.L','.R')]
    baseline, root_loc, torso, legs = [], [], [], []
    try:
        for frame in frames:
            scene.frame_set(int(frame))
            torso.append(np.array(rig.matrix_world@rig.pose.bones['上半身'].head))
            legs.append([world_bones(rig,chain) for chain in names])
            baseline.append(surface(shoe,graph)[:,2].min())
            root_loc.append(np.array(root.location))
        torso = np.array(torso)
        xy = observations['xy'][frames-scene.frame_start]
        centers = xy[:,[5,6,11,12]].mean(1)
        src_height = np.linalg.norm(xy[:,5:7].mean(1)-xy[:,11:13].mean(1),axis=1)
        height = (rig.matrix_world.to_3x3() @ (rig.data.bones['首'].head_local-
                  rig.data.bones['足.L'].head_local)).length
        units = height/np.median(src_height)
        # Follow the source's broad weight shifts while rejecting one-sample
        # keypoint noise. Work relative to the camera's fixed portrait axes.
        source = window(centers,.055*fps)*units
        image_delta = torso@axes[:,:2]-source
        jerk = image_delta[1:-1]-.5*(image_delta[:-2]+image_delta[2:])
        bad = np.r_[False,np.linalg.norm(jerk,axis=1)>.014*height,False]
        gate = activation(bad,fps,.16)
        edge = np.minimum(np.arange(len(frames)),np.arange(len(frames))[::-1])
        gate *= np.sin(.5*np.pi*np.clip((edge-1)/(.14*fps),0,1))**2
        movement = (window(image_delta,.113*fps)-image_delta)@axes[:,:2].T
        depth = torso@axes[:,2]
        movement += np.outer(window(depth,.113*fps)-depth,axes[:,2])
        movement *= gate[:,None]
        # Each ankle keeps its original 3D target. Lower the pelvis smoothly
        # where extending either leg would take it beyond its true length.
        limits = np.zeros(len(frames))
        for i, chains in enumerate(legs):
            for chain in chains:
                hip,knee,ankle = [b[0] for b in chain]
                length = np.linalg.norm(hip-knee)+np.linalg.norm(knee-ankle)
                delta = hip+movement[i]-ankle
                reachable = np.sqrt(max(0.,length**2-np.dot(delta[:2],delta[:2])))
                limits[i] = min(limits[i],reachable-delta[2])
        indices = np.arange(len(frames))
        movement[:,2] += np.min(limits[:,None]*np.exp(-.5*((indices[:,None]-indices)/(.064*fps))**2),axis=0)*gate
        inv = np.asarray(root.parent.matrix_world.to_3x3().inverted()) if root.parent else np.eye(3)
        for i in np.flatnonzero(gate>1.e-8):
            frame=int(frames[i])
            scene.frame_set(frame)
            for chain_names,chain in zip(names,legs[i]):
                positions=[b[0] for b in chain]
                hi,lo,_=two_link(positions,positions[-1]-movement[i])
                apply_deltas(rig,chain_names,chain,(hi,lo,Quaternion()),frame)
            root.location=root_loc[i]+inv@movement[i]
            root.keyframe_insert('location',frame=frame,group='Continuous support')
            scene.frame_set(frame)
            correction=baseline[i]-surface(shoe,graph)[:,2].min()
            root.location=np.array(root.location)+inv@np.array([0,0,correction])
            root.keyframe_insert('location',frame=frame,group='Continuous support')
    finally:
        display.restore()
    return gate
