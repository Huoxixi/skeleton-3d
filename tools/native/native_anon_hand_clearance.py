# SPDX-License-Identifier: GPL-3.0-only
"""Resolve self-contact on the posed skin, then move an obstructed hand along camera depth."""
import bpy
import numpy as np
from mathutils import Quaternion, Vector
from native_anon_contact_geometry import ContactGeometry, NAMES
from native_anon_contact_ik import apply_deltas, two_link, world_bones
from native_anon_hair_contact import tree_at
from native_anon_performance_mesh import DIGITS, SIDES


def digit_surfaces(part):
    result = []
    for triangles in part['fingers']:
        ids = np.unique(triangles)
        result.append((ids, np.searchsorted(ids, triangles).tolist()))
    return result


def separate_fingers(rig, side, xyz, surfaces, toward):
    names = [name + ('０' if j == 0 else '１') + '.' + side for j, name in enumerate(DIGITS)]
    bones = world_bones(rig, names)
    positions = [xyz[ids] for ids, faces in surfaces]
    trees = [tree_at(p, faces) for p, (_, faces) in zip(positions, surfaces)]
    rotations = [Quaternion() for _ in names]
    # A depth bend preserves the visible finger direction. A smaller in-plane
    # spread helps where neighboring phalanges touch at their roots.
    for _ in range(2):
        progress = False
        for k in (0, 4, 1, 3, 2):
            others = [t for j, t in enumerate(trees) if j != k]
            def cost(tree):
                return sum(len(tree.overlap(t)) for t in others)
            initial = cost(trees[k])
            if not initial:
                continue
            pivot = bones[k][0]
            direction = positions[k].mean(0) - pivot
            depth_axis = np.cross(direction, toward)
            if np.linalg.norm(depth_axis) < 1e-6:
                continue
            depth_axis /= np.linalg.norm(depth_axis)
            best = (float(initial) + rotations[k].angle * 2, rotations[k], trees[k])
            for axis, angles in ((depth_axis, (4, 8, 14, 22)), (toward, (3, 6, 10))):
                for deg in angles:
                    for sign in (1,-1):
                        q = Quaternion(Vector(axis), np.deg2rad(deg * sign))
                        p = (positions[k] - pivot) @ np.asarray(q.to_matrix()).T + pivot
                        tree = tree_at(p, surfaces[k][1])
                        score = cost(tree) + np.deg2rad(deg) * (3 if axis is toward else 2)
                        if score < best[0]:
                            best = (score, q, tree)
                if best[0] < .16:
                    break
            if best[0] < initial:
                rotations[k], trees[k] = best[1:]
                progress = True
        if not progress:
            break
    local = [(b[1].inverted() @ q @ b[1]).normalized() for b,q in zip(bones,rotations)]
    return names, bones, local


def soften_quaternions(seq):
    if len(seq)<3:
        return seq
    raw = np.array(seq)
    # Keep correction quaternions in one hemisphere. No source pose is filtered.
    raw *= np.where(raw[...,:1] < 0,-1,1)
    padded = np.pad(raw,((1,1),(0,0),(0,0),(0,0)),mode='edge')
    blended = .18*padded[:-2] + .64*raw + .18*padded[2:]
    return blended/np.linalg.norm(blended,axis=-1,keepdims=True)


def select_depth(costs, distances):
    # Cost is evaluated on the actual posed meshes. Penalize jumps between
    # equally clear routes on adjacent frames, especially changing sides.
    transition = 46*(distances[:,None]-distances[None,:])**2
    value = costs[0].copy()
    previous = []
    for row in costs[1:]:
        options = value[:,None]+transition
        best = options.argmin(0)
        previous.append(best)
        value = row+options[best,np.arange(len(best))]
    route = [int(value.argmin())]
    for best in previous[::-1]:
        route.append(int(best[route[-1]]))
    return np.asarray(route[::-1])


def prevent_hand_contact(scene, rig):
    g = ContactGeometry(scene,rig)
    first,last = scene.frame_start,scene.frame_end
    frames = range(first,last+1)
    fingers = [digit_surfaces(p) for p in g.parts]
    entries,raw = [],[]
    arm_names = [[n+'.'+side for n in ('腕','ひじ','手首')] for side in SIDES]
    amounts = np.array([-.35,-.22,-.13,-.07,-.035,0.,.035,.07,.13,.22,.35,.52,.72,.94])
    zero = np.flatnonzero(amounts==0)[0]
    try:
        for f in frames:
            scene.frame_set(f)
            from native_anon_contact_geometry import surface
            xyz = surface(g.skin,g.graph)
            toward = np.array(scene.camera.matrix_world.to_quaternion() @ Vector((0,0,1)))
            sides = [separate_fingers(rig,side,xyz,parts,toward) for side,parts in zip(SIDES,fingers)]
            entries.append([(names,bones) for names,bones,local in sides])
            raw.append([[list(q) for q in local] for _,_,local in sides])
        for f,frame,rotations in zip(frames,entries,soften_quaternions(raw)):
            for (names,bones),side in zip(frame,rotations):
                for name,b,q in zip(names,bones,side):
                    bone=rig.pose.bones[name]
                    bone.rotation_quaternion=(b[2] @ Quaternion(q)).normalized()
                    bone.keyframe_insert('rotation_quaternion',frame=f,group=name)
        # Solve both hands in sequence; the second sees the first hand's final position.
        for j,names in enumerate(arm_names):
            solutions=[]; costs=[]
            for f in frames:
                scene.frame_set(f)
                xyz,obstacles,hands=g.frame()
                p=g.parts[j]
                palm=xyz[p['ids']]
                chain=world_bones(rig,names)
                joints=[b[0] for b in chain]
                toward=np.array(scene.camera.matrix_world.to_quaternion() @ Vector((0,0,1)))
                nearby=[*obstacles,hands[1-j]]
                baseline=np.array([len(hands[j].overlap(t)) for t in nearby])
                scores=[];poses=[]
                for distance in amounts:
                    hi,lo,end=two_link(joints,joints[-1]+distance*toward)
                    delta=end-joints[-1]
                    poses.append((hi,lo,Quaternion()))
                    if baseline.any() and distance:
                        trial=tree_at(palm+delta,p['surface'])
                        hits=np.array([len(trial.overlap(t)) for t in nearby])
                    else:
                        hits=baseline
                    # Prefer the camera-facing side of solid visible obstacles.
                    # Keep the idle hand fixed. Limit lateral drift when the elbow reaches extension.
                    side_drift=np.linalg.norm(delta-toward*np.dot(toward,delta))
                    behind=(distance<0 and baseline[:5].any())
                    penalty=13*abs(distance)+60*side_drift+10*behind
                    scores.append(np.sqrt(hits).dot([2.4,1.8,1.8,1.7,1.4,1.1,1.4,2.0])+penalty)
                solutions.append((chain,poses));costs.append(scores)
            path=select_depth(np.array(costs),amounts)
            # All frames have native keys: also write zero corrections between contacts.
            for f,(chain,poses),index in zip(frames,solutions,path):
                if index!=zero:
                    apply_deltas(rig,names,chain,poses[index],f)
    finally:
        g.restore()
        scene.frame_set(first)
