# SPDX-License-Identifier: GPL-3.0-only
"""Local clearance for bent elbows moving through the outer hair locks."""
from pathlib import Path
import tempfile

import bpy
import numpy as np
from native_anon_hair_contact import points,transform_points,triangulate,tree_at


def _contact_polygons(lock, xyz, trees):
    surface=tree_at(xyz,lock.faces)
    hits=[np.fromiter((a for a,_ in surface.overlap(t)),dtype=np.int32) for t in trees]
    return np.array([len(np.unique(lock.polygons[a])) for a in hits]),hits


def _patch(lock, xyz, bind, free, trees, unit, prior):
    original=xyz.copy()
    faces=np.asarray(lock.faces)
    counts,hits=_contact_polygons(lock,xyz,trees)
    if not np.any(counts[:2]):
        return xyz-original
    # Move a continuous neighborhood across the whole width of a lock.
    # The nearby arm is a one-sided obstacle, never a support surface.
    directions=np.array([(0,1,0),(0,-1,0),(1,0,0),(-1,0,0),
                         (1,1,0),(-1,1,0),(1,-1,0),(-1,-1,0)])
    directions=directions/np.linalg.norm(directions,axis=1)[:,None]
    weights=np.array([500.,2.,12.,50.])
    cap=.215*unit
    for _ in range(3):
        target=0 if counts[0] else 1
        affected=hits[target]
        if not len(affected):
            break
        centers=bind[faces[affected]].mean(axis=1)
        clusters=[centers]
        if np.ptp(centers[:,0])>.55*unit and centers[:,0].min()<0<centers[:,0].max():
            clusters=[side for side in (centers[centers[:,0]<0],centers[centers[:,0]>=0]) if len(side)]
        delta=xyz-original
        score=float(counts@weights + 4*np.linalg.norm(delta,axis=1).mean()/unit
                    + 3*np.linalg.norm(delta-prior,axis=1).mean()/unit)
        best=None
        for group in clusters:
            anchor=np.median(group,axis=0)
            distance=((bind[:,0]-anchor[0])/(.55*unit))**2 + ((bind[:,2]-anchor[2])/(.72*unit))**2
            falloff=np.exp(-1.7*distance)*free
            field=falloff[:,None]*unit
            for direction in directions:
                ray=field*direction
                for step in (.065,.135,.215):
                    trial_delta=delta+ray*step
                    trial_delta*=np.minimum(1.,cap/np.maximum(np.linalg.norm(trial_delta,axis=1),1e-9))[:,None]
                    trial=original+trial_delta
                    result,indices=_contact_polygons(lock,trial,trees)
                    if np.any(result[2:]>counts[2:]) or result[0]>counts[0]:
                        continue
                    cost=float(result@weights + 4*np.linalg.norm(trial_delta,axis=1).mean()/unit
                               + 3*np.linalg.norm(trial_delta-prior,axis=1).mean()/unit)
                    if cost+.03<score:
                        score=cost
                        best=(trial,result,indices)
        if best is None:
            break
        xyz,counts,hits=best
        if not np.any(counts[:2]):
            break
    return xyz-original


def polish_volume_contacts(scene,rig,hair,cache,locks,authored,unit):
    chest=rig.pose.bones['上半身2']
    head=rig.data.bones['頭'].head_local.z
    mobile=np.clip((head+.18*unit-authored[:,2])/(.42*unit),0.,1.)
    mobile=mobile*mobile*(3.-2.*mobile)
    obs=[scene.objects[n] for n in ('ano_dress shangban ','ano_face_clothes','ano_face_clothes.001','ano_glassses')]

    count=scene.frame_end
    dt=scene.render.fps_base/scene.render.fps
    def matrices_and_trees(f):
        scene.frame_set(f+1)
        dg=bpy.context.evaluated_depsgraph_get()
        to_chest=(rig.matrix_world @ chest.matrix @ chest.bone.matrix_local.inverted()).inverted()
        trees=[]
        for o in obs:
            mesh=o.evaluated_get(dg)
            v=transform_points(points(mesh.data),to_chest @ mesh.matrix_world)
            trees.append(tree_at(v,triangulate(mesh.data)[0].tolist()))
        return to_chest @ hair.matrix_world,trees

    mapped=np.memmap(cache,mode='r+',dtype='<f4',offset=32,shape=(count,len(authored),3))
    with tempfile.TemporaryFile(dir=Path(cache).parent) as temp:
        field=np.memmap(temp,mode='w+',dtype='<f4',shape=mapped.shape)
        try:
            for f in range(count):
                mat,trees=matrices_and_trees(f)
                v=transform_points(mapped[f],mat)
                for lock in locks:
                    if lock.long:
                        ids=lock.indices
                        last=field[f-1,ids] if f else np.zeros_like(v[ids])
                        field[f,ids]=_patch(lock,v[ids],authored[ids],mobile[ids],trees,unit,last)
            # Incorporate upcoming contact before the sleeve arrives. Check
            # each continuous result on the posed meshes before accepting it.
            radius=max(1,int(np.ceil(.1/dt)))
            weights=np.exp(-.5*(np.arange(-radius,radius+1)/(.045/dt))**2)
            weights/=weights.sum()
            last=np.zeros((len(authored),3))
            for f in range(count):
                window=np.clip(np.arange(f-radius,f+radius+1),0,count-1)
                averaged=np.einsum('i,ijk->jk',weights,field[window])
                if not np.any(averaged) and not np.any(last):
                    continue
                mat,trees=matrices_and_trees(f)
                inv=np.asarray(mat.inverted().to_3x3())
                v=transform_points(mapped[f],mat)
                for lock in locks:
                    if not lock.long:
                        continue
                    ids=lock.indices
                    old=last[ids]
                    smooth=averaged[ids]
                    local=field[f,ids]
                    if not np.any(smooth) and not np.any(old):
                        continue
                    base=v[ids]
                    orig,_=_contact_polygons(lock,base,trees)
                    best=np.zeros_like(old)
                    bestscore=orig@np.array([500.,2.,12.,50.])+12*np.linalg.norm(old,axis=1).max()/unit
                    for target in (smooth,.6*smooth+.4*local,local,.67*old):
                        change=target-old
                        lim=min(1.,.095*unit*(30.*dt)/max(1e-8,np.linalg.norm(change,axis=1).max()))
                        correction=old+lim*change
                        low=authored[ids,2]<head-.50*unit
                        # The total motion envelope includes both free motion
                        # and collision correction, even during a fast turn.
                        if np.any(low) and np.linalg.norm(base[low]+correction[low]-authored[ids[low]],axis=1).max()>.445*unit:
                            continue
                        result,_=_contact_polygons(lock,base+correction,trees)
                        if np.any(result>orig):
                            continue
                        score=result@np.array([500.,2.,12.,50.])+12*np.linalg.norm(correction-old,axis=1).max()/unit+3*np.linalg.norm(correction-smooth,axis=1).max()/unit
                        if score<bestscore:
                            best,bestscore=correction,score
                    last[ids]=best
                    if np.any(best):
                        mapped[f,ids]+=best @ inv.T
            mapped.flush()
        finally:
            del field
            del mapped
