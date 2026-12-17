# SPDX-License-Identifier: GPL-3.0-only
"""Give the final posed sleeve local clearance without moving the rest of the hairstyle."""
from pathlib import Path
import shutil
import bpy
import numpy as np
from native_anon_contact_geometry import ContactGeometry
from native_anon_hair_contact import hair_locks,points,transform_points,tree_at


def fit_final_sleeves(scene,rig,hair,destination):
    cache=next(m for m in hair.modifiers if m.type=='MESH_CACHE' and m.show_render)
    destination=Path(destination).resolve()
    tmp=destination.with_suffix('.pc2.part')
    shutil.copyfile(Path(bpy.path.abspath(cache.filepath)),tmp)
    bind=transform_points(points(hair.data),rig.matrix_world.inverted()@hair.matrix_world)
    head=rig.data.bones['頭'].head_local.z;unit=bind[:,2].max()-head
    locks=[lock for lock in hair_locks(hair) if bind[lock.indices,2].min()<head-.03*unit]
    chest=rig.pose.bones['上半身2'];inverse=chest.bone.matrix_local.inverted()
    mapped=np.memmap(tmp,offset=32,dtype='<f4',mode='r+',shape=(scene.frame_end,len(bind),3))
    geometry=ContactGeometry(scene,rig)
    directions=np.array([(1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,1),(1,-1),(-1,-1)],float)
    directions/=np.linalg.norm(directions,axis=1)[:,None]
    # Corrective fields are sparse. Store only the contacted lock at each time.
    fields={}
    first,last=scene.frame_start,scene.frame_end
    def context(frame):
        scene.frame_set(frame)
        xyz,obstacles,hands=geometry.frame()
        chest_world=rig.matrix_world @ chest.matrix @ inverse
        world=transform_points(mapped[frame-1],hair.matrix_world)
        return world,np.asarray(chest_world.to_3x3())[:,:2],[obstacles[k] for k in (5,2,0,1)]+hands
    def hits(verts,lock,obs):
        tree=tree_at(verts,lock.faces)
        return [np.array([a for a,_ in tree.overlap(ob)],dtype=int) for ob in obs]
    def count(h):
        return np.array([len(np.unique(v)) for v in h])
    try:
        for f in range(first,last+1):
            world,axes,obs=context(f)
            for k,lock in enumerate(locks):
                ids=lock.indices;original=world[ids];touch=hits(original,lock,obs)
                if not (len(touch[0]) or len(touch[1])):continue
                old=count(touch)
                idx=np.concatenate(touch[:2]);centers=bind[ids][np.array(lock.faces)[idx]].mean(1)
                center=np.median(centers,axis=0);v=bind[ids]-center
                weight=np.exp(-((v[:,0]/(.48*unit))**2+(v[:,2]/(.53*unit))**2))*lock.free
                best=None;score=3*old[0]+2*old[1]
                for fraction in (.035,.075,.13,.19):
                    for direction in directions:
                        field=weight[:,None]*(fraction*unit*direction)
                        new=count(hits(original+field@axes.T,lock,obs))
                        if np.any(new>old):continue
                        cost=3*new[0]+2*new[1]+fraction
                        if cost<score:
                            score=cost;best=field
                    if score<1:break
                if best is not None:fields[(f,k)]=best
        for f in range(first,last+1):
            active=[(k,lock) for k,lock in enumerate(locks) if any((f+i,k) in fields for i in (-1,0,1))]
            if not active:continue
            world,axes,obs=context(f)
            local=np.asarray(hair.matrix_world.inverted().to_3x3())@axes
            for k,lock in active:
                ids=lock.indices;v=world[ids];old=count(hits(v,lock,obs))
                zero=np.zeros((len(v),2))
                left,now,right=[fields.get((f+i,k),zero) for i in (-1,0,1)]
                avg=.18*left+.64*now+.18*right
                best=zero;lowest=3*old[0]+2*old[1]+.4*np.max(np.linalg.norm(avg,axis=1))/unit
                for field in (avg,.5*(avg+now),now):
                    counts=count(hits(v+field@axes.T,lock,obs))
                    if np.any(counts>old):continue
                    value=3*counts[0]+2*counts[1]+.4*np.max(np.linalg.norm(field-avg,axis=1))/unit
                    if value<lowest:lowest=value;best=field
                mapped[f-1,ids]+=best@local.T
        mapped.flush()
    finally:
        del mapped
        geometry.restore();scene.frame_set(first)
    tmp.replace(destination);cache.filepath=bpy.path.relpath(str(destination))
    bpy.context.view_layer.update()
