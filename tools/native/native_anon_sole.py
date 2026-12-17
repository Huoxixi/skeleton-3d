# SPDX-License-Identifier: GPL-3.0-only
"""Settle the visible outsole under the load-bearing foot while preserving swing and toe-off."""
import bpy
import numpy as np
from mathutils import Quaternion,Vector
from native_anon_contact_geometry import RenderSurfaces,surface
from native_anon_contact_ik import apply_deltas,rotation_between,two_link,world_bones
from native_anon_hair_contact import points,transform_points
from native_anon_dance_stage import stabilized_feet


def sole_patches(rig,shoe,graph):
    pose=rig.data.pose_position
    rig.data.pose_position='REST'
    bpy.context.view_layer.update()
    evaluated=shoe.evaluated_get(graph)
    rest=transform_points(points(evaluated.data),rig.matrix_world.inverted()@evaluated.matrix_world)
    rig.data.pose_position=pose
    bpy.context.view_layer.update()
    patches=[]
    for sign in (1,-1):
        foot=np.flatnonzero(sign*rest[:,0]>0)
        y=rest[foot,1]
        length=np.ptp(y)
        sole=foot[rest[foot,2] < rest[foot,2].min()+.026*length]
        depth=(rest[sole,1]-y.min())/length
        patches.append((foot,sole,sole[depth<.42],sole[depth>.74]))
    return patches


def source_stance(observed,support,stance,fps):
    feet=stabilized_feet(observed)
    speed=np.linalg.norm(np.diff(feet,axis=0,prepend=feet[:1]),axis=2)
    scale=observed['size'][1]*30/fps
    flat=np.array([x['flat'] for x in support],bool)
    airborne=np.array([x['lift_pixels']>0 for x in support])
    quiet=speed < .008*scale
    valid=flat & quiet & ~airborne[:,None]
    if len(valid)>=3:
        for j in range(2):
            valid[:,j] &= np.convolve(valid[:,j].astype(int),[1,1,1],mode='same')>=2
    load=valid.copy()
    for i,j in enumerate(stance):
        if j>=0 and not airborne[i]:
            load[i,j]=True
    # Only flatten a plant when the original heel and toes support that reading.
    return load,flat & load,airborne


def metrics(shoes,patches):
    return np.array([[shoes[foot,2].min(),np.quantile(shoes[sole,2],.70),
                      np.quantile(shoes[front,2],.08),np.quantile(shoes[heel,2],.08)]
                     for foot,sole,front,heel in patches])


def planted_feet(scene,rig,shoe,observed,support,stance,profile=None):
    first,last=scene.frame_start,scene.frame_end
    graph=bpy.context.evaluated_depsgraph_get()
    display=RenderSurfaces([shoe])
    names=[[part+'.'+side for part in ('足','ひざ','足首')] for side in ('L','R')]
    load,flat,airborne=source_stance(observed,support,stance,scene.render.fps/scene.render.fps_base)
    patches=sole_patches(rig,shoe,graph)
    count=last-first+1
    old=[]; solutions=[]; corner=np.zeros((count,2,3)); plane=np.zeros((count,2,3))
    try:
        for i in range(count):
            scene.frame_set(first+i)
            mesh=surface(shoe,graph)
            old.append(metrics(mesh,patches))
            for j,(_,sole,_,_) in enumerate(patches):
                v=mesh[sole]; centered=v-v.mean(0)
                _,_,axes=np.linalg.svd(centered,full_matrices=False)
                normal=axes[-1]
                if normal[2]<0:normal=-normal
                plane[i,j]=normal
                corner[i,j]=v[np.argmin(v[:,2])]
        old=np.array(old)
        # A reliably stationary opposite shoe may also bear weight. A raised shoe stays free.
        load &= old[:,:,0] < .22
        flat &= load
        smooth=flat.astype(float)
        if count>=5:
            for j in range(2):
                smooth[:,j]=np.convolve(np.pad(smooth[:,j],2,mode='edge'),[.08,.20,.44,.20,.08],mode='valid')
        smooth[airborne]=0
        for i in range(count):
            f=first+i;scene.frame_set(f)
            mesh=surface(shoe,graph);frame_solutions=[]
            for j,(foot,sole,_,_) in enumerate(patches):
                chain=world_bones(rig,names[j]); ankle=chain[-1][0]
                normal=plane[i,j];turn=rotation_between(normal,[0,0,1])
                strength=smooth[i,j]
                # Real swing never inherits a neighboring plant by more than a small release.
                if old[i,j,0]>.20:strength=0.
                if profile is not None:
                    strength=max(strength,profile[i,j])
                turn=Quaternion(turn.axis,min(turn.angle,.85)*strength)
                if not load[i,j] and strength<.001:
                    frame_solutions.append(None);continue
                v=(mesh[foot]-ankle)@np.array(turn.to_matrix()).T+ankle
                bottom=v[:,2].min()
                base=corner[i,j]
                # Rotate around the original contact point to preserve the planted shoe's planar position.
                movement=base-(ankle+np.array(turn.to_matrix())@(base-ankle))
                movement[2]=-bottom if load[i,j] else old[i,j,0]-bottom
                hi,lo,_=two_link([c[0] for c in chain],ankle+movement)
                frame_solutions.append((chain,(hi,lo,turn)))
            solutions.append(frame_solutions)
        for i,frame in enumerate(solutions):
            for j,solution in enumerate(frame):
                if solution:apply_deltas(rig,names[j],*solution,first+i)
        # Evaluate the actual subdivision and sole flex after IK, then seat the lowest
        # material surface. Keep the original flight clearance on airborne frames.
        corrected=[]; root=rig.parent
        inverse=np.asarray(root.parent.matrix_world.to_3x3().inverted()) if root.parent else np.eye(3)
        for i in range(count):
            f=first+i;scene.frame_set(f)
            mesh=surface(shoe,graph); values=metrics(mesh,patches)
            dz=(old[i,:,0].min() if airborne[i] else 0.)-values[:,0].min()
            root.location=np.asarray(root.location)+inverse@np.array([0.,0.,dz])
            root.keyframe_insert('location',frame=f,group='Render sole contact')
            corrected.append(values+dz)
        return dict(before=old,after=np.asarray(corrected),load=load,flat=flat,airborne=airborne)
    finally:
        display.restore();scene.frame_set(first)
