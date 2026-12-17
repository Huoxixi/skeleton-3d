# SPDX-License-Identifier: GPL-3.0-only
"""Make room at the pelvis when two stationary planted feet cannot reach the floor together."""
import bpy
import numpy as np
from mathutils import Quaternion
from native_anon_sole import sole_patches,metrics
from native_anon_contact_geometry import RenderSurfaces,surface
from native_anon_contact_ik import world_bones,two_link,apply_deltas
from native_anon_dance_stage import stabilized_feet


def settle_double_support(scene,rig,shoe,observed,sole_data,paired_weights=None):
    height=sole_data['after'][:,:,0]
    feet=stabilized_feet(observed)
    fps=scene.render.fps/scene.render.fps_base
    speed=np.linalg.norm(np.diff(feet,axis=0,prepend=feet[:1]),axis=2)
    quiet=np.all(speed<.014*observed['size'][1]*30/fps,axis=1)
    leg=rig.data.bones['足.L'].length+rig.data.bones['ひざ.L'].length
    high=height.max(1)
    valid=quiet & sole_data['flat'].all(1) & (high>.0065*leg) & ~observed['cuts']
    edges=np.flatnonzero(np.diff(np.r_[False,valid,False]))
    fade=np.zeros(len(feet))
    for a,b in edges.reshape(-1,2):
        if b-a<max(3,round(.18*fps)):continue
        j=np.arange(b-a)
        fade[a:b]=np.minimum(1.,np.minimum(j+1,b-a-j)/max(1,.083*fps))
    paired = np.zeros(len(feet)) if paired_weights is None else np.asarray(paired_weights)
    active=np.flatnonzero((fade>0) | (paired>0))
    root=rig.parent;inv=np.asarray(root.parent.matrix_world.to_3x3().inverted()) if root.parent else np.eye(3)
    names=[[a+'.'+side for a in ('足','ひざ','足首')] for side in ('L','R')]
    display=RenderSurfaces([shoe]);graph=bpy.context.evaluated_depsgraph_get()
    try:
        patches=sole_patches(rig,shoe,graph)
        for i in active:
            f=scene.frame_start+int(i);scene.frame_set(f)
            old=metrics(surface(shoe,graph),patches)[:,0]
            chains=[world_bones(rig,limb) for limb in names]
            strength = max(fade[i], paired[i])
            target = np.maximum(0.,old)*strength
            drop=min(.035*leg,max(old))*fade[i]
            if paired[i] > 0:
                # Only lower the pelvis as far as required to reach both
                # targets at the original horizontal ankle positions.
                for chain, descent in zip(chains,target):
                    hip,knee,ankle = [bone[0] for bone in chain]
                    reach = np.linalg.norm(hip-knee)+np.linalg.norm(knee-ankle)
                    vertical = np.sqrt(max(0.,reach**2 - np.sum((hip[:2]-ankle[:2])**2)))
                    drop = max(drop, hip[2]-ankle[2]+descent-vertical)
            if max(target)<=1e-5:continue
            base=np.array(root.location)
            for j,chain in enumerate(chains):
                positions=[b[0] for b in chain]
                goal=positions[-1]+np.array((0,0,drop-target[j]))
                hi,lo,_=two_link(positions,goal)
                apply_deltas(rig,names[j],chain,(hi,lo,Quaternion()),f)
            root.location=base+inv@np.array([0.,0.,-drop])
            root.keyframe_insert('location',frame=f,group='Render sole contact')
            scene.frame_set(f)
            residual=metrics(surface(shoe,graph),patches)[:,0].min()
            root.location=np.array(root.location)+inv@np.array([0.,0.,-residual])
            root.keyframe_insert('location',frame=f,group='Render sole contact')
        return active
    finally:
        display.restore();scene.frame_set(scene.frame_start)
