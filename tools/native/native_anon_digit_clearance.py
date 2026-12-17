# SPDX-License-Identifier: GPL-3.0-only
"""Small depth clearance between adjacent phalanges without altering fingertip projection."""
import bpy
import numpy as np
from mathutils import Vector
from native_anon_contact_geometry import ContactGeometry,surface
from native_anon_hand_clearance import digit_surfaces
from native_anon_hair_contact import tree_at
from native_anon_performance_mesh import DIGITS,SIDES


def finger_depth_clearance(scene,rig):
    graph=ContactGeometry(scene,rig)
    groups=[digit_surfaces(part) for part in graph.parts]
    samples=[];keys=[]
    count=scene.frame_end-scene.frame_start+1
    try:
        for i in range(count):
            frame=scene.frame_start+i;scene.frame_set(frame)
            xyz=surface(graph.skin,graph.graph)
            toward=np.array(scene.camera.matrix_world.to_quaternion() @ Vector((0,0,1)))
            amounts=[];local_axes=[]
            for j,side in enumerate(SIDES):
                fingers=groups[j];verts=[xyz[ids] for ids,_ in fingers]
                trees=[tree_at(v,f[1]) for v,f in zip(verts,fingers)]
                palm=tree_at(xyz,graph.parts[j]['palm'].tolist())
                offsets=np.zeros(5);axes=[]
                for k,digit in enumerate(DIGITS):
                    pb=rig.pose.bones[digit+('０' if k==0 else '１')+'.'+side]
                    binding=rig.matrix_world @ pb.matrix @ pb.matrix_basis.inverted()
                    axes.append(np.array(binding.to_3x3().inverted()) @ toward)
                for order in ((4,1,3,2),(2,3,1,4)):
                    for k in order:
                        others=[t for n,t in enumerate(trees) if n!=k]+[palm]
                        hits=sum(len(trees[k].overlap(t)) for t in others)
                        if not hits:continue
                        best=(hits+.8*abs(offsets[k]),offsets[k],trees[k])
                        # A maximum of about a third of one proximal segment, along
                        # view depth only. The bound follows the authored finger size.
                        bone=rig.pose.bones[DIGITS[k]+'１.'+side]
                        cap=bone.bone.length*.35
                        for fraction in (.24,.48,.74,1.):
                            for sign in (1,-1):
                                dist=cap*fraction*sign
                                trial=tree_at(verts[k]+dist*toward,fingers[k][1])
                                score=sum(len(trial.overlap(t)) for t in others)+.8*abs(dist)
                                if score<best[0]:best=(score,dist,trial)
                            if best[0]<1:break
                        offsets[k],trees[k]=best[1:]
                amounts.append(offsets);local_axes.append(axes)
            samples.append(amounts);keys.append(local_axes)
        raw=np.array(samples)
        smooth=np.pad(raw,((1,1),(0,0),(0,0)),mode='edge')
        smooth=.12*smooth[:-2]+.76*raw+.12*smooth[2:]
        for i,(amounts,axes) in enumerate(zip(smooth,keys)):
            for j,side in enumerate(SIDES):
                for k,digit in enumerate(DIGITS[1:],1):
                    pb=rig.pose.bones[digit+'１.'+side]
                    pb.location=amounts[j,k]*axes[j][k]
                    pb.keyframe_insert('location',frame=scene.frame_start+i,group=pb.name)
    finally:
        graph.restore();scene.frame_set(scene.frame_start)
