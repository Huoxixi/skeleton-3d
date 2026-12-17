# SPDX-License-Identifier: GPL-3.0-only
"""Stabilize an elbow that recoils about a steadily moving, observed wrist."""
import numpy as np
from mathutils import Quaternion
from native_anon_contact_ik import apply_deltas,rotation_between,world_bones


def elbow_continuity(scene,rig,evidence):
    from privacy_skeleton.native_dance_foot_audit import distance_to_events
    first=scene.frame_start;count=scene.frame_end-first+1
    fps=scene.render.fps/scene.render.fps_base
    source=np.asarray([[v if v is not None else [np.nan,np.nan] for v in row] for row in evidence['arms']],float)
    sizes=np.asarray(evidence['sizes']);owners=np.asarray(evidence['owners'])
    cut=np.asarray(evidence['cuts'],bool);h=max(1,round(fps/30))
    seen=np.asarray(evidence['foot_seen'],bool)
    axes=np.asarray(scene.camera.matrix_world.to_quaternion().to_matrix())[:,:2]
    done=[]
    for side,end in enumerate(('.L','.R')):
        names=[n+end for n in ('腕','ひじ','手首')]
        chains=[]
        for i in range(count):
            scene.frame_set(first+i);chains.append(world_bones(rig,names))
        xyz=np.array([[b[0] for b in chain] for chain in chains])
        relative=xyz-xyz[:,:1]
        fore=np.median(np.linalg.norm(relative[:,1],axis=1))
        arm=source[:,[side,side+2]]
        good=np.isfinite(arm).all((1,2))&(sizes>0)&(owners>=0)
        ids=np.flatnonzero(good)
        if not len(ids):continue
        breaks=(np.diff(ids)!=1)|(owners[ids[1:]]!=owners[ids[:-1]])|cut[ids[1:]]
        for run in np.split(ids,np.flatnonzero(breaks)+1):
            if len(run)<5:continue
            switches=np.flatnonzero(np.any(seen[run][1:]!=seen[run][:-1],axis=1))+1
            if not len(switches):continue
            since_switch=distance_to_events(len(run),switches)
            spikes=[]
            for j in range(h,len(run)-h):
                if since_switch[j]>.18*fps:continue
                i=run[j];sel=[i-h,i,i+h];a,b=np.diff(relative[sel]@axes,axis=0)
                elbow_jerk=np.linalg.norm(a[1]-b[1])/fore
                wrist_jerk=np.linalg.norm(a[2]-b[2])/fore
                obs=np.diff(arm[sel],axis=0)/sizes[i]
                if (elbow_jerk>.105 and elbow_jerk>1.8*wrist_jerk and
                        max(np.linalg.norm(obs[1]-obs[0],axis=1))<.13):
                    spikes.append(j)
            if not spikes:continue
            # A fixed wrist gives each elbow a circle of reachable positions.
            # Fit the visible trajectory jointly, including the neighbouring
            # frames where a nearly straight arm leaves very little freedom.
            choices=[];costs=[];projected=[];picked=[];active=[]
            distance_to_spike=distance_to_events(len(run),spikes)
            for j,i in enumerate(run):
                distance=distance_to_spike[j]
                t=np.clip(1-(distance/fps-.045)/.15,0,1)
                edge=np.clip(min(j,len(run)-1-j)/max(1,.13*fps),0,1)
                blend=t*t*(3-2*t)*edge*edge*(3-2*edge)
                a,b,c=xyz[i];axis=c-a
                if np.linalg.norm(axis)<1e-5:blend=0.
                axis=axis/max(np.linalg.norm(axis),1e-8)
                normal=(b-a)-axis*((b-a)@axis)
                if np.linalg.norm(normal)<1e-5:blend=0.
                if blend<1e-6:
                    options=(b-a)[None,:];penalty=np.zeros(1)
                else:
                    idx=run[max(0,j-round(.25*fps)):j+round(.25*fps)+1]
                    dt=(idx-i)/fps;w=np.exp(-.5*(dt/.087)**2)
                    M=np.array([np.ones(len(dt)),dt,dt*dt]).T
                    fit=np.linalg.lstsq(M*np.sqrt(w[:,None]),relative[idx,1]*np.sqrt(w[:,None]),rcond=None)[0][0]
                    angles=np.linspace(-np.pi*blend,np.pi*blend,241)
                    options=(b-a-normal)+np.cos(angles)[:,None]*normal+np.sin(angles)[:,None]*np.cross(axis,normal)
                    error=options-fit
                    penalty=np.sum((error@axes)**2,axis=1)+.008*np.sum(error**2,axis=1)+.0002*fore**2*angles**2
                    active.append(j)
                choices.append(options);projected.append(options@axes);costs.append(penalty);picked.append(int(np.argmin(penalty)))
            visible=np.array([v[i] for v,i in zip(projected,picked)])
            interior=[j for j in active if 2<=j<len(run)-2]
            for _ in range(24):
                changed=False
                for j in (*interior,*reversed(interior)):
                    candidate=projected[j]
                    middle=.5*(visible[j-1]+visible[j+1])
                    left=2*visible[j-1]-visible[j-2];right=2*visible[j+1]-visible[j+2]
                    smooth=4*np.sum((candidate-middle)**2,axis=1)+np.sum((candidate-left)**2+(candidate-right)**2,axis=1)
                    k=int(np.argmin(costs[j]+8*(fps/30)**4*smooth))
                    changed|=k!=picked[j];picked[j]=k;visible[j]=candidate[k]
                if not changed:break
            for j in active:
                i=run[j];a,b,c=xyz[i];joint=a+choices[j][picked[j]]
                delta=rotation_between(b-a,joint-a);low=rotation_between(c-b,c-joint)
                scene.frame_set(first+int(i))
                apply_deltas(rig,names,chains[i],(delta,low,Quaternion()),first+int(i))
                done.append(int(i))
    scene.frame_set(first)
    return np.unique(done).astype(int)
