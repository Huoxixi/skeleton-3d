# SPDX-License-Identifier: GPL-3.0-only
"""Check for unsupported leg and pelvis recoil where foot tracking changes state."""
import numpy as np


def distance_to_events(count, events):
    indices=np.arange(count)
    events=np.asarray(events,dtype=int)
    if not len(events):
        return np.full(count,np.inf)
    at=np.searchsorted(events,indices)
    left=events[np.maximum(at-1,0)]
    right=events[np.minimum(at,len(events)-1)]
    return np.minimum(abs(indices-left),abs(indices-right))


def source_context(rows, poses, support, cuts):
    result=[];arms=[]
    for (person,_),pose in zip(rows,poses):
        sample=[None]*10
        if pose and person and pose.get('torso') and pose.get('anchor')=='hips':
            for j,k in enumerate((11,12,13,14,15,16,7,8,9,10)):
                if person['joint_eligibility'][k]:
                    point=np.asarray(person['kpts_xy'][k])*[640,480]
                    if np.isfinite(point).all():
                        sample[j]=point.tolist()
        result.append(sample[:6]);arms.append(sample[6:])
    return dict(joints=result,arms=arms,owners=[o['track_id'] if o else -1 for o,_ in rows],
                sizes=[float(p.get('torso') or 0) if p else 0. for p in poses],
                foot_seen=[[bool(p and s+'Foot' in p['rotations']) for s in ('left','right')] for p in poses],
                airborne=[s['lift_pixels']>0 for s in support],cuts=list(map(bool,cuts)))


def recoil_frames(actor, leg_length, source, fps):
    # Actor columns are hip midpoint, both knees, both ankles in stage camera X/Y.
    # Only report a direction reversal coupled to a missing-foot transition.
    actor=np.asarray(actor,dtype=float)
    if len(actor)!=len(source['joints']) or actor.shape!=(len(actor),5,2) or leg_length<=0:
        raise ValueError('Independent source/rig trajectories must align on the same timeline')
    h=max(1,round(fps/30))
    time_scale=(fps/(30*h))**2
    src=np.array([[v if v is not None else (np.nan,np.nan) for v in row] for row in source['joints']],float)
    owner=np.asarray(source['owners']);seen=np.asarray(source['foot_seen'],bool)
    cuts=np.asarray(source['cuts'],bool);air=np.asarray(source['airborne'],bool)
    flagged=[]
    for i in range(h,len(actor)-h):
        span=slice(i-h,i+h+1)
        if owner[i]<0 or np.any(owner[span]!=owner[i]) or np.any(cuts[i-h+1:i+h+1]) or np.any(air[span]):
            continue
        changes=np.any(seen[span]!=seen[i],axis=0)
        scale=source['sizes'][i]
        if not changes.any() or scale<1:
            continue
        pair=np.array([i-h,i,i+h])
        a,b=np.diff(actor[pair],axis=0)/leg_length
        pulse=np.linalg.norm(b-a,axis=1)*time_scale
        reverse=np.sum(a*b,axis=1)<-.14*np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
        v=np.diff(src[pair],axis=0)/scale
        small=(np.linalg.norm(v,axis=2).max(0)<.10)&(np.linalg.norm(v[1]-v[0],axis=1)<.075)
        sides=[]
        for j in range(2):
            if not (changes[j] and small[2+j] and small[4+j]):
                continue
            if reverse[3+j] and pulse[3+j]>.060 and reverse[1+j] and pulse[1+j]>.060:
                sides.append(j)
        if len(sides)==2 or (sides and reverse[0] and pulse[0]>.065 and small[:2].all()):
            flagged.append(dict(frame=i,seconds=round(i/fps,4),sides=sides,
                                knee_fraction=pulse[1:3].round(4).tolist(),hip_fraction=round(float(pulse[0]),4)))
    return flagged


def support_translation(hips, leg, source, fps):
    """Continuous planar offset for contact switches unsupported by source ankle motion."""
    hips=np.asarray(hips,float)
    shift=np.zeros_like(hips)
    owner=np.asarray(source['owners'])
    seen=np.asarray(source['foot_seen'],bool)
    cuts=np.asarray(source['cuts'],bool);air=np.asarray(source['airborne'],bool)
    sizes=np.maximum(1.,np.asarray(source['sizes']))
    photo=np.asarray([[v if v is not None else [np.nan,np.nan] for v in row] for row in source['joints']])
    ids=np.flatnonzero((owner>=0)&(~air))
    if not len(ids):return shift
    for run in np.split(ids,np.flatnonzero((np.diff(ids)!=1)|(owner[ids[1:]]!=owner[ids[:-1]])|cuts[ids[1:]])+1):
        if len(run)<5:continue
        seq=hips[run];h=max(1,round(fps/30))
        if len(run)<2*h+1:continue
        transition=np.flatnonzero(np.any(seen[run][1:]!=seen[run][:-1],axis=1))+1
        if not len(transition):continue
        since_switch=distance_to_events(len(run),transition)
        spikes=[]
        for j in range(h,len(run)-h):
            if since_switch[j]>.16*fps:continue
            k=run[j]
            delta=np.diff(seq[[j-h,j,j+h]],axis=0)
            if np.linalg.norm(delta[1]-delta[0])*(fps/(30*h))**2<.014*leg:continue
            src=np.diff(photo[[k-h,k,k+h]],axis=0)/sizes[k]
            # A grounded ankle must remain legible and quiet. Use the observed hip
            # to protect sustained changes of travel and genuine abrupt shifts.
            quiet=np.linalg.norm(src[:,4:6],axis=2).max(axis=0)<.095
            torso=np.linalg.norm(src[1,:2]-src[0,:2],axis=1)
            if quiet.any() and np.isfinite(torso).all() and torso.mean()<.15:
                spikes.append(j)
        if not spikes:continue
        distance=distance_to_events(len(run),spikes)
        for j,k in enumerate(run):
            near=distance[j]
            t=np.clip(1-(near/fps-.04)/.13,0,1)
            edge=np.clip(min(j,len(run)-1-j)/max(1,.12*fps),0,1)
            if t<=0 or edge<=0:continue
            idx=np.arange(max(0,j-round(.25*fps)),min(len(run),j+round(.25*fps)+1))
            dt=(idx-j)/fps
            w=np.exp(-.5*(dt/.095)**2)
            matrix=np.array([np.ones(len(dt)),dt,dt*dt]).T
            c=np.linalg.lstsq(matrix*np.sqrt(w[:,None]),seq[idx]*np.sqrt(w[:,None]),rcond=None)[0]
            shift[k]=(c[0]-seq[j])*t*t*(3-2*t)*edge*edge*(3-2*edge)
    return shift
