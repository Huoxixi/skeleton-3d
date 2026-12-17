# SPDX-License-Identifier: GPL-3.0-only
"""Carry foot orientation through short observation gaps before native rigging and cloth baking."""
import numpy as np


def observation_context(rows):
    owners, ankles = [], []
    for person, _ in rows:
        owners.append(person['track_id'] if person else -1)
        pair = [None, None]
        if person:
            for side in range(2):
                j = 15+side
                if person['joint_eligibility'][j]:
                    point = np.asarray(person['kpts_xy'][j])*[640.,480.]
                    if np.isfinite(point).all():
                        pair[side] = point.tolist()
        ankles.append(pair)
    return dict(owners=owners, ankles=ankles)


def cut_flags(path, count, cancelled):
    import cv2
    cap = cv2.VideoCapture(str(path))
    flags = np.zeros(count, bool)
    previous = None
    try:
        for i in range(count):
            if cancelled():
                return None
            ok, img = cap.read()
            if not ok:
                raise ValueError(f'Missing input frame {i} while checking shot boundaries')
            sample = cv2.resize(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),(24,24))
            flags[i] = previous is not None and cv2.absdiff(previous,sample).mean()>35
            previous = sample
    finally:
        cap.release()
    return flags


def _quat(a, b, t):
    a, b = np.array(a,float), np.array(b,float)
    a /= np.linalg.norm(a)
    b /= np.linalg.norm(b)
    dot = float(a @ b)
    if dot<0:
        b, dot = -b, -dot
    angle = np.arccos(np.clip(dot,-1,1))
    if angle<1.e-5:
        return a.tolist()
    return ((np.sin((1-t)*angle)*a+np.sin(t*angle)*b)/np.sin(angle)).tolist()


def bridge_leg_chains(poses, context, cuts, flight, fps):
    """Rebuild short partial-leg gaps from compatible directions on both sides."""
    owners = np.asarray(context['owners'])
    limits = np.array([bool(p and p.get('anchor') == 'hips' and p.get('torso'))
                       for p in poses], dtype=bool) & (owners >= 0) & ~flight
    valid = np.flatnonzero(limits)
    count = [0, 0]
    if not len(valid):
        return count
    splits = (np.diff(valid) != 1) | (owners[valid[1:]] != owners[valid[:-1]]) | np.asarray(cuts)[valid[1:]]
    for run in np.split(valid, np.flatnonzero(splits)+1):
        for side, prefix in enumerate(('left','right')):
            ankle = np.array([row[side] if row[side] is not None else (np.nan,np.nan)
                              for row in context['ankles'][run[0]:run[-1]+1]])
            chain = [prefix+'UpperLeg', prefix+'LowerLeg']
            known = [i for i in run if all(k in poses[i]['rotations'] and k in poses[i]['directions'] for k in chain)]
            for a,b in zip(known,known[1:]):
                if not 1 < b-a <= max(2,round(.16*fps)):
                    continue
                points = ankle[a-run[0]:b-run[0]+1]
                if not np.isfinite(points[[0,-1]]).all():
                    continue
                scale = max(1.,poses[a]['torso'],poses[b]['torso'])
                observed = points[np.isfinite(points).all(axis=1)]
                if np.ptp(observed[:,1]) > .18*scale or np.ptp(observed[:,0]) > .55*scale:
                    continue
                compatible = []
                for k in [*chain, prefix+'Foot']:
                    if not all(k in poses[i][field] for i in (a,b) for field in ('rotations','directions')):
                        continue
                    u,v = (np.asarray(poses[i]['directions'][k]) for i in (a,b))
                    if u@v > .85*np.linalg.norm(u)*np.linalg.norm(v) and abs(np.dot(
                            poses[a]['rotations'][k], poses[b]['rotations'][k])) > .90:
                        compatible.append(k)
                if not all(k in compatible for k in chain):
                    continue
                for i in range(a+1,b):
                    t = (i-a)/(b-a)
                    pose = dict(poses[i],directions=dict(poses[i]['directions']),rotations=dict(poses[i]['rotations']))
                    for k in compatible:
                        if k not in pose['directions']:
                            u,v = (np.asarray(poses[j]['directions'][k]) for j in (a,b))
                            pose['directions'][k] = ((1-t)*u+t*v).tolist()
                        if k not in pose['rotations']:
                            pose['rotations'][k] = _quat(poses[a]['rotations'][k],poses[b]['rotations'][k],t)
                    poses[i] = pose
                    count[side] += 1
    return count


def reconstruct(poses, support, context, cuts, fps):
    """Return display poses and support, preserving measurements, flight and shot boundaries."""
    from copy import deepcopy
    owners=np.asarray(context['owners'])
    if not (len(poses)==len(support)==len(owners)==len(cuts)==len(context['ankles'])):
        raise ValueError('Foot observations and poses have different lengths')
    poses=list(poses)
    support=deepcopy(support)
    feet_context=context['ankles']
    flight=np.array([s['lift_pixels']>0 for s in support])
    stats={'bridged':[0,0],'released':[0,0]}
    for side,prefix in enumerate(('left','right')):
        key=prefix+'Foot'
        ankle=np.array([p[side] if p[side] is not None else (np.nan,np.nan) for p in feet_context],dtype=float).reshape(-1,2)
        known=np.array([bool(p and key in p['rotations'] and key in p['directions']) for p in poses],dtype=bool)
        valid=np.array([bool(p and p.get('anchor')=='hips' and p.get('torso')) for p in poses],dtype=bool)&(owners>=0)&(~flight)&np.isfinite(ankle).all(1)
        ids=np.flatnonzero(valid)
        if not len(ids):
            continue
        breaks=(np.diff(ids)>1)|(owners[ids[1:]]!=owners[ids[:-1]])|np.asarray(cuts,bool)[ids[1:]]
        for run in np.split(ids,np.flatnonzero(breaks)+1):
            measured=run[known[run]]
            if not len(measured):
                continue
            for i in run[~known[run]]:
                pos=np.searchsorted(measured,i)
                a=measured[pos-1] if pos else None
                b=measured[pos] if pos<len(measured) else None
                near=min((v for v in (a,b) if v is not None),key=lambda v:abs(i-v))
                size=max(1.,float(poses[i]['torso']))
                bridge=a is not None and b is not None and b-a<=max(2,round(.32*fps))
                if bridge:
                    qa,qb=[np.asarray(poses[v]['rotations'][key]) for v in (a,b)]
                    bridge=abs(qa@qb)>.70 and np.max(np.linalg.norm(ankle[a:b+1]-ankle[a],axis=1))<.60*size
                if bridge:
                    t=(i-a)/(b-a)
                    rotation=_quat(qa,qb,t)
                    direction=((1-t)*np.asarray(poses[a]['directions'][key])+t*np.asarray(poses[b]['directions'][key])).tolist()
                    follow=1.
                    flat=support[a]['flat'][side] and support[b]['flat'][side]
                    stats['bridged'][side]+=1
                else:
                    distance=abs(i-near)/fps
                    if distance>=.22:
                        continue
                    t=np.clip((distance-.025)/.195,0,1)
                    follow=float(1-t*t*(3-2*t))
                    rotation=poses[near]['rotations'][key]
                    direction=poses[near]['directions'][key]
                    flat=support[near]['flat'][side]
                    stats['released'][side]+=1
                poses[i]=dict(poses[i],rotations={**poses[i]['rotations'],key:rotation},
                              directions={**poses[i]['directions'],key:direction})
                s=support[i]
                s.setdefault('foot_follow',[1.,1.])[side]=follow
                # A rising ankle releases the sole independently of orientation continuity.
                shift=np.linalg.norm(ankle[i]-ankle[near])/size
                s.setdefault('flat_weight',[float(x) for x in s['flat']])[side]=float(flat)*follow*float(np.clip(1-(shift-.05)/.12,0,1))
                if bridge and flat and shift<.09:
                    s['flat'][side]=True
    stats['leg_bridged'] = bridge_leg_chains(poses,context,cuts,flight,fps)
    return poses,support,stats
