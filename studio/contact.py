"""Source evidence + final mesh clearance, one independent track per side."""
import numpy as np


def intervals(values, cuts=None, minimum=1):
    result=[]
    start=None
    for i,yes in enumerate(values):
        if start is not None and (not yes or (cuts is not None and cuts[i])):
            if i-start>=minimum:
                result.append((start,i))
            start=None
        if yes and start is None:
            start=i
    if start is not None and len(values)-start>=minimum:
        result.append((start,len(values)))
    return result


def evidence(motion, solved):
    e=motion['foot_evidence']
    frames=motion['support']
    owners=np.asarray(e['owners'])
    cuts=np.asarray(e['cuts'],bool).copy()
    cuts |= solved.get('support_cuts',False)
    cuts[1:] |= owners[1:]!=owners[:-1]
    cuts |= owners<0
    flight=np.asarray(e['airborne'],bool) | np.array([s['lift_pixels']>0 for s in frames])
    flight |= solved.get('flight_evidence',False)
    clear=np.asarray(solved['valid'],bool)&~flight&~cuts&(owners>=0)
    seen=np.array([s['seen'] for s in frames]) & np.asarray(e['foot_seen'],bool)
    permitted=clear[:,None]&seen
    permitted &= solved.get('sole_observed',True)
    if solved.get('strong_fit'):
        from foot_anchor import stationary
        permitted &= stationary(solved, motion['fps'])
    flat=np.asarray([s['flat'] for s in frames],bool)
    profile=np.asarray([s['profile'] for s in frames],float)
    pair=np.array([s['pair_weight'] for s in frames])[:,None]
    support=flat | (profile>.62) | (pair>.68)
    support |= solved.get('plant_evidence',False)
    heel=solved['heels'][:,:,1]
    toe=solved['toes'][:,:,1]
    return permitted, support, heel, toe, cuts


def tracks(motion, solved, preset='Normal'):
    allowed,support,heel,toe,cuts=evidence(motion,solved)
    fps=motion['fps']
    # Millimetres of permissible sole clearance, independent of image scale.
    gap={'Strict':.014,'Normal':.026,'Soft':.036}[preset]
    both=(np.maximum(heel,toe)<=gap)&(np.minimum(heel,toe)>=-.008)
    reliable=allowed & both
    candidates=reliable & support
    minimum=max(2,round(.065*fps))
    for j in range(2):
        # Only mend an isolated weak support score with uninterrupted geometry.
        candidates[1:-1,j] |= (reliable[1:-1,j] & candidates[:-2,j] & candidates[2:,j] &
                               ~cuts[2:] & ~cuts[1:-1])
    return [intervals(candidates[:,s],cuts,minimum) for s in range(2)]


def effective(motion,solved,requested,preset='Normal'):
    # Edits can extend a lock through low confidence, never across a cut,
    # a missing foot, toe-only contact or a jump.
    allowed,_,heel,toe,cuts=evidence(motion,solved)
    gap={'Strict':.014,'Normal':.026,'Soft':.036}[preset]
    allowed &= (np.maximum(heel,toe)<=gap)&(np.minimum(heel,toe)>=-.008)
    bits=np.zeros_like(allowed)
    for s in (0,1):
        for a,b in requested[s]:
            if 0<=a<b<=len(bits):
                bits[a:b,s]=True
    return [intervals(bits[:,s]&allowed[:,s],cuts) for s in (0,1)]


def correct(motion, solved, locks, enable=True, floor=0., weight=1.):
    # Strong adds per-leg IK. Conservative preserves the original knees
    # and applies only the common displacement of the locked soles.
    e=motion['foot_evidence']
    n=len(solved['joints'])
    center=(solved['heels']+solved['toes'])*.5
    active=np.zeros((n,2),bool)
    for s in (0,1):
        for a,b in locks[s]:
            active[a:b,s]=True
    if enable and solved.get('strong_fit') and active.any() and weight:
        from foot_anchor import correct as anchor
        airborne=np.asarray(e['airborne'],bool) | solved['flight_evidence']
        airborne |= np.array([s['lift_pixels']>0 for s in motion['support']])
        return anchor(solved, active, motion['fps'], floor, weight, airborne)
    delta=np.zeros((n,3),np.float32)
    if enable:
        common=active[1:]&active[:-1]
        velocity=np.diff(center,axis=0)[:,:,[0,2]]
        velocities=np.where(common[:,:,None],velocity,0).sum(axis=1)/np.maximum(1,common.sum(axis=1))[:,None]
        # Limit improbable single-frame anchor pulls and preserve genuine steps.
        v=np.linalg.norm(velocities,axis=1,keepdims=True)
        velocities*=np.minimum(1.,(.8/motion['fps'])/np.maximum(v,1e-8))
        for i in range(1,n):
            if e['cuts'][i] or e['owners'][i]!=e['owners'][i-1] or not solved['valid'][i-1] or not solved['valid'][i]:
                continue
            delta[i,[0,2]]=delta[i-1,[0,2]]-velocities[i-1]*weight
    delta[:,1]=floor
    out=dict(solved)
    for name in ('joints','heels','toes'):
        out[name]=solved[name]+delta[:,None]
    out['shift']=delta
    out['active']=active if enable else active&False
    return out


def overlays(motion,review):
    w,h=motion['source_size']
    ratio=min(640/w,480/h)
    frame=np.maximum(1,np.rint([w*ratio,h*ratio]))
    origin=([640,480]-frame)//2
    scale=[w,h]/frame
    n=len(motion['poses'])
    boxes=np.full((n,4),np.nan)
    points=np.zeros((n,17,2))
    confidence=np.zeros((n,17))
    for i,(row,_) in enumerate(review['rows']):
        if not row:
            continue
        boxes[i]=((np.asarray(row['box'][:4]).reshape(2,2)-origin)*scale).ravel()
        xy=(np.asarray(row['kpts_xy'],float)*[640,480]-origin)*scale
        points[i]=np.nan_to_num(xy)
        confidence[i]=np.asarray(row['joint_eligibility'],bool)&np.isfinite(xy).all(axis=1)
    return dict(boxes=boxes,observed=np.isfinite(boxes).all(axis=1),keypoints=points,confidence=confidence)
