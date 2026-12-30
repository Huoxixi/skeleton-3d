# SPDX-License-Identifier: GPL-3.0-only
"""Offline, source-clock corrections for native, strong-support takes."""
import numpy as np

from hand_detail import _matrix, _norm, _quats, _rot, _unit
from support_fit import _runs


def _windows(group, radius):
    """Endpoint extension without borrowing a sample from the next shot."""
    i = np.arange(len(group))
    start = np.maximum.accumulate(np.where(group != np.roll(group, 1), i, 0))
    stop = np.minimum.accumulate(np.where(group != np.roll(group, -1), i, len(i)-1)[::-1])[::-1]
    return np.clip(i[:, None]+np.arange(-radius, radius+1), start[:, None], stop[:, None])


def _mean(x, idx, sigma):
    t = np.arange(idx.shape[1]) - idx.shape[1]//2
    w = np.exp(-.5*(t / sigma)**2)
    return np.einsum('j,ij...->i...', w / w.sum(), x[idx])


def _hand_space(joints, group, fps):
    """Keep the established contact pose near thighs and shins. Fade
    corrections on approach, without coupling shots or changing grip."""
    clearance = np.full(len(joints),np.inf)
    for start in (1,2,4,5):
        axis = joints[:,start+3]-joints[:,start]
        v = joints[:,20:]-joints[:,start,None]
        t = np.einsum('nkj,nj->nk',v,axis)/np.maximum(1.e-8,(axis**2).sum(1))[:,None]
        offset = v-np.clip(t,0.,1.)[:,:,None]*axis[:,None]
        clearance = np.minimum(clearance,_norm(offset).min(1))
    radius = max(2,round(.10*fps))
    reach = np.clip((clearance-.115)/.036,0.,1.)
    window = _windows(group,radius)
    return (reach[window]+np.abs(np.arange(-radius,radius+1))/radius).min(1)


def palm_turns(rot, joints, group, valid, fps):
    """Redistribute discontinuous palm turns over their two bracketing keys.

    Never touch the wrist centre, finger flexion, or the endpoints of a
    coherent turn. Relative digit orientations move rigidly with the palm.
    """
    result = np.zeros((len(rot), 2))
    if len(rot) < 5:
        return result
    free = _hand_space(joints,group,fps)
    for side in range(2):
        palm = 20 + side
        hand = slice(22+side*20, 42+side*20)
        q = _quats(rot[:, palm])
        sign = np.sign((q[1:] * q[:-1]).sum(1))
        q[1:] *= np.cumprod(np.where(sign<0, -1., 1.))[:,None]
        delta = 2*np.arccos(np.clip((q[1:]*q[:-1]).sum(1),-1.,1.))
        # A single large increment between two slower intervals. Leave
        # sustained rapid rotation, contacts and tracking breaks alone.
        i = np.arange(1,len(q)-2)
        k = i[(group[i-1]==group[i+2]) & valid[i] &
              (delta[i] > max(.68, 25./fps)) &
              (delta[i] > 1.65*np.maximum(delta[i-1],delta[i+1]))]
        if not len(k):
            continue
        near = _norm(joints[:,palm]-joints[:,15]) < .30
        near |= _norm(joints[:,20]-joints[:,21]) < .32
        near |= joints[:,palm,1]-joints[:,7:9,1].min(1) < .34
        k = k[~near[k] & ~near[k+1] & (free[k]>=1.) & (free[k+1]>=1.)]
        if not len(k):
            continue
        # Constrain the edit to the short arc. Reject a reversal if the
        # outside keys do not confirm the main direction of the turn.
        a, b = q[k], q[k+1]
        co = ((b-a)*(q[k+2]-q[k-1])).sum(1)/np.maximum(1.e-8,_norm(b-a)**2)
        k = k[co>.68]
        idx = np.r_[k, k+1]
        if not len(idx):
            continue
        goal = _unit(.71*q[idx]+.29*q[np.r_[k+1,k]])
        change = _rot(goal)@rot[idx,palm].swapaxes(-2,-1)
        result[idx,side] = 2*np.arccos(np.clip((goal*q[idx]).sum(1),-1.,1.))
        rot[idx,palm] = change@rot[idx,palm]
        rot[idx,hand] = change[:,None]@rot[idx,hand]
        centre = joints[idx,palm,None]
        joints[idx,hand] = centre + (joints[idx,hand]-centre)@change.swapaxes(-1,-2)
    return result


def _advance(q, toward, amount):
    """Travel part of one existing great-circle edge. Adjacent signs agree."""
    theta = np.arccos(np.clip((q*toward).sum(-1), -1., 1.))
    w = np.sinc(theta/np.pi)
    def part(t):
        return (t*np.sinc(t*theta/np.pi)/w)[:,None]
    return _unit(part(1.-amount)*q + part(amount)*toward)


def _turn_path(q, group, free, observed, fps):
    """Equalize angular steps within a directed turn, retaining reversal keys.

    A key may only move along one of its two incident arcs. The displacement
    is always less than half an edge so successive samples cannot swap.
    Short gaps use both measured boundaries, including the first return.
    """
    from limb_motion import _gaps
    q = q.copy()
    q[1:] *= np.cumprod(np.where((q[1:]*q[:-1]).sum(1)<0, -1., 1.))[:,None]
    n = len(q)
    i = np.arange(n)
    left = np.maximum(i-1,0)
    right = np.minimum(i+1,n-1)
    inside = (group[left]==group[right]) & (left<i) & (i<right)
    release = np.zeros(n,bool)
    boundary = np.zeros(n,bool)
    for a,b in _gaps(observed,group,max(1,round(.24*fps))):
        release[a+1:b] = True
        boundary[[a,b]] = True
    # Do not drag an occlusion across a real turn or a visible pause.
    v = np.diff(q,axis=0)
    speed = 4.*np.arcsin(np.clip(_norm(v)*.5,0.,1.))
    before,after = np.r_[0.,speed],np.r_[speed,0.]
    agreement = (_unit(q-q[left])*_unit(q[right]-q)).sum(1)
    peak = np.maximum(before,after)
    active = (peak*fps>12.) | (release & (peak*fps>2.))
    lock = (~inside | ~free | boundary | (~observed & ~release) |
            (agreement < .12) | (np.minimum(before,after)*fps<.48))
    use = active & ~lock
    # Fit against both incoming and outgoing velocities. Pin observed
    # brackets, real reversals and pauses even inside a tracking gap.
    diff = after-before
    adjacent = q[np.where(diff>0,right,left)]
    distance = _norm(adjacent-q)
    direction = _unit(adjacent-q)
    cap = np.where(use,np.minimum(.47*distance,np.where(release,.18,.24)),0.)
    step = np.zeros(n)
    fit = np.where(release,.11,.52)
    for _ in range(18):
        pose = q + step[:,None]*direction
        acc = (pose[:-2]-2*pose[1:-1]+pose[2:])*inside[1:-1,None]
        grad = np.zeros_like(pose)
        grad[:-2] += acc
        grad[1:-1] -= 2*acc
        grad[2:] += acc
        step = np.clip(step-.06*((grad*direction).sum(1)+step*fit),0.,cap)
    return q,_advance(q,adjacent,step/np.maximum(distance,1.e-8))


def _clear_turn(joints, s, hand, proposed):
    """Check the swept fingers of just this hand, including the middle pose."""
    other = slice(22+(1-s)*20,42+(1-s)*20)
    original = joints[:,hand]
    clear = np.ones(len(joints),bool)
    for points in (original,(original+proposed)*.5,proposed):
        for joint,radius in ((15,.195),(9,.195),(6,.185),(0,.184),(21-s,.116)):
            clear &= _norm(points-joints[:,joint,None]).min(1)>radius
        for start in (1,2,4,5,16+1-s,18+1-s):
            end = start+(3 if start<6 else 2)
            axis = joints[:,end]-joints[:,start]
            v = points-joints[:,start,None]
            t = np.einsum('nkj,nj->nk',v,axis)/np.maximum(1.e-8,(axis**2).sum(1))[:,None]
            offset = v-np.clip(t,0.,1.)[:,:,None]*axis[:,None]
            clear &= _norm(offset).min(1)>(.127 if start<6 else .093)
        near = np.flatnonzero(clear & (_norm(joints[:,20]-joints[:,21])<.46))
        if len(near):
            delta = points[near,:,None]-joints[near,None,other]
            clear[near] &= _norm(delta).min((1,2))>.058
    return clear


def _turn_guard(q, goal, group, seen, fps):
    """Don't push an impulse onto a neighbouring step or onto a reappearance."""
    from limb_motion import _gaps
    def statistics(p):
        edge = np.diff(p,axis=0)
        return _norm(edge), _norm(np.diff(edge,axis=0))
    speed,acc = statistics(q)
    changed = _norm(goal-q)>1.e-5
    if not changed.any():
        return
    # A measured bracket limits a run even if the next event is nearby.
    gaps = list(_gaps(seen,group,max(1,round(.24*fps))))
    for a,b in gaps:
        if not changed[a+1:b].any():
            continue
        old,trial = q[a:b+1],goal[a:b+1]
        v,c = statistics(old)
        w,d = statistics(trial)
        if w.max()>v.max()+1.e-7 or d.sum()>c.sum()+1.e-7:
            goal[a+1:b] = old[1:-1]
    win = _windows(group,1)
    for run in _runs(changed[win].any(1),np.r_[True,np.diff(group)!=0]):
        a,b = run[[0,-1]]
        if a==b:
            continue
        first = win[a,0]
        last = win[b,2]
        v,c = statistics(goal[first:last+1])
        if (v.max()>speed[first:last].max()+1.e-7 or
                c.sum()>acc[first:last-1].sum()+1.e-7 or
                c.max(initial=0.)>acc[first:last-1].max(initial=0.)+1.e-7):
            goal[a:b+1] = q[a:b+1]
    # The first observed orientation is fixed. Check the next tenth of
    # a second as well, so a correction cannot delay a catch-up jerk.
    for a,b in gaps:
        end = min(len(q)-1,b+max(1,round(.16*fps)))
        while group[end]!=group[b]:
            end -= 1
        if end<=b or not changed[b-1:end+1].any():
            continue
        def resumption(p):
            # On the unit sphere, the extrapolation of the incoming
            # angular step is the reflection about the centre quaternion.
            centre = p[b:end]
            prev = p[b-1:end-1]
            prediction = 2.*(prev*centre).sum(1)[:,None]*centre-prev
            return _norm(prediction-p[b+1:end+1])
        old,new = resumption(q),resumption(goal)
        duration = max(1,round(.1*fps))
        if (new.sum()>old.sum()+1.e-6 or new.max()>old.max()+1.e-6 or
                new[:duration].sum()>old[:duration].sum()+1.e-6 or
                new[:duration].max()>old[:duration].max()+1.e-6):
            goal[a:end+1] = q[a:end+1]


def resolve_turns(rot, joints, group, valid, fps, detail):
    """Change global palm orientation rigidly without changing wrist IK or grip."""
    delta = np.zeros((len(group),2))
    if 'hand_palm_observed' not in detail or len(group)<3:
        return delta
    common = valid & (_norm(joints[:,20]-joints[:,21])>.152)
    for s in range(2):
        wrist = 20+s
        hand = slice(22+s*20,42+s*20)
        centre = joints[:,wrist]
        free = (common & (_norm(centre-joints[:,15])>.205) &
                (_norm(centre-joints[:,9])>.205) &
                (centre[:,1]-joints[:,7:9,1].min(1)>.32))
        # Preserve independent crop measurements that actually contributed
        # to the solve, including their full inclination and roll.
        if 'hand_metric_drive' in detail:
            direct = detail['hand_metric_observed'][:,s]
            free &= ~(direct & (detail['hand_metric_drive'][:,s]>0.))
        seen = detail['hand_palm_observed'][:,s] & valid
        q,goal = _turn_path(_quats(rot[:,wrist]),group,free,seen,fps)
        idx = np.flatnonzero(_norm(goal-q)>1.e-5)
        if not len(idx):
            continue
        change = _rot(goal[idx]) @ _rot(q[idx]).swapaxes(1,2)
        origin = centre[idx,None]
        proposed = origin+(joints[idx,hand]-origin) @ change.swapaxes(1,2)
        safe = _clear_turn(joints[idx],s,hand,proposed)
        goal[idx[~safe]] = q[idx[~safe]]
        _turn_guard(q,goal,group,seen,fps)
        safe &= _norm(goal[idx]-q[idx])>1.e-5
        idx,change = idx[safe],change[safe]
        delta[idx,s] = 2*np.arccos(np.clip((q[idx]*goal[idx]).sum(1),-1.,1.))
        rot[idx,wrist] = change @ rot[idx,wrist]
        rot[idx,hand] = change[:,None] @ rot[idx,hand]
        joints[idx,hand] = proposed[safe]
    return delta


def calibrate(motion, perf, data, rot, joints, valid):
    """Estimate a constant camera pitch from repeated upright double stance.

    Signed camera depth is the ambiguous component of a monocular fit.
    Require a steady, consistently off-centre trunk *and* pelvis. Rotating
    a whole shot together preserves changes in torso angle, including bows.
    The separate shoe frame stays level for the subsequent sole solver.
    """
    from limb_motion import _groups
    groups = _groups(motion, perf, valid)
    fps = float(motion['fps'])
    live = valid & (perf['owners']>=0)
    pitch = np.zeros(len(valid))
    wrist = palm_turns(rot, joints, groups, live, fps)
    leg_reach = _norm(joints[:,7:9]-joints[:,1:3])
    hip, ankle = joints[:,0], joints[:,7:9].mean(1)
    shoulder = joints[:,16:18].mean(1)
    feet = np.asarray(perf['feet'],float)
    seen = np.isfinite(feet).all((1,2))
    torso = np.array([(p or {}).get('torso') or 0. for p in motion['poses']])
    scale = min(640/perf['size'][0],480/perf['size'][1])
    speed = np.zeros(len(valid))
    speed[1:] = _norm(np.diff(feet,axis=0)).max(1)*scale*fps/np.maximum(20.,torso[1:])
    follow = np.abs(rot[:,0,2,2])>.72
    steady = (seen & follow & (speed<1.2) & (torso>24) &
              ((hip-ankle)[:,1]>.715) & ((shoulder-hip)[:,1]>.408) &
              (abs(joints[:,7,2]-joints[:,8,2])<.27) &
              ((joints[:,20:22,1].min(1)-ankle[:,1])>.34))
    # Pelvis and rib cage provide separate estimates. A bent torso over a
    # balanced pelvis, a profile, or a moving foot cannot calibrate gravity.
    trunk = .54*hip + .46*shoulder - ankle
    for run in _runs(live, np.r_[True,np.diff(groups)!=0]):
        ids = run[steady[run]]
        if len(ids)<max(6, round(fps*.36)):
            continue
        direction = np.sign(np.median(trunk[ids,2]))
        if not direction or np.quantile(direction*trunk[ids,2],.20)<.116:
            continue
        if np.median(direction*(hip-ankle)[ids,2]) < .097:
            continue
        # The ankle is behind the middle of the shoe in a frontal stance.
        offset = .054*np.sign(rot[ids,0,2,2])
        angle = np.arctan2(trunk[ids,2]-offset,trunk[ids,1])
        if np.quantile(abs(angle-np.median(angle)),.80) > .105:
            continue
        # Do not tilt a previously upright chest back past vertical.
        spine = shoulder[ids]-hip[ids]
        lean = np.median(np.arctan2(spine[:,2],spine[:,1]))
        limit = np.clip(direction*lean,0.,.32)
        pitch[run] = -np.clip(np.median(angle),-limit,limit)
    ids = np.flatnonzero(pitch)
    if len(ids):
        from rig import _swing
        from support_fit import _ik
        delta = _matrix(np.array([1.,0.,0.]),pitch[ids])
        legs = [7,8,10,11]
        feet_rot = rot[ids][:,legs]
        rot[ids] = delta[:,None]@rot[ids]
        rot[ids[:,None],legs] = feet_rot
        before = joints[:,7:9,1].copy()
        joints[ids] = (joints[ids]-hip[ids,None])@delta.swapaxes(-1,-2)+hip[ids,None]
        offset = data['rest_joints'][10:12]-data['rest_joints'][7:9]
        joints[ids,10:12] = joints[ids,7:9]+np.einsum('nsij,sj->nsi',feet_rot[:,:2],offset)
        # Keep the height difference between two planted feet. Shorten
        # the longer reach, never force the other knee into extension.
        change = joints[:,7:9,1]-before
        adjust = change.max(1,keepdims=True)-change
        pair = np.clip((.085-abs(before[:,0]-before[:,1]))/.052,0.,1.)
        target = joints[:,7:9]-joints[:,1:3]
        target[:,:,1] += adjust*pair[:,None]
        _ik(data,rot,joints,target,_swing)
    return dict(camera_pitch_delta=pitch, palm_turn_delta=wrist, camera_leg_reach=leg_reach)


def flight_edges(evidence, height, valid, fps, joints):
    """Extend only a confirmed jump, using both moving shoes and hip rise."""
    lift = evidence['flight_clearance']
    waist = evidence['source_waist_y']
    flag = evidence['flight_evidence']
    cut = evidence['support_cuts'].copy()
    cut[1:] |= ~valid[1:] | ~valid[:-1]
    toe = evidence['source_toe'][:,:,1]
    size = evidence['metres_per_pixel']
    for arc in _runs(flag, cut):
        if len(arc)<max(3,round(.115*fps)) or lift[arc].max()<.105:
            continue
        if np.min(joints[arc,15,1]-joints[arc,0,1])<.30:
            continue  # Floor work and inverted poses are not standing jumps.
        start, stop = arc[0], arc[-1]
        for inner, step in ((start,-1),(stop,1)):
            edge = inner+step
            outer = edge+step
            if outer<0 or outer>=len(flag) or cut[min(inner,outer)+1:max(inner,outer)+1].any():
                continue
            if flag[outer] or flag[edge] or not np.isfinite(waist[[outer,inner,edge]]).all():
                continue
            if not evidence['sole_observed'][[outer,edge]].all():
                continue
            rise = (toe[outer]-toe[edge])*size[edge]
            dy = (waist[outer]-waist[edge])*size[edge]
            if rise.min()<.008 or rise.mean()<.025 or dy<.014 or waist[inner]>=waist[edge]:
                continue
            # Reconstruct the edge on a continuous hip trajectory, retaining
            # its curvature and the original interior apex. No contact pad.
            curve = (.5*(waist[outer]+waist[inner])-waist[edge])*size[edge]
            goal = .5*(height[outer]+height[inner]+lift[inner])+np.clip(curve,-.012,.012)
            extra = min(goal-height[edge],rise.mean(),.14)
            if extra>.004:
                flag[edge] = True
                lift[edge] = extra
                start,stop = min(start,edge),max(stop,edge)
        if start==arc[0] and stop==arc[-1]:
            continue
        a,b = start-1,stop+1
        if a<0 or b>=len(flag) or cut[a+1:b+1].any() or not np.isfinite(waist[a:b+1]).all():
            continue
        # Refit the entire arc to the new boundaries, with a single gain.
        # Never reduce a measured peak or change its timing to hide a kink.
        idx = np.arange(start,stop+1)
        t = (idx-a)/(b-a)
        line = (1-t)*height[a] + t*height[b]
        rise = ((1-t)*waist[a]+t*waist[b]-waist[idx])*size[idx]
        prediction = line + .91*rise
        lift[idx] = np.maximum(lift[idx],prediction-height[idx])


def balance(solved, joints, rot, shift, planted, cuts, airborne, fps):
    """Fit the path of the pelvis and both leg chains in one coordinate frame.

    The measured vertical hip trajectory constrains curvature, not absolute
    height. Planar lock impulses are regularized separately from the source
    translation. Reproject onto both reach constraints before applying IK.
    """
    from support_fit import _ik
    from rig import _swing
    n = len(shift)
    group = np.cumsum(cuts)
    window = _windows(group, max(3,round(.15*fps)))
    focus = max(.9,.061*fps)
    base = joints[:,0].astype(float)+shift
    reference = -solved['source_waist_y']*solved['metres_per_pixel']
    flat = np.isfinite(reference)
    level = np.where(flat,reference,base[:,1])
    # A fast, observed change in height is left in the high frequency
    # component of the trajectory. Filter only its disagreement with IK.
    residual = base[:,1]-level
    change = _mean(residual,window,focus)-residual
    change[~flat[window].all(1)] = 0.
    off = base[:,[0,2]]
    diff = _mean(off,window,focus)-off
    delta = np.column_stack((.92*diff[:,0], .94*change, diff[:,1]))
    steady = planted.any(1) & ~airborne & solved['valid'] & flat
    width = np.minimum(np.arange(n)-window[:,0],window[:,-1]-np.arange(n))
    strength = np.minimum(1.,width/2.) * steady * _hand_space(joints,group,fps)
    delta = np.clip(delta,[-.038,-.036,-.075],[.038,.036,.075])*strength[:,None]
    # No slipping of the locked soles. Move the free ankle with the root
    # in the ground plane, retaining the height from the original solve.
    rel = (joints[:,7:9]-joints[:,1:3]).astype(float)
    lengths = _norm(np.diff(solved['rest_joints'][[1,4,7]],axis=0))
    distance = _norm(rel)
    allowed = np.maximum(distance, np.minimum(lengths.sum()-.0001,distance+.018))
    horiz = delta[:,None,[0,2]] * planted[...,None]
    wanted = rel[:,:,[0,2]]-horiz
    max_y = np.sqrt(np.maximum(0.,allowed**2-(wanted**2).sum(-1)))+rel[:,:,1]
    delta[:,1] = np.minimum(delta[:,1],max_y.min(1))
    new = rel.copy()
    new[:,:,[0,2]] -= horiz
    new[:,:,1] -= delta[:,None,1]
    # Reject moves that need a large knee change or cannot reach an anchor.
    reach = _norm(new)
    use = (steady & (width>0) & (delta[:,1]>=-.044) &
           ((reach<=allowed+.000002)&(reach>=distance-.021)).all(1))
    # Scale to the feasible neighbourhood instead of switching abruptly
    # between full correction and no correction at deep knee bends.
    for factor in (.80,.60,.40,.20):
        ids = np.flatnonzero(~use & steady & (width>0))
        if not len(ids):
            break
        v = rel[ids]+factor*(new[ids]-rel[ids])
        length = _norm(v)
        good = ((length<=allowed[ids]+.000001)&(length>=distance[ids]-.023)).all(1)
        good &= delta[ids,1]*factor>-.044
        new[ids[good]] = v[good]
        delta[ids[good]] *= factor
        use[ids[good]] = True
    delta[~use] = 0.
    new[~use] = rel[~use]
    before_j, before_r = joints.copy(), rot.copy()
    _ik(solved,rot,joints,new.astype(joints.dtype),_swing)
    # Skip a solve if it transfers root jitter into the knees. This is
    # one decision per continuous track, never a per-frame pose switch.
    for run in _runs(solved['valid'],cuts):
        if not use[run].any():
            continue
        def cost(x):
            v = np.diff(x,axis=0)
            reversal = _norm(v[:-1])+_norm(v[1:])-_norm(v[:-1]+v[1:])
            return np.array([_norm(np.diff(v,axis=0)).sum(),reversal.sum()])
        def score(j,s):
            return np.r_[cost(j[run,0]+s[run]),cost(j[run,4:6]+s[run,None])]
        if np.any(score(joints,shift+delta)>score(before_j,shift)+1.e-5):
            joints[run],rot[run],delta[run] = before_j[run],before_r[run],0.
    shift += delta



def vertical_path(solved, joints, rot, shift, cuts, fps):
    """Constrained fixed-foot solve across changes in support and flight.

    Hold each ankle in world coordinates. Use the intersection of the two
    feasible leg-height intervals. Bound the permitted knee bend and exclude
    ground work. Preserve height extrema and observed sharp changes of pace.
    """
    from support_fit import _ik
    from rig import _swing
    group = np.cumsum(cuts)
    win = _windows(group,max(3,round(.12*fps)))
    edges = (win[:,0]==np.arange(len(win))) | (win[:,-1]==np.arange(len(win)))
    radius = np.minimum(np.arange(len(win))-win[:,0],win[:,-1]-np.arange(len(win)))
    pose = joints[:,0,1].astype(float)+shift[:,1]
    waist = -solved['source_waist_y']*solved['metres_per_pixel']
    good = (solved['valid'] & np.isfinite(waist) & (pose>.40) & ~edges &
            (joints[:,20:22,1].min(1)-joints[:,7:9,1].min(1)>.32))
    rel = (joints[:,7:9]-joints[:,1:3]).astype(float)
    lengths = _norm(np.diff(solved['rest_joints'][[1,4,7]],axis=0)).astype(float)
    dist = _norm(rel)
    span = (rel[:,:,[0,2]]**2).sum(-1)
    lower = np.sqrt(np.maximum(0.,np.maximum(0.,dist-.031)**2-span))
    # IK becomes singular at full extension. Limit extension relative to
    # the measured flexion, so a landing cannot snap a bent knee straight.
    max_length = np.minimum(dist+.022,dist+.22*np.maximum(0.,lengths.sum()-dist))
    upper = np.sqrt(np.maximum(0.,max_length**2-span))
    lo = np.minimum(0.,(lower+rel[:,:,1]).max(1))
    hi = np.maximum(0.,(upper+rel[:,:,1]).min(1))
    good &= (rel[:,:,1]<-.18).all(1)
    # Protect genuine movements on the capture clock. Never erode the
    # height range even when the source is temporarily weak.
    for run in _runs(solved['valid'],cuts):
        for height in (pose,joints[:,15,1]+shift[:,1]):
            good[run[np.argmin(height[run])]]=False
            good[run[np.argmax(height[run])]]=False
    obs = np.where(good,waist,np.nan)
    high, low = np.max(obs[win],axis=1),np.min(obs[win],axis=1)
    peak = ((waist==high)&(pose==pose[win].max(1)))|((waist==low)&(pose==pose[win].min(1)))
    good &= ~(peak & (high-low>.04))
    cap = np.minimum(radius/2.,1.)*.032*good*_hand_space(joints,group,fps)
    lo = pose+np.maximum(lo,-cap)
    hi = pose+np.minimum(hi,cap)
    # A bounded least-squares acceleration penalty. Fixed extrema are part
    # of the fit so their neighbours approach them without a sharp corner.
    clock = np.where(np.isfinite(waist),waist,pose)
    bend = .5*(np.roll(clock,1)+np.roll(clock,-1))-clock
    bend = np.clip(bend,-.008,.008)*np.clip((abs(bend)-.002)/.006,0.,1.)
    bend[~good]=0.
    y = pose.copy()
    v = pose.copy()
    core = ~edges
    for k in range(min(100,max(16,round(1.5*fps)))):
        acc = (v[:-2]-2*v[1:-1]+v[2:]-bend[1:-1]*.42)*core[1:-1]
        grad = .083*(v-pose)
        grad[:-2]+=acc
        grad[1:-1]-=2*acc
        grad[2:]+=acc
        new = np.clip(v-.060*grad,lo,hi)
        v = new + (k/(k+3.))*(new-y)
        y = new
    delta = y-pose
    original_j,original_r=joints.copy(),rot.copy()
    rel[:,:,1] -= delta[:,None]
    _ik(solved,rot,joints,rel.astype(joints.dtype),_swing)
    for run in _runs(solved['valid'],cuts):
        if not good[run].any():
            continue
        def measure(j,dy):
            x = j[run][:,[0,4,5,15,20,21]].astype(float)+shift[run,None]
            x[:,:,1]+=dy[run,None]
            v=np.diff(x,axis=0)
            a=_norm(np.diff(v,axis=0)).sum(0)
            r=(_norm(v[:-1])+_norm(v[1:])-_norm(v[:-1]+v[1:])).sum(0)
            return np.r_[a[0],a[1:3].sum(),a.sum(),r.sum()]
        if np.any(measure(joints,delta)>measure(original_j,np.zeros_like(delta))+1.e-5):
            joints[run],rot[run],delta[run]=original_j[run],original_r[run],0.
    shift[:,1]+=delta



def settle_depth(solved, joints, rot, shift, active, cuts, fps):
    """Remove an unsupported reversal along the viewing ray near the floor.

    Locked patches, off-ground swings and measured lateral/vertical ankle
    motion are held fixed. A repeated sole at the two ends of a short
    dropout is allowed to constrain the intervening weak depth estimates.
    """
    from support_fit import _ik
    from rig import _swing
    group = np.cumsum(cuts)
    win = _windows(group,max(2,round(.105*fps)))
    i = np.arange(len(joints))
    z = joints[:,7:9,2]+shift[:,None,2]
    zref = _mean(z,win,max(.85,.045*fps))
    margin = np.minimum(solved['heels'][:,:,1],solved['toes'][:,:,1])
    mask = ((~active) & solved['valid'][:,None] & (margin<.055) &
            (joints[:,0,1:2]-joints[:,7:9,1]>.48))
    low = win[:,0]
    high = win[:,-1]
    close = np.abs(z[high]-z[low])<.065
    across = active[low] & active[high] & close
    before = z-np.roll(z,1,axis=0)
    after = np.roll(z,-1,axis=0)-z
    reversal = (before*after<0.) & (np.minimum(abs(before),abs(after))>.012)
    # Keep real steps. A contact moving quickly in the image is protected
    # unless the estimate makes a large isolated depth jump and returns.
    toe = solved['source_toe']
    projected = _norm(toe[2:]-toe[:-2])*solved['metres_per_pixel'][1:-1,None]
    agree = np.zeros_like(mask)
    agree[1:-1] = (projected<.048)
    use = mask & (across | (reversal & (agree | (abs(before-after)>.105))))
    use &= ((low<i)&(high>i))[:,None]
    use &= (_hand_space(joints,group,fps)>=1.)[:,None]
    target = joints[:,7:9]-joints[:,1:3]
    orig = _norm(target)
    dz = np.where(use,np.clip(zref-z,-.068,.068),0.)
    reach = np.linalg.norm(np.diff(solved['rest_joints'][[1,4,7]],axis=0),axis=1).sum()
    cap = np.sqrt(np.maximum(0.,np.minimum(orig+.010,orig+.3*(reach-orig))**2-
                             (target[:,:,:2]**2).sum(-1)))
    adjusted = np.clip(target[:,:,2]+dz,-cap,cap)
    trial = target.copy()
    trial[:,:,2] = np.where(use,adjusted,target[:,:,2])
    active_edit = (_norm(trial)>=orig-.020) & use
    if not active_edit.any():
        return
    original_j,original_r=joints.copy(),rot.copy()
    _ik(solved,rot,joints,np.where(active_edit[...,None],trial,target),_swing)
    for run in _runs(solved['valid'],cuts):
        for s in range(2):
            if not active_edit[run,s].any():
                continue
            def cost(j):
                v = np.diff(j[run,4+s:8+s:3]+shift[run,None],axis=0)
                return _norm(np.diff(v,axis=0)).sum(0)
            if (cost(joints)>cost(original_j)+1.e-6).any():
                for k in (1+s,4+s,7+s,10+s):
                    joints[run,k],rot[run,k] = original_j[run,k],original_r[run,k]



def stance_extension(solved, joints, rot, shift, active, cuts, fps):
    """Restore extension lost when changing the gravity frame. A common
    upward movement is bounded by the reach of *both* legs. Require sustained
    evidence of extension, never snap to a single estimated straight knee.
    """
    from support_fit import _ik
    from rig import _swing
    pitch = solved['camera_pitch_delta']
    if not np.any(pitch):
        return
    win = _windows(np.cumsum(cuts),max(2,round(.11*fps)))
    target = joints[:,7:9]-joints[:,1:3]
    length = _norm(np.diff(solved['rest_joints'][[1,4,7]],axis=0)).astype(float).sum()
    planar = (target[:,:,[0,2]].astype(float)**2).sum(-1)
    slack = np.sqrt(np.maximum(0.,length**2-planar))+target[:,:,1]
    source = solved['camera_leg_reach']
    # Estimate the envelope over several frames so the shorter, noisier
    # side at a switch of support does not force an instant release.
    close = np.maximum(0.,length-source.max(1))
    tall = np.clip(1.-np.maximum(close-.002,0.)/.025,0.,1.)
    stable = active.all(1) & solved['valid'] & (pitch!=0)
    evidence = _mean(tall*stable,win,max(.8,.042*fps))
    free = _hand_space(joints,np.cumsum(cuts),fps)
    cap = np.clip(slack.min(1)-.000002,0.,.025)
    gain = np.clip((evidence-.24)/.60,0.,1.)
    lift = np.minimum(_mean(cap,win,max(.9,.05*fps)),cap)*gain
    lift = np.minimum(cap,_mean(lift,win,max(.8,.04*fps)))
    lift *= free * (pitch!=0) * active.any(1)
    target[:,:,1] -= lift[:,None]
    _ik(solved,rot,joints,target,_swing)
    shift[:,1] += lift


def rejoin(solved, joints, rot, shift, active, cuts, fps):
    """Use the visible waist when both palms disappear during a loaded crouch.

    During hand/leg overlap the standard near-hand guard prevents any height
    fitting. Only relax it along the common vertical translation, with a
    measured waist trajectory and fixed feet, extremal poses and wrist beats.
    """
    from rig import _swing
    from support_fit import _ik
    if 'hand_bridge' not in solved:
        return
    hidden = solved['hand_bridge'].all(1)
    if not hidden.any():
        return
    owner = solved['motion_owners']
    cuts = cuts | solved['motion_cuts'] | (owner!=np.roll(owner,1)) | (owner<0)
    w = max(2,round(.13*fps))
    win = _windows(np.cumsum(cuts),w)
    p = joints[:,0,1].astype(float)+shift[:,1]
    waist = -solved['source_waist_y']*solved['metres_per_pixel']
    ok = (solved['valid'] & active.all(1) & ~solved['flight_evidence'] &
          (joints[:,15,1]-joints[:,0,1]>.34) & (owner>=0) &
          np.isfinite(waist[win]).all(1) & hidden[win].any(1))
    ok &= ((win[:,0]<win[:,w]) & (win[:,-1]>win[:,w]) &
           (np.ptp(waist[win],axis=1)>.06))
    if not ok.any():
        return
    rel = (joints[:,7:9]-joints[:,1:3]).astype(float)
    reach = _norm(rel)
    side = (rel[:,:,[0,2]]**2).sum(2)
    lo = np.sqrt(np.maximum(0.,reach[win].min(1)**2-side))+rel[:,:,1]
    hi = np.sqrt(np.maximum(0.,reach[win].max(1)**2-side))+rel[:,:,1]
    low = np.maximum(-.014,lo.max(1)+.00002)
    high = np.minimum(.014,hi.min(1)-.00002)
    for k in [0,15,20,21]:
        y = joints[:,k,1]+shift[:,1]
        low = np.maximum(low,y[win].min(1)-y+.00002)
        high = np.minimum(high,y[win].max(1)-y-.00002)
        ok &= (y!=y[win].max(1)) & (y!=y[win].min(1))
    ok &= (rel[:,:,1]<-.36).all(1)
    ok &= (reach!=reach[win].max(1)).all(1) & (reach!=reach[win].min(1)).all(1)
    if not ok.any():
        return
    interior = (win[:,0]<win[:,w]) & (win[:,-1]>win[:,w])
    lo = np.minimum(0.,low)*ok
    hi = np.maximum(0.,high)*ok
    # Penalise curvature only where it exceeds the measured waist bend.
    ref = np.where(np.isfinite(waist),waist,p)
    source = np.clip(np.diff(ref,n=2),-.012,.012)
    d = np.zeros(len(p))
    for _ in range(32):
        a = (np.diff(p+d,n=2)-source)*interior[1:-1]
        g = .14*d
        g[:-2] += a
        g[1:-1] -= 2*a
        g[2:] += a
        d = np.clip(d-.06*g,lo,hi)
    if not np.any(abs(d)>1.e-5):
        return
    jr,rr = joints.copy(),rot.copy()
    rel[:,:,1] -= d[:,None]
    _ik(solved,rot,joints,rel.astype(joints.dtype),_swing)
    for run in _runs(hidden[win].any(1),cuts):
        ids = np.arange(win[run[0],w-2],win[run[-1],w+2]+1)
        if not d[run].any():
            continue
        def score(j,sh):
            pos = j[ids][:,[0,4,5,20,21]].astype(float) + shift[ids,None]
            pos[:,:,1] += sh[ids,None]
            a = _norm(np.diff(pos,n=2,axis=0))
            return np.r_[a[:,0].sum(),a[:,1:3].sum(),a[:,3:].sum(),a[:,0].max()]
        if (score(joints,d)>score(jr,np.zeros_like(d))+1.e-5).any():
            joints[run],rot[run],d[run] = jr[run],rr[run],0.
    shift[:,1] += d


def _bounded_path(path, knees, jac, lo, hi, interior, fps):
    """Regularize both links. jac maps ankle YZ displacements to knee XYZ."""
    y = np.zeros_like(path[:,:,1:])
    v = y.copy()
    lower = (lo-path)[:,:,1:]
    upper = (hi-path)[:,:,1:]
    jac_t = jac.swapaxes(-2,-1)
    # Precondition the nearly straight leg. Moving its ankle a millimetre
    # can move the knee by several times that amount.
    h = np.eye(2) + jac_t@jac
    def acceleration(p):
        acc = (p[:-2]-2*p[1:-1]+p[2:])*interior[1:-1,None,None]
        grad = np.zeros_like(p)
        grad[:-2] += acc
        grad[1:-1] -= 2*acc
        grad[2:] += acc
        return grad
    for iteration in range(min(80,max(30,round(fps*1.6)))):
        k = knees + np.einsum('...ij,...j->...i',jac,v)
        grad = acceleration(path[:,:,1:]+v) + .16*v
        grad += np.einsum('...ij,...j->...i',jac_t,acceleration(k)+.16*(k-knees))
        new = np.clip(v-.02*grad/h.diagonal(axis1=-2,axis2=-1),lower,upper)
        v = new + iteration/(iteration+3.)*(new-y)
        y = new
    out = path.copy()
    out[:,:,1:] += y
    return out


def _align_knees(joints, rot, shift, allowed, window, weight):
    """Distribute excess knee swivel around the fixed hip-to-ankle axis.

    The tangent is orthogonal to both bone rays. A single rigid swing of
    both links preserves flexion, leg reach and every foot coordinate.
    """
    axis = _unit((joints[:,7:9]-joints[:,1:3]).astype(float))
    rel = joints[:,4:6]-joints[:,1:3]
    cross = np.cross(axis,rel)
    radius = _norm(cross)
    tangent = _unit(cross)
    points = joints[:,4:6].astype(float)+shift[:,None]
    limit = np.minimum(.020,.125*radius)*allowed*(radius>.05)
    # Do not change an established lateral turning point.
    x = points[...,0]
    limit[(x==x[window].max(1))|(x==x[window].min(1))] = 0.
    step = np.zeros_like(limit)
    for _ in range(20):
        positions = points+step[...,None]*tangent
        a = np.diff(positions,n=2,axis=0)*weight[1:-1,None,None]
        g = np.zeros_like(positions)
        g[:-2] += a
        g[1:-1] -= 2*a
        g[2:] += a
        step = np.clip(step-.04*((g*tangent).sum(-1)+.32*step),-limit,limit)
    idx,s = np.where(abs(step)>1.e-5)
    if len(idx):
        turn = _matrix(axis[idx,s],step[idx,s]/radius[idx,s])
        joints[idx,4+s] = joints[idx,1+s]+np.einsum('nij,nj->ni',turn,rel[idx,s])
        for bone in (1,4):
            rot[idx,bone+s] = turn@rot[idx,bone+s]


def impact_edges(solved, active, cuts, fps):
    """Find landing transitions without promoting an unlocked shoe to a jump."""
    flight = solved['flight_evidence']
    edge = np.zeros(len(flight),bool)
    for arc in _runs(flight & solved['valid'],cuts):
        if len(arc)>=max(2,round(.075*fps)) and solved['flight_clearance'][arc].max()>=.045:
            edge[arc[-1]] = True
    toe = solved['source_toe'][:,:,1]
    waist = solved['source_waist_y']
    for span in _runs(~active.any(1) & solved['valid'],cuts):
        if not .1*fps<=len(span)<=.65*fps or flight[span].any():
            continue
        a,b = span[0]-1,span[-1]+1
        if a<0 or b>=len(flight) or cuts[a+1] or cuts[b]:
            continue
        if not active[a].any() or not active[b].any():
            continue
        # Both toes rise, then return together while the waist descends.
        scale = solved['metres_per_pixel'][span]
        lift = (np.minimum(toe[a],toe[b])-toe[span]).min(1)*scale
        drop = (waist[b]-waist[span])*scale
        take = np.flatnonzero((lift>.035)&(drop>.045))
        if len(take)>=2:
            edge[span[take[-1]]] = True
    return edge


def strike(solved, joints, rot, shift, active, cuts, fps):
    """Match free-foot approach velocity to a planted sole on the original clock.

    Pin touchdown, the two altitude extrema and peak flexion. Track both ends
    of a jump, guarding against a premature lift or delayed return to ground.
    """
    from support_fit import _ik
    from rig import _swing
    flight = solved['flight_evidence']
    owner = solved['motion_owners']
    cuts = cuts | solved['motion_cuts'] | (owner!=np.roll(owner,1)) | (owner<0)
    group = np.cumsum(cuts)
    width = max(3,round(.19*fps))
    window = _windows(group,width)
    interior = (window[:,0]<np.arange(len(group))) & (window[:,-1]>np.arange(len(group)))
    edge = impact_edges(solved,active,cuts,fps)
    for arc in _runs(flight & solved['valid'],cuts):
        # A foot can leave the ground while the hands are supporting
        # the body. Keep the floor-work solution for the entire transition.
        if np.median(joints[arc,15,1]-joints[arc,0,1])<.34:
            edge[arc] = False
            continue
        if edge[arc[-1]]:
            edge[arc[0]] = True
    if not edge.any():
        return
    path = (joints[:,7:9]+shift[:,None]).astype(float)
    target = (joints[:,7:9]-joints[:,1:3]).astype(float)
    reach = _norm(target)
    floor = np.minimum(solved['heels'][:,:,1],solved['toes'][:,:,1])
    free = (interior & edge[window].any(1) & solved['valid'] &
            (joints[:,15,1]-joints[:,0,1]>.34) & (owner>=0) &
            (_hand_space(joints,group,fps)>=1.))
    move = free[:,None] & ~active & (target[:,:,1]<-.19)
    # Lock measured extrema in each neighbourhood, and both intervals
    # of any stationary contact. Keep lateral placement exactly.
    high = path[window].max(1)
    low = path[window].min(1)
    fixed = (reach>=reach[window].max(1)) | (reach<=reach[window].min(1))
    move &= ~fixed
    cap = np.zeros_like(path)
    cap[:,:,2] = .048*move
    cap[:,:,1] = .028*(move & flight[:,None] & (floor>.035))
    cap[(path==high)|(path==low)] = 0.
    lo = np.maximum(path-cap,low)
    hi = np.minimum(path+cap,high)
    lo[:,:,1] = np.maximum(lo[:,:,1],path[:,:,1]-np.maximum(0.,floor-.019))
    jac = np.zeros((*target.shape,2))
    for k in (1,2):
        shifted = target.copy()
        shifted[:,:,k] += .00025
        test = joints.copy()
        _ik(solved,rot.copy(),test,shifted.astype(joints.dtype),_swing)
        jac[:,:,:,k-1] = (test[:,4:6]-joints[:,4:6])/.00025
    # Penalize the impact on the adjacent ground sample as well as in flight.
    border = edge[window[:,width-1]] | edge[window[:,width+1]]
    weight = interior*(1.+.5*border)
    fitted = _bounded_path(path,joints[:,4:6]+shift[:,None],jac,lo,hi,weight,fps)
    # Bound changes in bend near the singularity of a straight knee.
    leg = _norm(np.diff(solved['rest_joints'][[1,4,7]],axis=0)).sum()
    trial = target.copy()
    distance = np.maximum(leg-reach,0.)
    longest = reach[window].max(1)
    shortest = reach[window].min(1)
    for amount in (.125,.25,.5,.75,1.):
        prop = target + amount*(fitted-path)
        diff = _norm(prop)-reach
        take = (diff<=np.minimum(.017,.32*distance)) & (diff>=-np.minimum(.018,.38*distance+.002))
        take &= (_norm(prop)<longest-1.e-5) & (_norm(prop)>shortest+1.e-5)
        trial[take] = prop[take]
    if not np.any(abs(trial-target)>1.e-6):
        return
    jr,rr = joints.copy(),rot.copy()
    _ik(solved,rot,joints,trial.astype(joints.dtype),_swing)
    _align_knees(joints,rot,shift,move,window,weight)
    # Accept individually per side and jump. Include boundary velocities.
    for block in _runs(edge[window].any(1),cuts):
        idx = np.arange(window[block[0],width-2], window[block[-1],width+2]+1)
        for s in range(2):
            keys = [1+s,4+s,7+s,10+s]
            def score(j):
                track = j[idx[:,None],keys[1:]] + shift[idx,None]
                change = _norm(np.diff(track,n=2,axis=0))
                return np.r_[change.sum(0),change.max()]
            if (score(joints)>score(jr)+1.e-5).any():
                joints[block[:,None],keys] = jr[block[:,None],keys]
                rot[block[:,None],keys] = rr[block[:,None],keys]
