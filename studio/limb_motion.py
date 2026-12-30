# SPDX-License-Identifier: GPL-3.0-only
"""Recovery and source-conditioned regularization on the capture clock."""
import numpy as np

from hand_detail import _apply, _norm, _unit, _quats, _rot, _smooth
from torso_motion import _between


def _groups(motion, perf, valid):
    owner = np.asarray(perf['owners'])
    cuts = np.array(perf['cuts'], bool)
    evidence = motion.get('foot_evidence') or {}
    cuts |= np.asarray(evidence.get('cuts', False), bool)
    for ids in (owner, np.asarray(evidence.get('owners', owner))):
        cuts |= (ids < 0) | (ids != np.roll(ids, 1))
    cuts |= ~valid | ~np.roll(valid, 1)
    cuts[0] = True
    return np.cumsum(cuts)


def _gaps(seen, group, limit):
    # Both brackets must be observed. Never extrapolate at a boundary.
    idx = np.flatnonzero(seen)
    skip = np.diff(idx)
    for k in np.flatnonzero((skip > 1) & (skip <= limit+1)):
        a, b = idx[k:k+2]
        if group[a] == group[b]:
            yield a, b


def _fill(block, start, end):
    slots = np.arange(start+1, end)
    t = (slots-start)/(end-start)
    block[slots] = _between(block[[start]*len(slots)], block[[end]*len(slots)],
                            t.reshape((-1,) + (1,)*(block.ndim-3)))


def _neighbors(x, group, step):
    ids = np.arange(len(group))
    l, r = np.maximum(ids-step, 0), np.minimum(ids+step, len(group)-1)
    ok = (group[l] == group[r]) & (r-l == 2*step)
    return x[l], x[r], ok


def _trend(x, group):
    """Five-point symmetric correction. Cancels alternating error, leaves cubic paths alone."""
    l, r, inner = _neighbors(x, group, 1)
    ll, rr, outer = _neighbors(x, group, 2)
    d = (l+r)*.5-x
    change = .5*d - (ll+rr-2*x)/16.
    return np.where(outer[:,None], change, np.where(inner[:,None], .35*d, 0.))


def recover(motion, perf, valid, rot, rest):
    """Replace the fallback rest arm *before* evaluating FK and hand crops."""
    group = _groups(motion, perf, valid)
    fps = float(motion['fps'])
    bridge = np.zeros(rot.shape[:2], bool)
    poses = motion['poses']
    rescued = np.zeros((len(valid),2),bool)
    support = motion.get('support') or [{}]*len(valid)
    airborne = np.asarray((motion.get('foot_evidence') or {}).get('airborne',np.zeros(len(valid),bool)))
    # Both soles share one floor. Protect either side next to a support,
    # takeoff or landing, even if the opposite foot looks noisy.
    protected = airborne | np.array([any(row.get('flat',())) or max(row.get('profile',(0.,0.)))>.62
                 or row.get('pair_weight',0.)>.68 or row.get('lift_pixels',0.)>0 for row in support])
    before,after,_ = _neighbors(protected,group,1)
    for s, prefix in enumerate(('left','right')):
        for joint, name in ((16,'UpperArm'),(18,'LowerArm'),(1,'UpperLeg'),(4,'LowerLeg')):
            key = prefix + name
            seen = np.array([key in (p or {}).get('rotations',{}) or
                             key in (p or {}).get('directions',{}) for p in poses])
            seen &= valid & (np.asarray(perf['owners']) >= 0)
            for a,b in _gaps(seen, group, max(1,round(.16*fps))):
                j = joint+s
                _fill(rot[:,j],a,b)
                bridge[a+1:b,j] = True
                if joint == 18:
                    # Rebuild the unobserved palm prior as well. Direct hand
                    # observations are fitted in the next stage.
                    _fill(rot[:,20+s],a,b)
                    _fill(rot[:,22+s*20:42+s*20],a,b)
        hands = motion.get('native_hands')
        if hands:
            # A missing elbow need not imply an occluded hand. Apply any
            # independent palm/digit observations on the repaired forearm.
            from rig import _hands
            ids = [i for i in np.flatnonzero(bridge[:,18+s]) if (hands[i] or {}).get(prefix)]
            if ids:
                block = rot[ids].copy()
                _hands(block,rest,s,[hands[i][prefix] for i in ids])
                rot[ids] = block
        # A monocular depth sign can invert while the projected lower
        # leg continues its arc. Reflect only the isolated Z component,
        # leaving the measured XY and the length of the shin unchanged.
        j = 4+s
        ray = _unit(_apply(rot[:,j],rest[j+3]-rest[j]).astype(float))
        a,b,ok = _neighbors(ray,group,1)
        flip = (ok & (a[:,2]*b[:,2]>.04) & (a[:,2]*ray[:,2]<-.04)
                & (b[:,2]*ray[:,2]<-.04) & (_norm((a+b)[:,:2]*.5-ray[:,:2])<.18))
        if flip.any():
            from rig import _swing
            fix = ray[flip]*[1.,1.,-1.]
            rot[flip,j] = _swing(ray[flip],fix)@rot[flip,j]
            rescued[flip,s] = True
        j = 7+s
        # Suppress isolated shoe orientation flips. Preserve the original
        # knee path and the contact solver's subsequent stance constraints.
        q = _quats(rot[:,j])
        q *= np.cumprod(np.r_[1.,np.where((q[1:]*q[:-1]).sum(1)<0,-1.,1.)])[:,None]
        a,b,ok = _neighbors(q,group,1)
        err = _norm(_unit(a+b)-q)
        gain = ok*np.clip((err-.025)/.16,0.,1.)*np.clip((.80-_norm(a-b))/.45,0.,1.)
        gain *= ~(before|after|protected)
        # Do not introduce a partial pitch during a large, one-way pivot.
        gain *= np.clip((.64-_norm(a-b))/.30,0.,1.)
        # Consecutive reversals have a different sign than a sustained pivot.
        clean = _unit(q+_trend(q,group)*gain[:,None])
        active = gain>0
        rot[active,j] = _rot(clean[active])
        rot[:,10+s] = rot[:,j]
    return {'limb_bridge':bridge,'shin_reflected':rescued}


def _points(review, perf, valid):
    xy = np.full((len(valid), 6, 2), np.nan)
    for i, row in enumerate(review['rows']):
        if not valid[i] or perf['owners'][i] < 0:
            continue
        a = next((p for p in row or () if p and p.get('track_id')==perf['owners'][i]), None)
        if not a or min(len(a.get(k,())) for k in ('kpts_xy','joint_eligibility')) < 11:
            continue
        pts = np.asarray(a['kpts_xy'][5:11],float)
        live = np.asarray(a['joint_eligibility'][5:11],bool)
        xy[i,live] = pts[live]*[640.,-480.]
    return xy


def _alternating(positions, run, fps):
    # A single fast reversal may be an intentional hit. Two successive
    # changes of direction on the same axis indicate unstable localization.
    a,b,ok = _neighbors(positions,run,1)
    v,w = (positions-a)*fps,(b-positions)*fps
    opposed = np.clip((np.minimum(abs(v),abs(w))-.4)/1.25,0.,1.)*(v*w<0.)
    opposed = np.nan_to_num(opposed)*ok[:,None]
    l,r,_ = _neighbors(opposed,run,1)
    energy = np.max(np.minimum(opposed,np.maximum(l,r)),axis=1)
    l,r,_ = _neighbors(energy,run,1)
    return np.maximum(energy,.38*np.maximum(l,r))*ok


def _follow_pixels(motion, xy, joints, rot, rest, side, run, free, prior, noise):
    """Recover the observable part of fast beats after suppressing depth noise."""
    from rig import _swing
    n, fps = len(free), float(motion['fps'])
    shoulder, elbow, wrist = 16+side,18+side,20+side
    origin = joints[:,16:18].mean(1)
    pixel = np.array([(p or {}).get('torso') or 0. for p in motion['poses']])
    torso = _norm(origin[:,:2]-joints[:,1:3,:2].mean(1))
    good = (pixel>30.) & (torso>.28) & free
    sigma = np.full(n,.12)
    scale = _smooth((torso*good)[:,None],run,sigma,fps)/np.maximum(
        1.,_smooth((pixel*good)[:,None],run,sigma,fps))
    obs = xy[:,4+side]-xy[:,:2].mean(1)
    live = good & np.isfinite(obs).all(1)
    target = np.nan_to_num(obs)*scale
    raw = joints[:,wrist,:2]-origin[:,:2]
    delta = target-raw
    # A persistent offset is often camera foreshortening. Model the time-
    # varying part only. A rejected measurement cannot leak into its neighbours.
    live &= _norm(delta)<.16
    sigma.fill(.075)
    base = _smooth(delta*live[:,None],run,sigma,fps)/np.maximum(
        .001,_smooth(live[:,None].astype(float),run,sigma,fps))
    correction = delta-.92*base
    speed = _norm(np.diff(target,axis=0))*fps
    speed *= live[1:] & live[:-1] & (run[1:]==run[:-1])
    fast = np.clip((np.maximum(np.r_[0.,speed],np.r_[speed,0.])-.75)/1.7,0.,1.)
    gain = fast*live*np.clip((.125-_norm(correction))/.065,0.,1.)
    goal = correction*np.minimum(.82,.040/np.maximum(.0001,_norm(correction)))[:,None]*gain[:,None]
    # If the original keys already explain the measured velocity, preserve
    # them at both ends of that beat. Do not protect a hidden depth flip.
    original = prior.sum(1) + joints[:,shoulder]-origin
    error = _norm(np.diff(target-original[:,:2],axis=0))
    match = np.clip(1.-error/.045,0.,1.)*np.clip((speed-.45)/1.1,0.,1.)
    keep = np.maximum(np.r_[0.,match],np.r_[match,0.])
    l,r,interior = _neighbors(original[:,2],run,1)
    zjump = np.abs(l+r-2*original[:,2])*interior
    keep *= np.clip((.17-zjump)/.11,0.,1.)
    goal += ((original[:,:2]-raw)-goal)*keep[:,None]
    goal *= (1.-.64*noise)[:,None]
    # Reserve a final, bounded correction for fast, consistent image
    # velocities. Both ends share the error, without shifting the beat.
    residual = np.diff(target-raw-goal,axis=0)
    trust = np.clip((speed-1.)/1.4,0.,1.)*np.clip((.105-_norm(residual))/.060,0.,1.)
    trust *= (live[1:] & live[:-1])*(1.-np.maximum(noise[1:],noise[:-1]))
    step = residual*trust[:,None]
    goal[1:] += .32*step
    goal[:-1] -= .32*step
    links = np.diff(joints[:,[shoulder,elbow,wrist]].astype(float),axis=1)
    initial = links.copy()
    lengths = _norm(initial)
    for _ in range(6):
        for k in (1,0):
            residual = goal - (links-initial).sum(1)[:,:2]
            links[:,k,:2] += residual*(.72 if k==1 else .33)
            links[:,k] = _unit(links[:,k])*lengths[:,k,None]
    use = _norm(goal)>1.e-6
    for k,j in enumerate((shoulder,elbow)):
        rot[use,j] = _swing(initial[use,k],links[use,k])@rot[use,j]
        joints[use,j+2] = joints[use,j]+_apply(rot[use,j],rest[j+2]-rest[j])


def stabilize(motion, review, perf, data, rot, joints, valid):
    """Match elbow/wrist accelerations supported by pixels, keep bone lengths exact."""
    from rig import _swing
    group = _groups(motion,perf,valid)
    xy = _points(review,perf,valid)
    rest = data['rest_joints']
    fps = float(motion['fps'])
    before = joints[:,18:22].copy()
    for s in (0,1):
        shoulder, elbow, wrist = 16+s,18+s,20+s
        free = (joints[:,wrist,1]-joints[:,7:9,1].min(1) > .32) & valid & (perf['owners']>=0)
        # Do not use a hand planted on the floor as an interpolation key.
        run = group + np.cumsum(~free | ~np.roll(free,1))
        prior = np.diff(joints[:,[shoulder,elbow,wrist]].astype(float),axis=1)
        noise = _alternating(prior.sum(1),run,fps)
        for k, j in enumerate((shoulder,elbow)):
            bind = rest[j+2]-rest[j]
            v = _apply(rot[:,j],bind).astype(float)
            image = xy[:,2*k+2+s]-xy[:,2*k+s]
            l,r,ok = _neighbors(v,run,1)
            il,ir,_ = _neighbors(image,run,1)
            chord = (l+r)*.5-v
            source = (il+ir)*.5-image
            # A measured reversal with the same direction and a compatible
            # magnitude protects fast beats. The depth channel is independent.
            span = np.maximum(_norm(v[:,:2]),.085)
            pixels = np.maximum(_norm(image)/span,80.)
            obs = source/pixels[:,None]
            distance = _norm(obs-chord[:,:2])
            protect = np.clip(1.-distance/np.maximum(.009,_norm(chord[:,:2])*.85),0.,1.)
            protect *= np.clip((_norm(obs)-.006)/.022,0.,1.)
            protect = np.nan_to_num(protect)*(1.-noise)
            # A single distant excursion followed by a return has a much
            # shorter endpoint chord than the path through the middle key.
            excess = _norm(l-v)+_norm(r-v)-_norm(l-r)
            reversal = np.clip((excess*fps-1.1)/3.8,0.,1.)
            outlier = reversal*(1.-protect)
            corrected = v+chord*(.90*outlier[:,None])
            # Penalize jitter on the final links instead of filtering the
            # detector, elbow fit and wrist fit at three different delays.
            change = _trend(corrected,run)
            speed = _norm(r-l)*fps*.5
            gain = .88-.54*np.clip((speed-.45)/2.5,0.,1.)
            gain = np.maximum(gain,.90*noise)
            change[:,:2] *= (1.-protect[:,None])
            corrected += gain[:,None]*change
            use = ok & free & (_norm(corrected)>.03)
            step = _swing(v[use],corrected[use])
            rot[use,j] = step@rot[use,j]
            joints[:,j+2] = joints[:,j]+_apply(rot[:,j],bind)
        _follow_pixels(motion,xy,joints,rot,rest,s,run,free,prior,noise)
        # Preserve measured world-space palm orientation and all digit arcs.
        joints[:,22+20*s:42+20*s] += (joints[:,wrist]-before[:,2+s])[:,None]
    return {'limb_correction':joints[:,18:22]-before}
