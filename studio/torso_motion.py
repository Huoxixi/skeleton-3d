"""Fit the articulated spine, cervical chain and head on the original camera clock."""
import numpy as np

from hand_detail import _matrix, _norm, _smooth, _unit, _quats, _rot


def _between(a, b, fraction):
    q, r = _quats(a), _quats(b)
    r *= np.where(np.sum(q*r,axis=-1,keepdims=True)<0.,-1.,1.)
    return _rot(_unit(q+(r-q)*np.asarray(fraction)[...,None]))


def _angle(a, b):
    return np.arctan2(a[:,0]*b[:,1]-a[:,1]*b[:,0],np.sum(a[:,:2]*b[:,:2],axis=-1))


def _ramp(x, lo, hi):
    return np.clip((x-lo)/(hi-lo),0.,1.)


def _observations(motion, review, valid, owner):
    names = ('nose','left_ear','right_ear','left_shoulder','right_shoulder','left_hip','right_hip')
    world = np.full((len(valid),len(names),3),np.nan)
    xy = np.zeros((len(valid),9,2))
    seen = np.zeros((len(valid),9),bool)
    ids = [0,1,2,3,4,5,6,11,12]
    for i,(frame,row) in enumerate(zip(motion['frames'],review['rows'])):
        if not valid[i] or owner[i]<0:
            continue
        person = next((s for s in row or () if isinstance(s,dict) and s.get('track_id')==owner[i]),None)
        if not person or min(len(person.get(k,())) for k in ('kpts_xy','joint_eligibility'))<=max(ids):
            continue
        a = np.asarray(person['kpts_xy'],float)[ids]*[640.,-480.]
        seen[i] = np.asarray(person['joint_eligibility'])[ids]&np.isfinite(a).all(-1)
        xy[i] = np.where(seen[i,:,None],a,0.)
        points = (frame or {}).get('joints') or {}
        for k,key in enumerate(names):
            if points.get(key) is not None:
                world[i,k] = points[key]
    return world*[1.,-1.,-1.], xy, seen


def articulate(motion, review, perf, data, rot, joints, valid):
    """Keep the hip frame and support chain locked. No imposed phase offsets."""
    from rig import _apply
    n = len(valid)
    if n<3 or motion.get('backend')!='rtmw-instanthmr' or motion.get(
            'coordinates')!='mediapipe-world-x-right-y-down-z-away':
        return {}
    fps = float(motion['fps'])
    owner = perf['owners']
    xyz,xy,seen = _observations(motion,review,valid,owner)
    upper = xy[:,5:7].mean(1)
    lean = upper-xy[:,7:].mean(1)
    body = xyz[:,3:5].mean(1)-xyz[:,5:].mean(1)
    height = _norm(lean)
    free = joints[:,20:22,1].min(1)-joints[:,7:9,1].min(1)
    # Handstands, very foreshortened bodies and planted hands form closed chains.
    live = (valid & seen[:,5:].all(1) & (_norm(body)>.32) & (_norm(body)<.74) &
            (body[:,1]>.17) & (lean[:,1]>20.) & (height>29.) & (free>.30))
    if not live.any():
        return {}
    cuts = perf['cuts']|~valid|~np.roll(valid,1)|(owner!=np.roll(owner,1))
    cuts[0] = True
    group = np.cumsum(cuts)
    gain = (live*_ramp(free,.30,.50)*_ramp(lean[:,1],20.,42.)*
            _ramp(np.nan_to_num(body[:,1]),.17,.30))
    z = np.array([0.,0.,1.])

    def residual(value, quality, limit):
        # Only denoise innovations. Retain a coherent fast excursion, reject
        # a lone peak without borrowing from a different owner or shot.
        x = np.clip(value,-limit,limit)*quality*gain
        near = _smooth(x[:,None],group,np.full(n,.037),fps)[:,0]
        prev = np.where(cuts,x,np.roll(x,1))
        nxt = np.where(np.roll(cuts,-1),x,np.roll(x,-1))
        coherent = _ramp(abs(nxt-prev),.022,.11)*(abs(x-near)<.063)
        return (near+(.13+.61*coherent)*(x-near))*live

    rest,parents = data['rest_joints'],data['parents']
    old = rot[:,:16].astype(float)
    base = joints[:,16:18].copy()
    center = base.mean(1)
    old_neck = joints[:,15]-center
    spine = center-joints[:,0]
    roll = residual(_angle(spine,lean),.96,.135)
    # Distribute the hip-to-rib twist across the two previously identical
    # spine levels. Follow the measured shoulder bank in the upper thorax
    # without applying the clavicles' asymmetric lift a second time.
    def line_error(mat, line, minimum):
        span = _norm(line)
        unit = mat[:,:,0]
        return _angle(unit,line), _ramp(span,minimum,minimum*1.9)*_ramp(_norm(unit[:,:2]),.30,.70)
    err,weight = line_error(old[:,9],xy[:,5]-xy[:,6],19.)
    rib = residual(err,weight*.73,.15)
    pelvis,ribcage = old[:,0],_matrix(z,rib)@old[:,9]
    lower = _between(old[:,3],_between(pelvis,ribcage,.31),.65)
    upper_spine = _between(old[:,6],_between(pelvis,ribcage,.72),.84)
    # Meet the observed shoulder-centre ray by bending the lumbar and
    # thoracic links together. Keep the depth supplied by the body solve.
    goal = _apply(_matrix(z,roll),spine)
    root = joints[:,3]-joints[:,0]
    ends = center-joints[:,13:15].mean(1)
    chest_link = rest[13:15].mean(0)-rest[9]
    for _ in range(2):
        v = _apply(lower,rest[6]-rest[3])+_apply(upper_spine,rest[9]-rest[6])
        w = _apply(ribcage,chest_link)
        # Damped two-axis inverse Jacobian in camera coordinates.
        delta = goal-(root+v+w+ends)
        leverage = np.maximum(.20,v[:,1]+.40*w[:,1])
        twist = np.stack((delta[:,2],np.zeros(n),-delta[:,0]),axis=1)
        correction = np.minimum(.118,_norm(twist)/leverage)
        lower = _matrix(twist,.88*correction)@lower
        upper_spine = _matrix(twist,1.12*correction)@upper_spine
        ribcage = _matrix(twist,.40*correction)@ribcage
    for k,turn in ((3,lower),(6,upper_spine),(9,ribcage)):
        rot[live,k] = turn[live]
    def update(index):
        p = parents[index]
        joints[live,index] = joints[live,p]+_apply(rot[live,p],rest[index]-rest[p])
    for i in (6,9,12,13,14,16,17):
        update(i)
    # Rebalance the two fixed-length clavicles to retain their measured
    # slope after the new ribcage rotation, without moving the rib anchors.
    from rig import _swing
    before = base[:,0]-base[:,1]
    tangent = _unit(np.column_stack((-before[:,1],before[:,0],np.zeros(n))))
    for _ in range(2):
        delta = np.sum(tangent*(joints[:,16]-joints[:,17]),axis=1)
        for s in (0,1):
            link = joints[:,16+s]-joints[:,13+s]
            target = link+tangent*((s-.5)*delta)[:,None]
            change = _swing(link,target,limit=.024)
            rot[live,13+s] = change[live]@rot[live,13+s]
            update(16+s)
    shift = joints[:,16:18]-base
    for s in (0,1):
        joints[:,[18+s,20+s]] += shift[:,s,None]
        joints[:,22+20*s:42+20*s] += shift[:,s,None]

    # Independent eye and ear lines constrain head bank. A near profile
    # is poorly conditioned, so prioritize the three-dimensional head there.
    ears = xy[:,3]-xy[:,4]
    eyes = xy[:,1]-xy[:,2]
    ear_error,we = line_error(old[:,15],ears,8.)
    eye_error,wi = line_error(old[:,15],eyes,5.)
    we *= seen[:,3:5].all(1)
    wi *= seen[:,1:3].all(1)*.72
    agree = _ramp(abs(ear_error-eye_error),.32,.08)
    wi *= np.where(we>.20,.16+.84*agree,.86)
    error = (we*ear_error+wi*eye_error)/np.maximum(we+wi,.01)
    # In back views the image detector still supplies eyes. Those inferred
    # points and the invisible far ear are unreliable orientation targets.
    visible_face = _ramp(old[:,15,2,2],.14,.62)
    # Avoid a transient apparent face in a very fast back-to-front turn.
    visibility = _smooth(visible_face[:,None],group,np.full(n,.105),fps)[:,0]
    visible_face *= _ramp(visibility,.41,.89)
    bank = residual(error,visible_face*np.minimum(.98,we+wi),.34)
    head = _matrix(z,bank)@old[:,15]
    # Nose height relative to the ear midpoint adds a pitch observation.
    # A frontal, unobstructed view is required. Keep true yaw in 3D.
    ears_mid = xy[:,3:5].mean(1)
    tip = xy[:,0]-ears_mid
    projected = _apply(head,[0.,0.,1.])
    dy = tip[:,1]/np.maximum(.25*height,1.)
    facing = _ramp(projected[:,2],.53,.94)
    pitch = residual(projected[:,1]-dy,.55*facing*we*seen[:,0]*(abs(dy)<.78),.22)
    head = _matrix(head[:,:,0],pitch)@head
    rot[live,15] = head[live]

    # A shared contribution from thorax and skull, then a separate fit
    # to the observed ear midpoint. The neck rotates about its own base.
    neck = _between(old[:,12],_between(ribcage,head,.56),.74)
    anchor = joints[:,12]-joints[:,16:18].mean(1)
    shell = data['rest_vertices']
    # Lateral extrema within the head shell, on either side of the pivot.
    sample = shell[(abs(shell[:,1]-rest[15,1])<.055)&(abs(shell[:,2]-rest[15,2])<.045)]
    if len(sample):
        landmark = sample[[sample[:,0].argmin(),sample[:,0].argmax()]].mean(0)
        anchor += _apply(head,landmark-rest[15])
    cervical = _apply(neck,rest[15]-rest[12])
    span = ears_mid-upper
    confidence = seen[:,3:5].all(1)*_ramp(_norm(span)/np.maximum(height,1.),.13,.30)*(_norm(span)<.85*height)
    aim = residual(_angle(cervical+anchor,span),.93*confidence*visible_face,.22)
    bend = np.clip(aim*_norm((cervical+anchor)[:,:2])/np.maximum(.065,_norm(cervical[:,:2])),-.29,.29)
    # On the far side, preserve the prior 3D head-to-shoulder direction
    # as the thorax rotates. Solve a fixed cervical length along that ray.
    origin = joints[:,12]-joints[:,16:18].mean(1)
    axis = _unit(old_neck)
    perp = origin-axis*np.sum(origin*axis,axis=1,keepdims=True)
    reach = np.sqrt(np.maximum(0.,_norm(cervical)**2-_norm(perp)**2))
    prior = _swing(_apply(old[:,12],rest[15]-rest[12]),axis*reach[:,None]-perp,limit=.30)@old[:,12]
    turn = _between(prior,_matrix(z,bend)@neck,visible_face)
    rot[live,12] = turn[live]
    update(15)
    return {'spine_observed':live,'spine_shift':shift.astype(np.float32),
            'head_adjustment':np.column_stack((bank,pitch,bend)).astype(np.float32)}
