# SPDX-License-Identifier: GPL-3.0-only
"""Offline palm and digit retargeting for the studio mannequin (Y up, Z forward).

Adapted from the local native_anon_finger_performance.py (source fusion,
contours and temporal tests) and native_anon_performance_mesh.py (skin
markers). No Blender dependency. Fit the wrist and four anatomical parameters
per finger, preserving the caller's wrist centres and all body transforms.
"""
import numpy as np


def _norm(a):
    return np.linalg.norm(a, axis=-1)


def _unit(a):
    return a / np.maximum(1.e-9, _norm(a))[..., None]


def _dot(a, b):
    return np.sum(a * b, axis=-1)


def _finger_shape(points):
    """Angle at the middle joint, wrist-to-tip reach and thumb opposition.

    Distances are relative to the wrist-to-knuckle length of each finger.
    A short *projected* finger alone cannot identify a grip.
    """
    p = points - points[..., :1, :]
    m, a, b, t = (p[..., k::4, :] for k in (5,6,7,8))
    angle = np.degrees(np.arccos(np.clip(_dot(_unit(a-m), _unit(b-a)),-1.,1.)))
    size = np.maximum(1.e-6, _norm(m))
    reach = _norm(t)/size
    thumb = _norm(p[...,4,:]-a[...,0,:])/size[...,0]
    return angle,reach,thumb


class GripViews:
    """Recheck a possible folded hand from its image, not the displayed rig."""
    def __init__(self, hmr, photo, subjects, models):
        from privacy_skeleton.live_hand_direct import DirectHandLandmarks
        bend,reach,_ = _finger_shape(hmr)
        self.check = (np.median(bend,-1)>=32.) & (np.median(reach,-1)<1.91)
        self.views = np.full((*self.check.shape,3,11), np.nan, np.float32)
        # Keep the original source-pixel hypotheses apart from the body
        # landmarks. Confidence alone is insufficient for reacquisition.
        self.wrist_views = np.full((*self.check.shape,3,21,4),np.nan,np.float32)
        # Metric wrist-relative XYZ for exactly the same accepted crops.
        # Camera axes here are +X right, +Y down and +Z away.
        self.wrist_world = np.full((*self.check.shape,3,21,3),np.nan,np.float32)
        self.photo,self.subjects = photo,subjects
        self.model = DirectHandLandmarks(threads=2,model_path=models/'hand_landmarker.task')

    def observe(self, i, image):
        import cv2
        subject = self.subjects[i]
        if not subject:
            return
        size = np.array(image.shape[1::-1])
        fit = np.array([640,480])
        crop = np.maximum(1,np.rint(size*np.min(fit/size)).astype(int))
        xy = (np.asarray(subject['kpts_xy'])*fit-(fit-crop)//2)*size/crop
        xy[~np.asarray(subject['joint_eligibility'],bool)] = np.nan
        torso = _norm(xy[5:7].mean(0)-xy[11:13].mean(0))
        for s in (0,1):
            w,other = xy[9+s],xy[10-s]
            rays = self.photo[i,s,5::4]-self.photo[i,s,0]
            rays = rays[np.isfinite(rays).all(-1)]
            axis = rays.mean(0) if len(rays)>=2 else w-xy[7+s]
            palm = torso*.157 if np.isfinite(torso) else _norm(axis) * (1. if len(rays)>=2 else .32)
            if not (palm>=7 and _norm(axis)>3 and np.isfinite(w).all()):
                continue
            if _norm(w-other)<1.20*palm:
                continue
            u = _unit(axis)
            for j,(turn,scale,travel) in enumerate(((.15,2.8,.53),(-.25,3.,.70),(-.65,3.4,.50))):
                center = w+u*palm*travel
                angle = np.arctan2(u[1],u[0])+np.pi/2+turn
                mat = cv2.getRotationMatrix2D(tuple(center),np.degrees(angle),224/(scale*palm))
                mat[:,2] += np.array([112,112])-center
                inv = cv2.invertAffineTransform(mat)
                corners = np.array([[0,0],[223,0],[0,223],[223,223]]) @ inv[:,:2].T+inv[:,2]
                if (corners.min(0)<0).any() or (corners.max(0)>=size).any():
                    continue
                (pixels,presence,_,world),_ = self.model.run_crop(image,{'source_to_model':mat})
                pos = pixels.reshape(21,3)[:,:2] @ inv[:,:2].T+inv[:,2]
                error = _norm(pos[0]-w)/palm
                if error>.85 or _norm(pos[0]-other)<(error+.20)*palm:
                    continue
                if not .32 < np.median(_norm(pos[5::4]-pos[0]))/palm < 1.85:
                    continue
                bend,reach,thumb = _finger_shape(world.reshape(21,3))
                z = pixels.reshape(21,3)[:,2]*np.linalg.norm(inv[:,0])
                self.wrist_views[i,s,j,:,:2] = pos
                self.wrist_views[i,s,j,:,2] = z-z[0]
                self.wrist_views[i,s,j,:,3] = presence.item()
                xyz = world.reshape(21,3).astype(float)
                xyz -= xyz[0].copy()
                # Invert ROI rotation only. Tensor 166 is already metric.
                xyz[:,:2] = xyz[:,:2] @ inv[:,:2].T / np.linalg.norm(inv[:,0])
                self.wrist_world[i,s,j] = xyz
                if self.check[i,s]:
                    self.views[i,s,j] = np.r_[presence.item(),error,bend,reach,thumb]


def _angle(a, b):
    return np.arctan2(a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0], _dot(a, b))


def _apply(r, v):
    return np.einsum("...ij,...j->...i", r, v)


def _transpose(m):
    return np.swapaxes(m, -1, -2)


def _matrix(axis, angle):
    x,y,z = np.moveaxis(_unit(axis), -1, 0)
    zero = np.zeros_like(x)
    k = np.stack((zero,-z,y,z,zero,-x,-y,x,zero), -1).reshape(x.shape+(3,3))
    a = np.asarray(angle)[...,None,None]
    return np.eye(3) + np.sin(a)*k + (1.-np.cos(a))*(k@k)


def _toward(a, b, gain, limit):
    axis = np.cross(a,b)
    t = np.arctan2(_norm(axis), _dot(a,b))
    return _matrix(axis, np.minimum(t,limit)*gain)


def _quats(m):
    # Eigenvector conversion also covers a 180 degree rotation.
    tr = np.trace(m, axis1=-2, axis2=-1)
    a = np.zeros(m.shape[:-2]+(4,4))
    a[...,:3,:3] = m+_transpose(m)-tr[...,None,None]*np.eye(3)
    a[...,3,3] = tr
    s = m-_transpose(m)
    a[...,3,:3] = s[...,[2,0,1],[1,2,0]]
    q = np.linalg.eigh(a)[1][...,-1]
    return q


def _rot(q):
    return _matrix(q[...,:3], 2*np.arctan2(_norm(q[...,:3]),q[...,3]))


def _shift(x, d):
    return np.roll(x, d, axis=0)


def _smooth(x, group, sigma, fps, quaternion=False):
    """Symmetric short kernel, strictly within a continuous observed subject."""
    width = np.maximum(.42, sigma*fps)
    total = x.copy()
    count = np.ones_like(width)
    for d in range(1,min(len(x),max(2,round(.14*fps))+1)):
        for step in (d,-d):
            same = group == _shift(group, step)
            if step>0:
                same[:step] = False
            else:
                same[step:] = False
            y = _shift(x,step)
            w = np.exp(-.5*(step/width)**2)*same.reshape((-1,)+(1,)*(width.ndim-1))
            count += w
            if quaternion:
                w *= np.where(_dot(x,y)<0.,-1.,1.)
            total += w[...,None]*y
    return _unit(total) if quaternion else total/count[...,None]


def _fast(rays, group, min_length):
    """Only protect a fast motion corroborated by two steps in the same direction."""
    v = _angle(_shift(rays,1), rays)
    w = _shift(v,-1)
    ok = _norm(rays) >= min_length
    same = (group==_shift(group,1)) & (group==_shift(group,-1))
    same[[0,-1]] = False
    return (ok & _shift(ok,1) & _shift(ok,-1) & (v*w>0.) & (abs(v+w)>.38)
            & same.reshape((-1,)+(1,)*(ok.ndim-1)))


def _expand(mask,group):
    """Protect the two adjacent samples supporting each measured turn."""
    out = mask.copy()
    same = (group[1:] == group[:-1]).reshape((-1,)+(1,)*(mask.ndim-1))
    out[1:] |= mask[:-1] & same
    out[:-1] |= mask[1:] & same
    return out


def _limit_speed(q, group, fast, fps):
    # Clip jumps in both directions. A release or acquisition must not snap
    # the wrist to rest. Corroborated turns may travel faster.
    cap = np.minimum(2.9, np.where(fast,1.20,.63)*30./fps)
    bound = np.cos(.5*cap)
    def run(step,values):
        y = values.copy()
        for i in (range(1,len(q)) if step==1 else range(len(q)-2,-1,-1)):
            j = i-step
            if group[i]!=group[j]:
                continue
            cosine = y[j] @ y[i]
            if abs(cosine) < bound[i]:
                v = y[i]-cosine*y[j]
                y[i] = np.copysign(bound[i],cosine)*y[j]+np.sin(.5*cap[i])*_unit(v)
        return y
    a,b = run(1,q),run(-1,q)
    q = _unit(a+np.where((_dot(a,b)<0)[:,None],-b,b))
    # A mean near a half turn can itself jump between the two shortest
    # arcs. Check the actual blended sequence as well.
    return run(1,q)


def _observe(photo, digits, eligible, group, fps):
    """Fuse wrist-relative image tracks. A missing depth remains unobserved."""
    a = photo-photo[:,:1]
    b = digits-digits[:,:1]
    va = np.isfinite(a).all(-1) & eligible[:,None]
    vb = np.isfinite(b[...,:2]).all(-1) & eligible[:,None]
    agree = va & vb & (_norm(a-b[...,:2])<8.)
    xy = np.where(vb[...,None],b[...,:2],a)
    xy = np.where(agree[...,None],.8*xy+.2*a,xy)
    xy = np.where((va|vb)[...,None],xy,0.)
    depth = np.isfinite(b[...,2]) & vb
    obs = np.concatenate((xy*[1.,-1.],np.where(depth,-b[...,2],0.)[...,None]),axis=-1)
    quality = np.where(vb,.94,np.where(va,.70,0.))
    # No interpolation across cuts, identities, missing body frames or a
    # large true movement. Keep this flag separate from current-frame evidence.
    for k in range(21):
        seen = np.flatnonzero(quality[:,k]>0.)
        gaps = np.diff(seen)
        for t in np.flatnonzero((gaps>1) & (gaps<=round(.17*fps))):
            l,r = seen[t:t+2]
            if group[l]!=group[r]:
                continue
            u,v = obs[[l,r],k,:2]
            if _norm(u-v)>max(12.,.6*_norm(u)):
                continue
            obs[l+1:r,k,:2] = np.linspace(u,v,r-l+1)[1:-1]
            quality[l+1:r,k] = .52
    return obs,quality,depth


def _palm_twist(mid, twist, basis, rest, source, visible, obs, conf, usable, group, fps, free):
    """Choose a feasible wrist roll using the projected width and thumb side.

    The projected knuckles nearly coincide edge-on. The thumb often still
    identifies the exposed side of the palm. Compare feasible rolls jointly,
    without changing the orientation on a guessed thumb alone.
    """
    short = np.linspace(-1.97,1.97,15)
    turns = _matrix(mid[:,None,:,1],short[None,:]) @ mid[:,None]
    references = np.vstack((rest[1:,0],rest[0,1],rest[0,3])) @ basis
    pred = _apply(turns[:,:,None],references)[...,:2]
    target = np.concatenate((source,obs[:,[2,4],:2]),axis=1)
    old = (pred[:,:,:4]*visible[:,None,:,None]).sum(axis=2)
    new = (source*visible[...,None]).sum(axis=1)
    adjust = .85*np.clip(_angle(old,new[:,None]),-.43,.43)
    turns = _matrix(np.array([0.,0.,1.]),adjust) @ turns
    x = _apply(turns[:,:,None],references)[...,:2]
    lengths = np.maximum(.014,_norm(x[:,:,:4]).mean(axis=2))
    radius = np.maximum(6.,_norm(source).mean(axis=1))
    diff = x/lengths[:,:,None,None]-target[:,None]/radius[:,None,None,None]
    score = np.mean(np.minimum(_norm(diff[:,:,:4]),1.)**2*visible[:,None],axis=2)
    # Require a trackable proximal thumb and distal ray. A closed fist
    # should not be rolled to fit the contour of an occluded thumb.
    thumb = (conf[:,2]>.52)&(conf[:,4]>.52)&(_norm(target[:,5])>.72*radius)
    thumb &= (abs(_angle(target[:,4],target[:,5]))<.59)
    thumb_cost = np.minimum(1.,_norm(_unit(x[:,:,4:])-_unit(target[:,None,4:])))**2
    score += (.18*thumb_cost[:,:,0]+.32*thumb_cost[:,:,1])*thumb[:,None]
    score += .022*(short[None,:]-twist[:,None])**2+.08*adjust**2
    base_score = _smooth(score,group,np.full(len(score),.039),fps)
    # The signed width across the knuckles collapses when a raised palm
    # turns edge on. Zero width is useful evidence here, not a missing hand.
    def width(points):
        long = points.mean(-2)
        lateral = points[...,0,:]-points[...,3,:]
        cross = lateral[...,0]*long[...,1]-lateral[...,1]*long[...,0]
        return cross/np.maximum(1.e-5,_dot(long,long))
    observed_width = width(source)
    width_ok = visible.all(1) & (abs(observed_width)<1.03) & (radius>8.)
    comparison = width(x[:,:,:4])-observed_width[:,None]
    score += .36*np.minimum(.80,abs(comparison))**2*width_ok[:,None]
    # Neighboring samples do not necessarily use the same forearm basis.
    # Optimize a path over actual 3-D orientations rather than smoothing
    # candidate indices across incompatible bases.
    path = np.empty(len(turns),int)
    cost = score.copy()
    back = np.zeros(cost.shape,int)
    same = (group[1:]==group[:-1]) & usable[1:] & usable[:-1]
    for i in np.flatnonzero(same)+1:
        similarity = turns[i-1].reshape(len(short),9) @ turns[i].reshape(len(short),9).T
        prev = cost[i-1,:,None]+.088*(fps/30.)**2*(3.-similarity)
        back[i] = np.argmin(prev,axis=0)
        cost[i] += np.min(prev,axis=0)
    path[:] = cost.argmin(axis=1)
    for i in np.flatnonzero(same)[::-1]:
        path[i] = back[i+1,path[i+1]]
    # Where the hand may be supporting the body, keep the support-compatible
    # forearm solution. A free swing cannot be assumed on the ground.
    chosen = turns[np.arange(len(turns)),np.where(free,path,base_score.argmin(axis=1))]
    previous = _matrix(mid[:,:,1],np.clip(twist,-1.92,1.92)) @ mid
    return np.where(usable[:,None,None],chosen,previous)


def _palm(world, rest, prior, obs, conf, group, fps, free):
    mcp = rest[1:,0]
    across = _unit(mcp[0]-mcp[-1])
    forward = mcp.mean(0)
    along = _unit(forward-_dot(forward,across)*across)
    basis = np.stack((across,along,np.cross(across,along)),axis=-1)
    source = obs[:,5::4,:2]
    visible = (conf[:,5::4]>0.) & (_norm(source)>7.)
    count = visible.sum(-1)
    def mean(v):
        return (v*visible[:,:,None]).sum(1)/np.maximum(1,count[:,None])
    ray = mean(source)
    projected = _apply(world[:,None],mcp)[...,:2]
    current = mean(projected)
    # A consistent fan of palm anchors is stronger than one projected knuckle.
    consistent = (_dot(_unit(source),_unit(ray[:,None]))>.55) & visible
    usable = (count>=2) & (consistent.sum(1)>=np.maximum(2,count-1)) & (_norm(ray)>7.)
    gain = np.where(usable,np.clip((_norm(ray)-5.)/8.,.45,1.),0.)
    fast = _fast(np.where(usable[:,None],ray,0.),group,7.)
    target = world @ basis
    # Use the display-space pivot, keeping depth from the tracked palm where available.
    turn = np.clip(_angle(current,ray),-1.80,1.80)*gain*.94
    target = _matrix(np.array([0.,0.,1.]),turn) @ target
    # Short projected hands need a direction as well as a pivot.
    axis = target[:,:,1]
    slope = np.clip(axis[:,2],-.86,.86)
    aim = np.column_stack((_unit(ray)*np.sqrt(1.-slope**2)[:,None],slope))
    target = _toward(axis,aim,.52*gain,.86) @ target
    # Twist to follow palm width. A narrow, edge-on hand cannot disambiguate
    # front from back, so it retains the 3-D prior.
    span = source[:,0]-source[:,-1]
    width = _norm(span)/np.maximum(1.,_norm(ray))
    twist_ok = usable & visible[:,0] & visible[:,-1] & (width>.32) & (width<1.45)
    long = target[:,:,1]
    lateral = np.column_stack((_unit(span),target[:,2,0]))
    lateral = _unit(lateral-long*_dot(lateral,long)[:,None])
    target = _toward(target[:,:,0],lateral,.53*twist_ok,.92) @ target
    # Bound flexion relative to the forearm and smooth in camera space so a
    # switch between native palm and fallback cannot rotate every fingertip.
    start = prior @ basis
    align = _toward(start[:,:,1],target[:,:,1],1.,1.48)
    mid = align @ start
    long = mid[:,:,1]
    twist = np.arctan2(_dot(long,np.cross(mid[:,:,0],target[:,:,0])),_dot(mid[:,:,0],target[:,:,0]))
    goal = _palm_twist(mid,twist,basis,rest,source,visible,obs,conf,usable,group,fps,free)
    q = _quats(goal)
    sigma = np.where(fast,.023,np.where(usable,.043,.063))
    q = _smooth(q,group,sigma,fps,True)
    q = _limit_speed(q,group,fast,fps)
    palm = _rot(q)
    # Prevent a fast moving forearm from leaving its hand behind.
    a = palm[:,:,1]
    over = np.arccos(np.clip(_dot(a,start[:,:,1]),-1.,1.))-1.52
    palm = _matrix(np.cross(a,start[:,:,1]),np.maximum(over,0.)) @ palm
    return palm, basis, usable, fast


def _contours(model, observed, raw, wrist, group, active):
    """One-to-one assignment of silhouette peaks. Keep ambiguous or hidden tips free."""
    edges = (raw-wrist[:,None])*[1.,-1.]
    radius = np.median(_norm(observed),axis=1)
    guess = model*(radius/np.maximum(.005,np.median(_norm(model),axis=1)))[:,None,None]
    r = np.maximum(1.,radius)[:,None,None]
    def cost(v):
        return abs(_angle(v[:,:,None],edges[:,None]))+.5*abs(_norm(v)[:,:,None]-_norm(edges)[:,None])/r
    image,mesh = cost(observed),cost(guess)
    costs = .76*image+.24*np.minimum(1.7,mesh)
    costs[:,0] = np.minimum(costs[:,0],.78*mesh[:,0]+.22*image[:,0])
    edge_len = _norm(edges)
    ok = active[:,None] & (edge_len>.34*radius[:,None]) & (edge_len<1.9*radius[:,None])
    costs = np.where(ok[:,None] & (_norm(observed)[:,:,None]>4.),costs,9.)
    # Five rows and <=8 columns. Resolve conflicts by cost, keeping a reject
    # option on every row and column. Never assign a contour to both fingers.
    pick = np.zeros_like(observed)
    for _ in range(5):
        linear = np.argmin(costs.reshape(len(raw),-1),axis=1)
        digit, edge = np.divmod(linear,raw.shape[1])
        i = np.flatnonzero(costs[np.arange(len(raw)),digit,edge]<.52)
        pick[i,digit[i]] = edges[i,edge[i]]
        costs[i,digit[i]] = 9.
        costs[i,:,edge[i]] = 9.
    close = abs(_angle(observed,pick))<.16
    for d in (-1,1):
        neighbor = _shift(pick,d)
        same = group == _shift(group,d)
        same[0 if d>0 else -1] = False
        close |= same[:,None] & (_norm(neighbor)>0.) & (abs(_angle(neighbor,pick))<.22)
    return np.where(close[...,None],pick,0.)


def _marker_rest(data, first, wrist):
    """Use six distal skin vertices of each terminal phalanx (not a bone tail)."""
    points = data["rest_joints"].astype(float)
    chain = points[first:first+20].reshape(5,4,3).copy()
    for d in range(5):
        bone = first+d*4+2
        ids = np.any((data["skin_indices"]==bone)&(data["skin_weights"]>.24),axis=1)
        v = data["rest_vertices"][ids]
        if len(v)>=6:
            chosen = np.argsort(v@(points[bone+1]-points[bone]))[-6:]
            chain[d,3] = v[chosen].mean(axis=0)
    return chain-points[wrist]


def _finger_axes(yaw, bend, sign):
    cy,sy = np.cos(yaw),np.sin(yaw)
    cb,sb = np.cos(bend),np.sin(bend)
    tangent = np.stack((cy,-sy,np.zeros_like(cy)),axis=-1)
    ray = np.stack((sy*cb,cy*cb,sign*sb),axis=-1)
    return np.stack((tangent,ray,np.cross(tangent,ray)),axis=-1)


def _pose(q, yaw, sign):
    return _finger_axes(yaw+q[...,:1],np.cumsum(q[...,1:],axis=-1),sign)


def _limits(q):
    # Physical flexion angles in radians, measured from the palm. Independent
    # lateral spread at the knuckle only. Middle and distal joints are hinges.
    lo = np.array([[-.85,-.81,-.66,-.38],[-.42,-.35,-.10,-.12],
                   [-.26,-.34,-.10,-.12],[-.26,-.34,-.10,-.12],[-.44,-.34,-.10,-.12]])
    hi = np.array([[.75,1.45,1.10,1.22],[.42,1.50,1.80,1.34],
                   [.26,1.50,1.80,1.34],[.26,1.50,1.80,1.34],[.44,1.50,1.80,1.34]])
    q = np.clip(q,lo,hi)
    # Couple distal flexion to the middle joint, retaining a loose extension.
    q[...,1:,3] = np.minimum(q[...,1:,3],.36+.82*np.maximum(0.,q[...,1:,2]))
    return q


def _initial_angles(directions, yaw, sign):
    base = np.arctan2(directions[...,0,0],directions[...,0,1])-yaw[:,0]
    spread = np.angle(np.exp(1j*base))
    aim = yaw+spread[...,None]
    longitudinal = directions[...,0]*np.sin(aim)+directions[...,1]*np.cos(aim)
    pitch = np.arctan2(directions[...,2]*sign,longitudinal)
    hinge = np.diff(pitch,axis=-1)
    hinge = np.angle(np.exp(1j*hinge))
    return _limits(np.concatenate((spread[...,None],pitch[...,:1],hinge),axis=-1))


def _positions(q, geom, jacobian=False):
    palm,start,yaw,length,sign = geom
    axes = _pose(q,yaw,sign)
    segments = palm[:,None,None] @ axes
    pieces = segments[...,1]*length[...,None]
    p = start[:,:,None]+np.cumsum(pieces,axis=2)
    if not jacobian:
        return p
    # Analytic endpoint derivatives. One spread and three serial flexions.
    turn = np.cumsum(segments[...,0]*length[...,None]*np.cos(np.cumsum(q[...,1:],axis=-1))[...,None],axis=2)
    bend = sign*segments[...,2]*length[...,None]
    jac = np.zeros(p.shape+(4,))
    jac[...,0] = turn
    for k in range(3):
        jac[:,:,k:,:,k+1] = np.cumsum(bend[:,:,k:],axis=2)
    return p,jac


def _curl_seed(raw, pts, quality, depth, group, fps):
    """A shortened digit pointing back across the palm can have a near-zero
    reprojection gradient at straight extension. Supply the flexed branch
    only with several agreeing fingers and no reliable measured depth.
    """
    q = raw.copy()
    xy = pts[:,1:,:,:2]
    base, pip, _, tip = np.moveaxis(xy,2,0)
    size = np.maximum(1.,_norm(base))
    # Distal progress along the metacarpal ray drops for a closing finger.
    progress = _dot(tip-base,_unit(base))/size
    length = _norm(tip-base)/size
    return_ray = _dot(tip-pip,_unit(base))/size
    eligible = (quality[:,1:].min(2)>.52)&(size>7.)&~depth[:,5:].reshape(len(q),4,4).any(2)
    evidence = np.clip((.62-progress)/.45,0.,1.)*np.clip((.43-return_ray)/.36,0.,1.)
    evidence *= np.clip((1.04-length)/.35,0.,1.)*eligible
    evidence *= np.clip((evidence.sum(1,keepdims=True)-.8)/1.25,0.,1.)
    strength = _smooth(evidence[...,None],group,np.full_like(evidence,.05),fps)[...,0]
    strength *= eligible*np.clip((.70-progress)/.32,0.,1.)
    q[:,1:,1:] = np.maximum(q[:,1:,1:],strength[...,None]*[1.05,1.38,.77])
    return q


def _fit(q, geom, goal, quality, iterations, prior_scale, hinge=None):
    """Damped least squares against joint rays, with bounded anatomical joints."""
    start = q.copy()
    k = np.eye(4)*np.array([1.9,1.6,1.45,1.68])**2*prior_scale
    w = quality
    for _ in range(iterations):
        p,jac = _positions(q,geom,True)
        # Downweight isolated conflicting landmarks. The 2-D target primarily
        # constrains direction, leaving room for real depth foreshortening.
        ray = _unit(goal[...,:2])
        desired = .68*_norm(p[...,:2])+.32*_norm(goal[...,:2])
        residual = goal-p
        residual[...,:2] = desired[...,None]*ray-p[...,:2]
        wt = w*np.minimum(1.,5./np.maximum(.1,abs(residual)))
        weighted = jac*wt[...,None]
        lhs = np.einsum("...ijk,...ijl->...kl",weighted,jac) + k
        rhs = np.einsum("...ijk,...ij->...k",weighted,residual) - (q-start)@k
        if hinge is not None:
            target,trust = hinge
            # A low reprojection error can hide a folded finger pointing at
            # the camera. Protect the measured middle hinge while leaving
            # the knuckle free to align the tip with the observed ray.
            lhs[:,1:,2,2] += trust
            rhs[:,1:,2] += trust*(target-q[:,1:,2])
        step = np.linalg.solve(lhs,rhs[...,None])[...,0]
        q = _limits(q+np.clip(step,-.27,.27))
    return q


def _rebound(q, geom, rays, group, usable):
    """Remove a one-frame digit reversal only when the input stays steady."""
    p = _positions(q,geom)[:,:,-1,:2]
    same = (group==_shift(group,1))&(group==_shift(group,-1))
    same[[0,-1]] = False
    stable = same[:,None] & usable
    for d in (-1,1):
        stable &= _shift(usable,d) & (abs(_angle(rays,_shift(rays,d)))<.21)
    a = _angle(_shift(p,1),p)
    b = _angle(p,_shift(p,-1))
    spike = stable & (a*b<0.) & (np.minimum(abs(a),abs(b))>.27) & (abs(a+b)<.68*np.minimum(abs(a),abs(b)))
    if spike.any():
        target = .5*(_shift(q,1)+_shift(q,-1))
        candidate = np.where(spike[...,None],target,q)
        new = _positions(candidate,geom)[:,:,-1,:2]
        change = abs(_angle(p,_shift(p,1)))+abs(_angle(p,_shift(p,-1)))
        better = abs(_angle(new,_shift(p,1)))+abs(_angle(new,_shift(p,-1))) < change
        better &= abs(_angle(new,rays)) <= abs(_angle(p,rays))+.05
        q = np.where(better[...,None],candidate,q)
        spike &= better
    return q,spike


def _recover_hand(perf,side,group,fps,eligible):
    """Promote a missing observation only with spatial and temporal agreement."""
    n = len(group)
    empty = np.zeros(n,bool)
    if 'wrist_views' not in perf:
        return perf,empty,empty
    views = np.asarray(perf['wrist_views'][:,side],float)
    if views.shape!=(n,3,21,4):
        raise ValueError("Wrist proposals must share the original frame clock")
    xy,score = views[...,:3],views[:,:,0,3]
    mcp = xy[:,:,5::4,:2]-xy[:,:,:1,:2]
    center = mcp.mean(2)
    length = _norm(center)
    quality = (score>.32) & (length>7.) & np.isfinite(views).all((2,3)) & eligible[:,None]
    # Two different angles of the same image must refer to the same wrist.
    offsets = _norm(xy[:,:,None,0,:2]-xy[:,None,:,0,:2])
    disagreement = abs(_angle(center[:,:,None],center[:,None]))
    agree = (offsets<.52*length[:,:,None]) & (disagreement<.42) & ~np.eye(3,dtype=bool)
    agree &= quality[:,None] & quality[:,:,None]
    rank = np.where(quality,score+.24*agree.sum(2),-1.)
    best = rank.argmax(1)
    sel = np.arange(n),best
    crop = xy[sel]
    conf = score[sel]
    primary = center[sel]
    real = quality[sel]
    backed = agree[sel].any(1)
    # Seek a nearby independent frame, without propagating across a cut.
    near = np.zeros(n,bool)
    for k in range(1,min(n,max(1,round(fps*.080))+1)):
        same = (group[k:]==group[:-k]) & real[k:] & real[:-k]
        same &= abs(_angle(primary[k:],primary[:-k]))<.56*k
        near[k:] |= same
        near[:-k] |= same
    use = real & ((backed & (conf>.46)) | ((conf>.65) & near))
    photo = perf['photo'][:,side]
    rays = photo[:,5::4]-photo[:,:1]
    present = np.isfinite(rays).all(2)&(_norm(rays)>7.)
    known = present.sum(1)>=2
    current = np.where(present[...,None],rays,0.).sum(1)
    consistent = (~known)|(abs(_angle(current,primary))<.41)
    # Keep confident, tracked chains. Use alternate crops to recover an
    # unseen palm, never to turn an existing fist into an open hand.
    direct = perf['digits'][:,side]
    seen = np.isfinite(direct[:,5::4,:2]-direct[:,:1,:2]).all(-1).sum(-1)>=2
    promote = use & ~known & ~seen

    candidates = np.flatnonzero(known)
    for slot in np.flatnonzero((np.diff(candidates)>1)&(np.diff(candidates)<=round(.17*fps))):
        a,b = candidates[slot:slot+2]
        if group[a]!=group[b] or not promote[a+1:b].any():continue
        # Screen only short gaps bracketed by observations. Leave fast flips alone.
        end = abs(_angle(current[a],current[b]))
        if end>1.1:continue
        u = np.arange(1,b-a)[:,None]/(b-a)
        base = (1-u)*_unit(current[a])+u*_unit(current[b])
        delta = abs(_angle(base,primary[a+1:b]))
        # All crops can agree on a sleeve. Check the sighting against the
        # palm axes bracketing the gap, allowing more deviation during a turn.
        ok = (delta<.19+.25*end) & (backed[a+1:b] | near[a+1:b])
        promote[a+1:b] &= ok
        use[a+1:b] &= ok
    if not promote.any():
        return perf,promote,use&consistent
    result = dict(perf)
    digits = result['digits'] = perf['digits'].copy()
    digits[promote,side] = crop[promote]
    return result,promote,use&consistent


def _span_roll(palm,basis,rest,obs,conf,usable,group,fps,free,perf,side,view):
    """Recover a continuous roll from the *signed* width of visible knuckles.

    Estimate width by a line fit on the measured subset, including oblique
    views where either the index or the little finger is hidden. Rotate
    about the long axis so twist does not displace the wrist.
    """
    mcp = rest[1:,0] @ basis
    source = obs[:,5::4,:2]
    good = (conf[:,5::4]>.52) & (_norm(source)>6.)
    count = good.sum(1)
    lateral = mcp[:,0]
    coeff = (lateral-(good*lateral).sum(1)[:,None]/np.maximum(count[:,None],1))*good
    width = (coeff*coeff).sum(1)
    length = _norm(mcp.mean(0))
    scale = np.maximum(1.e-8,width)
    def aspect(v):
        a = (v*good[...,None]).sum(1)/np.maximum(1,count[:,None])
        across = (v*coeff[...,None]).sum(1)/scale[:,None]
        denom = np.maximum(1.e-10,_dot(a,a))
        return length*(across[:,0]*a[:,1]-across[:,1]*a[:,0])/denom
    ratio = aspect(source)
    visible = usable & free & (count>=3) & (width>.0005) & (abs(ratio)<1.45)
    # The same projection is compatible with two wrist twists. Stay on
    # the branch supported by the temporally decoded orientation.
    roll = np.linspace(-.47,.47,15)
    alternatives = _matrix(palm[:,None,:,1],roll[None,:])@palm[:,None]
    costs = []
    for candidate in alternatives.swapaxes(0,1):
        projected = _apply(candidate[:,None],mcp)[...,:2]
        delta = np.clip(aspect(projected)-ratio,-1.3,1.3)
        costs.append(delta**2)
    costs = np.stack(costs,1)+.19*roll**2
    if 'wrist_views' in perf:
        local = perf['wrist_views'][:,side]
        score = np.nan_to_num(local[:,:,0,3])
        chosen = local[np.arange(len(local)),score.argmax(1)]
        chain = (chosen[:,5::4,:3]-chosen[:,:1,:3])*[1,-1,-1]
        normal = _unit(np.cross(chain[:,0]-chain[:,3],chain.mean(1)))
        # Distrust a local reversal when the body and current knuckles
        # agree on the opposite side. Use only the visible (camera) axis.
        z = np.nan_to_num(normal[:,2])
        trusted = view & (score.max(1)>.59) & (z*palm[:,2,2]>0.)
        dz = alternatives[:,:,2,2]-z[:,None]
        costs += 2.7*trusted[:,None]*dz**2
        visible |= trusted & usable & free
    step = roll[costs.argmin(1)]*visible
    smooth = _smooth(step[:,None],group,np.full(len(step),.039),fps)[:,0]
    # Reduce the residual on ambiguous closed silhouettes and on already
    # well resolved large hands. Do not override a trustworthy finger fan.
    span = np.sum(_norm(source)*good,axis=1)/np.maximum(count,1)
    scale = np.clip((36.-span)/15.,.28,1.)
    open_fan = np.sum((_norm(obs[:,8::4,:2])>span[:,None]*1.38)&(conf[:,8::4]>.52),axis=1)>=2
    scale *= np.where(open_fan,1.,.50)
    # Do not add a second roll impulse to an already fast rotation.
    # Only damp the new roll correction, never the measured rotation.
    velocity = _steps(palm)*(fps/30.)
    velocity[group[1:]!=group[:-1]] = 0.
    peak = np.maximum(np.r_[0.,velocity],np.r_[velocity,0.])
    scale *= 1.-.88*np.clip((peak-.43)/.52,0.,1.)
    step = (.67*smooth+.24*step)*free*usable*scale
    return _matrix(palm[:,:,1],step) @ palm, abs(step)>.01


def _visible_roll(palm,basis,rest,photo,obs,conf,free,usable,group,fps,perf,side,view):
    """Recover the palm plane on first sight, even after the old path picked
    the wrong twist. The correction is a rotation about the middle ray, so a
    real hand sweep retains its heading. Reject ambiguous projected fans.
    """
    mcp = rest[1:,0] @ basis
    def span(v):
        a = v.mean(1)
        b = v[:,0]-v[:,-1]
        return (b[:,0]*a[:,1]-b[:,1]*a[:,0])/np.maximum(1.e-9,_dot(a,a))
    raw = (photo[:,5::4]-photo[:,:1])*[1.,-1.]
    good = np.isfinite(raw).all((1,2)) & (_norm(raw)>7.).all(1)
    fused = obs[:,5::4,:2]
    seen = (conf[:,5::4]>.52).all(1) & (_norm(fused)>7.).all(1)
    target = np.where(good,span(raw),span(fused))
    # With just one outer knuckle hidden, fit the signed span from the
    # observed subset. Regress both axes against the model finger spacing.
    visible = (conf[:,5::4]>.52) & (_norm(fused)>7.)
    count = visible.sum(1)
    transverse = mcp[:,0]
    mu = (visible*transverse).sum(1)/np.maximum(1,count)
    coeff = (transverse-mu[:,None])*visible
    slope = np.sum(fused*coeff[...,None],axis=1)/np.maximum(1.e-8,(coeff**2).sum(1))[:,None]
    average = (visible[...,None]*fused).sum(1)/np.maximum(1,count)[:,None]
    part = span(average[:,None,:]+(transverse-transverse.mean())[None,:,None]*slope[:,None,:])
    target = np.where(~good & ~seen,part,target)
    valid = usable & free & (good|seen|(count>=3)) & (abs(target)<1.65)
    weight = valid*np.where(good,1.,.74)
    if 'wrist_views' in perf:
        local = perf['wrist_views'][:,side]
        chosen = local[np.arange(len(local)),np.nan_to_num(local[:,:,0,3]).argmax(1)]
        rays = (chosen[:,5::4,:2]-chosen[:,:1,:2])*[1.,-1.]
        extra = span(rays)
        trusted = view & (chosen[:,0,3]>.55) & (abs(extra)<1.65)
        both = trusted & (abs(extra-target)<.45)
        target = np.where(both,.58*target+.42*extra,target)
        weight *= np.where(trusted & ~both,.33,1.)
    target = np.where(valid,target,0.)
    # Observations on the first side of a break cannot vote on the other.
    a = _apply(palm,mcp[1])
    offsets = np.linspace(-.63,.63,19)
    scores = []
    for delta in offsets:
        proj = _apply((_matrix(a,delta)@palm)[:,None],mcp)[...,:2]
        projected = span(proj)
        residual = np.clip(projected-target,-1.5,1.5)
        scores.append(weight*residual**2+(.13+.12*(1.-weight))*delta**2)
    shift = offsets[np.argmin(np.stack(scores,1),axis=1)]
    rate = _steps(palm)*fps/30.
    rate[group[1:]!=group[:-1]] = 0.
    peak = np.maximum(np.r_[0.,rate],np.r_[rate,0.])
    shift *= 1.-.78*np.clip((peak-.38)/.8,0.,1.)
    mean = _smooth(shift[:,None],group,np.full(len(shift),.038),fps)[:,0]
    # Do not overturn a good medium-width silhouette or close-up fit
    # on marginal, strongly foreshortened evidence.
    size = _norm(average)
    reversal = target*palm[:,2,2] < 0.
    decisive = (abs(target)<.27) | (abs(target)>.61) | reversal
    agree = .22+.78*np.clip((abs(span(_apply(palm[:,None],mcp)[...,:2])-target)-.13)/.31,0.,1.)
    angle = (.26*shift+.60*mean)*valid*np.where(decisive,1.,.16*agree)
    angle *= np.where(reversal,1.,np.clip((78.-size)/21.,0.,1.))
    angle *= np.where(good|seen,1.,.74)
    return _matrix(a,angle) @ palm, abs(angle)>.01


def _bridge(palm,usable,group,free,fps):
    """Connect two short, same-track sightings by a bounded rotation."""
    done = np.zeros(len(usable),bool)
    seq = np.flatnonzero(usable & free)
    for k in np.flatnonzero((np.diff(seq)>1)&(np.diff(seq)<=round(fps*.27))):
        a,b = seq[k:k+2]
        if group[a]!=group[b] or not free[a:b+1].all():
            continue
        pair = _quats(palm[[a,b]])
        if pair[0]@pair[1]<0:pair[1]*=-1
        # An apparent half turn without intermediate evidence is ambiguous.
        if pair[0]@pair[1]<.39:continue
        u = np.arange(1,b-a)[:,None]/(b-a)
        goal = _unit((1-u)*pair[:1]+u*pair[1:])
        prior = _quats(palm[a+1:b])
        prior *= np.where(_dot(prior,goal)<0.,-1.,1.)[:,None]
        consistent = abs(_dot(prior,goal))>.76
        if not consistent.all():continue
        palm[a+1:b] = _rot(_unit(.28*prior+.72*goal))
        done[a+1:b] = True
    return done


def _side(motion, perf, data, rot, joints, valid, side, out):
    fps = float(motion["fps"])
    owner = np.asarray(perf["owners"])
    eligible = valid & (owner>=0)
    breaks = np.asarray(perf["cuts"],bool) | (owner!=_shift(owner,1)) | ~eligible | ~_shift(eligible,1)
    group = np.cumsum(breaks)
    perf,promoted,view = _recover_hand(perf,side,group,fps,eligible)
    out["hand_view"][:,side] = view
    photo = np.asarray(perf["photo"][:,side],float)
    direct = np.asarray(perf["digits"][:,side],float)
    obs,conf,depth = _observe(photo,direct,eligible,group,fps)
    if not np.any(conf):
        return
    wrist, first = 20+side,22+20*side
    sign = 2*side-1
    rest = data["rest_joints"]
    chain = _marker_rest(data,first,wrist)
    mcp = chain[1:,0]
    normal = _unit(mcp[0]-mcp[-1])
    along = _unit(mcp.mean(0)-normal*_dot(normal,mcp.mean(0)))
    neutral = _toward(along,_unit(rest[wrist]-rest[wrist-2]),.6,np.pi)
    prior = rot[:,wrist-2] @ neutral
    world = rot[:,wrist].astype(float)
    clearance = joints[:,wrist,1]-joints[:,7:9,1].min(1)
    contact = eligible & (clearance<.28)
    for _ in range(min(len(group),round(.50*fps))):
        contact = _expand(contact,group)
    palm,basis,usable,fast = _palm(world,chain,prior,obs,conf,group,fps,~contact)
    usable &= eligible
    out["hand_reacquired"][:,side] = usable & promoted
    if not usable.any():
        return
    palm,turn = _span_roll(palm,basis,chain,obs,conf,usable,group,fps,~contact,perf,side,view)
    palm, sight = _visible_roll(palm,basis,chain,photo,obs,conf,~contact,usable,group,fps,perf,side,view)
    metric = 'hand_metric_palm' in out
    if metric:
        local_frame = np.nan_to_num(out['hand_metric_palm'][:,side].astype(float))
        reliability = out['hand_metric_confidence'][:,side].astype(float)
        # An independent wrist-relative crop cannot place the body wrist.
        # Use its 3-D inclination and twist only after current-frame
        # association, protecting ground supports and ambiguous flips.
        cosine = _dot(palm[:,:,1],local_frame[:,:,1])
        support = np.clip((cosine-.36)/.46,0.,1.)*usable*~contact
        support *= np.clip((_dot(palm[:,:,2],local_frame[:,:,2])+.18)/.80,0.,1.)
        mix = reliability*support
        # Smooth residuals, not the measured trajectory of a fast wrist.
        delta = np.clip(local_frame[:,2,1]-palm[:,2,1],-.52,.52)*mix
        delta = _smooth(delta[:,None],group,np.where(fast,.029,.048),fps)[:,0]
        slope = np.clip(palm[:,2,1]+.45*delta*(mix>0.),-.97,.97)
        axis = np.column_stack((_unit(palm[:,:2,1])*np.sqrt(1.-slope**2)[:,None],slope))
        palm = _toward(palm[:,:,1],axis,(mix>0.).astype(float),.20)@palm
        roll = np.arctan2(_dot(axis,np.cross(palm[:,:,0],local_frame[:,:,0])),
                          _dot(palm[:,:,0],local_frame[:,:,0]))
        roll = _smooth((mix*np.clip(roll,-.49,.49))[:,None],group,np.where(fast,.029,.048),fps)[:,0]
        palm = _matrix(palm[:,:,1],.32*roll*(mix>0.))@palm
        out['hand_metric_drive'][:,side] = mix
    out["hand_roll"][:,side] = turn | sight
    bridge = _bridge(palm,usable,group,~contact,fps)
    out["hand_bridge"][:,side] = bridge
    # Propagate a correction through a short loss only within the same track.
    radius = max(1,round(.17*fps))
    use = usable.astype(float)
    for k in range(1,radius+1):
        for d in (-k,k):
            same = group==_shift(group,d)
            if d>0:
                same[:d] = False
            else:
                same[d:] = False
            use = np.maximum(use,(_shift(usable,d)&same)*(1-k/(radius+1)))
    use[bridge] = np.maximum(use[bridge],.88)
    active = use>0.
    a,b = _quats(world@basis),_quats(palm)
    b *= np.where(_dot(a,b)<0.,-1.,1.)[:,None]
    palm = _rot(_unit(a+(b-a)*use[:,None]))
    # The marker centres approximate the real skin, while output FK always
    # retains the exact rest lengths of the skeleton.
    v = np.diff(chain,axis=1)
    rest_dir = _unit(v) @ basis
    yaw = np.arctan2(rest_dir[...,0],rest_dir[...,1])
    pitch = np.arcsin(np.clip(sign*rest_dir[...,2],-1.,1.))
    ref = _finger_axes(yaw,pitch,sign)
    local = _transpose(world@basis)[:,None,None] @ rot[:,first:first+20].reshape(-1,5,4,3,3)[:,:,:3]
    raw = _initial_angles(_apply(local,_unit(v)),yaw,sign)
    start = _apply(palm[:,None],chain[:,0]@basis)*100.
    geom = (palm,start,yaw,_norm(v)*100.,sign)
    initial = _positions(raw,geom)[:,:,-1,:2]
    pts = obs[:,1:].reshape(-1,5,4,3)
    quality = conf[:,1:].reshape(-1,5,4)
    rays = pts[:,:,-1,:2]
    scale = _norm(start[:,1:,:2])/np.maximum(1.,_norm(pts[:,1:,0,:2]))
    ratio = np.median(scale,axis=1)
    # Prevent a foreshortened projection from being interpreted as a very
    # small hand. Ratio is in centimetres per source pixel.
    size = np.maximum(1.,np.median(_norm(pts[:,1:,0,:2]),axis=1))
    ratio = np.clip(ratio,5.0/size,11.5/size)
    contour = _contours(initial,rays,perf["contours"][:,side],photo[:,0],group,usable)
    has_edge = _norm(contour)>0.
    tips = (quality[:,:,-1]>0.) & (_norm(rays)>np.maximum(5.,.26*size[:,None])) & usable[:,None]
    has_edge &= tips
    offsets = np.where(has_edge[...,None],contour-rays,0.)
    goal = pts[:,:,1:].copy()
    goal[...,:2] += offsets[:,:,None,:]*np.array([.16,.40,.76])[None,None,:,None]
    goal *= ratio[:,None,None,None]
    level = quality[:,:,1:]*usable[:,None,None]
    level *= np.clip((_norm(pts[:,:,1:,:2])-2.)/5.,0.,1.)
    level[:,:,-1] *= tips
    weight = np.repeat(level[...,None],3,axis=-1)
    weight[...,2] *= .63*depth[:,1:].reshape(-1,5,4)[:,:,1:]
    weight[:,:,-1] *= np.where(has_edge[...,None],2.0,1.34)
    if metric:
        # Retarget each source phalanx on its own ray, using actual
        # mannequin lengths. Unknown Z carries no weight in the old fit.
        xyz = np.nan_to_num(out['hand_metric_xyz'][:,side].astype(float))
        fingers = xyz[:,1:].reshape(-1,5,4,3)
        segments = _unit(np.diff(fingers,axis=2))*geom[3][None,...,None]
        target = start[:,:,None]+np.cumsum(segments,axis=2)
        confidence = out['hand_metric_digit_confidence'][:,side]
        mismatch = abs(_angle(target[:,:,-1,:2],rays))
        compatible = np.where(tips,np.clip((.68-mismatch)/.41,0.,1.),.50)
        gain = confidence*support[:,None]*compatible
        added = gain[...,None,None]*np.array([.10,.10,.49])
        merged = weight+added
        goal = np.where(added>0.,(goal*weight+target*added)/np.maximum(1.e-8,merged),goal)
        weight = merged
        out['hand_metric_digit_drive'][:,side] = gain
    bend,reach,_ = _finger_shape(direct)
    complete = depth[:,5:].reshape(len(direct),4,4).all(2)
    extended = complete & tips[:,1:] & (bend<55.) & (reach>1.35)
    trust = np.where(extended,np.clip((reach-1.35)/.22,0.,1.)*np.clip((55.-bend)/16.,0.,1.),0.)
    trust = _smooth(trust[...,None],group,np.full_like(trust,.031),fps)[...,0]
    hinge = np.deg2rad(np.nan_to_num(bend)),120.*trust*extended
    q = _fit(raw,geom,goal,weight,5,1.,hinge)
    seed = _curl_seed(raw,pts,quality,depth,group,fps)
    if np.any(seed!=raw):
        # Only keep a bent solution if the measured digit chain supports
        # it as well as the tip. A short projection alone can be edge-on.
        curl = _fit(seed,geom,goal,weight,5,1.,hinge)
        def error(candidate):
            projection = _positions(candidate,geom)[...,:2]
            angle = abs(_angle(projection[:,:,-1],rays))
            residual = _norm(projection-goal[...,:2])
            return angle, residual.mean(axis=2)
        a0,d0 = error(q)
        a1,d1 = error(curl)
        benefit = (d0-d1)*.68+(a0-a1)*4.
        gate = np.clip(benefit/.55,0.,1.)*np.clip(1.-(a1-a0)/.064,0.,1.)
        gate = _smooth(gate[...,None],group,np.full_like(gate,.038),fps)[...,0]
        q += (curl-q)*gate[...,None]
    # Preserve sustained changes, attenuate unsupported one-frame local spikes.
    moving = _expand(_fast(np.where(tips[...,None],rays,0.),group,6.),group)
    sigma = np.where(moving,.024,np.where(tips,.043,.073))
    q = _smooth(q,group,sigma,fps)
    q = _fit(q,geom,goal,weight,2,3.8,hinge)
    # Reprojection must not reintroduce a one-frame curl at acquisition.
    q = _smooth(q,group,np.where(moving,.022,.040),fps)
    q,spike = _rebound(q,geom,rays,group,tips)
    q = raw+(q-raw)*use[:,None,None]
    solved = palm[:,None,None] @ _pose(q,yaw,sign) @ _transpose(ref) @ basis.T
    blend = (use>0.) & (use<1.)
    if blend.any():
        old_q = _quats(rot[blend,first:first+20].reshape(-1,5,4,3,3)[:,:,:3])
        new_q = _quats(solved[blend])
        new_q *= np.where(_dot(old_q,new_q)<0.,-1.,1.)[...,None]
        solved[blend] = _rot(_unit(old_q+(new_q-old_q)*use[blend,None,None,None]))
    rot[active,wrist] = (palm@basis.T)[active]
    block = rot[:,first:first+20].reshape(-1,5,4,3,3)
    block[active,:,:3] = solved[active]
    block[active,:,3] = solved[active,:,2]
    for bone in range(first,first+20):
        parent = data["parents"][bone]
        joints[active,bone] = joints[active,parent]+_apply(rot[active,parent],rest[bone]-rest[parent])
    out["hand_active"][:,side] = active
    out["hand_palm_observed"][:,side] = usable & ((conf[:,5::4]>.52).sum(1)>=2)
    out["hand_tip_observed"][:,side] = tips & (quality[:,:,-1]>.52)
    out["hand_contour"][:,side] = has_edge
    out["hand_depth"][:,side] = (weight[...,2]>0.).any(-1)
    out["hand_fast"][:,side] = fast
    out["hand_rebound"][:,side] = spike


def _relaxation(perf, side, group, fps, native, weight, opened, locked, strong_open, point, protected):
    """Estimate aperture inside a supported grasp, separately for each side.

    A fingertip can remain pointed back toward the wrist for part of a
    release. Prefer the local 3-D chain over a binary 'short finger' flag.
    Do not infer a grip from the body prior or an isolated partial curl.
    """
    n = len(weight)
    views = perf.get('grip_views')
    flex, reach, score = [], [], []
    def add(b,r,w):
        # Blend reach with the proximal interphalangeal hinge. A curled
        # distal chain may be hidden, so neither channel alone forces a fist.
        flex.append(b)
        reach.append(r)
        score.append(w)
    for pts in (native,perf['digits'][:,side]):
        b,r,_ = _finger_shape(pts)
        add(b,r,np.full(n,1.25))
    if views is not None:
        for view in views[:,side].transpose(1,0,2):
            confidence = np.clip((view[:,0]-.23)/.48,0.,1.)
            add(view[:,2:6],view[:,6:10],confidence)
    b,r = (np.stack(x,axis=1) for x in (flex,reach))
    w = np.stack(score,axis=1)[...,None]
    w = np.where(np.isfinite(b+r+w),w,0.)
    # Weight missing depth per digit. A missing finger does not vote open.
    progress = .52*np.clip((b-12.)/69.,0.,1.) + .48*np.clip((1.77-r)/.96,0.,1.)
    evidence = np.sum(w,axis=1)
    per = np.sum(w*np.nan_to_num(progress),axis=1)/np.maximum(.001,evidence)
    count = (evidence>.36).sum(-1)
    value = np.sum(per*(evidence>.36),axis=1)/np.maximum(count,1)
    good = (count>=3) & (np.median(evidence,axis=1)>.65)
    # A visible aperture after a corroborated grip begins a continuous
    # release. Continue it through brief weak views, stopping on a new
    # compact observation, explicit extension, loss or a track boundary.
    image_b,image_r,image_thumb = _finger_shape(perf['photo'][:,side])
    opposed = ((image_b>74.) & (image_r<1.18)).sum(-1)>=2
    relaxed = good & (value<.665) & (value>.17) & ~opposed
    compact = good & (value>.805)
    anchor = locked & good & (value>.70)
    history = np.zeros(n,bool)
    for d in range(1,min(n,round(.19*fps)+1)):
        history[d:] |= (group[d:]==group[:-d]) & anchor[:-d]
    # Confirm a softening over several observations; a solitary uncertain
    # crop embedded in a closed run must not make the fist bounce.
    candidates = relaxed & history & (weight>0.)
    supported = np.zeros(n,bool)
    for d in range(1,min(n,max(2,round(.105*fps)+1))):
        adjacent = candidates[d:] & candidates[:-d] & (group[d:]==group[:-d])
        supported[d:] |= adjacent
        supported[:-d] |= adjacent
    amount = np.ones((n,5))
    last = -n-1
    limit = max(1,round(.35*fps))
    for i in range(n):
        if i==0 or group[i]!=group[i-1] or compact[i] or weight[i]==0. or opened[i]:
            last = -n-1
        if supported[i]:
            last = i
        if i-last<=limit and last>=0:
            # The thumb moves away from the index early during release.
            # Use the common curl only for absent or unreliable fingers.
            near = i if good[i] else last
            joint = np.where(evidence[near]>.36,per[near],value[near])
            centre = np.clip(.14+.74*value[near],.34,.61)
            amount[i,0] = centre*.64
            amount[i,1:] = np.clip(centre+.55*(joint-value[near]),.20,.68)
    # A renewed, weak two-dimensional fold during release is insufficient
    # to close the entire hand again.
    # After a local loss, a hand can look extended in one view and
    # foreshortened in the next. Never relatch from this weak cue alone.
    uncertain = (weight>0.) & ~good & ~compact
    recent = np.zeros(n,bool)
    ahead = np.zeros(n,bool)
    spreading = opened & ~point
    reliable_open = spreading & _shift(spreading,-1) & (group==_shift(group,-1))
    reliable_open[-1] = False
    for d in range(1,min(n,round(.20*fps)+1)):
        same = group[d:]==group[:-d]
        recent[d:] |= opened[:-d] & same
        ahead[:-d] |= opened[d:] & same
    soft = recent & ahead & uncertain
    amount[soft] = np.minimum(amount[soft],np.array([.28,.50,.50,.50,.50]))
    # During a visible release the tips often disappear against the
    # palm. Approach a measured, sustained extension in a few samples
    # instead of holding the strongest grip until frame of full visibility.
    lasting = strong_open & _shift(strong_open,-1) & (group==_shift(group,-1))
    lasting[-1] = False
    for d in range(1,min(n,round(.19*fps)+1)):
        ids = np.flatnonzero(lasting[d:] & (group[d:]==group[:-d]) & (weight[:-d]>0.))
        amount[ids] = np.minimum(amount[ids],np.clip(.13+d/(.18*fps),.15,1.))
    # Finger opening usually precedes the first full extension by several
    # samples. Only anticipate a sustained opening, never a single glitch.
    for d in range(1,min(n,round(.17*fps)+1)):
        same = group[d:]==group[:-d]
        ids = np.flatnonzero(reliable_open[d:] & same & (weight[:-d]>0.))
        amount[ids] = np.minimum(amount[ids],np.clip(.12+d/(.22*fps),.18,1.))
    # When the thumb lifts off before the four fingertips unroll, a
    # short cluster can still look like a fist. Require a projected gap,
    # agreement from the local crops and an impending measured release.
    if views is not None:
        local_gap = ((views[:,side,:,0]>.4) & (views[:,side,:,10]>.33)).sum(-1)>=2
        gap = local_gap & (image_thumb>.70) & ((image_r>1.32).sum(-1)>=2)
        approaching = np.zeros(n,bool)
        for d in range(1,min(n,round(.14*fps)+1)):
            approaching[:-d] |= supported[d:] & (group[:-d]==group[d:])
        early = gap & approaching & history & (weight>0.) & ~opened
        amount[early] = np.minimum(amount[early],np.array([.28,.50,.54,.56,.57]))
    amount = _smooth(amount,group,np.full(n,.046),fps)
    # No propagation into other gestures. Keep exactly the unconstrained
    # rotations, including the thumb, for a clear point, V or spread.
    result = np.minimum(weight[:,None],amount)
    # A multi-finger extension just before closure is not an instantaneous
    # fist. Let the independent digit fit lead through the visible closing
    # arc. Faster well-observed closures can complete sooner.
    both = spreading & _shift(spreading,1) & (group==_shift(group,1))
    both[0] = False
    # A fast closure can finish before the smoothing window does. Require
    # both a tight 3-D cluster and folded image chains to shorten the ramp.
    short = ((r[:,:2]<.90).sum(-1)>=3).any(-1) & opposed & locked
    for d in range(1,min(n,round(.16*fps)+1)):
        same = group[d:]==group[:-d]
        ids = np.flatnonzero(both[:-d] & same & (weight[d:]>0.) & good[d:])+d
        speed = np.clip((value[ids]-.72)/.24,0.,1.)
        speed[short[ids]] = 1.
        cap = np.clip((d/fps-.032)/(.15-.085*speed),0.,1.)
        result[ids] = np.minimum(result[ids],cap[:,None]**2)
    result[opened] = 0.
    # Preserve brief releases where a valid finger was only visible
    # in the side image. Do not keep the next grasp across an open hand.
    result[soft] = np.minimum(result[soft],amount[soft]*.84)
    # A three-frame local release may span the final unobserved samples.
    # Ease out of a partial grasp using the surviving curled chains. Do
    # not extend the previous grip past an explicit pointing or spread.
    release = (amount[:,0]<.65) & (weight>0.) & ~opened
    curved = (((image_b>25.) & (image_r<1.65)).sum(-1)>=2) | ((image_b>45.).sum(-1)>=2)
    run = group+np.cumsum(opened)
    for d in range(1,min(n,round(.11*fps)+1)):
        same = run[d:]==run[:-d]
        ids = np.flatnonzero(same & release[:-d] & curved[d:] & ~opened[d:])+d
        result[ids] = np.maximum(result[ids],result[ids-d]*np.exp(-d/(.116*fps)))
    # Distinguish a 1-sample observation flip from true opening, without
    # borrowing across cuts or overwriting any confirmed extended digits.
    isolated = opened & ~protected & ~_shift(opened,1) & ~_shift(opened,-1)
    isolated &= (group==_shift(group,1)) & (group==_shift(group,-1))
    isolated[[0,-1]]=False
    ids = np.flatnonzero(isolated & (weight>.32))
    result[ids] = .5*(result[ids-1]+result[ids+1])
    # In release, a bent 2D solution can remain stuck on itself. Gradually
    # remove that extra bend as the constraint moves away from full flexion.
    unfold = np.clip((1.-amount[:,1:].mean(-1))*1.55,0.,1.)
    unfold *= np.clip(result[:,1:].mean(-1)*4.,0.,1.)
    return result,unfold


def _grip_track(motion, perf, side, valid):
    """Infer coordinated flexion separately from the per-tip direction fit.

    The full-body estimator tends to under-bend hands. Use it to corroborate
    short or occluded finger chains, never as the sole reason to make a fist.
    Explicit extensions take priority over short-gap carry.
    """
    n,fps = len(valid),float(motion['fps'])
    owner = perf['owners']
    ok = valid & (owner>=0)
    cuts = perf['cuts'] | ~ok | ~_shift(ok,1) | (owner!=_shift(owner,1))
    group = np.cumsum(cuts)
    hand = ('left','right')[side]
    native = np.full((n,21,3),np.nan)
    for i,pose in enumerate(motion['poses']):
        points = (((pose or {}).get('hands') or {}).get(hand) or {}).get('points')
        if points and len(points)==21:
            for k,pt in enumerate(points):
                if pt is not None:
                    native[i,k] = pt
    # Local 3D and double-crop data. Only score complete chains and never
    # consume the visibility of a single joint as depth of the whole hand.
    folded,opened,pair,straight = np.zeros((4,n),bool)
    selective = np.zeros(n,bool)
    separating = np.zeros(n,bool)
    pointed = np.zeros((n,4),bool)
    bent = np.zeros((n,4),bool)
    for points in (native,perf['digits'][:,side]):
        bend,reach,thumb = _finger_shape(points)
        long = (reach>1.54)&(bend<39.)
        opened |= long.any(-1) | ((reach>1.60).sum(-1)>=2)
        straight |= long.sum(-1)>=3
        flex = ((bend>49.)&(reach<1.39)) | ((bend>35.)&(reach<1.06))
        # A single digit can straighten toward the camera well before
        # reaching its full projected length. Compare to the curled peers.
        selective |= ((bend<34.) & (reach>1.25)).any(-1) & (flex.sum(-1)>=2)
        pointed |= (bend<32.) & (reach>1.38) & (flex.sum(-1)>=2)[:,None]
        bent |= (bend>58.) & (reach<1.18)
        # The first departing digit may still be bent and foreshortened.
        # Confirm its movement with the next clear extension.
        peers = ((bend[:,None,:]-bend[:,:,None]>18.) &
                 (reach[:,:,None]-reach[:,None,:]>.30)).sum(-1)
        separating |= ((peers>=2) & (reach>1.10)).any(-1)
        folded |= (flex.sum(-1)>=3) & ~long.any(-1)
        pair |= ((bend>54.) & (reach<1.12)).sum(-1)>=2
    # The 2D chain supplies evidence of a direction reversal. Keep the
    # extension veto for pointing fingers even with three others curled.
    photo = perf['photo'][:,side]
    bend,reach,thumb = _finger_shape(photo)
    size = _norm(photo[:,5::4]-photo[:,:1])
    known = (size>5.) & np.isfinite(reach)
    image_folded = known & (bend>60.) & (reach<1.12)
    reverse = (known & (reach<1.14) & (bend>53.)).sum(-1)>=3
    conflict = (opened | selective) & ((known & (reach<1.15) & (bend>100.)).sum(-1)>=2)
    partial = (known & (reach<1.60) & (bend>26.)).sum(-1)>=2
    clear = (known & (reach>1.68) & (bend<24.))
    spread = clear.sum(-1)>=2
    extended = clear.any(-1) & ((known & (reach<1.32)).sum(-1)>=2)
    seed = folded | reverse | (pair & partial)
    support = seed | partial | pair
    multi = np.zeros(n,bool)
    resting = np.zeros(n,bool)
    loose = np.zeros(n,bool)
    if 'hmr_digits' in perf:
        bend,reach,thumb = _finger_shape(perf['hmr_digits'][:,side])
        mean = np.median(bend,axis=1)
        length = np.median(reach,axis=1)
        plausible = (mean>32.) & (length<1.90) & (thumb<.65)
        curled = (mean>44.) & (length<1.73) & (thumb<.57)
        tight = ((reach<1.74).sum(1)>=2) & (mean>42.) & (thumb<.58)
        seed |= (curled | tight) & partial
        support |= plausible
        if 'grip_views' in perf:
            views = perf['grip_views'][:,side]
            presence = views[...,0]
            flex = np.median(views[...,2:6],axis=2)
            rays = views[...,6:10]
            compact = (flex>54.) & (np.median(rays,axis=2)<1.24) & (rays.max(2)<1.48)
            votes = (compact & (presence>.38)).sum(-1)
            multi = plausible & ((compact & (presence>.58)).sum(-1)>=2)
            strong_view = (compact & (presence>.78)).any(-1)
            corroborated = (votes>=2) | ((votes>=1) & (curled | partial | strong_view))
            seed |= plausible & corroborated
            open_view = (presence>.58) & (rays.max(2)>1.73) & (flex<29.)
            opened |= open_view.sum(-1)>=2
        # From the side, the local 3-D fit can put several fingertips
        # inside the palm for an entire relaxed pose. Compare against both
        # the body estimator and visible distal chains before coupling them.
        body_loose = ok & (mean<34.) & (length>1.83)
        image_b,image_r,_ = _finger_shape(photo)
        long = known & (image_b<60.) & (image_r>1.32)
        gentle = known & (image_b>54.) & (image_r>.98) & (image_r<1.53)
        compact_image = (known & (image_r<.97) & (image_b>55.)).sum(-1)>=2
        resting = body_loose & (long.sum(-1)>=2) & ~compact_image
        loose = body_loose & (gentle.sum(-1)>=2) & ~compact_image & ~resting
        # Isolated disagreements cannot cancel a high-confidence closure.
        # Each view is on the same clock; look only within the same track.
        support_count = np.zeros((n,2),np.int32)
        signals = np.stack((resting,loose),axis=1)
        radius = max(1,round(.10*fps))
        for d in range(1,min(n,radius+1)):
            same = (group[d:]==group[:-d])[:,None]
            support_count[d:] += same & signals[:-d]
            support_count[:-d] += same & signals[d:]
        resting &= support_count[:,0]>=radius
        loose &= support_count[:,1]>=radius
    # Coincident tips at low resolution sometimes look like a straight
    # line. Require two independent ROI fits before overriding 2D alone.
    # Guard against short native-depth flips when two or more projected
    # digits still visibly double back between confirmed closed poses.
    if conflict.any():
        measured,_reach,_thumb = _finger_shape(perf['digits'][:,side])
        conflict &= ~((measured<39.) & (_reach>1.54)).any(-1)
        seed[conflict] = False
        opened[conflict] = False
        straight[conflict] = False
    selective &= ~conflict
    selective[:-1] |= separating[:-1] & selective[1:] & (group[1:]==group[:-1])
    # A lone extended finger is often the first one to disappear edge-on.
    # A gap in that specific chain is not evidence of its flexion. Keep
    # the independent fit until that digit visibly closes or the gap ends.
    carry = np.zeros((n,4),bool)
    for direction in (-1,1):
        state = pointed.copy()
        for _ in range(max(1,round(.17*fps))):
            state = _shift(state,direction) & (group==_shift(group,direction))[:,None]
            state[0 if direction==1 else -1] = False
            state &= ~bent & ~image_folded
            carry |= state
    selective |= carry.any(1)
    opened |= selective | resting | ((spread | extended) & ~multi)
    seed &= ~opened & ok
    support &= ~opened & ok
    # Reject an isolated low-resolution coincidence. Do not borrow from
    # the other hand, an invalid pose or a different subject or shot.
    near = np.zeros(n,bool)
    runs = group+np.cumsum(opened)
    for d in range(1,max(2,round(.15*fps)+1)):
        same = runs[d:]==runs[:-d]
        near[d:] |= same & seed[:-d]
        near[:-d] |= same & seed[d:]
    confirmed = seed & (near | folded | multi)
    weight = confirmed.astype(float)
    anchors = np.flatnonzero(confirmed)
    for l,r in zip(anchors,anchors[1:]):
        if (r-l<=round(.34*fps) and group[l]==group[r] and
                not opened[l:r+1].any() and support[l:r+1].mean()>=.6):
            weight[l+1:r] = .96
    # A compact sequence may start or end briefly out of view. Require
    # corroborating evidence at each extra frame. Do not fill long losses.
    for d in (1,-1):
        alive = weight>.9
        for k in range(1,max(2,round(.105*fps)+1)):
            alive = _shift(alive,d) & support & (group==_shift(group,d))
            alive[0 if d==1 else -1] = False
            weight[alive] = np.maximum(weight[alive],.98-.07*k)
    strength = _smooth(weight[:,None],group,np.full(n,.033),fps)[:,0]
    strength[~ok] = 0.
    strength[strength<.035] = 0.
    amount,unfold = _relaxation(perf,side,group,fps,native,strength,opened,confirmed,straight,selective,straight | selective | extended | resting)
    # A curved silhouette whose tips have yet to return inside the palm
    # supports partial flexion. Never create a new grasp from this cue.
    if loose.any():
        mix = _smooth(loose[:,None].astype(float),group,np.full(n,.044),fps)[:,0]
        cap = 1.-mix[:,None]*np.array([.70,.56,.54,.53,.52])
        amount = np.minimum(amount,cap)
        unfold = np.maximum(unfold,.82*mix*np.clip(amount[:,1:].mean(-1)*4.,0.,1.))
    release = np.zeros(n,float)
    for k in range(1,min(n,round(.37*fps)+1)):
        same = group[k:]==group[:-k]
        release[k:] = np.maximum(release[k:],same*confirmed[:-k]*min(1.,max(0.,(.37-k/fps)/.16)))
    release *= straight & ok & (strength<.25)
    release = _smooth(release[:,None],group,np.full(n,.032),fps)[:,0]
    release[~ok | (release<.045) | selective | resting] = 0.
    return amount,confirmed,release,unfold


def _apply_grip(data,rot,joints,side,strength,release,unfold):
    """Close in palm space, then blend local rotations and rebuild the FK.

    The thumb crosses the outside of the folded index and middle fingers.
    Segment lengths, wrist, palm roll and every proximal joint stay fixed.
    """
    idx = np.flatnonzero((strength>0.).any(-1) | (release>0.))
    if not idx.size:
        return
    wrist,first = 20+side,22+side*20
    chain = _marker_rest(data,first,wrist)
    mcp = chain[1:,0]
    across = _unit(mcp[0]-mcp[-1])
    along = _unit(mcp.mean(0)-across*_dot(across,mcp.mean(0)))
    basis = np.stack((across,along,np.cross(across,along)),axis=-1)
    sign = 2*side-1
    ray = _unit(np.diff(chain,axis=1))@basis
    yaw = np.arctan2(ray[...,0],ray[...,1])
    pitch = np.arcsin(np.clip(sign*ray[...,2],-1.,1.))
    reference = _finger_axes(yaw,pitch,sign)
    # Anatomical target for occluded segments. Little finger inclines
    # inward more than the index. Thumb opposition needs a separate axis.
    close = np.deg2rad([[78,93,59],[81,94,61],[81,95,61],[82,94,61]])
    heading = np.deg2rad([[8],[5],[2],[-3]])
    target = _finger_axes(heading+np.zeros((4,3)),np.cumsum(close,axis=1),sign)
    finger = target @ _transpose(reference[1:])
    thumb = _unit(np.array([[.67,.42,.61],[-.27,.63,.73],[-.92,.37,.01]])*[1.,1.,sign])
    thumb_rot = _toward(ray[0],thumb,1.,np.pi)
    goal = basis @ np.concatenate((thumb_rot[None],finger)) @ basis.T
    goal[:,1:] = _transpose(goal[:,:-1]) @ goal[:,1:]
    straight = basis @ _finger_axes(yaw,np.zeros_like(yaw),sign) @ _transpose(reference) @ basis.T
    straight[:,1:] = _transpose(straight[:,:-1]) @ straight[:,1:]
    rest = data['rest_joints']
    for k in range(3):
        bones = first + k + np.arange(5)*4
        parents = data['parents'][bones]
        pairs = (idx[:,None],bones)
        prev = (idx[:,None],parents)
        # Sample the original parent before changing this generation.
        initial = rot[prev] if k==0 else original
        original = rot[pairs].copy()
        a = _quats(_transpose(initial) @ original)
        b = _quats(goal[:,k])
        b = b*np.where(_dot(a,b)<0.,-1.,1.)[...,None]
        relax = _quats(straight[1:,k])
        neutral = relax*np.where(_dot(a[:,1:],relax)<0.,-1.,1.)[...,None]
        a[:,1:] = _unit(a[:,1:] + (neutral-a[:,1:])*unfold[idx,None,None])
        # Keep natural variations in flexion within an established grip.
        delta = .94*strength[idx,:,None]
        mixed = _unit(a+(b-a)*delta)
        current = mixed[:,1:]
        relax = relax*np.where(_dot(current,relax)<0.,-1.,1.)[...,None]
        current += (relax-current)*(.76*release[idx,None,None])
        local = _rot(_unit(mixed))
        rot[pairs] = rot[prev] @ local
        joints[idx[:,None],bones+1] = joints[pairs]+_apply(rot[pairs],rest[bones+1]-rest[bones])
    rot[idx[:,None],bones+1] = rot[pairs]


def _steps(matrices):
    rel = matrices[1:] @ _transpose(matrices[:-1])
    return np.arccos(np.clip((np.trace(rel,axis1=-2,axis2=-1)-1.)*.5,-1.,1.))


def _track_hand(motion, perf, data, rot, joints, valid, side, out):
    """Resolve short discontinuities in joint space, preserving the moving wrist.

    A proposal switch can reverse a chain of three phalanges in one sample.
    Measure the distal rotation *relative to the palm*. This removes genuine
    arm/wrist motion, which is especially large on fast swings. Interpolate
    each affected finger in its parent's frame, then rebuild all its children.
    """
    n,fps = len(valid),float(motion['fps'])
    if n<3:
        return
    owner = perf['owners']
    live = valid & (owner>=0) & out['hand_active'][:,side]
    # Preserve the original solution around potential hand-floor contacts.
    # In a cropped pose the hands can define the support plane themselves.
    live &= joints[:,20+side,1]-joints[:,7:9,1].min(1)>.24
    cuts = perf['cuts'] | ~live | ~_shift(live,1) | (owner!=_shift(owner,1))
    group = np.cumsum(cuts)
    wrist,first = 20+side,22+20*side
    bones = np.arange(first,first+20).reshape(5,4)
    chain = rot[:,bones[:,:3]].astype(float)
    palm = rot[:,wrist].astype(float)
    relative = _transpose(palm[:,None]) @ chain[:,:,2]
    velocity = _steps(relative)
    velocity[cuts[1:]] = 0.
    # Where the distal chain changes implausibly quickly, use a symmetric
    # support window. Protect measured fingers making a coordinated turn.
    tips = perf['photo'][:,side,4::4]-perf['photo'][:,side,:1]
    observed = out['hand_tip_observed'][:,side]
    fast = _expand(_fast(np.where(observed[...,None],tips,0.),group,6.),group)
    rate = velocity*fps/30.
    peak = np.zeros((n,5))
    peak[:-1] = rate
    peak[1:] = np.maximum(peak[1:],rate)
    attack = np.clip((peak-np.where(fast,1.24,.79))/.70,0.,1.)
    attack *= np.where(observed & ~fast,.86,1.)
    # Suppress rotation spikes in the digit local frame when the same
    # fingertip remains stationary relative to its moving neighbours.
    spread = np.diff(tips,axis=1)
    change = abs(_angle(spread[1:],spread[:-1]))
    coherent = (_norm(spread[1:])>3.) & (_norm(spread[:-1])>3.) & (change<.18)
    coherent &= observed[1:,1:] & observed[1:,:-1] & observed[:-1,1:] & observed[:-1,:-1]
    confirmed = np.zeros_like(attack)
    for j in (0,1):
        local_support = coherent*np.clip((rate[:,j:j+4]-.74)/.60,0.,1.)
        for i in (0,1):
            confirmed[i:i+n-1,j:j+4] = np.maximum(confirmed[i:i+n-1,j:j+4],local_support)
    attack = np.maximum(attack,.74*confirmed)
    # A sharp relative reversal on an otherwise steady palm is a
    # different event from a fast arm swing. Penalise a single-frame
    # excursion only when the original tip does not show the same change.
    travel = _steps(chain[:,:,2])*fps/30.
    incoming = travel[:-1]
    outgoing = travel[1:]
    span = relative[2:] @ _transpose(relative[:-2])
    distance = np.arccos(np.clip((np.trace(span,axis1=-2,axis2=-1)-1.)*.5,-1.,1.))*fps/30.
    erratic = (distance<.82*(rate[1:]+rate[:-1])) & (np.minimum(rate[:-1],rate[1:])>.20)
    erratic &= ~cuts[1:-1,None] & ~cuts[2:,None]
    strength = np.clip((np.maximum(incoming,outgoing)-1.)/.50,0.,1.)*erratic
    strength *= np.where(fast[1:-1],.36,.90)
    attack[1:-1] = np.maximum(attack[1:-1],strength)
    local = _transpose(rot[:,data['parents'][bones[:,:3]]].astype(float)) @ chain
    if np.any(attack):
        q = _quats(local).reshape(n,15,4)
        width = np.repeat(.020+.035*attack,3,axis=1)
        target = _smooth(q,group,width,fps,True)
        target *= np.where(_dot(q,target)<0.,-1.,1.)[...,None]
        gain = np.repeat(attack,3,axis=1)[...,None]
        filtered = _rot(_unit(q+(target-q)*gain)).reshape(n,5,3,3,3)
        local = np.where((attack>0.)[...,None,None,None],filtered,local)

    # A short loss in the hand crop may expose an ambiguous edge-on palm
    # roll. Penalize high angular acceleration only if the 2-D direction
    # does not corroborate the turn. No averaging across distinct tracks.
    same = (group==_shift(group,1)) & (group==_shift(group,-1))
    same[[0,-1]] = False
    q = _quats(palm)
    before,after = _shift(q,1),_shift(q,-1)
    mid = _unit(before+after*np.where(_dot(before,after)<0.,-1.,1.)[:,None])
    mid *= np.where(_dot(q,mid)<0.,-1.,1.)[:,None]
    deviation = 2*np.arccos(np.clip(_dot(q,mid),-1.,1.))
    amount = np.clip((deviation*fps/30.-.068)/.35,0.,.70)*same
    amount *= np.where(out['hand_palm_observed'][:,side],.64,1.)
    amount *= np.where(_expand(out['hand_fast'][:,side],group),.14,1.)
    candidate = _rot(_unit(q+(mid-q)*amount[:,None]))
    rest = data['rest_joints']
    anchors = rest[bones[1:,0]]-rest[wrist]
    photo = perf['photo'][:,side]
    rays = (photo[:,5::4]-photo[:,:1])*[1.,-1.]
    ok = np.isfinite(rays).all(-1) & (_norm(rays)>6.)
    def direction_error(r):
        estimated = _apply(r[:,None],anchors)[...,:2]
        err = abs(_angle(estimated,rays))
        return np.sum(np.where(ok,err,0.),axis=1)/np.maximum(1,ok.sum(1))
    reject = direction_error(candidate)>direction_error(palm)+.018
    move = (amount>0.) & ~reject
    palm[move] = candidate[move]
    rot[move,wrist] = palm[move]
    changed = (attack>0.) | move[:,None]
    rows,digits = np.nonzero(changed)
    for k in range(3):
        joint = bones[digits,k]
        parent = data['parents'][joint]
        rot[rows,joint] = rot[rows,parent] @ local[rows,digits,k]
        joints[rows,joint] = joints[rows,parent]+_apply(rot[rows,parent],rest[joint]-rest[parent])
    tip = bones[digits,3]
    rot[rows,tip] = rot[rows,tip-1]
    joints[rows,tip] = joints[rows,tip-1]+_apply(rot[rows,tip-1],rest[tip]-rest[tip-1])

    # Reconcile the *whole* hand with the image. Joint smoothing treats a
    # fast coherent sweep like several individual noisy measurements. Use
    # consensus of the projected knuckles and skin tips to recover that
    # common motion without changing spread, hinge angles or finger lengths.
    marks = _marker_rest(data,first,wrist)
    tips3 = joints[:,bones[:,2]] - joints[:,wrist,None]
    tips3 += _apply(rot[:,bones[:,2]],marks[:,3]-marks[:,2])
    predicted = np.concatenate((_apply(palm[:,None],anchors),tips3),axis=1)
    seen = np.concatenate((rays,tips*[1.,-1.]),axis=1)
    residual = _angle(predicted[...,:2],seen)
    reliable = np.isfinite(residual) & (_norm(seen)>6.) & (_norm(predicted[...,:2])>.027)
    reliable &= abs(residual)<.84
    # Foreshortened, curled tips are often hidden inside the silhouette.
    # Trust the base of the palm more than the inferred position of a tip.
    w = np.where(reliable,np.clip((_norm(seen)-5.)/7.,.22,1.),0.)
    # The middle knuckle identifies palm bearing even when thumb and little
    # finger spread in opposite directions.
    w[:,1] *= 1.85
    w[:,4:] *= (.83-.63*out['hand_digit_grip'][:,side])
    residual = np.where(reliable,residual,0.)
    for _ in range(2):
        total = w.sum(1)
        bias = (w*residual).sum(1)/np.maximum(1.,total)
        w *= np.minimum(1.,.16/np.maximum(1.e-5,abs(residual-bias[:,None])))
    qualified = live & (total>1.) & (ok.sum(-1)>=2)
    bias = np.clip(bias,-.29,.29)*np.clip(total/3.,0.,1.)*qualified
    shift = _smooth(bias[:,None],group,np.where(fast.any(1),.023,.037),fps)[:,0]
    shift = .70*shift+.23*bias
    # Prevent residuals on one side of a disappearance from overriding a
    # clean measurement on the other side. Keep high-speed turning frames.
    old_cost = (abs(residual)*w).sum(1)
    new_cost = (abs(residual-shift[:,None])*w).sum(1)
    correction = shift*np.clip(1.-(new_cost-old_cost)/np.maximum(.015,.024*total),0.,1.)
    # Move only as far as the middle knuckle supports when a clear palm
    # conflicts with an inferred cluster of fingertips.
    conflict = reliable[:,1] & (abs(residual[:,1]-correction)>abs(residual[:,1])+.062)
    correction[conflict] = np.sign(correction[conflict])*np.minimum(
        abs(correction[conflict]),.062+np.maximum(0.,2*residual[conflict,1]*np.sign(correction[conflict])))
    correction = _smooth(correction[:,None],group,np.full(n,.021),fps)[:,0]
    # Recover the measured phase of a coherent sweep. A finger which
    # moves alone must not pitch the whole hand. Keep correction bounded.
    agreement = reliable[:,4:] & fast & (abs(residual[:,4:])<.56)
    w_fast = w[:,4:]*agreement
    sync = (agreement.sum(1)>=3) & qualified
    center = (w_fast*residual[:,4:]).sum(1)/np.maximum(.01,w_fast.sum(1))
    center = np.clip(center,-.41,.41)
    wins = (abs(residual[:,4:]-center[:,None])*w_fast).sum(1) < (abs(residual[:,4:]-correction[:,None])*w_fast).sum(1)
    sync &= wins & (~reliable[:,1] | (abs(residual[:,1]-center)<.16))
    correction += .75*np.clip(center-correction,-.14,.14)*sync
    use = live & (abs(correction)>1.e-4)
    if use.any():
        delta = _matrix(np.array([0.,0.,1.]),correction[use])
        block = slice(first,first+20)
        rot[use,wrist] = delta @ rot[use,wrist]
        rot[use,block] = delta[:,None] @ rot[use,block]
        origin = joints[use,wrist,None]
        joints[use,block] = origin+_apply(delta[:,None],joints[use,block]-origin)


def _follow_sweep(motion,perf,data,rot,joints,valid,side,out):
    """Constrain the integral of angular motion over two real source steps.

    Work in the hand's projection. A single deviating pixel is insufficient.
    Use a coherent angular residual in wrist space first. The fingers keep
    their relative pose. Step limits are on the correction, not the motion.
    """
    n = len(valid)
    if n<3:return
    first,wrist = 22+20*side,20+side
    fps = float(motion['fps'])
    owner = perf['owners']
    live = valid & (owner>=0) & out['hand_active'][:,side]
    live &= (joints[:,wrist,1]-joints[:,7:9,1].min(1)>.28)
    cut = perf['cuts'] | ~live | ~_shift(live,1) | (owner!=_shift(owner,1))
    group = np.cumsum(cut)
    obs = (perf['photo'][:,side,4::4]-perf['photo'][:,side,:1])*[1.,-1.]
    markers = _marker_rest(data,first,wrist)
    distal = np.arange(first+2,first+20,4)
    axis = joints[:,distal]-joints[:,wrist,None]
    axis += _apply(rot[:,distal],markers[:,3]-markers[:,2])
    xyz = axis[...,:2]
    reliable = (_norm(xyz)>.026) & (_norm(obs)>6.) & live[:,None]
    rays = np.where(reliable[...,None],obs,0.)
    fast = _fast(rays,group,6.)
    residual = _angle(xyz,rays)
    support = _expand(fast,group) & reliable & (abs(residual)<.78)
    votes = support.sum(1)
    if not reliable.any():return
    w = support*(1.-.65*out['hand_digit_grip'][:,side])
    for _ in range(3):
        avg = (w*residual).sum(1)/np.maximum(.05,w.sum(1))
        w *= np.minimum(1.,.12/np.maximum(1.e-5,abs(avg[:,None]-residual)))
    # Measure how much of a sustained relative turn was lost. Restore its
    # phase symmetrically around the centre rather than chasing the hand.
    start = _angle(obs[:-2],obs[2:])
    current = _angle(xyz[:-2],xyz[2:])
    delta = np.nan_to_num(start-current)
    support3 = fast[1:-1] & support[2:] & support[:-2]
    support3 &= (abs(delta)<.82)&(delta*start>0.)
    step = (np.clip(delta,-.40,.40)*support3).sum(1)/np.maximum(2,support3.sum(1))
    phase = np.zeros(n)
    phase[2:] += .36*step
    phase[:-2] -= .36*step
    phase += .48*np.clip(avg,-.20,.20)*(votes>=2)
    phase = _smooth(phase[:,None],group,np.full(n,.018),fps)[:,0]
    # Never trade away a better fit to the currently visible tips.
    live_cost = reliable & (abs(residual)<.82)
    loss = lambda z: (np.abs(residual-z[:,None])*live_cost).sum(1)
    phase = np.clip(phase,-.16,.16)
    # Reconcile the palm independently of the fast-turn classifier. When
    # fingertips are blurred, the proximal joints can still be visible.
    photo = perf['photo'][:,side]
    k = (photo[:,5::4]-photo[:,:1])*[1.,-1.]
    j = joints[:,first+4:first+20:4,:2]-joints[:,wrist,None,:2]
    err = _angle(j,k)
    ok = (_norm(k)>7.) & (_norm(j)>.022) & (abs(err)<.62)
    weight = ok*np.array([.55,2.2,.70,.45])
    middle = np.where(ok[:,1],err[:,1],0.)
    knuckles = (np.nan_to_num(err)*weight).sum(1)/np.maximum(weight.sum(1),1.)
    shared = (ok.sum(1)>=2) & ok[:,1] & (middle*knuckles>0.)
    proposal = np.clip(.43*middle+.28*knuckles,-.145,.145)*shared
    proposal = _smooth(proposal[:,None],group,np.full(n,.025),fps)[:,0]
    stable = (votes<2) & shared & (proposal*middle>0.)
    cost = loss(proposal)-loss(np.zeros(n))
    stable &= cost < .065+np.maximum(.0,abs(middle)-.08)
    phase = np.where(stable,proposal,phase)
    overshoot = (np.sign(middle-phase)!=np.sign(middle)) & ok[:,1] & (abs(middle-phase)>.045)
    phase[overshoot] = middle[overshoot]+.04*np.sign(phase[overshoot])
    # A foreshortened finger fan may collapse down to a short line.
    # When even its outermost rays fall on one side of the estimated hand,
    # prevent angular overshoot using the proximal and distal envelope.
    digit = reliable[:,1:]
    near = np.where(digit[...,None],np.nan_to_num(obs[:,1:]),0.)
    mean_obs = near.sum(1)
    mean_axis = np.where(digit[...,None],xyz[:,1:],0.).sum(1)
    mean_palm = np.where(ok[...,None],np.nan_to_num(k),0.).sum(1)
    ray = _angle(mean_axis,mean_obs)
    palm_offset = _angle(mean_axis,mean_palm)
    span = _angle(mean_obs[:,None],near)
    spread = np.max(abs(span)*digit,axis=1)
    target = .69*ray+.31*palm_offset
    take = (digit.sum(1)>=3)&(ok.sum(1)>=2)&(abs(ray)<.65)&(abs(palm_offset)<.72)
    take &= (abs(ray-phase)>.055) & ((palm_offset-phase)*(ray-phase)>0)
    take &= (_norm(mean_obs)>26.) & (out['hand_grip'][:,side]<.18)
    adjust = np.clip(target-phase,-.21,.21)
    # A separated thumb cannot veto a common turn of four fingers.
    take &= (abs(target-phase)<.42) & (spread<.44) & (abs(phase)>.025) & (abs(ray)<abs(phase))
    take &= abs(ray-phase-adjust)<abs(ray-phase)
    phase += take*(.65*adjust+.35*_smooth((adjust*take)[:,None],group,np.full(n,.029),fps)[:,0])
    use = live & (abs(phase)>.001) & (stable | take | (loss(phase)<loss(phase*0.)))
    if not use.any():return
    change = _matrix(np.array([0.,0.,1.]),phase[use])
    block = slice(first,first+20)
    rot[use,wrist] = change @ rot[use,wrist]
    rot[use,block] = change[:,None] @ rot[use,block]
    origin = joints[use,wrist,None]
    joints[use,block] = origin+_apply(change[:,None],joints[use,block]-origin)


def _opposition_weight(photo, direct, group, fps):
    """Return per-finger support for a sustained small thumb gap.

    A projection overlap alone is ambiguous. Require a bent opposing
    finger, separated neighbours and agreement of crop depth and image.
    """
    def gaps(points):
        lengths = _norm(points[:,5::4]-points[:,:1])
        ok = np.isfinite(lengths) & (lengths>1.e-5)
        count = ok.sum(-1)
        size = np.where(ok,lengths,0.).sum(-1)/np.maximum(1,count)
        size[count<2] = np.nan
        dist = _norm(points[:,8::4]-points[:,4:5])/np.maximum(size[:,None],1.e-6)
        return dist,size

    uv,palm = gaps(photo)
    xyz,_ = gaps(direct)
    bend,reach,_ = _finger_shape(direct)
    spread = (reach>1.45) & (bend<55.)
    free = spread.sum(-1,keepdims=True)-spread.astype(int)
    ok = (palm[:,None]>10.) & (uv<.25) & (xyz<.45) & (free>=2)
    ok &= (bend>24.) & (reach>.80) & (reach<1.52)
    if not ok.any():
        return np.zeros_like(uv)
    # Vote only for the closest pair. Reject isolated crossings even
    # when both the tracker and the projected tip say they are close.
    best = np.argmin(np.where(ok,uv+.5*xyz,np.inf),axis=1)
    ok &= best[:,None]==np.arange(4)
    nearby = np.zeros_like(ok)
    for d in range(1,min(len(ok),max(1,round(.08*fps))+1)):
        same = (group[d:]==group[:-d])[:,None]
        nearby[d:] |= same & ok[:-d]
        nearby[:-d] |= same & ok[d:]
    vote = (ok & nearby)[...,None].astype(float)
    support = _smooth(vote,group,np.full_like(uv,.048),fps)[...,0]
    w = np.clip((support-.16)/.45,0.,1.)
    w = _smooth(w[...,None],group,np.full_like(w,.028),fps)[...,0]
    w[(uv>.34)|(xyz>.58)|(reach>1.66)] = 0.
    w *= w.argmax(1)[:,None]==np.arange(4)
    return w


def _opposition(motion, perf, data, rot, joints, valid, side, out):
    """Match finger separation with bounded base rotations, retaining hinge angles."""
    wrist,first = 20+side,22+20*side
    owner = perf['owners']
    good = valid & (owner>=0) & out['hand_active'][:,side]
    good &= (joints[:,wrist,1]-joints[:,7:9,1].min(1)>.28)
    good &= out['hand_digit_grip'][:,side].max(1)<.12
    cuts = perf['cuts'] | ~good | ~_shift(good,1) | (owner!=_shift(owner,1))
    group = np.cumsum(cuts)
    w = _opposition_weight(perf['photo'][:,side],perf['digits'][:,side],group,float(motion['fps']))
    rows,which = np.where((w>.012)&good[:,None])
    if not len(rows):
        return
    ids = np.stack([np.zeros_like(which),which+1],1)
    base = first+4*ids
    root = joints[rows[:,None],base].astype(float)
    markers = _marker_rest(data,first,wrist)
    tip = joints[rows[:,None],base+2]+_apply(rot[rows[:,None],base+2],markers[ids,3]-markers[ids,2])
    # Use the terminal skin centres. A small clearance is needed for the
    # pads. Keep the original spread where they are already close.
    start = tip-root
    active = _norm(tip[:,0]-tip[:,1])>.014
    direction = _unit(start)
    limit = np.array([.55,.23])[None,:]
    current = tip
    for _ in range(5):
        delta = current[:,1]-current[:,0]
        residual = _unit(delta)*np.maximum(_norm(delta)-.014,0.)[:,None]
        trial = current+np.array([.64,-.36])[None,:,None]*residual[:,None]-root
        correction = _toward(direction,_unit(trial),1.,limit)
        current = root+_apply(correction,start)
    apply = active & (_norm(current[:,0]-current[:,1])<_norm(tip[:,0]-tip[:,1]))
    use = rows[apply]
    if not len(use):
        return
    gain = w[use,which[apply],None]
    change = _toward(direction[apply],_unit(current[apply]-root[apply]),gain,limit)
    chain = base[apply,:,None]+np.arange(4)
    sel = use[:,None,None],chain
    center = root[apply,:,None]
    joints[sel] = center+_apply(change[:,:,None],joints[sel]-center)
    rot[sel] = change[:,:,None] @ rot[sel]


def _return_plane(motion,perf,data,rot,joints,valid,side,out):
    """Fit the palm plane to the final knuckle chain after finger tracking.

    A signed fan is available even when image crops disagree about depth.
    Rotate around the middle ray and offset MCP flexion to keep reliable
    fingertips. Distal world orientations are not retimed by the correction.
    """
    n = len(valid)
    if n<2:return
    fps = float(motion['fps'])
    owner = perf['owners']
    w,first = 20+side,22+20*side
    live = valid & (owner>=0) & out['hand_active'][:,side]
    live &= (joints[:,w,1]-joints[:,7:9,1].min(1)>.29)
    live &= out['hand_grip'][:,side]<.32
    roots = np.arange(first,first+20,4)
    origin = joints[:,w,None].astype(float)
    fan = joints[:,roots[1:]]-origin
    def width(v):
        avg = v.mean(-2)
        span = v[...,0,:]-v[...,-1,:]
        return (span[...,0]*avg[...,1]-span[...,1]*avg[...,0])/np.maximum(1.e-10,_dot(avg,avg))
    x = perf['photo'][:,side]
    raw = (x[:,5::4]-x[:,:1])*[1.,-1.]
    measured = np.nan_to_num(width(raw))
    observed = live & (_norm(raw)>7.).all(1) & np.isfinite(raw).all((1,2)) & (abs(measured)<1.55)
    if not observed.any():return
    cut = perf['cuts'] | (owner!=_shift(owner,1)) | ~live | ~_shift(live,1)
    cut[0] = True
    group = np.cumsum(cut)
    run = np.cumsum(cut | ~observed | ~_shift(observed,1))
    filt = _smooth(measured[:,None],run,np.full(n,.033),fps)[:,0]
    target = np.clip(.85*measured+.15*filt,-.86,.86)
    actual = width(fan[...,:2])
    axis = _unit(fan[:,1])
    # Seek a solution on the current wrist branch. Short or ambiguous
    # projected palms provide no incentive to cross a branch.
    offsets = np.linspace(-.62,.62,33)
    trials = _matrix(axis[:,None],offsets[None])
    proj = _apply(trials[:,:,None],fan[:,None])[...,:2]
    fitted = width(proj)
    facing = (target*actual<0.) & (abs(target)>.235)
    side_on = (abs(target)<.30) & (abs(actual)>abs(target)+.10)
    strong = (abs(target)>.65) & (abs(actual)+.15<abs(target))
    cost = (fitted-target[:,None])**2+.092*offsets**2
    cost += facing[:,None]*np.maximum(.115-np.sign(target[:,None])*fitted,0.)**2
    delta = offsets[cost.argmin(1)]
    gain = np.where(facing,.97,np.where(strong,.72,np.where(side_on,.82,.23)))
    delta *= gain*observed*np.clip((abs(target-actual)-.055)/.13,0.,1.)
    # Carry only a fraction of the offset into a missing sample. Do not
    # import a sign from a different person or the other side of a cut.
    flank = _smooth(delta[:,None],group,np.full(n,.034),fps)[:,0]
    delta = np.where(observed,.78*delta+.22*flank,.52*flank)*live
    # Rebuild the four links of each ray. Offset any change in the proximal
    # position with a small anatomical MCP rotation, preserving the distal
    # orientations and exact phalanx lengths. Protect the thumb base.
    block = slice(first,first+20)
    bones = joints[:,block].astype(float).reshape(n,5,4,3)
    offset = bones[:,:,0]-origin
    near = bones[:,:,1]-bones[:,:,0]
    shift = _apply(_matrix(axis,delta)[:,None],offset)-offset
    maxdist = np.maximum(.001,_norm(shift).max(1))
    delta *= np.minimum(1.,.021/maxdist)
    change = _matrix(axis,delta)
    shift = _apply(change[:,None],offset)-offset
    fix = _toward(near,near-shift,.86,.31)
    remaining = shift+_apply(fix,near)-near
    use = live & (abs(delta)>.001)
    if not np.any(use):return
    rot[use,w] = change[use]@rot[use,w]
    rot[np.ix_(use,roots)] = fix[use]@rot[np.ix_(use,roots)]
    bones[:,:,0] += shift
    bones[:,:,1:] += remaining[:,:,None]
    joints[use,block] = bones[use].reshape(-1,20,3)
    out['hand_roll'][:,side] |= use


def _closed_plane(motion,perf,data,rot,joints,valid,side,out):
    """Reconcile a closed hand's roll without moving any finger in hand space.

    A grip constrains flexion, not pronation. Use only a witnessed fan reversal
    with compatible crop evidence, and allow the neighbouring unobserved twist
    to follow the correction without smoothing or retiming the wrist trajectory.
    """
    if 'wrist_views' not in perf or 'hand_metric_palm' not in out or len(valid)<3:
        return
    w,first = 20+side,22+20*side
    owner = perf['owners']
    fps = float(motion['fps'])
    n = len(valid)
    origin = joints[:,w,None].astype(float)
    free = joints[:,w,1]-joints[:,7:9,1].min(1)>.33
    live = valid & (owner>=0) & free & out['hand_active'][:,side]
    cuts = perf['cuts'] | (owner!=_shift(owner,1)) | ~live | ~_shift(live,1)
    cuts[0] = True
    group = np.cumsum(cuts)
    fan = joints[:,first+4:first+20:4]-origin
    axis = _unit(fan.mean(1))

    def signed(delta):
        span = delta[...,0,:2]-delta[...,-1,:2]
        mid = delta[...,:2].mean(-2)
        return (span[...,0]*mid[...,1]-span[...,1]*mid[...,0])/np.maximum(1.e-9,_dot(mid,mid))

    photo = perf['photo'][:,side]
    raw = (photo[:,5::4]-photo[:,:1])*[1.,-1.]
    target,current = signed(raw),signed(fan)
    witnessed = live & (_norm(raw)>7.).all(1) & (abs(target)<1.55)
    crop = perf['wrist_views'][:,side]
    vectors = (crop[:,:,5::4,:2]-crop[:,:,:1,:2])*[1.,-1.]
    cue = signed(vectors)
    aligned = _dot(_unit(vectors.mean(2)),_unit(raw.mean(1))[:,None])>.71
    agrees = aligned & (cue*target[:,None]>0.) & (_norm(vectors.mean(2))>5.)
    backed = ((agrees & (crop[:,:,0,3]>.50)).sum(1)>=2)
    # An open-to-closed transition can lower crop scores. Require independent
    # corroboration from all crops and a preceding consistent image fan.
    prev = _shift(target,1)
    continuity = (~cuts)&(prev*target>0.)&(abs(prev)>.20)&(abs(prev)<1.55)
    backed |= agrees.all(1)&continuity&(abs(cue).min(1)>.20)
    select = (witnessed & backed & (out['hand_grip'][:,side]>=.32) &
              (current*target<0.) & (abs(target)>.25) &
              (_dot(_unit(raw.mean(1)),_unit(axis[:,:2]))>.60))
    ids = np.flatnonzero(select)
    if not len(ids):return
    offsets = np.linspace(-.68,.68,69)
    probe = _matrix(axis[ids,None],offsets[None])
    projected = signed(_apply(probe[:,:,None],fan[ids,None]))
    consensus = np.nanmedian(np.where(agrees[ids],cue[ids],np.nan),axis=1)
    goal = np.clip(.50*target[ids]+.50*consensus,-.54,.54)
    cost = (projected-goal[:,None])**2+.068*offsets**2
    optimal = offsets[cost.argmin(1)]
    # Preserve the 2-D ray of the entire fan and use the shortest correction.
    delta = np.zeros(n)
    delta[ids] = optimal
    changed = np.zeros(n)
    mass = np.zeros(n)
    radius = max(2,round(.133*fps))
    for distance in range(-radius,radius+1):
        loc = ids+distance
        ok = (loc>=0)&(loc<n)
        a,b = ids[ok],loc[ok]
        weight = np.exp(-.5*(distance/(.063*fps))**2)*(group[a]==group[b])
        weight *= np.clip((_dot(axis[a],axis[b])-.32)/.48,0.,1.)
        conflict = witnessed[b] & ~select[b] & (target[a]*target[b]<0.)
        weight *= np.where(conflict,.07,1.)
        changed[b] += delta[a]*weight
        mass[b] += weight
    changed /= np.maximum(mass,1.)
    changed[select] = delta[select]
    changed[abs(changed)<.01] = 0.
    # Bound angular changes introduced by the residual only. A real fast
    # turn in the input wrist is not filtered or capped.
    for k in range(2):
        for direction in (-1,1):
            other = _shift(changed,direction)
            same = group==_shift(group,direction)
            same[0 if direction==1 else -1] = False
            limit = min(.30,8.6/fps)
            changed = np.where(same & (abs(changed)>abs(other)+limit),
                               np.sign(changed)*(abs(other)+limit),changed)
    use = np.flatnonzero(abs(changed)>.001)
    turn = _matrix(axis[use],changed[use])
    block = slice(first,first+20)
    rot[use,w] = turn@rot[use,w]
    rot[use,block] = turn[:,None]@rot[use,block]
    joints[use,block] = origin[use]+_apply(turn[:,None],joints[use,block]-origin[use])
    out['hand_roll'][use,side] = True
    out['hand_grip_roll'][use,side] = changed[use]


def refine(motion, performance, data, rot, joints, valid):
    """Mutate wrist/digit rotations and digit FK. Never move a wrist or body joint.

    hand_active includes transitions. Observed masks indicate accepted image
    proposals, not manual labels or proof that a particular digit is visible.
    """
    keys = ("owners","cuts","photo","digits","contours")
    if performance is None or any(k not in performance for k in keys):
        return {}
    n = len(valid)
    shapes = ((n,),(n,),(n,2,21,2),(n,2,21,3),(n,2,8,2))
    if any(performance[k].shape!=s for k,s in zip(keys,shapes)):
        raise ValueError("Hand evidence must use the original frame clock and both hands")
    for k,s in [('hmr_digits',(n,2,21,3)),('grip_views',(n,2,3,11))]:
        if k in performance and performance[k].shape!=s:
            raise ValueError('Invalid hand evidence: '+k)
    out = {"hand_"+k:np.zeros((n,2),bool) for k in ("active","palm_observed","fast","view","reacquired","bridge","roll")}
    out.update({"hand_"+k:np.zeros((n,2,5),bool) for k in ("tip_observed","contour","depth","rebound")})
    out['hand_grip'] = np.zeros((n,2),np.float32)
    out['hand_grip_roll'] = np.zeros((n,2),np.float32)
    out['hand_digit_grip'] = np.zeros((n,2,5),np.float32)
    out['hand_grip_evidence'] = np.zeros((n,2),bool)
    if 'wrist_world' in performance and 'wrist_views' in performance:
        from hand_reconstruction import solve as reconstruct_hands
        out.update(reconstruct_hands(performance,np.asarray(valid,bool),float(motion['fps'])))
        out['hand_metric_drive'] = np.zeros((n,2),np.float32)
        out['hand_metric_digit_drive'] = np.zeros((n,2,5),np.float32)
    for side in (0,1):
        _side(motion,performance,data,rot,joints,np.asarray(valid,bool),side,out)
        grip,observed,release,unfold = _grip_track(motion,performance,side,np.asarray(valid,bool))
        _apply_grip(data,rot,joints,side,grip,release,unfold)
        out['hand_grip'][:,side] = np.median(grip[:,1:],axis=1)
        out['hand_digit_grip'][:,side] = grip
        out['hand_grip_evidence'][:,side] = observed
        out['hand_active'][:,side] |= (grip>0.).any(-1) | (release>0.)
        _track_hand(motion,performance,data,rot,joints,np.asarray(valid,bool),side,out)
        _opposition(motion,performance,data,rot,joints,np.asarray(valid,bool),side,out)
        _follow_sweep(motion,performance,data,rot,joints,np.asarray(valid,bool),side,out)
        _return_plane(motion,performance,data,rot,joints,np.asarray(valid,bool),side,out)
        _closed_plane(motion,performance,data,rot,joints,np.asarray(valid,bool),side,out)
    return out
def _joint_strain(data,rot,joints,e,axis,angle):
    """Choose a share of the twist from the two actual neighbouring skin
    blends. A low angular residual alone can still pinch an inside elbow."""
    ids=data['skin_indices']
    weights=data['skin_weights']
    verts=data['rest_vertices']
    rest=data['rest_joints']
    faces=data['faces']
    influence=(weights*(ids==e)).sum(1)
    scales=np.array([0.,.25,.5,.75,1.])
    costs=np.zeros((len(angle),len(scales)))
    for neighbor in (e-2,e+2):
        both=(influence>.15)&((weights*(ids==neighbor)).sum(1)>.15)
        local=faces[both[faces].all(1)]
        if len(local)<3:
            continue
        edges=np.unique(np.sort(local[:,[[0,1],[0,2],[1,2]]].reshape(-1,2),axis=1),axis=0)
        use,lookup=np.unique(edges,return_inverse=True)
        left,right=lookup.reshape(-1,2).T
        indices=ids[use]
        off=verts[use,None,:]-rest[indices]
        denom=np.maximum(1.e-6,_norm(verts[use[left]]-verts[use[right]]))
        part=influence[use,None]*(verts[use]-rest[e])
        for start in range(0,len(angle),256):
            sl=slice(start,start+256)
            points=_apply(rot[sl][:,indices],off)+joints[sl][:,indices]
            base=np.sum(points*weights[use,:,None],axis=2)
            edge=base[:,left]-base[:,right]
            moving=_apply(rot[sl,e,None],part[left]-part[right])
            for i,factor in enumerate(scales):
                turn=_matrix(axis[sl],factor*angle[sl])
                delta=_apply(turn[:,None],moving)-moving
                strain=_norm(edge+delta)/denom
                penalty=(strain-1.)**2+6.*np.maximum(.74-strain,0.)**2
                energy=penalty.mean(1)
                if i==0:
                    original=energy
                extra=np.maximum(energy-original,0.)
                costs[sl,i]+=energy+(2.1 if neighbor<e else 1.)*extra
    return scales[costs.argmin(1)]




def _share_twist(data,rot,joints,bone,adjacent,mid_axis,group,fps,live,limit):
    """Optimise skin stretch at both ends of one segment, by axial twist only.
    The end joint stays fixed. Penalise buckling and sudden changes in the
    residual, never the source arm motion. Evaluate on weighted skin edges.
    """
    wt = data['skin_weights']
    ids = data['skin_indices']
    rest = data['rest_joints']
    verts = data['rest_vertices']
    faces = data['faces']
    influence = (wt*(ids==bone)).sum(1)
    n = len(live)
    angles = np.linspace(-limit,limit,11)
    zero = len(angles)//2
    energies = []
    for neighbor in adjacent:
        mask = (influence>.16)&((wt*(ids==neighbor)).sum(1)>.16)
        ring = faces[mask[faces].all(1)]
        if len(ring)<3:continue
        edges = np.unique(np.sort(ring[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
        use,remap = np.unique(edges,return_inverse=True)
        left,right = remap.reshape(-1,2).T
        denom = np.maximum(1.e-6,_norm(verts[use[left]]-verts[use[right]]))
        loc = ids[use]
        off = verts[use,None,:]-rest[loc]
        part = (verts[use]-rest[bone])*influence[use,None]
        energy = np.zeros((n,len(angles)))
        for start in range(0,n,192):
            sl = slice(start,start+192)
            old = ((_apply(rot[sl][:,loc],off)+joints[sl][:,loc])*wt[use,:,None]).sum(2)
            edge = old[:,left]-old[:,right]
            moving = _apply(rot[sl,bone,None],part[left]-part[right])
            # Rodrigues rotation on just the contribution of the rolling bone.
            cross = np.cross(mid_axis[sl,None],moving)
            inner = np.cross(mid_axis[sl,None],cross)
            for i,a in enumerate(angles):
                strain = _norm(edge+np.sin(a)*cross+(1.-np.cos(a))*inner)/denom
                loss = (strain-1.)**2 + 3.*np.maximum(.82-strain,0.)**2+.16*np.clip((.77-strain)/.19,0.,1.)
                energy[sl,i] = loss.mean(1)
        energies.append(energy*(1. if neighbor in (16,17,18,19) else (.35 if neighbor<16 else .8)))
    if not energies:return np.zeros(n)
    score = .005*angles**2
    for i,energy in enumerate(energies):
        diff = energy-energy[:,zero,None]
        score = score+diff+np.maximum(diff,0.)*(.20 if i==0 else .50)
    # Angular costs can be flat. Prefer a coherent sequence of small
    # offsets in that case while retaining the unmodified pose as an option.
    window = _smooth(score,group,np.full(n,.037),fps)
    ix = np.argmin(.65*score+.35*window,axis=1)
    turn = angles[ix]
    turn[score[np.arange(n),ix]>0.] = 0.
    turn = .58*turn+.42*_smooth(turn[:,None],group,np.full(n,.034),fps)[:,0]
    active = live & (abs(turn)>1.e-5)
    rot[active,bone] = _matrix(mid_axis[active],turn[active])@rot[active,bone]
    return turn

def align_forearm(motion, perf, data, rot, joints, valid):
    """Share axial rotation across the forearm without moving a single target.

    Only change rotation about the elbow-wrist axis. Recomputing the local
    wrist transform later preserves the original world hand and finger motion.
    The two blend zones must be considered together to avoid passing a
    collapsed wrist on to the elbow.
    """
    n = len(valid)
    fps = float(motion["fps"])
    correction = np.zeros((n,2),np.float32)
    live = valid & (perf['owners']>=0)
    cuts = perf['cuts'] | ~live | ~_shift(live,1) | (perf['owners']!=_shift(perf['owners'],1))
    group = np.cumsum(cuts)
    for s in (0,1):
        w,e,a = 20+s,18+s,16+s
        axis = _unit((joints[:,w]-joints[:,e]).astype(float))
        # Trace of R_neighbor^T R_forearm as a function of axial rotation.
        # cos and sin coefficients give a branch-safe loss in the twist plane.
        def terms(k):
            q = _quats(rot[:,k].astype(float) @ _transpose(rot[:,e]))
            u,v = q[:,3],_dot(q[:,:3],axis)
            return np.column_stack((u*u-v*v,2.*u*v))
        hand, upper = terms(w),terms(a)
        vote = hand+.81*upper
        vote[:,0] += .25
        fuse = _smooth(vote,group,np.full(n,.041),fps)
        x,y = (.8*fuse+.2*vote).T
        amount = np.clip(np.arctan2(y,np.maximum(.38,x)),-1.16,1.16)
        # Accept only an improvement of wrist blending. Never introduce a
        # larger buckle at the elbow than the one being removed.
        best = np.zeros(n)
        score = np.zeros(n)
        for factor in (1.,.75,.50,.25):
            angle = factor*amount
            c,b = np.cos(angle),np.sin(angle)
            one = hand[:,0]*c+hand[:,1]*b
            two = upper[:,0]*c+upper[:,1]*b
            gain = one-hand[:,0]+.72*(two-upper[:,0])
            ok = (one>hand[:,0]) & (two>np.minimum(upper[:,0],.12)) & (gain>score)
            best[ok],score[ok] = angle[ok],gain[ok]
        fraction=_joint_strain(data,rot,joints,e,axis,best)
        best *= .60*fraction+.40*_smooth(fraction[:,None],group,np.full(n,.044),fps)[:,0]
        use = live & (abs(best)>1.e-5) & (joints[:,w,1]-joints[:,7:9,1].min(1)>.23)
        rot[use,e] = _matrix(axis[use],best[use]) @ rot[use,e]
        correction[use,s] = best[use]
        upper_axis = _unit((joints[:,e]-joints[:,a]).astype(float))
        above = live & (joints[:,e,1]-joints[:,7:9,1].min(1)>.14)
        _share_twist(data,rot,joints,a,(13+s,e),upper_axis,group,fps,above,.66)
        correction[:,s] += _share_twist(data,rot,joints,e,(a,w),axis,group,fps,above,.42)
    return {'forearm_twist_delta':correction}
