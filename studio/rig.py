# SPDX-License-Identifier: GPL-3.0-only
"""Retarget skeleton-motion/v2 to the local, clothed HM08 preview mannequin.

Y up, +Z toward the camera, metric mannequin units. The first 22 joints are
in SMPL order. Each hand adds five chains, thumb first, four points per digit.
Rest axes are identities. World rotations operate on rest offsets, e.g.
J[i] = J[parent] + R[parent] @ (bind[i] - bind[parent]).
The camera is uncalibrated. Translation is an estimate, never surveyed depth.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def _asset():
    path = Path(__file__).resolve().with_name("rig_assets") / "neutral.npz"
    with np.load(path, allow_pickle=False) as npz:
        data = dict(npz)
    from toe_detail import bind
    bind(data)
    # The jaw of the neutral mesh projects well in front of the neck.
    # Anchor the chin, lips and eye shells to the skull. Taper down the
    # nape and throat instead of blending across the lower half of the face.
    x,y,z = data['rest_vertices'].T
    ids,w = data['skin_indices'],data['skin_weights']
    head = (y>1.48) & (np.abs(x)<.10)
    throat = np.clip((z-.075)/.044,0.,1.)
    edge = 1.491 - .050*throat
    t = np.clip((y-edge)/(.104-.026*throat),0.,1.)
    t = t*t*(3.-2.*t)
    ids[head] = [15,12,0,0]
    w[head] = 0.
    w[head,0] = t[head]
    w[head,1] = 1.-t[head]
    neck = head & (t<.5)
    ids[neck,:2] = [12,15]
    w[neck,:2] = w[neck,1::-1]
    for value in data.values():
        value.setflags(write=False)
    return data


def _unit(a):
    return a / np.maximum(1e-10, np.linalg.norm(a, axis=-1, keepdims=True))


def _apply(matrix, vector):
    return np.einsum("...ij,...j->...i", matrix, vector)


def _cross_matrix(a):
    x, y, z = np.moveaxis(a, -1, 0)
    o = np.zeros_like(x)
    return np.stack((o, -z, y, z, o, -x, -y, x, o), axis=-1).reshape(a.shape[:-1]+(3,3))


def _quat(q):
    q = _unit(np.asarray(q, float))
    k = _cross_matrix(q[..., :3])
    return np.eye(3) + 2*(q[..., 3:, None]*k + k@k)


def _swing(source, target, weight=1., limit=np.pi):
    u, v = np.broadcast_arrays(_unit(np.asarray(source)), _unit(np.asarray(target)))
    axis = np.cross(u, v)
    length = np.linalg.norm(axis, axis=-1)
    angle = np.arctan2(length, np.sum(u*v, axis=-1))
    angle = (np.minimum(angle, limit)*weight)[...,None,None]
    perp = np.eye(3)[np.argmin(np.abs(u), axis=-1)]
    axis = np.where((length < 1.e-8)[...,None], np.cross(u, perp), axis)
    k = _cross_matrix(_unit(axis))
    return np.eye(3) + np.sin(angle)*k + (1-np.cos(angle))*(k@k)


def _palm_basis(rest, hand, start):
    mcp = rest[start+4:start+20:4]
    across = _unit(mcp[0]-mcp[-1])
    long = mcp.mean(0)-rest[hand]
    along = _unit(long-np.dot(across,long)*across)
    return np.column_stack((across, along, np.cross(across,along)))


def _hands(rot, rest, side, details):
    """Convert Blender Z-up palm axes back to Y-up and preserve v2 weights."""
    first, wrist = 22+20*side, 20+side
    forearm = rot[:,18+side]
    base = _palm_basis(rest, wrist, first)
    direction = _unit(rest[wrist]-rest[18+side])
    neutral = forearm @ _swing(base[:,1], direction, .60)
    rot[:,wrist] = neutral
    active = np.array([i for i,h in enumerate(details) if h], int)
    if len(active):
        palms = np.asarray([details[i]["basis"] for i in active])
        palms = np.array([[1.,0,0],[0,0,1],[0,-1,0]]) @ palms
        follow = np.clip([details[i]["wrist_weight"] for i in active],0.,1.)
        frame = neutral[active] @ base
        # First bend the wrist toward the observed palm. Then rotate about
        # the new hand axis, bounding anatomically implausible flips.
        toward = _swing(frame[:,:,1], palms[:,:,1], follow, 1.36)
        frame = toward @ frame
        across = palms[:,:,0]
        along = frame[:,:,1]
        across = across - along*np.sum(along*across, axis=1,keepdims=True)
        twist = _swing(frame[:,:,0], across, follow, 1.92)
        rot[active,wrist] = twist @ frame @ base.T
    for finger in range(5):
        for segment in range(3):
            bone = first + 4*finger + segment
            parent = wrist if segment == 0 else bone-1
            rot[:,bone] = rot[:,parent]
            key = str(1 + 4*finger + segment)
            ids = [i for i in active if key in details[i]["directions"]]
            if not ids:
                continue
            rays, amount = zip(*(details[i]["directions"][key] for i in ids))
            target = _apply(rot[ids,wrist] @ base, np.asarray(rays))
            current = _apply(rot[ids,bone], rest[bone+1]-rest[bone])
            swing = _swing(current,target,np.clip(amount,0.,1.),1.25 if segment==0 else 1.65)
            rot[ids,bone] = swing @ rot[ids,bone]
        rot[:,first+4*finger+3] = rot[:,first+4*finger+2]


def _orient(motion, rest):
    poses = motion["poses"]
    n = len(poses)
    rot = np.tile(np.eye(3), (n,len(rest),1,1))
    sources = [(p or {}).get("rotations",{}) for p in poses]
    rays = [(p or {}).get("directions",{}) for p in poses]
    support = motion.get("support") or [{}]*n
    hands = motion.get("native_hands") or [{}]*n

    def read(name, default):
        found = np.array([i for i,p in enumerate(sources) if name in p], int)
        block = np.broadcast_to(default,(n,3,3)).copy()
        if len(found):
            block[found] = _quat([sources[i][name] for i in found])
        return block

    rot[:,0] = read("hips",np.eye(3))
    rot[:,3] = read("spine",rot[:,0])
    rot[:,9] = read("chest",rot[:,3])
    rot[:,6] = rot[:,3]
    rot[:,12] = read("neck",rot[:,9])
    rot[:,15] = read("head",rot[:,12])
    rot[:,13:15] = rot[:,9:10]
    for side, prefix in enumerate(("left","right")):
        outward = np.array([1.-2*side,0.,0.])
        vertical = np.array([0.,-1.,0.])
        upper = rest[18+side]-rest[16+side]
        lower = rest[20+side]-rest[18+side]
        extend = _swing(upper,outward)
        extend_lower = _swing(extend@lower,outward) @ extend
        segments = (("UpperLeg",1,4,vertical,rot[:,0]),
                    ("LowerLeg",4,7,vertical,None),
                    ("UpperArm",16,18,outward,rot[:,9] @ _swing(outward, upper)),
                    ("LowerArm",18,20,outward,None))
        for label, joint, end, axis, default in segments:
            a,b = joint+side,end+side
            align = _swing(rest[b]-rest[a],axis)
            if joint==16:
                align = extend
            elif joint==18:
                align = extend_lower
            key = prefix+label
            if default is None:
                default = rot[:,a-3 if joint==4 else a-2] @ align.T
            block = read(key,default) @ align
            fixed = np.array([i for i,p in enumerate(rays) if key in p],int)
            if len(fixed):
                now = _apply(block[fixed], rest[b]-rest[a])
                goal = np.asarray([rays[i][key] for i in fixed])
                block[fixed] = _swing(now,goal) @ block[fixed]
            rot[:,a] = block
        # The capture foot quaternion already maps a forward-facing,
        # level sole. Do not re-aim it from the heel to the toe bone.
        foot = read(prefix+"Foot",rot[:,0])
        flat = np.array([max(s.get("flat_weight",s.get("flat",[0,0]))[side],
                             s.get("profile",[0,0])[side])
                         if not s.get("lift_pixels",0) else 0. for s in support])
        up = [0.,1.,0.]
        foot = _swing(foot[:,:,1], up, np.clip(flat,0.,1.), np.deg2rad(22.)) @ foot
        rot[:,7+side] = rot[:,10+side] = foot
        _hands(rot,rest,side,[(item or {}).get(prefix) for item in hands])
    return rot


def _smooth(values, radius):
    if radius < 1 or len(values) < 2:
        return values
    x = np.arange(-radius,radius+1)
    kernel = np.exp(-.5*(x/(.52*radius))**2)
    return np.convolve(np.pad(values,radius,mode="edge"),kernel/kernel.sum(),mode="valid")


def _translation(motion, review, joints, valid):
    """Fit weak perspective to source joints, keeping cuts and identities apart."""
    n = len(valid)
    fps = float(motion["fps"])
    evidence = motion.get("foot_evidence",{})
    cuts = np.array(evidence.get("cuts",[False]*n),bool)
    owners = np.asarray(evidence.get("owners",[0]*n))
    rows = (review or {}).get("rows") or [None]*n
    support = motion.get("support") or [{}]*n
    centers = np.full(n,np.nan)
    scales = np.full(n,np.nan)
    translation = np.zeros((n,3))
    leg_xy = evidence.get("joints",[None]*n)
    for i in np.flatnonzero(valid):
        pose = motion["poses"][i]
        row = rows[i][0] if rows[i] else None
        samples = []
        if row and "kpts_xy" in row:
            xy = np.asarray(row["kpts_xy"],float)*[640,480]
            flags = np.asarray(row["joint_eligibility"],bool)
            measured = [xy[k] if flags[k] else None for k in range(11,17)]
        else:
            measured = leg_xy[i] or [None]*6
        for k in range(4):
            if measured[k] is None or measured[k+2] is None:
                continue
            a = (1,2,4,5)[k]
            projection = np.linalg.norm(joints[i,a,:2]-joints[i,a+3,:2])
            if projection > .215:
                samples.append(np.linalg.norm(np.subtract(measured[k],measured[k+2]))/projection)
        if pose.get("torso"):
            torso = np.linalg.norm(joints[i,16:18,:2].mean(0)-joints[i,0,:2])
            if torso > .23:
                samples.extend([pose["torso"]/torso]*2)
        if samples:
            scales[i] = np.median(samples)
        if pose.get("center") is not None:
            centers[i] = pose["center"][0]
    ids = np.flatnonzero(valid)
    divisions = (np.diff(ids)>1) | (owners[ids[1:]]!=owners[ids[:-1]]) | cuts[ids[1:]]
    for run in np.split(ids, np.flatnonzero(divisions)+1):
        if not len(run):
            continue
        seen = run[np.isfinite(scales[run]) & (scales[run]>15)]
        base = np.median(scales[seen]) if len(seen) else 230.
        if len(seen):
            metric = np.interp(run, seen, np.clip(scales[seen],.62*base,1.62*base))
            metric = _smooth(metric,round(.35*fps))
        else:
            metric = np.full(len(run),base)
        seen = run[np.isfinite(centers[run])]
        if len(seen):
            x = np.interp(run,seen,centers[seen])
            shoulder = [motion["poses"][i].get("anchor")=="shoulders" for i in run]
            x -= np.where(shoulder,joints[run,16:18,0].mean(1)*metric,0.)
            x = _smooth(x, round(.052*fps))
            translation[run,0] = (x-320)/metric
        # Depth is a weak-perspective size cue. Ignore small fluctuations
        # typical of moving shoulders. No absolute camera placement is assumed.
        change = np.log(metric/base)
        translation[run,2] = 2.4*np.sign(change)*np.maximum(0,abs(change)-.033)
        lift = [max(0.,support[i].get("lift_pixels",0.)) for i in run]
        translation[run,1] = np.asarray(lift)/metric
    return translation


class _Skin:
    """Linear skinning, one frame at a time. No frames-by-vertices buffer."""

    def __init__(self, data, rotations, positions):
        self._rotations = rotations
        self._ids = data["skin_indices"]
        w = data["skin_weights"]
        self._weights = w[:,:,None]
        self._rest = data["rest_vertices"][:,None,:]-data["rest_joints"][self._ids]
        self._positions = positions.copy()
        self.shape = (len(positions),len(self._ids),3)
        self.dtype = np.dtype("float32")

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, index):
        if isinstance(index,slice):
            return np.stack([self[i] for i in range(*index.indices(len(self)))])
        positions = self._positions[index][self._ids]
        world = _apply(self._rotations[index][self._ids],self._rest)+positions
        return np.sum(self._weights*world,axis=1)


def _sole(data, rot, joints):
    vertices, bind = data["rest_vertices"],data["rest_joints"]
    n = len(rot)
    heels, toes = np.empty((2,n,2,3))
    floor = np.full(n,np.inf)
    regions = []
    for side in range(2):
        ankle = side+7
        ids = np.flatnonzero((vertices[:,1]<bind[ankle,1]) &
                             (vertices[:,0]*(1-2*side)>0))
        points = vertices[ids]
        z = points[:,2]
        t = (z-z.min())/np.ptp(z)
        low = points[:,1] <= .035
        heel, toe = low & (t<=.30), low & (t>=.58)
        regions.append(dict(heel=ids[heel],toe=ids[toe],foot=ids))
        relative = points-bind[ankle]
        # Compute the same two-bone blend that the renderer and FBX use.
        toe_weight = (data['skin_weights'][ids]*(data['skin_indices'][ids] == 10+side)).sum(axis=1)
        bent = toe_weight > 0.
        distal = (points[bent]-bind[10+side])*toe_weight[bent,None]
        for a in range(0,n,96):
            idx = slice(a,a+96)
            local = np.einsum("nij,kj->nki", rot[idx,ankle],relative)
            diff = rot[idx,10+side] - rot[idx,ankle]
            if np.any(diff):
                local[:,bent] += np.einsum("nij,kj->nki",diff,distal)
            local += joints[idx,ankle,None,:]
            floor[idx] = np.minimum(floor[idx],local[:,:,1].min(axis=1))
            for target,mask in ((heels,heel),(toes,toe)):
                patch = local[:,mask,:]
                target[idx,side] = patch.mean(axis=1)
                target[idx,side,1] = patch[:,:,1].min(axis=1)
    return floor, heels, toes, regions


def _arm_adjustment(motion, xy, mask, joints, rot, rest, valid, fps, groups, torso, height, owners, measured=None, photo=None, strength=None):
    """Repair duplicate image assignments, then fit reliable arm observations in 3D."""
    from hand_detail import _smooth as smooth
    n = len(valid)
    if n < 3 or not motion or motion.get('backend') != 'rtmw-instanthmr':
        return
    def norm(a):
        return np.linalg.norm(a,axis=-1)
    def filt(x,sigma):
        return smooth(x,groups,np.full(n,sigma),fps)
    def mean(x,keep,sigma):
        w = keep.astype(float)[:,None]
        return filt(x*w,sigma)/np.maximum(.001,filt(w,sigma))
    live = valid & (owners >= 0)
    torso_good = live & mask[:,[0,1,6,7]].all(1) & (torso>.29) & (height>34.)
    if not torso_good.any():
        return
    origin = joints[:,16:18].mean(1)
    body = xy[:,:2].mean(1)
    scale = mean((torso/np.maximum(1.,height))[:,None],torso_good,.09)
    plane = (xy[:,:6]-body[:,None])*scale[:,None]
    chain = np.arange(n)
    same = np.r_[False,groups[1:]==groups[:-1]]
    # Apparent torso height varies with foreshortening, even in a fixed
    # shot. Use a common conversion for neighbouring velocity peaks,
    # bounded by the local scale so genuine changes in zoom still pass.
    metric = scale.copy()
    # Sustained torso inclination is evidence of foreshortening. It is
    # not a calibration; a short bow should not tilt the entire take.
    tilt = np.zeros(n)
    dz = origin[:,2]-joints[:,1:3,2].mean(1)
    for block in np.split(chain,np.flatnonzero(~same)[1:]):
        seen = block[torso_good[block]]
        if len(seen):
            typical = np.median(scale[seen])
            metric[block] = np.clip(typical,scale[block]*.89,scale[block]*1.11)
            if len(seen)>=max(4,round(.20*fps)):
                elevation = abs(np.median(np.arctan2(dz[seen],torso[seen])))
                tilt[block] = np.clip((elevation-.15)/.20,0.,1.)
    raw = np.full((n,6,3),np.nan)
    if motion.get('coordinates')=='mediapipe-world-x-right-y-down-z-away':
        names = [s+'_'+part for part in ('shoulder','elbow','wrist') for s in ('left','right')]
        for i,frame in enumerate(motion['frames']):
            points = (frame or {}).get('joints') or {}
            for k,name in enumerate(names):
                if points.get(name) is not None:
                    raw[i,k] = points[name]
        raw = (raw-raw[:,:2].mean(1,keepdims=True))*[1.,-1.,-1.]
    together = mask[:,4:6].all(1) & (norm(plane[:,4]-plane[:,5])<.075)
    for side in range(2):
        s,e,w = 16+side,18+side,20+side
        a,b = plane[:,2+side],plane[:,4+side]
        arm = joints[:,[e,w]].astype(float)-joints[:,s,None,:]
        bones = np.stack([arm[:,0],arm[:,1]-arm[:,0]],axis=1)
        lengths = norm(np.diff(rest[[s,e,w]],axis=0))
        ready = torso_good & mask[:,[2+side,4+side]].all(1)
        elevated = joints[:,w,1]-joints[:,7:9,1].min(1)>.34
        good = ready & elevated
        if not good.any():
            continue
        # An overlong image forearm coinciding with a sudden wrist jump
        # and duplicates is a stronger signal than crossed hands alone.
        jump = (ready & same & np.roll(ready,1) &
                (norm(b-np.roll(b,1,axis=0)) * fps > 7.5))
        long = ready & (norm(b-a)>1.55*lengths[1])
        other = plane[:,5-side]
        asymmetric = norm(b-np.roll(b,1,axis=0)) > 2*norm(other-np.roll(other,1,axis=0))
        duplicate = together | np.roll(together,1)
        seed = jump & (long | np.roll(long,1) | (duplicate & asymmetric))
        capture = raw[:,[2+side,4+side],2] - (joints[:,s,2]-origin[:,2])[:,None]
        image = np.stack((a,b),axis=1) - (joints[:,s,:2]-origin[:,:2])[:,None]
        repaired = np.zeros(n,bool)
        solution = bones.copy()
        if seed.any():
            # Connect adjacent observations of the same incident only.
            support = filt(seed.astype(float)[:,None],.12)[:,0]>0.
            reject = (together | long) & support & ready
            # Prefer the wrist with physical reach and independent evidence
            # over a second copy of the opposite wrist.
            if reject.any():
                elbow_bad = (mask[:,2:4].all(1) & (norm(a-plane[:,3-side])<.16))
                far = norm(b-plane[:,5-side]) > .20
                valid_w = (ready & (~reject | (long & far & elbow_bad)))
                valid_e = ready & ~(reject & (elbow_bad | together))
                ok = good & ~reject & (norm(arm[:,1,:2]-image[:,1])<.17)
                gap = max(round(fps*.80),2)
                def bridge(values, chosen):
                    prev = np.maximum.accumulate(np.where(chosen,chain,-n))
                    post = np.minimum.accumulate(np.where(chosen,chain,2*n)[::-1])[::-1]
                    left, right = prev.clip(0,n-1),post.clip(0,n-1)
                    before = (prev>=0) & (chain-prev<=gap) & (groups[left]==groups)
                    after = (post<n) & (post-chain<=gap) & (groups[right]==groups)
                    alpha = (chain-prev)/np.maximum(post-prev,1)
                    alpha = np.where(~before,1.,np.where(~after,0.,alpha))
                    return (values[left]+(values[right]-values[left])*alpha[:,None], before|after)
                elbow_xy, has_e = bridge(image[:,0],valid_e)
                wrist_xy, has_w = bridge(image[:,1],valid_w)
                z0 = np.where(np.isfinite(capture),capture,arm[:,:,2])
                z, has_z = bridge(z0,ok)
                repaired = good & support & has_e & has_w & has_z
                weight = np.clip(filt(reject[:,None].astype(float),.064)[:,0]*2.,0.,1.)*repaired
                for k, point in enumerate((elbow_xy,wrist_xy-elbow_xy)):
                    depth = z[:,k] if k==0 else z[:,1]-z[:,0]
                    # Keep the signed camera depth carried by reliable
                    # flanking poses. Foreshortening has no unique sign.
                    ray = np.column_stack([point,.79*depth])
                    goal = _unit(ray)
                    stable = _unit(mean(goal,repaired,.061))
                    solution[:,k] = lengths[k]*_unit((1-weight[:,None])*_unit(bones[:,k])+weight[:,None]*stable)
        # Fast motion: use coherent, timestamp-matched wrist displacement
        # to counter the lag and amplitude loss of smoothed upstream poses.
        delta = b-np.roll(b,1,axis=0)
        speed = norm(delta)*fps
        continuous = same & good & np.roll(good,1) & ~repaired & ~np.roll(repaired,1)
        speed *= continuous
        dot = np.sum(delta*np.roll(delta,-1,axis=0),axis=-1)
        match = np.clip(dot*fps**2/np.maximum(.01,speed*np.roll(speed,-1)),0.,1.)
        fast = np.minimum(speed,np.roll(speed,-1))*match
        trusted = good & ~repaired & ~long & (norm(image[:,0])<.38)
        trusted &= norm(image[:,1]-arm[:,1,:2])<.225
        gain = np.clip((fast-.45)/1.25,0.,1.)*trusted
        gain = np.maximum(gain,np.maximum(np.roll(gain,1)*same,np.roll(gain,-1)*np.roll(same,-1)))
        gain = filt(gain[:,None],.028)[:,0]*trusted
        depth = capture-arm[:,:,2]
        depth_good = trusted[:,None] & np.isfinite(depth) & (abs(depth)<.16)
        depth = np.where(depth_good,depth,0.)
        depth = filt(depth,.075)
        u,v = bones[:,0].copy(),bones[:,1].copy()
        shift = np.empty_like(arm)
        residual = (image-arm[:,:,:2])*gain[:,None,None]
        shift[:,:,:2] = filt(residual.reshape(n,4),.019).reshape(n,2,2)
        shift[:,:,2] = .55*depth*trusted[:,None]
        wanted = arm+shift
        # Projected descent on the elbow and wrist goals, projecting each
        # link back to its original length after every update.
        for _ in range(8):
            err = wanted[:,1]-u-v
            u = _unit(u+.45*err+.28*(wanted[:,0]-u))*lengths[0]
            v = _unit(v+.46*err)*lengths[1]
        solution[trusted] = np.stack((u,v),axis=1)[trusted]
        # Suppress isolated link impulses away from supported fast motion.
        # Never take temporal evidence across a cut or an invalid body.
        blurred = filt(solution.reshape(n,6),.033).reshape(n,2,3)
        delta = blurred - solution
        alpha = np.maximum(1.-gain,np.clip((norm(delta).max(1)-.027)/.043,0.,1.))
        trusted3 = good & np.roll(good,1) & np.roll(good,-1) & same & np.roll(same,-1)
        solution = _unit(solution+delta*(alpha*trusted3)[:,None,None])*lengths[None,:,None]
        # In profile, retargeting the same arm ray onto wider shoulders
        # carries a systematic depth offset through the elbow and wrist.
        # Account only for the shoulder offset left by the clavicle fit.
        upper_span = norm(raw[:,2+side]-raw[:,side])
        actor_s = joints[:,s]-origin
        arm_good = trusted & (upper_span>.16) & (upper_span<.40)
        offset = np.where(arm_good[:,None],raw[:,side]-actor_s,0.)
        offset *= np.clip((abs(actor_s[:,2])-.05)/.065,0.,1.)[:,None]
        offset[:,:2] *= .55
        diff = mean(offset,arm_good,.084)
        # With an extended arm, simply copying a source direction to
        # a shorter upper arm shrinks the signed depth of both endpoints.
        # Transfer the bounded length residual along Z before normalising.
        reach_fraction = norm(solution.sum(1))/lengths.sum()
        extended = np.clip((reach_fraction-.72)/.20,0.,1.)
        span = np.where(arm_good,np.clip(upper_span/lengths[0]-1.,-.10,.13),0.)
        ratio = mean(span[:,None],arm_good,.10)[:,0]*extended*arm_good
        diff[:,2] += solution[:,0,2]*ratio
        diff *= np.minimum(1.,.035/np.maximum(.0001,norm(diff)))[:,None]*arm_good[:,None]
        before = solution[:,0].copy()
        solution[:,0] = lengths[0]*_unit(solution[:,0]+diff)
        solution[:,1,:2] -= .65*(solution[:,0,:2]-before[:,:2])
        solution[:,1] = lengths[1]*_unit(solution[:,1])
        if measured is not None and tilt.any():
            # First-order perspective in the centred 640 x 480 review
            # canvas. Assume a nominal focal length of one canvas width.
            # Preserve each signed depth branch and refit on the two
            # length spheres, rejecting inconsistent assignments.
            poses = np.stack([actor_s,actor_s+solution[:,0],actor_s+solution.sum(1)],axis=1)
            samples = np.stack([xy[:,side],xy[:,2+side],measured[:,side]],axis=1)
            points = (samples-body[:,None])*metric[:,None]-(samples-[320.,-240.])*poses[:,:,2:]/640.
            mismatch = np.diff(points,axis=1)-solution[:,:,:2]
            for bone,amount in enumerate((.63,.26)):
                step = mismatch[:,bone]
                accepted = arm_good & (norm(step)<.105)
                shift = mean(np.column_stack((step,np.zeros(n))),accepted,.08)
                solution[:,bone] = lengths[bone]*_unit(solution[:,bone]+shift*(amount*accepted*tilt)[:,None])
        if measured is not None and trusted.any():
            # Restore just the time-varying projection residual, using the
            # body track before fusion with a different wrist landmark.
            # A single image scale across a local interval avoids turning
            # torso size noise into a false wrist acceleration.
            observed = measured[:,side]-body
            projected = solution[:,:,:2].sum(1)+joints[:,s,:2]-origin[:,:2]
            ok = trusted & (norm(observed*scale-projected)<.15) & ~together
            pairs = same & ok & np.roll(ok,1)
            travel = norm(observed-np.roll(observed,1,axis=0))*scale[:,0]*fps
            region = np.cumsum(~pairs)
            active = np.clip((travel-1.05)/1.45,0.,1.)*pairs
            active = np.maximum(active,np.roll(active,-1))
            # The window gates the correction only. Its direction and
            # size stay tied to this sample, including paired speed peaks.
            gate = np.clip(smooth(active[:,None],region,np.full(n,.042),fps)[:,0]*1.55,0.,1.)*ok
            energy = travel*pairs
            sustained = np.maximum(np.roll(energy,1)*pairs,np.roll(energy,-2)*np.roll(pairs,-1))
            boost = np.maximum(energy,np.roll(energy,-1))
            gate *= np.clip((boost-.85)/.85,0.,1.)*np.clip((sustained-.52)/.78,0.,1.)
            # Keep both endpoints of a sustained slow passage still.
            quiet = (energy<.76) & pairs
            quiet &= (np.roll(quiet,1)|np.roll(quiet,-1))
            gate[quiet|np.roll(quiet,-1)] = 0.
            # When the wrist is hidden by the body a single elbow-to-wrist
            # assignment can snap to the opposite edge of a sleeve. Require
            # hand support to inject a rapid back-and-forth impulse there.
            if photo is not None and strength is not None:
                rays = photo[:,side,5::4]-photo[:,side,:1]
                missing = np.isfinite(rays).all(-1).sum(1)<2
                low = norm((measured[:,side]-xy[:,6+side])*scale)<.26
                v = (observed-np.roll(observed,1,axis=0))*scale*fps
                u = np.roll(v,-1,axis=0)
                abrupt = (np.sum(v*u,1)<-.35*norm(v)*norm(u)) & (norm(v-u)>3.5)
                opaque = low & missing & mask[:,6+side] & ok & (strength[:,side]<.70)
                peak = abrupt & opaque & pairs & np.roll(pairs,-1)
                suspect = peak | (np.roll(peak,1)&pairs) | (np.roll(peak,-1)&np.roll(pairs,-1))
                gate *= np.where(opaque & suspect,np.clip((strength[:,side]-.55)/.15,0.,1.),1.)
            width = np.full(n,.080)
            error = ((observed-smooth(observed,region,width,fps))*scale -
                     (projected-smooth(projected,region,width,fps)))
            error *= (gate*np.minimum(1.,.062/np.maximum(1e-6,norm(error))))[:,None]
            # Two small turns around the optical axis preserve both
            # signed depths and both bone lengths exactly.
            links = solution[:,:,:2]
            left,right = (links[:,:,::-1]*[-1.,1.]).transpose(1,0,2)
            dot2 = lambda a,b: np.sum(a*b,axis=1)
            aa,bb,ab = dot2(left,left)+.023,dot2(right,right)+.003,dot2(left,right)
            x,y = dot2(left,error),dot2(right,error)
            theta = np.stack((bb*x-ab*y,aa*y-ab*x),axis=1)/(aa*bb-ab*ab)[:,None]
            theta = np.clip(theta,[-.11,-.18],[.11,.18])[:,:,None]
            goal = solution.sum(1)
            goal[:,:2] += error
            solution[:,:,:2] = links*np.cos(theta)+links[:,:,::-1]*[-1.,1.]*np.sin(theta)
            # Nearly collinear projected links have little leverage from
            # roll alone. Keep wrist depth; find the closest elbow on
            # the intersection circle, with a small excursion limit.
            available = np.sqrt(np.maximum(0.,(lengths.sum()-.003)**2-goal[:,2]**2))
            reachable = norm(solution.sum(1))<lengths.sum()-.003
            goal[:,:2] *= np.minimum(1.,available/np.maximum(.001,norm(goal[:,:2])))[:,None]
            reach = norm(goal)
            axis = _unit(goal)
            along = (reach**2+lengths[0]**2-lengths[1]**2)/np.maximum(.001,2*reach)
            circle = np.sqrt(np.maximum(0.,lengths[0]**2-along**2))
            upper = solution[:,0]
            radius = upper-axis*dot2(upper,axis)[:,None]
            elbow = axis*along[:,None]+_unit(radius)*circle[:,None]
            target = np.stack((elbow,goal-elbow),axis=1)
            diff = target-solution
            # A forearm aimed toward the camera has little projected
            # leverage. Allow a larger turn, keeping elbow travel bounded.
            amount = np.minimum(1.,.038/np.maximum(.001,norm(diff[:,0])))
            amount = np.minimum(amount,.055/np.maximum(.001,norm(diff[:,1])))
            amount *= reachable & (reach>.09) & (norm(radius)>.01) & (gate>0.)
            solution = _unit(solution+diff*amount[:,None,None])*lengths[None,:,None]
            # Share residual displacement between the two ends of a
            # measured step. This also lets a fully extended arm retain
            # the timing of its next reversal without stretching a link.
            initial = solution.copy()
            weight = np.clip((energy/2.35)**2,.12,1.)*pairs
            enabled = np.sqrt(gate)
            target = (observed-np.roll(observed,1,axis=0))*.5*(metric+np.roll(metric,1,axis=0))
            # Weak perspective also moves a projected joint under a
            # subject-scale change. Blend the corresponding displacement
            # when the torso reprojection is stable and both samples live.
            ref = xy[:,[0,1,6,7]]-body[:,None]
            fitted = joints[:,[16,17,1,2],:2]-origin[:,None,:2]
            size = np.linalg.norm(fitted,axis=(1,2))/np.maximum(1.,np.linalg.norm(ref,axis=(1,2)))
            size = np.clip(size,metric[:,0]*.84,metric[:,0]*1.16)
            corrected = observed*size[:,None]
            projected_delta = corrected-np.roll(corrected,1,axis=0)
            blend = np.clip((.08-abs(size-np.roll(size,1))/np.maximum(.0001,size))/.05,0.,1.)
            # Distinguish scale-induced optical flow from pixel noise:
            # favour local scale where it explains a material fraction of
            # the observed residual, or the torso is consistently oblique.
            path = solution[:,:,:2].sum(1)+actor_s[:,:2]
            mismatch = norm(projected_delta-(path-np.roll(path,1,axis=0)))
            evidence = np.clip((mismatch-.010)/.027,0.,1.)
            target += (projected_delta-target)*(.50*blend*pairs*np.maximum(tilt,evidence))[:,None]
            for _ in range(22):
                path = solution[:,:,:2].sum(1)+actor_s[:,:2]
                step = (target-(path-np.roll(path,1,axis=0)))*weight[:,None]
                impulse = step-np.roll(step,-1,axis=0)
                adjust = impulse*(enabled*np.minimum(.40,.014/np.maximum(.001,norm(impulse))))[:,None]
                start = solution.copy()
                for k in (1,0,1):
                    change = adjust-(solution-start).sum(1)[:,:2]
                    solution[:,k,:2] += change*(.73 if k==1 else .55)
                    solution[:,k] = _unit(solution[:,k])*lengths[k]
            change = solution-initial
            cap = np.maximum(1.,np.maximum(norm(change[:,0])/.018,norm(change[:,1])/.041))
            solution = _unit(initial+change/cap[:,None,None])*lengths[None,:,None]
        use = (repaired | trusted | trusted3) & (norm(solution-bones).max(1)>1e-5)
        use &= joints[:,s,1]+solution[:,:,1].sum(1)-joints[:,7:9,1].min(1)>.29
        if not use.any():
            continue
        old = joints[use,w].copy()
        for k,bone in enumerate((s,e)):
            change = _swing(bones[use,k],solution[use,k])
            rot[use,bone] = change@rot[use,bone]
            joints[use,bone+2] = joints[use,bone]+_apply(rot[use,bone],rest[bone+2]-rest[bone])
        joints[use,22+20*side:42+20*side] += (joints[use,w]-old)[:,None]


def _follow_arms(review, performance, data, rot, joints, valid, fps, motion=None):
    """Follow the two image-space wrists with fixed arm lengths.

    First reduce the projected wrist error by rotating in the image plane.
    For native captures use signed 3D priors to recover ambiguous arm tracks.
    The wrist and finger orientations remain in camera space.
    """
    from hand_detail import _smooth as filter_track
    n = len(valid)
    strength = np.ones((n,2))
    xy = np.full((n,8,2),np.nan)
    for i,row in enumerate(review['rows']):
        if not valid[i] or not row:
            continue
        subject = next((x for x in row if x.get('track_id')==performance['owners'][i]),None)
        if subject is None:
            continue
        if 'kpts_xy' not in subject or 'joint_eligibility' not in subject:
            continue
        points = np.asarray(subject['kpts_xy'][5:13],float)
        visible = np.asarray(subject['joint_eligibility'][5:13],bool)
        if points.shape==(8,2) and visible.shape==(8,):
            xy[i,visible] = points[visible]*[640.,-480.]
        score = np.asarray(subject.get('kpts_score',[]))
        if score.ndim==1 and len(score)>=13 and np.isfinite(score[5:13]).all():
            reference = np.mean(score[[5,6,11,12]])
            if reference>0.:
                strength[i] = score[9:11]/reference
    mask = np.isfinite(xy).all(-1)
    xy = np.where(mask[...,None],xy,0.)
    measured = xy[:,4:6].copy()
    anchor = xy[:,:2].mean(1)
    origin = joints[:,16:18,:2].mean(1)
    span = np.linalg.norm(xy[:,0]-xy[:,1],axis=-1)
    height = np.linalg.norm(anchor-xy[:,6:8].mean(1),axis=-1)
    # Forearm and hand fits have different wrist landmarks. Fuse the
    # local estimate only when several knuckles support it and the wrist
    # remains close to the same subject's measured arm in source pixels.
    size = np.asarray(performance.get('size',[]),float)
    if size.shape==(2,) and np.isfinite(size).all() and (size>0.).all():
        box = np.array([640.,480.])
        crop = np.maximum(1.,np.rint(size*np.min(box/size)))
        hand = performance['photo']
        candidate = (hand[:,:,0]*crop/size+(box-crop)//2)*[1.,-1.]
        delta = candidate-xy[:,4:6]
        seen = np.isfinite(hand[:,:,5::4]).all(-1).sum(-1)
        distance = np.linalg.norm(delta,axis=-1)/np.maximum(1.,height[:,None])
        weight = np.clip((.135-distance)/.07,0.,1.)*.82
        good = (seen>=3) & (distance<.135) & mask[:,4:6]
        xy[:,4:6] += np.where(good[...,None],delta*weight[...,None],0.)
    width = np.linalg.norm(joints[:,16,:2]-joints[:,17,:2],axis=-1)
    torso = np.linalg.norm(origin-joints[:,1:3,:2].mean(1),axis=-1)
    # Shared weak-perspective scale from torso geometry, never from the
    # wrist being fitted. Reject profiles and near-degenerate projections.
    usable = (valid & (performance['owners']>=0) & mask[:,[0,1,6,7]].all(1)
              & (height>34.) & (span>20.) & (torso>.25) & (width>.16))
    scale = (height*torso+span*width)/np.maximum(.01,torso**2+width**2)
    usable &= (abs(span-width*scale)<.32*span) & (abs(height-torso*scale)<.28*height)
    owners = performance['owners']
    breaks = performance['cuts'] | ~valid | ~np.roll(valid,1) | (owners!=np.roll(owners,1))
    if n>3:
        # An abrupt simultaneous displacement at both wrists between two
        # otherwise slowly changing poses can be an edit or playback loop.
        wr = xy[:,4:6]-anchor[:,None]
        delta = np.linalg.norm(np.diff(wr,axis=0),axis=-1)
        large = delta.min(1)>.65*np.maximum(height[1:],height[:-1])
        visible = mask[:,[0,1,4,5,6,7]].all(1)
        breaks[2:-1] |= (large[1:-1] & visible[1:-2] & visible[2:-1] &
                          (delta[1:-1].min(1)>3.*np.maximum(delta[:-2],delta[2:]).max(1)))
    group = np.cumsum(breaks)
    def average(x,weight,sigma):
        kernel = np.full(n,sigma)
        weight = np.asarray(weight,float)
        smoothed = filter_track(x*weight[:,None],group,kernel,fps)
        return smoothed/np.maximum(.01,filter_track(weight[:,None],group,kernel,fps))
    scale = average(scale[:,None],usable,.105)[:,0]
    targets = (xy-anchor[:,None])/np.maximum(1.,scale[:,None,None]) + origin[:,None]
    rest = data['rest_joints']
    for side in (0,1):
        shoulder,elbow,wrist = 16+side,18+side,20+side
        shoulder_xy = joints[:,shoulder,:2].astype(float)
        upper = joints[:,elbow,:2]-shoulder_xy
        lower = joints[:,wrist,:2]-joints[:,elbow,:2]
        # The elbow is a soft constraint. A fixed-size mannequin should
        # not turn its arm to match the photographed subject's limb length.
        elbow_goal = targets[:,2+side]-shoulder_xy
        wrist_goal = targets[:,4+side]-shoulder_xy
        err0 = np.linalg.norm(wrist_goal-upper-lower,axis=-1)
        trusted = (usable & mask[:,2+side] & mask[:,4+side] & (err0<.22)
                   & (np.linalg.norm(elbow_goal-upper,axis=-1)<.14)
                   & (np.linalg.norm(upper,axis=-1)>.052) & (np.linalg.norm(lower,axis=-1)>.052))
        trusted &= joints[:,wrist,1]-joints[:,7:9,1].min(1)>.34
        if not trusted.any():
            continue
        theta = np.zeros((n,2))
        def planar(v,angle):
            return np.cos(angle[:,None])*v+np.sin(angle[:,None])*v[:,::-1]*[-1.,1.]
        for _ in range(3):
            a,b = planar(upper,theta[:,0]),planar(lower,theta[:,1])
            ra,rb = a[:,::-1]*[-1.,1.],b[:,::-1]*[-1.,1.]
            target = wrist_goal-a-b
            # Damped 2x2 normal equations for the two rotations.
            dot = lambda x,y: np.sum(x*y,axis=-1)
            aa,bb,ab = 1.36*dot(ra,ra)+.017,dot(rb,rb)+.017,dot(ra,rb)
            x = dot(ra,target+.36*(elbow_goal-a))-.017*theta[:,0]
            y = dot(rb,target)-.017*theta[:,1]
            theta += np.stack((x*bb-y*ab,y*aa-x*ab),axis=1)/(aa*bb-ab**2)[:,None]
            theta = np.clip(theta,-.33,.33)
        # Avoid driving elbows from a persistent mismatch in body proportions
        # or a steep camera. Use a continuous gain and a short acceleration
        # penalty on the *final* links rather than filtering the offsets alone.
        gain = np.clip((.22-err0)/.115,0.,1.)*trusted
        gain *= np.clip((torso-.37)/.09,0.,1.)
        gain *= np.clip((width-.15)/.12,0.,1.)
        gain *= np.clip((np.linalg.norm(wrist_goal,axis=1)-.06)/.16,0.,1.)
        # A hanging hand near the thigh has little independent leverage
        # on a frontal two-link fit. Keep the estimated depth pose and
        # progressively engage as the hand clears the hip or swings out.
        low = targets[:,6+side]
        away = np.maximum(abs(targets[:,4+side,0]-low[:,0]),
                          targets[:,4+side,1]-low[:,1])
        gain *= np.clip((away-.12)/.17,0.,1.)
        theta = filter_track(theta*gain[:,None],group,np.full(n,.044),fps)
        for k,link in enumerate((upper,lower)):
            adjusted = planar(link,theta[:,k])
            near = filter_track(adjusted,group,np.full(n,.030),fps)
            angle = np.arctan2(adjusted[:,0]*near[:,1]-adjusted[:,1]*near[:,0],
                               np.sum(adjusted*near,axis=1))
            theta[:,k] += np.clip(angle,-.085,.085)*.78*gain
        use = (valid & (owners>=0) & (np.max(abs(theta),axis=-1)>.0001)
               & (joints[:,wrist,1]-joints[:,7:9,1].min(1)>.30))
        if not use.any():
            continue
        old = joints[use,wrist].copy()
        for k,bone in enumerate([shoulder,elbow]):
            turn = theta[use,k]
            c,s = np.cos(turn),np.sin(turn)
            matrix = np.zeros((len(turn),3,3))
            matrix[:,0,0],matrix[:,1,1],matrix[:,2,2] = c,c,1.
            matrix[:,0,1],matrix[:,1,0] = -s,s
            rot[use,bone] = matrix @ rot[use,bone]
            joints[use,bone+2] = joints[use,bone]+_apply(rot[use,bone],rest[bone+2]-rest[bone])
        joints[use,22+20*side:42+20*side] += (joints[use,wrist]-old)[:,None]
    _arm_adjustment(motion,xy,mask,joints,rot,rest,valid,fps,group,torso,height,owners,measured,performance.get('photo'),strength)


def _hand_timeline(review,perf,valid):
    """Split an abrupt two-arm edit missed by a full-body cut detector."""
    if not review or 'cuts' not in perf or len(valid)<4:
        return perf
    xy = np.full((len(valid),6,2),np.nan)
    for i,row in enumerate(review['rows']):
        if not row or not valid[i]:
            continue
        subject = next((x for x in row if x and x.get('track_id')==perf['owners'][i]),None)
        if not subject or 'kpts_xy' not in subject or 'joint_eligibility' not in subject:
            continue
        ids = [5,6,9,10,11,12]
        if np.asarray(subject['joint_eligibility'])[ids].all():
            xy[i] = np.asarray(subject['kpts_xy'])[ids]*[640.,480.]
    center = xy[:,:2].mean(1)
    scale = np.maximum(30.,np.linalg.norm(center-xy[:,4:].mean(1),axis=-1))
    diff = np.linalg.norm(np.diff(xy[:,2:4]-center[:,None],axis=0),axis=-1)
    both = diff[1:-1].min(-1)
    prior = np.maximum(diff[:-2],diff[2:]).max(-1)
    abrupt = (both>.70*np.maximum(scale[1:-2],scale[2:-1])) & (both>3.*prior)
    if not abrupt.any():
        return perf
    cuts = perf['cuts'].copy()
    cuts[2:-1] |= abrupt
    return dict(perf,cuts=cuts)


def solve(motion, review=None, *, performance=None, support_fit=True):
    """Return immutable bind data, per-frame FK and an indexable lazy mesh.

    Missing body frames have valid=False and must be hidden by the caller.
    heels/toes use patch centroid X/Z and actual minimum vertex Y. For an
    additional world correction apply the same delta to vertices and joints.
    With synchronized performance data, True or "conservative" preserves
    the knees. "strong" assumes a level camera. False retains the v2 pose.
    """
    data = _asset()
    rest,parents = data["rest_joints"],data["parents"]
    valid = np.asarray([bool(p) for p in motion["poses"]])
    if not len(valid) or len(valid)!=len(motion["frames"]):
        raise ValueError("Expected body poses on the original frame clock")
    if review and len(review["rows"])!=len(valid):
        raise ValueError("Review rows and body poses must share a clock")
    rot = _orient(motion,rest).astype(np.float32)
    detail = {}
    timed = performance is not None and 'owners' in performance and 'cuts' in performance
    track = _hand_timeline(review,performance,valid) if timed else performance
    native = (review and timed and motion.get('backend') == 'rtmw-instanthmr'
              and len(valid) >= 3)
    if native:
        from limb_motion import recover, stabilize
        detail.update(recover(motion,track,valid,rot,rest))
    joints = np.zeros((len(valid),len(rest),3),np.float32)
    for i in range(1,len(rest)):
        p = parents[i]
        joints[:,i] = joints[:,p]+_apply(rot[:,p],rest[i]-rest[p])
    neutral_shoulders = joints[:,16:18].copy()
    if review and timed:
        from shoulder_motion import articulate_clavicles
        detail.update(articulate_clavicles(motion, review, performance, data, rot, joints, valid))
        from torso_motion import articulate
        detail.update(articulate(motion,review,track,data,rot,joints,valid))
    if performance is not None and 'photo' in performance:
        from hand_detail import refine
        detail.update(refine(motion,track,data,rot,joints,valid))
        if review and 'owners' in performance and 'cuts' in performance:
            _follow_arms(review,performance,data,rot,joints,valid,float(motion['fps']),motion)
    if native:
        detail.update(stabilize(motion,review,track,data,rot,joints,valid))
    evidence = {}
    if support_fit and performance is not None:
        from support_fit import fit
        evidence = fit(motion,track if native and support_fit=="strong" else performance,
                       data,rot,joints,valid,_swing,strong=support_fit=="strong")
    if performance is not None and all(k in performance for k in ('owners','cuts','photo')):
        from hand_clearance import refine as clear_hands
        detail.update(clear_hands(motion,track,data,rot,joints,valid))
        from hand_detail import align_forearm
        detail.update(align_forearm(motion,track,data,rot,joints,valid))
    # Estimate image scale before changing from camera to stage gravity.
    translation_pose = joints.copy()
    translation_pose[:,16:18] = neutral_shoulders
    if native and support_fit == 'strong':
        from pose_continuity import calibrate
        detail.update(calibrate(motion,track,data,rot,joints,valid))
    floor, heels, toes, regions = _sole(data,rot,joints)
    if evidence:
        from toe_detail import articulate
        detail['toe_flex'] = articulate(motion,performance,evidence,rot,heels,toes,floor)
        if detail['toe_flex'].any():
            floor, heels, toes, regions = _sole(data,rot,joints)
    # A cropped subject, a floor exercise or an inversion can put hips,
    # knees or hands below both soles. In those frames a floor chosen from
    # feet alone would bury the torso and falsely suggest a planted foot.
    radii = np.array([.18,.15,.15,.15,.09,.09,.16,0.,0.,.16,0.,0.,
                      .11,.09,.09,.18,.09,.09,.06,.06,.05,.05]+[.025]*40)
    check = np.flatnonzero(valid & ((joints[:,:,1]-radii).min(1) < floor))
    if len(check):
        ungrounded = _Skin(data,rot,joints)
        for i in check:
            floor[i] = min(floor[i],ungrounded[i][:,1].min())
    translation = _translation(motion,review,translation_pose,valid)
    if evidence:
        from support_fit import flight_height
        evidence["flight_clearance"]=flight_height(evidence,-floor)
        if native and support_fit == 'strong':
            from pose_continuity import flight_edges
            flight_edges(evidence, -floor, valid, float(motion['fps']), joints)
        translation[:,1] = np.maximum(translation[:,1],evidence["flight_clearance"])
    translation[:,1] -= floor
    joints += translation[:,None,:]
    if native and support_fit == 'strong' and 'hand_palm_observed' in detail:
        from pose_continuity import resolve_turns
        from limb_motion import _groups
        detail['pre_turn_fingers'] = joints[:,22:].copy()
        detail['palm_arc_delta'] = resolve_turns(
            rot,joints,_groups(motion,track,valid),valid & (track['owners']>=0),
            float(motion['fps']),detail)
    local = rot.copy()
    local[:,1:] = rot[:,parents[1:]].swapaxes(-1,-2) @ rot[:,1:]
    from head_detail import channels
    detail['portrait_channels'] = channels(motion,len(valid))
    timeline = track if performance is not None and 'photo' in performance else {}
    return {**data, **evidence, **detail, "joints":joints, "rotations":rot, "local_rotations":local,
            "motion_owners":np.asarray(timeline.get('owners',np.zeros(len(valid),int))),
            "motion_cuts":np.asarray(timeline.get('cuts',np.zeros(len(valid),bool))),
            "valid":valid, "vertices":_Skin(data,rot,joints), "sole_regions":regions,
            "heels":(heels+translation[:,None]).astype(np.float32),
            "toes":(toes+translation[:,None]).astype(np.float32)}
