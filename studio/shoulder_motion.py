"""Restore observed clavicle motion in the chest frame, before fitting the arms."""
import numpy as np


def articulate_clavicles(motion, review, performance, data, rot, joints, valid):
    from rig import _apply, _swing
    from hand_detail import _smooth
    n = len(valid)
    if n < 3 or motion.get("backend") != "rtmw-instanthmr" or motion.get(
            "coordinates") != "mediapipe-world-x-right-y-down-z-away":
        return {}
    fps = float(motion["fps"])
    owner = performance["owners"]
    xyz = np.full((n, 4, 3), np.nan)
    screen = np.full((n, 2, 2), np.nan)
    names = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
    for i, (frame, rows) in enumerate(zip(motion["frames"], review["rows"])):
        if not valid[i] or owner[i] < 0:
            continue
        who = next((x for x in rows or () if isinstance(x, dict) and x.get("track_id") == owner[i]), None)
        points = (frame or {}).get("joints") or {}
        if not who or not all(points.get(k) is not None for k in names):
            continue
        ok = who.get("joint_eligibility", [])
        if len(ok) < 13 or not all(ok[k] for k in (5,6,11,12)):
            continue
        xyz[i] = np.array([points[k] for k in names])*[1.,-1.,-1.]
        screen[i] = np.array(who["kpts_xy"][5:7])*[640.,-480.]
    norm = lambda a: np.linalg.norm(a,axis=-1)
    height = norm(xyz[:,:2].mean(1)-xyz[:,2:].mean(1))
    width = norm(xyz[:,0]-xyz[:,1])
    live = (height>.32)&(height<.72)&(width>.21)&(width<.47)
    # Ground-supported hands anchor a closed chain. Never translate that chain.
    high = joints[:,20:22,1].min(1)-joints[:,7:9,1].min(1)
    live &= high>.29
    if not np.any(live):
        return {}
    cuts = performance["cuts"]|~live|~np.roll(live,1)|(owner!=np.roll(owner,1))
    cuts[0] = True
    group = np.cumsum(cuts)
    chest = rot[:,9].astype(float)
    up = chest[:,:,1]
    # Pose-dependent bilateral lift and asymmetry are different observations.
    # Estimate the neutral length once per uninterrupted track. The motion of
    # an isolated raised arm must not pull the other shoulder up with it.
    actual = xyz[:,:2]-xyz[:,2:].mean(1,keepdims=True)
    model = joints[:,16:18]-joints[:,1:3].mean(1,keepdims=True)
    local = np.einsum("tji,tkj->tki",chest,np.nan_to_num(actual-model))
    neutral = np.zeros(n)
    for run in np.split(np.arange(n),np.flatnonzero(cuts)[1:]):
        if live[run[0]]:
            neutral[run] = np.clip(np.percentile(local[run,:,1],22),.009,.032)
    lift = np.clip(local[:,:,1].mean(1)-neutral,-.018,.057)
    rise = np.einsum("tji,ti->tj",joints[:,18:20]-joints[:,16:18],up)
    lift *= .22+.37*np.clip((rise.max(1)+.19)/.25,0.,1.)
    # Differential elevation in the camera is well constrained even when
    # the metric body prior rounds off an abrupt change. Project the residual
    # onto the chest up vector instead of tilting the whole torso.
    u = screen[:,0]-screen[:,1]
    v = model[:,0,:2]-model[:,1,:2]
    length = norm(u)
    unit = np.nan_to_num(u/np.maximum(length[:,None],1.))
    measured = ((unit*norm(v)[:,None]-v)*up[:,:2]).sum(1)*.5
    agree = np.clip((length-20.)/24.,0.,1.)*np.clip((norm(v)-.17)/.13,0.,1.)
    agree = np.nan_to_num(agree)*((u*v).sum(1)>0)
    diff = .5*(local[:,0,1]-local[:,1,1])
    diff = np.clip(diff+.95*agree*np.clip(measured-diff,-.027,.027),-.036,.036)
    yaw = np.clip(.5*(local[:,0,2]-local[:,1,2]),-.040,.040)
    # Suppress unsupported one-frame corrections, not the tracked motion.
    cues = np.column_stack((lift,diff,.32*yaw))*live[:,None]
    signal = .79*_smooth(cues,group,np.full(n,.039),fps)+.21*cues
    signal *= np.clip((high-.29)/.17,0.,1.)[:,None]
    goal = np.zeros((n,2,3))
    for s,side in enumerate((1.,-1.)):
        target = up*(signal[:,0]+side*signal[:,1])[:,None]
        target += chest[:,:,2]*(side*signal[:,2])[:,None]
        base = joints[:,16+s]-joints[:,13+s]
        swing = _swing(base,base+target,limit=.35)
        rot[live,13+s] = swing[live] @ rot[live,13+s]
        arm = data["rest_joints"][16+s]-data["rest_joints"][13+s]
        goal[:,s] = _apply(rot[:,13+s],arm)-base
        goal[~live,s] = 0.
    # In a turn even a depth-only rotation changes apparent shoulder slope.
    # Project the residual onto the tangent plane of each fixed clavicle.
    tangent = np.column_stack((-unit[:,1],unit[:,0],np.zeros(n)))
    for _ in range(2):
        pair = joints[:,16:18]+goal
        slope = np.sum((pair[:,0]-pair[:,1])*tangent,axis=-1)
        slope = _smooth(slope[:,None],group,np.full(n,.046),fps)[:,0]
        for s,sign in enumerate((1.,-1.)):
            base = pair[:,s]-joints[:,13+s]
            err = np.clip(.43*sign*slope*agree,-.014,.014)
            swing = _swing(base,base-tangent*err[:,None],limit=.10)
            rot[live,13+s] = swing[live] @ rot[live,13+s]
            arm = data["rest_joints"][16+s]-data["rest_joints"][13+s]
            goal[live,s] = (_apply(rot[live,13+s],arm)-
                            (joints[live,16+s]-joints[live,13+s]))
    for s in range(2):
        for i in (16+s,18+s,20+s):
            joints[:,i] += goal[:,s]
        joints[:,22+20*s:42+20*s] += goal[:,s,None]
    return {"clavicle_shift":goal.astype(np.float32)}
