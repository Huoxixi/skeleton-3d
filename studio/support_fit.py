# SPDX-License-Identifier: GPL-3.0-only
"""Stance and short airborne intervals from measured, stabilized foot points.

The two feet can project to different image rows. Across the heel/forefoot
we require two visible, nearly stationary endpoints per side before placing
a flat foot. No contact is inferred just from the mannequin touching Y=0.
"""
import numpy as np


def _runs(selected,cuts):
    ids = np.flatnonzero(selected)
    if len(ids):
        breaks = (np.diff(ids)!=1) | cuts[ids[1:]]
        yield from np.split(ids,np.flatnonzero(breaks)+1)


def _unit(x):
    return x / np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-10)


def _stabilize(points,camera,size):
    # v2 camera contains normalized background shift, log zoom and roll.
    origin = size*(.5+camera[:,:2])
    # A singular background fit can collapse zoom to zero. It provides
    # no metric observation and must not manufacture a rise or a lock.
    zoom = np.where(np.isfinite(camera).all(1) & (np.abs(camera[:,2])<10.),
                    camera[:,2],np.nan)
    v = (points-origin[:,None])/np.exp(zoom[:,None,None])
    c,s = np.cos(camera[:,3]),np.sin(camera[:,3])
    plane = np.stack((c,s,-s,c),axis=-1).reshape(-1,2,2)
    return np.einsum("nij,nsj->nsi",plane,v)*min(640/size[0],480/size[1])


def _flight(center,waist,scale,fps):
    """Require a visible two-shoe rise bracketed by lower shoes on both sides.

    A short gap in the airborne arc is interpolated only when some actual
    paired shoe observations support that arc and the observed hips also rise.
    """
    n=len(center)
    clearance=np.zeros(n)
    present=np.flatnonzero(np.isfinite(center).all(axis=(1,2)) & np.isfinite(waist))
    if len(present)<5:
        return clearance
    raw=np.zeros(n)
    span=max(4,round(fps*.50))
    for i in present:
        pre=present[(present>=i-span)&(present<i)]
        post=present[(present<=i+span)&(present>i)]
        if min(len(pre),len(post))<2:
            continue
        ref=np.minimum(np.quantile(center[pre,:,1],.80,axis=0),
                       np.quantile(center[post,:,1],.80,axis=0))
        hip=min(np.quantile(waist[pre],.8),np.quantile(waist[post],.8))
        margin=.036*scale
        raw[i]=max(0., min((ref-center[i,:,1]).min()-margin,
                           1.55*(hip-waist[i]-margin)))
    # Bridge a missing portion, not a measurement showing either foot down.
    for a,b in zip(present,present[1:]):
        if 1<b-a<=max(2,round(.21*fps)):
            raw[a:b+1]=np.linspace(raw[a],raw[b],b-a+1)
    for run in _runs(raw>0,np.zeros(n,bool)):
        if not max(2,round(.07*fps))<=len(run)<=round(.65*fps):
            continue
        if raw[run].max()<.13*scale:
            continue
        if not np.isin(run,present).any():
            continue
        clearance[run]=np.minimum(.96,raw[run]/scale)*.85
    return clearance


def _stationary(heel,toe,valid,scale,fps):
    """Compare observed material points to their own neighborhood, per foot."""
    n=len(valid)
    result=np.zeros(n,bool)
    radius=max(1,round(.09*fps))
    width=max(2,round(.105*fps))
    window=max(width,round(.55*fps))
    points=np.stack((heel,toe),axis=1)
    for run in _runs(valid,np.zeros(n,bool)):
        if len(run)<width:
            continue
        for i in run:
            local=run[(run>=i-radius)&(run<=i+radius)]
            if len(local)<min(width,len(run)):
                continue
            displacement=np.linalg.norm(points[local]-points[i],axis=2).max(axis=1)
            if np.quantile(displacement,.70)>.030*scale:
                continue
            axis=toe[i]-heel[i]
            if abs(axis[1])>.168*scale or np.linalg.norm(axis)<.040*scale:
                continue
            # A planted forefoot can have a visibly rising heel. Compare
            # only with nearby samples in the same lane and orientation.
            near=run[(run>=i-window)&(run<=i+window)]
            lane=(abs(toe[near,0]-toe[i,0])<.10*scale) & (abs(heel[near,0]-heel[i,0])<.10*scale)
            # Stepping farther away can change both image heights by the
            # same amount. A paused swing needs lower soles on *both* sides
            # of the pause. A heel roll is relative to the toe and can be
            # rejected even when it begins or ends the clip.
            selected=near[lane]
            if len(selected)>=width:
                history=points[selected,:,1]
                if abs(axis[1]-np.median(history[:,1]-history[:,0]))>.047*scale:
                    continue
                pre,post=history[selected<i],history[selected>i]
                if min(len(pre),len(post))>=width:
                    lower=np.minimum(np.quantile(pre,.85,axis=0),np.quantile(post,.85,axis=0))
                    if (lower-points[i,:,1]).max()>.064*scale:
                        continue
            result[i]=True
    return result


def _ease(steady, heel, toe, allow, scale, fps):
    """Ease support in both directions, stopping at observed take-off.

    A confidence threshold is not the instant the foot unloaded. Fade a
    correction into its neighbours while the same two endpoints are near
    the planted pose. Do not create extra observed contacts in the tails.
    """
    n=len(steady)
    result=steady.astype(float)
    span=max(2,round(.15*fps))
    for run in _runs(allow,np.zeros(n,bool)):
        seeds=run[steady[run]]
        if not len(seeds):
            continue
        for direction in (1,-1):
            idx=np.searchsorted(seeds,run)
            src=seeds[np.clip(idx-(direction<0),0,len(seeds)-1)]
            distance=np.maximum(np.linalg.norm(heel[run]-heel[src],axis=1),
                                np.linalg.norm(toe[run]-toe[src],axis=1))
            x=np.maximum(np.abs(run-src)/span,(distance/scale-.015)/.085)
            fade=1.-np.clip(x,0.,1.)
            result[run]=np.maximum(result[run],fade*fade*(3.-2.*fade))
    return result


def _heading(feet, planted, cuts, fps):
    """Damp an unsupported yaw twitch while both sole ends are still.

    Only rotate about world Y. Use unwrapped angles so crossing the back
    view cannot be mistaken for a large spin. Never flatten the yaw of a
    moving shoe or blend the ends of two different planted intervals.
    """
    radius=max(2,round(.16*fps))
    offset=np.arange(-radius,radius+1)
    kernel=np.exp(-.5*(offset/(.55*radius))**2)
    for side in (0,1):
        for run in _runs(planted[:,side],cuts):
            if len(run)<3:
                continue
            pose=feet[run,side]
            yaw=np.unwrap(np.arctan2(pose[:,0,2],pose[:,2,2]))
            trend=np.convolve(np.pad(yaw,radius,mode='edge'),kernel/kernel.sum(),mode='valid')
            edge=np.minimum(np.arange(len(run))+1,np.arange(len(run),0,-1))
            correction=np.clip(trend-yaw,-.16,.16)*np.minimum(1.,edge/(.55*radius))
            c,s=np.cos(correction),np.sin(correction)
            feet[run,side,0,:]=c[:,None]*pose[:,0,:]+s[:,None]*pose[:,2,:]
            feet[run,side,2,:]=c[:,None]*pose[:,2,:]-s[:,None]*pose[:,0,:]


def _strong(data,rot,joints,weights,floor,swing,bracketed):
    """Optional level-camera two-link IK. May move the knees substantially."""
    rest=data["rest_joints"]
    hip,ankle=joints[:,1:3],joints[:,7:9]
    upper=np.linalg.norm(rest[4:6]-rest[1:3],axis=-1)
    lower=np.linalg.norm(rest[7:9]-rest[4:6],axis=-1)
    raw=ankle-hip
    # With an elevated camera, depths project to different image heights.
    # Large vertical discrepancies can also be genuine swings. Ease out
    # the ground constraint from 1/8 to 30% of a leg, except for a brief
    # loss bracketed by the same measured heel and toe positions.
    rise=floor-floor.min(axis=1,keepdims=True)
    t=np.clip((rise/(upper+lower)-.125)/(.30-.125),0.,1.)
    weights=np.maximum(bracketed,weights*(1.-t*t*(3.-2.*t)))
    reach=(upper+lower)**2 - ((raw[:,:,[0,2]])**2).sum(axis=-1)
    feasible=hip[:,:,1]-np.sqrt(np.maximum(0.,reach))-(ankle[:,:,1]-floor)
    ground=floor.min(axis=1,keepdims=True)
    ground=np.maximum(ground,(ground+weights*(feasible-ground)).max(axis=1,keepdims=True))
    target=raw.copy()
    adjust=ground-floor
    target[:,:,1]+=np.where(adjust<0,weights*adjust,np.maximum(0.,adjust))
    _ik(data,rot,joints,target,swing)


def _ik(data,rot,joints,target,swing):
    """Place both ankles using hip-relative targets. Leave foot rotations intact."""
    rest=data["rest_joints"]
    hip,knee,ankle=joints[:,1:3],joints[:,4:6].copy(),joints[:,7:9].copy()
    upper=np.linalg.norm(rest[4:6]-rest[1:3],axis=-1)
    lower=np.linalg.norm(rest[7:9]-rest[4:6],axis=-1)
    raw=ankle-hip
    axis=_unit(target)
    length=np.clip(np.linalg.norm(target,axis=-1),abs(upper-lower)+1.e-6,upper+lower)
    axial=(upper**2-lower**2+length**2)/(2*length)
    radial=np.sqrt(np.maximum(0.,upper**2-axial**2))
    old_axis=_unit(raw)
    plane=(knee-hip)-old_axis*((knee-hip)*old_axis).sum(axis=-1,keepdims=True)
    pole=np.where(np.linalg.norm(plane,axis=-1,keepdims=True)>.008,plane,rot[:,1:3,:,2])
    pole=_unit(pole-axis*(pole*axis).sum(axis=-1,keepdims=True))
    changed=(np.linalg.norm(target-raw,axis=2)>1.e-6)&(np.linalg.norm(pole,axis=2)>.99)
    new_knee=np.where(changed[:,:,None],hip+axis*axial[:,:,None]+pole*radial[:,:,None],knee)
    new_ankle=np.where(changed[:,:,None],hip+axis*length[:,:,None],ankle)
    for slot,before,after in ((slice(1,3),knee-hip,new_knee-hip),
                              (slice(4,6),ankle-knee,new_ankle-new_knee)):
        block=rot[:,slot]
        block[changed]=swing(before[changed],after[changed])@block[changed]
    joints[:,4:6]=new_knee
    joints[:,7:9]=new_ankle
    joints[:,10:12]=new_ankle+np.einsum("nsij,sj->nsi",rot[:,7:9],rest[10:12]-rest[7:9])


def _place(data,rot,joints,weights,swing,strong,bracketed):
    """Rotate each loaded sole. Keep both measured knees and all bone lengths.

    In an uncalibrated camera the image vertical need not be gravity. A
    two-link solve against a distant horizontal plane can push a nearly
    straight knee far out of its measured position. Only close the residual
    between two independently steady, already near-coplanar soles. Rotate
    shins by at most three degrees in their existing vertical plane.
    """
    rest=data["rest_joints"]
    feet=rot[:,7:9]
    bend=swing(feet[:,:,:,1],[0.,1.,0.],weights,.80)
    feet[:]=bend@feet
    rot[:,10:12]=feet
    ankle=joints[:,7:9].copy()
    knee=joints[:,4:6]
    rise=np.empty_like(weights)
    vertices=data["rest_vertices"]
    for side in range(2):
        mask=(vertices[:,1]<rest[7+side,1])&(vertices[:,0]*(1-2*side)>0)
        sole=vertices[mask]-rest[7+side]
        for start in range(0,len(weights),96):
            ids=slice(start,start+96)
            y=np.einsum("ni,ki->nk",feet[ids,side,1,:],sole)
            rise[ids,side]=-y.min(axis=1)
    floor=ankle[:,:,1]-rise
    if strong:
        return _strong(data,rot,joints,weights,floor,swing,bracketed)
    shin=ankle-knee
    length=np.linalg.norm(shin,axis=2)
    tangent=shin.copy()
    tangent[:,:,1]=0.
    arm=np.linalg.norm(tangent,axis=2)
    # Linearized least-squares fit with regularization near a vertical
    # shin. A vertical shin has no first-order height leverage.
    gap=floor[:,1]-floor[:,0]
    pair=weights.min(axis=1)*np.clip(2.-np.abs(gap)/.035,0.,1.)
    step=pair*gap/((arm**2).sum(1)+.08**2)
    angle=np.arctan2(arm,-shin[:,:,1])
    limit=np.deg2rad(3.)
    adjusted=np.maximum(0.,angle+np.clip(step[:,None]*arm*[1,-1],-limit,limit))
    target=(_unit(tangent)*np.sin(adjusted)[:,:,None])*length[:,:,None]
    target[:,:,1]=-np.cos(adjusted)*length
    transform=swing(shin,target,pair[:,None])
    new_ankle=knee+np.einsum("nsij,nsj->nsi",transform,shin)
    rot[:,4:6]=transform@rot[:,4:6]
    joints[:,7:9]=new_ankle
    joints[:,10:12]=new_ankle+np.einsum("nsij,sj->nsi",feet,rest[10:12]-rest[7:9])


def flight_height(evidence,grounded_hip):
    """Use the observed hip arc when a tucked or missing shin changes length
    in projection. Keep the original observed takeoff and landing times."""
    lift=evidence["flight_clearance"].copy()
    waist=evidence["source_waist_y"]
    cuts=evidence["support_cuts"]
    for group in _runs(lift>0,cuts):
        start,end=group[0]-1,group[-1]+1
        if start<0 or end>=len(lift) or cuts[start+1] or cuts[end]:
            continue
        if not np.isfinite(waist[start:end+1]).all():
            continue
        t=(group-start)/(end-start)
        base=(1-t)*grounded_hip[start]+t*grounded_hip[end]
        pixel_rise=(1-t)*waist[start]+t*waist[end]-waist[group]
        projected=base+pixel_rise*evidence["metres_per_pixel"][group]
        # Never cancel a measured positive clearance. An unobserved leg
        # in flight may change dramatically while the hips remain smooth.
        lift[group]=np.maximum(np.minimum(.02,lift[group]),projected-grounded_hip[group])
    return lift


def fit(motion,performance,data,rot,joints,valid,swing,strong=False):
    n,fps=len(valid),float(motion["fps"])
    size=np.asarray(performance["size"],float)
    camera=np.asarray(performance["camera"],float)
    centers=np.asarray(performance["feet"],float)
    axes=np.asarray(performance["shoe_axes"],float)
    if (centers.shape!=(n,2,2) or axes.shape!=centers.shape or camera.shape!=(n,4)
            or size.shape!=(2,) or not np.array_equal(size,motion["source_size"])):
        raise ValueError("Foot observations must belong to the same take")
    evidence=motion["foot_evidence"]
    owners=np.asarray(evidence["owners"])
    cuts=np.asarray(evidence["cuts"],bool)|np.asarray(performance["cuts"],bool)
    cuts[1:]|=owners[1:]!=owners[:-1]
    center=_stabilize(centers,camera,size)
    heel=_stabilize(centers-axes*2/3,camera,size)
    toe=_stabilize(centers+axes/3,camera,size)
    eligible=valid&(owners>=0)
    scales=np.array([p.get("torso") or np.nan if p else np.nan for p in motion["poses"]])
    hips=np.array([p["center"] if p and p.get("anchor")=="hips" else [np.nan,np.nan]
                   for p in motion["poses"]],float)
    hips=(hips-[320,240])/min(640/size[0],480/size[1])+size/2
    waist=_stabilize(hips[:,None],camera,size)[:,0,1]
    visible=np.isfinite(heel).all(axis=2)&np.isfinite(toe).all(axis=2)
    visible&=np.array([s["seen"] for s in motion["support"]])&np.asarray(evidence["foot_seen"],bool)
    visible&=eligible[:,None]
    lift=np.zeros(n)
    metres_per_pixel=np.zeros(n)
    weights=np.zeros((n,2))
    confirmed=np.zeros_like(weights)
    bracketed=np.zeros_like(weights)
    observed_flat=np.zeros_like(visible)
    bridged=np.zeros_like(visible)
    for run in _runs(eligible,cuts):
        seen=scales[run][np.isfinite(scales[run])]
        if not len(seen):
            continue
        scale=float(np.median(seen))*1.8
        if scale<25:
            continue
        metres_per_pixel[run]=.85/scale
        lift[run]=_flight(center[run],waist[run],scale,fps)
        skip=(lift[run]>0)|np.asarray(evidence["airborne"],bool)[run]
        skip|=np.array([motion["support"][i]["lift_pixels"]>0 for i in run])
        for side in range(2):
            straight=joints[run,1+side,1]-joints[run,7+side,1]>.32
            # Treat pitch (toe/heel roll) separately from apparent lateral
            # tilt, common when an externally rotated foot is seen in profile.
            pitch=np.abs(rot[run,7+side,1,2])
            eligible_foot=visible[run,side]&~skip&straight
            # A large lateral roll estimate is common on an externally
            # rotated, stationary shoe. It is not heel rise. Keep the pitch
            # and both image endpoints as independent tests of a heel roll.
            up=rot[run,7+side,1,1]
            grounded=eligible_foot&(up>.70)&(pitch<.39)
            steady=_stationary(heel[run,side],toe[run,side],grounded,scale,fps)
            minimum=max(2,round(.09*fps))
            for group in _runs(steady,np.zeros(len(run),bool)):
                if len(group)<minimum:
                    continue
                observed_flat[run[group],side]=True
                head,tail=np.arange(len(group))+1,np.arange(len(group),0,-1)
                if group[0]==0:
                    head[:]=len(group)
                if group[-1]==len(run)-1:
                    tail[:]=len(group)
                edge=np.minimum(head,tail)
                confirmed[run[group],side]=np.minimum(1.,edge/max(1.,.067*fps))
            if strong:
                # Never create new lock evidence from relaxed orientation
                # or from an interpolated frame. Only extend a pose across
                # a transient roll if the source endpoints remain steady.
                relaxed=eligible_foot&(up>.57)&(pitch<.39)
                if np.any(relaxed&~grounded):
                    steady=_stationary(heel[run,side],toe[run,side],relaxed,scale,fps)
                    through=np.zeros(len(run),bool)
                    for group in _runs(steady,np.zeros(len(run),bool)):
                        low=up[group]<=.70
                        if not low.any() or low[0] or low[-1] or low.sum()>.20*fps:
                            continue
                        if not observed_flat[run[group],side].any():
                            continue
                        through[group]=True
                        observed_flat[run[group],side]=True
                    bracketed[run,side]=_ease(through,heel[run,side],toe[run,side],
                                              eligible_foot,scale,fps)
                weights[run,side]=_ease(observed_flat[run,side],heel[run,side],
                                        toe[run,side],eligible_foot,scale,fps)
                # If both material points return in place after a brief
                # occlusion, continue the pose without reporting a contact
                # on a frame for which the shoe itself was not observed.
                for gap in _runs(~visible[run,side],np.zeros(len(run),bool)):
                    if len(gap)>max(1,round(.065*fps)) or skip[gap].any() or not straight[gap].all():
                        continue
                    a,b=gap[0]-1,gap[-1]+1
                    if a<0 or b>=len(run) or not observed_flat[run[[a,b]],side].all():
                        continue
                    if max(np.linalg.norm(p[run[a],side]-p[run[b],side])
                           for p in (heel,toe))<=.025*scale:
                        weights[run[gap],side]=1.
                        bridged[run[gap],side]=True
                        bracketed[run[gap],side]=1.
    if not strong:
        weights=confirmed
    if weights.any():
        _place(data,rot,joints,weights,swing,strong,bracketed)
        if strong:
            _heading(rot[:,7:9],observed_flat|bridged,cuts,fps)
            rot[:,10:12]=rot[:,7:9]
            offset=data["rest_joints"][10:12]-data["rest_joints"][7:9]
            joints[:,10:12]=joints[:,7:9]+np.einsum("nsij,sj->nsi",rot[:,7:9],offset)
    return dict(sole_observed=visible,plant_evidence=confirmed>.65,
                strong_fit=strong,source_heel=heel,source_toe=toe,support_bridge=bridged,
                source_waist_y=waist,support_cuts=cuts,metres_per_pixel=metres_per_pixel,
                flight_evidence=lift>0, flight_clearance=lift)
