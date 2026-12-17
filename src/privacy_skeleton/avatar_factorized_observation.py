# SPDX-License-Identifier: GPL-3.0-only
"""Research contract separating image direction, depth hypotheses and axial twist.

Existing eligibility is never promoted. Cross-family 2D agreement is a
directional check, not calibrated confidence or observed 3D.
"""
import numpy as np
from .avatar_motion_evidence import PARAMETERS as IMAGE_PARAMETERS, SEGMENTS
from .avatar_ray_legs import ray_sphere

MHR_SEGMENTS={
    'leftUpperArm':(5,7),'rightUpperArm':(6,8),
    'leftLowerArm':(7,62),'rightLowerArm':(8,41),
    'leftUpperLeg':(9,11),'rightUpperLeg':(10,12),
    'leftLowerLeg':(11,13),'rightLowerLeg':(12,14)}
CHILD={n:n.replace('Upper','Lower') if 'Upper' in n else n.split('Lower')[0]+('Hand' if 'Arm' in n else 'Foot') for n in SEGMENTS}
CONTRACT={
    'schema':'factorized-current-observation-v2',
    'image_minimum_length':'unchanged avatar_motion_evidence segment_length_min_torso',
    'image_corroboration':'minimal circular interval enclosing native RTMW, existing HMR reprojection, and all qualified current RTMW views; no vote counting; span >= half a turn is ambiguous',
    'depth':'single monocular model and character-camera feasible branches are hypotheses, never observed depth',
    'twist':'no anatomical axial observation supplied by joint centres; preserve existing display convention',
    'decoder':'nearest feasible image direction in current interval, legacy displayed inclination and depth sign, shortest swing; no model-Z import',
    'missing':'no promotion, no historical observation carry, natural display remains separate',
}

def _unit(a):
    n=float(np.linalg.norm(a));return a/n if n>1e-9 else None

def direction_interval(directions):
    angles=sorted(float(np.arctan2(v[1],v[0])%(2*np.pi)) for v in directions)
    if len(angles)<2:return None
    gaps=[(angles[(i+1)%len(angles)]-a)%(2*np.pi) for i,a in enumerate(angles)]
    if max(gaps)<1e-10:return {'start_radians':angles[0],'span_radians':0.}
    gap=int(np.argmax(gaps));span=2*np.pi-gaps[gap]
    return {'start_radians':angles[(gap+1)%len(angles)],'span_radians':float(span)}

def factorized_observation(person,prediction,pose,views=()):
    result={'schema':CONTRACT['schema'],'bones':{},'depth_observed':False,'axial_twist_observed':False}
    if not person or not pose.get('subject_supported'):return result
    xy=np.asarray(person.get('kpts_xy',[]),float)*[640,480]
    flags=person.get('joint_eligibility',[])
    if xy.shape!=(17,2) or len(flags)!=17 or not np.isfinite(xy).all():return result
    torso=max(IMAGE_PARAMETERS['torso_min_px'],float(np.linalg.norm((xy[5]+xy[6]-xy[11]-xy[12])/2))) if all(flags[i] for i in [5,6,11,12]) else max(IMAGE_PARAMETERS['torso_min_px'],float(np.linalg.norm(xy[5]-xy[6])) if flags[5] and flags[6] else 0)
    p=None;hxy=None
    if prediction.get('status')=='current_model_estimate':
        value=np.asarray(prediction.get('joints_3d_local',[]),float);trans=np.asarray(prediction.get('cam_trans',[]),float)
        if value.shape==(70,3) and trans.shape==(3,) and np.isfinite(value).all() and np.isfinite(trans).all():
            p=value*[1,-1,-1];camera=value+trans
            if (camera[:,2]>.01).all():hxy=camera[:,:2]/camera[:,2,None]*840+[320,240]
    mirrored=[v for v in views if v.get('view')=='cached_mirror']
    for name,(a,b) in SEGMENTS.items():
        delta=xy[b]-xy[a];direction=_unit(delta)
        qualified=bool(flags[a] and flags[b] and direction is not None and np.linalg.norm(delta)>=IMAGE_PARAMETERS['segment_length_min_torso']*torso)
        image={'status':'unknown' if not qualified else 'single_family_current','qualified':qualified,'observed_3d':False,
               'direction':direction.tolist() if qualified else None,'hmr_same_half_plane':None,'mirror_veto':False,'mirror_available':False}
        ma,mb=MHR_SEGMENTS[name]
        if qualified and hxy is not None:
            hd=_unit(hxy[mb]-hxy[ma]);image['hmr_same_half_plane']=bool(hd is not None and direction@hd>0)
            image['hmr_direction_dot']=None if hd is None else float(direction@hd)
        for m in mirrored:
            mf=m.get('joint_eligibility',[]);mx=np.asarray(m.get('kpts_xy',[]),float)
            if qualified and len(mf)==17 and mx.shape==(17,2) and mf[a] and mf[b]:
                md=_unit((mx[b]-mx[a])*[640,480]);image['mirror_available']=md is not None
                if md is not None and direction@md<=0:image['mirror_veto']=True
        cues=[];names=[]
        if qualified:cues.append(direction);names.append('native_rtmw')
        if qualified and hxy is not None:
            hd=_unit(hxy[mb]-hxy[ma])
            if hd is not None:cues.append(hd);names.append('hmr_reprojection')
        for v in views:
            vf=v.get('joint_eligibility',[]);vx=np.asarray(v.get('kpts_xy',[]),float)
            if qualified and len(vf)==17 and vx.shape==(17,2) and vf[a] and vf[b] and np.isfinite(vx[[a,b]]).all():
                delta_v=(vx[b]-vx[a])*[640,480]
                if np.linalg.norm(delta_v)>=IMAGE_PARAMETERS['segment_length_min_torso']*torso:
                    vd=_unit(delta_v)
                    if vd is not None:cues.append(vd);names.append(v.get('view','current_rtmw_view'))
        interval=direction_interval(cues)
        image['cue_sources']=names;image['interval']=interval
        if qualified and 'hmr_reprojection' in names and interval is not None:
            image['status']='current_direction_interval' if interval['span_radians']<np.pi else 'ambiguous_current_directions'
        depth={'status':'unknown','observed':False,'model_depth_sign':None,'model_unit_z':None,'character_camera_branches':[],'ray_miss':None}
        if p is not None and qualified:
            model=_unit(p[mb]-p[ma])
            if model is not None:depth.update(status='single_model_hypothesis',model_unit_z=float(model[2]),model_depth_sign=int(np.sign(model[2])))
        positions=pose.get('camera_joint_positions',{});child=CHILD[name]
        if qualified and name in positions and child in positions:
            parent=np.asarray(positions[name]);end=np.asarray(positions[child]);length=float(np.linalg.norm(end-parent))
            # This is the character display camera/scale, not a measured human
            # camera. Missed-ray fallbacks are explicitly excluded as branches.
            proposals,miss=ray_sphere(parent,length,xy[b],pose.get('focal_px',600.))
            depth['ray_miss']=bool(miss)
            if not miss:
                depth['character_camera_branches']=[{'endpoint':v.tolist(),'delta_z_sign':int(np.sign((v-parent)[2]))} for v in proposals]
        twist={'status':'unobserved_anatomical_twist','observed':False,'display_prior':'existing axial convention; no new twist observation'}
        result['bones'][name]={'image_direction':image,'depth_branch':depth,'axial_twist':twist}
    return result
