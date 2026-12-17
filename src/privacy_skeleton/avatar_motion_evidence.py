# SPDX-License-Identifier: GPL-3.0-only
"""Current image conditioning for optional avatar presentation recovery.

Never changes joint coordinates or observation qualification. No history,
video identity, frame index, or image synthesis is used here.
"""
import numpy as np

PARAMETERS={'torso_min_px':20.,'shoulder_width_min_torso':.25,
            'hip_width_min_torso':.10,'segment_length_min_torso':.20}
SEGMENTS={'leftUpperArm':(5,7),'rightUpperArm':(6,8),
          'leftLowerArm':(7,9),'rightLowerArm':(8,10),
          'leftUpperLeg':(11,13),'rightUpperLeg':(12,14),
          'leftLowerLeg':(13,15),'rightLowerLeg':(14,16)}


def current_motion_evidence(person,subject_supported=True,width=640,height=480):
    result={'torso_orientation_reliable':False,'bones':{},
            'geometry_version':'current-image-axes-v2','local_bones':{},'projected_directions':{}}
    if not person or not subject_supported:return result
    try:xy=np.asarray(person.get('kpts_xy',[]),float)
    except (TypeError,ValueError):return result
    flags=person.get('joint_eligibility',[])
    if xy.shape!=(17,2) or len(flags)!=17 or not np.isfinite(xy).all():return result
    xy=xy*np.array([width,height])
    torso=max(PARAMETERS['torso_min_px'],np.linalg.norm((xy[5]+xy[6]-xy[11]-xy[12])/2))
    reliable=all(flags[j] for j in [5,6,11,12]) and np.linalg.norm(xy[5]-xy[6])>=PARAMETERS['shoulder_width_min_torso']*torso and np.linalg.norm(xy[11]-xy[12])>=PARAMETERS['hip_width_min_torso']*torso
    result['torso_orientation_reliable']=bool(reliable)
    for name in ['hips','spine','chest','upperChest','leftShoulder','rightShoulder']:result['bones'][name]=bool(reliable)
    for name,(a,b) in SEGMENTS.items():result['bones'][name]=bool(reliable and flags[a] and flags[b] and np.linalg.norm(xy[b]-xy[a])>=PARAMETERS['segment_length_min_torso']*torso)
    # A missing/foreshortened torso does not erase independently supported
    # limb axes. These fields qualify current orientation, never add joints.
    scale=torso if all(flags[j] for j in (5,6,11,12)) else max(
        PARAMETERS['torso_min_px'],np.linalg.norm(xy[5]-xy[6]) if flags[5] and flags[6] else 0.)
    for name,(a,b) in SEGMENTS.items():
        delta=xy[b]-xy[a];length=np.linalg.norm(delta)
        good=bool(flags[a] and flags[b] and length>=PARAMETERS['segment_length_min_torso']*scale)
        result['local_bones'][name]=good
        if good:result['projected_directions'][name]=(delta/length).tolist()
    return result
