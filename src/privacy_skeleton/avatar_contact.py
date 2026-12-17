# SPDX-License-Identifier: GPL-3.0-only
"""Research animation contacts; never modifies native observations.

The floor is an assisted display plane, not a calibrated metric floor. Palm
and shoe offsets are exported from the actual avatar. No finger completion.
"""
import math
import numpy as np
from .avatar_spatial import SpatialRig,rx,ry,rz,matrix_quat,quat_matrix


def project(point,focal=600.):
 p=np.asarray(point,float)
 return np.array([320+focal*p[0]/-p[2],240-focal*p[1]/-p[2]])


def floor_ray(uv,normal,height,focal=600.):
 ray=np.array([(uv[0]-320)/focal,(240-uv[1])/focal,-1.])
 denominator=float(np.dot(normal,ray))
 if denominator>=-1e-5:raise ValueError('floor_ray_above_horizon')
 return ray*(-height/denominator)


def between_vectors(a,b):
 a=np.asarray(a,float);b=np.asarray(b,float);a/=np.linalg.norm(a);b/=np.linalg.norm(b)
 c=float(np.clip(a@b,-1,1));v=np.cross(a,b)
 if c<-.999999:
  axis=np.cross(a,[1.,0,0] if abs(a[0])<.8 else [0.,1,0]);axis/=np.linalg.norm(axis)
  return 2*np.outer(axis,axis)-np.eye(3)
 skew=np.array([[0.,-v[2],v[1]],[v[2],0.,-v[0]],[-v[1],v[0],0.]])
 return np.eye(3)+skew+skew@skew/max(1+c,1e-10)


def two_bone_elbow(a,b,c,target,previous_pole=None,pole_hint=None):
 """Fixed-length chain with the existing elbow/knee as a pole direction."""
 a,b,c,target=map(lambda v:np.asarray(v,float),(a,b,c,target))
 l1=np.linalg.norm(b-a);l2=np.linalg.norm(c-b);direction=target-a;distance=np.linalg.norm(direction)
 if distance<1e-8:raise ValueError('contact_target_at_chain_root')
 u=direction/distance;reach=float(np.clip(distance,abs(l1-l2)+1e-6,l1+l2-1e-6))
 target=a+u*reach;along=(l1*l1-l2*l2+reach*reach)/(2*reach)
 hint=b if pole_hint is None else np.asarray(pole_hint)
 pole=hint-a-u*np.dot(hint-a,u)
 if np.linalg.norm(pole)<1e-6:
  pole=np.cross(u,[0.,0.,1.] if abs(u[2])<.8 else [1.,0.,0.])
 pole/=np.linalg.norm(pole)
 if previous_pole is not None:
  prior=np.asarray(previous_pole)-a;prior-=u*np.dot(prior,u)
  if np.linalg.norm(prior)>1e-6:
   prior/=np.linalg.norm(prior);angle=math.atan2(float(np.dot(np.cross(prior,pole),u)),float(np.dot(prior,pole)))
   angle=float(np.clip(angle,-.2,.2));pole=prior*math.cos(angle)+np.cross(u,prior)*math.sin(angle)
 elbow=a+u*along+pole*math.sqrt(max(0,l1*l1-along*along))
 return elbow,target,float(abs(distance-reach))


def refine_contacts(rig,pose,targets,feet,previous_pose=None):
 """Analytic end constraints after the soft global fit, preserving bone lengths.

 Cannot prove unseen human depth. Returns unreachable errors explicitly rather
 than stretching bones, moving bags or rewriting observations.
 """
 root=quat_matrix(pose['scene_quaternion']);translation=np.array(pose['scene_translation'])
 local={k:quat_matrix(q) for k,q in pose['local_quaternions'].items()}
 previous_world=None
 previous_camera=None
 if previous_pose is not None:
  previous_pts,previous_rot=rig.fk({k:quat_matrix(q) for k,q in previous_pose['local_quaternions'].items()})
  previous_root=quat_matrix(previous_pose['scene_quaternion']);previous_world={k:previous_root@v for k,v in previous_rot.items()}
  previous_camera={k:previous_root@v+np.array(previous_pose['scene_translation']) for k,v in previous_pts.items()}
 details={}
 for side in ['left','right']:
  for suffix,end in [('Leg','Foot'),('Arm','Hand')]:
   explicit_pole=None
   if suffix=='Arm' and side not in targets:continue
   pts,world=rig.fk(local);cam={k:root@v+translation for k,v in pts.items()}
   upper=side+'Upper'+suffix;lower=side+'Lower'+suffix;terminal=side+end
   terminal_world=root@world[terminal]
   if suffix=='Leg':
    offset=np.mean(rig.geometry[side]['sole_corners'],axis=0)
    center=cam[terminal]+terminal_world@offset
    desired=np.array(feet[side]['target']) if feet[side].get('planted') else center.copy()
    lowest=min(np.dot(rig.normal,cam[terminal]+terminal_world@np.array(p))+feet[side]['height'] for p in rig.geometry[side]['sole_vertices'])
    if not feet[side].get('planted') and lowest<0:desired-=rig.normal*lowest
    goal=desired-terminal_world@offset
   else:
    offset=terminal_world@np.array(rig.geometry[side]['palm_offset'])
    uv=targets[side]['uv'];ray=np.array([(uv[0]-320)/600,(240-uv[1])/600,-1.])
    a=cam[upper]+offset;reach=np.linalg.norm(cam[lower]-cam[upper])+np.linalg.norm(cam[terminal]-cam[lower])-1e-5
    center_t=float(ray@a/(ray@ray));discriminant=reach*reach-np.linalg.norm(ray*center_t-a)**2
    t=center_t
    # One continuous depth convention. Switching from the old solver's depth
    # to the closest ray depth at the reach boundary caused a visible arm flip.
    # This is an animation-depth prior, explicitly not recovered human depth.
    if 'elbow_uv' in targets[side]:
     uv_elbow=np.asarray(targets[side]['elbow_uv']);elbow_ray=np.array([(uv_elbow[0]-320)/600,(240-uv_elbow[1])/600,-1.])
     half=math.sqrt(max(0,discriminant)/(ray@ray));best=None
     lower_t,upper_t=center_t-half,center_t+half
     if previous_camera is not None:
      prior_t=-previous_camera[terminal][2]
      if max(lower_t,prior_t-.08)<=min(upper_t,prior_t+.08):lower_t,upper_t=max(lower_t,prior_t-.08),min(upper_t,prior_t+.08)
     for candidate_t in np.linspace(lower_t,upper_t,41):
      candidate=ray*candidate_t-offset
      pole=elbow_ray*((-cam[upper][2]+candidate_t)/2)
      # Use actual fixed segment lengths, not distances to the pole proxy.
      l1=np.linalg.norm(cam[lower]-cam[upper]);l2=np.linalg.norm(cam[terminal]-cam[lower])
      unit=(candidate-cam[upper]);distance=np.linalg.norm(unit);unit/=max(distance,1e-8)
      reach=np.clip(distance,abs(l1-l2)+1e-6,l1+l2-1e-6);along=(l1*l1-l2*l2+reach*reach)/(2*reach)
      perp=pole-cam[upper]-unit*np.dot(pole-cam[upper],unit)
      if np.linalg.norm(perp)<1e-6:continue
      e=cam[upper]+unit*along+perp/np.linalg.norm(perp)*math.sqrt(max(0,l1*l1-along*along))
      cost=float(np.linalg.norm(project(e)-uv_elbow)**2)
      if previous_camera is not None:cost+=float((candidate_t+previous_camera[terminal][2])**2)*400
      if best is None or cost<best[0]:best=(cost,candidate_t,pole)
     if best is not None:t=best[1];explicit_pole=best[2]
    goal=ray*t-offset
   elbow,goal,unreachable=two_bone_elbow(cam[upper],cam[lower],cam[terminal],goal,
     previous_pole=previous_camera[lower] if previous_camera is not None and suffix=='Arm' and explicit_pole is None else None,pole_hint=explicit_pole)
   upper_ref=previous_world[upper] if previous_world is not None else root@world[upper]
   lower_ref=previous_world[lower] if previous_world is not None else root@world[lower]
   new_upper=between_vectors(upper_ref@rig.offsets[lower],elbow-cam[upper])@upper_ref
   new_lower=between_vectors(lower_ref@rig.offsets[terminal],goal-elbow)@lower_ref
   parent=rig.bones[upper]['parent'];parent_world=root@world[parent]
   local[upper]=parent_world.T@new_upper;local[lower]=new_upper.T@new_lower
   local[terminal]=new_lower.T@terminal_world
   details[side+suffix]={'unreachable_distance':unreachable}
 pts,world=rig.fk(local);cam={k:root@v+translation for k,v in pts.items()};proj={k:project(v).tolist() for k,v in cam.items()}
 for side in ['left','right']:
  hand=side+'Hand';foot=side+'Foot';palm=cam[hand]+root@world[hand]@np.array(rig.geometry[side]['palm_offset'])
  sole=np.array([cam[foot]+root@world[foot]@np.array(p) for p in rig.geometry[side]['sole_vertices']])
  corners=np.array([cam[foot]+root@world[foot]@np.array(p) for p in rig.geometry[side]['sole_corners']])
  proj[side+'Palm']=project(palm).tolist();proj[side+'Sole']=project(corners.mean(0)).tolist()
  details[side]={'palm_error_px':float(np.linalg.norm(project(palm)-targets[side]['uv'])) if side in targets else None,
   'sole_min_height':float(np.min(sole@rig.normal+feet[side]['height'])),'sole_center':corners.mean(0).tolist(),
   'lock_error':float(np.linalg.norm(corners.mean(0)-feet[side]['target'])) if feet[side].get('planted') else None}
 result=dict(pose,local_quaternions={k:matrix_quat(v).tolist() for k,v in local.items()},camera_joint_positions={k:v.tolist() for k,v in cam.items()},projected=proj,analytic_contact_metrics=details)
 return result


class ContactRig(SpatialRig):
 def __init__(self,bind,geometry,normal):
  super().__init__(bind);self.geometry=geometry['sides']
  self.normal=np.asarray(normal,float);self.normal/=np.linalg.norm(self.normal)

 def evaluate_contact(self,x,key,pelvis_uv,feet):
  x=np.asarray(x,float);local=self.controls(x[:24],key)
  root=ry(math.radians(key['yaw_deg']))
  for i,side in enumerate(['left','right']):
   local[side+'Hand']=rx(x[24+2*i])@rz(x[25+2*i])
  # Orient each shoe along the observed display-floor direction. During swing
  # retain a bounded toe pitch; a lifted foot is not forced onto the plane.
  _,world=self.fk(local)
  for side in ['left','right']:
   forward=np.asarray(feet[side]['forward'],float)
   forward-=self.normal*np.dot(forward,self.normal);forward/=np.linalg.norm(forward)
   right=np.cross(self.normal,forward);right/=np.linalg.norm(right)
   desired=np.column_stack([right,self.normal,forward])
   desired=desired@rx(float(feet[side].get('pitch',0.)))
   parent=self.bones[side+'Foot']['parent']
   local[side+'Foot']=(root@world[parent]).T@desired
  points,world=self.fk(local);depth=math.exp(x[0])
  hip_center=(points['leftUpperLeg']+points['rightUpperLeg'])/2
  uv=np.asarray(pelvis_uv)+x[28:30]
  desired=np.array([(uv[0]-320)*depth/600,(240-uv[1])*depth/600,-depth])
  translation=desired-root@hip_center
  camera={k:root@v+translation for k,v in points.items()}
  projected={k:project(v) for k,v in camera.items()}
  contacts={}
  for side in ['left','right']:
   hand=side+'Hand';foot=side+'Foot'
   palm=camera[hand]+root@world[hand]@np.array(self.geometry[side]['palm_offset'])
   sole=np.array([camera[foot]+root@world[foot]@np.array(c) for c in self.geometry[side]['sole_corners']])
   center=sole.mean(0)
   contacts[side]={'palm':palm,'sole':sole,'sole_center':center}
   projected[side+'Palm']=project(palm);projected[side+'Sole']=project(center)
  pose={'schema':'avatar-spatial-pose-v1','scene_translation':translation.tolist(),
    'scene_quaternion':matrix_quat(root).tolist(),'local_quaternions':{k:matrix_quat(v).tolist() for k,v in local.items()},
    'focal_px':600.,'source':'assisted-contact-fit','spatial_truth_verified':False}
  return projected,camera,contacts,pose


def conservative_erase(person,bag,hand_exclusion,pad=3):
 import cv2
 if person.dtype!=bool or bag.dtype!=bool or hand_exclusion.dtype!=bool or person.shape!=bag.shape or person.shape!=hand_exclusion.shape:
  raise ValueError('contact_masks_mismatch')
 human=cv2.dilate(person.astype('uint8'),np.ones((pad*2+1,pad*2+1),'uint8'))>0
 keep=bag&~hand_exclusion
 # Original coverage is never shrunk; object RGB release is a separate mask.
 return human&~keep,keep,human
