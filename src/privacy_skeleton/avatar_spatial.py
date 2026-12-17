# SPDX-License-Identifier: GPL-3.0-only
"""Spatial articulated rig for assisted animation, never native 3D observation.

Pelvis orientation, spinal flexion/twist, shoulder three-axis rotations and
hinged knees/elbows are separate controls. Bone lengths come only from bind.
Numerical solvers and manual keys belong to the isolated research caller.
"""
from __future__ import annotations
import math
import numpy as np

BODY_BONES=('hips','spine','chest','upperChest','neck','head',
 'leftShoulder','rightShoulder','leftUpperArm','rightUpperArm','leftLowerArm','rightLowerArm',
 'leftHand','rightHand','leftUpperLeg','rightUpperLeg','leftLowerLeg','rightLowerLeg',
 'leftFoot','rightFoot','leftToes','rightToes','leftEye','rightEye')
LANDMARKS={5:'leftUpperArm',6:'rightUpperArm',7:'leftLowerArm',8:'rightLowerArm',
 9:'leftHand',10:'rightHand',11:'leftUpperLeg',12:'rightUpperLeg',13:'leftLowerLeg',
 14:'rightLowerLeg',15:'leftFoot',16:'rightFoot'}


def rx(a):
 c,s=math.cos(a),math.sin(a);return np.array([[1.,0,0],[0,c,-s],[0,s,c]])
def ry(a):
 c,s=math.cos(a),math.sin(a);return np.array([[c,0,s],[0,1.,0],[-s,0,c]])
def rz(a):
 c,s=math.cos(a),math.sin(a);return np.array([[c,-s,0],[s,c,0],[0,0,1.]])


def quat_matrix(q):
 x,y,z,w=np.asarray(q,float);return np.array([
 [1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
 [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
 [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def matrix_quat(m):
 """Unit quaternion xyzw, stable for both 0 and 180 degree rotations."""
 t=float(np.trace(m))
 if t>0:
  s=math.sqrt(t+1)*2;q=[(m[2,1]-m[1,2])/s,(m[0,2]-m[2,0])/s,(m[1,0]-m[0,1])/s,.25*s]
 else:
  i=int(np.argmax(np.diag(m)))
  if i==0:
   s=math.sqrt(max(0,1+m[0,0]-m[1,1]-m[2,2]))*2;q=[.25*s,(m[0,1]+m[1,0])/s,(m[0,2]+m[2,0])/s,(m[2,1]-m[1,2])/s]
  elif i==1:
   s=math.sqrt(max(0,1+m[1,1]-m[0,0]-m[2,2]))*2;q=[(m[0,1]+m[1,0])/s,.25*s,(m[1,2]+m[2,1])/s,(m[0,2]-m[2,0])/s]
  else:
   s=math.sqrt(max(0,1+m[2,2]-m[0,0]-m[1,1]))*2;q=[(m[0,2]+m[2,0])/s,(m[1,2]+m[2,1])/s,.25*s,(m[1,0]-m[0,1])/s]
 q=np.asarray(q);return q/np.linalg.norm(q)


class SpatialRig:
 def __init__(self,bind):
  self.bones={k:v for k,v in bind['bones'].items() if k in BODY_BONES}
  self.order=[];pending=dict(self.bones)
  while pending:
   ready=[k for k,v in pending.items() if v['parent'] is None or v['parent'] in self.order]
   if not ready:raise ValueError('spatial_bind_hierarchy_invalid')
   self.order.extend(ready)
   for k in ready:pending.pop(k)
  self.offsets={k:np.asarray(v['offset'],float) for k,v in self.bones.items()}
  self.bind_rot={k:quat_matrix(v['bind_quat']) for k,v in self.bones.items()}

 def fk(self,local):
  points={};world={}
  for name in self.order:
   parent=self.bones[name]['parent'];rotation=local.get(name,self.bind_rot[name])
   if parent is None:points[name]=self.offsets[name].copy();world[name]=rotation
   else:points[name]=points[parent]+world[parent]@self.offsets[name];world[name]=world[parent]@rotation
  return points,world

 def controls(self,x,key):
  """24 optimization controls plus explicitly assisted root/bend/head keys."""
  x=np.asarray(x,float)
  if x.shape!=(24,) or not np.isfinite(x).all():raise ValueError('spatial_controls_invalid')
  bend=math.radians(key['bend_deg']);pelvis=.55*bend+x[2];spine=.45*bend+x[3]
  local={'hips':rx(pelvis)@rz(x[1]),'spine':rx(.45*spine)@rz(.5*x[5]),
    'chest':rx(.35*spine)@ry(.65*x[4])@rz(.5*x[5]),'upperChest':rx(.20*spine)@ry(.35*x[4])}
  head_pitch=math.radians(key['head_pitch_deg'])-pelvis-spine
  head_yaw=math.radians(key.get('head_yaw_deg',key['yaw_deg'])-key['yaw_deg'])-x[4]
  local['neck']=rx(.4*head_pitch)@ry(.4*head_yaw)
  local['head']=rx(.6*head_pitch)@ry(.6*head_yaw)
  for i,side in enumerate(['left','right']):
   a=x[6+i*9:15+i*9]
   local[side+'UpperArm']=rx(a[0])@ry(a[1])@rz(a[2])
   local[side+'LowerArm']=ry((-1 if side=='left' else 1)*a[3])
   local[side+'UpperLeg']=rx(-pelvis)@rx(a[4])@ry(a[6])@rz(a[5])
   local[side+'LowerLeg']=rx(a[7])
   local[side+'Foot']=rx(a[8]-a[7]-a[4])
  return local

 def evaluate(self,x,key,pelvis_uv,focal=600.):
  local=self.controls(x,key);points,world=self.fk(local)
  root=ry(math.radians(key['yaw_deg']));depth=math.exp(x[0])
  hip_center=(points['leftUpperLeg']+points['rightUpperLeg'])/2
  desired=np.array([(pelvis_uv[0]-320)*depth/focal,(240-pelvis_uv[1])*depth/focal,-depth])
  translation=desired-root@hip_center
  camera={k:root@v+translation for k,v in points.items()}
  projected={k:np.array([320+focal*v[0]/(-v[2]),240-focal*v[1]/(-v[2])]) for k,v in camera.items()}
  # Nose is a character proxy, not a measured head-joint position.
  eyes=(points['leftEye']+points['rightEye'])/2
  nose=eyes+world['head']@np.array([0,-.025,.035])
  nose=root@nose+translation
  projected['nose_proxy']=np.array([320+focal*nose[0]/(-nose[2]),240-focal*nose[1]/(-nose[2])])
  pose={'schema':'avatar-spatial-pose-v1','scene_translation':translation.tolist(),
   'scene_quaternion':matrix_quat(root).tolist(),'local_quaternions':{k:matrix_quat(v).tolist() for k,v in local.items()},
   'focal_px':focal,'source':'manual-keyframes-and-2D-constrained-fit','spatial_truth_verified':False}
  return projected,camera,pose


def initial_controls(depth=4.0):
 x=np.zeros(24);x[0]=math.log(depth)
 x[8]=-math.pi/2;x[17]=math.pi/2
 x[9]=x[18]=.15;x[13]=x[22]=.05
 return x


def control_bounds():
 lo=np.array([math.log(1.8),-.4,-.22,-.22,-.7,-.4]+[-2.6,-2.8,-2.9,0,-1.5,-.9,-1.1,0,-1.0]*2)
 hi=np.array([math.log(10.),.4,.22,.22,.7,.4]+[2.6,2.8,2.9,2.65,1.1,.9,1.1,2.65,1.0]*2)
 return lo,hi
