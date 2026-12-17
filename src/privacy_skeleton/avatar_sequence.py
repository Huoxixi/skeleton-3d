# SPDX-License-Identifier: GPL-3.0-only
"""Animation reconstruction from whole-sequence targets; not pose observation.

No frame filling, historical hold, or learned model. Exact bind lengths are
preserved by forward kinematics. Numerical research solvers live in scripts.
"""
import numpy as np
from .avatar_spatial import quat_matrix,matrix_quat
from .avatar_contact import between_vectors,project


def project_chain_lengths(anchor,mid,end,length1,length2):
 """Directions parameterize a fixed-length chain inside the solver itself."""
 first=np.asarray(mid)-anchor;second=np.asarray(end)-mid
 first/=np.maximum(np.linalg.norm(first,axis=-1,keepdims=True),1e-8)
 second/=np.maximum(np.linalg.norm(second,axis=-1,keepdims=True),1e-8)
 exact_mid=np.asarray(anchor)+first*length1
 return exact_mid,exact_mid+second*length2


def reconstruct_limb(rig,local,root,translation,side,kind,midpoint,endpoint,reference=None,terminal_world=None):
 upper=side+'Upper'+kind;lower=side+'Lower'+kind;end=side+('Hand' if kind=='Arm' else 'Foot')
 pts,world=rig.fk(local);a=root@pts[upper]+translation
 ref_upper=root@world[upper] if reference is None else reference[upper]
 ref_lower=root@world[lower] if reference is None else reference[lower]
 target_mid=np.asarray(midpoint);target_end=np.asarray(endpoint)
 if np.linalg.norm(target_mid-a)<1e-6 or np.linalg.norm(target_end-target_mid)<1e-6:raise ValueError('sequence_chain_degenerate')
 upper_world=between_vectors(ref_upper@rig.offsets[lower],target_mid-a)@ref_upper
 lower_world=between_vectors(ref_lower@rig.offsets[end],target_end-target_mid)@ref_lower
 parent=rig.bones[upper]['parent'];local[upper]=(root@world[parent]).T@upper_world;local[lower]=upper_world.T@lower_world
 # Visible palm is a simple surface aligned with the forearm. No finger pose.
 local[end]=np.eye(3) if kind=='Arm' else lower_world.T@terminal_world
 return local


def measure_pose(rig,local,root,translation,geometry,floor):
 pts,world=rig.fk(local);cam={k:root@v+translation for k,v in pts.items()};uv={k:project(v).tolist() for k,v in cam.items()};contacts={}
 for s in ['left','right']:
  palm=cam[s+'Hand']+root@world[s+'Hand']@np.asarray(geometry[s]['palm_offset'])
  sole=np.array([cam[s+'Foot']+root@world[s+'Foot']@np.asarray(p) for p in geometry[s]['sole_vertices']])
  corners=np.array([cam[s+'Foot']+root@world[s+'Foot']@np.asarray(p) for p in geometry[s]['sole_corners']])
  uv[s+'Palm']=project(palm).tolist();uv[s+'Sole']=project(corners.mean(0)).tolist()
  contacts[s]={'palm':palm,'sole_center':corners.mean(0),'sole_min_height':float((sole@np.array(floor['normal'])+floor['height']).min())}
 return cam,uv,contacts,{k:matrix_quat(v).tolist() for k,v in local.items()}
