# SPDX-License-Identifier: GPL-3.0-only
"""Fixed-length two-link corrections for contact; keep distal orientation in world space."""
import numpy as np
from mathutils import Quaternion, Vector


def rotation_between(a, b):
    return Vector(a).rotation_difference(Vector(b)).normalized()


def world_bones(rig, names):
    data = []
    for name in names:
        bone = rig.pose.bones[name]
        world = rig.matrix_world @ bone.matrix
        data.append((np.asarray(world.translation), world.to_quaternion(), bone.rotation_quaternion.copy()))
    return data


def two_link(positions, goal):
    a, b, c = positions
    first = np.linalg.norm(b-a)
    second = np.linalg.norm(c-b)
    aim = goal-a
    distance = np.linalg.norm(aim)
    if min(first, second, distance) < 1e-7:
        return Quaternion(), Quaternion(), c
    direction = aim / distance
    distance = np.clip(distance, abs(first-second)+1e-7, first+second-1e-7)
    end = a+distance*direction
    across = b-a-np.dot(b-a, direction)*direction
    if np.linalg.norm(across)<1e-6:
        across = np.cross(direction, np.eye(3)[np.argmin(np.abs(direction))])
    along = (first*first-second*second+distance*distance)/(2*distance)
    joint = a+along*direction+np.sqrt(max(0., first*first-along*along))*across/np.linalg.norm(across)
    return rotation_between(b-a,joint-a), rotation_between(c-b,end-joint), end


def apply_deltas(rig, names, source, deltas, frame):
    parent = Quaternion()
    for name, (_, world, old), delta in zip(names,source,deltas):
        q = (old @ world.inverted() @ parent.inverted() @ delta @ world).normalized()
        if q.dot(old)<0:
            q.negate()
        bone = rig.pose.bones[name]
        bone.rotation_quaternion=q
        bone.keyframe_insert('rotation_quaternion',frame=frame,group=name)
        parent=delta
