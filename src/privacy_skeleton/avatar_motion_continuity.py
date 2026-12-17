# SPDX-License-Identifier: GPL-3.0-only
"""Low-cost research decoding of current rotations, never missing-pose fill.

All temporal state is discarded on missing input or a discontinuous clock.
Limits bound deviation from the *current* observation, rather than freezing a
previous pose when a large movement occurs. This is animation decoding, not a
new pose network or a claim of measured anatomical head axes.
"""
import math
import numpy as np
from .avatar_spatial import matrix_quat, quat_matrix


def rotation_distance(a, b):
    return float(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1)))


def rotation_mix(a, b, fraction):
    """Shortest geodesic, including near-pi and equivalent quaternion signs."""
    q = matrix_quat(a.T @ b)
    if q[3] < 0:
        q = -q
    sine = np.linalg.norm(q[:3])
    if sine < 1e-12:
        return a.copy()
    half = math.atan2(sine, q[3]) * fraction
    return a @ quat_matrix(np.r_[q[:3] * (math.sin(half) / sine), math.cos(half)])


def current_head_frame(joints, eligible):
    """Current bilateral eyes/ears define lateral axis; nose defines forward.

    The old nose-to-neck vector is not an anatomical up axis. Require all five
    current point qualifications; finite 3D values alone cannot grant support.
    Input axes are x-right/y-up/z-toward-camera, like canonical VRM1 motion.
    """
    if len(eligible) < 5 or not all(eligible[:5]):
        return None
    p = np.asarray(joints, float)
    if p.shape != (70, 3) or not np.isfinite(p[:5]).all():
        return None
    lateral = p[1] - p[2]
    n = np.linalg.norm(lateral)
    if n < 1e-5:
        return None
    lateral /= n
    forward = p[0] - (p[3] + p[4]) / 2
    forward -= lateral * np.dot(lateral, forward)
    if np.linalg.norm(forward) < .2 * n:
        return None
    forward /= np.linalg.norm(forward)
    upward = np.cross(forward, lateral)
    return np.column_stack([lateral, upward, forward])


def consistent_head_target(current, face):
    """A current geometric basis plus small, agreeing current face correction.

    An unaligned face estimate never replaces the current geometric basis.
    The correction tapers continuously to zero at 35 degrees; its theoretical
    maximum is under 3.6 degrees. No learned/per-clip alignment or future data.
    A face-only current observation is still usable when geometry is missing.
    """
    if current is None:
        return (None if face is None else face.copy()), 0.0
    if face is None:
        return current.copy(), 0.0
    disagreement = rotation_distance(current, face)
    ratio = disagreement / math.radians(35)
    weight = .35 * max(0., 1 - ratio * ratio) ** 2
    return rotation_mix(current, face, weight), weight


class CurrentRotationFilter:
    def __init__(self, fps, cutoff=8., speed_scale=40., max_offset_deg=3.):
        self.dt = 1. / fps
        self.cutoff = cutoff
        self.speed_scale = speed_scale
        self.limit = math.radians(max_offset_deg)
        self.state = {}

    def clear(self, key=None):
        if key is None:
            self.state.clear()
        else:
            self.state.pop(key, None)

    def step(self, key, current, seconds):
        if current is None:
            self.clear(key)
            return None
        prior = self.state.get(key)
        out = current.copy()
        if prior is not None:
            previous_time, previous_target, previous_output = prior
            dt = seconds - previous_time
            if 0 < dt <= 1.5 * self.dt:
                speed = math.degrees(rotation_distance(previous_target, current)) / dt
                cutoff = self.cutoff + speed / self.speed_scale
                alpha = dt / (dt + 1. / (2 * math.pi * cutoff))
                out = rotation_mix(previous_output, current, alpha)
                error = rotation_distance(current, out)
                if error > self.limit:
                    out = rotation_mix(current, out, self.limit / error)
        self.state[key] = (seconds, current.copy(), out.copy())
        return out

    def commit_output(self, key, output):
        """Commit the output after a caller's projection-preservation gate."""
        if key in self.state:
            seconds, target, _ = self.state[key]
            self.state[key] = (seconds, target, output.copy())
