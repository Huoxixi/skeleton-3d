# SPDX-License-Identifier: GPL-3.0-only
"""Source-preserving 2x display clock for the Studio skeleton, in metres."""
import numpy as np

import rig
from support_fit import _ik


def _mid_rotation(a, b):
    """Halfway along the shortest SO(3) arc, with a stable axis at pi."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = a.swapaxes(-2, -1) @ b
    skew = r - r.swapaxes(-2, -1)
    axis = skew[..., [2, 0, 1], [1, 2, 0]]
    length = np.linalg.norm(axis, axis=-1)
    trace = np.trace(r, axis1=-2, axis2=-1)
    half = .5 * np.arctan2(length, trace - 1.)
    near_pi = (length < 1.e-4) & (trace < 0.)
    if np.any(near_pi):
        q = r[near_pi]
        sym = q + q.swapaxes(-2, -1) + 2. * np.eye(3)
        direction = sym[np.arange(len(q)), np.argmax(np.diagonal(sym, axis1=1, axis2=2), axis=1)]
        reverse = np.sum(direction * axis[near_pi], axis=-1) < 0.
        axis[near_pi] = direction * np.where(reverse, -1., 1.)[:, None]
    k = rig._cross_matrix(rig._unit(axis))
    half = half[..., None, None]
    mid = a @ (np.eye(3) + np.sin(half) * k + (1. - np.cos(half)) * (k @ k))
    # Remove small drift in the float32 source without altering either key.
    x = rig._unit(mid[..., 0])
    z = rig._unit(np.cross(x, mid[..., 1]))
    return np.stack((x, np.cross(z, x), z), axis=-1)


def _boundaries(data, motion):
    valid = np.asarray(data["valid"], bool)
    n = len(valid)
    edge = valid[1:] & valid[:-1]
    evidence = (motion or {}).get("foot_evidence", {})
    for owners in (data.get("motion_owners"), evidence.get("owners")):
        if owners is not None:
            ids = np.asarray(owners)
            if ids.shape != (n,):
                raise ValueError("Identity and motion clocks differ")
            edge &= (ids[1:] == ids[:-1]) & (ids[:-1] >= 0)
    for cuts in (data.get("motion_cuts"), data.get("support_cuts"), evidence.get("cuts")):
        if cuts is not None:
            flags = np.asarray(cuts, bool)
            if flags.shape != (n,):
                raise ValueError("Cut and motion clocks differ")
            edge &= ~flags[1:]
    return edge


def _sample(data, out, left, slot):
    """Reconstruct half-frames without changing source keys or their clock."""
    right = left + 1
    def average(key):
        return (data[key][left] + data[key][right]) * .5

    rest = np.asarray(data["rest_joints"], float)
    parents = np.asarray(data["parents"])
    local = _mid_rotation(data["local_rotations"][left], data["local_rotations"][right])
    rot = np.empty_like(local)
    pos = np.empty(rot.shape[:-1])
    rot[:, 0] = local[:, 0]
    pos[:, 0] = .5 * (data["joints"][left, 0] + data["joints"][right, 0])
    active = out["active"][slot] & out["active"][slot + 1]
    out["active"][slot] = active
    # A supporting ankle uses the two observed absolute orientations. This
    # avoids twisting a fixed foot when adjacent hip and knee turns cancel.
    foot = _mid_rotation(data["rotations"][left, 7:9], data["rotations"][right, 7:9])
    for j in range(1, len(rest)):
        p = parents[j]
        rot[:, j] = rot[:, p] @ local[:, j]
        if j in (7, 8):
            keep = active[:, j - 7]
            rot[keep, j] = foot[keep, j - 7]
        pos[:, j] = pos[:, p] + rig._apply(rot[:, p], rest[j] - rest[p])

    shift = .5 * (out["shift"][slot - 1] + out["shift"][slot + 1])
    floor = shift[:, 1]
    _, heel, toe, _ = rig._sole(data, rot, pos)
    h, t = average("heels"), average("toes")
    delta = (h + t - heel - toe) * .5
    base = np.minimum(heel[..., 1], toe[..., 1])
    # Only continuously supported soles are anchored. Swinging feet and
    # heel lifts keep their motion, except for actual floor penetration.
    delta *= active[..., None]
    level = np.where(active, np.minimum(h[..., 1], t[..., 1]), base)
    delta[..., 1] = np.maximum(floor[:, None], level) - base
    ankle = pos[:, 7:9].copy()
    desired = ankle + delta
    reach = (np.linalg.norm(rest[4:6] - rest[1:3], axis=1)
             + np.linalg.norm(rest[7:9] - rest[4:6], axis=1))
    target = desired - pos[:, 1:3]
    vertical = np.sqrt(np.maximum(0., reach**2 - (target[..., [0, 2]]**2).sum(axis=2)))
    lower = np.clip((-target[..., 1] - vertical).max(axis=1), 0., .025)
    pos[..., 1] -= lower[:, None]
    _ik(data, rot, pos, desired - pos[:, 1:3], rig._swing)
    ground, heel, toe, _ = rig._sole(data, rot, pos)
    raise_by = np.maximum(0., floor - ground)
    pos[..., 1] += raise_by[:, None]
    heel[..., 1] += raise_by[:, None]
    toe[..., 1] += raise_by[:, None]
    if "hand_clearance_shift" in data:
        # A curved hand path may clip the thigh between two clear keys.
        # Recheck the interpolated skin after leg IK, limiting the correction
        # to the clearance band. Leave weight-bearing wrists exactly in place.
        from hand_clearance import _mesh_clearance
        offset = average("hand_clearance_shift")
        raised = pos[:, 20:22, 1] - pos[:, 7:9, 1].min(1)[:, None] > .26
        _mesh_clearance(data, rot, pos, raised, offset, step_limit=.004)
        out["hand_clearance_shift"][slot] = offset
    local[:, 1:] = rot[:, parents[1:]].swapaxes(-1, -2) @ rot[:, 1:]
    out["rotations"][slot] = rot
    out["local_rotations"][slot] = local
    out["joints"][slot] = pos
    out["shift"][slot] = shift
    out["heels"][slot] = heel
    out["toes"][slot] = toe


def double_rate(data, motion, start=0, end=None):
    """Return a Stage-compatible 2x view of [start,end). Never mutate data.

    Even samples preserve original rig and skin inputs exactly. At a cut,
    missing pose, owner transition or clip end the second exposure holds
    the first. Observation masks remain on the source clock via source_index.
    """
    n = len(data["valid"])
    end = n if end is None else int(end)
    start = int(start)
    if not 0 <= start < end <= n:
        raise ValueError("Invalid source frame interval")
    fps = float(motion["fps"])
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid source frame rate")
    ids = np.repeat(np.arange(start, end), 2)
    out = dict(data, source_index=ids, sample_fps=2. * fps,
               interpolated=np.zeros(len(ids), bool))
    static = {"names", "parents", "rest_joints", "rest_vertices", "faces",
              "skin_indices", "skin_weights", "sole_regions"}
    for key, value in data.items():
        if key not in static and isinstance(value, np.ndarray) and value.ndim and len(value) == n:
            out[key] = value[ids]
    if "shift" not in out:
        out["shift"] = np.zeros((len(ids), 3), np.float32)
    if "active" not in out:
        out["active"] = np.zeros((len(ids), 2), bool)
    out["interpolated"][1:-1:2] = _boundaries(data, motion)[start:end-1]
    slots = np.flatnonzero(out["interpolated"])
    for i in range(0, len(slots), 128):
        batch = slots[i:i+128]
        _sample(data, out, ids[batch], batch)
        if 'portrait_channels' in data:
            src = data['portrait_channels']
            out['portrait_channels'][batch] = .5*(src[ids[batch]]+src[ids[batch]+1])
    # Skin lazily, not as a frame-by-vertex video buffer. Keep the original
    # pre-translation coordinates to avoid rounding the source frames twice.
    positions = out["joints"] - out["shift"][:, None]
    if hasattr(data.get("vertices"), "_positions"):
        keep = ~out["interpolated"]
        positions[keep] = data["vertices"]._positions[ids[keep]]
    out["vertices"] = rig._Skin(out, out["rotations"], positions)
    if "motion_cuts" in out:
        out["motion_cuts"][1::2] = False
    return out
