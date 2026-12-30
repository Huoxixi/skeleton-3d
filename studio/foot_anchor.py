# SPDX-License-Identifier: GPL-3.0-only
"""Planar sole anchoring, adapted from scripts/native_anon_plant_anchor.py.

Use a single whole-body trajectory plus independent leg IK. All calculations
are in the Studio Y-up frame. Foot and toe world rotations remain unchanged.
"""
import numpy as np

from support_fit import _ik, _runs


def stationary(solved, fps):
    """Reject travelling or pivoting feet, even if the upstream pose was flat."""
    scale = solved['metres_per_pixel']
    heel, toe = solved['source_heel'], solved['source_toe']
    valid = solved['sole_observed'] & (scale[:, None] > 0.)
    adjacent = valid[1:] & valid[:-1] & ~solved['support_cuts'][1:, None]
    distance = np.maximum(*(np.linalg.norm(np.diff(p, axis=0), axis=2)
                            for p in (heel, toe))) * scale[1:, None]
    # A few pixels of keypoint uncertainty are present even on a static shoe.
    moving = adjacent & (distance > (.010 + .018 * 30. / fps))
    # When the endpoints project almost on top of one another a quick
    # pivot can have very small linear displacement in the image.
    short = np.linalg.norm(heel - toe, axis=2) * scale[:, None] < .045
    forward = solved['rotations'][:, 7:9, :, 2]
    turn = np.linalg.norm(np.diff(forward, axis=0), axis=2)
    still_ends = solved['plant_evidence'][1:] & solved['plant_evidence'][:-1]
    moving |= adjacent & (short[1:] | short[:-1] | ~still_ends) & (turn > .15 * 30. / fps)
    still = valid.copy()
    still[1:] &= ~moving
    still[:-1] &= ~moving
    return still


def _path(steps, occupied, cuts):
    """Least squares root offset. Penalize step errors much more in stance.

    The normal equations are tridiagonal. A zero edge weight breaks both
    the forward and backward recurrences at a cut or a missing person.
    """
    weight = np.where(occupied, 45., 2.)
    weight[0] = 0.
    weight[cuts] = 0.
    diag = np.where(occupied, .08, .50) + weight + np.r_[weight[1:], 0.]
    upper = -weight[1:]
    rhs = weight[:, None] * steps
    rhs[:-1] -= weight[1:, None] * steps[1:]
    for i in range(1, len(weight)):
        f = upper[i-1] / diag[i-1]
        diag[i] -= f * upper[i-1]
        rhs[i] -= f * rhs[i-1]
    rhs[-1] /= diag[-1]
    for i in range(len(weight)-2, -1, -1):
        rhs[i] = (rhs[i] - upper[i] * rhs[i+1]) / diag[i]
    return rhs


def _disc(x, radius):
    norm = np.linalg.norm(x, axis=-1)
    return x * np.minimum(1., radius / np.maximum(norm, 1.e-10))[..., None]


def correct(solved, active, fps, floor, weight, airborne):
    from rig import _Skin, _swing
    center = (solved['heels'] + solved['toes'])[:, :, [0, 2]] * .5
    cuts = solved['support_cuts'].copy()
    valid = solved['valid']
    cuts[1:] |= ~valid[:-1] | ~valid[1:]
    planted = active & stationary(solved, fps)
    for side in (0, 1):
        for gap in _runs(solved['support_bridge'][:, side], cuts):
            a, b = gap[0] - 1, gap[-1] + 1
            if a >= 0 and b < len(active) and planted[a, side] and planted[b, side]:
                planted[gap, side] = True
    # First cancel shared velocity using the same material patches on each
    # side. No averaging of different shoes at a switch of support.
    common = planted[1:] & planted[:-1] & ~cuts[1:, None]
    steps = np.zeros((len(active), 2))
    steps[1:] = (-np.where(common[..., None], np.diff(center, axis=0), 0.).sum(1)
                 / np.maximum(1, common.sum(1))[:, None])
    steps = _disc(steps, .15)
    root = _path(steps, np.r_[False, common.any(1)], cuts)
    # Keep one material centre per quiet interval, including periods in
    # which the other leg is swinging. A distant anchor would drag a real
    # step back to an old footprint. Only request local, bounded corrections.
    desired = np.zeros_like(center, dtype=float)
    for side in (0, 1):
        for run in _runs(planted[:, side], cuts):
            if len(run) < 2:
                continue
            xy = center[run, side] + root[run]
            desired[run, side] = _disc(np.median(xy, axis=0) - xy, .10)
    rest = solved['rest_joints']
    joints = solved['joints'].copy()
    rot = solved['rotations'].copy()
    target = joints[:, 7:9] - joints[:, 1:3]
    old = target[:, :, [0, 2]].astype(float)
    upper = np.linalg.norm(rest[4:6] - rest[1:3], axis=-1).astype(float)
    lower = np.linalg.norm(rest[7:9] - rest[4:6], axis=-1).astype(float)
    # A fully straight leg has a singular IK solution. Preserve flexion
    # when the observed knee was already bent at the edge of a footprint.
    distance = np.maximum(1.e-6, np.linalg.norm(target, axis=2))
    along = (upper**2 - lower**2 + distance**2) / (2 * distance)
    bend = np.sqrt(np.maximum(0., upper**2 - along**2))
    retained = np.maximum(0., bend - .025)
    reach = np.sqrt(upper**2 - retained**2) + np.sqrt(lower**2 - retained**2)
    # At fixed pelvis and ankle heights, horizontal reach is a disc. Move
    # the common root to share unreachable residuals before clipping either
    # leg. Never trade sole penetration for a smaller horizontal error.
    radius = np.sqrt(np.maximum((old**2).sum(-1), reach**2 - target[:, :, 1]**2))
    bent = np.minimum(np.minimum(upper, lower), bend + .045)
    shortest = np.sqrt(upper**2 - bent**2) + np.sqrt(lower**2 - bent**2)
    minimum = np.sqrt(np.maximum(0., np.minimum((old**2).sum(-1), shortest**2 - target[:, :, 1]**2)))

    def project(vector):
        norm = np.maximum(np.linalg.norm(vector, axis=-1), 1.e-10)
        return vector * (np.clip(norm, minimum, radius) / norm)[..., None]

    # Prefer a shared root correction. Diffuse a reach correction into
    # neighbouring frames before projecting each foot again. Otherwise a
    # switch to one-foot support can push the pelvis back in one frame.
    extra = desired.sum(1) / np.maximum(1, planted.sum(1))[:, None]
    joined = valid[1:] & valid[:-1] & ~cuts[1:]
    count = np.maximum(1, planted.sum(1))[:, None]
    for _ in range(min(10, max(2, round(.13 * fps)))):
        gradient = np.diff(root + extra, axis=0) * (.43 * joined[:, None])
        extra[:-1] += gradient
        extra[1:] -= gradient
        for _ in range(8):
            vector = old + desired - extra[:, None]
            excess = (vector - project(vector)) * planted[..., None]
            extra += excess.sum(1) / count
    correction = project(old + desired - extra[:, None]) - old
    correction *= planted[..., None]
    # Release the *offset*, not the target. Ankle travel immediately follows
    # the incoming swing and no elevated shoe is pinned to the floor.
    near_floor = np.minimum(solved['heels'][:, :, 1], solved['toes'][:, :, 1]) < .065
    allow = near_floor & solved['sole_observed'] & ~airborne[:, None]
    span = max(2, round(.13 * fps))
    for side in (0, 1):
        for run in _runs(allow[:, side] & ~planted[:, side], cuts):
            a, b = run[0] - 1, run[-1] + 1
            left = a >= 0 and not cuts[a+1] and planted[a, side]
            right = b < len(active) and not cuts[b] and planted[b, side]
            if left:
                curve = np.maximum(0., 1. - (run - a) / min(b - a, span))
                correction[run, side] += curve[:, None] * correction[a, side]
            if right:
                curve = np.maximum(0., 1. - (b - run) / min(b - a, span))
                correction[run, side] += curve[:, None] * correction[b, side]
    correction = project(old + correction) - old
    target[:, :, [0, 2]] += correction * weight
    _ik(solved, rot, joints, target, _swing)
    shift = np.zeros((len(active), 3), np.float32)
    shift[:, [0, 2]] = (root + extra) * weight
    shift[:, 1] = floor
    if 'camera_pitch_delta' in solved and weight == 1.:
        from pose_continuity import balance, vertical_path, settle_depth, stance_extension, strike, rejoin
        # Keep an angular edit to a finger from shifting the pelvis via
        # the hand-to-knee proximity guard.
        if 'pre_turn_fingers' in solved:
            joints[:,22:] = solved['pre_turn_fingers']
        balance(solved, joints, rot, shift, planted, cuts, airborne, fps)
        vertical_path(solved, joints, rot, shift, cuts, fps)
        settle_depth(solved, joints, rot, shift, active, cuts, fps)
        stance_extension(solved, joints, rot, shift, active, cuts, fps)
        joints[:,22:] = solved['joints'][:,22:]
        strike(solved, joints, rot, shift, active, cuts, fps)
        rejoin(solved, joints, rot, shift, active, cuts, fps)
    parents = solved['parents']
    local = solved['local_rotations'].copy()
    for j in (1, 2, 4, 5, 7, 8):
        local[:, j] = rot[:, parents[j]].swapaxes(-1, -2) @ rot[:, j]
    # Studio soles are skinned entirely to the ankle and toe. The IK moved
    # both by the same translation with their world orientations untouched.
    sole_delta = joints[:, 7:9] - solved['joints'][:, 7:9] + shift[:, None]
    return dict(solved, active=active, shift=shift, joints=joints + shift[:, None],
                rotations=rot, local_rotations=local, vertices=_Skin(solved, rot, joints),
                heels=solved['heels'] + sole_delta, toes=solved['toes'] + sole_delta)
