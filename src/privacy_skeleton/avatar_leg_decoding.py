# SPDX-License-Identifier: GPL-3.0-only
"""Current-image leg association and a causal, axis-preserving twist convention.

This is research decoding, not a visibility estimator or recovered axial motion.
No absent joint is promoted. No frame, action or subject-specific condition exists.
"""
from __future__ import annotations
import copy
import numpy as np
from .avatar_contact import between_vectors

LEG_IDS = [13, 14, 15, 16]
SWAPPED_IDS = [14, 13, 16, 15]
PARAMETERS = {
    'swap_hmr_mean_max_torso': .40,
    'swap_hmr_improvement_torso': .30,
    'swap_mirror_improvement_torso': .15,
    'person_anchor_max_torso': .65,
    'unknown_policy': 'never promote upstream unknowns; current point-set permutation only',
    'twist_policy': 'minimum pelvis-relative axis transport; reset on missing/clock/identity',
}


def resolve_current_legs(person, mirror, hmr_xy, independent, image_size=(640, 480)):
    """Select actual current measurements only when named views corroborate.

    Native/mirror agreement vetoes correction. HMR and independent RTMO can both
    miss a high kick, so they are never sufficient to override that agreement.
    A whole-pair label swap retains the current point set and physical foot data.
    """
    out = copy.deepcopy(person)
    audit = {'pair_swapped': False, 'mirror_joints': [], 'changed': False}
    if mirror is None or hmr_xy is None:
        return out, audit
    scale = np.asarray(image_size, float)
    n = np.asarray(person['kpts_xy'], float) * scale
    m = np.asarray(mirror['kpts_xy'], float) * scale
    h = np.asarray(hmr_xy, float)[[11, 12, 13, 14]]
    flags = person['joint_eligibility']; mf = mirror['joint_eligibility']
    if not all(flags[j] for j in [5, 6, 11, 12]):
        return out, audit
    torso = float(np.linalg.norm((n[5] + n[6] - n[11] - n[12]) / 2))
    if torso < 20 or not np.isfinite(h).all():
        return out, audit
    # Association is anchored to the current already selected torso, never item 0.
    matched = []
    for p in independent:
        pf = p['joint_eligibility']; q = np.asarray(p['kpts_xy']) * scale
        if all(pf[j] for j in [5, 6, 11, 12]):
            d = float(np.mean(np.linalg.norm(q[[5, 6, 11, 12]] - n[[5, 6, 11, 12]], axis=1)))
            if d < PARAMETERS['person_anchor_max_torso'] * torso:
                matched.append((d, p, q))
    matched.sort(key=lambda t: t[0])
    if not matched or (len(matched) > 1 and matched[1][0] - matched[0][0] < .2 * torso):
        return out, audit
    _, other, q = matched[0]
    if all(flags[j] and mf[j] for j in LEG_IDS):
        native = n[LEG_IDS]; swapped = n[SWAPPED_IDS]; mirrored = m[LEG_IDS]
        hn = float(np.mean(np.linalg.norm(native - h, axis=1))) / torso
        hs = float(np.mean(np.linalg.norm(swapped - h, axis=1))) / torso
        mn = float(np.mean(np.linalg.norm(native - mirrored, axis=1))) / torso
        ms = float(np.mean(np.linalg.norm(swapped - mirrored, axis=1))) / torso
        audit['swap_costs_torso'] = {'hmr_native': hn, 'hmr_swapped': hs,
                                     'mirror_native': mn, 'mirror_swapped': ms}
        if (hs < PARAMETERS['swap_hmr_mean_max_torso']
                and hn - hs > PARAMETERS['swap_hmr_improvement_torso']
                and mn - ms > PARAMETERS['swap_mirror_improvement_torso']):
            # Both sides must already be observed; no missing-side resurrection.
            for field in ['kpts_xy', 'kpts_score', 'joint_eligibility']:
                for target, source in zip(LEG_IDS, SWAPPED_IDS):
                    out[field][target] = copy.deepcopy(person[field][source])
            if 'feet' in person:
                out['feet'] = {**copy.deepcopy(person['feet']),
                               'left': copy.deepcopy(person['feet'].get('right')),
                               'right': copy.deepcopy(person['feet'].get('left'))}
            audit.update(pair_swapped=True, changed=True)
            return out, audit
    # Do not relocate a knee merely on agreement: several current predictors can
    # collapse distinct legs onto the same visible limb under clothing/occlusion.
    # This decoder only disambiguates labels of the existing observed point set.
    return out, audit


class LocalAxisTransport:
    """Preserve a current axis in a supplied frame; carry only unmeasured twist.

    The caller uses the current pelvis for both leg segments. This permits real
    body turns without injecting a rapidly swinging thigh's twist into the calf.
    World-space transport would incorrectly pin the limb surface during a turn.
    """
    def __init__(self, fps):
        self.max_gap = 1.5 / fps
        self.state = {}

    def clear(self, key=None):
        if key is None:
            self.state.clear()
        else:
            self.state.pop(key, None)

    def step(self, key, current_local, axis, seconds, identity):
        if current_local is None:
            self.clear(key)
            return None
        rotation = np.asarray(current_local, float)
        direction = rotation @ np.asarray(axis, float)
        previous = self.state.get(key)
        if (previous is not None and previous[2] == identity
                and 0 < seconds - previous[1] <= self.max_gap):
            old = previous[0]
            rotation = between_vectors(old @ axis, direction) @ old
        self.state[key] = (rotation.copy(), seconds, identity)
        return rotation
