# SPDX-License-Identifier: GPL-3.0-only
"""Robust offline trajectory estimates for a continuous tracked subject."""

import numpy as np


def _solve_acceleration(values, weight, penalty):
    """Solve independent pentadiagonal systems with a shared frame clock."""
    diagonal = weight.copy()
    diagonal[:-2] += penalty
    diagonal[1:-1] += 4 * penalty
    diagonal[2:] += penalty
    one = np.zeros_like(diagonal)
    two = np.zeros_like(diagonal)
    one[1:-1] -= 2 * penalty
    one[2:] -= 2 * penalty
    two[2:] = penalty

    pivot = np.zeros_like(diagonal)
    below_one = np.zeros_like(diagonal)
    below_two = np.zeros_like(diagonal)
    forward = values * weight[..., None]
    for frame in range(len(values)):
        if frame >= 2:
            below_two[frame] = two[frame] / pivot[frame - 2]
            forward[frame] -= below_two[frame, :, None] * forward[frame - 2]
        if frame:
            below_one[frame] = (one[frame] - below_two[frame] * below_one[frame - 1]) / pivot[frame - 1]
            forward[frame] -= below_one[frame, :, None] * forward[frame - 1]
        pivot[frame] = np.sqrt(diagonal[frame] - below_one[frame] ** 2 - below_two[frame] ** 2)
        forward[frame] /= pivot[frame, :, None]

    for frame in range(len(values) - 1, -1, -1):
        if frame + 2 < len(values):
            forward[frame] -= below_two[frame + 2, :, None] * forward[frame + 2]
        if frame + 1 < len(values):
            forward[frame] -= below_one[frame + 1, :, None] * forward[frame + 1]
        forward[frame] /= pivot[frame, :, None]
    return forward


def _motion_strength(values):
    """Estimate sustained image or pose motion across each three-frame interval."""
    if len(values) < 5:
        return np.linalg.norm(values[2:] - values[:-2], axis=2) / 2
    padded = np.pad(values, ((1, 1), (0, 0), (0, 0)), mode='edge')
    outer = np.linalg.norm(padded[4:] - padded[:-4], axis=2) / 4
    return outer


def stabilize_sequence(values, weights, *, penalty, residual_limit, motion_scale, max_shift=None):
    """Reconcile measurements over one uninterrupted segment at native cadence."""
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if len(values) < 5:
        return values.copy()
    if values.ndim != 3 or weights.shape != values.shape[:2] or not np.isfinite(values).all():
        raise ValueError('trajectory shape or values are invalid')
    strength = penalty / (1 + (_motion_strength(values) / motion_scale) ** 2)
    weight_floor = np.maximum(weights, .002)
    weight_floor[[0, -1]] *= 6
    effective = weight_floor
    for _ in range(4):
        estimate = _solve_acceleration(values, effective, strength)
        error = np.linalg.norm(estimate - values, axis=2)
        effective = weight_floor * np.minimum(1, residual_limit / np.maximum(error, 1e-8))

    if max_shift is not None:
        delta = estimate - values
        ratio = np.minimum(1, max_shift / np.maximum(np.linalg.norm(delta, axis=2), 1e-8))
        estimate = values + ratio[..., None] * delta
    estimate[[0, -1]] = values[[0, -1]]
    return estimate


def wrist_crossing_weights(points, scores, eligible):
    """Lower the weight of a collapsed wrist pair when only one track diverges."""
    weights = np.ones(points.shape[:2], dtype=np.float64)
    for frame in range(1, len(points) - 1):
        if not np.all(eligible[frame - 1:frame + 2, 9:11]):
            continue
        before, now, after = points[frame - 1:frame + 2, 9:11]
        if np.linalg.norm(now[0] - now[1]) >= .055:
            continue
        if min(np.linalg.norm(before[0] - before[1]), np.linalg.norm(after[0] - after[1])) <= .12:
            continue
        offset = np.linalg.norm(now - (before + after) / 2, axis=1)
        suspect = int(np.argmax(offset))
        stable = 1 - suspect
        if offset[suspect] > .11 and offset[stable] < .045 and scores[frame, 9 + suspect] < .9 * scores[frame, 9 + stable]:
            weights[frame, 9 + suspect] = .04
    return weights
