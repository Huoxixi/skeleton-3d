# SPDX-License-Identifier: GPL-3.0-only
"""Evidence-gated optical finger tracks and native palm-local animation."""
from itertools import groupby

import cv2
import numpy as np

from .turn_foot_observation import _track


SIDES = ('left', 'right')
ANCHORS = (0, 5, 9, 13, 17)
TIPS = (4, 8, 12, 16, 20)
SEGMENTS = [base + offset for base in (1, 5, 9, 13, 17) for offset in (0, 1, 2)]
VERSION = 'native-palm-track-v1'


def pixel_hands(rows, info, size):
    crop = np.asarray(info['crop'])
    scale = np.asarray(size) / crop[2:]
    points = np.full((len(rows), 2, 21, 2), np.nan)
    owners = [None] * len(rows)
    for i, (subject, _) in enumerate(rows):
        if not subject or not subject.get('observed', True):
            continue
        owners[i] = subject['track_id']
        wrists = (np.asarray(subject['kpts_xy'][9:11]) * [640, 480] - crop[:2]) * scale
        for j, side in enumerate(SIDES):
            hand = subject.get('hands', {}).get(side)
            if not hand or not subject['joint_eligibility'][9+j] or not hand['joint_eligibility'][0]:
                continue
            xy = (np.asarray(hand['kpts_xy']) * [640, 480] - crop[:2]) * scale
            valid = np.asarray(hand['joint_eligibility'], dtype=bool)
            anchors = np.asarray(ANCHORS[1:])[valid[list(ANCHORS[1:])]]
            if len(anchors) < 2:
                continue
            palm = np.median(np.linalg.norm(xy[anchors] - xy[0], axis=1))
            wrist_error = np.linalg.norm(xy[0] - wrists[j])
            other_error = np.linalg.norm(xy[0] - wrists[1-j])
            if palm < 8 or wrist_error > .55 * palm:
                continue
            if subject['joint_eligibility'][10-j] and other_error - wrist_error < .26 * palm:
                continue
            points[i, j, valid] = xy[valid]
    return points, owners


def track_pair(previous, current, a, b):
    result = np.full_like(a, np.nan)
    for side in range(len(a)):
        src, dst = a[side], b[side]
        known = np.flatnonzero(np.isfinite(src).all(axis=1))
        overlap = np.isfinite(dst).all(axis=1)
        if len(known) < 5 or overlap.sum() < 5:
            continue
        bounds = np.vstack((src[known], dst[overlap]))
        lower = np.maximum(np.floor(bounds.min(axis=0)).astype(int) - 32, 0)
        upper = np.minimum(np.ceil(bounds.max(axis=0)).astype(int) + 33, previous.shape[::-1])
        if min(upper - lower) < 19 or max(upper - lower) > 350:
            continue
        x, y = lower
        w, h = upper
        tracked = _track(previous[y:h, x:w], current[y:h, x:w], src[known] - lower)
        if tracked is not None:
            xy, reliable = tracked
            result[side, known[reliable]] = xy[reliable] + lower
    return result


def refine_tracks(images, points, owners, cuts=()):
    """Replace a visible isolated miss only with two independently tracked endpoints."""
    forward = np.full_like(points, np.nan)
    backward = np.full_like(points, np.nan)
    cuts = set(cuts)
    previous = None
    for i, image in images:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if previous is not None and i not in cuts and owners[i] is not None and owners[i-1] == owners[i]:
            # Skip hard cuts even when a caller has no supplied shot list.
            sample = cv2.resize(gray, (32, 32))
            prior = cv2.resize(previous, (32, 32))
            if cv2.absdiff(sample, prior).mean() < 28:
                forward[i] = track_pair(previous, gray, points[i-1], points[i])
                backward[i-1] = track_pair(gray, previous, points[i], points[i-1])
        previous = gray
    corrected = points.copy()
    corroborated = np.full_like(points, np.nan)
    for i in range(1, len(points)-1):
        for side in range(2):
            p, a, b = points[i, side], forward[i, side], backward[i, side]
            size = valid_palm_size(p)
            if size < 10:
                continue
            if np.any(np.linalg.norm(points[i-1:i+2, side, 0] - points[i-1:i+2, 1-side, 0], axis=1) < .8 * size):
                continue
            middle = (a+b)*.5
            good = np.linalg.norm(a-b, axis=1) <= max(1.6, .12 * size)
            stable_palm = good[list(ANCHORS)] & (np.linalg.norm(middle[list(ANCHORS)]-p[list(ANCHORS)], axis=1) < .22 * size)
            if not stable_palm[0] or stable_palm.sum() < 3:
                continue
            for k in TIPS:
                if not good[k] or not good[k-1] or np.linalg.norm(middle[k-1] - p[k-1]) > .22 * size:
                    continue
                if not np.isfinite(p[k-1]).all():
                    continue
                other = [j for j in TIPS if j!=k]
                distances = np.linalg.norm(points[[i-1, i+1],side,k,None]-points[[i-1, i+1],side][:,other],axis=-1)
                if not np.isfinite(distances).any() or np.nanmin(distances) < max(2.6, .14 * size):
                    continue
                distance = np.linalg.norm(middle[k] - p[k-1])
                if not .055 * size <= distance <= .55 * size:
                    continue
                corroborated[i, side, k] = middle[k]
                error = np.linalg.norm(p[k] - middle[k])
                if not np.isfinite(error) or max(2.2, .15 * size) < error < .55 * size:
                    corrected[i, side, k] = middle[k]
    return corrected, corroborated


def valid_palm_size(points):
    lengths = np.linalg.norm(points[list(ANCHORS[1:])] - points[0], axis=1)
    return float(np.nanmedian(lengths)) if np.isfinite(lengths).sum() >= 2 else 0.


def unit(vector):
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 1e-7 else np.full_like(vector, np.nan)


def hand_shape(hand, optical):
    if not hand or len(hand.get('points', ())) != 21:
        return None
    world = np.asarray([xyz if xyz is not None else (np.nan, np.nan, np.nan) for xyz in hand['points']])
    # Blender camera-space axes, matching the native armature convention.
    world = world[:, [0, 2, 1]] * [1, 1, -1]
    anchors = np.flatnonzero(np.isfinite(world).all(axis=1) & np.isin(np.arange(21), hand['palm']))
    if not np.isfinite(world[0]).all() or len(anchors) < 3 or not {5,17} <= set(anchors):
        return None
    across = unit(world[5] - world[17])
    forward = world[anchors].mean(axis=0)-world[0]
    along = unit(forward - np.dot(forward, across) * across)
    if not np.isfinite(along).all() or not np.isfinite(across).all():
        return None
    basis = np.column_stack((across, along, np.cross(across, along)))
    size = valid_palm_size(optical)
    ratios = np.linalg.norm(world[anchors,:][:,[0,2]] - world[0,[0,2]], axis=1) / np.maximum(
        np.linalg.norm(optical[anchors] - optical[0], axis=1), .1)
    pixel_to_world = np.nanmedian(ratios) if size and np.isfinite(ratios).any() else np.nan
    data = {}
    for k in SEGMENTS:
        v = world[k+1] - world[k]
        if not np.isfinite(v).all() or np.linalg.norm(v) < .002:
            continue
        # The image can constrain the direction in its plane. Preserve the
        # landmark model's depth, and reject a conflicting or foreshortened ray.
        screen = (optical[k+1]-optical[k])*[1,-1]
        if np.isfinite(screen).all() and np.isfinite(pixel_to_world) and np.linalg.norm(screen) >= .055*size:
            measured = screen * pixel_to_world
            projected = v[[0,2]]
            if np.dot(unit(projected), unit(measured)) > .50:
                v[[0,2]] = .55*projected + .45*measured
        data[k] = unit(basis.T @ v)
    return basis, data


def limit_vector(previous, current, angle):
    dot = np.clip(np.dot(previous,current),-1,1)
    difference = np.arccos(dot)
    if difference <= angle:
        return current
    tangent = unit(current - dot * previous)
    if not np.isfinite(tangent).all():
        return previous
    return np.cos(angle)*previous + np.sin(angle)*tangent


def prepare_motion(poses, owners, optical, fps):
    """Give each finger its own observed, bridged, or releasing pose state."""
    output = [{} for _ in poses]
    shapes = [[hand_shape((p or {}).get('hands', {}).get(side), optical[i,j]) for j, side in enumerate(SIDES)]
              for i,p in enumerate(poses)]
    max_gap = max(1, round(.17*fps))
    release = max(2, round(.27*fps))
    for owner, members in groupby(range(len(poses)), key=owners.__getitem__):
        indices = list(members)
        if owner is None:
            continue
        for j, side in enumerate(SIDES):
            last_basis = None
            basis_index = -2*len(poses)-20
            filtered = {}
            last = {}
            for index in indices:
                shape = shapes[index][j]
                optical_now = optical[index,j]
                if shape is not None:
                    last_basis, targets = shape
                    basis_index = index
                else:
                    targets = {}
                size = valid_palm_size(optical_now)
                fingers = {}
                for k in SEGMENTS:
                    value = targets.get(k)
                    if value is not None:
                        previous = filtered.get(k)
                        if previous is not None and index > indices[0] and size:
                            motion = (optical_now[k+1]-optical_now[k]) - (optical[index-1,j,k+1]-optical[index-1,j,k])
                            if np.isfinite(motion).all():
                                speed = np.linalg.norm(motion)/size
                                angle = min(1.45, (.18 + 4.5*speed)*30/fps)
                                value = limit_vector(previous, value, angle)
                            elif index-last[k] <= max_gap+release:
                                value = limit_vector(previous, value, .33*30/fps)
                        filtered[k], last[k] = value, index
                    age = index-last.get(k,-2*len(poses)-20)
                    if age <= max_gap+release:
                        weight = max(0., 1-max(0,age-max_gap)/release)
                        fingers[k] = (filtered[k].round(5).tolist(), round(weight,4))
                age = index-basis_index
                if fingers and last_basis is not None:
                    output[index][side] = {
                        'basis': last_basis.round(6).tolist(),
                        'wrist_weight': round(max(0.,1-max(0,age-max_gap)/release),4),
                        'directions': fingers,
                    }
    return output


def projection_weights(before, after, optical, owners):
    """Protect already accurate seen fingertips when selecting a motion candidate.

    Both projections are actual mesh-tip vectors in image pixels, in the
    same camera. Optical coordinates are source pixels, not scoring labels.
    """
    reference = optical[:, :, 4::4] - optical[:, :, :1]

    def angles(vectors):
        dot = np.sum(vectors * reference, axis=-1)
        norm = np.linalg.norm(vectors, axis=-1) * np.linalg.norm(reference, axis=-1)
        return np.degrees(np.arccos(np.clip(dot / np.maximum(norm, 1e-10), -1, 1)))

    old, new = angles(before), angles(after)
    weights = np.ones((len(optical), len(SIDES)))
    for i, slot in enumerate(optical):
        for j, hand in enumerate(slot):
            palm_size = valid_palm_size(hand)
            known = np.isfinite(old[i, j]) & (np.linalg.norm(reference[i, j], axis=1) >= max(6., .31*palm_size))
            if palm_size < 13 or known.sum() < 3:
                continue
            accurate = known & (old[i, j] < 21)
            if accurate.sum() >= 2:
                harm = float(np.quantile((new[i, j] - old[i, j])[accurate], .75))
                weights[i, j] = np.clip(1. - max(0., harm - 2.5)/8., 0., 1.)

    for direction in (1, -1):
        indices = range(1, len(weights)) if direction == 1 else range(len(weights)-2, -1, -1)
        for i in indices:
            previous = i - direction
            if owners[i] is not None and owners[i] == owners[previous]:
                weights[i] = np.minimum(weights[i], weights[previous] + .38)
    return weights
