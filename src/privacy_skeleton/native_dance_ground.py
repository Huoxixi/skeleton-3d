# SPDX-License-Identifier: GPL-3.0-only
"""Use visible soles and synchronized hip motion as evidence for two-foot flight."""
from itertools import groupby

import numpy as np


def wide_plant_weights(feet, evidence, size, fps, *, measured_endpoints=False):
    """Qualify two separated, stationary shoes independently of which projects lower."""
    feet = np.asarray(feet, float)
    n = len(feet)
    weights = np.zeros(n)
    if n < 3:
        return weights
    joints = np.asarray([[p if p is not None else (np.nan, np.nan) for p in row]
                         for row in evidence['joints']], float)
    # Source joints are in the fitted 640x480 observation. Feet have already
    # been unwarped against the shot's background at native video resolution.
    feet = feet * min(640 / size[0], 480 / size[1])
    owners = np.asarray(evidence['owners'])
    cut = np.asarray(evidence['cuts'], bool)
    available = ((owners >= 0) & ~np.asarray(evidence['airborne'], bool)
                 & np.isfinite(feet).all(axis=(1, 2)) & np.isfinite(joints).all(axis=(1, 2)))
    ids = np.flatnonzero(available)
    if not len(ids):
        return weights
    half = max(2, round(.10 * fps))
    for run in np.split(ids, np.flatnonzero((np.diff(ids) != 1) |
                        (owners[ids[1:]] != owners[ids[:-1]]) | cut[ids[1:]]) + 1):
        if len(run) < 2 * half + 1:
            continue
        hips, knees, ankles = np.split(joints[run], 3, axis=1)
        shins = ankles - knees
        leg = np.median(np.linalg.norm(hips-knees, axis=2) + np.linalg.norm(shins, axis=2))
        if leg < 12:
            continue
        track = feet[run]
        width, rise = np.abs(track[:, 0] - track[:, 1]).T
        # A wide, slightly receding stance is compatible with two contacts.
        # A tucked shin or a shoe distinctly higher than the other is not.
        possible = ((width > .55 * leg) & (rise < .28 * width) &
                    (rise < .27 * leg) & (shins[:, :, 1].min(axis=1) > .23 * leg))
        for j in np.flatnonzero(possible):
            window = track[max(0,j-half):j+half+1]
            if len(window) < half+1 or np.max(np.linalg.norm(window-track[j], axis=2)) > .047 * leg:
                possible[j] = False
                continue
            near = track[max(0,j-round(.65*fps)):j+round(.65*fps)+1]
            # A paused swing can sit above the same foot's nearby landing.
            for side in range(2):
                same_lane = abs(near[:, side, 0] - track[j, side, 0]) < .20 * leg
                if np.quantile(near[same_lane, side, 1], .90) - track[j, side, 1] > .045 * leg:
                    possible[j] = False
                    break
        edges = np.flatnonzero(np.diff(np.r_[False, possible, False]))
        for a,b in edges.reshape(-1, 2):
            if b-a < max(4, round(.25 * fps)):
                continue
            if measured_endpoints:
                # A heel can roll around a planted forefoot. Retain contact
                # up to the departure of the measured material endpoints.
                anchor = np.median(track[a:b], axis=0)
                distance = np.linalg.norm(track - anchor, axis=2).max(axis=1)
                raised = (anchor[:, 1] - track[:, :, 1]).max(axis=1)
                near_anchor = ((distance < .065 * leg) & (raised < .035 * leg)
                               & (shins[:, :, 1].min(axis=1) > .23 * leg))
                while a > 0 and near_anchor[a-1]:
                    a -= 1
                while b < len(run) and near_anchor[b]:
                    b += 1
            edge = np.minimum(np.arange(1,b-a+1), np.arange(b-a,0,-1))
            t = np.minimum(1., edge / max(2., .13 * fps))
            weights[run[a:b]] = np.maximum(weights[run[a:b]], t*t*(3-2*t))
    return weights


def sole_plant_weights(feet, axes, camera, evidence, size, fps):
    """Check the lowest observed sole endpoint as well as the center of each shoe."""
    weights = wide_plant_weights(feet, evidence, size, fps)
    if axes is None:
        return weights
    # Feet are background-stabilized. Apply the same scale and roll to the
    # toe-minus-heel vectors. Their original center averaged two toes and one heel.
    roll = np.asarray(camera)[:, 3, None]
    dx, dy = np.moveaxis(np.asarray(axes), -1, 0)
    co, si = np.cos(roll), np.sin(roll)
    axis = np.stack((dx*co + dy*si, dy*co - dx*si), axis=-1)
    axis /= np.exp(np.asarray(camera)[:, 2, None, None])
    toe, heel = feet + axis / 3, feet - 2 * axis / 3
    lower = np.where((toe[:, :, 1] > heel[:, :, 1])[:, :, None], toe, heel)
    endpoints = wide_plant_weights(lower, evidence, size, fps, measured_endpoints=True)
    return np.maximum(weights, endpoints)


def side_on_contact(axes, camera, plant, size, fps):
    """Weight a flat outsole only where a planted shoe shows its toe-to-heel profile."""
    roll = np.asarray(camera)[:,3,None]
    dx,dy = np.moveaxis(np.asarray(axes),-1,0)
    horizontal = np.abs(dx*np.cos(roll) + dy*np.sin(roll))
    vertical = np.abs(dy*np.cos(roll) - dx*np.sin(roll))
    slope = vertical/np.maximum(1.,horizontal)
    amount = np.where(horizontal > .010*size[1], np.clip((.62-slope)/.30,0,1), 0.)
    result = np.zeros_like(amount)
    # Require the profile on neighboring frames. Smooth inside one accepted
    # stance only; a cut, lifted foot or obscured endpoints release the sole.
    edges = np.flatnonzero(np.diff(np.r_[False,plant>0,False]))
    radius = max(1,round(.065*fps))
    for a,b in edges.reshape(-1,2):
        for i in range(a,b):
            profile = np.median(amount[max(a,i-radius):min(b,i+radius+1)],axis=0)
            result[i] = np.minimum(amount[i],profile)*plant[i]
    return result


def ground_observation(subject, pose):
    if not subject or not pose or pose['anchor'] != 'hips' or not pose.get('torso'):
        return None
    feet = []
    for side in ('left', 'right'):
        foot = subject.get('feet', {}).get(side) or {}
        flags, points = foot.get('joint_eligibility', ()), foot.get('kpts_xy', ())
        if len(flags) != 4 or len(points) != 4 or not flags[3]:
            feet.append(None)
            continue
        toes = [float(points[i][1]) * 480 for i in (1, 2) if flags[i]]
        heel = float(points[3][1]) * 480
        if toes:
            toe = max(toes)
            feet.append((max(toe, heel), abs(toe - heel)))
        elif flags[0]:
            # Give an unseen pointed toe its reach before concluding
            # that a high heel and ankle leave the floor.
            feet.append((max(heel, float(points[0][1]) * 480 + .31 * pose['torso']), None))
        else:
            feet.append(None)
    return subject['track_id'], float(pose['center'][1]), float(pose['torso']), feet


def plan_support(poses, rows, fps):
    observations = [ground_observation(subject, pose) for pose, (subject, _) in zip(poses, rows, strict=True)]
    for missing, run in groupby(range(len(observations)), lambda i: observations[i] is None):
        between = list(run)
        if not missing or len(between) > max(1, round(.12 * fps)):
            continue
        first, last = between[0] - 1, between[-1] + 1
        if first >= 0 and last < len(observations) and observations[first][0] == observations[last][0]:
            for index in between:
                observations[index] = observations[first][0], np.nan, np.nan, [None, None]
    support = [{'lift_pixels': 0., 'flat': [False, False]} for _ in poses]
    radius = max(3, round(fps * .48))
    cursor = 0
    for owner, samples in groupby(observations, key=lambda item: item[0] if item else None):
        block = list(samples)
        start, cursor = cursor, cursor + len(block)
        if owner is None or len(block) < 3:
            continue
        heights = [max((foot[0] for foot in feet if foot is not None), default=np.nan)
                   for _, _, _, feet in block]
        hips = [hip for _, hip, _, _ in block]
        lift = np.zeros(len(block))
        for k, (_, hip, torso, feet) in enumerate(block):
            window = slice(max(0, k - radius), min(len(block), k + radius + 1))
            lower = heights[k]
            support[start + k]['flat'] = [
                bool(foot and foot[1] is not None and lower - foot[0] < .066 * torso and foot[1] < .15 * torso)
                for foot in feet]
            before = [v for v in heights[window.start:k] if np.isfinite(v)]
            after = [v for v in heights[k + 1:window.stop] if np.isfinite(v)]
            hip_before = [v for v in hips[window.start:k] if np.isfinite(v)]
            hip_after = [v for v in hips[k + 1:window.stop] if np.isfinite(v)]
            if min(len(before), len(after), len(hip_before), len(hip_after)) < 3 or any(foot is None for foot in feet):
                continue
            # A planted shoe moving towards the camera has a one-sided change
            # in image height. A jump needs clearance against both adjacent
            # contacts on this shot's floor.
            reference = min(float(np.quantile(before, .84)), float(np.quantile(after, .84)))
            waist_ref = min(float(np.quantile(hip_before, .80)), float(np.quantile(hip_after, .80)))
            margin = max(2.7, .043 * torso)
            both_clear = reference - lower - margin
            hip_rise = waist_ref - hip - margin
            lift[k] = max(0., min(both_clear, 1.35 * hip_rise, .42 * torso))

        # Do not snap to the floor in a one-frame occlusion inside a flight.
        for k in range(1, len(block) - 1):
            no_sole = any(foot is None for foot in block[k][3])
            if no_sole and lift[k] == 0 and min(lift[k - 1], lift[k + 1]) > 0 and not any(support[start + k]['flat']):
                lift[k] = (lift[k - 1] + lift[k + 1]) / 2

        for flying, members in groupby(range(len(lift)), lambda k: lift[k] > 0):
            span = list(members)
            if not flying or not max(3, round(.065 * fps)) <= len(span) <= round(.55 * fps):
                continue
            a, b = span[0], span[-1]
            if a == 0 or b == len(lift) - 1:
                continue
            peak = max(span, key=lift.__getitem__)
            torso = block[peak][2]
            if lift[peak] < max(3.8, .095 * torso):
                continue
            for k in span:
                if lift[k] > max(1.25, .025 * block[k][2]):
                    support[start + k] = {'lift_pixels': float(lift[k]), 'flat': [False, False]}
    return support
