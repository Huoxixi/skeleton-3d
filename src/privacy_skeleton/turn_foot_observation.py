# SPDX-License-Identifier: GPL-3.0-only
"""Offline lower-limb association using current samples and short image tracks.

Image tracks compare labels. They never become joints or grant visibility.
The caller owns the subject, source clock, and original observations.
"""
from copy import deepcopy
from heapq import heappop, heappush

import cv2
import numpy as np


JOINTS = {'knee': (13, 14), 'ankle': (15, 16)}
SIDES = ('left', 'right')
PARAMETERS = {
    'horizon_s': .20, 'bridge_s': .125, 'minimum_torso_px': 20.,
    'coincident_px': 2.5, 'coincident_torso_ratio': .025,
    'anchor_fit_torso': .35, 'anchor_margin_torso': .20,
    'flow_fit_torso': .28, 'flow_margin_torso': .18,
    'flow_fb_px': 2., 'flow_error_gray': 28., 'flow_texture_gray': 7.,
    'flow_window_px': 17, 'flow_pyramid_levels': 2,
}


def _points(person, hmr, width, height):
    if not person or person.get('track_id') is None:
        return None
    uv = np.asarray(person['kpts_xy']) * [width, height]
    flags = np.asarray(person['joint_eligibility'], bool)
    if not flags[[5, 6, 11, 12]].all():
        return None
    torso = float(np.linalg.norm((uv[5]+uv[6]-uv[11]-uv[12])/2))
    if torso < PARAMETERS['minimum_torso_px']:
        return None
    guess = None
    if hmr.get('status') == 'current_model_estimate':
        xyz = np.asarray(hmr['joints_3d_local']) + hmr['cam_trans']
        if np.isfinite(xyz).all() and (xyz[[11, 12, 13, 14], 2] > 0).all():
            guess = xyz[[11, 12, 13, 14], :2] / xyz[[11, 12, 13, 14], 2, None]
            guess = guess * (1.05*np.hypot(width, height)) + [width/2, height/2]
    return uv, flags, torso, guess


def _track(before, after, uv):
    """Round-trip tracking around the detector's current anatomical hypotheses."""
    window = PARAMETERS['flow_window_px']
    options = {'winSize': (window, window), 'maxLevel': PARAMETERS['flow_pyramid_levels']}
    src = uv[:, None, :].astype(np.float32)
    dst, ok, error = cv2.calcOpticalFlowPyrLK(before, after, src, None, **options)
    if dst is None:
        return None
    back, found, _ = cv2.calcOpticalFlowPyrLK(after, before, dst, None, **options)
    if back is None:
        return None
    h, w = before.shape
    good = (ok[:, 0] > 0) & (found[:, 0] > 0) & np.isfinite(dst[:, 0]).all(axis=1)
    good &= np.linalg.norm(back[:, 0]-src[:, 0], axis=1) <= PARAMETERS['flow_fb_px']
    good &= error[:, 0] <= PARAMETERS['flow_error_gray']
    for i, (x, y) in enumerate(np.rint(uv).astype(int)):
        if not 4 <= x < w-4 or not 4 <= y < h-4 or before[y-4:y+5, x-4:x+5].std() < PARAMETERS['flow_texture_gray']:
            good[i] = False
    return dst[:, 0], good


def _votes(tracked, target, torso, *, fit, margin):
    if tracked is None:
        return {}
    uv, good = tracked
    distances = np.linalg.norm(uv[:, None, :]-target[None, :, :], axis=2)
    votes = {}
    for side, d in enumerate(distances):
        choose = int(np.argmin(d))
        if good[side] and d[choose] <= torso*fit and d[1-choose]-d[choose] >= torso*margin:
            votes[side] = int(side != choose)
    return votes


def _swap_pair(person, ids):
    for field in ('kpts_xy', 'kpts_score', 'joint_eligibility'):
        a, b = ids
        person[field][a], person[field][b] = person[field][b], person[field][a]


def _hide(person, kind, side):
    person['joint_eligibility'][JOINTS[kind][side]] = False
    if kind == 'ankle':
        foot = person.get('feet', {}).get(SIDES[side])
        if foot:
            foot['joint_eligibility'] = [False]*4


def _walk_to_anchors(start, graph, anchors, times):
    """Search a bounded source-time window while preserving both label hypotheses."""
    reached = {}
    heap = [(0, start, 0)]
    visited = set()
    while heap:
        weak, i, parity = heappop(heap)
        if (i, parity) in visited:
            continue
        visited.add((i, parity))
        if i != start and i in anchors:
            reached.setdefault(parity, []).append((i, weak))
        for other, edge, supported_feet in graph.get(i, ()):
            if abs(times[other]-times[start]) <= PARAMETERS['horizon_s'] + 1e-9:
                heappush(heap, (weak + (supported_feet < 2), other, parity ^ edge))
    return reached


def associate(packets):
    """Return per-frame effective rows and audit for one contiguous recorded input.

    Packets contain (source seconds, grayscale frame, selected person, raw HMR).
    Preceding and following pixels within 200 ms may support a decision.
    """
    if not packets:
        return []
    height, width = packets[0][1].shape
    data = [_points(row, hmr, width, height) for _, _, row, hmr in packets]
    times = np.array([p[0] for p in packets])
    assert np.all(np.diff(times) > 0)
    contacts = []
    segment = -1
    previous_id = None
    # Every missing observation or clock break separates the association graph.
    step = float(np.median(np.diff(times))) if len(times) > 1 else 1.
    for i, (_, _, row, _) in enumerate(packets):
        current_id = row.get('track_id') if row else None
        if current_id is None or current_id != previous_id or (i and times[i]-times[i-1] > 1.5*step):
            segment += 1
        contacts.append(segment)
        previous_id = current_id

    graph = {kind: {} for kind in JOINTS}
    anchors = {kind: set() for kind in JOINTS}
    choices = {kind: {} for kind in JOINTS}
    near = {kind: set() for kind in JOINTS}
    for i, value in enumerate(data):
        if value is None:
            continue
        uv, flags, torso, hmr = value
        for k, (kind, ids) in enumerate(JOINTS.items()):
            idx = list(ids)
            if not flags[idx].all():
                continue
            clipped = uv[idx]
            if np.linalg.norm(clipped[0]-clipped[1]) <= max(PARAMETERS['coincident_px'], torso*PARAMETERS['coincident_torso_ratio']):
                near[kind].add(i)
                continue
            choices[kind][i] = clipped
            if hmr is not None:
                votes = _votes((hmr[k*2:k*2+2], [True, True]), clipped, torso,
                               fit=PARAMETERS['anchor_fit_torso'], margin=PARAMETERS['anchor_margin_torso'])
                if votes == {0: 0, 1: 0}:
                    anchors[kind].add(i)

    for kind, values in choices.items():
        # Nearest usable pair on each side of a hole is enough to bridge it.
        for i, j in zip(values, list(values)[1:]):
            if contacts[i] != contacts[j] or times[j]-times[i] > PARAMETERS['bridge_s'] + 1e-9:
                continue
            source, target = values[i], values[j]
            torso = min(data[i][2], data[j][2])
            forward = _votes(_track(packets[i][1], packets[j][1], source), target, torso,
                             fit=PARAMETERS['flow_fit_torso'], margin=PARAMETERS['flow_margin_torso'])
            backward = _votes(_track(packets[j][1], packets[i][1], target), source, torso,
                              fit=PARAMETERS['flow_fit_torso'], margin=PARAMETERS['flow_margin_torso'])
            parity_set = set(forward.values()) | set(backward.values())
            if len(parity_set) != 1:
                continue
            parity = parity_set.pop()
            support = len(set(forward) | {s ^ parity for s in backward})
            if support == 1 and (not forward or not backward):
                continue
            graph[kind].setdefault(i, []).append((j, parity, support))
            graph[kind].setdefault(j, []).append((i, parity, support))

    assignments = {kind: {} for kind in JOINTS}
    for kind, values in choices.items():
        for i in values:
            if i in anchors[kind]:
                assignments[kind][i] = ('native', [])
                continue
            reached = _walk_to_anchors(i, graph[kind], anchors[kind], times)
            swap = reached.get(1, [])
            if swap and not reached.get(0) and (min(w for _, w in swap) == 0 or len(swap) >= 2):
                assignments[kind][i] = ('swap', sorted(swap))
            elif reached.get(0) and not swap:
                assignments[kind][i] = ('native', sorted(reached[0]))

    def hide_coincident(i, out, kind):
        # A collapsed observation has no two independent endpoints. A single
        # label is kept only if bracketing labeled image tracks agree.
        same = []
        start = int(np.searchsorted(times, times[i]-PARAMETERS['bridge_s']))
        stop = int(np.searchsorted(times, times[i]+PARAMETERS['bridge_s'], side='right'))
        center = data[i][0][list(JOINTS[kind])].mean(axis=0)
        torso = data[i][2]
        for indices in (range(i-1, start-1, -1), range(i+1, stop)):
            for j in indices:
                if contacts[j] != contacts[i]:
                    break
                if j not in assignments[kind]:
                    continue
                uv = choices[kind][j]
                if assignments[kind][j][0] == 'swap':
                    uv = uv[::-1]
                tracked = _track(packets[j][1], packets[i][1], uv)
                if tracked is None:
                    continue
                prediction, good = tracked
                d = np.linalg.norm(prediction-center, axis=1)
                side = int(np.argmin(d))
                if not good.all() or d[side] > torso*PARAMETERS['flow_fit_torso']:
                    continue
                if d[1-side]-d[side] >= torso*PARAMETERS['flow_margin_torso']:
                    same.append((side, j))
                    break
        retained = same[0][0] if len(same) == 2 and same[0][0] == same[1][0] else None
        for side in range(2):
            if side != retained:
                _hide(out, kind, side)
        return retained, same

    result = []
    for i, (_, _, row, _) in enumerate(packets):
        out = deepcopy(row)
        audit = {'ankle': 'unchanged', 'knee': 'unchanged'}
        if i in near['ankle']:
            retained, same = hide_coincident(i, out, 'ankle')
            audit.update(ankle='coincident', retained_ankle=retained, collapse_image_anchors=same)
        elif assignments['ankle'].get(i, (None,))[0] == 'swap':
            _swap_pair(out, JOINTS['ankle'])
            if all(s in out.get('feet', {}) for s in SIDES):
                out['feet']['left'], out['feet']['right'] = out['feet']['right'], out['feet']['left']
            else:
                for side in SIDES:
                    out.get('feet', {}).pop(side, None)
            audit.update(ankle='swap', ankle_image_anchors=assignments['ankle'][i][1])

        knee = assignments['knee'].get(i, (None,))
        if audit['ankle'] != 'unchanged' and i in near['knee']:
            retained, same = hide_coincident(i, out, 'knee')
            audit.update(knee='coincident', retained_knee=retained, knee_collapse_image_anchors=same)
        elif audit['ankle'] != 'unchanged' and knee[0] == 'swap':
            _swap_pair(out, JOINTS['knee'])
            audit.update(knee='swap', knee_image_anchors=knee[1])
        elif audit['ankle'] == 'swap' and knee[0] is None:
            for side in range(2):
                _hide(out, 'knee', side)
            audit['knee'] = 'unknown_association'
        result.append((out, audit))
    return result
