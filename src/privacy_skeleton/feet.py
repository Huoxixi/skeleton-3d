# SPDX-License-Identifier: GPL-3.0-only
"""Current COCO-WholeBody feet: existing ankle plus big toe, small toe and heel."""
import cv2
import numpy as np
from .hands import RAW_RESPONSE_SEMANTICS, HAND_COLORS

FOOT_INDICES = {'left': (15, 17, 18, 19), 'right': (16, 20, 21, 22)}
FOOT_RESPONSE_THRESHOLD = .5
FOOT_ANKLE_EDGES = ((0, 1), (0, 2), (0, 3))
FOOT_OUTLINE_EDGES = ((1, 2), (2, 3), (3, 1))
FOOT_EDGES = FOOT_ANKLE_EDGES + FOOT_OUTLINE_EDGES


def wholebody_feet(points, responses, width, height):
    points, responses = np.asarray(points, float), np.asarray(responses, float)
    if points.shape != (133, 2) or responses.shape != (133,) or min(width, height) <= 0:
        raise ValueError('Expected COCO-WholeBody 133-point output')
    feet = {}
    for side, indices in FOOT_INDICES.items():
        xy, scores = points[list(indices)]/[width, height], responses[list(indices)]
        valid = (np.isfinite(xy).all(axis=1) & (xy > 0).all(axis=1)
                 & (xy < 1).all(axis=1) & np.isfinite(scores) & (scores >= 0))
        feet[side] = {'kpts_xy': np.where(valid[:, None], xy, 0.).tolist(),
                      'kpts_score': np.where(valid, scores, 0.).tolist(),
                      'response_semantics': RAW_RESPONSE_SEMANTICS}
    return feet


def qualified_foot(foot, width, height):
    if not isinstance(foot, dict):
        return None
    try:
        xy = np.asarray(foot.get('kpts_xy'), float)
        scores = np.asarray(foot.get('kpts_score'), float)
    except (TypeError, ValueError):
        return None
    if xy.shape != (4, 2) or scores.shape != (4,):
        return None
    valid = (np.isfinite(xy).all(axis=1) & (xy > 0).all(axis=1) & (xy < 1).all(axis=1)
             & np.isfinite(scores) & (scores >= FOOT_RESPONSE_THRESHOLD)
             & ((scores <= 1) | (foot.get('response_semantics') == RAW_RESPONSE_SEMANTICS)))
    flags = foot.get('joint_eligibility')
    if flags is not None:
        if not isinstance(flags, list) or len(flags) != 4 or any(type(v) is not bool for v in flags):
            return None
        valid &= flags
    pixels = np.rint(np.where(valid[:, None], xy, 0.)*[width, height]).astype(np.int32)
    return pixels, valid


def foot_summary(sample):
    feet = sample.get('feet', {}) if sample.get('observed', True) else {}
    if not isinstance(feet, dict):
        feet = {}
    result = {}
    for side in FOOT_INDICES:
        geometry = qualified_foot(feet.get(side), 1, 1)
        valid = np.zeros(4, bool) if geometry is None else geometry[1]
        result[side] = {'qualified_extra_points': int(valid[1:].sum()),
                        'drawn_edges': sum(bool(valid[a] and valid[b]) for a, b in FOOT_EDGES),
                        'ankle_edges': sum(bool(valid[a] and valid[b]) for a, b in FOOT_ANKLE_EDGES),
                        'outline_edges': sum(bool(valid[a] and valid[b]) for a, b in FOOT_OUTLINE_EDGES)}
    return result


def draw_feet(canvas, sample, width, height):
    feet = sample.get('feet', {})
    if not sample.get('observed', True) or not isinstance(feet, dict):
        return
    for side, color in HAND_COLORS.items():
        geometry = qualified_foot(feet.get(side), width, height)
        if geometry is None:
            continue
        points, valid = geometry
        for a, b in FOOT_EDGES:
            if valid[a] and valid[b]:
                cv2.line(canvas, tuple(points[a]), tuple(points[b]), color, 1, cv2.LINE_AA)
        for point in points[1:][valid[1:]]:
            cv2.circle(canvas, tuple(point), 1, color, -1, cv2.LINE_AA)
