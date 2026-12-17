# SPDX-License-Identifier: GPL-3.0-only
"""COCO-WholeBody hand observations and display; no temporal filling or inference."""
import cv2
import numpy as np

HAND_RESPONSE_THRESHOLD = .5
RAW_RESPONSE_SEMANTICS = 'simcc_raw_peak_mean'
HAND_SLICES = {'left': slice(91, 112), 'right': slice(112, 133)}
HAND_COLORS = {'left': (234, 206, 95), 'right': (100, 170, 255)}
# Wrist, thumb chain, four finger chains, and the observed knuckle outline.
HAND_EDGES = ((0, 1), (1, 2), (2, 3), (3, 4),
              (0, 5), (5, 6), (6, 7), (7, 8),
              (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16),
              (13, 17), (17, 18), (18, 19), (19, 20), (0, 17))


def wholebody_hands(points, responses, width, height):
    """Split the verified 133-point layout; normalized coordinates remain in memory."""
    points = np.asarray(points, dtype=float)
    responses = np.asarray(responses, dtype=float)
    if points.shape != (133, 2) or responses.shape != (133,) or min(width, height) <= 0:
        raise ValueError('Expected COCO-WholeBody 133-point output')
    result = {}
    for side, region in HAND_SLICES.items():
        xy = points[region] / [width, height]
        scores = responses[region]
        eligible = (np.isfinite(xy).all(axis=1) & (xy > 0).all(axis=1)
                    & (xy < 1).all(axis=1) & np.isfinite(scores)
                    & (scores >= 0))
        result[side] = {
            'kpts_xy': np.where(eligible[:, None], xy, 0.).tolist(),
            'kpts_score': np.where(eligible, scores, 0.).tolist(),
            'response_semantics': RAW_RESPONSE_SEMANTICS,
        }
    return result


def qualified_hand(hand, width, height):
    """Return current qualified points; a low score is not an occlusion oracle."""
    if not isinstance(hand, dict):
        return None
    try:
        xy = np.asarray(hand.get('kpts_xy'), dtype=float)
        scores = np.asarray(hand.get('kpts_score'), dtype=float)
    except (TypeError, ValueError):
        return None
    if xy.shape != (21, 2) or scores.shape != (21,):
        return None
    raw_response = hand.get('response_semantics') == RAW_RESPONSE_SEMANTICS
    valid = (np.isfinite(xy).all(axis=1) & (xy > 0).all(axis=1)
             & (xy < 1).all(axis=1) & np.isfinite(scores)
             & (scores >= HAND_RESPONSE_THRESHOLD)
             & ((scores <= 1) | raw_response))
    flags = hand.get('joint_eligibility')
    if flags is not None:
        if not isinstance(flags, list) or len(flags) != 21 or any(type(v) is not bool for v in flags):
            return None
        valid &= flags
    # Invalid coordinates are never passed to OpenCV, including NaN/Inf.
    pixels = np.rint(np.where(valid[:, None], xy, 0.) * [width, height]).astype(np.int32)
    return pixels, valid


def hand_summary(sample):
    """Counts only, suitable for diagnostic records without exporting coordinates."""
    hands = sample.get('hands', {}) if sample.get('observed', True) else {}
    if not isinstance(hands, dict):
        hands = {}
    result = {}
    for side in HAND_SLICES:
        geometry = qualified_hand(hands.get(side), 1, 1)
        valid = np.zeros(21, dtype=bool) if geometry is None else geometry[1]
        result[side] = {
            'qualified_points': int(valid.sum()),
            'drawn_edges': sum(bool(valid[a] and valid[b]) for a, b in HAND_EDGES),
        }
    return result


def draw_hands(canvas, sample, width, height):
    """Draw only current observations on the caller's neutral canvas."""
    hands = sample.get('hands', {})
    if not sample.get('observed', True) or not isinstance(hands, dict):
        return
    for side, color in HAND_COLORS.items():
        geometry = qualified_hand(hands.get(side), width, height)
        if geometry is None:
            continue
        pixels, valid = geometry
        for a, b in HAND_EDGES:
            if valid[a] and valid[b]:
                cv2.line(canvas, tuple(pixels[a]), tuple(pixels[b]), color, 1, cv2.LINE_AA)
        for point in pixels[valid]:
            cv2.circle(canvas, tuple(point), 1, color, -1, cv2.LINE_AA)
