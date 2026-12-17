# SPDX-License-Identifier: GPL-3.0-only
"""Single-person, native-pixel refinements of a current 21-point hand."""
import numpy as np

from .live_hand_roi import MODEL_SIZE

TIPS = (4, 8, 12, 16, 20)
VERSION = 'recorded-single-person-fingers-combined-v1'


def palm_length(hand):
    distances = np.linalg.norm(hand[[5, 9, 13, 17]] - hand[0], axis=1)
    good = distances[np.isfinite(distances)]
    return float(np.median(good)) if good.size >= 2 else 0.0


def contour_tips(soft_bgr, hand):
    """Locate the exterior of an extended fingertip along its observed distal axis."""
    result = hand.copy()
    height, width = soft_bgr.shape[:2]
    for tip in TIPS:
        base, dip, point = hand[tip-2:tip+1]
        if not np.isfinite((base, dip, point)).all():
            continue
        segment = point - dip
        length = np.linalg.norm(segment)
        previous = dip - base
        if length < 7 or segment @ previous < .75 * length * np.linalg.norm(previous):
            continue
        axis = segment / length
        normal = np.array([-axis[1], axis[0]])
        radius = int(min(12, length * .45))
        offsets = np.arange(-radius-5, radius+6)
        probes = point + offsets[:, None, None]*axis + np.array([-2, 0, 2])[None, :, None]*normal
        pixels = np.rint(probes).astype(int)
        if (pixels < 0).any() or (pixels >= (width, height)).any():
            continue
        colors = soft_bgr[pixels[:, :, 1], pixels[:, :, 0]].astype(float)
        inner = colors[:3].mean(axis=(0, 1))
        # Require a consistent outward color transition across three parallel rays.
        contrast = np.linalg.norm(colors[4:] - colors[:-4], axis=2)
        strength = contrast.min(axis=1)
        relative = np.linalg.norm(colors[4:].mean(axis=1)-inner, axis=1)
        inside_dist = np.linalg.norm(colors[:-4].mean(axis=1)-inner, axis=1)
        centers = offsets[2:-2]
        eligible = (np.abs(centers) <= radius) & (strength >= 24) & (relative > inside_dist + 15)
        if not eligible.any():
            continue
        score = np.where(eligible, strength - .9 * np.abs(centers), -np.inf)
        # The reference landmark is just inside the visible silhouette.
        correction = np.clip(centers[score.argmax()]-2, -radius, radius)
        result[tip] = point + .8*correction*axis
    return result


def fuse_local(hand, candidate):
    """Use concurrent local landmarks where palm and proximal finger agree."""
    out = hand.copy()
    scale = palm_length(hand)
    if candidate is None or scale < 16:
        return out
    anchors = [j for j in (0, 5, 9, 13, 17) if np.isfinite(hand[j]).all()]
    if 0 not in anchors or np.linalg.norm(candidate[0]-hand[0]) > .35*scale:
        return out
    distances = np.linalg.norm(hand[anchors]-candidate[anchors], axis=1)
    if np.median(distances) > .25*scale:
        return out
    for tip in TIPS:
        pip = tip-2
        discrepancy = np.linalg.norm(candidate[pip]-hand[pip]) / scale
        if not np.isfinite(discrepancy):
            continue
        weight = .7 * np.clip(1-discrepancy/.35, 0, 1)
        for j in (tip-1, tip):
            delta = candidate[j] - hand[j]
            if np.isfinite(delta).all() and np.linalg.norm(delta) <= .65*scale:
                out[j] += weight * delta
    return out


def steady(hand, previous):
    """Damp only small wrist-relative movements between consecutive observations."""
    out = hand.copy()
    scale = palm_length(hand)
    if previous is None or scale < 10 or not np.isfinite(previous[0]).all():
        return out
    delta = previous - previous[0] + hand[0] - hand
    length = np.linalg.norm(delta, axis=1)
    valid = np.isfinite(length) & (length < .12*scale)
    gain = .45 * (1 - length[valid]/(.12*scale))
    out[valid] += delta[valid] * gain[:, None]
    return out


def softened(image):
    import cv2

    return cv2.GaussianBlur(image, (5, 5), 1.2)


def extended_tip_candidates(frame, side, width, height):
    """Recover current RTMW distal points rejected by the wrist-radius check."""
    points = frame['hands'][side]
    anchors = frame['body_anchors'].get(str(frame['person_id']), {})
    wrist_key = '9' if side == 'left' else '10'
    if any(key not in anchors for key in ('5', '6', wrist_key)):
        return {}
    if any(points[i]['final_xy'] is None or points[i]['raw_xy'] is None for i in (0, 5, 9, 17)):
        return {}
    size = np.array([width, height])
    root = np.asarray(points[0]['raw_xy'])
    body_wrist = np.asarray(anchors[wrist_key])
    palm = np.linalg.norm(np.subtract(points[9]['raw_xy'], root))
    breadth = np.linalg.norm(np.subtract(points[5]['raw_xy'], points[17]['raw_xy']))
    shoulder = np.linalg.norm(np.subtract(anchors['5'], anchors['6']))
    if breadth < 64 or palm < .4 * shoulder or np.linalg.norm(root - body_wrist) > .5 * palm:
        return {}
    competitors = [np.asarray(xy) for owner, row in frame['body_anchors'].items()
                   for key, xy in row.items() if key in ('9', '10')
                   and (owner != str(frame['person_id']) or key != wrist_key)]
    if any(np.linalg.norm(other - root) < palm for other in competitors):
        return {}
    restored = {}
    for base in (5, 9, 13, 17):
        chain = points[base:base + 4]
        if any(p['final_xy'] is None for p in chain[:2]):
            continue
        if any(p['raw_xy'] is None or p['raw_response'] is None or p['raw_response'] < .5 for p in chain):
            continue
        xy = np.asarray([p['raw_xy'] for p in chain])
        if (xy < 0).any() or (xy >= size).any():
            continue
        if any(p['final_xy'] is None and p['reason'] != 'outside_body_wrist_radius' for p in chain):
            continue
        if any(np.min(np.linalg.norm(xy - other, axis=1)) < .5 * palm for other in competitors):
            continue
        segments = np.diff(xy, axis=0)
        lengths = np.linalg.norm(segments, axis=1)
        if min(lengths) < .10 * palm or max(lengths) > .55 * palm:
            continue
        directions = segments / lengths[:, None]
        if min(np.sum(directions[:-1] * directions[1:], axis=1)) < .85:
            continue
        if np.linalg.norm(xy[-1] - root) > 2.4 * palm:
            continue
        for p in chain[2:]:
            if p['final_xy'] is None:
                restored[p['local_id']] = p['raw_xy']
    return restored


def partial_palm_crop(points, valid, size):
    """Build the crop from the current supported palm when its standard ROI is missing."""
    import cv2

    bases = [index for index in (5, 9, 13, 17) if valid[index]]
    if not valid[0] or len(bases) < 2 or sum(valid) < 6:
        return None
    up = np.mean(points[bases], axis=0) - points[0]
    length = np.linalg.norm(up)
    if length < 12:
        return None
    up /= length
    basis = np.array([[-up[1], -up[0]], [up[0], -up[1]]])
    aligned = (points[valid] - points[0]) @ basis
    low, high = aligned.min(axis=0), aligned.max(axis=0)
    side = 1.55 * max(high - low)
    center = points[0] + basis @ ((low + high) / 2)
    linear = side / MODEL_SIZE * basis
    inverse = np.column_stack((linear, center - linear @ np.full(2, MODEL_SIZE / 2)))
    return {'source_size': size, 'model_size': MODEL_SIZE, 'model_to_source': inverse,
            'source_to_model': cv2.invertAffineTransform(inverse)}
