# SPDX-License-Identifier: GPL-3.0-only
"""Numeric COCO17 cache reader and explicitly derived H36M input adapter.

REF-KNEE-INPUT-001: OpenMMLab MMPose v1.3.2 COCO conversion convention,
Apache-2.0. This independent implementation adds current dependency masks;
no temporal fill and no claim that an eye midpoint observes a head-top joint.
"""
import numpy as np

VERSION = 'coco17-current-to-h36m-eye-proxy-v1'
DIRECT = {1: 12, 2: 14, 3: 16, 4: 11, 5: 13, 6: 15, 9: 0,
          11: 5, 12: 7, 13: 9, 14: 6, 15: 8, 16: 10}


def read_native(report):
    """Preserve all raw coordinates; eligibility and usable pixels are separate."""
    samples = report['samples']
    raw = np.full((len(samples), 17, 2), np.nan)
    pixels = np.zeros_like(raw)
    valid = np.zeros((len(samples), 17), bool)
    reasons = []
    for i, sample in enumerate(samples):
        obs = sample.get('squat_observation') or {}
        points, flags = obs.get('kpts_xy', []), obs.get('joint_eligibility', [])
        if len(points) == 17:
            for j, point in enumerate(points):
                if len(point) == 2 and all(type(v) in (int, float) for v in point):
                    raw[i, j] = point
        size = np.asarray([obs.get('width', 0), obs.get('height', 0)], dtype=float)
        reason = sample.get('reason') or obs.get('reason')
        if (reason or len(points) != 17 or len(flags) != 17 or
                sample.get('track_id') is None or obs.get('track_id') != sample.get('track_id') or
                not np.isfinite(size).all() or (size <= 0).any()):
            reasons.append(reason or 'missing_or_unbound_native_input')
            continue
        valid[i] = np.array([v is True for v in flags]) & np.isfinite(raw[i]).all(axis=1) & ((raw[i] > 0) & (raw[i] < 1)).all(axis=1)
        pixels[i] = np.where(valid[i, :, None], raw[i] * size, 0.)
        reasons.append(None)
    return dict(raw_normalized=raw, pixels=pixels, valid=valid, reasons=reasons,
                eligibility_semantics='current numeric guard; not certified visibility/anatomical correctness')


def to_h36m(xy, qualified):
    """MMPose coordinate convention, with explicit per-anchor dependencies."""
    xy = np.asarray(xy, dtype=float)
    qualified = np.asarray(qualified, dtype=bool)
    if xy.ndim != 3 or xy.shape[1:] != (17, 2) or qualified.shape != xy.shape[:2]:
        raise ValueError('expected_native_COCO17_and_explicit_current_support')
    qualified = qualified & np.isfinite(xy).all(axis=-1)
    output = np.zeros_like(xy)
    support = np.zeros_like(qualified)
    provenance = ['unknown'] * 17
    for dst, src in DIRECT.items():
        support[:, dst] = qualified[:, src]
        output[:, dst] = np.where(support[:, dst, None], xy[:, src], 0.)
        provenance[dst] = f'native_COCO_{src}'
    for dst, sources in ((0, (11, 12)), (8, (5, 6)), (10, (1, 2))):
        support[:, dst] = qualified[:, sources].all(axis=1)
        output[:, dst] = np.where(support[:, dst, None], xy[:, sources, :].mean(axis=1), 0.)
        provenance[dst] = 'derived_midpoint_COCO_' + '_'.join(map(str, sources))
    support[:, 7] = support[:, 0] & support[:, 8]
    output[:, 7] = np.where(support[:, 7, None], (output[:, 0] + output[:, 8]) / 2, 0.)
    provenance[7] = 'derived_midpoint_pelvis_thorax'
    provenance[10] += '_head_proxy_NOT_observed_head_top'
    return output, support, provenance


def native_blocks(report, valid, required=tuple(range(17))):
    """Actual consecutive same-source/body/view/owner/frame-size observations."""
    result, current = [], []
    for i, sample in enumerate(report['samples']):
        good = bool(valid[i, list(required)].all())
        if current:
            previous = report['samples'][current[-1]]
            a, b = previous['squat_observation'], sample.get('squat_observation') or {}
            same = (good and sample.get('track_id') == previous.get('track_id') and
                    sample.get('view') == previous.get('view') and
                    sample['frame_id'] == previous['frame_id'] + 1 and
                    0 < sample['source_seconds'] - previous['source_seconds'] <= .2 and
                    (a.get('width'), a.get('height')) == (b.get('width'), b.get('height')))
            if not same:
                result.append(current)
                current = []
        if good:
            current.append(i)
    if current:
        result.append(current)
    return result
