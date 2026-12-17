# SPDX-License-Identifier: GPL-3.0-only
"""Read-only 2D observation bridge for the isolated avatar research viewer.

This is presentation, not 3D measurement or pose completion. No inference,
camera, source image cache, subject substitution or upstream coordinate edits.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import statistics

SCHEMA = 'avatar-motion-v1'
VERSION = 'avatar-planar-observed-v1'
BODY_NAMES = ('nose', 'leftEye', 'rightEye', 'leftEar', 'rightEar',
              'leftShoulder', 'rightShoulder', 'leftElbow', 'rightElbow',
              'leftWrist', 'rightWrist', 'leftHip', 'rightHip', 'leftKnee',
              'rightKnee', 'leftAnkle', 'rightAnkle')
CHAINS = {'leftUpperArm': (5, 7), 'leftLowerArm': (7, 9),
          'rightUpperArm': (6, 8), 'rightLowerArm': (8, 10),
          'leftUpperLeg': (11, 13), 'leftLowerLeg': (13, 15),
          'rightUpperLeg': (12, 14), 'rightLowerLeg': (14, 16)}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def finite_pair(value):
    return (isinstance(value, (list, tuple)) and len(value) == 2 and
            all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in value))


def control_frame(row, *, frame_id, seconds, head=None):
    """Make a fresh qualified-point view; missing joint data never becomes zero."""
    if type(frame_id) is not int or frame_id < 0 or not math.isfinite(seconds) or seconds < 0:
        raise ValueError('invalid_avatar_time')
    result = {'frame_id': frame_id, 'source_seconds': seconds, 'track_id': None,
              'points': {}, 'derived': {}, 'directions': {}, 'root': None,
              'status': 'subject_unavailable', 'hands': 'disabled_unverified_visibility',
              'spatial_depth': 'unknown', 'twist': 'neutral_display_prior'}
    if row is None:
        return result
    if row.get('observed') is not True or type(row.get('track_id')) is not int:
        return result
    xy, flags = row.get('kpts_xy', []), row.get('joint_eligibility', [])
    if len(xy) != 17 or len(flags) != 17:
        raise ValueError('invalid_avatar_body_shape')
    result['track_id'] = row['track_id']
    points = result['points']
    for i, name in enumerate(BODY_NAMES):
        valid = flags[i] is True and finite_pair(xy[i]) and all(0 < x < 1 for x in xy[i])
        points[name] = list(xy[i]) if valid else None
    def mean(a, b):
        return [(x + y) / 2 for x, y in zip(points[a], points[b])] if points[a] and points[b] else None
    p, s = mean('leftHip', 'rightHip'), mean('leftShoulder', 'rightShoulder')
    d = result['derived']
    d.update(pelvis=p, shoulders=s)
    if p and s:
        d.update(spine=[p[i] + (s[i]-p[i])/3 for i in (0, 1)],
                 chest=[p[i] + 2*(s[i]-p[i])/3 for i in (0, 1)])
        result['root'] = p
        result['status'] = 'planar_display'
        result['directions']['torso'] = [s[i]-p[i] for i in (0, 1)]
    for bone, (a, b) in CHAINS.items():
        pa, pb = points[BODY_NAMES[a]], points[BODY_NAMES[b]]
        result['directions'][bone] = [pb[i]-pa[i] for i in (0, 1)] if pa and pb else None
    if finite_pair(head):
        d['headRegion'] = list(head)
    return result


def build_legacy_bag(records_path, source_path, *, variant='G', fps=30):
    """Explicit historical-dev bridge. Reject multiple/changing tracks, no best row."""
    if variant not in ('G', 'PH') or fps <= 0:
        raise ValueError('invalid_avatar_source_settings')
    selected = []
    with Path(records_path).open(encoding='utf-8') as stream:
        for line in stream:
            record = json.loads(line)
            if record.get('window') == 'behave-hand':
                selected.append(record)
    if len(selected) != 240 or [x['frame_id'] for x in selected] != list(range(240)):
        raise ValueError('avatar_source_sequence_mismatch')
    owner = None
    frames, scales = [], []
    for record in selected:
        candidates = record['variants'][variant]['rows']
        chosen = candidates[0] if len(candidates) == 1 else None
        if chosen is not None:
            if owner is None:
                owner = chosen.get('track_id')
            if chosen.get('track_id') != owner:
                chosen = None
        # Head boxes in this old artifact are not independently certified head
        # ownership; do not invent a head pose from them in the automatic bridge.
        f = control_frame(chosen, frame_id=record['frame_id'], seconds=record['frame_id']/fps)
        f['source_decoded_bgr_sha256'] = record['source_decoded_bgr_sha256']
        f['input_bgr_sha256'] = record['input_bgr_sha256']
        f['row_sha256'] = hashlib.sha256(json.dumps(chosen, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if chosen is not None:
            # Preserve all native body/foot/hand fields separately, including
            # response semantics. They are never changed by the display rig.
            f['native_observation'] = deepcopy(chosen)
        else:
            f['native_observation'] = None
        if f['root'] and record['frame_id'] < 160:
            s, p = f['derived']['shoulders'], f['root']
            scales.append(math.hypot((s[0]-p[0])*640, (s[1]-p[1])*480))
        frames.append(f)
    if not scales or statistics.median(scales) < 12:
        raise ValueError('avatar_calibration_unavailable')
    return {'schema': SCHEMA, 'version': VERSION, 'scope': 'historical-dev-not-current-model',
            'source_sha256': sha(source_path), 'observation_sha256': sha(records_path),
            'source_size': [640, 480], 'fps': fps, 'duration_seconds': 8,
            'variant': variant, 'owner': owner, 'frames': frames,
            'calibration': {'pixels_per_torso': statistics.median(scales),
                            'frames': [0, 159], 'fixed_display_camera': True,
                            'depth': 'not_recovered', 'yaw': 'fixed_display_prior'},
            'hand_visibility_verified': False, 'quality_accepted': False}


def write_motion(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise ValueError('avatar_output_exists')
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n', encoding='utf-8')
