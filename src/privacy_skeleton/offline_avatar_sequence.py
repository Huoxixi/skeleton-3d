"""Whole-sequence retargeting for recorded full-body motion."""
from copy import deepcopy

import numpy as np

from .avatar_sequence_stability import stabilize_sequence, wrist_crossing_weights
from .avatar_spatial import matrix_quat, quat_matrix
from .live_avatar import LiveAvatarDecoder


def compatible_span(poses, frame, previous, fps):
    a, b = poses[previous], poses[frame]
    ta, tb = a['source_seconds'], b['source_seconds']
    return (b['subject_supported'] and a['presentation_subject_id'] == b['presentation_subject_id']
            and 0 < tb - ta <= 1.2 / fps)


def supported_spans(poses, fps):
    start = None
    for frame, pose in enumerate(poses):
        continuation = start is not None and compatible_span(poses, frame, frame - 1, fps)
        if start is not None and not continuation:
            yield start, frame
            start = None
        if start is None and pose['subject_supported']:
            start = frame
    if start is not None:
        yield start, len(poses)


def solve_observations(subjects, estimates, fps):
    boxes = np.asarray([p['box'] for p in subjects])
    height = np.median(boxes[:,3] - boxes[:,1])
    if not np.isfinite(height) or height <= 0:
        raise ValueError('invalid tracked body scale')
    xy_scale = np.array([640, 480]) / height
    points = np.asarray([p['kpts_xy'] for p in subjects]) * xy_scale
    allowed = np.asarray([p['joint_eligibility'] for p in subjects], dtype=bool)
    scores = np.asarray([p['kpts_score'] for p in subjects])
    # Scores are detector responses, so use relative per-joint weights.
    confidence = np.clip(scores / np.maximum(np.median(scores,axis=0), .01), .45, 1.3)
    identity = wrist_crossing_weights(points, scores, allowed)
    weights = np.where(allowed, confidence*identity, .025)
    capped = np.where(identity < .1, .31, .04)
    cadence = fps / 30
    cleaned = stabilize_sequence(points, weights, penalty=3.2 * cadence**4, residual_limit=.027,
                                 motion_scale=.024 / cadence, max_shift=capped)
    p = np.asarray([source['joints_3d_local'] for source in estimates])
    hips = p[:,[9, 10]].mean(axis=1, keepdims=True)
    centered = p - hips
    solved = stabilize_sequence(centered, np.ones(p.shape[:2]), penalty=2.9 * cadence**4,
                                residual_limit=.026, motion_scale=.018 / cadence, max_shift=.042) + hips
    suspects = np.argwhere(identity < .1).tolist()
    return cleaned / xy_scale, solved, suspects


def stabilize_orientations(poses, rig, fps):
    names = tuple(dict.fromkeys(name for pose in poses for name in pose['local_quaternions']))
    if not names:
        return poses
    # The position solve already regularizes the root and legs. Retain those
    # world directions here so the rotation pass cannot shift the ankle path.
    keep_position_solve = {'hips', 'leftUpperLeg', 'rightUpperLeg', 'leftLowerLeg',
                           'rightLowerLeg', 'leftFoot', 'rightFoot'}
    world = [rig.fk({name:quat_matrix(q) for name,q in pose['local_quaternions'].items()})[1] for pose in poses]
    quaternions = np.asarray([[matrix_quat(rot[name]) for name in names] for rot in world])
    for frame in range(1,len(quaternions)):
        sign = np.sign(np.sum(quaternions[frame-1]*quaternions[frame],axis=1))
        quaternions[frame] *= np.where(sign == 0,1,sign)[:,None]
    known = np.array([[name in pose['local_quaternions'] for name in names] for pose in poses])
    cadence = fps / 30
    smoothed = stabilize_sequence(quaternions, np.where(known,1,.02), penalty=1.5 * cadence**4,
                                   residual_limit=.13, motion_scale=.17 / cadence, max_shift=.19)
    smoothed /= np.linalg.norm(smoothed,axis=2,keepdims=True)
    for i, pose in enumerate(poses):
        known_rotations = {name:(world[i][name] if name in keep_position_solve else quat_matrix(smoothed[i,j]))
                           for j,name in enumerate(names) if known[i,j]}
        refined = {}
        world_rotations = {}
        for name in rig.order:
            parent_name = rig.bones[name]['parent']
            parent = np.eye(3) if parent_name is None else world_rotations[parent_name]
            if name in known_rotations:
                world_rotations[name] = known_rotations[name]
                refined[name] = matrix_quat(parent.T @ known_rotations[name]).tolist()
            else:
                world_rotations[name] = parent @ rig.bind_rot[name]
        pose['local_quaternions'] = refined
    return poses


def decode_recorded_frame(decoder, subject, prediction, detail, frame, seconds, fps):
    try:
        pose = decoder.decode(subject, prediction, detail or {}, frame, seconds, fps)
    except ValueError:
        pose = decoder.decode(None, {}, {}, frame, seconds, fps)
    pose['presentation_strategy'] = 'initial-root-current-v1'
    if detail is not None:
        pose['face_hand_capture'] = detail
    return pose


def stabilize_recorded_motion(subjects, predictions, reference, fps, mode='sequence', *,
                            check_cancel=None, decoder=None):
    check = check_cancel or (lambda: None)
    decoder = decoder or LiveAvatarDecoder()
    calibrated = []
    solved_subjects = list(subjects)
    audit = []
    inputs = {}
    spans = list(supported_spans(reference, fps))
    for start, end in spans:
        check()
        xy, joints, suspects = solve_observations(subjects[start:end], predictions[start:end], fps)
        inputs.update({index:(xy[index-start],joints[index-start]) for index in range(start,end)})
        audit.append({'start':start,'end_exclusive':end,
                      'downweighted_wrists':[[start+index, joint] for index,joint in suspects]})
    for i, (subject, prediction, original) in enumerate(zip(subjects, predictions, reference, strict=True)):
        check()
        if i in inputs:
            xy, joints = inputs[i]
            subject = {**subject, 'kpts_xy': xy.tolist()}
            prediction = {**prediction, 'joints_3d_local':joints.tolist()}
        detail = original.get('face_hand_capture')
        pose = decode_recorded_frame(decoder, subject, prediction, detail, original['frame_id'],
                                     original['source_seconds'], fps)
        compatible = all(pose.get(key) == original.get(key) for key in
                         ('subject_supported', 'body_joint_eligibility', 'unsupported_bones'))
        if compatible:
            solved_subjects[i] = subject
        else:
            pose = deepcopy(original)
        pose['presentation_strategy'] = original.get('presentation_strategy', 'initial-root-current-v1')
        calibrated.append(pose)
    if mode == 'sequence':
        for start, end in spans:
            check()
            stabilize_orientations(calibrated[start:end], decoder.rig, fps)
    return calibrated, solved_subjects, audit


def decode_sequence(observations, predictions, reference, fps, mode):
    subjects = [row['official_rows'][0] if row['official_rows'] else None for row in observations]
    poses, _, audit = stabilize_recorded_motion(subjects, predictions, reference, fps, mode)
    return poses, audit

