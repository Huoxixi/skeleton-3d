# SPDX-License-Identifier: GPL-3.0-only
"""Recorded-video body and hand seeds. Both backends use the same temporal decoder."""

import hashlib
from pathlib import Path

import cv2
import numpy as np

from .avatar_spatial import SpatialRig, quat_matrix, matrix_quat
from .feet import wholebody_feet, qualified_foot
from .hands import wholebody_hands, qualified_hand, RAW_RESPONSE_SEMANTICS


def fit_observation(image):
    height, width = image.shape[:2]
    scale = min(640 / width, 480 / height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    x, y = (640 - w) // 2, (480 - h) // 2
    fitted = np.zeros((480, 640, 3), np.uint8)
    fitted[y:y + h, x:x + w] = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
    return fitted, [x, y, w, h]



def checked(path, expected):
    with Path(path).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Model SHA-256 mismatch: {path.name}")
    return str(path)


class NativeBody:
    def __init__(self, folder):
        from ._rtmlib import RTMPose, YOLOX
        from .live_hmr import LiveHMR

        self.hmr = LiveHMR(folder)
        model = checked(folder/"rtmw.onnx", "bd033156e5104c4f5d2edfe0453e02661e30a2f3da453ec93c8764d561b83054")
        self.pose = RTMPose(model, model_input_size=(288,384), device="cpu")
        model = checked(folder/"detector.onnx", "332e09ea9696e3401049b6c5314851db020b6430f85da159e65f37034ab3aee8")
        self.detector = YOLOX(model, model_input_size=(640,640), score_thr=.3, device="cpu")

    def observe(self, image, fitted, crop, timestamp):
        ok, encoded = cv2.imencode(".jpg", fitted, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise ValueError("Failed to fit observation")
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        boxes = self.detector(frame)
        if not 1 <= len(boxes) <= 5:
            return [], None
        rows = self.pose_people(frame, [{"box": b, "observed": True} for b in boxes])
        for row in rows:
            for key, fn in (("feet", qualified_foot), ("hands", qualified_hand)):
                for part in row[key].values():
                    part["joint_eligibility"] = fn(part, 640, 480)[1].tolist()
        return rows, None

    def predict(self, fitted, subject, _):
        return self.hmr.predict(fitted, subject)

    def pose_people(self, frame, boxes):
        h, w = frame.shape[:2]
        rows = []
        for proposal in boxes:
            points, responses = self.pose(frame, [proposal['box']])
            points, responses = points[0], responses[0]
            hands = wholebody_hands(points, responses, w, h)
            feet = wholebody_feet(points, responses, w, h)
            xy = points[:17]/[w,h]
            raw = responses[:17]
            scores = np.where(np.isfinite(raw)&(raw>=0),raw,0.)
            eligibility = (np.isfinite(xy).all(axis=1) & (xy > 0).all(axis=1)
                           & (xy < 1).all(axis=1) & (scores >= .5))
            rows.append({**proposal, 'box': np.asarray(proposal['box']).tolist(),
                         'kpts_xy': np.nan_to_num(xy).tolist(), 'kpts_score': scores.tolist(),
                         'hands': hands, 'feet': feet, 'response_semantics': RAW_RESPONSE_SEMANTICS,
                         'joint_eligibility': eligibility.tolist()})
        return rows


def neutral_rig():
    """An original Y-up T-pose for the fixed-length decoder. No character data."""
    bones = {}

    def add(name, parent, x, y, z=0):
        bones[name] = dict(parent=parent, offset=[x,y,z], bind_quat=[0,0,0,1])

    add("hips", None, 0, 1)
    add("spine", "hips", 0, .16)
    add("chest", "spine", 0, .18)
    add("neck", "chest", 0, .23)
    add("head", "neck", 0, .12)
    for side, sign in (("left", 1), ("right", -1)):
        add(side+"UpperArm", "chest", sign*.2, .16)
        add(side+"LowerArm", side+"UpperArm", sign*.29, 0)
        add(side+"Hand", side+"LowerArm", sign*.25, 0)
        add(side+"UpperLeg", "hips", sign*.1, 0)
        add(side+"LowerLeg", side+"UpperLeg", 0, -.46)
        add(side+"Foot", side+"LowerLeg", 0, -.46)
        add(side+"Toes", side+"Foot", 0, -.045, .17)
    return SpatialRig({"bones": bones})


def role_pose(subject, pose, rig, rest_world, quat_matrix, matrix_quat, hands=None):
    if not pose['subject_supported']:
        return None
    locals_ = {name: quat_matrix(q) for name, q in pose['local_quaternions'].items()}
    points, world = rig.fk(locals_)
    rotations = {name: matrix_quat(world[name] @ rest_world[name].T).tolist() for name in locals_}
    directions = {}
    for side in ('left', 'right'):
        for a, b in (('UpperArm', 'LowerArm'), ('LowerArm', 'Hand'), ('UpperLeg', 'LowerLeg'),
                     ('LowerLeg', 'Foot'), ('Foot', 'Toes')):
            if side + a in rotations and side + b in points:
                directions[side + a] = (points[side + b] - points[side + a]).tolist()
    flags = subject['joint_eligibility']
    indices = [11, 12] if flags[11] and flags[12] else [5, 6]
    pixels = np.asarray(subject['kpts_xy']) * [640, 480]
    center = pixels[indices].mean(axis=0)
    torso = (float(np.linalg.norm(pixels[[5, 6]].mean(axis=0) - pixels[[11, 12]].mean(axis=0)))
             if indices[0] == 11 else None)
    result = {'rotations': rotations, 'directions': directions, 'center': center.tolist(),
              'anchor': 'hips' if indices[0] == 11 else 'shoulders', 'box': list(subject['box']), 'torso': torso}
    current = {side: {key: detail[key] for key in ('palm', 'points')} for side, detail in (hands or {}).items()
               if side + 'LowerArm' in directions}
    if current:
        result['hands'] = current
    return result
