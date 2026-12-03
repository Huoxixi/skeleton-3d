"""Current-image, fixed-bone live research decoder; no future calibration.

Reuses the project's existing spatial conventions and current-image HMR.
Observation eligibility remains separate from complete-avatar presentation.
"""
import copy
import hashlib
import json
import math

import numpy as np

from .avatar_contact import between_vectors
from .avatar_spatial import SpatialRig, matrix_quat, quat_matrix
from .avatar_motion_continuity import current_head_frame, consistent_head_target, rotation_mix
from .paths import ROOT


def unit(vector):
    vector = np.asarray(vector, float)
    return vector / max(np.linalg.norm(vector), 1e-8)


def basis(across, up):
    x = unit(across)
    y = unit(up - x * np.dot(x, up))
    z = unit(np.cross(x, y))
    if abs(np.linalg.det(np.column_stack([x, y, z])) - 1) > 1e-4:
        raise ValueError('degenerate current body basis')
    return np.column_stack([x, y, z])


def load_live_rig(selection=None):
    if selection is None:
        profile_name = 'configs/live-avatar-research.json'
        selection_name = 'configs/avatar-research-current.json'
        current = json.loads((ROOT / 'configs/avatar-research-current.json').read_text(encoding='utf-8'))
        profile = json.loads((ROOT / 'configs/live-avatar-research.json').read_text(encoding='utf-8'))
        if profile['asset_sha256'] != current['asset_sha256']:
            raise ValueError('live asset binding profile requires refresh')
        asset_file, asset_hash = current['asset_path'], current['asset_sha256']
        basis = 'vrm0'
    else:
        profile_name = selection_name = 'configs/live-avatar-app.json'
        profile = selection
        asset_file, asset_hash = selection['path'], selection['sha256']
        basis = selection['bind_basis']
    bind_bytes = (ROOT / profile['bind_rig']).read_bytes()
    sha = lambda data: hashlib.sha256(data).hexdigest()
    if sha(bind_bytes) != profile['bind_rig_sha256'] or sha((ROOT / asset_file).read_bytes()) != asset_hash:
        raise ValueError('live avatar asset/bind profile checksum mismatch')
    canonical = json.loads(bind_bytes)
    if basis == 'vrm0':
        d = np.diag([-1., 1., -1.])
        for bone in canonical['bones'].values():
            bone['offset'] = (d @ bone['offset']).tolist()
            bone['bind_world'] = (d @ bone['bind_world']).tolist()
            bone['bind_quat'] = matrix_quat(d @ quat_matrix(bone['bind_quat']) @ d).tolist()
    elif basis != 'vrm1':
        raise ValueError('unknown avatar bind basis')
    return SpatialRig(canonical), {
        'asset_path': asset_file, 'asset_sha256': asset_hash, 'bind_rig': profile['bind_rig'],
        'bind_rig_sha256': profile['bind_rig_sha256'], 'profile_path': profile_name,
        'profile_sha256': sha((ROOT / profile_name).read_bytes()), 'selection_path': selection_name,
        'selection_sha256': sha((ROOT / selection_name).read_bytes())}


class LiveAvatarDecoder:
    def __init__(self, selection=None):
        self.rig, self.binding_profile = load_live_rig(selection)
        self.depth = None
        self.identity = None
        self.partial_framing = None
        self.bind_path = self.binding_profile['bind_rig']

    def decode(self, person, prediction, capture, frame_id, seconds, fps, *, framing='full'):
        if framing == 'partial':
            return self._decode_partial(person, prediction, capture, frame_id, seconds, fps)
        if framing != 'full':
            raise ValueError('invalid framing mode')
        pose = {'schema': 'avatar-spatial-pose-v1', 'frame_id': frame_id, 'source_seconds': seconds,
                'motion_coordinate_basis': 'vrm1', 'focal_px': 600., 'scene_translation': [0., -.8, -4.5],
                'scene_quaternion': [0, 0, 0, 1], 'local_quaternions': {}, 'subject_supported': False,
                'body_mesh_policy': 'complete-avatar-v1', 'hand_mesh_policy': 'complete-hand-v1',
                'finger_binding': True, 'preserve_palm_mesh': True, 'visible_palms': [],
                'supported_finger_segments': [], 'unsupported_bones': [], 'head_pose_observed': False,
                'presentation_fps': fps, 'presentation_subject_id': person.get('track_id') if person else None,
                'history_frames': 0, 'future_frames': 0, 'collision_guard': {'enabled': False}}
        if person is None or prediction.get('status') != 'current_model_estimate':
            self.depth = None
            self.identity = None
            return pose
        flags = person['joint_eligibility']
        if not all(flags[i] for i in [5, 6]):
            return pose
        uv = np.asarray(person['kpts_xy']) * [640, 480]
        p = np.asarray(prediction['joints_3d_local']) * [1, -1, -1]
        if self.identity != person['track_id']:
            self.depth = None
            self.identity = person['track_id']
        if self.depth is None:
            if not all(flags[i] for i in [5, 6, 11, 12]):
                return pose
            pixels = np.linalg.norm((uv[5] + uv[6] - uv[11] - uv[12]) / 2)
            if pixels < 20:
                return pose
            rest, _ = self.rig.fk({})
            span = np.linalg.norm((rest['leftUpperArm'] + rest['rightUpperArm'] - rest['leftUpperLeg'] - rest['rightUpperLeg']) / 2)
            self.depth = float(600 * span / pixels * 1.18)
        depth = self.depth
        pose['calibration'] = 'first qualified current torso; display scale, not measured camera distance'

        def hybrid(a, b, ia, ib):
            direction = unit(p[b] - p[a])
            xy = unit((uv[ib] - uv[ia]) * [1, -1])
            return np.r_[xy * np.sqrt(max(0, 1 - direction[2] ** 2)), direction[2]]

        up = unit(p[69] - (p[9] + p[10]) / 2)
        pelvis = basis(p[9] - p[10], up)
        thorax = basis(hybrid(6, 5, 6, 5), up)
        delta = pelvis.T @ thorax
        local = {'hips': pelvis, 'spine': rotation_mix(np.eye(3), delta, .4),
                 'chest': rotation_mix(np.eye(3), delta, .6)}
        for side, ids, mids in [('left', (5, 7, 9, 11, 13, 15), (5, 7, 62, 9, 11, 13)),
                                ('right', (6, 8, 10, 12, 14, 16), (6, 8, 41, 10, 12, 14))]:
            for kind, js, ms in [('Arm', ids[:3], mids[:3]), ('Leg', ids[3:], mids[3:])]:
                a, b, c = js
                i, j, k = ms
                upper, lower = side + 'Upper' + kind, side + 'Lower' + kind
                end = side + ('Hand' if kind == 'Arm' else 'Foot')
                if not (flags[a] and flags[b]):
                    pose['unsupported_bones'].append(upper)
                    continue
                _, world = self.rig.fk(local)
                parent = self.rig.bones[upper]['parent']
                desired = between_vectors(world[parent] @ self.rig.offsets[lower], hybrid(i, j, a, b)) @ world[parent]
                local[upper] = world[parent].T @ desired
                if not flags[c]:
                    pose['unsupported_bones'].append(lower)
                    continue
                _, world = self.rig.fk(local)
                desired = between_vectors(world[upper] @ self.rig.offsets[end], hybrid(j, k, b, c)) @ world[upper]
                local[lower] = world[upper].T @ desired
                if kind == 'Leg':
                    foot = person.get('feet', {}).get(side)
                    if foot and all(foot['joint_eligibility'][z] for z in [0, 1, 2, 3]) and side + 'Toes' in self.rig.bones:
                        fxy = np.asarray(foot['kpts_xy']) * [640, 480]
                        m = 15 if side == 'left' else 18
                        direction = unit((p[m] + p[m + 1]) / 2 - p[m + 2])
                        axis = unit(((fxy[1] + fxy[2]) / 2 - fxy[3]) * [1, -1])
                        wanted = np.r_[axis * np.sqrt(max(0, 1 - direction[2] ** 2)), direction[2]]
                        _, world = self.rig.fk(local)
                        desired = between_vectors(world[lower] @ self.rig.offsets[side + 'Toes'], wanted) @ world[lower]
                        local[end] = world[lower].T @ desired
                    else:
                        pose['unsupported_bones'].append(end)
            hand = capture.get('hands', {}).get(side, {})
            if hand.get('status') == 'current_model_estimate' and all(side + x not in pose['unsupported_bones'] for x in ['UpperArm', 'LowerArm']):
                pose['visible_palms'].append(side)
                pose['supported_finger_segments'] += capture.get('connected_segments', {}).get(side, {}).get('segments', [])
        face = capture.get('face', {})
        face_matrix = None
        if face.get('status') == 'current_model_estimate' and face.get('matrix'):
            face_matrix = np.asarray(face['matrix']['data']).reshape(4, 4, order='F')[:3, :3]
            u, _, vt = np.linalg.svd(face_matrix)
            face_matrix = u @ vt
        head, _ = consistent_head_target(current_head_frame(p, flags), face_matrix)
        if head is not None:
            _, world = self.rig.fk(local)
            parent = world[self.rig.bones['neck']['parent']]
            relative = parent.T @ head
            local['neck'] = rotation_mix(np.eye(3), relative, .35)
            local['head'] = rotation_mix(np.eye(3), relative, .65)
            pose['head_pose_observed'] = True
        points, _ = self.rig.fk(local)
        if all(flags[i] for i in [11, 12]):
            anchor = (uv[11] + uv[12]) / 2
            bind_anchor = (points['leftUpperLeg'] + points['rightUpperLeg']) / 2
        else:
            anchor = (uv[5] + uv[6]) / 2
            bind_anchor = (points['leftUpperArm'] + points['rightUpperArm']) / 2
        depth = self.depth
        target = np.array([(anchor[0] - 320) * depth / 600, (240 - anchor[1]) * depth / 600, -depth])
        pose.update(subject_supported=True, scene_translation=(target - bind_anchor).tolist(),
                    local_quaternions={name: matrix_quat(value).tolist() for name, value in local.items()},
                    body_joint_eligibility=flags)
        return pose

    def _decode_partial(self, person, prediction, capture, frame_id, seconds, fps):
        person = copy.deepcopy(person)
        flags = person.get('joint_eligibility', []) if person else []
        if len(flags) == 17:
            flags[11:] = [False] * 6

        # Empty construction must not clear a valid shoulder-prefix scale.
        old_depth, old_identity = self.depth, self.identity
        pose = self.decode(None, {}, capture, frame_id, seconds, fps)
        self.depth, self.identity = old_depth, old_identity
        pose.update(framing='partial', presentation_view='source-aligned-upper-body', body_observed=False, root_observed=False,
                    body_joint_eligibility=list(flags) if len(flags) == 17 else [False] * 17,
                    observed_parts=[], unsupported_bones=['leftUpperLeg', 'rightUpperLeg'])
        face = capture.get('face', {})
        face_matrix = None
        if face.get('status') == 'current_model_estimate' and face.get('matrix'):
            data = np.asarray(face['matrix'].get('data', []), float)
            if data.size == 16 and np.isfinite(data).all():
                u, _, vt = np.linalg.svd(data.reshape(4, 4, order='F')[:3, :3])
                if np.linalg.det(u @ vt) < 0:
                    u[:, -1] *= -1
                face_matrix = u @ vt
        points = np.asarray(prediction.get('joints_3d_local', []), float)
        p = points * [1, -1, -1] if points.shape == (70, 3) and np.isfinite(points).all() else None
        upper = (person is not None and len(flags) == 17 and flags[5] and flags[6]
                 and p is not None and prediction.get('status') == 'current_model_estimate')
        local = {}
        if upper:
            uv = np.asarray(person['kpts_xy'], float) * [640, 480]
            span = float(np.linalg.norm(uv[5] - uv[6]))
            upper = np.isfinite(uv[[5, 6]]).all() and span >= 12
        if upper:
            if self.identity != person['track_id'] or not getattr(self, 'partial_calibration', False):
                self.depth = None
            self.identity = person['track_id']
            self.partial_calibration = True
            rest, _ = self.rig.fk({})
            if self.depth is None:
                self.depth = float(600 * np.linalg.norm(rest['leftUpperArm'] - rest['rightUpperArm']) / span)

            def hybrid(a, b, ia, ib):
                direction = unit(p[b] - p[a])
                xy = unit((uv[ib] - uv[ia]) * [1, -1])
                return np.r_[xy * np.sqrt(max(0, 1 - direction[2] ** 2)), direction[2]]

            # Shoulders supply roll/yaw; absent torso pitch/hips stay asset
            # display conventions. No HMR pelvis or legs grant observations.
            local['chest'] = basis(hybrid(6, 5, 6, 5), np.array([0., 1., 0.]))
            shoulder_points,_=self.rig.fk(local)
            world_per_pixel=float(np.linalg.norm((shoulder_points['leftUpperArm']-shoulder_points['rightUpperArm'])[:2])/span)
            clamped=[]
            def screen_direction(a,b,ia,ib,length,name):
                xy=(uv[ib]-uv[ia])*[1,-1]*world_per_pixel
                projected=float(np.linalg.norm(xy))
                if projected>length:
                    xy*=length/projected;clamped.append(name)
                direction=unit(p[b]-p[a])
                z=math.sqrt(max(0.,length*length-float(np.dot(xy,xy))))*(-1 if direction[2]<0 else 1)
                return unit(np.r_[xy,z])
            for side, js, ms in [('left', (5, 7, 9), (5, 7, 62)), ('right', (6, 8, 10), (6, 8, 41))]:
                a, b, c = js
                i, j, k = ms
                upper_name, lower, end = side + 'UpperArm', side + 'LowerArm', side + 'Hand'
                if not (flags[a] and flags[b]):
                    pose['unsupported_bones'].append(upper_name)
                    continue
                _, world = self.rig.fk(local)
                parent = self.rig.bones[upper_name]['parent']
                desired = between_vectors(world[parent] @ self.rig.offsets[lower], screen_direction(i,j,a,b,float(np.linalg.norm(self.rig.offsets[lower])),upper_name)) @ world[parent]
                local[upper_name] = world[parent].T @ desired
                if not flags[c]:
                    pose['unsupported_bones'].append(lower)
                    continue
                _, world = self.rig.fk(local)
                desired = between_vectors(world[upper_name] @ self.rig.offsets[end], screen_direction(j,k,b,c,float(np.linalg.norm(self.rig.offsets[end])),lower)) @ world[upper_name]
                local[lower] = world[upper_name].T @ desired
                pose['observed_parts'].append(side + 'Arm')
                if capture.get('hands', {}).get(side, {}).get('status') == 'current_model_estimate':
                    pose['visible_palms'].append(side)
                    pose['supported_finger_segments'] += capture.get('connected_segments', {}).get(side, {}).get('segments', [])
            posed, _ = self.rig.fk(local)
            anchor = (uv[5] + uv[6]) / 2
            target = np.r_[(anchor - [320, 240]) * [1, -1] * self.depth / 600, -self.depth]
            pose['scene_translation'] = (target - (posed['leftUpperArm'] + posed['rightUpperArm']) / 2).tolist()
            pose.update(body_observed=True, presentation_subject_id=person['track_id'],
                        calibration='first current shoulder span; display scale, not observed pelvis or camera distance',
                        torso_pitch='asset display convention; unmeasured')
            self.partial_framing={'policy':'current-shoulder-image-framing-v1',
                                  'shoulders':[person['kpts_xy'][5],person['kpts_xy'][6]],
                                  'protect_head':sum(bool(v) for v in flags[:5])>=3 or face.get('status')=='current_model_estimate',
                                  'image_size_wh':[640,480]}
            pose['arm_projection']={'policy':'current-2d-fixed-bone-v1','depth_sign':'current HMR; depth magnitude is display constrained, not measured',
                                    'unreachable_image_segments':clamped,'world_per_pixel':world_per_pixel}
        else:
            self.depth = None
            self.identity = None
            pose['unsupported_bones'] += ['leftUpperArm', 'rightUpperArm']

        head, _ = consistent_head_target(current_head_frame(p, flags) if upper else None, face_matrix)
        if head is not None:
            _, world = self.rig.fk(local)
            relative = world[self.rig.bones['neck']['parent']].T @ head
            local['neck'] = rotation_mix(np.eye(3), relative, .35)
            local['head'] = rotation_mix(np.eye(3), relative, .65)
            pose['head_pose_observed'] = True
            pose['observed_parts'].append('head')
        face_known = face.get('status') == 'current_model_estimate'
        if face_known:
            pose['observed_parts'].append('face')
        pose['local_quaternions'] = {name: matrix_quat(value).tolist() for name, value in local.items()}
        pose['subject_supported'] = bool(upper or face_known)
        if self.partial_framing is not None:
            pose['source_framing']={**copy.deepcopy(self.partial_framing),'current':bool(upper),
                                    'protected_arms':list(pose['visible_palms']),
                                    'display_only':True}
        return pose
