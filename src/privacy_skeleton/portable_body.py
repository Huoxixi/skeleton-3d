# SPDX-License-Identifier: GPL-3.0-only
"""Use public MediaPipe task files to seed the recorded-video decoder."""

import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from .body_capture import checked


def options(path, digest):
    checked(path, digest)
    return BaseOptions(model_asset_buffer=path.read_bytes(), delegate=BaseOptions.Delegate.CPU)


class PortableBody:
    def __init__(self, folder, stack):
        body = options(folder / "pose_landmarker_full.task",
                       "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1")
        hand = options(folder / "hand_landmarker.task",
                       "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1")
        self.pose = stack.enter_context(vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(base_options=body, running_mode=vision.RunningMode.VIDEO,
                                         num_poses=2)))
        self.hand = stack.enter_context(vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(base_options=hand, num_hands=2)))

    def observe(self, image, fitted, crop, timestamp):
        rgb = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image[:, :, ::-1]))
        result = self.pose.detect_for_video(rgb, timestamp)
        if len(result.pose_landmarks) != 1 or len(result.pose_world_landmarks) != 1:
            return [], None
        landmarks = result.pose_landmarks[0]
        size = np.array([640, 480])
        def pointset(points):
            uv = np.array([(p.x, p.y) for p in points])
            confidence = np.array([p.visibility if p.visibility is not None else 1. for p in points])
            ok = (confidence >= .6) & (uv > 0).all(1) & (uv < 1).all(1)
            xy = (uv * crop[2:] + crop[:2]) / size
            return dict(kpts_xy=np.nan_to_num(xy).tolist(), kpts_score=confidence.tolist(),
                        joint_eligibility=ok.tolist())

        row = pointset([landmarks[i] for i in (0,2,5,7,8,11,12,13,14,15,16,23,24,25,26,27,28)])
        xy = np.array(row["kpts_xy"]) * size
        shown = xy[row["joint_eligibility"]]
        if len(shown) < 4:
            return [], None
        row.update(observed=True, hands={}, feet={}, box=np.r_[shown.min(0), shown.max(0)].tolist())
        for i, side in enumerate(("left","right")):
            # One toe is available. The duplicate is only a decoder axis proxy.
            row["feet"][side] = pointset([landmarks[k+i] for k in (27,31,31,29)])
        for item in self.hand.detect(rgb).hand_landmarks:
            hand = pointset(item)
            pixels = np.array(hand["kpts_xy"]) * size
            span = np.median(np.linalg.norm(pixels[[5,9,13,17]] - pixels[0], axis=1))
            distances = np.linalg.norm(xy[9:11] - pixels[0], axis=1)
            side_index = int(np.argmin(distances))
            side = ("left","right")[side_index]
            if (span >= 3 and row["joint_eligibility"][9+side_index]
                    and distances[side_index] < span and abs(np.diff(distances)[0]) > .25*span
                    and side not in row["hands"]):
                row["hands"][side] = hand
        return [row], result.pose_world_landmarks[0]

    def predict(self, fitted, subject, world):
        # Map only the landmarks read by LiveAvatarDecoder. No HMR inference here.
        v = np.array([[p.x, p.y, p.z] for p in world])
        if not np.isfinite(v).all():
            return {"status":"unknown"}
        p = np.zeros((70, 3))
        p[:15] = v[[0,2,5,7,8,11,12,13,14,23,24,25,26,27,28]]
        p[15:21] = v[[31,31,29,32,32,30]]
        p[[62,41]] = v[[15,16]]
        p[69] = (v[11]+v[12])*.5
        return {"status":"current_model_estimate", "joints_3d_local":p.tolist()}
