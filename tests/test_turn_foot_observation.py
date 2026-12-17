# SPDX-License-Identifier: GPL-3.0-only
from copy import deepcopy
import unittest

import cv2
import numpy as np

from privacy_skeleton.turn_foot_observation import associate


def sample(index, ankles='native', knees='native', *, track_id=1):
    """Two textured image patches per leg and a bound current detector result."""
    size = 128
    actual = np.array([[36, 68], [87, 74], [33, 105], [86, 96]]) + [index, 0]
    image = np.full((size, size), 46, np.uint8)
    tiles = np.random.default_rng(7).integers(70, 240, (4, 11, 11), dtype=np.uint8)
    for (x, y), tile in zip(actual, tiles):
        image[y-5:y+6, x-5:x+6] = tile
    observed = np.zeros((17, 2), float)
    observed[[5, 6, 11, 12]] = [[43, 17], [84, 17], [43, 53], [84, 53]]
    observed[13:17] = actual
    for mode, group in [(knees, slice(13, 15)), (ankles, slice(15, 17))]:
        if mode == 'swap':
            observed[group] = observed[group][::-1]
        if mode == 'duplicate':
            observed[group] = observed[group][0]
    person = {'track_id': track_id, 'kpts_xy': (observed/size).tolist(),
              'kpts_score': [1.0]*17, 'joint_eligibility': [True]*17,
              'feet': {s: {'joint_eligibility': [True]*4, 'tag':s} for s in ['left', 'right']}}
    hmr = np.zeros((70, 3), float)
    hmr[:, 2] = 4
    hmr[11:15, :2] = (actual-size/2)*4/(1.05*np.hypot(size,size))
    prediction = {'status': 'current_model_estimate', 'joints_3d_local': hmr.tolist(), 'cam_trans':[0., 0., 0.]}
    return index/30, image, person, prediction


class TurnFootObservationTests(unittest.TestCase):
    def test_current_pair_is_permuted_without_moving_points(self):
        packets = [sample(0), sample(1, 'swap', 'swap'), sample(2)]
        original = deepcopy(packets[1][2])
        results = associate(packets)
        corrected, audit = results[1]
        self.assertEqual((audit['ankle'], audit['knee']), ('swap', 'swap'))
        self.assertEqual(corrected['kpts_xy'][15:17], original['kpts_xy'][15:17][::-1])
        self.assertEqual(corrected['feet']['left']['tag'], 'right')
        self.assertEqual(packets[1][2], original)
        self.assertEqual(results[0][0], packets[0][2])
        self.assertEqual(results[2][0], packets[2][2])

    def test_coincident_ankles_keep_one_only_with_bracketing_identity(self):
        packets = [sample(0), sample(1, 'duplicate'), sample(2)]
        effective, audit = associate(packets)[1]
        self.assertEqual(audit['retained_ankle'], 0)
        self.assertEqual(effective['joint_eligibility'][15:17], [True, False])
        self.assertEqual(effective['feet']['right']['joint_eligibility'], [False]*4)
        self.assertEqual(effective['kpts_xy'], packets[1][2]['kpts_xy'])
        effective, audit = associate(packets[:2])[1]
        self.assertIsNone(audit['retained_ankle'])
        self.assertEqual(effective['joint_eligibility'][15:17], [False, False])

    def test_ankle_tracks_cannot_cross_a_missing_observation_or_new_identity(self):
        a, b, c = sample(0), sample(1, 'duplicate'), sample(2, track_id=2)
        self.assertIsNone(associate([a, b, c])[1][1]['retained_ankle'])
        b = b[:2] + (None, b[3])
        self.assertIsNone(associate([a, b, c])[1][0])
