# SPDX-License-Identifier: GPL-3.0-only
"""Exercise the Studio solve with synthetic joint tracks and a four-vertex sole."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np


STUDIO = Path(__file__).resolve().parents[1] / "studio"
with patch.object(sys, "path", [str(STUDIO), *sys.path]):
    import hand_detail
    import hand_reconstruction
    import motion_sampling
    import torso_motion


def hand_track(n):
    """Two mirrored hands in camera coordinates with three matching crops."""
    points = np.zeros((n, 2, 21, 3))
    for digit in range(5):
        start = 1 + digit * 4
        points[:, :, start:start + 4, 0] = .018 * (2.5 - digit)
        points[:, :, start:start + 4, 1] = [-.07, -.096, -.115, -.124]
        points[:, :, start:start + 4, 2] = [0., .002, .011, .025]
    points[:, 1, :, 0] *= -1
    photo = points[..., :2] * 400 + np.array([[[200., 180.]], [[440., 180.]]])
    views = np.ones((n, 2, 3, 21, 4))
    views[..., :2] = photo[:, :, None]
    world = np.repeat(points[:, :, None], 3, axis=2)
    return dict(owners=np.zeros(n, int), cuts=np.zeros(n, bool), photo=photo,
                wrist_world=world, wrist_views=views)


def reconstruct(perf):
    return hand_reconstruction.solve(perf, np.ones(len(perf["owners"]), bool), 30.)


class HandTests(unittest.TestCase):
    def test_reconstruct_wrist_relative_xyz_and_reject_other_hand(self):
        track = hand_track(5)
        expected = track["wrist_world"][:, :, 0] * [1., -1., -1.]
        track["wrist_world"] += [.03, .02, .01]
        track["wrist_views"][:, 0, 2] = track["wrist_views"][:, 1, 2]
        track["wrist_world"][:, 0, 2] = track["wrist_world"][:, 1, 2]
        result = reconstruct(track)
        np.testing.assert_array_equal(result["hand_metric_crops"][:, 0], 2)
        np.testing.assert_allclose(result["hand_metric_xyz"], expected, atol=1e-7)
        np.testing.assert_allclose(np.linalg.det(result["hand_metric_palm"]), 1., atol=1e-6)

    def test_short_loss_is_separate_from_observation_and_long_loss_stays_unknown(self):
        track = hand_track(10)
        track["wrist_world"][2, 0] = np.nan
        track["wrist_world"][4:8, 0] = np.nan
        result = reconstruct(track)
        self.assertFalse(result["hand_metric_observed"][2, 0])
        self.assertTrue(result["hand_metric_observed"][:, 1].all())
        np.testing.assert_array_equal(np.argwhere(result["hand_metric_bridged"]), [[2, 0]])
        np.testing.assert_allclose(result["hand_metric_xyz"][2, 0], result["hand_metric_xyz"][1, 0])
        self.assertTrue(np.isnan(result["hand_metric_xyz"][4:8, 0]).all())

    def test_no_bridge_or_bone_length_leak_across_cut_or_owner_change(self):
        for boundary in ("owners", "cuts"):
            with self.subTest(boundary=boundary):
                track = hand_track(8)
                track[boundary][4:] = 1
                track["cuts"][5:] = False
                track["wrist_world"][3] = np.nan
                track["wrist_world"][4:] *= 1.25
                result = reconstruct(track)
                self.assertTrue(np.isnan(result["hand_metric_xyz"][3]).all())
                np.testing.assert_allclose(result["hand_metric_xyz"][[2, 4], 0, 5, 1], [.07, .0875])

    def test_old_take_and_mismatched_clock(self):
        track = hand_track(4)
        xyz = track.pop("wrist_world")
        self.assertEqual(reconstruct(track), {})
        track["wrist_world"] = xyz[:-1]
        with self.assertRaisesRegex(ValueError, "clock"):
            reconstruct(track)

    def test_roll_corrects_reversed_knuckles_without_opening_the_grip(self):
        n = 8
        track = hand_track(n)
        track["cuts"][4] = True
        out = reconstruct(track)
        out.update(hand_active=np.ones((n, 2), bool), hand_grip=np.ones((n, 2)),
                   hand_roll=np.zeros((n, 2), bool), hand_grip_roll=np.zeros((n, 2)))
        # The hand comes back edge-on. Three crops agree only after the cut.
        track["photo"][:4] = np.nan
        joints = np.zeros((n, 62, 3))
        joints[:, 20, 1] = np.linspace(.7, 1.1, n)
        rotation = np.tile(np.eye(3), (n, 62, 1, 1))
        rotation[:, [20, *range(22, 42)]] = hand_detail._matrix([0., 1., 0.], 1.75)
        local = out["hand_metric_xyz"][:, 0, 1:].astype(float)
        joints[:, 22:42] = joints[:, 20:21] + local @ rotation[:, 20].transpose(0, 2, 1)
        before = joints.copy()
        self.assertLess(joints[-1, 26, 0], joints[-1, 38, 0])
        hand_detail._closed_plane({"fps": 30.}, track, {}, rotation, joints, np.ones(n, bool), 0, out)
        self.assertGreater(joints[-1, 26, 0], joints[-1, 38, 0])
        np.testing.assert_array_equal(joints[:4], before[:4])
        np.testing.assert_array_equal(joints[:, :22], before[:, :22])
        np.testing.assert_allclose((joints[:, 22:42] - joints[:, 20:21]) @ rotation[:, 20],
                                   local, atol=1e-7)


def skeleton(n):
    rest = np.zeros((22, 3))
    rest[[0, 3, 6, 9, 12, 15], 1] = [.9, 1., 1.14, 1.3, 1.5, 1.6]
    for s, sign in enumerate((1, -1)):
        rest[1+s:12:3] = np.array([[.1, .9, 0], [.1, .5, .03], [.1, .1, 0], [.1, .03, .13]]) * [sign, 1, 1]
        rest[13+s] = [.03 * sign, 1.4, 0]
        rest[16+s:22:2] = np.array([[.18, 1.4, 0], [.35, 1.2, 0], [.5, 1., .1]]) * [sign, 1, 1]
    sole = np.array([[x, 0., z] for x in (.1, -.1) for z in (-.05, .16)])
    return dict(rest_joints=rest, rest_vertices=sole, skin_indices=np.array([[7], [10], [8], [11]]),
                skin_weights=np.ones((4, 1)), joints=np.tile(rest, (n, 1, 1)),
                rotations=np.tile(np.eye(3), (n, 22, 1, 1)), valid=np.ones(n, bool),
                parents=np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]))


class BodyTests(unittest.TestCase):
    def test_spine_and_head_follow_separate_cues_without_shifting_support(self):
        n = 9
        model = skeleton(n)
        poses, rows = [], []
        # Lean right while banking the head in the opposite direction.
        for displacement in [0., 0., 2., 6., 12., 6., 2., 0., 0.]:
            xy = np.zeros((13, 2))
            xy[:7] = [[320, 145], [327, 140], [313, 140], [336, 145], [304, 145],
                      [356, 185], [284, 185]]
            xy[:7, 0] += displacement
            xy[1:5, 1] += displacement * np.array([-.12, .12, -.28, .28])
            xy[11:13] = [[340, 285], [300, 285]]
            rows.append([dict(track_id=1, kpts_xy=xy / [640, 480], joint_eligibility=[True] * 13)])
            poses.append(dict(joints=dict(left_shoulder=[.18, -.5, 0], right_shoulder=[-.18, -.5, 0],
                                         left_hip=[.1, 0, 0], right_hip=[-.1, 0, 0])))
        motion = dict(frames=poses, fps=30., backend="rtmw-instanthmr",
                      coordinates="mediapipe-world-x-right-y-down-z-away")
        track = dict(owners=np.ones(n, int), cuts=np.zeros(n, bool))
        joints, rot = model["joints"], model["rotations"]
        joints[2, 20, 1] = .18  # A weight-bearing hand must not move.
        before = joints.copy()
        torso_motion.articulate(motion, {"rows": rows}, track, model, rot, joints, model["valid"])
        np.testing.assert_array_equal(joints[2], before[2])
        legs = [0, 1, 2, 4, 5, 7, 8, 10, 11]
        np.testing.assert_array_equal(joints[:, legs], before[:, legs])
        self.assertGreater(joints[4, 16:18, 0].mean(), .025)
        self.assertFalse(np.allclose(rot[4, 3], rot[4, 6]))
        self.assertFalse(np.allclose(rot[4, 9], rot[4, 12]))
        self.assertGreater(rot[4, 15, 1, 0], .1)
        self.assertEqual(np.argmax(rot[:, 15, 1, 0]), 4)

    def test_double_rate_interpolates_in_3d_only_within_one_valid_take(self):
        model = skeleton(7)
        model["motion_owners"] = np.array([1, 1, 2, 2, 2, 2, 2])
        model["motion_cuts"] = np.array([0, 0, 0, 1, 0, 0, 0], bool)
        model["valid"][4] = False
        model["rotations"][1, 15] = hand_detail._matrix([0., 1., 0.], np.pi / 2)
        model["local_rotations"] = model["rotations"].copy()
        model["heels"] = np.tile(model["rest_vertices"][::2], (7, 1, 1))
        model["toes"] = np.tile(model["rest_vertices"][1::2], (7, 1, 1))
        result = motion_sampling.double_rate(model, {"fps": 30.})
        self.assertEqual(result["sample_fps"], 60.)
        np.testing.assert_array_equal(np.flatnonzero(result["interpolated"]), [1, 11])
        np.testing.assert_array_equal(result["joints"][::2], model["joints"])
        np.testing.assert_array_equal(result["rotations"][::2], model["rotations"])
        np.testing.assert_allclose(result["rotations"][1, 15],
                                   hand_detail._matrix([0., 1., 0.], np.pi / 4), atol=1e-7)
        np.testing.assert_array_equal(result["rotations"][3:11:2], model["rotations"][1:5])


if __name__ == "__main__":
    unittest.main()
