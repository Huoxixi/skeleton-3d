# SPDX-License-Identifier: GPL-3.0-only
"""Synthetic checks for the v2 track, model boundaries and native render sequence."""
from pathlib import Path
import runpy
import tempfile
import unittest

import numpy as np

from privacy_skeleton import capture, native_dance_hands
from privacy_skeleton._rtmlib.tools.object_detection.post_processings import people
from privacy_skeleton.body_capture import checked
from privacy_skeleton.limb_recovery import candidates

ROOT = Path(__file__).resolve().parents[1]


class DetailedCaptureTests(unittest.TestCase):
    def test_all_digit_chains_and_owner_boundary(self):
        xyz = np.zeros((21,3))
        for finger in range(5):
            for joint in range(4):
                xyz[1+finger*4+joint] = [.018*(2-finger), -.03-joint*.012, .003*joint]
        hand = dict(points=xyz.tolist(), palm=[0,5,9,13,17])
        poses = [{"hands":{"left":hand}}] + [None]*17
        rays = np.full((18,2,21,2),np.nan)
        rays[0,0] = xyz[:,:2]*500
        result = native_dance_hands.prepare_motion(poses,[4]*16+[9,9],rays,30)
        self.assertEqual(len(result[0]["left"]["directions"]),15)
        self.assertNotIn("right",result[0])
        self.assertLess(result[9]["left"]["wrist_weight"],1)
        self.assertFalse(result[15])
        self.assertFalse(result[16])
        result = native_dance_hands.prepare_motion(poses,[4]+[9]*17,rays,30)
        self.assertFalse(result[1])

    def test_support_for_a_missing_palm_is_not_invented(self):
        self.assertIsNone(native_dance_hands.hand_shape({"points":[None]*21, "palm":[]},
                                                       np.zeros((21,2))))

    def test_native_detector_output(self):
        boxes = np.array([[[0,0,1,1,.8],[0,0,1,1,.3],[1,1,1,2,1.],[1,2,np.nan,3,.9]]])
        np.testing.assert_equal(people(boxes,.3),[[0,0,1,1]])
        with self.assertRaises(ValueError):
            people(boxes[0],.3)

    def test_same_subject_with_cut(self):
        proposal = dict(track_id=3, box=[10,10,90,180])
        rows = [(proposal,[]),(None,[proposal])]
        self.assertEqual(candidates([{},None],rows,[]),{1:proposal})
        self.assertEqual(candidates([{},None],rows,[1]),{})

    def test_invalid_native_settings_stop_early(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            with self.assertRaises(FileExistsError):
                capture.capture(folder/"video.mp4",folder,folder)
            with self.assertRaisesRegex(ValueError,"requires --native"):
                capture.capture(folder/"video.mp4",folder,folder/"out",review_limbs=True)
            file = folder/"bad.onnx"
            file.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError,"SHA-256"):
                checked(file,"0"*64)

    def test_render_sequence_half_exposures(self):
        seq = runpy.run_path(str(ROOT/"tools/native/check_dance_frame_clock.py"))["render_sequence"]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            half = root/"half"
            half.mkdir()
            for name in ("f0013.jpg","f0014.jpg"):
                (root/name).touch()
            (half/"f0027.jpg").touch()
            result = seq(root,half)
            self.assertEqual([p.name for p in result],["f0013.jpg","f0027.jpg","f0014.jpg","f0014.jpg"])
            (root/"f0016.jpg").touch()
            with self.assertRaisesRegex(ValueError,"Gap"):
                seq(root)


if __name__ == "__main__":
    unittest.main()
