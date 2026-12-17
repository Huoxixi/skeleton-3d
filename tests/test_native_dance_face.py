# SPDX-License-Identifier: GPL-3.0-only
import unittest
from unittest.mock import patch

import numpy as np

from privacy_skeleton.native_dance_face import CHANNELS, capture_track, face_animation


class NativeDanceFace(unittest.TestCase):
    def test_measured_reference_points_require_a_current_subject(self):
        def observe(source, rows, info, cancelled, *, landmarks):
            for i in range(2):
                landmarks['frames'][i] = [[.25, .5] for _ in landmarks['indices']]
            return np.zeros((2, len(CHANNELS)))

        with patch('privacy_skeleton.native_dance_face.observe_video', observe):
            track = capture_track(None, [({'track_id': 1}, []), (None, [])], {}, [False, False], 30, lambda: False)
        points = track['source_landmarks']
        self.assertEqual(len(set(points['indices'])), 19)
        self.assertEqual(len(points['frames'][0]), 19)
        self.assertIsNone(points['frames'][1])

    def test_generated_blink_has_no_measured_points(self):
        with patch('privacy_skeleton.native_dance_face.observe_video', side_effect=FileNotFoundError):
            track = capture_track(None, [(None, [])] * 120, {}, [False] * 120, 30, lambda: False)
        self.assertTrue(any(track['generated_blink']))
        self.assertEqual(track['source_landmarks']['frames'], [None] * 120)

    def test_clear_open_eyes_and_brief_measured_blink(self):
        raw = np.zeros((300, len(CHANNELS)))
        raw[100:103,0] = [.5,1.,.2]
        result = face_animation(raw, np.ones(300), np.zeros(300), 30)
        np.testing.assert_allclose(np.asarray(result['values'])[:,0], raw[:,0])
        self.assertFalse(any(result['generated_blink']))

    def test_noisy_held_closure_has_one_peak_and_releases(self):
        samples = [0, 0, .6, .41, .7, .48, .96, 1, .78, .62, .86, .74, .61, .29, .33, .18, 0, 0]
        raw = np.zeros((len(samples), len(CHANNELS)))
        raw[:, 0] = samples
        result = face_animation(raw, np.ones(len(raw)), np.zeros(len(raw)), 30)
        lids = np.asarray(result['values'])[:, 0]
        peak = np.argmax(lids)
        self.assertGreater(lids[peak], .98)
        self.assertTrue(np.all(np.diff(lids[:peak+1]) >= 0))
        self.assertTrue(np.all(np.diff(lids[peak:]) <= 0))
        self.assertEqual(lids[-1], 0.)

    def test_two_observed_blinks_survive_close_timing_and_short_dropout(self):
        raw = np.zeros((30, len(CHANNELS)))
        raw[4:8, 0] = [.4, 1., np.nan, .4]
        raw[12:15, 0] = [.5, .98, .25]
        result = face_animation(raw, np.ones(len(raw)), np.zeros(len(raw)), 30)
        lids = np.asarray(result['values'])[:, 0]
        self.assertEqual(lids[5], 1.)
        self.assertFalse(result['observed'][6])
        self.assertEqual(lids[9], 0.)
        self.assertEqual(lids[13], .98)

    def test_fallback_spacing_survives_intermittent_face_reacquisition(self):
        raw = np.full((780, len(CHANNELS)), np.nan)
        raw[::125] = 0
        track = face_animation(raw, np.ones(len(raw)), np.zeros(len(raw)), 30)
        flags = np.asarray(track['generated_blink'], int)
        starts = np.flatnonzero(np.diff(np.r_[0, flags]) == 1)
        self.assertGreaterEqual(len(starts), 2)
        self.assertGreaterEqual(np.diff(starts).min(), 5 * 30 - 1)
        self.assertFalse(np.any(flags[np.isfinite(raw[:, 0])]))

    def test_long_loss_relaxes_face_and_blends_short_gaps_within_shot(self):
        raw = np.full((320, len(CHANNELS)), np.nan)
        raw[3:9] = .8
        raw[5] = np.nan
        raw[-1] = 0.
        cuts = np.zeros(320, bool)
        cuts[9] = True
        result = face_animation(raw, np.ones(320), cuts, 30)
        self.assertFalse(result['observed'][5])
        self.assertAlmostEqual(result['values'][5][0], .8)
        self.assertTrue(any(result['generated_blink']))
        self.assertEqual(result['values'][9], [0.] * len(CHANNELS))
        self.assertFalse(np.any(np.asarray(result['values'])[9:-1,1:]))
        self.assertEqual(result, face_animation(raw, np.ones(320), cuts, 30))

    def test_change_of_owner_blocks_face_carryover(self):
        raw = np.full((6, len(CHANNELS)), np.nan)
        raw[0] = 1.
        result = face_animation(raw, [1,1,2,2,2,2], [False]*6, 30)
        self.assertEqual(result['boundaries'], [2])
        self.assertTrue(np.all(np.asarray(result['values'])[2:] == 0.))

    def test_low_frame_rate_samples_the_peak_of_an_automatic_blink(self):
        raw = np.full((25, len(CHANNELS)), np.nan)
        result = face_animation(raw, np.ones(25), np.zeros(25), 5)
        self.assertEqual(max(v[0] for v in result['values']), 1.)
        self.assertFalse(any(result['observed']))
