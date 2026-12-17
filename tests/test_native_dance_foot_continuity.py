# SPDX-License-Identifier: GPL-3.0-only
import unittest
import numpy as np
from privacy_skeleton.native_dance_foot_tracks import reconstruct
from privacy_skeleton.native_dance_foot_audit import recoil_frames, support_translation
from privacy_skeleton.native_dance_ground import sole_plant_weights, wide_plant_weights


class WideSupportTests(unittest.TestCase):
    def setUp(self):
        self.n = 40
        self.feet = np.tile([[240., 420.], [330., 404.]], (self.n, 1, 1))
        joints = [[250,310],[315,305],[245,360],[325,353],[240,409],[330,395]]
        self.evidence = dict(joints=[joints]*self.n, owners=[1]*self.n,
                             cuts=[False]*self.n, airborne=[False]*self.n)

    def weights(self):
        return wide_plant_weights(self.feet, self.evidence, (640,480), 30)

    def test_stationary_far_shoe_can_support_at_a_different_image_height(self):
        weights = self.weights()
        self.assertEqual(weights[10], 1.)
        self.assertLess(weights[0], weights[2])

    def test_swing_and_flight_remain_free(self):
        self.feet[12:24,1,1] -= 15.
        self.evidence['airborne'][29:32] = [True]*3
        w = self.weights()
        np.testing.assert_array_equal(w[12:24], 0.)
        np.testing.assert_array_equal(w[29:32], 0.)

    def test_fixed_toe_can_support_a_raised_heel(self):
        self.feet[:, 1, 1] = 391.
        axes = np.zeros_like(self.feet)
        axes[:, 1] = (15., 38.)
        camera = np.zeros((self.n, 4))
        self.assertEqual(self.weights()[12], 0.)
        weights = sole_plant_weights(self.feet, axes, camera, self.evidence, (640,480), 30)
        self.assertEqual(weights[12], 1.)
        axes[:, 1] = np.nan
        weights = sole_plant_weights(self.feet, axes, camera, self.evidence, (640,480), 30)
        self.assertEqual(weights[12], 0.)

    def test_missing_shoe_cut_or_new_person_separates_short_observations(self):
        self.feet[:24,0,0] = np.nan
        self.evidence['cuts'][30] = True
        self.evidence['owners'][35:] = [2]*5
        np.testing.assert_array_equal(self.weights(), 0.)


class FootObservationTests(unittest.TestCase):
    def setUp(self):
        self.n=11
        self.contact=[dict(flat=[True, True], lift_pixels=0.) for _ in range(self.n)]
        self.context=dict(owners=[1]*self.n, ankles=[[[10,20],[12,20]] for _ in range(self.n)])
        self.cuts=[False]*self.n
        self.poses=[dict(anchor='hips',torso=100.,rotations={},directions={}) for _ in range(self.n)]
        for i in (0,4,10):
            self.poses[i]['rotations']['leftFoot']=[0,0,0,-1 if i==4 else 1]
            self.poses[i]['directions']['leftFoot']=[1,0,0]

    def test_short_gap_same_foot_and_no_mutation(self):
        fixed,_,report=reconstruct(self.poses,self.contact,self.context,self.cuts,30)
        self.assertEqual(report['bridged'],[8,0])
        self.assertAlmostEqual(abs(fixed[2]['rotations']['leftFoot'][3]),1.)
        self.assertNotIn('rightFoot',fixed[2]['rotations'])
        self.assertNotIn('leftFoot',self.poses[2]['rotations'])

    def test_flight_and_new_subject_have_no_previous_contact(self):
        self.contact[2]['lift_pixels']=6.
        self.context['owners'][7:]=[2]*4
        self.cuts[7]=True
        self.poses[10]['rotations'].clear()
        fixed,contacts,_=reconstruct(self.poses,self.contact,self.context,self.cuts,30)
        self.assertEqual(contacts[2],self.contact[2])
        self.assertEqual(fixed[2],self.poses[2])
        self.assertNotIn('leftFoot',fixed[7]['rotations'])

    def test_leg_gap_keeps_qualified_ankle_and_interpolates_missing_chain(self):
        for p in self.poses:
            for joint in ('leftUpperLeg','leftLowerLeg'):
                p['rotations'][joint]=[0,0,0,1]
                p['directions'][joint]=[.1,-.4,0]
        for i in (4,5):
            del self.poses[i]['directions']['leftUpperLeg']
            del self.poses[i]['rotations']['leftLowerLeg']
        original=[.09,-.4,.01]
        self.poses[4]['directions']['leftLowerLeg']=original
        self.context['ankles'][4][0]=None
        fixed,_,report=reconstruct(self.poses,self.contact,self.context,self.cuts,30)
        self.assertEqual(report['leg_bridged'],[2,0])
        self.assertEqual(fixed[4]['directions']['leftLowerLeg'],original)
        self.assertIn('leftLowerLeg',fixed[4]['rotations'])
        self.assertNotIn('leftUpperLeg',self.poses[4]['directions'])
        self.cuts[5]=True
        cut,_,report=reconstruct(self.poses,self.contact,self.context,self.cuts,30)
        self.assertEqual(report['leg_bridged'],[0,0])
        self.assertNotIn('leftUpperLeg',cut[4]['directions'])
        self.cuts[5]=False
        self.context['ankles'][6][0]=[10,80]
        _,_,report=reconstruct(self.poses,self.contact,self.context,self.cuts,30)
        self.assertEqual(report['leg_bridged'],[0,0])

    def test_audit_requires_independent_source_evidence(self):
        n=self.n
        evidence=dict(joints=[[[0,0]]*6 for _ in range(n)],owners=[1]*n,sizes=[100.]*n,
                      foot_seen=[[i!=5]*2 for i in range(n)],airborne=[False]*n,cuts=[False]*n)
        track=np.zeros((n,5,2))
        track[5,:,0]=.10
        self.assertEqual([x['frame'] for x in recoil_frames(track,1,evidence,30)],[5])
        correction=support_translation(track[:,0],1,evidence,30)
        self.assertLess(abs(track[5,0,0]+correction[5,0]),.05)
        evidence['airborne'][5]=True
        self.assertFalse(recoil_frames(track,1,evidence,30))
        np.testing.assert_array_equal(support_translation(track[:,0],1,evidence,30),0)
