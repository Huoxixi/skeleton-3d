# SPDX-License-Identifier: GPL-3.0-only
"""Regression checks with synthetic clocks. No personal video is required."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "studio"))
import head_detail
import limb_motion
import rig
from hand_detail import _matrix


class TemporalTests(unittest.TestCase):
    def setUp(self):
        self.n = 12
        self.valid = np.ones(self.n,bool)
        self.perf = dict(owners=np.ones(self.n,int),cuts=np.zeros(self.n,bool))
        self.data = rig._asset()
        self.rest = self.data['rest_joints']
        self.rot = np.broadcast_to(np.eye(3),(self.n,len(self.rest),3,3)).copy()
        self.motion = dict(fps=30.,poses=[dict(rotations=dict(leftUpperArm=[0,0,0,1],
                           leftLowerArm=[0,0,0,1])) for _ in range(self.n)])

    def recover(self):
        return limb_motion.recover(self.motion,self.perf,self.valid,self.rot,self.rest)

    def test_missing_elbow_follows_short_arc_across_pi(self):
        self.motion['poses'][4]['rotations'].clear()
        self.rot[[3,5],18] = _matrix(np.array([0.,1.,0.]),np.deg2rad([175.,-175.]))
        mask = self.recover()['limb_bridge']
        self.assertEqual(mask.sum(),2)
        self.assertTrue(mask[4,18])
        self.assertAlmostEqual(self.rot[4,18,0,0],-1.,places=6)
        self.assertTrue(np.allclose(np.linalg.det(self.rot),1.))

    def test_long_gap_missing_body_cut_and_identity(self):
        for mode in ['long','invalid','cut','ownership','foot_cut']:
            with self.subTest(mode=mode):
                self.setUp()
                self.motion['poses'][4]['rotations'].clear()
                if mode=='long':
                    for p in self.motion['poses'][5:10]:
                        p['rotations'].clear()
                if mode=='invalid':
                    self.valid[4]=False
                if mode=='cut':
                    self.perf['cuts'][5]=True
                if mode=='ownership':
                    self.perf['owners'][5:]=2
                if mode=='foot_cut':
                    self.motion['foot_evidence']={'cuts':np.arange(self.n)==4}
                self.assertFalse(self.recover()['limb_bridge'].any())

    def test_depth_flip_keeps_projected_shin(self):
        self.rot[:,4] = _matrix(np.array([1.,0.,0.]),np.full(self.n,.7))
        self.rot[6,4] = _matrix(np.array([1.,0.,0.]),-.7)
        link = self.rest[7]-self.rest[4]
        source = self.rot[6,4]@link
        self.assertTrue(self.recover()['shin_reflected'][6,0])
        np.testing.assert_allclose(self.rot[6,4]@link,source*[1,1,-1],atol=1.e-6)

    def test_ramps_and_no_cross_shot_residual(self):
        signal = np.arange(self.n,dtype=float)[:,None]
        signal[6:] += 99.
        np.testing.assert_allclose(limb_motion._trend(signal,np.arange(self.n)//6),0.)

    def test_portrait_and_skin(self):
        x,y,z=self.data['rest_vertices'].T
        w=self.data['skin_weights']
        np.testing.assert_allclose(w.sum(1),1.,atol=1.e-6)
        lips=(abs(x)<.023)&(y>1.54)&(y<1.57)&(z>.14)
        self.assertGreater(lips.sum(),0)
        self.assertTrue((self.data['skin_indices'][lips,0]==15).all())
        np.testing.assert_allclose(w[lips,0],1.)
        for points,faces,color in head_detail.portrait():
            self.assertTrue(np.isfinite(points).all())
            self.assertTrue(0<=faces.min() and faces.max()<len(points))
            self.assertEqual(color.shape,(3,))


if __name__=='__main__':
    unittest.main()
