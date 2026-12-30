# SPDX-License-Identifier: GPL-3.0-only
"""Run with unittest discover. No video, engine or rig asset is needed."""
from pathlib import Path
import sys,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "studio"))
from hand_detail import _matrix
from pose_continuity import _windows, _hand_space, palm_turns, flight_edges, stance_extension
from support_fit import _stabilize


class ContinuityTest(unittest.TestCase):
    def test_window_never_leaks(self):
        groups=np.array([0,1,1,2,2,2,3])
        for r in (1,4,11):
            idx=_windows(groups,r)
            self.assertTrue(np.all(groups[idx]==groups[:,None]))
            np.testing.assert_array_equal(idx[:,r],np.arange(len(groups)))

    def test_broken_camera(self):
        cam=np.zeros((3,4))
        cam[1,2]=-np.inf
        p=np.zeros((3,2,2))
        with np.errstate(all='raise'):
            measured=_stabilize(p,cam,np.array([640,480]))
        self.assertTrue(np.isnan(measured[1]).all())
        self.assertTrue(np.isfinite(measured[[0,2]]).all())

    def test_hand_contact_protects_stance_without_crossing_cut(self):
        pose=np.zeros((12,62,3))
        pose[:,1:3,1]=.9
        pose[:,4:6,1]=.5
        pose[:,20:]=.5
        pose[6,24]=[.02,.72,0.]
        free=_hand_space(pose,np.arange(12)>=6,30)
        self.assertEqual(free[5],1.)
        self.assertEqual(free[6],0.)
        self.assertTrue(0.<free[7]<1.)
        self.assertEqual(free[-1],1.)

    def test_straightening_preserves_plant_and_does_not_cross_cut(self):
        n=18
        rest=np.zeros((62,3))
        rest[1:3,1]=.8
        rest[4:6,1]=.4
        joints=np.tile(rest,(n,1,1))
        joints[:,20:]=1.
        joints[:,1:3,1]=.78
        joints[:,4:6,1]=.39
        joints[:,4:6,2]=np.sqrt(.4**2-.39**2)
        original=joints.copy()
        rot=np.tile(np.eye(3),(n,62,1,1))
        shift=np.zeros((n,3))
        active=np.ones((n,2),bool)
        cuts=np.arange(n)==9
        reach=np.full((n,2),.80)
        reach[9:]=.67
        d=dict(camera_pitch_delta=np.full(n,-.12),rest_joints=rest,
               camera_leg_reach=reach,valid=np.ones(n,bool))
        stance_extension(d,joints,rot,shift,active,cuts,30.)
        self.assertTrue((shift[:9,1]>.019).all())
        np.testing.assert_array_equal(shift[9:],0.)
        np.testing.assert_allclose(joints[:,7:9]+shift[:,None],original[:,7:9],atol=1e-7)
        for k in (1,4):
            np.testing.assert_allclose(np.linalg.norm(joints[:,k+3]-joints[:,k],axis=1),.4,atol=1e-7)

    def hand(self,angles,cut=False):
        count=len(angles)
        r=np.tile(np.eye(3),(count,62,1,1))
        p=np.zeros((count,62,3))
        p[:,20]=[.4,1.,.2]
        p[:,21]=p[:,42:]=[-.4,1.,.2]
        r[:,20]=_matrix(np.array([0.,1.,0.]),np.deg2rad(angles))
        r[:,22:42]=r[:,20,None]
        p[:,22:42]=p[:,20,None]+r[:,20,None,:,2]*.13
        group=np.zeros(count,int)
        if cut:group[3:]=1
        begin=p.copy()
        out=palm_turns(r,p,group,np.ones(count,bool),30)
        np.testing.assert_array_equal(p[:,:22],begin[:,:22])
        np.testing.assert_allclose(p[:,22]-p[:,20],r[:,20,:,2]*.13,atol=1e-7)
        np.testing.assert_array_equal(p[[0,-1]],begin[[0,-1]])
        return out

    def test_turn_keeps_finger_orientation_and_pins(self):
        self.assertEqual(np.count_nonzero(self.hand([0,5,10,105,110,120])),2)
        self.assertFalse(self.hand([0,5,10,105,110,120],True).any())
        self.assertFalse(self.hand([0,40,80,120,160,200]).any())
        self.assertFalse(self.hand([0,5,10,10,5,0]).any())

    def test_flight_needs_both_feet_and_continuity(self):
        n=12
        valid=np.ones(n,bool)
        for cut,raised,standing,expected in [(False,True,True,True),
                (True,True,True,False),(False,False,True,False),(False,True,False,False)]:
            toes=np.zeros((n,2,2))
            toes[3,0,1]=-10.
            if raised:toes[3,1,1]=-10.
            arc=np.zeros(n)
            arc[4:8]=[.14,.19,.19,.14]
            w=np.zeros(n)
            w[3:8]=[-8.,-14.,-19.,-19.,-14.]
            cuts=np.zeros(n,bool)
            cuts[3]=cut
            joints=np.zeros((n,22,3))
            if standing:joints[:,15,1]=.62
            evidence=dict(flight_clearance=arc,flight_evidence=arc>0,source_waist_y=w,
                          source_toe=toes,support_cuts=cuts,metres_per_pixel=np.full(n,.01),
                          sole_observed=np.ones((n,2),bool))
            flight_edges(evidence,np.full(n,.9),valid,30,joints)
            self.assertEqual(bool(arc[3]),expected)
            self.assertGreaterEqual(arc[5],.19)
            self.assertEqual(arc[2],0.)
if __name__=='__main__':unittest.main()
