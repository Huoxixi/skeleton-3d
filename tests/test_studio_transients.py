# SPDX-License-Identifier: GPL-3.0-only
"""Run with unittest discover. Only depends on the offline solver and numpy."""
import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "studio"))
from hand_detail import _matrix,_quats,_rot,_norm
from pose_continuity import (_turn_path,_turn_guard,resolve_turns,rejoin,
                             impact_edges,_align_knees,_windows)


def motion(angles):
    return _matrix(np.array([0.,1.,0.]),np.radians(angles))


def solve(angles,mask=None,group=None):
    n = len(angles)
    observed = np.ones(n,bool) if mask is None else np.array(mask,bool)
    group = np.zeros(n,int) if group is None else np.array(group)
    q,goal = _turn_path(_quats(motion(angles)),group,np.ones(n,bool),observed,30.)
    _turn_guard(q,goal,group,observed,30.)
    r = _rot(goal)
    return np.degrees(np.unwrap(np.arctan2(r[:,0,2],r[:,2,2])))


class Transients(unittest.TestCase):
    def test_arc_and_reversals(self):
        path = [0,10,18,95,123,147,155,70,55,33,33]
        a = solve(path)
        pins = [0,6,9,10]
        np.testing.assert_allclose(a[pins],np.array(path)[pins],atol=1.e-6)
        self.assertLess(np.max(abs(np.diff(a))),70.)
        self.assertAlmostEqual(np.sum(abs(np.diff(a))),np.sum(abs(np.diff(path))))
        uniform = np.arange(15)*27.
        np.testing.assert_allclose(solve(uniform),uniform,atol=1.e-6)

    def test_short_gap_preserves_reappearance(self):
        path = [0,10,20,24,95,103,120,130,140]
        mask = [1,1,1,0,0,0,1,1,1]
        a = solve(path,mask)
        np.testing.assert_allclose(a[[2,6]],np.array(path)[[2,6]],atol=1.e-6)
        self.assertLess(abs(np.diff(a)).max(),abs(np.diff(path)).max())
        np.testing.assert_allclose(solve(path,mask,[0]*4+[1]*5),path,atol=1.e-6)

    def test_long_unknown_and_cut(self):
        unknown = [0,3,7,15,88,98,108,122,128,134,145,157]
        np.testing.assert_allclose(solve(unknown,[1]+[0]*10+[1]),unknown,atol=1.e-6)
        original = [0,10,20,140,150,160]
        np.testing.assert_allclose(solve(original,group=[0,0,0,1,1,1]),original,atol=1.e-6)

    def test_wrist_and_grip(self):
        path = [0,8,17,94,108,128,135]
        n = len(path)
        rot = np.tile(np.eye(3),(n,62,1,1))
        rot[:,20] = motion(path)
        rot[:,22:42] = rot[:,20,None]
        pose = np.zeros((n,62,3))
        pose[:,20] = [.54,1.,.2]
        pose[:,21] = pose[:,42:] = [-.45,1.,.25]
        pose[:,22:42] = pose[:,20,None]+rot[:,20,None,:,2]*.13
        unchanged = pose.copy()
        detail = dict(hand_palm_observed=np.ones((n,2),bool))
        measured = dict(detail,hand_metric_observed=np.ones((n,2),bool),
                        hand_metric_drive=np.ones((n,2)))
        self.assertFalse(resolve_turns(rot,pose,np.zeros(n,int),np.ones(n,bool),30.,measured).any())
        np.testing.assert_array_equal(pose,unchanged)
        delta = resolve_turns(rot,pose,np.zeros(n,int),np.ones(n,bool),30.,detail)
        self.assertTrue(delta[:,0].any())
        np.testing.assert_array_equal(pose[:,:22],unchanged[:,:22])
        np.testing.assert_allclose(pose[:,22]-pose[:,20],rot[:,20,:,2]*.13,atol=1.e-7)
        np.testing.assert_allclose(rot[:,22],rot[:,20],atol=1.e-7)
        pose[:,15] = pose[:,20]
        self.assertFalse(resolve_turns(rot,pose,np.zeros(n,int),np.ones(n,bool),30.,detail).any())

    def test_reach_and_floor_pins(self):
        n = 14
        j = np.zeros((n,62,3))
        j[:,1:3,1] = .8
        j[:,4:6,1] = .4
        j[:,4:6,2] = .15
        j[:,4:6,0] = np.linspace(-.1,.1,n)[:,None]
        rot = np.tile(np.eye(3),(n,62,1,1))
        j[5,4,0] += .029
        before = j.copy()
        _align_knees(j,rot,np.zeros((n,3)),np.ones((n,2),bool),
                     _windows(np.zeros(n,int),4),np.ones(n))
        self.assertLess(j[5,4,0],before[5,4,0])
        for b in [1,4]:
            np.testing.assert_allclose(_norm(j[:,b+3]-j[:,b]),_norm(before[:,b+3]-before[:,b]))
        np.testing.assert_array_equal(j[:,7:],before[:,7:])

    def test_impact_requires_both_feet_in_same_shot(self):
        n = 20
        valid = np.ones(n,bool)
        toe = np.ones((n,2,2))
        toe[7:10,:,1] -= .1
        waist = np.ones(n)
        waist[7:10] -= .18
        active = np.ones((n,2),bool)
        active[5:12] = False
        data = dict(valid=valid,flight_evidence=~valid,source_toe=toe,
                    source_waist_y=waist,metres_per_pixel=np.ones(n))
        cuts = ~valid
        self.assertEqual(np.flatnonzero(impact_edges(data,active,cuts,30.)).tolist(),[9])
        cuts[8] = True
        self.assertFalse(impact_edges(data,active,cuts,30.).any())
        cuts[8] = False
        toe[7:10,0,1] = 1.
        self.assertFalse(impact_edges(data,active,cuts,30.).any())

    def test_waist_guided_recovery(self):
        n = 18
        rest = np.zeros((62,3))
        rest[1:3,1] = .8
        rest[4:6,1] = .4
        base = np.linspace(.75,.52,n)
        h = base.copy()
        h[7] -= .014
        h[8] += .012
        pose = np.tile(rest,(n,1,1))
        pose[:,:3,1] = h[:,None]
        pose[:,4:6,1] = h[:,None]/2.
        pose[:,4:6,2] = np.sqrt(.16-h[:,None]**2/4.)
        pose[:,15,1] = h+.45
        pose[:,20:22,1] = h[:,None]+.05
        active = np.ones((n,2),bool)
        cuts = np.arange(n)==0
        hidden = np.zeros_like(active)
        hidden[5:9] = True
        data = dict(valid=np.ones(n,bool),motion_owners=np.zeros(n,int),
                    motion_cuts=cuts,hand_bridge=hidden,rest_joints=rest,
                    flight_evidence=np.zeros(n,bool),metres_per_pixel=np.ones(n),
                    source_waist_y=-base)
        def solve():
            j = pose.copy()
            shift = np.zeros((n,3))
            rejoin(data,j,np.tile(np.eye(3),(n,62,1,1)),shift,active,cuts,30.)
            return j+shift[:,None]
        out = solve()
        self.assertLess(_norm(np.diff(out[:,0],n=2,axis=0)).max(),.022)
        np.testing.assert_allclose(out[:,7:9],pose[:,7:9],atol=1.e-6)
        np.testing.assert_array_equal(out[[0,-1]],pose[[0,-1]])
        active[:,0] = False
        np.testing.assert_array_equal(solve(),pose)
        active[:,0] = True
        hidden[:,0] = False
        np.testing.assert_array_equal(solve(),pose)
