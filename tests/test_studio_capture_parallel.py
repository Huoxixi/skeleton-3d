# SPDX-License-Identifier: GPL-3.0-only
"""Boundary and ordering tests. Run with the installed engine's Python."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import threading
import unittest
import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "studio"))
from capture_parallel import ordered, CropModel, _possible_chain, limb_recovery, DirectHandLandmarks

class RecordedPipelineTest(unittest.TestCase):
    def test_bounded_order(self):
        unblock = threading.Event()
        seen = []
        def work(i):
            if i == 0:
                self.assertTrue(unblock.wait(3))
            elif i == 1:
                unblock.set()
            return i
        def frames():
            for i in range(12):
                seen.append(i)
                yield i
        with ThreadPoolExecutor(2) as pool:
            output = ordered(pool, work, frames(), 3)
            self.assertEqual(next(output),0)
            self.assertEqual(seen, [0,1,2])
            self.assertEqual(list(output), list(range(1,12)))

    def test_propagate_failure(self):
        def work(i):
            if i==2:
                raise ValueError('bad observation')
            return i
        with ThreadPoolExecutor(3) as pool:
            result = ordered(pool, work, range(6), 3)
            self.assertEqual((next(result),next(result)),(0,1))
            with self.assertRaisesRegex(ValueError,'bad observation'):
                next(result)

    def test_gate_keeps_threshold_and_any_recoverable_chain(self):
        xy = np.zeros((17,2))
        xy[[7,8,13,14],0] = .1
        xy[[9,10,15,16],0] = .2
        raw = dict(box=[0,0,300,400], kpts_xy=xy.tolist(),
                   kpts_score=[1.]*17, joint_eligibility=[True]*17)
        class Perfect:
            def pose_people(self,*args):
                return [raw]
        for missing in ([7],[7,9],[8,10],[13,16],[7,8,13,14],[5,7,9],[]):
            for weak in ([],[5],[7,9],[5,6,11,12],[7,8,13,14]):
                raw['kpts_score']=[.99999 if i in weak else 1. for i in range(17)]
                subject={'joint_eligibility':[i not in missing for i in range(17)]}
                possible,skipped = _possible_chain(raw, subject)
                changes = limb_recovery.checked_limb_chains(Perfect(),None,raw,subject)
                self.assertEqual(bool(changes),possible)
                if skipped:
                    self.assertFalse(changes)

    def test_crop_equivalence_on_borders_and_rotation(self):
        class TensorRecorder:
            def set_tensor(self,index,tensor):
                self.input=tensor
            def invoke(self):
                pass
            def get_tensor(self,index):
                return self.input.copy()
        model=CropModel.__new__(CropModel)
        model.interpreter=TensorRecorder()
        model.lock=threading.Lock()
        model.input_index=0
        model.output_indices=[1]
        model.calls=0
        random=np.random.default_rng(67)
        image=random.integers(0,256,(399,256,3),dtype=np.uint8)
        for border in (cv2.BORDER_REPLICATE,cv2.BORDER_CONSTANT):
            for angle in (0,35,-79,173):
                roi={'source_to_model':cv2.getRotationMatrix2D((15.,41.),angle,.83)}
                a=DirectHandLandmarks.run_crop(model,image,roi,border_mode=border)
                b=model.run_crop(image,roi,border_mode=border)
                np.testing.assert_array_equal(a[1],b[1])
                np.testing.assert_array_equal(a[0][0],b[0][0])

if __name__=='__main__':
    unittest.main()
