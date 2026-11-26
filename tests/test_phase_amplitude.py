import unittest
import numpy as np
from mimm import phase_amplitude_features as h, phase_amplitude_groups, build_design
try:
    from mimm.torch_backend import TorchDesign
except ImportError:
    TorchDesign=None

class TestPAC(unittest.TestCase):
    def test_direction(self):
        w=np.array([[0.3,0.4,2.,3.],[0.,np.pi/2,8.,9.]])
        np.testing.assert_allclose(h(w).reshape(2,2,2), [[[2,0],[0,2]],[[3,0],[0,3]]],atol=1e-14)
        np.testing.assert_array_equal(phase_amplitude_groups(2,1),[0,0,1,1,2,2,3,3])
        with self.assertRaises(ValueError): h(np.zeros((2,3)))
    @unittest.skipIf(TorchDesign is None,'torch unavailable')
    def test_stream(self):
        x=np.random.default_rng(3).normal(size=(12,6))
        for d in (1,2):
            ref=build_design(x,h,d,backend='reference')
            D=TorchDesign(x,h,d,chunk_size=7)
            np.testing.assert_allclose(np.concatenate([a.numpy() for _,_,a in D.chunks()]),ref,atol=1e-12)
            cols=np.array([5,0,9,2])
            np.testing.assert_allclose(np.concatenate([a.numpy() for _,_,a in D.restrict(cols).chunks()]),ref[:,cols],atol=1e-12)
