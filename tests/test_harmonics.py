import unittest
from functools import partial
import pickle
import numpy as np
from mimm import (torus_features, phase_difference_features, phase_amplitude_features, build_design, phase_amplitude_groups)
try:
    from mimm.torch_backend import TorchDesign
except ImportError:
    TorchDesign=None

class TestHarmonics(unittest.TestCase):
    def test_formulas(self):
        w=np.array([[.2,.8,2.,3.],[.4,1.2,8.,9.],[.6,.9,4.,5.],[.1,.3,7.,8.]])
        for lag in (1,2,3):
            a=2*w[0,1]; b=3*w[lag,0]
            np.testing.assert_allclose(phase_difference_features(w[:,:2],2,3).reshape(3,2,2,2)[lag-1,1,0], [np.cos(a-b),np.sin(a-b)])
            np.testing.assert_allclose(torus_features(w[:,:2],2,3).reshape(3,2,2,4)[lag-1,1,0], np.outer([np.cos(a),np.sin(a)],[np.cos(b),np.sin(b)]).ravel())
            np.testing.assert_allclose(phase_amplitude_features(w,3).reshape(3,2,2,2)[lag-1,1,0],3*np.array([np.cos(b),np.sin(b)]))
            np.testing.assert_allclose(phase_amplitude_features(w,3,target_multiplier=2,phase_difference=True).reshape(3,2,2,2)[lag-1,1,0],3*np.array([np.cos(a-b),np.sin(a-b)]))
        np.testing.assert_array_equal(phase_amplitude_groups(2,3),np.tile(np.repeat(np.arange(4),2),3))
        for f in (torus_features,phase_difference_features,phase_amplitude_features):
            np.testing.assert_array_equal(f(w),f(w,source_multiplier=1,target_multiplier=1))
            for bad in (0,-1,1.5,True):
                with self.assertRaises(ValueError): f(w,source_multiplier=bad)
        with self.assertRaises(ValueError): phase_amplitude_features(w,target_multiplier=2)

    def cases(self):
        x=np.random.default_rng(42).normal(size=(15,4)); x[:,2:]=np.abs(x[:,2:])
        return [(x[:,:2],partial(torus_features,target_multiplier=2,source_multiplier=3)),(x[:,:2],partial(phase_difference_features,target_multiplier=2,source_multiplier=3)),(x,partial(phase_amplitude_features,source_multiplier=3)),(x,partial(phase_amplitude_features,source_multiplier=3,target_multiplier=2,phase_difference=True))]

    def test_numpy(self):
        for x,h in self.cases():
            h=pickle.loads(pickle.dumps(h))
            for d in (1,2,3):
                np.testing.assert_allclose(build_design(x,h,d),build_design(x,h,d,backend='reference'),atol=1e-12)

    @unittest.skipIf(TorchDesign is None,'torch unavailable')
    def test_torch(self):
        from mimm import plic,pair_indices
        for x,h in self.cases():
            for d in (1,3):
                ref=build_design(x,h,d,backend='reference')
                for mode in ('matrix-free','cached','cpu-cache'):
                    D=TorchDesign(x,h,d,chunk_size=7,design_mode=mode)
                    self.assertTrue(D.special)
                    np.testing.assert_allclose(np.concatenate([v.numpy() for _,_,v in D.chunks()]),ref,atol=1e-12)
                    cols=np.array([ref.shape[1]-1,0,3,1]); sub=D.restrict(cols)
                    np.testing.assert_allclose(np.concatenate([v.numpy() for _,_,v in sub.chunks()]),ref[:,cols],atol=1e-12)
                    t=np.array([.1,-.2,.3,.4]); expected=plic(ref[:,cols],t,pair_indices(len(x),d)-d,len(x)-2*d,ridge=.1)
                    actual=sub.plic(t,ridge=.1)
                    np.testing.assert_allclose(actual['bias_nw'],expected['bias_nw'],atol=1e-10)
