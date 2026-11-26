import unittest
import numpy as np
from mimm import phase_difference_features, phase_difference_groups, build_design, pair_indices
from experiments.kuramoto_sparse import simulate,evaluate
try:
    import torch
except ImportError: torch=None

class TestPhase(unittest.TestCase):
    def test_layout(self):
        w=np.array([[.2,.8],[.4,1.2]])
        a=phase_difference_features(w).reshape(1,2,2,2)
        self.assertAlmostEqual(a[0,1,0,1],np.sin(.8-.4))
        np.testing.assert_array_equal(phase_difference_groups(2,1),np.repeat(np.arange(4),2))
    def test_sim(self):
        X,K,o,R=simulate(4,T=.1,edge_probability=1.)
        self.assertEqual(X.shape,(10,4)); np.testing.assert_array_equal(K,K.T)
        self.assertTrue(np.all(np.diag(K)==0)); self.assertEqual(evaluate(K,K)['f1'],1.)
        np.testing.assert_array_equal(X,simulate(4,T=.1,edge_probability=1.)[0])
    @unittest.skipIf(torch is None,'torch unavailable')
    def test_stream(self):
        from mimm.torch_backend import TorchDesign
        from mimm.criteria import plic
        x=np.random.default_rng(3).uniform(0,6,(12,3))
        for d in (1,2):
            A=TorchDesign(x,phase_difference_features,d,chunk_size=5)
            D=build_design(x,phase_difference_features,d,backend='reference')
            np.testing.assert_allclose(np.concatenate([v.numpy() for _,_,v in A.chunks()]),D,atol=1e-12)
            cols=np.array([5,0,9,2*d*9-1]); sub=A.restrict(cols)
            np.testing.assert_allclose(np.concatenate([v.numpy() for _,_,v in sub.chunks()]),D[:,cols],atol=1e-12)
            t=np.ones(len(cols))*.1
            np.testing.assert_allclose(sub.plic(t,ridge=.1)['bias_nw'],plic(D[:,cols],t,pair_indices(len(x),d)-d,len(x)-2*d,ridge=.1)['bias_nw'],atol=1e-10)
