import tempfile
import unittest
from pathlib import Path
import numpy as np
try:
    import torch
except ImportError:
    torch=None
from mimm import select_plic_parallel, var_features, var_groups
from experiments.custom_features import h

@unittest.skipIf(torch is None, 'torch unavailable')
class RefinementTests(unittest.TestCase):
    def test_refinement_and_resume(self):
        x=np.random.default_rng(42).normal(size=(15,2))
        g=var_groups(2,1)
        kw=dict(devices=('cpu',),mode='sequential',chunk_size=128,n_alphas=3,alpha_min_ratio=.2,l2=.2,refit_ridge=.2,tol=1e-6,refit_tol=1e-6)
        base=select_plic_parallel(x,var_features,1,g,**kw)
        with tempfile.TemporaryDirectory() as tmp:
            r=select_plic_parallel(x,var_features,1,g,refine_rounds=2,refine_points=2,checkpoint_dir=tmp,**kw)
            self.assertGreater(len(r.alphas),len(base.alphas))
            self.assertTrue(np.all(np.diff(r.alphas)<0))
            self.assertTrue(set(base.alphas).issubset(r.alphas))
            self.assertTrue(any(v['refinement_round']>0 for v in r.records))
            self.assertLessEqual(r.best_plic,base.best_plic+1e-9)
            self.assertEqual(r.timing['unique_supports'],sum(not v['cache_hit'] for v in r.records))
            self.assertEqual([v['index'] for v in r.records],list(range(len(r.alphas))))
            r2=select_plic_parallel(x,var_features,1,g,refine_rounds=2,refine_points=2,checkpoint_dir=tmp,**kw)
            np.testing.assert_array_equal(r.alphas,r2.alphas)
            np.testing.assert_allclose(r.refit_path,r2.refit_path,atol=1e-12)
            self.assertEqual(r.best_plic,r2.best_plic)
    def test_custom_feature_layout(self):
        w=np.array([[2.,3.],[5.,7.]])
        expected=np.array([10.,14.,15.,21.])
        np.testing.assert_allclose(h(w).reshape(4,2)[:,0],expected)
        np.testing.assert_allclose(h(w).reshape(4,2)[:,1],np.tanh(expected))
