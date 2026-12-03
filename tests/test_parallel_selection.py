import unittest
import numpy as np
try:
    import torch
except ImportError:
    torch=None
from mimm import select_plic_parallel,torus_features,torus_groups,select_plic

@unittest.skipIf(torch is None,'torch unavailable')
class TestParallelSelection(unittest.TestCase):
    def test_modes(self):
        from mimm.torch_backend import TorchDesign
        x=np.random.default_rng(15).normal(size=(25,2)); g=torus_groups(2,1); w=np.ones(4)
        D=TorchDesign(x,torus_features,1,chunk_size=128)
        a=D.lambda_max(g,w)*np.array([1.1,1.01,.4,.1,.1])
        kw=dict(alphas=a,l2=.2,refit_ridge=.2,tol=1e-6,refit_tol=1e-6)
        base=select_plic(D,g,w,**kw)
        for mode in ('sequential','cold','block-warm','hybrid'):
            r=select_plic_parallel(x,torus_features,1,g,w,devices=('cpu','cpu'),mode=mode,chunk_size=128,**kw)
            self.assertEqual(r.best_index,base.best_index)
            self.assertEqual([v['active_groups'] for v in r.records],[v['active_groups'] for v in base.records])
            self.assertTrue(all(v['status']=='ok' for v in r.records),r.records)
            self.assertEqual(r.timing['unique_supports'],sum(not v['cache_hit'] for v in r.records))
            np.testing.assert_allclose(r.theta_path,base.theta_path,atol=1e-5)
            # Different initial values / preconditioners need not produce
            # identical iterates. Ridge strong convexity bounds the error.
            self.assertTrue(all(v['refit_kkt']<=kw['refit_tol'] for v in r.records))
            np.testing.assert_allclose(r.refit_path,base.refit_path,atol=2e-5)
            np.testing.assert_allclose([v['plic_nw'] for v in r.records],[v['plic_nw'] for v in base.records],rtol=1e-5,atol=1e-4)
    def test_invalid_device(self):
        with self.assertRaises(ValueError): select_plic_parallel(np.zeros((10,1)),torus_features,1,devices=('bad',))
