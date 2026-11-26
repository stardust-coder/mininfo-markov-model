import unittest
import numpy as np
try:
    import torch
except ImportError:
    torch=None
from mimm import var_features,phase_difference_features

@unittest.skipIf(torch is None,'torch unavailable')
class AutoDesignTests(unittest.TestCase):
    def test_modes(self):
        from mimm.torch_backend import TorchDesign
        x=np.random.default_rng(123).normal(size=(22,3))
        for h in (var_features,phase_difference_features):
            a=TorchDesign(x,h,1,design_mode='matrix-free',chunk_size=31)
            for mode in ('auto','cached','cpu-cache'):
                b=TorchDesign(x,h,1,design_mode=mode,chunk_size=31)
                if mode!='auto': self.assertIsNotNone(b._dense)
                t=np.arange(a.k)*.01
                for A,B in ((a,b),(a.restrict(np.array([0,2])),b.restrict(np.array([0,2])))):
                    v=t[:A.k]; f,g=A.smooth(v,.2); ff,gg=B.smooth(v,.2)
                    np.testing.assert_allclose(f,ff,atol=1e-12); np.testing.assert_allclose(g,gg,atol=1e-12)
                    for k in ('J','I_NW','plic_nw'):
                        np.testing.assert_allclose(A.plic(v,ridge=.2)[k],B.plic(v,ridge=.2)[k],atol=1e-10)
                alpha=a.lambda_max()*.3
                u=a.fit(alpha=alpha,l2=.2,kkt_every=1); v=b.fit(alpha=alpha,l2=.2)
                self.assertTrue(u.success and v.success); np.testing.assert_allclose(u.x,v.x,atol=2e-6)
