import unittest
import numpy as np
from mimm.hac import politis_hac
from mimm.criteria import _finish_plic

class TestPolitis(unittest.TestCase):
    def test_literal_rule_and_covariance(self):
        rng=np.random.default_rng(14); z=rng.normal(size=(600,3)); x=z.copy(); x[1:,0]+=z[:-1,0]; x[3:,1]+=z[:-3,0]
        n,p=x.shape; y=x-x.mean(0); G=[y.T@y/n]+[y[h:].T@y[:-h]/n for h in range(1,n)]
        den=np.sqrt(np.outer(np.diag(G[0]),np.diag(G[0]))); rho=np.abs(np.array(G)/den); cut=2*np.sqrt(np.log10(n)/n); K=1+int(np.ceil(max(5,np.sqrt(np.log10(n)))))
        m=np.array([[next((h for h in range(n-K+1) if np.all(rho[h:h+K,i,j]<cut)),n-1) for j in range(p)] for i in range(p)])
        S=np.minimum(n,np.maximum(1,np.ceil(np.maximum(m,m.T)/.505))).astype(int)
        I=4*(G[0]+sum(np.clip(2*(1-h/S),0,1)*(G[h]+G[h].T) for h in range(1,n)))
        e,V=np.linalg.eigh(I); expected=(V*np.maximum(e,0))@V.T
        out=politis_hac(x); np.testing.assert_array_equal(out['politis_bandwidth'],S); np.testing.assert_allclose(out['I_POLITIS'],expected,atol=1e-12)
        self.assertGreaterEqual(np.linalg.eigvalsh(out['I_POLITIS']).min(),-1e-12)
    def test_empty_constant_short(self):
        for x in [np.empty((2,0)),np.zeros((2,2)),np.full((10,4),.1)]:
            a=politis_hac(x); self.assertTrue(np.all(a['politis_bandwidth']==1)); self.assertTrue(np.all(a['I_POLITIS']==0))
        x=np.array([[1.,-1.],[0,2.]])
        a=politis_hac(x); self.assertTrue(np.isfinite(a['I_POLITIS']).all()); self.assertLessEqual(a['politis_bandwidth'].max(),2)
    def test_criterion_scaling_and_unchanged_nw(self):
        x=np.random.default_rng(10).normal(size=(120,3)); J=np.eye(3); n=len(x); B=n*(n-1)//2
        a=_finish_plic(-2,J,x,B,n,.01,6); b=_finish_plic(-2,J,x,B,n,.01,6,compute_politis=False)
        self.assertEqual(a['bias_nw'],b['bias_nw']); self.assertAlmostEqual(a['bias_politis'],B/n*np.trace(np.linalg.solve(J+.01*np.eye(3),a['I_POLITIS'])))
        self.assertAlmostEqual(a['plic_politis'],4+2*a['bias_politis'])
    def test_selection(self):
        try: import torch
        except ImportError: self.skipTest('torch unavailable')
        from mimm import select_plic_parallel,var_features,var_groups
        x=np.random.default_rng(12).normal(size=(20,2)); r=select_plic_parallel(x,var_features,1,var_groups(2,1),devices=('cpu',),n_alphas=4,alpha_min_ratio=.1,l2=.1,refit_ridge=.1,hac='politis')
        self.assertEqual(r.criterion,'plic_politis'); self.assertEqual(r.best_plic,min(v['plic_politis'] for v in r.records if v['status']=='ok'))
