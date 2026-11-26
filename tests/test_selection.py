import unittest
import numpy as np
try:
    import torch
except ImportError:
    torch=None
from mimm import torus_features,var_features,torus_groups,build_design,pair_indices,select_plic
from mimm.criteria import plic
from scipy.optimize import minimize
from mimm.objective import _smooth

@unittest.skipIf(torch is None,'torch unavailable')
class TestSelection(unittest.TestCase):
    def test_restricted(self):
        from mimm.torch_backend import TorchDesign
        x=np.random.default_rng(9).normal(size=(12,2))
        def custom(w): return np.array([w[0,0]*w[1,1],w[0,1]*w[-1,0]**2])
        for h in (torus_features,var_features,custom):
            A=TorchDesign(x,h,2,chunk_size=9); ref=build_design(x,h,2,backend='reference')
            for cols in (np.array([],int),np.arange(A.k)[::-2]):
                B=A.restrict(cols); mat=np.concatenate([v.numpy() for _,_,v in B.chunks()])
                np.testing.assert_allclose(mat,ref[:,cols],atol=1e-12)
                t=np.ones(len(cols))*.2
                a=B.plic(t,ridge=.1); b=plic(ref[:,cols],t,pair_indices(len(x),2)-2,A.N,ridge=.1)
                for key in ('J','I_NW','plic_nw','plic_iid'): np.testing.assert_allclose(a[key],b[key],atol=1e-10)
    def test_selection(self):
        from mimm.torch_backend import TorchDesign
        x=np.random.default_rng(15).normal(size=(25,2)); A=TorchDesign(x,torus_features,1,chunk_size=128)
        g=torus_groups(2,1); w=np.ones(4); lm=A.lambda_max(g,w)
        r=select_plic(A,g,w,alphas=lm*np.array([1.1,1.01,.4,.1,.1]),l2=.2,refit_ridge=.2,tol=1e-6,refit_tol=1e-6)
        self.assertTrue(all(v['status']=='ok' for v in r.records),r.records)
        self.assertTrue(r.records[1]['cache_hit']); self.assertTrue(r.records[-1]['cache_hit'])
        self.assertTrue(any(v['n_parameters']>0 for v in r.records))
        self.assertAlmostEqual(r.records[0]['plic_nw'],2*A.B*np.log(2))
        self.assertEqual(r.best_index,int(np.argmin([v['plic_nw'] for v in r.records])))
        full=build_design(x,torus_features,1); pairs=pair_indices(len(x),1)-1
        for i,v in enumerate(r.records):
            cols=np.flatnonzero(np.isin(g,v['active_groups'])); t=r.refit_path[i,cols]
            self.assertTrue(np.all(r.refit_path[i,~np.isin(g,v['active_groups'])]==0))
            if len(cols):
                rr=minimize(lambda z:_smooth(full[:,cols],z,.2),np.zeros(len(cols)),jac=True,method='BFGS',options={'gtol':1e-10})
                np.testing.assert_allclose(t,rr.x,atol=1e-5)
            ic=plic(full[:,cols],t,pairs,A.N,ridge=.2)
            self.assertAlmostEqual(ic['plic_nw'],v['plic_nw'],places=8)
    def test_failed(self):
        from mimm.torch_backend import TorchDesign
        A=TorchDesign(np.random.default_rng(4).normal(size=(20,1)),torus_features,1)
        r=select_plic(A,alphas=[.00001],max_iter=1,tol=1e-15)
        self.assertEqual(r.best_index,-1)
        with self.assertRaises(RuntimeError): _=r.best_alpha
