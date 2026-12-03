import unittest
import numpy as np
try:
    import torch
except ImportError:
    torch=None
from mimm import MIMM, build_design, pair_indices, torus_features, var_features, torus_groups
from mimm.criteria import plic
from mimm.objective import _smooth, lambda_max
from mimm.solver import solve_group_ple

@unittest.skipIf(torch is None,'optional torch not installed')
class TestTorch(unittest.TestCase):
    def test_chunks(self):
        from mimm.torch_backend import TorchDesign
        rng=np.random.default_rng(1); x=rng.normal(size=(15,2))
        def custom(w): return np.array([w[0,0]*w[-1,1]**2, w[1,1]*w[0,1]])
        for h in (torus_features,var_features,custom):
            for d in (1,2,3):
                A=TorchDesign(x,h,d,chunk_size=7); blocks=list(A.chunks())
                self.assertTrue(all(len(D)<=7 for _,_,D in blocks))
                pairs=np.concatenate([np.stack([i.numpy(),j.numpy()],1) for i,j,_ in blocks])+d
                np.testing.assert_array_equal(pairs,pair_indices(len(x),d))
                D=np.concatenate([v.numpy() for _,_,v in blocks]); ref=build_design(x,h,d,backend='reference')
                np.testing.assert_allclose(D,ref,atol=1e-12)
                t=rng.normal(size=D.shape[1]); f,g=A.smooth(t,.01); fr,gr=_smooth(ref,t,.01)
                np.testing.assert_allclose(f,fr); np.testing.assert_allclose(g,gr,atol=1e-12)
                ts=np.stack([t,-t,t*2]); np.testing.assert_allclose(A.evaluate(ts,2),-np.logaddexp(0,-ref@ts.T).sum(0))
    def test_fit_plic(self):
        from mimm.torch_backend import TorchDesign
        x=np.random.default_rng(2).normal(size=(24,2)); d=2
        A=TorchDesign(x,torus_features,d,chunk_size=31); D=build_design(x,torus_features,d); groups=torus_groups(2,d)
        t=np.random.default_rng(3).normal(size=A.k); ref=plic(D,t,pair_indices(len(x),d)-d,A.N,ridge=.1,bandwidth=3)
        for key in ('J','I','I_NW','phi','bias_iid','bias_nw','loglik'):
            np.testing.assert_allclose(A.plic(t,ridge=.1,bandwidth=3)[key],ref[key],atol=1e-11)
        lm=A.lambda_max(groups); self.assertAlmostEqual(lm,lambda_max(D,groups))
        for alpha in (0,lm*.3,lm*1.01):
            a=A.fit(alpha=alpha,groups=groups,l2=.2,tol=1e-7)
            b=solve_group_ple(D,alpha,groups,l2=.2,tol=1e-7)
            self.assertTrue(a.success,a.message); self.assertTrue(b.success)
            np.testing.assert_allclose(a.x,b.x,atol=2e-6)
            if alpha>lm: self.assertEqual(np.count_nonzero(a.x),0)
        m=MIMM(torus_features,d).fit(x,backend='matrix_free',chunk_size=31,l2=.2)
        self.assertTrue(m.result_.success)
    def test_refit_preconditioner_and_dense_restriction(self):
        from mimm.torch_backend import TorchDesign
        from scipy.optimize import minimize
        rng=np.random.default_rng(730)
        x=np.cumsum(rng.normal(scale=.04,size=(48,3)),axis=0)
        A=TorchDesign(x,torus_features,3,chunk_size=127,design_mode='cached')
        cols=np.arange(A.k-4); sub=A.restrict(cols)
        # Simulate the dense-support GPU case where a second cache cannot fit.
        sub._dense=None
        D=build_design(x,torus_features,3)[:,cols]
        start=rng.normal(scale=.2,size=len(cols)); ridge=1e-5
        f,g=sub.smooth(start,ridge)
        fr,gr=_smooth(D,start,ridge)
        np.testing.assert_allclose(f,fr,atol=1e-12)
        np.testing.assert_allclose(g,gr,atol=1e-12)
        r=sub.fit_refit(l2=ridge,x0=start,tol=1e-8,max_iter=2000,record_history=True)
        self.assertEqual(r.refit_solver,'curvature-lbfgs')
        self.assertTrue(r.success,r.message)
        self.assertLessEqual(np.max(np.abs(_smooth(D,r.x,ridge)[1])),1e-8)
        ref=minimize(lambda v:_smooth(D,v,ridge),r.x,method='L-BFGS-B',jac=True,
                     options={'gtol':1e-10,'ftol':1e-15,'maxiter':5000})
        self.assertLessEqual(abs(r.fun-ref.fun),1e-9)
        self.assertAlmostEqual(r.initial_kkt,np.max(np.abs(gr)))
        self.assertLessEqual(r.kkt_history[-1],1e-8)
        fail=sub.fit_refit(l2=ridge,x0=start,tol=1e-15,max_iter=1)
        self.assertFalse(fail.success)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(),'CUDA unavailable')
    def test_cuda(self):
        from mimm.torch_backend import TorchDesign
        x=np.random.default_rng(1).normal(size=(20,2)); a=TorchDesign(x,torus_features,2,chunk_size=19); b=TorchDesign(x,torus_features,2,device='cuda:0',chunk_size=19)
        t=np.ones(a.k)*.1
        np.testing.assert_allclose(a.evaluate(t),b.evaluate(t),atol=1e-10)
        np.testing.assert_allclose(a.plic(t,ridge=.1)['bias_nw'],b.plic(t,ridge=.1)['bias_nw'],atol=1e-10)
        for alpha in (0,.05):
            u=a.fit(alpha=alpha,l2=.2); v=b.fit(alpha=alpha,l2=.2)
            self.assertTrue(u.success and v.success); np.testing.assert_allclose(u.x,v.x,atol=2e-6)
