import unittest
from functools import partial
import numpy as np
try:
    import torch
except ImportError:
    torch=None


@unittest.skipIf(torch is None,'torch unavailable')
class TestPathNewton(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        from mimm.torch_backend import TorchDesign
        from mimm.features import phase_difference_features
        from mimm.groups import phase_difference_groups
        rng=np.random.default_rng(2026)
        x=np.cumsum(.12+rng.normal(scale=.06,size=(80,4)),axis=0)+rng.uniform(-np.pi,np.pi,size=4)
        h=partial(phase_difference_features,target_multiplier=2,source_multiplier=3)
        self.D=TorchDesign(x,h,3,device='cpu',design_mode='cached',chunk_size=512)
        self.groups=phase_difference_groups(4,3)
        self.weights=np.linspace(.75,1.25,16)

    def test_objective_and_all_group_kkt(self):
        from mimm.path_newton import fit_path
        from mimm.objective import _smooth,_kkt,group_penalty
        from mimm.groups import _groups
        D=self.D; g=self.groups; w=self.weights
        raw=np.concatenate([M.numpy() for _,_,M in D.chunks()])
        _,idx,_=_groups(D.k,g,w)
        lm=D.lambda_max(g,w); x0=None
        for a in (lm,lm*.1,lm*.01,lm*1e-8):
            tol=min(1e-7,1e-3*a)
            kw=dict(alpha=a,groups=g,weights=w,l2=1e-5,tol=tol,max_iter=5000)
            r=fit_path(D,x0=x0,**kw); self.assertTrue(r.success,r.message)
            f,grad=_smooth(raw,r.x,kw['l2'])
            self.assertLessEqual(_kkt(r.x,grad,idx,a*w),tol*1.001+1e-15)
            self.assertAlmostEqual(r.fun,f+group_penalty(r.x,idx,a*w),places=12)
            self.assertTrue(np.all(np.diff(r.objective_history)<=1e-12))
            if a==lm: self.assertEqual(np.count_nonzero(r.x),0)
            elif a==lm*.01:
                old=D.fit(x0=x0,**kw)
                self.assertTrue(old.success)
                self.assertLessEqual(abs(old.fun-r.fun),1e-8)
                np.testing.assert_array_equal(old.active_groups,r.active_groups)
                self.assertGreater(r.newton_iterations,0)
            x0=r.x

    def test_budget_failure_and_explicit_fista(self):
        from mimm.path_newton import fit_path
        D=self.D; g=self.groups; w=self.weights
        a=D.lambda_max(g,w)*.01
        r=fit_path(D,alpha=a,groups=g,weights=w,l2=1e-5,x0=None,max_iter=1,tol=1e-15)
        self.assertFalse(r.success)
        self.assertLessEqual(r.nit,1)

    def test_relative_tolerance_in_selection(self):
        from mimm import select_plic_parallel,var_features,var_groups
        x=np.random.default_rng(9).normal(size=(20,2))
        alpha=np.array([.1,.001,.00001])
        for solver in ('fista','prox-newton'):
            r=select_plic_parallel(x,var_features,1,var_groups(2,1),alphas=alpha,
                path_solver=solver,relative_tol=1e-3,tol=1e-6,l2=.1,refit_ridge=.1,
                refine_rounds=1,refine_points=2,refine_max_intervals=2,mode='sequential')
            self.assertLessEqual(len(r.records),7)
            self.assertTrue(set(alpha).issubset(r.alphas))
            self.assertTrue(all(row['status']=='ok' for row in r.records),r.records)
            for row in r.records:
                self.assertEqual(row['path_tolerance'],min(1e-6,1e-3*row['alpha']))
                self.assertLessEqual(row['path_kkt'],row['path_tolerance'])
                self.assertFalse(row['politis_computed'])

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(),'CUDA unavailable')
    def test_cuda_path(self):
        from mimm.path_newton import fit_path
        from mimm.torch_backend import TorchDesign
        from mimm.features import phase_difference_features
        D=self.D
        from functools import partial
        x=D.x.cpu().numpy() if isinstance(D.x,torch.Tensor) else D.x
        gpu=TorchDesign(x,partial(phase_difference_features,target_multiplier=2,source_multiplier=3),3,device='cuda:0',design_mode='cached',chunk_size=512)
        kw=dict(alpha=D.lambda_max(self.groups,self.weights)*.01,groups=self.groups,weights=self.weights,l2=1e-5,x0=None,max_iter=5000,tol=1e-7)
        a=fit_path(D,**kw); b=fit_path(gpu,**kw)
        self.assertTrue(a.success and b.success)
        self.assertAlmostEqual(a.fun,b.fun,places=8)
        np.testing.assert_array_equal(a.active_groups,b.active_groups)
