import unittest
from itertools import combinations
import numpy as np
from scipy.optimize import check_grad
from mimm import MIMM, var_features, var_groups, lambda_max, solve_group_ple, _smooth

class TestMIMM(unittest.TestCase):
    def test_swaps(self):
        rng=np.random.default_rng(1)
        for d in (1,2,3):
            x=rng.normal(size=(12,3)); m=MIMM(var_features,d)
            base=m._local(x,range(d,len(x)))
            D=m.swap_features(x)
            for row,(i,j) in zip(D,combinations(range(d,len(x)-d),2)):
                z=x.copy(); z[[i,j]]=z[[j,i]]
                np.testing.assert_allclose(row,base-m._local(z,range(d,len(x))),atol=1e-12)
    def test_gradient(self):
        rng=np.random.default_rng(2); D=rng.normal(size=(100,6)); x=rng.normal(size=6)
        self.assertLess(check_grad(lambda v:_smooth(D,v,.1)[0],lambda v:_smooth(D,v,.1)[1],x),1e-7)
    def test_zero_and_kkt(self):
        rng=np.random.default_rng(3); D=rng.normal(size=(500,6))+[.8,.7,0,0,.2,0]
        groups=np.repeat(np.arange(3),2); a=lambda_max(D,groups)
        z=solve_group_ple(D,a*1.01,groups)
        self.assertTrue(z.success); self.assertTrue(np.all(z.x==0))
        r=solve_group_ple(D,a*.3,groups,tol=1e-8)
        self.assertTrue(r.success); self.assertLessEqual(r.kkt_residual,1e-8)
        self.assertTrue(np.all(r.x[2:4]==0)); self.assertGreater(np.linalg.norm(r.x[:2]),0)
        self.assertLessEqual(np.max(np.diff(r.objective_history)),1e-12)
    def test_scalar_closed_form(self):
        # D=1: derivative -1/(1+exp(theta))+alpha=0
        r=solve_group_ple(np.ones((10,1)),.2,tol=1e-9)
        self.assertTrue(r.success); np.testing.assert_allclose(r.x,[np.log(4)],atol=1e-7)
    def test_var_labels(self):
        g=var_groups(3,2).reshape(2,3,3)
        np.testing.assert_array_equal(g[0],g[1]); self.assertEqual(len(np.unique(g)),9)
    def test_path(self):
        D=np.random.default_rng(4).normal(size=(100,4))+.3
        a=lambda_max(D); m=MIMM(var_features)
        path=m.fit_path(D,[a,a*.5,a*.1]); self.assertTrue(all(r.success for r in path))
        self.assertTrue(np.all(path[0].x==0))
        r=solve_group_ple(D,a*.1); np.testing.assert_allclose(path[-1].x,r.x,atol=2e-6)

if __name__=='__main__': unittest.main()
