import unittest
import numpy as np
from scipy.special import expit
from mimm import build_design, pair_indices, torus_features
from mimm.criteria import plic
from mimm.simulation import PPCSampler
from experiments.reproduce_plic import evaluate, fit

class TestPLIC(unittest.TestCase):
    def test_endpoint_counts(self):
        for n,d in [(1000,1),(20,2),(20,3),(4,1)]:
            N=n-2*d; pairs=pair_indices(n,d)
            self.assertEqual(len(pairs),N*(N-1)//2)
            self.assertEqual(pairs.min(),d)
            self.assertEqual(pairs.max(),n-d-1)
            self.assertEqual(2*len(pairs)/N,n-2*d-1)
    def test_kernel(self):
        for t in ([.5]*4,[1,-1,0,0]):
            s=PPCSampler(t,64)
            np.testing.assert_allclose(s.P.sum(1),1,atol=1e-13)
            np.testing.assert_allclose(s.r@s.P,s.r,atol=1e-13)
            # Row/column factors cancel in every cross ratio.
            u=np.stack((np.cos(s.grid),np.sin(s.grid)),axis=1)
            a=u@np.asarray(t).reshape(2,2).T@u.T
            z=np.log(s.P)-a
            np.testing.assert_allclose(z-z[:,[0]]-z[[0],:]+z[0,0],0,atol=1e-12)
    def test_formula(self):
        rng=np.random.default_rng(5); n=10; N=n-2
        pairs=pair_indices(n,1,endpoint='interior'); local=pairs-1
        D=build_design(rng.uniform(-np.pi,np.pi,n),torus_features,1,pairs=pairs,endpoint='interior')
        t=np.array([.2,-.3,.1,.4]); z=D@t; v=expit(-z); score=D*v[:,None]
        phi=np.stack([score[(local==i).any(1)].mean(0) for i in range(N)])
        J=D.T@((v*expit(z))[:,None]*D)/len(D)
        psi=phi-phi.mean(0); q=2
        W=np.maximum(0,1-np.abs(np.arange(N)[:,None]-np.arange(N)[None,:])/(q+1))
        I=4*psi.T@W@psi/N
        res=plic(D,t,local,N,ridge=.01,bandwidth=q,chunk_size=3)
        np.testing.assert_allclose(res['phi'],phi); np.testing.assert_allclose(res['I_NW'],I); np.testing.assert_allclose(res['J'],J)
        self.assertAlmostEqual(res['bias_nw'],len(D)/N*np.trace(np.linalg.solve(J+.01*np.eye(4),I)))
        self.assertAlmostEqual(res['plic_nw'], -2*res['loglik']+(N-1)*np.trace(np.linalg.solve(J+.01*np.eye(4),I)))
        self.assertAlmostEqual(res['bias_iid'],len(D)/N*np.trace(np.linalg.solve(J+.01*np.eye(4),4*phi.T@phi/N)))
        order=rng.permutation(len(D)); np.testing.assert_allclose(plic(D[order],t,local[order],N,ridge=.01,bandwidth=q)['bias_nw'],res['bias_nw'])
        bad=local.copy(); bad[0]=bad[1]
        with self.assertRaises(ValueError): plic(D,t,bad,N)
    def test_fit_evaluate(self):
        x=PPCSampler([.5]*4,64).sample(100,np.random.default_rng(42))
        pairs=pair_indices(len(x),1,endpoint='interior'); D=build_design(x,torus_features,1,pairs=pairs,endpoint='interior')
        t,g=fit(D,1e-5); self.assertLess(g,1e-7)
        res=plic(D,t,pairs-1,len(x)-2,ridge=1e-5)
        self.assertAlmostEqual(evaluate(D,t[None,:],17)[0],res['loglik'])
        np.testing.assert_allclose(res['phi'].mean(0),1e-5*t,atol=1e-7)
if __name__=='__main__': unittest.main()
