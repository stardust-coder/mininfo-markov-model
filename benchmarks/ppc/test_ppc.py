import numpy as np
from scipy.optimize import check_grad
from scipy.special import logsumexp
from .artg import design,objective
from .baselines import marginal,regression,holm
from .selection import select


def test_artg_density_and_gradient():
    rng=np.random.default_rng(2); x=rng.uniform(-np.pi,np.pi,(30,3)); D=design(x,2); b=rng.normal(size=D.shape[-1]); y=np.stack([np.cos(x[2:,1]),np.sin(x[2:,1])],1)
    f=objective(D,y); assert check_grad(lambda z:f(z)[0],lambda z:f(z)[1],b)<1e-6
    grid=np.linspace(-np.pi,np.pi,8192,endpoint=False)
    natural=D@b; logz=logsumexp(natural@np.stack([np.cos(grid),np.sin(grid)]),axis=1)+np.log(2*np.pi/len(grid))
    np.testing.assert_allclose(f(b)[0],np.mean(logz-(natural*y).sum(1)),atol=1e-12)
    for t in range(2,len(x)):
        v=b[:2]@y[t-2]
        for j in range(3):
            for lag in range(1,3):
                delta=x[t,1]-x[t-lag,j]; k=2+2*(j*2+lag-1)
                v+=b[k]*np.cos(delta)+b[k+1]*np.sin(delta)
        np.testing.assert_allclose(v,natural[t-2]@y[t-2],atol=1e-12)


def test_artg_path():
    rng=np.random.default_rng(4); x=rng.uniform(-np.pi,np.pi,(350,2))
    for t in range(1,len(x)): x[t,1]=rng.vonmises(x[t-1,0]+.4,4)
    fs,off,c,crit=regression(x,1,'artg'); gs=[np.arange(2,4),np.arange(4,6)]
    al,amax,rows,B,R,mask,best=select(fs,2,1,c,off,[gs]*2,len(x)-1,n_alphas=9,alpha_min_ratio=.01,relative_tol=0)
    assert rows[0]['n_edges']==0
    assert mask[best,1,2:4].all()
    assert rows[best]['aic']==-2*rows[best]['loglik']+2*rows[best]['n_parameters']
    assert rows[best]['n_parameters']==int(mask[best].sum())
    assert np.all(R[best][~mask[best]]==0)


def test_surrogate_and_holm():
    rng=np.random.default_rng(3); x=rng.uniform(-np.pi,np.pi,(200,3)); x[:,1]=x[:,0]+.5
    for method in ('plv','pli'):
        A,W,P,Q=marginal(x,method,n_surrogates=199)
        np.testing.assert_allclose(W,W.T); np.testing.assert_allclose(Q,Q.T)
        assert A[1,0]==A[0,1]==1; assert np.trace(A)==0
    np.testing.assert_allclose(holm(np.array([[.01,.04],[.03,np.nan]]),np.array([[1,1],[1,0]],bool)),[[.03,.06],[.06,np.nan]])
    A,W,P,Q=marginal(x,'phase_te',n_surrogates=19); assert np.trace(A)==0; assert np.isfinite(W).all()


def test_regression_gradients():
    rng=np.random.default_rng(10); x=rng.uniform(-np.pi,np.pi,(40,3))
    for method,order in [('fourier_var',2),('phase_dynamics',1)]:
        fs,o,c,crit=regression(x,order,method); b=rng.normal(size=o+c*3*order)
        for f in fs: assert check_grad(lambda z:f(z)[0],lambda z:f(z)[1],b)<1e-5


def test_artg_newton_derivatives_and_path():
    from .artg_fast import objectives
    from scipy.optimize._numdiff import approx_derivative
    rng=np.random.default_rng(4); x=rng.uniform(-np.pi,np.pi,(350,2))
    for t in range(1,len(x)): x[t,1]=rng.vonmises(x[t-1,0]+.4,4)
    fs=objectives(x,1,'cpu'); old,off,c,_=regression(x,1,'artg')
    b=rng.normal(size=6)
    for f,o in zip(fs,old):
        loss,g,H=f.evaluate(b)
        np.testing.assert_allclose(loss,o(b)[0],atol=1e-12)
        np.testing.assert_allclose(g,o(b)[1],atol=1e-12)
        np.testing.assert_allclose(H,approx_derivative(lambda v:f(v)[1],b),atol=1e-8)
    gs=[np.arange(2,4),np.arange(4,6)]
    opts=dict(n_alphas=9,alpha_min_ratio=.01,relative_tol=0)
    a=select(fs,2,1,c,off,[gs]*2,len(x)-1,**opts)
    b=select(old,2,1,c,off,[gs]*2,len(x)-1,**opts)
    np.testing.assert_array_equal(a[5][a[6]],b[5][b[6]])
    np.testing.assert_allclose(a[2][a[6]]['aic'],b[2][b[6]]['aic'],atol=1e-6)


def test_artg_cuda_parity():
    import pytest
    torch=pytest.importorskip('torch')
    if not torch.cuda.is_available(): pytest.skip('CUDA unavailable')
    from .artg_fast import objectives
    rng=np.random.default_rng(44); x=rng.uniform(-np.pi,np.pi,(80,3))
    cpu=objectives(x,2,'cpu'); gpu=objectives(x,2,'cuda:0')
    b=rng.normal(size=14)
    for f,g in zip(cpu,gpu):
        for a,z in zip(f.evaluate(b),g.evaluate(b)):
            np.testing.assert_allclose(a,z,atol=1e-10,rtol=1e-9)


def test_marginal_plot(tmp_path,monkeypatch):
    from .reporting import figures
    import matplotlib.pyplot as plt
    rng=np.random.default_rng(9); x=rng.uniform(-np.pi,np.pi,(200,3)); x[:,1]=x[:,0]+.5
    A,W,P,Q=marginal(x,'plv',n_surrogates=199)
    seen=[]; original=plt.subplots
    def capture(*a,**kw):
        f,axes=original(*a,**kw); seen.extend(axes); return f,axes
    monkeypatch.setattr(plt,'subplots',capture)
    figures(tmp_path,A,W,None,None,dict(method='plv'),adjusted=Q)
    assert len(seen)==3 and (tmp_path/'figures/network.png').stat().st_size>0
    assert seen[1].images[0].get_clim()==(0,1)
    assert [t.get_text() for t in seen[2].get_xticklabels()]==['1','2','3']
    assert np.ma.getmaskarray(seen[2].images[0].get_array()).diagonal().all()
