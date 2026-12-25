import numpy as np
import pytest
from mimm.ridge import edge_ridge, PATH_SELF, PATH_OTHER, REFIT
from mimm.objective import _smooth
from mimm.criteria import plic
from mimm import phase_amplitude_features, phase_amplitude_groups


def test_edge_layout_and_gradient():
    r = edge_ridge(3, 2, 2)
    expected = np.where(np.eye(3, dtype=bool), PATH_SELF, PATH_OTHER)
    np.testing.assert_array_equal(r.reshape(2,3,3,2), np.broadcast_to(expected[None,:,:,None], (2,3,3,2)))
    rng = np.random.default_rng(42)
    D = rng.normal(size=(30, len(r))); t = rng.normal(size=len(r))
    f, g = _smooth(D,t,r); f0,g0 = _smooth(D,t,0.)
    np.testing.assert_allclose(f-f0, .5*np.dot(r*t,t))
    np.testing.assert_allclose(g-g0,r*t,atol=1e-15)
    v = rng.normal(size=len(r)); h=1e-5
    np.testing.assert_allclose((_smooth(D,t+h*v,r)[0]-_smooth(D,t-h*v,r)[0])/(2*h),g@v,rtol=1e-8)


@pytest.mark.parametrize('mode', ['cached','matrix-free'])
def test_torch_ridge_and_plic(mode):
    pytest.importorskip('torch')
    from mimm.torch_backend import TorchDesign
    from mimm.path_newton import fit_path
    from mimm.solver import solve_group_ple
    from mimm.ridge import design_path_ridge
    from mimm import pair_indices
    rng=np.random.default_rng(12)
    x=rng.normal(size=(18,4))
    D=TorchDesign(x,phase_amplitude_features,1,device='cpu',design_mode=mode,chunk_size=32)
    raw=np.concatenate([v.numpy() for _,_,v in D.chunks()])
    r=design_path_ridge(D); np.testing.assert_array_equal(r,edge_ridge(2,1,2))
    groups=phase_amplitude_groups(2,1); weights=np.ones(4)
    a=.3*D.lambda_max(groups,weights)
    kw=dict(alpha=a,groups=groups,weights=weights,l2=r,max_iter=5000,tol=1e-7)
    f=D.fit(**kw); n=fit_path(D,x0=None,**kw); c=solve_group_ple(raw,**kw)
    assert f.success and n.success and c.success
    np.testing.assert_allclose([f.fun,n.fun],c.fun,atol=1e-9)
    cols=np.array([0,1,2,4,5,6]); sub=D.restrict(cols)
    rr=np.linspace(REFIT,2*REFIT,len(cols))
    rf=sub.fit_refit(l2=rr,x0=np.zeros(len(cols)),tol=1e-7)
    assert rf.success
    f0,g0=_smooth(raw[:,cols],rf.x,rr)
    np.testing.assert_allclose(rf.fun,f0,atol=1e-12)
    assert np.max(np.abs(g0))<=1.01e-7
    ic=sub.plic(rf.x,ridge=rr,bandwidth=1,compute_politis=False)
    np.testing.assert_allclose(ic['sensitivity'],ic['J']+np.diag(rr))
    np.testing.assert_allclose(ic['bias_nw'],D.B/D.N*np.trace(np.linalg.solve(ic['sensitivity'],ic['I_NW'])))
    ref=plic(raw[:,cols],rf.x,pair_indices(len(x),1)-1,D.N,ridge=rr,bandwidth=1,compute_politis=False)
    np.testing.assert_allclose(ic['plic_nw'],ref['plic_nw'])


def test_multitrial_ridge_once():
    pytest.importorskip('torch')
    from experiments.multitrial_mimm import make_trial_design
    from mimm.ridge import design_path_ridge
    rng=np.random.default_rng(5); x=rng.normal(size=(2,12,4))
    D=make_trial_design(x,phase_amplitude_features,1,device='cpu',design_mode='matrix-free',chunk_size=32)
    np.testing.assert_array_equal(design_path_ridge(D),np.zeros(D.k))
    r=edge_ridge(2,1,2); t=rng.normal(size=D.k)
    f,g=D.smooth(t,r); f0,g0=D.smooth(t,0.)
    np.testing.assert_allclose(float(f-f0),.5*np.dot(r*t,t))
    np.testing.assert_allclose((g-g0).numpy(),r*t,atol=1e-15)
    with pytest.warns(RuntimeWarning,match='provisional'):
        ic=D.plic(t,ridge=r,bandwidth=1,compute_politis=False)
    np.testing.assert_allclose(ic['sensitivity'],ic['J']+np.diag(r))
    np.testing.assert_allclose(ic['bias_nw'],D.B/D.N*np.trace(np.linalg.solve(ic['sensitivity'],ic['I_NW'])))


@pytest.mark.parametrize('count', [1,2,3])
def test_series_dependent_ridge_defaults(count):
    from mimm.ridge import ridge_defaults, design_path_ridge, design_refit_ridge
    from experiments.multitrial_mimm import make_trial_design, pool_factory
    from experimental.pac.design import PACDesign
    from experimental.pac.run import path_ridge
    pytest.importorskip('torch')
    x=np.random.default_rng(12).normal(size=(count,12,4))
    expected=(PATH_SELF,PATH_OTHER,REFIT) if count==1 else (0.,0.,0.)
    assert ridge_defaults(count)==expected
    assert ridge_defaults(count,0.,.2,.3)==(0.,.2,.3)
    for data in ([x,x[0]] if count==1 else [x]):
        D=make_trial_design(data,phase_amplitude_features,1,device='cpu',design_mode='matrix-free')
        np.testing.assert_array_equal(design_path_ridge(D),edge_ridge(2,1,2,*expected[:2]))
        np.testing.assert_array_equal(design_refit_ridge(D),np.full(D.k,expected[2]))
        np.testing.assert_array_equal(design_refit_ridge(D,.01),np.full(D.k,.01))
        P=pool_factory(data,lambda r:PACDesign(r,1,device='cpu',design_mode='matrix-free'))
        np.testing.assert_array_equal(path_ridge(P),edge_ridge(2,1,2,*expected[:2]))
