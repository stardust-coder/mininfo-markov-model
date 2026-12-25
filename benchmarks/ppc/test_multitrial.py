import numpy as np
import pytest
from experiments.trial_data import lag_targets, n_transitions, ic_warning
from .artg_fast import objectives
from .artg import design
from .artg_tic import hac
from .baselines import regression, marginal
from .artg_te import histories


def test_pooled_artg_derivatives():
    x=np.random.default_rng(12).uniform(-np.pi,np.pi,(3,24,2))
    np.testing.assert_allclose(design(x,2),np.concatenate([design(r,2) for r in x]))
    np.testing.assert_array_equal(lag_targets(x,2),x[:,2:].reshape(-1,2))
    b=np.random.default_rng(23).normal(size=10)
    f=objectives(x,2,'cpu')[0]
    separate=[objectives(r,2,'cpu')[0].evaluate(b) for r in x]
    for actual, expected in zip(f.evaluate(b),zip(*separate)):
        np.testing.assert_allclose(actual,np.mean(expected,axis=0),atol=1e-12)
    assert n_transitions(x,2)==66
    for a,c in zip(objectives(x[:1],2,'cpu')[0].evaluate(b),separate[0]):
        np.testing.assert_allclose(a,c)


def test_trial_hac():
    s=np.arange(16.).reshape(8,2); z=s-s.mean(axis=0)
    cross=sum(b[1:].T@b[:-1] for b in np.split(z,[4]))
    np.testing.assert_allclose(hac(s,1,[4,4]),(z.T@z+.5*(cross+cross.T))/8)
    assert not np.allclose(hac(s,1,[4,4]),hac(s,1))
    with pytest.raises(ValueError): hac(s,4,[4,4])


def test_other_ppc_trials():
    x=np.random.default_rng(1).uniform(-np.pi,np.pi,(2,40,2))
    for method,order in [('fourier_var',2),('phase_dynamics',1),('artg',1)]:
        fs,o,c,_=regression(x,order,method)
        b=np.arange(o+c*2*order)*.01
        fs0=[regression(r,order,method)[0][0](b) for r in x]
        for a,e in zip(fs[0](b),zip(*fs0)): np.testing.assert_allclose(a,np.mean(e,axis=0),atol=1e-12)
    z,y=histories(x,2)
    for actual,expected in zip((z,y),zip(*(histories(r,2) for r in x))):
        np.testing.assert_allclose(actual,np.concatenate(expected))
    for method in ('plv','pli','phase_te'):
        A,W,P,Q=marginal(x,method,n_surrogates=9,correction='max-stat')
        assert W.shape==(2,2) and np.isfinite(W).all()
        assert np.trace(A)==0
    with pytest.warns(RuntimeWarning,match='provisional'): ic_warning(x,'AIC')


def test_pac_pooled_mi():
    from benchmarks.pac.baselines import marginal
    x=np.zeros((2,36,2)); x[:,:,0]=np.linspace(-np.pi,np.pi,36,endpoint=False)+.01
    x[:,:,1]=np.random.default_rng(12).uniform(.1,3,(2,36))
    _,W,P,_=marginal(x,'tort_mi',bins=6,n_surrogates=11,seed=4)
    labels=np.floor(((x[:,:,0]+np.pi)%(2*np.pi))/(2*np.pi)*6).astype(int)
    def score(a):
        m=np.array([a[labels==i].mean() for i in range(6)]); p=m/m.sum()
        return (p*np.log(p*6)).sum()/np.log(6)
    obs=score(x[:,:,1]); np.testing.assert_allclose(W[0,0],obs,atol=1e-12)
    shifts=np.random.default_rng(4).integers(0,36,size=(11,2))
    null=[score(np.array([np.roll(a,int(k)) for a,k in zip(x[:,:,1],s)])) for s in shifts]
    from benchmarks.surrogates import rank_p
    np.testing.assert_allclose(P[0,0],rank_p(obs,np.array(null)))
