import numpy as np
import pytest
from benchmarks.surrogates import adjust
from benchmarks.ppc.baselines import marginal as ppc
from benchmarks.pac.baselines import marginal as pac
from benchmarks.ppc.kuramoto_accuracy import ranking_metrics, evaluate


def test_adjustments():
    p=np.array([.01,.04,.03,np.nan])
    np.testing.assert_allclose(adjust(p,correction='bh'),[.04,.053333333333,.053333333333,np.nan])
    np.testing.assert_allclose(adjust(p,correction='holm'),[.04,.09,.09,np.nan])
    np.testing.assert_allclose(adjust(p,correction='by'),np.minimum(1,adjust(p)*sum(1/np.arange(1,5))))
    np.testing.assert_allclose(adjust(p,correction='none'),p)

@pytest.mark.parametrize('method',['plv','pli','phase_te'])
def test_ppc_joint(method):
    x=np.random.default_rng(42).uniform(-np.pi,np.pi,(80,3))
    a,w,p,q=ppc(x,method,n_surrogates=19,correction='max-stat')
    np.testing.assert_allclose(q,ppc(x,method,n_surrogates=19,correction='max-stat')[3])
    assert np.isnan(np.diag(q)).all()
    if method!='phase_te': np.testing.assert_allclose(q,q.T)
    assert np.all(q[np.isfinite(q)]>=.05)

@pytest.mark.parametrize('method',['tort_mi','glm_cfc'])
def test_pac_joint(method):
    rng=np.random.default_rng(3); x=np.c_[rng.uniform(-np.pi,np.pi,(250,2)),rng.uniform(.5,2,(250,2))]
    a,w,p,q=pac(x,method,n_surrogates=9,correction='max-stat')
    assert np.isfinite(q).all() and np.all(q>=.1)


def test_ranking_and_oracle(tmp_path):
    w=np.array([[0,.9,.1],[.2,0,.3],[.1,.2,0]])
    truth=w>.8
    assert ranking_metrics(w,truth)==dict(auroc=1.,auprc=1.)
    np.savez(tmp_path/'best_model.npz',weights=np.maximum(w,w.T),adjacency=np.zeros((3,3)))
    r=evaluate(tmp_path,'plv',truth)
    assert r['skeleton_oracle_f1']==r['skeleton_auprc']==1.
