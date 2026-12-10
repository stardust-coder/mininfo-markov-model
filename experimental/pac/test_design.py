"""Run from the repository root: python -m pytest experimental/pac/test_design.py"""
from functools import partial
import numpy as np
import pytest
import torch
from mimm.features import phase_amplitude_features
from mimm.torch_backend import TorchDesign
from .design import PACDesign, features
from .run import select


@pytest.mark.parametrize('model,n_fixed', [(1,0),(2,15),(3,75),(4,10),(5,5)])
def test_model(model, n_fixed, tmp_path):
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    x = np.column_stack((rng.uniform(-np.pi,np.pi,(25,5)),rng.uniform(.5,2,(25,5))))
    d = PACDesign(x,model,device='cpu',design_mode='cached',chunk_size=64)
    ref = TorchDesign(x,partial(features,model=model),device='cpu',design_mode='cached',chunk_size=64)
    np.testing.assert_allclose(d._dense.numpy(),ref._dense.numpy(),atol=1e-12)
    if model == 1:
        base = TorchDesign(x,phase_amplitude_features,device='cpu',design_mode='cached',chunk_size=64)
        np.testing.assert_allclose(d._dense.numpy(),base._dense.numpy(),atol=1e-12)
    assert d.k == 50+n_fixed
    rows,b,adj,W,Wr = select(d,tmp_path,n_alphas=5,alpha_min_ratio=.01)
    assert all(r['status']=='ok' for r in rows)
    assert rows[0]['n_edges']==0
    assert all(r['n_parameters']==2*r['n_edges']+n_fixed for r in rows)
    assert adj.sum()==b['n_edges']
    assert (tmp_path/f"n_edges={b['n_edges']}.txt").is_file()
    for r in rows:
        with np.load(tmp_path/'plic_statistics'/r['statistics_file']) as s:
            assert s['J'].shape==(r['n_parameters'],)*2
            assert s['I_NW'].shape==s['J'].shape
            np.testing.assert_array_equal(s['columns'][-n_fixed:] if n_fixed else [],np.arange(50,50+n_fixed))
            np.testing.assert_allclose(r['plic_nw'],-2*r['loglik']+2*r['bias_nw'])


def test_zero_weight_prox(tmp_path):
    torch.set_num_threads(1)
    x=np.random.default_rng(7).normal(size=(12,4))
    d=PACDesign(x,2,design_mode='matrix-free',chunk_size=10)
    groups=np.arange(d.k); weights=np.ones(d.k); weights[-1]=0
    fit=d.fit(alpha=10.,groups=groups,weights=weights,l2=1e-5,tol=1e-7)
    assert fit.success
    assert np.all(fit.x[:-1]==0)
    _,g=d.smooth(fit.x,1e-5)
    assert abs(float(g[-1]))<=1e-7


@pytest.mark.parametrize('model', [2,3,4,5])
def test_smooth_nuisance(model):
    torch.set_num_threads(1)
    rng = np.random.default_rng(11)
    t = np.arange(160)/250
    phase = 2*np.pi*t[:,None]*rng.uniform(.5,1.5,5)+rng.uniform(-3,3,5)
    amp = 10+5*np.sin(2*np.pi*t[:,None]*rng.uniform(1,4,5)+rng.uniform(-3,3,5))
    d = PACDesign(np.column_stack((phase,amp)),model,device='cpu',design_mode='cached',chunk_size=2048)
    sub = d.restrict(np.arange(50,d.k))
    fit = sub.fit_refit(l2=1e-5,x0=np.zeros(sub.k),tol=1e-8,max_iter=200)
    assert fit.success, fit.message
    _, g = sub.smooth(fit.x,1e-5)
    assert float(g.abs().max()) <= 1e-8
    assert fit.refit_solver == 'damped-newton'


def test_figures_and_replot(tmp_path):
    from .reporting import figures
    import csv
    torch.set_num_threads(1)
    x=np.random.default_rng(8).normal(size=(20,4))
    d=PACDesign(x,4,device='cpu',design_mode='cached',chunk_size=64)
    rows,best,adj,W,Wr=select(d,tmp_path,n_alphas=3,alpha_min_ratio=.01)
    # Exercise zero-PAC selection and the CSV reload path.
    with (tmp_path/'path.csv').open(newline='') as f: loaded=list(csv.DictReader(f))
    zero=np.zeros_like(adj)
    figures(tmp_path,loaded,rows[0],zero,zero,zero)
    for name in ('plic_path.png','network.png','nuisance_path.png'):
        assert (tmp_path/'figures'/name).stat().st_size > 1000
