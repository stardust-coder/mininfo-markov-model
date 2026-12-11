import csv
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.candidate_figures import path_entries, render_saved_run, write_figures


def read_index(out):
    with (out/'all_figures'/'index.csv').open(newline='') as f:
        return list(csv.DictReader(f))


def test_mimm_candidates_and_replot(tmp_path):
    from experiments.reporting import figures_sparse
    rows = [dict(index=0, alpha=1., status='ok', active_groups=[], plic_nw=10., n_parameters=0),
            dict(index=1, alpha=.5, status='ok', active_groups=[1, 6], plic_nw=5., n_parameters=4),
            dict(index=2, alpha=.2, status='ok', active_groups=[1, 6], plic_nw=5., n_parameters=4),
            dict(index=3, alpha=.1, status='refit_failed', active_groups=[0, 1, 6]),
            dict(index=4, alpha=.05, status='path_failed', active_groups=[])]
    alphas = np.array([r['alpha'] for r in rows]); dim=2; order=2
    result = SimpleNamespace(alphas=alphas, alpha_max=1., theta_path=np.zeros((5,2,2,2,2)),
                             records=rows, best_index=1, criterion='plic_nw')
    lag = np.zeros((2,2,2), int); lag[0,0,1]=1; lag[1,1,0]=1
    A = lag.any(0).astype(int); W=lag.astype(float)
    figures_sparse(tmp_path,result,A,A,A,'phase-difference',group_mode='edge-lag',
                   lag_weights=(W,W),lag_adjacency=lag)
    manifest = read_index(tmp_path)
    assert len(manifest)==5 and sum(bool(r['filename']) for r in manifest)==4
    assert manifest[0]['n_edges']=='0' and manifest[1]['n_edges']=='2'
    assert manifest[1]['n_lag_edges']=='2' and manifest[1]['selected']=='True'
    assert manifest[2]['filename']!=manifest[1]['filename']
    assert manifest[3]['status']=='refit_failed' and manifest[3]['filename']
    assert manifest[4]['status']=='path_failed' and not manifest[4]['filename']
    assert (tmp_path/'figures'/'network.png').is_file()
    for r in manifest[:4]: assert (tmp_path/'all_figures'/r['filename']).stat().st_size>100
    (tmp_path/'config.json').write_text(json.dumps(dict(features='phase-difference', group_mode='edge-lag', order=order)))
    (tmp_path/'summary.json').write_text(json.dumps(dict(criterion='plic_nw',best_index=1)))
    with (tmp_path/'path.csv').open('w',newline='') as f:
        keys=list(dict.fromkeys(k for row in rows for k in row))
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)
    np.savez(tmp_path/'path.npz',alphas=alphas,theta_path=result.theta_path)
    np.savez(tmp_path/'best_model.npz',weights=A,adjacency=A,theta=np.zeros((order,dim,dim,2)))
    render_saved_run(tmp_path)
    assert read_index(tmp_path)==manifest
    (tmp_path/'all_figures'/'keep.png').touch()
    write_figures(tmp_path,path_entries(rows[:1],0,dim,order,'edge-lag','plic_nw'),group_mode='edge-lag')
    assert len(list((tmp_path/'all_figures').glob('candidate_*.png')))==1
    assert (tmp_path/'all_figures'/'keep.png').exists()


@pytest.mark.parametrize('method,opts,expected',[
    ('artg_sparse',(),3), ('artg_sparse_te',('--te-threshold','.01'),4),
    ('artg_dense',('--artg-threshold','.5'),'sweep'), ('artg_dense',(),'sweep'),
    ('artg_dense_te',('--te-threshold','.01'),'sweep'), ('artg_dense_te',(),'sweep'),
    ('fourier_var',(),3), ('phase_dynamics',(),3), ('phase_te',(),None),
    ('plv',(),None), ('pli',(),None),
])
def test_ppc_candidates(tmp_path,monkeypatch,method,opts,expected):
    from .run import main
    rng=np.random.default_rng(18)
    x=rng.uniform(-np.pi,np.pi,(180,2))
    for t in range(1,len(x)): x[t,1]=rng.vonmises(x[t-1,0],2.)
    data=tmp_path/'data.npy'; np.save(data,x); out=tmp_path/method
    monkeypatch.setattr(sys,'argv',['ppc','--data',str(data),'--output',str(out),'--devices','cpu',
        '--method',method,'--n-alphas','3','--alpha-min-ratio','.05','--relative-tol','0',
        '--te-draws','8','--n-surrogates','9',*opts])
    main()
    assert (out/'figures'/'network.png').is_file()
    if expected is None:
        assert not (out/'all_figures').exists()
        return
    rows=read_index(out)
    if expected == 'sweep':
        with np.load(out/'best_model.npz') as z:
            W=z['weights']
            for r in rows:
                assert int(r['n_edges']) == (W > float(r['threshold'])).sum()
            assert sum(r['selected']=='True' for r in rows)==int('adjacency' in z)
        assert float(rows[0]['threshold'])==0.
        assert int(rows[-1]['n_edges'])==0
        expected=len(rows)
    assert len(list((out/'all_figures').glob('*.png')))==expected
    assert sum(bool(r['filename']) for r in rows)==expected
    if method=='artg_sparse_te':
        assert rows[-1]['kind']=='thresholded_te'
        assert all(r['kind']=='prediction_candidate' for r in rows[:-1])
    if expected==0: assert rows[0]['status']=='no_threshold'
    if method in ('artg_sparse','artg_sparse_te','fourier_var','phase_dynamics'):
        with np.load(out/'path.npz') as z:
            for r, lag in zip(rows,z['adjacency_lag_path']):
                assert int(r['n_edges'])==lag.any(0).sum()
        assert sum(r['selected']=='True' for r in rows[:3])==1


def test_threshold_entries():
    from experiments.candidate_figures import threshold_entries
    W=np.array([[2., .001],[-.1, .002]])
    rows=list(threshold_entries(W, W>.0015, .0015, 'te_nats'))
    cuts=[r[0]['threshold'] for r in rows]
    assert cuts==sorted(set(cuts))
    assert all(x in cuts for x in (0., .001, .0015, .002, 2.))
    assert sum(r[0]['selected'] for r in rows)==1
    assert all(np.array_equal(A,W>m['threshold']) for m,A,_ in rows)
    rows=list(threshold_entries(W,None,None,'te_nats',count=3,lower=.001,upper=.003))
    assert np.allclose([r[0]['threshold'] for r in rows],[.001,.002,.003])
    assert not any(r[0]['selected'] for r in rows)
