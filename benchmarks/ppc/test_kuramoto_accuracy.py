import csv
import json
import numpy as np
import pytest
from .kuramoto_accuracy import evaluate, metrics, summarize


def test_direction_and_self_edges():
    truth = np.array([[0, 1], [0, 0]])
    pred = np.array([[1, 0], [1, 1]])
    assert metrics(pred, truth)['f1'] == 0
    assert metrics(pred, truth)['hamming'] == 2
    assert metrics(pred, truth, True)['f1'] == 1


def test_dense_oracle_and_negative_te(tmp_path):
    truth = np.array([[0, 1, 0], [0, 0, 0], [0, 0, 0]])
    W = np.array([[100, .03, .01], [-.1, 100, .02], [-.2, -.01, 100]])
    np.savez(tmp_path/'best_model.npz', weights=W, adjacency=W>.5)
    r=evaluate(tmp_path,'artg_dense_te',truth)
    assert r['directed_f1']==0
    assert r['directed_oracle_f1']==1
    assert r['directed_oracle_value']==.02
    assert r['n_candidates']==4


@pytest.mark.parametrize('method',['mimm','artg_sparse','fourier_var','phase_dynamics'])
def test_sparse_oracle_excludes_failed(tmp_path,method):
    truth=np.array([[0,1],[0,0]])
    selected=np.array([[1,0],[0,1]])
    records=[dict(alpha=1.,status='ok',active_groups='[0,3]'),
             dict(alpha=.1,status='refit_failed',active_groups='[0,1,3]'),
             dict(alpha=.01,status='ok',active_groups='[0,1,2,3]')]
    with (tmp_path/'path.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0]); w.writeheader(); w.writerows(records)
    (tmp_path/'config.json').write_text(json.dumps(dict(order=1,group_mode='edge')))
    lag=np.array([selected,[[1,1],[0,1]],[[1,1],[1,1]]])[:,None]
    np.savez(tmp_path/'path.npz',valid=[True,False,True],adjacency_lag_path=lag)
    np.savez(tmp_path/'best_model.npz',adjacency=selected)
    r=evaluate(tmp_path,method,truth)
    assert r['n_valid_candidates']==2 and r['directed_oracle_index']==2
    assert r['directed_oracle_f1']==pytest.approx(2/3)
    assert r['skeleton_oracle_f1']==1


def test_undirected_no_oracle(tmp_path):
    np.savez(tmp_path/'best_model.npz',adjacency=[[0,1],[1,0]])
    r=evaluate(tmp_path,'plv',np.array([[0,1],[0,0]]))
    assert r['skeleton_f1']==1 and 'directed_f1' not in r and 'skeleton_oracle_f1' not in r


def test_summary_sample_sd_and_missing():
    r=summarize([dict(method='mimm',status='ok',directed_f1=.5),
                 dict(method='mimm',status='ok',directed_f1=1.),
                 dict(method='mimm',status='failed')],['mimm'],3)[0]
    assert r['directed_f1_mean']==.75
    assert r['directed_f1_sd']==pytest.approx(np.sqrt(.125))
    assert r['directed_f1_count']==2 and r['n_failed']==1
    assert r['skeleton_f1_mean'] is None
