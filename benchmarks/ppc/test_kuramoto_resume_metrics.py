import json
import csv
import numpy as np
import pytest
from experiments.kuramoto_metrics import metrics
from experiments.kuramoto_sparse import simulate, evaluate
from benchmarks.ppc.kuramoto_resume import restore, replace_row, output_lock


def test_metrics():
    truth = np.array([[0, 1], [0, 0]])
    assert metrics(truth.T, truth)['f1'] == 0
    assert metrics(truth.T, truth, True)['f1'] == 1
    assert evaluate(truth, truth)['f1'] == 1
    assert metrics(np.zeros((2,2)), np.zeros((2,2)))['f1'] == 0


def test_noise():
    x, k, *_ = simulate(3, T=.1, burn_in=0)
    y, l, *_ = simulate(3, T=.1, burn_in=0, noise_correlation=0.)
    assert np.array_equal(x, y) and np.array_equal(k, l)
    z, m, *_ = simulate(3, T=.1, burn_in=0, noise_correlation=.5)
    assert np.array_equal(k, m) and not np.array_equal(x, z)
    with pytest.raises(ValueError):
        simulate(3, T=.1, noise_correlation=-.1)


def test_resume(tmp_path):
    cfg = dict(seeds=[0,1], methods=['plv'], method_configs={'plv': {}})
    (tmp_path/'config.json').write_text(json.dumps(cfg))
    with (tmp_path/'per_seed.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['seed','method','status','skeleton_f1'])
        w.writeheader()
        w.writerow(dict(seed=0, method='plv', status='ok', skeleton_f1=.5))
        w.writerow(dict(seed=1, method='plv', status='failed'))
    with pytest.raises(ValueError):
        restore(tmp_path, cfg, False)
    rows = restore(tmp_path, cfg, True)
    assert len(rows) == 2 and 'skeleton_f1' not in rows[1]
    replace_row(rows, dict(seed=1, method='plv', status='ok', skeleton_f1=1.))
    assert len(rows) == 2 and all(r['status']=='ok' for r in rows)
    with pytest.raises(ValueError):
        restore(tmp_path, dict(cfg, seeds=[0]), True)
    with output_lock(tmp_path):
        with pytest.raises(ValueError):
            with output_lock(tmp_path):
                pass
