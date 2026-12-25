import numpy as np
import pytest

from benchmarks.ppc.kuramoto_accuracy import summarize, print_summary


def test_mean_se_30_trials():
    values = np.linspace(0, 1, 30)
    rows = [dict(method='mimm_sparse', status='ok', directed_f1=x)
            for x in values]
    row = summarize(rows, ['mimm_sparse'], 30)[0]
    assert row['directed_f1_count'] == 30
    assert row['directed_f1_mean'] == pytest.approx(values.mean())
    assert row['directed_f1_sd'] == pytest.approx(values.std(ddof=1))
    assert row['directed_f1_se'] == pytest.approx(values.std(ddof=1)/np.sqrt(30))


def test_metric_specific_counts_and_missing(capsys):
    rows = [dict(method='plv', status='ok', skeleton_f1=0., skeleton_auroc=.8),
            dict(method='plv', status='ok', skeleton_f1=1., skeleton_auroc=np.nan),
            dict(method='plv', status='ok', skeleton_f1=np.inf),
            dict(method='plv', status='failed', skeleton_f1=.9)]
    summary = summarize(rows, ['plv'], 30)
    row = summary[0]
    assert row['n_ok'] == 3
    assert row['n_failed'] == 1
    assert row['skeleton_f1_count'] == 2
    assert row['skeleton_f1_se'] == pytest.approx(.5)
    assert row['skeleton_auroc_count'] == 1
    assert row['skeleton_auroc_se'] is None
    assert row['directed_f1_count'] == 0
    assert row['directed_f1_se'] is None
    print_summary(summary)
    assert 'Mean ± SE' in capsys.readouterr().out
