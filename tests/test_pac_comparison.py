import csv
import sys
import numpy as np
from benchmarks.pac.compare import main


def test_pac_comparison_keeps_self_and_undefined(tmp_path, monkeypatch):
    folder=tmp_path/'model'; folder.mkdir()
    np.savez(folder/'best_model.npz',adjacency=[[1,np.nan],[0,1]])
    output=tmp_path/'comparison'
    monkeypatch.setattr(sys,'argv',['compare','--models',f'test={folder}','--output',str(output)])
    main()
    with (output/'comparison.csv').open() as f:
        row=next(csv.DictReader(f))
    assert row==dict(method='test',n_edges='2',within_channel='2',cross_channel='0',undefined='1')
    assert (output/'comparison.png').is_file()
