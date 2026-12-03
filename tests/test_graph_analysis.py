import numpy as np
import pytest
from experiments.graph_analysis import make_graph,analyze,run


def test_orientation_efficiency():
    A=np.array([[0,0,0],[1,0,0],[0,1,0]])
    G=make_graph(A,A*2,['a','b','c']); g,n=analyze(G)
    assert G.has_edge('a','b') and not G.has_edge('b','a')
    assert g['global_efficiency']==pytest.approx(5/6)
    assert n[0]['out_degree']==1 and n[0]['in_degree']==0
    assert g['reciprocity']==0


def test_empty_and_diagonal(tmp_path):
    np.savez(tmp_path/'best_model.npz',adjacency=np.eye(2),weights=np.eye(2),weights_refit=np.eye(2))
    out=run(tmp_path,figures=False)
    assert (out/'diagonal.csv').is_file()
    assert (out/'binary_graph.graphml').is_file()
    assert 'binary,2,0,' in (out/'global_metrics.csv').read_text()
    with pytest.raises(FileExistsError): run(tmp_path,figures=False)
