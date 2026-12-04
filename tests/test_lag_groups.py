import csv
import json
import os
import subprocess
import sys
import numpy as np
import pytest
from mimm import var_groups, torus_groups, phase_difference_groups, phase_amplitude_groups
from mimm.groups import _groups
from experiments.network_support import lag_support, support_counts

@pytest.mark.parametrize('fn,c', [(var_groups,1),(torus_groups,4),(phase_difference_groups,2),(phase_amplitude_groups,2)])
def test_labels_and_weights(fn,c):
    p,d=2,3
    old=fn(p,d).reshape(d,p,p,c)
    new=fn(p,d,'edge-lag').reshape(d,p,p,c)
    np.testing.assert_array_equal(old,np.broadcast_to(np.arange(p*p).reshape(1,p,p,1),old.shape))
    np.testing.assert_array_equal(new,np.broadcast_to(np.arange(d*p*p).reshape(d,p,p,1),new.shape))
    for mode,size in [('edge',d*c),('edge-lag',c)]:
        labels=fn(p,d,mode)
        ids,ix,w=_groups(labels.size,labels,None)
        np.testing.assert_allclose(w,np.sqrt(size))
        assert all(len(i)==size for i in ix)
    np.testing.assert_array_equal(fn(p,1),fn(p,1,'edge-lag'))

def test_support():
    rows=[dict(status='ok',active_groups=[1,5,7]),dict(status='path_failed',active_groups=[])]
    np.testing.assert_equal(support_counts(rows,2,2,'edge-lag'),[[2,np.nan],[1,np.nan],[3,np.nan],[2,np.nan]])
    assert lag_support([1],2,3,'edge')[:,0,1].all()
    assert lag_support([5],2,3,'edge-lag')[:,0,1].tolist()==[False,True,False]
    with pytest.raises(ValueError): lag_support([8],2,2,'edge-lag')

@pytest.mark.parametrize('mode',['edge','edge-lag'])
def test_cli_and_replot(tmp_path,mode):
    pytest.importorskip('torch'); pytest.importorskip('matplotlib')
    rng=np.random.default_rng(123)
    x=np.column_stack((rng.uniform(-np.pi,np.pi,(25,2)),rng.uniform(.5,2,(25,2))))
    data=tmp_path/'data.npy'; np.save(data,x)
    out=tmp_path/'fit'; env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    subprocess.run([sys.executable,'-m','experiments.sparse_plic','--data',str(data),'--output',str(out),'--features','phase-amplitude','--order','2','--group-mode',mode,'--n-alphas','5','--alpha-min-ratio','0.001','--device','cpu','--l2','.01','--refit-ridge','.01','--save-figures','--checkpoint-every','0','--save-level','standard'],check=True,env=env,capture_output=True,text=True)
    with (out/'path.csv').open() as f: rows=list(csv.DictReader(f))
    assert all(r['status']=='ok' for r in rows)
    for r in rows:
        mask=lag_support(json.loads(r['active_groups']),2,2,mode)
        assert int(r['n_parameters'])==2*mask.sum()
        assert int(r['n_edges'])==mask.any(axis=0).sum()
        assert int(r['n_lag_edges'])==mask.sum()
    with np.load(out/'best_model.npz') as z:
        assert z['adjacency_lag'].shape==(2,2,2)
        np.testing.assert_array_equal(z['adjacency'],z['adjacency_lag'].any(axis=0))
        np.testing.assert_allclose(z['weights'],np.linalg.norm(z['weights_lag'],axis=0))
        np.testing.assert_allclose(z['weights_refit'],np.linalg.norm(z['weights_refit_lag'],axis=0))
        assert np.all(z['theta_refit'][~z['adjacency_lag'].astype(bool)]==0)
    for name in ('network.png','plic_path.png','network_lagwise.png','lag_strength.png'):
        assert (out/'figures'/name).stat().st_size>0
    subprocess.run([sys.executable,'-m','experiments.replot_sparse',str(out)],check=True,env=env,capture_output=True,text=True)
    pytest.importorskip('networkx')
    from experiments.graph_analysis import run
    graph=run(out,figures=False)
    with (graph/'lagwise_weights.csv').open() as f: assert len(list(csv.DictReader(f)))==8
