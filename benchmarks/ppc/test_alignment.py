import numpy as np
import pytest
from .selection import group_indices, group_weights, select
from .artg_fast import objectives
from .artg import design, objective
from .devices import assigned_devices, target_map

@pytest.mark.parametrize('form,c',[('difference',2),('full',4)])
@pytest.mark.parametrize('mode',['edge','edge-lag'])
def test_group_alignment(form,c,mode):
    rng=np.random.default_rng(123)
    x=rng.uniform(-np.pi,np.pi,(320,2))
    for t in range(2,len(x)): x[t,1]=rng.vonmises(x[t-2,0],3)
    gs=group_indices(2,2,c,2,mode)
    assert len(gs)==(2 if mode=='edge' else 4)
    w=group_weights(gs,'sqrt-size')[0]
    assert w==np.sqrt(c*(2 if mode=='edge' else 1))
    f=objectives(x,2,'cpu',form)
    opts=dict(n_alphas=5,alpha_min_ratio=.02,relative_tol=0.)
    a=select(f,2,2,c,2,[gs]*2,len(x)-2,**opts)
    b=select(f,2,2,c,2,[gs]*2,len(x)-2,weight_mode='sqrt-size',**opts)
    np.testing.assert_allclose(a[0],b[0]*w)
    np.testing.assert_allclose(a[3],b[3],atol=1e-7)
    np.testing.assert_array_equal(a[5],b[5])
    assert b[2][0]['n_groups']==0
    assert b[2][b[6]]['n_parameters']==b[5][b[6]].sum()
    if mode=='edge-lag':
        D=design(x,2,form); y=np.stack([np.cos(x[2:]),np.sin(x[2:])],-1)
        fs=[objective(D,y[:,i]) for i in range(2)]
        z=select(fs,2,2,c,2,[gs]*2,len(x)-2,weight_mode='sqrt-size',**opts)
        np.testing.assert_array_equal(z[5][z[6]],b[5][b[6]])
        np.testing.assert_allclose(z[2][z[6]]['aic'],b[2][b[6]]['aic'],atol=1e-6)

def test_device_assignment():
    from types import SimpleNamespace
    ds=assigned_devices('cuda:0,cuda:2',5)
    assert ds==['cuda:0','cuda:2','cuda:0','cuda:2','cuda:0']
    assert target_map([SimpleNamespace(device=d) for d in ds],lambda i:i*i)==[0,1,4,9,16]
    with pytest.raises(ValueError): assigned_devices('cuda:0,cuda:0',2)


def test_cli_path_outputs(tmp_path,monkeypatch):
    import sys,json
    from .run import main
    data=tmp_path/'data.npy'; np.save(data,np.random.default_rng(17).uniform(-np.pi,np.pi,(180,2)))
    def run(method,out,extra=()):
        monkeypatch.setattr(sys,'argv',['ppc','--data',str(data),'--output',str(out),'--devices','cpu','--method',method,'--n-alphas','3','--alpha-min-ratio','.02','--order','2','--te-draws','8',*extra])
        main()
    for method in ('artg_dense','artg_dense_te'):
        out=tmp_path/method; (out/'figures').mkdir(parents=True)
        for f in ('path.csv','path.npz','figures/aic_path.png'): (out/f).touch()
        run(method,out)
        assert not any((out/f).exists() for f in ('path.csv','path.npz','figures/aic_path.png'))
    for method in ('artg_sparse','artg_sparse_te'):
        out=tmp_path/method
        run(method,out,('--group-mode','edge-lag','--weights','sqrt-size'))
        assert all((out/f).is_file() for f in ('path.csv','path.npz','figures/aic_path.png'))
        config=json.loads((out/'config.json').read_text()); assert config['group_mode']=='edge-lag' and config['group_weights']=='sqrt-size' and config['devices']==['cpu']
        with np.load(out/'path.npz') as z:
            assert z['adjacency_lag_path'].shape==(3,2,2,2)
            assert np.array_equal(z['n_groups'],z['adjacency_lag_path'].sum(axis=(1,2,3)))
    with pytest.raises(SystemExit): run('artg',tmp_path/'invalid')
    with pytest.raises(SystemExit): run('artg_dense',tmp_path/'artg_sparse')
