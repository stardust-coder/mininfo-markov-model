import tempfile, unittest, json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from mimm.criteria import _finish_plic
from experiments.reporting import prepare, checkpoint, restore
from experiments.recorded_mc import run
from mimm import torus_features,torus_groups,select_plic_parallel
try:
    import torch
except ImportError: torch=None

class TestReporting(unittest.TestCase):
    def test_mc_resume_and_statistics(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp); (out/'checkpoints').mkdir()
            args=SimpleNamespace(output=out,backend='numpy',devices='cpu',n=24,outer=3,inner=3,grid=32,ridge=.01,bandwidth=2,seed=43,theta_batch=2,row_chunk=128,inner_mode='shared',torch_threads=1,save_level='full',save_figures=False,checkpoint_every=2)
            a=run(1,args)
            (out/'checkpoints'/'case1_outer_0000001.pkl').unlink()
            (out/'checkpoints'/'case1_inner_0000001.pkl').unlink()
            b=run(1,args)
            for k in ('bias_mc','bias_mc_cv','bias_nw','bias_iid','oracle_tic_at_true'):
                np.testing.assert_allclose(a[k]['mean'] if isinstance(a[k],dict) else a[k],b[k]['mean'] if isinstance(b[k],dict) else b[k],atol=1e-9)
            with np.load(out/'case1_statistics'/'000001.npz') as z:
                c=_finish_plic(float(z['loglik']),z['J'],z['phi'],int(z['B']),int(z['N']),float(z['ridge']),int(z['bandwidth']))
                np.testing.assert_allclose(c['I_NW'],z['I_NW'])
                np.testing.assert_allclose(c['I'],z['I'])
            import csv
            with (out/'case1_replicates.csv').open() as f: rows=list(csv.DictReader(f))
            self.assertAlmostEqual(c['bias_nw'],float(rows[1]['bias_nw']))
            for r in rows:
                self.assertAlmostEqual(float(r['bias_mc_cv']),float(r['bias_mc'])-float(r['train_loglik_true'])+float(r['test_loglik_true_mean']))
    def test_config_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=SimpleNamespace(output=Path(tmp),checkpoint_every=1,resume=False,save_log=False,save_figures=False)
            prepare(a,{'data_sha256':'a'}); a.resume=True
            prepare(a,{'data_sha256':'a'})
            with self.assertRaises(ValueError): prepare(a,{'data_sha256':'b'})
    @unittest.skipIf(torch is None,'torch unavailable')
    def test_sparse_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp); cp=out/'checkpoints'; stats=out/'statistics'
            x=np.random.default_rng(12).normal(size=(18,2))
            kw=dict(groups=torus_groups(2,1),n_alphas=3,alpha_min_ratio=.2,l2=.2,refit_ridge=.2,tol=1e-6,refit_tol=1e-6,chunk_size=64,devices=('cpu','cpu'),mode='hybrid',checkpoint_dir=str(cp),stats_dir=str(stats))
            a=select_plic_parallel(x,torus_features,1,**kw)
            (cp/'path_1.pkl').unlink(); next(cp.glob('refit_*.pkl')).unlink()
            b=select_plic_parallel(x,torus_features,1,**kw)
            np.testing.assert_allclose(a.theta_path,b.theta_path); np.testing.assert_allclose(a.refit_path,b.refit_path)
            self.assertEqual(a.best_index,b.best_index)
            self.assertAlmostEqual(a.best_plic,b.best_plic)
            self.assertTrue(all(v is not None for v in b.histories))
            with np.load(stats/b.records[b.best_index]['statistics_file']) as z:
                c=_finish_plic(float(z['loglik']),z['J'],z['phi'],int(z['B']),int(z['N']),float(z['ridge']),int(z['bandwidth']))
                self.assertAlmostEqual(c['plic_nw'],b.best_plic)
