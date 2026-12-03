import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from mimm.criteria import _finish_plic

class TestNWOnly(unittest.TestCase):
    def test_skip_and_reference(self):
        x=np.random.default_rng(24).normal(size=(30,4)); J=np.diag([1.,2.,3.,4.]); B=435
        with patch('mimm.criteria.politis_hac',side_effect=AssertionError('must not call')):
            a=_finish_plic(-5,J,x,B,30,.01,4,compute_politis=False)
        b=_finish_plic(-5,J,x,B,30,.01,4)
        self.assertFalse(a['politis_computed']); self.assertNotIn('I_POLITIS',a)
        self.assertAlmostEqual(a['plic_nw'],b['plic_nw'])
        self.assertAlmostEqual(a['bias_nw'],B/30*np.trace(np.linalg.solve(J+.01*np.eye(4),a['I_NW'])))
        self.assertEqual(a['nw_rank_upper_bound'],4)
    def test_selection_and_statistics(self):
        try: import torch
        except ImportError: self.skipTest('torch unavailable')
        from mimm import select_plic_parallel,var_features,var_groups
        x=np.random.default_rng(12).normal(size=(20,2))
        with tempfile.TemporaryDirectory() as tmp, patch('mimm.criteria.politis_hac',side_effect=AssertionError('must not call')):
            r=select_plic_parallel(x,var_features,1,var_groups(2,1),devices=('cpu',),n_alphas=3,alpha_min_ratio=.1,l2=.1,refit_ridge=.1,hac='nw',stats_dir=tmp)
            self.assertGreaterEqual(r.best_index,0)
            for row in r.records:
                if row['status']=='ok':
                    self.assertFalse(row['politis_computed']); self.assertNotIn('plic_politis',row)
                    self.assertEqual(row['plic_politis_seconds'],0.)
                    with np.load(Path(tmp)/row['statistics_file']) as z:
                        self.assertNotIn('I_POLITIS',z); self.assertIn('I_NW',z)
            self.assertEqual(r.timing['plic_politis_seconds_worker_sum'],0.)
