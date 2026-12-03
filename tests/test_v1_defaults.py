"""Release defaults and explicit override regression tests."""
import inspect
import os
from pathlib import Path
import subprocess
import unittest
from mimm import select_plic, select_plic_parallel

ROOT = Path(__file__).resolve().parents[1]

class TestV1Defaults(unittest.TestCase):
    def test_shell_defaults_and_overrides(self):
        settings = {'DEVICES': ('--devices', 'cuda:0,cuda:1,cuda:2,cuda:3'),
                    'PARALLEL_MODE': ('--parallel-mode', 'block-warm'),
                    'DESIGN_MODE': ('--design-mode', 'cached'),
                    'CHUNK_SIZE': ('--chunk-size', '8192'),
                    'N_ALPHAS': ('--n-alphas', '81'),
                    'ALPHA_MIN_RATIO': ('--alpha-min-ratio', '1e-8'),
                    'REFINE_ROUNDS': ('--refine-rounds', '0'),
                    'PATH_SOLVER': ('--path-solver', 'prox-newton'),
                    'RELATIVE_TOL': ('--relative-tol', '1e-3'),
                    'TOL': ('--tol', '1e-6'), 'HAC': ('--hac', 'nw'),
                    'SAVE_LEVEL': ('--save-level', 'full'),
                    'CHECKPOINT_EVERY': ('--checkpoint-every', '1')}
        env = {k:v for k,v in os.environ.items() if k not in settings}
        def args():
            return subprocess.run(['bash','-c','source scripts/common.sh; printf "%s\\n" "${SPARSE[@]}"'], cwd=ROOT, env=env, check=True, capture_output=True, text=True).stdout.splitlines()
        a = args()
        for flag,value in settings.values():
            self.assertEqual(a[a.index(flag)+1], value)
        self.assertIn('--save-figures',a)
        self.assertIn('--save-log',a)
        env.update(DEVICES='cpu', DESIGN_MODE='auto', N_ALPHAS='5', REFINE_ROUNDS='2', TOL='1e-8', SAVE_LEVEL='standard', CHECKPOINT_EVERY='0')
        a = args()
        for key in ('DEVICES','DESIGN_MODE','N_ALPHAS','REFINE_ROUNDS','TOL','SAVE_LEVEL','CHECKPOINT_EVERY'):
            flag = settings[key][0]
            self.assertEqual(a[a.index(flag)+1],env[key])

    def test_api_defaults(self):
        for fn in (select_plic,select_plic_parallel):
            p=inspect.signature(fn).parameters
            self.assertEqual(p['n_alphas'].default,81)
            self.assertEqual(p['alpha_min_ratio'].default,1e-8)
            self.assertEqual(p['tol'].default,1e-6)
        p=inspect.signature(select_plic_parallel).parameters
        self.assertEqual(p['refine_rounds'].default,0)
        self.assertEqual(p['relative_tol'].default,1e-3)
        self.assertEqual(p['mode'].default,'block-warm')
        self.assertEqual(p['design_mode'].default,'auto')
