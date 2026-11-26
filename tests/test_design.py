import unittest
import numpy as np
from mimm import build_design, pair_indices, var_features, torus_features, torus_groups

class TestDesign(unittest.TestCase):
    def test_backends(self):
        x=np.random.default_rng(9).normal(size=(17,3))
        for d in (1,2,3):
            for h in (var_features,torus_features):
                for endpoint in ('interior','official'):
                    kw=dict(endpoint=endpoint,chunk_size=7)
                    ref=build_design(x,h,d,backend='reference',**kw)
                    for b in ('local','vectorized'):
                        np.testing.assert_allclose(build_design(x,h,d,backend=b,**kw),ref,atol=1e-12)
    def test_groups(self):
        g=torus_groups(3,2).reshape(2,3,3,4)
        np.testing.assert_array_equal(g[0],g[1]); self.assertEqual(len(np.unique(g)),9)
    def test_sample(self):
        x=np.random.default_rng(2).normal(size=(20,2)); pairs=pair_indices(20,2,10,42)
        np.testing.assert_allclose(build_design(x,torus_features,2,pairs=pairs),build_design(x,torus_features,2,max_pairs=10,seed=42),atol=1e-12)
