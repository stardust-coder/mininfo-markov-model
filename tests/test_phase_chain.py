import unittest
import numpy as np
from mimm.simulation import generate_5d_phase_timeseries_data, phase_benchmark_graph
from experiments.phase_chain_sparse import truth, metrics
from mimm.features import phase_difference_features

class PhaseChainTests(unittest.TestCase):
    def test_exact_transition(self):
        graph, offsets=phase_benchmark_graph()
        X=generate_5d_phase_timeseries_data(300,offsets=offsets,noisy_fraction=0,seed=42)
        np.testing.assert_array_equal(X,generate_5d_phase_timeseries_data(300,offsets=offsets,noisy_fraction=0,seed=42))
        A,theta=truth(graph,offsets,8,.2,0)
        self.assertEqual(A.sum(),5)
        self.assertTrue(metrics(A,A)['exact_including_self'])
        for j,i in graph:
            self.assertGreater(np.cos(X[1:,i]-X[:-1,j]-offsets[j]).mean(),.85)
        w=X[[1,0]]
        expected=.2*np.cos(w[0,0]-w[1,0])+sum(8*np.cos(w[0,i]-w[1,j]-off) for (j,i),off in zip(graph,offsets))
        self.assertAlmostEqual(theta.ravel()@phase_difference_features(w),expected)
    def test_mixture_and_validation(self):
        g,o=phase_benchmark_graph()
        self.assertIsNone(truth(g,o,8,.2,.05)[1])
        with self.assertRaises(ValueError): generate_5d_phase_timeseries_data(10,graph=[(0,5)])
        with self.assertRaises(ValueError): generate_5d_phase_timeseries_data(10,noisy_fraction=1.1)
