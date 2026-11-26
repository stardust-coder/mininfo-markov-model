import tempfile, unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from experiments.reporting import edge_counts, alpha_axis, figures_sparse
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
except ImportError:
    plt=None

class PlotTests(unittest.TestCase):
    def test_counts(self):
        rows=[dict(status='ok',active_groups=[0,1,3]),dict(status='ok',active_groups=[2]),dict(status='path_failed',active_groups=[]),dict(status='refit_failed',active_groups=[0])]
        a,b=edge_counts(rows,2)
        np.testing.assert_equal(a,[3,1,np.nan,1]); np.testing.assert_equal(b,[1,1,np.nan,0])
    @unittest.skipIf(plt is None,'matplotlib unavailable')
    def test_figures(self):
        rows=[dict(status='ok',active_groups=[],plic_nw=10,plic_iid=9),dict(status='ok',active_groups=[0,1],plic_nw=5,plic_iid=4),dict(status='ok',active_groups=[2,3],plic_nw=6,plic_iid=5),dict(status='path_failed',active_groups=[])]
        result=SimpleNamespace(alphas=np.array([1.,.1,.01,0.]),alpha_max=1.,best_index=1,records=rows,theta_path=np.zeros((4,8)))
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp); (out/'figures').mkdir(); (out/'figures'/'weights.png').touch()
            for features in ('phase-difference','phase-amplitude'):
                from matplotlib.figure import Figure
                original=Figure.savefig
                def inspect(fig, filename, *args, **kwargs):
                    if Path(filename).name=='plic_path.png':
                        self.assertEqual(len(fig.axes),9)
                        self.assertEqual(sum('nonempty models' in ax.get_title() for ax in fig.axes),4)
                        self.assertEqual(fig.axes[-1].get_title(),'PLIC components (nonempty models)')
                        self.assertEqual(fig.axes[3].get_ylim(),fig.axes[4].get_ylim())
                        self.assertLess(fig.axes[3].get_ylim()[1], 10)
                        self.assertTrue(np.isnan(fig.axes[3].lines[0].get_ydata()[0]))
                        self.assertTrue(np.isfinite(fig.axes[0].lines[0].get_ydata()[0]))
                    return original(fig,filename,*args,**kwargs)
                with patch.object(Figure,'savefig',inspect):
                    figures_sparse(out,result,np.ones((2,2)),np.ones((2,2)),np.eye(2),features)
                self.assertEqual(sorted(p.name for p in (out/'figures').glob('*.png')),['network.png','plic_path.png'])
        fig,ax=plt.subplots(); np.testing.assert_equal(alpha_axis(ax,[0],0),[0]); self.assertEqual(ax.get_xscale(),'linear'); plt.close(fig)
