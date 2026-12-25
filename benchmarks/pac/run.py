"""CLI for marginal PAC baselines."""
import argparse
import json
from pathlib import Path
import numpy as np
from experiments.trial_data import load_series, trials, metadata
from benchmarks.surrogates import CORRECTIONS
from .baselines import marginal
from experiments.reporting import sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--method', required=True, choices=['tort_mi','glm_cfc'])
    p.add_argument('--correction', choices=CORRECTIONS, default='bh')
    p.add_argument('--n-surrogates', type=int, default=999)
    p.add_argument('--bins', type=int, default=18)
    p.add_argument('--knots', type=int, default=10)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--significance', type=float, default=.05)
    p.add_argument('--no-figures', action='store_true')
    a = p.parse_args()
    try: x = load_series(a.data)
    except ValueError as exc: p.error(str(exc))
    a.output.mkdir(parents=True, exist_ok=True)
    if any(a.output.iterdir()): p.error('Use an empty output directory')
    A,W,P,Q = marginal(x,a.method,n_surrogates=a.n_surrogates,bins=a.bins,
                        knots=a.knots,seed=a.seed,alpha=a.significance,correction=a.correction)
    np.savez_compressed(a.output/'best_model.npz', adjacency=A, weights=W,
                        pvalues=P,pvalues_adjusted=Q, criterion=a.correction+'_circular_shift')
    cfg = dict(vars(a),data=str(a.data),output=str(a.output),data_sha256=sha256(a.data),
               effective_surrogates=a.n_surrogates if x.ndim==3 else min(a.n_surrogates,len(x)-1),
               joint_surrogates=a.n_surrogates if a.correction=='max-stat' else None,lag=0,
               orientation='amplitude_target_by_phase_source')
    cfg.update(metadata(x))
    (a.output/'config.json').write_text(json.dumps(cfg,indent=2))
    summary = dict(method=a.method,criterion=a.correction+'_circular_shift',n_edges=int(np.nansum(A)),n_undefined=int(np.isnan(A).sum()))
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2))
    if not a.no_figures:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
        for ax,m,title in zip(axes,(W,Q,A),(a.method,a.correction+' p','Adjacency')):
            im=ax.imshow(np.ma.masked_invalid(m),vmin=0,vmax=None if title==a.method else 1)
            ax.set(title=title,xlabel='Phase source',ylabel='Amplitude target')
            fig.colorbar(im,ax=ax)
        dest=a.output/'figures'; dest.mkdir()
        fig.savefig(dest/'network.png',dpi=160); plt.close(fig)
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
