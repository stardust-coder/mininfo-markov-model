"""Regenerate sparse figures from standard/full saved results, without fitting."""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from .reporting import figures_sparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='Sparse output directory or artificial experiment directory')
    args = parser.parse_args()
    out = args.directory
    if not (out/'path.csv').is_file() and (out/'fit').is_dir():
        out = out/'fit'
    needed = ['path.csv','path.npz','best_model.npz','summary.json','config.json']
    missing = [name for name in needed if not (out/name).is_file()]
    if missing:
        parser.error(f'{out}: missing {", ".join(missing)} (standard/full saved results required)')
    with (out/'path.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r['active_groups'] = json.loads(r['active_groups'])
        for key in ('plic_nw','plic_politis','bias_politis','plic_iid','loglik','bias_nw','bias_iid','n_parameters'):
            r[key] = float(r[key]) if r.get(key) else np.nan
        r['refinement_round'] = int(r.get('refinement_round') or 0)
    summary = json.loads((out/'summary.json').read_text())
    config = json.loads((out/'config.json').read_text())
    with np.load(out/'path.npz', allow_pickle=False) as path, np.load(out/'best_model.npz', allow_pickle=False) as best:
        if len(rows) != len(path['alphas']) or any(int(r['index']) != i for i,r in enumerate(rows)):
            parser.error('path.csv and path.npz candidate order/length mismatch')
        if not np.allclose([float(r['alpha']) for r in rows],path['alphas'],rtol=1e-12,atol=0):
            parser.error('path.csv and path.npz lambda mismatch')
        result = SimpleNamespace(alphas=path['alphas'],alpha_max=float(path['alpha_max']),theta_path=path['theta_path'],records=rows,best_index=int(summary['best_index']),criterion=config.get('criterion','plic_nw'))
        from .network_support import lag_support
        mode=config.get('group_mode','edge')
        theta,refit=best['theta'],best['theta_refit']
        support=lag_support(rows[result.best_index]['active_groups'],theta.shape[1],theta.shape[0],mode)
        figures_sparse(out,result,best['weights'],best['weights_refit'],best['adjacency'],config['features'],group_mode=mode,lag_weights=(np.linalg.norm(theta,axis=-1),np.linalg.norm(refit,axis=-1)),lag_adjacency=support)
    print(f'Figures regenerated: {out / "figures"}')


if __name__ == '__main__':
    main()
