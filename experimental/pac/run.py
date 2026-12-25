"""Single-device full-pair PAC experiment; no changes to the core MIMM."""
import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from mimm.path_newton import fit_path
from mimm.parallel_selection import _refit
from experiments.reporting import atomic, json_write, sha256, environment
from .design import PACDesign
from mimm.ridge import edge_ridge, ridge_vector, PATH_SELF, ridge_defaults, design_refit_ridge


def path_ridge(D):
    if len(getattr(D, "parts", (D,))) > 1:
        return np.zeros(D.k)
    p, model = D.p, D.model
    blocks = [edge_ridge(p,1,2)]
    if model in (2,3,4):
        blocks.append(edge_ridge(p,1,2) if model==3 else np.full(2*p,PATH_SELF))
    if model in (2,3,5):
        blocks.append(edge_ridge(p,1,1) if model==3 else np.full(p,PATH_SELF))
    return ridge_vector(np.concatenate(blocks),D.k)


def select(D, out, *, n_alphas=81, alpha_min_ratio=1e-8, l2=None,
           refit_ridge=None, tol=1e-6, relative_tol=1e-3, refit_tol=1e-7,
           max_iter=5000, refit_max_iter=2000, bandwidth=None, path_solver='prox-newton'):
    l2=path_ridge(D) if l2 is None else ridge_vector(l2,D.k)
    refit_ridge=design_refit_ridge(D,refit_ridge)
    p = D.p
    kpac = 2*p*p
    fixed = np.arange(kpac, D.k)
    groups = np.r_[np.repeat(np.arange(p*p), 2), np.arange(p*p, p*p+len(fixed))]
    weights = np.r_[np.ones(p*p), np.zeros(len(fixed))]
    x0 = np.zeros(D.k)
    if len(fixed):
        baseline = D.restrict(fixed).fit_refit(l2=l2[fixed], x0=x0[fixed], max_iter=refit_max_iter, tol=min(refit_tol, tol)*0.1)
        if not baseline.success:
            raise RuntimeError(f'Nuisance baseline failed: KKT={baseline.kkt_residual}, iterations={baseline.nit}, {baseline.message}')
        x0[fixed] = baseline.x
    _, grad = D.smooth(x0, l2)
    lm = float(torch.linalg.vector_norm(grad[:kpac].reshape(-1, 2), dim=1).max())
    if len(fixed):
        initial_tol = min(tol, relative_tol*lm) if relative_tol and lm > 0 else tol
        if float(grad[kpac:].abs().max()) > initial_tol:
            baseline = D.restrict(fixed).fit_refit(l2=l2[fixed], x0=x0[fixed], max_iter=refit_max_iter, tol=initial_tol*0.1)
            if not baseline.success:
                raise RuntimeError(f'Nuisance baseline failed at relative tolerance: KKT={baseline.kkt_residual}, iterations={baseline.nit}, {baseline.message}')
            x0[fixed] = baseline.x
            _, grad = D.smooth(x0, l2)
            lm = float(torch.linalg.vector_norm(grad[:kpac].reshape(-1, 2), dim=1).max())
    alphas = lm*np.geomspace(1., alpha_min_ratio, n_alphas) if lm else np.array([0.])
    path = np.full((len(alphas), D.k), np.nan)
    refits = path.copy()
    rows, cache = [], {}
    stats = out/'plic_statistics'
    stats.mkdir(exist_ok=True)
    for i, alpha in enumerate(alphas):
        eps = min(tol, relative_tol*alpha) if relative_tol and alpha > 0 else tol
        row = dict(index=i, alpha=float(alpha), status='path_failed', path_tolerance=float(eps))
        try:
            solve = (lambda **kw: fit_path(D, **kw)) if path_solver == 'prox-newton' else D.fit
            fit = solve(alpha=float(alpha), groups=groups, weights=weights, l2=l2, x0=x0, max_iter=max_iter, tol=eps)
            path[i] = fit.x
            row.update(path_kkt=float(fit.kkt_residual), path_iterations=int(fit.nit), path_solver=getattr(fit, 'path_solver', 'fista'))
            if fit.success and np.isfinite(fit.x).all():
                x0 = fit.x.copy()
                mask = np.any(x0[:kpac].reshape(-1, 2) != 0, axis=1)
                key = tuple(np.flatnonzero(mask).tolist())
                cols = np.r_[np.flatnonzero(np.repeat(mask, 2)), fixed]
                cross = int(mask.reshape(p,p).sum()-np.trace(mask.reshape(p,p)))
                row.update(active_groups=list(key), n_edges=len(key), n_cross_channel_edges=cross,
                           n_active_groups=len(key), n_lag_edges=len(key), n_cross_channel_lag_edges=cross,
                           n_parameters=len(cols), n_unpenalized_parameters=len(fixed), cache_hit=key in cache)
                if key not in cache or cache[key][0] is None:
                    row['cache_hit'] = False
                    cache[key] = _refit(D, cols, refit_ridge, bandwidth, refit_max_iter, refit_tol, stats_dir=stats, x0=x0[cols])
                theta, info = cache[key]
                row.update(info)
                if theta is not None:
                    refits[i] = 0.
                    refits[i, cols] = theta
            else:
                row['error'] = str(fit.message)
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            row['error'] = str(exc)
        rows.append(row)
        print(f"[{D.device}] {i+1}/{len(alphas)} alpha={alpha:.6g} edges={row.get('n_edges','-')} status={row['status']} PLIC={row.get('plic_nw','-')}", flush=True)
        # Persist progress even if the job is interrupted. No resume support.
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with (out/'path.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    atomic(out/'path.npz', lambda f: np.savez_compressed(f, alphas=alphas, theta_path=path, refit_path=refits))
    valid = [i for i,r in enumerate(rows) if r['status']=='ok']
    if not valid:
        raise RuntimeError('No converged PLIC candidate; inspect path.csv')
    i = min(valid, key=lambda i: rows[i]['plic_nw'])
    best = rows[i]
    adj = np.zeros((p,p), dtype=int); adj.flat[best['active_groups']] = 1
    theta = path[i,:kpac].reshape(1,p,p,2)
    theta_refit = refits[i,:kpac].reshape(1,p,p,2)
    W, Wr = np.linalg.norm(theta[0], axis=-1), np.linalg.norm(theta_refit[0], axis=-1)
    atomic(out/'best_model.npz', lambda f: np.savez_compressed(f, theta=theta, theta_refit=theta_refit,
        theta_full=path[i], theta_refit_full=refits[i], adjacency=adj, weights=W, weights_refit=Wr,
        adjacency_lag=adj[None], weights_lag=W[None], weights_refit_lag=Wr[None], group_mode='edge',
        model=D.model, nuisance_columns=fixed))
    json_write(out/'summary.json', dict(best=best, best_index=i, alpha_max=lm, n_candidates=len(rows), n_ok=len(valid)))
    text = 'group_mode=edge\n'+'\n'.join(f'{k}={best[k]}' for k in ('n_active_groups','n_edges','n_cross_channel_edges','n_lag_edges','n_cross_channel_lag_edges','n_parameters','n_unpenalized_parameters'))+'\n'
    atomic(out/f"n_edges={best['n_edges']}.txt", lambda f: f.write(text.encode()))
    import shutil
    def copy_stats(f):
        with (stats/best['statistics_file']).open('rb') as source:
            shutil.copyfileobj(source, f)
    atomic(out/'plic_statistics.npz', copy_stats)
    return rows, best, adj, W, Wr


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--model', type=int, choices=(1,2,3,4,5), default=2)
    p.add_argument('--device', default='cpu'); p.add_argument('--design-mode', default='cached', choices=('auto','cached','cpu-cache','matrix-free'))
    p.add_argument('--chunk-size', type=int, default=8192)
    p.add_argument('--path-solver', choices=('prox-newton','fista'), default='prox-newton')
    for name, typ, default in [('n-alphas',int,81),('alpha-min-ratio',float,1e-8),('l2',float,None),('refit-ridge',float,None),('tol',float,1e-6),('relative-tol',float,1e-3),('refit-tol',float,1e-7),('max-iter',int,5000),('refit-max-iter',int,2000),('bandwidth',int,None)]:
        p.add_argument('--'+name,type=typ,default=default)
    p.add_argument('--save-figures', action='store_true')
    a = p.parse_args(); torch.set_num_threads(1)
    from experiments.trial_data import load_series, trials, metadata, ic_warning
    from experiments.multitrial_mimm import pool_factory
    try:
        x=load_series(a.data)
        blocks=trials(x,4)
    except ValueError as exc: p.error(str(exc))
    a.refit_ridge=ridge_defaults(len(blocks),refit_ridge=a.refit_ridge)[2]
    if not np.isfinite([a.alpha_min_ratio,a.l2 if a.l2 is not None else 0.,a.refit_ridge,a.relative_tol,a.tol,a.refit_tol]).all() or a.n_alphas < 1 or not 0 < a.alpha_min_ratio <= 1 or min(a.l2 if a.l2 is not None else 0.,a.refit_ridge,a.relative_tol)<0 or min(a.tol,a.refit_tol)<=0 or min(a.max_iter,a.refit_max_iter)<1:
        p.error('Invalid optimization settings')
    ic_warning(x,'PLIC (experimental PAC)')
    a.output.mkdir(parents=True, exist_ok=True)
    if any(a.output.iterdir()): p.error('Output directory must be empty')
    config = vars(a).copy(); config.update(data=str(a.data.resolve()),output=str(a.output.resolve()),data_sha256=sha256(a.data),order=1,group_mode='edge',features='experimental-pac')
    config.update(metadata(x),ic_provisional=len(blocks)>1)
    D = pool_factory(x,lambda r: PACDesign(r,a.model,device=a.device,design_mode=a.design_mode,chunk_size=a.chunk_size,progress=True))
    config.update(path_ridge_diagonal=(path_ridge(D) if a.l2 is None else ridge_vector(a.l2,D.k)).tolist(),refit_ridge_diagonal=ridge_vector(a.refit_ridge,D.k).tolist())
    json_write(a.output/'config.json',config); json_write(a.output/'environment.json',environment())
    if a.bandwidth is not None and not 0<=a.bandwidth<min(getattr(D,"trial_endpoint_counts",(D.N,))): p.error('Invalid bandwidth')
    opts = {k:getattr(a,k) for k in ('n_alphas','alpha_min_ratio','l2','refit_ridge','tol','relative_tol','refit_tol','max_iter','refit_max_iter','bandwidth','path_solver')}
    rows,best,adj,W,Wr = select(D,a.output,**opts)
    if a.save_figures:
        from .reporting import figures
        figures(a.output, rows, best, adj, W, Wr)
        from .modulation_index import save_tort_mi
        save_tort_mi(a.output, x)


if __name__ == '__main__':
    main()
