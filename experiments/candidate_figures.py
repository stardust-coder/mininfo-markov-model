"""Render candidate supports without refitting or changing model selection.

Path indices are zero-based positions in path.csv/path.npz. A failed path
has no reliable support; retain its record, but do not draw an empty graph.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .network_support import lag_support


SPARSE_METHODS = {'artg_sparse', 'artg_sparse_te', 'fourier_var', 'phase_dynamics'}
FIELDS = ('kind', 'path_index', 'alpha', 'status', 'selected', 'criterion',
          'criterion_value', 'n_edges', 'n_cross_channel_edges', 'n_lag_edges',
          'threshold', 'threshold_index', 'filename')


def path_entries(records, best, dim, order, group_mode, criterion, *,
                 lag_path=None, kind='candidate'):
    """Yield metadata and actual selected lag groups in saved path order."""
    if lag_path is not None:
        lag_path = np.asarray(lag_path)
        if lag_path.shape != (len(records), order, dim, dim):
            raise ValueError('Candidate lag support shape mismatch')
    if not 0 <= best < len(records) or records[best]['status'] != 'ok':
        raise ValueError('Invalid selected candidate index')
    for i, r in enumerate(records):
        status = r['status']
        lag = None
        if status != 'path_failed':
            if lag_path is None:
                groups = r['active_groups']
                if isinstance(groups, str):
                    groups = json.loads(groups)
                lag = lag_support(groups, dim, order, group_mode)
            else:
                lag = lag_path[i]
        yield (dict(kind=kind, path_index=i, alpha=r['alpha'], status=status,
                    selected=i == best, criterion=criterion,
                    criterion_value=r.get(criterion) if status == 'ok' else None),
               None if lag is None else np.asarray(lag).any(axis=0), lag)


def single_entry(adjacency, criterion, threshold, kind):
    """A single thresholded model; do not invent an adjacency without a cutoff."""
    return (dict(kind=kind, status='ok' if adjacency is not None else 'no_threshold',
                 selected=adjacency is not None, criterion=criterion, threshold=threshold),
            adjacency, None)


def threshold_entries(weights, selected, cutoff, criterion, *, count=21, lower=0., upper=None):
    """Sweep nonnegative cutoffs over saved weights, including the configured cutoff.

    For small graphs also include each distinct nonnegative edge weight so
    narrow transitions are not missed by the linear grid.
    """
    W = np.asarray(weights, dtype=float)
    if W.ndim != 2 or W.shape[0] != W.shape[1] or not np.isfinite(W).all():
        raise ValueError('Expected finite square weight matrix')
    auto_upper = upper is None
    upper = max(0., float(W.max())) if auto_upper else float(upper)
    if count < 2 or not np.isfinite([lower, upper]).all() or not 0 <= lower <= upper:
        raise ValueError('Require count >= 2 and 0 <= threshold-min <= threshold-max')
    thresholds = set(np.linspace(lower, upper, count).tolist())
    # At strict >, each distinct positive weight is a support transition.
    critical = np.unique(W[(W >= lower) & (W <= upper)])
    if auto_upper and critical.size <= 32:
        thresholds.update(critical.tolist())
    if cutoff is not None:
        cutoff = float(cutoff)
        if not np.isfinite(cutoff) or cutoff < 0:
            raise ValueError('Invalid configured threshold')
        thresholds.add(cutoff)
        if selected is None or not np.array_equal(selected, W > cutoff):
            raise ValueError('Saved adjacency does not match configured threshold')
    for idx, threshold in enumerate(sorted(thresholds)):
        yield (dict(kind='threshold_candidate', threshold_index=idx, status='ok',
                    selected=cutoff is not None and threshold == cutoff,
                    criterion=criterion, threshold=threshold), W > threshold, None)


def _binary(a, ndim):
    a = np.asarray(a)
    if a.ndim != ndim or a.shape[-1] != a.shape[-2] or not np.isin(a, (0, 1)).all():
        raise ValueError('Expected binary square adjacency')
    return a.astype(bool)


def _draw(filename, A, lag, meta, group_mode, pac):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    mats = [A]
    titles = ['All lags' if lag is not None and len(lag) > 1 else 'Adjacency']
    # With edge grouping each selected pair includes every lag block by design.
    if lag is not None and len(lag) > 1 and group_mode == 'edge-lag':
        mats.extend(lag)
        titles.extend(f'Lag {i + 1}' for i in range(len(lag)))
    cols = min(4, len(mats)); rows = (len(mats) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.2*cols, 3.0*rows+0.6),
                             squeeze=False, layout='constrained')
    try:
        for ax, m, title in zip(axes.flat, mats, titles):
            ax.imshow(m, vmin=0, vmax=1, cmap='viridis', interpolation='nearest')
            ticks = np.arange(len(m)); labels = ticks + 1
            ax.set(title=f'{title} (edges={m.sum()})',
                   xlabel='Phase source' if pac else 'Source',
                   ylabel='Amplitude target' if pac else 'Target',
                   xticks=ticks, yticks=ticks, xticklabels=labels, yticklabels=labels)
        for ax in list(axes.flat)[len(mats):]:
            ax.set_axis_off()
        parts = [meta['kind'].replace('_', ' ')]
        if meta.get('path_index') is not None:
            parts.append(f"index={meta['path_index']}; lambda={float(meta['alpha']):.4g}")
        if meta.get('threshold') is not None:
            parts.append(f"cutoff={meta['threshold']}")
        if meta.get('criterion_value') not in (None, ''):
            parts.append(f"{meta['criterion']}={float(meta['criterion_value']):.6g}")
        parts.append(meta['status'] + (' | selected' if meta['selected'] else ''))
        fig.suptitle('\n'.join(parts), fontsize=10)
        fig.savefig(filename, dpi=140)
    finally:
        plt.close(fig)


def write_figures(out, entries, *, group_mode='edge', pac=False):
    """Write one PNG per available support and a manifest of every candidate.

    Remove obsolete files owned by the previous manifest, not unrelated files.
    """
    folder = Path(out) / 'all_figures'
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / 'index.csv'
    old_names = set()
    if manifest.is_file():
        with manifest.open(newline='') as f:
            old_names = {r['filename'] for r in csv.DictReader(f) if r.get('filename')}
    rows = []
    for meta, A, lag in entries:
        row = dict(meta)
        if A is not None:
            A = _binary(A, 2)
            row.update(n_edges=int(A.sum()), n_cross_channel_edges=int(A.sum()-np.trace(A)))
            if lag is not None:
                lag = _binary(lag, 3)
                if lag.shape[1:] != A.shape or not np.array_equal(lag.any(0), A):
                    raise ValueError('Lag and aggregate candidate supports differ')
                row['n_lag_edges'] = int(lag.sum())
            idx = row.get('path_index')
            name = (f'candidate_{idx:04d}' if idx is not None else
                    f"threshold_{row['threshold_index']:04d}" if 'threshold_index' in row else row['kind'])
            row['filename'] = f"{name}_n_edges={row['n_edges']}.png"
            _draw(folder / row['filename'], A, lag, row, group_mode, pac)
        rows.append(row)
    with manifest.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader(); writer.writerows(rows)
    new_names = {r['filename'] for r in rows if r.get('filename')}
    for name in old_names - new_names:
        if Path(name).name == name and name.endswith('.png'):
            (folder / name).unlink(missing_ok=True)
    print(f'[all_figures] {len(new_names)}/{len(rows)} adjacency plots: {folder}', flush=True)


def render_saved_run(out, *, threshold_count=21, threshold_min=0., threshold_max=None):
    """Regenerate from existing outputs only (no data or fitting required)."""
    out = Path(out)
    config = json.loads((out/'config.json').read_text())
    method = config.get('method', 'mimm')
    method = {'artg': 'artg_sparse', 'artg_te': 'artg_dense_te'}.get(method, method)
    if method in ('plv', 'pli', 'phase_te'):
        print(f'[all_figures] {method}: skipped', flush=True)
        return
    summary = json.loads((out/'summary.json').read_text())
    mode = config.get('group_mode', 'edge')
    with np.load(out/'best_model.npz', allow_pickle=False) as z:
        A = z['adjacency'].copy() if 'adjacency' in z else None
        W = z['weights'].copy()
        dim = len(W)
        order = int(config.get('order', z['theta'].shape[0] if 'theta' in z else 1))
    entries = []
    if method == 'mimm' or method in SPARSE_METHODS:
        with (out/'path.csv').open(newline='') as f:
            records = list(csv.DictReader(f))
        with np.load(out/'path.npz', allow_pickle=False) as z:
            if not np.allclose(np.array([float(r['alpha']) for r in records]),
                               z['alphas'], rtol=1e-12, atol=0):
                raise ValueError('path.csv and path.npz lambda mismatch')
            order = z['theta_path'].shape[1] if method == 'mimm' else order
            lag_path = z['adjacency_lag_path'].copy() if 'adjacency_lag_path' in z else None
        if method == 'mimm':
            best = int(summary['best_index']); criterion = summary['criterion']
        else:
            best_row = summary['prediction_best'] if method == 'artg_sparse_te' else summary['best']
            best = int(best_row['index']); criterion = summary.get('criterion','aic') if method == 'artg_sparse' else 'aic'
            if criterion not in ('tic','tic_hac'): criterion = 'aic'
            if lag_path is None:
                raise ValueError('Missing saved adjacency_lag_path')
        entries.extend(path_entries(records, best, dim, order, mode, criterion,
                                    lag_path=lag_path,
                                    kind='prediction_candidate' if method == 'artg_sparse_te' else 'candidate'))
    if method == 'artg_dense':
        entries.extend(threshold_entries(W, A, summary.get('threshold'), 'coefficient_norm',
                                         count=threshold_count, lower=threshold_min, upper=threshold_max))
    elif method == 'artg_dense_te':
        entries.extend(threshold_entries(W, A, summary.get('threshold'), 'te_nats',
                                         count=threshold_count, lower=threshold_min, upper=threshold_max))
    elif method == 'artg_sparse_te':
        entries.append(single_entry(A, 'te_nats', summary.get('threshold'), 'thresholded_te'))
    elif method != 'mimm' and method not in SPARSE_METHODS:
        raise ValueError(f'Unsupported method: {method}')
    write_figures(out, entries, group_mode=mode, pac=config.get('features')=='phase-amplitude')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, nargs='+', help='Existing result directories')
    parser.add_argument('--threshold-count', type=int, default=21)
    parser.add_argument('--threshold-min', type=float, default=0.)
    parser.add_argument('--threshold-max', type=float)
    args = parser.parse_args()
    for out in args.output:
        render_saved_run(out, threshold_count=args.threshold_count,
                         threshold_min=args.threshold_min, threshold_max=args.threshold_max)


if __name__ == '__main__':
    main()
