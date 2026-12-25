"""Contemporaneous Tort MI for phase/amplitude blocks (rows = amplitude)."""
import numpy as np


def tort_mi(x, n_bins=18):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not len(x) or x.shape[1] < 2 or x.shape[1] % 2:
        raise ValueError('Expected nonempty (n, 2*p) phase/amplitude array')
    if not isinstance(n_bins, (int, np.integer)) or n_bins < 2:
        raise ValueError('Expected at least two phase bins')
    p = x.shape[1] // 2
    phase, amp = x[:, :p], x[:, p:]
    if not np.isfinite(x).all() or np.any(amp < 0):
        raise ValueError('Tort MI requires finite phases and nonnegative amplitudes')
    mi = np.full((p, p), np.nan)
    edges = np.linspace(-np.pi, np.pi, n_bins+1)
    for j in range(p):
        wrapped = (phase[:, j] + np.pi) % (2*np.pi) - np.pi
        bins = np.clip(np.searchsorted(edges, wrapped, side='right')-1, 0, n_bins-1)
        counts = np.bincount(bins, minlength=n_bins)
        if np.any(counts == 0):
            continue  # Undefined mean amplitude in unobserved phase bins.
        for i in range(p):
            scale = amp[:, i].max()
            if scale == 0:
                continue
            means = np.bincount(bins, weights=amp[:, i]/scale, minlength=n_bins)/counts
            prob = means/means.sum()
            nz = prob > 0
            mi[i, j] = np.clip(np.sum(prob[nz]*np.log(prob[nz]*n_bins))/np.log(n_bins), 0, 1)
    return mi


def holm_adjust(pvalues):
    """Holm FWER adjustment over all entries, retaining undefined tests as NaN."""
    flat = np.asarray(pvalues, dtype=float).ravel()
    valid = np.flatnonzero(np.isfinite(flat))
    order = valid[np.argsort(flat[valid])]
    adjusted = np.full(flat.shape, np.nan)
    adjusted[order] = np.minimum(1., np.maximum.accumulate(
        (flat.size - np.arange(len(order))) * flat[order]))
    return adjusted.reshape(np.shape(pvalues))


def tort_mi_surrogates(x, n_bins=18, alpha=.05, *, shifts=None, return_null=False):
    """All or specified circular amplitude shifts; one-sided rank test, Holm across p*p.

    Validity requires relative circular-shift invariance under the null.
    The FFT computes bin sums for every shift without repeated MI calls.
    """
    if not 0 < alpha < 1:
        raise ValueError('alpha must lie in (0, 1)')
    mi = tort_mi(x, n_bins)
    x = np.asarray(x, dtype=float)
    n, p = len(x), mi.shape[0]
    shifts = np.arange(1,n) if shifts is None else np.asarray(shifts)
    if shifts.ndim != 1 or not np.issubdtype(shifts.dtype,np.integer) or np.any((shifts<1)|(shifts>=n)) or len(np.unique(shifts)) != len(shifts):
        raise ValueError('Expected distinct nonidentity circular shifts')
    phase, amp = x[:, :p], x[:, p:]
    raw = np.full_like(mi, np.nan)
    all_null = np.full((p,p,n), np.nan) if return_null else None
    edges = np.linspace(-np.pi, np.pi, n_bins+1)
    scale = amp.max(axis=0)
    amp_fft = np.fft.rfft(amp / np.where(scale > 0, scale, 1.), axis=0)
    for j in range(p):
        wrapped = (phase[:, j] + np.pi) % (2*np.pi) - np.pi
        bins = np.clip(np.searchsorted(edges, wrapped, side='right')-1, 0, n_bins-1)
        indicator = (bins[None, :] == np.arange(n_bins)[:, None])
        counts = indicator.sum(axis=1)
        if np.any(counts == 0):
            continue
        bin_fft = np.fft.rfft(indicator, axis=1)
        for i in range(p):
            if not np.isfinite(mi[i, j]):
                continue
            sums = np.fft.irfft(bin_fft * amp_fft[:, i].conj(), n=n, axis=1)
            means = np.maximum(sums, 0.) / counts[:, None]
            probs = means / means.sum(axis=0)
            terms = np.zeros_like(probs)
            nz = probs > 0
            terms[nz] = probs[nz] * np.log(n_bins * probs[nz])
            null = np.clip(terms.sum(axis=0) / np.log(n_bins), 0., 1.)
            if return_null: all_null[i,j] = null
            # Include ties conservatively; identity shift contributes one.
            raw[i, j] = (1 + np.count_nonzero(null[shifts] >= mi[i, j] - 1e-12)) / (len(shifts)+1)
    adjusted = holm_adjust(raw)
    adjacency = np.where(np.isfinite(adjusted), (adjusted <= alpha).astype(float), np.nan)
    return (mi, raw, adjusted, adjacency, all_null) if return_null else (mi, raw, adjusted, adjacency)


def save_tort_mi(out, x):
    from pathlib import Path
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dest = Path(out)/'figures'
    dest.mkdir(parents=True, exist_ok=True)
    if np.ndim(x)==3 and len(x)>1:
        from benchmarks.pac.baselines import marginal
        adjacency,mi,raw,adjusted=marginal(x,'tort_mi',n_surrogates=999,correction='holm')
        shift_label='999 within-trial joint draws'
    else:
        if np.ndim(x)==3: x=x[0]
        mi, raw, adjusted, adjacency = tort_mi_surrogates(x)
        shift_label=f'all {len(x)-1} circular shifts'
    p = mi.shape[0]
    fig, ax = plt.subplots(figsize=(6, 5), layout='constrained')
    finite = mi[np.isfinite(mi)]
    vmax = float(finite.max()) if finite.size else 0.
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('lightgray')
    im = ax.imshow(np.ma.masked_invalid(mi), vmin=0, vmax=vmax or 1., cmap=cmap)
    ax.set(title='Tort modulation index (18 bins, lag 0)', xlabel='Phase source', ylabel='Amplitude target', xticks=np.arange(p), yticks=np.arange(p))
    ax.set_xticklabels(np.arange(1,p+1)); ax.set_yticklabels(np.arange(1,p+1))
    fig.colorbar(im, ax=ax, label='MI')
    if p <= 10:
        for i, j in np.ndindex(mi.shape):
            v = mi[i,j]
            ax.text(j,i,f'{v:.3g}' if np.isfinite(v) else 'NA', ha='center', va='center', color='black' if not np.isfinite(v) or (vmax and v/vmax > .55) else 'white', fontsize=8)
    fig.savefig(dest/'tort_mi.png', dpi=160)
    plt.close(fig)
    from matplotlib.colors import ListedColormap, BoundaryNorm
    fig, ax = plt.subplots(figsize=(6, 5), layout='constrained')
    cmap = ListedColormap(['white', '#2166ac'])
    cmap.set_bad('lightgray')
    im = ax.imshow(np.ma.masked_invalid(adjacency), cmap=cmap,
                   norm=BoundaryNorm([-.5, .5, 1.5], cmap.N))
    ax.set(title=f'Tort MI adjacency ({shift_label})\nHolm FWER 0.05; cells show adjusted p',
           xlabel='Phase source', ylabel='Amplitude target',
           xticks=np.arange(p), yticks=np.arange(p))
    ax.set_xticklabels(np.arange(1,p+1)); ax.set_yticklabels(np.arange(1,p+1))
    cb = fig.colorbar(im, ax=ax, ticks=[0, 1])
    cb.ax.set_yticklabels(['Not significant', 'Significant'])
    if p <= 10:
        for i, j in np.ndindex(mi.shape):
            v = adjusted[i, j]
            ax.text(j, i, f'{v:.3g}' if np.isfinite(v) else 'NA',
                    ha='center', va='center', fontsize=8,
                    color='white' if adjacency[i, j] == 1 else 'black')
    fig.savefig(dest/'tort_mi_adjacency.png', dpi=160)
    plt.close(fig)
    return mi
