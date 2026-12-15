"""Compare PAC supports, including within-channel coupling and undefined tests."""
import argparse
import csv
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    entries = []
    for entry in a.models:
        name, folder = entry.split('=', 1)
        with np.load(Path(folder)/'best_model.npz', allow_pickle=False) as z:
            A = np.asarray(z['adjacency'], float)
        if A.ndim != 2 or A.shape[0] != A.shape[1] or not np.all(np.isnan(A) | np.isin(A, [0,1])):
            p.error(f'{name}: invalid PAC adjacency')
        if entries and A.shape != entries[0][1].shape:
            p.error('dimension mismatch')
        entries.append((name,A))
    a.output.mkdir(parents=True, exist_ok=True)
    with (a.output/'comparison.csv').open('w', newline='') as f:
        w = csv.writer(f); w.writerow(['method','n_edges','within_channel','cross_channel','undefined'])
        for name,A in entries:
            n = int(np.nansum(A)); diag = int(np.nansum(np.diag(A)))
            w.writerow([name,n,diag,n-diag,int(np.isnan(A).sum())])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots((len(entries)+2)//3,3,figsize=(12,4*((len(entries)+2)//3)),squeeze=False,layout='constrained')
    cmap=plt.get_cmap('viridis').copy(); cmap.set_bad('lightgray')
    for ax,(name,A) in zip(axes.flat,entries):
        ax.imshow(np.ma.masked_invalid(A),vmin=0,vmax=1,cmap=cmap)
        ax.set(title=name,xlabel='Phase source',ylabel='Amplitude target')
    for ax in list(axes.flat)[len(entries):]: ax.axis('off')
    fig.savefig(a.output/'comparison.png',dpi=160); plt.close(fig)

if __name__=='__main__': main()
