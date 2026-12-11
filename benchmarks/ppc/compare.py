"""Compare common adjacency outputs; optional truth, off-diagonal only."""
import argparse,csv,json
from pathlib import Path
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--models',nargs='+',required=True,help='name=directory'); ap.add_argument('--output',type=Path,required=True); ap.add_argument('--truth',type=Path,help='binary (p,p) .npy target/source matrix'); a=ap.parse_args()
    entries=[]
    for entry in a.models:
        name,folder=entry.split('=',1); folder=Path(folder)
        with np.load(folder/'best_model.npz',allow_pickle=False) as z:
            A=z['adjacency'].copy() if 'adjacency' in z else None
            W=z['weights'].copy()
        if W.ndim!=2 or W.shape[0]!=W.shape[1] or not np.isfinite(W).all(): ap.error(f'{name}: expected finite square weights')
        if A is not None and (A.shape!=W.shape or not np.isin(A,[0,1]).all()): ap.error('expected binary square adjacency')
        summary=json.loads((folder/'summary.json').read_text()); directed=summary.get('directed',True)
        entries.append((name,A,directed,W))
    p=len(entries[0][3]); off=~np.eye(p,dtype=bool); tri=np.triu(np.ones((p,p),bool),1)
    if any(W.shape!=(p,p) for _,_,_,W in entries): ap.error('dimension mismatch')
    truth=np.load(a.truth,allow_pickle=False) if a.truth else None
    if truth is not None and (truth.shape!=(p,p) or not np.isin(truth,[0,1]).all()): ap.error('invalid truth')
    if truth is not None: truth=truth.astype(int)
    entries=[(name,A.astype(int) if A is not None else None,directed,W) for name,A,directed,W in entries]
    a.output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name,A,directed,W in entries:
        if A is None:
            rows.append(dict(method=name,directed=directed,binary_available=False,n_edges=None,n_cross_channel_edges=None))
            continue
        row=dict(method=name,directed=directed,binary_available=True,n_edges=int(A.sum()),n_cross_channel_edges=int(A[off].sum()))
        if truth is not None:
            for label,mask,B,T in [('skeleton',tri,A|A.T,truth|truth.T)]+([('directed',off,A,truth)] if directed else []):
                b=B[mask].astype(bool); t=T[mask].astype(bool); tp=int((b&t).sum()); fp=int((b&~t).sum()); fn=int((~b&t).sum())
                row.update({label+'_precision':tp/(tp+fp) if tp+fp else None,label+'_recall':tp/(tp+fn) if tp+fn else None,label+'_f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,label+'_hamming':fp+fn})
        rows.append(row)
    with (a.output/'comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r))); w.writeheader(); w.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if truth is not None: entries.insert(0,('Truth',truth,True,truth))
    n=len(entries); fig,axes=plt.subplots((n+2)//3,3,figsize=(12,4*((n+2)//3)),squeeze=False,layout='constrained')
    for ax,(name,A,directed,W) in zip(axes.flat,entries):
        if A is None:
            ax.set_title(name); ax.text(.5,.5,'No binary adjacency\n(threshold not specified)',ha='center',va='center',transform=ax.transAxes); ax.set_axis_off(); continue
        ax.imshow(A,vmin=0,vmax=1); ax.set(title=name+(' (undirected)' if not directed else ''),xlabel='Source',ylabel='Target',xticks=np.arange(p),yticks=np.arange(p)); ax.set_xticklabels(np.arange(1,p+1)); ax.set_yticklabels(np.arange(1,p+1))
    for ax in list(axes.flat)[n:]: ax.axis('off')
    fig.savefig(a.output/'comparison.png',dpi=160); plt.close(fig)

if __name__=='__main__': main()
