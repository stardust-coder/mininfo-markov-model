"""PAC-specific adaptation of the core 3x3 sparse PLIC figure; no core changes."""
from pathlib import Path
import csv
import json
import numpy as np
from experiments.reporting import alpha_axis


def figures(out, rows, best, adj, W, Wr):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    out = Path(out)
    dest = out/'figures'; dest.mkdir(exist_ok=True, parents=True)
    p = adj.shape[0]
    a = np.array([float(r['alpha']) for r in rows])
    valid = np.array([r['status']=='ok' for r in rows])
    def values(key):
        return np.array([float(r[key]) if ok and r.get(key) not in (None, '') else np.nan
                         for r, ok in zip(rows, valid)])
    nw, iid = values('plic_nw'), values('plic_iid')
    edges, cross, params = (values(k) for k in ('n_edges','n_cross_channel_edges','n_parameters'))
    idx = [int(r['index']) for r in rows].index(int(best['index']))
    nonempty = valid & (edges > 0)
    unique = np.zeros(len(a), dtype=bool)
    seen = set()
    for i, r in enumerate(rows):
        if valid[i]:
            key = r['active_groups']
            if isinstance(key, str):
                key = json.loads(key)
            key = tuple(sorted(key))
            if key not in seen:
                unique[i] = True; seen.add(key)
    fig, axs = plt.subplots(3,3,figsize=(18,14),layout='constrained')
    def plic(ax, x, scatter=False, zoom=False):
        shown = nonempty if zoom else valid
        if scatter:
            shown = shown & unique
        for y, label, marker, color in ((nw,'NW','o','tab:blue'),(iid,'IID','s','tab:orange')):
            mask = shown & np.isfinite(y) & np.isfinite(x)
            if not mask.any():
                continue
            if scatter:
                ax.scatter(x[mask], y[mask], marker=marker, s=25,
                           facecolors='none' if label=='IID' else color,
                           edgecolors=color, label=label)
                sizes = np.unique(x[mask])
                ax.plot(sizes, [y[mask & (x==v)].min() for v in sizes], color=color,
                        linewidth=1, alpha=.65, label=f'Min {label} (observed)')
            else:
                ax.plot(x, np.where(mask,y,np.nan), marker=marker, markersize=3,
                        markerfacecolor='none' if label=='IID' else color, color=color,
                        linestyle='--' if label=='IID' else '-', label=label)
        selected_shown = nonempty[idx] if zoom else valid[idx]
        if selected_shown and np.isfinite(nw[idx]):
            ax.axvline(x[idx],color='0.4',linestyle='--',linewidth=1)
            ax.scatter(x[idx],nw[idx],marker='*',s=150,color='tab:red',zorder=5,label='Selected (NW)')
        elif zoom:
            ax.text(.02,.97,'Selected PAC model has 0 edges (see top row)',
                    transform=ax.transAxes,va='top',fontsize='small')
        if zoom:
            vals = np.r_[nw[nonempty], iid[nonempty]]
            vals = vals[np.isfinite(vals)]
            if vals.size:
                lo, hi = vals.min(), vals.max()
                pad = max(.05*(hi-lo),1e-9*max(1.,abs(lo),abs(hi)))
                ax.set_ylim(lo-pad,hi+pad)
            else:
                ax.text(.5,.5,'No valid nonzero PAC models',transform=ax.transAxes,ha='center')
        ax.set_ylabel('PLIC'); ax.grid(alpha=.2)
        if ax.get_legend_handles_labels()[0]: ax.legend(fontsize='x-small')
    for r in range(2):
        zoom = r==1
        suffix = ' (nonzero PAC models)' if zoom else ''
        ax=axs[r,0]; x=alpha_axis(ax,a,float(a.max())); plic(ax,x,zoom=zoom)
        ax.set_title('PLIC vs regularization'+suffix)
        ax=axs[r,1]; plic(ax,edges,True,zoom); ax.set(xlabel='Selected PAC edges',title='PLIC vs model size'+suffix,xlim=(-.5,p*p+.5)); ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax=axs[r,2]; plic(ax,params,True,zoom); ax.set(xlabel='Total parameters (including nuisance)',title='PLIC vs parameter count'+suffix); ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    with np.load(out/'path.npz',allow_pickle=False) as saved:
        path = saved['theta_path'].copy()
        np.testing.assert_allclose(saved['alphas'],a,rtol=1e-12,atol=0)
    if path.shape[0]!=len(rows) or path.shape[1]<2*p*p:
        raise ValueError('Incompatible coefficient path')
    path[np.array([r['status']=='path_failed' for r in rows])] = np.nan
    ax=axs[2,0]; x=alpha_axis(ax,a,float(a.max())); ax.plot(x,path[:,:2*p*p]); ax.set(ylabel='PAC coefficient',title='PAC regularization path')
    ax=axs[2,1]; x=alpha_axis(ax,a,float(a.max())); ax.plot(x,edges,'o-',markersize=3,label='All PAC edges'); ax.plot(x,cross,'s--',markersize=3,label='Cross-channel PAC'); ax.set(ylabel='Selected PAC edges',title='Model size path'); ax.yaxis.set_major_locator(MaxNLocator(integer=True)); ax.legend(fontsize='small')
    ax=axs[2,2]; x=alpha_axis(ax,a,float(a.max()))
    for key,label,factor in [('loglik','-2 log pseudo-likelihood',-2.),('bias_nw','2 NW bias',2.),('bias_iid','2 IID bias',2.)]:
        ax.plot(x,factor*values(key),'o-',markersize=3,label=label)
    ax.set_yscale('symlog',linthresh=1.); ax.set(ylabel='Criterion component (symlog)',title='PLIC components (all models)'); ax.legend(fontsize='x-small'); ax.grid(alpha=.2)
    for ax in axs[2]: ax.axvline(x[idx],color='0.4',linestyle='--',linewidth=1)
    fig.savefig(dest/'plic_path.png',dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1,3,figsize=(13,4.5),layout='constrained')
    for ax,matrix,title in zip(axes,(adj,W,Wr),('Selected PAC adjacency','Group Lasso weights','Refitted weights')):
        im=ax.imshow(matrix,vmin=0,vmax=1 if title=='Selected PAC adjacency' else (float(np.max(matrix)) or 1.0))
        ax.set(title=title,xlabel='Phase source',ylabel='Amplitude target',
               xticks=np.arange(p),yticks=np.arange(p))
        ax.set_xticklabels(np.arange(1,p+1))
        ax.set_yticklabels(np.arange(1,p+1))
        fig.colorbar(im,ax=ax)
    fig.savefig(dest/'network.png',dpi=160); plt.close(fig)
    if path.shape[1]>2*p*p:
        fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
        x=alpha_axis(ax,a,float(a.max())); ax.plot(x,path[:,2*p*p:]); ax.axvline(x[idx],color='0.4',linestyle='--')
        ax.set(ylabel='Nuisance coefficient',title='Unpenalized-by-Group-Lasso coefficient path'); ax.grid(alpha=.2)
        fig.savefig(dest/'nuisance_path.png',dpi=160); plt.close(fig)
    else:
        (dest/'nuisance_path.png').unlink(missing_ok=True)


def main():
    """Replot a completed experiment without running estimation again."""
    import argparse
    parser=argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--data', type=Path, help='Override saved data path for Tort MI')
    args=parser.parse_args()
    out=args.output
    with (out/'path.csv').open(newline='') as f: rows=list(csv.DictReader(f))
    best=json.loads((out/'summary.json').read_text())['best']
    with np.load(out/'best_model.npz',allow_pickle=False) as model:
        figures(out,rows,best,model['adjacency'],model['weights'],model['weights_refit'])
    from experiments.reporting import sha256
    from .modulation_index import save_tort_mi
    config=json.loads((out/'config.json').read_text())
    data=args.data if args.data is not None else Path(config['data'])
    if not data.is_file():
        parser.error('Original data unavailable; specify --data to generate Tort MI')
    if config.get('data_sha256') and sha256(data) != config['data_sha256']:
        parser.error('Input data SHA-256 does not match experiment')
    save_tort_mi(out, np.load(data, allow_pickle=False))


if __name__=='__main__':
    main()
