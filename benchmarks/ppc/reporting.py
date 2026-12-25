"""Common matrix plots and AIC path diagnostics."""
import numpy as np
from pathlib import Path


def figures(out,A,W,Wr,rows,summary,*,adjusted=None,significance=.05):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(out)/'figures'; out.mkdir(exist_ok=True)
    p=len(A); mats=[A,W]+([Wr] if Wr is not None else []); titles=['Selected adjacency','Weights']+(['Refitted weights'] if Wr is not None else [])
    if adjusted is not None:
        titles[0]=f"Selected adjacency ({summary.get('criterion', 'adjusted').split('_')[0]} {significance:g})"
        titles[1]=summary['method'].upper()+' weights'
        mats.append(adjusted); titles.append('Adjusted p-values')
    fig,axes=plt.subplots(1,len(mats),figsize=(4.5*len(mats),4.5),layout='constrained')
    for k,(ax,m,title) in enumerate(zip(axes,mats,titles)):
        is_p=adjusted is not None and m is adjusted
        cmap=plt.get_cmap('viridis_r' if is_p else 'viridis').copy()
        cmap.set_bad('lightgray')
        im=ax.imshow(np.ma.masked_invalid(m),cmap=cmap,vmin=0,vmax=1 if k==0 or is_p or summary.get('method') in ('plv','pli') else (np.max(m) or 1.))
        if is_p and p<=10:
            for i,j in np.ndindex(m.shape):
                v=m[i,j]
                ax.text(j,i,f'{v:.3g}' if np.isfinite(v) else 'NA',ha='center',va='center',fontsize=8,color='black' if not np.isfinite(v) or v<.45 else 'white')
        ax.set(title=title,xlabel='Source',ylabel='Target',xticks=np.arange(p),yticks=np.arange(p)); ax.set_xticklabels(np.arange(1,p+1)); ax.set_yticklabels(np.arange(1,p+1)); fig.colorbar(im,ax=ax)
    fig.savefig(out/'network.png',dpi=160); plt.close(fig)
    if rows is not None: path_figure(Path(out).parent,rows,summary)


def save_path(out,path,p,order,c,offset,group_mode,weight_mode):
    import csv
    alphas,amax,rows,B,R,mask,best=path
    def unpack(v): return v[...,offset:].reshape(*v.shape[:-2],p,p,order,c).swapaxes(-3,-2).swapaxes(-4,-3)
    T,Tr=unpack(B),unpack(R); A_lag=unpack(mask).any(-1)
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with (Path(out)/'path.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys); writer.writeheader(); writer.writerows(rows)
    np.savez_compressed(Path(out)/'path.npz',alphas=alphas,alpha_max=amax,theta_path=T,refit_path=Tr,intercept_path=B[:,:,:offset],intercept_refit_path=R[:,:,:offset],aic=np.array([r.get('aic',np.nan) for r in rows]),valid=np.array([r['status']=='ok' for r in rows]),n_edges=np.array([r['n_edges'] for r in rows]),n_groups=np.array([r['n_groups'] for r in rows]),adjacency_lag_path=A_lag,group_mode=group_mode,group_weights=weight_mode)
    return T,Tr,A_lag


def path_figure(out,rows,summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(out)/'figures'; out.mkdir(exist_ok=True)
    good=[r for r in rows if r['status']=='ok']; best=summary['best']
    name=summary.get('criterion','aic')
    key=name if name in ('tic','tic_hac') else 'aic'
    a=np.array([r['alpha'] for r in good]); score=np.array([r[key] for r in good]); edges=np.array([r['n_edges'] for r in good]); params=np.array([r['n_parameters'] for r in good])
    fig,axs=plt.subplots(3,3,figsize=(16,12),layout='constrained')
    for row in range(2):
        shown=np.ones(len(a),dtype=bool) if row==0 else edges>0
        for ax,x,label,b in zip(axs[row],[a,edges,params],['Lambda','Edges','Parameters'],[best['alpha'],best['n_edges'],best['n_parameters']]):
            ax.scatter(x[shown],score[shown],s=16)
            if row==0 or best['n_edges']>0: ax.scatter(b,best[key],marker='*',color='red',s=100)
            if label!='Lambda':
                sizes=np.unique(x[shown]); ax.plot(sizes,[score[shown & (x==v)].min() for v in sizes],alpha=.6)
            elif np.all(a>0): ax.set_xscale('log'); ax.invert_xaxis()
            ax.set(xlabel=label,ylabel=key.upper(),title='All models' if row==0 else 'Nonempty models'); ax.grid(alpha=.2)
    with np.load(Path(out).parent/'path.npz',allow_pickle=False) as z:
        aa=z['alphas']; path=z['theta_path'].reshape(len(aa),-1); path[~z['valid']]=np.nan
    axs[2,0].plot(aa,path); axs[2,0].set(ylabel='Edge coefficient',xlabel='Lambda')
    axs[2,1].plot(a,edges,'o-'); axs[2,1].set(ylabel='Edges',xlabel='Lambda')
    ll=np.array([r['loglik'] for r in good]); axs[2,2].plot(a,-2*ll,'o-',label='-2 log likelihood'); axs[2,2].plot(a,score+2*ll,'s--',label=key.upper()+' penalty'); axs[2,2].legend(); axs[2,2].set(xlabel='Lambda',ylabel='Criterion components')
    for ax in axs[2]:
        if np.all(a>0): ax.set_xscale('log'); ax.invert_xaxis()
        ax.axvline(best['alpha'],color='gray',linestyle='--'); ax.grid(alpha=.2)
    fig.savefig(out/'aic_path.png',dpi=160); plt.close(fig)


def te_figures(out,W,A=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(out)/'figures'; out.mkdir(exist_ok=True)
    mats=[W] if A is None else [A,W]
    fig,axes=plt.subplots(1,len(mats),figsize=(5*len(mats),5),squeeze=False,layout='constrained')
    for ax,m in zip(axes.flat,mats):
        is_te=m is W
        if is_te:
            lim=max(float(np.abs(W).max()),1e-15)
            im=ax.imshow(W,cmap='RdBu_r',vmin=-lim,vmax=lim)
        else: im=ax.imshow(m,vmin=0,vmax=1)
        ax.set(title='Held-out multivariate TE (nats)' if is_te else 'Thresholded TE (not a test)',xlabel='Source',ylabel='Target',xticks=np.arange(len(W)),yticks=np.arange(len(W)))
        ax.set_xticklabels(np.arange(1,len(W)+1)); ax.set_yticklabels(np.arange(1,len(W)+1)); fig.colorbar(im,ax=ax)
    fig.savefig(out/'network.png',dpi=160); plt.close(fig)


def dense_figures(out,W,A=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dest=Path(out)/'figures'; dest.mkdir(exist_ok=True,parents=True)
    mats=[W] if A is None else [A,W]
    fig,axes=plt.subplots(1,len(mats),figsize=(5*len(mats),5),squeeze=False,layout='constrained')
    for ax,m in zip(axes.flat,mats):
        is_weight=m is W
        im=ax.imshow(m,vmin=0,vmax=(float(W.max()) or 1.) if is_weight else 1)
        ax.set(title='Dense AR-TG coefficient norms' if is_weight else 'Thresholded norms (not a test)',xlabel='Source',ylabel='Target',xticks=np.arange(len(W)),yticks=np.arange(len(W)))
        ax.set_xticklabels(np.arange(1,len(W)+1)); ax.set_yticklabels(np.arange(1,len(W)+1)); fig.colorbar(im,ax=ax)
    fig.savefig(dest/'network.png',dpi=160); plt.close(fig)
