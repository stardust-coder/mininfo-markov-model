"""Artifact helpers. Checkpoints are local, trusted run state (pickle)."""
import argparse, contextlib, hashlib, json, logging, os, pickle, platform, sys, tempfile
from pathlib import Path
import numpy as np


def add_options(p):
    p.add_argument('--save-level',choices=['minimal','standard','full'],default='standard')
    p.add_argument('--save-figures',action='store_true')
    p.add_argument('--save-log',action='store_true')
    p.add_argument('--checkpoint-every',type=int,default=0,help='0 disables; positive number of completed tasks per checkpoint (sparse path/refit: per task)')
    p.add_argument('--resume',action='store_true')


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def atomic(path, writer):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix='.tmp-')
    try:
        with os.fdopen(fd,'wb') as f:
            writer(f); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def json_write(path,value):
    atomic(path,lambda f:f.write(json.dumps(value,indent=2,allow_nan=False).encode()))


def checkpoint(path,value): atomic(path,lambda f:pickle.dump(value,f,protocol=4))
def restore(path):
    with open(path,'rb') as f: return pickle.load(f)  # trusted local run only


def environment():
    import scipy
    from importlib.metadata import version, PackageNotFoundError
    e=dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,package='1.1.0',cpu_count=os.cpu_count(),thread_env={k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','CUDA_VISIBLE_DEVICES')})
    try:
        import torch
        e.update(torch=torch.__version__,cuda=torch.version.cuda,cuda_available=torch.cuda.is_available(),gpus=[dict(name=torch.cuda.get_device_name(i),total_memory=torch.cuda.get_device_properties(i).total_memory) for i in range(torch.cuda.device_count())])
    except ImportError: e['torch']=None
    return e


class Tee:
    def __init__(self,a,b): self.a=a; self.b=b
    def write(self,s): self.a.write(s); self.b.write(s); self.b.flush(); return len(s)
    def flush(self): self.a.flush(); self.b.flush()


def prepare(args,config):
    out=args.output; out.mkdir(parents=True,exist_ok=True)
    if args.checkpoint_every<0: raise ValueError('checkpoint-every must be nonnegative')
    # Require identical computation settings, including save level and devices.
    config={k:v for k,v in config.items() if k not in ('resume','save_log','save_figures','checkpoint_every')}; config.setdefault('output_schema_version','0.7.0')
    if args.resume:
        if not (out/'checkpoints').is_dir() or not (out/'config.json').exists(): raise ValueError('No checkpoint run to resume')
        if json.loads((out/'config.json').read_text())!=config: raise ValueError('Resume configuration/input differs from original run')
        if not args.checkpoint_every: args.checkpoint_every=1
        import datetime
        with (out/'resume_environment.jsonl').open('a') as f: f.write(json.dumps(dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),**environment()))+'\n')
    else:
        if any(out.iterdir()): raise ValueError('Output directory must be empty')
        json_write(out/'config.json',config)
        json_write(out/'environment.json',environment())
    if args.checkpoint_every: (out/'checkpoints').mkdir(exist_ok=True)
    if args.save_log:
        f=(out/'execution.log').open('a',buffering=1)
        sys.stdout=Tee(sys.stdout,f); sys.stderr=Tee(sys.stderr,f)
    if args.save_figures:
        import matplotlib
        matplotlib.use('Agg')
        (out/'figures').mkdir(exist_ok=True)


def edge_counts(records, dim, order=1, group_mode='edge'):
    """Count unique directed channel pairs, independent of grouping mode."""
    from .network_support import support_counts
    return support_counts(records, dim, order, group_mode)[:2]


def alpha_axis(ax, alphas, alpha_max):
    """Normalize when defined; retain zero-alpha candidates on a symlog axis."""
    x = np.asarray(alphas, float)
    normalized = np.isfinite(alpha_max) and alpha_max > 0
    if normalized: x = x / alpha_max
    positive = x[x > 0]
    if len(positive) == len(x): ax.set_xscale('log')
    elif len(positive): ax.set_xscale('symlog', linthresh=float(positive.min()) / 2)
    ax.set_xlabel('lambda / lambda_max' if normalized else 'lambda')
    ax.invert_xaxis()
    return x


def figures_sparse(out,result,W,Wr,adj,features='torus',*,group_mode='edge',lag_weights=None,lag_adjacency=None):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    folder = out/'figures'; folder.mkdir(exist_ok=True,parents=True)
    a = np.asarray(result.alphas); best = result.best_index
    valid = np.array([r['status']=='ok' for r in result.records])
    nw = np.array([r.get('plic_nw',np.nan) if ok else np.nan for r,ok in zip(result.records,valid)],float)
    ft = np.array([r.get('plic_politis',np.nan) if ok else np.nan for r,ok in zip(result.records,valid)],float)
    selected=ft if getattr(result,'criterion','plic_nw')=='plic_politis' else nw
    selected_label='Politis' if getattr(result,'criterion','plic_nw')=='plic_politis' else 'NW'
    iid = np.array([r.get('plic_iid',np.nan) if ok else np.nan for r,ok in zip(result.records,valid)],float)
    from .network_support import support_counts
    order = 1 if lag_weights is None else lag_weights[0].shape[0]
    pairs, cross_pairs, lag_total, lag_cross = support_counts(result.records, adj.shape[0], order, group_mode)
    lag_mode = group_mode == 'edge-lag'
    total, offdiag = (lag_total, lag_cross) if lag_mode else (pairs, cross_pairs)
    edge_label = 'Selected pair-lag groups' if lag_mode else 'Selected directed pairs (all lags grouped)'
    cross_label = 'Selected cross-channel pair-lag groups' if lag_mode else 'Selected cross-channel pairs'
    max_groups = adj.shape[0]**2 * (order if lag_mode else 1)
    pac = features == 'phase-amplitude'
    fig, axs = plt.subplots(3,3,figsize=(18,14),layout='constrained')
    params=np.array([r.get('n_parameters',np.nan) if ok else np.nan for r,ok in zip(result.records,valid)],float)
    nonempty=valid & (total>0)
    values=np.concatenate([nw[nonempty],ft[nonempty],iid[nonempty]])
    values=values[np.isfinite(values)]
    if values.size:
        low,high=float(values.min()),float(values.max())
        pad=max(.05*(high-low),1e-9*max(1.,abs(low),abs(high)))
        limits=(low-pad,high+pad)
    else:
        limits=None
    # Deduplicate support evaluations for model-size plots only.
    unique=np.zeros(len(a),dtype=bool); seen=set()
    for i,r in enumerate(result.records):
        if not valid[i]:
            continue
        key=tuple(sorted(r['active_groups']))
        if key not in seen:
            unique[i]=True
            seen.add(key)
    def plic(ax,x,scatter=False,zoom=False,drop_zero=False):
        shown=nonempty if zoom else valid
        if scatter:
            shown=shown & unique
            if drop_zero:
                shown=shown & np.isfinite(x) & (x>0)
        for y,label,marker,color in [(nw,'NW','o','tab:blue'),(iid,'IID','s','tab:orange'),(ft,'Politis','^','tab:green')]:
            mask=shown & np.isfinite(y) & np.isfinite(x)
            if not mask.any():
                continue
            if scatter:
                ax.scatter(x[mask],y[mask],marker=marker,s=25,facecolors='none' if label=='IID' else color,edgecolors=color,alpha=.85,label=label)
                sizes=np.unique(x[mask])
                if len(sizes):
                    ax.plot(sizes,[np.min(y[mask & (x==v)]) for v in sizes],color=color,linewidth=1,alpha=.65,label=f'Min {label} (observed)')
            else:
                ax.plot(x,np.where(mask,y,np.nan),marker=marker,markersize=3,markerfacecolor='none' if label=='IID' else color,color=color,linestyle='--' if label=='IID' else '-',alpha=.85,label=label)
        if not scatter:
            refined=np.array([r.get('refinement_round',0)>0 for r in result.records]) & shown & np.isfinite(selected)
            if refined.any():
                ax.scatter(x[refined],selected[refined],marker='+',s=40,color='black',label='Refined lambda')
        best_shown=(nonempty[best] if zoom else valid[best]) if best>=0 else False
        if scatter and drop_zero and best>=0:
            best_shown=best_shown and np.isfinite(x[best]) and x[best]>0
        if best>=0 and best_shown and np.isfinite(x[best]) and np.isfinite(selected[best]):
            ax.axvline(x[best],color='0.4',linestyle='--',linewidth=1)
            ax.scatter(x[best],selected[best],marker='*',s=150,color='tab:red',zorder=5,label=f'Selected ({selected_label})')
        if zoom:
            if limits is not None:
                ax.set_ylim(*limits)
            else:
                ax.text(.5,.5,'No valid nonempty models',transform=ax.transAxes,ha='center')
            if best>=0 and valid[best] and total[best]==0:
                ax.text(.02,.97,'Selected model is empty (see top row)',transform=ax.transAxes,va='top',fontsize='small')
        elif scatter and drop_zero and np.any(valid & np.isfinite(x) & (x==0)):
            ax.text(.02,.97,'Empty-model candidates (0 edges) omitted',transform=ax.transAxes,va='top',fontsize='small')
        ax.set_ylabel('PLIC'); ax.legend(fontsize='x-small'); ax.grid(alpha=.2)
    for row in range(2):
        zoom=row==1; suffix=' (nonempty models)' if zoom else ''
        ax=axs[row,0]; x=alpha_axis(ax,a,result.alpha_max); plic(ax,x,zoom=zoom); ax.set_title('PLIC vs regularization'+suffix)
        ax=axs[row,1]; plic(ax,total,True,zoom,drop_zero=True); ax.set(xlabel=edge_label,title='PLIC vs model size'+suffix,xlim=(0.5,max_groups+.5)); ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax=axs[row,2]; plic(ax,params if pac else offdiag,True,zoom,drop_zero=True); ax.set(xlabel='Selected parameters' if pac else cross_label,title=('PLIC vs parameter count' if pac else 'PLIC vs cross-channel edges')+suffix); ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if not pac: ax.set_xlim(0.5,adj.shape[0]*(adj.shape[0]-1)*(order if lag_mode else 1)+.5)
    ax=axs[2,0]; x=alpha_axis(ax,a,result.alpha_max); path=np.asarray(result.theta_path,dtype=float).copy(); path[[r['status']=='path_failed' for r in result.records]]=np.nan; ax.plot(x,path.reshape(len(a),-1)); ax.set(ylabel='Coefficient',title='Regularization path')
    if best>=0: ax.axvline(x[best],color='0.4',linestyle='--')
    ax=axs[2,1]; x=alpha_axis(ax,a,result.alpha_max); ax.plot(x,total,'o-',markersize=3,label='All pair-lag groups' if lag_mode else 'All pairs');
    if lag_mode: ax.plot(x,pairs,'^:',markersize=3,label='Unique channel pairs')
    if not pac: ax.plot(x,offdiag,'s--',markersize=3,label='Cross-channel groups')
    if best>=0: ax.axvline(x[best],color='0.4',linestyle='--')
    ax.set(ylabel='Selected groups',title='Model size path'); ax.yaxis.set_major_locator(MaxNLocator(integer=True)); ax.legend(fontsize='small')
    ax=axs[2,2]; x=alpha_axis(ax,a,result.alpha_max)
    for key,label,factor in [('loglik','-2 log pseudo-likelihood',-2.),('bias_nw','2 NW bias',2.),('bias_iid','2 IID bias',2.),('bias_politis','2 Politis bias',2.)]:
        y=np.array([r.get(key,np.nan) if ok else np.nan for r,ok in zip(result.records,nonempty)],float)*factor
        if np.isfinite(y).any(): ax.plot(x,y,'o-',markersize=3,label=label)
    ax.set_yscale('symlog',linthresh=1.)
    if best>=0: ax.axvline(x[best],color='0.4',linestyle='--')
    ax.set(ylabel='Criterion component (symlog)',title='PLIC components (nonempty models)'); ax.legend(fontsize='x-small'); ax.grid(alpha=.2)
    fig.savefig(folder/'plic_path.png',dpi=160); plt.close(fig)

    truth=None
    truth_path=out/'true_graph.npy'
    if truth_path.is_file():
        try:
            truth=np.asarray(np.load(truth_path,allow_pickle=False))
            if truth.shape!=adj.shape:
                truth=None
        except Exception:
            truth=None
    if truth is not None:
        fig_truth,ax_truth=plt.subplots(1,1,figsize=(4.2,4),layout='constrained')
        im=ax_truth.imshow(truth,vmin=0,vmax=1)
        fig_truth.colorbar(im,ax=ax_truth)
        ax_truth.set(title='True adjacency',xlabel='Phase source' if pac else 'Source',ylabel='Amplitude target' if pac else 'Target')
        fig_truth.savefig(folder/'true_adjacency.png',dpi=160)
        plt.close(fig_truth)
        matrices=[('True adjacency',truth,True),('Selected adjacency (all lags)',adj,True),('Group Lasso weights',W,False),('Refitted weights',Wr,False)]
        fig,axs=plt.subplots(2,2,figsize=(10,9),layout='constrained')
        axs=np.asarray(axs).reshape(-1)
    else:
        (folder/'true_adjacency.png').unlink(missing_ok=True)
        matrices=[('Selected adjacency (all lags)',adj,True),('Group Lasso weights',W,False),('Refitted weights',Wr,False)]
        fig,axs=plt.subplots(1,3,figsize=(13,4.5),layout='constrained')
        axs=np.asarray(axs)
    for ax,(name,m,binary) in zip(axs,matrices):
        im=ax.imshow(m,vmin=0,**({'vmax':1} if binary else {}))
        fig.colorbar(im,ax=ax)
        ax.set(title=name,xlabel='Phase source' if pac else 'Source',ylabel='Amplitude target' if pac else 'Target')
    fig.savefig(folder/'network.png',dpi=160); plt.close(fig)
    if lag_weights is not None:
        figures_lagwise(folder, *lag_weights, lag_adjacency, group_mode, pac)
    # Remove obsolete files from a resumed run only after successful rendering.
    for name in ('regularization_path','active_edges','adjacency','weights','weights_refit'):
        (folder/f'{name}.png').unlink(missing_ok=True)


def figures_lagwise(folder, W, Wr, support, group_mode, pac):
    """Common color scale across lags within each coefficient estimator."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    W, Wr, support = map(np.asarray, (W, Wr, support))
    if W.ndim != 3 or W.shape != Wr.shape or W.shape != support.shape:
        raise ValueError('Expected matching (lag, target, source) arrays')
    order = len(W)
    # Three columns and one row per lag: bounded width even for higher orders.
    fig, axes = plt.subplots(order, 3, figsize=(12, 3.4*order), squeeze=False, layout='constrained')
    names = ('Selected lag groups' if group_mode=='edge-lag' else 'Included lag blocks (grouped)', 'Group Lasso weights', 'Refitted weights')
    for col, (array, name) in enumerate(zip((support,W,Wr), names)):
        vmax = 1.0 if col==0 else float(array.max()) or 1.0
        for lag, ax in enumerate(axes[:,col]):
            im = ax.imshow(array[lag], vmin=0, vmax=vmax)
            ax.set(title=f'Lag {lag+1}: {name}', xlabel='Phase source' if pac else 'Source', ylabel='Amplitude target' if pac else 'Target')
        fig.colorbar(im, ax=axes[:,col].tolist(), shrink=.85)
    fig.savefig(folder/'network_lagwise.png', dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7,4), layout='constrained')
    lags = np.arange(1,order+1)
    for array,name in ((W,'Group Lasso'),(Wr,'Refit')):
        ax.plot(lags,np.linalg.norm(array,axis=(1,2)),marker='o',label=name)
    ax.set(xlabel='Lag',ylabel='Frobenius norm of lag weight matrix',title='Lag-specific overall coupling strength')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True)); ax.legend(); ax.grid(alpha=.2)
    fig.savefig(folder/'lag_strength.png',dpi=160); plt.close(fig)


def figures_mc(out,case,rows,sensitivity=None):
    import matplotlib.pyplot as plt
    def save(name): plt.tight_layout(); plt.savefig(out/'figures'/f'case{case}_{name}.png',dpi=160); plt.close()
    keys=['bias_mc_cv','bias_nw','bias_politis','bias_iid']; a=np.array([[r[k] for k in keys] for r in rows]); labels=['MC-CV','NW','Politis','IID']
    plt.bar(labels,a.mean(0)); plt.ylabel('Mean bias'); save('bias_comparison')
    def boxplot(data, names):
        ax=plt.gca(); ax.boxplot(data); ax.set_xticks(range(1,len(names)+1)); ax.set_xticklabels(names)
    boxplot(a,labels); save('bias_distribution')
    boxplot(a[:,1:]-a[:,[0]],['NW - MC-CV','Politis - MC-CV','IID - MC-CV']); plt.axhline(0); save('bias_difference')
    boxplot([[r[f'theta_{j}'] for r in rows] for j in range(4)],['cc','cs','sc','ss']); save('parameter_distribution')
    if sensitivity:
        plt.plot([r['bandwidth'] for r in sensitivity],[r['mean'] for r in sensitivity],'o-'); plt.axhline(a[:,0].mean(),linestyle='--'); plt.xlabel('Bandwidth'); plt.ylabel('Mean bias'); save('hac_sensitivity')


def memory_start(device):
    if str(device).startswith('cuda'):
        import torch
        torch.cuda.reset_peak_memory_stats(device)


def memory_end(device):
    rss=None
    try:
        import resource
        rss=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*(1 if sys.platform=='darwin' else 1024)
    except (ImportError,AttributeError): pass
    alloc=reserved=None
    if str(device).startswith('cuda'):
        import torch
        alloc=int(torch.cuda.max_memory_allocated(device)); reserved=int(torch.cuda.max_memory_reserved(device))
    return dict(process_peak_rss_bytes=rss,cuda_peak_allocated_bytes=alloc,cuda_peak_reserved_bytes=reserved)
