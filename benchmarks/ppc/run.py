"""Run a phase-only benchmark on an (n,p) array of radians."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from experiments.trial_data import load_series, trials, lag_targets, n_transitions, metadata, ic_warning
from benchmarks.surrogates import CORRECTIONS
from .baselines import regression,marginal
from .selection import select

METHODS=('artg_sparse','artg_dense','fourier_var','phase_dynamics','plv','pli','phase_te','artg_dense_te','artg_sparse_te')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,required=True); ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--method',choices=METHODS,required=True); ap.add_argument('--order',type=int,default=1)
    ap.add_argument('--n-alphas',type=int,default=81); ap.add_argument('--alpha-min-ratio',type=float,default=1e-8)
    ap.add_argument('--l2',type=float,default=None); ap.add_argument('--refit-ridge',type=float,default=0.)
    ap.add_argument('--tol',type=float,default=1e-6); ap.add_argument('--relative-tol',type=float,default=1e-3)
    ap.add_argument('--refit-tol',type=float,default=1e-7); ap.add_argument('--max-iter',type=int,default=5000); ap.add_argument('--refit-max-iter',type=int,default=2000)
    ap.add_argument('--correction', choices=CORRECTIONS, default='bh')
    ap.add_argument('--n-surrogates',type=int,default=999); ap.add_argument('--bins',type=int,default=8); ap.add_argument('--seed',type=int,default=0); ap.add_argument('--significance',type=float,default=.05)
    dev=ap.add_mutually_exclusive_group(); dev.add_argument('--device'); dev.add_argument('--devices');
    ap.add_argument('--group-mode',choices=('edge','edge-lag'),default='edge'); ap.add_argument('--weights',choices=('unit','sqrt-size'),default='unit'); ap.add_argument('--artg-solver',choices=('newton','fista'),default='newton')
    ap.add_argument('--artg-form',choices=('difference','full'),default='difference')
    ap.add_argument('--artg-criterion',choices=('aic','tic','tic_hac'),default='aic')
    ap.add_argument('--artg-hac-lag',type=int)
    ap.add_argument('--artg-threshold',type=float,help='Descriptive cutoff for dense AR-TG edge norms (strict >); not a test')
    ap.add_argument('--test-data',type=Path); ap.add_argument('--te-train-fraction',type=float,default=.7); ap.add_argument('--te-gap',type=int); ap.add_argument('--te-draws',type=int,default=128); ap.add_argument('--te-cov-ridge',type=float,default=0.); ap.add_argument('--te-threshold',type=float,help='Optional descriptive threshold in nats; not a significance test')
    ap.add_argument('--no-figures', action='store_true', help='Skip all plots')
    a=ap.parse_args()
    from .devices import parse_devices
    from experiments.candidate_figures import render_saved_run
    from .selection import group_indices
    artg=a.method.startswith('artg_')
    if a.l2 is None: a.l2=0. if artg else 1e-5
    if artg and (a.l2!=0 or a.refit_ridge!=0 or a.te_cov_ridge!=0):
        ap.error('AR-TG ridge is disabled: l2, refit-ridge and te-cov-ridge must be zero')
    try: devices=parse_devices(a.devices or a.device or ('cuda:0,cuda:1,cuda:2,cuda:3' if artg else 'cpu'))
    except ValueError as e: ap.error(str(e))
    a.device=','.join(devices); a.devices=list(devices)
    if a.device!='cpu':
        if not artg: ap.error('CUDA is supported only for AR-TG methods')
        try: import torch
        except ImportError: ap.error("PyTorch is required for CUDA; install it or set DEVICES=cpu")
        if any(int(d.split(':')[1])>=torch.cuda.device_count() for d in devices): ap.error('Requested CUDA devices unavailable; set DEVICES=cpu or specify available GPUs')
    if a.method in ('artg_dense','artg_dense_te','plv','pli','phase_te') and (a.group_mode!='edge' or a.weights!='unit'): ap.error('Group settings apply only to sparse methods')
    if a.method=='phase_dynamics' and a.order!=1: ap.error('phase_dynamics supports order=1 only')
    if a.artg_criterion != 'aic' and (a.method != 'artg_sparse' or a.refit_ridge != 0):
        ap.error('TIC is supported only for artg_sparse with refit-ridge=0')
    if a.artg_hac_lag is not None and (a.artg_criterion != 'tic_hac' or a.artg_hac_lag < 0):
        ap.error('HAC lag requires tic_hac and a nonnegative lag')
    te_method=a.method in ('artg_dense_te','artg_sparse_te')
    if te_method and a.artg_solver!='newton': ap.error('AR-TG TE requires artg-solver=newton')
    try:
        x=load_series(a.data)
        blocks=trials(x,a.order+2)
        if a.order<1: raise ValueError('Order must be positive')
    except ValueError as exc: ap.error(str(exc))
    if a.method in ('artg_sparse','artg_dense','fourier_var','phase_dynamics') and a.artg_criterion=='aic':
        ic_warning(x,'AIC')
    if a.n_alphas<1 or not 0<a.alpha_min_ratio<=1 or min(a.l2,a.refit_ridge,a.relative_tol)<0 or min(a.tol,a.refit_tol)<=0 or min(a.max_iter,a.refit_max_iter)<1: ap.error('invalid optimization settings')
    if a.device!='cpu' and a.artg_solver!='newton': ap.error('CUDA requires artg-solver=newton')
    if a.te_threshold is not None and (not te_method or not np.isfinite(a.te_threshold) or a.te_threshold<0): ap.error('TE threshold requires an AR-TG TE method and a finite nonnegative cutoff')
    if a.artg_threshold is not None and (a.method!='artg_dense' or not np.isfinite(a.artg_threshold) or a.artg_threshold<0): ap.error('ARTG threshold requires artg_dense and finite nonnegative cutoff')
    n,p=blocks.shape[0]*blocks.shape[1],blocks.shape[2]; nobs=n_transitions(x,a.order); out=a.output; out.mkdir(parents=True,exist_ok=True)
    # Reject output reuse across methods; remove obsolete path files only after successful non-path fit.
    if (out/'config.json').exists():
        old_method=json.loads((out/'config.json').read_text()).get('method')
        if {'artg':'artg_sparse','artg_te':'artg_dense_te'}.get(old_method,old_method)!=a.method: ap.error('OUTPUT contains a different method; choose a new directory')
    def clear_path():
        for name in ('path.csv','path.npz','figures/aic_path.png'):
            (out/name).unlink(missing_ok=True)
    config=vars(a).copy(); config.update(data=str(a.data.resolve()),output=str(out),data_sha256=hashlib.sha256(a.data.read_bytes()).hexdigest(),dim=p,features='phase',matrix_orientation='target,source',device=a.device,group_mode=a.group_mode,group_weights=a.weights)
    config.update(metadata(x),ic_provisional=len(blocks)>1 and a.method in ('artg_sparse','artg_dense','artg_sparse_te','fourier_var','phase_dynamics'))
    config['test_data']=str(a.test_data.resolve()) if a.test_data else None
    if te_method:
        from .artg_te import run
        test=load_series(a.test_data) if a.test_data else None
        if a.test_data: config['test_data_sha256']=hashlib.sha256(a.test_data.read_bytes()).hexdigest()
        W,summary,extra=run(x,a.order,sparse=a.method=='artg_sparse_te',sparse_options=dict(n_alphas=a.n_alphas,alpha_min_ratio=a.alpha_min_ratio,l2=a.l2,tol=a.tol,relative_tol=a.relative_tol,max_iter=a.max_iter),test=test,train_fraction=a.te_train_fraction,gap=a.te_gap,device=a.device,ridge=a.refit_ridge,tol=a.refit_tol,max_iter=a.refit_max_iter,draws=a.te_draws,cov_ridge=a.te_cov_ridge,seed=a.seed,group_mode=a.group_mode,weight_mode=a.weights,path_out=out if a.method=='artg_sparse_te' else None,form=a.artg_form,save_figures=not a.no_figures)
        if a.method=='artg_dense_te': clear_path()
        A=None if a.te_threshold is None else (W>a.te_threshold).astype(int)
        summary.update(method=a.method,directed=True,criterion='heldout_multivariate_te',n_edges=None if A is None else int(A.sum()),threshold=a.te_threshold,units='nats')
        np.savez_compressed(out/'best_model.npz',weights=W,**extra,**({'adjacency':A} if A is not None else {}))
        (out/'config.json').write_text(json.dumps(config,indent=2)); (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
        for old in out.glob('n_edges=*.txt'): old.unlink()
        if A is not None: (out/f'n_edges={A.sum()}.txt').write_text(f'n_edges={A.sum()}\n')
        from .reporting import te_figures
        if not a.no_figures:
            te_figures(out,W,A)
            render_saved_run(out)
        print(json.dumps(summary,indent=2)); return
    if a.method=='artg_dense':
        from .artg import design,objective
        from .artg_fast import objectives
        from .dense import fit_dense
        c=2 if a.artg_form=='difference' else 4
        if a.artg_solver=='newton': funs=objectives(x,a.order,a.device,a.artg_form)
        else:
            D=design(x,a.order,a.artg_form); target=lag_targets(x,a.order); y=np.stack([np.cos(target),np.sin(target)],-1)
            funs=[objective(D,y[:,i]) for i in range(p)]
        B,summary=fit_dense(funs,2+p*a.order*c,nobs,a.refit_ridge,a.refit_tol,a.refit_max_iter)
        clear_path()
        T=B[:,2:].reshape(p,p,a.order,c).transpose(2,0,1,3)
        # Same coefficient norm as the sparse method; no thresholding of weights.
        W=np.linalg.norm(T,axis=(0,3))
        A=None if a.artg_threshold is None else (W>a.artg_threshold).astype(int)
        summary.update(method=a.method,artg_form=a.artg_form,directed=True,threshold=a.artg_threshold,criterion='descriptive_threshold' if A is not None else 'dense_fit',n_edges=None if A is None else int(A.sum()),n_cross_channel_edges=None if A is None else int(A.sum()-np.trace(A)))
        extra=dict(theta=T,intercept=B[:,:2],weights_lag=np.linalg.norm(T,axis=-1),order=a.order,group_mode='edge')
        if A is not None: extra.update(adjacency=A,adjacency_lag=np.broadcast_to(A,(a.order,p,p)).copy())
        np.savez_compressed(out/'best_model.npz',weights=W,**extra)
        (out/'config.json').write_text(json.dumps(config,indent=2)); (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
        for old in out.glob('n_edges=*.txt'): old.unlink()
        if A is not None: (out/f'n_edges={A.sum()}.txt').write_text(f'n_edges={A.sum()}\nn_cross_channel_edges={A.sum()-np.trace(A)}\n')
        from .reporting import dense_figures
        if not a.no_figures:
            dense_figures(out,W,A)
            render_saved_run(out)
        print(json.dumps(summary,indent=2)); return
    extra={}; rows=None
    complexity = None
    score_name = 'aic'
    if a.method == 'artg_sparse' and a.artg_criterion != 'aic':
        from .artg_tic import make_correction
        score_name = a.artg_criterion
        complexity, lag = make_correction(x, a.order, a.artg_form, score_name, a.artg_hac_lag)
        config['effective_hac_lag'] = lag
    if a.method in ('artg_sparse','fourier_var','phase_dynamics'):
        if a.method=='artg_sparse':
            from .artg import design,objective
            from .artg_fast import objectives
            offset,c,criterion=2,2 if a.artg_form=='difference' else 4,None
            if a.artg_solver=='newton': funs=objectives(x,a.order,a.device,a.artg_form)
            else:
                D=design(x,a.order,a.artg_form); target=lag_targets(x,a.order); y=np.stack([np.cos(target),np.sin(target)],-1)
                funs=[objective(D,y[:,i]) for i in range(p)]
        else: funs,offset,c,criterion=regression(x,a.order,a.method)
        print(f'[{a.method}] device={a.device}, n={n}, p={p}, order={a.order}',flush=True)
        gs=group_indices(p,a.order,c,offset,a.group_mode)
        alphas,amax,rows,B,R,mask,best=select(funs,p,a.order,c,offset,[gs]*p,nobs,n_alphas=a.n_alphas,alpha_min_ratio=a.alpha_min_ratio,l2=a.l2,refit_ridge=a.refit_ridge,tol=a.tol,relative_tol=a.relative_tol,refit_tol=a.refit_tol,max_iter=a.max_iter,refit_max_iter=a.refit_max_iter,criterion=criterion,progress=True,weight_mode=a.weights,complexity=complexity,score_name=score_name)
        from .reporting import save_path
        T,Tr,A_lag=save_path(out,(alphas,amax,rows,B,R,mask,best),p,a.order,c,offset,a.group_mode,a.weights)
        A=A_lag[best].any(0).astype(int)
        W=np.linalg.norm(T[best],axis=(0,3)); Wr=np.linalg.norm(Tr[best],axis=(0,3))
        extra=dict(theta=T[best],theta_refit=Tr[best],intercept=B[best,:,:offset],intercept_refit=R[best,:,:offset],adjacency_lag=A_lag[best].astype(int),weights_lag=np.linalg.norm(T[best],axis=-1),weights_refit_lag=np.linalg.norm(Tr[best],axis=-1),alpha=alphas[best],aic=rows[best]['aic'],criterion='aic' if a.refit_ridge==0 else 'aic_ridge_approx',order=a.order,group_mode=a.group_mode,group_weights=a.weights)
        if score_name != 'aic':
            extra.update(criterion=score_name, criterion_score=rows[best]['criterion_score'], effective_df=rows[best]['effective_df'])
        summary=dict(best=rows[best],alpha_max=amax,n_candidates=len(rows),n_valid=sum(r['status']=='ok' for r in rows),criterion=str(extra['criterion']))
    else:
        A,W,P,Q=marginal(x,a.method,order=a.order,n_surrogates=a.n_surrogates,bins=a.bins,seed=a.seed,alpha=a.significance,correction=a.correction)
        clear_path()
        Wr=None; extra=dict(pvalues=P,pvalues_adjusted=Q,criterion=a.correction+'_circular_shift')
        summary=dict(criterion=a.correction+'_circular_shift')
        config.update(effective_surrogates=(a.n_surrogates if len(blocks)>1 else min(a.n_surrogates,n-1)),
                      joint_surrogates=a.n_surrogates if a.correction=='max-stat' else None)
    summary.update(method=a.method,n_edges=int(A.sum()),n_cross_channel_edges=int(A.sum()-np.trace(A)),directed=a.method not in ('plv','pli'),n_undirected_edges=int(A.sum()//2) if a.method in ('plv','pli') else None)
    np.savez_compressed(out/'best_model.npz',adjacency=A,weights=W,**({'weights_refit':Wr} if Wr is not None else {}),**extra)
    (out/'config.json').write_text(json.dumps(config,indent=2)); (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    for old in out.glob('n_edges=*.txt'): old.unlink()
    (out/f'n_edges={A.sum()}.txt').write_text(f'n_edges={A.sum()}\nn_cross_channel_edges={A.sum()-np.trace(A)}\n')
    from .reporting import figures
    if not a.no_figures:
        figures(out,A,W,Wr,rows,summary,adjusted=extra.get('pvalues_adjusted'),significance=a.significance)
        if a.method not in ('plv','pli','phase_te'): render_saved_run(out)
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
