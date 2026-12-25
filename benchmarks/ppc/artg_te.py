"""Multivariate AR-TG TE (Goffinet et al., arXiv:2606.00496, Eq. 24, 27-28)."""
import numpy as np
from scipy.special import i0e, logsumexp
from .artg_fast import objectives, newton_refit
from experiments.trial_data import series, trials, n_transitions, ic_warning


def histories(x, order):
    x=series(x,order+1)
    if x.ndim==3:
        parts=[histories(r,order) for r in x]
        return tuple(np.concatenate([v[i] for v in parts],axis=0) for i in range(2))
    n,p=x.shape
    past=np.stack([x[order-l:n-l] for l in range(1,order+1)],axis=2)
    z=np.stack([np.cos(past),np.sin(past)],axis=-1).reshape(n-order,2*p*order)
    y=np.stack([np.cos(x[order:]),np.sin(x[order:])],axis=-1)
    return z,y


def design(z):
    a=np.column_stack([np.ones(len(z)),z]); q=a.shape[1]
    D=np.zeros((len(z),2,2*q)); D[:,0,:q]=a; D[:,1,q:]=a
    return D


def log_density(eta,y):
    k=np.linalg.norm(eta,axis=-1)
    return (eta*y).sum(-1)-k-np.log(i0e(k))-np.log(2*np.pi)


def coefficient_count(form):
    if form == 'difference': return 2
    if form == 'full': return 4
    raise ValueError('unknown AR-TG form')


def natural_coefficients(packed,p,order,form):
    """Convert edge-packed coefficients to intercept + cos/sin input matrix."""
    blocks=packed[:,2:].reshape(p,p,order,coefficient_count(form))
    if form == 'difference':
        a,b=blocks[...,0],blocks[...,1]
        blocks=np.stack([a,-b,b,a],axis=-1)
    matrices=blocks.reshape(p,p,order,2,2)
    return np.concatenate([packed[:,:2,None],matrices.transpose(0,3,1,2,4).reshape(p,2,-1)],axis=2)


def fit(train,order,device='cpu',ridge=0.,tol=1e-7,max_iter=2000,form='difference'):
    from .devices import target_map
    if ridge!=0: raise ValueError("AR-TG ridge is disabled")
    p=train.shape[-1]; c=coefficient_count(form)
    fs=objectives(train,order,device,form)
    b0=np.zeros(2+p*order*c); mask=np.ones_like(b0,dtype=bool)
    B=[]; residual=[]
    fits=target_map(fs,lambda i: newton_refit(fs[i],b0,mask,ridge,tol,max_iter))
    for i,(b,e,ok) in enumerate(fits):
        if not ok or not np.isfinite(b).all(): raise RuntimeError(f'AR-TG TE target {i+1}: refit failed, KKT={e:g}')
        B.append(b); residual.append(float(e))
        print(f'[artg_te] target {i+1}/{p} fitted, KKT={e:g}',flush=True)
    return natural_coefficients(np.array(B),p,order,form),residual


def conditional_gaussian(mu,cov,ids,z):
    other=np.setdiff1d(np.arange(len(mu)),ids)
    cross=cov[np.ix_(ids,other)]
    if len(other):
        gain=np.linalg.solve(cov[np.ix_(other,other)],cross.T).T
        mean=mu[ids]+(z[:,other]-mu[other])@gain.T
        S=cov[np.ix_(ids,ids)]-gain@cross.T
    else:
        mean=np.broadcast_to(mu[ids],(len(z),len(ids))); S=cov[np.ix_(ids,ids)]
    return mean,(S+S.T)/2


def estimate(z_train,z,y,B,order,*,draws=128,cov_ridge=0.,seed=0,chunk=128):
    if draws<1 or cov_ridge!=0 or chunk<1: raise ValueError('invalid imputation settings; covariance ridge must be zero')
    p=y.shape[1]; mu=z_train.mean(0); a=z_train-mu
    cov=a.T@a/len(a)
    eta=B[:,:,0][None,:,:]+np.einsum('tq,icq->tic',z,B[:,:,1:])
    full=log_density(eta,y); score=np.zeros((p,p)); rng=np.random.default_rng(seed)
    for j in range(p):
        ids=np.arange(2*order*j,2*order*(j+1)); mean,S=conditional_gaussian(mu,cov,ids,z)
        L=np.linalg.cholesky(S); W=B[:,:,1:][:,:,ids]
        total=np.zeros(p)
        for start in range(0,len(z),chunk):
            sl=slice(start,min(start+chunk,len(z))); m=mean[sl]
            samples=m[:,None,:]+rng.standard_normal((len(m),draws,len(ids)))@L.T
            altered=eta[sl,None,:,:]+np.einsum('tmq,icq->tmic',samples-z[sl,None,:][:,:,ids],W)
            reduced=logsumexp(log_density(altered,y[sl,None,:,:]),axis=1)-np.log(draws)
            total+=(full[sl]-reduced).sum(0)
        score[:,j]=total/len(z)
        print(f'[artg_te] imputed source {j+1}/{p}',flush=True)
    np.fill_diagonal(score,0.)
    return score,mu,cov


def fit_sparse(train,order,device,ridge,tol,max_iter,options,group_mode="edge",weight_mode="unit",return_path=False,form="difference"):
    from .artg_fast import objectives
    from .selection import select,group_indices
    if ridge!=0 or options.get("l2",0)!=0: raise ValueError("AR-TG ridge is disabled")
    options=dict(options,l2=0.)
    ic_warning(train,"AIC (AR-TG sparse TE)")
    p=train.shape[-1]
    c=coefficient_count(form)
    groups=group_indices(p,order,c,2,group_mode)
    alphas,amax,rows,B,R,mask,best=select(
        objectives(train,order,device,form),p,order,c,2,[groups]*p,n_transitions(train,order),
        refit_ridge=ridge,refit_tol=tol,refit_max_iter=max_iter,progress=True,weight_mode=weight_mode,**options)
    natural=natural_coefficients(R[best],p,order,form)
    support=mask[best,:,2:].reshape(p,p,order,c).any(axis=(2,3))
    if return_path:
        return natural,rows[best],support,(alphas,amax,rows,B,R,mask,best)
    return natural,rows[best],support


def run(x,order,*,sparse=False,sparse_options=None,test=None,train_fraction=.7,gap=None,device='cpu',ridge=0.,tol=1e-7,max_iter=2000,draws=128,cov_ridge=0.,seed=0,group_mode="edge",weight_mode="unit",path_out=None,form="difference",save_figures=True):
    if ridge!=0 or cov_ridge!=0: raise ValueError('AR-TG ridge is disabled')
    x=series(x,order+2)
    c=coefficient_count(form)
    if test is None:
        if not 0<train_fraction<1: raise ValueError('train_fraction must be in (0,1)')
        gap=order if gap is None else gap
        if gap<0: raise ValueError('gap must be nonnegative')
        cut=int(x.shape[-2]*train_fraction)
        train,test=x[..., :cut, :],x[..., cut+gap:, :]
        split='chronological_holdout' if x.ndim==2 else 'within_trial_chronological_holdout'
    else:
        train=x; split='separate_test_file'
    train,test=series(train,order+2),series(test,order+2)
    if test.shape[-1]!=train.shape[-1]: raise ValueError('invalid train/test phase arrays')
    zt,yt=histories(train,order); z,y=histories(test,order)
    if sparse:
        B,best,support,path=fit_sparse(train,order,device,ridge,tol,max_iter,sparse_options or {},group_mode,weight_mode,True,form=form)
        if path_out is not None:
            from .reporting import save_path, path_figure
            save_path(path_out,path,train.shape[-1],order,c,2,group_mode,weight_mode)
            if save_figures: path_figure(path_out,path[2],dict(best=best))
        diagnostics=dict(prediction_fit='sparse',prediction_best=best,prediction_criterion='aic' if ridge==0 else 'aic_ridge_approx')
    else:
        B,residual=fit(train,order,device,ridge,tol,max_iter,form=form)
        diagnostics=dict(prediction_fit='dense',kkt=residual)
    score,mu,cov=estimate(zt,z,y,B,order,draws=draws,cov_ridge=cov_ridge,seed=seed)
    extra=dict(natural_coefficients=B,imputation_mean=mu,imputation_covariance=cov)
    if sparse:
        score[~support]=0.
        extra['prediction_adjacency']=support.astype(int)
        extra['prediction_adjacency_lag']=path[5][path[6],:,2:].reshape(train.shape[-1],train.shape[-1],order,c).any(-1).transpose(2,0,1).astype(int)
        extra.update(group_mode=group_mode,group_weights=weight_mode)
    return score,dict(n_train=sum(map(len,trials(train))),n_test=sum(map(len,trials(test))),n_train_trials=len(trials(train)),n_test_trials=len(trials(test)),n_test_predictions=len(z),split=split,artg_form=form,**diagnostics),extra
