"""Full-coordinate PLE information diagnostics for Model 2 (not MLE Fisher information)."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from .design import PACDesign


def spectrum(A):
    e = np.linalg.eigvalsh((A+A.T)/2)
    cutoff = max(np.max(np.abs(e))*1e-12, np.finfo(float).tiny)
    rank = int(np.sum(e > cutoff))
    return e, rank, float(e[-1]/e[0]) if rank == len(e) else None


def covariance(J, I, N):
    _, rank, _ = spectrum(J)
    if rank != len(J):
        return np.full_like(J, np.nan)
    L = np.linalg.solve(J, I)
    V = np.linalg.solve(J, L.T).T/N
    return (V+V.T)/2


@torch.no_grad()
def moments(D, theta, bandwidth):
    t = D.tensor(theta)
    J = t.new_zeros((D.k,D.k)); phi = t.new_zeros((D.N,D.k))
    z_all = []; ll = 0.
    for i,j,M in D.chunks():
        z = M@t; v = torch.sigmoid(-z)
        J += M.T@((v*torch.sigmoid(z))[:,None]*M)
        scores = v[:,None]*M
        phi.index_add_(0,i,scores); phi.index_add_(0,j,scores)
        ll -= float(torch.nn.functional.softplus(-z).sum())
        z_all.append(z.cpu().numpy())
    J = J.cpu().numpy()/D.B; phi = phi.cpu().numpy()/(D.N-1)
    psi = phi-phi.mean(0); I = psi.T@psi/D.N
    for h in range(1,bandwidth+1):
        C = psi[h:].T@psi[:-h]/D.N
        I += (1-h/(bandwidth+1))*(C+C.T)
    return (J+J.T)/2, 4*(I+I.T)/2, phi, np.concatenate(z_all), ll


def diagnose(D, theta, ridge, bandwidth, out, label, fit_status):
    k = 2*D.p**2
    J,I,phi,z,ll = moments(D,theta,bandwidth)
    A,B,C = J[:k,:k],J[:k,k:],J[k:,k:]
    eig, rank, cond = spectrum(J); ea,ra,ca = spectrum(A); ec,rc,cc = spectrum(C)
    # A generalized Schur complement is deliberately not silently substituted.
    S = A-B@np.linalg.solve(C,B.T) if rc==len(C) else np.full_like(A,np.nan)
    es,rs,cs = spectrum(S) if np.isfinite(S).all() else (np.full(k,np.nan),None,None)
    V = covariance(J,I,D.N); R = J+ridge*np.eye(D.k); Vr = covariance(R,I,D.N)
    # Local Godambe information per endpoint, only when invertible.
    G = J@np.linalg.solve(I,J) if spectrum(I)[1]==D.k else np.full_like(J,np.nan)
    w = np.exp(-np.abs(z))/(1+np.exp(-np.abs(z)))**2
    np.savez_compressed(out/f'{label}.npz', theta=theta,J=J,I_NW=I,phi=phi,J_PAC=A,J_nuisance=C,
        J_profile=S,J_eigenvalues=eig,PAC_eigenvalues=ea,nuisance_eigenvalues=ec,profile_eigenvalues=es,
        covariance_unpenalized=V,covariance_ridge=Vr,Godambe=G,margin=z,logistic_weight=w,
        ridge=ridge,N=D.N,B=D.B,bandwidth=bandwidth)
    def se(V): return np.sqrt(np.where(np.diag(V)>=0,np.diag(V),np.nan))
    with (out/f'{label}_pac.csv').open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['group','target','source','component','theta','J_diagonal','profile_diagonal','se_unpenalized','se_ridge'])
        for j in range(k):
            g=j//2; writer.writerow([g,g//D.p,g%D.p,['cos','sin'][j%2],theta[j],A[j,j],S[j,j],se(V)[j],se(Vr)[j]])
    def finite(v): return float(v) if np.isfinite(v) else None
    return dict(label=label,fit_status=fit_status,ridge=ridge,N=D.N,B=D.B,bandwidth=bandwidth,loglik=ll,
        mean_loss=-ll/D.B,mean_logistic_weight=float(w.mean()),fraction_margin_gt_10=float(np.mean(z>10)),
        margin_quantiles=np.quantile(z,[0,.01,.1,.5,.9,.99,1]).tolist(),
        J_rank=rank,J_condition=cond,J_min=float(eig[0]),J_max=float(eig[-1]),
        PAC_rank=ra,PAC_condition=ca,PAC_min=float(ea[0]),PAC_max=float(ea[-1]),
        nuisance_rank=rc,nuisance_condition=cc,profile_rank=rs,profile_condition=cs,
        profile_min=finite(es[0]),profile_max=finite(es[-1]),PAC_norm=float(np.linalg.norm(theta[:k])),nuisance_norm=float(np.linalg.norm(theta[k:])))


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('result',type=Path)
    p.add_argument('--device',default='cpu'); p.add_argument('--data',type=Path); p.add_argument('--output',type=Path)
    p.add_argument('--refit-tol',type=float,default=1e-9); p.add_argument('--max-iter',type=int,default=2000)
    a=p.parse_args(); torch.set_num_threads(1)
    config=json.loads((a.result/'config.json').read_text()); assert config['model']==2, 'Model 2 only'
    from experiments.reporting import sha256
    data=a.data or Path(config['data']); assert sha256(data)==config['data_sha256'], 'Data hash mismatch'
    out=a.output or a.result/'information'; out.mkdir(parents=True,exist_ok=False)
    D=PACDesign(np.load(data,allow_pickle=False),2,device=a.device,design_mode=config['design_mode'],chunk_size=config['chunk_size'])
    q=config.get('bandwidth'); q=max(1,min(int(np.floor(4*(D.N/100)**(2/9))),D.N-1)) if q is None else q
    ridge=float(config['refit_ridge']); k=2*D.p**2; fixed=np.arange(k,D.k)
    rows=[]; start=np.zeros(D.k)
    # Use all 65 directions even at the nuisance-only point.
    for label,cols in [('baseline',fixed),('full',np.arange(D.k))]:
        fit=D.restrict(cols).fit_refit(l2=ridge,x0=start[cols],tol=a.refit_tol,max_iter=a.max_iter)
        theta=np.zeros(D.k); theta[cols]=fit.x
        if label=='baseline': start=theta.copy()
        status='ok' if fit.success else 'not_converged'
        if np.isfinite(theta).all():
            row=diagnose(D,theta,ridge,q,out,label,status)
        else: row=dict(label=label,fit_status='nonfinite',ridge=ridge)
        row.update(kkt=float(fit.kkt_residual),iterations=int(fit.nit),message=str(fit.message)); rows.append(row)
    best=a.result/'best_model.npz'
    if best.exists():
        with np.load(best) as b: theta=b['theta_refit_full']
        rows.append(diagnose(D,theta,ridge,q,out,'selected','selected_support_only'))
    (out/'summary.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    print(json.dumps(rows,indent=2,allow_nan=False))


if __name__=='__main__': main()
