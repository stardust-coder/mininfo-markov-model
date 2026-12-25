"""Compare HAC corrections using saved MC endpoint scores, without refitting."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from mimm.ridge import ridge_vector


def weights(kernel, q, n):
    u=np.arange(1,n)/float(q+1)
    if kernel=='bartlett': return np.maximum(1-u,0)
    if kernel=='parzen': return np.where(u<=.5,1-6*u*u+6*u**3,np.where(u<1,2*(1-u)**3,0))
    if kernel=='flat-top': return np.clip(2*(1-u),0,1)
    if kernel=='truncated': return (u<1).astype(float)
    if kernel=='qs':
        x=6*np.pi*u/5
        return 25/(12*np.pi**2*u**2)*(np.sin(x)/x-np.cos(x))
    raise ValueError(kernel)


def corrections(z, qs, kernels):
    if 'trial_endpoint_counts' in z and len(z['trial_endpoint_counts'])>1:
        raise ValueError('This single-series diagnostic does not support multi-trial statistics; use recompute_hac')
    phi=z['phi']; n=int(z['N']); b=int(z['B']); J=z['J']; A=J+np.diag(ridge_vector(z['ridge_diagonal'] if 'ridge_diagonal' in z else z['ridge'],len(J)))
    psi=phi-phi.mean(0); g0=4*psi.T@psi/n
    # FFT computes all lag cross-covariances with denominator N.
    f=np.fft.rfft(psi,n=2*n,axis=0)
    ac=np.fft.irfft(f[:,:,None]*f[:,None,:].conj(),n=2*n,axis=0)[:n]/n
    terms=4*(ac[1:]+ac[1:].transpose(0,2,1))
    def value(I): return float(b/n*np.trace(np.linalg.solve(A,I)))
    yield 'iid',0,value(4*phi.T@phi/n),float(np.linalg.eigvalsh(4*phi.T@phi/n)[0]),False
    for kernel in kernels:
        for q in qs:
            if q>=n: continue
            I=g0 if q==0 else g0+np.einsum('h,hij->ij',weights(kernel,q,n),terms)
            I=(I+I.T)/2; eig,V=np.linalg.eigh(I)
            yield kernel,q,value(I),float(eig[0]),False
            if kernel in ('flat-top','truncated'):
                yield kernel+'-psd',q,value((V*np.maximum(eig,0))@V.T),float(eig[0]),bool(eig[0]<0)


def write(path, rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('input',type=Path); p.add_argument('--output',type=Path,required=True); p.add_argument('--bandwidths',default='0,2,4,6,8,10,15,20,30,40,50,75,100'); p.add_argument('--kernels',default='bartlett,parzen,qs,flat-top,truncated'); a=p.parse_args()
    qs=sorted(set(map(int,a.bandwidths.split(',')))); kernels=list(dict.fromkeys(a.kernels.split(',')))
    if min(qs)<0 or not set(kernels)<= {'bartlett','parzen','qs','flat-top','truncated'}: p.error('Invalid bandwidths/kernels')
    summary=json.loads((a.input/'summary.json').read_text()); rows=[]; agg=[]
    for s in summary:
        c=s['case']; reps={int(r['replicate']):float(r['bias_mc_cv']) for r in csv.DictReader((a.input/f'case{c}_replicates.csv').open())}; groups={}
        for r,target in sorted(reps.items()):
            with np.load(a.input/f'case{c}_statistics'/f'{r:06d}.npz',allow_pickle=False) as z:
                for k,q,b,e,clipped in corrections(z,qs,kernels):
                    row=dict(case=c,replicate=r,kernel=k,bandwidth=q,bias=b,mc_cv=target,difference=b-target,min_eigenvalue=e,psd_clipped=clipped); rows.append(row); groups.setdefault((k,q),[]).append(row)
        for (k,q),rr in groups.items():
            v=np.array([r['bias'] for r in rr]); diff=np.array([r['difference'] for r in rr]); target=s['bias_mc_cv']['mean']; sd=float(v.std(ddof=1)) if len(v)>1 else None; se=float(diff.std(ddof=1)/np.sqrt(len(v))) if len(v)>1 else None; inner=s.get('shared_inner_cv_mcse'); total=None if se is None or inner is None else float(np.hypot(se,inner))
            agg.append(dict(case=c,kernel=k,bandwidth=q,n_reps=len(v),mean=float(v.mean()),sd=sd,mcse_conditional=None if sd is None else sd/np.sqrt(len(v)),mc_cv=target,mean_difference=float(diff.mean()),relative_bias=None if target==0 else float(v.mean()/target-1),difference_mcse_approx=total,negative_eigenvalue_rate=float(np.mean([r['min_eigenvalue']<0 for r in rr])),psd_clipped_rate=float(np.mean([r['psd_clipped'] for r in rr])),oracle=s.get('oracle_tic_at_true')))
        print(f'case {c}: {len(reps)} replicates processed',flush=True)
    a.output.mkdir(parents=True,exist_ok=True); write(a.output/'hac_replicates.csv',rows); write(a.output/'hac_comparison.csv',agg)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig,axes=plt.subplots(len(summary),3,figsize=(15,4.5*len(summary)),squeeze=False)
    for ax,s in zip(axes,summary):
        c=s['case']; rr=[r for r in agg if r['case']==c]; target=s['bias_mc_cv']['mean']
        for k in dict.fromkeys(r['kernel'] for r in rr):
            z=[r for r in rr if r['kernel']==k]; x=[r['bandwidth'] for r in z]
            for aa,key in zip(ax,['mean','relative_bias','sd']): aa.plot(x,[r[key] for r in z],marker='.',label=k)
        ax[0].axhline(target,color='black',ls='--',label='MC-CV');
        if s.get('oracle_tic_at_true') is not None: ax[0].axhline(s['oracle_tic_at_true'],color='gray',ls=':',label='Oracle')
        ax[1].axhline(0,color='black',ls='--')
        for aa,title in zip(ax,['Mean correction','Relative bias','Across-replicate SD']): aa.set(title=f'Case {c}: {title}',xlabel='Bandwidth q'); aa.grid(alpha=.2)
        ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(a.output/'hac_comparison.png',dpi=160); plt.close(fig)

if __name__=='__main__': main()
