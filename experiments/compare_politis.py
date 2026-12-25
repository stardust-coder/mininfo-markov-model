"""Compare NW and adaptive Politis-PSD using saved full MC statistics."""
import argparse, csv, json
from pathlib import Path
import numpy as np
from mimm.criteria import _finish_plic
from .hac_comparison import write


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path); p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    summaries=json.loads((a.input/'summary.json').read_text()); rows=[]; agg=[]
    config=json.loads((a.input/'config.json').read_text())
    for s in summaries:
        c=s['case']; rr=[]
        with (a.input/f'case{c}_replicates.csv').open() as f:
            for r in csv.DictReader(f):
                rep=int(r['replicate']); target=float(r['bias_mc_cv'])
                with np.load(a.input/f'case{c}_statistics'/f'{rep:06d}.npz',allow_pickle=False) as z:
                    if 'trial_endpoint_counts' in z and len(z['trial_endpoint_counts'])>1:
                        raise ValueError('This single-series diagnostic does not support multi-trial statistics')
                    v=_finish_plic(float(z['loglik']),z['J'],z['phi'],int(z['B']),int(z['N']),z['ridge_diagonal'] if 'ridge_diagonal' in z else z['ridge'],int(z['bandwidth']))
                    S=v['politis_bandwidth']
                    rr.append(dict(case=c,replicate=rep,bias_nw=v['bias_nw'],bias_politis=v['bias_politis'],bias_iid=v['bias_iid'],bias_mc_cv=target,politis_bandwidth_mean=float(S.mean()),politis_bandwidth_max=int(S.max()),politis_psd_clipped=v['politis_psd_clipped'],politis_min_eigenvalue=v['politis_min_eigenvalue'],politis_fallback_count=v['politis_fallback_count'],politis_bandwidth_matrix=json.dumps(S.tolist())))
        if not rr: raise ValueError(f'No replicates for case {c}')
        rows.extend(rr); target=float(np.mean([r['bias_mc_cv'] for r in rr])); inner=s.get('shared_inner_cv_mcse')
        for method in ('bias_nw','bias_politis','bias_iid'):
            v=np.array([r[method] for r in rr]); diff=v-np.array([r['bias_mc_cv'] for r in rr]); sd=float(v.std(ddof=1)) if len(v)>1 else None
            se=float(diff.std(ddof=1)/np.sqrt(len(v))) if len(v)>1 else None
            total=None if se is None or (config['inner_mode']=='shared' and inner is None) else float(np.hypot(se,inner or 0))
            agg.append(dict(case=c,method=method,n_reps=len(v),mean=float(v.mean()),sd=sd,mc_cv=target,mean_difference=float(diff.mean()),relative_bias=float(v.mean()/target-1) if target else None,difference_mcse_approx=total,ci95_low=None if total is None else float(diff.mean()-1.96*total),ci95_high=None if total is None else float(diff.mean()+1.96*total),rmse_plugin=None if sd is None else float(np.hypot(v.mean()-target,sd)),bandwidth=s['bandwidth'] if method=='bias_nw' else (float(np.mean([r['politis_bandwidth_mean'] for r in rr])) if method=='bias_politis' else 0),politis_bandwidth_max=max(r['politis_bandwidth_max'] for r in rr) if method=='bias_politis' else None,psd_clipped_rate=float(np.mean([r['politis_psd_clipped'] for r in rr])) if method=='bias_politis' else None,fallback_rate=float(np.mean([r['politis_fallback_count']>0 for r in rr])) if method=='bias_politis' else None,oracle=s.get('oracle_tic_at_true')))
        print(f'case {c}: {len(rr)} replicates',flush=True)
    a.output.mkdir(parents=True,exist_ok=True); write(a.output/'politis_replicates.csv',rows); write(a.output/'politis_comparison.csv',agg)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig,axes=plt.subplots(len(summaries),3,figsize=(13,4*len(summaries)),squeeze=False)
    for ax,s in zip(axes,summaries):
        rr=[r for r in agg if r['case']==s['case']]; x=np.arange(len(rr)); labels=['NW','Politis','IID']
        ax[0].bar(x,[r['mean'] for r in rr]); ax[0].axhline(rr[0]['mc_cv'],ls='--',color='black',label='MC-CV')
        if s.get('oracle_tic_at_true') is not None: ax[0].axhline(s['oracle_tic_at_true'],ls=':',color='gray',label='Oracle')
        ax[0].legend()
        ax[1].errorbar(x,[r['mean_difference'] for r in rr],yerr=[1.96*(r['difference_mcse_approx'] or 0) for r in rr],fmt='o',capsize=4); ax[1].axhline(0,ls='--',color='gray')
        ax[2].bar(x,[r['sd'] or 0 for r in rr])
        for aa,title in zip(ax,['Mean correction','Difference from MC-CV (approx. 95% CI)','Across-replicate SD']): aa.set(xticks=x,xticklabels=labels,title=f"Case {s['case']}: {title}"); aa.grid(axis='y',alpha=.2)
    fig.tight_layout(); fig.savefig(a.output/'politis_comparison.png',dpi=160); plt.close(fig)

if __name__=='__main__': main()
