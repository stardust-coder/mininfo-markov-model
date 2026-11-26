"""Aggregate sample-size experiments."""
import argparse,json
from pathlib import Path
from .hac_comparison import write

def main():
    p=argparse.ArgumentParser(); p.add_argument('root',type=Path); p.add_argument('--sizes',nargs='+',type=int,required=True); a=p.parse_args(); rows=[]
    for n in sorted(set(a.sizes)):
        for s in json.loads((a.root/f'n_{n}'/'summary.json').read_text()):
            target=s['bias_mc_cv']['mean']
            for method in ('bias_nw','bias_politis','bias_iid','oracle_tic_at_true'):
                if method not in s: continue
                v=s[method] if method.startswith('oracle') else s[method]['mean']; diff=s.get(method+'_minus_cv',{}); rows.append(dict(n=n,case=s['case'],method=method,bandwidth=s.get('politis_bandwidth_mean') if method=='bias_politis' else (s['bandwidth'] if method=='bias_nw' else None),mean=v,mc_cv=target,relative_bias=v/target-1 if target else None,normalized_bias=v/s['N'],normalized_mc_cv=target/s['N'],difference_mcse_approx=diff.get('mcse_approx')))
    write(a.root/'asymptotic.csv',rows)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,8),squeeze=False)
    for c,ax in zip(sorted(set(r['case'] for r in rows)),axes):
        rr=[r for r in rows if r['case']==c]
        for m in dict.fromkeys(r['method'] for r in rr):
            z=[r for r in rr if r['method']==m]; x=[r['n'] for r in z]; ax[0].plot(x,[r['relative_bias'] for r in z],marker='o',label=m); ax[1].plot(x,[r['normalized_bias'] for r in z],marker='o',label=m)
        z=[r for r in rr if r['method']=='bias_nw']; ax[1].plot([r['n'] for r in z],[r['normalized_mc_cv'] for r in z],ls='--',label='MC-CV'); ax[0].axhline(0,color='gray',ls='--')
        for aa,t in zip(ax,['Relative bias','Correction / N']): aa.set(xscale='log',xlabel='n',title=f'Case {c}: {t}'); aa.legend(); aa.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(a.root/'asymptotic.png',dpi=160); plt.close(fig)
if __name__=='__main__': main()
