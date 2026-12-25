"""Appendix Monte Carlo. Run from package root: python -m experiments.reproduce_plic --quick."""
import argparse, csv, json, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from mimm import pair_indices, build_design, torus_features
from mimm.criteria import plic
from mimm.simulation import PPCSampler

CASES={1:[.5,.5,.5,.5],2:[1.,-1.,0.,0.]}
REFERENCE={1:[2891.9,2623.8,171.5,1506.2,57.9],2:[2523.7,2187.9,155.9,1291.4,62.4]}

def fit(D,ridge,record_history=False):
    if not np.isfinite(ridge) or ridge<0: raise ValueError("Invalid ridge")
    def fun(t):
        z=D@t
        return np.logaddexp(0,-z).mean()+ridge*(t@t)/2, -D.T@expit(-z)/len(D)+ridge*t
    hist=[]; khist=[]
    def callback(t):
        v,g=fun(t); hist.append(float(v)); khist.append(float(np.linalg.norm(g,np.inf)))
    x0=np.zeros(D.shape[1])
    if record_history: callback(x0)
    res=minimize(fun,x0,callback=callback if record_history else None,jac=True,method='L-BFGS-B',options={'gtol':1e-9,'ftol':1e-15,'maxiter':1000})
    grad=np.linalg.norm(fun(res.x)[1],np.inf)
    if not np.isfinite(res.x).all() or grad>1e-7: raise RuntimeError(f'PLE not converged: {res.message}, gradient {grad}')
    return (res.x,float(grad),np.array(hist),np.array(khist)) if record_history else (res.x,float(grad))

def evaluate(D,theta,chunk):
    out=np.zeros(len(theta))
    for a in range(0,len(D),chunk):
        z=D[a:a+chunk]@theta.T
        out-=np.logaddexp(0,-z).sum(axis=0)
    return out

def run_case(case,args):
    sampler=PPCSampler(CASES[case],args.grid)
    train_seed,test_seed=np.random.SeedSequence([args.seed,case]).spawn(2)
    train_rng=np.random.default_rng(train_seed); test_rng=np.random.default_rng(test_seed)
    d=1
    N=args.n-2*d
    pairs=pair_indices(args.n,d,endpoint='interior'); local=pairs-d; B=len(pairs)
    if B != N*(N-1)//2: raise RuntimeError('Incomplete pair design')
    def design(rng): return build_design(sampler.sample(args.n,rng),torus_features,d,pairs=pairs,endpoint='interior',chunk_size=16384)
    rows=[]; theta=[]; start=time.monotonic()
    for r in range(args.outer):
        D=design(train_rng); t,g=fit(D,args.ridge)
        c=plic(D,t,local,N,ridge=args.ridge,bandwidth=args.bandwidth)
        theta.append(t); rows.append(dict(replicate=r,train_loglik=c['loglik'],bias_nw=c['bias_nw'],bias_iid=c['bias_iid'],gradient_inf=g,condition_number=c['condition_number'],**{f'theta_{j}':float(v) for j,v in enumerate(t)}))
        if (r+1)%max(1,args.outer//10)==0: print(f'case {case}: outer {r+1}/{args.outer}',flush=True)
    theta=np.asarray(theta); test_sum=np.zeros(args.outer); inner_means=[]
    # Shared independent test pool by default; independent nested loop available.
    if args.inner_mode=='shared':
        for m in range(args.inner):
            D=design(test_rng); vals=np.concatenate([evaluate(D,theta[a:a+args.theta_batch],args.row_chunk) for a in range(0,len(theta),args.theta_batch)])
            test_sum+=vals; inner_means.append(float(vals.mean()))
            if (m+1)%max(1,args.inner//10)==0: print(f'case {case}: inner {m+1}/{args.inner}',flush=True)
    else:
        for r,t in enumerate(theta):
            for _ in range(args.inner): test_sum[r]+=evaluate(design(test_rng),t[None,:],args.row_chunk)[0]
    for row,v in zip(rows,test_sum/args.inner):
        row['test_loglik_mean']=float(v); row['bias_mc']=row['train_loglik']-float(v)
    def stats(key):
        a=np.array([r[key] for r in rows]); sd=float(a.std(ddof=1)) if len(a)>1 else None
        return dict(mean=float(a.mean()),sd=sd,mcse_conditional=None if sd is None else sd/np.sqrt(len(a)))
    inner_se=float(np.std(inner_means,ddof=1)/np.sqrt(args.inner)) if len(inner_means)>1 else None
    summary=dict(case=case,theta_true=CASES[case],N=N,B=B,bandwidth=int(c['bandwidth']),stationary_error=sampler.stationary_error,bias_mc=stats('bias_mc'),bias_nw=stats('bias_nw'),bias_iid=stats('bias_iid'),shared_inner_mcse=inner_se,reference=REFERENCE[case],elapsed_seconds=time.monotonic()-start)
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/f'case{case}_replicates.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    np.save(args.output/f'case{case}_inner_means.npy',np.asarray(inner_means))
    return summary

def main():
    p=argparse.ArgumentParser(); p.add_argument('--quick',action='store_true'); p.add_argument('--n',type=int,default=1000); p.add_argument('--outer',type=int,default=1000); p.add_argument('--inner',type=int,default=5000); p.add_argument('--grid',type=int,default=512); p.add_argument('--ridge',type=float,default=0.); p.add_argument('--bandwidth',type=int); p.add_argument('--seed',type=int,default=42); p.add_argument('--case',choices=['1','2','both'],default='both'); p.add_argument('--inner-mode',choices=['shared','nested'],default='shared'); p.add_argument('--theta-batch',type=int,default=32); p.add_argument('--row-chunk',type=int,default=32768); p.add_argument('--output',type=Path,default=Path('plic_results')); p.add_argument('--backend',choices=['numpy','torch'],default='numpy'); p.add_argument('--devices',default='cpu'); p.add_argument('--torch-threads',type=int,default=1);
    from .reporting import add_options,prepare,json_write
    add_options(p); args=p.parse_args()
    if args.quick: args.n,args.outer,args.inner,args.grid=60,4,6,64
    if min(args.n-3,args.outer,args.inner,args.theta_batch,args.row_chunk)<1 or args.ridge!=0 or args.torch_threads<1: p.error('Invalid experiment settings')
    if args.backend=='numpy' and args.devices!='cpu': p.error('--devices requires --backend torch')
    if args.bandwidth is not None and not 0<=args.bandwidth<args.n-2: p.error('Invalid bandwidth')
    config=vars(args).copy(); config['output']=str(args.output); config['endpoint']='interior'; config['inner_checkpoint_batch']=args.checkpoint_every or 32
    prepare(args,config)
    from .recorded_mc import run,csv_write
    results=[]
    for case in ([1,2] if args.case=='both' else [int(args.case)]):
        results.append(run(case,args)); json_write(args.output/'summary.json',results); print(json.dumps(results[-1],indent=2))
    rows=[]
    for r in results:
        for k in ('bias_mc','bias_mc_cv','bias_nw','bias_politis','bias_iid','bias_nw_minus_mc','bias_politis_minus_mc','bias_iid_minus_mc','bias_nw_minus_cv','bias_politis_minus_cv','bias_iid_minus_cv'):
            rows.append(dict(case=r['case'],method=k,**r[k]))
        if 'oracle_tic_at_true' in r: rows.append(dict(case=r['case'],method='oracle_tic_at_true',mean=r['oracle_tic_at_true'],mcse_approx=r['oracle_tic_at_true_mcse_jackknife']))
    csv_write(args.output/'comparison.csv',rows)
if __name__=='__main__': main()
