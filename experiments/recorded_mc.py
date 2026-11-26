"""Checkpointable full-pair MC. All random streams are indexed by replicate."""
import csv, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import multiprocessing as mp
import numpy as np
from mimm.simulation import PPCSampler
from mimm.criteria import plic, _finish_plic
from mimm import pair_indices,build_design,torus_features
from .reproduce_plic import CASES,REFERENCE,fit,evaluate
from .reporting import atomic,checkpoint,restore,figures_mc,memory_start,memory_end

_CTX=None

def init(case,args,device):
    global _CTX
    sampler=PPCSampler(CASES[case],args.grid)
    if args.backend=='torch':
        import torch
        torch.set_num_threads(args.torch_threads)
        if device.startswith('cuda:'): torch.cuda.set_device(device)
        from mimm.torch_backend import TorchDesign
        def design(x,mode): return TorchDesign(x,torus_features,1,device=device,chunk_size=args.row_chunk,design_mode=mode)
    else:
        pairs=pair_indices(args.n,1,endpoint='interior')
        def design(x,mode): return build_design(x,torus_features,1,pairs=pairs,endpoint='interior',chunk_size=args.row_chunk)
    def get(kind,r,m=0):
        rng=np.random.default_rng(np.random.SeedSequence([args.seed,case,kind,r,m]))
        return design(sampler.sample(args.n,rng),"auto" if kind==0 else "matrix-free")
    def ev(D,theta):
        theta=np.atleast_2d(theta)
        if args.backend=='torch': return D.evaluate(theta,args.theta_batch)
        return np.concatenate([evaluate(D,theta[a:a+args.theta_batch],args.row_chunk) for a in range(0,len(theta),args.theta_batch)])
    def ic(D,t):
        if args.backend=='torch': return D.plic(t,ridge=args.ridge,bandwidth=args.bandwidth)
        return plic(D,t,pairs-1,args.n-2,ridge=args.ridge,bandwidth=args.bandwidth)
    _CTX=(case,args,get,ev,ic,device)


def outer(r):
    case,args,get,ev,ic,device=_CTX; memory_start(device); D=get(0,r); truth=np.array(CASES[case]); full=args.save_level=='full'
    if args.backend=='torch':
        f=D.fit(l2=args.ridge,tol=1e-7,max_iter=1000,record_history=full)
        if not f.success: raise RuntimeError(f'Nonconverged replicate {r}')
        t=f.x; g=float(np.max(np.abs(f.jac)))
    elif full: t,g,history,khistory=fit(D,args.ridge,record_history=True)
    else: t,g=fit(D,args.ridge)
    c=ic(D,t); o=ic(D,truth) if full else None; base=float(o['loglik'] if full else ev(D,truth)[0]); row=dict(replicate=r,train_loglik=c['loglik'],train_loglik_true=base,bias_nw=c['bias_nw'],bias_politis=c['bias_politis'],politis_bandwidth_mean=float(c['politis_bandwidth'].mean()),politis_bandwidth_max=int(c['politis_bandwidth'].max()),politis_psd_clipped=c['politis_psd_clipped'],politis_min_eigenvalue=c['politis_min_eigenvalue'],politis_fallback_count=c['politis_fallback_count'],bias_iid=c['bias_iid'],gradient_inf=g,condition_number=c['condition_number'],**{f'theta_{j}':float(v) for j,v in enumerate(t)})
    if full:
        dest=args.output/f'case{case}_statistics'/f'{r:06d}.npz'
        atomic(dest,lambda stream:np.savez_compressed(stream,**{k:c[k] for k in ('J','I','I_NW','I_POLITIS','politis_bandwidth','phi','bandwidth')},score_true=o['phi'].mean(0),J_true=o['J'],theta=t,theta_true=truth,ridge=args.ridge,N=args.n-2,B=(args.n-2)*(args.n-3)//2,loglik=c['loglik'],objective_history=f.objective_history if args.backend=='torch' else history,kkt_history=f.kkt_history if args.backend=='torch' else khistory))
    del D
    if args.inner_mode=='nested':
        total=np.zeros(2)
        for m in range(args.inner): total+=ev(get(2,r,m),np.stack([t,truth]))
        row['test_loglik_mean'],row['test_loglik_true_mean']=map(float,total/args.inner)
    row.update(device=device,**memory_end(device))
    return row


def inner(job):
    indices,theta=job; case,args,get,ev,ic,device=_CTX; memory_start(device); total=np.zeros(len(theta)+1); means=[]; truth=np.array(CASES[case]); alltheta=np.vstack([theta,truth])
    for m in indices:
        vals=ev(get(1,m),alltheta); total+=vals; means.append((m,float(vals[:-1].mean()),float(vals[-1])))
    return total,means,memory_end(device)


def csv_write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r))); w.writeheader(); w.writerows(rows)


def run(case,args):
    devices=[d.strip() for d in args.devices.split(',')]; print(f"[MC] case={case}, devices={devices}, outer={args.outer}, inner={args.inner}",flush=True); start=time.monotonic(); N=args.n-2; B=N*(N-1)//2
    if args.backend=='torch':
        import torch
        cuda=[d for d in devices if d!='cpu']
        if len(set(cuda))!=len(cuda) or any(not d.startswith('cuda:') or not d[5:].isdigit() or int(d[5:])>=torch.cuda.device_count() for d in cuda): raise ValueError('Invalid CUDA devices')
    cp=args.output/'checkpoints'; step=args.checkpoint_every or 32
    from concurrent.futures import as_completed
    with ExitStack() as stack:
        pools=[stack.enter_context(ProcessPoolExecutor(max_workers=1,mp_context=mp.get_context('spawn'),initializer=init,initargs=(case,args,d))) for d in devices] if len(devices)>1 else []
        if not pools: init(case,args,devices[0])
        def dispatch(fn,jobs,phase,reduce=None,fingerprint=None):
            # Atomic checkpoints per completed batch, no partial batch double counting.
            result={}; pending=[]; count=0
            for i,job in enumerate(jobs):
                path=cp/f'case{case}_{phase}_{i:07d}.pkl'
                if args.checkpoint_every and path.exists() and not (phase=='outer' and args.save_level=='full' and not (args.output/f'case{case}_statistics'/f'{job:06d}.npz').is_file()):
                    v=restore(path)
                    if fingerprint is not None:
                        if v[0]!=fingerprint:
                            pending.append((i,job,path)); continue
                        v=v[1]
                    if reduce is None: result[i]=v
                    else: reduce(v)
                    count+=1
                else: pending.append((i,job,path))
            def done(i,path,v):
                nonlocal count
                if args.checkpoint_every: checkpoint(path,v if fingerprint is None else (fingerprint,v))
                if reduce is None: result[i]=v
                else: reduce(v)
                count+=1
                if count%max(1,len(jobs)//10)==0 or count==len(jobs): print(f'case {case}: {phase} {count}/{len(jobs)}',flush=True)
            if not pools:
                for i,job,path in pending: done(i,path,fn(job))
            else:
                it=iter(pending); active={}
                def submit(pool):
                    try: i,job,path=next(it)
                    except StopIteration: return
                    active[pool.submit(fn,job)]=(pool,i,path)
                for pool in pools: submit(pool)
                while active:
                    f=next(as_completed(active)); pool,i,path=active.pop(f); done(i,path,f.result()); submit(pool)
            return [result[i] for i in range(len(jobs))] if reduce is None else None
        rows=dispatch(outer,list(range(args.outer)),'outer')
        means=[]; inner_memory=[]
        if args.inner_mode=='shared':
            theta=np.array([[r[f'theta_{j}'] for j in range(4)] for r in rows]); jobs=[(list(range(a,min(a+step,args.inner))),theta) for a in range(0,args.inner,step)]
            total=np.zeros(args.outer+1)
            def collect(part):
                total[:] += part[0]; means.extend(part[1]); inner_memory.append(part[2])
            from hashlib import sha256
            dispatch(inner,jobs,'inner',collect,sha256(theta.tobytes()).hexdigest()); total/=args.inner
            means.sort(key=lambda v:v[0])
            for r,v in zip(rows,total[:-1]): r.update(test_loglik_mean=float(v),test_loglik_true_mean=float(total[-1]))
    for r in rows:
        r['bias_mc']=r['train_loglik']-r['test_loglik_mean']; r['bias_mc_cv']=r['bias_mc']-r['train_loglik_true']+r['test_loglik_true_mean']
    def stats(a):
        a=np.asarray(a); sd=float(a.std(ddof=1)) if len(a)>1 else None
        return dict(mean=float(a.mean()),sd=sd,mcse_conditional=None if sd is None else sd/np.sqrt(len(a)))
    keys=['bias_mc','bias_mc_cv','bias_nw','bias_politis','bias_iid']; q=max(1,min(int(np.floor(4*(N/100)**(2/9))),N-1)) if args.bandwidth is None else args.bandwidth
    summary=dict(case=case,theta_true=CASES[case],N=N,B=B,bandwidth=q,stationary_error=PPCSampler(CASES[case],args.grid).stationary_error,**{k:stats([r[k] for r in rows]) for k in keys},reference=REFERENCE[case],elapsed_seconds=time.monotonic()-start,devices=devices,backend=args.backend)
    a=np.asarray(means).reshape(-1,3); cvinner=a[:,1]-a[:,2]
    def se(v): return float(np.std(v,ddof=1)/np.sqrt(len(v))) if len(v)>1 else None
    summary.update(politis_bandwidth_mean=float(np.mean([r['politis_bandwidth_mean'] for r in rows])),politis_bandwidth_max=max(r['politis_bandwidth_max'] for r in rows),politis_psd_clipped_rate=float(np.mean([r['politis_psd_clipped'] for r in rows])),politis_fallback_rate=float(np.mean([r['politis_fallback_count']>0 for r in rows])))
    summary.update(shared_inner_mcse=se(a[:,1]),shared_inner_cv_mcse=se(cvinner))
    for k in ('process_peak_rss_bytes','cuda_peak_allocated_bytes','cuda_peak_reserved_bytes'):
        summary[k]=max((v[k] for v in rows+inner_memory if v.get(k) is not None),default=None)
    def interval(s,si):
        v=s['mcse_conditional']; total_se=None if v is None or (args.inner_mode=='shared' and si is None) else float(np.hypot(v,si or 0))
        return dict(mcse_approx=total_se,ci95=None if total_se is None else [s['mean']-1.96*total_se,s['mean']+1.96*total_se])
    for k,si in [('bias_mc',summary['shared_inner_mcse']),('bias_mc_cv',summary['shared_inner_cv_mcse'])]: summary[k].update(interval(summary[k],si))
    for k in ('bias_nw','bias_politis','bias_iid'):
        v=summary[k]['mcse_conditional']; mean=summary[k]['mean']; summary[k].update(mcse_approx=v,ci95=None if v is None else [mean-1.96*v,mean+1.96*v])
    for k in ('bias_nw','bias_politis','bias_iid'):
        for target,suffix,si in [('bias_mc','mc',summary['shared_inner_mcse']),('bias_mc_cv','cv',summary['shared_inner_cv_mcse'])]:
            diff=stats([r[k]-r[target] for r in rows])
            # Shared two-way first-order variance estimate; interaction counted twice (conservative in expectation).
            diff.update(interval(diff,si),ratio=summary[k]['mean']/summary[target]['mean'] if summary[target]['mean']!=0 else None)
            summary[k+'_minus_'+suffix]=diff
    sensitivity=[]
    if args.save_level=='full':
        scores=[]; js=[]; vals={q:[] for q in [0,2,4,6,10,15,20,30,50] if q<N}
        for r in rows:
            with np.load(args.output/f'case{case}_statistics'/f"{r['replicate']:06d}.npz") as z:
                scores.append(z['score_true']); js.append(z['J_true'])
                for q in vals: vals[q].append(_finish_plic(float(z['loglik']),z['J'],z['phi'],B,N,args.ridge,q,compute_politis=False)['bias_nw'])
        sensitivity=[dict(bandwidth=q,**stats(v)) for q,v in vals.items()]; csv_write(args.output/f'case{case}_hac_sensitivity.csv',sensitivity)
        if len(scores)>1:
            J=np.mean(js,axis=0); I=N*np.cov(np.asarray(scores),rowvar=False,ddof=1)
            summary['oracle_tic_at_true']=float(B/N*np.trace(np.linalg.solve(J+args.ridge*np.eye(4),I)))
            # Jackknife MC uncertainty for the finite-sample score-covariance functional.
            rr=len(scores); se_oracle=None
            if rr>2:
                z=np.asarray(scores)-np.mean(scores,axis=0); scatter=z.T@z
                loo=[]
                for u,j in zip(z,js):
                    J0=(rr*J-j)/(rr-1); I0=N/(rr-2)*(scatter-rr/(rr-1)*np.outer(u,u))
                    loo.append(B/N*np.trace(np.linalg.solve(J0+args.ridge*np.eye(4),I0)))
                loo=np.asarray(loo); se_oracle=float(np.sqrt((rr-1)/rr*np.sum((loo-loo.mean())**2)))
            summary['oracle_tic_at_true_mcse_jackknife']=se_oracle
            np.savez_compressed(args.output/f'case{case}_oracle.npz',J=J,I=I,scores=scores,ridge=args.ridge,N=N,B=B)
    if args.save_level!='minimal':
        csv_write(args.output/f'case{case}_replicates.csv',rows); np.save(args.output/f'case{case}_inner_means.npy',a[:,1]); np.save(args.output/f'case{case}_inner_cv_means.npy',cvinner)
    if args.save_figures: figures_mc(args.output,case,rows,sensitivity)
    return summary
