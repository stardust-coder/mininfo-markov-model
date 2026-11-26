"""Process-per-device Monte Carlo. RNG streams depend on case/phase/index, not device.
Shared mode shards test paths (not theta); nested mode shards outer replicates.
Only O(R+M) scalar outputs and O(R*k) parameter arrays cross processes.
"""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import time
import numpy as np
from mimm.simulation import PPCSampler
from mimm.features import torus_features
from .reproduce_plic import CASES, REFERENCE


def _worker(job):
    import torch
    from mimm.torch_backend import TorchDesign
    case,args,device,phase,indices,theta=job
    torch.set_num_threads(args.torch_threads)
    if device.startswith('cuda'): torch.cuda.set_device(torch.device(device))
    sampler=PPCSampler(CASES[case],args.grid)
    def design(kind,r,m=0):
        rng=np.random.default_rng(np.random.SeedSequence([args.seed,case,kind,r,m]))
        return TorchDesign(sampler.sample(args.n,rng),torus_features,1,device=device,chunk_size=args.row_chunk)
    if phase=='outer':
        rows=[]
        for r in indices:
            D=design(0,r); fit=D.fit(l2=args.ridge,tol=1e-7,max_iter=1000)
            if not fit.success: raise RuntimeError(f'Case {case}, replicate {r}: {fit.message} ({fit.kkt_residual})')
            t=fit.x; c=D.plic(t,ridge=args.ridge,bandwidth=args.bandwidth)
            row=dict(replicate=r,train_loglik=c['loglik'],bias_nw=c['bias_nw'],bias_iid=c['bias_iid'],gradient_inf=float(np.max(np.abs(fit.jac))),condition_number=c['condition_number'],**{f'theta_{j}':float(v) for j,v in enumerate(t)})
            del D
            if args.inner_mode=='nested':
                total=0.
                for m in range(args.inner): total+=design(2,r,m).evaluate(t,args.theta_batch)[0]
                row['test_loglik_mean']=float(total/args.inner)
            rows.append(row)
        return rows
    totals=np.zeros(len(theta)); means=[]
    for m in indices:
        vals=design(1,m).evaluate(theta,args.theta_batch)
        totals+=vals; means.append((m,float(vals.mean())))
    return totals,means


def _dispatch(case,args,devices,phase,count,theta=None):
    jobs=[(case,args,dev,phase,list(range(i,count,len(devices))),theta) for i,dev in enumerate(devices) if i<count]
    if len(jobs)==1: return [_worker(jobs[0])]
    # Separate one-worker executors guarantee one process per explicitly assigned device.
    from contextlib import ExitStack
    with ExitStack() as stack:
        executors=[stack.enter_context(ProcessPoolExecutor(max_workers=1,mp_context=mp.get_context('spawn'))) for _ in jobs]
        futures=[ex.submit(_worker,job) for ex,job in zip(executors,jobs)]
        return [f.result() for f in futures]


def run_parallel(case,args):
    import torch
    import csv
    devices=[s.strip() for s in args.devices.split(',')]
    if not devices or any(not s for s in devices): raise ValueError('Specify devices, e.g. cpu or cuda:0,cuda:1')
    for dev in devices:
        if dev!='cpu' and (not dev.startswith('cuda:') or not dev[5:].isdigit() or int(dev[5:])>=torch.cuda.device_count()): raise ValueError(f'Unavailable device: {dev}')
    cuda=[d for d in devices if d!='cpu']
    if len(set(cuda))!=len(cuda): raise ValueError('Duplicate CUDA device')
    start=time.monotonic(); N=args.n-2; B=N*(N-1)//2
    rows=sorted([r for part in _dispatch(case,args,devices,'outer',args.outer) for r in part],key=lambda r:r['replicate'])
    means=[]
    if args.inner_mode=='shared':
        theta=np.array([[r[f'theta_{j}'] for j in range(4)] for r in rows])
        parts=_dispatch(case,args,devices,'inner',args.inner,theta)
        test=sum((p[0] for p in parts),np.zeros(args.outer))/args.inner
        means=[v for _,v in sorted([v for p in parts for v in p[1]])]
        for row,v in zip(rows,test): row['test_loglik_mean']=float(v)
    for row in rows: row['bias_mc']=row['train_loglik']-row['test_loglik_mean']
    def stats(key):
        a=np.array([r[key] for r in rows]); sd=float(a.std(ddof=1)) if len(a)>1 else None
        return dict(mean=float(a.mean()),sd=sd,mcse_conditional=None if sd is None else sd/np.sqrt(len(a)))
    q=max(1,min(int(np.floor(4*(N/100)**(2/9))),N-1)) if args.bandwidth is None else args.bandwidth
    summary=dict(case=case,theta_true=CASES[case],N=N,B=B,bandwidth=q,stationary_error=PPCSampler(CASES[case],args.grid).stationary_error,bias_mc=stats('bias_mc'),bias_nw=stats('bias_nw'),bias_iid=stats('bias_iid'),shared_inner_mcse=float(np.std(means,ddof=1)/np.sqrt(len(means))) if len(means)>1 else None,reference=REFERENCE[case],elapsed_seconds=time.monotonic()-start,devices=devices,backend='torch_matrix_free')
    with (args.output/f'case{case}_replicates.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    np.save(args.output/f'case{case}_inner_means.npy',np.asarray(means))
    return summary
