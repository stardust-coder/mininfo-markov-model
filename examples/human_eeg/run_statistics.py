"""Optional subject-level repeated-measures ANOVA on a balanced long CSV.
One row per subject and condition, with a pre-aggregated metric. No epoch pooling.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import f


def repeated_measures(rows, metric):
    subjects=sorted({r['subject'] for r in rows}); conditions=sorted({r['condition'] for r in rows})
    n,k=len(subjects),len(conditions)
    if n<2 or k<2: raise ValueError('Need at least two subjects and conditions')
    values={}
    for r in rows:
        key=r['subject'],r['condition']
        if key in values: raise ValueError('Duplicate subject-condition; aggregate epochs first')
        values[key]=float(r[metric])
    if len(values)!=n*k: raise ValueError('Incomplete repeated-measures design')
    x=np.array([[values[s,c] for c in conditions] for s in subjects])
    if not np.isfinite(x).all(): raise ValueError('Metric must be finite')
    grand=x.mean(); ss_cond=n*np.sum((x.mean(0)-grand)**2)
    ss_err=np.sum((x-x.mean(0)-x.mean(1)[:,None]+grand)**2)
    df1=k-1; df2=(n-1)*df1
    if ss_err<=np.finfo(float).eps*max(np.sum((x-grand)**2),np.finfo(float).tiny):
        raise ValueError('Zero residual variance; F statistic undefined or infinite')
    stat=float((ss_cond/df1)/(ss_err/df2))
    return dict(metric=metric,n_subjects=n,conditions=conditions,F=stat,df1=df1,df2=df2,p=float(f.sf(stat,df1,df2)),condition_means=dict(zip(conditions,x.mean(0).tolist())),assumptions='independent subjects, normal residual contrasts, sphericity; uncorrected omnibus test')


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('csv',type=Path); p.add_argument('--metric',required=True); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    with a.csv.open(newline='') as fp: result=repeated_measures(list(csv.DictReader(fp)),a.metric)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as fp: json.dump(result,fp,indent=2)
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
