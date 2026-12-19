"""Matched departures from the ideal plane and fixed obstruction layout."""
from pathlib import Path
import sys
import numpy as np
repo=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(repo/'experiments/translation'))
from benchmark import scenes,write
from support import candidates

out=Path(sys.argv[1])
rows=[]
rng=np.random.default_rng(702)
Y,X=np.mgrid[:240,:320]
for i,kind,K,p,q,start,goal,mask,d,half in scenes(202604,400,True):
    if kind=='noise':
        noisy=d.copy()
    if kind=='hidden':
        target=goal-start
        block=d[q[1],q[0]]
    if kind!='front':
        continue
    front=goal-start
    long=noisy.copy()
    long[(abs(X-q[0])<=half)&(Y>=q[1]-64)&(Y<=q[1]+5)]=block
    phase=rng.uniform(0,2*np.pi)
    corr=np.exp(.10*np.sin(phase+2*np.pi*Y/140))
    for key,z in [('standard',d),('tall',long),('bias',d*corr),('both',long*corr)]:
        a,b=candidates(z,mask,q)
        u,v=a.vector(K),b.vector(K)
        N=np.linalg.norm
        def loss(x,y): return .5*(N(x-front)+N(y-target))
        rows.append(dict(case=i,condition=key,gap=N(u-v),accepted=int(a!=b),
                    lower=N(front-target)/2,midpoint=loss((u+v)/2,(u+v)/2),correct=loss(u,v)))
write(out/'shift.csv',rows)
summary=[]
indices=np.random.default_rng(1945).integers(0,400,(10000,400),dtype=np.int32)
for key in ('standard','tall','bias','both'):
    r=sorted([a for a in rows if a['condition']==key],key=lambda a:-a['gap'])
    eligible=sum(a['gap']>0 for a in r)
    k=min(100,eligible)
    base=np.mean([a['midpoint'] for a in r])
    all_correct=np.mean([a['correct'] for a in r])
    ranked=np.mean([a['correct'] if j<k else a['midpoint'] for j,a in enumerate(r)])
    # Sample the same scene identifiers across settings and recompute budget ranks.
    positions=np.argsort([a['case'] for a in r])
    rank=np.sort(positions[indices],axis=1)
    benefit=np.array([a['midpoint']-a['correct'] for a in r])[rank]
    size=(rank<eligible).sum(1)
    assert size.min()>=100
    gap=(benefit[:,:100].sum(1)-benefit.sum(1)*100/size)/400
    lo,hi=np.quantile(gap,[.025,.975])
    summary.append(dict(condition=key,n=400,accepted=eligible,asked=k,
        bound=np.mean([a['lower'] for a in r]),midpoint=base,
        random=base+(all_correct-base)*k/eligible,ranked=ranked,lo=lo,hi=hi,all_correct=all_correct))
write(out/'shift_summary.csv',summary)
