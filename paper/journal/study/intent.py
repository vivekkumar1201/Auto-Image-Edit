"""Each scene gives two intended endpoints but one set of observations."""
import sys
from pathlib import Path
import math
import numpy as np
repo=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(repo/'experiments/translation'))
from benchmark import scenes, write
from support import candidates

out=Path(sys.argv[1])
rows=[]
for i,scene,k,p,q,start,goal,mask,d,half in scenes(202603,400,True):
    if scene=='hidden':
        target=goal-start
        observed=d
    if scene!='front':
        continue
    assert np.array_equal(d,observed)
    front=goal-start
    norm=np.linalg.norm
    for frac in (.5,.75,1.):
        a,b=candidates(d,mask,q,frac)
        local,plane=a.vector(k),b.vector(k)
        def risk(a,b):
            return .5*(norm(a-front)+norm(b-target))
        pairbound=norm(front-target)/2
        center=(local+plane)/2
        assert risk(center,center)+1e-9>=pairbound
        rows.append(dict(case=i,half=half,fraction=frac,accepted=int(a!=b),
                         gap=norm(local-plane),bound=pairbound,
                         local=risk(local,local),plane=risk(plane,plane),
                         midpoint=risk(center,center),correct=risk(local,plane),
                         wrong=risk(plane,local),local_front=norm(local-front),
                         plane_hidden=norm(plane-target),local_hidden=norm(local-target),
                         plane_front=norm(plane-front)))
write(out/'intent.csv', rows)
summary=[]
rng=np.random.default_rng(582)
idx=rng.integers(0,400,(10000,400))
for frac in (.5,.75,1.):
    g=sorted([r for r in rows if r['fraction']==frac],key=lambda r:-r['gap'])
    def col(k): return np.array([r[k] for r in g])
    for key in ['bound','local','plane','midpoint','correct','wrong','plane_hidden','local_front','accepted']:
        print(frac,key,np.mean(col(key)))
    for budget in (0,10,25,50,75,100):
        use=(np.arange(400)<budget*4)&(col('gap')>0)
        for error in (0,.1,.25,.5):
            ask=col('correct')*(1-error)+error*col('wrong')
            policy=np.where(use,ask,col('midpoint'))
            random=np.mean(col('midpoint'))+use.mean()*np.mean(ask-col('midpoint'))
            eligible=np.mean(col("midpoint"))+use.sum()/sum(col("gap")>0)*np.mean(ask-col("midpoint"))
            lo,hi=np.quantile((policy-col('midpoint'))[idx].mean(axis=1),[.025,.975])
            summary.append(dict(fraction=frac,budget=budget,error=error,asked=use.sum(),
                policy=policy.mean(),random=random,eligible=eligible,change=policy.mean()-col('midpoint').mean(),
                low=lo,high=hi))
write(out/'budget.csv',summary)
