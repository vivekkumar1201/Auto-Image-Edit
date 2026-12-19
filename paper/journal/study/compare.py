"""Matched checkpoint, fusion and truncated plane experiments."""
import math,sys
from pathlib import Path
import numpy as np
repo=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(repo/'experiments/scale'))
from evaluate import read_case,write,width,fold
from prepare import names
from scale_model import anchor,measure
from support import candidates

data,cache,work,out=map(Path,sys.argv[1:])
rows=[]
for name in names(data):
    old,ann,point,_,goal,full=read_case(data,cache,name,False)
    q=anchor(goal)
    depths=[np.load(work/m/(name+'.npy')) for m in ['outdoor','indoor']]
    assert np.allclose(depths[0],old,rtol=1e-5)
    for selection,mask in [('supplied',ann),('point',point)]:
        p=anchor(mask)
        x=[measure(d,p,q).features[0] for d in depths]
        rows.append(dict(case=name,pair=name.split('_')[0],fold=fold(name),selection=selection,
            full=int(full),W=width(mask),target=width(goal),outdoor=x[0],indoor=x[1],
            vertical=(q[1]-p[1])/old.shape[0]))
        for model,d in zip(['outdoor','indoor'],depths):
            a,b=candidates(d,mask,q)
            rows[-1].update({model+'_observed':a.scale,model+'_continued':b.scale,
                model+'_mid':2/(1/a.scale+1/b.scale),model+'_accept':int(a!=b)})
write(out/'features.csv',rows)
summaries=[]
fits=[]
all_scores=[]
rng=np.random.default_rng(1046)
for selection in ['supplied','point']:
    records=[r for r in rows if r['selection']==selection]
    trainset=[r for r in rows if r['selection']=='supplied']
    def values(k,source=records): return np.array([r[k] for r in source])
    def x(cols,source): return np.stack([values(k,source) for k in cols],axis=1)
    y=np.log(values('target',trainset)/values('W',trainset))
    target=values('target')/values('W')
    methods={'fixed':np.ones(len(target))}
    for model in ['outdoor','indoor']:
        methods[model+'_raw']=np.exp(values(model))
        for key in ['observed','continued','mid']:
            methods[model+'_'+key]=values(model+'_'+key)
        a,b=values(model+'_observed'),values(model+'_continued')
        methods[model+'_oracle']=np.where(abs(a-target)<abs(b-target),a,b)
    for method,cols in [('vertical',['vertical']),('outdoor_fit',['outdoor','vertical']),
                        ('indoor_fit',['indoor','vertical']),('joint',['outdoor','indoor','vertical'])]:
        pred=np.zeros(len(target))
        for k in range(5):
            test=values('fold')==k
            beta=np.linalg.lstsq(x(cols,trainset)[~test],y[~test],rcond=None)[0]
            pred[test]=x(cols,records)[test]@beta
            if selection=='supplied':
                fits.append(dict(fold=k,method=method,n=sum(~test),**{v:dict(zip(cols,beta)).get(v,0)
                    for v in ('outdoor','indoor','vertical')}))
        methods[method]=np.exp(pred)
    idx=np.unique(values('pair'),return_inverse=True)[1]
    assert len(set(idx))==100
    draws=rng.integers(0,100,(10000,100))
    for key,s in methods.items():
        ape=100*abs(s/target-1)
        delta=ape-100*abs(methods['outdoor_fit']/target-1)
        dist=np.bincount(idx,weights=delta)[draws].sum(1)/np.bincount(idx)[draws].sum(1)
        lo,hi=np.quantile(dist,[.025,.975])
        summaries.append(dict(selection=selection,method=key,ape=ape.mean(),median=np.median(ape),
            logerr=np.mean(abs(np.log(s/target))),hit=sum(ape<=10+1e-8),delta=delta.mean(),lo=lo,hi=hi))
        for i,r in enumerate(records):
            all_scores.append(dict(case=r['case'],selection=selection,method=key,
                                   scale=s[i],ape=ape[i],target=target[i]))
write(out/'depth_scores.csv',all_scores)
write(out/'coefficients.csv',fits)
write(out/'depth_summary.csv',summaries)
