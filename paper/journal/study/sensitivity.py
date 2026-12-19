"""Pair-wise robustness and scene bootstrap with policy re-ranking."""
from pathlib import Path
import csv,sys
import numpy as np

out=Path(sys.argv[1])
def load(name):
    with (out/(name+'.csv')).open() as f: return list(csv.DictReader(f))
def write(name,rows):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
rows=[r for r in load('intent') if r['fraction']=='0.5']
def col(k): return np.array([float(r[k]) for r in rows])
gap=col('gap')
gain=col('midpoint')-col('correct')
rng=np.random.default_rng(4419)
stats=[]
for k in [40,100,200,300]:
    def contrast(ids):
        order=np.take_along_axis(ids,np.argsort(-gap[ids],axis=1,kind='stable'),axis=1)
        allowed=(gap[order]>0).sum(1)
        return (gain[order[:,:k]].sum(1)-gain[order].sum(1)*np.minimum(k,allowed)/allowed)/400
    point=contrast(np.arange(400)[None])[0]
    boot=np.concatenate([contrast(rng.integers(0,400,(250,400))) for _ in range(40)])
    lo,hi=np.quantile(boot,[.025,.975])
    stats.append(dict(asked=k,benefit=point,low=lo,high=hi))
write('ranking',stats)
rows=[r for r in load('features') if r['selection']=='supplied']
y=np.log(col('target')/col('W'))
seq=np.array([int(r['pair'][1:])-1 for r in rows])
scores=[]
for protocol,fold in [('interleaved',seq%5),('blocks',seq//20)]:
    for name,cols in [('outdoor',['outdoor','vertical']),('indoor',['indoor','vertical']),('joint',['outdoor','indoor','vertical'])]:
        x=np.stack([col(c) for c in cols],1)
        pred=np.zeros_like(y)
        for i in range(5):
            test=fold==i
            pred[test]=x[test]@np.linalg.lstsq(x[~test],y[~test],rcond=None)[0]
        ape=100*abs(np.exp(pred-y)-1)
        scores.append(dict(protocol=protocol,model=name,mean=ape.mean(),median=np.median(ape),
            pairs=np.mean([ape[seq==i].mean() for i in range(100)]),
            log_error=np.mean(abs(pred-y))))
write('sensitivity',scores)
