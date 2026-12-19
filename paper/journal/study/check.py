"""Read-only verification of summary tables from individual observations."""
from pathlib import Path
from statistics import mean,median
from math import isclose, log
import csv
base=Path(__file__).resolve().parents[1]/'results'
def read(k):
    with (base/(k+'.csv')).open() as f: return list(csv.DictReader(f))
def close(a,b): assert isclose(float(a),float(b),abs_tol=1e-8),(a,b)
def avg(rows,key): return mean(float(v[key]) for v in rows)
sc=read('depth_scores')
assert len(sc)==162*2*15 and len(read('inference'))==324
for s in read('depth_summary'):
    rows=[r for r in sc if r['method']==s['method'] and r['selection']==s['selection']]
    assert len(set(r['case'] for r in rows))==162
    ape=[abs(float(r['scale'])/float(r['target'])-1)*100 for r in rows]
    close(mean(ape),s['ape'])
    close(median(ape),s['median'])
    close(sum(v<=10+1e-8 for v in ape),s['hit'])
    close(mean(abs(log(float(r['scale'])/float(r['target']))) for r in rows),s['logerr'])
for name in ('outdoor','indoor'):
    feats=read('features')
    for r in (v for v in sc if v['method']==name+'_oracle'):
        f=next(x for x in feats if x['case']==r['case'] and x['selection']==r['selection'])
        close(r['ape'],min(abs(float(f[name+'_'+key])/float(r['target'])-1)*100
                           for key in ('observed','continued')))
for s in read('budget'):
    rows=[r for r in read('intent') if r['fraction']==s['fraction']]
    assert len(rows)==400
    assert all(float(r['midpoint'])+1e-8>=float(r['bound']) for r in rows)
    rows.sort(key=lambda r:-float(r['gap']))
    n=sum(float(r['gap'])>0 for r in rows)
    k=min(n,4*int(s['budget']))
    close(k,s['asked'])
    e=float(s['error'])
    answer=lambda r:(1-e)*float(r['correct'])+e*float(r['wrong'])
    risk=mean(answer(r) if j<k else float(r['midpoint']) for j,r in enumerate(rows))
    close(risk,s['policy'])
    close(avg(rows,'midpoint')+k/n*(mean(map(answer,rows))-avg(rows,'midpoint')),s['eligible'])
for s in read('shift_summary'):
    rows=[r for r in read('shift') if r['condition']==s['condition']]
    rows.sort(key=lambda r:-float(r['gap']))
    assert len(rows)==400
    close(avg(rows,'midpoint'),s['midpoint'])
    close(mean(float(r['correct'] if j<100 else r['midpoint']) for j,r in enumerate(rows)),s['ranked'])
    close(avg(rows,'midpoint')+100/int(s['accepted'])*(avg(rows,'correct')-avg(rows,'midpoint')),s['random'])
for r in read('timing'): close(sum(float(r[k]) for k in ['mask','depth','fill','candidates','render']),r['total'])
print('Verified 4,860 width predictions, 72 budget settings, four matched perturbations and timing totals.')
