"""Summarize every attempted direction, including separately counted failures."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np


def load(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def metrics(group):
    good = [r for r in group if r['status']=='ok']
    e = [float(r['width_error_pct']) for r in good]
    contacts = [float(r['visible_contact_error_px']) for r in good if r['visible_contact_error_px']]
    def mean(a):
        return float(np.mean(a)) if a else None
    return dict(attempts=len(group),completed=len(good),asked=sum(r['asked']=='True' for r in group),
                width_error_mean=mean(e),width_error_median=float(np.median(e)) if e else None,
                within_10pct_all=(None if all(r['status']=='no_measured_depth' for r in group)
                                  else sum(x<=10+1e-8 for x in e)/len(group)),
                visible_iou=mean([float(r['visible_iou']) for r in good]),
                visible_contact_mean_px=mean(contacts),nonempty_output_masks=len(contacts),
                wrong_surface=sum(r['wrong_surface']=='True' for r in good)
                if any(r['wrong_surface'] for r in good) else None,
                status=dict(Counter(r['status'] for r in group)))


def summarize(rows):
    methods = list(dict.fromkeys(r['method'] for r in rows))
    output = {m:metrics([r for r in rows if r['method']==m]) for m in methods}
    for m in ('studio','studio_one_tap'):
        completed = {r['case'] for r in rows if r['method']==m and r['status']=='ok'}
        output[m]['matched'] = {v: metrics([r for r in rows if r['method']==v and r['case'] in completed])
                                for v in ('fixed','cursor') if completed}
    return output


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    result={}
    for dataset, expected in (('controlled', 5), ('photographic', 162)):
        rows=load(args.directory/(dataset+'.csv'))
        methods={'fixed','cursor','studio','studio_one_tap','known_depth'}
        keys={(r['case'],r['method']) for r in rows}
        cases={case for case,_ in keys}
        if len(cases)!=expected or len(keys)!=len(rows) or keys!={(c,m) for c in cases for m in methods}:
            raise ValueError(f'{dataset} has incomplete or duplicate case/method rows')
        for row in rows:
            if row['status']=='ok':
                if not (0 <= float(row['visible_iou']) <= 1 and np.isfinite(float(row['width_error_pct']))):
                    raise ValueError(f"Invalid measurements for {row['case']}")
        result[dataset]=summarize(rows)
    (args.directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
