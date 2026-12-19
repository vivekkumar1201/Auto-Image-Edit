"""Compare matched decisions and stratify by observed width change in paired photos."""
import argparse
import csv
from pathlib import Path

import numpy as np

from summarize import load


def size_group(source, target):
    ratio = float(target)/float(source)
    if ratio > 1.1:
        return 'grew_over_10pct'
    if ratio < 0.9:
        return 'shrank_over_10pct'
    return 'within_10pct'


def save(path, rows):
    with path.open('w', newline='') as handle:
        writer=csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def comparisons(directory):
    annotated = load(directory/'photographic.csv')
    groups = {r['case']:size_group(r['source_width'],r['target_width'])
              for r in annotated if r['method']=='fixed'}
    summary=[]
    paired=[]
    for name,rows in [('annotated',annotated),('MobileSAM',load(directory/'point-prompt'/'photographic.csv'))]:
        for group in sorted(set(groups.values())):
            for method in ('fixed','cursor','studio','studio_one_tap'):
                tasks=[r for r in rows if r['method']==method and groups[r['case']]==group]
                errors=[float(r['width_error_pct']) for r in tasks if r['status']=='ok']
                summary.append(dict(mask=name,observed_width=group,method=method,
                                    n=len(tasks),completed=len(errors),
                                    mean_error_pct=np.mean(errors) if errors else None,
                                    median_error_pct=np.median(errors) if errors else None))
        by_key={(r['case'],r['method']):r for r in rows}
        for method in ('cursor','studio','studio_one_tap'):
            matched=[r for r in rows if r['method']==method and r['status']=='ok'
                     and by_key[r['case'],'fixed']['status']=='ok']
            diffs=np.array([float(r['width_error_pct'])-float(by_key[r['case'],'fixed']['width_error_pct'])
                            for r in matched])
            paired.append(dict(mask=name,method=method,matched=len(matched),
                               mean_delta_error_points=diffs.mean(),
                               wins_vs_fixed=int((diffs < -1e-8).sum()),
                               ties_vs_fixed=int((abs(diffs) <= 1e-8).sum()),
                               losses_vs_fixed=int((diffs > 1e-8).sum())))
    save(directory/'width-change-groups.csv',summary)
    save(directory/'matched-comparisons.csv',paired)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    comparisons(parser.parse_args().directory)
