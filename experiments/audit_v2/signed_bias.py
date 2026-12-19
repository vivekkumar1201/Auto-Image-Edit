"""Signed log-scale bias by growth stratum (annotated masks), from released rows. Writes results/signed_bias.txt."""
import csv, io, contextlib
from pathlib import Path
import numpy as np
repo = Path(__file__).resolve().parents[2]
mv = list(csv.DictReader(open(repo / 'experiments/scale/results/moves.csv')))
fg = list(csv.DictReader(open(repo / 'experiments/translation/results/foreground.csv')))
t = {r['case']: (int(r['true_source_width']), int(r['target_width'])) for r in mv if r['mask'] == 'annotation' and r['method'] == 'fixed'}
ratio = {c: b / a for c, (a, b) in t.items()}
S = {(r['case'], r['method']): float(r['scale']) for r in mv if r['mask'] == 'annotation' and r['scale']}
S.update({(r['case'], r['method']): float(r['scale']) for r in fg if r['selection'] == 'annotated'})
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    print("Signed log error log(s_pred/s_true); negative = under-enlarged. Annotated masks.")
    for lo, hi in [(1.1, 1.5), (1.5, 9)]:
        cs = [c for c in ratio if lo < ratio[c] <= hi]
        print(f"true ratio ({lo},{hi}]  n={len(cs)}  median true ratio {np.median([ratio[c] for c in cs]):.2f}")
        for m in ['symmetric', 'depth_fit', 'combined', 'conditioned', 'median_growth']:
            e = [np.log(S[(c, m)] / ratio[c]) for c in cs if (c, m) in S]
            print(f"   {m:15} mean {np.mean(e):+.3f}  frac under {np.mean(np.array(e) < 0):.2f}")
    cs = [c for c in ratio if ratio[c] > 1.1]
    x = np.array([np.log(S[(c, 'symmetric')]) for c in cs]); y = np.array([np.log(ratio[c]) for c in cs])
    print(f"grow set: OLS slope of log true on log raw depth ratio = {np.polyfit(x, y, 1)[0]:.3f}, corr {np.corrcoef(x, y)[0, 1]:.3f}")
    gp = [S[(c, 'median_growth')] for c in cs]
    print("growth prior scale values (min/median/max):", np.min(gp).round(3), np.median(gp).round(3), np.max(gp).round(3))
(repo / 'experiments/audit_v2/results/signed_bias.txt').write_text(buf.getvalue()); print(buf.getvalue())
