"""Descriptive tables for manuscript V2.1, computed only from the committed Phase 5 per-move predictions.

    PYTHONPATH=. python experiments/v2/paper_tables.py [PREDICTIONS_CSV] [OUT_DIR]

Writes paired.csv (paired differences, several metrics), magnitude.csv (error and signed bias by annotated scale),
subgroups.csv (E12 by stratum with E12 - E2) and typical.json (the percentile-selected qualitative cases).
None of these analyses was pre-registered: they are descriptive and are not Holm-adjusted. The pair-cluster
bootstrap (10,000 resamples, seed 0) and the strata are those of phase5.py.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase5 import L05, STRATA, boot_index  # noqa: E402

RES = Path(__file__).resolve().parent / "results"
INT = ("fold", "amodal", "planes", "truncated", "has_h3", "has_plane")


def read(path):
    rows = []
    for r in csv.DictReader(open(path)):
        out = {}
        for k, v in r.items():
            if k in ("case", "pair", "E12_config"):
                out[k] = v
            elif k in INT:
                out[k] = int(v)
            else:
                out[k] = float(v) if v != "" else float("nan")
        rows.append(out)
    return rows


def ape(pred, y):
    return 100 * np.abs(np.expm1(pred - y))


STATS = {
    "mean_abs_log": lambda p, y: float(np.mean(np.abs(p - y))),
    "MdAPE": lambda p, y: float(np.median(ape(p, y))),
    "hit10": lambda p, y: float(np.mean(ape(p, y) <= 10 + 1e-9)),
    "direction": lambda p, y: float(np.mean(np.sign(p[np.abs(y) >= L05]) == np.sign(y[np.abs(y) >= L05]))),
}


def interval(values):
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def paired(rows, B, a, b):
    y = np.array([r["y"] for r in rows]); pa = np.array([r[a] for r in rows]); pb = np.array([r[b] for r in rows])
    out = dict(a=a, b=b)
    for name, f in STATS.items():
        d = f(pa, y) - f(pb, y)
        lo, hi = interval([f(pa[i], y[i]) - f(pb[i], y[i]) for i in B])
        out.update({name: d, name + "_lo": lo, name + "_hi": hi})
    return out


BINS = [("s < 0.67", -np.inf, math.log(0.67)), ("0.67-0.91", math.log(0.67), math.log(0.91)),
        ("0.91-1.10", math.log(0.91), math.log(1.10)), ("1.10-1.50", math.log(1.10), math.log(1.5)),
        ("s > 1.50", math.log(1.5), np.inf)]


def magnitude(rows, arms=("E1", "E2", "E12")):
    out = []
    for name, lo_, hi_ in BINS:
        sel = [r for r in rows if lo_ < r["y"] <= hi_]  # (lo, hi], as the phase5 strata
        y = np.array([r["y"] for r in sel]); Bs = boot_index([r["pair"] for r in sel])
        for a in arms:
            p = np.array([r[a] for r in sel]); e = p - y
            m_lo, m_hi = interval([np.mean(np.abs(e[i])) for i in Bs])
            b_lo, b_hi = interval([np.mean(e[i]) for i in Bs])
            out.append(dict(bin=name, arm=a, n=len(sel), pairs=len({r["pair"] for r in sel}),
                            median_s=float(np.exp(np.median(y))), mean_abs_log=float(np.mean(np.abs(e))),
                            lo=m_lo, hi=m_hi, bias=float(np.mean(e)), bias_lo=b_lo, bias_hi=b_hi))
    return out


def subgroups(rows):
    out = []
    for s, f in STRATA.items():
        sel = [r for r in rows if f(r)]
        y = np.array([r["y"] for r in sel]); Bs = boot_index([r["pair"] for r in sel])
        e12 = np.abs(np.array([r["E12"] for r in sel]) - y); e2 = np.abs(np.array([r["E2"] for r in sel]) - y)
        lo, hi = interval([e12[i].mean() for i in Bs]); dlo, dhi = interval([(e12[i] - e2[i]).mean() for i in Bs])
        out.append(dict(stratum=s, n=len(sel), pairs=len({r["pair"] for r in sel}), E12=float(e12.mean()), lo=lo,
                        hi=hi, E2=float(e2.mean()), d=float((e12 - e2).mean()), d_lo=dlo, d_hi=dhi,
                        MdAPE_E12=float(np.median(ape(np.array([r["E12"] for r in sel]), y)))))
    return out


def typical(rows, q=(25, 50, 75), worst=3):
    """Cases at fixed percentiles of E12 error (nearest rank, ties by case id) and the highest-error cases."""
    err = sorted(((abs(r["E12"] - r["y"]), r["case"]) for r in rows))
    pick = [err[min(len(err) - 1, max(0, math.ceil(p / 100 * len(err)) - 1))] for p in q]
    return dict(percentiles=list(q), typical=[c for _, c in pick], typical_err=[e for e, _ in pick],
                worst=[c for _, c in sorted(err, key=lambda t: (-t[0], t[1]))[:worst]])


def write(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def main(pred_path=RES / "phase5/predictions.csv", out=RES / "paper_tables"):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    rows = read(pred_path)
    B = boot_index([r["pair"] for r in rows])
    write(out / "paired.csv", [paired(rows, B, "E12", b) for b in ("E0", "E1", "E2", "E3", "E9", "E10")])
    write(out / "magnitude.csv", magnitude(rows))
    write(out / "subgroups.csv", subgroups(rows))
    (out / "typical.json").write_text(json.dumps(typical(rows), indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main(*[Path(a) for a in sys.argv[1:3]])
