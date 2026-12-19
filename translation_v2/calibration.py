"""Post-hoc uncertainty calibration for the fused estimate (PREREGISTRATION.md, Amendment 1).

U1: zero-mean heteroscedastic Gaussian on the residual e = y_hat - y with log var linear in inference-time
features. U2: normalised split-conformal interval y_hat +- q * sigma_hat. U3 (Amendment 3, mode="constant"):
constant-width conformal interval y_hat +- q, q a conformal quantile of |e| over all residuals; on ReS it is
narrower than U2 at similar coverage (docs/v2/PHASE5_RESULTS.md section 12). Fit on out-of-fold residuals only.
"""
from __future__ import annotations

import math

import numpy as np

from translation_v2.reliability import HeteroLinear

RAW = ("H1", "H2", "H3", "H23")


def features(estimate, hyps, ctx):
    raw = [h.x for h in hyps if h.name in RAW]
    return np.array([math.log(max(estimate.sd, 1e-6)), float(np.std(raw)) if len(raw) > 1 else 0.0, len(raw),
                     estimate.probability, len(estimate.alternatives), ctx["adv"], ctx["bbox_h"],
                     float(ctx["truncated"] > 0), sum(h.name == "H2" for h in hyps)], float)


class Calibrator:
    def __init__(self, ridge_w=1.0, mode="learned"):
        assert mode in ("learned", "constant")
        self.ridge_w, self.mode = ridge_w, mode

    def fit(self, feats, resid, groups=None):
        """groups (Amendment 2, A2.3): image-pair ids. When given, U1 is fitted on one half of the pairs (sorted ids,
        alternating) and the conformal scores come from the other half, as split conformal requires. Without
        groups both use all residuals (the Amendment 1 procedure, kept for reproducing the registered results)."""
        feats, resid = np.asarray(feats, float), np.asarray(resid, float)
        if self.mode == "constant":   # nothing is fitted, so every residual is a conformal score
            self.split, self.model = False, None
            self.scores = np.sort(np.abs(resid))
            return self
        fit_idx = score_idx = np.arange(len(resid))
        if groups is not None:
            order = {g: i for i, g in enumerate(sorted(set(groups)))}
            half = np.array([order[g] % 2 for g in groups])
            fit_idx, score_idx = np.flatnonzero(half == 0), np.flatnonzero(half == 1)
        self.split = groups is not None
        self.model = HeteroLinear(ridge_w=self.ridge_w).fit(np.zeros((len(fit_idx), 1)), resid[fit_idx], feats[fit_idx])
        self.scores = np.sort(np.abs(resid[score_idx]) / self.sd(feats[score_idx]))
        return self

    def sd(self, feats):
        if self.mode == "constant":
            return np.ones(len(np.atleast_2d(feats)))
        return np.sqrt(self.model.var(np.atleast_2d(feats)))

    def quantile(self, alpha):
        n = len(self.scores)
        k = math.ceil((n + 1) * (1 - alpha))
        return float(self.scores[min(k, n) - 1])

    def interval(self, y_hat, feats, alpha):
        half = self.quantile(alpha) * self.sd(feats)
        return y_hat - half, y_hat + half

    def to_dict(self):
        return dict(ridge_w=self.ridge_w, mode=self.mode, model=self.model.to_dict() if self.model else None,
                    scores=self.scores.tolist(), split=getattr(self, "split", False))

    @classmethod
    def from_dict(cls, d):
        c = cls(d["ridge_w"], d.get("mode", "learned")); c.scores = np.array(d["scores"])
        c.model = HeteroLinear.from_dict(d["model"]) if d.get("model") else None
        c.split = d.get("split", False)
        return c
