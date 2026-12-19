"""Post-hoc uncertainty calibration for the fused estimate (PREREGISTRATION.md, Amendment 1).

U1: zero-mean heteroscedastic Gaussian on the residual e = y_hat - y with log var linear in inference-time
features. U2: normalised split-conformal interval y_hat +- q * sigma_hat. Fit on out-of-fold residuals only.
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
    def __init__(self, ridge_w=1.0):
        self.ridge_w = ridge_w

    def fit(self, feats, resid):
        feats, resid = np.asarray(feats, float), np.asarray(resid, float)
        self.model = HeteroLinear(ridge_w=self.ridge_w).fit(np.zeros((len(resid), 1)), resid, feats)
        sig = self.sd(feats)
        self.scores = np.sort(np.abs(resid) / sig)
        return self

    def sd(self, feats):
        return np.sqrt(self.model.var(np.atleast_2d(feats)))

    def quantile(self, alpha):
        n = len(self.scores)
        k = math.ceil((n + 1) * (1 - alpha))
        return float(self.scores[min(k, n) - 1])

    def interval(self, y_hat, feats, alpha):
        half = self.quantile(alpha) * self.sd(feats)
        return y_hat - half, y_hat + half

    def to_dict(self):
        return dict(ridge_w=self.ridge_w, model=self.model.to_dict(), scores=self.scores.tolist())

    @classmethod
    def from_dict(cls, d):
        c = cls(d["ridge_w"]); c.model = HeteroLinear.from_dict(d["model"]); c.scores = np.array(d["scores"])
        return c
