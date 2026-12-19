"""Reliability-aware apparent-scale estimator (FORMULATION.md section 5). Fit on training folds only.

Training records are (hypotheses, context, y) with y = log of the annotated width ratio. Ground truth enters
only fit(); predict() sees depth-derived hypotheses and drag geometry alone.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from translation_v2.fusion import Obs, fuse
from translation_v2.reliability import HeteroLinear

CTX = ["adv", "adu", "bbox_h", "truncated", "edge_c", "edge_q", "src_row", "dst_row"]
PRIOR_MEAN = ["dv", "du", "adv", "adu", "bbox_h", "src_row", "dst_row"]
EXTRA = {"H1": ["spread_c", "spread_q"],
         "H2": ["inlier", "residual", "same_plane", "margin_q", "margin_c"],
         "H3": ["margin_q", "margin_c"], "H23": []}


@dataclass
class Config:
    types: tuple = ("H1", "H2", "H3", "H23")
    use_prior: bool = True
    heteroscedastic: bool = True     # False: one variance per hypothesis type
    calibrate_gain: bool = True      # False: beta = 1, b = 0 (raw observation)
    z: float = 2.0
    outlier: float = 0.1
    p_min: float = 0.0               # abstention threshold (0 = never abstain); swept for risk-coverage
    flat_prior_var: float = 25.0     # used when use_prior is False
    gain_prior_sd: float | None = None  # with calibrate_gain: MAP beta under N(1, sd^2) (shrunk gain)
    gate_h3: bool = False            # keep H3/H23 only on one horizontal surface (PREREGISTRATION.md)
    gate_dev: float = 0.05
    gate_support: int = 6
    identity_d0: float | None = None  # Amendment 2 (A2.2): scale prior mean and offsets by min(1, d/d0); None = off


def drag_length(ctx):
    """d = max(|du|/W, |dv|/H): 0 exactly when the object is dropped on its own contact."""
    return max(abs(ctx["du"]), abs(ctx["dv"]))


def continuity(ctx, cfg):
    return 1.0 if cfg.identity_d0 is None else min(1.0, drag_length(ctx) / cfg.identity_d0)


def gated(h, cfg):
    if not cfg.gate_h3 or h.name not in ("H3", "H23"):
        return True
    return h.features.get("horizon_dev", np.inf) < cfg.gate_dev and h.features.get("src_support_q", 0) >= cfg.gate_support


def phi(h, ctx, heteroscedastic=True):
    if not heteroscedastic:
        return np.zeros(1)
    # Features must not depend on x itself: the model is p(x | y, phi). (|x| as a feature biased beta.)
    f = [h.features.get("log_raw_var", 0.0)] + [ctx[k] for k in CTX]
    return np.array(f + [h.features.get(k, 0.0) for k in EXTRA[h.name]], float)


def prior_design(ctx):
    return np.array([1.0] + [ctx[k] for k in PRIOR_MEAN], float)


class Estimator:
    def __init__(self, config=Config()):
        self.config = config

    def fit(self, records):
        cfg = self.config
        ys = np.array([r[2] for r in records])
        if cfg.use_prior:
            d = np.array([prior_design(r[1]) for r in records])
            self.prior = HeteroLinear().fit(d, ys, d[:, 1:])
        self.models = {}
        for t in cfg.types:
            rows = []
            for hyps, ctx, y in records:
                cand = [h for h in hyps if h.name == t and gated(h, cfg)]
                if not cand:
                    continue
                # Several planes per move: train on the one that matches the annotated outcome (hard EM step).
                h = min(cand, key=lambda h: abs(h.x - y))
                rows.append((y, h.x, phi(h, ctx, cfg.heteroscedastic)))
            if len(rows) < 15:
                continue
            y_, x_, p_ = (np.array(v) for v in zip(*rows))
            if cfg.calibrate_gain and cfg.gain_prior_sd:   # x - y = (beta-1)*y + b, (beta-1) ~ N(0, sd^2)
                model = HeteroLinear(ridge_theta=np.array([cfg.gain_prior_sd ** -2, 1e-3])).fit(
                    np.column_stack((y_, np.ones_like(y_))), x_ - y_, p_)
                model.theta = model.theta + np.array([1.0, 0.0])
            elif cfg.calibrate_gain:   # x = beta*y + b + eta
                model = HeteroLinear().fit(np.column_stack((y_, np.ones_like(y_))), x_, p_)
            else:                    # x - y = b + eta  (gain fixed at 1)
                model = HeteroLinear().fit(np.ones((len(y_), 1)), x_ - y_, p_)
            self.models[t] = model
        return self

    def to_dict(self):
        cfg = asdict(self.config); cfg["types"] = list(cfg["types"])
        return dict(config=cfg, prior=self.prior.to_dict() if self.config.use_prior else None,
                    models={k: m.to_dict() for k, m in self.models.items()})

    @classmethod
    def from_dict(cls, d):
        cfg = dict(d["config"]); cfg["types"] = tuple(cfg["types"])
        est = cls(Config(**cfg))
        if d["prior"] is not None:
            est.prior = HeteroLinear.from_dict(d["prior"])
        est.models = {k: HeteroLinear.from_dict(m) for k, m in d["models"].items()}
        return est

    def observations(self, hyps, ctx):
        cfg = self.config
        g = continuity(ctx, cfg)
        out = []
        for h in hyps:
            if not gated(h, cfg):
                continue
            m = self.models.get(h.name)
            if m is None:
                continue
            s2 = float(m.var(phi(h, ctx, cfg.heteroscedastic)[None])[0])
            if cfg.calibrate_gain:
                beta, b = m.theta
                if beta < 0.05:  # a hypothesis type with no signal cannot inform y
                    continue
            else:
                beta, b = 1.0, float(m.theta[0])
            out.append(Obs(h.name, h.x, float(beta), g * float(b), s2, h.surface))
        return out

    def predict(self, hyps, ctx, p_min=None):
        cfg = self.config
        if cfg.use_prior:
            d = prior_design(ctx)
            prior = (continuity(ctx, cfg) * float(self.prior.mean(d[None])[0]), float(self.prior.var(d[None, 1:])[0]))
        else:
            prior = (0.0, cfg.flat_prior_var)
        return fuse(prior, self.observations(hyps, ctx), z=cfg.z, outlier=cfg.outlier,
                    p_min=cfg.p_min if p_min is None else p_min)
