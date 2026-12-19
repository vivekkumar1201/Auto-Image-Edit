"""Compatibility clustering, Gaussian-product fusion, surface mixture and abstention (FORMULATION.md 5.3).

Each calibrated observation i says  x_i = beta_i * y + b_i + eta_i,  eta_i ~ N(0, s2_i).
Its implied estimate of y is  (x_i - b_i)/beta_i  with variance s2_i / beta_i^2.
Observations with different surface keys may still be compatible (e.g. H1 and the floor plane);
physically incompatible clusters are never averaged.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Obs:
    name: str
    x: float
    beta: float
    b: float
    s2: float
    surface: str

    @property
    def implied(self):
        return (self.x - self.b) / self.beta, self.s2 / self.beta ** 2


@dataclass
class Cluster:
    members: list
    mean: float
    var: float
    log_evidence: float


@dataclass
class Estimate:
    log_scale: float
    sd: float
    probability: float
    abstain: bool
    alternatives: list = field(default_factory=list)  # (log_scale, sd, probability, member names)
    members: list = field(default_factory=list)

    @property
    def scale(self):
        return math.exp(self.log_scale)


def _lognorm(x, m, v):
    return -0.5 * (math.log(2 * math.pi * v) + (x - m) ** 2 / v)


def product(prior, obs):
    """Posterior N(mean, var) of y given prior N(m0, t2) and observations; plus log marginal likelihood."""
    m, v = prior
    log_ev = 0.0
    for o in obs:
        # Sequential predictive density of x_i under the current posterior, then update.
        pred_m, pred_v = o.beta * m + o.b, o.beta ** 2 * v + o.s2
        log_ev += _lognorm(o.x, pred_m, pred_v)
        gain = v * o.beta / pred_v
        m, v = m + gain * (o.x - pred_m), v - gain * o.beta * v
    return m, v, log_ev


def clusters(prior, obs, z=2.0):
    """Greedy agglomeration in order of precision: join the first cluster the observation is compatible with."""
    out = []
    for o in sorted(obs, key=lambda o: o.implied[1]):
        yi, vi = o.implied
        for c in out:
            if abs(yi - c.mean) <= z * math.sqrt(vi + c.var):
                c.members.append(o)
                c.mean, c.var, c.log_evidence = product(prior, c.members)
                break
        else:
            m, v, le = product(prior, [o])
            out.append(Cluster([o], m, v, le))
    return out


def fuse(prior, obs, z=2.0, outlier=0.1, p_min=0.6, sd_max=None):
    """Mixture over clusters. Under cluster h, observations outside it are outliers with density
    outlier * prior-predictive. Returns the most probable cluster's posterior, alternatives and the decision."""
    if not obs:
        return Estimate(prior[0], math.sqrt(prior[1]), 1.0, sd_max is not None and math.sqrt(prior[1]) > sd_max)
    cs = clusters(prior, obs, z)
    m0, t2 = prior
    out_ll = {id(o): math.log(outlier) + _lognorm(o.x, o.beta * m0 + o.b, o.beta ** 2 * t2 + o.s2) for o in obs}
    scores = []
    for c in cs:
        inside = {id(o) for o in c.members}
        scores.append(c.log_evidence + sum(v for k, v in out_ll.items() if k not in inside))
    s = np.array(scores)
    prob = np.exp(s - s.max()); prob /= prob.sum()
    order = np.argsort(-prob)
    best = cs[order[0]]
    sd = math.sqrt(best.var)
    abstain = prob[order[0]] < p_min or (sd_max is not None and sd > sd_max)
    alts = [(cs[i].mean, math.sqrt(cs[i].var), float(prob[i]), [o.name for o in cs[i].members]) for i in order[1:]]
    return Estimate(best.mean, sd, float(prob[order[0]]), bool(abstain), alts, [o.name for o in best.members])
