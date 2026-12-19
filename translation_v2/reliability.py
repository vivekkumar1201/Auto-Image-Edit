"""Heteroscedastic linear-Gaussian models fitted by penalised Gaussian NLL (FORMULATION.md 5.2, 5.4).

    target = design @ theta + e,   e ~ N(0, exp(phi @ w))

Used twice:
  * observation model per hypothesis type:  x = beta*y + b + eta   (design = [y, 1]),
  * prior over log-scale from drag geometry: y = m0(psi) + eps    (design = psi).
Fitting alternates weighted least squares for theta with Newton steps on w (the NLL is convex in w for fixed
theta). Features are standardised with training statistics only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Standardiser:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, a):
        a = np.asarray(a, float)
        m, s = a.mean(0), a.std(0)
        const = s < 1e-12
        m[const], s[const] = 0.0, 1.0  # leave constant columns (e.g. the intercept) untouched
        return cls(m, s)

    def __call__(self, a):
        return (np.asarray(a, float) - self.mean) / self.scale


class HeteroLinear:
    def __init__(self, ridge_theta=1e-3, ridge_w=1.0, iters=50, min_log_var=-9.0):
        self.ridge_theta, self.ridge_w, self.iters, self.min_log_var = ridge_theta, ridge_w, iters, min_log_var

    def fit(self, design, target, phi):
        x, y = np.asarray(design, float), np.asarray(target, float)
        self.sp = Standardiser.fit(phi)
        p = np.column_stack((np.ones(len(y)), self.sp(phi)))
        w = np.zeros(p.shape[1])
        w[0] = np.log(np.var(y) + 1e-6)
        for _ in range(self.iters):
            inv = np.exp(-np.clip(p @ w, self.min_log_var, 20))
            a = x.T @ (x * inv[:, None]) + np.diag(np.broadcast_to(self.ridge_theta, (x.shape[1],)))
            theta = np.linalg.solve(a, x.T @ (y * inv))
            r2 = (y - x @ theta) ** 2
            for _ in range(3):  # Newton on 0.5 * sum(p.w + r2 exp(-p.w)) + 0.5*ridge*|w[1:]|^2
                e = r2 * np.exp(-np.clip(p @ w, self.min_log_var, 20))
                reg = self.ridge_w * np.r_[0.0, w[1:]]
                grad = 0.5 * p.T @ (1 - e) + reg
                hess = 0.5 * (p * e[:, None]).T @ p + self.ridge_w * np.diag(np.r_[1e-6, np.ones(len(w) - 1)])
                w -= np.linalg.solve(hess, grad)
        self.theta, self.w = theta, w
        return self

    def mean(self, design):
        return np.asarray(design, float) @ self.theta

    def var(self, phi):
        p = np.column_stack((np.ones(len(np.atleast_2d(phi))), self.sp(np.atleast_2d(phi))))
        return np.exp(np.clip(p @ self.w, self.min_log_var, 20))

    def to_dict(self):
        return dict(ridge_theta=np.asarray(self.ridge_theta, float).tolist(), ridge_w=self.ridge_w, iters=self.iters,
                    min_log_var=self.min_log_var, mean=self.sp.mean.tolist(), scale=self.sp.scale.tolist(),
                    theta=self.theta.tolist(), w=self.w.tolist())

    @classmethod
    def from_dict(cls, d):
        m = cls(np.array(d["ridge_theta"]), d["ridge_w"], d["iters"], d["min_log_var"])
        m.sp = Standardiser(np.array(d["mean"]), np.array(d["scale"]))
        m.theta, m.w = np.array(d["theta"]), np.array(d["w"])
        return m

    def nll(self, design, target, phi):
        v = self.var(phi)
        r = np.asarray(target, float) - self.mean(design)
        return float(np.mean(0.5 * (np.log(2 * np.pi * v) + r ** 2 / v)))
