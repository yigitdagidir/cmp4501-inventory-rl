"""Classical replenishment heuristics used as baselines.

All policies map the *raw* 15-dim observation to order quantities
[retailer<-distributor, distributor<-factory, factory<-raw material].

Raw observation layout for Serial-v0:
    0      last realized demand
    1      standing backlog at the retailer
    2..4   on-hand inventory (retailer, distributor, factory)
    5..8   arrivals scheduled at the retailer in 0..3 periods
    9..12  arrivals scheduled at the distributor in 0..3 periods
    13     time index
    14     goodwill multiplier (always 1 here)
"""
from __future__ import annotations

import numpy as np
from scipy.stats import poisson

from .envs import A_MAX

MU = 20.0
LEAD = (4, 4, 0)


class RandomPolicy:
    """Uniform random integer orders in [0, A_MAX]."""

    name = "Random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def __call__(self, obs):
        return self.rng.integers(0, int(A_MAX) + 1, size=3).astype(float)


class ConstantPolicy:
    """Order the mean demand on every link in every period."""

    def __init__(self, q: float = MU):
        self.q = q
        self.name = f"Constant (q={q:g})"

    def __call__(self, obs):
        return np.full(3, self.q)


class BaseStockPolicy:
    """Installation base-stock: each stage orders up to S_i on its inventory position.

    IP_retailer    = on-hand + pipeline - backlog
    IP_distributor = on-hand + pipeline
    IP_factory     = on-hand                  (raw material arrives instantly)

    With no fixed ordering cost an (s, S) policy collapses to this rule (s = S - 1).
    Orders are capped at ``cap`` so that every method uses the same action range.
    """

    def __init__(self, levels, cap: float | None = A_MAX, name: str = "Base-stock"):
        self.S = np.asarray(levels, dtype=float)
        self.cap = cap
        self.name = name

    def __call__(self, obs):
        ip = np.array([
            obs[2] + obs[5:9].sum() - obs[1],
            obs[3] + obs[9:13].sum(),
            obs[4],
        ])
        q = np.maximum(self.S - ip, 0.0)
        if self.cap is not None:
            q = np.minimum(q, self.cap)
        return np.round(q)


def newsvendor_levels(b: float = 0.1, h=(0.03, 0.02, 0.01)) -> np.ndarray:
    """Newsvendor order-up-to levels.

    S_i is the critical-ratio quantile of demand over the protection interval L_i + 1,
    with underage cost b (backlog penalty) and overage cost h_i (holding cost).
    """
    levels = []
    for lead, hi in zip(LEAD, h):
        cr = b / (b + hi)
        levels.append(poisson.ppf(cr, MU * (lead + 1)))
    return np.array(levels)


def tune_base_stock(objective, coarse_step: int = 20, fine_step: int = 5) -> tuple[np.ndarray, float]:
    """Two-stage grid search over (S1, S2, S3) that maximizes ``objective(levels)``."""
    best, best_val = None, -np.inf
    grid12 = range(40, 201, coarse_step)
    grid3 = range(0, 121, coarse_step)
    for s1 in grid12:
        for s2 in grid12:
            for s3 in grid3:
                v = objective((s1, s2, s3))
                if v > best_val:
                    best, best_val = (s1, s2, s3), v
    r = range(-coarse_step + fine_step, coarse_step, fine_step)
    c = best
    for d1 in r:
        for d2 in r:
            for d3 in r:
                cand = (c[0] + d1, c[1] + d2, max(c[2] + d3, 0))
                v = objective(cand)
                if v > best_val:
                    best, best_val = cand, v
    return np.array(best, dtype=float), float(best_val)
