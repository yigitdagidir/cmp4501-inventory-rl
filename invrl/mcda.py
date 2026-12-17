"""Reward weights from multi-criteria decision analysis (entropy + AHP).

The profit of the supply chain has four components (criteria): revenue, procurement
cost, holding cost and backlog penalty. This script derives one weight per criterion:

1. Objective weights (Shannon entropy method) from a decision matrix whose rows are
   candidate replenishment policies and whose columns are the four criteria.
2. Subjective weights (AHP) from the pairwise comparison matrix in
   ``configs/ahp_pairwise.yaml``; the consistency ratio is reported.
3. Combined weights  w = alpha * w_entropy + (1 - alpha) * w_ahp.

Output: ``configs/reward_weights.yaml`` (read by the reward wrapper) and
``results/mcda_decision_matrix.csv``.

Run:  python -m invrl.mcda
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import yaml

from .baselines import BaseStockPolicy, ConstantPolicy, RandomPolicy, newsvendor_levels
from .envs import CRITERIA, ROOT, WEIGHTS_FILE, make_env
from .evaluate import VAL_SEED0, evaluate

RANDOM_INDEX = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45}


def entropy_weights(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shannon entropy weights. Rows = alternatives, columns = criteria (all > 0)."""
    p = matrix / matrix.sum(axis=0, keepdims=True)
    m = matrix.shape[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        plogp = np.where(p > 0, p * np.log(p), 0.0)
    e = -plogp.sum(axis=0) / np.log(m)
    d = 1.0 - e
    return d / d.sum(), e


def ahp_weights(a: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Principal-eigenvector weights, lambda_max and consistency ratio."""
    vals, vecs = np.linalg.eig(a)
    k = int(np.argmax(vals.real))
    w = np.abs(vecs[:, k].real)
    w = w / w.sum()
    lam = float(vals[k].real)
    n = a.shape[0]
    ci = (lam - n) / (n - 1)
    cr = ci / RANDOM_INDEX[n] if RANDOM_INDEX[n] > 0 else 0.0
    return w, lam, cr


def candidate_policies():
    nv = newsvendor_levels()
    pols = [RandomPolicy(0)]
    pols += [ConstantPolicy(q) for q in (10, 15, 20, 25, 30)]
    for f in (0.6, 0.8, 1.0, 1.2, 1.5):
        pols.append(BaseStockPolicy(np.round(nv * f), name=f"Base-stock ({f:g} x newsvendor)"))
    return pols


def decision_matrix(n_episodes: int = 100) -> pd.DataFrame:
    env = make_env("raw", reward="profit")
    rows = {}
    for pol in candidate_policies():
        df = evaluate(env, pol, n=n_episodes, seed0=VAL_SEED0)
        rows[pol.name] = df[list(CRITERIA)].mean()
    return pd.DataFrame(rows).T


def main():
    with open(ROOT / "configs" / "ahp_pairwise.yaml") as f:
        cfg = yaml.safe_load(f)
    assert tuple(cfg["criteria"]) == CRITERIA
    alpha = float(cfg["alpha"])

    dm = decision_matrix()
    (ROOT / "results").mkdir(exist_ok=True)
    dm.round(3).to_csv(ROOT / "results" / "mcda_decision_matrix.csv")

    w_ent, e = entropy_weights(dm.to_numpy())
    w_ahp, lam, cr = ahp_weights(np.array(cfg["matrix"], dtype=float))
    w = alpha * w_ent + (1 - alpha) * w_ahp
    w = w / w.sum()

    out = {
        "criteria": list(CRITERIA),
        "entropy": {c: round(float(x), 4) for c, x in zip(CRITERIA, w_ent)},
        "entropy_values": {c: round(float(x), 4) for c, x in zip(CRITERIA, e)},
        "ahp": {c: round(float(x), 4) for c, x in zip(CRITERIA, w_ahp)},
        "ahp_lambda_max": round(lam, 4),
        "ahp_consistency_ratio": round(cr, 4),
        "alpha": alpha,
        "combined": {c: round(float(x), 4) for c, x in zip(CRITERIA, w)},
    }
    with open(WEIGHTS_FILE, "w") as f:
        yaml.safe_dump(out, f, sort_keys=False)

    print(dm.round(2).to_string())
    print()
    print(pd.DataFrame({"entropy": w_ent, "AHP": w_ahp, "combined": w,
                        "multiplier (4w)": 4 * w}, index=CRITERIA).round(4).to_string())
    print(f"\nAHP lambda_max = {lam:.4f}, consistency ratio = {cr:.4f} (acceptable if < 0.10)")


if __name__ == "__main__":
    main()
