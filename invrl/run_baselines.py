"""Evaluate the classical baselines on the 100 test episodes.

The base-stock levels are tuned by grid search on 30 validation episodes, once for the
MCDA-weighted objective (the one the agents are trained on) and once for plain profit.

Run:  python -m invrl.run_baselines
Output: results/baselines.csv, results/baseline_levels.json
"""
from __future__ import annotations

import json
from functools import lru_cache

import pandas as pd

from .baselines import BaseStockPolicy, ConstantPolicy, RandomPolicy, newsvendor_levels, tune_base_stock
from .envs import ROOT, make_env
from .evaluate import VAL_SEED0, evaluate


def main():
    env = make_env("raw", reward="mcda")

    @lru_cache(maxsize=None)
    def val_scores(levels):
        df = evaluate(env, BaseStockPolicy(levels), n=30, seed0=VAL_SEED0)
        return df.shaped_return.mean(), df.profit.mean()

    s_mcda, _ = tune_base_stock(lambda lv: val_scores(tuple(lv))[0])
    s_profit, _ = tune_base_stock(lambda lv: val_scores(tuple(lv))[1])
    nv = newsvendor_levels()

    policies = [
        RandomPolicy(0),
        ConstantPolicy(20),
        BaseStockPolicy(nv, name="Base-stock (newsvendor levels)"),
        BaseStockPolicy(s_mcda, name="Base-stock (tuned, MCDA objective)"),
        BaseStockPolicy(s_profit, name="Base-stock (tuned, profit objective)"),
    ]
    frames = []
    for pol in policies:
        df = evaluate(env, pol)
        df.insert(0, "method", pol.name)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    (ROOT / "results").mkdir(exist_ok=True)
    out.to_csv(ROOT / "results" / "baselines.csv", index=False)
    (ROOT / "results" / "baseline_levels.json").write_text(json.dumps({
        "newsvendor": nv.tolist(), "tuned_mcda": s_mcda.tolist(), "tuned_profit": s_profit.tolist()}, indent=2))
    cols = ["profit", "shaped_return", "fill_rate", "stockout_freq", "avg_inventory"]
    print(out.groupby("method", sort=False)[cols].mean().round(3).to_string())
    print("levels:", {"newsvendor": nv.tolist(), "tuned_mcda": s_mcda.tolist(), "tuned_profit": s_profit.tolist()})


if __name__ == "__main__":
    main()
