"""Evaluation helpers shared by heuristics and learned agents.

Every method is evaluated on the same demand realizations (common random numbers):
episode i always uses ``env.reset(seed=seed0 + i)``.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .envs import CRITERIA, make_env

TEST_SEED0 = 10_000   # final evaluation episodes
VAL_SEED0 = 20_000    # episodes used for learning curves and for tuning heuristics
N_TEST = 100
GAMMA = 0.99        # discount factor used by all agents


def rollout(env, act_fn, seed: int, record: bool = False) -> dict:
    """Run one episode. ``act_fn(obs) -> action`` in the action space of ``env``."""
    obs, _ = env.reset(seed=seed)
    done, ret, disc, profit, k = False, 0.0, 0.0, 0.0, 0
    comp_tot = {c: 0.0 for c in CRITERIA}
    while not done:
        obs, r, term, trunc, info = env.step(act_fn(obs))
        ret += r
        disc += GAMMA ** k * r
        k += 1
        profit += info["profit"]
        for c in CRITERIA:
            comp_tot[c] += info["components"][c]
        done = term or trunc
    base = env.unwrapped
    T = base.period
    idx = [base.network.node_map[n] for n in base.network.main_nodes]
    retail_idx = [base.network.network_map[e] for e in base.network.retail_links]
    demand = float(base.D[:T].sum())
    sold = float(base.S[:T][:, retail_idx].sum())
    out = {
        "seed": seed,
        "profit": profit,
        "shaped_return": ret,
        "disc_return": disc,
        "fill_rate": sold / demand if demand > 0 else 1.0,
        "stockout_freq": float((base.U[:T].sum(axis=1) > 0).mean()),
        "avg_backlog": float(base.U[:T].sum(axis=1).mean()),
        "avg_inventory": float(base.X[1:T + 1][:, idx].sum(axis=1).mean()),
        "units_ordered_raw": float(base.R[:T, -1].sum()),
        **comp_tot,
    }
    if record:
        out["trace"] = {
            "X": base.X[:T + 1][:, idx].copy(), "Y": base.Y[:T + 1].copy(),
            "R": base.R[:T].copy(), "D": base.D[:T, 0].copy(), "U": base.U[:T, 0].copy(),
            "sold": base.S[:T][:, retail_idx[0]].copy(), "P": base.P[:T].sum(axis=1).copy(),
            "requested": base.action_log[:T].copy(),
        }
    return out


def evaluate(env, act_fn, n: int = N_TEST, seed0: int = TEST_SEED0) -> pd.DataFrame:
    return pd.DataFrame([rollout(env, act_fn, seed0 + i) for i in range(n)])


def sb3_act(model):
    return lambda obs: model.predict(obs, deterministic=True)[0]


def load_model(path: str | Path):
    from stable_baselines3 import DQN, PPO

    from .agents import DoubleDQN
    path = Path(path)
    cfg = json.loads((path.parent / "config.json").read_text())
    cls = {"dqn": DQN, "ddqn": DoubleDQN, "ppo": PPO}[cfg["algo"]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # SB3 warns about n_steps when re-creating the buffer
        model = cls.load(path, device="cpu")
    return model, cfg


def env_for(cfg: dict, reward: str | None = None, demand_config: dict | None = None):
    mode = "continuous" if cfg["algo"] == "ppo" else "discrete"
    return make_env(mode, reward=reward or cfg["reward"], levels=cfg.get("levels", 5),
                    demand_config=demand_config)


def main():
    ap = argparse.ArgumentParser(description="Evaluate a saved agent on the 100 test episodes.")
    ap.add_argument("--model", required=True, help="path to a saved .zip model")
    ap.add_argument("--episodes", type=int, default=N_TEST)
    args = ap.parse_args()
    model, cfg = load_model(args.model)
    df = evaluate(env_for(cfg), sb3_act(model), n=args.episodes)
    cols = ["profit", "shaped_return", "fill_rate", "stockout_freq", "avg_inventory"]
    print(df[cols].agg(["mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    main()
