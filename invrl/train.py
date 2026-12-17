"""Train one agent (DQN or PPO) and store curves, checkpoints and the final evaluation.

Example:
    python -m invrl.train --algo ppo --seed 0
    python -m invrl.train --algo dqn --seed 0 --reward profit --exp reward_profit
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback

from .agents import DoubleDQN
from .envs import A_MAX, ROOT, make_env
from .evaluate import GAMMA, VAL_SEED0, evaluate, sb3_act

SNAPSHOT_FRACTIONS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)


class CurveCallback(BaseCallback):
    """Periodic greedy evaluation on fixed validation episodes + exploration logging."""

    def __init__(self, eval_env, out_dir: Path, total_steps: int, n_points: int = 30,
                 n_eval: int = 20, snapshots: bool = False):
        super().__init__()
        self.eval_env, self.out_dir = eval_env, out_dir
        self.total_steps, self.n_eval, self.snapshots = total_steps, n_eval, snapshots
        self.eval_at = sorted({int(round(total_steps * i / n_points)) for i in range(n_points + 1)})
        self.snap_at = {int(round(total_steps * f)): f for f in SNAPSHOT_FRACTIONS}
        self.rows = []

    def _exploration(self) -> dict:
        m = self.model
        if isinstance(m, DQN):
            import torch as th
            obs = np.stack([self.eval_env.reset(seed=VAL_SEED0 + i)[0] for i in range(self.n_eval)])
            with th.no_grad():
                q0 = m.q_net(th.as_tensor(obs)).max(dim=1)[0].mean().item()
            return {"epsilon": float(m.exploration_schedule(m._current_progress_remaining)),
                    "q_start": q0}
        log_std = m.policy.log_std.detach().cpu().numpy()
        return {"action_std_units": float(np.exp(log_std).mean() * A_MAX / 2.0),
                "log_std": float(log_std.mean())}

    def _record(self):
        df = evaluate(self.eval_env, sb3_act(self.model), n=self.n_eval, seed0=VAL_SEED0)
        row = {"step": self.num_timesteps, "profit": df.profit.mean(),
               "shaped_return": df.shaped_return.mean(),
               "disc_return": df.disc_return.mean(), "fill_rate": df.fill_rate.mean(),
               "stockout_freq": df.stockout_freq.mean(), **self._exploration()}
        self.rows.append(row)
        pd.DataFrame(self.rows).to_csv(self.out_dir / "curve.csv", index=False)

    def _maybe(self):
        t = self.num_timesteps
        if self.eval_at and t >= self.eval_at[0]:
            while self.eval_at and t >= self.eval_at[0]:
                self.eval_at.pop(0)
            self._record()
        if self.snapshots:
            for s in sorted(k for k in self.snap_at if t >= k):
                frac = self.snap_at.pop(s)
                self.model.save(self.out_dir / f"snapshot_{int(round(frac * 100)):03d}.zip")

    def _on_training_start(self):
        self._maybe()

    def _on_step(self) -> bool:
        self._maybe()
        return True


def build_model(args, env):
    if args.algo in ("dqn", "ddqn"):
        cls = DoubleDQN if args.algo == "ddqn" else DQN
        return cls(
            "MlpPolicy", env, seed=args.seed, device="cpu", verbose=0,
            learning_rate=args.lr or 1e-4, buffer_size=100_000, learning_starts=2_000,
            batch_size=128, gamma=args.gamma, train_freq=4, gradient_steps=1,
            target_update_interval=args.target_update, n_steps=args.n_step,
            exploration_initial_eps=1.0, exploration_final_eps=args.eps_final,
            exploration_fraction=args.eps_fraction,
            policy_kwargs={"net_arch": [128, 128]},
        )
    return PPO(
        "MlpPolicy", env, seed=args.seed, device="cpu", verbose=0,
        learning_rate=args.lr or 3e-4, n_steps=1_020, batch_size=170, n_epochs=10,
        gamma=args.gamma, gae_lambda=0.95, clip_range=0.2, ent_coef=args.ent_coef,
        policy_kwargs={"net_arch": [64, 64], "log_std_init": args.log_std_init},
    )


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", choices=["dqn", "ddqn", "ppo"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=150_000)
    ap.add_argument("--reward", choices=["mcda", "profit"], default="mcda")
    ap.add_argument("--exp", default="main", help="experiment name (sub-folder of results/runs)")
    ap.add_argument("--gamma", type=float, default=GAMMA)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--horizon-mode", choices=["terminal", "truncate"], default="terminal")
    ap.add_argument("--n-step", type=int, default=5, help="DQN: n-step return length")
    ap.add_argument("--target-update", type=int, default=2_000, help="DQN: target network update interval (steps)")
    ap.add_argument("--levels", type=int, default=5, help="DQN: order levels per link")
    ap.add_argument("--eps-fraction", type=float, default=0.3, help="DQN: share of training for the epsilon decay")
    ap.add_argument("--eps-final", type=float, default=0.05, help="DQN: final epsilon")
    ap.add_argument("--ent-coef", type=float, default=0.0, help="PPO: entropy bonus coefficient")
    ap.add_argument("--log-std-init", type=float, default=0.0, help="PPO: initial log std of the Gaussian policy")
    ap.add_argument("--snapshots", action="store_true", help="save checkpoints during training (for videos)")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(1)
    out = ROOT / "results" / "runs" / args.exp / f"{args.algo}_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))

    mode = "continuous" if args.algo == "ppo" else "discrete"
    env_kw = dict(reward=args.reward, levels=args.levels)
    env = make_env(mode, horizon_mode=args.horizon_mode, **env_kw)
    eval_env = make_env(mode, **env_kw)

    model = build_model(args, env)
    cb = CurveCallback(eval_env, out, args.steps, snapshots=args.snapshots)
    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=cb)
    model.save(out / "model_final.zip")

    df = evaluate(eval_env, sb3_act(model))
    df.to_csv(out / "final_eval.csv", index=False)
    summary = df.drop(columns="seed").mean().to_dict()
    summary["train_seconds"] = time.time() - t0
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[{args.exp}/{args.algo}_s{args.seed}] profit={summary['profit']:.1f} "
          f"fill={summary['fill_rate']:.3f} time={summary['train_seconds']:.0f}s")


if __name__ == "__main__":
    main()
