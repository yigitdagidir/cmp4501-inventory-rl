"""Run every training experiment reported in the README (resumable, 2 workers by default).

Run:  python -m invrl.run_experiments            # everything
      python -m invrl.run_experiments --only main
      python -m invrl.run_experiments --list
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from .envs import ROOT

MAIN_SEEDS = range(5)
ABL_SEEDS = range(5)

# experiment name -> (algo, seeds, extra command-line arguments)
EXPERIMENTS = {
    # main comparison: MCDA-weighted reward
    "main": [("dqn", MAIN_SEEDS, []), ("ppo", MAIN_SEEDS, [])],
    # reward design: plain profit reward (uniform weights)
    "reward_profit": [("dqn", ABL_SEEDS, ["--reward", "profit"]), ("ppo", ABL_SEEDS, ["--reward", "profit"])],
    # DQN target: 1-step vs n-step, vanilla vs double
    "dqn_1step": [("dqn", ABL_SEEDS, ["--n-step", "1"])],
    "ddqn_1step": [("ddqn", ABL_SEEDS, ["--n-step", "1"])],
    "ddqn_nstep": [("ddqn", ABL_SEEDS, [])],
    # exploration
    "eps_fast": [("dqn", ABL_SEEDS, ["--eps-fraction", "0.05"])],
    "eps_slow": [("dqn", ABL_SEEDS, ["--eps-fraction", "0.7"])],
    "ppo_entropy": [("ppo", ABL_SEEDS, ["--ent-coef", "0.01"])],
    "ppo_narrow": [("ppo", ABL_SEEDS, ["--log-std-init", "-1.5"])],
    # action discretization
    "levels3": [("dqn", ABL_SEEDS, ["--levels", "3"])],
}


def jobs(only=None):
    out = []
    for exp, groups in EXPERIMENTS.items():
        if only and exp not in only:
            continue
        for algo, seeds, extra in groups:
            for seed in seeds:
                run_dir = ROOT / "results" / "runs" / exp / f"{algo}_s{seed}"
                cmd = [sys.executable, "-m", "invrl.train", "--algo", algo, "--seed", str(seed),
                       "--exp", exp, *extra]
                if exp == "main" and seed == 0:
                    cmd.append("--snapshots")
                out.append((run_dir, cmd))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", help="experiment names to run")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    todo = [(d, c) for d, c in jobs(args.only) if not (d / "final_eval.csv").exists()]
    if args.list:
        for d, c in jobs(args.only):
            print("done" if (d / "final_eval.csv").exists() else "todo", " ".join(c[1:]))
        return
    print(f"{len(todo)} runs to do", flush=True)

    def run(job):
        d, cmd = job
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        print(res.stdout.strip() or res.stderr.strip()[-500:], flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(run, todo))


if __name__ == "__main__":
    main()
