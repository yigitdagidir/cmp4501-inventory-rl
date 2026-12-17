"""Aggregate all runs into tables and figures.

Run:  python -m invrl.report
Output: figures/*.png, results/summary_*.csv, results/tables.md, and the tables
between the ``<!-- TABLE:name -->`` markers in README.md.
"""
from __future__ import annotations

import json
import re
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from .envs import CRITERIA, REWARD_SCALE, ROOT, WEIGHTS_FILE, load_weights

RUNS = ROOT / "results" / "runs"
FIG = ROOT / "figures"

# one fixed colour per entity, used in every figure
C = {"dqn": "#257de0", "ppo": "#f47230", "base": "#00b894", "alt1": "#f2a600",
     "alt2": "#ee7fac", "alt3": "#6a4ce2", "ink": "#191919", "muted": "#666666", "grid": "#e6e6e6"}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 170, "font.size": 12, "axes.titlesize": 12.5, "legend.fontsize": 10.5,
    "xtick.labelsize": 10.5, "ytick.labelsize": 10.5, "axes.labelsize": 11.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#b3b3b3", "axes.labelcolor": C["muted"],
    "xtick.color": C["muted"], "ytick.color": C["muted"], "text.color": C["ink"],
    "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.8, "axes.axisbelow": True,
    "lines.linewidth": 2, "legend.frameon": False, "figure.facecolor": "white",
})

METRICS = ["profit", "mcda_return", "fill_rate", "stockout_freq", "avg_inventory", *CRITERIA]


def add_mcda_return(df: pd.DataFrame) -> pd.DataFrame:
    """MCDA-weighted return of every episode, recomputed from the stored components so that
    it is comparable across agents that were trained with a different reward."""
    w = load_weights("mcda")
    df = df.copy()
    df["mcda_return"] = len(CRITERIA) / REWARD_SCALE * (
        w["revenue"] * df["revenue"] - w["procurement"] * df["procurement"]
        - w["holding"] * df["holding"] - w["backlog"] * df["backlog"])
    return df


# ---------------------------------------------------------------- loading
def run_dirs(exp: str, algo: str):
    return sorted((RUNS / exp).glob(f"{algo}_s*"), key=lambda p: int(p.name.split("_s")[1]))


def seed_means(exp: str, algo: str) -> pd.DataFrame:
    rows = []
    for d in run_dirs(exp, algo):
        f = d / "final_eval.csv"
        if f.exists():
            rows.append(add_mcda_return(pd.read_csv(f))[METRICS].mean())
    return pd.DataFrame(rows)


def curves(exp: str, algo: str, col: str):
    dfs = [pd.read_csv(d / "curve.csv") for d in run_dirs(exp, algo) if (d / "final_eval.csv").exists()]
    y = np.stack([df[col].to_numpy() for df in dfs])
    return dfs[0]["step"].to_numpy(), y.mean(0), y.std(0)


def steps_to_reach(exp: str, algo: str, threshold: float = 900.0, window: int = 3) -> np.ndarray:
    """Per seed: first training step at which the moving average (``window`` evaluation
    points) of the greedy validation profit reaches ``threshold``. NaN if never."""
    out = []
    for d in run_dirs(exp, algo):
        if not (d / "final_eval.csv").exists():
            continue
        df = pd.read_csv(d / "curve.csv")
        ma = df["profit"].rolling(window).mean()
        hit = df["step"][ma >= threshold]
        out.append(float(hit.iloc[0]) if len(hit) else np.nan)
    return np.array(out)


def band(ax, exp, algo, col, color, label, ls="-"):
    x, m, s = curves(exp, algo, col)
    ax.plot(x / 1000, m, color=color, label=label, ls=ls)
    ax.fill_between(x / 1000, m - s, m + s, color=color, alpha=0.15, lw=0)


def baselines() -> pd.DataFrame:
    df = add_mcda_return(pd.read_csv(ROOT / "results" / "baselines.csv"))
    return df.groupby("method", sort=False)[METRICS].mean()


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- figures
def fig_learning_curves(base):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for ax, col, title in zip(axes, ["profit", "fill_rate"],
                              ["Episode profit of the greedy policy", "Fill rate of the greedy policy"]):
        band(ax, "main", "dqn", col, C["dqn"], "DQN (5-step)")
        band(ax, "main", "ppo", col, C["ppo"], "PPO")
        for name, lab, ls in [("Base-stock (tuned, MCDA objective)", "Tuned base-stock", "--"),
                              ("Constant (q=20)", "Constant order", ":")]:
            ax.axhline(base.loc[name, col], color=C["muted"], ls=ls, lw=1.3, label=lab)
        ax.set_title(title)
        ax.set_xlabel("training steps (thousands)")
    axes[0].set_ylabel("profit per episode")
    axes[1].set_ylabel("sold / demanded")
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    save(fig, "learning_curves.png")


def fig_exploration():
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.0), sharex=True)
    band(axes[0, 0], "main", "dqn", "epsilon", C["dqn"], "DQN")
    axes[0, 0].set_title("DQN: exploration rate ε")
    axes[0, 0].set_ylabel("ε")
    band(axes[1, 0], "main", "dqn", "profit", C["dqn"], "DQN")
    axes[1, 0].set_title("DQN: greedy profit")
    axes[1, 0].set_ylabel("profit per episode")
    band(axes[0, 1], "main", "ppo", "action_std_units", C["ppo"], "PPO")
    axes[0, 1].set_title("PPO: std of the Gaussian policy")
    axes[0, 1].set_ylabel("order std (units)")
    band(axes[1, 1], "main", "ppo", "profit", C["ppo"], "PPO")
    axes[1, 1].set_title("PPO: greedy profit")
    for ax in axes[1]:
        ax.set_xlabel("training steps (thousands)")
    save(fig, "exploration.png")


def fig_final_comparison(base, main):
    rows = [("Random", base.loc["Random"], None, C["muted"]),
            ("Constant order", base.loc["Constant (q=20)"], None, C["muted"]),
            ("Base-stock, newsvendor", base.loc["Base-stock (newsvendor levels)"], None, C["base"]),
            ("Base-stock, tuned", base.loc["Base-stock (tuned, MCDA objective)"], None, C["base"]),
            ("DQN (5-step)", main["dqn"].mean(), main["dqn"].std(), C["dqn"]),
            ("PPO", main["ppo"].mean(), main["ppo"].std(), C["ppo"])]
    panels = [("profit", "Profit per episode", "{:.0f}"), ("fill_rate", "Fill rate", "{:.3f}"),
              ("stockout_freq", "Share of periods with backlog", "{:.3f}"),
              ("avg_inventory", "Average on-hand inventory (units)", "{:.0f}")]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.0), sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, (col, title, fmt) in zip(axes.ravel(), panels):
        vals = [r[1][col] for r in rows]
        errs = [0 if r[2] is None else r[2][col] for r in rows]
        ax.barh(y, vals, xerr=errs, color=[r[3] for r in rows], height=0.62,
                error_kw={"ecolor": C["ink"], "lw": 1, "capsize": 2})
        span = max(vals) - min(min(vals), 0)
        for yi, v, e in zip(y, vals, errs):
            ax.text(v + e + 0.02 * span, yi, fmt.format(v), va="center", fontsize=10.5)
        ax.set_xlim(min(min(vals), 0), max(vals) + 0.2 * span)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    for ax in axes[:, 0]:
        ax.set_yticks(y, [r[0] for r in rows])
        ax.tick_params(axis="y", colors=C["ink"])
    fig.tight_layout()
    save(fig, "final_comparison.png")


def fig_reward_design():
    data = {(a, r): seed_means(e, a) for a in ("dqn", "ppo")
            for r, e in (("MCDA", "main"), ("profit", "reward_profit"))}
    panels = [("profit", "Profit per episode", True), ("fill_rate", "Fill rate", True),
              ("stockout_freq", "Periods with backlog", False),
              ("avg_inventory", "Average inventory", False)]
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.7))
    labels = [f"{a.upper()}\n{r}" for (a, r) in data]
    x = np.arange(len(data))
    for ax, (col, title, truncate) in zip(axes, panels):
        vals = np.array([d[col].mean() for d in data.values()])
        errs = np.array([d[col].std() for d in data.values()])
        lower = np.minimum(errs, vals)            # error bars never go below zero
        for xi, (key, v, lo_e, e) in enumerate(zip(data, vals, lower, errs)):
            ax.bar(xi, v, yerr=[[lo_e], [e]], color=C[key[0]], alpha=1.0 if key[1] == "MCDA" else 0.45,
                   width=0.62, error_kw={"ecolor": C["ink"], "lw": 1, "capsize": 2})
            ax.text(xi, v + e, f"{v:.3f}" if v < 5 else f"{v:.0f}", ha="center", va="bottom", fontsize=10)
        ax.set_xticks(x, labels, fontsize=10)
        ax.tick_params(axis="x", colors=C["ink"])
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
        span = (vals + errs).max() - (vals - lower).min()
        if truncate:
            ax.set_ylim((vals - lower).min() - 0.6 * span, (vals + errs).max() + 0.25 * span)
        else:
            ax.set_ylim(0, (vals + errs).max() * 1.15)
    fig.tight_layout()
    save(fig, "reward_design.png")


def fig_dqn_targets():
    variants = [("dqn_1step", "dqn", "DQN, 1-step", C["alt1"]), ("ddqn_1step", "ddqn", "Double DQN, 1-step", C["alt2"]),
                ("main", "dqn", "DQN, 5-step (ours)", C["dqn"]), ("ddqn_nstep", "ddqn", "Double DQN, 5-step", C["alt3"])]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9))
    for exp, algo, lab, col in variants:
        band(axes[0], exp, algo, "profit", col, lab)
        band(axes[1], exp, algo, "q_start", col, lab)
        band(axes[2], exp, algo, "disc_return", col, lab)
    axes[0].set_title("Greedy profit")
    axes[0].set_ylabel("profit per episode")
    axes[1].set_title("Predicted value of start state")
    axes[2].set_title("Realized discounted return")
    lo = min(axes[1].get_ylim()[0], axes[2].get_ylim()[0])
    hi = max(axes[1].get_ylim()[1], axes[2].get_ylim()[1])
    for ax in axes[1:]:
        ax.set_ylim(lo, hi)
        ax.set_ylabel("reward units")
    for ax in axes:
        ax.set_xlabel("training steps (thousands)")
    axes[0].legend(loc="lower right", fontsize=9.5, borderaxespad=0.2)
    fig.tight_layout()
    save(fig, "dqn_targets.png")


def fig_exploration_ablation():
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2))
    for exp, lab, col in [("eps_fast", "ε decay over 5%", C["alt1"]),
                          ("main", "ε decay over 30% (ours)", C["dqn"]),
                          ("eps_slow", "ε decay over 70%", C["alt3"])]:
        band(axes[0], exp, "dqn", "profit", col, lab)
    axes[0].set_title("DQN: ε schedule")
    for exp, lab, col in [("ppo_entropy", "entropy bonus 0.01", C["alt3"]),
                          ("ppo_narrow", "initial std 4.5", C["alt1"]),
                          ("main", "initial std 20 (ours)", C["ppo"])]:
        band(axes[1], exp, "ppo", "profit", col, lab)
    axes[1].set_title("PPO: policy noise")
    axes[1].text(0.03, 0.95, "zoomed y-axis", transform=axes[1].transAxes, fontsize=10, color=C["muted"], va="top")
    for exp, lab, col in [("levels3", "3 levels (27 actions)", C["alt1"]),
                          ("main", "5 levels (125 actions, ours)", C["dqn"])]:
        band(axes[2], exp, "dqn", "profit", col, lab)
    axes[2].set_title("DQN: action grid")
    axes[0].set_ylabel("profit per episode")
    axes[2].set_ylim(axes[0].get_ylim())
    for ax in axes:
        ax.set_xlabel("training steps (thousands)")
        ax.legend(loc="lower right", fontsize=9.5, borderaxespad=0.2)
    fig.tight_layout()
    save(fig, "ablations.png")


def fig_mcda():
    with open(WEIGHTS_FILE) as f:
        w = yaml.safe_load(f)
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(len(CRITERIA))
    for i, (key, lab, col) in enumerate([("entropy", "Entropy (objective)", C["alt1"]),
                                         ("ahp", "AHP (subjective)", C["alt3"]),
                                         ("combined", "Combined (used)", C["dqn"])]):
        vals = [w[key][c] for c in CRITERIA]
        ax.bar(x + (i - 1) * 0.27, vals, width=0.25, color=col, label=lab)
        for xi, v in zip(x, vals):
            ax.text(xi + (i - 1) * 0.27, v + 0.01, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_xticks(x, [c.capitalize() for c in CRITERIA])
    ax.tick_params(axis="x", colors=C["ink"])
    ax.set_ylabel("weight")
    ax.set_title("Criterion weights for the reward")
    ax.grid(axis="x", visible=False)
    ax.legend()
    save(fig, "mcda_weights.png")


def fig_traces():
    from .baselines import BaseStockPolicy
    from .evaluate import TEST_SEED0, env_for, load_model, rollout, sb3_act
    from .envs import make_env

    levels = json.loads((ROOT / "results" / "baseline_levels.json").read_text())["tuned_mcda"]
    traces = {}
    env = make_env("raw")
    traces["Tuned base-stock"] = (rollout(env, BaseStockPolicy(levels), TEST_SEED0, record=True), C["base"])
    for algo, lab in (("dqn", "DQN (5-step)"), ("ppo", "PPO")):
        model, cfg = load_model(RUNS / "main" / f"{algo}_s0" / "model_final.zip")
        traces[lab] = (rollout(env_for(cfg), sb3_act(model), TEST_SEED0, record=True), C[algo])

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2), sharex=True)
    t = np.arange(31)
    for lab, (res, col) in traces.items():
        tr = res["trace"]
        axes[0, 0].plot(t, tr["X"][:, 0], color=col, label=f"{lab} (profit {res['profit']:.0f} in this episode)")
        axes[0, 1].plot(t, tr["X"][:, 1], color=col)
        axes[0, 2].plot(t, tr["X"][:, 2], color=col)
        axes[1, 0].step(t[:-1], tr["R"][:, 0], color=col, where="post")
        axes[1, 1].step(t[:-1], tr["R"][:, 1], color=col, where="post")
        axes[1, 2].step(t[:-1], tr["R"][:, 2], color=col, where="post")
    axes[1, 0].step(t[:-1], next(iter(traces.values()))[0]["trace"]["D"], color=C["muted"], lw=1, ls=":",
                    where="post", label="customer demand")
    titles = [["Retailer: stock on hand", "Distributor: stock on hand", "Factory: stock on hand"],
              ["Retailer: orders", "Distributor: orders", "Factory: raw material orders"]]
    for i in range(2):
        for j in range(3):
            axes[i, j].set_title(titles[i][j])
    for ax in axes[1]:
        ax.set_xlabel("period")
    axes[0, 0].set_ylabel("units")
    axes[1, 0].set_ylabel("units per period")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.legend(loc="upper center", ncols=2, bbox_to_anchor=(0.5, 1.0), fontsize=10.5)
    save(fig, "episode_traces.png")


def fig_network():
    """Schematic of Serial-v0 (parameters from the environment's topology file)."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(11.6, 2.9))
    ax.set_axis_off()
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0.55, 3.0)
    stages = [("Raw material", "unlimited supply"), ("Factory", "start stock 200\nholding 0.010\ncapacity 100 / period"),
              ("Distributor", "start stock 100\nholding 0.020"), ("Retailer", "start stock 100\nholding 0.030"),
              ("Customers", "demand ~ Poisson(20)\nbacklog cost 0.10")]
    xs = [0.95, 3.55, 6.15, 8.75, 11.35]
    for (name, sub), x in zip(stages, xs):
        ax.add_patch(FancyBboxPatch((x - 0.8, 1.45), 1.6, 0.62, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="#f5f5f5", ec="#b3b3b3", lw=1))
        ax.text(x, 1.76, name, ha="center", va="center", fontsize=10.5, fontweight="bold")
        ax.text(x, 1.32, sub, ha="center", va="top", fontsize=8.5, color=C["muted"], linespacing=1.35)
    links = [("order 3", "price 0.5\nlead time 0", True), ("order 2", "price 1.0\nlead time 4", True),
             ("order 1", "price 1.5\nlead time 4", True), ("sales", "price 2.0", False)]
    for i, (top, bottom, controlled) in enumerate(links):
        x0, x1 = xs[i] + 0.86, xs[i + 1] - 0.86
        col = C["dqn"] if controlled else C["muted"]
        ax.add_patch(FancyArrowPatch((x0, 1.76), (x1, 1.76), arrowstyle="-|>", mutation_scale=14, color=col, lw=2))
        ax.text((x0 + x1) / 2, 2.36, top, ha="center", va="bottom", fontsize=9.5, color=C["ink"],
                fontweight="bold" if controlled else "normal")
        ax.text((x0 + x1) / 2, 1.9, bottom, ha="center", va="bottom", fontsize=8, color=C["muted"], linespacing=1.3)
    ax.text(0.2, 2.95, "Blue arrows: the three order quantities the agent sets every period. Goods flow left to right.",
            fontsize=9, color=C["muted"], va="top")
    save(fig, "network.png")


# ---------------------------------------------------------------- tables
def pm(df, col, fmt):
    return f"{fmt.format(df[col].mean())} ± {fmt.format(df[col].std())}"


def table_main(base, main) -> str:
    head = ("| Method | Profit | Fill rate | Periods with backlog | Avg. inventory | MCDA return | Steps to reach 900 |\n"
            "|---|---|---|---|---|---|---|\n")
    lines = []
    for name in base.index:
        r = base.loc[name]
        lines.append(f"| {name} | {r.profit:.1f} | {r.fill_rate:.3f} | {r.stockout_freq:.3f} | "
                     f"{r.avg_inventory:.1f} | {r.mcda_return:.2f} | n/a |")
    for algo, lab in (("dqn", "**DQN (5-step)**"), ("ppo", "**PPO**")):
        d = main[algo]
        lines.append(f"| {lab} | {pm(d, 'profit', '{:.1f}')} | {pm(d, 'fill_rate', '{:.3f}')} | "
                     f"{pm(d, 'stockout_freq', '{:.3f}')} | {pm(d, 'avg_inventory', '{:.1f}')} | "
                     f"{pm(d, 'mcda_return', '{:.2f}')} | {conv_text(algo)} |")
    return head + "\n".join(lines)


def conv_text(algo: str) -> str:
    s = steps_to_reach("main", algo)
    ok = s[~np.isnan(s)]
    if len(ok) == 0:
        return "never"
    txt = f"{ok.mean() / 1000:.0f}k ± {ok.std(ddof=1) / 1000:.0f}k" if len(ok) > 1 else f"{ok[0] / 1000:.0f}k"
    return txt if len(ok) == len(s) else f"{txt} ({len(ok)}/{len(s)} seeds)"


def md_to_latex(table: str, path) -> None:
    """Write a Markdown table as the body of a booktabs tabular (for the PDF report)."""
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in table.splitlines() if ln.strip()]
    rows = [r for r in rows if not all(set(c) <= set("-: ") for c in r)]

    def cell(c: str) -> str:
        c = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", c)
        return c.replace("±", "$\\pm$").replace("ε", "$\\varepsilon$").replace("%", "\\%")

    out = ["\\begin{tabular}{l" + "c" * (len(rows[0]) - 1) + "}", "\\toprule",
           " & ".join(f"\\textbf{{{cell(c)}}}" for c in rows[0]) + " \\\\", "\\midrule"]
    out += [" & ".join(cell(c) for c in r) + " \\\\" for r in rows[1:]]
    out += ["\\bottomrule", "\\end{tabular}"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n")


ABLATIONS = [
    ("Reward", "main", "dqn", "DQN, MCDA weights (ours)"), ("Reward", "reward_profit", "dqn", "DQN, profit only"),
    ("Reward", "main", "ppo", "PPO, MCDA weights (ours)"), ("Reward", "reward_profit", "ppo", "PPO, profit only"),
    ("DQN target", "dqn_1step", "dqn", "DQN, 1-step"), ("DQN target", "ddqn_1step", "ddqn", "Double DQN, 1-step"),
    ("DQN target", "main", "dqn", "DQN, 5-step (ours)"), ("DQN target", "ddqn_nstep", "ddqn", "Double DQN, 5-step"),
    ("Exploration", "eps_fast", "dqn", "DQN, ε decay over 5%"), ("Exploration", "main", "dqn", "DQN, ε decay over 30% (ours)"),
    ("Exploration", "eps_slow", "dqn", "DQN, ε decay over 70%"),
    ("Exploration", "main", "ppo", "PPO, initial std 20, no entropy bonus (ours)"),
    ("Exploration", "ppo_entropy", "ppo", "PPO, entropy bonus 0.01"),
    ("Exploration", "ppo_narrow", "ppo", "PPO, initial std 4.5"),
    ("Action grid", "levels3", "dqn", "DQN, 3 levels (27 actions)"),
    ("Action grid", "main", "dqn", "DQN, 5 levels (125 actions, ours)"),
]


def table_ablations() -> tuple[str, pd.DataFrame]:
    head = "| Group | Variant | Seeds | Profit | Fill rate | Periods with backlog | MCDA return |\n|---|---|---|---|---|---|---|\n"
    lines, rows = [], []
    for group, exp, algo, lab in ABLATIONS:
        d = seed_means(exp, algo)
        if d.empty:
            continue
        lines.append(f"| {group} | {lab} | {len(d)} | {pm(d, 'profit', '{:.1f}')} | {pm(d, 'fill_rate', '{:.3f}')} | "
                     f"{pm(d, 'stockout_freq', '{:.3f}')} | {pm(d, 'mcda_return', '{:.2f}')} |")
        rows.append({"group": group, "variant": lab, "exp": exp, "algo": algo, "seeds": len(d),
                     **{f"{c}_mean": d[c].mean() for c in METRICS}, **{f"{c}_std": d[c].std() for c in METRICS}})
    return head + "\n".join(lines), pd.DataFrame(rows)


def table_components(base, main) -> str:
    head = "| Method | Revenue | Procurement | Holding | Backlog penalty | Profit |\n|---|---|---|---|---|---|\n"
    rows = [("Base-stock (tuned, MCDA objective)", base.loc["Base-stock (tuned, MCDA objective)"]),
            ("DQN (5-step)", main["dqn"].mean()), ("PPO", main["ppo"].mean()),
            ("DQN, profit-only reward", seed_means("reward_profit", "dqn").mean()),
            ("PPO, profit-only reward", seed_means("reward_profit", "ppo").mean())]
    return head + "\n".join(f"| {n} | {r.revenue:.1f} | {r.procurement:.1f} | {r.holding:.1f} | {r.backlog:.1f} | {r.profit:.1f} |"
                            for n, r in rows)


def sync_site():
    """Copy the figures, videos and the PDF report into docs/ (the GitHub Pages site)."""
    docs = ROOT / "docs"
    if not docs.exists():
        return
    for sub, pattern in (("figures", "*.png"), ("videos", "*.mp4"), ("videos", "*.jpg")):
        (docs / sub).mkdir(exist_ok=True)
        for f in (ROOT / sub).glob(pattern):
            shutil.copy(f, docs / sub / f.name)
    pdf = ROOT / "report" / "main.pdf"
    if pdf.exists():
        shutil.copy(pdf, docs / "report.pdf")


def inject(readme: str, name: str, table: str) -> str:
    pat = re.compile(rf"(<!-- TABLE:{name} -->).*?(<!-- /TABLE:{name} -->)", re.S)
    return pat.sub(lambda m: f"{m.group(1)}\n{table}\n{m.group(2)}", readme)


def main():
    base = baselines()
    main_runs = {a: seed_means("main", a) for a in ("dqn", "ppo")}

    fig_learning_curves(base)
    fig_exploration()
    fig_final_comparison(base, main_runs)
    fig_reward_design()
    fig_dqn_targets()
    fig_exploration_ablation()
    fig_mcda()
    fig_traces()
    fig_network()

    t_main = table_main(base, main_runs)
    t_abl, abl_df = table_ablations()
    t_comp = table_components(base, main_runs)
    abl_df.round(4).to_csv(ROOT / "results" / "summary_ablations.csv", index=False)
    pd.concat({a: d for a, d in main_runs.items()}).round(4).to_csv(ROOT / "results" / "summary_main_per_seed.csv")
    (ROOT / "results" / "tables.md").write_text(f"## Main\n\n{t_main}\n\n## Components\n\n{t_comp}\n\n## Ablations\n\n{t_abl}\n")

    for name, tab in (("main", t_main), ("components", t_comp), ("ablations", t_abl)):
        md_to_latex(tab, ROOT / "report" / "tables" / f"{name}.tex")
    (ROOT / "report" / "figures").mkdir(parents=True, exist_ok=True)
    for png in FIG.glob("*.png"):   # the report folder is self-contained (e.g. for Overleaf)
        shutil.copy(png, ROOT / "report" / "figures" / png.name)
    sync_site()

    readme = ROOT / "README.md"
    if readme.exists():
        txt = readme.read_text()
        for name, tab in (("main", t_main), ("components", t_comp), ("ablations", t_abl)):
            txt = inject(txt, name, tab)
        readme.write_text(txt)
    print(t_main, "\n\n", t_comp, "\n\n", t_abl)


if __name__ == "__main__":
    main()
