"""Render episode videos of agents at different stages of training.

Each video replays one 30-period episode (same demand realization for every stage):
the bars show on-hand inventory (solid), stock in transit to the node (light) and the
customer backlog (red); the line below is the cumulative profit.

Run:  python -m invrl.video
Output: videos/<algo>_<stage>.mp4, videos/<algo>_stages.mp4, videos/<algo>_stages.gif and a
poster image (.jpg) per video
"""
from __future__ import annotations

import argparse
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter

from .envs import ROOT
from .evaluate import TEST_SEED0, env_for, load_model, rollout, sb3_act
from .report import C

VID = ROOT / "videos"
NODES = ["Factory", "Distributor", "Retailer"]   # left to right = upstream to downstream
ORDER_LABELS = ["raw material", "factory → distributor", "distributor → retailer"]
INV_MAX, PROFIT_LIM = 420, (-250, 1100)


def get_trace(run_dir, snapshot: str):
    model, cfg = load_model(run_dir / snapshot)
    return rollout(env_for(cfg), sb3_act(model), TEST_SEED0, record=True)


def draw(ax_inv, ax_profit, res, k: int, title: str, color: str):
    """Draw the state at the start of period k (k = 0..T)."""
    tr = res["trace"]
    T = len(tr["D"])
    on_hand = tr["X"][k][::-1]                 # factory, distributor, retailer
    transit = tr["Y"][k][::-1]                 # inbound pipeline of each node
    backlog = tr["U"][k - 1] if k > 0 else 0.0
    orders = tr["R"][k - 1][::-1] if k > 0 else np.zeros(3)

    ax_inv.clear()
    x = np.arange(3)
    ax_inv.bar(x, np.minimum(on_hand, INV_MAX), width=0.6, color=color, label="on hand")
    ax_inv.bar(x, np.minimum(transit, INV_MAX - np.minimum(on_hand, INV_MAX)), width=0.6,
               bottom=np.minimum(on_hand, INV_MAX), color=color, alpha=0.3, label="in transit")
    ax_inv.bar([3], [min(backlog, INV_MAX)], width=0.6, color="#ec4647", label="backlog")
    for xi, (h, tq, q) in enumerate(zip(on_hand, transit, orders)):
        ax_inv.text(xi, min(h + tq, INV_MAX) + 8, f"{h:.0f} + {tq:.0f}", ha="center", fontsize=10, color=C["ink"])
        ax_inv.text(xi, -76, f"ordered {q:.0f}", ha="center", fontsize=9, color=C["muted"])
    ax_inv.text(3, min(backlog, INV_MAX) + 8, f"{backlog:.0f}", ha="center", fontsize=10, color=C["ink"])
    ax_inv.set_xticks(range(4), NODES + ["Unmet\ndemand"])
    ax_inv.tick_params(axis="x", colors=C["ink"], length=0)
    ax_inv.set_ylim(0, INV_MAX + 130)
    ax_inv.set_yticks(range(0, INV_MAX + 1, 100))
    ax_inv.set_xlim(-0.6, 3.6)
    ax_inv.set_ylabel("units")
    ax_inv.grid(axis="x", visible=False)
    ax_inv.set_title(f"{title}\nperiod {k}/{T}", fontsize=10.5)
    ax_inv.legend(loc="upper center", fontsize=8.5, ncols=3, handlelength=1, columnspacing=1.2)

    ax_profit.clear()
    cum = np.concatenate([[0.0], np.cumsum(tr["P"])])
    ax_profit.plot(np.arange(k + 1), cum[:k + 1], color=color)
    ax_profit.scatter([k], [cum[k]], color=color, s=28, zorder=3, edgecolor="white", linewidth=1)
    ax_profit.axhline(0, color="#b3b3b3", lw=0.8)
    ax_profit.set_xlim(0, T)
    ax_profit.set_ylim(*PROFIT_LIM)
    ax_profit.set_xlabel("period")
    ax_profit.set_ylabel("cumulative profit")
    ax_profit.text(0.03, 0.86, f"profit so far: {cum[k]:.0f}", transform=ax_profit.transAxes, fontsize=10)


def render(results, titles, color, out_mp4, fps: int = 2, hold: int = 4):
    n = len(results)
    fig, axes = plt.subplots(2, n, figsize=(4.6 * n, 5.4), squeeze=False,
                             gridspec_kw={"height_ratios": [2.1, 1], "hspace": 0.5})
    fig.subplots_adjust(left=0.07 if n > 1 else 0.18, right=0.98, top=0.9, bottom=0.11)
    T = len(results[0]["trace"]["D"])
    writer = FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "20"])
    with writer.saving(fig, str(out_mp4), dpi=110):
        for k in list(range(T + 1)) + [T] * hold:
            for j, (res, title) in enumerate(zip(results, titles)):
                draw(axes[0, j], axes[1, j], res, k, title, color)
                if j > 0:
                    axes[0, j].set_ylabel("")
                    axes[1, j].set_ylabel("")
            writer.grab_frame()
    plt.close(fig)


def to_gif(mp4, gif, width: int = 1100):
    vf = f"fps=2,scale={width}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-vf", vf, str(gif)], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--early", type=int, default=5, help="snapshot (percent of training) used as 'early'")
    ap.add_argument("--middle", type=int, default=35, help="snapshot (percent of training) used as 'middle'")
    args = ap.parse_args()
    VID.mkdir(exist_ok=True)
    stages = [("early", args.early), ("middle", args.middle), ("final", 100)]
    for algo, name in (("dqn", "DQN"), ("ppo", "PPO")):
        run_dir = ROOT / "results" / "runs" / "main" / f"{algo}_s0"
        results, titles = [], []
        for stage, pct in stages:
            # the last stage is the final model, i.e. the one evaluated in the result tables
            res = get_trace(run_dir, "model_final.zip" if pct == 100 else f"snapshot_{pct:03d}.zip")
            title = f"{name}, {stage} ({pct}% of training)"
            render([res], [title], C[algo], VID / f"{algo}_{stage}.mp4")
            results.append(res)
            titles.append(title)
            print(f"{algo} {stage}: profit {res['profit']:.0f}, fill rate {res['fill_rate']:.3f}")
        render(results, titles, C[algo], VID / f"{algo}_stages.mp4")
        to_gif(VID / f"{algo}_stages.mp4", VID / f"{algo}_stages.gif")
    for mp4 in VID.glob("*.mp4"):   # poster images (last frame) for the project website
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-sseof", "-0.6", "-i", str(mp4), "-frames:v", "1",
                        "-q:v", "4", str(mp4.with_suffix(".jpg"))], check=True)


if __name__ == "__main__":
    main()
