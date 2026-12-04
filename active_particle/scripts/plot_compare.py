"""Overlay the success-rate learning curves of several training runs.

Reads each run's Monitor CSVs (written under ``<logdir>/monitor``) and plots a
smoothed success-rate-vs-timesteps curve per run on shared axes. Used to compare
the memoryless PPO and recurrent PPO agents on the time-varying flow.

Example
-------
    uv run python scripts/plot_compare.py \
        --runs outputs/tv_mlp:memoryless outputs/tv_rec:recurrent \
        --out outputs/memory_comparison.png
"""

from __future__ import annotations

import argparse
import numpy as np
import matplotlib.pyplot as plt

from stable_baselines3.common.monitor import load_results
from stable_baselines3.common.results_plotter import ts2xy


def moving_avg(a, w):
    w = max(1, min(w, len(a)))
    return np.convolve(a, np.ones(w) / w, mode="valid")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", required=True,
                   help="entries 'logdir:label' (label optional)")
    p.add_argument("--out", default="outputs/memory_comparison.png")
    p.add_argument("--window", type=int, default=100)
    p.add_argument("--title", default="Success rate comparison")
    args = p.parse_args()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=140)
    colors = ["#1f77b4", "#d81e2c", "#2ca02c", "#9467bd"]

    for i, entry in enumerate(args.runs):
        logdir, _, label = entry.partition(":")
        label = label or logdir
        try:
            res = load_results(f"{logdir}/monitor")
        except Exception as e:  # noqa: BLE001
            print(f"[warn] {logdir}: {e}")
            continue
        x, y = ts2xy(res, "timesteps")
        c = colors[i % len(colors)]
        # Return.
        ys = moving_avg(y, args.window)
        axes[0].plot(x[len(x) - len(ys):], ys, color=c, lw=2, label=label)
        # Success rate.
        if "is_success" in res.columns:
            s = res["is_success"].astype(float).to_numpy()
            ss = moving_avg(s, args.window)
            axes[1].plot(x[len(x) - len(ss):], ss, color=c, lw=2, label=label)
        final = (res["is_success"].astype(float).to_numpy()[-args.window:].mean()
                 if "is_success" in res.columns else float("nan"))
        print(f"{label:>16s}: final success (last {args.window} eps) = {final:.1%}")

    axes[0].set(xlabel="timesteps", ylabel="episode return",
                title=f"Task return ({args.window}-ep avg)")
    axes[0].legend()
    axes[1].set(xlabel="timesteps", ylabel="success rate", ylim=(-0.02, 1.02),
                title=f"Success rate ({args.window}-ep avg)")
    axes[1].legend()
    fig.suptitle(args.title)
    fig.tight_layout()
    fig.savefig(args.out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved comparison figure to {args.out}")


if __name__ == "__main__":
    main()
