"""Thesis figure for the residual RL demo (Ch5): measured flow only.

Reads the results of ``residual_ppo.py`` and writes a two-panel figure:
(a) training success rate against environment steps, mean and min-max over seeds;
(b) deterministic success after training, nominal and under misspecification, with the priors alone.

Usage:
    uv run python scripts/plot_residual_thesis.py --indir outputs/residual_ppo \
        --out residual_rl.pdf
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from residual_ppo import EVALS, learning_curves

LABEL = {"none": "PPO, no prior", "standard": "residual on standard LQR",
         "free_energy": "residual on free-energy LQR"}
COLOR = {"none": "#2ca02c", "standard": "#1f77b4", "free_energy": "#d81e2c"}
XT = {"nominal": "nominal", "flow_scale": "flow\n$\\times2$", "flow_shift": "flow\nshifted",
      "target_offset": "target\nmoved"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", default="outputs/residual_ppo")
    ap.add_argument("--flow", default="experimental")
    ap.add_argument("--out", default="outputs/residual_ppo/residual_rl.pdf")
    args = ap.parse_args()
    cfg = json.load(open(os.path.join(args.indir, "args.json")))
    results = [r for r in json.load(open(os.path.join(args.indir, "results.json"))) if r["flow"] == args.flow]
    seeds = sorted({r["seed"] for r in results})
    priors = ["none", "standard", "free_energy"]
    names = [e[0] for e in EVALS]

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.4), gridspec_kw=dict(width_ratios=[1, 1.35]))

    grid = np.linspace(0, cfg["timesteps"], 200)
    for pr in priors:
        Y = learning_curves(args.indir, args.flow, pr, seeds, grid)
        a.plot(grid / 1e3, np.nanmean(Y, 0), color=COLOR[pr], lw=1.4, label=LABEL[pr])
        a.fill_between(grid / 1e3, np.nanmin(Y, 0), np.nanmax(Y, 0), color=COLOR[pr], alpha=0.15, lw=0)
    a.set_ylim(-0.02, 1.02); a.set_xlabel("environment steps ($10^3$)"); a.set_ylabel("success rate")
    a.set_title("(a) training", loc="left")
    a.legend(loc="upper left", bbox_to_anchor=(0.0, 0.92), frameon=False)

    x = np.arange(len(names)); bars = [("standard", True), ("free_energy", True), ("none", False),
                                       ("standard", False), ("free_energy", False)]
    w = 0.8 / len(bars)
    for k, (pr, alone) in enumerate(bars):
        key = "eval_prior_only" if alone else "eval"
        v = np.array([[r[key][n]["success_rate"] for n in names] for r in results if r["prior"] == pr])
        b.bar(x + (k - len(bars) / 2 + 0.5) * w, v.mean(0), w, yerr=v.std(0), color=COLOR[pr],
              alpha=0.35 if alone else 1.0, hatch="////" if alone else None, edgecolor="white", lw=0,
              capsize=1.5, error_kw=dict(lw=0.7))
    b.set_xticks(x); b.set_xticklabels([XT[n] for n in names])
    b.set_ylim(0, 1.28); b.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); b.set_ylabel("success rate"); b.set_title("(b) after training", loc="left")
    from matplotlib.patches import Patch
    b.legend(handles=[Patch(facecolor="#999999", alpha=0.35, hatch="////", edgecolor="white", label="prior alone"),
                      Patch(facecolor="#999999", label="after training")],
             loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
