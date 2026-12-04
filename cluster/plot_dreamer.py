"""Time series of a fetched Dreamer study (results/dreamer/<study>/<variant>/s<seed>/metrics.jsonl).

Styled as plot_study.py: each panel shows every seed as a thin line and the mean over seeds in bold.
Row 1, reward-free pretraining (training episodes, averaged per 10k steps): state entropy and the share of
steps in the masked upper half and at the balance point. Row 2, reward maximization (greedy evaluation
every 10k steps): success on the sparse Balance task with a kNN bonus of weight beta, and balanced steps
and score under the dense reward. Variants a study lacks are skipped. A second figure, timeseries_mpo.png,
compares the MPO actor update with REINFORCE, if the study has MPO runs.

Usage:
    uv run python cluster/plot_dreamer.py probe_pendulum_pilot [--out plot.png]
"""

import argparse
import glob
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import EngFormatter, PercentFormatter

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#e87ba4"]
SURFACE, INK, INK_MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"
BASELINE = "#a3a29c"  # color of the no-bonus / no-intrinsic-reward runs
BASELINES = {"random", "reward_sparse"}

PRETRAIN = {"random": "no intrinsic reward", "knn_feat": "kNN on feat", "knn_deter": "kNN on deter",
            "knn_deter_head": "kNN on deter, replay head", "knn_feat_recon": "kNN on feat, decoder WM"}
SPARSE = {"reward_sparse": "no bonus", "reg_knn_deter_b003": "deter, β 0.03", "reg_knn_deter": "deter, β 0.1",
          "reg_knn_deter_b03": "deter, β 0.3", "reg_knn_deter_head": "deter, replay head, β 0.1",
          "reg_knn_feat_recon": "feat + decoder WM, β 0.1"}
DENSE = {"reward_dense_full": "full observations", "reward_dense": "masked", "reward_dense_ul": "masked, latent writeback"}
# (row, column): (variants, metric, title, percent axis, smoothing window in evaluations, legend location)
PANELS = {
    (0, 0): (PRETRAIN, "explore/state_entropy", "pretraining: state entropy (kNN, true state)", False, 1, "center right"),
    (0, 1): (PRETRAIN, "episode/upper", "pretraining: steps in the masked upper half", True, 1, None),
    (0, 2): (PRETRAIN, "episode/task", "pretraining: steps balanced (cos θ > 0.85)", True, 1, None),
    (1, 0): (SPARSE, "episode/eval_score", "sparse Balance: eval episodes solved (mean of 3 evals)", True, 3,
             "upper center"),
    (1, 1): (DENSE, "episode/eval_task", "dense reward: eval steps balanced / 200", False, 1, "lower right"),
    (1, 2): (DENSE, "episode/eval_score", "dense reward: eval return", False, 1, None),
}
# REINFORCE vs MPO, on the variants that have both
PRETRAIN_MPO = {"knn_feat": "feat, REINFORCE", "mpo_knn_feat": "feat, MPO", "knn_feat_recon": "feat + decoder, REINFORCE",
                "mpo_knn_feat_recon": "feat + decoder, MPO"}
MPO_DIAGNOSTIC = {"mpo_reward_dense": "dense reward", "mpo_knn_feat": "feat", "mpo_knn_feat_recon": "feat + decoder",
                  "mpo_reg_knn_deter_b003": "sparse, deter", "mpo_reg_knn_feat_recon": "sparse, feat + decoder"}
PANELS_MPO = {
    (0, 0): (PRETRAIN_MPO, "explore/state_entropy", "pretraining: state entropy", False, 1, "lower right"),
    (0, 1): (PRETRAIN_MPO, "episode/task", "pretraining: steps balanced (cos θ > 0.85)", True, 1, None),
    (0, 2): ({"reward_dense": "REINFORCE", "mpo_reward_dense": "MPO"}, "episode/eval_task",
             "dense reward: eval steps balanced / 200", False, 1, "lower right"),
    (1, 0): ({"reg_knn_deter_b003": "REINFORCE", "mpo_reg_knn_deter_b003": "MPO"}, "episode/eval_score",
             "sparse Balance, deter, β 0.03: eval episodes solved", True, 3, "upper right"),
    (1, 1): ({"reg_knn_feat_recon": "REINFORCE", "mpo_reg_knn_feat_recon": "MPO"}, "episode/eval_score",
             "sparse Balance, feat + decoder, β 0.1: eval episodes solved", True, 3, "upper right"),
    (1, 2): (MPO_DIAGNOSTIC, "train/mpo/kl_mean", "MPO: KL of the mean (bound 0.01, dashed)",
             False, 1, "lower right"),
}


def load(root, variant, metric, smooth):
    """One series per seed on a 10k-step grid: training-episode metrics are averaged per 10k steps, and
    evaluations (every 10k, but logged at the step of the episode end that triggers them, which differs
    across seeds when episodes end early) are snapped to the nearest 10k."""
    runs = []
    for path in sorted(glob.glob(str(root / variant / "s*" / "metrics.jsonl"))):
        if not (Path(path).parent / "DONE").exists():  # failed or still running
            continue
        rows = [json.loads(line) for line in open(path)]
        s = pd.Series({r["step"]: r[metric] for r in rows if metric in r}, dtype=float).sort_index()
        if s.empty:
            continue
        if metric.startswith("episode/eval"):
            s = s.groupby((s.index / 10000).round().astype(int) * 10000).mean()
        else:
            s = s.groupby((s.index // 10000 + 1) * 10000).mean()
        runs.append(s.rolling(smooth, min_periods=1).mean())
    return runs


def figure(root, study, panels, out):
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.4), squeeze=False, facecolor=SURFACE)
    for (r, c), (variants, metric, title, percent, smooth, legend) in panels.items():
        ax = axes[r][c]
        ax.set_facecolor(SURFACE)
        live = [v for v in variants if v not in BASELINES]
        for v, label in variants.items():
            runs = load(root, v, metric, smooth)
            if not runs:
                continue
            color = BASELINE if v in BASELINES else SERIES[live.index(v) % len(SERIES)]
            for s in runs:
                ax.plot(s.index, s.values, color=color, linewidth=0.8, alpha=0.3)
            mean = pd.concat(runs, axis=1).mean(axis=1)
            ax.plot(mean.index, mean.values, color=color, linewidth=2.0, label=f"{label} (n={len(runs)})")
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        if percent:
            ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.xaxis.set_major_formatter(EngFormatter(sep=""))
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.tick_params(colors=INK_MUTED, labelsize=7)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        if r == 1:
            ax.set_xlabel("environment steps", fontsize=8, color=INK_MUTED)
        if legend and ax.lines:  # panels of one variant set share one legend
            ncol = 2 if variants is SPARSE else 1
            ax.legend(fontsize=7, frameon=False, labelcolor=INK, loc=legend, ncol=ncol)
        if variants is SPARSE:  # room for the legend above the 100% line
            ax.set_ylim(-0.03, 1.32)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        if variants is MPO_DIAGNOSTIC:
            ax.set_yscale("log")
            ax.axhline(0.01, color=INK_MUTED, linewidth=1.0, linestyle="--")
    fig.suptitle(f"Dreamer on Masked Pendulum ({study}): thin lines = seeds, bold = mean",
                 fontsize=10, color=INK_MUTED, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=120, facecolor=SURFACE)
    print(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("study")
    p.add_argument("--out")
    a = p.parse_args()
    root = Path("results/dreamer") / a.study
    figure(root, a.study, PANELS, a.out or root / "timeseries.png")
    if glob.glob(str(root / "mpo_*")):
        figure(root, a.study, PANELS_MPO, root / "timeseries_mpo.png")


if __name__ == "__main__":
    main()
