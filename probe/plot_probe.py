"""Thesis Figure 5.10, right panel: the pilot runs at torque 0.75 and beta 0.03, from data/probe_runs.json.
Evaluations are snapped to the 10k-step grid and smoothed by a rolling mean of three. Thin lines: seeds; bold: mean.

    uv run --no-project --with pandas --with matplotlib python probe/plot_probe.py
"""
import json
from pathlib import Path
import pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = Path(__file__).parent
d = json.load(open(HERE / "data" / "probe_runs.json"))
V = [("reward_sparse", "REINFORCE, no bonus", "#a3a29c"), ("reg_knn_deter_b003", "REINFORCE + bonus", "#2a78d6"),
     ("mpo_reg_knn_deter_b003", "MPO + bonus", "#C0661A"), ("mpo_theory_b003", "theory variant", "#0E5A63")]
def series(v):
    out = []
    for k in sorted(k for k in d if k.startswith(f"probe_pendulum_pilot/{v}/")):
        s = pd.Series({r["step"]: r["episode/eval_score"] for r in d[k]["eval"] if "episode/eval_score" in r}).sort_index()
        s = s.groupby((s.index / 10000).round().astype(int) * 10000).mean()
        out.append(s.rolling(3, min_periods=1).mean())
    return out
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.6})
fig, ax = plt.subplots(figsize=(4.3, 2.3))
for v, lab, c in V:
    runs = series(v)
    for s in runs: ax.plot(s.index / 1e3, 100 * s.values, color=c, lw=0.5, alpha=0.35)
    m = pd.concat(runs, axis=1).mean(axis=1); ax.plot(m.index / 1e3, 100 * m.values, color=c, lw=1.4, label=lab)
ax.set_xlabel("environment steps (thousands)"); ax.set_ylabel("evaluation episodes solved (%)"); ax.set_ylim(-3, 103)
ax.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)
for s in ("top", "right"): ax.spines[s].set_visible(False)
plt.tight_layout(pad=0.3); plt.savefig(HERE / "probe_pendulum.pdf"); print("wrote", HERE / "probe_pendulum.pdf")
