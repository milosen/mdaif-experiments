"""Rates and the thesis figure (lqr_stage.pdf) for the light-sheet stage system; reads stage_results.json."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from stage import moments, run_md, schedule, fov
r = json.load(open("stage_results.json")); T = r["T"]
summ = {}
for a, d in r["arms"].items():
    g = np.array(d["gap"]); conv = g[-1] < 1e-5 and a.split(",")[1] != "0.0"
    floor = g.min() if conv else 0.0
    h = g - floor; k = np.arange(len(h)); m = (h > 1e-6) & (h < 1e-1) & (k > 3)
    rate = float(np.exp(np.polyfit(k[m], np.log(h[m]), 1)[0])) if m.sum() > 5 else None
    iv = d["in_view"]
    summ[a] = {"gt": d["gt"], "eta_max": d["eta_max"], "eta": d["eta"], "floor": float(floor), "rate": rate,
               "gap": {i: float(g[i]) for i in [100, 400, len(g) - 1]},
               "in_view_mean_after_10": float(np.mean(iv[10:])), "in_view_min_after_10": float(np.min(iv[10:])),
               "in_view_end": iv[-1]}
    if a.endswith(",0.0"):
        kk = np.arange(len(g)); mm = kk >= 100
        summ[a]["loglog_slope_100_end"] = float(np.polyfit(np.log(kk[mm]), np.log(g[mm]), 1)[0])
summ["reference"] = {"in_view": [r["in_view_reference"][i] for i in [0, 12, 24, 36, 48]]}
json.dump(summ, open("stage_summary.json", "w"), indent=1); print(json.dumps(summ, indent=1))

plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.6, "lines.linewidth": 1.0})
teal, light, orange = "#0E5A63", "#5B9AA0", "#C0661A"
fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.15), gridspec_kw={"width_ratios": [1.15, 1.15, 0.85]})
sty = {"1.0,1.0": (teal, "β=1"), "1.0,0.1": (light, "β=0.1"), "1.0,0.0": (orange, "β=0")}
for a, (c, lab) in sty.items():
    g = np.array(r["arms"][a]["gap"]); ax[0].semilogy(np.maximum(g - summ[a]["floor"], 1e-12), color=c, label=lab)
ax[0].set_ylim(1e-8, 2e3); ax[0].set_xlabel("iteration $k$"); ax[0].set_ylabel(r"$\Gamma(\pi_k)-\Gamma^\star$")
ax[0].legend(frameon=False, fontsize=6); ax[0].set_title("(a) convergence", fontsize=7)
ang = np.arange(T + 1) * 360 / T
ax[1].plot(ang, r["in_view_reference"], color="gray", label="reference")
for a, (c, lab) in sty.items(): ax[1].plot(ang, r["arms"][a]["in_view"], color=c, label=f"optimum, {lab}")
ax[1].set_xlabel("rotation of the tube (degrees)"); ax[1].set_ylabel("P(specimen in view)"); ax[1].set_ylim(0, 1)
ax[1].set_xticks([0, 90, 180, 270, 360]); ax[1].legend(frameon=False, fontsize=6, loc="lower right")
ax[1].set_title("(b) specimen in view", fontsize=7)
_, _, K, Sg = run_md(1.0, 1.0, r["arms"]["1.0,1.0"]["eta"], T, 300)
Co = moments(K, Sg, T); Hs = schedule(T)
from stage import Kref, Sref
Cr = moments([Kref] * T, [Sref] * T, T)
def ell(axx, Cm, **kw):
    w, V = np.linalg.eigh(Cm); th = np.linspace(0, 2 * np.pi, 120); P = V @ np.diag(np.sqrt(w)) @ np.vstack([np.cos(th), np.sin(th)])
    axx.plot(P[0], P[1], **kw)
h = fov / 2
ax[2].plot([-h, h, h, -h, -h], [-h, -h, h, h, -h], "k--", lw=0.8)
for i, t in enumerate([12, 24, 36, 48]):
    ell(ax[2], (Hs[t] @ Cr[t] @ Hs[t].T)[:2, :2], color="gray", lw=0.7, alpha=0.4 + 0.15 * i)
    ell(ax[2], (Hs[t] @ Co[t] @ Hs[t].T)[:2, :2], color=teal, lw=0.9, alpha=0.4 + 0.15 * i)
ax[2].set_aspect("equal"); ax[2].set_xlim(-1.1, 1.1); ax[2].set_ylim(-1.1, 1.1)
ax[2].set_xlabel("$x$ (mm)"); ax[2].set_ylabel("$y$ (mm)"); ax[2].set_title("(c) offset in the field of view", fontsize=7)
plt.tight_layout(pad=0.3); plt.savefig("lqr_stage.pdf"); plt.savefig("lqr_stage.png", dpi=150)
