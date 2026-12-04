"""Robustness of state-entropy-regularized control to dynamics and reward misspecification.

Three controllers, planned once in the same nominal linear-Gaussian model of the swimmer
(see ``lqr_baselines.py``), with matched costs: the same control cost R, the same Gaussian
preference N(0, P), P = (r/3)^2 I with r the target radius, and the same reference policy.

* ``standard``     -- quadratic risk (lam/2) tr(P^-1 C_t), no policy term (beta = 0): classic LQR.
* ``maxent``       -- quadratic risk + policy term (beta = 1): maximum-entropy (soft) LQR.
* ``free_energy``  -- full risk KL(mu_t || N(0, P)) = quadratic part - (lam/2) log det C_t, i.e. the
                      quadratic risk plus a state-entropy bonus, + policy term (beta = 1). Thesis Ch5.

The plans are then executed in environments that differ from the planning model:

* ``flow_scale``    -- the true flow is k times the assumed one (dynamics misspecification);
* ``flow_shift``    -- the true flow field is translated by delta in a random direction per episode,
                       so the flow structure around the target differs from the model;
* ``target_offset`` -- the true target lies delta away from the planned one, in a random direction
                       per episode (reward misspecification). Success counts the true target.

Usage:
    uv run python scripts/lqr_robustness.py --episodes 100 --outdir outputs/lqr_robustness
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from active_particle_rl import ActiveParticleEnv, EnvConfig
from active_particle_rl.flow_fields import make_flow
from active_particle_rl.rendering import draw_flow
from lqr_baselines import FreeEnergyLQR, heading_action, linear_model, standard_lqr, start_second_moment

FLOWS = {
    "taylor_green": dict(label="Taylor-Green, 1.2 v0", flow_name="taylor_green", flow_ratio=1.2, flow_kwargs={}),
    "experimental": dict(label="measured flow (time mean), 1.5 v0", flow_name="experimental",
                         flow_ratio=1.5, flow_kwargs={"frame": "mean"}),
}
AXES = {
    "flow_scale": dict(levels=[0.0, 0.5, 1.0, 1.5, 2.0, 3.0], xlabel="true flow / assumed flow"),
    "flow_shift": dict(levels=[0.0, 0.05, 0.1, 0.15, 0.2], xlabel="flow field shift (domain units)"),
    "target_offset": dict(levels=[0.0, 0.05, 0.1, 0.15, 0.2], xlabel="target offset (domain units)"),
}
CONTROLLERS = ["standard", "maxent", "free_energy"]
CLABEL = {"standard": "standard LQR", "maxent": "max-ent LQR (policy entropy)",
          "free_energy": "free-energy LQR (+ state entropy, ours)"}
CCOLOR = {"standard": "#1f77b4", "maxent": "#7f7f7f", "free_energy": "#d81e2c"}


class PerturbedFlow:
    """True flow = scale * base flow translated by ``shift``."""

    def __init__(self, base, scale=1.0, shift=(0.0, 0.0)):
        self.base, self.scale, self.shift, self.L = base, scale, np.asarray(shift, float), base.L

    def velocity(self, x, y):
        xs = np.clip(np.asarray(x) - self.shift[0], 0.0, self.L)
        ys = np.clip(np.asarray(y) - self.shift[1], 0.0, self.L)
        ux, uy = self.base.velocity(xs, ys)
        return self.scale * ux, self.scale * uy

    def speed(self, x, y):
        ux, uy = self.velocity(x, y)
        return np.hypot(ux, uy)

    def max_speed(self, n=200):
        return self.scale * self.base.max_speed(n)


def env_config(flow_key):
    f = FLOWS[flow_key]
    return EnvConfig(flow_name=f["flow_name"], flow_ratio=f["flow_ratio"], flow_kwargs=f["flow_kwargs"])


def plan(flow_key, lam, beta, r_cost, pref_frac):
    cfg = env_config(flow_key)
    target = ActiveParticleEnv(cfg)._default_target()
    A, B, Sw, u_ff, J = linear_model(cfg, target)
    S0 = start_second_moment(cfg)
    P = (pref_frac * cfg.target_radius) ** 2 * np.eye(2)
    Q = lam * 0.5 * np.linalg.inv(P)
    R = r_cost * np.eye(2)
    Sref = cfg.v0 ** 2 * np.eye(2)
    T = cfg.max_steps
    out = {"u_ff": u_ff}
    out["standard"] = (standard_lqr(A, B, Q, R, T), None, None)
    for name, ent in [("maxent", False), ("free_energy", True)]:
        fe = FreeEnergyLQR(A, B, Sw, S0, R, P, lam, beta, Sref, T, state_entropy=ent)
        K, S, hist, eta = fe.solve()
        out[name] = (K, S, dict(eta=eta, iters=len(hist) - 1, gamma=float(hist[-1])))
    return out


def run_cell(args):
    """All episodes of one (flow, axis, level, controller) cell."""
    flow_key, axis, level, ctrl, plan_c, u_ff, episodes, seed = args
    cfg = env_config(flow_key)
    env = ActiveParticleEnv(cfg)
    base = env.flow
    nominal = env._default_target()
    K, S = plan_c
    rng = np.random.default_rng(seed + 7)
    seeds = np.random.default_rng(seed).integers(0, 2**31, episodes)
    dirs = np.random.default_rng(seed + 1).uniform(-np.pi, np.pi, episodes)
    res = []
    for sd, th in zip(seeds, dirs):
        d = np.array([np.cos(th), np.sin(th)])
        env.flow = PerturbedFlow(base, scale=level if axis == "flow_scale" else 1.0,
                                 shift=level * d if axis == "flow_shift" else (0.0, 0.0))
        env.reset(seed=int(sd))
        if axis == "target_offset":
            env.target_pos = nominal + level * d
            env._prev_dist = env._dist()
        traj = [env.pos.copy()]; T = len(K); info = {"is_success": env._dist() <= cfg.target_radius}
        for t in range(cfg.max_steps):
            if info["is_success"]:
                break
            e = env.pos - nominal                      # the controller only knows the planned target
            u = u_ff - K[min(t, T - 1)] @ e
            if S is not None:
                u = u + rng.multivariate_normal(np.zeros(2), S[min(t, T - 1)])
            _, _, term, trunc, info = env.step(np.array([heading_action(u, env.phi, cfg)]))
            traj.append(env.pos.copy())
            if term or trunc:
                break
        res.append(dict(success=bool(info["is_success"]), steps=len(traj) - 1,
                        traj=np.array(traj)[::2].tolist(), target=env.target_pos.tolist()))
    return (flow_key, axis, level, ctrl), res


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--flows", nargs="+", default=list(FLOWS))
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--r-cost", type=float, default=200.0, help="control cost R = r_cost * I")
    ap.add_argument("--pref-frac", type=float, default=1 / 3,
                    help="preference std as a fraction of the target radius")
    ap.add_argument("--stationary", action="store_true",
                    help="run each controller with its stationary (mid-horizon) gain and noise instead of "
                         "the time-indexed plan, so no controller relaxes on a schedule the real particle "
                         "does not follow")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--outdir", default="outputs/lqr_robustness")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    plans = {}
    for fk in args.flows:
        plans[fk] = plan(fk, args.lam, args.beta, args.r_cost, args.pref_frac)
        msg = {c: plans[fk][c][2] for c in ("maxent", "free_energy")}
        print(f"[plan {fk}] " + " ".join(f"{c}: eta={m['eta']} iters={m['iters']}" for c, m in msg.items()),
              flush=True)

    jobs = []
    for fk in args.flows:
        for axis, ax in AXES.items():
            for lv in ax["levels"]:
                for c in CONTROLLERS:
                    K, S, _ = plans[fk][c]
                    if args.stationary:
                        m = len(K) // 2
                        K = [K[m]] * len(K); S = None if S is None else [S[m]] * len(S)
                    jobs.append((fk, axis, lv, c, (K, S), plans[fk]["u_ff"], args.episodes, args.seed))
    results = {}
    with ProcessPoolExecutor(args.workers) as ex:
        for key, res in ex.map(run_cell, jobs):
            results[key] = res
    print(f"ran {len(jobs)} cells x {args.episodes} episodes", flush=True)

    # ------------------------------------------------------------------ summary
    summ = {}
    for (fk, axis, lv, c), res in results.items():
        k = sum(r["success"] for r in res); n = len(res); lo, hi = wilson(k, n)
        st = [r["steps"] for r in res if r["success"]]
        summ.setdefault(fk, {}).setdefault(axis, {}).setdefault(c, {})[str(lv)] = dict(
            success_rate=k / n, ci=[lo, hi], median_steps=float(np.median(st)) if st else None)
    json.dump(dict(args=vars(args), summary=summ), open(f"{args.outdir}/summary.json", "w"), indent=2)
    for fk in args.flows:
        for axis in AXES:
            print(f"\n{fk} / {axis}")
            print("  level   " + "  ".join(f"{c:>12s}" for c in CONTROLLERS))
            for lv in AXES[axis]["levels"]:
                print(f"  {lv:<6}  " + "  ".join(f"{summ[fk][axis][c][str(lv)]['success_rate']:12.2f}"
                                               for c in CONTROLLERS))

    # ------------------------------------------------------------------ fig 1: success curves
    fig, axs = plt.subplots(len(args.flows), len(AXES), figsize=(4.4 * len(AXES), 3.5 * len(args.flows)),
                            squeeze=False)
    for i, fk in enumerate(args.flows):
        for j, axis in enumerate(AXES):
            ax = axs[i, j]; lv = AXES[axis]["levels"]
            for c in CONTROLLERS:
                d = summ[fk][axis][c]
                y = [d[str(l)]["success_rate"] for l in lv]
                lo = [d[str(l)]["ci"][0] for l in lv]; hi = [d[str(l)]["ci"][1] for l in lv]
                ax.plot(lv, y, "o-", color=CCOLOR[c], label=CLABEL[c], lw=1.6, ms=4)
                ax.fill_between(lv, lo, hi, color=CCOLOR[c], alpha=0.15)
            if axis == "flow_scale":
                ax.axvline(1.0, color="k", ls=":", lw=1)
            ax.set_ylim(-0.02, 1.02); ax.set_xlabel(AXES[axis]["xlabel"]); ax.set_ylabel("success rate")
            ax.set_title(f"{FLOWS[fk]['label']}", fontsize=9)
    axs[0, 0].legend(fontsize=7, loc="lower left")
    mode = "stationary gains" if args.stationary else "time-indexed plans"
    fig.suptitle(f"Planned in the nominal model ({mode}), executed under misspecification ({args.episodes} episodes "
                 f"per point, 95% Wilson intervals)", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{args.outdir}/robustness_success.png", dpi=150)
    fig.savefig(f"{args.outdir}/robustness_success.pdf"); plt.close(fig)

    # ------------------------------------------------------------------ fig 2: example trajectories
    examples = [("target_offset", 0.1), ("flow_shift", 0.1)]
    for fk in args.flows:
        f = FLOWS[fk]; cfg = env_config(fk)
        flow = make_flow(f["flow_name"], L=cfg.L, strength=f["flow_ratio"] * cfg.v0, **f["flow_kwargs"])
        fig, axs = plt.subplots(len(examples), len(CONTROLLERS), figsize=(4.0 * len(CONTROLLERS), 4.2 * len(examples)),
                                squeeze=False)
        for i, (axis, lv) in enumerate(examples):
            for j, c in enumerate(CONTROLLERS):
                ax = axs[i, j]; draw_flow(ax, flow, n_stream=80, density=1.0)
                res = results[(fk, axis, lv, c)]
                for r in res[:25]:
                    tr = np.array(r["traj"])
                    ax.plot(tr[:, 0], tr[:, 1], color="#ff5a5a" if r["success"] else "#ffd166", lw=0.8, alpha=0.85)
                    if axis == "target_offset":
                        ax.plot(*r["target"], "x", color="white", ms=4, mew=1)
                ax.add_patch(plt.Circle((0.5, 0.5), cfg.target_radius, fill=False, ec="white", lw=1.4, ls="--"))
                sr = summ[fk][axis][c][str(lv)]["success_rate"]
                ax.set_title(f"{CLABEL[c]}\n{axis} = {lv}  (success {sr:.0%})", fontsize=8)
                ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(f"{f['label']}: first 25 episodes. Dashed: planned target. "
                     "x: true targets (top row). Red: reached the true target.", fontsize=9)
        fig.tight_layout(); fig.savefig(f"{args.outdir}/robustness_examples_{fk}.png", dpi=150); plt.close(fig)
    print(f"saved figures to {args.outdir}/")


if __name__ == "__main__":
    main()
