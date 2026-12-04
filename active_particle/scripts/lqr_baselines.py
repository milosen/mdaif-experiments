"""Model-based baselines on the active-particle env: standard LQR vs free-energy LQR.

Both controllers plan in the same linear-Gaussian model of the swimmer around the target,

    e_{t+1} = A e_t + B u_t + w_t,      e = position - target,  u = swimming velocity,
    A = I + dt * J,   B = dt * I,       J = flow Jacobian at the target,
    w ~ N(0, Sw),     Sw = 2 D_t dt I,

with a feed-forward term u_ff = -flow(target) that cancels the flow at the target. The start
offsets e_0 are close to zero-mean around the centre, so the plan uses their second moment S0.

* **Standard LQR**: finite-horizon Riccati recursion for  sum_t e_t' Q e_t + u_t' R u_t,  with
  Q = (lam/2) P^-1, the precision of the preference N(0, P), P = r_target^2 I.
* **Free-energy LQR** (thesis Ch5, "A Gaussian free energy"): mirror descent on

      Gamma(pi) = sum_t E[u'Ru] + lam sum_t KL(mu_t || N(0, P)) + beta sum_t E KL(pi_t || pi_ref),

  one soft Riccati pass per step (``code/aif/gaussian_free_energy/runs.py``, generalised to
  2-D controls). The result is a linear-Gaussian policy u ~ N(-K_t e, Sigma_t). We execute it as
  the stochastic policy it is.

The env only lets the particle steer (fixed speed v0), so a heading loop turns the commanded
velocity u into the steering action:  a = clip(wrap(atan2(u) - phi) / (omega_max dt), -1, 1).
The linear model is exact only near the target, where the flow is linearised.

Usage:
    uv run python scripts/lqr_baselines.py --episodes 200 --outdir outputs/lqr
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from active_particle_rl import ActiveParticleEnv, EnvConfig
from active_particle_rl.flow_fields import make_flow
from active_particle_rl.rendering import draw_flow

SETTINGS = {
    "taylor_green": dict(label="Taylor-Green, 1.2 v0", flow_name="taylor_green", flow_ratio=1.2,
                         flow_kwargs={}),
    "experimental": dict(label="measured flow (time mean), 1.5 v0", flow_name="experimental",
                         flow_ratio=1.5, flow_kwargs={"frame": "mean"}),
    "experimental_tv": dict(label="measured flow (time-varying), 1.5 v0", flow_name="experimental",
                            flow_ratio=1.5, flow_kwargs={"time_varying": True, "frames_per_step": 3.0}),
}
CONTROLLERS = ["standard", "free_energy"]
CLABEL = {"standard": "standard LQR", "free_energy": "free-energy LQR (ours)"}
CCOLOR = {"standard": "#1f77b4", "free_energy": "#d81e2c"}


# ----------------------------------------------------------------------------- model
def linear_model(cfg: EnvConfig, target: np.ndarray, h: float = 1e-3):
    """Linearise the (time-mean) flow at the target: A, B, Sw and the feed-forward."""
    kw = dict(cfg.flow_kwargs)
    if kw.pop("time_varying", False):        # plan in the time-mean field
        kw.pop("frames_per_step", None)
        kw["frame"] = "mean"
    flow = make_flow(cfg.flow_name, L=cfg.L, strength=cfg.flow_ratio * cfg.v0, **kw)
    x, y = target
    u0 = np.array(flow.velocity(x, y), dtype=float)
    J = np.zeros((2, 2))
    for j, (dx, dy) in enumerate([(h, 0.0), (0.0, h)]):
        up = np.array(flow.velocity(x + dx, y + dy)); um = np.array(flow.velocity(x - dx, y - dy))
        J[:, j] = (up - um) / (2 * h)
    A = np.eye(2) + cfg.dt * J
    B = cfg.dt * np.eye(2)
    Sw = 2 * cfg.D_t * cfg.dt * np.eye(2)
    return A, B, Sw, -u0, J


def start_second_moment(cfg: EnvConfig, n: int = 4000, seed: int = 0) -> np.ndarray:
    env = ActiveParticleEnv(cfg)
    rng_seeds = np.random.default_rng(seed).integers(0, 2**31, n)
    E = []
    for s in rng_seeds:
        env.reset(seed=int(s))
        E.append(env.pos - env.target_pos)
    E = np.array(E)
    return E.T @ E / len(E)


# ----------------------------------------------------------------------------- planners
def standard_lqr(A, B, Q, R, T):
    """Finite-horizon LQR gains u_t = -K_t e_t, terminal cost Q."""
    S = Q.copy(); K = [None] * T
    for t in reversed(range(T)):
        K[t] = np.linalg.solve(R + B.T @ S @ B, B.T @ S @ A)
        S = Q + A.T @ S @ (A - B @ K[t])
    return K


class FreeEnergyLQR:
    """Mirror descent on the Gaussian free energy (Ch5), n-dim state, p-dim control."""

    def __init__(self, A, B, Sw, S0, R, P, lam, beta, Sref, T, state_entropy=True):
        self.state_entropy = state_entropy  # False: risk = quadratic part (lam/2) tr(P^-1 C) only
        self.n, self.p = B.shape
        self.G = np.hstack([A, B]); self.Sw, self.S0, self.R = Sw, S0, R
        self.P, self.Pi = P, np.linalg.inv(P)
        self.lam, self.beta, self.T = lam, beta, T
        self.Kref = np.zeros((self.p, self.n)); self.Sref = Sref

    def moments(self, K, Sg):
        C = [self.S0]
        for t in range(self.T):
            c, k = C[-1], K[t]
            X = np.block([[c, -c @ k.T], [-k @ c, k @ c @ k.T + Sg[t]]])
            C.append(self.G @ X @ self.G.T + self.Sw)
        return C

    def gamma(self, K, Sg):
        n, p = self.n, self.p; C = self.moments(K, Sg); v = 0.0
        Si = np.linalg.inv(self.Sref); ldref = np.linalg.slogdet(self.Sref)[1]
        for t in range(self.T):
            c, k = C[t], K[t]; Saa = k @ c @ k.T + Sg[t]; v += np.trace(self.R @ Saa)
            if self.beta > 0:
                dK = k - self.Kref
                v += self.beta * 0.5 * (np.trace(Si @ Sg[t]) - p + ldref
                                        - np.linalg.slogdet(Sg[t])[1] + np.trace(dK.T @ Si @ dK @ c))
        ldP = np.linalg.slogdet(self.P)[1]
        for t in range(1, self.T + 1):
            ent = np.linalg.slogdet(C[t])[1] if self.state_entropy else 0.0
            v += self.lam * 0.5 * (np.trace(self.Pi @ C[t]) - n + ldP - ent)
        return v

    def step(self, K, Sg, eta):
        n, p, G = self.n, self.p, self.G
        C = self.moments(K, Sg)
        Ms = [self.lam * 0.5 * (self.Pi - (np.linalg.inv(C[t]) if self.state_entropy else 0.0))
              for t in range(self.T + 1)]
        S = Ms[self.T].copy(); Kn = [None] * self.T; Sn = [None] * self.T; w = 1 / eta + self.beta
        for t in reversed(range(self.T)):
            H = np.zeros((n + p, n + p))
            if t > 0:
                H[:n, :n] = Ms[t]
            H[n:, n:] = self.R; H = H + G.T @ S @ G
            for k, sg, wj in [(K[t], Sg[t], 1 / eta), (self.Kref, self.Sref, self.beta)]:
                if wj > 0:
                    E = np.hstack([k, np.eye(p)]); H = H + wj * 0.5 * E.T @ np.linalg.inv(sg) @ E
            Haa, Has, Hss = H[n:, n:], H[n:, :n], H[:n, :n]
            if np.min(np.linalg.eigvalsh(Haa)) <= 0:
                return None
            Kn[t] = np.linalg.solve(Haa, Has); Sn[t] = w * np.linalg.inv(2 * Haa)
            Sn[t] = 0.5 * (Sn[t] + Sn[t].T)
            S = Hss - Has.T @ np.linalg.solve(Haa, Has)
        return Kn, Sn

    def solve(self, iters=4000, eta=None, tol=1e-10):
        K = [self.Kref.copy() for _ in range(self.T)]; Sg = [self.Sref.copy() for _ in range(self.T)]
        etas = [eta] if eta else [1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001]
        for e in etas:                        # largest step that stays stable
            Kc, Sc, hist, ok = K, Sg, [self.gamma(K, Sg)], True
            for _ in range(iters):
                out = self.step(Kc, Sc, e)
                if out is None:
                    ok = False; break
                Kc, Sc = out; hist.append(self.gamma(Kc, Sc))
                if not np.isfinite(hist[-1]) or hist[-1] > hist[-2] + 1e-9 * abs(hist[-2]):
                    ok = False; break
                if abs(hist[-2] - hist[-1]) < tol * abs(hist[-1]):
                    break
            if ok:
                return Kc, Sc, np.array(hist), e
        raise RuntimeError("mirror descent unstable for all step sizes")


# ----------------------------------------------------------------------------- rollouts
def heading_action(u, phi, cfg):
    target_phi = np.arctan2(u[1], u[0])
    d = (target_phi - phi + np.pi) % (2 * np.pi) - np.pi
    return np.clip(d / (cfg.omega_max * cfg.dt), -1.0, 1.0)


def rollout(env, gains, covs, u_ff, seed, rng):
    _, _ = env.reset(seed=seed)
    cfg = env.cfg; traj = [env.pos.copy()]; dist = [env._dist()]; T = len(gains)
    for t in range(cfg.max_steps):
        e = env.pos - env.target_pos; k = gains[min(t, T - 1)]
        u = u_ff - k @ e
        if covs is not None:
            u = u + rng.multivariate_normal(np.zeros(2), covs[min(t, T - 1)])
        _, _, term, trunc, info = env.step(np.array([heading_action(u, env.phi, cfg)]))
        traj.append(env.pos.copy()); dist.append(info["dist"])
        if term or trunc:
            break
    return dict(traj=np.array(traj), dist=np.array(dist), success=bool(info["is_success"]),
                steps=len(traj) - 1)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS))
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--r-scale", type=float, default=1.0,
                    help="R = r_scale * (lam/2) P^-1 (control cost on the swim velocity)")
    ap.add_argument("--outdir", default="outputs/lqr")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    results, plans = {}, {}
    for name in args.settings:
        s = SETTINGS[name]
        cfg = EnvConfig(flow_name=s["flow_name"], flow_ratio=s["flow_ratio"], flow_kwargs=s["flow_kwargs"])
        env = ActiveParticleEnv(cfg)
        target = env._default_target()
        A, B, Sw, u_ff, J = linear_model(cfg, target)
        S0 = start_second_moment(cfg, seed=args.seed)
        P = cfg.target_radius ** 2 * np.eye(2)
        Q = args.lam * 0.5 * np.linalg.inv(P)
        R = args.r_scale * Q                     # u and e share units per time; same scale
        Sref = cfg.v0 ** 2 * np.eye(2)
        T = cfg.max_steps

        K_std = standard_lqr(A, B, Q, R, T)
        fe = FreeEnergyLQR(A, B, Sw, S0, R, P, args.lam, args.beta, Sref, T)
        K_fe, S_fe, hist, eta = fe.solve()
        print(f"[{name}] J={np.round(J, 3).tolist()} u_ff={np.round(u_ff, 4).tolist()} "
              f"MD eta={eta} iters={len(hist) - 1} Gamma={hist[-1]:.4f} "
              f"|K_std0|={np.linalg.norm(K_std[0]):.3f} |K_fe0|={np.linalg.norm(K_fe[0]):.3f} "
              f"sd_fe0={np.sqrt(np.trace(S_fe[0]) / 2):.4f}", flush=True)
        plans[name] = dict(J=J.tolist(), u_ff=u_ff.tolist(), eta=eta, md_gamma=hist.tolist(),
                           K_std=[k.tolist() for k in K_std], K_fe=[k.tolist() for k in K_fe],
                           S_fe=[c.tolist() for c in S_fe])

        seeds = np.random.default_rng(args.seed + 1).integers(0, 2**31, args.episodes)
        results[name] = {}
        for c in CONTROLLERS:
            rng = np.random.default_rng(args.seed + 2)
            gains, covs = (K_std, None) if c == "standard" else (K_fe, S_fe)
            eps = [rollout(env, gains, covs, u_ff, int(sd), rng) for sd in seeds]
            results[name][c] = eps
            succ = np.mean([e["success"] for e in eps])
            st = [e["steps"] for e in eps if e["success"]]
            print(f"   {CLABEL[c]:26s} success={succ:.3f} median steps={np.median(st) if st else float('nan'):.0f}",
                  flush=True)

    # ------------------------------------------------------------------ summary json
    summ = {}
    for name, rc in results.items():
        summ[name] = {}
        for c, eps in rc.items():
            st = [e["steps"] for e in eps if e["success"]]
            summ[name][c] = dict(success_rate=float(np.mean([e["success"] for e in eps])),
                                 median_steps_success=float(np.median(st)) if st else None,
                                 mean_final_dist=float(np.mean([e["dist"][-1] for e in eps])))
    json.dump(dict(args=vars(args), summary=summ), open(f"{args.outdir}/summary.json", "w"), indent=2)
    json.dump(plans, open(f"{args.outdir}/plans.json", "w"))

    # ------------------------------------------------------------------ fig 1: trajectories
    names = list(results)
    fig, axes = plt.subplots(len(CONTROLLERS), len(names), figsize=(4.2 * len(names), 8.4), squeeze=False)
    for j, name in enumerate(names):
        s = SETTINGS[name]
        kw = dict(s["flow_kwargs"])
        if kw.pop("time_varying", False):
            kw.pop("frames_per_step", None); kw["frame"] = "mean"
        cfg = EnvConfig(flow_name=s["flow_name"], flow_ratio=s["flow_ratio"])
        flow = make_flow(s["flow_name"], L=cfg.L, strength=s["flow_ratio"] * cfg.v0, **kw)
        for i, c in enumerate(CONTROLLERS):
            ax = axes[i, j]; draw_flow(ax, flow, n_stream=80, density=1.0)
            for e in results[name][c][:30]:
                ax.plot(e["traj"][:, 0], e["traj"][:, 1], color="#ff5a5a" if e["success"] else "#ffd166",
                        lw=0.9, alpha=0.85)
                ax.plot(*e["traj"][0], "o", ms=2.5, color="white", mec="black", mew=0.3)
            ax.add_patch(plt.Circle((0.5, 0.5), cfg.target_radius, fill=False, ec="white", lw=1.5, ls="--"))
            sr = summ[name][c]["success_rate"]
            ax.set_title(f"{CLABEL[c]}\n{s['label']}  (success {sr:.0%})", fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("First 30 episodes. Red: reached target. Yellow: timed out.", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{args.outdir}/lqr_trajectories.png", dpi=150)
    fig.savefig(f"{args.outdir}/lqr_trajectories.pdf"); plt.close(fig)

    # ------------------------------------------------------------------ fig 2: success + time + distance
    fig, axes = plt.subplots(1, 2 + len(names), figsize=(4.0 * (2 + len(names)), 3.6))
    x = np.arange(len(names)); w = 0.38
    for k, c in enumerate(CONTROLLERS):
        sr = [summ[n][c]["success_rate"] for n in names]
        ms = [summ[n][c]["median_steps_success"] or np.nan for n in names]
        axes[0].bar(x + (k - 0.5) * w, sr, w, color=CCOLOR[c], label=CLABEL[c])
        axes[1].bar(x + (k - 0.5) * w, ms, w, color=CCOLOR[c])
    for ax, yl in zip(axes[:2], ["success rate", "median steps to target\n(successful episodes)"]):
        ax.set_xticks(x); ax.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=8); ax.set_ylabel(yl)
    axes[0].set_ylim(0, 1.05); axes[0].legend(fontsize=8, loc="lower left")
    for j, name in enumerate(names):
        ax = axes[2 + j]; Tm = EnvConfig().max_steps + 1
        for c in CONTROLLERS:
            D = np.full((len(results[name][c]), Tm), np.nan)
            for r, e in enumerate(results[name][c]):
                D[r, :len(e["dist"])] = e["dist"]; D[r, len(e["dist"]):] = e["dist"][-1]
            med = np.median(D, 0); lo, hi = np.percentile(D, [25, 75], 0); t = np.arange(Tm)
            ax.plot(t, med, color=CCOLOR[c], lw=1.6, label=CLABEL[c])
            ax.fill_between(t, lo, hi, color=CCOLOR[c], alpha=0.2)
        ax.axhline(EnvConfig().target_radius, color="k", ls=":", lw=1)
        ax.set_title(SETTINGS[name]["label"], fontsize=9); ax.set_xlabel("step"); ax.set_ylabel("distance to target")
    fig.tight_layout(); fig.savefig(f"{args.outdir}/lqr_performance.png", dpi=150)
    fig.savefig(f"{args.outdir}/lqr_performance.pdf"); plt.close(fig)

    # ------------------------------------------------------------------ fig 3: plans
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for name in names:
        pl = plans[name]
        Ks = np.array(pl["K_std"]); Kf = np.array(pl["K_fe"]); Sf = np.array(pl["S_fe"])
        axes[0].plot(np.linalg.norm(Ks, axis=(1, 2), ord=2), ls="--", label=f"standard, {name}")
        axes[0].plot(np.linalg.norm(Kf, axis=(1, 2), ord=2), label=f"free energy, {name}")
        axes[1].plot(np.sqrt(np.trace(Sf, axis1=1, axis2=2) / 2), label=name)
        g = np.array(pl["md_gamma"]); axes[2].semilogy(g - g.min() + 1e-12, label=f"{name} (eta={pl['eta']})")
    axes[0].set_title("feedback gain ||K_t||"); axes[0].set_xlabel("t"); axes[0].legend(fontsize=7)
    axes[1].set_title("free-energy policy std (velocity units)"); axes[1].set_xlabel("t"); axes[1].legend(fontsize=7)
    axes[2].set_title("mirror descent: Gamma_k - min"); axes[2].set_xlabel("iteration"); axes[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{args.outdir}/lqr_plans.png", dpi=150)
    fig.savefig(f"{args.outdir}/lqr_plans.pdf"); plt.close(fig)
    print(f"saved figures to {args.outdir}/")


if __name__ == "__main__":
    main()
