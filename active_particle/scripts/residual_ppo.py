"""Residual PPO on top of an LQR prior: classical control and RL in one KL-regularized objective.

The policy is  u = u_prior(e) + v0 * delta,  where u_prior is a linear controller planned in the
linearized flow (``lqr_baselines.py`` / ``lqr_robustness.py``) and delta in [-1, 1]^2 is a residual
velocity learned by PPO. The heading loop of ``lqr_baselines.heading_action`` turns u into the
env's steering action. A per-step penalty  residual_cost * |delta|^2  is the KL to the prior for a
Gaussian residual of fixed variance, so it plays the role of beta in the free energy of Ch5:
residual_cost -> infinity recovers the prior, residual_cost = 0 is unregularized RL around it.

Priors (stationary gains, matched costs, preference std = target radius / 3):
* ``none``         -- u_prior = 0: plain PPO in the same velocity action space (from-scratch baseline);
* ``standard``     -- standard LQR;
* ``free_energy``  -- free-energy LQR (state + policy entropy), thesis Ch5.

Training is on the nominal env. Evaluation is on the nominal env and under the misspecifications of
``lqr_robustness.py`` (flow scale, flow shift, target offset), for the trained residual policy and
for the prior alone.

Usage:
    uv run python scripts/residual_ppo.py --timesteps 500000 --seeds 0 1 2 --outdir outputs/residual_ppo
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from active_particle_rl import ActiveParticleEnv
from lqr_baselines import heading_action
from lqr_robustness import FLOWS, PerturbedFlow, env_config, plan

PRIORS = ["none", "standard", "free_energy"]
PLABEL = {"none": "PPO (no prior)", "standard": "residual PPO on standard LQR",
          "free_energy": "residual PPO on free-energy LQR (ours)"}
PCOLOR = {"none": "#2ca02c", "standard": "#1f77b4", "free_energy": "#d81e2c"}
EVALS = [("nominal", None, 0.0), ("flow_scale", "flow_scale", 2.0), ("flow_shift", "flow_shift", 0.1),
         ("target_offset", "target_offset", 0.1)]


class ResidualLQREnv(gym.Wrapper):
    """Residual-velocity action space around a fixed linear prior, with optional misspecification."""

    def __init__(self, env: ActiveParticleEnv, K, u_ff, residual_cost=0.1, misspec=None, level=0.0):
        super().__init__(env)
        self.K, self.u_ff = np.asarray(K), np.asarray(u_ff)
        self.residual_cost, self.misspec, self.level = residual_cost, misspec, level
        self.base_flow = env.flow
        self.nominal = env._default_target()
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(8,), dtype=np.float32)

    def _prior(self):
        e = self.env.pos - self.nominal               # the prior only knows the planned target
        return self.u_ff - self.K @ e

    def _obs(self, obs):
        # The agent sees the true target through the env observation, and the prior's command.
        return np.concatenate([obs, self._prior() / self.env.cfg.v0]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        env = self.env
        if self.misspec is not None:
            # Draw the perturbation direction from the env's RNG after seeding.
            env.flow = self.base_flow
        obs, info = env.reset(seed=seed, options=options)
        d = env.np_random.uniform(-np.pi, np.pi); d = np.array([np.cos(d), np.sin(d)])
        if self.misspec == "flow_scale":
            env.flow = PerturbedFlow(self.base_flow, scale=self.level)
        elif self.misspec == "flow_shift":
            env.flow = PerturbedFlow(self.base_flow, shift=self.level * d)
        elif self.misspec == "target_offset":
            env.target_pos = self.nominal + self.level * d
            env._prev_dist = env._dist()
            obs = env._get_obs()
        return self._obs(obs), info

    def step(self, action):
        env = self.env; cfg = env.cfg
        delta = np.clip(np.asarray(action, dtype=np.float64).reshape(2), -1.0, 1.0)
        u = self._prior() + cfg.v0 * delta
        obs, r, term, trunc, info = env.step(np.array([heading_action(u, env.phi, cfg)]))
        r -= self.residual_cost * float(delta @ delta)
        return self._obs(obs), r, term, trunc, info


def prior_gains(flow_key, args):
    p = plan(flow_key, args.lam, args.beta, args.r_cost, args.pref_frac)
    out = {}
    for c in ("standard", "free_energy"):
        K = p[c][0]; out[c] = K[len(K) // 2]
    out["none"] = np.zeros((2, 2))
    return out, p["u_ff"]


def make_env_fn(flow_key, K, u_ff, residual_cost, misspec=None, level=0.0):
    def _f():
        return ResidualLQREnv(ActiveParticleEnv(env_config(flow_key)), K, u_ff, residual_cost, misspec, level)
    return _f


def evaluate(policy_fn, flow_key, K, u_ff, episodes, seed):
    out = {}
    for name, misspec, level in EVALS:
        env = make_env_fn(flow_key, K, u_ff, 0.0, misspec, level)()
        succ, steps = [], []
        for i in range(episodes):
            obs, _ = env.reset(seed=seed + 10_000 + i)
            for t in range(env.env.cfg.max_steps):
                obs, _, term, trunc, info = env.step(policy_fn(obs))
                if term or trunc:
                    break
            succ.append(bool(info["is_success"])); steps.append(t + 1)
        st = [s for s, ok in zip(steps, succ) if ok]
        out[name] = dict(success_rate=float(np.mean(succ)), median_steps=float(np.median(st)) if st else None)
    return out


def train_one(job):
    flow_key, prior, seed, args = job
    import torch
    torch.set_num_threads(1)
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    gains, u_ff = prior_gains(flow_key, args)
    K = gains[prior]
    logdir = os.path.join(args.outdir, flow_key, prior, f"seed{seed}")
    done = os.path.join(logdir, "eval.json")
    if os.path.exists(done):                    # resume: keep finished runs
        print(f"[skip] {flow_key} {prior} seed {seed} (already done)", flush=True)
        return json.load(open(done))
    os.makedirs(logdir, exist_ok=True)
    import shutil
    shutil.rmtree(os.path.join(logdir, "monitor"), ignore_errors=True)   # drop partial logs
    venv = make_vec_env(make_env_fn(flow_key, K, u_ff, args.residual_cost), n_envs=args.n_envs, seed=seed,
                        monitor_dir=os.path.join(logdir, "monitor"),
                        monitor_kwargs={"info_keywords": ("is_success", "dist")})
    model = PPO("MlpPolicy", venv, learning_rate=3e-4, n_steps=1024, batch_size=1024, n_epochs=10,
                gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, seed=seed, verbose=0,
                policy_kwargs=dict(net_arch=[64, 64], log_std_init=args.log_std_init))
    # Prior alone (zero residual) before training.
    ev_prior = evaluate(lambda o: np.zeros(2), flow_key, K, u_ff, args.eval_episodes, seed)
    model.learn(total_timesteps=args.timesteps)
    model.save(os.path.join(logdir, "final_model.zip"))
    ev = evaluate(lambda o: model.predict(o, deterministic=True)[0], flow_key, K, u_ff, args.eval_episodes, seed)
    res = dict(flow=flow_key, prior=prior, seed=seed, eval=ev, eval_prior_only=ev_prior)
    json.dump(res, open(os.path.join(logdir, "eval.json"), "w"), indent=2)
    print(f"[done] {flow_key:13s} {prior:12s} seed {seed}  "
          + "  ".join(f"{k}={v['success_rate']:.2f}" for k, v in ev.items()), flush=True)
    return res


def learning_curves(outdir, flow_key, prior, seeds, grid):
    from stable_baselines3.common.monitor import load_results
    ys = []
    for s in seeds:
        df = load_results(os.path.join(outdir, flow_key, prior, f"seed{s}", "monitor"))
        t = np.cumsum(df["l"].to_numpy()); succ = df["is_success"].astype(float).to_numpy()
        w = max(1, min(100, len(succ) // 5)); sm = np.convolve(succ, np.ones(w) / w, mode="valid"); ts = t[w - 1:]
        ys.append(np.interp(grid, ts, sm, left=np.nan))
    return np.array(ys)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--timesteps", type=int, default=500_000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--flows", nargs="+", default=list(FLOWS))
    ap.add_argument("--priors", nargs="+", default=PRIORS)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--residual-cost", type=float, default=0.1, help="beta: penalty on |delta|^2 per step")
    ap.add_argument("--log-std-init", type=float, default=-1.0)
    ap.add_argument("--eval-episodes", type=int, default=100)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--r-cost", type=float, default=200.0)
    ap.add_argument("--pref-frac", type=float, default=1 / 3)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--outdir", default="outputs/residual_ppo")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.outdir, "args.json"), "w"), indent=2)

    jobs = [(fk, pr, s, args) for fk in args.flows for pr in args.priors for s in args.seeds]
    with ProcessPoolExecutor(args.workers) as ex:
        results = list(ex.map(train_one, jobs))
    json.dump(results, open(os.path.join(args.outdir, "results.json"), "w"), indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    grid = np.linspace(0, args.timesteps, 200)
    names = [e[0] for e in EVALS]
    fig, axs = plt.subplots(len(args.flows), 2, figsize=(12, 3.8 * len(args.flows)), squeeze=False,
                            gridspec_kw=dict(width_ratios=[1, 1.4]))
    for i, fk in enumerate(args.flows):
        ax = axs[i, 0]
        for pr in args.priors:
            Y = learning_curves(args.outdir, fk, pr, args.seeds, grid)
            m = np.nanmean(Y, 0)
            ax.plot(grid, m, color=PCOLOR[pr], label=PLABEL[pr])
            if len(args.seeds) > 1:
                ax.fill_between(grid, np.nanmin(Y, 0), np.nanmax(Y, 0), color=PCOLOR[pr], alpha=0.15)
        ax.set_ylim(-0.02, 1.02); ax.set_xlabel("environment steps"); ax.set_ylabel("training success rate")
        ax.set_title(f"{FLOWS[fk]['label']}: learning curves (mean, min-max over seeds)", fontsize=9)
        ax.legend(fontsize=7, loc="lower right")
        ax = axs[i, 1]; x = np.arange(len(names)); nb = len(args.priors) * 2; w = 0.8 / nb; k = 0
        for pr in args.priors:
            rs = [r for r in results if r["flow"] == fk and r["prior"] == pr]
            for which, hatch, alpha in [("eval_prior_only", "//", 0.45), ("eval", None, 1.0)]:
                if which == "eval_prior_only" and pr == "none":
                    continue
                v = np.array([[r[which][n]["success_rate"] for n in names] for r in rs])
                lab = (PLABEL[pr] if which == "eval" else f"{pr} prior alone")
                ax.bar(x + (k - nb / 2 + 0.5) * w, v.mean(0), w, yerr=v.std(0) if len(v) > 1 else None,
                       color=PCOLOR[pr], alpha=alpha, hatch=hatch, label=lab, capsize=2, edgecolor="white")
                k += 1
        ax.set_xticks(x); ax.set_xticklabels(["nominal", "flow x2", "flow shift 0.1", "target offset 0.1"],
                                             fontsize=8)
        ax.set_ylim(0, 1.05); ax.set_ylabel("success rate (deterministic, 100 episodes)")
        ax.set_title("after training: nominal and misspecified envs", fontsize=9)
        ax.legend(fontsize=6, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "residual_ppo.png"), dpi=150)
    fig.savefig(os.path.join(args.outdir, "residual_ppo.pdf"))
    print(f"saved {args.outdir}/residual_ppo.png")


if __name__ == "__main__":
    main()
