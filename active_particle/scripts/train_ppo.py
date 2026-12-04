"""Train a PPO agent to navigate the active-particle flow field.

Logging
-------
Everything a reviewer needs is logged in three places:

1. **stdout / CSV / TensorBoard** (via Stable-Baselines3's logger):
   * task performance -- ``rollout/ep_rew_mean``, ``rollout/ep_len_mean``,
     ``rollout/success_rate`` (fraction of episodes that reached the target),
     and periodic ``eval/mean_reward`` / ``eval/success_rate``;
   * PPO diagnostics -- ``train/policy_gradient_loss``, ``train/value_loss``,
     ``train/entropy_loss``, ``train/approx_kl``, ``train/clip_fraction``,
     ``train/explained_variance``, ``train/learning_rate``.
2. **A learning-curve PNG** written at the end from the Monitor logs.
3. **run_config.json** capturing the exact env + PPO hyper-parameters.

Example
-------
    uv run python scripts/train_ppo.py --timesteps 300000 --n-envs 8 \
        --logdir outputs/ppo_run

Then inspect live with:  ``uv run tensorboard --logdir outputs``
"""

from __future__ import annotations

import argparse
import json
import os
from collections import deque

import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure

from active_particle_rl.env import ActiveParticleEnv, EnvConfig

#: Available algorithms. "recurrent_ppo" (sb3-contrib) adds an LSTM so the policy
#: has memory -- the baseline for the time-varying-flow experiment (THEORY.md §4).
ALGOS = {"ppo": ("MlpPolicy", PPO)}
try:
    from sb3_contrib import RecurrentPPO
    ALGOS["recurrent_ppo"] = ("MlpLstmPolicy", RecurrentPPO)
except Exception:  # noqa: BLE001 -- sb3-contrib optional
    RecurrentPPO = None


# --------------------------------------------------------------------------- #
# Custom logging callback
# --------------------------------------------------------------------------- #
class TaskDiagnosticsCallback(BaseCallback):
    """Log task-level diagnostics that SB3 does not track out of the box.

    Specifically a rolling **success rate** and the **final distance to target**
    per finished episode, both averaged over a sliding window and pushed to the
    SB3 logger (so they show up in stdout, the CSV, and TensorBoard alongside the
    PPO losses).
    """

    def __init__(self, window: int = 100, verbose: int = 0):
        super().__init__(verbose)
        self.successes: deque = deque(maxlen=window)
        self.final_dists: deque = deque(maxlen=window)

    def _on_step(self) -> bool:
        # ``infos`` carries one dict per parallel env for this step.
        for info in self.locals.get("infos", []):
            if "episode" in info:  # episode just finished (added by Monitor)
                self.successes.append(float(info.get("is_success", 0.0)))
                self.final_dists.append(float(info.get("dist", np.nan)))
        if self.successes:
            self.logger.record("rollout/success_rate", float(np.mean(self.successes)))
            self.logger.record("rollout/final_dist_mean",
                              float(np.nanmean(self.final_dists)))
        return True


def make_train_env(cfg: EnvConfig):
    """Factory returning a raw env instance.

    ``make_vec_env`` wraps each env in a :class:`Monitor` itself; we pass the
    ``info_keywords`` through ``monitor_kwargs`` (below) so that ``is_success``
    and ``dist`` are copied from the final step's info into both the episode
    summary *and* the on-disk monitor CSVs (used for the learning-curve plot).
    """
    return lambda: ActiveParticleEnv(cfg)


#: Extra keys to record per-episode in the Monitor CSV / episode summary.
_MONITOR_KWARGS = {"info_keywords": ("is_success", "dist")}


def build_ppo(env, args, logdir):
    if args.algo not in ALGOS:
        raise ValueError(
            f"algo={args.algo!r} unavailable (have {sorted(ALGOS)}). "
            f"recurrent_ppo needs sb3-contrib installed."
        )
    policy, Algo = ALGOS[args.algo]
    # RecurrentPPO adds an LSTM (with its own hidden size); the MLP feature
    # extractor stays small so the two agents are comparable in capacity.
    if args.algo == "recurrent_ppo":
        policy_kwargs = dict(net_arch=[64], lstm_hidden_size=64,
                             enable_critic_lstm=True)
    else:
        policy_kwargs = dict(net_arch=[64, 64])

    model = Algo(
        policy=policy,
        env=env,
        learning_rate=args.lr,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_range=args.clip_range,
        ent_coef=args.ent_coef,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=policy_kwargs,
        seed=args.seed,
        verbose=1,
    )
    # Log to stdout + CSV + TensorBoard.
    new_logger = configure(logdir, ["stdout", "csv", "tensorboard"])
    model.set_logger(new_logger)
    return model


def plot_learning_curve(monitor_dir, out_path):
    """Read the Monitor CSVs and save a reward/success-rate learning curve."""
    import matplotlib.pyplot as plt
    from stable_baselines3.common.monitor import load_results
    from stable_baselines3.common.results_plotter import ts2xy

    try:
        results = load_results(monitor_dir)
    except Exception as e:  # noqa: BLE001
        print(f"[plot] could not load monitor results: {e}")
        return
    if len(results) == 0:
        print("[plot] no episodes recorded yet; skipping learning curve.")
        return

    x, y = ts2xy(results, "timesteps")

    def moving_avg(a, w):
        w = max(1, min(w, len(a)))
        return np.convolve(a, np.ones(w) / w, mode="valid")

    w = 50
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=130)
    axes[0].plot(x, y, color="#bbbbbb", lw=0.8, label="episode return")
    if len(y) >= 2:
        ys = moving_avg(y, w)
        axes[0].plot(x[len(x) - len(ys):], ys, color="#d81e2c", lw=2,
                     label=f"{w}-ep moving avg")
    axes[0].set_xlabel("timesteps")
    axes[0].set_ylabel("episode return")
    axes[0].set_title("Task return")
    axes[0].legend()

    # Success flag is stored as the ``is_success`` column by info_keywords.
    if "is_success" in results.columns:
        succ = results["is_success"].astype(float).to_numpy()
        ss = moving_avg(succ, w)
        axes[1].plot(x[len(x) - len(ss):], ss, color="#1f77b4", lw=2)
        axes[1].set_ylim(-0.02, 1.02)
    axes[1].set_xlabel("timesteps")
    axes[1].set_ylabel("success rate")
    axes[1].set_title(f"Success rate ({w}-ep moving avg)")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] saved learning curve to {out_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    # env
    p.add_argument("--flow", default="taylor_green")
    p.add_argument("--flow-ratio", type=float, default=1.2)
    p.add_argument("--randomize-target", action="store_true")
    p.add_argument("--max-steps", type=int, default=400)
    # time-varying flow (experimental flow only): advance frames during an episode
    p.add_argument("--time-varying", action="store_true",
                   help="experimental flow: drift through frames within an episode")
    p.add_argument("--frames-per-step", type=float, default=1.0,
                   help="time-varying flow: data frames advanced per env step "
                        "(larger -> faster variation -> smaller tau_flow)")
    # training
    p.add_argument("--algo", default="ppo", choices=sorted(ALGOS),
                   help="ppo (memoryless MLP) or recurrent_ppo (LSTM memory)")
    p.add_argument("--timesteps", type=int, default=300_000)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--logdir", default="outputs/ppo_run")
    # ppo hyper-parameters
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--n-steps", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--n-epochs", type=int, default=10)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-range", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--eval-freq", type=int, default=10_000)
    p.add_argument("--n-eval-episodes", type=int, default=20)
    args = p.parse_args()

    os.makedirs(args.logdir, exist_ok=True)
    monitor_dir = os.path.join(args.logdir, "monitor")
    os.makedirs(monitor_dir, exist_ok=True)

    flow_kwargs = {}
    if args.flow == "experimental" and args.time_varying:
        flow_kwargs = {"time_varying": True, "frames_per_step": args.frames_per_step}

    cfg = EnvConfig(
        flow_name=args.flow,
        flow_ratio=args.flow_ratio,
        flow_kwargs=flow_kwargs,
        randomize_target=args.randomize_target,
        max_steps=args.max_steps,
    )

    # Persist the exact configuration for reproducibility.
    run_config = {"env": cfg.to_dict(), "ppo": vars(args)}
    with open(os.path.join(args.logdir, "run_config.json"), "w") as f:
        json.dump(run_config, f, indent=2, default=str)

    # Vectorised training envs, each wrapped in a Monitor that writes CSVs.
    train_env = make_vec_env(
        make_train_env(cfg), n_envs=args.n_envs, seed=args.seed,
        monitor_dir=monitor_dir, monitor_kwargs=_MONITOR_KWARGS,
    )
    # A separate single env for periodic deterministic evaluation.
    eval_env = make_vec_env(make_train_env(cfg), n_envs=1, seed=args.seed + 999,
                            monitor_kwargs=_MONITOR_KWARGS)

    model = build_ppo(train_env, args, args.logdir)

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(args.logdir, "best_model"),
        log_path=os.path.join(args.logdir, "eval"),
        eval_freq=max(args.eval_freq // args.n_envs, 1),
        n_eval_episodes=args.n_eval_episodes,
        deterministic=True,
        render=False,
    )
    diag_cb = TaskDiagnosticsCallback(window=100)

    print(f"Training PPO for {args.timesteps} steps on flow={args.flow} "
          f"(ratio {args.flow_ratio}x), {args.n_envs} envs...")
    model.learn(total_timesteps=args.timesteps, callback=[eval_cb, diag_cb],
                progress_bar=True)

    model_path = os.path.join(args.logdir, "final_model.zip")
    model.save(model_path)
    print(f"Saved final model to {model_path}")

    plot_learning_curve(monitor_dir, os.path.join(args.logdir, "learning_curve.png"))
    print("Done. Inspect with: uv run tensorboard --logdir", args.logdir)


if __name__ == "__main__":
    main()
