"""Evaluate a trained PPO agent and render paper-style rollouts.

Produces:
* a printed summary (success rate, mean return, mean steps-to-target);
* a multi-trajectory static figure overlaying several rollouts on the flow;
* an mp4/gif animation of a single representative rollout.

Example
-------
    uv run python scripts/evaluate.py --model outputs/ppo_run/best_model/best_model.zip \
        --episodes 20 --video outputs/rollout.mp4 --fig outputs/rollouts.png
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from stable_baselines3 import PPO


def _run_config(model_path: str) -> dict:
    """Load the run_config.json that sits next to a saved model."""
    run_dir = os.path.dirname(os.path.dirname(model_path)) \
        if "best_model" in model_path else os.path.dirname(model_path)
    cfg_path = os.path.join(run_dir, "run_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            return json.load(f)
    return {}


from active_particle_rl.env import ActiveParticleEnv, EnvConfig
from active_particle_rl.rendering import (
    draw_flow, _draw_trajectory, _draw_particle_and_target, animate_trajectory,
)


def load_cfg(model_path: str, overrides: dict) -> EnvConfig:
    """Rebuild the training EnvConfig from run_config.json next to the model."""
    kwargs = _run_config(model_path).get("env", {})
    # ``target`` may come back as a list; EnvConfig accepts tuple/None.
    if isinstance(kwargs.get("target"), list):
        kwargs["target"] = tuple(kwargs["target"])
    kwargs = dict(kwargs)
    kwargs.update(overrides)
    return EnvConfig(**kwargs)


def load_model(model_path: str):
    """Load the saved model with the correct algorithm class (PPO/RecurrentPPO)."""
    algo = _run_config(model_path).get("ppo", {}).get("algo", "ppo")
    if algo == "recurrent_ppo":
        from sb3_contrib import RecurrentPPO
        return RecurrentPPO.load(model_path), algo
    return PPO.load(model_path), algo


def rollout(model, env, seed, deterministic=True):
    """Run one episode; return (trajectory[T,2], target, return, success, steps).

    Threads the recurrent policy's hidden state via the standard
    ``state`` / ``episode_start`` predict arguments. These are accepted by every
    SB3 policy (plain PPO simply returns ``state=None``), so the same loop works
    for the memoryless and the LSTM agent.
    """
    obs, info = env.reset(seed=seed)
    traj = [env.pos.copy()]
    total_r, done = 0.0, False
    steps = 0
    lstm_state = None
    episode_start = np.ones((1,), dtype=bool)
    while not done:
        action, lstm_state = model.predict(
            obs, state=lstm_state, episode_start=episode_start,
            deterministic=deterministic)
        obs, r, term, trunc, info = env.step(action)
        episode_start = np.array([term or trunc])
        traj.append(env.pos.copy())
        total_r += r
        steps += 1
        done = term or trunc
    return np.asarray(traj), env.target_pos.copy(), total_r, bool(info["is_success"]), steps


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--video", default="outputs/rollout.mp4")
    p.add_argument("--fig", default="outputs/rollouts.png")
    p.add_argument("--stochastic", action="store_true",
                   help="sample actions instead of using the deterministic mean")
    args = p.parse_args()

    cfg = load_cfg(args.model, overrides={})
    env = ActiveParticleEnv(cfg)
    model, algo = load_model(args.model)

    returns, successes, steps_to_target = [], [], []
    trajs = []
    for k in range(args.episodes):
        traj, target, ret, succ, steps = rollout(
            model, env, seed=args.seed + k, deterministic=not args.stochastic)
        returns.append(ret)
        successes.append(succ)
        if succ:
            steps_to_target.append(steps)
        trajs.append((traj, target, succ))

    sr = float(np.mean(successes))
    print("=" * 56)
    tv = cfg.flow_kwargs.get("time_varying", False)
    print(f"Evaluation over {args.episodes} episodes (algo={algo}, "
          f"flow={cfg.flow_name}, ratio={cfg.flow_ratio}x"
          f"{', time-varying' if tv else ''}):")
    print(f"  success rate      : {sr:.1%}")
    print(f"  mean return       : {np.mean(returns):.2f} +/- {np.std(returns):.2f}")
    if steps_to_target:
        print(f"  mean steps to goal: {np.mean(steps_to_target):.1f} "
              f"(successful episodes only)")
    print("=" * 56)

    # --- multi-rollout overlay figure -----------------------------------------
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5.5), dpi=140)
    draw_flow(ax, env.flow)
    for traj, target, succ in trajs:
        _draw_trajectory(ax, traj)
    # Draw target once (targets coincide unless randomize_target).
    _draw_particle_and_target(ax, trajs[0][0][-1], None, trajs[0][1],
                              cfg.target_radius, cfg.L)
    ax.set_title(f"PPO rollouts | success {sr:.0%} | flow {cfg.flow_ratio:.1f}x v0")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.fig) or ".", exist_ok=True)
    fig.savefig(args.fig, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved rollout overlay figure to {args.fig}")

    # --- animation of a representative (successful if possible) rollout --------
    chosen = next((t for t in trajs if t[2]), trajs[0])
    os.makedirs(os.path.dirname(args.video) or ".", exist_ok=True)
    animate_trajectory(env.flow, chosen[0], chosen[1], cfg.target_radius,
                       cfg.v0, args.video, fps=env.metadata["render_fps"])
    print(f"Saved rollout animation to {args.video}")


if __name__ == "__main__":
    main()
