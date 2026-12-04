"""PROBE tasks (Ashlag et al., "Probing in the Dark: Maximum State Entropy in POMDPs", ICLR 2026).

Masked Pendulum, reimplemented from the paper (Appx. C.1) and its code (github.com/JonathanAshlag/LatEnt,
PROBE/po_pendulum.py): Gymnasium's pendulum dynamics, started at the bottom at rest, torque capped at 0.75
(the code's default; the paper says 0.9). The observation is (cos θ, sin θ) in the lower half (cos θ < 0)
and (0, 0) in the upper half; the angular velocity is never observed. 200 steps per episode.

`reward` (sanity checks of reward maximization; pretraining uses none):
  none:   0, reward-free;
  dense:  Gymnasium's pendulum reward -(θ^2 + 0.1 θdot^2 + 0.001 u^2), θ normalized to [-π, π);
  sparse: the paper's Balance task, 1 when cos θ > 0.85, and the episode ends there (as LatEnt's
          fine-tuning env does).
`masked=False` observes the full state (cos θ, sin θ, θdot) instead.

The true state and the task signal are passed as `log_` keys, which the encoder ignores and the trainer
averages per episode:
  log_state: (cos θ, sin θ, θdot), for the state-entropy metric;
  log_upper: 1 in the masked upper half;
  log_task:  1 when cos θ > 0.85, the reward of the paper's Balance task. LatEnt's step tests the angle
             before integrating, this one after: the same signal one step later.
"""

import gymnasium as gym
import numpy as np


class MaskedPendulum(gym.Env):
    metadata = {}

    def __init__(self, reward="none", masked=True, max_torque=0.75, task_threshold=0.85, seed=0):
        assert reward in ("none", "dense", "sparse"), reward
        self.reward = reward
        self.masked = masked
        self.max_speed = 8.0
        self.max_torque = max_torque
        self.dt = 0.05
        self.g = 10.0
        self.m = 1.0
        self.l = 1.0
        self.task_threshold = task_threshold
        self.state = None
        self.reward_range = [-np.inf, np.inf]
        del seed  # the start state and the dynamics are deterministic

    @property
    def observation_space(self):
        return gym.spaces.Dict(
            {
                "obs": gym.spaces.Box(-np.inf, np.inf, (2 if self.masked else 3,), dtype=np.float32),
                "log_state": gym.spaces.Box(-np.inf, np.inf, (3,), dtype=np.float32),
                "log_upper": gym.spaces.Box(0.0, 1.0, (1,), dtype=np.float32),
                "log_task": gym.spaces.Box(0.0, 1.0, (1,), dtype=np.float32),
            }
        )

    @property
    def action_space(self):
        return gym.spaces.Box(-self.max_torque, self.max_torque, (1,), dtype=np.float32)

    def step(self, action):
        assert np.isfinite(action).all(), action
        th, thdot = self.state
        u = float(np.clip(action, -self.max_torque, self.max_torque)[0])
        cost = ((th + np.pi) % (2 * np.pi) - np.pi) ** 2 + 0.1 * thdot**2 + 0.001 * u**2  # of the pre-step state
        thdot = thdot + (3 * self.g / (2 * self.l) * np.sin(th) + 3.0 / (self.m * self.l**2) * u) * self.dt
        thdot = np.clip(thdot, -self.max_speed, self.max_speed)
        th = th + thdot * self.dt
        self.state = np.array([th, thdot])
        obs = self._obs(is_first=False)
        if self.reward == "dense":
            return obs, -cost, False, {}
        if self.reward == "sparse" and obs["log_task"]:
            obs["is_terminal"] = obs["is_last"] = True
            return obs, 1.0, True, {}
        return obs, 0.0, False, {}

    def reset(self, **kwargs):
        self.state = np.array([np.pi, 0.0])  # bottom, at rest
        return self._obs(is_first=True)

    def _obs(self, is_first):
        th, thdot = self.state
        state = np.array([np.cos(th), np.sin(th), thdot], dtype=np.float32)
        upper = state[0] >= 0
        return {
            "obs": state if not self.masked else np.zeros(2, np.float32) if upper else state[:2],
            "log_state": state,
            "log_upper": float(upper),
            "log_task": float(state[0] > self.task_threshold),
            "is_first": is_first,
            "is_last": False,
            "is_terminal": False,
        }
