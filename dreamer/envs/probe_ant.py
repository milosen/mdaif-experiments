"""PROBE's Masked Ant (Ashlag et al., "Probing in the Dark: Maximum State Entropy in POMDPs", ICLR 2026).

The environment is LatEnt's own, latent_md/official_md/PROBE/po_antv5.py (a copy of github.com/JonathanAshlag/LatEnt):
Gymnasium's Ant-v5 whose torso height, vertical velocity, the z component of the orientation quaternion and the
z angular velocity are masked whenever the torso is above `po_threshold` (0.75). The observation is qpos without
x, y and qvel: 27 dimensions. Only its file is loaded, as the PROBE package also imports its other tasks.

`task` (LatEnt's):
  escape: the ant starts tipped over at rest, and succeeds when its body points up (z axis of the torso > 0.8
          upward) with the torso between 0.5 and 1.0 high;
  jump:   success when the torso is above 3.0.
`reward`:
  none:   0, reward-free;
  sparse: 1 on success, and the episode ends there (as on the sparse Masked Pendulum).
`masked=False` observes the full state instead.

The true state and the task signal are passed as `log_` keys, which the encoder ignores and the trainer
averages per episode:
  log_state:  the unmasked observation, for the state-entropy metric;
  log_masked: 1 while the torso is above the masking threshold;
  log_task:   1 on success.
"""

import importlib.util
import os

import gymnasium as gym
import numpy as np

_ANT_FILE = os.path.join(os.path.dirname(__file__), "..", "..", "latent_md", "official_md", "PROBE", "po_antv5.py")


def _ant_env_class():
    spec = importlib.util.spec_from_file_location("probe_po_antv5", _ANT_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.AntEnv


class MaskedAnt(gym.Env):
    metadata = {}

    def __init__(self, reward="none", task="escape", masked=True, seed=0):
        assert reward in ("none", "sparse"), reward
        assert task in ("escape", "jump"), task
        self.reward = reward
        self.masked = masked
        self._env = _ant_env_class()(task=task)
        self._seed = seed
        self._dim = self._env.observation_space.shape[0]

    @property
    def observation_space(self):
        return gym.spaces.Dict(
            {
                "obs": gym.spaces.Box(-np.inf, np.inf, (self._dim,), dtype=np.float32),
                "log_state": gym.spaces.Box(-np.inf, np.inf, (self._dim,), dtype=np.float32),
                "log_masked": gym.spaces.Box(0.0, 1.0, (1,), dtype=np.float32),
                "log_task": gym.spaces.Box(0.0, 1.0, (1,), dtype=np.float32),
            }
        )

    @property
    def action_space(self):
        space = self._env.action_space
        return gym.spaces.Box(space.low, space.high, space.shape, dtype=np.float32)

    def step(self, action):
        assert np.isfinite(action).all(), action
        obs, success, _, _, info = self._env.step(np.asarray(action, dtype=np.float64))
        out = self._obs(obs, info["state"], success, is_first=False)
        if self.reward == "sparse" and success:
            out["is_terminal"] = out["is_last"] = True
            return out, 1.0, True, {}
        return out, 0.0, False, {}

    def reset(self, **kwargs):
        # the escape start is fixed; the seed only matters for the jump task's reset noise (0 by default)
        obs, info = self._env.reset(seed=self._seed)
        self._seed = None
        return self._obs(obs, info["state"], 0.0, is_first=True)

    def _obs(self, obs, state, success, is_first):
        return {
            "obs": (obs if self.masked else state).astype(np.float32),
            "log_state": state.astype(np.float32),
            "log_masked": float(self._env.data.qpos[2] > self._env.po_threshold),
            "log_task": float(success),
            "is_first": is_first,
            "is_last": False,
            "is_terminal": False,
        }
