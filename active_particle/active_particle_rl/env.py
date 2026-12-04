"""Gymnasium environment: steering an active Brownian particle through a flow.

Physics
-------
We model an over-damped, self-propelled ("active Brownian") particle in two
dimensions -- the standard model for a micro-swimmer at low Reynolds number,
where inertia is negligible and Brownian noise is not.  The state is the
position ``(x, y)`` and the swimming orientation ``phi``.  In one time step
``dt`` the dynamics are the Euler-Maruyama discretisation of the Langevin
equations

    dx = ( v0 * cos(phi) + u_x(x, y) ) dt + sqrt(2 D_t) dW_x
    dy = ( v0 * sin(phi) + u_y(x, y) ) dt + sqrt(2 D_t) dW_y
    dphi = omega_max * a * dt            + sqrt(2 D_r) dW_phi

where

* ``v0``            -- constant self-propulsion speed,
* ``u = (u_x, u_y)``-- background flow velocity (see ``flow_fields.py``),
* ``D_t, D_r``      -- translational / rotational diffusion coefficients,
* ``a in [-1, 1]``  -- the **action**: a dimensionless steering command that the
                       policy sets each step; ``omega_max`` is the max turn rate,
* ``dW``            -- independent Wiener increments (Gaussian, variance ``dt``).

The particle can only *steer*; it cannot change its speed or directly cancel the
flow.  When the flow is stronger than ``v0`` (the interesting regime, and the one
in the paper), the particle is advected backwards unless it anticipates the flow
structure -- exactly what the policy must learn.

Embodiment / observation
-------------------------
Following the paper's "embodiment" idea, the agent is **not** told the flow.
Its observation is

    [ (x_target - x)/L, (y_target - y)/L,   # vector to target (domain units)
      cos(phi), sin(phi),                   # current heading
      v_meas_x / v_scale, v_meas_y / v_scale ]  # its own measured velocity

The measured velocity ``v_meas = (pos - pos_prev)/dt`` is the particle's *actual*
displacement rate, which already contains the advection by the flow plus noise.
The body therefore acts as an implicit flow sensor: the policy can infer the
local flow from the mismatch between where it pointed and where it actually went.

Task & reward
-------------
Reach a circular target region.  The reward is potential-based shaping on the
distance to the target plus a success bonus and a small per-step time penalty:

    r_t = progress_gain * (d_{t-1} - d_t) / (v0 * dt)   # +1 ~ one body-step closer
          - time_penalty
          (+ success_bonus  when the target is reached)

Boundaries are reflecting (the particle is clamped inside the domain), so the
only episode terminations are *success* (reached the target -> ``terminated``)
and *timeout* (``truncated`` after ``max_steps``).
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .flow_fields import make_flow, FlowField


@dataclass
class EnvConfig:
    """All tunable parameters of :class:`ActiveParticleEnv`.

    Defaults are chosen (in dimensionless units with domain size ``L = 1``) so
    that: a straight swim across the domain takes on the order of a couple
    hundred steps, rotational diffusion randomises the heading over a few
    seconds, and the peak flow speed is a multiple of the propulsion speed
    (set via ``flow_ratio``) as in the experiment.
    """

    # --- domain & flow -------------------------------------------------------
    L: float = 1.0                     #: square domain side length [0, L]^2
    flow_name: str = "taylor_green"    #: key into flow_fields.FLOW_FIELDS
    flow_ratio: float = 1.2            #: peak flow speed / propulsion speed v0
    # NB: flow_ratio ~1.2 is challenging-but-learnable for a small PPO agent.
    # Raising it to 2-4x reproduces the paper's hard "trapping" regime, where a
    # swimmer is often swept into the vortex cells (see outputs/*_hard_2x).
    # Extra flow-specific params, e.g. {"n_cells": 3} for taylor_green or
    # {"frame": "mean"} for the experimental flow. Empty -> each flow's defaults
    # (taylor_green already defaults to a 2x2 vortex array).
    flow_kwargs: dict = field(default_factory=dict)

    # --- particle dynamics ---------------------------------------------------
    v0: float = 0.08                   #: self-propulsion speed
    omega_max: float = 6.0             #: max steering rate [rad / time]
    D_t: float = 1.0e-4                #: translational diffusion coefficient
    D_r: float = 0.05                  #: rotational diffusion coefficient
    dt: float = 0.05                   #: integration time step

    # --- task ---------------------------------------------------------------
    target: Optional[tuple] = None     #: fixed target; ``None`` -> domain centre
    randomize_target: bool = False     #: sample a new target each episode
    target_radius: float = 0.05        #: success distance
    start_min_dist: float = 0.4        #: min start-target separation (domain units)
    max_steps: int = 400               #: episode truncation horizon

    # --- reward shaping ------------------------------------------------------
    progress_gain: float = 1.0         #: weight on distance-progress shaping
    time_penalty: float = 0.01         #: per-step penalty (encourages speed)
    success_bonus: float = 20.0        #: one-off reward for reaching the target

    seed: Optional[int] = None

    def to_dict(self) -> dict:
        return asdict(self)


class ActiveParticleEnv(gym.Env):
    """Steer an active Brownian particle to a target through a background flow.

    See the module docstring for the full physics and reward description.

    Parameters
    ----------
    config:
        An :class:`EnvConfig` (or ``None`` for defaults).
    render_mode:
        ``"rgb_array"`` returns frames from :meth:`render`; ``"human"`` opens a
        live matplotlib window.  ``None`` disables rendering.
    """

    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 20}

    def __init__(
        self,
        config: Optional[EnvConfig] = None,
        render_mode: Optional[str] = None,
    ):
        super().__init__()
        self.cfg = config or EnvConfig()
        self.render_mode = render_mode

        # Peak flow speed is expressed relative to the propulsion speed.
        strength = self.cfg.flow_ratio * self.cfg.v0
        self.flow: FlowField = make_flow(
            self.cfg.flow_name, L=self.cfg.L, strength=strength, **self.cfg.flow_kwargs
        )

        # Velocity scale used to normalise the observed velocity to ~[-1, 1].
        self._v_scale = self.cfg.v0 + self.flow.max_speed()

        # Action: a single steering command in [-1, 1].
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        # Observation: see module docstring (6-D, all ~O(1)).
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32
        )

        # Runtime state, populated in reset().
        self.pos = np.zeros(2, dtype=np.float64)
        self.pos_prev = np.zeros(2, dtype=np.float64)
        self.phi = 0.0
        self.target_pos = np.zeros(2, dtype=np.float64)
        self.t = 0
        self._prev_dist = 0.0
        self._traj: list[np.ndarray] = []      # for rendering
        self._renderer = None

        if self.cfg.seed is not None:
            self.reset(seed=self.cfg.seed)

    # ------------------------------------------------------------------ utils
    def _default_target(self) -> np.ndarray:
        if self.cfg.target is not None:
            return np.asarray(self.cfg.target, dtype=np.float64)
        return np.array([self.cfg.L / 2, self.cfg.L / 2], dtype=np.float64)

    def _sample_target(self) -> np.ndarray:
        if self.cfg.randomize_target:
            m = 0.1 * self.cfg.L
            return self.np_random.uniform(m, self.cfg.L - m, size=2)
        return self._default_target()

    def _sample_start(self, target: np.ndarray) -> np.ndarray:
        """Draw a start position at least ``start_min_dist`` from the target."""
        m = 0.05 * self.cfg.L
        p = target.copy()
        for _ in range(1000):
            p = self.np_random.uniform(m, self.cfg.L - m, size=2)
            if np.linalg.norm(p - target) >= self.cfg.start_min_dist * self.cfg.L:
                return p
        return p  # fall back to the last draw if the domain is too small

    def _get_obs(self) -> np.ndarray:
        v_meas = (self.pos - self.pos_prev) / self.cfg.dt
        to_target = (self.target_pos - self.pos) / self.cfg.L
        obs = np.array(
            [
                to_target[0],
                to_target[1],
                np.cos(self.phi),
                np.sin(self.phi),
                v_meas[0] / self._v_scale,
                v_meas[1] / self._v_scale,
            ],
            dtype=np.float32,
        )
        return obs

    def _dist(self) -> float:
        return float(np.linalg.norm(self.target_pos - self.pos))

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        # Reset the flow clock for time-varying flows (no-op otherwise).
        if hasattr(self.flow, "reset_time"):
            self.flow.reset_time(self.np_random)
        self.target_pos = self._sample_target()
        self.pos = self._sample_start(self.target_pos)
        self.pos_prev = self.pos.copy()
        # Random initial heading.
        self.phi = float(self.np_random.uniform(-np.pi, np.pi))
        self.t = 0
        self._prev_dist = self._dist()
        self._traj = [self.pos.copy()]
        obs = self._get_obs()
        info = {"target": self.target_pos.copy(), "dist": self._prev_dist}
        return obs, info

    def step(self, action: np.ndarray):
        cfg = self.cfg
        a = float(np.clip(np.asarray(action, dtype=np.float64).reshape(-1)[0], -1.0, 1.0))

        # --- integrate the Langevin dynamics (Euler-Maruyama) ---------------
        ux, uy = self.flow.velocity(self.pos[0], self.pos[1])
        drift = np.array([cfg.v0 * np.cos(self.phi) + ux,
                          cfg.v0 * np.sin(self.phi) + uy])
        noise_t = np.sqrt(2.0 * cfg.D_t * cfg.dt) * self.np_random.standard_normal(2)
        self.pos_prev = self.pos.copy()
        self.pos = self.pos + drift * cfg.dt + noise_t

        # Reflecting boundaries: clamp back into the domain.
        self.pos = np.clip(self.pos, 0.0, cfg.L)

        # Orientation update: commanded turn + rotational diffusion.
        noise_r = np.sqrt(2.0 * cfg.D_r * cfg.dt) * self.np_random.standard_normal()
        self.phi = self.phi + cfg.omega_max * a * cfg.dt + noise_r
        # Wrap heading to (-pi, pi].
        self.phi = (self.phi + np.pi) % (2 * np.pi) - np.pi

        # Advance the flow clock for time-varying flows (no-op otherwise), so the
        # next step sees the drifted field.
        if hasattr(self.flow, "advance"):
            self.flow.advance()

        self.t += 1
        self._traj.append(self.pos.copy())

        # --- reward ----------------------------------------------------------
        dist = self._dist()
        progress = (self._prev_dist - dist) / (cfg.v0 * cfg.dt)  # ~+1 per body-step
        reward = cfg.progress_gain * progress - cfg.time_penalty
        self._prev_dist = dist

        reached = dist <= cfg.target_radius
        terminated = bool(reached)
        truncated = bool(self.t >= cfg.max_steps)
        if reached:
            reward += cfg.success_bonus

        obs = self._get_obs()
        info = {
            "dist": dist,
            "is_success": reached,
            "flow_speed": float(self.flow.speed(self.pos[0], self.pos[1])),
            "target": self.target_pos.copy(),
        }
        if self.render_mode == "human":
            self.render()
        return obs, float(reward), terminated, truncated, info

    # ------------------------------------------------------------------ render
    def render(self):
        if self.render_mode is None:
            return None
        # Import lazily so the env has no hard matplotlib dependency at import.
        from .rendering import EnvRenderer

        if self._renderer is None:
            self._renderer = EnvRenderer(self, mode=self.render_mode)
        return self._renderer.draw(np.asarray(self._traj))

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


# Convenience factory so the env can be created from a plain dict (e.g. by a
# training script or a config file) and registered with Gymnasium.
def make_env(render_mode: Optional[str] = None, **cfg_kwargs) -> ActiveParticleEnv:
    """Build an :class:`ActiveParticleEnv` from keyword config overrides."""
    return ActiveParticleEnv(EnvConfig(**cfg_kwargs), render_mode=render_mode)


# Register with Gymnasium so ``gym.make("ActiveParticle-v0")`` works too.
try:
    gym.register(
        id="ActiveParticle-v0",
        entry_point="active_particle_rl.env:make_env",
        max_episode_steps=None,  # the env manages its own truncation
    )
except gym.error.Error:
    # Already registered (e.g. module re-imported); ignore.
    pass
