"""Sanity checks for the active-particle environment.

Run with ``uv run pytest`` (or ``uv run python tests/test_env.py`` for a quick
smoke test without pytest installed).
"""

from __future__ import annotations

import numpy as np

from active_particle_rl import ActiveParticleEnv, EnvConfig
from active_particle_rl.flow_fields import make_flow, FLOW_FIELDS


# Analytic (closed-form) fields only; the experimental field is measured data
# and is not exactly divergence-free.
ANALYTIC_FLOWS = ["taylor_green", "double_gyre", "rankine_vortex"]


def test_flow_fields_are_incompressible():
    """Divergence of each analytic field should be ~0 (finite-difference)."""
    for name in ANALYTIC_FLOWS:
        flow = make_flow(name, L=1.0, strength=1.0)
        h = 1e-4
        x = np.array([0.31, 0.62, 0.5])
        y = np.array([0.44, 0.27, 0.5])
        uxp, _ = flow.velocity(x + h, y)
        uxm, _ = flow.velocity(x - h, y)
        _, uyp = flow.velocity(x, y + h)
        _, uym = flow.velocity(x, y - h)
        div = (uxp - uxm) / (2 * h) + (uyp - uym) / (2 * h)
        assert np.all(np.abs(div) < 1e-2), f"{name} not divergence-free: {div}"


def test_experimental_flow_loads_and_scales():
    """The paper's measured flow loads, rescales to `strength`, and integrates.

    Skipped automatically if the RL-Flowfield/flow_data files are not present.
    """
    import os
    from active_particle_rl.flow_fields import _default_flow_data_dir

    if not os.path.exists(os.path.join(_default_flow_data_dir(),
                                       "spline_1_u_list_new.txt")):
        print("[skip] experimental flow data not found")
        return

    flow = make_flow("experimental", L=1.0, strength=0.16, frame="mean")
    assert abs(flow.max_speed() - 0.16) < 1e-2       # rescaled to target peak
    # Scalar and vectorised calls agree in shape.
    ux, uy = flow.velocity(0.5, 0.5)
    assert np.isscalar(ux) and np.isscalar(uy)
    g = np.linspace(0, 1, 7)
    X, Y = np.meshgrid(g, g)
    UX, UY = flow.velocity(X, Y)
    assert UX.shape == (7, 7)

    env = ActiveParticleEnv(EnvConfig(flow_name="experimental", flow_ratio=1.5,
                                      flow_kwargs={"frame": "mean"}))
    obs, _ = env.reset(seed=0)
    for _ in range(30):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        if term or trunc:
            break
    assert env.observation_space.contains(obs)


def test_time_varying_flow_changes_and_advances():
    """Time-varying experimental flow drifts across steps and the env drives it.

    Skipped if the flow data is absent.
    """
    import os
    from active_particle_rl.flow_fields import _default_flow_data_dir, make_flow

    if not os.path.exists(os.path.join(_default_flow_data_dir(),
                                       "spline_1_u_list_new.txt")):
        print("[skip] experimental flow data not found")
        return

    flow = make_flow("experimental", L=1.0, strength=0.16,
                     time_varying=True, frames_per_step=5.0)
    flow.reset_time(np.random.default_rng(0))
    v_before = np.array(flow.velocity(0.5, 0.5))
    for _ in range(5):
        flow.advance()
    v_after = np.array(flow.velocity(0.5, 0.5))
    assert not np.allclose(v_before, v_after), "flow did not change over time"

    # The env must advance the flow clock as it steps.
    env = ActiveParticleEnv(EnvConfig(flow_name="experimental", flow_ratio=1.5,
                                      flow_kwargs={"time_varying": True,
                                                   "frames_per_step": 3.0}))
    env.reset(seed=0)
    t0 = env.flow._t
    for _ in range(10):
        env.step(env.action_space.sample())
    assert env.flow._t != t0, "env did not advance the flow clock"


def test_env_api_and_shapes():
    env = ActiveParticleEnv(EnvConfig(seed=0))
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert obs.shape == (6,)
    a = env.action_space.sample()
    obs, r, term, trunc, info = env.step(a)
    assert env.observation_space.contains(obs)
    assert isinstance(r, float)
    assert "is_success" in info and "dist" in info


def test_reproducibility():
    """Same seed -> identical trajectory."""
    def rollout(seed):
        env = ActiveParticleEnv(EnvConfig())
        env.reset(seed=seed)
        out = []
        for _ in range(20):
            o, r, term, trunc, _ = env.step(np.array([0.5], dtype=np.float32))
            out.append((o.copy(), r))
            if term or trunc:
                break
        return out

    a, b = rollout(123), rollout(123)
    for (oa, ra), (ob, rb) in zip(a, b):
        assert np.allclose(oa, ob) and ra == rb


def test_success_is_reachable_with_a_greedy_policy():
    """A hand-coded "swim toward the target" policy should sometimes succeed.

    With no flow at all it should essentially always succeed, confirming the
    reward/termination wiring is correct.
    """
    cfg = EnvConfig(flow_ratio=0.0, max_steps=400, seed=1)
    env = ActiveParticleEnv(cfg)
    successes = 0
    trials = 10
    for k in range(trials):
        obs, info = env.reset(seed=k)
        for _ in range(cfg.max_steps):
            # Steer toward the target using the observed relative vector.
            dx, dy = obs[0], obs[1]
            desired = np.arctan2(dy, dx)
            # Proportional turn on the heading error.
            phi = np.arctan2(obs[3], obs[2])
            err = (desired - phi + np.pi) % (2 * np.pi) - np.pi
            a = np.clip(err / 0.3, -1, 1)
            obs, r, term, trunc, info = env.step(np.array([a], dtype=np.float32))
            if term:
                successes += 1
                break
            if trunc:
                break
    assert successes >= 8, f"greedy policy only reached target {successes}/{trials} times"


if __name__ == "__main__":
    test_flow_fields_are_incompressible()
    test_experimental_flow_loads_and_scales()
    test_time_varying_flow_changes_and_advances()
    test_env_api_and_shapes()
    test_reproducibility()
    test_success_is_reachable_with_a_greedy_policy()
    print("All smoke tests passed.")
