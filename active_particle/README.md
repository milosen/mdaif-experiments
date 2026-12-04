# Active-Particle Flow-Field Navigation (RL)

A **stochastic active-particle** simulation packaged as a
[Gymnasium](https://gymnasium.farama.org/) environment, plus a **PPO** agent that
learns to steer the particle to a target through a strong background flow — with
paper-style rendering and thorough logging.

The environment is inspired by

> D. Paul, F. Cichos, *et al.*, **"Physical Embodiment Enables Information
> Processing Beyond Explicit Flow Sensing in Active Matter"**, *Science Advances*
> (2026). [doi:10.1126/sciadv.aec0783](https://www.science.org/doi/full/10.1126/sciadv.aec0783)

in which micrometre-sized self-thermophoretic swimmers learn to navigate
*laser-induced* flows several times stronger than their own propulsion — **without
directly sensing the flow**. Their own body motion acts as the sensor
("embodiment"). This project reproduces that spirit as a compact, well-documented
RL benchmark.

![Flow field](outputs/flow_taylor_green.png)

---

## The model

An over-damped, self-propelled **active Brownian particle** in 2-D. State =
position `(x, y)` and swimming orientation `phi`. One Euler–Maruyama step of the
Langevin dynamics:

```
dx   = ( v0·cos(phi) + u_x(x,y) )·dt + sqrt(2·D_t)·dW_x
dy   = ( v0·sin(phi) + u_y(x,y) )·dt + sqrt(2·D_t)·dW_y
dphi =   omega_max·a·dt              + sqrt(2·D_r)·dW_phi
```

| Symbol | Meaning | Default |
|---|---|---|
| `v0` | self-propulsion speed | `0.08` |
| `u(x,y)` | background flow (see below) | peak `= flow_ratio·v0` |
| `D_t`, `D_r` | translational / rotational diffusion | `1e-4`, `0.05` |
| `omega_max` | max steering rate | `6.0 rad/s` |
| `a ∈ [-1,1]` | **action** — the steering command | — |
| `dt` | integration step | `0.05` |

The particle can only **steer** — it cannot change speed or cancel the flow
directly. When the flow exceeds `v0` (default `flow_ratio = 2`, the paper reaches
~4), a straight-line policy gets swept away; the agent must learn to exploit the
flow structure.

### Flow fields (`active_particle_rl/flow_fields.py`)

All analytic and divergence-free (incompressible):

- **`taylor_green`** *(default)* — a checkerboard of counter-rotating vortices;
  vortex cores and cell boundaries "trap" a weak swimmer.
- **`double_gyre`** — two large counter-rotating gyres (classic transport barrier).
- **`rankine_vortex`** — a single laser-swirl-like vortex.
- **`experimental`** — the paper's **measured** laser-induced flow, loaded from
  `RL-Flowfield/flow_data/` (399 frames of a 95×95 grid, time-averaged to a
  steady field and rescaled so its peak speed = `flow_ratio·v0`). This lets the
  swimmer navigate the *real* velocity field rather than an analytic proxy. See
  ["Relationship to the original code"](#relationship-to-diptabrata-pauls-original-code).

  ![Experimental flow](outputs/flow_experimental.png)

### Observation — "embodied", no explicit flow input (6-D)

```
[ (x_target-x)/L, (y_target-y)/L,   # vector to the target
  cos(phi), sin(phi),               # current heading
  v_meas_x/v_scale, v_meas_y/v_scale ]  # the particle's OWN measured velocity
```

The measured velocity `v_meas = (pos − pos_prev)/dt` already contains advection by
the flow, so the policy can infer the local flow from the mismatch between where it
pointed and where it actually went — the body is the sensor.

### Reward

Potential-based distance shaping + a success bonus − a small time penalty:

```
r_t = progress_gain·(d_{t-1} − d_t)/(v0·dt)  − time_penalty  (+ success_bonus if reached)
```

Boundaries are reflecting; episodes end on **success** (`terminated`) or
**timeout** (`truncated`, `max_steps=300`).

---

## Install

Uses [`uv`](https://docs.astral.sh/uv/). From this folder:

```bash
uv sync          # create the venv and install deps (incl. this package, editable)
uv run python tests/test_env.py   # smoke tests
```

## Quick start

```bash
# 1. Visualise a flow field
uv run python scripts/plot_flow.py --flow taylor_green --ratio 1.2 \
    --out outputs/flow_taylor_green.png

# 2. Train PPO (~2.5 min on CPU; logs to stdout + CSV + TensorBoard)
uv run python scripts/train_ppo.py --timesteps 1200000 --n-envs 8 \
    --logdir outputs/ppo_run

# 3. Watch the metrics live
uv run tensorboard --logdir outputs

# 4. Evaluate + render rollouts (static overlay + animation)
uv run python scripts/evaluate.py \
    --model outputs/ppo_run/best_model/best_model.zip \
    --episodes 40 --fig outputs/rollouts.png --video outputs/rollout.mp4
```

**Result** (default `taylor_green`, `flow_ratio = 1.2`, seed 0): the success
rate climbs from ~0 to ~95% over ~1.2M steps and deterministic evaluation
reaches **~97% success** (mean ~167 steps to the target). Training takes about
2.5 minutes on a laptop CPU (~7–20k env-steps/s).

### Use the env directly

```python
import gymnasium as gym
import active_particle_rl                      # registers "ActiveParticle-v0"
from active_particle_rl import ActiveParticleEnv, EnvConfig

env = ActiveParticleEnv(EnvConfig(flow_name="double_gyre", flow_ratio=3.0))
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

---

## Logging & diagnostics

Training logs to **stdout**, a **CSV** (`outputs/ppo_run/progress.csv`) and
**TensorBoard** (`outputs/ppo_run/*.tfevents*`):

- **Task performance** — `rollout/ep_rew_mean`, `rollout/ep_len_mean`,
  `rollout/success_rate`, `rollout/final_dist_mean`, and periodic
  `eval/mean_reward`, `eval/success_rate` (deterministic eval every `--eval-freq`).
- **PPO diagnostics** — `train/policy_gradient_loss`, `train/value_loss`,
  `train/entropy_loss`, `train/approx_kl`, `train/clip_fraction`,
  `train/explained_variance`, `train/learning_rate`, `train/std`.

Artifacts written to `--logdir`: `run_config.json` (exact env + hyper-parameters),
`final_model.zip`, `best_model/`, `learning_curve.png`, `monitor/` (per-episode
CSVs).

Learning curve (task return + success rate) and evaluation rollouts:

![Learning curve](outputs/learning_curve.png)
![PPO rollouts](outputs/rollouts.png)

### The hard "trapping" regime (`flow_ratio = 2×`)

At `--flow-ratio 2.0` the flow is twice the propulsion speed. A small PPO agent
(and, per the paper, a naive swimmer) is frequently **swept into the vortex
cells and trapped**, orbiting instead of crossing the high-speed separatrices —
success drops to ~10%. This is the difficulty the reference paper tackles with
its embodied swimmers, and it is reproduced here:

![Trapping at 2x flow](outputs/rollouts_hard_2x.png)

---

## Layout

```
active_particle_rl/
  flow_fields.py   # analytic incompressible flows (+ registry/factory)
  env.py           # ActiveParticleEnv (Gymnasium) + EnvConfig
  rendering.py     # paper-style flow map, trajectory trails, animation
scripts/
  plot_flow.py     # static flow-field figure
  train_ppo.py     # PPO training with full logging
  evaluate.py      # rollout metrics, overlay figure, animation
tests/
  test_env.py      # incompressibility, Gym API, reproducibility, reachability
```

## Theory

[`docs/THEORY.md`](docs/THEORY.md) frames the task as inference: **control-as-inference**
(optimality-conditioned graphical model → max-ent RL, which PPO approximates) and
**active inference** (expected free energy = pragmatic + epistemic value), and
extends both to a **time-varying flow** (flow as a slow hidden latent, joint
state–flow filtering, and when a memoryless policy must become recurrent).

[`docs/RESIDUAL_RL.md`](docs/RESIDUAL_RL.md) compares standard and free-energy LQR priors for
residual PPO (`scripts/lqr_baselines.py`, `scripts/lqr_robustness.py`, `scripts/residual_ppo.py`).
The lesson: a softer prior leaves room for learning, and what the residual learns transfers when the
target moves.

## Relationship to Diptabrata Paul's original code

The companion code for the paper lives in `RL-Flowfield/` (author: Diptabrata
Paul). We reuse its **task** and **embodiment principle** but model different
physics. The most important structural fact:

> **Paul's simulation environment does not simulate the flow at all.** A step is
> just `position += action_delta·step_size + Gaussian_noise`
> ([`environment.py:120`](RL-Flowfield/acrl_ppo/environment.py)). The flow is
> *physical* — it exists only in the real laser/LabVIEW experiment — and the flow
> field in the paper is **reconstructed post-hoc** in `analysis.ipynb` §7 by
> binning the particle's measured displacements per action. The
> `flow_data/spline_*` files are experimental measurements, not a sim input.

| Aspect | Paul (original) | This project |
|---|---|---|
| Flow in simulation | none (physical only; reconstructed in analysis) | analytic **or** the loaded `experimental` field |
| State / observation | 3-D `[x, y, dist_change]` | 6-D `[Δx_tgt, Δy_tgt, cosφ, sinφ, v_meas_x, v_meas_y]` |
| Action | 5 discrete (up/down/left/right/no-op) | 1-D continuous heading steer |
| Particle model | controlled walker (displacement + noise) | over-damped **active Brownian particle** (v₀, heading, rot. diffusion) |
| Reward | tiers: +10 capture / +1 approach / −2 retreat / 0 | potential shaping + capture bonus − time penalty |
| Boundary | out-of-bounds → terminate | reflecting clamp |
| PPO | custom PyTorch, discrete, γ≈0.5–0.9, ~200 episodes | Stable-Baselines3, continuous, γ=0.99 |
| Units | normalized [0,1]; mpp=0.075 µm/px, dt=0.168 s | dimensionless (L=1) |

**Embodiment** is preserved: the flow is never in the observation. Paul's agent
sees only position + a scalar signed distance-change; ours sees its own measured
velocity vector — a richer version of the same "the body senses the flow" idea.

Navigate the paper's real measured flow with our swimmer:

```bash
uv run python scripts/plot_flow.py --flow experimental --ratio 2.0 \
    --out outputs/flow_experimental.png
uv run python scripts/train_ppo.py --flow experimental --flow-ratio 1.5 \
    --timesteps 1000000 --logdir outputs/ppo_experimental
uv run python scripts/evaluate.py \
    --model outputs/ppo_experimental/best_model/best_model.zip \
    --fig outputs/rollouts_experimental.png --video outputs/rollout_experimental.mp4
```

## Time-varying flow & the memory experiment

The experimental flow can also run **unsteady**: instead of time-averaging, the
env advances through the 399 measured frames *during* an episode, so the swimmer
feels the flow drift in real time. `--frames-per-step` sets the drift rate (larger
⇒ faster variation ⇒ smaller effective τ_flow). This directly tests the
prediction in [`docs/THEORY.md`](docs/THEORY.md) §4: a **memoryless** policy is
only optimal while a single velocity sample is a sufficient statistic for the
flow; once the flow varies as fast as control, the agent needs **memory** to
track it.

Two agents are provided via `--algo`:

- `ppo` — the default memoryless MLP policy over the instantaneous observation.
- `recurrent_ppo` — an LSTM policy (`sb3_contrib.RecurrentPPO`) that integrates the
  observation history, i.e. an internal filter over the drifting flow.

Run the whole comparison (trains both, evaluates both, writes a side-by-side
success-rate figure):

```bash
bash scripts/run_memory_experiment.sh          # ~15 min on CPU (LSTM is slower)
# or manually:
uv run python scripts/train_ppo.py --algo ppo           --flow experimental \
    --flow-ratio 1.5 --time-varying --frames-per-step 2.0 --logdir outputs/tv_mlp
uv run python scripts/train_ppo.py --algo recurrent_ppo --flow experimental \
    --flow-ratio 1.5 --time-varying --frames-per-step 2.0 --logdir outputs/tv_rec
uv run python scripts/plot_compare.py \
    --runs outputs/tv_mlp:memoryless outputs/tv_rec:recurrent \
    --out outputs/memory_comparison.png
```

![Memory comparison](outputs/memory_comparison.png)

## Notes & knobs

- **Harder task:** raise `--flow-ratio` (3–4×) or switch `--flow double_gyre`.
- **General navigator:** `--randomize-target` samples a new target each episode
  (the observation is target-relative, so the policy generalises).
- Physics/reward parameters live in `EnvConfig` (`active_particle_rl/env.py`),
  fully documented inline.
- Units are dimensionless (`L = 1`); map to the paper's µm/s by scaling `v0`,
  `D_t`, `D_r` and the flow `strength` consistently.
