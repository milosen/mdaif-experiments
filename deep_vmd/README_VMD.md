# Deep VMD on differentiable simulation

Visitation mirror descent (thesis, Chapter 5) with SHAC (Xu et al. 2022) as the inner solver, on the
DFlex Ant. The base is [mineral](https://github.com/etaoxing/mineral) at commit `12a6604` (MIT), which
implements SHAC and SAPO (Xing et al. 2025) in one file. The first commit of this folder is mineral
unmodified, so every change is visible with

```bash
git diff 75911e8 -- deep_vmd      # all changes to upstream
git log --oneline -- deep_vmd     # one commit per change
```

## What is compared

The objective is the task return plus the entropy of the torso position φ(s) in the ground plane,

    J(ν) = ⟨r, ν⟩ + w · H(μ_φ).

Its induced reward at ν is `r − w log μ(φ(s))` up to a constant. All methods run on SAPO (Xing et al. 2025,
mineral's `DFlexAntSAPO`), whose auto-tuned action entropy stays on and counts as part of the solver:

| Method | Config | Reward of SAPO | Renewed |
|---|---|---|---|
| SAPO | `DFlexAntSAPO` | `r` | (baseline, w = 0) |
| Direct | `DFlexAntArenaDirect` | `r − w log μ̂ + floor` | μ̂ every iteration: the actor follows ∇J (chain rule) |
| VMD | `DFlexAntArenaVMD` | `r − w log μ̂_k + floor`, and `−L log(π/π_k)` in place of SAPO's `α 𝓗(π)` | μ̂_k and π_k every `period` iterations: one mirror step each |

SAPO vs Direct differs only by the state entropy (with its floor), Direct vs VMD only by the mirror step. In VMD
(`vmd.mirror_in: entropy`, the default) the mirror term is not part of the reward: after `mirror_warmup` it takes
the slot of SAPO's α·entropy, in the actor's return and in the critic's TD(λ) targets, as the thesis algorithm puts
L log(π/π_ref) in place of SAC's α log π. Before the warm-up VMD runs SAPO's entropy. `mirror_in: reward` adds it to
the reward instead and keeps SAPO's entropy (the Ant `main` and `mechanism` runs of 2026-12-10). μ̂ is a
Gaussian KDE of keys from an episode-step buffer (below), differentiable in the query, so SAPO backpropagates
the state term through the simulator. At a renewal π = π_k and the Direct and VMD rewards coincide
(`tests/test_vmd_reward.py`). An optional target prior μ̃ (`vmd.target`) turns the state term into
`w (log μ̃ − log μ̂)`, the prior free energy of the thesis; `vmd.task_weight=0` makes the objective reward-free.

**Key buffer.** Entry (t, b) holds env b's feature at step t of its latest episode that reached step t, so the
keys sample the on-policy visitation over the whole episode, about one episode old at most. A window of recent
iterations would not: SHAC's envs reset together and stay in step once the policy stops falling, so a few
iterations cover only a short range of episode steps. When an episode ends early at step t, its entries past t
are dropped until the next episode reaches them. The buffer is filled with one episode of the initial policy.

**Dual reward floor** (`vmd.floor`, Chapter 3). SHAC cuts the bootstrap at early termination (the torso falls),
so a negative state term would make falling attractive. Every step that does not terminate early earns
`η̄ · s`, with s = std(returns) / mean(length) frozen after the first `scale_episodes` episodes (zero before
the first estimate), and η̄ the multiplier of P(early termination) ≤ `target`, updated every `every` iterations
by log η̄ += β clip(rate / target − 1, −1, 1), capped at `eta_bar_max`, after `warmup` iterations (early falls
are the untrained policy's, not the bonus's). β defaults to traversing log(η̄_max / η̄_init) in half the run. In
VMD the updates fall on renewals, so each mirror step solves a problem with η̄, μ̂_k and π_k fixed. The SAPO
baseline has no floor: its reward is non-negative.

**Step size** (`vmd.L`, VMD). L is fixed by default (L = 1), as in the thesis algorithm, where it is the
smoothness constant. The adaptive variant below is off (`kl_target: null`): on Humanoid the realized KL stayed at
0.05–0.09 whatever L was, so L doubled to its cap of 1000, and the L-scaled, single-sample log-ratio in the
critic's targets made the value loss explode (humanoid_pilot, vmd_goal).

**Trust region** (`vmd.kl_target`, VMD, optional). L is the multiplier of E KL(π ‖ π_k) ≤ ε per mirror step: at each
renewal it doubles if the realized KL of the step's last iteration exceeded 1.5 ε and halves if it stayed below
ε / 1.5 (the adaptive-KL rule of PPO and MDPO). ε is in nats per state, summed over the action dimensions, so
it means the same on every task, unlike L, which is in reward units. The mirror term is off for the first `mirror_warmup` (200)
iterations: in the pilot, ε = 0.05 bound hard while the ant learned to stand, where SAPO's own step is 1–2 nats per
mirror step, and slowed that phase without bearing on exploration; later it bound only weakly.

Logged: `vmd/L`, `vmd/kl`, `vmd/eta_bar`, `vmd/floor`, `vmd/reward_scale`, `vmd/early_rate`.

## Tasks

All on the DFlex Ant with the torso position observed (`mineral/envs/dflex_arena.py`):

| `task.env.env_name` | Reward | Tests |
|---|---|---|
| `ant_arena` | stock Ant reward (forward progress) | cost of the state entropy where no exploration is needed |
| `ant_arena_goal` | posture + 2·exp(−‖p − g‖²/(2·0.5²)), g at 4 m | exploration: no gradient reaches the start |
| `ant_arena_deceptive` | the same + 0.5·exp(−‖p − d‖²/(2·1²)), d at 1.5 m opposite | exploration against a local optimum |

The same three tasks exist on the DFlex Humanoid as `humanoid_arena{,_goal,_deceptive}`. There the posture is the
stock Humanoid reward without progress and heading (upright, height, action penalty, at most 1.1 per step), and
the bump weights are 3 and 0.75. Agents: `DFlexHumanoidSAPO` (the Ant SAPO settings with the Humanoid networks of
SHAC, actor 256-128, critic 128-128) and `DFlexHumanoidArena{Direct,VMD}`.

Goal parameters are hydra overrides, e.g. `+task.env.goal_angle=30 +task.env.goal_distance=5`. The goal is not
observed, so evaluating a trained policy with a moved goal (`goal_angle`) tests robustness to a shifted reward.

## Files

| File | Change |
|---|---|
| `mineral/agents/diffrl/vmd.py` | new: target mixture, KDE log-density, key buffer, histogram entropy and KL, `log_ratio` |
| `mineral/agents/diffrl/shac.py` | hooks `_init_vmd`, `_vmd_outer_step`, `_vmd_bonus`, `_vmd_metrics`, VMD state in checkpoints; the bonus is added to the task reward in `compute_actor_loss`. Without a `vmd` config block SHAC and SAPO run as upstream. |
| `mineral/envs/dflex_arena.py`, `mineral/envs/dflex.py` | new envs `ant_arena{,_goal,_deceptive}` and `humanoid_arena{,_goal,_deceptive}`: AntEnv / HumanoidEnv with torso (x, z) and phase t/T appended to the observation, and the goal rewards |
| `mineral/cfgs/agent/DFlexAntArena{Direct,VMD}.yaml` | the two variants |
| `mineral/cfgs/agent/DFlexHumanoid{SAPO,ArenaDirect,ArenaVMD}.yaml` | the same on Humanoid, with SHAC's Humanoid networks |
| `run_ant_arena.sh` | one run |
| `tests/` | CPU checks, no simulator |

## Setup (GPU machine)

As in mineral's README:

```bash
conda create -n mineral python=3.10 && conda activate mineral
pip install "torch>=2" torchvision
pip install -e .                                   # this folder
pip install gym==0.23.1
pip install git+https://github.com/rewarped/DiffRL # DFlex
python -m dflex.examples.test_env --env AntEnv --num-envs 4 --render   # builds the DFlex kernels
```

Checks (CPU is enough): `PYTHONPATH=. python -m pytest tests -q`.

## Running

```bash
bash run_ant_arena.sh direct 1
bash run_ant_arena.sh vmd 1
bash run_ant_arena.sh vmd 1 agent.shac.vmd.L=3.0 agent.shac.vmd.period=20
```

Sanity check of the pipeline: stock SHAC on `ant_arena` (`agent=DFlexAntSHAC2 task.env.env_name=ant_arena`)
should match SHAC on `ant`, since the extra observations do not change the task.

Logged per iteration (`vmd/` in the writer): `state_entropy` and `coverage` (histogram of the features in the
key buffer: plug-in entropy and number of visited 0.5 m cells), `outside_grid`, `bandwidth`, `feature_radius`,
and `state_kl` if a target is set. The `train_scores/` and `eval_scores/` of mineral report the task reward
alone, without the bonus: they are the benchmark metric.

Resuming (`ckpt=...`): checkpoints carry the VMD state (key buffer, frozen keys and bandwidth, π_k and its
normalizer), so a resumed run continues the current mirror step. A checkpoint without it (stock SHAC, or
saved before this change) renews at the first iteration, which starts a mirror step mid-period. As in
upstream mineral, the optimizer states are not saved.

## Evaluation

`python eval_arena.py <run_dir> ...` reruns the final policy (`ckpt/final.pth`) for one episode per env, with the
mean action and with sampled actions, and writes `<run_dir>/eval_arena.json`: task return, episode length,
entropy and coverage of the torso positions, and on goal tasks success and first-hit step for the goal
rotated by each of `--angles` (default 0 15 30 45 90 degrees), the goal-shift robustness curve.

## Known approximations

- **Visitation.** μ̂ samples the on-policy states over the whole episode without discount weights, the
  same states SAPO learns from: SAPO discounts its returns (γ = 0.99) but bootstraps every 32-step window
  from wherever the env is. The state term is one more reward inside that discounted return. This is the
  usual practice of deep RL (thesis, Ch. 2, *What implementations do*).
- **Keys of π_k.** The keys at a renewal come from the latest episode of each env, so early episode steps
  are up to an episode (about 31 iterations) old: μ_k mixes π_k with the iterates before it. Direct's μ̂
  lags in the same way.
- **Critic lag.** The critic is refit 16 times per iteration but starts each mirror step from the
  critic of the previous reward.
- **Monitoring metric.** `vmd/state_entropy` and `vmd/coverage` use recent training rollouts. For the
  figures, evaluate on fresh rollouts of the final policies (`eval_arena.py`).
