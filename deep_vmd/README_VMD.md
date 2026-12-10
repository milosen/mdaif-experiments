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

The objective is the prior free energy on the torso position φ(s) in the ground plane,

    Γ(ν) = KL(μ_φ ‖ μ̃) + τ · E_μ KL(π(·|s) ‖ uniform),

with μ̃ a Gaussian mixture on a ring around the start. Its induced reward at ν is
`log μ̃(φ(s)) − log μ(φ(s)) − τ log π(a|s)` up to a constant. Both variants run the same SHAC solver
(mineral's `DFlexAntSHAC2` settings, the base of SAPO) on a reward and differ only in what is frozen:

| Variant | Config | Reward of SHAC | Renewed |
|---|---|---|---|
| Direct | `DFlexAntArenaDirect` | `log μ̃ − log μ̂ − τ log π` | μ̂ every iteration: the actor follows ∇Γ (chain rule) |
| VMD | `DFlexAntArenaVMD` | the same `− (L − τ) log(π/π_k)` = induced reward at ν_k plus the mirror term `−L log(π/π_k)` | μ̂ and π_k every `period` iterations: one mirror step each |

μ̂ is a Gaussian KDE of features from the last `key_window` iterations, differentiable in the query, so
SHAC backpropagates the state part through the simulator. At a renewal π = π_k and the two rewards
coincide (`tests/test_vmd_reward.py`).

## Files

| File | Change |
|---|---|
| `mineral/agents/diffrl/vmd.py` | new: target mixture, KDE log-density, key buffer, histogram KL, `log_ratio` |
| `mineral/agents/diffrl/shac.py` | hooks `_init_vmd`, `_vmd_outer_step`, `_vmd_reward`, `_vmd_metrics`; the reward swap in `compute_actor_loss`. Without a `vmd` config block SHAC and SAPO run as upstream. |
| `mineral/envs/dflex_arena.py`, `mineral/envs/dflex.py` | new env `ant_arena`: AntEnv with torso (x, z) and phase t/T appended to the observation |
| `mineral/cfgs/agent/DFlexAntArena{Direct,VMD}.yaml` | the two variants |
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

Suggested first round: both variants, seeds 1–3, and VMD at `L ∈ {0.3, 1, 3}`, `period ∈ {5, 20}`.
Sanity check of the pipeline: stock SHAC on `ant_arena` (`agent=DFlexAntSHAC2 task.env.env_name=ant_arena`)
should match SHAC on `ant`, since the extra observations do not change the task.

Logged per iteration (`vmd/` in the writer): `gamma` and its parts `state_kl` (histogram of the features in
the key buffer against μ̃) and `policy_kl` (E log π + A log 2), `outside_grid`, `bandwidth` and
`feature_radius`. The `train_scores/` and `eval_scores/` of mineral still report the stock Ant reward,
which the agent no longer optimizes.

Resuming (`ckpt=...`): checkpoints carry the VMD state (key buffer, frozen keys and bandwidth, π_k and its
normalizer), so a resumed run continues the current mirror step. A checkpoint without it (stock SHAC, or
saved before this change) renews at the first iteration, which starts a mirror step mid-period. As in
upstream mineral, the optimizer states are not saved.

## Known approximations

- **Visitation.** The keys are the features of SHAC's rollout windows, uniform over the steps of the
  episodes they cut, so μ̂ samples the undiscounted visitation of the episode (the clock chain), while
  the critic discounts with γ = 0.99. This is the usual mismatch of deep RL (thesis, Ch. 2, *What
  implementations do*); with 1000-step episodes the effective horizon of the critic is 100 steps.
- **Keys of π_k.** The keys at a renewal come from the last `key_window` iterations, i.e. from π_k and
  the iterates just before it, not from fresh rollouts of π_k. Direct uses the same window.
- **Critic lag.** The critic is refit 16 times per iteration but starts each mirror step from the
  critic of the previous reward.
- **Monitoring metric.** `vmd/gamma` uses a plug-in histogram on recent training rollouts. For the
  figures, evaluate Γ on fresh rollouts of the final policies with more samples.
