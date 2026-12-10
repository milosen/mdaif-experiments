# Active Inference as a Convex Markov Decision Process

Code accompanying the paper **"Active Inference as a
Convex Markov Decision Process"** including an implementation of the MD-AIF algorithm. Generates the
gridworld figure (`out/paper_figure.pdf`).

The repository also holds the experiments of Chapter 5 (and the two-state example shared with Chapter 4)
of the dissertation *Beyond the Reward Hypothesis: Reinforcement Learning and Control as Probabilistic
Inference with General Utilities and Constraints* (Nikola Milosevic, Universität Leipzig). The other
experiments of the dissertation are in [survival-rl](https://github.com/milosen/survival-rl).

## Thesis experiments

| Thesis | Code | Notes |
|---|---|---|
| Ch. 4 and 5, two-state example (visitation manifold, mirror-descent rates) | `toy_2s2a/` | `uv run --no-project --with numpy --with scipy --with matplotlib python toy_2s2a.py`, figures in `toy_2s2a/figures/`. |
| Ch. 5, gridworlds | `mdaif_paper_figure.py` | See below. |
| Ch. 5, Gaussian free energy: double integrator and light-sheet stage | `gaussian_free_energy/` | Deterministic; ground truth from a conic solver. See its README. |
| Ch. 5, resetting linear diffusion and double well (section *Beyond finite spaces*) | `resetting_diffusion/check.py`, `resetting_diffusion/double_well.py` | Print the checks quoted in the text. The double well is Monte Carlo with a fixed seed. |
| Ch. 5, PROBE pilot (Masked Pendulum figure and table) | `dreamer/` (R2-Dreamer with the PROBE Masked Pendulum and the kNN state-entropy bonus), `cluster/dreamer.sbatch` | `probe/probe_table.py` and `probe/plot_probe.py` recompute the table and the figure from the evaluation logs in `probe/data/probe_runs.json`. |
| Ch. 5, Deep VMD on differentiable simulation (DFlex Ant arena) | `deep_vmd/` (mineral's SHAC with Direct and VMD modes) | Needs a CUDA GPU. See `deep_vmd/README_VMD.md`; the first commit of the folder is mineral unmodified. |
| Ch. 5, residual RL in a measured flow | `active_particle/` (`scripts/residual_ppo.py`, figure: `scripts/plot_residual_thesis.py`) | Needs D. Paul's measured flow in `active_particle/RL-Flowfield/flow_data/`, which is not part of this repository. Details in `active_particle/docs/RESIDUAL_RL.md`. |

Quick checks without a cluster:

```bash
python3 probe/probe_table.py
uv run --no-project --with pandas --with matplotlib python probe/plot_probe.py
cd toy_2s2a && uv run --no-project --with numpy --with scipy --with matplotlib python toy_2s2a.py
```

`dreamer/` and `active_particle/` have their own dependencies; see their READMEs. `cluster/` holds the
SLURM and Apptainer scripts for the Dreamer runs (written for the MPCDF Raven cluster: `cluster/build.sh`
with `DEF=cluster/dreamer.def`, `cluster/sync.sh`, then `sbatch cluster/dreamer.sbatch`).
`dreamer/` is a vendored copy of [R2-Dreamer](https://github.com/NM512/r2dreamer) under its own licence
(`dreamer/LICENSE`).

## The gridworld figure

### Contents

| File | Description |
|---|---|
| `mdaif_paper_figure.py` | Everything: environments, planners, closed loop, figure |
| `cache/` | Auto-generated numpy cache, keyed by a hash of the config dataclass |

Self-contained — the only dependencies are numpy and matplotlib.

The directory `gaussian_free_energy/` holds the continuous-state experiment of the thesis
(mirror descent on a Gaussian free energy); see its README.

### Setup

```bash
pip install uv
uv sync
```

Requires a LaTeX installation for font rendering (`text.usetex = True`).
On macOS: `brew install --cask mactex-no-gui`. To run without LaTeX, set
`text.usetex` to `False` in the `mpl.rcParams` block.

### Running

```bash
uv run python mdaif_paper_figure.py
```

Results are cached in `cache/`, keyed by a hash of `ConvergenceConfig` and
`ModelLearningConfig`. Changing any field invalidates the relevant cache
automatically; delete a `.npz` to force recomputation. A cold run takes a few
minutes (5 planners × 5 seeds of closed-loop learning); a cached run is seconds.

### Figure overview

**Panel A — 5×5 deterministic grid (EFE planning).**
Left: EFE convergence gap Γ(qᵏ) − Γ\* on a log–log scale for MD-AIF
(Algorithm 1), reward-only RL, and Euclidean EFE gradient descent, with the
theoretical O(1/k) rate. Right: imagined occupancy qₜ(s) at convergence for
MD-AIF (top) and RL (bottom) at t ∈ {0, 3, 6, 9, 12}, on a shared colour scale.

**Panel B — 10×10 slippery, partially observed grid (model learning).**
A single central state has an ambiguous emission (confusable with its grid
neighbours); every other state emits exactly. The observation preference is
uniform, so the epistemic term is the only drive towards coverage. Each round
plans on the current estimate, deploys the policy, and refits p̂ by
Dirichlet-MAP from belief-weighted counts — the agent never observes the state.
Left: mean TV error vs. environment steps over 5 seeds, with 95% confidence
bands. Right: per-state error at the end of training, averaged over seeds.

## License

MIT — see [LICENSE](LICENSE), except `dreamer/` (see `dreamer/LICENSE`).

## Citation

```bibtex
@article{aif_mpo,
  title   = {Episodic Active Inference},
  author  = {},
  year    = {2026},
}
```
