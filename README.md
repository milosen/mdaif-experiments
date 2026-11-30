# Active Inference as a Convex Markov Decision Process

Code accompanying the paper **"Active Inference as a
Convex Markov Decision Process"** including an implementation of the MD-AIF algorithm. Generates the
gridworld figure (`out/paper_figure.pdf`).

## Contents

| File | Description |
|---|---|
| `mdaif_paper_figure.py` | Everything: environments, planners, closed loop, figure |
| `cache/` | Auto-generated numpy cache, keyed by a hash of the config dataclass |

Self-contained — the only dependencies are numpy and matplotlib.

The directory `gaussian_free_energy/` holds the continuous-state experiment of the thesis
(mirror descent on a Gaussian free energy); see its README.

## Setup

```bash
pip install uv
uv sync
```

Requires a LaTeX installation for font rendering (`text.usetex = True`).
On macOS: `brew install --cask mactex-no-gui`. To run without LaTeX, set
`text.usetex` to `False` in the `mpl.rcParams` block.

## Running

```bash
uv run python mdaif_paper_figure.py
```

Results are cached in `cache/`, keyed by a hash of `ConvergenceConfig` and
`ModelLearningConfig`. Changing any field invalidates the relevant cache
automatically; delete a `.npz` to force recomputation. A cold run takes a few
minutes (5 planners × 5 seeds of closed-loop learning); a cached run is seconds.

## Figure overview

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

MIT — see [LICENSE](LICENSE).

## Citation

```bibtex
@article{aif_mpo,
  title   = {Episodic Active Inference},
  author  = {},
  year    = {2026},
}
```
