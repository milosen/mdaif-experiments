# Episodic Active Inference — Experimental Code

Code accompanying the paper **"Episodic Active Inference"**.  
Generates the gridworld figure (`paper_figure.pdf`) and the experimental-details appendix (`experiment_details.pdf`).

## Contents

| File | Description |
|---|---|
| `mdaif_paper_figure.py` | Main figure script — runs all experiments and produces `paper_figure.pdf/png` |
| `experiment_details.tex` | LaTeX appendix describing experimental setup in detail |
| `mdp.py` | Finite CMDP class, grid transition kernel, policy utilities |
| `grid.py` | Grid visualisation (`plot_state_function`) |
| `cache/` | Auto-generated numpy cache (invalidated on hyperparameter change) |

## Setup

```bash
pip install uv
uv sync
```

Requires a LaTeX installation for font rendering (`text.usetex = True`).  
On macOS: `brew install --cask mactex-no-gui`.

## Generating the figure

```bash
python mdaif_paper_figure.py
```

Outputs `paper_figure.pdf` and `paper_figure.png`.  
Results are cached in `cache/` keyed by a hash of hyperparameters — subsequent runs complete in ~8 s.  
Delete the relevant `.npz` file to force recomputation of a specific experiment.

## Generating the appendix

```bash
pdflatex experiment_details.tex
```

## Figure overview

**Row A — 5×5 gridworld (EFE planning).**  
Left: EFE convergence gap Γ(qᵏ) − Γ\* on a log–log scale for MD-AIF (Algorithm 1), RL (no novelty term), and EFE gradient descent, together with the theoretical O(1/k) rate.  
Right: per-step imagined occupancy qₜ(s) at convergence for MD-AIF (top) and RL (bottom) at five timesteps t ∈ {0, 3, 6, 9, 12}, sharing a colour scale.

**Row B — 10×10 gridworld (model learning).**  
Left: mean total-variation error TV̄(p̂, p\*) as a function of environment steps under the interleaved model–policy loop (K = 120 inner steps, 5 sampled episodes per round, R = 20 rounds), for five planners: MD-AIF, RL, EFE gradient descent, Da Costa T = 3 (exact), and Da Costa T = 5 (Monte Carlo, N_mc = 100).  
Right: per-state model error at end of training for each method.

**Row C — 10×10 stochastic POMDP (EFE optimisation).**  
Slippery dynamics (slip = 0.15, random-action noise, full support) with an ambiguous emission E(o|s) (ambig = 0.3), uniform preference (pure epistemic drive). Left: EFE optimality gap Γ(ρᵏ) − Γ\* vs. iteration at horizon H = 25 (K = 100, η = 0.05 constant) for MD-AIF, EFE gradient descent, and myopic Da Costa T = 3. Right: final gap after a fixed budget vs. planning horizon H ∈ {5, 10, 15, 20, 25, 30, 40}; the gradient/myopic gap grows with H while MD-AIF stays at the optimum.

All experiments use a single seed (`seed = 0`) and constant step size η = 0.05.

## Citation

```bibtex
@article{aif_mpo,
  title   = {Episodic Active Inference},
  author  = {},
  year    = {2026},
}
```
