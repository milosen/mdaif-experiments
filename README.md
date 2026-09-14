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

**Row C — 10×10 stochastic POMDP (EFE optimisation quality).**  
Slippery dynamics (slip = 0.15, random-action noise, full support) with an ambiguous emission E(o|s) (ambig = 0.3) that enters the EFE as a state–observation ambiguity cost. Each planner optimises the EFE under a fixed budget; we then *execute* its policy in the true stochastic environment and Monte-Carlo estimate the achieved EFE (60 rollouts), reporting mean ± sd of the gap Γ − Γ\* over 5 seeds. Left: achieved-EFE gap vs. planning budget K at H = 40 — MD-AIF converges in ~50 iterations, EFE gradient descent needs ~10× more, myopic Da Costa (T = 3) cannot. Right: gap vs. planning horizon H ∈ {5,…,40} at fixed budget K = 100 — the gradient/myopic gaps grow with H while MD-AIF stays near-optimal.

Rows A and B are deterministic given `seed = 0`; Row C samples rollouts and averages over seeds 0–4. All use a constant step size η = 0.05.

## Citation

```bibtex
@article{aif_mpo,
  title   = {Episodic Active Inference},
  author  = {},
  year    = {2026},
}
```
