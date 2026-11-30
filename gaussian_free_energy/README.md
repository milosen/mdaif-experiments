# Mirror descent on a Gaussian free energy

The continuous-state experiment of the thesis (Chapter 5, "A Gaussian free energy"). A double
integrator with linear–Gaussian controllers, and the free energy

    Γ(π) = Σ_t E[aᵀRa] + λ Σ_t KL(μ_t ‖ N(0, P̃)) + β Σ_t E_s KL(π_t(·|s) ‖ π_ref(·|s)),

the risk of active inference with a Gaussian preference plus a policy term. Each mirror step is one
soft Riccati pass. A conic solver on the joint second moments gives the optimum independently.

| File | Description |
|---|---|
| `runs.py` | Mirror descent, the moment-based ground truth (cvxpy/Clarabel), the three studies (rate arms, horizon sweep, Euclidean gradient-descent baseline). Writes `results.json`. |
| `analyze.py` | Fits the linear rates, writes `summary.json` and the figure `lqr_gaussian.pdf`. |
| `stage.py` | Second system: aligning a specimen in the Flamingo light-sheet microscope over one full turn of the tube (state: rotation axis and specimen offset, field-of-view preference), with the scales of the flamingo-rl simulator. Writes `stage_results.json`. |
| `stage_analyze.py` | Rates, the in-view probability, `stage_summary.json` and the figure `lqr_stage.pdf`. |

Runs are deterministic and take a few minutes on a laptop:

```bash
uv run --no-project --with numpy --with cvxpy --with clarabel --with autograd python runs.py
uv run --no-project --with numpy --with cvxpy --with clarabel --with autograd --with matplotlib python analyze.py
uv run --no-project --with numpy --with cvxpy --with clarabel python stage.py
uv run --no-project --with numpy --with cvxpy --with clarabel --with matplotlib python stage_analyze.py
```
