# A softer prior leaves room for learning

Classical control and reinforcement learning fit in one KL-regularized objective: a linear-Gaussian
controller planned in a model is the reference policy, and RL learns a residual on top of it. The
weight on the KL to the reference sets how far the learner may move away from the prior. This note
compares two priors on the active-particle task, a standard LQR and the free-energy LQR of thesis
Ch5, and finds that the softer prior leaves the learner more to discover. What it discovers transfers
when the task changes.

## Setup

Both priors are planned once in the same linear-Gaussian model of the swimmer: the flow is linearized
at the target, the control is the swimming velocity, and a feed-forward term cancels the flow at the
target. A heading loop turns the commanded velocity into the env's steering action. The priors have
matched costs: the same control cost, the same Gaussian preference with standard deviation one third
of the target radius, and the same reference policy.

| Prior | Objective | Stationary gain |
|---|---|---|
| standard LQR | quadratic state cost + control cost | about 2.8 I |
| free-energy LQR | KL of the state marginal to the preference (quadratic cost minus state entropy) + control cost + KL to the reference policy | about 0.5 to 0.8 |

The free-energy prior is softer. It stops pushing once the planned state distribution matches the
preference, and its state-entropy term resists concentrating the state further.

Residual PPO learns a velocity correction `u = u_prior(e) + v0 * delta` with a per-step penalty on
`|delta|^2`, the KL to the prior for a Gaussian residual of fixed variance. The agent sees the
original observation, which contains the vector to the true target, and the prior's command. Every
method, including PPO without a prior, uses the same action space. Training is on the nominal env
(fixed central target), 500k steps, 5 seeds. Evaluation is deterministic, 100 episodes, on the nominal
env and three misspecified ones: the flow twice as strong, the flow field shifted by 0.1, and the
target moved by 0.1 (twice its radius) in a random direction. The priors are not told about the
change.

## Results

![Residual PPO](figures/residual_ppo.png)

Success rate after training, mean ± standard deviation over 5 seeds:

| | nominal | flow x2 | flow shift 0.1 | target offset 0.1 |
|---|---|---|---|---|
| **Taylor-Green, flow 1.2 v0** | | | | |
| PPO, no prior | 0.87 ± 0.02 | 0.30 ± 0.00 | 0.81 ± 0.03 | 0.84 ± 0.02 |
| residual on standard LQR | 0.88 ± 0.01 | 0.31 ± 0.00 | 0.88 ± 0.00 | 0.23 ± 0.02 |
| residual on free-energy LQR | 0.88 ± 0.03 | 0.31 ± 0.01 | 0.83 ± 0.07 | 0.51 ± 0.12 |
| **measured flow, 1.5 v0** | | | | |
| PPO, no prior | 0.96 ± 0.08 | 0.89 ± 0.13 | 0.97 ± 0.03 | 0.97 ± 0.03 |
| residual on standard LQR | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 0.20 ± 0.01 |
| residual on free-energy LQR | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.01 | 0.70 ± 0.09 |

1. **A prior gives a head start.** Both residual learners start where their prior is. On the
   measured flow, PPO without a prior reaches about 0.93 training success after 500k steps. The
   residual on the free-energy prior starts at about 0.45 and reaches 1.0 after about 390k steps.
2. **A prior makes the learner robust to dynamics misspecification.** On the measured flow, both
   residual learners keep full success when the flow is doubled or shifted. PPO without a prior drops
   to 0.89 under the doubled flow, with large spread across seeds.
3. **A residual learns only what the training task asks for.** The standard LQR already solves the
   nominal task, so its residual stays near zero and inherits the prior's misspecification. When the
   target moves, it succeeds in about 0.2 of episodes, the same as the prior alone.
4. **A softer prior leaves room for learning.** The free-energy prior does not solve the nominal task
   alone (0.31 on the measured flow). Its residual has to learn to use the target in its
   observation, and that transfers to the moved target: 0.51 and 0.70 against 0.23 and 0.20 for the
   standard prior.

   On Taylor-Green the softness is the gain magnitude alone. The flow vanishes at the target, so
   there is no feed-forward term, and both gains are close to multiples of the identity (2.8 against
   0.5). The two priors therefore command the same heading and behave identically on their own (0.88
   nominal, 0.23 on the moved target). The residual sees a different picture: the same residual
   `v0 * delta` turns the heading of the weak prior much more than that of the strong one. The gap after
   training (0.51 against 0.23) comes from this difference in magnitude only.

## Scope

The comparison shows that the softer prior generalizes better. It does not isolate the state-entropy
term as the cause. The free-energy prior differs from the standard one by having weaker gains
overall, and on the measured flow by an indefinite gain that comes from the state-entropy term
relying on the linearized flow to contract the state (see below). A standard LQR with its control cost
raised until its gain matches would separate "softer" from "state entropy". PPO without a prior is
best under the moved target, since it never had a fixed target to anchor on.

### Prior alone under misspecification

![LQR robustness](figures/lqr_robustness_stationary.png)

Without learning, the three priors (standard LQR, max-ent LQR with policy entropy only, free-energy
LQR) behave alike under flow misspecification on Taylor-Green. The free-energy prior covers a moved
target better there (0.65 against 0.19 for the standard LQR at offset 0.1), because it keeps the
state spread around the planned target. On the measured flow it fails even with the correct model. The
flow linearized at the target contracts one direction, so the state-entropy term lets the controller
stop pushing along it. Far from the target the real flow does not contract, and particles drift to
the corner. A learned residual repairs exactly this part.

## Reproduce

```bash
uv run python scripts/lqr_robustness.py --episodes 200 --stationary --outdir outputs/lqr_robustness_stationary
uv run python scripts/residual_ppo.py --timesteps 500000 --seeds 0 1 2 --outdir outputs/residual_ppo
```

Both need Diptabrata Paul's flow data in `RL-Flowfield/flow_data/` for the measured flow. The residual
PPO run takes about 30 minutes with 6 workers on 12 cores.
