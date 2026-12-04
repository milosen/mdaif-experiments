# The navigation problem as inference

*A control-as-inference and active-inference reading of the active-particle
flow-navigation task, including the time-varying-flow case.*

This note reframes the environment in [`env.py`](../active_particle_rl/env.py) as a
probabilistic-inference problem. It is self-contained but assumes familiarity with
POMDPs and variational inference. Symbols follow the code: position
$\mathbf{x}\in[0,L]^2$, heading $\phi$, steering action $a\in[-1,1]$, propulsion
speed $v_0$, flow $\mathbf{u}$, diffusion $D_t, D_r$, step $\Delta t$.

---

## 1. The control problem

### 1.1 Generative (physical) dynamics

The particle is an over-damped active Brownian particle. In continuous time,

$$
\begin{aligned}
d\mathbf{x} &= \big(v_0\,\hat{\mathbf{n}}(\phi) + \mathbf{u}(\mathbf{x},t)\big)\,dt + \sqrt{2D_t}\,d\mathbf{W}_{\mathbf x},\\
d\phi &= \omega_{\max}\,a\,dt + \sqrt{2D_r}\,dW_\phi,
\end{aligned}
$$

with $\hat{\mathbf{n}}(\phi)=(\cos\phi,\sin\phi)$. Write the full latent state as
$\mathbf{s}=(\mathbf{x},\phi)$ (later augmented with the flow). Euler–Maruyama
discretisation gives a Markov transition kernel $p(\mathbf{s}_{t+1}\mid\mathbf{s}_t,a_t)$
that is Gaussian in $\mathbf{x}$ and $\phi$ with means set by the drift and
variances $2D_t\Delta t$, $2D_r\Delta t$.

### 1.2 Observation model and partial observability

The agent does **not** observe $\mathbf{u}$. Its observation (code:
`_get_obs`) is

$$
\mathbf{o}_t = \Big(\tfrac{\mathbf{x}^{\text{tgt}}-\mathbf{x}_t}{L},\ \cos\phi_t,\ \sin\phi_t,\ \tfrac{\mathbf{v}^{\text{meas}}_t}{v_{\text{scale}}}\Big),
\qquad
\mathbf{v}^{\text{meas}}_t=\frac{\mathbf{x}_t-\mathbf{x}_{t-1}}{\Delta t}.
$$

The measured velocity is the key quantity. From the dynamics,

$$
\mathbf{v}^{\text{meas}}_t \;\approx\; v_0\,\hat{\mathbf{n}}(\phi_{t-1}) + \mathbf{u}(\mathbf{x}_{t-1},t) + \text{noise}.
$$

So the **flow enters observations only through its effect on the body's own
motion**: $\mathbf{u}\approx \mathbf{v}^{\text{meas}} - v_0\hat{\mathbf n}$. This is
the mathematical content of the paper's *embodiment* claim — the body is the flow
sensor, and the sensory channel for $\mathbf u$ is the prediction error between
intended self-propulsion and realised displacement. Because $\mathbf u$ is hidden,
the task is a **POMDP**, not an MDP.

### 1.3 The task

A goal region $\lVert\mathbf{x}-\mathbf{x}^{\text{tgt}}\rVert<r_{\text{cap}}$, with a
reward that shapes progress (code: `step`),

$$
r_t = g\,\frac{d_{t-1}-d_t}{v_0\Delta t}\;-\;c_{\text{time}}\;+\;R\,\mathbf 1[\text{captured}],
\qquad d_t=\lVert\mathbf x^{\text{tgt}}-\mathbf x_t\rVert .
$$

The progress term is a **potential-based shaping** $r^{\Phi}_t=\Phi(\mathbf x_{t-1})-\Phi(\mathbf x_t)$
with $\Phi=g\,d/(v_0\Delta t)$; potential shaping leaves the optimal policy
unchanged (Ng et al., 1999) — a fact that reappears below as the freedom to choose
the prior over goal observations.

---

## 2. Control as inference (CAI)

### 2.1 The optimality graphical model

CAI (Todorov 2008; Toussaint 2009; Kappen 2012; Levine 2018) turns "act
optimally" into "condition on a fact." Introduce a binary **optimality** variable
$\mathcal{O}_t$ for each step with likelihood

$$
p(\mathcal{O}_t=1\mid \mathbf{s}_t,a_t)=\exp\!\big(r(\mathbf{s}_t,a_t)/\alpha\big),
$$

(rewards scaled so this is $\le 1$; $\alpha>0$ is a temperature). Place it on the
Markov chain of states and actions with an action prior $p(a_t)$:

```
 s₁ ── s₂ ── s₃ ── ...        (transitions p(sₜ₊₁|sₜ,aₜ))
 │      │      │
 aₜ     aₜ     aₜ              (action prior p(aₜ), often uniform)
 │      │      │
 Oₜ     Oₜ     Oₜ              (p(Oₜ=1|sₜ,aₜ) = exp r/α)
```

Conditioning the trajectory distribution on $\mathcal{O}_{1:T}=1$ yields a
posterior $p(\tau\mid\mathcal O_{1:T})$ whose marginal action posterior is the
optimal **maximum-entropy** policy.

### 2.2 Messages = soft value functions

Backward messages $\beta_t(\mathbf s_t)=p(\mathcal O_{t:T}\mid \mathbf s_t)$ define a
soft value $V_t=\alpha\ln\beta_t$ obeying the **soft Bellman** backup

$$
Q(\mathbf s,a)=r(\mathbf s,a)+\alpha\,\mathbb E_{p(\mathbf s'|\mathbf s,a)}\!\big[V(\mathbf s')\big],
\qquad
V(\mathbf s)=\alpha\ln\!\int p(a)\,e^{Q(\mathbf s,a)/\alpha}\,da,
$$

and the posterior policy is the Boltzmann form

$$
\pi^\star(a\mid \mathbf s)\;\propto\;p(a)\,\exp\!\big((Q(\mathbf s,a)-V(\mathbf s))/\alpha\big).
$$

The variational lower bound on $\ln p(\mathcal O_{1:T})$ is exactly the
**maximum-entropy RL objective**

$$
J(\pi)=\sum_t \mathbb E_{\pi}\!\Big[r(\mathbf s_t,a_t)+\alpha\,\mathcal H\big[\pi(\cdot\mid \mathbf s_t)\big]\Big].
$$

Equivalently, CAI minimises a KL between the policy-induced trajectory
distribution $q_\pi(\tau)$ and the optimality-tilted prior:

$$
\boxed{\;\max_\pi J(\pi)\;=\;-\alpha\,\min_\pi D_{\mathrm{KL}}\!\big(q_\pi(\tau)\,\big\|\,p(\tau)\,e^{\sum_t r_t/\alpha}/Z\big)\; }
$$

This KL identity is the bridge to active inference (§3).

### 2.3 Where PPO sits, and the POMDP twist

- **Algorithm.** Soft Q-learning / SAC solve the max-ent problem directly. **PPO**
  (what we use, [`train_ppo.py`](../scripts/train_ppo.py)) maximises expected return
  with an **entropy bonus** $-\beta\,\mathbb E[\ln\pi]$ and a trust region; it is a
  first-order, on-policy approximation to the same soft objective with $\alpha\!\sim\!\beta$.
  The entropy bonus *is* the CAI temperature; the clip is a proximal surrogate for
  the KL to the previous posterior.
- **Partial observability.** Because $\mathbf u$ is hidden, the correct object is
  the **belief** $b_t=p(\mathbf s_t\mid \mathbf o_{1:t},a_{1:t-1})$, and CAI runs on
  the belief-MDP. Optimal control then *automatically* balances exploration and
  exploitation — the value of information is folded into $V(b)$. A model-free agent
  with a **memoryless** policy $\pi(a\mid\mathbf o_t)$ (ours) approximates $b_t$ by a
  sufficient statistic carried in $\mathbf o_t$. Here that statistic is
  $\mathbf v^{\text{meas}}_t$: a single velocity sample identifies the local flow
  *iff* the flow is (locally) constant — precisely the assumption that breaks when
  the flow varies in time (§4).

---

## 3. Active inference (AIF)

Active inference (Friston; Da Costa et al. 2020; Millidge et al. 2020) starts from a
single imperative — minimise surprise about sensations under a generative model —
and derives perception *and* action from it.

### 3.1 Generative model and preferences

The agent holds a generative model $p(\mathbf o_{1:T},\mathbf s_{1:T},\pi)$ with the
same transitions and observation map, plus:

- a **prior preference** over observations, $\tilde p(\mathbf o)\propto e^{\,C(\mathbf o)}$,
  encoding the goal (probability mass concentrated near
  $\mathbf x=\mathbf x^{\text{tgt}}$). This replaces the reward: **utility is a
  log-prior**, $C(\mathbf o)=\ln\tilde p(\mathbf o)$. Our potential shaping is one
  choice of $C$ (and its policy-invariance mirrors that preferences are defined up
  to a constant).
- a prior over policies $p(\pi)\propto e^{-\gamma\,G(\pi)}$ (below).

### 3.2 Perception = minimise variational free energy

Given observations, beliefs $q(\mathbf s)$ are updated to minimise variational free
energy (the negative ELBO)

$$
F[q]=D_{\mathrm{KL}}\big[q(\mathbf s)\,\|\,p(\mathbf s\mid \mathbf o)\big]-\ln p(\mathbf o)\;\ge\;-\ln p(\mathbf o).
$$

This *is* Bayesian filtering of $\mathbf s$ from $\mathbf o_{1:t}$ — the same
state-estimation problem CAI needs for the belief-MDP. For our task the innovation
that drives the flow part of the belief is exactly
$\mathbf v^{\text{meas}}-v_0\hat{\mathbf n}$.

### 3.3 Action = minimise expected free energy

Future actions are chosen to minimise **expected free energy** (EFE). For a policy
$\pi$ and future time $\tau$, with $q(\mathbf o_\tau,\mathbf s_\tau\mid\pi)$ the
predictive beliefs,

$$
G(\pi,\tau)=\underbrace{D_{\mathrm{KL}}\big[q(\mathbf o_\tau\mid\pi)\,\|\,\tilde p(\mathbf o_\tau)\big]}_{\textbf{risk (goal-seeking)}}
\;+\;\underbrace{\mathbb E_{q(\mathbf s_\tau\mid\pi)}\big[H[p(\mathbf o_\tau\mid\mathbf s_\tau)]\big]}_{\textbf{ambiguity}} .
$$

Rearranged into the more telling **pragmatic + epistemic** decomposition,

$$
G(\pi,\tau)=\underbrace{-\,\mathbb E_{q(\mathbf o_\tau\mid\pi)}\big[\ln\tilde p(\mathbf o_\tau)\big]}_{\textbf{pragmatic value (utility)}}
\;-\;\underbrace{\mathbb E\big[D_{\mathrm{KL}}[\,q(\mathbf s_\tau\mid \mathbf o_\tau,\pi)\,\|\,q(\mathbf s_\tau\mid\pi)\,]\big]}_{\textbf{epistemic value (information gain)}} .
$$

Policies are sampled $P(\pi)=\sigma\!\big(-\gamma\sum_\tau G(\pi,\tau)\big)$.

The **pragmatic** term reproduces reward maximisation (reach the goal). The
**epistemic** term is what CAI lacks explicitly: a drive to pick actions that make
observations maximally informative about hidden states — here, about the **flow**.
AIF therefore predicts that a good swimmer will, when uncertain, execute *probing*
manoeuvres (e.g. small heading changes) whose only payoff is a sharper flow
estimate. Under CAI the same behaviour is only optimal implicitly, via the
belief-MDP value of information; under AIF it is an explicit, separable term.

### 3.4 CAI ⇄ AIF in one line

Both minimise a KL to a preferred trajectory distribution. CAI's preference is a
reward exponential on states/actions (§2.2 box); AIF's preference is a prior on
*observations* and its EFE adds an epistemic term because it scores beliefs, not
just states. Max-ent RL is EFE with the epistemic term dropped (or, equivalently,
with an observation model so precise that ambiguity vanishes).

### 3.5 Dictionary to the code

| Inference concept | Appears in the code as |
|---|---|
| Prior preference $C(\mathbf o)=\ln\tilde p(\mathbf o)$ | reward `r_t`; potential shaping = choice of $C$ |
| Temperature $\alpha$ / precision | PPO entropy coefficient `--ent-coef` |
| KL trust region | PPO `clip_range` |
| Belief sufficient statistic | `v_meas` in the observation |
| Observation ambiguity $H[p(o|s)]$ | measurement noise $\propto D_t,D_r,\Delta t$ |
| Hidden state to be inferred | the flow $\mathbf u$ (never in `obs`) |

---

## 4. A changing flow field

Everything above assumed a fixed $\mathbf u(\mathbf x)$. Let the flow now be
$\mathbf u(\mathbf x,t)$. The bundled experimental field is exactly this: 399 frames
whose consecutive correlation is $\approx 0.9$ (so it drifts slowly and coherently);
our `ExperimentalFlow` currently collapses the time axis (`frame="mean"`, the
$\tau_{\text{flow}}\to\infty$ steady limit).

### 4.1 Augmented generative model (flow as a latent process)

Promote the flow to a hidden state. Introduce a low-dimensional latent
$\mathbf z_t$ that parameterises the field, $\mathbf u(\mathbf x,t)=\mathbf u_{\mathbf z_t}(\mathbf x)$
(e.g. amplitude, phase, vortex centres, or coefficients of a POD/spline basis fit to
the data), with its own slow stochastic dynamics — an Ornstein–Uhlenbeck process is
the minimal coherent-drift model consistent with the measured autocorrelation:

$$
d\mathbf z = -\tfrac{1}{\tau_{\text{flow}}}(\mathbf z-\bar{\mathbf z})\,dt + \Sigma_z\,dW_z .
$$

The generative model is now **hierarchical** with separated timescales:

```
 zₜ ─────────── zₜ₊₁ ──────────  slow flow latent   (τ_flow large)
   \             \
    ▼             ▼
 sₜ=(xₜ,φₜ) ── sₜ₊₁ ──────────  fast particle state
    │             │
   oₜ            oₜ₊₁            (embodied: v_meas reveals u_z(x))
```

For abrupt changes instead of drift, replace the OU latent by a discrete switching
state $k_t$ with a transition matrix (a hidden Markov / jump model); the theory
below is unchanged with "estimate $\mathbf z$" → "estimate $k$."

### 4.2 Perception becomes joint state–flow filtering

The belief is now $b_t=q(\mathbf x_t,\phi_t,\mathbf z_t\mid \mathbf o_{1:t})$. Free-energy
minimisation (§3.2) yields a coupled filter: the innovation
$\mathbf v^{\text{meas}}_t-v_0\hat{\mathbf n}(\phi_{t-1})$ updates the flow belief
$q(\mathbf z_t)$, and $q(\mathbf z_t)$ in turn sharpens the predicted self-motion.
Practically this is an EKF/UKF or particle filter over the augmented state;
conceptually it is "the body continuously re-estimates the flow from how it is being
pushed around." Because $\mathbf z_t$ never stops moving, the posterior over the flow
never collapses to a point — uncertainty is *renewed* every step at rate
$1/\tau_{\text{flow}}$.

### 4.3 Consequences for control

**CAI view.** The soft value function becomes belief- and time-dependent,
$V(b_t)$, on the augmented belief-MDP. Two regimes, set by comparing the flow
timescale $\tau_{\text{flow}}$ to the control/relaxation timescales
$\tau_{\text{ctrl}}\sim\omega_{\max}^{-1}$ and $\tau_r=D_r^{-1}$:

- **Quasi-static** ($\tau_{\text{flow}}\gg\tau_{\text{ctrl}},\tau_r$): the flow is
  effectively constant within a decision. A memoryless policy over
  $\mathbf v^{\text{meas}}$ is near-optimal (one sample ≈ the current local flow).
  This is the regime our current agent already handles.
- **Fast / comparable** ($\tau_{\text{flow}}\lesssim\tau_{\text{ctrl}}$): a single
  velocity sample is **no longer a sufficient statistic** — the agent must
  *integrate* a history to track $\mathbf z_t$. The optimal policy is a function of
  the belief, which requires **memory**: a recurrent policy
  $\pi(a\mid h_t),\ h_t=f(h_{t-1},\mathbf o_t,a_{t-1})$, i.e. an internal filter.

**AIF view.** Non-stationarity makes the **epistemic term structurally
dominant and permanent**. Two epistemic contributions now appear in the EFE:

$$
G(\pi,\tau)=\underbrace{-\mathbb E[\ln\tilde p(\mathbf o_\tau)]}_{\text{pragmatic}}
\;\;-\underbrace{\mathbb E\,D_{\mathrm{KL}}[q(\mathbf s_\tau,\mathbf z_\tau\mid \mathbf o_\tau,\pi)\|q(\mathbf s_\tau,\mathbf z_\tau\mid\pi)]}_{\text{salience: infer current flow state}}
\;\;-\underbrace{\mathbb E\,D_{\mathrm{KL}}[q(\theta\mid \mathbf o_\tau,\pi)\|q(\theta)]}_{\text{novelty: learn flow-model params}} .
$$

The **salience** term keeps rewarding probing forever (because $\mathbf z$ keeps
drifting), and the **novelty** term (information gain about the flow-model
parameters $\theta$, e.g. $\tau_{\text{flow}}$, basis coefficients) rewards genuine
*learning* of the environment's statistics. In a stationary flow both decay to zero
once the flow is known; in a changing flow the salience term has a non-vanishing
floor set by $\Sigma_z/\tau_{\text{flow}}$. The agent must **perpetually spend
control effort on sensing**, trading a little goal progress for keeping its flow
estimate fresh — a principled, quantitative account of why embodied sensing is not a
one-off but a continual process.

### 4.4 What this predicts, and how to test it in this repo

1. **Add a memory** when the flow varies fast. `train_ppo.py --algo recurrent_ppo`
   swaps the MLP for an LSTM (`sb3_contrib.RecurrentPPO`); expect it to matter only
   once $\tau_{\text{flow}}$ approaches $\tau_{\text{ctrl}}$ — a direct, falsifiable
   prediction of §4.3. **Implemented**: `scripts/run_memory_experiment.sh` trains
   memoryless PPO vs recurrent PPO on the time-varying flow and plots both.
2. **Make the flow time-varying** in the env: `--flow experimental --time-varying
   --frames-per-step F` advances through the measured frames during an episode
   (`ExperimentalFlow(time_varying=True)`; larger `F` ⇒ smaller $\tau_{\text{flow}}$).
   Sweep `F` to locate the memoryless→recurrent transition.
3. **Measure epistemic behaviour**: with a filter over $\mathbf z$, correlate
   heading changes with flow-estimate uncertainty; AIF predicts probing spikes when
   uncertainty is high — visible as extra path curvature just after the flow shifts.
4. **Preferences vs rewards**: replace the shaped reward with an explicit
   observation prior $\tilde p(\mathbf o)$ peaked at the target and verify (via
   potential-shaping invariance) that the optimum is unchanged.

---

## 5. Summary

- The task is a **POMDP** whose hidden variable is the flow; the observation couples
  to the flow only through the **body's own motion** (embodiment as a sensor model).
- **Control as inference** casts optimal control as conditioning on optimality; its
  variational bound is max-ent RL, which **PPO approximates** (entropy bonus =
  temperature, clip = trust region). Partial observability pushes it onto the
  belief-MDP, where the value of information is implicit.
- **Active inference** scores *beliefs* against a generative model and preferred
  observations; its expected free energy makes the **epistemic drive explicit**,
  giving a first-principles reason for flow-probing behaviour.
- A **changing flow** augments the state with a slow flow latent, turns perception
  into **joint state–flow filtering**, and makes the epistemic terms **permanent**.
  Whether a memoryless policy suffices is decided by the ratio
  $\tau_{\text{flow}}/\tau_{\text{ctrl}}$ — a concrete, testable boundary in this
  codebase.

### References

- S. Levine, *Reinforcement Learning and Control as Probabilistic Inference*, 2018.
- E. Todorov, *General duality between optimal control and estimation*, CDC 2008.
- M. Toussaint, *Robot trajectory optimization using approximate inference*, ICML 2009.
- H. J. Kappen et al., *Optimal control as a graphical model inference problem*, 2012.
- K. Friston et al., *Active inference and epistemic value*, 2015.
- L. Da Costa et al., *Active inference on discrete state-spaces*, 2020.
- B. Millidge et al., *On the relationship between active inference and control as inference*, 2020.
- A. Y. Ng, D. Harada, S. Russell, *Policy invariance under reward transformations*, ICML 1999.
- D. Paul, F. Cichos et al., *Physical embodiment enables information processing beyond explicit flow sensing in active matter*, Sci. Adv. 2026.
