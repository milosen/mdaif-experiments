"""
T-maze toy experiment: Active Inference as Model-Based Policy Optimisation
==========================================================================
Three-way comparison on a POMDP T-maze (Da Costa et al. benchmark):

  1. DaCosta AIF  — exact discrete AIF (Da Costa et al. 2020): action selection
                    by EFE tree-search over action sequences, Bayes belief update.
  2. Grad-EFE     — tabular softmax policy trained offline (not per-episode)
                    by gradient descent on N_MDP with EFE functional, then
                    evaluated using the belief-weighted behaviour policy.
  3. RL-MBPO      — tabular softmax policy trained offline on discounted
                    extrinsic reward only, evaluated with belief-weighted policy.

Plus: Mirror-Descent EFE solver (replaces Frank-Wolfe) using multiplicative
weights updates on the policy, with the corrected discounted occupancy marginal
as the observation marginal for the policy-dependent reward.

Changes from previous version
------------------------------
* Comparison fairness: Grad-EFE and RL-MBPO now train once offline and act
  via the belief-weighted behaviour policy pi(a|h_t) = sum_s nu(s|h_t) pi(a|s),
  not via the true hidden state.
* Frank-Wolfe inner loop policy gradient corrected: added missing pi_sq factor
  for softmax parameterisation.
* Frank-Wolfe replaced by Mirror-Descent (multiplicative weights) which:
  - uses the discounted occupancy marginal q_{mu^gamma} directly (not a
    blended approximation of d^inf),
  - requires no inner RL loop (single multiplicative update per outer step),
  - has O(log|A| / (T * alpha)) convergence rate vs O(1/k) for FW.
* q_hat is no longer blended across outer iterations; it is recomputed fresh
  from the current policy's discounted occupancy at each step.
"""

from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "hpo", "plots"))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import torch as th
from tqdm import tqdm
from einops import einsum

from mdp import FiniteCMDP, TabularPolicy, N_MDP

# =============================================================================
# 1.  T-MAZE POMDP DEFINITION
# =============================================================================

N_LOC, N_CTX = 5, 2
N_S = N_LOC * N_CTX   # 10

GO_LEFT, GO_RIGHT, STAY = 0, 1, 2
N_A = 3

OBS_CUE_LEFT, OBS_CUE_RIGHT, OBS_NEUTRAL, OBS_REWARD, OBS_NO_REWARD = 0, 1, 2, 3, 4
N_O = 5

LOC_START, LOC_ARM_LEFT, LOC_ARM_RIGHT, LOC_END_LEFT, LOC_END_RIGHT = 0, 1, 2, 3, 4


def idx(loc: int, ctx: int) -> int:
    return loc * N_CTX + ctx


def build_transition() -> th.Tensor:
    """P[s', s, a] = Pr(s' | s, a).  Context never changes within an episode."""
    P = th.zeros(N_S, N_S, N_A)
    for c in range(N_CTX):
        s0 = idx(LOC_START, c)
        P[idx(LOC_ARM_LEFT,  c), s0, GO_LEFT]  = 1.
        P[idx(LOC_ARM_RIGHT, c), s0, GO_RIGHT] = 1.
        P[s0, s0, STAY] = 1.

        sl = idx(LOC_ARM_LEFT, c)
        P[idx(LOC_END_LEFT, c), sl, GO_LEFT]  = 1.
        P[idx(LOC_END_LEFT, c), sl, GO_RIGHT] = 1.
        P[sl, sl, STAY] = 1.

        sr = idx(LOC_ARM_RIGHT, c)
        P[idx(LOC_END_RIGHT, c), sr, GO_LEFT]  = 1.
        P[idx(LOC_END_RIGHT, c), sr, GO_RIGHT] = 1.
        P[sr, sr, STAY] = 1.

        for loc in (LOC_END_LEFT, LOC_END_RIGHT):
            s = idx(loc, c)
            P[s, s, :] = 1.

    return P   # (N_S, N_S, N_A)


def build_emission() -> th.Tensor:
    """E[o, s] = p(o | s).  Deterministic."""
    E = th.zeros(N_O, N_S)
    for c in range(N_CTX):
        E[OBS_CUE_LEFT  if c == 0 else OBS_CUE_RIGHT, idx(LOC_START, c)] = 1.
        E[OBS_NEUTRAL, idx(LOC_ARM_LEFT,  c)] = 1.
        E[OBS_NEUTRAL, idx(LOC_ARM_RIGHT, c)] = 1.
        E[OBS_REWARD,    idx(LOC_END_LEFT,  0)] = 1.
        E[OBS_NO_REWARD, idx(LOC_END_LEFT,  1)] = 1.
        E[OBS_NO_REWARD, idx(LOC_END_RIGHT, 0)] = 1.
        E[OBS_REWARD,    idx(LOC_END_RIGHT, 1)] = 1.
    return E   # (N_O, N_S)


# Log-preferences  log p̃(o)
PREF = 4.0
_log_pref_raw = th.tensor([-1., -1., -1., PREF, -PREF])
_log_pref_raw = _log_pref_raw - th.logsumexp(_log_pref_raw, dim=0)
LOG_PREF: th.Tensor = _log_pref_raw   # (N_O,)

P_mat = build_transition()   # (N_S, N_S, N_A)
E_mat = build_emission()     # (N_O, N_S)


# =============================================================================
# 2.  EFE FUNCTIONAL
# =============================================================================

EPS = 1e-8


def obs_marginal(d: th.Tensor) -> th.Tensor:
    """q_{mu^gamma}(o) = sum_{s,a} E(o|s) d(s,a)  for occupancy d: (..., N_S, N_A).

    When d is the discounted occupancy mu^gamma from N_MDP.d_pi(), this gives
    the discounted observation marginal q_{mu^gamma} used in the policy-dependent
    reward (Proposition 4.1 in the paper).
    """
    mu_s = d.sum(dim=-1)              # (..., N_S)
    return einsum(E_mat, mu_s, "o s, ... s -> ... o")   # (..., N_O)


def mutual_information_th(d: th.Tensor) -> th.Tensor:
    """I_mu(S;O) = H[q(o)] - E_mu[H[p(o|s)]].  d: (..., N_S, N_A)."""
    mu_s = d.sum(dim=-1)
    q_o = einsum(E_mat, mu_s, "o s, ... s -> ... o")
    H_qo = -(q_o * th.log(q_o + EPS)).sum(dim=-1)
    H_emit = -(E_mat * th.log(E_mat + EPS)).sum(dim=0)    # (N_S,)
    E_H = (mu_s * H_emit).sum(dim=-1)
    return H_qo - E_H


def efe_functional(d: th.Tensor) -> th.Tensor:
    """
    f(d) = -extrinsic - I_mu(S;O) - ambiguity  (to be MINIMISED).
    d: (batch, N_S, N_A) discounted occupancy measure mu^gamma.

    Matches Eq.(3) in the paper:
      f(mu^gamma) = -E_{q_{mu^gamma}}[log p~(o)] - I_{mu^gamma}(S;O)
                    - E_{mu^gamma}[H[p(o|s)]]
    The action entropy term is handled separately by N_MDP.
    """
    mu_s = d.sum(dim=-1)
    q_o = einsum(E_mat, mu_s, "o s, ... s -> ... o")

    # All three terms negated: we minimise, but each component is the
    # negative of the quantity we want to maximise (extrinsic, intrinsic, ambiguity).
    neg_extrinsic = -(q_o * LOG_PREF).sum(dim=-1)
    neg_intrinsic = -mutual_information_th(d)
    neg_ambiguity = (mu_s * (E_mat * th.log(E_mat + EPS)).sum(dim=0)).sum(dim=-1)

    return neg_extrinsic + neg_intrinsic + neg_ambiguity


def extrinsic_functional(d: th.Tensor) -> th.Tensor:
    """Pure extrinsic term only — the RL-MBPO objective (negated for minimisation)."""
    mu_s = d.sum(dim=-1)
    q_o = einsum(E_mat, mu_s, "o s, ... s -> ... o")
    return -(q_o * LOG_PREF).sum(dim=-1)


# =============================================================================
# 3.  BUILD ENVIRONMENTS
# =============================================================================

def uniform_belief() -> th.Tensor:
    """Uniform belief over (location=start, both contexts)."""
    mu = th.zeros(N_S)
    mu[idx(LOC_START, 0)] = 0.5
    mu[idx(LOC_START, 1)] = 0.5
    return mu


def make_efe_mdp(mu0: th.Tensor | None = None) -> N_MDP:
    if mu0 is None:
        mu0 = uniform_belief()
    return N_MDP(P=P_mat, f=efe_functional, mu=mu0, gamma=0.95)


def make_rl_mdp(mu0: th.Tensor | None = None) -> N_MDP:
    if mu0 is None:
        mu0 = uniform_belief()
    return N_MDP(P=P_mat, f=extrinsic_functional, mu=mu0, gamma=0.95)


# =============================================================================
# 4.  EXACT DA COSTA AIF
# =============================================================================

def belief_update(b: th.Tensor, action: int, obs: int) -> th.Tensor:
    """Bayes-optimal belief update."""
    T_a = P_mat[:, :, action]
    prior = T_a @ b
    likelihood = E_mat[obs, :]
    posterior = likelihood * prior
    posterior = posterior / (posterior.sum() + EPS)
    return posterior


def efe_tree(b: th.Tensor, depth: int, max_depth: int) -> float:
    """EFE tree search: returns min-EFE over future action sequences."""
    if depth >= max_depth:
        return 0.0
    best = float("inf")
    for a in range(N_A):
        T_a = P_mat[:, :, a]
        mu_next = T_a @ b
        q_o = E_mat @ mu_next
        neg_ext = -(q_o * LOG_PREF).sum().item()
        H_qo = -(q_o * th.log(q_o + EPS)).sum().item()
        H_emit_row = -(E_mat * th.log(E_mat + EPS)).sum(dim=0)
        E_H = (mu_next * H_emit_row).sum().item()
        neg_int = -(H_qo - E_H)
        g = neg_ext + neg_int
        g_future = efe_tree(mu_next, depth + 1, max_depth)
        if g + g_future < best:
            best = g + g_future
    return best


def dacosta_action(b: th.Tensor, remaining: int) -> int:
    """Select action minimising EFE (1-step + shallow lookahead)."""
    best_a, best_g = 0, float("inf")
    lookahead = min(remaining - 1, 2)
    for a in range(N_A):
        T_a = P_mat[:, :, a]
        mu_next = T_a @ b
        q_o = E_mat @ mu_next
        neg_ext = -(q_o * LOG_PREF).sum().item()
        H_qo = -(q_o * th.log(q_o + EPS)).sum().item()
        H_emit_row = -(E_mat * th.log(E_mat + EPS)).sum(dim=0)
        E_H = (mu_next * H_emit_row).sum().item()
        neg_int = -(H_qo - E_H)
        g = neg_ext + neg_int + efe_tree(mu_next, 1, lookahead + 1)
        if g < best_g:
            best_g, best_a = g, a
    return best_a


class TMazeEnv:
    def __init__(self, horizon: int = 4, rng: np.random.Generator | None = None):
        self.horizon = horizon
        self.rng = rng or np.random.default_rng(0)

    def reset(self):
        ctx = self.rng.integers(0, N_CTX)
        self._s = idx(LOC_START, ctx)
        self._t = 0
        obs = int(th.argmax(E_mat[:, self._s]))
        return obs, self._s

    def step(self, a: int):
        probs = P_mat[:, self._s, a].numpy()
        self._s = int(self.rng.choice(N_S, p=probs))
        self._t += 1
        obs = int(th.argmax(E_mat[:, self._s]))
        r = 1.0 if obs == OBS_REWARD else (-1.0 if obs == OBS_NO_REWARD else 0.0)
        done = self._t >= self.horizon
        return obs, r, done


def run_dacosta(n_episodes: int, horizon: int = 4) -> np.ndarray:
    """Run exact DaCosta AIF with Bayes belief update and EFE tree search."""
    env = TMazeEnv(horizon, rng=np.random.default_rng(1))
    rewards = []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        b = th.ones(N_S) / N_S
        b = belief_update(b, STAY, obs)
        ep_r = 0.0
        for t in range(horizon):
            a = dacosta_action(b, horizon - t)
            obs, r, done = env.step(a)
            ep_r += r
            if not done:
                b = belief_update(b, a, obs)
        rewards.append(ep_r)
    return np.array(rewards)


# =============================================================================
# 5.  BEHAVIOUR POLICY HELPER
# =============================================================================

def belief_weighted_action(
    pi_np: np.ndarray,       # (N_S, N_A) latent policy
    belief: th.Tensor,       # (N_S,) current belief
    rng: np.random.Generator,
) -> int:
    """
    Execute behaviour policy: pi(a|h_t) = sum_s nu(s|h_t) pi(a|s).

    This is the correct way to deploy a latent-state policy in a POMDP:
    the agent never observes s directly; it marginalises over its belief.
    """
    b_np = belief.numpy()                         # (N_S,)
    action_probs = b_np @ pi_np                   # (N_A,)  = sum_s b(s) pi(a|s)
    action_probs = np.clip(action_probs, 0, None)
    action_probs /= action_probs.sum() + 1e-8
    return int(rng.choice(N_A, p=action_probs))


# =============================================================================
# 6.  GRADIENT-BASED EFE (AIF-MBPO) — offline training, belief-weighted eval
# =============================================================================

def train_policy_grad(
    mdp: N_MDP,
    n_steps: int = 500,
    lr: float = 0.2,
) -> TabularPolicy:
    """
    Train a tabular softmax policy by gradient descent on mdp.f(d_pi).
    Policy is trained once offline with uniform initial belief.
    """
    policy = TabularPolicy(mdp, n_policies=1, init_mode="uniform")
    for _ in range(n_steps):
        pi = policy()
        loss = mdp.f(mdp.d_pi(pi)).sum()
        policy.theta.grad = None
        loss.backward()
        with th.no_grad():
            policy.theta -= lr * policy.theta.grad
    return policy


def run_grad_efe(
    n_episodes: int,
    horizon: int = 4,
    n_steps: int = 500,
    lr: float = 0.2,
) -> np.ndarray:
    """
    Train EFE policy once offline, evaluate using belief-weighted behaviour policy.
    Belief is updated from observations via Bayes rule at each step.
    """
    # --- offline training ---
    mdp = make_efe_mdp(uniform_belief())
    policy = train_policy_grad(mdp, n_steps=n_steps, lr=lr)
    pi_np = policy().detach().squeeze(0).numpy().T   # (N_S, N_A)

    # --- evaluation ---
    env = TMazeEnv(horizon, rng=np.random.default_rng(2))
    rng = np.random.default_rng(42)
    rewards = []
    for ep in range(n_episodes):
        obs, _ = env.reset()
        b = th.ones(N_S) / N_S
        b = belief_update(b, STAY, obs)
        ep_r = 0.0
        for t in range(horizon):
            # act via belief-weighted policy — no access to true state
            a = belief_weighted_action(pi_np, b, rng)
            obs, r, done = env.step(a)
            ep_r += r
            if not done:
                b = belief_update(b, a, obs)
        rewards.append(ep_r)
    return np.array(rewards)


# =============================================================================
# 7.  RL-MBPO (extrinsic only) — offline training, belief-weighted eval
# =============================================================================

def run_rl_mbpo(
    n_episodes: int,
    horizon: int = 4,
    n_steps: int = 500,
    lr: float = 0.2,
) -> np.ndarray:
    """
    Train extrinsic-only policy once offline, evaluate with belief-weighted policy.
    """
    mdp = make_rl_mdp(uniform_belief())
    policy = train_policy_grad(mdp, n_steps=n_steps, lr=lr)
    pi_np = policy().detach().squeeze(0).numpy().T   # (N_S, N_A)

    env = TMazeEnv(horizon, rng=np.random.default_rng(3))
    rng = np.random.default_rng(43)
    rewards = []
    for ep in range(n_episodes):
        obs, _ = env.reset()
        b = th.ones(N_S) / N_S
        b = belief_update(b, STAY, obs)
        ep_r = 0.0
        for t in range(horizon):
            a = belief_weighted_action(pi_np, b, rng)
            obs, r, done = env.step(a)
            ep_r += r
            if not done:
                b = belief_update(b, a, obs)
        rewards.append(ep_r)
    return np.array(rewards)


# =============================================================================
# 8.  MIRROR DESCENT EFE (replaces Frank-Wolfe)
# =============================================================================

def compute_q_function(
    pi: th.Tensor,       # (N_A, N_S) policy
    r_s: th.Tensor,      # (N_S,) state-dependent reward
    gamma: float,
) -> th.Tensor:
    """
    Compute Q^{r_mu}(s,a) for a fixed state reward r_mu(s) under policy pi.

    Solves the Bellman system exactly:
      V(s)    = sum_a pi(a|s) Q(s,a)
      Q(s,a)  = r_mu(s) + gamma * sum_{s'} P(s'|s,a) V(s')

    Substituting:
      V = r_mu + gamma * P_pi V   =>   (I - gamma * P_pi) V = r_mu
    where P_pi[s', s] = sum_a pi(a|s) P(s'|s,a).

    Then Q(s,a) = r_mu(s) + gamma * sum_{s'} P(s'|s,a) V(s').

    Returns Q: (N_S, N_A).
    """
    # P_pi[s', s] = sum_a pi(a|s) P(s'|s,a)
    # P_mat: (N_S, N_S, N_A)  ->  P_mat[sp, s, a]
    # pi:    (N_A, N_S)
    P_pi = einsum(pi, P_mat, "a s, sp s a -> sp s")   # (N_S, N_S)

    # Solve (I - gamma * P_pi^T) V = r_mu
    # Note: we want V = (I - gamma * P_pi)^{-1} r_mu where P_pi acts on
    # distributions (left-multiply). Since V(s) = sum_{s'} [P_pi]_{s,s'} V(s')
    # uses the transpose, we solve (I - gamma * P_pi.T) V = r_mu.
    I = th.eye(N_S)
    V = th.linalg.solve(I - gamma * P_pi.T, r_s)      # (N_S,)

    # Q(s,a) = r_mu(s) + gamma * sum_{s'} P(s'|s,a) V(s')
    # einsum: P_mat[sp, s, a] * V[sp] -> (s, a)
    Q = r_s.unsqueeze(-1) + gamma * einsum(
        P_mat, V, "sp s a, sp -> s a"
    )                                                   # (N_S, N_A)
    return Q


def mirror_descent_efe(
    mu0: th.Tensor,
    n_outer: int = 40,
    step_size: float = 1.0,
    gamma: float = 0.95,
) -> tuple[np.ndarray, list]:
    """
    Mirror-Descent EFE Minimisation (multiplicative weights on Q-values).

    At each outer step k:
      1. Compute q_{mu^gamma}(o) from the discounted occupancy of the current
         policy via N_MDP.d_pi().  This gives the correct discounted marginal
         mu^gamma = (1-gamma) sum_tau gamma^(tau-t) mu^tau, recomputed fresh
         each iteration -- no blending of q across outer steps.

      2. Compute the policy-dependent reward (functional gradient of EFE):
           r_mu(s) = r_ext(s) + r_amb(s) + r_int^mu(s)
         where:
           r_ext(s)   = sum_o p(o|s) log p~(o)                     [fixed]
           r_amb(s)   = H[p(o|s)]                                    [fixed]
           r_int^mu(s) = -sum_o p(o|s) log q_{mu^gamma}(o) - 1     [policy-dep.]

      3. Compute the Q-function of the linearised MDP with reward r_mu(s):
           Q^{r_mu}(s,a) = r_mu(s) + gamma * sum_{s'} P(s'|s,a) V^{r_mu}(s')
         solved exactly via the Bellman system under the current policy pi^(k).
         This propagates the reward signal through the dynamics so that
         Q(s, go_left) != Q(s, go_right) even when r_mu depends only on s --
         different actions lead to different future states with different rewards.

      4. Mirror descent (KL-geometry) update using Q-values:
           log pi^(k+1)(a|s) = log pi^(k)(a|s) + alpha * Q^{r_mu}(s,a)
           pi^(k+1)(a|s)     = softmax_a(log pi^(k)(a|s) + alpha * Q^{r_mu}(s,a))
         This is the natural policy gradient / multiplicative weights step with
         Q-values. Actions at each state are now properly differentiated.

    Convergence: O(log|A| / (T * alpha)) from standard mirror descent analysis.
    No inner RL loop required -- one Bellman solve per outer step.
    """
    mdp = make_efe_mdp(mu0)

    # initialise with uniform policy (logits = 0)
    logits = th.zeros(1, N_A, N_S)   # (1, N_A, N_S)

    # fixed reward components
    r_ext  = E_mat.T @ LOG_PREF                                # (N_S,)
    H_emit = -(E_mat * th.log(E_mat + EPS)).sum(dim=0)        # (N_S,)
    r_fixed = r_ext + H_emit                                   # (N_S,)

    efe_history = []

    for k in range(n_outer):
        with th.no_grad():
            pi = th.softmax(logits, dim=1)                     # (1, N_A, N_S)
            pi_sq = pi.squeeze(0)                              # (N_A, N_S)

            # --- Step 1: discounted occupancy observation marginal ---
            d = mdp.d_pi(pi)                                   # (1, N_S, N_A)
            q_mu_gamma = obs_marginal(d).squeeze(0)            # (N_O,)

            # --- Step 2: policy-dependent reward r_mu(s) ---
            r_int = -(E_mat.T @ th.log(q_mu_gamma + EPS)) - 1.  # (N_S,)
            r_mu  = r_fixed + r_int                            # (N_S,)

            # --- Step 3: Q-function of linearised MDP ---
            Q = compute_q_function(pi_sq, r_mu, gamma)        # (N_S, N_A)

            # --- Step 4: KL mirror descent update using Q-values ---
            # logits shape: (1, N_A, N_S); Q shape: (N_S, N_A) -> transpose
            logits = logits + step_size * Q.T.unsqueeze(0)    # (1, N_A, N_S)

            # --- track EFE ---
            pi_new = th.softmax(logits, dim=1)
            efe_val = mdp.f(mdp.d_pi(pi_new)).item()
            efe_history.append(efe_val)

    pi_final = th.softmax(logits, dim=1).squeeze(0).numpy().T   # (N_S, N_A)
    return pi_final, efe_history


# =============================================================================
# 9.  ANALYSIS: EFE LANDSCAPE AND CONVEXITY
# =============================================================================

def efe_landscape():
    """EFE vs. policy parameter theta (left-bias vs. right-bias)."""
    mu0 = uniform_belief()
    mdp_efe = make_efe_mdp(mu0)
    mdp_rl  = make_rl_mdp(mu0)
    n_pts = 60
    thetas_vals = np.linspace(-4, 4, n_pts)
    efe_out, rl_out, mi_out = [], [], []

    for theta_v in thetas_vals:
        logits = th.zeros(1, N_A, N_S)
        logits[0, GO_LEFT,  :] =  theta_v
        logits[0, GO_RIGHT, :] = -theta_v
        pi = th.softmax(logits, dim=1)
        d  = mdp_efe.d_pi(pi)
        efe_out.append(mdp_efe.f(d).item())
        rl_out.append(mdp_rl.f(d).item())
        mi_out.append(mutual_information_th(d).item())

    return thetas_vals, np.array(efe_out), np.array(rl_out), np.array(mi_out)


def convexity_check():
    """Show f(alpha*d_L + (1-alpha)*d_R) <= chord — convexity in occupancy."""
    mu0 = uniform_belief()
    mdp = make_efe_mdp(mu0)

    logits_L = th.zeros(1, N_A, N_S); logits_L[0, GO_LEFT,  :] = 6.
    logits_R = th.zeros(1, N_A, N_S); logits_R[0, GO_RIGHT, :] = 6.
    pi_L = th.softmax(logits_L, dim=1)
    pi_R = th.softmax(logits_R, dim=1)
    d_L = mdp.d_pi(pi_L)
    d_R = mdp.d_pi(pi_R)

    alphas = np.linspace(0, 1, 50)
    f_mix, f_conv = [], []
    fL = mdp.f(d_L).item()
    fR = mdp.f(d_R).item()

    for alpha in alphas:
        pi_mix = alpha * pi_L + (1 - alpha) * pi_R
        d_mix = mdp.d_pi(pi_mix)
        f_mix.append(mdp.f(d_mix).item())

        d_blend = alpha * d_L + (1 - alpha) * d_R
        f_conv.append(mdp.f(d_blend).item())

    chord = np.array([alpha * fL + (1 - alpha) * fR for alpha in alphas])
    return alphas, np.array(f_mix), np.array(f_conv), chord


# =============================================================================
# 10.  MAIN
# =============================================================================

def main():
    HORIZON    = 4
    N_EPISODES = 150

    print("1/5  DaCosta AIF (exact)...")
    r_dacosta = run_dacosta(N_EPISODES, HORIZON)

    print("2/5  Gradient EFE (AIF-MBPO, offline + belief-weighted)...")
    r_grad_efe = run_grad_efe(N_EPISODES, HORIZON, n_steps=500, lr=0.2)

    print("3/5  RL-MBPO (extrinsic only, offline + belief-weighted)...")
    r_rl_mbpo = run_rl_mbpo(N_EPISODES, HORIZON, n_steps=500, lr=0.2)

    print("4/5  Mirror-Descent EFE solver...")
    mu0 = uniform_belief()
    pi_md, md_history = mirror_descent_efe(mu0, n_outer=40, step_size=1.0)

    print("5/5  EFE landscape + convexity analysis...")
    thetas_v, efe_l, rl_l, mi_l = efe_landscape()
    alphas, f_mix, f_conv, chord = convexity_check()

    # ── Final policies for comparison panels ──────────────────────────────────
    mu0 = uniform_belief()
    mdp_efe = make_efe_mdp(mu0)
    mdp_rl  = make_rl_mdp(mu0)
    pol_efe = train_policy_grad(mdp_efe, n_steps=500, lr=0.2)
    pol_rl  = train_policy_grad(mdp_rl,  n_steps=500, lr=0.2)
    pi_efe_np = pol_efe().detach().squeeze(0).numpy().T   # (N_S, N_A)
    pi_rl_np  = pol_rl().detach().squeeze(0).numpy().T

    # ── PLOTTING ──────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(16, 11))
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    W = 15
    def smooth(x): return np.convolve(x, np.ones(W)/W, mode="valid")
    sm = np.arange(W, N_EPISODES + 1)

    # A: learning curves
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(sm, smooth(r_dacosta),  color="steelblue",   lw=2, label="DaCosta AIF")
    ax1.plot(sm, smooth(r_grad_efe), color="darkorange",  lw=2, label="Grad-EFE (ours)")
    ax1.plot(sm, smooth(r_rl_mbpo),  color="forestgreen", lw=2, label="RL-MBPO")
    ax1.axhline(1.0, ls="--", color="gray", alpha=0.5, label="Oracle (+1)")
    ax1.axhline(-1.0, ls=":", color="gray", alpha=0.4, label="Random (-1)")
    ax1.set_xlabel("Episode"); ax1.set_ylabel("Episode reward")
    ax1.set_title("A.  T-maze learning curves")
    ax1.legend(fontsize=8)

    # B: EFE landscape
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(thetas_v, efe_l, color="darkorange", lw=2, label="EFE")
    ax2.plot(thetas_v, rl_l,  color="forestgreen", lw=2, ls="--", label="Extrinsic")
    ax2.plot(thetas_v, -mi_l, color="purple", lw=1.5, ls=":", label=r"$-I_\mu(S;O)$")
    ax2.set_xlabel(r"$\theta$ (left$\leftarrow\rightarrow$right)")
    ax2.set_ylabel("Objective")
    ax2.set_title(r"B.  EFE landscape vs. policy bias $\theta$")
    ax2.legend(fontsize=8)

    # C: convexity
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.plot(alphas, f_mix,  color="darkorange", lw=2,
             label=r"$f(\pi_{\rm mix})$ — policy blend")
    ax3.plot(alphas, f_conv, color="navy",       lw=2, ls="--",
             label=r"$f(\alpha d_L+(1-\alpha)d_R)$ — occ. blend")
    ax3.plot(alphas, chord,  color="gray",       lw=1, ls=":",
             label="Chord (Jensen bound)")
    ax3.set_xlabel(r"$\alpha$"); ax3.set_ylabel("EFE")
    ax3.set_title("C.  EFE convexity in occupancy\n(occ. blend ≤ chord ✓)")
    ax3.legend(fontsize=7)

    # D: Mirror-Descent convergence
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.plot(md_history, color="darkorange", lw=2, marker="o", ms=4)
    ax4.set_xlabel("Outer iteration $k$")
    ax4.set_ylabel("Discounted EFE")
    ax4.set_title("D.  Mirror-Descent EFE convergence\n"
                  r"($q_{\mu^\gamma}$ from discounted occupancy)")

    # E: policy at start state (ctx=0, correct = go left)
    ax5 = fig.add_subplot(gs[1, 1])
    s0 = idx(LOC_START, 0)
    x = np.arange(N_A); w = 0.25
    ax5.bar(x - w, pi_efe_np[s0], w, label="Grad-EFE", color="darkorange", alpha=0.85)
    ax5.bar(x,     pi_rl_np[s0],  w, label="RL-MBPO",  color="forestgreen", alpha=0.85)
    ax5.bar(x + w, pi_md[s0],     w, label="MD-EFE",   color="navy",       alpha=0.85)
    ax5.set_xticks(x); ax5.set_xticklabels(["Go Left", "Go Right", "Stay"])
    ax5.set_ylabel("Probability"); ax5.set_ylim(0, 1)
    ax5.set_title("E.  Policy at start (ctx=0)\ncorrect = Go Left")
    ax5.legend(fontsize=8)

    # F: MI along rollout
    ax6 = fig.add_subplot(gs[1, 2])
    for label, pi_np, col, ls in [
        ("Grad-EFE", pi_efe_np, "darkorange", "-"),
        ("RL-MBPO",  pi_rl_np,  "forestgreen", "--"),
        ("MD-EFE",   pi_md,     "navy",        ":"),
    ]:
        pi_sa = th.tensor(pi_np, dtype=th.float32)       # (N_S, N_A)
        T_pi = einsum(pi_sa, P_mat, "s a, sp s a -> sp s")
        mu_cur = uniform_belief().clone()
        mi_seq = []
        for _ in range(HORIZON):
            mu_cur = T_pi @ mu_cur
            d_tmp = (mu_cur.unsqueeze(-1) * pi_sa).unsqueeze(0)
            mi_seq.append(mutual_information_th(d_tmp).item())
        ax6.plot(range(1, HORIZON+1), mi_seq, lw=2, ls=ls, color=col, label=label)
    ax6.set_xlabel("Rollout step $\\tau$")
    ax6.set_ylabel(r"$I_\mu(S;O)$")
    ax6.set_title("F.  Mutual information along rollout\n(epistemic drive)")
    ax6.legend(fontsize=8)

    fig.suptitle(
        "T-maze: Active Inference as Model-Based Policy Optimisation\n"
        "DaCosta AIF  |  Gradient-EFE  |  RL-MBPO  |  Mirror-Descent EFE",
        fontsize=12, fontweight="bold",
    )

    os.makedirs("out", exist_ok=True)
    out = "out/tmaze_results.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\nSaved → {out}")
    plt.show()

    print("\n" + "="*55)
    print("Mean episode reward (last 50 episodes)")
    print("="*55)
    for name, r in [
        ("DaCosta AIF", r_dacosta),
        ("Grad-EFE",    r_grad_efe),
        ("RL-MBPO",     r_rl_mbpo),
    ]:
        print(f"  {name:<18}  {np.mean(r[-50:]):+.3f}  ±  {np.std(r[-50:]):.3f}")
    print(f"\n  Mirror-Descent EFE: {md_history[-1]:.4f}  (init: {md_history[0]:.4f})")

    # Belief-weighted evaluation of MD policy
    pi_md_th = th.tensor(pi_md, dtype=th.float32)
    env_eval = TMazeEnv(HORIZON, rng=np.random.default_rng(99))
    rng_eval = np.random.default_rng(100)
    md_rewards = []
    for _ in range(N_EPISODES):
        obs, _ = env_eval.reset()
        b = th.ones(N_S) / N_S
        b = belief_update(b, STAY, obs)
        ep_r = 0.0
        for t in range(HORIZON):
            a = belief_weighted_action(pi_md, b, rng_eval)
            obs, r, done = env_eval.step(a)
            ep_r += r
            if not done:
                b = belief_update(b, a, obs)
        md_rewards.append(ep_r)
    print(f"  MD-EFE (eval)   "
          f"  {np.mean(md_rewards[-50:]):+.3f}  ±  {np.std(md_rewards[-50:]):.3f}")


if __name__ == "__main__":
    main()