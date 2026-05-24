"""
Active Inference as Model-Based Policy Optimisation — toy experiments
=====================================================================

Two self-contained demonstrations.

──────────────────────────────────────────────────────────────────────
PART A  |  2-state POMDP — world model drift under VFE minimisation
──────────────────────────────────────────────────────────────────────
True model:  P_TRUE = [[1,0],[0,1]] for stay; [[0,1],[1,0]] for switch
             E_TRUE = identity  (obs = state)
Initial wrong model:  P̂_0 = opposite of truth (switch belief when staying)
                      Ê_0  = near-uniform (confuses states)
The agent minimises VFE (= negative log-likelihood on a fixed dataset),
and the occupancy polytope of M̂ in (d(s₀,a₀), d(s₁,a₀)) space drifts
from the wrong initial polytope toward the true one.

──────────────────────────────────────────────────────────────────────
PART B  |  5×5 gridworld — AIF vs RL-MBPO comparison
──────────────────────────────────────────────────────────────────────
Grid (row 0 = top):
  G (state  2): goal  — unique "goal" observation,  strongly preferred
  D (state 12): dark room — UNIFORM emission p(o|D)=½ over two obs,
                so H[p(o|D)] = log 2 is maximal → high ambiguity reward
  S (state 22): start (bottom-centre)

Four methods compared on the known model:
  1. RL-MBPO       — gradient descent on extrinsic reward only
  2. Grad-EFE      — gradient descent on full EFE (extrinsic + ambiguity + MI)
  3. Mirror-Descent EFE — Algorithm 1 revised: Q-function-based multiplicative
                    weights update with fresh discounted occupancy marginal
                    q_{mu^gamma} computed from current policy each outer step
                    (not blended across iterations).
  4. DaCosta AIF   — proper policy-tree EFE minimisation, T-step horizon
                     Q(π) ∝ exp(-G(π)) over all action sequences (Da Costa 2020)

Key insight: AIF methods (Grad-EFE, MD-EFE, DaCosta) reward the ambiguity term
  r_amb(s) = H[p(o|s)]  (maximal at D, zero at G and most other states).
  RL-MBPO ignores this term entirely → different occupancy distributions.
  The MI term I_μ(S;O) only matters when μ mixes states with different
  emissions — it is negligible for near-deterministic policies.

Policy format: π[batch, action, state]  (einops convention from mdp.py)

Changes from previous version
------------------------------
* frank_wolfe_grid replaced by mirror_descent_grid using:
  - Q-function-based multiplicative weights update (not raw reward logit shift)
  - fresh q_{mu^gamma} from current policy's discounted occupancy each outer
    step (not convex-combination-blended across iterations)
  - no inner gradient-descent loop: one exact Bellman solve per outer step
"""

from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch as th
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.spatial import ConvexHull
from einops import einsum

from mdp import FiniteCMDP, get_policy_grid, P_TWO_STATE, p_grid_action

try:
    from grid import plot_state_function as _psf
    def plot_state_fn(rho, adj, ax, cmap="Blues"):
        return _psf(rho, adj, ax=ax, cmap=cmap)
except Exception:
    def plot_state_fn(rho, adj, ax, cmap="Blues"):
        return ax.imshow(rho, cmap=cmap, origin="upper")

mpl.rcParams.update({
    "text.usetex": False,
    "font.family": "sans-serif",
    "axes.labelsize": 9, "axes.titlesize": 10,
    "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
})

EPS   = 1e-8
GAMMA = 0.90
C_RL  = "#4878D0"
C_EFE = "#EE854A"
C_MD  = "#6ACC65"
C_DC  = "#D65F5F"

os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"), exist_ok=True)


# =============================================================================
# PART A — 2-state world model drift
# =============================================================================

P_TRUE_2S = P_TWO_STATE.float()
E_TRUE_2S = th.eye(2).float()
MU_2S     = th.tensor([0.5, 0.5])


def vfe_loss(log_P: th.Tensor, log_E: th.Tensor,
             obs: th.Tensor, acts: th.Tensor) -> th.Tensor:
    """Negative log-likelihood — sum of emission and transition log-probs."""
    ll = log_E[obs, obs].sum()
    ll = ll + sum(log_P[obs[t], obs[t-1], acts[t]]
                  for t in range(1, len(obs)))
    return -ll


def generate_trajectory(T: int = 3000, seed: int = 0) -> tuple:
    rng = np.random.default_rng(seed)
    P = P_TRUE_2S.numpy()
    s = rng.integers(0, 2)
    obs_list, act_list = [], []
    for t in range(T):
        a = int(rng.random() > 0.8)
        s = rng.choice(2, p=P[:, s, a])
        obs_list.append(s); act_list.append(a)
    return (th.tensor(obs_list, dtype=th.long),
            th.tensor(act_list, dtype=th.long))


def run_vfe_learning(n_steps: int = 200, lr: float = 0.05) -> tuple:
    obs, acts = generate_trajectory()
    grid = get_policy_grid(80)

    logit_P = th.nn.Parameter(th.tensor([
        [[-3.,  3.], [ 3., -3.]],
        [[ 3., -3.], [-3.,  3.]],
    ], dtype=th.float32))

    logit_E = th.nn.Parameter(th.tensor([[ 3., -3.],
                                          [-3.,  3.]], dtype=th.float32))

    opt = th.optim.Adam([logit_P, logit_E], lr=lr)
    save_at = {0, n_steps // 4, n_steps // 2, n_steps}
    snapshots = {}

    for step in range(n_steps + 1):
        if step in save_at:
            with th.no_grad():
                P_hat = th.softmax(logit_P, dim=0)
                E_hat = th.softmax(logit_E, dim=0)
                env_h = FiniteCMDP(P=P_hat, mu=MU_2S, gamma=GAMMA)
                snapshots[step] = {
                    "P_hat": P_hat.clone(), "E_hat": E_hat.clone(),
                    "d": env_h.d_pi(grid).detach(),
                    "step": step,
                }
        if step == n_steps:
            break
        opt.zero_grad()
        vfe_loss(th.log_softmax(logit_P, dim=0),
                 th.log_softmax(logit_E, dim=0), obs, acts).backward()
        opt.step()

    env_true = FiniteCMDP(P=P_TRUE_2S, mu=MU_2S, gamma=GAMMA)
    return snapshots, env_true.d_pi(grid).detach()


def fill_hull(ax, xs, ys, color, alpha_fill=0.25, alpha_edge=0.9,
              lw=1.5, ls="-", label=None, zorder=2):
    pts = np.stack([xs, ys], axis=1)
    try:
        hull = ConvexHull(pts)
        v = np.append(hull.vertices, hull.vertices[0])
        ax.fill(pts[hull.vertices, 0], pts[hull.vertices, 1],
                color=color, alpha=alpha_fill, zorder=zorder)
        ax.plot(pts[v, 0], pts[v, 1], color=color, alpha=alpha_edge,
                lw=lw, ls=ls, label=label, zorder=zorder + 1)
    except Exception:
        ax.scatter(xs, ys, color=color, s=1, alpha=0.3, label=label)


def plot_partA(axs: list, snapshots: dict, d_true: th.Tensor):
    steps       = sorted(snapshots.keys())
    n_last      = steps[-1]
    step_colors = ["#bbbbbb", "#EE854A", "#D65F5F", "#4878D0"]
    xt = d_true[:, 0, 0].numpy()
    yt = d_true[:, 1, 0].numpy()
    pad = 0.04; lim = max(xt.max(), yt.max()) + pad

    ax_ov = axs[-1]
    fill_hull(ax_ov, xt, yt, "#333333", alpha_fill=0.08, alpha_edge=0.55,
              lw=1.5, ls="--", label="True M", zorder=1)

    for i, (step, col) in enumerate(zip(steps, step_colors)):
        d  = snapshots[step]["d"]
        xs = d[:, 0, 0].numpy(); ys = d[:, 1, 0].numpy()
        ax = axs[i]
        fill_hull(ax, xt, yt, "#333333", alpha_fill=0.07, alpha_edge=0.35,
                  lw=1.2, ls="--", label="True M")
        fill_hull(ax, xs, ys, col, alpha_fill=0.35, alpha_edge=0.92,
                  lw=1.8, label=r"$\hat{M}$")
        ax.set_xlim(-pad, lim); ax.set_ylim(-pad, lim)
        ax.set_xlabel(r"$d(s_0, a_0)$"); ax.set_ylabel(r"$d(s_1, a_0)$")
        ax.set_title(f"VFE step {step}")
        ax.legend(fontsize=7, loc="upper right"); ax.set_aspect("equal")
        fill_hull(ax_ov, xs, ys, col, alpha_fill=0.18, alpha_edge=0.85,
                  lw=1.5, label=f"step {step}", zorder=i + 2)

    ax_ov.set_xlim(-pad, lim); ax_ov.set_ylim(-pad, lim)
    ax_ov.set_xlabel(r"$d(s_0, a_0)$"); ax_ov.set_ylabel(r"$d(s_1, a_0)$")
    ax_ov.set_title("Polytope drift (outer loop)\n" + r"$\hat{M}\to M$ as VFE$\to$0")
    ax_ov.legend(fontsize=6.5, loc="upper right", ncol=2); ax_ov.set_aspect("equal")

    P_fin = snapshots[n_last]["P_hat"]
    P_err = (P_fin - P_TRUE_2S).abs().max().item()
    print(f"  Part A: max |P̂ - P_true| at step {n_last}: {P_err:.4f}")


# =============================================================================
# PART B — gridworld
# =============================================================================

N = 5
GOAL_STATE  = 2
DARK1_STATE = 11
DARK2_STATE = 13
START_STATE = 22
DARK_STATES = (DARK1_STATE, DARK2_STATE)

N_OBS_GRID  = 6
OBS_GOAL    = 0
OBS_DARK_A  = 1
OBS_DARK_B  = 2
OBS_NEUTRAL = 3
OBS_START   = 4
OBS_NEAR_G  = 5

_NT = 15
def _state_xy(s: int) -> tuple[int, int]:
    r, c = s // N, s % N
    return (1 + _NT * c + _NT // 2, 1 + _NT * r + _NT // 2)


def build_grid_emission() -> th.Tensor:
    E = th.zeros(N_OBS_GRID, N * N)
    for s in range(N * N):
        if   s == GOAL_STATE:  E[OBS_GOAL, s]    = 1.
        elif s in DARK_STATES: E[OBS_DARK_A, s]  = 0.5; E[OBS_DARK_B, s] = 0.5
        elif s == START_STATE: E[OBS_START, s]   = 1.
        else:                  E[OBS_NEUTRAL, s] = 1.
    return E


_lp = th.full((N_OBS_GRID,), -1.0)
_lp[OBS_GOAL]   = 5.0
_lp[OBS_DARK_A] = 1.5
_lp[OBS_DARK_B] = 1.5
LOG_PREF_GRID = _lp - th.logsumexp(_lp, dim=0)

E_GRID = build_grid_emission()
_H_EMIT = -(E_GRID * th.log(E_GRID + EPS)).sum(0)   # (N*N,) emission entropy per state


def _fix_P(P: th.Tensor, n: int) -> th.Tensor:
    P = P.clone()
    for s in range(n * n):
        for a in range(P.shape[2]):
            if P[:, s, a].sum() == 0:
                P[s, s, a] = 1.
    return P

P_GRID = _fix_P(p_grid_action(N, N).float(), N)


def make_grid_env() -> FiniteCMDP:
    mu = th.zeros(N * N); mu[START_STATE] = 1.
    return FiniteCMDP(P=P_GRID, mu=mu, gamma=GAMMA)


# ── EFE and RL functionals ────────────────────────────────────────────────────

def _obs_marginal_from_mu(mu_s: th.Tensor) -> th.Tensor:
    """q_{mu^gamma}(o) = E · mu_s(s).  mu_s: (..., N*N)."""
    return einsum(E_GRID, mu_s, "o s, ... s -> ... o")


def _obs_marginal_from_d(d: th.Tensor) -> th.Tensor:
    """q_{mu^gamma}(o) from state-action occupancy d: (..., N*N, N_A)."""
    return _obs_marginal_from_mu(d.sum(-1))


def grid_efe(d: th.Tensor) -> th.Tensor:
    """
    f(d) = -extrinsic - I_mu(S;O) - ambiguity  [to be MINIMISED].
    d: (..., N*N, N_A) discounted state-action occupancy mu^gamma.
    """
    mu_s    = d.sum(-1)
    q_o     = _obs_marginal_from_mu(mu_s)
    neg_ext = -(q_o * LOG_PREF_GRID).sum(-1)
    H_qo    = -(q_o * th.log(q_o + EPS)).sum(-1)
    E_H     = (mu_s * _H_EMIT).sum(-1)
    neg_int = -(H_qo - E_H)    # -I_mu(S;O)
    neg_amb = -E_H              # -E_mu[H[p(o|s)]]
    return neg_ext + neg_int + neg_amb


def grid_rl(d: th.Tensor) -> th.Tensor:
    """Extrinsic reward only."""
    mu_s = d.sum(-1)
    return -(_obs_marginal_from_mu(mu_s) * LOG_PREF_GRID).sum(-1)


# ── Policy gradient (Grad-EFE and RL-MBPO) ───────────────────────────────────

def train_policy(env: FiniteCMDP, objective,
                 n_steps: int = 1500, lr: float = 0.12) -> th.Tensor:
    """Minimise objective(d_pi) by SGD on tabular softmax logits."""
    theta = th.nn.Parameter(th.zeros(1, env.n_actions, env.n_states))
    opt   = th.optim.SGD([theta], lr=lr)
    for _ in range(n_steps):
        pi   = th.softmax(theta, dim=1)
        loss = objective(env.d_pi(pi)).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    return th.softmax(theta, dim=1).detach()


# ── MD-CURL: finite-horizon Mirror Descent (Chandak et al. 2023) ─────────────
#
# Solves finite-horizon EFE J(π̂) = Σ_{τ=1}^T G_τ = Σ_τ f_τ(μ_τ^π) where
# μ_τ^π(s) is the step-τ state marginal under a non-stationary policy.
# The per-step functional gradient gives a step-specific reward r_n(s) that
# uses the step-n observation marginal q_n — capturing path-dependent epistemic
# value that stationary-occupancy methods lose.

def md_curl_grid(
    env: FiniteCMDP,
    T: int = 3,
    n_outer: int = 30,
    step_size: float = 0.1,
) -> th.Tensor:
    """
    MD-CURL for finite-horizon EFE on the gridworld.

    Non-stationary policy: logits shape (T, N_A, N_S), one table per timestep.

    Each outer iteration k:
      Forward pass  — roll out π^k to get μ_1,...,μ_T (step marginals).
      Per step n    — compute q_n(o) = E · μ_n, then
                      r_n(s) = r_ext(s) + r_amb(s) − Σ_o p(o|s) log q_n(o) − 1.
      Backward pass — DP from n=T to n=1:
                      Q_n(s,a) = r_n(s) + γ Σ_{s'} P(s'|s,a) V_{n+1}(s')
                      V_n(s)   = Σ_a π_n(a|s) Q_n(s,a)
      Update        — logits[n] += step_size * Q_n(s,a)^T  for each n.

    Returns (T, N_A, N_S) policy tensor.
    """
    n_s, n_a = env.n_states, env.n_actions
    r_fixed  = E_GRID.T @ LOG_PREF_GRID + _H_EMIT   # r_ext + r_amb, (N_S,)

    logits = th.zeros(T, n_a, n_s)

    for _ in range(n_outer):
        with th.no_grad():
            pi_all = th.softmax(logits, dim=1)   # (T, N_A, N_S)

            # Forward pass: per-step state marginals
            mu_seq = []
            mu = env.mu.clone()                  # (N_S,) initial distribution
            for n in range(T):
                mu_seq.append(mu)
                P_pi_n = einsum(pi_all[n], env.P, "a s, sp s a -> sp s")
                mu = P_pi_n @ mu

            # Backward pass: Q via DP using old policy for V, then update logits
            V_next = th.zeros(n_s)
            Q_seq  = []
            for n in reversed(range(T)):
                q_n   = E_GRID @ mu_seq[n]
                r_int = -(E_GRID.T @ th.log(q_n + EPS)) - 1.
                r_n   = r_fixed + r_int
                Q_n   = r_n.unsqueeze(-1) + env.gamma * einsum(
                    env.P, V_next, "sp s a, sp -> s a")                  # (N_S, N_A)
                Q_seq.append((n, Q_n))
                # V under old policy for next backward step
                V_next = (pi_all[n] * Q_n.T).sum(dim=0)                  # (N_S,)

            # Replace logits with scaled Q-values each outer step (not cumulative)
            for n, Q_n in Q_seq:
                logits[n] = step_size * Q_n.T                            # (N_A, N_S)

    return th.softmax(logits, dim=1).detach()    # (T, N_A, N_S)


def ns_occupancy(pi_ns: th.Tensor, env: FiniteCMDP) -> th.Tensor:
    """
    Average state-action occupancy for a non-stationary policy (T, N_A, N_S).
    Returns (N_S, N_A) as the time-averaged μ_n(s) π_n(a|s).
    """
    T = pi_ns.shape[0]
    mu = env.mu.clone()
    d_sum = th.zeros(env.n_states, env.n_actions)
    for n in range(T):
        pi_n   = pi_ns[n]                                        # (N_A, N_S)
        d_sum += (mu.unsqueeze(0) * pi_n).T / T                  # (N_S, N_A)
        P_pi_n = einsum(pi_n, env.P, "a s, sp s a -> sp s")
        mu     = P_pi_n @ mu
    return d_sum


def ns_occupancy_heatmap(pi_ns: th.Tensor, env: FiniteCMDP) -> np.ndarray:
    return ns_occupancy(pi_ns, env).sum(-1).reshape(N, N).numpy()


def ns_efe_decomposition(pi_ns: th.Tensor, env: FiniteCMDP) -> dict:
    d    = ns_occupancy(pi_ns, env)                 # (N_S, N_A)
    mu_s = d.sum(-1)
    q_o  = E_GRID @ mu_s
    ext  = (mu_s * (E_GRID.T @ LOG_PREF_GRID)).sum().item()
    amb  = (mu_s * _H_EMIT).sum().item()
    H_qo = -(q_o * th.log(q_o + EPS)).sum().item()
    E_H  = (mu_s * _H_EMIT).sum().item()
    mi   = H_qo - E_H
    return {"extrinsic": ext, "ambiguity": amb, "MI": mi, "EFE": -(ext + amb + mi)}


# ── DaCosta AIF ───────────────────────────────────────────────────────────────

def dacosta_efe_sequence(
    b0: th.Tensor,
    action_seq: list[int],
) -> float:
    """G(π) = Σ_τ G_τ for a fixed action sequence π starting from belief b0."""
    b = b0.clone()
    G = 0.
    for a in action_seq:
        b      = P_GRID[:, :, a].float() @ b
        q_o    = E_GRID @ b
        neg_ext = -(q_o * LOG_PREF_GRID).sum().item()
        H_qo   = -(q_o * th.log(q_o + EPS)).sum().item()
        E_H    = (b * _H_EMIT).sum().item()
        neg_int = -(H_qo - E_H)
        amb    = -E_H
        G += neg_ext + neg_int + amb
    return G


def dacosta_policy(env: FiniteCMDP, T: int = 3) -> th.Tensor:
    """
    Compute a soft policy π_DC(a|s) by enumerating all 4^T action sequences.
    For each state s, set b_0 = e_s, evaluate G(π|s) for every sequence,
    form Q(π|s) ∝ exp(-G(π|s)), marginalise to get π_DC(a|s).
    Returns (1, N_A, N_S) policy tensor.
    """
    import itertools
    n_s, n_a = env.n_states, env.n_actions
    logits_sa = th.zeros(n_s, n_a)
    seqs = list(itertools.product(range(n_a), repeat=T))

    for s in range(n_s):
        b0 = th.zeros(n_s); b0[s] = 1.
        G_all  = th.tensor([dacosta_efe_sequence(b0, list(seq)) for seq in seqs])
        log_Q  = -G_all - th.logsumexp(-G_all, dim=0)
        for a in range(n_a):
            mask = th.tensor([seq[0] == a for seq in seqs])
            logits_sa[s, a] = th.logsumexp(log_Q[mask], dim=0)

    return th.softmax(logits_sa, dim=-1).T.unsqueeze(0)   # (1, N_A, N_S)


# ── Analysis helpers ──────────────────────────────────────────────────────────

def occupancy_heatmap(pi: th.Tensor, env: FiniteCMDP) -> np.ndarray:
    """State marginal ρ(s) = Σ_a d(s,a), shaped (N, N)."""
    return env.d_pi(pi).detach().squeeze(0).sum(-1).reshape(N, N).numpy()


def efe_decomposition(pi: th.Tensor, env: FiniteCMDP) -> dict:
    """Return occupancy-weighted EFE components."""
    d    = env.d_pi(pi).detach().squeeze(0)   # (N_S, N_A)
    mu_s = d.sum(-1)                           # (N_S,)
    q_o  = E_GRID @ mu_s
    ext  = (mu_s * (E_GRID.T @ LOG_PREF_GRID)).sum().item()
    amb  = (mu_s * _H_EMIT).sum().item()
    H_qo = -(q_o * th.log(q_o + EPS)).sum().item()
    E_H  = (mu_s * _H_EMIT).sum().item()
    mi   = H_qo - E_H
    return {"extrinsic": ext, "ambiguity": amb, "MI": mi, "EFE": -(ext + amb + mi)}


# ── Plotting ──────────────────────────────────────────────────────────────────

def _method_rho(pi: th.Tensor, env: FiniteCMDP) -> np.ndarray:
    """State occupancy heatmap for stationary (1,N_A,N_S) or non-stationary (T,N_A,N_S) policy."""
    if pi.shape[0] == 1:
        return occupancy_heatmap(pi, env)
    return ns_occupancy_heatmap(pi, env)


def _method_decomp(pi: th.Tensor, env: FiniteCMDP) -> dict:
    if pi.shape[0] == 1:
        return efe_decomposition(pi, env)
    return ns_efe_decomposition(pi, env)


def _method_pi_sa(pi: th.Tensor) -> np.ndarray:
    """(N_S, N_A) action probabilities — first timestep for non-stationary."""
    return pi[0].T.detach().numpy()   # pi[0]: (N_A, N_S) -> .T: (N_S, N_A)


def plot_partB(fig, gs_B, methods: dict, env: FiniteCMDP):
    adj  = env.P.max(dim=-1).values.numpy()
    rhos = {n: _method_rho(pi, env) for n, (pi, _, _) in methods.items()}
    vmax = max(r.max() for r in rhos.values())
    names = list(methods.keys())

    hm_axes = [fig.add_subplot(gs_B[0, i]) for i in range(len(methods))]
    for ax, name in zip(hm_axes, names):
        _, col, _ = methods[name]
        rho = rhos[name]
        im  = plot_state_fn(rho, adj, ax=ax, cmap="Blues")
        im.set_clim(0, vmax)
        for state, label, fc in [(GOAL_STATE,  "G",  "gold"),
                                  (DARK1_STATE, "D1", "orchid"),
                                  (DARK2_STATE, "D2", "orchid"),
                                  (START_STATE, "S",  "lightgreen")]:
            xp, yp = _state_xy(state)
            ax.text(xp, yp, label, ha="center", va="center",
                    fontsize=8, fontweight="bold",
                    bbox=dict(fc=fc, ec="none", alpha=0.75, pad=1.5))
        ax.set_title(name, color=col, fontweight="bold")
        plt.colorbar(im, ax=ax, shrink=0.75, pad=0.02)

    ax_comp = fig.add_subplot(gs_B[1, :2])
    ax_occ  = fig.add_subplot(gs_B[1, 2])
    ax_pD   = fig.add_subplot(gs_B[1, 3])

    x = np.arange(len(names)); w = 0.22
    decomps = {n: _method_decomp(pi, env) for n, (pi, _, _) in methods.items()}
    for i, (key, col, off) in enumerate([
        ("extrinsic", "#4878D0", -w),
        ("ambiguity", "#EE854A",  0.),
        ("MI",        "#6ACC65",  w),
    ]):
        vals = [decomps[n][key] for n in names]
        ax_comp.bar(x + off, vals, w, label=key, color=col, alpha=0.85)
    ax_comp.axhline(0, color="k", lw=0.5)
    ax_comp.set_xticks(x); ax_comp.set_xticklabels(names, fontsize=8)
    ax_comp.set_ylabel("Occupancy-weighted value")
    ax_comp.set_title("EFE decomposition per method\n"
                      r"($E_d[\text{ext}]$, $E_d[\text{amb}]$, $I_\mu(S;O)$)")
    ax_comp.legend(fontsize=7)

    rho_G = [rhos[n].reshape(-1)[GOAL_STATE]  for n in names]
    rho_D = [rhos[n].reshape(-1)[DARK1_STATE] + rhos[n].reshape(-1)[DARK2_STATE]
             for n in names]
    bars_G = ax_occ.bar(x - 0.2, rho_G, 0.35, label="ρ(G) goal",
                        color="gold",   alpha=0.9, ec="k", lw=0.5)
    bars_D = ax_occ.bar(x + 0.2, rho_D, 0.35, label="ρ(D1+D2) dark rooms",
                        color="orchid", alpha=0.9, ec="k", lw=0.5)
    ax_occ.set_xticks(x); ax_occ.set_xticklabels(names, fontsize=7.5,
                                                   rotation=15, ha="right")
    ax_occ.set_ylabel("State occupancy ρ(s)")
    ax_occ.set_title("Goal vs dark-room occupancy\n[AIF visits D more]")
    ax_occ.legend(fontsize=7)
    for bar in list(bars_G) + list(bars_D):
        ax_occ.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                    f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=5.5)

    act_lbl = ["L", "R", "U", "D"]
    xa = np.arange(4); wa = 0.8 / len(names)
    for i, (name, (pi, col, _)) in enumerate(methods.items()):
        pi_sa  = _method_pi_sa(pi)
        offset = (i - len(names) / 2) * wa + wa / 2
        ax_pD.bar(xa + offset, pi_sa[DARK1_STATE], wa, color=col,
                  label=name, alpha=0.85)
    ax_pD.set_xticks(xa); ax_pD.set_xticklabels(act_lbl, fontsize=8)
    ax_pD.set_ylabel("Probability"); ax_pD.set_ylim(0, 1)
    ax_pD.set_title("Policy at dark room D1\n[AIF lingers; RL exits]")
    ax_pD.legend(fontsize=6.5)


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=== Part A: VFE world model learning ===")
    snaps, d_true = run_vfe_learning(n_steps=2000, lr=0.05)

    print("\n=== Part B: Gridworld ===")
    env = make_grid_env()

    print("  RL-MBPO ...")
    pi_rl  = train_policy(env, grid_rl,  n_steps=1500, lr=0.12)
    print("  Grad-EFE ...")
    pi_efe = train_policy(env, grid_efe, n_steps=1200, lr=0.12)
    print("  MD-CURL EFE ...")
    pi_md  = md_curl_grid(env, T=6, n_outer=30, step_size=1.0)
    print("  DaCosta (T=3 policy tree) ...")
    pi_dc  = dacosta_policy(env, T=3)

    methods = {
        "RL-MBPO":  (pi_rl,  C_RL,  "--"),
        "Grad-EFE": (pi_efe, C_EFE, "-"),
        "MD-CURL":  (pi_md,  C_MD,  "-."),
        "DaCosta":  (pi_dc,  C_DC,  ":"),
    }

    fig = plt.figure(figsize=(17, 12))
    gs_top = gridspec.GridSpec(2, 1, figure=fig, hspace=0.48)
    gs_A   = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=gs_top[0], wspace=0.35)
    gs_B   = gridspec.GridSpecFromSubplotSpec(2, 4, subplot_spec=gs_top[1],
                                              hspace=0.55, wspace=0.35)
    axs_A  = [fig.add_subplot(gs_A[0, i]) for i in range(5)]
    plot_partA(axs_A, snaps, d_true)
    plot_partB(fig, gs_B, methods, env)

    fig.text(0.01, 0.97,
             "A.  2-state POMDP: latent MDP polytope drifts during VFE minimisation",
             fontsize=11, fontweight="bold", va="top")
    fig.text(0.01, 0.50,
             "B.  5×5 Gridworld (G=goal, D=dark/ambiguous room, S=start)",
             fontsize=11, fontweight="bold", va="top")
    fig.suptitle(
        "Active Inference as Model-Based Policy Optimisation — toy experiments",
        fontsize=13, fontweight="bold", y=1.01)

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "aif_mpo.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\nSaved → {out}")

    print("\n=== EFE decomposition ===")
    for name, (pi, _, _) in methods.items():
        d = _method_decomp(pi, env)
        print(f"  {name:<12}  ext={d['extrinsic']:+.3f}  amb={d['ambiguity']:+.3f}"
              f"  MI={d['MI']:+.4f}  EFE={d['EFE']:+.3f}")

    print("\n=== Occupancy at key states ===")
    for name, (pi, _, _) in methods.items():
        rho = _method_rho(pi, env).reshape(-1)
        print(f"  {name:<12}  ρ(G)={rho[GOAL_STATE]:.4f}"
              f"  ρ(D1+D2)={rho[DARK1_STATE]+rho[DARK2_STATE]:.4f}"
              f"  ρ(S)={rho[START_STATE]:.4f}")


if __name__ == "__main__":
    main()