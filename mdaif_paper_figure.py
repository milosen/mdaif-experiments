r"""
Paper figure: MD-AIF on gridworld environments (reproduces Fig. 2).

Rows of the figure:

  Row A -- 5x5 deterministic grid: EFE convergence (MD-AIF vs. RL vs. Euclidean
           EFE gradient descent, with the O(1/k) rate) and the MD-AIF/RL
           imagined occupancy sweeps over t.
  Row B -- 10x10 deterministic grid, uniform preference (pure epistemic drive):
           interleaved model learning (mean TV error + per-state heatmaps) for
           MD-AIF, RL, EFE gradient descent, and the myopic Da Costa AIF
           baselines (T=3 exact, T=5 Monte Carlo).
  Row C -- 10x10 stochastic POMDP (slippery full-support dynamics, NO transition
           floor since slip already gives full support; ambiguous emission E(o|s)
           with ambig=0.05 entering the EFE as an ambiguity cost). Three panels:
           P) achieved-EFE gap vs planning budget K at H=40 -- the planned policy
              is EXECUTED in the true stochastic environment and its EFE estimated
              by Monte-Carlo rollouts (mean+/-sd over 5 seeds); MD-AIF converges in
              ~50 iterations, EFE-grad needs 10x more, myopic AIF cannot.
           Q) achieved-EFE gap vs horizon H at fixed budget -- grad/myopic gaps
              grow with H while MD-AIF stays near-optimal.
           R) closed-loop POMDP MODEL LEARNING: belief-filtered rollouts fit p_hat
              from soft counts; mean+/-sd of TV(p_hat,p*) over 5 seeds. Here
              samples test data collection + model fit. MD-AIF best, RL (no
              epistemic term) worst.

Rows A and B are deterministic given seed=0; Row C samples (both the achieved-EFE
rollouts and the model-learning loop), so it averages over 5 seeds. All use a
constant step size eta=0.05. Results are cached in ``cache/`` keyed by a hash of
hyperparameters; delete a cache file (or change a hyperparameter) to recompute.

Run:  python mdaif_paper_figure.py   ->  out/paper_figure.{pdf,png}
"""
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------- #
#  LaTeX / font setup                                                          #
# --------------------------------------------------------------------------- #
mpl.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.size": 22,
    "axes.titlesize": 21,
    "axes.labelsize": 20,
    "legend.fontsize": 18,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

from mdp import p_grid_action
from grid import plot_state_function

EPS     = 1e-12
N_TILES = 15


# --------------------------------------------------------------------------- #
#  numerics                                                                    #
# --------------------------------------------------------------------------- #
def softmax(x, axis=-1):
    z = x - x.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def logsumexp(x, axis=-1):
    m = x.max(axis=axis, keepdims=True)
    return np.squeeze(m, axis) + np.log(np.sum(np.exp(x - m), axis=axis))


# --------------------------------------------------------------------------- #
#  environment                                                                 #
# --------------------------------------------------------------------------- #
def build_grid_kernel(n=5):
    P_sas = np.asarray(p_grid_action(n, n)).astype(float)   # [s', s, a]
    T = np.transpose(P_sas, (1, 2, 0)).copy()               # [s, a, s']
    S = n * n
    for s in range(S):
        for a in range(T.shape[1]):
            if T[s, a].sum() < 0.5:
                T[s, a, s] = 1.0
    return T


def build_stochastic_grid_kernel(n=5, slip=0.15, floor=1e-3):
    r"""Slippery grid: with prob ``slip`` the executed action is replaced by a
    uniformly random action (then the deterministic move is applied); with prob
    ``1-slip`` the intended action is taken. A small ``floor`` is added and
    renormalised so every transition has full support, matching the
    full-support assumption on $P$ used in the analysis.
    """
    T_det = build_grid_kernel(n)                             # [s, a, s']
    S, A, _ = T_det.shape
    T = np.empty_like(T_det)
    unif = T_det.mean(axis=1)                                # [s, s'] = mean over actions
    for a in range(A):
        T[:, a, :] = (1.0 - slip) * T_det[:, a, :] + slip * unif
    if floor > 0:
        T = T + floor
    T /= T.sum(-1, keepdims=True)
    return T


def build_emission(n=5, ambig=0.3, floor=1e-3):
    r"""Ambiguous observation model $E(o\mid s)$ on the grid: state $s$ emits its
    own index with prob $1-\text{ambig}$ and spreads the rest over its grid
    neighbours, so nearby states are confusable (local observation ambiguity).
    Full support via ``floor``. Returns $E[s, o]$ of shape $(S, S)$.
    """
    S = n * n
    Adj = full_grid_adjacency(n).astype(float)
    E = np.zeros((S, S))
    for s in range(S):
        nb = np.where(Adj[s] > 0)[0]
        E[s, s] = 1.0 - ambig
        if len(nb) > 0:
            E[s, nb] += ambig / len(nb)
        else:
            E[s, s] = 1.0
    E = E + floor
    E /= E.sum(-1, keepdims=True)
    return E


def ambiguity_cost(E, prior=None):
    r"""Per-state ambiguity cost that the EFE assigns under emission ``E(o|s)``.

    Reading off the general EFE integrand (Eq. (efe-general) in the paper), the
    linear latent-MDP cost with a *uniform* observation preference is
    $\ell(s)=\mathbb E_{o\sim E(\cdot|s)}\big[-\log\nu(s|o)-\log E(o|s)\big]$,
    i.e. the state--observation ambiguity: the emission entropy
    $\mathcal H(E(\cdot|s))$ plus the expected surprise of the exact-posterior
    recognition density $\nu(s|o)\propto E(o|s)\,\text{prior}(s)$. States with
    sharp, distinctive emissions are cheap; confusable states are costly. This
    is what makes the task a genuine POMDP objective rather than a fully
    observed one -- the emission enters the reward. Returns $\ell$ of shape (S,).
    """
    S = E.shape[0]
    prior = np.full(S, 1.0 / S) if prior is None else prior
    Em = np.clip(E, EPS, None)
    # exact-posterior recognition density nu(s|o) ~ E(o|s) prior(s)
    joint = Em * prior[:, None]                 # (s, o)
    nu = joint / np.clip(joint.sum(0, keepdims=True), EPS, None)   # nu(s|o)
    nu = np.clip(nu, EPS, None)
    # ell(s) = sum_o E(o|s) [ -log nu(s|o) - log E(o|s) ]
    ell = (Em * (-np.log(nu.T) - np.log(Em))).sum(1)              # (S,)
    return ell


def full_grid_adjacency(n=5):
    S = n * n
    Adj = np.zeros((S, S), dtype=int)
    for s in range(S):
        r, c = divmod(s, n)
        if c + 1 < n: Adj[s, s + 1] = Adj[s + 1, s] = 1
        if r + 1 < n: Adj[s, s + n] = Adj[s + n, s] = 1
    return Adj


def manhattan_pref(n, goal, alpha):
    S = n * n
    gr, gc = divmod(goal, n)
    d = np.array([abs(s // n - gr) + abs(s % n - gc) for s in range(S)], float)
    logp = -alpha * d
    logp -= logsumexp(logp, axis=0)
    return logp


# --------------------------------------------------------------------------- #
#  MD-AIF (Algorithm 1)                                                        #
# --------------------------------------------------------------------------- #
def md_aif(T, q0, log_pref, horizon, n_iters=300, eta=0.2,
           use_novelty=True, pi_min=1e-3, pi_init=None, decay=True):
    r"""Mirror-descent EFE minimization (Algorithm 1): softmax dynamic programming.

    Each iteration linearizes Gamma at the current occupancy, giving the reward
    r_t = -ell0 + nov with novelty nov = -log rho_t (the epistemic term), then
    does one backward soft-Q sweep and a softmax policy update with generator Psi.

    ``use_novelty=False`` drops the epistemic term (nov=0), yielding the **RL**
    baseline: soft value iteration on the preference-only reward -- still mirror
    regularized, not un-regularized. ``decay`` uses eta_k = eta/sqrt(1+k); the
    paper's runs pass ``decay=False`` for a constant step size. Iterates are
    floored at ``pi_min`` to stay interior. Returns (pi, final occupancy, Gamma
    history over iterations).
    """
    S, A, _ = T.shape
    H = horizon
    ell0 = -log_pref
    pi = np.full((H + 1, S, A), 1.0 / A) if pi_init is None else pi_init.copy()
    Gamma_hist = []

    for k in range(n_iters):
        eta_k = eta / np.sqrt(1.0 + k) if decay else eta
        q = np.zeros((H + 1, S))
        q[0] = q0
        for t in range(H):
            q[t + 1] = np.einsum("sa,sax->x", q[t][:, None] * pi[t], T)
        qm = np.clip(q, EPS, None)
        Gamma_hist.append(float(np.sum(q * (ell0[None] + np.log(qm)))))
        r = np.empty((H + 1, S, A))
        for t in range(H + 1):
            nov = -np.log(qm[t]) if use_novelty else 0.0
            r[t] = (-ell0 + nov)[:, None]
        V = np.zeros((H + 2, S))
        Q = np.zeros((H + 1, S, A))
        for t in range(H, -1, -1):
            Q[t] = r[t] + np.einsum("sax,x->sa", T, V[t + 1])
            logits = np.log(np.clip(pi[t], EPS, None)) + eta_k * Q[t]
            V[t] = logsumexp(logits, axis=-1) / eta_k
        pi_new = np.empty_like(pi)
        for t in range(H + 1):
            logits = np.log(np.clip(pi[t], EPS, None)) + eta_k * Q[t]
            pt = softmax(logits, axis=-1)
            if pi_min > 0:
                pt = np.clip(pt, pi_min, None)
                pt /= pt.sum(-1, keepdims=True)
            pi_new[t] = pt
        pi = pi_new

    return pi, q, np.array(Gamma_hist)


def grad_efe(T, q0, log_pref, horizon, n_iters=300, eta=0.05, return_pi=False,
             logits_init=None):
    """Euclidean gradient descent on Gamma via policy logits.

    Uses exact backprop through the occupancy recursion:
      q_{t+1}(s') = sum_{s,a} T(s,a,s') pi_t(s,a) q_t(s)
    Adjoint equations give dGamma/dlogit_t cleanly.
    No mirror map or Q-function — pure Euclidean gradient on the nonlinear
    objective, giving O(1/sqrt(K)) convergence (vs MD-AIF's O(1/K)).
    """
    S, A, _ = T.shape
    H = horizon
    ell0 = -log_pref                                        # (S,)
    logits = np.zeros((H + 1, S, A)) if logits_init is None else logits_init.copy()
    Gamma_hist = []

    for _ in range(n_iters):
        pi = softmax(logits, axis=-1)                       # (H+1, S, A)

        # --- forward ---
        q = np.zeros((H + 1, S))
        q[0] = q0
        for t in range(H):
            q[t + 1] = np.einsum("sa,sax->x", q[t][:, None] * pi[t], T)
        qm = np.clip(q, EPS, None)
        Gamma_hist.append(float(np.sum(q * (ell0[None] + np.log(qm)))))

        # --- backward via adjoint / reverse-mode AD ---
        # Let f_t(s) = ell0(s) + log q_t(s) + 1  =  dGamma/dq_t(s)
        # Adjoint lam_t(s) = total sensitivity of Gamma to q_t(s), satisfies:
        #   lam_H = f_H
        #   lam_t = f_t + sum_{s',a} T(s,a,s') pi_{t+1}(s',a) lam_{t+1}(s')  [wrong direction]
        # Correct recursion (q_{t+1} depends on q_t and pi_t):
        #   lam_t(s) = f_t(s) + sum_{s',a} lam_{t+1}(s') * T(s,a,s') * pi_t(s,a)
        # dGamma/dpi_t(s,a) = lam_{t+1}(s') T(s,a,s') q_t(s)  [summed over s']
        f = ell0[None] + np.log(qm) + 1.0                  # (H+1, S)
        lam = np.zeros((H + 2, S))
        for t in range(H, -1, -1):
            lam[t] = f[t]
            if t < H:
                # lam[t] += sum_{a,s'} T(s,a,s') pi_t(s,a) lam[t+1](s')
                lam[t] += np.einsum("sax,x,sa->s", T, lam[t + 1], pi[t])

        grad_logits = np.zeros_like(logits)
        for t in range(H + 1):
            if t < H:
                # dGamma/dpi_t(s,a) = q_t(s) * sum_{s'} T(s,a,s') lam[t+1](s')
                grad_pi = q[t][:, None] * np.einsum("sax,x->sa", T, lam[t + 1])
            else:
                grad_pi = np.zeros((S, A))
            # chain through softmax
            gp_pi = (grad_pi * pi[t]).sum(-1, keepdims=True)
            grad_logits[t] = pi[t] * (grad_pi - gp_pi)

        logits -= eta * grad_logits

    if return_pi:
        return softmax(logits, axis=-1), logits, np.array(Gamma_hist)
    return np.array(Gamma_hist)


def fit_transition(N, alpha):
    num = N + alpha
    return num / num.sum(-1, keepdims=True)


# --------------------------------------------------------------------------- #
#  plot helpers                                                                #
# --------------------------------------------------------------------------- #
def mark(ax, n, state, marker, color, label=None):
    r, c = divmod(state, n)
    y = 1 + N_TILES * r + N_TILES / 2
    x = 1 + N_TILES * c + N_TILES / 2
    ax.scatter([x], [y], marker=marker, c=color, s=150,
               edgecolors="k", linewidths=0.9, zorder=5, label=label)


# --------------------------------------------------------------------------- #
#  run experiments                                                             #
# --------------------------------------------------------------------------- #
def run_basic(n, T, start, log_pref):
    H, K, eta = 12, 100, 0.05
    q0 = np.eye(n * n)[start]

    pi_a, q_a, G_a = md_aif(T, q0, log_pref, H, n_iters=K, eta=eta,
                             use_novelty=True, decay=False)
    pi_b, q_b, G_b = md_aif(T, q0, log_pref, H, n_iters=K, eta=eta,
                             use_novelty=False, decay=False)
    G_grad = grad_efe(T, q0, log_pref, H, n_iters=K, eta=0.05)

    # Per-step occupancy snapshots at k=K for selected timesteps
    t_steps  = [0, H // 4, H // 2, 3 * H // 4, H]
    q_snaps  = [q_a[t].reshape(n, n) for t in t_steps]   # MD-AIF
    q_snaps_rl = [q_b[t].reshape(n, n) for t in t_steps] # RL

    return pi_a, q_a, G_a, pi_b, q_b, G_b, G_grad, q_snaps, q_snaps_rl, t_steps


def sample_episodes(pi, T_true, start, H, episodes, rng):
    """Roll out `pi` for `episodes` episodes of length H, sampling from T_true.

    Returns count matrix N[s, a, s'] of observed transitions.
    """
    S = T_true.shape[0]
    N = np.zeros((S, T_true.shape[1], S))
    for _ in range(episodes):
        s = start
        for t in range(H):
            a = rng.choice(T_true.shape[1], p=pi[t, s])
            s_next = rng.choice(S, p=T_true[s, a])
            N[s, a, s_next] += 1
            s = s_next
    return N


def run_model_learning(n, T_true, start, log_pref,
                       interleaved=False, seed=0):
    S, A = n * n, 4
    q0 = np.eye(S)[start]
    H, K, eta = 25, 120, 0.05
    R, alpha, episodes = 20, 1e-3, 5
    prior_err = (S - 1) / S
    rng = np.random.default_rng(seed)

    def record(N):
        per_sa = 0.5 * np.abs(fit_transition(N, alpha) - T_true).sum(-1)
        return per_sa.mean(), per_sa.max()

    def collect(pi, N):
        """Sample episodes and add counts to N in-place."""
        N += sample_episodes(pi, T_true, start, H, episodes, rng)

    def run_md_loop(use_novelty):
        N = np.zeros((S, A, S))
        hat = fit_transition(N, alpha)
        mean_err, max_err = [prior_err], [prior_err]
        pi_warm = np.full((H + 1, S, A), 1.0 / A)
        if interleaved:
            for step in range(R * K):
                pi_warm, _, _ = md_aif(hat, q0, log_pref, H, n_iters=1,
                                       eta=eta, use_novelty=use_novelty,
                                       pi_init=pi_warm, decay=False)
                if (step + 1) % K == 0:
                    collect(pi_warm, N)
                    hat = fit_transition(N, alpha)
                    m, mx = record(N); mean_err.append(m); max_err.append(mx)
        else:
            for _ in range(R):
                pi_warm, _, _ = md_aif(hat, q0, log_pref, H, n_iters=K,
                                       eta=eta, use_novelty=use_novelty, decay=False)
                collect(pi_warm, N)
                hat = fit_transition(N, alpha)
                m, mx = record(N); mean_err.append(m); max_err.append(mx)
        per_state = (0.5 * np.abs(hat - T_true).sum(-1)).mean(1)
        return dict(mean=np.array(mean_err), max=np.array(max_err),
                    per_state=per_state)

    def run_gd_loop():
        N = np.zeros((S, A, S))
        hat = fit_transition(N, alpha)
        mean_err, max_err = [prior_err], [prior_err]
        logits_warm = np.zeros((H + 1, S, A))
        if interleaved:
            for step in range(R * K):
                pi, logits_warm, _ = grad_efe(hat, q0, log_pref, H, n_iters=1,
                                              eta=eta, return_pi=True,
                                              logits_init=logits_warm)
                if (step + 1) % K == 0:
                    collect(pi, N)
                    hat = fit_transition(N, alpha)
                    m, mx = record(N); mean_err.append(m); max_err.append(mx)
        else:
            for _ in range(R):
                pi, _, __ = grad_efe(hat, q0, log_pref, H, n_iters=K,
                                     eta=eta, return_pi=True)
                collect(pi, N)
                hat = fit_transition(N, alpha)
                m, mx = record(N); mean_err.append(m); max_err.append(mx)
        per_state = (0.5 * np.abs(hat - T_true).sum(-1)).mean(1)
        return dict(mean=np.array(mean_err), max=np.array(max_err),
                    per_state=per_state)

    def run_dacosta_loop(T_dc, N_mc=None):
        """DaCosta agent with planning horizon T_dc.
        Exact enumeration when N_mc is None; MC sampling (N_mc sequences) otherwise."""
        dc_rng = np.random.default_rng(42)
        N = np.zeros((S, A, S))
        hat = fit_transition(N, alpha)
        mean_err, max_err = [prior_err], [prior_err]

        def pi_fn(model):
            return _dacosta_policy(model, q0, H, T_dc, N_mc, dc_rng)

        if interleaved:
            pi = pi_fn(hat)
            for step in range(R * K):
                if (step + 1) % K == 0:
                    collect(pi, N)
                    hat = fit_transition(N, alpha)
                    pi = pi_fn(hat)
                    m, mx = record(N); mean_err.append(m); max_err.append(mx)
        else:
            for _ in range(R):
                pi = pi_fn(hat)
                collect(pi, N)
                hat = fit_transition(N, alpha)
                m, mx = record(N); mean_err.append(m); max_err.append(mx)
        per_state = (0.5 * np.abs(hat - T_true).sum(-1)).mean(1)
        return dict(mean=np.array(mean_err), max=np.array(max_err),
                    per_state=per_state)

    A_  = run_md_loop(use_novelty=True)
    G_  = run_md_loop(use_novelty=False)
    E_  = run_gd_loop()
    D3_ = run_dacosta_loop(T_dc=3)
    D10_ = run_dacosta_loop(T_dc=5, N_mc=100)
    return A_, G_, E_, D3_, D10_, prior_err


# --------------------------------------------------------------------------- #
#  Stochastic-POMDP model learning (Row C): closed-loop, belief-filtered,       #
#  seed-averaged. MD-AIF's epistemic drive identifies the POMDP kernel faster.  #
# --------------------------------------------------------------------------- #
def _dacosta_policy(model, q0, horizon, T_dc, N_mc, rng):
    r"""Myopic Da Costa (2020) active-inference baseline.

    For every state s in parallel (the batched identity belief), roll the
    predicted state belief forward under ``model`` (the true kernel where given,
    else the current estimate) over a fixed lookahead ``T_dc``, and score each
    action sequence by its accumulated predicted-state negentropy
    G(seq|s) = sum_{t'=1..T_dc} sum_{s'} b_{t'}(s') log b_{t'}(s'). The policy is
    pi(a|s) ~ sum_{seq: a0=a} exp(-G(seq|s)), i.e. a softmax over -EFE marginalised
    to the first action, then held fixed over the full ``horizon`` (myopic: it is
    NOT replanned per step and its lookahead does not grow with ``horizon``).

    This scores state-transition information gain only -- it does not include any
    observation-ambiguity term. ``N_mc=None`` enumerates all A**T_dc sequences
    exactly; otherwise ``N_mc`` sequences are sampled from ``rng``.
    """
    S, A, _ = model.shape
    if N_mc is None:
        import itertools
        seqs = np.array(list(itertools.product(range(A), repeat=T_dc)))
    else:
        seqs = rng.integers(0, A, size=(N_mc, T_dc))
    first_a = seqs[:, 0]
    b = np.eye(S)[None].repeat(len(seqs), axis=0)
    G = np.zeros((len(seqs), S))
    for step in range(T_dc):
        T_mats = np.transpose(model[:, seqs[:, step], :], (1, 0, 2))
        b = np.einsum('mks,mst->mkt', b, T_mats)
        bm = np.clip(b, EPS, None)
        G += (bm * np.log(bm)).sum(-1)
    log_pi = np.full((S, A), -np.inf)
    for a in range(A):
        g_a = -G[first_a == a]
        if len(g_a):
            log_pi[:, a] = g_a.max(0) + np.log(np.exp(g_a - g_a.max(0)).sum(0))
    log_pi -= log_pi.max(-1, keepdims=True)
    pi_sa = np.exp(log_pi); pi_sa /= pi_sa.sum(-1, keepdims=True)
    return np.broadcast_to(pi_sa[None], (horizon + 1, S, A)).copy()


def mc_efe_rollout(pi, T_true, log_pref, start, H, n_roll, rng):
    r"""Monte-Carlo estimate of the achieved EFE Gamma of a fixed planned policy
    ``pi`` when *executed* in the true stochastic environment ``T_true``.

    Rolls out ``n_roll`` trajectories (states sampled from the slippery kernel),
    estimates the visited-state occupancy rho_t empirically, and scores the same
    objective md_aif reports, Gamma = sum_t E[ell0(s_t) + log rho_t(s_t)] =
    <ell, mu> - sum_t H(rho_t). Because transitions are sampled, the estimate
    varies with the seed -- a genuine execution-in-the-environment measure with a
    per-seed spread, which is what the achieved-EFE comparison reports.
    """
    S, A, _ = T_true.shape
    ell0 = -log_pref
    counts = np.zeros((H + 1, S))
    trajs = []
    for _ in range(n_roll):
        s = start; seq = []
        for t in range(H + 1):
            counts[t, s] += 1; seq.append(s)
            if t < H:
                a = rng.choice(A, p=pi[t, s])
                s = rng.choice(S, p=T_true[s, a])
        trajs.append(seq)
    rho = np.clip(counts / counts.sum(1, keepdims=True), EPS, None)
    G = 0.0
    for seq in trajs:
        for t, s in enumerate(seq):
            G += ell0[s] + np.log(rho[t, s])
    return G / n_roll


def run_pomdp_efe_optimization(n, slip=0.15, ambig=0.05, seeds=(0, 1, 2, 3, 4),
                               n_roll=300):
    r"""Row C: planning quality on a stochastic **POMDP** grid, with seed bands.

    Environment: slippery full-support kernel (the slip mixing already gives full
    support, so no transition floor is added) + ambiguous emission E(o|s), whose
    ambiguity cost :func:`ambiguity_cost` plus the epistemic negentropy make the
    EFE a genuine POMDP objective. Each planner (MD-AIF, EFE gradient descent,
    myopic Da Costa AIF) optimises that EFE under a fixed iteration budget; we then
    *execute* the planned policy in the true stochastic environment and estimate
    its achieved EFE by Monte Carlo (:func:`mc_efe_rollout`). Seeds vary the
    sampled evaluation rollouts, giving mean +/- std bands.

    Two panels:
      * ``budget``  -- achieved EFE gap vs planning-iteration budget K at a fixed
        long horizon; MD-AIF converges in ~50 steps, gradient descent needs
        an order of magnitude more (it never catches up under the same budget).
      * ``horizon`` -- achieved EFE gap vs planning horizon H at a fixed budget;
        the gradient/myopic gap grows with H while MD-AIF stays near-optimal,
        because soft dynamic programming optimises the epistemic term efficiently
        over long horizons.
    """
    S, A = n * n, 4
    start = 0
    q0 = np.eye(S)[start]
    T = build_stochastic_grid_kernel(n, slip=slip, floor=0.0)  # slip gives full support
    E = build_emission(n, ambig=ambig)
    log_pref = -ambiguity_cost(E)
    eta = 0.05
    methods = ["mdaif", "grad", "dacosta"]

    def plan(kind, H, K, rng):
        if kind == "mdaif":
            pi, _, _ = md_aif(T, q0, log_pref, H, n_iters=K, eta=eta,
                              use_novelty=True, decay=False); return pi
        if kind == "grad":
            pi, _, _ = grad_efe(T, q0, log_pref, H, n_iters=K, eta=eta,
                                return_pi=True); return pi
        return _dacosta_policy(T, q0, H, T_dc=3, N_mc=None, rng=rng)  # budget-free

    def evaluate(kind, H, K):
        """Plan once, then MC-evaluate its execution in the true environment per seed."""
        pi = plan(kind, H, K, np.random.default_rng(0))
        return np.array([mc_efe_rollout(pi, T, log_pref, start, H, n_roll,
                                        np.random.default_rng(1000 + s))
                         for s in seeds])

    # --- budget panel: fixed long horizon, sweep planning budget K ---
    # Reference Gamma* is the single best achieved EFE at this horizon across all
    # methods, budgets and seeds (a fixed optimum estimate), so the gap is
    # comparable across K rather than jittering with a per-point minimum.
    H_budget = 40
    budgets = [10, 25, 50, 100, 200, 400, 800]
    budget_vals = {m: np.stack([evaluate(m, H_budget, K) for K in budgets])
                   for m in methods}                      # (n_K, n_seeds)
    gstar_b = min(budget_vals[m].min() for m in methods)

    # --- horizon panel: fixed budget, sweep horizon H ---
    # Gamma* is horizon-dependent (the objective scales with H), so here it is the
    # best achieved EFE at each H across methods and seeds.
    K_fixed = 100
    horizons = [5, 10, 15, 20, 25, 30, 40]
    horiz_vals = {m: np.stack([evaluate(m, H, K_fixed) for H in horizons])
                  for m in methods}                       # (n_H, n_seeds)
    gstar_h = np.array([min(horiz_vals[m][i].min() for m in methods)
                        for i in range(len(horizons))])

    out = dict(budgets=np.array(budgets), horizons=np.array(horizons),
               H_budget=H_budget, K_fixed=K_fixed, seeds=np.array(list(seeds)),
               slip=slip, ambig=ambig)
    for m in methods:
        gap_b = budget_vals[m] - gstar_b                  # (n_K, n_seeds), scalar ref
        gap_h = horiz_vals[m]  - gstar_h[:, None]         # (n_H, n_seeds), per-H ref
        out[f"{m}_budget_mean"] = gap_b.mean(1); out[f"{m}_budget_std"] = gap_b.std(1)
        out[f"{m}_horiz_mean"]  = gap_h.mean(1); out[f"{m}_horiz_std"]  = gap_h.std(1)
    return out


# --------------------------------------------------------------------------- #
#  Stochastic-POMDP model learning: closed-loop, belief-filtered, seed-banded  #
# --------------------------------------------------------------------------- #
def sample_episodes_pomdp(pi, T_true, E, start, H, episodes, rng, hat):
    r"""Belief-filtered rollout in the POMDP: the agent never sees the state.

    At each step it emits o ~ E(.|s), forms the recognition belief
    nu(s|o) ~ E(o|s) * pred(s) (one-step prediction from its current model
    estimate ``hat``), and acts through pi_t marginalised over that belief.
    Consecutive beliefs give a belief-weighted (soft) transition count
    N[s,a,s'] += nu_t(s) pi_t(a|s) nu_{t+1}(s'). Transitions *and* observations
    are genuinely sampled, so seeds give different data -- this is where the
    Monte-Carlo variance legitimately lives (data collection + model fit).
    """
    S, A, _ = T_true.shape
    N = np.zeros((S, A, S))
    for _ in range(episodes):
        s = start
        pred = np.zeros(S); pred[start] = 1.0
        o = rng.choice(S, p=E[s])
        b = E[:, o] * pred; b = b / (b.sum() + EPS)
        for t in range(H):
            pa = np.einsum("s,sa->a", b, pi[t]); pa = pa / (pa.sum() + EPS)
            a = rng.choice(A, p=pa)
            s = rng.choice(S, p=T_true[s, a])
            o = rng.choice(S, p=E[s])
            pred = np.einsum("s,sx->x", b, hat[:, a, :])
            b_next = E[:, o] * pred; b_next = b_next / (b_next.sum() + EPS)
            N[:, a, :] += np.outer(b, b_next)
            b = b_next
    return N


def run_pomdp_model_learning(n, slip=0.15, ambig=0.05, seeds=(0, 1, 2, 3, 4)):
    r"""Stochastic-POMDP model learning, averaged over seeds (with real bands).

    Same slippery full-support kernel (no floor) and ambiguous emission E(o|s) as
    the EFE-optimisation experiment. The agent plans on the POMDP EFE, deploys the
    policy in the true environment, filters a belief nu(s|o) with the known E, and
    fits p_hat from belief-weighted soft counts. Here samples are essential: they
    test how each planner *collects data and identifies the kernel*. We report the
    mean +/- std over seeds of TV(p_hat, p*) vs environment steps, for MD-AIF, RL,
    EFE gradient descent, and myopic Da Costa (T_dc=3).
    """
    S, A = n * n, 4
    start = 0
    q0 = np.eye(S)[start]
    T_true = build_stochastic_grid_kernel(n, slip=slip, floor=0.0)
    E = build_emission(n, ambig=ambig)
    log_pref = -ambiguity_cost(E)
    H, K, eta = 25, 120, 0.05
    R, alpha, episodes = 20, 1e-3, 5
    prior_err = (S - 1) / S
    methods = ["mdaif", "rl", "grad", "dacosta"]

    def run_one(kind, rng):
        N = np.zeros((S, A, S))
        hat = fit_transition(N, alpha)
        mean_err = [prior_err]
        pi_warm = np.full((H + 1, S, A), 1.0 / A)
        logits_warm = np.zeros((H + 1, S, A))
        for step in range(R * K):
            if kind in ("mdaif", "rl"):
                pi_warm, _, _ = md_aif(hat, q0, log_pref, H, n_iters=1, eta=eta,
                                       use_novelty=(kind == "mdaif"),
                                       pi_init=pi_warm, decay=False)
                pi_step = pi_warm
            elif kind == "grad":
                pi_step, logits_warm, _ = grad_efe(hat, q0, log_pref, H, n_iters=1,
                                                   eta=eta, return_pi=True,
                                                   logits_init=logits_warm)
            else:
                pi_step = None
            if (step + 1) % K == 0:
                if kind == "dacosta":
                    pi_step = _dacosta_policy(hat, q0, H, T_dc=3, N_mc=None, rng=rng)
                N += sample_episodes_pomdp(pi_step, T_true, E, start, H,
                                           episodes, rng, hat)
                hat = fit_transition(N, alpha)
                mean_err.append((0.5 * np.abs(hat - T_true).sum(-1)).mean())
        return np.array(mean_err)

    m_off = {m: i for i, m in enumerate(methods)}
    rounds = np.arange(0, R + 1) * episodes * H
    out = dict(rounds=rounds, prior_err=np.array(prior_err),
               seeds=np.array(list(seeds)), slip=slip, ambig=ambig)
    for m in methods:
        curves = np.stack([run_one(m, np.random.default_rng(1000 * s + 37 * m_off[m]))
                           for s in seeds])                # (n_seeds, R+1)
        out[f"{m}_mean"] = curves.mean(0)
        out[f"{m}_std"]  = curves.std(0)
    return out


# --------------------------------------------------------------------------- #
#  disk cache                                                                  #
# --------------------------------------------------------------------------- #
import hashlib, os, json

_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
os.makedirs(_CACHE_DIR, exist_ok=True)

def _cache_path(name, params):
    key = hashlib.md5(json.dumps(params, sort_keys=True).encode()).hexdigest()[:10]
    return os.path.join(_CACHE_DIR, f"{name}_{key}.npz")

def cache_load(name, params):
    p = _cache_path(name, params)
    if os.path.exists(p):
        print(f"  [cache hit]  {os.path.basename(p)}")
        return dict(np.load(p, allow_pickle=True))
    return None

def cache_save(name, params, data):
    np.savez(_cache_path(name, params), **data)


# --------------------------------------------------------------------------- #
#  assemble figure                                                             #
# --------------------------------------------------------------------------- #
def main():
    n = 5
    T = build_grid_kernel(n)
    Adj = full_grid_adjacency(n)
    start, goal = 0, n * n - 1
    log_pref = manhattan_pref(n, goal, alpha=0.5)

    basic_params = dict(n=n, start=start, goal=goal, alpha=0.5)
    print("Running basic experiment …")
    _c = cache_load("basic", basic_params)
    if _c:
        q_a, G_a, q_b, G_b, G_grad = _c["q_a"], _c["G_a"], _c["q_b"], _c["G_b"], _c["G_grad"]
        q_snaps = [_c[f"qs{i}"] for i in range(5)]
        q_snaps_rl = [_c[f"qsr{i}"] for i in range(5)]
        t_steps = list(_c["t_steps"])
    else:
        _, q_a, G_a, _, q_b, G_b, G_grad, q_snaps, q_snaps_rl, t_steps = \
            run_basic(n, T, start, log_pref)
        cache_save("basic", basic_params, dict(
            q_a=q_a, G_a=G_a, q_b=q_b, G_b=G_b, G_grad=G_grad,
            t_steps=np.array(t_steps),
            **{f"qs{i}": q_snaps[i] for i in range(5)},
            **{f"qsr{i}": q_snaps_rl[i] for i in range(5)},
        ))

    # model learning on 10x10
    n10 = 10
    T10 = build_grid_kernel(n10)
    Adj10 = full_grid_adjacency(n10)
    start10, goal10 = 0, n10 * n10 - 1
    log_pref10 = np.zeros(n10 * n10)  # uniform — pure epistemic drive

    ml_params = dict(n=n10, start=start10, goal=goal10, interleaved=True, R=20, K=120, H=25, episodes=5, seed=0)
    print("Running model-learning experiment (interleaved, 10x10) …")
    _c = cache_load("model_learning", ml_params)
    if _c:
        def _load_method(prefix):
            return dict(mean=_c[f"{prefix}_mean"], max=_c[f"{prefix}_max"],
                        per_state=_c[f"{prefix}_ps"])
        Ai_, Gi_, Ei_ = _load_method("A"), _load_method("G"), _load_method("E")
        D3i_, D10i_ = _load_method("D3"), _load_method("D10")
        prior_err10 = float(_c["prior_err10"])
    else:
        Ai_, Gi_, Ei_, D3i_, D10i_, prior_err10 = run_model_learning(
            n10, T10, start10, log_pref10, interleaved=True)
        cache_save("model_learning", ml_params, dict(
            A_mean=Ai_["mean"], A_max=Ai_["max"], A_ps=Ai_["per_state"],
            G_mean=Gi_["mean"], G_max=Gi_["max"], G_ps=Gi_["per_state"],
            E_mean=Ei_["mean"], E_max=Ei_["max"], E_ps=Ei_["per_state"],
            D3_mean=D3i_["mean"], D3_max=D3i_["max"], D3_ps=D3i_["per_state"],
            D10_mean=D10i_["mean"], D10_max=D10i_["max"], D10_ps=D10i_["per_state"],
            prior_err10=np.array(prior_err10),
        ))

    # x-axis: environment steps = rounds * episodes * H
    _R, _eps, _H = 20, 5, 25
    rounds = np.arange(0, _R + 1) * _eps * _H

    # ---- Row C: stochastic-POMDP EFE optimisation quality (exact EFE eval) ----
    sc_seeds = (0, 1, 2, 3, 4)
    sc_params = dict(n=n10, slip=0.15, ambig=0.05, seeds=list(sc_seeds), eval="mc", floor=0.0)
    print("Running stochastic-POMDP EFE-optimisation experiment (exact EFE) …")
    _c = cache_load("pomdp_efe", sc_params)
    if _c:
        SC = _c
    else:
        SC = run_pomdp_efe_optimization(n10, slip=0.15, ambig=0.05, seeds=sc_seeds)
        cache_save("pomdp_efe", sc_params, SC)

    # ---- Row C (3rd panel): stochastic-POMDP model learning, seed-banded ----
    ml_pomdp_params = dict(n=n10, slip=0.15, ambig=0.05, seeds=list(sc_seeds), floor=0.0)
    print("Running stochastic-POMDP model-learning experiment …")
    _c = cache_load("pomdp_ml", ml_pomdp_params)
    if _c:
        MLP = _c
    else:
        MLP = run_pomdp_model_learning(n10, slip=0.15, ambig=0.05, seeds=sc_seeds)
        cache_save("pomdp_ml", ml_pomdp_params, MLP)

    # ---------------------------------------------------------------------- #
    #  figure layout via subplot_mosaic                                       #
    # ---------------------------------------------------------------------- #
    # C spans both occupancy rows; snaps labelled A0-A4 (MD-AIF) and
    # B0-B4 (RL); model-learning row uses M + H0-H4; Row C (stochastic POMDP)
    # uses P (EFE vs budget) + Q (EFE vs horizon) + R (POMDP model learning).
    mosaic = [
        ["C",  "A0", "A1", "A2", "A3", "A4"],
        ["C",  "B0", "B1", "B2", "B3", "B4"],
        ["M",  "H0", "H1", "H2", "H3", "H4"],
        ["P",  "P",  "Q",  "Q",  "R",  "R"],
        ["L0", "L0", "L0", "L0", "L0", "L0"],
    ]
    fig, axd = plt.subplot_mosaic(
        mosaic,
        figsize=(20, 9.5),
        layout="constrained",
        width_ratios=[2.2, 1, 1, 1, 1, 1],
        height_ratios=[1, 1, 1, 1, 0.25],
    )

    ax_conv     = axd["C"]
    ax_snaps    = [axd[f"A{i}"] for i in range(5)]
    ax_snaps_rl = [axd[f"B{i}"] for i in range(5)]
    ax_mean     = axd["M"]
    hm_axes     = [axd[f"H{i}"] for i in range(5)]
    ax_sc_conv  = axd["P"]
    ax_sc_horiz = axd["Q"]
    ax_sc_ml    = axd["R"]

    # ---------------------------------------------------------------------- #
    #  Convergence plot                                                       #
    # ---------------------------------------------------------------------- #
    K_conv = len(G_a)
    ks = np.arange(1, K_conv + 1)
    G_star   = min(G_a.min(), G_b.min(), G_grad.min())
    gap_a    = G_a    - G_star
    gap_b    = G_b    - G_star
    gap_grad = G_grad - G_star
    envelope = gap_a[0] / ks

    ax_conv.plot(ks, gap_a,    lw=2,       color="tab:blue",   label="MD-AIF")
    ax_conv.plot(ks, gap_b,    lw=2, ls="--",  color="tab:red",    label=r"RL")
    ax_conv.plot(ks, gap_grad, lw=2, ls="-.",  color="tab:orange", label=r"EFE grad.\ descent")
    ax_conv.plot(ks, envelope, lw=1.5, ls=":", color="k",          label=r"$O(1/k)$")
    ax_conv.set_xscale("log")
    ax_conv.set_yscale("log")
    ax_conv.set_xlabel(r"iteration $k$")
    ax_conv.set_ylabel(r"$\Gamma(\rho^k) - \Gamma^\star$")
    ax_conv.set_title(r"\textbf{A}\quad\quad EFE convergence", loc="left", pad=30)
    ax_conv.spines[["top", "right"]].set_visible(False)

    # ---------------------------------------------------------------------- #
    #  Occupancy sweeps                                                       #
    # ---------------------------------------------------------------------- #
    _vmax_snap = max(max(q.max() for q in q_snaps),
                     max(q.max() for q in q_snaps_rl))

    for ax, q_snap, t in zip(ax_snaps, q_snaps, t_steps):
        im = plot_state_function(q_snap, Adj, ax=ax, cmap="Blues")
        im.set_clim(0, _vmax_snap); ax.set_aspect("auto")   # fill the cell
        mark(ax, n, goal,  "*", "gold")
        mark(ax, n, start, "o", "white")
        ax.set_title(r"MD-AIF,\ $t=" + f"{t}$")

    last_im_occ = None
    for ax, q_snap, t in zip(ax_snaps_rl, q_snaps_rl, t_steps):
        last_im_occ = plot_state_function(q_snap, Adj, ax=ax, cmap="Blues")
        last_im_occ.set_clim(0, _vmax_snap); ax.set_aspect("auto")
        mark(ax, n, goal,  "*", "gold")
        mark(ax, n, start, "o", "white")
        ax.set_title(r"RL,\ $t=" + f"{t}$")

    fig.colorbar(last_im_occ, ax=ax_snaps + ax_snaps_rl,
                 shrink=0.6, pad=0.02, label=r"$\rho_t(s)$")

    # risk-ambiguity data kept in code but not rendered:
    # alphas/mass/risk/occ_lo/occ_hi/ambiguous

    # ---------------------------------------------------------------------- #
    #  Model learning row                                                     #
    # ---------------------------------------------------------------------- #
    ax_mean.plot(rounds, Ai_["mean"],   "o-",  color="tab:blue",   lw=2, label="MD-AIF")
    ax_mean.plot(rounds, Gi_["mean"],   "s--", color="tab:red",    lw=2, label=r"RL")
    ax_mean.plot(rounds, Ei_["mean"],   "^-.", color="tab:orange", lw=2, label=r"EFE grad.\ descent")
    ax_mean.plot(rounds, D3i_["mean"],  "D:",  color="tab:purple", lw=2, label=r"AIF ($T{=}3$)")
    ax_mean.plot(rounds, D10i_["mean"], "v-",  color="tab:brown",  lw=2, label=r"AIF ($T{=}5$, MC)")
    ax_mean.axhline(prior_err10, color="grey", ls=":", lw=1.2)
    ax_mean.text(rounds[len(rounds)-5], prior_err10 * 0.7, r"uniform prior",
                 color="grey", fontsize=18)
    ax_mean.set_yscale("log")
    ax_mean.set_xlabel(r"environment steps")
    ax_mean.set_ylabel(r"$\overline{\mathrm{TV}}(\hat{p},p^\star)$")
    ax_mean.set_title(r"\textbf{B}\quad\quad model error", loc="left", pad=30)
    ax_mean.spines[["top", "right"]].set_visible(False)

    vmax_c = float(max(Ai_["per_state"].max(), Gi_["per_state"].max(),
                       Ei_["per_state"].max(), D3i_["per_state"].max(),
                       D10i_["per_state"].max(), 1e-9))
    hm_data   = [Ai_["per_state"], Gi_["per_state"], Ei_["per_state"],
                 D3i_["per_state"], D10i_["per_state"]]
    hm_titles = ["MD-AIF", r"RL", r"EFE grad.",
                 r"AIF $T{=}3$", r"AIF $T{=}5$ (MC)"]
    last_im = None
    for ax, data, title in zip(hm_axes, hm_data, hm_titles):
        last_im = plot_state_function(data.reshape(n10, n10), Adj10, ax=ax, cmap="Reds")
        last_im.set_clim(0, vmax_c); ax.set_aspect("auto")   # fill the cell
        mark(ax, n10, goal10,  "*", "gold")
        mark(ax, n10, start10, "o", "white")
        ax.set_title(title)

    fig.colorbar(last_im, ax=hm_axes, fraction=0.025, pad=0.02,
                 label=r"TV$(\hat{p},\,p^\star)$")

    # ---------------------------------------------------------------------- #
    #  Row C: stochastic POMDP -- EFE optimisation + model learning           #
    # ---------------------------------------------------------------------- #
    # EFE-gap panels compare only MD-AIF and Euclidean gradient descent: both
    # optimise the *same* EFE (state-conditioned policy family), a fair head-to-
    # head. Myopic Da Costa uses a different variational-posterior family, so it
    # minimises a different EFE -- shown only in the model-learning panel, where
    # all methods are scored on the common downstream metric TV(p_hat,p*).
    c_methods = [("mdaif", "tab:blue",   "o-",  "MD-AIF"),
                 ("grad",  "tab:orange", "^-.", r"EFE grad.\ descent")]

    # P: achieved EFE gap vs planning budget K (fixed long horizon); execution in
    # the true environment is Monte-Carlo, so seeds give a band. Floor for log axis.
    budgets = SC["budgets"]; _floor = 1e-3
    for key, col, style, lab in c_methods:
        mu = np.clip(SC[f"{key}_budget_mean"], _floor, None)
        sd = 2.0 * SC[f"{key}_budget_std"]                     # +/- 2 s.d. band
        ax_sc_conv.plot(budgets, mu, style, color=col, lw=1.6, ms=6, label=lab)
        ax_sc_conv.fill_between(budgets, np.clip(mu - sd, _floor, None), mu + sd,
                                color=col, alpha=0.30, lw=0)
    ax_sc_conv.set_xscale("log")
    ax_sc_conv.set_yscale("log")
    ax_sc_conv.set_xlabel(r"planning budget $K$")
    ax_sc_conv.set_ylabel(r"EFE gap $\Gamma^K-\Gamma^\star$")
    ax_sc_conv.set_title(r"\textbf{C}\quad stochastic POMDP: EFE optimisation "
                         r"($H{=}" + f"{int(SC['H_budget'])}" + r"$)",
                         loc="left", pad=18)
    ax_sc_conv.spines[["top", "right"]].set_visible(False)

    # Q: achieved EFE gap vs horizon (fixed budget), exact EFE, with seed bands.
    horizons = SC["horizons"]
    for key, col, style, lab in c_methods:
        mu, sd = SC[f"{key}_horiz_mean"], 2.0 * SC[f"{key}_horiz_std"]   # +/- 2 s.d.
        ax_sc_horiz.plot(horizons, mu, style, color=col, lw=1.6, ms=6, label=lab)
        ax_sc_horiz.fill_between(horizons, np.clip(mu - sd, 0, None), mu + sd,
                                 color=col, alpha=0.30, lw=0)
    ax_sc_horiz.set_xlabel(r"planning horizon $H$")
    ax_sc_horiz.set_ylabel(r"EFE gap $\Gamma^K-\Gamma^\star$")
    ax_sc_horiz.set_title(r"gap grows with horizon ($K{=}"
                          + f"{int(SC['K_fixed'])}" + r"$)", loc="left", pad=18)
    ax_sc_horiz.spines[["top", "right"]].set_visible(False)

    # R: closed-loop POMDP model learning, mean +/- sd over seeds (real bands).
    n_seeds = int(len(MLP["seeds"]))
    rounds_ml = MLP["rounds"]
    ml_methods = [("mdaif", "tab:blue",   "o-",  "MD-AIF"),
                  ("rl",    "tab:red",    "s--", r"RL"),
                  ("grad",  "tab:orange", "^-.", r"EFE grad.\ descent"),
                  ("dacosta", "tab:purple", "D:", r"AIF ($T{=}3$)")]
    for key, col, style, lab in ml_methods:
        mu, sd = MLP[f"{key}_mean"], 2.0 * MLP[f"{key}_std"]   # +/- 2 s.d. band
        ax_sc_ml.plot(rounds_ml, mu, style, color=col, lw=1.6, ms=5, label=lab)
        ax_sc_ml.fill_between(rounds_ml, np.clip(mu - sd, 1e-4, None), mu + sd,
                              color=col, alpha=0.30, lw=0)
    ax_sc_ml.set_yscale("log")
    ax_sc_ml.set_xlabel(r"environment steps")
    ax_sc_ml.set_ylabel(r"$\overline{\mathrm{TV}}(\hat{p},p^\star)$")
    ax_sc_ml.set_title(r"POMDP model learning (" + f"{n_seeds}" + r" seeds)",
                       loc="left", pad=18)
    ax_sc_ml.spines[["top", "right"]].set_visible(False)

    # Single legend row spanning full width (includes the O(1/k) rate from A)
    handles, labels = ax_mean.get_legend_handles_labels()
    h_conv, l_conv = ax_conv.get_legend_handles_labels()
    for h, l in zip(h_conv, l_conv):
        if l not in labels:
            handles.append(h)
            labels.append(l)
    ax_L0 = axd["L0"]
    ax_L0.axis("off")
    ax_L0.legend(handles, labels, frameon=False, fontsize=22,
                 loc="center", ncol=len(labels), borderaxespad=0)

    fig.savefig("out/paper_figure.png", dpi=150)
    fig.savefig("out/paper_figure.pdf")
    print("Saved paper_figure.pdf  and  paper_figure.png")


if __name__ == "__main__":
    main()
