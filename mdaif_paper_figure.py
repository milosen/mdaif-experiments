r"""
Paper figure: MD-AIF on gridworld environments.

  Row A  -- 5x5 gridworld: EFE convergence | MD-AIF/RL occupancy sweeps over t
  Row B  -- 10x10 gridworld: interleaved model learning (mean TV + per-state heatmaps)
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
                             use_novelty=True)
    pi_b, q_b, G_b = md_aif(T, q0, log_pref, H, n_iters=K, eta=eta,
                             use_novelty=False)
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

    def _dacosta_pi_exact(model, T_dc):
        """Exact DaCosta's AIF policy via full enumeration (feasible for T_dc <= 4)."""
        import itertools
        seqs = np.array(list(itertools.product(range(A), repeat=T_dc)))
        first_a = seqs[:, 0]
        b = np.eye(S)[None].repeat(len(seqs), axis=0)   # (n_seqs, S, S)
        G = np.zeros((len(seqs), S))
        for step in range(T_dc):
            T_mats = np.transpose(model[:, seqs[:, step], :], (1, 0, 2))  # (n_seqs, S, S)
            b = np.einsum('mks,mst->mkt', b, T_mats)
            bm = np.clip(b, EPS, None)
            G += (bm * np.log(bm)).sum(-1)
        log_pi = np.full((S, A), -np.inf)
        for a in range(A):
            g_a = -G[first_a == a]
            log_pi[:, a] = g_a.max(0) + np.log(np.exp(g_a - g_a.max(0)).sum(0))
        log_pi -= log_pi.max(-1, keepdims=True)
        pi_sa = np.exp(log_pi); pi_sa /= pi_sa.sum(-1, keepdims=True)
        return np.broadcast_to(pi_sa[None], (H + 1, S, A)).copy()

    def _dacosta_pi_mc(model, T_dc, N_mc, dc_rng):
        """Monte Carlo DaCosta policy — samples N_mc random sequences."""
        seqs = dc_rng.integers(0, A, size=(N_mc, T_dc))
        first_a = seqs[:, 0]
        b = np.eye(S)[None].repeat(N_mc, axis=0)        # (N_mc, S, S)
        G = np.zeros((N_mc, S))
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
        return np.broadcast_to(pi_sa[None], (H + 1, S, A)).copy()

    def run_dacosta_loop(T_dc, N_mc=None):
        """DaCosta agent with planning horizon T_dc.
        Exact enumeration for T_dc<=4; MC sampling (N_mc sequences) otherwise."""
        dc_rng = np.random.default_rng(42)
        N = np.zeros((S, A, S))
        hat = fit_transition(N, alpha)
        mean_err, max_err = [prior_err], [prior_err]

        def pi_fn(model):
            if N_mc is None:
                return _dacosta_pi_exact(model, T_dc)
            return _dacosta_pi_mc(model, T_dc, N_mc, dc_rng)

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

    # ---------------------------------------------------------------------- #
    #  figure layout via subplot_mosaic                                       #
    # ---------------------------------------------------------------------- #
    # C spans both occupancy rows; snaps labelled A0-A4 (MD-AIF) and
    # B0-B4 (RL); model-learning row uses M + H0-H4.
    mosaic = [
        ["C",  "A0", "A1", "A2", "A3", "A4"],
        ["C",  "B0", "B1", "B2", "B3", "B4"],
        ["M",  "H0", "H1", "H2", "H3", "H4"],
        ["L0", "L0", "L0", "L0", "L0", "L0"],
    ]
    fig, axd = plt.subplot_mosaic(
        mosaic,
        figsize=(18, 7),
        layout="constrained",
        width_ratios=[3, 1, 1, 1, 1, 1],
        height_ratios=[1, 1, 1, 0.25],
    )

    ax_conv     = axd["C"]
    ax_snaps    = [axd[f"A{i}"] for i in range(5)]
    ax_snaps_rl = [axd[f"B{i}"] for i in range(5)]
    ax_mean     = axd["M"]
    hm_axes     = [axd[f"H{i}"] for i in range(5)]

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
    ax_conv.legend(frameon=False, fontsize=22)
    ax_conv.spines[["top", "right"]].set_visible(False)

    # ---------------------------------------------------------------------- #
    #  Occupancy sweeps                                                       #
    # ---------------------------------------------------------------------- #
    _vmax_snap = max(max(q.max() for q in q_snaps),
                     max(q.max() for q in q_snaps_rl))

    for ax, q_snap, t in zip(ax_snaps, q_snaps, t_steps):
        im = plot_state_function(q_snap, Adj, ax=ax, cmap="Blues")
        im.set_clim(0, _vmax_snap)
        mark(ax, n, goal,  "*", "gold")
        mark(ax, n, start, "o", "white")
        ax.set_title(r"MD-AIF,\ $t=" + f"{t}$")

    last_im_occ = None
    for ax, q_snap, t in zip(ax_snaps_rl, q_snaps_rl, t_steps):
        last_im_occ = plot_state_function(q_snap, Adj, ax=ax, cmap="Blues")
        last_im_occ.set_clim(0, _vmax_snap)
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
        last_im.set_clim(0, vmax_c)
        mark(ax, n10, goal10,  "*", "gold")
        mark(ax, n10, start10, "o", "white")
        ax.set_title(title)

    fig.colorbar(last_im, ax=hm_axes, fraction=0.025, pad=0.02,
                 label=r"TV$(\hat{p},\,p^\star)$")

    # Single legend row spanning full width
    handles, labels = ax_mean.get_legend_handles_labels()
    ax_L0 = axd["L0"]
    ax_L0.axis("off")
    ax_L0.legend(handles, labels, frameon=False, fontsize=22,
                 loc="center", ncol=5, borderaxespad=0)

    fig.savefig("out/paper_figure.png", dpi=150)
    fig.savefig("out/paper_figure.pdf")
    print("Saved paper_figure.pdf  and  paper_figure.png")


if __name__ == "__main__":
    main()
