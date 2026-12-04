"""Visitation manifold of a resetting planning process (finite S, A).

Conventions follow neurips_2026_cameraready.tex:
  P[s, a, s']      transition model
  rho[s, a]        reset probability
  mu[s]            restart law
  P_rho            (1 - rho) P + rho mu
  K                flow residual, (K nu)(s) = nu_S(s) - sum_{s',a'} P_rho(s | s',a') nu(s',a')
  V_+              {nu > 0 : K nu = 0, <1, nu> = 1}
  phi(nu)          sum nu log pi_nu (negative conditional entropy)
Vectors on S x A are flattened in C order, index s * nA + a.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import null_space


@dataclass
class ResettingProcess:
    P: np.ndarray    # (S, A, S)
    rho: np.ndarray  # (S, A)
    mu: np.ndarray   # (S,)

    def __post_init__(self):
        self.nS, self.nA = self.rho.shape
        self.n = self.nS * self.nA
        self.P_rho = (1 - self.rho)[..., None] * self.P + self.rho[..., None] * self.mu
        # marginal map Xi: R^{SxA} -> R^S
        self.Xi = np.kron(np.eye(self.nS), np.ones((1, self.nA)))
        # K = Xi - P_rho^T as an (S, S*A) matrix
        self.K = self.Xi - self.P_rho.reshape(self.n, self.nS).T
        # orthonormal basis of the tangent space T = ker K  cap  ker 1^T
        self.E = null_space(np.vstack([self.K, np.ones((1, self.n))]))
        assert self.E.shape[1] == self.nS * (self.nA - 1), self.E.shape

    @property
    def rho_min(self) -> float:
        return float(self.rho.min())

    # ── points ────────────────────────────────────────────────────────────
    def stationary(self, pi: np.ndarray) -> np.ndarray:
        """Stationary visitation nu^pi of P_rho^pi, pi of shape (S, A)."""
        M = self.P_rho.reshape(self.n, self.nS)[:, :, None] * pi[None]  # (sa, s', a')
        M = M.reshape(self.n, self.n)
        A = np.vstack([np.eye(self.n) - M.T, np.ones((1, self.n))])
        b = np.zeros(self.n + 1)
        b[-1] = 1.0
        nu, *_ = np.linalg.lstsq(A, b, rcond=None)
        return nu

    def policy(self, nu: np.ndarray) -> np.ndarray:
        nu = nu.reshape(self.nS, self.nA)
        return nu / nu.sum(1, keepdims=True)

    def marginal(self, z: np.ndarray) -> np.ndarray:
        return self.Xi @ z

    # ── potential and charts ──────────────────────────────────────────────
    def phi(self, nu: np.ndarray) -> float:
        return float(nu @ np.log(self.policy(nu)).ravel())

    def m_coords(self, nu: np.ndarray) -> np.ndarray:
        """Affine mixture chart: coordinates of nu in the plane nu_c + T."""
        return self.E.T @ nu

    def e_coords(self, nu: np.ndarray) -> np.ndarray:
        """Exponential chart: the class log pi_nu + gauge, paired with the basis of T.

        Well defined on classes, since the gauge im K^T + R1 annihilates T.
        """
        return self.E.T @ np.log(self.policy(nu)).ravel()

    def bregman(self, nu: np.ndarray, nu_ref: np.ndarray) -> float:
        """D_phi(nu || nu_ref) = sum_s nu_S(s) KL(pi_nu(.|s) || pi_ref(.|s))."""
        p, q = self.policy(nu), self.policy(nu_ref)
        return float(nu @ (np.log(p) - np.log(q)).ravel())

    # ── metric ────────────────────────────────────────────────────────────
    def metric(self, nu: np.ndarray) -> np.ndarray:
        """Kakade metric g_nu in the basis E, eq. (metric)."""
        nS = self.marginal(nu)
        G_joint = self.E.T @ (self.E / nu[:, None])
        XE = self.Xi @ self.E
        G_marg = XE.T @ (XE / nS[:, None])
        return G_joint - G_marg

    def marginal_form(self, nu: np.ndarray) -> np.ndarray:
        """a^2 = ||u_S||^2_{nu_S} as a quadratic form in the basis E."""
        XE = self.Xi @ self.E
        return XE.T @ (XE / self.marginal(nu)[:, None])

    # ── mirror step (Theorem md-npg) ──────────────────────────────────────
    def mirror_step(self, pi_k: np.ndarray, r: np.ndarray, alpha: float,
                    tol: float = 1e-13, max_iter: int = 100_000):
        """One mirror-descent step for the linear reward r (shape (S, A)).

        Solves the soft average-reward Bellman equation
            V(s) + lam = alpha^{-1} log sum_a pi_k(a|s) exp(alpha Q(s,a)),  Q = r + P_rho V
        by relative value iteration and returns
            log pi_{k+1} = log pi_k + alpha (Q - V - lam).
        """
        V = np.zeros(self.nS)
        logpi = np.log(pi_k)
        for _ in range(max_iter):
            Q = r + self.P_rho @ V
            z = logpi + alpha * Q
            zmax = z.max(1, keepdims=True)
            TV = (zmax[:, 0] + np.log(np.exp(z - zmax).sum(1))) / alpha
            lam = TV[0]
            V_new = TV - lam
            if np.max(np.abs(V_new - V)) < tol:
                V = V_new
                break
            V = V_new
        else:
            raise RuntimeError("relative value iteration did not converge")
        Q = r + self.P_rho @ V
        logpi_new = logpi + alpha * (Q - V[:, None] - lam)
        return np.exp(logpi_new), V, lam


# ── values ─────────────────────────────────────────────────────────────────

def value(proc: ResettingProcess, nu: np.ndarray, r: np.ndarray):
    """Solve Q = r - rbar + P_rho V, V = E_pi Q (paper eq:value), V(0) = 0."""
    pi = proc.policy(nu)
    rbar = r.ravel() @ nu
    Ppi = np.einsum("sat,ta->sat", proc.P_rho, pi)  # (s,a) -> (t, a')
    # V(s) = sum_a pi(a|s) [r(s,a) - rbar + sum_t P_rho(t|s,a) V(t)]
    M = np.einsum("sa,sat->st", pi, proc.P_rho)
    b = (pi * (r - rbar)).sum(1)
    A = np.vstack([np.eye(proc.nS) - M, np.eye(proc.nS)[:1]])
    V, *_ = np.linalg.lstsq(A, np.append(b, 0.0), rcond=None)
    resid = np.abs((np.eye(proc.nS) - M) @ V - b).max()
    return V, rbar, resid



# ── objectives ────────────────────────────────────────────────────────────

def kl_objective(proc: ResettingProcess, m: np.ndarray, c: np.ndarray):
    """F(nu) = KL(nu || m) + <c, nu>, the biased generative model of Prop. relsmooth(i).

    Returns (F, gradF) as functions of the flat visitation nu.
    """
    m, c = m.ravel(), c.ravel()

    def F(nu):
        return float(nu @ (np.log(nu) - np.log(m)) + c @ nu)

    def gradF(nu):
        return np.log(nu) + 1 - np.log(m) + c

    return F, gradF


def marginal_constant(proc: ResettingProcess, nus) -> float:
    """chi = sup over the given points of the largest eigenvalue of a^2 relative to b^2 = g."""
    chi = 0.0
    for nu in nus:
        G = proc.metric(nu)
        Am = proc.marginal_form(nu)
        L = np.linalg.cholesky(G)
        Li = np.linalg.inv(L)
        chi = max(chi, float(np.linalg.eigvalsh(Li @ Am @ Li.T).max()))
    return chi
