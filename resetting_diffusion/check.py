# /// script
# dependencies = ["numpy", "scipy"]
# ///
# Run: uv run --no-project --with numpy --with scipy python check.py
"""Numerical checks for the soft mirror step on the visitation of a resetting linear diffusion.

ds = (A s + B a) dt + dW,  dW ~ N(0, Sigma_w dt),  reset to mu0 = N(0, Sigma0) at rate rho.
reward r(x) = -x^T Mt x, Mt = diag(M, R).  Reference policy pi_ref(a|s) = N(-K_ref s, Sigma_ref).
Mirror step from nu_ref with step alpha:  max_nu <r,nu> - (1/alpha) D(nu || nu_ref).
"""
import numpy as np
from scipy.optimize import fsolve
from scipy.linalg import solve_continuous_lyapunov, solve_continuous_are

rng = np.random.default_rng(0)
n, p = 2, 1
A = np.array([[0.0, 1.0], [-1.0, 0.3]])          # unstable oscillator
B = np.array([[0.0], [1.0]])
M = np.diag([1.0, 0.5]); R = np.array([[0.2]])
Sigma_w = np.diag([0.05, 0.2]); Sigma0 = np.diag([1.0, 1.0])
rho = 0.5; alpha = 2.0                           # temperature beta = 1/alpha
K_ref = np.array([[0.5, 0.5]]); Sigma_ref = np.array([[1.5]])
P_ref = np.linalg.inv(Sigma_ref)

sym = lambda X: 0.5 * (X + X.T)
def unpack(v): S = np.zeros((n, n)); S[np.triu_indices(n)] = v; return sym(S + S.T - np.diag(np.diag(S)))
def pack(S): return S[np.triu_indices(n)]

def tilt(S):
    """Gaussian tilt of the reference by exp(alpha Q): new precision and gain."""
    Pn = P_ref + 2 * alpha * R
    Kn = np.linalg.solve(Pn, P_ref @ K_ref + 2 * alpha * B.T @ S)
    return Pn, Kn

def soft_are(v):
    S = unpack(v); Pn, Kn = tilt(S)
    res = M + A.T @ S + S @ A - rho * S - (Kn.T @ Pn @ Kn - K_ref.T @ P_ref @ K_ref) / (2 * alpha)
    return pack(sym(res))

S = unpack(fsolve(soft_are, pack(np.eye(n)), xtol=1e-13))
Pn, Kn = tilt(S); Sigma_pi = np.linalg.inv(Pn)
c = (np.trace(Sigma_w @ S) + np.log(np.linalg.det(np.eye(p) + 2 * alpha * R @ Sigma_ref)) / (2 * alpha)) / rho
lam = -rho * (np.trace(Sigma0 @ S) + c)
print("soft ARE residual", np.abs(soft_are(pack(S))).max())
print("S =\n", S, "\nK* =", Kn, " Sigma_pi* =", Sigma_pi)
print("gain lambda =", lam, " = reset", -rho*np.trace(Sigma0@S), " + noise", -np.trace(Sigma_w@S),
      " + entropy", -np.log(np.linalg.det(np.eye(p)+2*alpha*R@Sigma_ref))/(2*alpha))

def stationary_moment(K):
    Acl = A - B @ K - 0.5 * rho * np.eye(n)
    if np.max(np.linalg.eigvals(Acl).real) >= 0: return None
    return solve_continuous_lyapunov(Acl, -(Sigma_w + rho * Sigma0))

def kl_rate(K, Sp, Pi, Kr, Pr):
    d = K - Kr
    return 0.5 * (np.trace(Pr @ Sp) - p - np.log(np.linalg.det(Pr @ Sp)) + np.trace(d.T @ Pr @ d @ Pi))

def reward_rate(K, Sp, Pi):
    return -np.trace(M @ Pi) - np.trace(R @ (K @ Pi @ K.T + Sp))

def objective(K, Sp):
    Pi = stationary_moment(K)
    if Pi is None: return -np.inf
    return reward_rate(K, Sp, Pi) - kl_rate(K, Sp, Pi, K_ref, P_ref) / alpha

F_star = objective(Kn, Sigma_pi)
print("\n(1) value identity at the optimum:  F(nu*) =", F_star, "  lambda =", lam, "  diff", F_star - lam)

worst = -np.inf; worst_id = 0
for _ in range(2000):
    K = Kn + 0.5 * rng.standard_normal(Kn.shape); L = np.sqrt(Sigma_pi) * np.exp(0.5 * rng.standard_normal())
    Sp = L @ L.T
    F = objective(K, Sp)
    if np.isfinite(F):
        worst = max(worst, F - F_star)
        Pi = stationary_moment(K)
        # value identity for every nu:  F(nu) = lambda - (1/alpha) D(nu || nu*)
        worst_id = max(worst_id, abs(F - (lam - kl_rate(K, Sp, Pi, Kn, Pn) / alpha)))
print("(2) max over 2000 random policies of F(nu) - F(nu*) =", worst, "(should be <= 0)")
print("(3) max |F(nu) - [lambda - D(nu||nu*)/alpha]| =", worst_id)

# (4) flat reference: mean feedback is the discounted LQR gain
S_lqr = solve_continuous_are(A - 0.5 * rho * np.eye(n), B, M, R)
K_lqr = np.linalg.solve(R, B.T @ S_lqr)
P_ref_save = P_ref.copy()
for eps in [1e-2, 1e-4, 1e-6]:
    P_ref = eps * np.eye(p)
    S_e = unpack(fsolve(soft_are, pack(S_lqr), xtol=1e-13)); _, K_e = tilt(S_e)
    print(f"(4) flat reference, prior precision {eps:g}: |K - K_LQR| = {np.abs(K_e - K_lqr).max():.2e}, |S - S_LQR| = {np.abs(S_e - S_lqr).max():.2e}")
P_ref = P_ref_save

# (5) time discretization: discrete exact mirror step (resetting chain, step dt) converges to the continuum
def discrete(dt, iters=200000):
    gam = 1 - rho * dt; Ad = np.eye(n) + A * dt; Bd = B * dt; ad = alpha / dt
    Sd = S.copy(); cd = 0.0
    for _ in range(iters):
        Hss = M * dt + gam * Ad.T @ Sd @ Ad; Haa = R * dt + gam * Bd.T @ Sd @ Bd; Has = gam * Bd.T @ Sd @ Ad
        Pn_d = P_ref + 2 * ad * Haa
        Kd = np.linalg.solve(Pn_d, P_ref @ K_ref + 2 * ad * Has)
        Snew = Hss - (Kd.T @ Pn_d @ Kd - K_ref.T @ P_ref @ K_ref) / (2 * ad)
        cnew = gam * (np.trace(Sigma_w * dt @ Sd) + cd) + np.log(np.linalg.det(Pn_d @ Sigma_ref)) / (2 * ad)
        if np.abs(Snew - Sd).max() < 1e-14 and abs(cnew - cd) < 1e-12: break
        Sd, cd = sym(Snew), cnew
    lam_d = (1 - gam) * (-(np.trace(Sigma0 @ Sd) + cd))
    return Kd, Pn_d, lam_d / dt
for dt in [0.1, 0.01, 0.001]:
    Kd, Pd, ld = discrete(dt)
    print(f"(5) dt={dt:<6g} |K_dt - K*| = {np.abs(Kd - Kn).max():.2e}, |Prec_dt - Prec*| = {np.abs(Pd - Pn).max():.2e}, gain/dt - lambda = {ld - lam:.2e}")

# (6) finite horizon: the soft Riccati differential equation vs the discrete recursion of the clock chain
from scipy.integrate import solve_ivp
T, M_T = 2.0, np.diag([2.0, 0.0])

def ode(t, v):
    St = v.reshape(n, n); Pn_, Kn_ = tilt(St)
    rhs = M + A.T @ St + St @ A - (Kn_.T @ Pn_ @ Kn_ - K_ref.T @ P_ref @ K_ref) / (2 * alpha)
    return -sym(rhs).ravel()                       # dS/dt = -rhs, integrated backward from S(T) = M_T
sol = solve_ivp(ode, [T, 0.0], M_T.ravel(), rtol=1e-12, atol=1e-12)
S0 = sol.y[:, -1].reshape(n, n); _, G0 = tilt(S0)

def discrete_fh(dt):
    Ad = np.eye(n) + A * dt; Bd = B * dt; ad = alpha / dt
    Sd = M_T.copy()
    for _ in range(int(round(T / dt))):
        Hss = M * dt + Ad.T @ Sd @ Ad; Haa = R * dt + Bd.T @ Sd @ Bd; Has = Bd.T @ Sd @ Ad
        Pn_d = P_ref + 2 * ad * Haa
        Gd = np.linalg.solve(Pn_d, P_ref @ K_ref + 2 * ad * Has)
        Sd = sym(Hss - (Gd.T @ Pn_d @ Gd - K_ref.T @ P_ref @ K_ref) / (2 * ad))
    return Sd, Gd
for dt in [0.1, 0.01, 0.001]:
    Sd, Gd = discrete_fh(dt)
    print(f"(6) finite horizon T={T}, dt={dt:<6g} |S_dt(0) - S(0)| = {np.abs(Sd - S0).max():.2e}, |G_dt(0) - G(0)| = {np.abs(Gd - G0).max():.2e}")
