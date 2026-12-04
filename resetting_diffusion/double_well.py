# /// script
# dependencies = ["numpy", "scipy"]
# ///
# Run: uv run --no-project --with numpy --with scipy python double_well.py
"""Nonlinear checks for the mirror step on the visitation of a diffusion (thesis Ch. 5, Beyond finite spaces).

ds = u dt + dW,  Var dW = sigma2 dt  (no passive drift, B = 1),
reward r(s,a) = -l(s) - R a^2 with the double well l(s) = (s^2 - 1)^2,
reference policy N(0, 1/Lam0), step alpha.  The step keeps Gaussian actions with variance
Sig_a = 1/(Lam0 + 2 alpha R) and mean u, and the noise is matched to it, sigma2 = Sig_a.
Per unit time the objective is <-l, mu> - <u^2/(2 alpha sigma2), mu> - c_alpha.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

alpha, R, Lam0 = 1.0, 0.5, 1.0
Sig_a = 1.0 / (Lam0 + 2 * alpha * R)
sigma2 = Sig_a                                   # matched noise
c_alpha = np.log(1 + 2 * alpha * R / Lam0) / (2 * alpha)
L, N = 3.0, 1201
s = np.linspace(-L, L, N); h = s[1] - s[0]
ell = (s**2 - 1) ** 2
w = np.full(N, h); w[[0, -1]] = h / 2          # trapezoid weights
mu0 = np.exp(-s**2 / (2 * 0.1**2)); mu0 /= w @ mu0   # resets to the barrier top, N(0, 0.1^2)


def lap():
    """Neumann second difference (reflecting walls)."""
    main = -2 * np.ones(N); off = np.ones(N - 1)
    D = sp.diags([off, main, off], [-1, 0, 1], format="lil")
    D[0, 1] = 2; D[-1, -2] = 2
    return D.tocsr() / h**2


D2 = lap()


def grad(V):
    g = np.gradient(V, h); g[[0, -1]] = 0.0
    return g


def drift_op(u):
    """Central discretization of u * d/ds (the cell Peclet number |u| h / sigma2 is about 0.01)."""
    A = sp.diags([-u[1:] / (2 * h), u[:-1] / (2 * h)], [-1, 1], format="lil")
    A[0, :] = 0; A[-1, :] = 0
    return A.tocsr()


def soft_hjb(rho, iters=200):
    """Policy iteration for rho V = max_u [-l - c - u^2/(2 alpha sigma2) + u V' + sigma2/2 V''], lambda = rho <mu0,V>."""
    u = np.zeros(N)
    for _ in range(iters):
        Lop = drift_op(u) + 0.5 * sigma2 * D2
        V = spla.spsolve((rho * sp.eye(N) - Lop).tocsc(), -ell - c_alpha - u**2 / (2 * alpha * sigma2))
        u_new = alpha * sigma2 * grad(V)
        if np.max(np.abs(u_new - u)) < 1e-11:
            break
        u = u_new
    return V, u, rho * (w @ (mu0 * V))


def top_eig(A):
    vals, vecs = np.linalg.eig(A)
    i = np.argmax(vals.real)
    return vals[i].real, np.abs(vecs[:, i].real)


# (1) no resets: the step is a linear eigenproblem, a Schroedinger operator with potential alpha*l
H = (0.5 * sigma2 * D2 - alpha * sp.diags(ell)).toarray()
E, z = top_eig(H)
lam_eig = E / alpha - c_alpha
u_eig = sigma2 * grad(np.log(z))
p = z**2 / (w @ z**2)                             # Born rule
lam_value = w @ (p * (-ell - u_eig**2 / (2 * alpha * sigma2))) - c_alpha
print(f"(1) no resets: lambda from the ground state = {lam_eig:.6f}; "
      f"<r,nu> - D/alpha under the visitation z^2 = {lam_value:.6f}")
G = (drift_op(u_eig) + 0.5 * sigma2 * D2).toarray()
_, pst = top_eig((G * w[:, None]).T / w[:, None]); pst /= w @ pst   # stationary density of the closed loop
print(f"    stationary density of the closed loop vs z^2: max diff = {np.max(np.abs(pst - p)):.2e} "
      f"(max density {p.max():.3f})")
for rho in [1e-2, 1e-3]:
    _, _, lam_pi = soft_hjb(rho)
    print(f"    soft HJB by policy iteration at rho={rho:g}: lambda = {lam_pi:.6f}")

# (2) with resets: the visitation step (nonlinear) vs the exact path posterior (linear, reset as rank-one source)
print("(2) rho     lambda (step)   lambda' (path posterior)   gap")
for rho in [0.01, 0.1, 0.5, 1.0, 2.0]:
    _, _, lam = soft_hjb(rho)
    Hp = H - rho * np.eye(N) + rho * np.outer(np.ones(N), w * mu0)
    Ep, _ = top_eig(Hp)
    lam_p = Ep / alpha - c_alpha
    print(f"    {rho:<6g}  {lam: .6f}       {lam_p: .6f}                {lam_p - lam:.2e}")

# (3) finite horizon: Feynman-Kac.  -dz/dt = sigma2/2 z'' - alpha (l + c) z,  z(T) = 1,  V = log(z)/alpha.
T, nt = 2.0, 4000; dt = T / nt
Hfh = (0.5 * sigma2 * D2 - alpha * sp.diags(ell + c_alpha)).tocsc()
I = sp.eye(N, format="csc")
lu = spla.splu((I - 0.5 * dt * Hfh).tocsc()); Aex = I + 0.5 * dt * Hfh
zt = [np.ones(N)]
for _ in range(nt):
    zt.append(lu.solve(Aex @ zt[-1]))
zt = zt[::-1]                                    # zt[k] is z at time k*dt
glogz = [grad(np.log(zk)) for zk in zt]
s0 = 0.0; i0 = np.argmin(np.abs(s - s0))
V0 = np.log(zt[0][i0]) / alpha
rng = np.random.default_rng(1)
M, mstep = 20000, 2000; hdt = T / mstep
# passive paths: z(0, s0) = E[exp(-alpha int (l + c))]
x = np.full(M, s0); cost = np.zeros(M)
for k in range(mstep):
    cost += ((x**2 - 1) ** 2 + c_alpha) * hdt
    x = np.clip(x + np.sqrt(sigma2 * hdt) * rng.standard_normal(M), -L, L)
fk = np.exp(-alpha * cost)
print(f"(3) finite horizon T={T}, s0={s0}: V(0,s0) from the PDE = {V0:.4f}; "
      f"passive paths (Feynman-Kac) give {np.log(fk.mean())/alpha:.4f} +- {fk.std()/fk.mean()/np.sqrt(M)/alpha:.4f}, "
      f"relative std of the weights {fk.std()/fk.mean():.2f}")
# controlled paths, u = sigma2 d/ds log z(t, s)
x = np.full(M, s0); ret = np.zeros(M); fkc = np.zeros(M); logw = np.zeros(M)
for k in range(mstep):
    u = sigma2 * np.interp(x, s, glogz[min(int(round(k * hdt / dt)), nt)])
    ret += (-(x**2 - 1) ** 2 - c_alpha - u**2 / (2 * alpha * sigma2)) * hdt
    fkc += ((x**2 - 1) ** 2 + c_alpha) * hdt
    dW = np.sqrt(sigma2 * hdt) * rng.standard_normal(M)
    logw += -(u / sigma2) * dW - 0.5 * u**2 / sigma2 * hdt      # Girsanov: passive law relative to controlled
    x = np.clip(x + u * hdt + dW, -L, L)
wc = np.exp(-alpha * fkc + logw)
print(f"    controlled paths: mean reward - divergence/alpha = {ret.mean():.4f} +- {ret.std()/np.sqrt(M):.4f}; "
      f"importance weights give {np.log(wc.mean())/alpha:.4f}, relative std {wc.std()/wc.mean():.3f}")
