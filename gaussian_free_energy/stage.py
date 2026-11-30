"""Light-sheet stage alignment as a Gaussian free energy (thesis Ch5, second system of the Gaussian experiment).

Scales from the flamingo-rl simulator of the Flamingo light-sheet microscope (all lengths in mm):
camera 2048 px x 0.65 um (field of view 1.33 mm), specimen radius about 0.22 mm along z, initial
offsets from SAFE_BOUNDS (uniform, s.d. 0.30, 0.30, 0.51 mm), rotation-axis misalignment uniform
+-0.5 mm (s.d. 0.29 mm), stage steps up to 0.2, 0.2, 0.08 mm, rotation up to 8 deg per step, z wobble 1-10 um.

State x = (m, q): m in R^3 is the rotation axis relative to the optical centre (it moves with the stage),
q in R^2 the specimen's fixed x-y offset from the axis. A stage move u gives m' = m - u + w, q' = q.
The tube turns by a planned schedule theta_t, and the camera sees the offset e_t = m_t + [R(theta_t) q; 0].
The preference is N(0, P) on e_t: the specimen inside the field of view and on the focal plane.

Gamma(pi) = sum_t E[u^T R u] + lam sum_{t=1..T} KL(law(e_t) || N(0,P)) + beta sum_t E KL(pi_t || pi_ref).
Each mirror step is one soft Riccati pass; the optimum over linear-Gaussian controllers is a conic
program in the joint moments, solved independently with cvxpy/Clarabel.
"""
import json, numpy as np, cvxpy as cp

n, p = 5, 3
A = np.eye(n)
B = np.vstack([-np.eye(3), np.zeros((2, 3))])
G = np.hstack([A, B])
Sw = np.diag([1e-6, 1e-6, 2.5e-5, 0.0, 0.0])            # 1 um stage jitter in x, y; 5 um z wobble
S0 = np.diag([0.29**2, 0.29**2, 0.51**2, 0.20**2, 0.20**2])
fov = 2048 * 0.65e-3                                      # 1.33 mm
Pt = np.diag([(fov / 4)**2, (fov / 4)**2, 0.11**2])       # 2 s.d. inside the field of view, 1 s.d. = half the z-radius
Pti = np.linalg.inv(Pt)
step = np.array([0.2, 0.2, 0.08])
R = 0.1 * np.diag(1 / step**2)                            # a full step costs 0.1 per axis
Sref = np.diag((step / 2)**2)                             # reference: random moves of half a step, no feedback
Kref = np.zeros((p, n))

def H_of(theta):
    c, s = np.cos(theta), np.sin(theta)
    H = np.zeros((3, n)); H[:, :3] = np.eye(3); H[:2, 3:] = [[c, -s], [s, c]]
    return H

def schedule(T):                                          # one full turn, 360/T deg per step
    return [H_of(2 * np.pi * t / T) for t in range(T + 1)]

def moments(K, Sg, T):
    C = [S0]
    for t in range(T):
        c, k = C[-1], K[t]
        X = np.block([[c, -c @ k.T], [-k @ c, k @ c @ k.T + Sg[t]]]); C.append(G @ X @ G.T + Sw)
    return C

def kl0(Ce, P):
    Pi = np.linalg.inv(P)
    return 0.5 * (np.trace(Pi @ Ce) - len(P) + np.linalg.slogdet(P)[1] - np.linalg.slogdet(Ce)[1])

def gamma(K, Sg, lam, beta, T, Hs):
    C = moments(K, Sg, T); v = 0.0; Si = np.linalg.inv(Sref)
    for t in range(T):
        v += np.trace(R @ (K[t] @ C[t] @ K[t].T + Sg[t]))
        if beta > 0:
            dK = K[t] - Kref
            v += beta * 0.5 * (np.trace(Si @ Sg[t]) - p + np.linalg.slogdet(Sref)[1] - np.linalg.slogdet(Sg[t])[1]
                               + np.trace(dK.T @ Si @ dK @ C[t]))
    for t in range(1, T + 1): v += lam * kl0(Hs[t] @ C[t] @ Hs[t].T, Pt)
    return v

def md_step(K, Sg, lam, beta, eta, T, Hs):
    C = moments(K, Sg, T)
    Ms = [None] + [lam * 0.5 * Hs[t].T @ (Pti - np.linalg.inv(Hs[t] @ C[t] @ Hs[t].T)) @ Hs[t] for t in range(1, T + 1)]
    S = Ms[T].copy(); Kn, Sn = [None] * T, [None] * T; w = 1 / eta + beta
    for t in reversed(range(T)):
        H = np.zeros((n + p, n + p))
        if t > 0: H[:n, :n] = Ms[t]
        H[n:, n:] = R; H = H + G.T @ S @ G
        for k, sg, wj in [(K[t], Sg[t], 1 / eta), (Kref, Sref, beta)]:
            if wj > 0:
                E = np.hstack([k, np.eye(p)]); H = H + wj * 0.5 * E.T @ np.linalg.inv(sg) @ E
        Haa, Has, Hss = H[n:, n:], H[n:, :n], H[:n, :n]
        if np.min(np.linalg.eigvalsh(Haa)) <= 0: return None
        Kn[t] = np.linalg.solve(Haa, Has); Sn[t] = w * np.linalg.inv(2 * Haa)
        S = Hss - Has.T @ np.linalg.solve(Haa, Has)
    return Kn, Sn

def run_md(lam, beta, eta, T, iters):
    Hs = schedule(T); K = [Kref.copy() for _ in range(T)]; Sg = [Sref.copy() for _ in range(T)]
    v = [gamma(K, Sg, lam, beta, T, Hs)]
    for k in range(iters):
        out = md_step(K, Sg, lam, beta, eta, T, Hs)
        if out is None: return np.array(v), k, K, Sg
        K, Sg = out; v.append(gamma(K, Sg, lam, beta, T, Hs))
    return np.array(v), None, K, Sg

def ground_truth(lam, beta, T):
    Hs = schedule(T); X = [cp.Variable((n + p, n + p), PSD=True) for _ in range(T)]
    cons = [X[0][:n, :n] == S0]; Cs = [S0]
    for t in range(T):
        Cn = G @ X[t] @ G.T + Sw; Cs.append(Cn)
        if t + 1 < T: cons.append(X[t + 1][:n, :n] == Cn)
    obj = 0
    for t in range(T): obj += cp.trace(R @ X[t][n:, n:])
    for t in range(1, T + 1):
        obj += lam * 0.5 * (cp.trace(Pti @ Hs[t] @ Cs[t] @ Hs[t].T) - 3 + np.linalg.slogdet(Pt)[1] - cp.log_det(Hs[t] @ Cs[t] @ Hs[t].T))
    if beta > 0:
        Si = np.linalg.inv(Sref); E = np.hstack([Kref, np.eye(p)])
        for t in range(T):
            Y = cp.Variable((p, p), PSD=True)
            cons.append(cp.bmat([[X[t][n:, n:] - Y, X[t][n:, :n]], [X[t][:n, n:], X[t][:n, :n]]]) >> 0)
            obj += beta * 0.5 * (cp.trace(Si @ E @ X[t] @ E.T) - p + np.linalg.slogdet(Sref)[1] - cp.log_det(Y))
    pr = cp.Problem(cp.Minimize(obj), cons); pr.solve(solver=cp.CLARABEL, tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10)
    return float(pr.value)

def largest_stable_eta(lam, beta, T, iters=300):
    lo, hi = 1e-4, 4.0
    for _ in range(25):
        mid = np.sqrt(lo * hi)
        _, fail, _, _ = run_md(lam, beta, mid, T, iters)
        lo, hi = (mid, hi) if fail is None else (lo, mid)
    return float(lo)

def in_view(C, T, samples=200000, seed=0):
    """Probability per step that the specimen centre is in the field of view and within its z-radius of focus."""
    rng = np.random.default_rng(seed); Hs = schedule(T); out = []
    for t in range(T + 1):
        Ce = Hs[t] @ C[t] @ Hs[t].T; e = rng.multivariate_normal(np.zeros(3), Ce, size=samples)
        out.append(float(np.mean((np.abs(e[:, 0]) < fov / 2) & (np.abs(e[:, 1]) < fov / 2) & (np.abs(e[:, 2]) < 0.22))))
    return out

if __name__ == "__main__":
    T = 48; out = {"T": T, "arms": {}}
    for lam, beta in [(1.0, 1.0), (1.0, 0.1), (1.0, 0.0)]:
        gt = ground_truth(lam, beta, T); em = largest_stable_eta(lam, beta, T); eta = 0.5 * em
        v, fail, K, Sg = run_md(lam, beta, eta, T, 1500)
        C = moments(K, Sg, T)
        out["arms"][f"{lam},{beta}"] = {"gt": gt, "eta_max": em, "eta": eta, "fail": fail, "gap": (v - gt).tolist(),
                                       "in_view": in_view(C, T)}
        g = v - gt
        print(f"lam={lam} beta={beta} gt={gt:.5f} eta_max={em:.4g} fail={fail} gap@0,10,50,100,400,1500:",
              [f"{g[i]:.2e}" for i in [0, 10, 50, 100, 400, len(g) - 1]], flush=True)
    Cr = moments([Kref] * T, [Sref] * T, T); out["in_view_reference"] = in_view(Cr, T)
    json.dump(out, open("stage_results.json", "w"))
    iv = out["arms"]["1.0,1.0"]["in_view"]
    print("in view, reference:", [round(x, 3) for x in out["in_view_reference"][::12]])
    print("in view, optimum b=1:", [round(x, 3) for x in iv[::12]])
