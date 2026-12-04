"""Toy experiment: the visitation manifold of a two-state, two-action resetting process.

Panels
  (a) the state-action simplex (a tetrahedron) cut by ker K, for a constant reset rate
      (discounting) and a state-action-dependent hazard. The reset rate only selects the slice.
  (b) the hazard slice in the mixture chart: a policy grid, level lines of the return
      (straight, since the return is linear in nu), and mirror-descent iterates (curved).
  (c) the same in the exponential chart: the iterates are equally spaced on a straight line
      (Theorem md-npg), the return level lines are curved.
  (d) mirror descent on the biased generative model F = KL(nu || m) - <r, nu>/beta for several
      reset floors, against the rate of Proposition relsmooth.

Run (from this directory):  uv run --no-project --with numpy --with scipy --with matplotlib python toy_2s2a.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from visitation import ResettingProcess, kl_objective, marginal_constant

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from style import PALETTE, apply_style  # noqa: E402

OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)

# ── the process ───────────────────────────────────────────────────────────
# s1 = "home": a1 = stay, a2 = go to the field.
# s2 = "field": a1 = risky harvest, a2 = safe harvest; both stay in the field.
# Every life starts at home. Deterministic moves.
nS, nA = 2, 2
P = np.zeros((nS, nA, nS))
P[0, 0, 0] = P[0, 1, 1] = 1.0
P[1, 0, 1] = P[1, 1, 1] = 1.0
mu = np.array([1.0, 0.0])
r = np.array([[0.0, 0.0],
              [1.0, 0.4]])               # risky harvest pays more per step

RHO_CONST = np.full((nS, nA), 0.1)       # discounting, gamma = 0.9
RHO_HAZARD = np.array([[0.05, 0.05],     # the risky harvest ends the life often
                       [0.60, 0.05]])

discount = ResettingProcess(P, RHO_CONST, mu)
hazard = ResettingProcess(P, RHO_HAZARD, mu)

COL = {
    "const": PALETTE["ourblue"],
    "hazard": PALETTE["ourred"],
    "grid": "0.80",
    "md": PALETTE["ourviolet"],
    "level": PALETTE["ourgreen"],
}


def pol(x, y):
    """Policy with pi(a1|s1) = x, pi(a1|s2) = y."""
    return np.array([[x, 1 - x], [y, 1 - y]])


def boundary(proc, n=400):
    """Boundary of V_+ = image of the boundary of the policy square."""
    t = np.linspace(0, 1, n)
    edges = [(t, 0 * t), (0 * t + 1, t), (t[::-1], 0 * t + 1), (0 * t, t[::-1])]
    return np.array([proc.stationary(pol(x, y)) for xs, ys in edges for x, y in zip(xs, ys)])


def policy_grid(proc, chart, levels=(0.1, 0.3, 0.5, 0.7, 0.9), n=200, eps=1e-3):
    t = np.linspace(eps, 1 - eps, n)
    lines = []
    for c in levels:
        lines.append(np.array([chart(proc.stationary(pol(c, s))) for s in t]))
        lines.append(np.array([chart(proc.stationary(pol(s, c))) for s in t]))
    return lines


# ── (a) tetrahedron ───────────────────────────────────────────────────────
TET = np.array([[0, 0, 0], [1, 0, 0], [0.5, np.sqrt(3) / 2, 0],
                [0.5, np.sqrt(3) / 6, np.sqrt(2 / 3)]])
VIEW = (40, 170)
TET_LABELS = [r"$(s_1,a_1)$", r"$(s_1,a_2)$", r"$(s_2,a_1)$", r"$(s_2,a_2)$"]


def to3d(nus):
    return np.atleast_2d(nus) @ TET


def label_corners(ax, offset=4):
    """Put each corner label beside its vertex, pointing away from the projected centroid."""
    from mpl_toolkits.mplot3d import proj3d
    ax.figure.canvas.draw()
    M = ax.get_proj()
    xy = np.array([proj3d.proj_transform(*v, M)[:2] for v in TET])
    disp = ax.transData.transform(xy)
    centre = disp.mean(0)
    for (x, y), d, lab in zip(xy, disp, TET_LABELS):
        u = (d - centre) / np.linalg.norm(d - centre)
        ha = "left" if u[0] > 0.35 else "right" if u[0] < -0.35 else "center"
        va = "bottom" if u[1] > 0.35 else "top" if u[1] < -0.35 else "center"
        ax.annotate(lab, xy=(x, y), xycoords="data", xytext=(offset * u[0], offset * u[1]),
                    textcoords="offset points", ha=ha, va=va, fontsize=6)


def panel_simplex(ax):
    for i in range(4):
        for j in range(i + 1, 4):
            ax.plot(*TET[[i, j]].T, color="0.6", lw=0.6)
    for proc, key, lab in [(discount, "const", r"$\rho_1\equiv0.1$"),
                           (hazard, "hazard", r"$\rho_2(s,a)$")]:
        pts = to3d(boundary(proc, 120))
        poly = Poly3DCollection([pts], alpha=0.35, facecolor=COL[key], edgecolor=COL[key], lw=0.8)
        ax.add_collection3d(poly)
        ax.plot([], [], color=COL[key], lw=4, alpha=0.6, label=lab)
    ax.view_init(elev=VIEW[0], azim=VIEW[1])
    ax.set_axis_off()
    ax.set_box_aspect((1, 0.9, 0.8))
    label_corners(ax)
    ax.legend(loc="upper center", fontsize=6, frameon=False, bbox_to_anchor=(0.5, 0.0), ncol=2,
              handlelength=1.2, columnspacing=0.8)
    ax.set_title(r"(a) $\mathcal V_+=\ker K\cap$ simplex", fontsize=8)


# ── (b), (c) the two charts ───────────────────────────────────────────────
def md_linear(proc, pi0, alpha, n_iter):
    pis = [pi0]
    for _ in range(n_iter):
        pis.append(proc.mirror_step(pis[-1], r, alpha)[0])
    return np.array([proc.stationary(p) for p in pis])


GEO_ENDS = (pol(0.9, 0.03), pol(0.7, 0.97))


def geodesics(proc, n=60):
    """m- and e-geodesics between the two GEO_ENDS points.

    The e-geodesic is a line in theta = log pi + gauge. Its point at time t is one mirror
    step of size t for the linear reward log pi_1 - log pi_0 (Theorem md-npg), so it is
    computed by the soft Bellman solve, with no projection onto ker K.
    """
    p0, p1 = GEO_ENDS
    n0, n1 = proc.stationary(p0), proc.stationary(p1)
    ts = np.linspace(0, 1, n)
    m_geo = np.array([(1 - t) * n0 + t * n1 for t in ts])
    e_geo = np.array([n0] + [proc.stationary(proc.mirror_step(p0, np.log(p1) - np.log(p0), t)[0])
                             for t in ts[1:]])
    return m_geo, e_geo


def panel_chart(ax, proc, chart, traj, title, show_boundary, lims=None):
    for line in policy_grid(proc, chart, levels=np.linspace(0.05, 0.95, 10), eps=1e-6):
        ax.plot(*line.T, color=COL["grid"], lw=0.45, zorder=1)
    if show_boundary:
        ax.plot(*np.array([chart(n) for n in boundary(proc)]).T, color=COL["hazard"], lw=1.0)
    m_geo, e_geo = geodesics(proc)
    ax.plot(*np.array([chart(n) for n in m_geo]).T, color=COL["const"], lw=1.3, ls="--",
            zorder=3, label="m-geodesic")
    ax.plot(*np.array([chart(n) for n in e_geo]).T, color=COL["md"], lw=1.3,
            zorder=3, label="e-geodesic")
    if traj is not None:
        pts = np.array([chart(n) for n in traj])
        ax.scatter(*pts.T, s=5, color="k", zorder=4, label="mirror steps")
    for n in (m_geo[0], m_geo[-1]):
        ax.scatter(*chart(n), s=16, color="k", marker="s", zorder=5)
    if lims is not None:
        ax.set_xlim(lims[0]), ax.set_ylim(lims[1])
    ax.set_title(title, fontsize=8)
    ax.set_xticks([]), ax.set_yticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_color("0.6")


# ── (d) convergence on a nonlinear free energy ────────────────────────────
def panel_rates(ax, floors=(0.05, 0.15, 0.4), n_iter=80, beta=0.5):
    m = np.array([[0.1, 0.2], [0.5, 0.2]])          # preferred state-action law
    eps = 1e-3
    grid = np.linspace(eps, 1 - eps, 60)
    out = {}
    for k, rho_min in enumerate(floors):  # noqa: B007
        shape = RHO_HAZARD / RHO_HAZARD.min()
        proc = ResettingProcess(P, np.minimum(rho_min * shape, 0.95), mu)
        F, gradF = kl_objective(proc, m, -r / beta)
        chi = marginal_constant(proc, [proc.stationary(pol(x, y)) for x in grid for y in grid])
        alpha = 1.0 / (1.0 + chi)
        pi = pol(0.5, 0.5)
        nus = [proc.stationary(pi)]
        for _ in range(n_iter + 400):
            g = gradF(nus[-1]).reshape(nS, nA)
            pi = proc.mirror_step(pi, -g, alpha)[0]
            nus.append(proc.stationary(pi))
        Fs = np.array([F(n) for n in nus])
        F_star, nu_star = Fs[-1], nus[-1]
        gap = Fs[: n_iter + 1] - F_star
        ks = np.arange(n_iter + 1)
        rate = chi / (1 + chi)
        bound = (1 + chi) * proc.bregman(nu_star, nus[0]) * rate ** ks
        c = plt.cm.viridis(0.15 + 0.7 * k / max(len(floors) - 1, 1))
        ax.semilogy(ks, np.maximum(gap, 1e-16), color=c, lw=1.2,
                    label=rf"$\rho_{{\min}}={rho_min:g}$ ($\chi={chi:.1f}$)")
        ax.semilogy(ks, bound, color=c, lw=0.8, ls="--")
        out[rho_min] = dict(chi=chi, chi_bound=(1 - proc.rho_min) / proc.rho_min,
                            emp_rate=float(np.exp(np.polyfit(ks[(gap > 1e-12) & (ks >= 2)],
                                                             np.log(gap[(gap > 1e-12) & (ks >= 2)]), 1)[0])),
                            rate=rate)
    ax.set_ylim(1e-14, 10)
    ax.set_xlabel(r"iteration $k$", fontsize=7)
    ax.set_ylabel(r"$F(\nu_k)-F(\nu^\star)$", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.plot([], [], color="0.4", lw=0.8, ls="--", label="bound")
    ax.legend(fontsize=5.5, frameon=False, loc="lower left")
    ax.set_title(r"mirror descent on the prior free energy", fontsize=8)
    return out


# ── (e) behaviour: what a state-action reset rate expresses ─────────────────
def per_life_return(proc, pi):
    """J = <r, y> with y = nu / <rho, nu>, the expected return of one life (Charnes--Cooper)."""
    nu = proc.stationary(pi)
    return float(r.ravel() @ nu / (proc.rho.ravel() @ nu))


def panel_behaviour(ax, go_out=0.9, n=201):
    """Per-life return against the probability of the safe harvest, home policy fixed.

    After normalization the curve of a constant rate is the same for every gamma, so one
    curve stands for all of them (checked for gamma in {0.5, 0.9, 0.99}).
    """
    xs = np.linspace(0, 1, n)
    out = {}
    for key, proc, lab in [("const", discount, r"$\rho_1\equiv1-\gamma$, any $\gamma$"),
                           ("hazard", hazard, r"$\rho_2(s,a)$")]:
        J = np.array([per_life_return(proc, pol(1 - go_out, 1 - x)) for x in xs])
        ax.plot(xs, (J - J.min()) / (J.max() - J.min()), color=COL[key], lw=1.4, label=lab)
        i = int(np.argmax(J))
        ax.scatter(xs[i], 1.0, s=16, color=COL[key], zorder=5)
        out[key] = (xs[i], J)
    ax.set_xlabel(r"$\pi(\mathrm{safe}\mid\mathrm{field})$", fontsize=7)
    ax.set_ylabel("return per trajectory (normalized)", fontsize=7)
    ax.set_xticks([0, 1]), ax.set_yticks([0, 1])
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=6, frameon=False, loc="center left", bbox_to_anchor=(0.02, 0.55))
    ax.set_title(r"optimal behaviour", fontsize=8)
    return out


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    print(f"saved {OUT / (name + '.pdf')}")


def main():
    apply_style()
    plt.rcParams.update({"font.size": 8})

    # Figure 1: geometry
    fig = plt.figure(figsize=(5.5, 1.9))
    ax_a = fig.add_subplot(1, 3, 1, projection="3d")
    ax_b = fig.add_subplot(1, 3, 2)
    ax_c = fig.add_subplot(1, 3, 3)
    panel_simplex(ax_a)
    traj = md_linear(hazard, GEO_ENDS[0], alpha=0.5, n_iter=8)   # checked below, not drawn
    panel_chart(ax_b, hazard, hazard.m_coords, None, r"(b) mixture chart $\eta$", True)
    pts = np.array([hazard.e_coords(n) for n in np.vstack(geodesics(hazard))])
    lo, hi = pts.min(0), pts.max(0)
    pad = 0.25 * (hi - lo).max()
    lims = [(lo[i] - pad, hi[i] + pad) for i in range(2)]
    panel_chart(ax_c, hazard, hazard.e_coords, None, r"(c) exponential chart $\theta$", False, lims)
    ax_c.legend(fontsize=5.5, frameon=True, framealpha=0.9, edgecolor="none",
                loc="lower right", handlelength=1.6)
    fig.tight_layout(w_pad=0.4)
    save(fig, "toy_geometry")

    # Figure 2: behaviour and rates
    fig, (ax_e, ax_d) = plt.subplots(1, 2, figsize=(5.5, 1.9),
                                     gridspec_kw=dict(width_ratios=[0.8, 1.2]))
    beh = panel_behaviour(ax_e)
    stats = panel_rates(ax_d)
    fig.tight_layout(w_pad=1.0)
    save(fig, "toy_behaviour")

    # The same two panels as separate figures: behaviour for the body, rates for the appendix
    fig, ax = plt.subplots(figsize=(2.6, 1.9))
    panel_behaviour(ax)
    fig.tight_layout()
    save(fig, "toy_behaviour_single")
    fig, ax = plt.subplots(figsize=(4.2, 2.1))
    panel_rates(ax)
    fig.tight_layout()
    save(fig, "toy_rates")
    fig, ax = plt.subplots(figsize=(2.75, 2.05))
    panel_rates(ax)
    ax.set_title("")
    fig.tight_layout(pad=0.2)
    save(fig, "toy_rates_narrow")

    # e-chart increments are constant along the mirror trajectory (Theorem md-npg)
    de = np.diff([hazard.e_coords(n) for n in traj], axis=0)
    print("e-chart step spread:", np.abs(de - de[0]).max())
    pi_d = hazard.policy(traj[-1])
    print("final hazard policy pi(a1|s):", pi_d[:, 0].round(4))
    for k, (x, J) in beh.items():
        print(f"{k}: argmax pi(safe|field)={x:.2f}, per-life return in [{J.min():.2f}, {J.max():.2f}]")
    for k, v in stats.items():
        print(f"rho_min={k:g}: chi={v['chi']:.3f} (bound {v['chi_bound']:.2f}), "
              f"rate chi/(1+chi)={v['rate']:.3f}, empirical rate={v['emp_rate']:.3f}")


if __name__ == "__main__":
    main()
