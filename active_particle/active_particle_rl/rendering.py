"""Matplotlib rendering of the active-particle environment.

The look is modelled on the figures in the reference paper: the flow field is
drawn as light stream-lines whose colour encodes the local flow speed, the
target is a ringed marker, and the particle leaves a fading trajectory trail
with a short arrow showing its current heading.

Two entry points are provided:

* :class:`EnvRenderer` -- used by ``ActiveParticleEnv.render()`` for
  ``rgb_array`` frames (for video capture) or a live ``human`` window.
* :func:`plot_flow_field` and :func:`animate_trajectory` -- standalone helpers
  used by the scripts to produce publication-style static figures and videos.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import matplotlib

# A non-interactive backend is fine for rgb_array / file output; the human
# renderer switches on interactive mode explicitly.
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection


# A calm, paper-like style: dark particle/trajectory on a light flow map.
_FLOW_CMAP = "viridis"
_TRAJ_COLOR = "#d81e2c"      # warm red trajectory, high contrast on viridis
_PARTICLE_COLOR = "#ffffff"
_TARGET_COLOR = "#f5f5f5"


def _flow_grid(flow, n: int = 200):
    """Sample the flow on an ``n x n`` grid over the domain."""
    g = np.linspace(0.0, flow.L, n)
    X, Y = np.meshgrid(g, g)
    U, V = flow.velocity(X, Y)
    speed = np.hypot(U, V)
    return X, Y, U, V, speed


def draw_flow(ax, flow, n_stream: int = 120, density: float = 1.3):
    """Draw the flow field on ``ax``: speed heat-map + stream-lines.

    Returns the ``QuadMesh`` handle for the speed map so a colourbar can be
    attached by the caller.
    """
    X, Y, U, V, speed = _flow_grid(flow, n_stream)
    # Filled speed map (soft) underneath the stream-lines.
    mesh = ax.pcolormesh(X, Y, speed, cmap=_FLOW_CMAP, shading="auto", alpha=0.85)
    # Stream-lines coloured white with slight transparency to read as "flow".
    ax.streamplot(
        X, Y, U, V,
        color="white", density=density, linewidth=0.6, arrowsize=0.7,
    )
    ax.set_xlim(0, flow.L)
    ax.set_ylim(0, flow.L)
    ax.set_aspect("equal")
    return mesh


def _draw_trajectory(ax, traj: np.ndarray):
    """Draw ``traj`` (shape ``[T, 2]``) as a line that fades from tail to head."""
    if len(traj) < 2:
        return
    pts = traj.reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    # Alpha ramps up towards the current position.
    alphas = np.linspace(0.15, 1.0, len(segs))
    colors = np.zeros((len(segs), 4))
    rgb = matplotlib.colors.to_rgb(_TRAJ_COLOR)
    colors[:, :3] = rgb
    colors[:, 3] = alphas
    lc = LineCollection(segs, colors=colors, linewidths=2.0, zorder=5)
    ax.add_collection(lc)


def _draw_particle_and_target(ax, pos, phi, target, target_radius, L):
    # Target: outer ring + inner dot.
    ring = plt.Circle(target, target_radius, fill=False, ec=_TARGET_COLOR,
                      lw=1.8, ls="--", zorder=6)
    ax.add_patch(ring)
    ax.plot(target[0], target[1], marker="*", ms=14, color=_TARGET_COLOR,
            mec="black", mew=0.6, zorder=7)
    # Particle body.
    ax.plot(pos[0], pos[1], "o", ms=9, color=_PARTICLE_COLOR,
            mec="black", mew=0.8, zorder=8)
    # Heading arrow.
    if phi is not None:
        arrow_len = 0.06 * L
        ax.arrow(pos[0], pos[1], arrow_len * np.cos(phi), arrow_len * np.sin(phi),
                 head_width=0.02 * L, head_length=0.02 * L, fc="black",
                 ec="black", zorder=9, length_includes_head=True)


class EnvRenderer:
    """Incremental renderer used by ``ActiveParticleEnv.render()``."""

    def __init__(self, env, mode: str = "rgb_array", figsize=(5, 5), dpi: int = 100):
        self.env = env
        self.mode = mode
        self.fig, self.ax = plt.subplots(figsize=figsize, dpi=dpi)
        self._flow_drawn = False
        self._cbar = None
        if mode == "human":
            plt.ion()
            self.fig.show()

    def _setup_static(self):
        mesh = draw_flow(self.ax, self.env.flow)
        self._cbar = self.fig.colorbar(mesh, ax=self.ax, fraction=0.046, pad=0.04)
        self._cbar.set_label("flow speed |u|")
        self.ax.set_xlabel("x")
        self.ax.set_ylabel("y")
        self._flow_drawn = True

    def draw(self, traj: np.ndarray):
        self.ax.clear()
        if not self._flow_drawn or True:  # flow is cheap; redraw each frame
            draw_flow(self.ax, self.env.flow)
        _draw_trajectory(self.ax, traj)
        _draw_particle_and_target(
            self.ax, self.env.pos, self.env.phi, self.env.target_pos,
            self.env.cfg.target_radius, self.env.cfg.L,
        )
        ratio = self.env.flow.max_speed() / self.env.cfg.v0
        self.ax.set_title(
            f"active particle | step {self.env.t} | "
            f"flow/propulsion = {ratio:.1f}x"
        )
        self.ax.set_xlim(0, self.env.cfg.L)
        self.ax.set_ylim(0, self.env.cfg.L)
        self.ax.set_aspect("equal")

        if self.mode == "human":
            self.fig.canvas.draw_idle()
            self.fig.canvas.flush_events()
            plt.pause(0.001)
            return None

        # rgb_array: rasterise the canvas to an (H, W, 3) uint8 array.
        self.fig.canvas.draw()
        buf = np.asarray(self.fig.canvas.buffer_rgba())
        return buf[..., :3].copy()

    def close(self):
        plt.close(self.fig)


# --------------------------------------------------------------------------- #
# Standalone figure / video helpers used by the scripts.
# --------------------------------------------------------------------------- #
def plot_flow_field(flow, target=None, target_radius=0.05, path: Optional[str] = None,
                    title: Optional[str] = None, v0: Optional[float] = None):
    """Save/return a static figure of the flow field (optionally with target)."""
    fig, ax = plt.subplots(figsize=(5.5, 5), dpi=130)
    mesh = draw_flow(ax, flow)
    cbar = fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("flow speed |u|")
    if target is not None:
        _draw_particle_and_target(ax, target, None, target, target_radius, flow.L)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    if title is None:
        title = f"{type(flow).__name__}"
        if v0 is not None:
            title += f"  (peak flow = {flow.max_speed() / v0:.1f} x v0)"
    ax.set_title(title)
    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        return path
    return fig


def animate_trajectory(flow, traj: np.ndarray, target, target_radius, v0,
                       path: str, fps: int = 20, tail: int = 60):
    """Render a rollout ``traj`` (shape ``[T, 2]``) to an mp4/gif at ``path``.

    A moving window of the most recent ``tail`` points is drawn as the fading
    trail so the video stays readable on long episodes.
    """
    import imageio.v2 as imageio

    # Pre-compute the static flow background once for speed.
    fig, ax = plt.subplots(figsize=(5, 5), dpi=100)
    X, Y, U, V, speed = _flow_grid(flow, 120)

    writer_kwargs = {"fps": fps}
    frames_path = path
    with imageio.get_writer(frames_path, **writer_kwargs) as writer:
        heading = None
        for i in range(1, len(traj)):
            ax.clear()
            ax.pcolormesh(X, Y, speed, cmap=_FLOW_CMAP, shading="auto", alpha=0.85)
            ax.streamplot(X, Y, U, V, color="white", density=1.2,
                          linewidth=0.5, arrowsize=0.6)
            seg = traj[max(0, i - tail): i + 1]
            _draw_trajectory(ax, seg)
            # Heading estimated from the last displacement.
            d = traj[i] - traj[i - 1]
            if np.hypot(*d) > 1e-9:
                heading = np.arctan2(d[1], d[0])
            _draw_particle_and_target(ax, traj[i], heading, target, target_radius, flow.L)
            ax.set_xlim(0, flow.L)
            ax.set_ylim(0, flow.L)
            ax.set_aspect("equal")
            ax.set_title(f"step {i} / {len(traj) - 1}   (flow peak = "
                        f"{flow.max_speed() / v0:.1f} x v0)")
            ax.set_xticks([])
            ax.set_yticks([])
            fig.canvas.draw()
            frame = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
            writer.append_data(frame)
    plt.close(fig)
    return path
