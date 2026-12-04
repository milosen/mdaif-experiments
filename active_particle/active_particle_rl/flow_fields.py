"""Analytic 2-D flow fields for the active-particle navigation environment.

The environment places a self-propelled ("active") Brownian particle in a
background fluid flow ``u(x, y)`` and asks a policy to steer the particle to a
target despite the flow.  This module provides a small library of *analytic,
divergence-free* flow fields.  Analytic fields are convenient because we can
evaluate the velocity (and its magnitude) at arbitrary points cheaply and
without interpolation, which keeps the physics integration exact and the
rendering crisp.

Motivation
----------
The environment is inspired by

    D. Paul, F. Cichos, et al., "Physical Embodiment Enables Information
    Processing Beyond Explicit Flow Sensing in Active Matter",
    Science Advances (2026), doi:10.1126/sciadv.aec0783

in which micrometre-sized self-thermophoretic swimmers learn to navigate
*laser-induced* flows that can be several times stronger than their own
propulsion speed.  The swimmers never measure the flow directly; they infer it
from how their own body is advected ("embodiment").  We reproduce that spirit
here with cellular-vortex and gyre flows that create "traps" a naive
straight-line policy cannot escape.

All fields are defined on a square domain ``[0, L] x [0, L]`` and are
2-D, incompressible (``div u = 0``) and time-independent unless noted.

Conventions
-----------
* ``velocity(x, y)`` accepts scalars **or** NumPy arrays of matching shape and
  returns ``(ux, uy)`` of the same shape.  Vectorised evaluation is used both by
  the integrator (single point) and the renderer (a whole grid).
* ``strength`` sets the peak flow speed in the same length/time units the
  environment uses (micrometres per second in the paper's setting, but the code
  is unit-agnostic).
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import numpy as np


class FlowField:
    """Base class for a steady 2-D incompressible flow on ``[0, L]^2``."""

    #: domain side length; set by subclasses
    L: float

    def velocity(self, x, y):
        """Return the flow velocity ``(ux, uy)`` at position ``(x, y)``.

        ``x`` and ``y`` may be floats or NumPy arrays of identical shape.
        """
        raise NotImplementedError

    def speed(self, x, y):
        """Return the flow *speed* ``|u|`` at ``(x, y)``."""
        ux, uy = self.velocity(x, y)
        return np.hypot(ux, uy)

    def max_speed(self, n: int = 200) -> float:
        """Estimate the peak flow speed by sampling a dense grid.

        Used to report the flow-to-propulsion ratio and to sanity-check
        parameter choices (the paper reaches ratios up to ~4).
        """
        g = np.linspace(0.0, self.L, n)
        gx, gy = np.meshgrid(g, g)
        return float(self.speed(gx, gy).max())


@dataclass
class TaylorGreenFlow(FlowField):
    r"""Cellular "Taylor-Green" vortex array (the default flow).

    The velocity field is

    .. math::

        u_x = -A \cos(k x)\sin(k y), \qquad
        u_y = +A \sin(k x)\cos(k y),

    with wavenumber ``k = n_cells * pi / L``.  It is exactly incompressible and
    tiles the domain with a checkerboard of counter-rotating vortices.  The
    vortex cores are stagnation points and the cell boundaries are separatrices
    that "trap" a weak swimmer -- the situation the paper highlights as hard.

    Parameters
    ----------
    L:
        Domain side length.
    strength:
        Peak flow speed ``A``.
    n_cells:
        Number of vortex cells per side (``2`` gives a 2x2 array).
    """

    L: float = 1.0
    strength: float = 1.0
    n_cells: int = 2

    def __post_init__(self):
        self.k = self.n_cells * np.pi / self.L

    def velocity(self, x, y):
        ux = -self.strength * np.cos(self.k * x) * np.sin(self.k * y)
        uy = self.strength * np.sin(self.k * x) * np.cos(self.k * y)
        return ux, uy


@dataclass
class DoubleGyreFlow(FlowField):
    r"""Steady double-gyre flow (a classic transport-barrier benchmark).

    Derived from the stream function
    ``psi = A sin(pi x / L) sin(pi y / L)`` so that

    .. math::

        u_x = -\partial_y \psi = -\tfrac{A\pi}{L}\sin(\tfrac{\pi x}{L})\cos(\tfrac{\pi y}{L}),\\
        u_y = +\partial_x \psi = +\tfrac{A\pi}{L}\cos(\tfrac{\pi x}{L})\sin(\tfrac{\pi y}{L}).

    This yields two large counter-rotating gyres side by side.  ``strength`` is
    rescaled so it equals the peak speed of the field.
    """

    L: float = 1.0
    strength: float = 1.0

    def __post_init__(self):
        # Peak of |u| for this stream function is A*pi/L; rescale so that the
        # user-facing ``strength`` is the true peak speed.
        self._A = self.strength * self.L / np.pi

    def velocity(self, x, y):
        c = self._A * np.pi / self.L
        ux = -c * np.sin(np.pi * x / self.L) * np.cos(np.pi * y / self.L)
        uy = c * np.cos(np.pi * x / self.L) * np.sin(np.pi * y / self.L)
        return ux, uy


@dataclass
class RankineVortexFlow(FlowField):
    r"""Single Rankine vortex centred in the domain.

    A solid-body core (``|u|`` grows linearly with radius) surrounded by an
    irrotational ``1/r`` tail, giving a smooth laser-swirl-like flow reminiscent
    of the localized thermoviscous flows in the experiment.  ``strength`` is the
    peak speed, reached at the core radius ``r_core``.
    """

    L: float = 1.0
    strength: float = 1.0
    r_core_frac: float = 0.15  # core radius as a fraction of L

    def __post_init__(self):
        self.cx = self.cy = self.L / 2.0
        self.r_core = self.r_core_frac * self.L

    def velocity(self, x, y):
        dx = x - self.cx
        dy = y - self.cy
        r = np.hypot(dx, dy)
        r_safe = np.where(r == 0.0, 1e-12, r)
        # Azimuthal speed: solid body inside the core, 1/r outside.
        v_theta = np.where(
            r <= self.r_core,
            self.strength * r / self.r_core,
            self.strength * self.r_core / r_safe,
        )
        # Unit tangential direction (counter-clockwise): (-dy, dx) / r.
        ux = -v_theta * dy / r_safe
        uy = v_theta * dx / r_safe
        return ux, uy


def _default_flow_data_dir() -> str:
    """Locate the bundled experimental flow data (``RL-Flowfield/flow_data``).

    Resolved relative to the repository root (two levels up from this file) so
    it works from an editable install.
    """
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(repo_root, "RL-Flowfield", "flow_data")


#: Cache of raw loaded arrays, keyed by (data_dir, spline_id, grid_n). Lets the
#: several vectorised env copies share one in-memory copy of the ~57 MB dataset
#: (RegularGridInterpolator keeps a reference, so no duplication downstream).
_RAW_CACHE: dict = {}


def _load_raw(data_dir: str, spline_id: int, grid_n: int):
    """Load and cache the ``(n_frames, grid_n, grid_n)`` x/y/u/v arrays."""
    key = (os.path.abspath(data_dir), spline_id, grid_n)
    if key in _RAW_CACHE:
        return _RAW_CACHE[key]

    def _load(q):
        path = os.path.join(data_dir, f"spline_{spline_id}_{q}_list_new.txt")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Experimental flow file not found: {path}. Point `data_dir` at "
                f"the folder holding the spline_*_list_new.txt files (the paper's "
                f"RL-Flowfield/flow_data)."
            )
        return np.loadtxt(path).reshape(-1, grid_n, grid_n)

    arrays = (_load("x"), _load("y"), _load("u"), _load("v"))
    _RAW_CACHE[key] = arrays
    return arrays


class ExperimentalFlow(FlowField):
    r"""The paper's **measured** velocity field, loaded from ``flow_data/``.

    This wraps the experimental spline-interpolated flow released with
    D. Paul et al. (Science Advances 2026) so that our active-Brownian particle
    can navigate the *real* laser-induced flow instead of an analytic one.

    Data format
    -----------
    Each ``spline_{id}_{q}_list_new.txt`` file is a ``(n_frames, 95*95)`` array:
    ``n_frames`` time samples of a 95x95 regular grid (grid coordinates 30..970
    in the raw experimental units, velocities ``u, v`` in µm/s).  The grid is
    laid out as ``flat = iy * 95 + ix`` with ``x = 30 + 10*ix`` (fast axis) and
    ``y = 30 + 10*iy``.

    Two temporal modes
    ------------------
    The raw data is time-dependent but frame-to-frame coherent (consecutive
    frames correlate ~0.9).

    * **Steady** (``time_varying=False``, default): collapse the time axis to a
      single field -- ``frame="mean"`` time-averages all frames, an integer
      ``frame`` picks one snapshot -- rescaled so its peak speed == ``strength``.
    * **Time-varying** (``time_varying=True``): keep every frame and advance
      through them during an episode. ``velocity`` interpolates *in space and
      time*, so the field the swimmer feels drifts as the real flow did. The
      environment drives it by calling :meth:`reset_time` (episode start) and
      :meth:`advance` (each step); ``frames_per_step`` sets the drift rate (large
      -> fast variation -> smaller effective ``tau_flow``). Frames are scaled by
      the **global** peak over all frames, so the natural per-frame amplitude
      fluctuations (and hence the flow's unsteadiness) are preserved. This is the
      mode used to test the memoryless-vs-recurrent prediction in
      ``docs/THEORY.md`` §4.

    Unit handling
    -------------
    Grid coordinates are normalised to ``[0, L]`` and velocities are rescaled so
    the peak speed equals ``strength`` -- exactly as the analytic fields do --
    keeping ``EnvConfig.flow_ratio`` (peak flow / v0) meaningful. Set
    ``rescale=False`` to keep the native µm/s magnitudes.

    Parameters
    ----------
    L, strength:
        Domain size and target peak speed (see base class).
    data_dir:
        Folder with the ``spline_*`` files (defaults to bundled ``RL-Flowfield/flow_data``).
    spline_id:
        Which spline set to load (the released data ships ``spline_1``).
    frame:
        Steady mode only: ``"mean"`` or an integer snapshot index.
    time_varying:
        If ``True``, advance through frames during the episode (see above).
    frames_per_step:
        Time-varying mode: data frames advanced per environment step.
    loop:
        Time-varying mode: wrap around at the last frame (else clamp).
    random_start_frame:
        Time-varying mode: :meth:`reset_time` picks a random initial frame.
    rescale:
        If ``True`` (default) rescale so peak speed == ``strength``.
    """

    def __init__(self, L: float = 1.0, strength: float = 1.0,
                 data_dir: str | None = None, spline_id: int = 1,
                 frame="mean", time_varying: bool = False,
                 frames_per_step: float = 1.0, loop: bool = True,
                 random_start_frame: bool = True,
                 rescale: bool = True, grid_n: int = 95):
        from scipy.interpolate import RegularGridInterpolator

        self.L = L
        self.strength = strength
        self.data_dir = data_dir or _default_flow_data_dir()
        self.spline_id = spline_id
        self.frame = frame
        self.time_varying = time_varying
        self.frames_per_step = float(frames_per_step)
        self.loop = loop
        self.random_start_frame = random_start_frame

        xg, yg, ug, vg = _load_raw(self.data_dir, spline_id, grid_n)
        self.n_frames = ug.shape[0]

        # 1-D ascending grid axes (identical for every frame), normalised to [0, L].
        x_axis = xg[0, 0, :].astype(float)      # varies along columns
        y_axis = yg[0, :, 0].astype(float)      # varies along rows
        xn = (x_axis - x_axis.min()) / (x_axis.max() - x_axis.min()) * L
        yn = (y_axis - y_axis.min()) / (y_axis.max() - y_axis.min()) * L
        self._xn, self._yn = xn, yn

        if time_varying:
            # Scale by the GLOBAL peak so per-frame amplitude fluctuations survive.
            self.native_peak = float(np.hypot(ug, vg).max())
            scale = (strength / self.native_peak) if (rescale and self.native_peak > 0) else 1.0
            U, V = ug * scale, vg * scale
            frames = np.arange(self.n_frames, dtype=float)
            # One 3-D interpolator over (frame, y, x) -> linear in time & space.
            self._interp_u = RegularGridInterpolator(
                (frames, yn, xn), U, bounds_error=False, fill_value=None)
            self._interp_v = RegularGridInterpolator(
                (frames, yn, xn), V, bounds_error=False, fill_value=None)
            self._t = 0.0            # current (fractional) frame index
        else:
            # Reduce the time axis to a single steady field.
            if frame == "mean":
                U, V = ug.mean(0), vg.mean(0)
            else:
                U, V = ug[int(frame)], vg[int(frame)]
            self.native_peak = float(np.hypot(U, V).max())
            scale = (strength / self.native_peak) if (rescale and self.native_peak > 0) else 1.0
            U, V = U * scale, V * scale
            self._interp_u = RegularGridInterpolator(
                (yn, xn), U, bounds_error=False, fill_value=None)
            self._interp_v = RegularGridInterpolator(
                (yn, xn), V, bounds_error=False, fill_value=None)

        # Stable peak used for reporting and the env's velocity-normalisation.
        self._peak_speed = strength if rescale else self.native_peak

    # -- time control (used only in time-varying mode) --------------------
    def reset_time(self, rng=None):
        """Reset the frame cursor at the start of an episode."""
        if not self.time_varying:
            return
        if self.random_start_frame and rng is not None:
            self._t = float(rng.integers(self.n_frames))
        else:
            self._t = 0.0

    def advance(self):
        """Advance the frame cursor by ``frames_per_step`` (per env step)."""
        if not self.time_varying:
            return
        self._t += self.frames_per_step
        if self.loop:
            self._t = self._t % self.n_frames

    def max_speed(self, n: int = 200) -> float:
        # Report the (stable) rescaled peak rather than the current frame's peak.
        return float(self._peak_speed)

    def velocity(self, x, y):
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        shape = np.broadcast(x_arr, y_arr).shape
        # Clip into the interpolation grid so we never extrapolate wildly.
        xc = np.clip(x_arr, self._xn[0], self._xn[-1])
        yc = np.clip(y_arr, self._yn[0], self._yn[-1])
        yb = np.broadcast_to(yc, shape).ravel()
        xb = np.broadcast_to(xc, shape).ravel()
        if self.time_varying:
            f = np.clip(self._t, 0.0, self.n_frames - 1.0)
            fb = np.full(yb.shape, f)
            pts = np.stack([fb, yb, xb], axis=-1)
        else:
            pts = np.stack([yb, xb], axis=-1)
        ux = self._interp_u(pts).reshape(shape)
        uy = self._interp_v(pts).reshape(shape)
        if shape == ():  # scalar in -> scalar out
            return float(ux), float(uy)
        return ux, uy


#: Registry mapping short names to flow-field classes, used by the env config.
FLOW_FIELDS = {
    "taylor_green": TaylorGreenFlow,
    "double_gyre": DoubleGyreFlow,
    "rankine_vortex": RankineVortexFlow,
    "experimental": ExperimentalFlow,
}


def make_flow(name: str, L: float, strength: float, **kwargs) -> FlowField:
    """Factory: build a flow field by short name.

    Parameters
    ----------
    name:
        One of :data:`FLOW_FIELDS` (e.g. ``"taylor_green"``).
    L:
        Domain side length.
    strength:
        Peak flow speed.
    **kwargs:
        Extra field-specific parameters (e.g. ``n_cells`` for Taylor-Green).
    """
    if name not in FLOW_FIELDS:
        raise ValueError(
            f"Unknown flow field {name!r}; choose from {sorted(FLOW_FIELDS)}"
        )
    return FLOW_FIELDS[name](L=L, strength=strength, **kwargs)
