"""Unified matplotlib style for all thesis toy-MDP figures.

Every figure script starts with `from style import apply_style; apply_style()`.
Colors and cmaps live in module-level dicts so figure code stays declarative.
"""
from __future__ import annotations

import matplotlib as mpl


PALETTE: dict[str, str] = {
    # Primary named colors used across scripts
    "blue":    "#4878D0",
    "orange":  "#EE854A",
    "green":   "#6ACC65",
    "red":     "#D65F5F",
    "maroon":  "#8B2252",
    "gold":    "#D9A521",
    "teal":    "#3B8686",
    "grey":    "#555555",
    "black":   "#000000",
    # Algorithm-specific colors (from hpo pg_stream / pg_trajectories)
    "vpg":     "#4878D0",
    "npg":     "#EE854A",
    "hpg":     "#6ACC65",
    # SDH safety_gym palette
    "ourblue":   "#5e81b5",
    "ourred":    "#eb6235",
    "ourorange": "#e19c24",
    "ourviolet": "#8778b3",
    "ourgreen":  "#8fb032",
}


# Colormap defaults for the three plot families
CMAPS = {
    "occupancy":  "Blues",   # gridworld state-occupancy
    "cost":       "Reds",    # gridworld cost / TV error
    "sdh":        "Oranges", # SDH-shifted occupancy
    "utility":    "viridis", # policy-space background
}


def apply_style(scale: str = "paper") -> None:
    """Set matplotlib rcParams once for a script.

    scale='paper' → small tight sizes suited to LaTeX single-column figures
    scale='talk'  → larger fonts for slides / posters
    """
    if scale == "talk":
        base = 14.0
        title = 16.0
    else:
        base = 11.0
        title = 12.0

    mpl.rcParams.update({
        # LaTeX rendering with Computer Modern serif
        "text.usetex":      True,
        "font.family":      "serif",
        "font.serif":       ["Computer Modern Roman", "CMU Serif", "cm"],
        # Sizes
        "font.size":        base,
        "axes.titlesize":   title,
        "axes.labelsize":   base,
        "legend.fontsize":  base - 2,
        "xtick.labelsize":  base - 2,
        "ytick.labelsize":  base - 2,
        "axes.titleweight": "bold",
        # Spines: paper-style — hide top/right
        "axes.spines.top":   False,
        "axes.spines.right": False,
        # Line + grid defaults
        "lines.linewidth":  1.4,
        "axes.grid":        False,
        "grid.alpha":       0.3,
        "grid.linewidth":   0.4,
        # Figures
        "figure.dpi":       120,
        "savefig.dpi":      300,
        "savefig.bbox":     "tight",
        "pdf.fonttype":     42,
        "ps.fonttype":      42,
    })
