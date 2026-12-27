"""
part2_detector_regions.py -- drawing of the regions of the ATLAS electromagnetic calorimeter.

A quarter of a cut along the beam: the barrel, one end-cap, the transition region
between them, and the directions of some values of the pseudorapidity
    eta = -ln tan(theta / 2).
The sizes are those of the ATLAS detector paper, rounded. No data are used.

Output  overleaf/figures/detector_regions.pdf   (Fig. 2 of the paper)

Run:  python code/part2_detector_regions.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Rectangle

import labtools as lt

BARREL = dict(z=(0.0, 3.2), r=(1.4, 2.0))        # half length and radii of the barrel [m]
ENDCAP = dict(z=(3.7, 4.3), r=(0.33, 2.1))       # position and radii of one end-cap [m]
EDGES = (1.37, 1.52)                             # limits of the transition region in |eta|
Z_MAX, R_MAX = 4.75, 2.45


def end_point(eta: float) -> tuple[float, float]:
    """Where the direction `eta` leaves the drawing: z / r = sinh(eta)."""
    z, r = Z_MAX, Z_MAX / np.sinh(eta) if eta > 0 else np.inf
    return (z, r) if r < R_MAX else (R_MAX * np.sinh(eta), R_MAX)


def main() -> None:
    lt.set_plot_style()
    C = lt.COLORS
    fig, ax = plt.subplots(figsize=(3.4, 2.1), layout="constrained")
    a, b = end_point(EDGES[0]), end_point(EDGES[1])
    ax.add_patch(Polygon([(0, 0), a, (Z_MAX, R_MAX), b] if a[1] == R_MAX and b[0] == Z_MAX else [(0, 0), a, b],
                         color=C["grey"], alpha=0.25, lw=0))
    for part, colour, name in ((BARREL, C["light"], "barrel"), (ENDCAP, C["fit"], "end-cap")):
        z, r = part["z"], part["r"]
        ax.add_patch(Rectangle((z[0], r[0]), z[1] - z[0], r[1] - r[0], fc=colour, ec=C["ref"], lw=0.6, alpha=0.6))
        ax.text(1.0 if name == "barrel" else 0.5 * sum(z), 0.5 * sum(r) if name == "barrel" else 1.12, name,
                ha="center", va="center", rotation=0 if name == "barrel" else 90, fontsize=7.5)
    for eta in (0.0, 0.7) + EDGES + (2.5,):
        z, r = end_point(eta)
        edge = eta in EDGES
        ax.plot([0, z], [0, r], color=C["ref"], lw=0.9 if edge else 0.6, ls="-" if edge else "--")
        top = r == R_MAX
        ax.annotate(rf"$\eta={eta:g}$" if eta in (0.0,) else f"{eta:g}", (z, r), xytext=(0, 2) if top else (2, 0),
                    textcoords="offset points", ha="center" if top else "left", va="bottom" if top else "center", fontsize=7)
    ax.annotate("transition", (2.45, 1.24), xytext=(1.15, 0.92), fontsize=7.5, ha="center", va="center",
                arrowprops=dict(arrowstyle="-", lw=0.5, color=C["ref"], shrinkB=0))
    ax.plot(0, 0, "o", ms=3.5, color=C["ref"], clip_on=False, zorder=5)
    ax.set_xlim(0, Z_MAX)
    ax.set_ylim(0, R_MAX)
    ax.set_xlabel("distance along the beam $z$ [m]")
    ax.set_ylabel("distance from the beam [m]")
    ax.set_title("Regions of the ATLAS electromagnetic calorimeter", pad=14)      # above the values of eta
    ax.tick_params(top=False, right=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    lt.save_figure(fig, "detector_regions")


if __name__ == "__main__":
    main()
