"""
part1_decay_diagram.py -- schematic of the Part-1 measurement geometry.

Draws one real event of data/Pions.txt (EVENT_INDEX below) twice:
    (a) in three dimensions: decay point, the two photon paths, the detector plane
    (b) in the plane spanned by the two photons: opening angle and the formulas
        used to reconstruct the invariant mass

Input   data/Pions.txt
Output  overleaf/figures/pion_geometry.pdf   (Fig. 1 of the paper)

Run:  python code/part1_decay_diagram.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc

import labtools as lt
from part1_pion_analysis import load

EVENT_INDEX = 2          # third line of the file: a typical, well separated event

C_G1, C_G2, C_PI, C_PLANE = lt.COLORS["fit"], lt.COLORS["data"], "#3B3B3B", "#9AA5B1"
DASH = (0, (5, 2))


def main() -> None:
    lt.set_plot_style()
    plt.rcParams["axes.grid"] = False
    ev = {k: v[EVENT_INDEX] for k, v in load().items()}
    Z, E1, E2 = ev["Z"], ev["E1"] / 1e6, ev["E2"] / 1e6       # energies: eV in the file -> MeV

    vertex = np.array([0.0, 0.0, Z])
    hit1 = np.array([ev["x1"], ev["y1"], 0.0])
    hit2 = np.array([ev["x2"], ev["y2"], 0.0])
    u1 = (hit1 - vertex) / np.linalg.norm(hit1 - vertex)
    u2 = (hit2 - vertex) / np.linalg.norm(hit2 - vertex)
    cos12 = float(u1 @ u2)
    theta = np.degrees(np.arccos(cos12))
    mass = np.sqrt(2 * E1 * E2 * (1 - cos12))
    p_pion = E1 * u1 + E2 * u2                             # pion momentum = sum of the photon momenta

    fig = plt.figure(figsize=(7.2, 3.4))

    # ------------------------------------------------------------------ (a) three-dimensional view
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    pad = 6.0
    xlim = (min(0, hit1[0], hit2[0]) - pad, max(0, hit1[0], hit2[0]) + pad)
    ylim = (min(0, hit1[1], hit2[1]) - pad, max(0, hit1[1], hit2[1]) + pad)
    xx, yy = np.meshgrid(xlim, ylim)
    ax.plot_surface(xx, yy, 0 * xx, color=C_PLANE, alpha=0.18, shade=False)
    for gx in np.arange(np.ceil(xlim[0] / 4) * 4, xlim[1], 4):
        ax.plot([gx, gx], ylim, [0, 0], color=C_PLANE, lw=0.4, alpha=0.6)
    for gy in np.arange(np.ceil(ylim[0] / 4) * 4, ylim[1], 4):
        ax.plot(xlim, [gy, gy], [0, 0], color=C_PLANE, lw=0.4, alpha=0.6)
    ax.plot([0, 0], [0, 0], [0, Z], color="k", ls=":", lw=1)                   # height Z of the decay point
    ax.plot(*zip(vertex, hit1), color=C_G1, lw=2.0)
    ax.plot(*zip(vertex, hit2), color=C_G2, lw=2.0, ls=DASH)
    arrow = p_pion / np.linalg.norm(p_pion) * 7
    ax.quiver(*(vertex - arrow), *arrow, color=C_PI, lw=2.2, arrow_length_ratio=0.25)
    ax.scatter(*vertex, s=30, color=C_PI)
    ax.scatter(*hit1, s=40, color=C_G1, marker="X")
    ax.scatter(*hit2, s=40, color=C_G2, marker="X")
    ax.text(*(vertex + [2.5, 0, 1.5]), r"$\pi^0\to\gamma\gamma$ at $(0,0,Z)$", fontsize=7.5)
    ax.text(*(hit1 + [1, -1, 1.5]), r"hit 1: $(x_1,y_1,0)$, $E_1$", color=C_G1, fontsize=7.5)
    ax.text(*(hit2 + [-2, 1, 3.0]), r"hit 2: $(x_2,y_2,0)$, $E_2$", color=C_G2, fontsize=7.5)
    ax.text(0.6, 0.6, Z / 2, rf"$Z={Z:.0f}$ cm", fontsize=7.5)
    ax.set_xlabel("x [cm]", labelpad=-1)
    ax.set_ylabel("y [cm]", labelpad=-1)
    ax.set_zlabel("z [cm]", labelpad=-4)
    ax.tick_params(pad=-2, labelsize=7)
    ax.set_zlim(0, Z + 4)
    ax.view_init(elev=18, azim=-62)
    ax.set_box_aspect((xlim[1] - xlim[0], ylim[1] - ylim[0], Z + 4))
    ax.set_title("(a) Event geometry: detector plane at $z=0$", pad=0)

    # ------------------------------------------------------------------ (b) decay plane
    ax2 = fig.add_subplot(1, 2, 2)
    # Split the opening angle about the pion direction by momentum balance: E1 sin(a1) = E2 sin(a2).
    th = np.radians(theta)
    a1 = np.degrees(np.arctan2(E2 * np.sin(th), E1 + E2 * np.cos(th)))
    a2 = theta - a1
    d1, d2 = np.radians(-90 - a1), np.radians(-90 + a2)                    # pion drawn pointing down
    ax2.annotate("", xy=(0, 0), xytext=(0, 0.75), arrowprops=dict(arrowstyle="-|>", lw=2.2, color=C_PI))
    ax2.text(0.05, 0.42, r"$\pi^0$:  $\vec p=\vec p_1+\vec p_2$", color=C_PI, fontsize=8)
    ax2.plot(0, 0, "o", color=C_PI, ms=6)
    for d, col, lab, ls in ((d1, C_G1, r"$\gamma_1$:  $E_1,\ \hat r_1$", "-"),
                            (d2, C_G2, r"$\gamma_2$:  $E_2,\ \hat r_2$", DASH)):
        t = 1.30 / -np.sin(d)
        ax2.annotate("", xy=(np.cos(d) * t, -1.30), xytext=(0, 0),
                     arrowprops=dict(arrowstyle="-|>", lw=2.0, color=col, ls=ls))
        ax2.plot(np.cos(d) * t, -1.32, "X", color=col, ms=7)
        ax2.text(np.cos(d) * t, -1.55, lab, color=col, fontsize=8, ha="center")
    ax2.add_patch(Arc((0, 0), 0.7, 0.7, theta1=np.degrees(d1), theta2=np.degrees(d2), color="k", lw=1.0))
    ax2.text(0.0, -0.50, r"$\theta_{12}$", ha="center", fontsize=9)
    ax2.plot([-1.35, 1.35], [-1.32, -1.32], color=C_PLANE, lw=3.5, zorder=0)
    ax2.text(1.6, -1.25, "detector plane", ha="right", color="#5b6672", fontsize=7)
    box = (r"$\hat r_i=(x_i,\,y_i,\,-Z)\,/\,L_i$" "\n"
           r"$\cos\theta_{12}=\hat r_1\cdot\hat r_2$" "\n"
           r"$m_{\gamma\gamma}^2=2E_1E_2\,(1-\cos\theta_{12})$" "\n\n"
           f"this event:  $E_1$ = {E1:.1f} MeV,\n$E_2$ = {E2:.1f} MeV, "
           rf"$\theta_{{12}}$ = {theta:.1f}$^\circ$," "\n"
           rf"$m_{{\gamma\gamma}}$ = {mass:.3f} MeV")
    ax2.text(-1.62, 0.98, box, fontsize=7.5, va="top",
             bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#c8ced6"))
    ax2.set_xlim(-1.65, 1.65)
    ax2.set_ylim(-1.7, 1.0)
    ax2.set_aspect("equal")
    ax2.axis("off")
    ax2.set_title("(b) Kinematics in the plane of the two photons")

    fig.tight_layout()
    lt.save_figure(fig, "pion_geometry")
    print(f"    event {EVENT_INDEX + 1}: theta12 = {theta:.2f} deg, m = {mass:.4f} MeV")


if __name__ == "__main__":
    main()
