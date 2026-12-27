"""
part1_pion_analysis.py -- Part 1: the neutral-pion mass from simulated pi0 -> gamma gamma decays.

INPUT
    data/Pions.txt   one decay per line, seven numbers separated by ';'
                     Z; x1; y1; x2; y2; E1; E2      (positions in cm, energies in eV)
                     Every value is printed with six significant digits.

WHAT THE SCRIPT DOES (the step numbers appear in the printed log)
    1. read the file
    2. photon directions, opening angle and invariant mass of every event
           r_i = (x_i, y_i, -Z) / L_i,   c = cos(theta12) = r_1 . r_2,
           m^2 = 2 E1 E2 (1 - c)
    3. uncertainty of every mass, propagated from the rounding of the stored
       values (sigma_v = u / sqrt(12), u = one unit of the last digit):
           (sigma_m / m)^2 = 1/4 [ (sigma_E1/E1)^2 + (sigma_E2/E2)^2 + (sigma_c/(1-c))^2 ]
       with sigma_c from the explicit derivatives of c with respect to
       x1, y1, x2, y2 (Eqs. 23-24 of the paper). Checked by re-rounding all
       inputs 200 times with random errors.
    4. the mass: weighted mean of the events (estimators compared in Table IV)
    5. the width of the peak and where it comes from (Table V, Fig. 3)
    6. nearly collinear photons: how their uncertainty behaves as the opening
       angle goes to zero, and whether leaving them out changes the result (Fig. 4)
    7. a Gaussian fit, the shape expected from rounding, and a test for a natural
       width: are there events beyond the largest possible rounding error? (Appendix)
    8. write the figures and the LaTeX macros

OUTPUT
    overleaf/figures/pion_peak.pdf, pion_collinear.pdf, pion_fits.pdf
    overleaf/generated/part1_numbers.tex
    results/part1_summary.txt

RUN
    python code/part1_pion_analysis.py
"""
from __future__ import annotations

import itertools

import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize

import labtools as lt

# =========================================================================== SETTINGS
DATA_FILE = "Pions.txt"
DIGITS = 6                       # significant digits of every stored value
CUT = 50                         # events with sigma_i > CUT x median are left out of the mass
N_REROUND = 200                  # re-roundings in the Monte Carlo check of sigma_i
ZOOM = 1500.0                    # half-width of the zoomed histogram [eV]
ZOOM_BINS = 65                   # -> 46 eV bins
RNG = np.random.default_rng(20261120)

LOG: list[str] = []


def log(msg: str = "") -> None:
    print(msg)
    LOG.append(msg)


# =========================================================================== step 1: read
def load() -> dict[str, np.ndarray]:
    d = np.loadtxt(lt.DATA_DIR / DATA_FILE, delimiter=";")
    Z, x1, y1, x2, y2, E1, E2 = d.T
    return dict(Z=Z, x1=x1, y1=y1, x2=x2, y2=y2, E1=E1, E2=E2)


def rounding_sigma(v: np.ndarray) -> np.ndarray:
    """Standard deviation of the rounding error of a value printed with DIGITS digits.

    The last printed digit has the value u = 10^(floor(log10|v|) - (DIGITS-1)); the true
    value is uniformly distributed over an interval of width u, whose standard
    deviation is u / sqrt(12).
    """
    v = np.abs(np.asarray(v, dtype=float))
    u = 10.0 ** (np.floor(np.log10(np.where(v > 0, v, 1.0))) - (DIGITS - 1))
    return u / np.sqrt(12.0)


# =========================================================================== step 2: kinematics
def kinematics(ev: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Directions, cos(theta12) and the invariant mass [eV] of every event.

    1 - c is computed as |r_1 - r_2|^2 / 2, which equals 1 - r_1.r_2 for unit
    vectors but keeps its precision when the photons are nearly collinear and
    c is very close to 1.
    """
    Z = ev["Z"]
    L1 = np.sqrt(ev["x1"] ** 2 + ev["y1"] ** 2 + Z ** 2)
    L2 = np.sqrt(ev["x2"] ** 2 + ev["y2"] ** 2 + Z ** 2)
    r1 = np.stack([ev["x1"], ev["y1"], -Z]) / L1
    r2 = np.stack([ev["x2"], ev["y2"], -Z]) / L2
    one_minus_c = 0.5 * np.sum((r1 - r2) ** 2, axis=0)
    c = 1.0 - one_minus_c
    mass = np.sqrt(2.0 * ev["E1"] * ev["E2"] * one_minus_c)
    theta = 2.0 * np.arcsin(np.sqrt(one_minus_c / 2.0))          # opening angle [rad], also stable
    return dict(L1=L1, L2=L2, c=c, one_minus_c=one_minus_c, mass=mass, theta=theta,
                energy=ev["E1"] + ev["E2"])


# =========================================================================== step 3: per-event uncertainty
def cos_derivatives(ev, kin) -> dict[str, np.ndarray]:
    """Derivatives of c = cos(theta12) with respect to the four measured coordinates.

        dc/dx1 = (x2/L2 - c x1/L1) / L1,   dc/dy1 = (y2/L2 - c y1/L1) / L1
        dc/dx2 = (x1/L1 - c x2/L2) / L2,   dc/dy2 = (y1/L1 - c y2/L2) / L2

    Z is exact (the integer 20), so it has no derivative term.
    """
    x1, y1, x2, y2 = ev["x1"], ev["y1"], ev["x2"], ev["y2"]
    L1, L2, c = kin["L1"], kin["L2"], kin["c"]
    return dict(x1=(x2 / L2 - c * x1 / L1) / L1, y1=(y2 / L2 - c * y1 / L1) / L1,
                x2=(x1 / L1 - c * x2 / L2) / L2, y2=(y1 / L1 - c * y2 / L2) / L2)


def mass_uncertainty(ev, kin) -> dict[str, np.ndarray]:
    """Propagated rounding uncertainty of every mass [eV], split into its two parts."""
    deriv = cos_derivatives(ev, kin)
    sigma_c = np.sqrt(sum((deriv[q] * rounding_sigma(ev[q])) ** 2 for q in deriv))
    rel_e2 = (rounding_sigma(ev["E1"]) / ev["E1"]) ** 2 + (rounding_sigma(ev["E2"]) / ev["E2"]) ** 2
    rel_c2 = (sigma_c / kin["one_minus_c"]) ** 2
    m = kin["mass"]
    return dict(total=0.5 * m * np.sqrt(rel_e2 + rel_c2), energy=0.5 * m * np.sqrt(rel_e2),
                angle=0.5 * m * np.sqrt(rel_c2), sigma_c=sigma_c)


def reround(ev) -> np.ndarray:
    """Masses when every stored value is moved by a random (uniform) rounding error:
    one row per repetition, one column per event."""
    masses = np.empty((N_REROUND, len(ev["E1"])))
    for k in range(N_REROUND):
        moved = dict(ev)
        for q in ("x1", "y1", "x2", "y2", "E1", "E2"):
            u = rounding_sigma(ev[q]) * np.sqrt(12.0)
            moved[q] = ev[q] + RNG.uniform(-0.5, 0.5, size=ev[q].shape) * u
        masses[k] = kinematics(moved)["mass"]
    return masses


# =========================================================================== step 4: estimators
def weighted_mean(m, s):
    w = 1.0 / s ** 2
    return float(np.sum(w * m) / np.sum(w)), float(1.0 / np.sqrt(np.sum(w)))


def gaussian(x, n, mu, sigma, bw):
    return n * bw * np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma)


def breit_wigner(x, n, gamma, bw):
    """Natural line shape around the peak [events per bin]. For so narrow a peak the relativistic
    Breit-Wigner is identical to this form."""
    return n * bw * (gamma / (2 * np.pi)) / (x ** 2 + (gamma / 2) ** 2)


def fit_peak(dev):
    """Chi-square fit of a Gaussian to the zoomed histogram (dev in eV).

    Bins with fewer than 5 events are left out of the chi-square, where sqrt(n) is
    no longer a good error. As in Part 2, the parameter uncertainties are multiplied
    by sqrt(chi2/dof) when chi2/dof > 1.
    """
    edges = np.linspace(-ZOOM, ZOOM, ZOOM_BINS + 1)
    counts, _ = np.histogram(dev, bins=edges)
    centres = 0.5 * (edges[1:] + edges[:-1])
    bw = edges[1] - edges[0]
    use = counts >= 5

    def model(x, n, mu, w):
        return gaussian(x, n, mu, w, bw)
    par, cov = optimize.curve_fit(model, centres[use], counts[use], sigma=np.sqrt(counts[use]),
                                  absolute_sigma=True, p0=[counts.sum(), 0.0, 170.0])
    resid = (counts - model(centres, *par)) / np.sqrt(np.maximum(counts, 1))
    chi2 = float(np.sum(resid[use] ** 2))
    dof = int(use.sum()) - 3
    scale = max(1.0, np.sqrt(chi2 / dof))
    return dict(par=par, err=np.sqrt(np.diag(cov)) * scale, chi2=chi2, dof=dof, edges=edges, centres=centres,
                counts=counts, bw=bw, use=use, resid=resid, model=model, scale=scale)


def rounding_limits(ev) -> tuple[np.ndarray, np.ndarray]:
    """Lowest and highest mass that each event can have before its values were rounded: all
    combinations of the largest rounding errors, half a unit of the last digit up or down."""
    names = ("x1", "y1", "x2", "y2", "E1", "E2")
    low = high = kinematics(ev)["mass"]
    for signs in itertools.product((-1, 1), repeat=len(names)):
        corner = dict(ev)
        for q, sign in zip(names, signs):
            corner[q] = ev[q] + sign * rounding_sigma(ev[q]) * np.sqrt(3.0)      # u/2 = sigma sqrt(3)
        mass = kinematics(corner)["mass"]
        low, high = np.fmin(low, mass), np.fmax(high, mass)
    return low, high


def fwhm(dev, half=25.0) -> float:
    """Full width at half maximum of a symmetric peak [eV]: the density of events, averaged over
    +-`half` eV, is followed outwards on both sides until it falls to half its central value."""
    d = np.sort(np.abs(dev))                                   # the peak is symmetric: fold it
    x = np.arange(half, 400.0, 1.0)
    density = (np.searchsorted(d, x + half) - np.searchsorted(d, x - half)) / (2 * half)
    centre = np.searchsorted(d, half) / half
    return 2 * float(x[np.argmax(density < 0.5 * centre)])


# =========================================================================== figures
def plot_peak(dev, gfit, expected):
    C = lt.COLORS
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    edges = gfit["edges"]
    ax.hist(dev, bins=edges, color=C["light"], alpha=0.8, label="simulated events")
    xx = np.linspace(-ZOOM, ZOOM, 2000)
    ax.stairs(expected, edges, color=C["second"], lw=1.2, baseline=None,
              label="expected from rounding (no fit)")
    nat = breit_wigner(xx, len(dev[np.abs(dev) < ZOOM]), lt.PION_WIDTH_EV, gfit["bw"])
    top = gfit["counts"].max() * 1.4
    ax.plot(xx, np.minimum(nat, top), color=C["ref"], ls="--", lw=1.0,
            label=rf"natural line shape, $\Gamma={lt.PION_WIDTH_EV:.1f}$ eV (clipped)")
    ax.set_xlim(-ZOOM, ZOOM)
    ax.set_ylim(0, top * 1.38)
    ax.set_title(r"Reconstructed $\pi^0\to\gamma\gamma$ mass peak")
    ax.set_xlabel(r"$m_{\gamma\gamma}-m_0$ [eV]")
    ax.set_ylabel(f"events / {gfit['bw']:.0f} eV")
    ax.legend(loc="upper left", fontsize=6.5, frameon=False)
    lt.save_figure(fig, "pion_peak")


def plot_collinear(scan):
    """How the mass changes when more or fewer poorly measured events are left out."""
    C = lt.COLORS
    k, shift_from, err, n_out = scan
    ref_i = int(np.where(k == CUT)[0][0])
    shift = shift_from - shift_from[ref_i]                  # change relative to the quoted result [eV]
    order = np.argsort(n_out)                               # left to right: fewer -> more events left out
    n_sorted = np.array(n_out)[order]
    pos = np.arange(len(k))
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    ax.axhspan(-err[ref_i], err[ref_i], color=C["fit"], alpha=0.18, lw=0,
               label=rf"uncertainty of the result ($\pm${err[ref_i]:.1f} eV)")
    ax.axhline(0, color=C["fit"], lw=0.8)
    ax.plot(pos, shift[order], "o-", ms=4, lw=0.8, color=C["data"], label="mass with this many events left out")
    j = int(np.where(order == ref_i)[0][0])
    ax.plot(pos[j], shift[ref_i], "*", ms=11, color=C["fit"], mec=C["ref"], mew=0.5,
            label=f"this work ({n_out[ref_i]} events left out)")
    labels = []
    for kk, nn in zip(k[order], n_sorted):
        labels.append("0\n(none)" if not np.isfinite(kk) else f"{nn}\n({kk:g})")
    ax.set_xticks(pos)
    ax.set_xticklabels(labels, fontsize=6.5)
    ax.set_xlabel(r"events left out  (in brackets: largest $\sigma_i$ kept / median $\sigma_i$)")
    ax.set_ylabel(r"change of $m_{\pi^0}$ [eV]")
    ax.set_title("Mass vs. number of poorly measured events left out")
    ax.set_ylim(-2.2, 2.6)
    ax.legend(loc="upper left", fontsize=6.3, frameon=False)
    lt.save_figure(fig, "pion_collinear")


def plot_fits(gfit, expected):
    """The peak with a Gaussian fit (a) and with the shape expected from rounding (b), residuals underneath."""
    C = lt.COLORS
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 3.4), height_ratios=[3, 1], sharex=True, sharey="row",
                             layout="constrained")
    c, n, use = gfit["centres"], gfit["counts"], gfit["use"]
    for col, name in enumerate(("Gaussian fit", "Expected from rounding")):
        ax, rax = axes[0, col], axes[1, col]
        ax.errorbar(c, n, yerr=np.sqrt(n), fmt="o", ms=2, lw=0.6, color=C["data"], label="simulated events")
        if col == 0:
            xx = np.linspace(-ZOOM, ZOOM, 2000)
            ax.plot(xx, gfit["model"](xx, *gfit["par"]), color=C["fit"], lw=1.2, label="fit")
            resid, note = gfit["resid"], rf"$\chi^2/\nu = {gfit['chi2'] / gfit['dof']:.2f}$"
        else:
            ax.stairs(expected, gfit["edges"], color=C["second"], lw=1.2, baseline=None, label="no free parameters")
            resid = (n - expected) / np.sqrt(expected)
            note = rf"$\chi^2 = {np.sum(resid[use] ** 2):.0f}$ for {use.sum()} bins"
        ax.text(0.03, 0.66, note, transform=ax.transAxes, ha="left", va="top", fontsize=6.5)
        ax.set_title(f"({'ab'[col]}) {name}")
        ax.legend(loc="upper left", fontsize=6.3, frameon=False)
        rax.axhline(0, color=C["grey"], lw=0.6)
        rax.plot(c[use], resid[use], "o", ms=2, color=C["data"])
        rax.set_xlabel(r"$m_{\gamma\gamma}-m_0$ [eV]")
        rax.set_xlim(-ZOOM, ZOOM)
    axes[0, 0].set_ylabel(f"events / {gfit['bw']:.0f} eV")
    axes[1, 0].set_ylabel("residual\n" r"[$\sigma$]")
    lt.save_figure(fig, "pion_fits")


# =========================================================================== main
def main() -> None:
    lt.set_plot_style()
    ev = load()
    n = len(ev["E1"])
    log(f"[1] {n} events, Z values: {np.unique(ev['Z'])}")

    kin = kinematics(ev)
    m = kin["mass"]
    theta_min = 2 * np.arcsin(np.median(m) / kin["energy"])
    log(f"[2] pion energy: median {np.median(kin['energy']) / 1e6:.0f} MeV, "
        f"1st-99th percentile {np.percentile(kin['energy'], 1) / 1e6:.0f}-{np.percentile(kin['energy'], 99) / 1e9:.1f} GeV")
    log(f"    opening angle / kinematic minimum: smallest {np.min(kin['theta'] / theta_min):.6f}")

    sig = mass_uncertainty(ev, kin)
    s = sig["total"]
    med_s = float(np.median(s))
    moved = reround(ev)
    spread = moved.std(axis=0)
    ratio = spread / s
    log(f"[3] sigma_i: median {med_s:.0f} eV (energy {np.median(sig['energy']):.0f}, angle "
        f"{np.median(sig['angle']):.0f}), max {s.max() / 1e6:.0f} MeV")
    log(f"    re-rounding check ({N_REROUND} times): spread / sigma_i median {np.median(ratio):.3f}, "
        f"16-84% {np.percentile(ratio, 16):.3f}-{np.percentile(ratio, 84):.3f}")

    # ---- estimators
    keep = s < CUT * med_s
    m0, m0_err = weighted_mean(m[keep], s[keep])
    median = float(np.median(m))
    mean, mean_err = float(m.mean()), float(m.std(ddof=1) / np.sqrt(n))
    dev = m - m0
    robust = 1.4826 * float(np.median(np.abs(m - median)))
    gfit = fit_peak(dev)
    log(f"[4] weighted mean ({(~keep).sum()} events left out): {m0 / 1e6:.7f} +- {m0_err / 1e6:.7f} MeV")
    log(f"    arithmetic mean {mean / 1e6:.5f} +- {mean_err / 1e6:.5f} MeV, median {median / 1e6:.7f} MeV")
    log(f"    Gaussian fit: centre {(m0 + gfit['par'][1]) / 1e6:.7f} +- {gfit['err'][1] / 1e6:.7f} MeV, "
        f"sigma {gfit['par'][2]:.1f} +- {gfit['err'][2]:.1f} eV, chi2/dof {gfit['chi2']:.1f}/{gfit['dof']}, "
        f"p = 10^{lt.fit_pvalue(gfit['chi2'], gfit['dof']):.1f}")
    log(f"[5] robust width 1.4826 x MAD = {robust:.0f} eV; natural width {lt.PION_WIDTH_EV} eV "
        f"({robust / lt.PION_WIDTH_EV:.0f} times smaller)")
    within = np.abs(dev) < 1500
    log(f"    {within.sum()} events within 1.5 keV of the peak, farthest {np.abs(dev).max() / 1e6:.1f} MeV")

    # ---- step 6: nearly collinear photons
    th_deg = np.degrees(kin["theta"])
    far = ~within
    log(f"[6] events more than 1.5 keV away: {far.sum()}, opening angle below "
        f"{th_deg[far].max():.2f} deg (all events: median {np.median(th_deg):.0f} deg)")
    small = th_deg < 1.0
    log(f"    events with theta12 < 1 deg: {small.sum()}, median sigma_i {np.median(s[small]):.0f} eV, "
        f"median |m - m0| {np.median(np.abs(dev[small])):.0f} eV")
    log(f"    left-out events: theta12 below {th_deg[~keep].max():.3f} deg")
    frac_far = np.mean(np.abs(dev[far]) < 3 * s[far])
    log(f"    of the events > 1.5 keV away, {100 * frac_far:.0f}% lie within 3 sigma_i of the mass")
    ks = np.array([2, 5, 10, 20, 50, 100, 1000, np.inf])
    scan_mean, scan_err, scan_out = [], [], []
    for k in ks:
        sel = s < k * med_s
        mk, ek = weighted_mean(m[sel], s[sel])
        scan_mean.append(mk - 134.98e6)
        scan_err.append(ek)
        scan_out.append(int((~sel).sum()))
        log(f"    cut {k:>6g} x median: {(~sel).sum():4d} events out, mass {mk / 1e6:.7f} +- {ek / 1e6:.7f} MeV")
    scan = (ks, np.array(scan_mean), np.array(scan_err), scan_out)
    mall, eall = weighted_mean(m, s)
    # the same mass with 1 - c computed the naive way, to show it matters only for collinear photons
    naive = np.sqrt(2 * ev["E1"] * ev["E2"] * (1 - (ev["x1"] * ev["x2"] + ev["y1"] * ev["y2"] + ev["Z"] ** 2)
                                                 / (kin["L1"] * kin["L2"])))
    log(f"    naive 1 - r1.r2 instead of |r1 - r2|^2/2: largest change {np.max(np.abs(naive - m)):.2f} eV "
        f"(at theta12 = {th_deg[np.argmax(np.abs(naive - m))]:.4f} deg)")

    # ---- figures
    # the peak expected from rounding alone, with NO free parameter: the deviations of the
    # re-rounded masses from the masses themselves, scaled to the number of events
    shifts = (moved - m).ravel()
    expected = np.histogram(shifts, bins=gfit["edges"])[0] / N_REROUND
    use = gfit["use"]
    chi2_round = float(np.sum(((gfit["counts"] - expected) ** 2 / expected)[use]))
    fw_round, fw_obs = fwhm(shifts), fwhm(dev)
    fw_spread = np.std([fwhm(row) for row in moved - m])        # samples of the same size as the data
    boot = np.std([fwhm(RNG.choice(dev, n)) for _ in range(300)])
    pull = (m - 134.98e6) / s
    log(f"[7] peak expected from rounding, no free parameter: chi2 {chi2_round:.1f} for {use.sum()} bins, "
        f"p = 10^{lt.fit_pvalue(chi2_round, int(use.sum())):.2f}")
    log(f"    FWHM: observed {fw_obs:.0f} +- {boot:.0f} eV, from rounding {fw_round:.0f} +- {fw_spread:.0f} eV, "
        f"observed / natural = {fw_obs / lt.PION_WIDTH_EV:.0f}")
    # is there a natural width in the simulation? Rounding errors have a maximum, a Breit-Wigner has
    # long tails: count the events that rounding alone cannot explain
    low, high = rounding_limits(ev)
    beyond = int(np.sum((low > 134.98e6) | (high < 134.98e6)))
    natural = 0.5 * lt.PION_WIDTH_EV * np.tan(np.pi * (RNG.random(moved.shape) - 0.5))
    beyond_expected = float(np.mean(np.sum((moved + natural < low) | (moved + natural > high), axis=1)))
    log(f"    events beyond the largest rounding error: {beyond}; expected with a natural width of "
        f"{lt.PION_WIDTH_EV} eV: {beyond_expected:.0f}")
    log(f"    pulls about 134.98 MeV: mean {pull.mean():.3f}, standard deviation {pull.std():.3f}")
    log(f"    pions above 10 GeV: {(kin['energy'] > 1e10).sum()}, highest energy {kin['energy'].max():.2e} eV, "
        f"decay length there {kin['energy'].max() / 134.98e6 * 25.3e-9:.0f} m")
    plot_peak(dev, gfit, expected)
    plot_collinear(scan)
    plot_fits(gfit, expected)

    # ---- step 8: macros
    tex = lt.TexMacros("Part 1 (simulated pi0 -> gamma gamma): numbers quoted in the paper.\n"
                       "Written by code/part1_pion_analysis.py")
    tex.add("PiEvents", n, "simulated decays")
    tex.add("PiEnergyMedian", lt.fmt(np.median(kin["energy"]) / 1e6), "median pion energy [MeV]")
    tex.add("PiEnergyLow", lt.fmt(np.percentile(kin["energy"], 1) / 1e6), "1st percentile [MeV]")
    tex.add("PiEnergyHigh", lt.fmt(np.percentile(kin["energy"], 99) / 1e9, 1), "99th percentile [GeV]")
    tex.add("PiMass", lt.fmt(m0 / 1e6, 7), "weighted mean [MeV]")
    tex.add("PiMassErr", lt.fmt(m0_err / 1e6, 7), "its uncertainty [MeV]")
    tex.add("PiMassErrEv", lt.fmt(m0_err, 1), "its uncertainty [eV]")
    tex.add("PiMean", lt.fmt(mean / 1e6, 5), "arithmetic mean [MeV]")
    tex.add("PiMeanErr", lt.fmt(mean_err / 1e6, 5), "its uncertainty [MeV]")
    tex.add("PiMedian", lt.fmt(median / 1e6, 7), "median [MeV]")
    tex.add("PiGaussCentre", lt.fmt((m0 + gfit["par"][1]) / 1e6, 7), "Gaussian fit centre [MeV]")
    tex.add("PiGaussCentreErr", lt.fmt(gfit["err"][1] / 1e6, 7), "its uncertainty [MeV]")
    tex.add("PiGaussSigma", lt.fmt(gfit["par"][2]), "Gaussian fit sigma [eV]")
    tex.add("PiGaussSigmaErr", lt.fmt(gfit["err"][2]), "its uncertainty [eV]")
    tex.add("PiGaussChiNu", lt.fmt(gfit["chi2"] / gfit["dof"], 2), "chi2/dof of the Gaussian fit")
    tex.add("PiGaussDof", gfit["dof"], "its degrees of freedom")
    tex.add("PiGaussP", lt.fmt_pvalue(lt.fit_pvalue(gfit["chi2"], gfit["dof"])), "p-value of the Gaussian fit (math mode)")
    tex.add("PiGaussFWHM", lt.fmt(2.3548 * gfit["par"][2]), "FWHM of the Gaussian fit [eV]")
    tex.add("PiRobustWidth", lt.fmt(robust), "1.4826 x median absolute deviation [eV]")
    tex.add("PiSigmaMedian", lt.fmt(med_s), "median sigma_i [eV]")
    tex.add("PiSigmaEnergy", lt.fmt(np.median(sig["energy"])), "median energy term [eV]")
    tex.add("PiSigmaAngle", lt.fmt(np.median(sig["angle"])), "median angle term [eV]")
    tex.add("PiSigmaMax", lt.fmt(s.max() / 1e6), "largest sigma_i [MeV]")
    tex.add("PiRerounds", N_REROUND, "re-roundings in the check")
    tex.add("PiRerounRatio", lt.fmt(np.median(ratio), 2), "median spread / sigma_i in the check")
    tex.add("PiCut", CUT, "cut: sigma_i < CUT x median")
    tex.add("PiNout", int((~keep).sum()), "events left out by the cut")
    tex.add("PiOutAngle", lt.fmt(th_deg[~keep].max(), 2), "largest opening angle among them [deg]")
    tex.add("PiNfar", int(far.sum()), "events more than 1.5 keV from the mass")
    tex.add("PiFarAngle", lt.fmt(th_deg[far].max(), 1), "largest opening angle among them [deg]")
    tex.add("PiFarFrac", lt.fmt(100 * frac_far), "of them within 3 sigma_i [%]")
    tex.add("PiFarthest", lt.fmt(np.abs(dev).max() / 1e6, 1), "largest |m - m0| [MeV]")
    tex.add("PiNsmall", int(small.sum()), "events with theta12 < 1 deg")
    tex.add("PiSmallSigma", lt.fmt(np.median(s[small]) / 1e3, 1), "their median sigma_i [keV]")
    tex.add("PiAllMass", lt.fmt(mall / 1e6, 7), "weighted mean with no cut [MeV]")
    tex.add("PiAllMassErr", lt.fmt(eall / 1e6, 7), "its uncertainty [MeV]")
    shift_max = float(np.max(np.abs(np.array(scan_mean) - (m0 - 134.98e6))))
    tex.add("PiScanShift", lt.fmt(shift_max, 1), "largest change of the mass over the cuts [eV]")
    tex.add("PiNaiveShift", lt.fmt(np.max(np.abs(naive - m)), 1), "largest change from the naive 1-c [eV]")
    tex.add("PiFWHM", lt.fmt(round(fw_obs, -1)), "observed FWHM [eV]")
    tex.add("PiFWHMErr", lt.fmt(round(boot, -1)), "its uncertainty (bootstrap) [eV]")
    tex.add("PiFWHMRound", lt.fmt(round(fw_round, -1)), "FWHM expected from rounding [eV]")
    tex.add("PiRoundChi", lt.fmt(chi2_round), "chi2 of the rounding shape, no free parameter")
    tex.add("PiRoundBins", int(use.sum()), "its number of bins")
    tex.add("PiRoundP", lt.fmt_pvalue(lt.fit_pvalue(chi2_round, int(use.sum()))), "its p-value")
    tex.add("PiPull", lt.fmt(pull.std(), 2), "standard deviation of (m - 134.98 MeV)/sigma_i")
    tex.add("PiBeyond", beyond, "events beyond the largest possible rounding error")
    tex.add("PiBeyondNatural", lt.fmt(beyond_expected), "expected number with the natural width of the pion")
    tex.add("PiHighE", int((kin["energy"] > 1e10).sum()), "pions above 10 GeV")
    tex.add("PiFWHMRoundErr", lt.fmt(round(fw_spread, -1)), "its spread for samples of this size [eV]")
    tex.add("PiFWHMDiff", lt.fmt(abs(fw_obs - fw_round) / fw_spread, 1), "observed - expected FWHM, in units of that spread")
    tex.add("PiWidthRatio", lt.fmt(fw_obs / lt.PION_WIDTH_EV), "observed FWHM / natural width")
    tex.add("PiWorldDiff", lt.fmt((m0 / 1e6 - lt.PION_MASS_MEV) * 1e3, 1), "m0 - world average [keV]")
    tex.add("PiWorldSigma", lt.fmt(abs(m0 / 1e6 - lt.PION_MASS_MEV) / np.hypot(m0_err / 1e6, lt.PION_MASS_ERR_MEV), 1),
            "difference / combined uncertainty")
    tex.add("PiInputDiff", lt.fmt(abs(m0 - 134.98e6), 1), "|m0 - 134.98 MeV| [eV]")
    tex.write(lt.GEN_DIR / "part1_numbers.tex")

    lt.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (lt.RESULTS_DIR / "part1_summary.txt").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
