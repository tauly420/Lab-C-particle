"""
part2_dielectron_analysis.py -- Part 2: resonances in ATLAS electron-positron pairs.

The data file hides three particles that decay to e+ e-. We find them as peaks
in the invariant mass of electron pairs: the J/psi (3.1 GeV), the Upsilon
(9.5 GeV) and the Z boson (91 GeV).

INPUT
    data/Electrons_loose_medium_tight.mat   (MATLAB file from the course Moodle)
    One entry per collision event, with one value PER ELECTRON CANDIDATE:
        el_n       number of electron candidates in the event (2 ... 11)
        el_pt      transverse momentum pT of each electron   [MeV]
        el_eta     pseudorapidity eta = -ln tan(theta/2)
        el_phi     azimuthal angle phi                       [rad]
        el_charge  +1 or -1
        el_loose, el_medium, el_tight   1 if the electron passes that
                   identification level, else 0  (tight => medium => loose)

WHAT THE SCRIPT DOES (the step numbers appear in the printed log)
    1. read the file and flatten it into one long array per quantity
    2. momentum of every electron from the formulas on the lab whiteboard
           px = pT cos(phi),  py = pT sin(phi),  pz = pT sinh(eta)
    3. build every pair of electrons inside each event, compute its invariant
       mass   m^2 = (E1 + E2)^2 - |p1 + p2|^2 ,  and classify the pair as
       Loose / Medium / Tight (BOTH electrons must pass the level)
    4. plot the mass spectrum of opposite-charge pairs
    5. fit each peak in TWO STEPS (the method given in the lab):
         (i)  background: an exponential fitted ONLY to the sidebands, the
              mass regions on both sides of the peak where there is no signal
         (ii) signal: a Lorentzian added on top of that background. The
              background is now a known, fixed function; only the three
              Lorentzian parameters (mass, width, number of pairs) are fitted
    6. systematic uncertainty of the fitted masses (repeat the Tight fits
       with different reasonable choices and see how much the mass moves),
       combined with the statistical one into a single uncertainty
    7. extra checks: psi(2S) region, lifetime limit of the Z, and the
       comparison of each mass with its world average in standard deviations
    8. write the figures, the results table and the LaTeX macros

OUTPUT
    overleaf/figures/atlas_mee_spectrum.pdf     full spectrum
    overleaf/figures/atlas_fits_<level>.pdf     the three fits of one level
    overleaf/generated/part2_numbers.tex        every Part-2 number in the paper
    overleaf/generated/part2_table_<level>.tex  body of the results table of one level
    results/part2_summary.txt, results/part2_results.json

RUN
    python code/part2_dielectron_analysis.py
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from scipy import io, optimize

import labtools as lt

# =========================================================================== SETTINGS
DATA_FILE = "Electrons_loose_medium_tight.mat"
MEV_TO_GEV = 1e-3                    # the file stores pT in MeV; we work in GeV
ELECTRON_MASS = 0.000511             # GeV (negligible here, kept for exactness)

LEVELS = ("Loose", "Medium", "Tight")       # identification levels, loosest first
LEVEL_NUMBER = {"Loose": 1, "Medium": 2, "Tight": 3}
MAIN_LEVEL = "Tight"                 # cleanest selection: quoted in the abstract

# One entry per peak. All masses in GeV.
#   window  the part of the spectrum we histogram and plot
#   bin     width of one histogram bin
#   signal  region that may contain signal. Everything in `window` OUTSIDE
#           `signal` is the sidebands, used for the background fit (step i)
#   peak    region in which the Lorentzian is fitted (step ii)
# The "alt_..." entries are the alternative choices of the systematic study.
FITS = {
    # the J/psi signal region is extended up to 3.9 GeV so that the psi(2S)
    # (a second, small peak at 3.69 GeV) does not enter the background fit
    "Jpsi": dict(window=(2.2, 4.4), bin=0.03, signal=(2.6, 3.9), peak=(2.8, 3.35),
                 alt_signal=(2.5, 4.0), alt_peaks=[(2.9, 3.25), (2.7, 3.45)]),
    "Upsilon": dict(window=(7.0, 12.5), bin=0.10, signal=(8.3, 11.0), peak=(8.3, 11.0),
                    alt_signal=(8.0, 11.3), alt_peaks=[(8.6, 10.7), (8.0, 11.3)]),
    "Z": dict(window=(60.0, 120.0), bin=0.5, signal=(72.0, 108.0), peak=(84.0, 96.0),
              alt_signal=(76.0, 104.0), alt_peaks=[(86.0, 94.0), (80.0, 100.0)]),
}
PSI2S_REGION = (3.5, 3.85)           # where the psi(2S) is expected (world average 3.686 GeV)
UPSILON_SPACING = (0.5630, 0.8947)   # m(2S) - m(1S), m(3S) - m(1S): world averages, GeV
MACRO_NAME = {"Jpsi": "Jpsi", "Upsilon": "Ups", "Z": "Z"}     # prefix of the LaTeX macros
TEX_LABEL = {"Jpsi": r"$J/\psi$", "Upsilon": r"$\Upsilon$", "Z": r"$Z$"}

LOG: list[str] = []


def log(msg: str = "") -> None:
    """Print a line and remember it for results/part2_summary.txt."""
    print(msg)
    LOG.append(msg)


# =========================================================================== step 1: read the file
def load_electrons() -> dict[str, np.ndarray]:
    """Read the MATLAB file and return flat arrays with one entry per electron.

    The file is a MATLAB "struct array": element i holds the electrons of
    event i. We glue all events together into long arrays and remember, in
    `n_per_event`, how many electrons each event contributed, so that the
    electrons of event i are the entries  start[i] ... start[i] + n[i] - 1.
    """
    events = io.loadmat(lt.DATA_DIR / DATA_FILE)["Electrons"].ravel()

    def flat(field):                 # e.g. flat("el_pt") = pT of all electrons, event after event
        return np.concatenate([ev[field].ravel() for ev in events])

    el = dict(
        n_per_event=np.array([int(ev["el_n"].ravel()[0]) for ev in events]),
        pt=flat("el_pt") * MEV_TO_GEV,
        eta=flat("el_eta"),
        phi=flat("el_phi"),
        charge=flat("el_charge").astype(int),
    )
    loose, medium, tight = (flat(f).astype(int) for f in ("el_loose", "el_medium", "el_tight"))
    # The three flags are nested (every tight electron is also medium, every
    # medium one is also loose). Check it, then store ONE number per electron:
    # 1 = loose only, 2 = medium, 3 = tight.
    assert np.all(tight <= medium) and np.all(medium <= loose) and np.all(loose == 1)
    el["level"] = loose + medium + tight
    assert el["n_per_event"].sum() == len(el["pt"])
    return el


# =========================================================================== steps 2-3: pairs and invariant mass
def build_pairs(el: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Form all electron pairs within each event and compute their invariant mass."""
    # ---- step 2: Cartesian momentum (formulas from the whiteboard)
    px = el["pt"] * np.cos(el["phi"])
    py = el["pt"] * np.sin(el["phi"])
    pz = el["pt"] * np.sinh(el["eta"])
    energy = np.sqrt(px ** 2 + py ** 2 + pz ** 2 + ELECTRON_MASS ** 2)     # E^2 = p^2 + m^2

    # ---- step 3: indices (i, j) of the two electrons of every pair.
    # An event with n electrons has n(n-1)/2 pairs: (0,1), (0,2), (1,2), ...
    # Instead of looping over 880 000 events we loop over the few possible
    # values of n and treat all events with the same n at once.
    n = el["n_per_event"]
    start = np.concatenate([[0], np.cumsum(n)[:-1]])       # index of the first electron of each event
    first, second = [], []
    for k in np.unique(n):
        ev_start = start[n == k]                           # all events with exactly k electrons
        for a in range(k):
            for b in range(a + 1, k):
                first.append(ev_start + a)
                second.append(ev_start + b)
    i, j = np.concatenate(first), np.concatenate(second)

    # Invariant mass of the pair: m^2 = (E1+E2)^2 - (p1+p2)^2. If the two
    # electrons come from the decay of one particle, this is that particle's mass.
    m2 = ((energy[i] + energy[j]) ** 2 - (px[i] + px[j]) ** 2
          - (py[i] + py[j]) ** 2 - (pz[i] + pz[j]) ** 2)
    return dict(
        mass=np.sqrt(np.clip(m2, 0.0, None)),
        opposite=el["charge"][i] * el["charge"][j] < 0,    # e+ e-: possible decay of a neutral particle
        level=np.minimum(el["level"][i], el["level"][j]),  # a pair is as good as its worse electron
    )


def select(pairs: dict[str, np.ndarray], level: str, opposite: bool = True) -> np.ndarray:
    """Masses of the pairs in which both electrons pass `level`."""
    keep = (pairs["level"] >= LEVEL_NUMBER[level]) & (pairs["opposite"] == opposite)
    return pairs["mass"][keep]


# =========================================================================== step 5: significance
def poisson_q0(n, s_plus_b, b) -> float:
    """Test statistic of the Higgs discovery (ATLAS 2012), with the background fixed.

    The probability of the counts n_j is a product of Poisson terms,
    L = prod_j f_j^n_j exp(-f_j) / n_j!.  Comparing f = background only with
    f = signal + background:

        q0 = -2 ln( L_b / L_s+b ) = 2 sum_j [ n_j ln(f_s+b / f_b) - (f_s+b - f_b) ]

    The significance of the peak is Z = sqrt(q0) standard deviations.
    """
    n, sb, b = (np.asarray(x, dtype=float) for x in (n, s_plus_b, b))
    log_term = np.where(n > 0, n * np.log(sb / b), 0.0)
    return max(float(np.sum(log_term - (sb - b)) * 2.0), 0.0)


def fmt_signif(z: float) -> str:
    """Significance as a person would write it: 37, 15, 126, but 5.2 or 0.4."""
    return lt.fmt(z, 0) if z >= 10 else lt.fmt(z, 1)


def fmt_chinu(chi2: float, dof: int) -> str:
    """chi2 per degree of freedom as a decimal number, e.g. 1.40."""
    return lt.fmt(chi2 / dof, 2)


# =========================================================================== step 5: the two functions of the model
def background(m, a, b, m_ref):
    """Smooth background of unrelated pairs: an exponential.
    `a` is its height (pairs per bin) at the centre m_ref of the window, `b` its slope."""
    return a * np.exp(-b * (m - m_ref))


def lorentzian(m, n_pairs, m0, gamma, bin_width):
    """Lorentzian (non-relativistic Breit-Wigner) peak, in pairs per bin.

        L(m) = N * w * (Gamma / 2 pi) / [ (m - m0)^2 + (Gamma / 2)^2 ]

    m0     centre of the peak                       <- the mass of the particle
    gamma  full width at half maximum (FWHM)
    N      area under the peak = number of signal pairs (the bracket has unit
           area, and the bin width w turns "per GeV" into "per bin")
    """
    return n_pairs * bin_width * (gamma / (2 * np.pi)) / ((m - m0) ** 2 + (gamma / 2) ** 2)


# =========================================================================== step 5: the fit
def fit_resonance(mass: np.ndarray, key: str, signal: tuple | None = None, peak: tuple | None = None,
                  bin_width: float | None = None) -> dict:
    """Two-step chi-square fit of one peak:  exponential background, then Lorentzian.

    `signal`, `peak`, `bin_width` override the choices in FITS (systematic study).
    """
    cfg = FITS[key]
    lo, hi = cfg["window"]
    sig_lo, sig_hi = signal or cfg["signal"]
    peak_lo, peak_hi = peak or cfg["peak"]
    width = bin_width or cfg["bin"]
    m_ref = 0.5 * (lo + hi)

    # ---- histogram: count the pairs in each bin. The number in a bin
    # fluctuates like a Poisson variable, so its uncertainty is sqrt(n)
    # (we use 1 for an empty bin so that it does not get infinite weight).
    edges = np.arange(lo, hi + width / 2, width)
    counts, _ = np.histogram(mass, bins=edges)
    centres = 0.5 * (edges[1:] + edges[:-1])
    errors = np.sqrt(np.maximum(counts, 1))
    in_sidebands = (centres < sig_lo) | (centres > sig_hi)   # bins used in step (i)
    in_peak = (centres > peak_lo) & (centres < peak_hi)      # bins used in step (ii)

    def chi2_of(model_values, bins):
        return float(np.sum(((counts - model_values) / errors)[bins] ** 2))

    # ---- step (i): exponential background, fitted to the sidebands only
    def bkg_model(m, a, b):
        return background(m, a, b, m_ref)
    p_bkg, cov_bkg = optimize.curve_fit(bkg_model, centres[in_sidebands], counts[in_sidebands],
                                        sigma=errors[in_sidebands], absolute_sigma=True,
                                        p0=[max(counts[in_sidebands].mean(), 1.0), 0.0], maxfev=20000)
    bkg_fixed = bkg_model(centres, *p_bkg)                   # from here on the background is a known curve
    chi2_side = chi2_of(bkg_fixed, in_sidebands)

    # ---- step (ii): Lorentzian + the fixed background, fitted in the peak region.
    # Free parameters: N, m0, Gamma.
    def full_model(m, n_pairs, m0, gamma):
        return bkg_model(m, *p_bkg) + lorentzian(m, n_pairs, m0, gamma, width)

    n_start = max(float(np.sum((counts - bkg_fixed)[in_peak])), 10.0)
    # starting mass: the bin with the largest excess over the background. The
    # known masses of particles are NOT used anywhere in the fit.
    m_guess = float(centres[in_peak][np.argmax((counts - bkg_fixed)[in_peak])])
    start = [n_start, m_guess, 0.05 * m_guess]
    lower = [0.0, peak_lo, 1e-3]
    upper = [np.inf, peak_hi, hi - lo]
    par, cov = optimize.curve_fit(full_model, centres[in_peak], counts[in_peak], sigma=errors[in_peak],
                                  absolute_sigma=True, p0=start, bounds=(lower, upper), maxfev=40000)
    chi2 = chi2_of(full_model(centres, *par), in_peak)
    dof = int(in_peak.sum()) - len(par)

    # ---- uncertainties. A Lorentzian is only an approximation of the true
    # peak shape, so chi2/dof is often above 1: the points scatter around the
    # curve by more than their error bars. The parameter uncertainties from
    # the fit are therefore multiplied by sqrt(chi2/dof), which makes them
    # reflect the scatter that is actually observed (never reduced below 1).
    scale = max(1.0, np.sqrt(chi2 / dof))
    err = np.sqrt(np.diag(cov)) * scale

    names = ["N", "m0", "gamma"]
    value = dict(zip(names, par), a=p_bkg[0], b=p_bkg[1])
    error = dict(zip(names, err), a=np.sqrt(cov_bkg[0, 0]), b=np.sqrt(cov_bkg[1, 1]))

    # ---- significance of the peak (Higgs-discovery test, Sec. II G of the paper)
    q0 = poisson_q0(counts[in_peak], full_model(centres[in_peak], *par), bkg_fixed[in_peak])
    z = float(np.sqrt(q0))

    return dict(key=key, edges=edges, centres=centres, counts=counts, errors=errors, bin=width,
                signal=(sig_lo, sig_hi), peak=(peak_lo, peak_hi), in_peak=in_peak,
                value=value, error=error, chi2=chi2, dof=dof, scale=float(scale),
                chi2_side=chi2_side, dof_side=int(in_sidebands.sum()) - 2,
                q0=q0, significance=z,
                total=lambda m: full_model(m, *par), bkg=lambda m: bkg_model(m, *p_bkg))


def fit_all_levels(pairs: dict[str, np.ndarray]) -> dict[str, dict[str, dict]]:
    """The same fit for the three peaks and the three identification levels."""
    return {level: {key: fit_resonance(select(pairs, level), key) for key in FITS} for level in LEVELS}


# =========================================================================== step 6: systematic uncertainties
def systematics(mass: np.ndarray, key: str, nominal: dict) -> dict[str, dict[str, float]]:
    """How much do the fitted mass and width move when we change a choice we made?

    Three choices, each varied on its own:
      background  different sidebands (the background is fitted to other bins)
      range       narrower and wider region for the Lorentzian fit (largest shift)
      binning     bins half as wide and twice as wide (largest shift)
    The systematic uncertainty is the quadratic sum of the three shifts.
    Returned as {"m0": {...}, "gamma": {...}}.
    """
    cfg = FITS[key]
    variations = dict(
        background=[fit_resonance(mass, key, signal=cfg["alt_signal"])],
        range=[fit_resonance(mass, key, peak=p) for p in cfg["alt_peaks"]],
        binning=[fit_resonance(mass, key, bin_width=f * cfg["bin"]) for f in (0.5, 2.0)],
    )
    out = {}
    for quantity in ("m0", "gamma"):
        shifts = {name: max(abs(f["value"][quantity] - nominal["value"][quantity]) for f in fits)
                  for name, fits in variations.items()}
        shifts["total"] = float(np.sqrt(sum(v ** 2 for v in shifts.values())))
        out[quantity] = shifts
    return out


# =========================================================================== figures
def plot_spectrum(pairs: dict[str, np.ndarray]) -> None:
    """Full dielectron spectrum on logarithmic axes for the three identification levels."""
    C = lt.COLORS
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    edges = np.logspace(np.log10(1.0), np.log10(200.0), 241)        # bins of equal width in log(m)
    styles = {"Loose": (C["light"], "-", 1.1), "Medium": (C["fit"], "--", 1.1), "Tight": (C["ref"], "-", 1.3)}
    for level in LEVELS:
        m = select(pairs, level)
        n, _ = np.histogram(m, bins=edges)
        color, ls, lw = styles[level]
        ax.step(edges[:-1], n / np.diff(edges), where="post", color=color, ls=ls, lw=lw,
                label=f"{level}, opposite charge ({len(m)} pairs)")
    # same-charge pairs cannot come from a neutral particle: they show the background alone
    m = select(pairs, "Tight", opposite=False)
    n, _ = np.histogram(m, bins=edges)
    ax.step(edges[:-1], n / np.diff(edges), where="post", color=C["grey"], ls=":", lw=1.1,
            label=f"Tight, same charge ({len(m)} pairs)")
    for ref in lt.RESONANCES.values():
        ax.axvline(ref["mass"], color=C["grey"], ls="-", lw=0.5, alpha=0.6)
        ax.text(ref["mass"], 0.97, ref["label"], transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=8, bbox=dict(fc="white", ec="none", pad=1))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(0.5, None)
    ax.set_xlabel(r"dielectron invariant mass $m_{ee}$ [GeV]")
    ax.set_ylabel("pairs / GeV")
    ax.set_title("Invariant-mass spectrum of electron pairs")
    ax.legend(loc="lower left", fontsize=7)
    fig.tight_layout()
    lt.save_figure(fig, "atlas_mee_spectrum")


def plot_fits(fits: dict[str, dict], level: str) -> None:
    """The three fits of one identification level."""
    C = lt.COLORS
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0), layout="constrained")
    for col, (key, f) in enumerate(fits.items()):
        ax = axes[col]
        lo, hi = f["edges"][0], f["edges"][-1]
        # shaded: the sidebands used for the background fit
        ax.axvspan(lo, f["signal"][0], color=C["grey"], alpha=0.15, lw=0, label="sidebands (background fit)")
        ax.axvspan(f["signal"][1], hi, color=C["grey"], alpha=0.15, lw=0)
        ax.errorbar(f["centres"], f["counts"], yerr=f["errors"], fmt="o", ms=1.8, lw=0.6, color=C["data"],
                    label="data")
        xx = np.linspace(lo, hi, 800)
        inside = (xx >= f["peak"][0]) & (xx <= f["peak"][1])
        ax.plot(xx, f["bkg"](xx), color=C["ref"], ls="--", lw=1.0, label="exponential background")
        # solid where the Lorentzian was fitted, dotted where the curve is only extrapolated
        ax.plot(xx, f["total"](xx), color=C["fit"], ls=":", lw=1.0)
        ax.plot(xx[inside], f["total"](xx[inside]), color=C["fit"], label="Lorentzian + background")
        ax.set_title(f"({'abc'[col]}) {TEX_LABEL[key]} window, {level}")
        unit = f"{f['bin'] * 1e3:.0f} MeV" if f["bin"] < 0.5 else f"{f['bin']:.1f} GeV"
        ax.set_ylabel(f"pairs / {unit}", labelpad=1)
        ax.set_xlabel(r"$m_{ee}$ [GeV]")
        ax.set_xlim(lo, hi)
        if level != "Loose" or key == "Z":
            ax.set_ylim(0, None)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4)
    lt.save_figure(fig, f"atlas_fits_{level.lower()}")


# =========================================================================== step 8: numbers for the paper
def write_results(el, pairs, fits, syst, extra) -> None:
    """Macros for the text (Tight selection) and the rows of the results table."""
    tex = lt.TexMacros("Part 2 (ATLAS dielectrons): numbers quoted in the paper.\n"
                       "Written by code/part2_dielectron_analysis.py")
    tex.add("AtlasEvents", len(el["n_per_event"]), "collision events in the file")
    tex.add("AtlasElectrons", len(el["pt"]), "electron candidates (all pass Loose)")
    tex.add("AtlasElMedium", int(np.sum(el["level"] >= 2)), "electrons passing Medium")
    tex.add("AtlasElTight", int(np.sum(el["level"] >= 3)), "electrons passing Tight")
    tex.add("AtlasMaxEl", int(el["n_per_event"].max()), "largest number of electrons in one event")
    for level in LEVELS:
        tex.add(f"AtlasPairs{level}", len(select(pairs, level)), f"opposite-charge pairs, {level}")
    tex.add("AtlasSameTight", len(select(pairs, "Tight", opposite=False)), "same-charge pairs, Tight")
    tex.add("AtlasPairsRatio", lt.fmt(len(select(pairs, "Loose")) / len(select(pairs, "Tight"))),
            "opposite-charge pairs, Loose / Tight")
    tex.add("ZKeepTight", lt.fmt(100 * fits["Tight"]["Z"]["value"]["N"] / fits["Loose"]["Z"]["value"]["N"]),
            "Z signal pairs kept from Loose to Tight [%]")

    for key, f in fits[MAIN_LEVEL].items():
        name, ref, cfg = MACRO_NAME[key], lt.RESONANCES[key], FITS[key]
        v, e, s = f["value"], f["error"], syst[key]["m0"]
        # ONE uncertainty per result: statistical (bin counts, through the fit)
        # and systematic (fit choices) are independent, so they add in quadrature.
        m_tot = float(np.hypot(e["m0"], s["total"]))
        m_s, mt_s = lt.fmt_pm(v["m0"], m_tot)
        d = len(m_s.split(".")[1]) if "." in m_s else 0
        tex.add(name + "Mass", m_s, f"{key} fitted mass [GeV], {MAIN_LEVEL}")
        tex.add(name + "MassErr", mt_s, "total uncertainty = sqrt(stat^2 + sys^2) [GeV]")
        tex.add(name + "MassStat", lt.fmt(e["m0"], d), "  of which statistical [GeV]")
        tex.add(name + "MassSys", lt.fmt(s["total"], d), "  of which systematic [GeV]")
        tex.add(name + "SysBkg", lt.fmt(s["background"], d), "    sidebands [GeV]")
        tex.add(name + "SysRange", lt.fmt(s["range"], d), "    fit range [GeV]")
        tex.add(name + "SysBin", lt.fmt(s["binning"], d), "    binning [GeV]")
        g_tot = float(np.hypot(e["gamma"], syst[key]["gamma"]["total"]))
        g_s, gt_s = lt.fmt_pm(v["gamma"], g_tot)
        tex.add(name + "Gamma", g_s, "fitted Lorentzian width (FWHM) [GeV]")
        tex.add(name + "GammaErr", gt_s, "total uncertainty [GeV]")
        tex.add(name + "GammaRel", lt.fmt(100 * v["gamma"] / v["m0"], 1), "Gamma / m [%]")
        n_s, ne_s = lt.fmt_pm(v["N"], e["N"])
        tex.add(name + "Nsig", n_s, "signal pairs (area of the Lorentzian)")
        tex.add(name + "NsigErr", ne_s, "its uncertainty")
        tex.add(name + "Signif", fmt_signif(f["significance"]), "local significance Z = sqrt(q0) [sigma]")
        for level in ("Loose", "Medium"):
            g = fits[level][key]
            tex.add(name + "Signif" + level, fmt_signif(g["significance"]), f"local significance, {level}")
        tex.add(name + "Chi", lt.fmt(f["chi2"], 1), "chi2 of the Lorentzian fit")
        tex.add(name + "Dof", f["dof"], "degrees of freedom")
        tex.add(name + "ChiNu", fmt_chinu(f["chi2"], f["dof"]), "chi2 / dof of the Lorentzian fit")
        tex.add(name + "P", lt.fmt_pvalue(lt.fit_pvalue(f["chi2"], f["dof"])), "p-value of the Lorentzian fit (math mode)")
        tex.add(name + "Scale", lt.fmt(f["scale"], 1), "error scale factor sqrt(chi2/dof)")
        tex.add(name + "ChiNuSide", fmt_chinu(f["chi2_side"], f["dof_side"]), "chi2 / dof of the sideband fit")
        tex.add(name + "DofSide", f["dof_side"], "its degrees of freedom")
        tex.add(name + "PSide", lt.fmt_pvalue(lt.fit_pvalue(f["chi2_side"], f["dof_side"])),
                "p-value of the sideband fit (math mode)")
        for level in ("Loose", "Medium"):
            g = fits[level][key]
            tex.add(name + "ChiNu" + level, fmt_chinu(g["chi2"], g["dof"]), f"chi2 / dof, {level}")
            tex.add(name + "P" + level, lt.fmt_pvalue(lt.fit_pvalue(g["chi2"], g["dof"])), f"p-value, {level}")
            tex.add(name + "Dof" + level, g["dof"], f"degrees of freedom, {level}")
        # comparison with the world average, in standard deviations:
        #   n_sigma = |m - m_PDG| / sqrt(sigma_m^2 + sigma_PDG^2)
        diff = v["m0"] - ref["mass"]
        tex.add(name + "DiffPDG", lt.fmt(100 * diff / ref["mass"], 1), "(m_fit - m_PDG)/m_PDG [%]")
        tex.add(name + "DiffGeV", lt.fmt(diff, d), "m_fit - m_PDG [GeV]")
        tex.add(name + "DiffSigma", lt.fmt(abs(diff) / np.hypot(m_tot, ref["mass_err"]), 1),
                "n_sigma = |m_fit - m_PDG| / sqrt(sigma_m^2 + sigma_PDG^2)")
        pdg_d = lt.decimals_for(ref["mass_err"], 1)
        tex.add(name + "PDG", lt.fmt(ref["mass"], pdg_d), "world-average mass [GeV] (PDG 2024)")
        tex.add(name + "PDGErr", lt.fmt(ref["mass_err"], pdg_d), "its uncertainty [GeV]")
        # the regions, so that the text quotes exactly what the code used
        gd = 1 if key == "Jpsi" else (1 if key == "Upsilon" else 0)
        for tag, (a, b) in (("Win", cfg["window"]), ("Sig", cfg["signal"]), ("Peak", cfg["peak"])):
            dd = 2 if (key == "Jpsi" and tag == "Peak") else gd
            tex.add(name + tag + "Lo", lt.fmt(a, dd), f"{tag} region, lower edge [GeV]")
            tex.add(name + tag + "Hi", lt.fmt(b, dd), f"{tag} region, upper edge [GeV]")
        tex.add(name + "Bin", lt.fmt(cfg["bin"] * 1e3), "bin width [MeV]")

    # ---- extra checks
    tex.add("PsiExcess", lt.fmt(extra["psi_excess"]), "pairs above the fitted curve in the psi(2S) region")
    tex.add("PsiExcessErr", lt.fmt(extra["psi_excess_err"]), "its uncertainty")
    tex.add("PsiExpected", lt.fmt(extra["psi_expected"]), "pairs expected there from the fitted curve")
    tex.add("PsiSignif", lt.fmt(extra["psi_significance"], 1), "significance of the psi(2S) excess [sigma]")
    tex.add("PsiNeeded", lt.fmt(3 * np.sqrt(extra["psi_expected"])), "excess needed for 3 sigma in that region")
    tex.add("PsiNeededFrac", lt.fmt(100 * 3 * np.sqrt(extra["psi_expected"]) / fits[MAIN_LEVEL]["Jpsi"]["value"]["N"]),
            "the same, as % of the J/psi yield")
    tex.add("PsiLo", lt.fmt(PSI2S_REGION[0], 2), "psi(2S) region, lower edge [GeV]")
    tex.add("PsiHi", lt.fmt(PSI2S_REGION[1], 2), "psi(2S) region, upper edge [GeV]")
    tex.add("UpsSpacingTwo", lt.fmt(UPSILON_SPACING[0], 2), "m(2S) - m(1S) [GeV]")
    tex.add("UpsSpacingThree", lt.fmt(UPSILON_SPACING[1], 2), "m(3S) - m(1S) [GeV]")
    zf, zs = fits[MAIN_LEVEL]["Z"], syst["Z"]["gamma"]
    gamma_up = zf["value"]["gamma"] + np.hypot(zf["error"]["gamma"], zs["total"])
    tex.add("ZTauLimit", lt.fmt(lt.HBAR_EV_S / (gamma_up * 1e9) * 1e25, 1),
            "lower limit on the Z mean life, hbar/(Gamma + 1 sigma) [1e-25 s]")
    tex.add("ZGammaPDGRatio", lt.fmt(zf["value"]["gamma"] / lt.RESONANCES["Z"]["width"], 1),
            "fitted width / world-average natural width")
    tex.write(lt.GEN_DIR / "part2_numbers.tex")

    # ---- tables: one per identification level (Tight in the main text, the
    # other two in the appendix next to their figures), one row per peak
    for level in LEVELS:
        rows = []
        for key in FITS:
            f = fits[level][key]
            v, e = f["value"], f["error"]
            d = max(lt.decimals_for(e["m0"], 1), 2)
            g_s, ge_s = lt.fmt_pm(v["gamma"], e["gamma"])
            n_s, ne_s = lt.fmt_pm(v["N"], e["N"])
            rows.append(f"{TEX_LABEL[key]} & ${lt.fmt(v['m0'], d)}\\pm{lt.fmt(e['m0'], d)}$ & "
                        f"${g_s}\\pm{ge_s}$ & ${n_s}\\pm{ne_s}$ & {fmt_chinu(f['chi2'], f['dof'])} & {f['dof']} & "
                        f"${lt.fmt_pvalue(lt.fit_pvalue(f['chi2'], f['dof']))}$ & "
                        f"{fmt_signif(f['significance'])} \\\\")
        path = lt.GEN_DIR / f"part2_table_{level.lower()}.tex"
        path.write_text("% AUTO-GENERATED by code/part2_dielectron_analysis.py\n" + "\n".join(rows) + "\n")
        print(f"    table  -> {lt.rel(path)}")


# =========================================================================== main
def main() -> None:
    lt.set_plot_style()
    lt.GEN_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ 1. read
    el = load_electrons()
    n = el["n_per_event"]
    log(f"[1] {len(n)} events, {len(el['pt'])} electron candidates (between {n.min()} and {n.max()} per event)")
    log(f"    pT from {el['pt'].min():.2f} to {el['pt'].max():.0f} GeV, |eta| < {np.abs(el['eta']).max():.2f}")
    log(f"    electrons passing Loose / Medium / Tight: {np.sum(el['level'] >= 1)} / "
        f"{np.sum(el['level'] >= 2)} / {np.sum(el['level'] >= 3)}")

    # ------------------------------------------------------------------ 2-3. pairs
    pairs = build_pairs(el)
    log(f"[2-3] {len(pairs['mass'])} pairs, {pairs['opposite'].sum()} of opposite charge")
    for level in LEVELS:
        log(f"      {level:6s}: {len(select(pairs, level))} opposite-charge, "
            f"{len(select(pairs, level, opposite=False))} same-charge pairs")

    # ------------------------------------------------------------------ 4. spectrum
    plot_spectrum(pairs)

    # ------------------------------------------------------------------ 5. fits
    fits = fit_all_levels(pairs)
    for level in reversed(LEVELS):
        for key, f in fits[level].items():
            v, e = f["value"], f["error"]
            log(f"[5] {level:6s} {key:8s}: m0 = {v['m0']:.4f} +- {e['m0']:.4f} GeV, Gamma = {v['gamma']:.3f} +- "
                f"{e['gamma']:.3f} GeV, N = {v['N']:.0f} +- {e['N']:.0f}, chi2/dof = {f['chi2']:.0f}/{f['dof']} "
                f"(errors x {f['scale']:.2f}, p = 10^{lt.fit_pvalue(f['chi2'], f['dof']):.1f}), "
                f"sidebands chi2/dof = {f['chi2_side']:.0f}/{f['dof_side']}, "
                f"significance = {f['significance']:.1f} sigma")
        plot_fits(fits[level], level)

    # ------------------------------------------------------------------ 6. systematics (Tight)
    tight = select(pairs, "Tight")
    syst = {}
    for key in FITS:
        syst[key] = systematics(tight, key, fits["Tight"][key])
        for quantity, s in syst[key].items():
            log(f"[6] {key:8s} {quantity:5s} systematics [GeV]: sidebands {s['background']:.4f}, "
                f"fit range {s['range']:.4f}, binning {s['binning']:.4f} -> total {s['total']:.4f}")

    # ------------------------------------------------------------------ 7. extra checks
    extra = {}
    # (i) psi(2S): count the pairs in its region and compare with the fitted curve
    jp = fits["Tight"]["Jpsi"]
    region = (jp["centres"] > PSI2S_REGION[0]) & (jp["centres"] < PSI2S_REGION[1])
    observed = float(jp["counts"][region].sum())
    expected = float(jp["total"](jp["centres"][region]).sum())
    extra.update(psi_excess=observed - expected, psi_excess_err=np.sqrt(observed), psi_expected=expected,
                 psi_significance=(observed - expected) / np.sqrt(expected))
    log(f"[7] psi(2S) region {PSI2S_REGION}: {observed:.0f} pairs observed, {expected:.0f} expected from the "
        f"J/psi fit -> excess {observed - expected:.0f} +- {np.sqrt(observed):.0f} "
        f"({extra['psi_significance']:.1f} sigma)")

    # ------------------------------------------------------------------ 8. outputs
    write_results(el, pairs, fits, syst, extra)
    lt.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {level: {key: dict(value=f["value"], error=f["error"], chi2=f["chi2"], dof=f["dof"],
                                 error_scale=f["scale"], significance=f["significance"])
                       for key, f in fits[level].items()} for level in LEVELS}
    (lt.RESULTS_DIR / "part2_results.json").write_text(
        json.dumps(dict(fits=summary, systematics=syst), indent=2, default=float) + "\n")
    (lt.RESULTS_DIR / "part2_summary.txt").write_text("\n".join(LOG) + "\n")
    print("    summary -> results/part2_summary.txt, results/part2_results.json")


if __name__ == "__main__":
    main()
