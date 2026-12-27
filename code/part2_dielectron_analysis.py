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
         (ii) signal: a relativistic Breit-Wigner added on top of that background. The
              background is now a known, fixed function; only the three
              peak parameters (mass, width, number of pairs) are fitted
    6. fits with a detector resolution function (Crystal Ball), which has the
       tail that a Breit-Wigner lacks. The order is the same as in step 5: the
       background is the fixed one from the sidebands, and only the peak is fitted
    7. systematic uncertainty of the fitted masses (repeat the Tight fits
       with different reasonable choices, among them the line shape of step 6,
       and see how much the mass moves), combined with the statistical one
       into a single uncertainty
    8. extra checks: the psi(2S), the number of Upsilon states, the regions of
       the calorimeter (how the masses depend on eta), the resolution expected from its
       design, and the non-relativistic Lorentzian
    9. write the figures, the results table and the LaTeX macros

OUTPUT
    overleaf/figures/atlas_mee_spectrum.pdf     full spectrum
    overleaf/figures/atlas_fits_<level>.pdf     the three fits of one level
    overleaf/figures/z_mass_eta.pdf             the Z mass against the eta of the electrons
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
from scipy import io, optimize, stats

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
#   peak    region in which the Breit-Wigner is fitted (step ii)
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
CONTINUUM = {"Before": (12, 15), "Max": (20, 30)}      # the continuum before and at its broad maximum [GeV]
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
        i=i, j=j,                                          # the two electrons of each pair
        mass=np.sqrt(np.clip(m2, 0.0, None)),
        opposite=el["charge"][i] * el["charge"][j] < 0,    # e+ e-: possible decay of a neutral particle
        level=np.minimum(el["level"][i], el["level"][j]),  # a pair is as good as its worse electron
    )


def select(pairs: dict[str, np.ndarray], level: str, opposite: bool = True) -> np.ndarray:
    """Masses of the pairs in which both electrons pass `level`."""
    keep = (pairs["level"] >= LEVEL_NUMBER[level]) & (pairs["opposite"] == opposite)
    return pairs["mass"][keep]


# =========================================================================== step 5: significance
def deviance_residuals(n, model) -> np.ndarray:
    """Signed square roots of 2 [f - n + n ln(n/f)]. The sum of their squares is
    -2 ln(L / L_max) for Poisson counts, so a least-squares fit of these residuals
    is a maximum-likelihood fit, also valid for bins with few pairs."""
    f = np.maximum(model, 1e-9)
    d = f - n + np.where(n > 0, n * np.log(np.maximum(n, 1) / f), 0.0)
    return np.sign(f - n) * np.sqrt(2 * np.maximum(d, 0.0))


def likelihood_fit(n, model, start, lower, upper):
    """Poisson likelihood fit. Returns parameters, their uncertainties and -2 ln(L/L_max)."""
    start = np.asarray(start, dtype=float)
    res = optimize.least_squares(lambda q: deviance_residuals(n, model(q)), start, bounds=(lower, upper),
                                 x_scale=np.maximum(np.abs(start), 1e-3), xtol=1e-12, ftol=1e-12, max_nfev=2000)
    return res.x, np.sqrt(np.diag(np.linalg.pinv(res.jac.T @ res.jac))), float(2 * res.cost)


def q0_to_sigma(q0: float, n_par: int) -> float:
    """Number of Gaussian standard deviations that corresponds to q0, when the signal has n_par free
    parameters: q0 then follows a chi-square with n_par degrees of freedom (approximately), and the
    two-sided Gaussian tail with the same probability gives the answer. n_par = 1 gives sqrt(q0).
    Works with logarithms, because the probabilities are far below 1e-308."""
    if q0 <= 0:
        return 0.0
    z = np.sqrt(q0)
    log_p = np.log(2) + stats.norm.logsf(z)                                     # 1 degree of freedom
    if n_par == 3:
        log_p = np.logaddexp(log_p, np.log(z * np.sqrt(2 / np.pi)) - q0 / 2)    # exact for 3
    elif n_par == 2:
        log_p = -q0 / 2                                                         # exact for 2
    if log_p > -1e-9:                                                            # q0 practically zero
        return 0.0
    return float(optimize.brentq(lambda x: np.log(2) + stats.norm.logsf(x) - log_p, 0.0, z + 1.0))


def joint_fit(f: dict) -> dict:
    """Significance of one peak, with the background free in both hypotheses.

    The whole window is fitted twice: with the exponential background alone, and
    with the background plus a Breit-Wigner. As in the Higgs discovery (ATLAS 2012)
        q0 = -2 ln( L_b / L_s+b ),
    but here the peak has three free parameters (number, mass, width) instead of one.
    """
    c, n, v = f["centres"], f["counts"], f["value"]
    m_ref = 0.5 * (f["edges"][0] + f["edges"][-1])

    def bkg(q):
        return background(c, q[0], q[1], m_ref)

    def full(q):
        return bkg(q) + breit_wigner(c, q[2], q[3], q[4], f["bin"])
    b_only = likelihood_fit(n, bkg, [v["a"], v["b"]], [0, -5], [np.inf, 5])
    # two starting points, so that the fit does not stop in a local minimum
    par, err, dev = min((likelihood_fit(n, full, [v["a"], v["b"], x * v["N"], v["m0"], x * v["gamma"]],
                                        [0, -5, 0, f["peak"][0], 1e-3],
                                        [np.inf, 5, np.inf, f["peak"][1], 5 * v["gamma"]]) for x in (1.0, 0.6)),
                        key=lambda t: t[2])
    q0 = max(b_only[2] - dev, 0.0)
    return dict(q0=q0, significance=q0_to_sigma(q0, 3), m0=float(par[3]), chi2=dev, dof=len(c) - 5)


def fmt_signif(z: float) -> str:
    """Significance as a person would write it: 37, 15, 126, but 5.2 or 0.4."""
    return lt.fmt(z, 0) if z >= 10 else lt.fmt(z, 1)


def fmt_chinu(chi2: float, dof: int) -> str:
    """chi2 per degree of freedom as a decimal number, e.g. 1.40."""
    return lt.fmt(chi2 / dof, 2)


def compare_mass(key: str) -> float:
    """World-average mass, for the Z in the convention of our Breit-Wigner (constant width)."""
    return lt.RESONANCES[key].get("fixed_width", lt.RESONANCES[key]["mass"])


# =========================================================================== step 5: the two functions of the model
def background(m, a, b, m_ref):
    """Smooth background of unrelated pairs: an exponential.
    `a` is its height (pairs per bin) at the centre m_ref of the window, `b` its slope."""
    return a * np.exp(-b * (m - m_ref))


def breit_wigner(m, n_pairs, m0, gamma, bin_width):
    """Relativistic Breit-Wigner peak, in pairs per bin.

        f(m) = k / [ (m^2 - m0^2)^2 + m0^2 Gamma^2 ]
        k    = 2 sqrt(2) m0 Gamma g / ( pi sqrt(m0^2 + g) ),   g = m0 sqrt(m0^2 + Gamma^2)

    This is the squared modulus of the propagator of an unstable particle,
    1 / (m^2 - m0^2 + i m0 Gamma), normalised to unit area over m > 0. For
    |m - m0| << m0 and Gamma << m0 it reduces to the (non-relativistic) Lorentzian.

    m0     position of the maximum                  <- the mass of the particle
    gamma  width; equal to the full width at half maximum up to terms of order (Gamma/m0)^2
    N      area under the peak = number of signal pairs (the bin width turns
           "per GeV" into "per bin")
    """
    g = m0 * np.sqrt(m0 ** 2 + gamma ** 2)
    k = 2 * np.sqrt(2) * m0 * gamma * g / (np.pi * np.sqrt(m0 ** 2 + g))
    return n_pairs * bin_width * k / ((m ** 2 - m0 ** 2) ** 2 + (m0 * gamma) ** 2)


def lorentzian(m, n_pairs, m0, gamma, bin_width):
    """Non-relativistic limit of breit_wigner (unit area over all m), for comparison only."""
    return n_pairs * bin_width * (gamma / (2 * np.pi)) / ((m - m0) ** 2 + (gamma / 2) ** 2)


# =========================================================================== step 5: the fit
def fit_resonance(mass: np.ndarray, key: str, signal: tuple | None = None, peak: tuple | None = None,
                  bin_width: float | None = None, shape=None) -> dict:
    """Two-step chi-square fit of one peak:  exponential background, then Breit-Wigner.

    `signal`, `peak`, `bin_width` override the choices in FITS (systematic study).
    `shape` is the peak function: the relativistic Breit-Wigner of the paper, or its
    non-relativistic limit `lorentzian`, used only to show how much the choice matters.
    """
    shape = shape or breit_wigner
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

    # ---- step (ii): Breit-Wigner + the fixed background, fitted in the peak region.
    # Free parameters: N, m0, Gamma.
    def full_model(m, n_pairs, m0, gamma):
        return bkg_model(m, *p_bkg) + shape(m, n_pairs, m0, gamma, width)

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

    # ---- uncertainties. A Breit-Wigner is only an approximation of the true
    # peak shape, so chi2/dof is often above 1: the points scatter around the
    # curve by more than their error bars. The parameter uncertainties from
    # the fit are therefore multiplied by sqrt(chi2/dof), which makes them
    # reflect the scatter that is actually observed (never reduced below 1).
    scale = max(1.0, np.sqrt(chi2 / dof))
    err = np.sqrt(np.diag(cov)) * scale

    names = ["N", "m0", "gamma"]
    value = dict(zip(names, par), a=p_bkg[0], b=p_bkg[1])
    error = dict(zip(names, err), a=np.sqrt(cov_bkg[0, 0]), b=np.sqrt(cov_bkg[1, 1]))

    # ---- number of signal pairs, counted: pairs minus background in the signal region.
    # Unlike the area N of the Breit-Wigner it does not include tails that are not in the data.
    in_signal = ~in_sidebands
    grad = np.array([np.sum(bkg_fixed[in_signal]) / p_bkg[0],
                     np.sum(-(centres - m_ref)[in_signal] * bkg_fixed[in_signal])])
    excess = float(np.sum((counts - bkg_fixed)[in_signal]))
    excess_err = float(np.sqrt(counts[in_signal].sum() + grad @ cov_bkg @ grad))

    return dict(key=key, edges=edges, centres=centres, counts=counts, errors=errors, bin=width,
                signal=(sig_lo, sig_hi), peak=(peak_lo, peak_hi), in_peak=in_peak,
                value=value, error=error, chi2=chi2, dof=dof, scale=float(scale),
                chi2_side=chi2_side, dof_side=int(in_sidebands.sum()) - 2,
                excess=excess, excess_err=excess_err,
                total=lambda m: full_model(m, *par), bkg=lambda m: bkg_model(m, *p_bkg))


def fit_all_levels(pairs: dict[str, np.ndarray]) -> dict[str, dict[str, dict]]:
    """The same fit for the three peaks and the three identification levels."""
    fits = {level: {key: fit_resonance(select(pairs, level), key) for key in FITS} for level in LEVELS}
    for level in LEVELS:
        for f in fits[level].values():
            f["joint"] = joint_fit(f)
            f["significance"] = f["joint"]["significance"]
    return fits


# =========================================================================== step 7: systematic uncertainties
def systematics(mass: np.ndarray, key: str, nominal: dict, other_shape: dict) -> dict[str, dict[str, float]]:
    """How much do the fitted mass and width move when we change a choice we made?

    Four choices, each varied on its own:
      background  different sidebands (the background is fitted to other bins)
      range       narrower and wider region for the Breit-Wigner fit (largest shift)
      binning     bins half as wide and twice as wide (largest shift)
      lineshape   a fit with a Crystal Ball resolution function (other_shape) instead of the Breit-Wigner
    The systematic uncertainty is the quadratic sum of the four shifts.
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
        shifts["lineshape"] = abs(other_shape[quantity] - nominal["value"][quantity])
        shifts["total"] = float(np.sqrt(sum(v ** 2 for v in shifts.values())))
        out[quantity] = shifts
    return out


# =========================================================================== steps 6 and 8: fits with a resolution function
CB_POWER = 10                        # power of the Crystal Ball tail (varied from 5 to 20)
BARREL_ETA, ENDCAP_ETA = 1.37, 1.52  # barrel of the calorimeter below, end-caps above this |eta|
PSI2S_RATIO = 3.6861 / 3.0969        # m(psi(2S)) / m(J/psi), world averages
# Region of the fits with a resolution function. It contains the low-mass tail, which decides the tail
# parameter alpha, and for the J/psi it ends below the psi(2S). The alternatives are for the systematics.
SHAPE_REGION = {"Jpsi": (2.6, 3.4), "Upsilon": (8.3, 11.0), "Z": (80.0, 100.0)}
Z_ALT_REGIONS = [(84.0, 96.0), (72.0, 108.0)]


def fit_on_background(f: dict, peak, start, lower, upper, region: tuple):
    """Step (ii) for any peak shape: the background is the curve found from the sidebands in step (i),
    and only the parameters of the peak are fitted, to the bins inside `region` (Poisson likelihood).
    peak(c, q) is the number of pairs per bin at the masses c."""
    c, n = f["centres"], f["counts"]
    s = (c > region[0]) & (c < region[1])
    par, err, dev = likelihood_fit(n[s], lambda q: f["bkg"](c[s]) + peak(c[s], q), start, lower, upper)
    return dict(par=par, err=err, chi2=dev, dof=int(s.sum()) - len(par), region=region,
                curve=f["bkg"](c) + peak(c, par))


def crystal_ball(x, sigma, alpha, power=CB_POWER):
    """Resolution function: a Gaussian with a power-law tail below x = -alpha sigma.
    The tail describes electrons that lost energy by radiation. Not normalised."""
    z = x / sigma
    top = (power / alpha) ** power * np.exp(-alpha ** 2 / 2)
    return np.where(z > -alpha, np.exp(-z ** 2 / 2), top * np.maximum(power / alpha - alpha - z, 1e-3) ** -power)


def z_resolution_fit(f: dict, gamma: float | None = None, power: float = CB_POWER, region: tuple | None = None,
                     free_background: bool = False) -> dict:
    """Z: Breit-Wigner of natural width convolved with a Crystal Ball, on the fixed background.
    par = mass, sigma, alpha, number of pairs (, natural width). gamma = None leaves the natural width free as well.
    free_background = True is a cross-check: it fits the background again, together with the peak, in the whole window."""
    step = 0.05
    x = np.arange(-40, 40 + step / 2, step)
    t = np.arange(20, 180, step)

    def shape(q):
        kernel = crystal_ball(x, q[1], q[2], power)
        return np.convolve(breit_wigner(t, 1.0, q[0], gamma if gamma else q[4], 1.0), kernel / kernel.sum(), "same")
    start, lo, hi = [90.5, 1.9, 0.8, 2e4], [85, 0.3, 0.2, 0], [95, 6, 5, 1e6]
    if not gamma:
        start, lo, hi = start + [2.5], lo + [0.1], hi + [8]
    if free_background:
        c, v = f["centres"], f["value"]
        par, err, dev = likelihood_fit(f["counts"], lambda q: background(c, q[-2], q[-1], 90.0) + q[3] * f["bin"] * np.interp(c, t, shape(q)),
                                       start + [v["a"], v["b"]], lo + [0, -1], hi + [1e3, 1])
        r = (c > f["signal"][0]) & (c < f["signal"][1])
        tail = f["counts"] - background(c, par[-2], par[-1], 90.0)      # pairs of the Z peak in the sidebands
        sides = [c < f["signal"][0], c > f["signal"][1]]
        return dict(m0=float(par[0]), err=err, chi2=dev, dof=len(c) - len(par),
                    tail=[100 * float(tail[k].sum() / f["counts"][k].sum()) for k in sides],
                    change=100 * (float((f["counts"] - background(c, par[-2], par[-1], 90.0))[r].sum()) / f["excess"] - 1))
    g = fit_on_background(f, lambda c, q: q[3] * f["bin"] * np.interp(c, t, shape(q)), start, lo, hi,
                          region or SHAPE_REGION["Z"])
    par = g["par"]
    return dict(g, m0=float(par[0]), gamma=fwhm_curve(t, shape(par)),
                resolution=fwhm_curve(x, crystal_ball(x, par[1], par[2], power)))


def z_systematics(mass: np.ndarray, nominal: dict) -> dict[str, float]:
    """Shifts of the Z mass of the fit with resolution when one choice changes: the same choices as in
    systematics(), and in place of the line shape the power of the tail and the natural width."""
    cfg, width = FITS["Z"], lt.RESONANCES["Z"]["width"]
    f = fit_resonance(mass, "Z")
    fits = dict(
        background=[z_resolution_fit(fit_resonance(mass, "Z", signal=cfg["alt_signal"]), width)],
        range=[z_resolution_fit(f, width, region=r) for r in Z_ALT_REGIONS],
        binning=[z_resolution_fit(fit_resonance(mass, "Z", bin_width=k * cfg["bin"]), width) for k in (0.5, 2.0)],
        lineshape=[z_resolution_fit(f, width, k) for k in (5, 20)] + [z_resolution_fit(f)],
    )
    out = {k: max(abs(g["m0"] - nominal["m0"]) for g in v) for k, v in fits.items()}
    out["total"] = float(np.sqrt(sum(v ** 2 for v in out.values())))
    return out


def fwhm_curve(x, y) -> float:
    """Full width at half maximum of a single-peaked curve given on a fine grid."""
    above = x[y >= 0.5 * y.max()]
    return float(above[-1] - above[0])


GRID = np.arange(-8, 8, 0.002)       # fine mass grid for the Crystal Ball of the narrow states [GeV]


def narrow_peak(c, width, m0, sigma, alpha):
    """Pairs per bin of a state with negligible natural width: a Crystal Ball of unit area at m0."""
    y = crystal_ball(GRID, sigma, alpha)
    return width * np.interp(c, GRID + m0, y / (y.sum() * 0.002))


def narrow_fit(f: dict, alpha: float | None = None, region: tuple | None = None) -> dict:
    """J/psi or Upsilon: one Crystal Ball on the fixed background. par = number of pairs, mass, sigma (, alpha).
    The start of the tail, alpha, can be fixed."""
    v, w = f["value"], f["bin"]
    lo, hi = f["peak"]
    g = fit_on_background(f, lambda c, q: q[0] * narrow_peak(c, w, q[1], q[2], alpha if alpha else q[3]),
                          [v["N"], v["m0"], v["gamma"] / 2.35] + ([] if alpha else [1.0]),
                          [0, lo, 0.01] + ([] if alpha else [0.2]), [1e6, hi, 2.0] + ([] if alpha else [5.0]),
                          region or SHAPE_REGION[f["key"]])
    a = alpha if alpha else g["par"][3]
    return dict(g, m0=float(g["par"][1]), alpha=float(a), gamma=fwhm_curve(GRID, crystal_ball(GRID, g["par"][2], a)))


def excess_change_joint(f: dict, peak, start, lower, upper) -> float:
    """Check: the background fitted again, together with the peak, in the whole window. Change of the counted
    number of signal pairs [%]. The model is the same as in fit_on_background."""
    c, n, v = f["centres"], f["counts"], f["value"]
    m_ref = 0.5 * (f["edges"][0] + f["edges"][-1])
    par, _, _ = likelihood_fit(n, lambda q: background(c, q[0], q[1], m_ref) + peak(c, q[2:]), [v["a"], v["b"], *start],
                               [0, -5, *lower], [1e5, 5, *upper])
    r = (c > f["signal"][0]) & (c < f["signal"][1])
    return 100 * (float((n - background(c, par[0], par[1], m_ref))[r].sum()) / f["excess"] - 1)


def psi2s_test(f: dict, shape: str) -> dict:
    """Significance and yield of a psi(2S) at the known mass ratio, with the same relative width as the
    J/psi, when both peaks are Breit-Wigners ("bw") or Crystal Balls ("cb"). The background is the fixed one,
    and the fit covers the whole signal region, 2.6-3.9 GeV. A third fit also leaves the mass of the second peak free."""
    width, v = f["bin"], f["value"]

    def peak(c, m0, q):
        rel = m0 / 3.0969
        if shape == "bw":
            return breit_wigner(c, 1.0, m0, q[0] * rel, width)
        return narrow_peak(c, width, m0, q[0] * rel, q[1])
    p0, lo, hi = ([v["gamma"]], [0.01], [1.0]) if shape == "bw" else ([0.09, 1.0], [0.02, 0.2], [0.4, 5.0])
    base, blo, bhi = [v["N"], v["m0"]], [0, 2.9], [1e6, 3.3]

    def one(c, q):
        return q[0] * peak(c, q[1], q[2:])

    def two(c, q):
        return one(c, q[:-1]) + q[-1] * peak(c, q[1] * PSI2S_RATIO, q[2:-1])

    def free(c, q):
        return one(c, q[:-2]) + q[-2] * peak(c, q[-1], q[2:-2])
    a = fit_on_background(f, one, base + p0, blo + lo, bhi + hi, f["signal"])
    b = fit_on_background(f, two, base + p0 + [30.0], blo + lo + [0], bhi + hi + [1e5], f["signal"])
    d = min((fit_on_background(f, free, base + p0 + [80.0, m], blo + lo + [0, 3.4], bhi + hi + [1e5, 3.9], f["signal"])
             for m in (3.56, 3.68)), key=lambda g: g["chi2"])
    return dict(sigma=q0_to_sigma(a["chi2"] - b["chi2"], 1), n=float(b["par"][-1]), err=float(b["err"][-1]),
                p_one=lt.fit_pvalue(a["chi2"], a["dof"]), p_two=lt.fit_pvalue(b["chi2"], b["dof"]),
                expected=float(b["par"][1] * PSI2S_RATIO), mass=float(d["par"][-1]), mass_err=float(d["err"][-1]))


def upsilon_test(f: dict, rel: float, alpha: float, curved: bool = False) -> dict:
    """One Upsilon state, or three at the known spacings, each a Crystal Ball of FIXED relative width
    `rel` (the resolution). Is one state enough? The two extra yields give two degrees of freedom.
    The background is the fixed one. As a check, curved = True fits it again together with the peaks, in the
    whole window, and lets its logarithm bend: the most freedom that the background can have."""
    c, w, v = f["centres"], f["bin"], f["value"]
    m_ref = 0.5 * (f["edges"][0] + f["edges"][-1])

    def states(c, q):                                  # q = m(1S), yields of 1, 2 or 3 states
        return sum(y * narrow_peak(c, w, q[0] + d, rel * (q[0] + d), alpha) for y, d in zip(q[1:], (0.0,) + UPSILON_SPACING))

    def fit(start, lo, hi):
        if not curved:
            return fit_on_background(f, states, start, lo, hi, SHAPE_REGION["Upsilon"])
        par, err, dev = likelihood_fit(f["counts"], lambda q: background(c, q[0], q[1], m_ref) * np.exp(q[2] * (c - m_ref) ** 2)
                                       + states(c, q[3:]), [v["a"], v["b"], 0.0] + start, [0, -5, -0.3] + lo, [1e5, 5, 0.3] + hi)
        return dict(par=par[3:], err=err[3:], chi2=dev, dof=len(c) - len(par), curve=None)
    one = min((fit([m, v["N"]], [8.5, 0], [11, 1e5]) for m in (9.4, 9.7)), key=lambda g: g["chi2"])
    three = fit([9.4, 300, 100, 100], [8.5, 0, 0, 0], [10.5, 1e5, 1e5, 1e5])
    return dict(p_one=lt.fit_pvalue(one["chi2"], one["dof"]), p_three=lt.fit_pvalue(three["chi2"], three["dof"]),
                chi2_three=three["chi2"], curve_one=one["curve"], curve_three=three["curve"],
                sigma=q0_to_sigma(one["chi2"] - three["chi2"], 2), m1=float(three["par"][0]), m1_err=float(three["err"][0]),
                yields=[float(x) for x in three["par"][1:]], yield_err=[float(x) for x in three["err"][1:]])


def upsilon_ratio_fit(f: dict, rel: float, alpha: float, ratio: tuple | None) -> dict:
    """The Upsilon(1S) mass when the yields of the 1S, 2S and 3S states have a fixed ratio, or, for
    ratio = None, a fit with only two states and free yields. The background is the fixed one."""
    w = f["bin"]

    def peak(c, q):
        yields = [q[1] * r for r in ratio] if ratio else q[1:]
        return sum(y * narrow_peak(c, w, q[0] + d, rel * (q[0] + d), alpha) for y, d in zip(yields, (0.0,) + UPSILON_SPACING))
    extra = [] if ratio else [150.0]
    g = fit_on_background(f, peak, [9.4, 300] + extra, [8.5, 0] + [0] * len(extra), [10.5, 1e5] + [1e5] * len(extra),
                          SHAPE_REGION["Upsilon"])
    return dict(m1=float(g["par"][0]), p=lt.fit_pvalue(g["chi2"], g["dof"]), chi2=g["chi2"])


def jpsi_fixed_resolution(f: dict, alpha: float) -> dict:
    """J/psi mass from few pairs: a Crystal Ball of fixed width sigma/m = 4.5% (3.5-5.5% tried), between the
    values of all pairs and of the end-caps. The largest shift is part of the uncertainty."""
    def fit(rel):
        return fit_on_background(f, lambda c, q: q[0] * narrow_peak(c, f["bin"], q[1], rel * q[1], alpha),
                                 [50, 3.15], [0, 2.8], [1e5, 3.5], SHAPE_REGION["Jpsi"])
    g = fit(0.045)
    shift = max(abs(fit(r)["par"][1] - g["par"][1]) for r in (0.035, 0.055))
    return dict(m=float(g["par"][1]), err=float(np.hypot(g["err"][1], shift)), rel=0.045, alpha=alpha, n=float(g["par"][0]),
                p=lt.fit_pvalue(g["chi2"], g["dof"]))


ETA_BINS = (0.0, 0.4, 0.7, 1.0, 1.37, 1.52, 1.8, 2.1, 2.5)      # |eta| of the electron further from the centre


def continuum_shape(el, pairs) -> dict[str, tuple]:
    """Tight pairs per GeV in the mass ranges CONTINUUM (opposite charge, same charge). The log also gets the larger pT of
    the two electrons at 12-60 GeV, where the thresholds of a trigger would show as steps."""
    os, ss = select(pairs, "Tight"), select(pairs, "Tight", False)
    out = {k: tuple(float(((m > a) & (m < b)).sum() / (b - a)) for m in (os, ss)) for k, (a, b) in CONTINUUM.items()}
    keep = (pairs["level"] >= 3) & (pairs["mass"] > 12) & (pairs["mass"] < 60)
    edges = np.arange(8, 42, 2)
    top = np.histogram(np.maximum(el["pt"][pairs["i"]], el["pt"][pairs["j"]])[keep], edges)[0]
    log(f"[9] Tight pairs per GeV (opposite, same charge): {out}")
    log("[9] larger pT at 12-60 GeV: " + ", ".join(f"{a}-{a + 2} GeV: {n}" for a, n in zip(edges, top)))
    return out


def eta_scan(el, pairs) -> list[dict]:
    """The Z mass (fit with resolution, Tight) in bins of |eta| of the electron with the larger |eta|."""
    eta = np.maximum(np.abs(el["eta"])[pairs["i"]], np.abs(el["eta"])[pairs["j"]])
    tight = (pairs["level"] >= 3) & pairs["opposite"]
    out = []
    for lo, hi in zip(ETA_BINS, ETA_BINS[1:]):
        g = z_resolution_fit(fit_resonance(pairs["mass"][tight & (eta >= lo) & (eta < hi)], "Z"), lt.RESONANCES["Z"]["width"])
        out.append(dict(lo=lo, hi=hi, m=g["m0"], err=float(g["err"][0]), p=lt.fit_pvalue(g["chi2"], g["dof"])))
    return out


def plot_eta(scan: list[dict]) -> None:
    """Shift of the Z mass against |eta|, with the regions of the calorimeter."""
    C = lt.COLORS
    fig, ax = plt.subplots(figsize=(3.4, 2.5), layout="constrained")
    ax.axvspan(BARREL_ETA, ENDCAP_ETA, color=C["grey"], alpha=0.2, lw=0)
    ax.axhline(0, color=C["ref"], lw=0.6)
    ref = compare_mass("Z")
    ax.errorbar([0.5 * (g["lo"] + g["hi"]) for g in scan], [100 * (g["m"] / ref - 1) for g in scan],
                xerr=[0.5 * (g["hi"] - g["lo"]) for g in scan], yerr=[100 * g["err"] / ref for g in scan],
                fmt="o", ms=3, lw=0.9, color=C["data"])
    for x, name in ((0.685, "barrel"), (0.5 * (BARREL_ETA + ENDCAP_ETA), "transition"), (2.01, "end-caps")):
        ax.text(x, 1.02, name, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7)
    ax.set_xlim(0, 2.5)
    ax.set_xlabel(r"larger $|\eta|$ of the two electrons")
    ax.set_ylabel(r"$m_Z$ relative to the world average [%]")
    ax.set_title(r"$Z$ mass vs. $|\eta|$ of the electrons", pad=14)      # above the names of the regions
    lt.save_figure(fig, "z_mass_eta")


def region_split(el, pairs, alpha: float) -> dict:
    """The J/psi and Z masses (Crystal Ball fits, Tight) when both electrons are in the barrel of the
    calorimeter, when both are in the end-caps, when there is one in each (Z only, there are too few
    J/psi), and (for the J/psi with a fixed resolution) when at least one electron is in the transition region between them. The Upsilon test is repeated in the barrel."""
    eta_i, eta_j = np.abs(el["eta"])[pairs["i"]], np.abs(el["eta"])[pairs["j"]]
    barrel = (eta_i < BARREL_ETA) & (eta_j < BARREL_ETA)
    endcap = (eta_i > ENDCAP_ETA) & (eta_j > ENDCAP_ETA)
    mixed = ~barrel & ~endcap & ~((eta_i > BARREL_ETA) & (eta_i < ENDCAP_ETA)) & ~((eta_j > BARREL_ETA) & (eta_j < ENDCAP_ETA))
    crack = (((eta_i > BARREL_ETA) & (eta_i < ENDCAP_ETA)) | ((eta_j > BARREL_ETA) & (eta_j < ENDCAP_ETA)))
    tight = (pairs["level"] >= 3) & pairs["opposite"]
    out = {}
    for name, keep in (("Barrel", tight & barrel), ("Mixed", tight & mixed), ("Endcap", tight & endcap),
                       ("Crack", tight & crack)):
        mass = pairs["mass"][keep]
        z = z_resolution_fit(fit_resonance(mass, "Z"), lt.RESONANCES["Z"]["width"])
        peaks = dict(Z=dict(m=z["m0"], err=float(z["err"][0]), rel=float(z["par"][1]) / z["m0"], alpha=float(z["par"][2]),
                            n=float(z["par"][3]), p=lt.fit_pvalue(z["chi2"], z["dof"])))
        if name in ("Barrel", "Endcap"):
            j = narrow_fit(fit_resonance(mass, "Jpsi"))
            peaks["Jpsi"] = dict(m=j["m0"], err=float(j["err"][1]), rel=float(j["par"][2]) / j["m0"], alpha=j["alpha"],
                                 n=float(j["par"][0]), p=lt.fit_pvalue(j["chi2"], j["dof"]))
        if name == "Endcap":        # how strongly a low-mass tail like that of the other peaks is disfavoured
            peaks["Jpsi"]["tail_sigma"] = float(np.sqrt(narrow_fit(fit_resonance(mass, "Jpsi"), alpha)["chi2"] - j["chi2"]))
        if name == "Crack":
            peaks["Jpsi"] = jpsi_fixed_resolution(fit_resonance(mass, "Jpsi"), alpha)
        if name == "Barrel":
            peaks["ups_low"] = upsilon_test(fit_resonance(mass, "Upsilon"), 0.04, 0.5)      # least favourable case
            fixed = narrow_fit(fit_resonance(mass, "Jpsi"), alpha)
            peaks["Jpsi"]["m_tail"] = fixed["m0"]
            peaks["ups"] = upsilon_test(fit_resonance(mass, "Upsilon"), peaks["Jpsi"]["rel"], alpha)
        out[name] = peaks
    return out


def design_resolution(el, pairs) -> dict[str, float]:
    """Relative FWHM of the pair mass [%] expected from the design resolution of the calorimeter,
    sigma_E/E = 10%/sqrt(E) + 0.7% (in quadrature), for the Tight pairs in each peak region."""
    e = el["pt"] * np.cosh(el["eta"])
    rel2 = 0.10 ** 2 / e + 0.007 ** 2
    rel_m = 0.5 * np.sqrt(rel2[pairs["i"]] + rel2[pairs["j"]])
    out = {}
    for key, cfg in FITS.items():
        keep = ((pairs["level"] >= 3) & pairs["opposite"]
                & (pairs["mass"] > cfg["peak"][0]) & (pairs["mass"] < cfg["peak"][1]))
        out[key] = 100 * 2.3548 * float(np.median(rel_m[keep]))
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
                label=f"{level}, opposite charge (" + f"{len(m):,}".replace(",", " ") + " pairs)")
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


def plot_fits(fits: dict[str, dict], level: str, curves: dict | None = None) -> None:
    """The three fits of one identification level. `curves`: the fits with a resolution function, drawn
    as well, with the residuals of both kinds of fit underneath."""
    C = lt.COLORS
    if curves:
        fig, (axes, low) = plt.subplots(2, 3, figsize=(7.2, 4.5), height_ratios=[2.6, 1], sharex="col", layout="constrained")
    else:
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
        # solid where the Breit-Wigner was fitted, dotted where the curve is only extrapolated
        ax.plot(xx, f["total"](xx), color=C["fit"], ls=":", lw=1.0)
        ax.plot(xx[inside], f["total"](xx[inside]), color=C["fit"], label="Breit–Wigner + background")
        if curves:
            c, r = f["centres"], (f["centres"] > SHAPE_REGION[key][0]) & (f["centres"] < SHAPE_REGION[key][1])
            ax.plot(c[r], curves[key][r], color=C["second"], ls="-.", lw=1.3, zorder=6, label="with resolution")
            if key == "Upsilon":
                ax.plot(c[r], curves["one"][r], color="#8a3fa0", ls=(0, (5, 1.5)), lw=1.0, zorder=5)
                axes[0].plot([], [], color="#8a3fa0", ls=(0, (5, 1.5)), lw=1.0, label=r"one $\Upsilon$ state, (b)")
            s, rax = f["in_peak"], low[col]
            rax.axhline(0, color=C["grey"], lw=0.6)
            rax.plot(c[r], ((f["counts"] - curves[key]) / np.sqrt(curves[key]))[r], "o", ms=1.6, color=C["second"])
            rax.plot(f["centres"][s], ((f["counts"] - f["total"](f["centres"])) / f["errors"])[s], "s", ms=1.8,
                     mfc="none", mew=0.6, color=C["fit"])
            rax.set_xlim(lo, hi)
            rax.set_xlabel(r"$m_{ee}$ [GeV]")
            if col == 0:
                rax.set_ylabel(r"residual [$\sigma$]")
        ax.set_title(f"({'abc'[col]}) {TEX_LABEL[key]} window, {level}", math_fontfamily="stix")
        unit = f"{f['bin'] * 1e3:.0f} MeV" if f["bin"] < 0.5 else f"{f['bin']:.1f} GeV"
        ax.set_ylabel(f"pairs / {unit}", labelpad=4)
        if not curves:
            ax.set_xlabel(r"$m_{ee}$ [GeV]")
        ax.set_xlim(lo, hi)
        if key == "Z" and curves:        # logarithmic, to show the tails
            ax.set_yscale("log")
            ax.set_ylim(5, 3000)
        elif level != "Loose" or key == "Z":
            ax.set_ylim(0, None)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3 if curves else len(labels), fontsize=7)
    lt.save_figure(fig, f"atlas_fits_{level.lower()}")


# =========================================================================== step 9: numbers for the paper
def write_results(el, pairs, fits, syst, extra) -> None:
    """Macros for the text (Tight selection) and the rows of the results table."""
    tex = lt.TexMacros("Part 2 (ATLAS dielectrons): numbers quoted in the paper.\n"
                       "Written by code/part2_dielectron_analysis.py")
    tex.add("AtlasEvents", lt.fmt_int(len(el["n_per_event"])), "collision events in the file")
    tex.add("AtlasElectrons", lt.fmt_int(len(el["pt"])), "electron candidates (all pass Loose)")
    tex.add("AtlasElMedium", lt.fmt_int(int(np.sum(el["level"] >= 2))), "electrons passing Medium")
    tex.add("AtlasElTight", lt.fmt_int(int(np.sum(el["level"] >= 3))), "electrons passing Tight")
    tex.add("AtlasMaxEl", int(el["n_per_event"].max()), "largest number of electrons in one event")
    for level in LEVELS:
        tex.add(f"AtlasPairs{level}", lt.fmt_int(len(select(pairs, level))), f"opposite-charge pairs, {level}")
    tex.add("AtlasSameTight", len(select(pairs, "Tight", opposite=False)), "same-charge pairs, Tight")
    tex.add("AtlasPairsRatio", lt.fmt(len(select(pairs, "Loose")) / len(select(pairs, "Tight"))),
            "opposite-charge pairs, Loose / Tight")
    tex.add("ZKeepTight", lt.fmt(100 * fits["Tight"]["Z"]["excess"] / fits["Loose"]["Z"]["excess"]),
            "Z signal pairs kept from Loose to Tight [%]")

    for key, f in fits[MAIN_LEVEL].items():
        name, ref, cfg = MACRO_NAME[key], lt.RESONANCES[key], FITS[key]
        v, e, s = f["value"], f["error"], syst[key]["m0"]
        # ONE uncertainty per result: statistical (bin counts, through the fit)
        # and systematic (fit choices) are independent, so they add in quadrature.
        m_tot = float(np.hypot(e["m0"], s["total"]))
        m_s, mt_s = lt.fmt_pm(v["m0"], m_tot, 2 if key == "Z" else None)
        d = len(m_s.split(".")[1]) if "." in m_s else 0
        tex.add(name + "Mass", m_s, f"{key} fitted mass [GeV], {MAIN_LEVEL}")
        tex.add(name + "MassErr", mt_s, "total uncertainty = sqrt(stat^2 + sys^2) [GeV]")
        tex.add(name + "MassStat", lt.fmt(e["m0"], d), "  of which statistical [GeV]")
        tex.add(name + "MassSys", lt.fmt(s["total"], d), "  of which systematic [GeV]")
        tex.add(name + "SysBkg", lt.fmt(s["background"], d), "    sidebands [GeV]")
        tex.add(name + "SysRange", lt.fmt(s["range"], d), "    fit range [GeV]")
        tex.add(name + "SysBin", lt.fmt(s["binning"], d), "    binning [GeV]")
        tex.add(name + "SysShape", lt.fmt(s["lineshape"], max(d, 2)), "    line shape [GeV]")
        g_tot = float(np.hypot(e["gamma"], syst[key]["gamma"]["total"]))
        g_s, gt_s = lt.fmt_pm(v["gamma"], g_tot)
        tex.add(name + "Gamma", g_s, "fitted Breit-Wigner width (FWHM) [GeV]")
        tex.add(name + "GammaErr", gt_s, "total uncertainty [GeV]")
        tex.add(name + "GammaRel", lt.fmt(100 * v["gamma"] / v["m0"], 1), "Gamma / m [%]")
        tex.add(name + "GammaRelPm", "{}\\pm{}".format(*lt.fmt_pm(100 * v["gamma"] / v["m0"], 100 * g_tot / v["m0"])),
                "with its uncertainty (math mode)")
        n_s, ne_s = lt.fmt_pm(f["excess"], f["excess_err"])
        tex.add(name + "Nsig", n_s, "signal pairs (counted: pairs minus background in the signal region)")
        tex.add(name + "NsigErr", ne_s, "its uncertainty")
        tex.add(name + "Area", lt.fmt(v["N"]), "area of the Breit-Wigner")
        tex.add(name + "JointP", lt.fmt_pvalue(lt.fit_pvalue(f["joint"]["chi2"], f["joint"]["dof"])),
                "p-value of the joint fit of the whole window")
        tex.add(name + "Design", lt.fmt(extra["design"][key], 1), "design relative FWHM [%]")
        tex.add(name + "Signif", fmt_signif(f["significance"]), "local significance [sigma]")
        for level in ("Loose", "Medium"):
            g = fits[level][key]
            tex.add(name + "Signif" + level, fmt_signif(g["significance"]), f"local significance, {level}")
        tex.add(name + "Chi", lt.fmt(f["chi2"], 1), "chi2 of the Breit-Wigner fit")
        tex.add(name + "Dof", f["dof"], "degrees of freedom")
        tex.add(name + "ChiNu", fmt_chinu(f["chi2"], f["dof"]), "chi2 / dof of the Breit-Wigner fit")
        tex.add(name + "P", lt.fmt_pvalue(lt.fit_pvalue(f["chi2"], f["dof"])), "p-value of the Breit-Wigner fit (math mode)")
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
        world = compare_mass(key)
        diff = v["m0"] - world
        tex.add(name + "DiffPDG", lt.fmt(100 * diff / world, 1), "(m_fit - m_PDG)/m_PDG [%]")
        tex.add(name + "DiffGeV", lt.fmt(diff, d), "m_fit - m_PDG [GeV]")
        tex.add(name + "DiffSigma", lt.fmt(abs(diff) / np.hypot(m_tot, ref["mass_err"]), 1),
                "n_sigma = |m_fit - m_PDG| / sqrt(sigma_m^2 + sigma_PDG^2)")
        pdg_d = lt.decimals_for(ref["mass_err"], 1)
        tex.add(name + "PDG", lt.fmt(world, pdg_d), "world-average mass [GeV] (PDG 2024; Z: constant width)")
        tex.add(name + "PDGErr", lt.fmt(ref["mass_err"], pdg_d), "its uncertainty [GeV]")
        # the regions, so that the text quotes exactly what the code used
        gd = 1 if key == "Jpsi" else (1 if key == "Upsilon" else 0)
        for tag, (a, b) in (("Win", cfg["window"]), ("Sig", cfg["signal"]), ("Peak", cfg["peak"])):
            dd = 2 if (key == "Jpsi" and tag == "Peak") else gd
            tex.add(name + tag + "Lo", lt.fmt(a, dd), f"{tag} region, lower edge [GeV]")
            tex.add(name + tag + "Hi", lt.fmt(b, dd), f"{tag} region, upper edge [GeV]")
        tex.add(name + "Bin", lt.fmt(cfg["bin"] * 1e3), "bin width [MeV]")

    # ---- extra checks
    for key in FITS:
        shift, chinu = extra[f"lor_{key}"]
        tex.add(MACRO_NAME[key] + "LorShift", lt.fmt(abs(shift)),
                "decrease of the mass with a non-relativistic Lorentzian [MeV]")
        tex.add(MACRO_NAME[key] + "LorChiNu", lt.fmt(chinu, 2), "chi2 / dof with a non-relativistic Lorentzian")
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
    for level in ("Tight", "Medium"):
        for shape in ("bw", "cb"):
            g = extra[f"psi_{level}_{shape}"]
            tag = "Psi" + level + shape.capitalize()
            tex.add(tag, lt.fmt(g["sigma"], 1), f"psi(2S) significance, {level}, {shape}")
            tex.add(tag + "N", f"{lt.fmt(g['n'])}\\pm{lt.fmt(g['err'])}", "its number of pairs (math mode)")
            tex.add(tag + "PWithout", lt.fmt_pvalue(g["p_one"]), "p-value of the fit without a psi(2S)")
            tex.add(tag + "PWith", lt.fmt_pvalue(g["p_two"]), "p-value of the fit with a psi(2S)")
    g = extra["psi_Tight_cb"]
    tex.add("PsiFreeMass", f"{lt.fmt(g['mass'], 2)}\\pm{lt.fmt(g['mass_err'], 2)}", "mass of the second peak when free [GeV] (math mode)")
    tex.add("PsiExpectedMass", lt.fmt(g["expected"], 2), "expected from the fitted J/psi mass and the known ratio [GeV]")
    tex.add("JpsiCbMass", f"{lt.fmt(extra['jpsi_cb']['m0'], 3)}\\pm{lt.fmt(extra['jpsi_cb']['err'][1], 3)}", "J/psi mass, Crystal Ball fit [GeV] (math mode)")
    tex.add("UpsRelMid", lt.fmt(100 * extra["ups_rel"]["Mid"], 1), "sigma/m at the Upsilon, between J/psi and Z [%]")
    tex.add("UpsRelJpsi", lt.fmt(100 * extra["ups_rel"]["Jpsi"], 1), "sigma/m of the J/psi [%]")
    tex.add("UpsRelZ", lt.fmt(100 * extra["zres"]["par"][1] / extra["zres"]["m0"], 1), "sigma/m of the Z [%]")
    tex.add("UpsRelOne", lt.fmt(100 * extra["ups_rel"]["one"], 1), "sigma/m that a single Upsilon state would need [%]")
    for name in ("Mid", "Jpsi"):
        g = extra[f"ups_{name}"]
        tex.add(f"Ups{name}POne", lt.fmt_pvalue(g["p_one"]), f"p-value of one Upsilon state, resolution {name}")
        tex.add(f"Ups{name}PThree", lt.fmt_pvalue(g["p_three"]), "p-value of three states")
        tex.add(f"Ups{name}Sigma", lt.fmt(g["sigma"], 1), "preference for three states [sigma]")
    g = extra["ups_Mid"]
    for k, name in enumerate(("One", "Two", "Three")):
        tex.add(f"UpsYield{name}", f"{lt.fmt(g['yields'][k])}\\pm{lt.fmt(g['yield_err'][k])}", f"pairs in the {k + 1}S state (math mode)")
    # uncertainty: statistical, and the largest shift when an assumption of the fit is changed
    one_err = float(np.hypot(g["m1_err"], max(abs(g["m1"] - x["m1"]) for x in extra["ups_var"].values())))
    zres_err = float(np.hypot(extra["zres"]["err"][0], extra["zres_syst"]["total"]))
    jcb = extra["jpsi_cb"]
    jcb_err = float(np.hypot(jcb["err"][1], max(abs(x["m0"] - jcb["m0"]) for x in extra["jpsi_cb_alt"])))
    tex.add("ZresSysRange", lt.fmt(extra["zres_syst"]["range"], 2), "largest shift of the Z mass with another fit region [GeV]")
    tex.add("ZjointMass", lt.fmt(extra["zjoint"]["m0"], 2), "Z mass when the background is fitted together with the peak [GeV]")
    tex.add("ZjointP", lt.fmt_pvalue(lt.fit_pvalue(extra["zjoint"]["chi2"], extra["zjoint"]["dof"])), "p-value of that fit")
    for tag, v in zip(("Low", "High"), extra["zjoint"]["tail"]):
        tex.add("ZjointTail" + tag, lt.fmt(v), f"pairs above the background of that fit in the {tag.lower()} sideband [%]")
    # rough size of the energy scale: the Z mass in the barrel minus that in the end-caps
    zone = {k: v["Z"] for k, v in extra["split"].items()}
    scale = abs(zone["Barrel"]["m"] - zone["Endcap"]["m"])
    tex.add("ZscaleErr", lt.fmt(scale, 1), "difference of the Z mass between the barrel and the end-caps [GeV]")
    tex.add("ZscaleRel", lt.fmt(100 * scale / compare_mass("Z"), 1), "the same [%]")
    tex.add("ZscaleRatio", lt.fmt(scale / zres_err), "the same / uncertainty of the Z mass")
    tex.add("ZscaleNSigma", lt.fmt(abs(extra["zres"]["m0"] - compare_mass("Z")) / np.hypot(zres_err, scale), 1),
            "Z mass against the world average with that uncertainty [standard deviations]")
    for name in ("Crack", "Endcap"):
        tex.add(f"Z{name}Sigma", lt.fmt(abs(zone["Barrel"]["m"] - zone[name]["m"]) / np.hypot(zone["Barrel"]["err"], zone[name]["err"]), 1),
                f"Z mass, Barrel - {name} [standard deviations]")
    for tag, (a, b) in CONTINUUM.items():
        tex.add("Continuum" + tag, lt.fmt(extra["continuum"][tag][0]), f"opposite-charge Tight pairs per GeV at {a}-{b} GeV")
        tex.add("ContinuumSame" + tag, lt.fmt(extra["continuum"][tag][1]), f"same-charge Tight pairs per GeV at {a}-{b} GeV")
    for key, (a, b) in SHAPE_REGION.items():
        d = 0 if key == "Z" else 1
        tex.add(MACRO_NAME[key] + "ShapeLo", lt.fmt(a, d), "fit with resolution, lower edge [GeV]")
        tex.add(MACRO_NAME[key] + "ShapeHi", lt.fmt(b, d), "fit with resolution, upper edge [GeV]")
    tex.add("ZfreeMassShift", lt.fmt(extra["zfree"]["m0"] - extra["zres"]["m0"], 2), "Z mass shift when the natural width is free [GeV]")
    tex.add("JpsiCbP", lt.fmt_pvalue(lt.fit_pvalue(jcb["chi2"], jcb["dof"])), "p-value of the Crystal Ball fit")
    for name, x in extra["ups_var"].items():
        tex.add(f"UpsVar{name}", lt.fmt(x["sigma"], 1), "preference for three states with that change [sigma]")
    for key, change in extra["nsig_change"].items():
        tex.add(MACRO_NAME[key] + "NsigChange", f"{change:+.0f}", "change of the counted excess with the other sidebands [%]")
        tex.add(MACRO_NAME[key] + "NsigJoint", f"{extra['nsig_joint'][key]:+.0f}", "the same, with a background fitted together with the peak [%]")
    # the masses of the fits with a resolution function against the world averages
    for tag, key, m, e, d in (("UpsOne", "Upsilon", g["m1"], one_err, 2), ("Zres", "Z", extra["zres"]["m0"], zres_err, 2),
                              ("JpsiCb", "Jpsi", extra["jpsi_cb"]["m0"], jcb_err, 3)):
        ref = lt.RESONANCES[key]
        tex.add(tag + "MassPm", f"{lt.fmt(m, d)}\\pm{lt.fmt(e, d)}", f"{key} mass, fit with resolution [GeV] (math mode)")
        tex.add(tag + "Diff", lt.fmt(m - compare_mass(key), d), "minus the world average [GeV]")
        tex.add(tag + "DiffRel", lt.fmt(100 * (m / compare_mass(key) - 1), 1), "relative difference [%]")
        tex.add(tag + "NSigma", lt.fmt(abs(m - compare_mass(key)) / np.hypot(e, ref["mass_err"]), 1), "difference in standard deviations")
    drop = 100 * (1 - extra["split"]["Endcap"]["Jpsi"]["m"] / lt.RESONANCES["Jpsi"]["mass"])
    tex.add("JpsiEndcapDrop", lt.fmt(drop, 1), "how much lower the J/psi is in the end-caps [%]")
    masses = [x["m1"] for x in extra["ups_ratio"]]
    tex.add("UpsRatioLo", lt.fmt(min(masses), 1), "smallest Upsilon(1S) mass for the fixed yield ratios [GeV]")
    tex.add("UpsRatioHi", lt.fmt(max(masses), 1), "largest [GeV]")
    for tag, v in (("Lo", min(x["p"] for x in extra["ups_ratio"])), ("Hi", max(x["p"] for x in extra["ups_ratio"]))):
        tex.add("UpsRatioP" + tag, lt.fmt_pvalue(v), "p-value of those fits, " + ("smallest" if tag == "Lo" else "largest"))
    tex.add("JpsiCbDiffRelAbs", lt.fmt(100 * (1 - jcb["m0"] / lt.RESONANCES["Jpsi"]["mass"]), 1), "J/psi, fit with resolution [%]")
    tex.add("ZresDiffRelAbs", lt.fmt(100 * (1 - extra["zres"]["m0"] / compare_mass("Z")), 1), "Z mass below the world average [%]")
    tex.add("JpsiDiffRelAbs", lt.fmt(100 * (1 - fits[MAIN_LEVEL]["Jpsi"]["value"]["m0"] / lt.RESONANCES["Jpsi"]["mass"]), 1), "J/psi, two-step fit [%]")
    g = extra["split"]["Barrel"]
    tex.add("UpsLowSigma", lt.fmt(g["ups_low"]["sigma"], 1), "barrel pairs, sigma/m = 4% and alpha = 0.5: least favourable case [sigma]")
    tex.add("JpsiBarrelTail", lt.fmt(g["Jpsi"]["m_tail"], 3), "barrel J/psi mass with the tail parameter fixed [GeV]")
    tex.add("JpsiEndcapTail", lt.fmt(extra["split"]["Endcap"]["Jpsi"]["tail_sigma"], 1), "end-cap J/psi: a tail with the usual alpha is disfavoured by [sigma]")
    tex.add("UpsTwoSigma", lt.fmt(q0_to_sigma(extra["ups_two"]["chi2"] - extra["ups_Mid"]["chi2_three"], 1), 1), "preference for three states over two [sigma]")
    tex.add("UpsTwoP", lt.fmt_pvalue(extra["ups_two"]["p"]), "p-value of two Upsilon states")
    g = extra["split"]["Crack"]["Jpsi"]
    tex.add("JpsiCrackN", lt.fmt(round(g["n"], -1)), "J/psi pairs in the transition region")
    ref = lt.RESONANCES["Jpsi"]
    tex.add("JpsiCrackNSigma", lt.fmt((g["m"] - ref["mass"]) / g["err"], 1), "above the world average [standard deviations]")
    tex.add("UpsAlpha", lt.fmt(extra["ups_cb"]["alpha"], 2), "tail parameter used for the Upsilon")
    g = extra["split"]["Barrel"]["ups"]
    tex.add("UpsBarrelSigma", lt.fmt(g["sigma"], 1), "preference for three states, barrel pairs only [sigma]")
    for tag, a, b in (("Low", 4, 8), ("High", 110, 200)):
        count = [np.sum((select(pairs, x) > a) & (select(pairs, x) < b)) for x in ("Loose", "Tight")]
        tex.add("ContinuumDrop" + tag, lt.fmt(float(f"{count[0] / count[1]:.1g}") if tag == "Low" else count[0] / count[1]), f"Loose / Tight pairs at {a}-{b} GeV")
    for name, g in extra["split"].items():
        for key, d in (("Jpsi", 3), ("Z", 2)):
            if key not in g:
                continue
            m, e = g[key]["m"], g[key]["err"]
            tex.add(f"{key}{name}Res", lt.fmt(100 * g[key]["rel"], 1), f"sigma/m, {key}, {name} pairs [%]")
            tex.add(f"{key}{name}P", lt.fmt_pvalue(g[key]["p"]), "p-value of the fit")
            ref = compare_mass(key)
            tex.add(f"{key}{name}", f"{lt.fmt(m, d)}\\pm{lt.fmt(e, d)}", f"{key} mass, {name} pairs [GeV] (math mode)")
            tex.add(f"{key}{name}Diff", f"{lt.fmt(100 * (m / ref - 1), 1)}\\pm{lt.fmt(100 * e / ref, 1)}", "relative to the world average [%] (math mode)")
    scan = {x["lo"]: 100 * (x["m"] / compare_mass("Z") - 1) for x in extra["eta"]}
    for tag, pick in (("Barrel", [v for k, v in scan.items() if k < BARREL_ETA]), ("Crack", [scan[BARREL_ETA]]),
                      ("Endcap", [v for k, v in scan.items() if k >= ENDCAP_ETA])):
        tex.add(f"EtaShift{tag}Lo", lt.fmt(min(-v for v in pick), 1), f"Z mass below the world average, eta bins, {tag}: smallest [%]")
        tex.add(f"EtaShift{tag}Hi", lt.fmt(max(-v for v in pick), 1), "largest [%]")
    lj = fits["Loose"]["Jpsi"]
    tex.add("JpsiExcessLoose", lt.fmt(lj["excess"]), "counted J/psi excess, Loose")
    tex.add("JpsiExcessLooseErr", lt.fmt(lj["excess_err"]), "its uncertainty")
    g, free = extra["zres"], extra["zfree"]
    tex.add("ZresMass", lt.fmt(g["par"][0], 2), "Z mass, fit with resolution [GeV]")
    tex.add("ZresDiffPDG", lt.fmt(100 * (g["par"][0] / compare_mass("Z") - 1), 1), "relative to the world average [%]")
    tex.add("ZresSigma", lt.fmt(g["par"][1], 1), "resolution sigma [GeV]")
    tex.add("ZresFWHMRel", lt.fmt(100 * g["resolution"] / g["par"][0], 1), "FWHM of the fitted resolution function / m [%]")
    tex.add("ZresAlpha", lt.fmt(g["par"][2], 2), "start of the tail, in units of sigma")
    tex.add("ZresAlphaErr", lt.fmt(g["err"][2], 2), "its uncertainty")
    tex.add("ZfreeSigmas", lt.fmt(q0_to_sigma(g["chi2"] - free["chi2"], 1), 1), "improvement when the natural width is free [sigma]")
    tex.add("ZresChi", lt.fmt(g["chi2"]), "-2 ln L of that fit")
    tex.add("ZresDof", g["dof"], "its degrees of freedom")
    tex.add("ZresP", lt.fmt_pvalue(lt.fit_pvalue(g["chi2"], g["dof"])), "its p-value")
    tex.add("ZfreeGamma", lt.fmt(free["par"][4], 1), "natural width when left free [GeV]")
    tex.add("ZfreeGammaErr", lt.fmt(free["err"][4], 1), "its uncertainty [GeV]")
    tex.add("ZfreeSigma", lt.fmt(free["par"][1], 1), "resolution sigma in that fit [GeV]")
    zc, zn, zt = (fits[MAIN_LEVEL]["Z"][x] for x in ("centres", "counts", "total"))
    for tag, a, b in (("LowFar", 60, 72), ("Low", 72, 84), ("High", 96, 108), ("HighFar", 108, 120)):
        reg = (zc > a) & (zc < b)
        tex.add("ZTail" + tag, lt.fmt(100 * zn[reg].sum() / zt(zc[reg]).sum()), f"data / curve, {a}-{b} GeV [%]")
    zf, zs = fits[MAIN_LEVEL]["Z"], syst["Z"]["gamma"]
    gamma_up = zf["value"]["gamma"] + np.hypot(zf["error"]["gamma"], zs["total"])
    tex.add("ZTauLimit", lt.fmt(lt.HBAR_EV_S / (gamma_up * 1e9) * 1e25, 2),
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
            n_s, ne_s = lt.fmt_pm(f["excess"], f["excess_err"])
            rows.append(f"{TEX_LABEL[key]} & ${lt.fmt(v['m0'], d)}\\pm{lt.fmt(e['m0'], d)}$ & "
                        f"${g_s}\\pm{ge_s}$ & ${n_s}\\pm{ne_s}$ & {fmt_chinu(f['chi2'], f['dof'])} & {f['dof']} & "
                        f"${lt.fmt_pvalue(lt.fit_pvalue(f['chi2'], f['dof']))}$ & "
                        + ("--" if f["excess"] < 0 else fmt_signif(f["significance"])) + " \\\\")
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
                f"counted excess = {f['excess']:.0f} +- {f['excess_err']:.0f}; joint fit: m0 = {f['joint']['m0']:.4f} GeV, "
                f"-2lnL = {f['joint']['chi2']:.0f}/{f['joint']['dof']}, significance = {f['significance']:.1f} sigma")
        if level != MAIN_LEVEL:
            plot_fits(fits[level], level)

    # ------------------------------------------------------------------ 6. fits with a resolution function (Tight)
    extra = {}
    zt = fits["Tight"]["Z"]
    extra["zres"] = z_resolution_fit(zt, lt.RESONANCES["Z"]["width"])
    extra["zjoint"] = z_resolution_fit(zt, lt.RESONANCES["Z"]["width"], free_background=True)
    extra["zfree"] = z_resolution_fit(zt)
    for name in ("zres", "zfree"):
        g = extra[name]
        log(f"[6] {name}: m0 = {g['par'][0]:.3f} +- {g['err'][0]:.3f}, sigma = {g['par'][1]:.3f} +- {g['err'][1]:.3f} GeV, "
            f"alpha = {g['par'][2]:.2f} +- {g['err'][2]:.2f}, FWHM = {g['gamma']:.2f} GeV, "
            f"-2lnL = {g['chi2']:.1f}/{g['dof']} (p = {10 ** lt.fit_pvalue(g['chi2'], g['dof']):.2f})"
            + (f", Gamma = {g['par'][4]:.2f} +- {g['err'][4]:.2f}" if name == "zfree" else ""))
    g = extra["zjoint"]
    log(f"[6] check, background fitted together with the Z peak: m0 = {g['m0']:.3f} +- {g['err'][0]:.3f} GeV, -2lnL = {g['chi2']:.1f}/{g['dof']}")
    extra["continuum"] = continuum_shape(el, pairs)
    extra["jpsi_cb"] = narrow_fit(fits["Tight"]["Jpsi"])
    alpha = 0.5 * (extra["jpsi_cb"]["alpha"] + extra["zres"]["par"][2])       # tail of the Upsilon: the mean of the two
    extra["ups_cb"] = narrow_fit(fits["Tight"]["Upsilon"], alpha)
    for name in ("jpsi_cb", "ups_cb"):
        g = extra[name]
        log(f"[6] {name}: m0 = {g['m0']:.4f} +- {g['err'][1]:.4f}, sigma = {g['par'][2]:.4f} +- {g['err'][2]:.4f} GeV, "
            f"alpha = {g['alpha']:.2f}, FWHM = {g['gamma']:.3f} GeV, -2lnL = {g['chi2']:.1f}/{g['dof']}")

    # ------------------------------------------------------------------ 7. systematics (Tight)
    tight = select(pairs, "Tight")
    syst = {}
    other = dict(Jpsi=extra["jpsi_cb"], Upsilon=extra["ups_cb"], Z=extra["zres"])
    for key in FITS:
        syst[key] = systematics(tight, key, fits["Tight"][key], other[key])
        for quantity, s in syst[key].items():
            log(f"[7] {key:8s} {quantity:5s} systematics [GeV]: sidebands {s['background']:.4f}, "
                f"fit range {s['range']:.4f}, binning {s['binning']:.4f}, line shape {s['lineshape']:.4f} -> total {s['total']:.4f}")

    s = extra["zres_syst"] = z_systematics(tight, extra["zres"])
    log(f"[7] Z with resolution, m0 systematics [GeV]: sidebands {s['background']:.4f}, fit range {s['range']:.4f}, "
        f"binning {s['binning']:.4f}, tail and natural width {s['lineshape']:.4f} -> total {s['total']:.4f}")
    # the J/psi with resolution: other sidebands and the narrower region of the Breit-Wigner fit
    extra["jpsi_cb_alt"] = [narrow_fit(fit_resonance(tight, "Jpsi", signal=FITS["Jpsi"]["alt_signal"])),
                            narrow_fit(fits["Tight"]["Jpsi"], region=FITS["Jpsi"]["peak"])]
    # number of signal pairs in the same region when the background comes from the other sidebands
    extra["nsig_change"] = {}
    for key, f in fits["Tight"].items():
        g, r = fit_resonance(tight, key, signal=FITS[key]["alt_signal"]), (f["centres"] > f["signal"][0]) & (f["centres"] < f["signal"][1])
        extra["nsig_change"][key] = 100 * (float((f["counts"] - g["bkg"](f["centres"]))[r].sum()) / f["excess"] - 1)
    extra["nsig_joint"] = dict(Z=extra["zjoint"]["change"])
    for key, a in (("Jpsi", None), ("Upsilon", alpha)):
        f = fits["Tight"][key]
        w, x0 = f["bin"], extra["jpsi_cb" if key == "Jpsi" else "ups_cb"]["par"]
        extra["nsig_joint"][key] = excess_change_joint(
            f, lambda c, q: q[0] * narrow_peak(c, w, q[1], q[2], a if a else q[3]), x0,
            [0, f["peak"][0], 0.01, 0.2][:len(x0)], [1e6, f["peak"][1], 2, 5][:len(x0)])
    log(f"[7] change of the counted pairs [%]: other sidebands {extra['nsig_change']}, background fitted with the peak {extra['nsig_joint']}")

    # ------------------------------------------------------------------ 8. extra checks
    # (i) psi(2S): count the pairs in its region and compare with the fitted curve
    jp = fits["Tight"]["Jpsi"]
    region = (jp["centres"] > PSI2S_REGION[0]) & (jp["centres"] < PSI2S_REGION[1])
    observed = float(jp["counts"][region].sum())
    expected = float(jp["total"](jp["centres"][region]).sum())
    extra.update(psi_excess=observed - expected, psi_excess_err=np.sqrt(observed), psi_expected=expected,
                 psi_significance=(observed - expected) / np.sqrt(expected))
    log(f"[8] psi(2S) region {PSI2S_REGION}: {observed:.0f} pairs observed, {expected:.0f} expected from the "
        f"J/psi fit -> excess {observed - expected:.0f} +- {np.sqrt(observed):.0f} "
        f"({extra['psi_significance']:.1f} sigma)")

    # (ii) the same region with an explicit psi(2S), for two shapes of the J/psi
    for level in ("Tight", "Medium"):
        for shape in ("bw", "cb"):
            extra[f"psi_{level}_{shape}"] = psi2s_test(fits[level]["Jpsi"], shape)
            g = extra[f"psi_{level}_{shape}"]
            log(f"[8] psi(2S) {level}, {shape}: {g['sigma']:.1f} sigma, {g['n']:.0f} +- {g['err']:.0f} pairs, p without / with it "
                f"{10 ** g['p_one']:.3g} / {10 ** g['p_two']:.3g}; free mass {g['mass']:.3f} +- {g['mass_err']:.3f} "
                f"(expected {g['expected']:.3f}) GeV")
    extra["design"] = design_resolution(el, pairs)
    log(f"[8] relative FWHM expected from the design resolution [%]: {extra['design']}")

    # (iii) how many Upsilon states? The resolution at the Upsilon lies between those measured at the J/psi
    # and at the Z; the design resolution tells where.
    d, sj = extra["design"], extra["jpsi_cb"]["par"][2] / extra["jpsi_cb"]["m0"]
    sz = extra["zres"]["par"][1] / extra["zres"]["m0"]
    between = sz + (sj - sz) * (d["Upsilon"] - d["Z"]) / (d["Jpsi"] - d["Z"])
    extra["ups_rel"] = dict(Mid=between, Jpsi=sj, one=extra["ups_cb"]["par"][2] / extra["ups_cb"]["m0"])
    for name in ("Mid", "Jpsi"):
        g = extra[f"ups_{name}"] = upsilon_test(fits["Tight"]["Upsilon"], extra["ups_rel"][name], alpha)
        log(f"[8] Upsilon with sigma/m = {100 * extra['ups_rel'][name]:.2f}% ({name}): p one state {10 ** g['p_one']:.2g}, three "
            f"{10 ** g['p_three']:.2g}, {g['sigma']:.1f} sigma, m(1S) = {g['m1']:.3f} +- {g['m1_err']:.3f}, yields "
            f"{np.round(g['yields'])} +- {np.round(g['yield_err'])}")
    ups, mid = fits["Tight"]["Upsilon"], extra["ups_rel"]["Mid"]
    extra["ups_var"] = dict(Jpsi=extra["ups_Jpsi"], Wide=upsilon_test(ups, 0.04, alpha), Tail=upsilon_test(ups, mid, 0.5),
                            Curved=upsilon_test(ups, mid, alpha, curved=True),
                            Both=upsilon_test(ups, 0.04, alpha, curved=True))
    for name, g in extra["ups_var"].items():
        log(f"    variation {name}: p one {10 ** g['p_one']:.2g}, three {10 ** g['p_three']:.2g}, {g['sigma']:.1f} sigma, m(1S) = {g['m1']:.3f}")
    # fewer 3S than 2S and fewer 2S than 1S pairs, as expected, or two states only
    extra["ups_ratio"] = [upsilon_ratio_fit(ups, mid, alpha, r) for r in ((1, 0.3, 0.12), (1, 0.4, 0.25), (1, 0.5, 0.35))]
    extra["ups_two"] = upsilon_ratio_fit(ups, mid, alpha, None)
    log("    m(1S) with fixed yields 1:0.3:0.12, 1:0.4:0.25, 1:0.5:0.35: "
        + ", ".join(f"{g['m1']:.3f} (p = {10 ** g['p']:.2g})" for g in extra["ups_ratio"])
        + f"; two states only: p = {10 ** extra['ups_two']['p']:.2g}")
    plot_fits(fits["Tight"], "Tight", dict(Jpsi=extra["jpsi_cb"]["curve"], Upsilon=extra["ups_Mid"]["curve_three"],
                                           Z=extra["zres"]["curve"], one=extra["ups_Mid"]["curve_one"]))
    log(f"    one state alone needs sigma/m = {100 * extra['ups_rel']['one']:.1f}%")

    # (iv) the regions of the calorimeter
    extra["split"] = region_split(el, pairs, alpha)
    extra["eta"] = eta_scan(el, pairs)
    plot_eta(extra["eta"])
    for g in extra["eta"]:
        log(f"[8] larger |eta| {g['lo']:.2f}-{g['hi']:.2f}: m_Z = {g['m']:.3f} +- {g['err']:.3f} GeV, p = {10 ** g['p']:.2g}")
    for name, g in extra["split"].items():
        for key in ("Jpsi", "Z"):
            if key in g:
                r = g[key]
                log(f"[8] {name:6s} {key:4s}: m0 = {r['m']:.4f} +- {r['err']:.4f} GeV ({100 * (r['m'] / compare_mass(key) - 1):.2f}%), "
                    f"sigma/m = {100 * r['rel']:.1f}%, alpha = {r['alpha']:.2f}, {r['n']:.0f} pairs, p = {10 ** r['p']:.2g}")
    g = extra["split"]["Barrel"]["ups"]
    log(f"[8] Upsilon in the barrel, resolution of the J/psi there: p one state {10 ** g['p_one']:.2g}, three "
        f"{10 ** g['p_three']:.2g}, {g['sigma']:.1f} sigma; least favourable case {extra['split']['Barrel']['ups_low']['sigma']:.1f} sigma")

    # (v) the same Tight fits with the non-relativistic Lorentzian instead
    for key in FITS:
        g = fit_resonance(tight, key, shape=lorentzian)
        shift = (g["value"]["m0"] - fits["Tight"][key]["value"]["m0"]) * 1e3
        extra[f"lor_{key}"] = (shift, g["chi2"] / g["dof"])
        log(f"[8] {key:8s} with a non-relativistic Lorentzian: mass moves by {shift:.1f} MeV, "
            f"chi2/dof = {g['chi2'] / g['dof']:.2f}")

    # ------------------------------------------------------------------ 9. outputs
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
