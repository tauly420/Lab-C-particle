"""
labtools.py -- small helpers shared by the Lab C analysis scripts.

    paths            where the data, figures, LaTeX macros and logs live
    RESONANCES       world averages (PDG 2024) used only for comparison and for the known widths and spacings,
                     never in the two-step fits
    fmt, fmt_pm      numbers rounded the way a person would write them in a paper
    TexMacros        collects \\newcommand definitions and writes them to a .tex file
    plotting         one common style and one save function for every figure
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# =========================================================================== paths
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PAPER_DIR = ROOT / "overleaf"
FIG_DIR = PAPER_DIR / "figures"
GEN_DIR = PAPER_DIR / "generated"
RESULTS_DIR = ROOT / "results"


def rel(path: Path) -> str:
    """Path relative to the project folder, for the printed log."""
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


# =========================================================================== constants
HBAR_EV_S = 6.582119569e-16          # reduced Planck constant [eV s]

# PDG 2024 world averages [GeV]
RESONANCES = {
    "Jpsi": dict(mass=3.096900, mass_err=0.000006, width=92.6e-6, label=r"$J/\psi$"),
    "Upsilon": dict(mass=9.46040, mass_err=0.00010, width=54.0e-6, label=r"$\Upsilon(1S)$"),
    # fixed_width: the same Z mass for a Breit-Wigner of constant width, as fitted here;
    # it is lower than the listed one by Gamma^2 / (2 m) = 0.034 GeV
    "Z": dict(mass=91.1880, fixed_width=91.1539, mass_err=0.0020, width=2.4955, label=r"$Z$"),
}
PION_MASS_MEV = 134.9768             # world average [MeV]
PION_MASS_ERR_MEV = 0.0005
PION_WIDTH_EV = 7.81                 # hbar / tau [eV]
PION_WIDTH_ERR_EV = 0.12


# =========================================================================== number formatting
def decimals_for(err: float, sig: int = 2) -> int:
    """Number of decimals that shows `err` with `sig` significant digits (never negative)."""
    if err <= 0 or not math.isfinite(err):
        return 0
    return max(sig - 1 - int(math.floor(math.log10(abs(err)))), 0)


def fmt(x: float, d: int = 0) -> str:
    """x with d decimals (minus sign kept, '-0' avoided)."""
    s = f"{x:.{d}f}"
    if s.startswith("-") and float(s) == 0:
        s = s[1:]
    return s


def fmt_int(n: int) -> str:
    """Integer with a thin space between groups of three digits, for LaTeX."""
    return f"{int(n):,}".replace(",", "\\,") if n >= 10000 else str(int(n))


def pdg_sig(err: float) -> int:
    """Significant digits of an uncertainty by the PDG rule: two if its first three
    digits are 100-354, one if they are 355-999 (e.g. 0.22 but 0.4)."""
    if err <= 0 or not math.isfinite(err):
        return 2
    lead = err / 10 ** math.floor(math.log10(err)) * 100      # 100 ... 999
    return 2 if lead < 355 else 1


def fmt_pm(value: float, err: float, sig: int | None = None) -> tuple[str, str]:
    """Value and uncertainty rounded together. The uncertainty keeps `sig` digits,
    or the number given by the PDG rule when `sig` is None."""
    d = decimals_for(err, sig or pdg_sig(err))
    return fmt(value, d), fmt(err, d)


def fit_pvalue(chi2: float, dof: int) -> float:
    """p-value of a chi-square fit: the probability of a chi-square at least this large
    for `dof` degrees of freedom if the model were correct. Returned as log10(p), so
    that values far below 1e-308 can still be written out."""
    from scipy.stats import chi2 as chi2_dist
    return float(chi2_dist.logsf(chi2, dof) / math.log(10))


def fmt_pvalue(log10p: float) -> str:
    """p-value for LaTeX math mode: 0.14, 0.004, or 2\\times10^{-32}."""
    if log10p >= -2:
        return f"{10 ** log10p:.2f}"
    if log10p >= -3:
        return f"{10 ** log10p:.3f}"
    exponent = int(math.floor(log10p))
    mantissa = round(10 ** (log10p - exponent))
    if mantissa >= 10:
        mantissa, exponent = 1, exponent + 1
    return f"10^{{{exponent}}}" if mantissa == 1 else f"{mantissa}\\times10^{{{exponent}}}"


class TexMacros:
    """Collect \\newcommand definitions with a comment each and write them out."""

    def __init__(self, header: str):
        self.header = header
        self.lines: list[str] = []

    def add(self, name: str, value, comment: str = "") -> None:
        value = str(value)
        line = f"\\newcommand{{\\{name}}}{{{value}}}"
        if comment:
            line = f"{line:<60s} % {comment}"
        self.lines.append(line)

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        head = "".join(f"% {h}\n" for h in self.header.splitlines())
        path.write_text(head + "% AUTO-GENERATED: do not edit by hand\n" + "\n".join(self.lines) + "\n")
        print(f"    macros -> {rel(path)}")


# =========================================================================== plotting
COLORS = dict(
    data="#1f6fb2",     # data points
    fit="#e0670f",      # fitted curves
    ref="#222222",      # reference curves, background
    light="#6fb7e8",    # secondary series
    grey="#7a7a7a",
    second="#3a9a5b",
)


def set_plot_style() -> None:
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
    })


def save_figure(fig, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{name}.pdf"
    fig.savefig(path)
    plt.close(fig)
    print(f"    figure -> {rel(path)}")
