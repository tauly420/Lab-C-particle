# Neutral-Pion Mass from Simulated π⁰ → γγ Decays and Observation of the J/ψ, Υ and Z Resonances in ATLAS Dielectron Data

Lab C, School of Physics and Astronomy, Tel Aviv University.

## Abstract

This repository contains the data and the analysis code of a two-part particle-physics lab report.
In Part 1 the neutral-pion mass is reconstructed from 10⁴ simulated π⁰ → γγ decays: the code computes the
two-photon invariant mass of every event, propagates the rounding uncertainty of the stored values, combines
the events into one mass, and compares the width of the peak with the natural width of the pion.
In Part 2 the code builds every electron pair in 881 586 ATLAS proton–proton collision events, plots the
invariant-mass spectrum, and fits the three peaks it finds (the J/ψ, the Υ states and the Z boson) with a
relativistic Breit–Wigner on an exponential background, for three levels of electron identification.
The scripts produce the results, tables of results and data figures of the paper.

## File descriptions

### `code/`

| Script | Description | Inputs | Outputs |
|---|---|---|---|
| `labtools.py` | Shared helpers: file paths, world-average (PDG 2024) values, number formatting, plot style, writer of the LaTeX number files. Not run on its own. | — | — |
| `part1_decay_diagram.py` | Draws the geometry of one simulated decay: decay point, photon paths, detector plane and opening angle. | `data/Pions.txt` | `overleaf/figures/pion_geometry.pdf` (Fig. 3) |
| `part1_pion_analysis.py` | Part 1. Reconstructs the γγ invariant mass of every event, propagates the six-digit rounding of the stored values to an uncertainty per event (checked by re-rounding 200 times, which also predicts the shape of the peak), takes the weighted mean as the π⁰ mass, shows that leaving out nearly collinear photon pairs does not change it, tests whether the simulation contains a natural width, and compares the peak with a Gaussian fit and with the shape expected from rounding. | `data/Pions.txt` | `overleaf/figures/pion_peak.pdf`, `pion_collinear.pdf`, `pion_fits.pdf` (Figs. 4, 5, 9); `overleaf/generated/part1_numbers.tex` (Tables IV–V and all Part-1 numbers); `results/part1_summary.txt` |
| `part2_detector_regions.py` | Draws the barrel, the transition region and the end-caps of the ATLAS calorimeter, with lines of constant η. | — | `overleaf/figures/detector_regions.pdf` (Fig. 2) |
| `part2_dielectron_analysis.py` | Part 2. Reads the electron candidates, builds every pair in each event, computes the pair mass, plots the spectrum, and fits each peak in two steps (exponential background on the sidebands, then a relativistic Breit–Wigner on top). Counts the signal pairs, computes the significance of each peak from likelihood fits with a free background, fits every peak also with a resolution function (Crystal Ball; for the Z a Breit–Wigner ⊗ Crystal Ball) on the same background, which is always fitted first, tests for the ψ(2S) and for more than one Υ state, measures how the masses depend on the η of the electrons (Table VIII, Fig. 8); it also gives a systematic uncertainty from varying the fit choices, and the difference from the world-average masses in standard deviations. | `data/Electrons_loose_medium_tight.mat` | `overleaf/figures/atlas_mee_spectrum.pdf`, `atlas_fits_tight.pdf`, `atlas_fits_medium.pdf`, `atlas_fits_loose.pdf`, `z_mass_eta.pdf` (Figs. 6, 7, 10, 11, 8); `overleaf/generated/part2_numbers.tex`, `part2_table_{tight,medium,loose}.tex` (Tables VI, X and XI); `results/part2_summary.txt`, `results/part2_results.json` |
| `run_all.py` | Runs the four scripts above in order. | as above | as above |

### `data/`

| File | Description |
|---|---|
| `Pions.txt` | 10 000 simulated π⁰ → γγ decays, one per line, `;`-separated, six significant digits: `Z [cm]; x1; y1; x2; y2 [cm]; E1; E2 [eV]`. |
| `Electrons_loose_medium_tight.mat` | 881 586 ATLAS collision events with at least two electron candidates (MATLAB struct array `Electrons`). Per candidate: `el_pt` [MeV], `el_eta`, `el_phi` [rad], `el_charge`, and the identification flags `el_loose`, `el_medium`, `el_tight`. |
| `README.md` | Format of the two data files. |

### `overleaf/` (the paper)

| File | Description |
|---|---|
| `main.tex` | The paper (REVTeX 4.2). The `\markchanges…` line near the top switches between the clean version (`\markchangesfalse`) and the one with the latest changes in red (`\markchangestrue`). Fig. 1 (the decay diagrams) is drawn inside this file with TikZ, so it appears when the paper is compiled. |
| `references.bib`, `higgsrefs.bst` | Bibliography (BibTeX) and its style, in the notation of the ATLAS Higgs-discovery paper. |
| `figures/`, `generated/` | Figures and numbers written by the scripts in `code/`. |
| `figures/tau_logo.png` | Tel Aviv University logo. The current paper does not use it. |

`LabC_report_revised.pdf` is the compiled paper.

### `results/`

Plain-text log (`part1_summary.txt`, `part2_summary.txt`) and fit results (`part2_results.json`) of the last run.

### Other files

| File | Description |
|---|---|
| `requirements.txt` | The Python packages that the scripts need (numpy, scipy, matplotlib). |
| `.gitignore` | Tells Git to leave out temporary Python and LaTeX files. |

## How to run

```bash
pip install -r requirements.txt
```

```bash
python code/run_all.py
```

Figures are written to `overleaf/figures/`, the numbers and tables quoted in the paper to
`overleaf/generated/`, and a log of each run to `results/`.

To compile the paper after that, upload the contents of `overleaf/` to an Overleaf project and compile `main.tex`,
or run in `overleaf/`:

```bash
pdflatex main && bibtex main && pdflatex main && pdflatex main
```
