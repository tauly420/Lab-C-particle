"""
run_all.py -- regenerate every figure, number and table of the paper.

Runs, in order:
    part1_decay_diagram.py        -> Fig. 3 (pion_geometry.pdf)
    part1_pion_analysis.py        -> Figs. 4, 5 and 9, Tables IV-V, generated/part1_numbers.tex
    part2_detector_regions.py     -> Fig. 2 (detector_regions.pdf)
    part2_dielectron_analysis.py  -> Figs. 6, 7, 8, 10 and 11, Tables VI, X and XI, generated/part2_*.tex

Run:  python code/run_all.py
"""
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent

for script in ("part1_decay_diagram.py", "part1_pion_analysis.py", "part2_detector_regions.py",
               "part2_dielectron_analysis.py"):
    if not (HERE / script).exists():
        print(f"\n===== {script}: not found, skipped =====")
        continue
    print(f"\n===== {script} =====")
    runpy.run_path(str(HERE / script), run_name="__main__")
