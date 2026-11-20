"""
run_all.py -- regenerate every figure, number and table of the paper.

Runs, in order:
    part1_decay_diagram.py        -> Fig. 1 (pion_geometry.pdf)
    part1_pion_analysis.py        -> Figs. 2, 3 and 6, Tables I-II, generated/part1_numbers.tex
    part2_dielectron_analysis.py  -> Figs. 4, 5, 7 and 8, Tables III-VI, generated/part2_*.tex

Run:  python code/run_all.py
"""
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent

for script in ("part1_decay_diagram.py", "part1_pion_analysis.py", "part2_dielectron_analysis.py"):
    if not (HERE / script).exists():
        print(f"\n===== {script}: not found, skipped =====")
        continue
    print(f"\n===== {script} =====")
    runpy.run_path(str(HERE / script), run_name="__main__")
