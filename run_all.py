"""
run_all.py
==========

Reproduces all numerical results of the paper in order.

    python run_all.py            # full run (about 2.5 hours on 2 cores)
    python run_all.py --quick    # fast check of the whole pipeline (about 10 minutes)
    python run_all.py --tables   # only rebuild tables and figures from results/

The full run overwrites the files in ``results/``.  The quick run uses
fewer Monte Carlo and bootstrap replications, writes the simulation output
to ``results/quick/`` and leaves the files used in the paper unchanged.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time


def run(args):
    print("\n>>> python " + " ".join(args), flush=True)
    t0 = time.time()
    subprocess.run([sys.executable] + args, check=True)
    print(f"    finished in {time.time() - t0:.0f} s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--quick", action="store_true")
    g.add_argument("--tables", action="store_true")
    a = p.parse_args()

    if not a.tables:
        run(["are.py"])                                        # Tables 1-2
        run(["robustness.py"])                                 # Table 3, Section 4.4
        if a.quick:
            run(["real_data_analysis.py", "--quick"])          # Section 6
            run(["simulation.py", "all", "--quick"])           # Tables 4, 5, 8, 9
        else:
            run(["real_data_analysis.py"])
            run(["simulation.py", "all"])
    run(["tables_figures.py"])                                 # LaTeX tables, Figures 1-2


if __name__ == "__main__":
    main()
