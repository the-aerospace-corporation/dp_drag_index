#!/usr/bin/env python3
"""
Run the Dp analysis pipeline end to end, in order.

    Step 1  compute_dp_index.py          Dp_sat, Dp_def / Dp_est, dp_timeseries_longterm.csv.gz,
                                         population validation, core figures
    Step 2  prop_with_dp.py              Swarm-A propagation validation (needs step 1's CSV)
    Step 3  measure_cost_comparison.py   Measured runtime / memory, Dp vs MSIS (runs step 2's code)
    Step 4  convergence_by_pop.py        Consensus convergence with population size

Each step is an ordinary script and can also be run on its own (see README.md). Steps run
in separate processes and the pipeline stops at the first failure.

Usage
-----
    python run_pipeline.py                 # all steps
    python run_pipeline.py --steps 2 3     # selected steps only
    python run_pipeline.py --from 2        # step 2 onwards

Step 3 reuses saved measurements in cache/measured_costs/ when present; run
measure_cost_comparison.py directly with --force to re-measure.

AI assistance disclosure: Claude (Anthropic) was used to help write, refactor, and document
this script. All technical content has been reviewed by the author.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

STEPS = {
    1: ("compute_dp_index.py", "Compute the Dp index and core figures"),
    2: ("prop_with_dp.py", "Swarm-A propagation validation"),
    3: ("measure_cost_comparison.py", "Computational cost: Dp vs MSIS"),
    4: ("convergence_by_pop.py", "Convergence with population size"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--steps", nargs="+", type=int, choices=sorted(STEPS), help="run only these steps")
    group.add_argument("--from", dest="start", type=int, choices=sorted(STEPS), help="run this step and all later ones")
    args = ap.parse_args()

    if args.steps:
        selected = sorted(set(args.steps))
    elif args.start:
        selected = [s for s in sorted(STEPS) if s >= args.start]
    else:
        selected = sorted(STEPS)

    t_start = time.perf_counter()
    for step in selected:
        script, title = STEPS[step]
        print(f"\n{'#' * 72}\n# Step {step}: {title}  ({script})\n{'#' * 72}", flush=True)
        t0 = time.perf_counter()
        result = subprocess.run([sys.executable, str(SCRIPT_DIR / script)], cwd=SCRIPT_DIR)
        if result.returncode != 0:
            sys.exit(f"\nStep {step} ({script}) failed with exit code {result.returncode}; stopping.")
        print(f"\n[ok] Step {step} finished in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)

    print(f"\n[ok] Pipeline steps {selected} finished in {(time.perf_counter() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
