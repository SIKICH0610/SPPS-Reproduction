"""
Example: simulate a single SPPS cycle and reproduce the Figure 3 style plot.

Run from the project root:

    python examples/run_single_cycle.py

It simulates the "average" amino acid AA-MM on clean resin (the paper's detailed
single-cycle case study), prints the resulting metrics and resin composition,
and saves a concentration-vs-time figure to ``examples/output/``.
"""

from __future__ import annotations

import os
import sys

# Allow running this script directly (without installing the package) by putting
# the project root (the parent of examples/) on the import path.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from spps import (
    CycleConditions,
    PeptideBuild,
    ProcessParameters,
    SPPSBuildSimulator,
    amino_acid,
)
from spps.plotting import plot_cycle_concentrations

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
os.makedirs(OUT, exist_ok=True)


def main() -> None:
    # Single-cycle convention from the paper: drop process-level fixed costs so
    # the variable costs are seen clearly (t^over = sigma^resin = 0).
    process = ProcessParameters(t_overhead=0.0, resin_price=0.0)

    # AA-MM = moderate coupling, moderate isomer formation -> an "average" AA.
    cycle = CycleConditions(amino_acid=amino_acid("AA-MM"), t_p3=6.0)
    build = PeptideBuild(process=process, cycles=[cycle])

    result = SPPSBuildSimulator(build).run()
    cr = result.cycles[0]
    m = result.metrics

    print("=== Single-cycle simulation: AA-MM ===")
    print(f"final coupling conversion : {cr.conversion:.4f}")
    print("end-of-cycle resin composition (fraction of initial resin):")
    for cls in ("target", "isomer", "deletion", "capped", "inert"):
        print(f"    {cls:9s}: {cr.pseudospecies_mol[cls]:.4f}")
    print(f"purity   : {m.purity:.4f}")
    print(f"yield    : {m.yield_:.4f}")
    print(f"t_total  : {m.total_time:.2f} h")
    print(f"throughput (mol/h): {m.throughput:.4f}")
    print(f"cost     : {m.cost:.4f} (cost units per mol product)")

    fig_path = os.path.join(OUT, "single_cycle_AA-MM.png")
    plot_cycle_concentrations(cr, save_path=fig_path)
    print(f"\nsaved concentration plot -> {fig_path}")


if __name__ == "__main__":
    main()
