"""
Example: simulate the five-cycle Benchmark 8 build (Table 5) and plot resin
evolution in the Figure 4 style.

Run from the project root:

    python examples/run_five_cycle.py

Benchmark 8 is the paper's "random assortment" baseline:
    Cycle 1: AA-SM,  Cycle 2: AA-FN,  Cycle 3: AA-MF,  Cycle 4: AA-FM,  Cycle 5: AA-SN
Coupling times are set to the standard protocol per amino-acid speed.
"""

from __future__ import annotations

import os
import sys

# Allow running this script directly (without installing the package).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from spps import PeptideBuild, ProcessParameters, SPPSBuildSimulator
from spps.plotting import plot_resin_evolution

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
os.makedirs(OUT, exist_ok=True)

BENCHMARK_8 = ["AA-SM", "AA-FN", "AA-MF", "AA-FM", "AA-SN"]


def main() -> None:
    # Multi-cycle build: include the process-level fixed costs (overhead time and
    # resin cost), as the paper does for its five-cycle studies.
    process = ProcessParameters(t_overhead=4.0, resin_price=5.0)
    build = PeptideBuild.from_labels(BENCHMARK_8, process=process)

    result = SPPSBuildSimulator(build).run()
    m = result.metrics

    print("=== Five-cycle simulation: Benchmark 8 ===")
    print("per-cycle summary:")
    print(f"  {'cycle':5} {'AA':7} {'conv':>6} {'t_rxn(h)':>9} {'target':>8}")
    for cr in result.cycles:
        print(f"  {cr.index:<5} {cr.amino_acid_label:7} {cr.conversion:6.3f} "
              f"{cr.t_rxn:9.2f} {cr.pseudospecies_mol['target']:8.4f}")

    print("\nfinal resin composition (fraction of initial resin):")
    for cls in ("target", "isomer", "deletion", "capped", "inert"):
        print(f"    {cls:9s}: {result.resin_evolution[cls][-1]:.4f}")

    print("\nbuild metrics:")
    print(f"  purity              : {m.purity:.4f}")
    print(f"  yield               : {m.yield_:.4f}")
    print(f"  total reaction time : {m.total_reaction_time:.1f} h")
    print(f"  total time          : {m.total_time:.1f} h")
    print(f"  throughput          : {m.throughput:.4f} mol/h")
    print(f"  cost                : {m.cost:.4f} per mol product")
    print(f"  raw-material cost   : {m.cost_raw_material:.3f}  "
          f"({100 * m.cost_raw_material / m.cost_total:.0f}% of total)")
    print(f"  operation cost      : {m.cost_operation:.3f}  "
          f"({100 * m.cost_operation / m.cost_total:.0f}% of total)")
    print(f"  coupling PMI (molar): {m.pmi:.3f}")

    fig_path = os.path.join(OUT, "five_cycle_benchmark8_resin.png")
    plot_resin_evolution(result, save_path=fig_path)
    print(f"\nsaved resin-evolution plot -> {fig_path}")


if __name__ == "__main__":
    main()
