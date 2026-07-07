"""
plotting.py
===========
Visualisation helpers that reproduce the paper's figures.

* :func:`plot_cycle_concentrations` -- the two-panel concentration-vs-time plot
  for a single cycle (Reactor A on top, Reactor C below), like Figure 3.
* :func:`plot_resin_evolution` -- the five-class resin composition across the
  cycles of a build, like Figure 4.

Matplotlib is imported lazily inside the functions so that the rest of the
package can be used (e.g. in headless runs) without a plotting backend.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from .results import BuildResult, CycleResult
from .species import DEFAULT_REGISTRY, SpeciesRegistry


# Species worth showing in each reactor panel (others are near-zero/uninformative).
_REACTOR_A_SPECIES = ["AA", "Oxyma", "DIC", "AA.DIC", "AA.Oxyma", "Oxyma.DIC"]
_REACTOR_C_SPECIES = [
    "AA.Oxyma", "AA0.Resin", "AA.AA0.Resin",
    "DAA.AA0.Resin", "CAP.AA0.Resin", "IN.Resin",
]


def plot_cycle_concentrations(
    cycle: CycleResult,
    registry: Optional[SpeciesRegistry] = None,
    species_a: Optional[Sequence[str]] = None,
    species_c: Optional[Sequence[str]] = None,
    save_path: Optional[str] = None,
):
    """Plot concentration profiles for one cycle (Figure 3 style).

    Reactor A species are drawn from the A1/A2 trajectories; Reactor C species
    from the C2/C3 trajectories.  Dashed vertical lines mark the phase
    transitions.  Returns the Matplotlib ``Figure``.
    """
    import matplotlib.pyplot as plt

    registry = registry or DEFAULT_REGISTRY
    species_a = list(species_a or _REACTOR_A_SPECIES)
    species_c = list(species_c or _REACTOR_C_SPECIES)

    # Concatenate the relevant phase trajectories along the time axis.
    def gather(phase_keys: Sequence[str]):
        t_parts, c_parts = [], []
        for key in phase_keys:
            tr = cycle.trajectories[key]
            t_parts.append(tr.t)
            c_parts.append(tr.concentrations)
        return np.concatenate(t_parts), np.concatenate(c_parts, axis=1)

    t_a, c_a = gather(["A1", "A2"])
    t_c, c_c = gather(["C2", "C3"])

    # Phase-boundary times (cycle clock) for the dashed guide lines.
    tr_a1 = cycle.trajectories["A1"]
    tr_c2 = cycle.trajectories["C2"]
    t_p1 = tr_a1.t[-1]
    t_p1p2 = tr_c2.t[-1]

    fig, (ax_a, ax_c) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)

    for name in species_a:
        ax_a.plot(t_a, c_a[registry.index(name)], label=name)
    ax_a.set_ylabel("Reactor A conc. (M)")
    ax_a.set_title(f"Cycle {cycle.index}  ({cycle.amino_acid_label})  "
                   f"concentration profiles")
    ax_a.legend(fontsize=8, ncol=2)
    ax_a.axvline(t_p1, ls="--", color="grey", lw=0.8)

    for name in species_c:
        ax_c.plot(t_c, c_c[registry.index(name)], label=name)
    ax_c.set_ylabel("Reactor C conc. (M)")
    ax_c.set_xlabel("Time (hours)")
    ax_c.legend(fontsize=8, ncol=2)
    for x in (t_p1, t_p1p2):
        ax_c.axvline(x, ls="--", color="grey", lw=0.8)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_resin_evolution(
    result: BuildResult,
    save_path: Optional[str] = None,
):
    """Plot the five-class resin composition across the build (Figure 4 style).

    The x-axis is the cycle number; the y-axis is each class as a fraction of the
    initial resin.  Returns the Matplotlib ``Figure``.
    """
    import matplotlib.pyplot as plt

    n = result.n_cycles
    cycles = np.arange(1, n + 1)

    fig, ax = plt.subplots(figsize=(8, 5))
    style = {
        "target": ("Target", "-o"),
        "isomer": ("Isomer", "--s"),
        "deletion": ("Deletion", "--^"),
        "capped": ("Capped", "--d"),
        "inert": ("Inert", "--v"),
    }
    for cls, (label, fmt) in style.items():
        ax.plot(cycles, result.resin_evolution[cls], fmt, label=label, ms=5)

    ax.set_xlabel("Number of SPPS cycles")
    ax.set_ylabel("Fraction of initial resin")
    ax.set_title("Solid-phase pseudospecies evolution")
    ax.set_xticks(cycles)
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
