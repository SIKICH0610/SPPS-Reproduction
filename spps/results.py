"""
results.py
==========
Plain data containers returned by the simulator.

Keeping these separate from the simulation logic means the solver can stay
focused on numerics while callers (plots, metrics, the optimizer) get a tidy,
typed object to read from.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


@dataclass
class PhaseTrajectory:
    """Time-resolved solution of one phase (A1, A2, C2 or C3) of a cycle.

    Attributes
    ----------
    phase:
        Phase name, e.g. ``"C3"``.
    t:
        Time points (hours), measured from the start of the cycle.
    concentrations:
        Array of shape ``(n_species, len(t))`` -- concentration of every species
        at every time point (mol/L).
    volume:
        Reactor solvent volume at every time point (L), shape ``(len(t),)``.
    reactor:
        ``"A"`` or ``"C"`` -- which vessel this trajectory describes.
    """

    phase: str
    reactor: str
    t: np.ndarray
    concentrations: np.ndarray
    volume: np.ndarray


@dataclass
class CycleResult:
    """Everything produced by simulating a single cycle.

    Attributes
    ----------
    index:
        1-based cycle number.
    amino_acid_label:
        e.g. ``"AA-MM"``.
    trajectories:
        The four phase trajectories, keyed by phase name.
    final_concentrations:
        Named concentrations at the end of Phase C3 (mol/L).
    final_volume:
        Reactor C solvent volume at the end of Phase C3 (L).
    pseudospecies_mol:
        Cumulative amounts (mol) of the five resin classes AFTER this cycle:
        keys ``target, isomer, deletion, capped, inert``.
    conversion:
        Fraction of this cycle's starting active sites that became coupled
        (correct or isomer) -- the cycle's "final conversion".
    initial_active_mol:
        Moles of active sites at the start of the cycle (the AA0.Resin carried
        in).  Used for the conversion and as a diagnostic.
    t_rxn:
        Total reaction time of the cycle (h) = t_p1 + t_p2 + t_p3 (eq. 1).
    t_cycle:
        Total cycle time (h) = t_rxn + t_pcp (eq. 2).
    """

    index: int
    amino_acid_label: str
    trajectories: Dict[str, PhaseTrajectory]
    final_concentrations: Dict[str, float]
    final_volume: float
    pseudospecies_mol: Dict[str, float]
    conversion: float
    initial_active_mol: float
    t_rxn: float
    t_cycle: float


@dataclass
class BuildMetrics:
    """Scalar performance metrics for a whole build (eqs. 1-10 + PMI)."""

    total_time: float            # t^total  (h)
    total_reaction_time: float   # sum of per-cycle t_rxn (h)
    throughput: float            # T  (mol product / h)
    cost: float                  # C  (cost per mole product)
    cost_total: float            # C^total
    cost_raw_material: float     # C^RM
    cost_operation: float        # C^OP
    purity: float                # P
    yield_: float                # Y  (trailing underscore: 'yield' is a keyword)
    pmi: float                   # coupling PMI
    product_mol: float           # n_N^target


@dataclass
class BuildResult:
    """Top-level result of a forward simulation of an N-cycle build."""

    cycles: List[CycleResult]
    metrics: BuildMetrics
    #: Resin composition after each cycle, as fractions of the initial resin.
    #: Shape: dict class -> array of length n_cycles.  Drives the Fig. 4 plot.
    resin_evolution: Dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def n_cycles(self) -> int:
        return len(self.cycles)
