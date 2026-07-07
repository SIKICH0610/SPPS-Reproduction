"""
phases.py
=========
Phase definitions and initial-condition builders (Table 3).

Each SPPS cycle is integrated in four phases so the model can represent both the
chemistry and the physical transfer of liquid between the two reactors:

    A1  -- activation runs alone in Reactor A           (duration t_p1)
    A2  -- Reactor A discharges its contents            (duration t_p2)
    C2  -- Reactor C is charged from Reactor A          (concurrent with A2)
    C3  -- everything reacts in Reactor C to completion (duration t_p3)

A2 and C2 occupy the same wall-clock interval but describe different vessels:
A2 is solved first (it does not depend on C), and its concentration profile is
fed in as the inlet to C2.

This module owns the *initial conditions* (the right-hand column of Table 3).
The flow rates and the integration itself live in simulator.py, because they
need run-time quantities (the volume left in A, the inlet interpolant, ...).
"""

from __future__ import annotations

from enum import Enum
from typing import Dict

import numpy as np

from .config import CycleConditions, ProcessParameters
from .pseudospecies import CarryOver
from .species import SpeciesRegistry


class Phase(str, Enum):
    """The four phases of a cycle (string-valued for easy printing/keys)."""

    A1 = "A1"
    A2 = "A2"
    C2 = "C2"
    C3 = "C3"


def reactor_a_initial_concentrations(
    cycle: CycleConditions,
    process: ProcessParameters,
    registry: SpeciesRegistry,
) -> np.ndarray:
    """Initial concentrations in Reactor A at the start of Phase A1 (Table 3, A1).

    The amino acid, Oxyma and DIC are charged as *equivalents* ``E_j`` (moles per
    mole of resin).  Converting to a concentration:

        [j]_0 = E_j * nu^resin / V^{A,init}

    A little water is seeded in proportion to the amino-acid charge and the water
    weight fraction ``omega^ww`` (the paper's Phase A1 water initial condition).
    """
    nu = process.resin_total_mol
    v_a = process.v_a_init

    conc: Dict[str, float] = {
        "AA": cycle.e_aa * nu / v_a,
        "Oxyma": cycle.e_oxyma * nu / v_a,
        "DIC": cycle.e_dic * nu / v_a,
        # Water seeded proportionally to the amino-acid charge (omega^ww).
        "H2O": cycle.water_wt * cycle.e_aa * nu / v_a,
    }
    return registry.vector(conc)


def reactor_c_initial_concentrations(
    cycle: CycleConditions,
    carry_over: CarryOver,
    v_c_init: float,
    registry: SpeciesRegistry,
) -> np.ndarray:
    """Initial concentrations in Reactor C at the start of Phase C2 (Table 3, C2).

    The carried-over solid species are placed at concentration ``m_s / V^{C,init}``
    and a little residual piperidine ``mu^pip`` is seeded.  All liquid-phase
    activation species start at zero in C; they arrive via the inlet from A.

    Parameters
    ----------
    carry_over:
        Molar amounts of active / capped / inert resin from the previous cycle
        (clean resin for cycle 1).
    v_c_init:
        Reactor C initial solvent volume for this cycle (includes swelling).
    """
    conc: Dict[str, float] = {
        "AA0.Resin": carry_over.active / v_c_init,
        "CAP.AA0.Resin": carry_over.capped / v_c_init,
        "IN.Resin": carry_over.inert / v_c_init,
        "Pip": cycle.pip_conc,
    }
    return registry.vector(conc)


def reactor_c_initial_volume(
    process: ProcessParameters,
    cycles,
    cycle_index: int,
) -> float:
    """Reactor C initial solvent volume for cycle ``i`` (eq. 17, swelling).

    The bead retains progressively more solvent as the build proceeds:

        V^{C,init}_i = rho0 * nu^resin + sum_{i'=1..i} rho_{i'} * nu^resin

    where ``rho0`` captures the swelling that has already occurred before cycle 1
    (during the initial deprotection/wash) and each ``rho_{i'}`` is the extra
    solvent retained during cycle ``i'``.

    Parameters
    ----------
    cycle_index:
        1-based index of the cycle whose initial volume we want.
    cycles:
        The full list of :class:`CycleConditions` (to read each ``rho``).
    """
    nu = process.resin_total_mol
    swelling = process.rho0 * nu
    for i in range(cycle_index):           # cycles 1..cycle_index (0-based slice)
        swelling += cycles[i].rho * nu
    return swelling
