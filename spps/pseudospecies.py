"""
pseudospecies.py
================
The five-class resin bookkeeping that makes a multi-cycle build tractable.

Instead of tracking every distinct chain history (which would explode as 3^N for
an N-cycle build), the model aggregates resin-bound chains into five
*pseudospecies* and carries only their cumulative molar amounts from cycle to
cycle:

    target    -- full length, correct sequence
    isomer    -- full length, >=1 D-isomer substitution
    deletion  -- shorter than full length (a residue was missed)
    capped    -- permanently DIC-capped (dead)
    inert     -- resin site left after premature cleaving (dead)

This module implements:

* eqs. 18-22 -- allocate the end-of-cycle resin concentrations into the five
  cumulative classes, using the fractions ``gamma`` that describe what the active
  sites *were* at the start of the cycle;
* the ``gamma`` update for the next cycle; and
* eqs. 14-16 -- the molar amounts of solid species carried into the next cycle.

The :class:`PseudospeciesTracker` ties these together and holds the running
state across the whole build.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import numpy as np


# The three resin classes that remain reactive (can still be extended) and thus
# branch in the next cycle.  capped/inert are terminal (absorbing) states.
REACTIVE_CLASSES = ("target", "deletion", "isomer")
ALL_CLASSES = ("target", "isomer", "deletion", "capped", "inert")


@dataclass
class CarryOver:
    """Molar amounts (mol) of solid species handed to the next cycle (eqs 14-16).

    These re-enter the next cycle as the starting resin state:

    * ``active`` becomes the next cycle's ``AA0.Resin`` (all still-reactive sites,
      i.e. uncoupled + freshly coupled correct + freshly coupled isomer);
    * ``capped`` and ``inert`` persist unchanged (they never react again).
    """

    active: float    # -> AA0.Resin next cycle
    capped: float    # -> CAP.AA0.Resin next cycle
    inert: float     # -> IN.Resin next cycle


class PseudospeciesTracker:
    """Holds the cumulative five-class state and updates it after each cycle."""

    def __init__(self) -> None:
        # Cumulative amounts (mol) of each class after the most recent cycle.
        self.amounts: Dict[str, float] = {c: 0.0 for c in ALL_CLASSES}
        # Fractions of the *active sites* belonging to each reactive class at the
        # START of the upcoming cycle.  Clean resin => everything is target.
        self.gamma: Dict[str, float] = {"target": 1.0, "deletion": 0.0, "isomer": 0.0}

    # --------------------------------------------------------------- eqs 18-22
    def allocate(self, final_conc: Dict[str, float], v_final: float) -> Dict[str, float]:
        """Distribute end-of-cycle resin concentrations into the five classes.

        Implements eqs. 18-22.  ``self.gamma`` are the start-of-cycle active-site
        fractions; the freshly coupled chains inherit the class of the site they
        grew on.

        Returns the cumulative amounts (mol) of all five classes after this
        cycle and stores them on the tracker.
        """
        Vf = v_final
        # End-of-cycle resin concentrations (mol/L).
        c_active = final_conc["AA0.Resin"]        # uncoupled active sites left
        c_correct = final_conc["AA.AA0.Resin"]    # correctly coupled this cycle
        c_isomer = final_conc["DAA.AA0.Resin"]    # isomer-coupled this cycle
        c_capped = final_conc["CAP.AA0.Resin"]
        c_inert = final_conc["IN.Resin"]

        g_t = self.gamma["target"]
        g_d = self.gamma["deletion"]
        g_i = self.gamma["isomer"]

        # eq. 18: target = (sites that WERE target) that coupled correctly.
        n_target = g_t * c_correct * Vf

        # eq. 19: deletion = all uncoupled active sites (they missed this cycle)
        #          + the already-deletion fraction of everything that did couple.
        n_deletion = c_active * Vf + g_d * (c_correct + c_isomer) * Vf

        # eq. 20: isomer = (target sites that coupled an isomer)
        #          + the already-isomer fraction of everything that coupled.
        n_isomer = g_t * c_isomer * Vf + g_i * (c_correct + c_isomer) * Vf

        # eqs. 21-22: capped / inert pass straight through.
        n_capped = c_capped * Vf
        n_inert = c_inert * Vf

        self.amounts = {
            "target": n_target,
            "isomer": n_isomer,
            "deletion": n_deletion,
            "capped": n_capped,
            "inert": n_inert,
        }
        return dict(self.amounts)

    # ------------------------------------------------ gamma update for next cycle
    def update_gamma(self) -> None:
        """Recompute the active-site class fractions for the next cycle.

        ``gamma_i^b = n_{i-1}^b / (n target + n deletion + n isomer)`` over the
        reactive classes only (capped/inert are not active sites).
        """
        reactive_total = sum(self.amounts[c] for c in REACTIVE_CLASSES)
        if reactive_total <= 0.0:
            # No reactive sites left (degenerate); keep a well-defined gamma.
            self.gamma = {"target": 0.0, "deletion": 1.0, "isomer": 0.0}
            return
        self.gamma = {c: self.amounts[c] / reactive_total for c in REACTIVE_CLASSES}

    # --------------------------------------------------------------- eqs 14-16
    def carry_over(self, final_conc: Dict[str, float], v_final: float) -> CarryOver:
        """Molar amounts of solid species to seed the next cycle (eqs 14-16)."""
        Vf = v_final
        active = (
            final_conc["AA0.Resin"]
            + final_conc["AA.AA0.Resin"]
            + final_conc["DAA.AA0.Resin"]
        ) * Vf
        capped = final_conc["CAP.AA0.Resin"] * Vf
        inert = final_conc["IN.Resin"] * Vf
        return CarryOver(active=active, capped=capped, inert=inert)

    @property
    def reactive_total(self) -> float:
        """Current cumulative moles of still-reactive (target+deletion+isomer)."""
        return sum(self.amounts[c] for c in REACTIVE_CLASSES)
