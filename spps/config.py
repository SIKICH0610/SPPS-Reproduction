"""
config.py
=========
Input data structures for a peptide build (the parameters of Table 1).

These dataclasses are the *inputs* to the forward simulator.  They are split so
that responsibilities are clear:

* :class:`CycleConditions`   -- everything that can differ from cycle to cycle
  (the reagent charges, reaction times, amino-acid type, prices, swelling...).
  In the optimization stage (added later) the design variables live here.
* :class:`ProcessParameters` -- build-wide constants (resin amount/loading,
  Reactor A volume, fixed overhead time, equipment cost, integrator settings).
* :class:`PeptideBuild`      -- a process plus the ordered list of cycles; this
  is the single object handed to the simulator.

Units follow kinetics.py: time in hours, volume in litres, concentration in M,
amounts in moles, prices in monetary units per mole (or per kg for the resin).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from .kinetics import AminoAcidType, RateConstants, amino_acid


# Standard protocol activation/transfer times (paper: 20 min and 10 min),
# expressed in hours for our canonical time unit.
DEFAULT_TP1_H = 20.0 / 60.0   # Phase A1 duration (activation in Reactor A)
DEFAULT_TP2_H = 10.0 / 60.0   # Phase A2/C2 duration (transfer A -> C)

# Standard-protocol Phase C3 (coupling) durations by coupling speed, in hours.
# The paper targets ~99.5% conversion at "approximately 24, 6 and 0.5 h" for
# slow / moderate / fast couplers, with a hard 2 h minimum for batch sampling.
STANDARD_TP3_H = {"S": 23.5, "M": 6.0, "F": 2.0}


def standard_tp3(amino_acid_type) -> float:
    """Standard-protocol coupling time (Phase C3, hours) for an amino-acid type."""
    return STANDARD_TP3_H[amino_acid_type.coupling]


@dataclass
class CycleConditions:
    """Operating conditions for a single SPPS cycle.

    Parameters
    ----------
    amino_acid:
        The :class:`~spps.kinetics.AminoAcidType` added in this cycle.
    e_aa, e_oxyma, e_dic:
        Equivalents charged into Reactor A, i.e. moles of reagent per mole of
        resin sites (``E_{j,i}`` in the paper).  These are the main design
        variables in the optimization stage.
    t_p3:
        Duration of Phase C3 (the free coupling time), in hours.  Also a design
        variable in the optimization stage.
    t_p1, t_p2:
        Durations of Phases A1 and A2/C2 (hours).  Fixed by protocol by default.
    t_pcp:
        Post-cycle processing time (washes etc.), in hours.
    rho:
        Resin swelling coefficient for this cycle (litres of retained solvent
        per mole of resin), ``rho_i`` in eq. 17.
    water_wt:
        Water contamination in the amino-acid charge as a weight fraction
        (``omega^ww``); seeds Phase A1 with a little H2O.
    pip_conc:
        Residual piperidine concentration in Reactor C at the start of the cycle
        (``mu^pip``), in M.
    price_aa, price_oxyma, price_dic:
        Per-mole prices of the three raw materials in this cycle (``sigma_{j,i}``).
        The amino-acid price is allowed to vary by cycle; Oxyma/DIC are usually
        constant.
    solvent_cost:
        Total solvent cost charged to this cycle (``c_i^solvent``).
    """

    amino_acid: AminoAcidType

    # design variables -------------------------------------------------------
    e_aa: float = 2.0
    e_oxyma: float = 2.0
    e_dic: float = 2.0
    t_p3: float = 6.0

    # protocol times ---------------------------------------------------------
    t_p1: float = DEFAULT_TP1_H
    t_p2: float = DEFAULT_TP2_H
    t_pcp: float = 1.0

    # physical / chemical ----------------------------------------------------
    rho: float = 0.2          # swelling coefficient (L per mol resin)
    water_wt: float = 0.005   # 0.5 wt% water in the AA charge
    pip_conc: float = 0.0     # residual piperidine (M)

    # economics --------------------------------------------------------------
    price_aa: float = 1.0
    price_oxyma: float = 0.2
    price_dic: float = 0.2
    solvent_cost: float = 0.10

    def rate_constants(self, base: Optional[RateConstants] = None) -> RateConstants:
        """Rate constants for this cycle's amino-acid type."""
        return self.amino_acid.rate_constants(base)


@dataclass
class ProcessParameters:
    """Build-wide constants shared by every cycle.

    Parameters
    ----------
    resin_total_mol:
        Total moles of resin sites loaded (``nu^resin``).  Using 1.0 makes all
        molar amounts read as "per mole of resin" (i.e. equivalents).
    resin_loading:
        Resin loading ``l^resin`` in mol sites per kg of resin; used to convert
        the resin amount into a mass for costing.
    v_a_init:
        Initial solvent volume in Reactor A each cycle (litres, ``V^{A,init}``).
    rho0:
        Pre-cycle swelling (``rho_1`` contribution): solvent the resin retains
        from the very first deprotection/wash before cycle 1.  Sets the initial
        Reactor C volume.  (Per-cycle increments come from ``CycleConditions.rho``.)
    resin_price:
        Per-kg price of resin (``sigma^resin``).
    equip_cost_per_h:
        Equipment cost per hour of total build time (``c^EQ``).
    t_overhead:
        Fixed overhead time for the whole build (``t^over``): cleaning, drying,
        logistics -- independent of the number of cycles.
    base_rate_constants:
        The amino-acid-independent baseline; each cycle specialises it.
    integrator / rtol / atol / max_step:
        SciPy ``solve_ivp`` settings.  ``BDF`` is a good default for this stiff
        kinetic system (cf. the paper's reference to stiff ODE integrators).
    """

    resin_total_mol: float = 1.0
    resin_loading: float = 0.5          # mol/kg
    v_a_init: float = 5.0               # L
    rho0: float = 4.0                   # L per mol resin (initial swelling)
    resin_price: float = 5.0            # per kg
    equip_cost_per_h: float = 0.05      # per hour
    t_overhead: float = 0.0             # hours

    base_rate_constants: RateConstants = field(default_factory=RateConstants.baseline)

    integrator: str = "BDF"
    rtol: float = 1e-7
    atol: float = 1e-10
    max_step: float = 0.5               # hours; keeps fast transients resolved


@dataclass
class PeptideBuild:
    """A complete forward-problem specification: process + ordered cycles."""

    process: ProcessParameters
    cycles: List[CycleConditions]

    @property
    def n_cycles(self) -> int:
        return len(self.cycles)

    # Convenience constructors ------------------------------------------------
    @classmethod
    def from_labels(
        cls,
        labels: List[str],
        process: Optional[ProcessParameters] = None,
        auto_tp3: bool = True,
        **cycle_kwargs,
    ) -> "PeptideBuild":
        """Build from a list of amino-acid labels, e.g. ``["AA-SM", "AA-FN"]``.

        Any keyword arguments are forwarded to every :class:`CycleConditions`
        (handy for sweeping a single setting across all cycles in a quick test).

        If ``auto_tp3`` is true and ``t_p3`` is not supplied explicitly, each
        cycle's coupling time is set to the standard-protocol value for that
        amino acid's coupling speed (:func:`standard_tp3`).
        """
        process = process or ProcessParameters()
        cycles = []
        for lbl in labels:
            aa = amino_acid(lbl)
            kwargs = dict(cycle_kwargs)
            if auto_tp3 and "t_p3" not in kwargs:
                kwargs["t_p3"] = standard_tp3(aa)
            cycles.append(CycleConditions(amino_acid=aa, **kwargs))
        return cls(process=process, cycles=cycles)
