"""
metrics.py
==========
Build-level performance metrics (eqs. 1-10, plus the coupling PMI).

Given the per-cycle results and the cumulative five-class amounts at the end of
the build, this module computes the four headline metrics the framework
optimizes over -- cost, throughput, purity, yield -- together with the
sustainability proxy PMI.

All formulas are tagged with their paper equation number.
"""

from __future__ import annotations

from typing import Dict, List

from .config import CycleConditions, ProcessParameters
from .results import BuildMetrics, CycleResult


def total_time(
    cycle_results: List[CycleResult],
    process: ProcessParameters,
) -> float:
    """t^total = sum_i t^cycle_i + t^over   (eq. 3).

    Each ``t^cycle_i`` already bundles reaction time and post-cycle processing
    (eqs. 1-2, computed when the cycle was simulated).
    """
    return sum(cr.t_cycle for cr in cycle_results) + process.t_overhead


def raw_material_cost(
    cycles: List[CycleConditions],
    process: ProcessParameters,
) -> float:
    """C^RM (eq. 6): per-cycle reagent + solvent costs, plus the fixed resin cost.

        C^RM = sum_i ( sum_j sigma_{j,i} E_{j,i} nu^resin + c_i^solvent )
               + sigma^resin * nu^resin / l^resin
    """
    nu = process.resin_total_mol
    variable = 0.0
    for cyc in cycles:
        reagent_cost = (
            cyc.price_aa * cyc.e_aa
            + cyc.price_oxyma * cyc.e_oxyma
            + cyc.price_dic * cyc.e_dic
        ) * nu
        variable += reagent_cost + cyc.solvent_cost

    # Fixed resin cost: (price per kg) * (kg of resin) = sigma^resin * nu / l^resin.
    resin_mass = nu / process.resin_loading
    fixed = process.resin_price * resin_mass
    return variable + fixed


def operation_cost(t_total: float, process: ProcessParameters) -> float:
    """C^OP = c^EQ * t^total   (eq. 7)."""
    return process.equip_cost_per_h * t_total


def coupling_pmi(
    cycles: List[CycleConditions],
    process: ProcessParameters,
    product_mol: float,
) -> float:
    """A molar-basis "coupling PMI" proxy (paper: sustainability metric).

    True PMI is a *mass* ratio (mass of inputs / mass of product).  Reproducing
    that exactly needs molar masses for every reagent and the product, which
    depend on the specific peptide and are not part of the forward-problem
    inputs here.  We therefore report a transparent molar proxy:

        PMI_molar = (nu^resin + sum_i sum_j E_{j,i} nu^resin) / n_N^target

    i.e. total moles of resin + charged reagents per mole of product.  Swap in
    molar masses if a true mass PMI is required; the structure is identical.
    """
    if product_mol <= 0.0:
        return float("inf")
    nu = process.resin_total_mol
    reagent_mol = sum((c.e_aa + c.e_oxyma + c.e_dic) * nu for c in cycles)
    return (nu + reagent_mol) / product_mol


def compute_build_metrics(
    cycles: List[CycleConditions],
    process: ProcessParameters,
    cycle_results: List[CycleResult],
    pseudospecies_mol: Dict[str, float],
) -> BuildMetrics:
    """Assemble all build metrics from the simulated cycles.

    Parameters
    ----------
    pseudospecies_mol:
        Cumulative five-class amounts (mol) at the end of the final cycle.
    """
    n_target = pseudospecies_mol["target"]
    n_isomer = pseudospecies_mol["isomer"]
    n_deletion = pseudospecies_mol["deletion"]
    n_capped = pseudospecies_mol["capped"]

    # --- times (eqs. 1-3) --------------------------------------------------- #
    t_total = total_time(cycle_results, process)
    t_rxn_total = sum(cr.t_rxn for cr in cycle_results)

    # --- throughput (eq. 4) ------------------------------------------------- #
    throughput = n_target / t_total if t_total > 0 else 0.0

    # --- costs (eqs. 5-8) --------------------------------------------------- #
    c_rm = raw_material_cost(cycles, process)
    c_op = operation_cost(t_total, process)
    c_total = c_rm + c_op
    cost_per_product = c_total / n_target if n_target > 0 else float("inf")

    # --- quality (eqs. 9-10) ------------------------------------------------ #
    yield_ = n_target / process.resin_total_mol if process.resin_total_mol > 0 else 0.0
    purity_denom = n_target + n_isomer + n_deletion + n_capped
    purity = n_target / purity_denom if purity_denom > 0 else 0.0

    # --- sustainability proxy ---------------------------------------------- #
    pmi = coupling_pmi(cycles, process, n_target)

    return BuildMetrics(
        total_time=t_total,
        total_reaction_time=t_rxn_total,
        throughput=throughput,
        cost=cost_per_product,
        cost_total=c_total,
        cost_raw_material=c_rm,
        cost_operation=c_op,
        purity=purity,
        yield_=yield_,
        pmi=pmi,
        product_mol=n_target,
    )
