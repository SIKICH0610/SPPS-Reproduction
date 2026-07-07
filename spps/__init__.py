"""
spps
====
A simulation framework for the Solid-Phase Peptide Synthesis (SPPS) process,
reconstructed from:

    Walsh, Groh, Berglund, Wang, Agrawal, Smith, Viswanath, Laird & Gounaris,
    "Simulation-Based Optimization of the Solid-Phase Peptide Synthesis Process",
    Org. Process Res. Dev. (2026).  DOI: 10.1021/acs.oprd.6c00042

This package currently implements the FORWARD problem: given a recipe (reagent
charges and reaction times per cycle), simulate the reaction network and report
cost, throughput, purity and yield.  The optimization layer will be added on top
of this simulator.

Typical use
-----------
    from spps import PeptideBuild, ProcessParameters, SPPSBuildSimulator

    build = PeptideBuild.from_labels(["AA-SM", "AA-FN", "AA-MF", "AA-FM", "AA-SN"])
    result = SPPSBuildSimulator(build).run()
    print(result.metrics)

Module map
----------
    species       species registry (names <-> state-vector indices)
    reactions     Reaction / ReactionNetwork (Table 2 chemistry)
    kinetics      rate constants + the 12 reference amino-acid types (Table 4)
    config        input dataclasses (Table 1 parameters)
    phases        phase definitions & initial conditions (Table 3)
    pseudospecies five-class bookkeeping (eqs. 14-22)
    simulator     the ODE forward model (eqs. 11-13)
    metrics       cost/throughput/purity/yield/PMI (eqs. 1-10)
    results       result dataclasses
    plotting      Figure 3 / Figure 4 reproductions
"""

from __future__ import annotations

# Configuration / inputs
from .config import (
    CycleConditions,
    PeptideBuild,
    ProcessParameters,
)

# Kinetics
from .kinetics import (
    AMINO_ACID_TYPES,
    AminoAcidType,
    RateConstants,
    amino_acid,
)

# Core chemistry
from .reactions import (
    Reaction,
    ReactionNetwork,
    build_activation_network,
    build_full_network,
)
from .species import DEFAULT_REGISTRY, SpeciesRegistry

# Simulation
from .pseudospecies import PseudospeciesTracker
from .simulator import SPPSBuildSimulator, SPPSCycleSimulator

# Results & metrics
from .metrics import compute_build_metrics
from .results import BuildMetrics, BuildResult, CycleResult, PhaseTrajectory

__all__ = [
    # config
    "CycleConditions", "ProcessParameters", "PeptideBuild",
    # kinetics
    "AminoAcidType", "RateConstants", "amino_acid", "AMINO_ACID_TYPES",
    # chemistry
    "Reaction", "ReactionNetwork", "build_full_network",
    "build_activation_network", "SpeciesRegistry", "DEFAULT_REGISTRY",
    # simulation
    "SPPSCycleSimulator", "SPPSBuildSimulator", "PseudospeciesTracker",
    # results / metrics
    "CycleResult", "BuildResult", "BuildMetrics", "PhaseTrajectory",
    "compute_build_metrics",
]

__version__ = "0.1.0"
