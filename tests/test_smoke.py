"""
Smoke / sanity tests for the SPPS forward simulator.

These do not check against the paper's exact numbers (the rate constants here are
illustrative).  Instead they verify structural invariants that must hold for any
valid run:

* the simulation completes and returns finite metrics;
* purity and yield are valid fractions in [0, 1];
* resin-site mass is conserved -- the five pseudospecies always sum to the
  initial resin amount (no sites created or destroyed);
* multi-cycle builds run and the product is non-increasing in a sensible way.

Run with either ``pytest`` or directly: ``python tests/test_smoke.py``.
"""

from __future__ import annotations

import math
import os
import sys

# Allow running directly (``python tests/test_smoke.py``) as well as via pytest.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from spps import (
    CycleConditions,
    PeptideBuild,
    ProcessParameters,
    SPPSBuildSimulator,
    amino_acid,
)
from spps.pseudospecies import ALL_CLASSES
from spps.reactions import build_full_network
from spps.species import DEFAULT_REGISTRY


def _single(label: str = "AA-MM") -> "BuildResult":
    process = ProcessParameters(t_overhead=0.0, resin_price=0.0)
    build = PeptideBuild(process=process,
                         cycles=[CycleConditions(amino_acid=amino_acid(label))])
    return SPPSBuildSimulator(build).run()


def test_single_cycle_runs_and_metrics_finite():
    """A single cycle produces finite, sensible metrics."""
    m = _single().metrics
    assert math.isfinite(m.purity)
    assert math.isfinite(m.yield_)
    assert math.isfinite(m.throughput)
    assert math.isfinite(m.cost)
    assert 0.0 <= m.purity <= 1.0
    assert 0.0 <= m.yield_ <= 1.0


def test_resin_mass_conserved_single_cycle():
    """The five pseudospecies sum to the initial resin amount (site balance).

    The default process uses resin_total_mol = 1.0, so the classes must sum to 1.
    """
    res = _single()
    total = sum(res.cycles[0].pseudospecies_mol[c] for c in ALL_CLASSES)
    assert math.isclose(total, 1.0, rel_tol=1e-3), f"sites not conserved: {total}"


def test_resin_mass_conserved_multi_cycle():
    """Site balance must hold after every cycle of a multi-cycle build."""
    build = PeptideBuild.from_labels(["AA-SM", "AA-FN", "AA-MF", "AA-FM", "AA-SN"])
    res = SPPSBuildSimulator(build).run()
    for cr in res.cycles:
        total = sum(cr.pseudospecies_mol[c] for c in ALL_CLASSES)
        assert math.isclose(total, 1.0, rel_tol=1e-3), (
            f"cycle {cr.index}: sites not conserved ({total})")


def test_stoichiometry_conserves_resin_sites():
    """Every reaction's net change in total resin sites is zero."""
    reg = DEFAULT_REGISTRY
    net = build_full_network(reg)
    solid_rows = reg.solid_idx
    # Column sum over solid species of the stoichiometric matrix must be 0.
    col_sums = net.S[solid_rows, :].sum(axis=0)
    assert all(abs(x) < 1e-12 for x in col_sums), col_sums


def test_purity_orders_with_isomer_rate():
    """Faster isomer formation should not increase purity (AA-MN >= AA-MF)."""
    p_none = _single("AA-MN").metrics.purity
    p_fast = _single("AA-MF").metrics.purity
    assert p_none >= p_fast


if __name__ == "__main__":
    # Allow running without pytest.
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("all smoke tests passed")
