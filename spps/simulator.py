"""
simulator.py
============
The forward model: integrate the SPPS kinetic ODEs cycle by cycle.

Two classes:

* :class:`SPPSCycleSimulator` -- simulates ONE cycle (phases A1 -> A2 -> C2 ->
  C3) given the incoming resin state, and returns the time-resolved profiles and
  the end-of-cycle resin composition.
* :class:`SPPSBuildSimulator` -- runs an entire N-cycle build: it chains cycles
  together (draining the liquid and carrying the solid resin forward), applies
  the five-class bookkeeping between cycles, and finally computes the build
  metrics.

The governing equations integrated in every phase are the paper's eqs. 12-13:

    d[s]/dt = (F_in / V) * ([s]_in - [s]) + sum_r psi_{sr} R_r      (species)
    dV/dt   = F_in - F_out                                          (volume)

with the Reactor-C conversion (eq. 11) feeding the pseudo-inhibition factor of
the coupling reactions.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

import numpy as np
from scipy.integrate import solve_ivp

from .config import CycleConditions, PeptideBuild, ProcessParameters
from .metrics import compute_build_metrics
from .phases import (
    Phase,
    reactor_a_initial_concentrations,
    reactor_c_initial_concentrations,
    reactor_c_initial_volume,
)
from .pseudospecies import ALL_CLASSES, CarryOver, PseudospeciesTracker
from .reactions import (
    ReactionNetwork,
    build_activation_network,
    build_full_network,
)
from .results import BuildResult, CycleResult, PhaseTrajectory
from .species import DEFAULT_REGISTRY, SpeciesRegistry


# A tiny positive floor for the reactor volume, to avoid division by zero in the
# inflow term as Reactor A empties during discharge.
_V_FLOOR = 1e-12


class SPPSCycleSimulator:
    """Simulate a single SPPS cycle (Reactor A pre-activation + Reactor C coupling)."""

    def __init__(
        self,
        process: ProcessParameters,
        registry: Optional[SpeciesRegistry] = None,
    ) -> None:
        self.process = process
        self.registry = registry or DEFAULT_REGISTRY

        # Reaction networks: activation only (Reactor A) and the full set
        # (Reactor C, where coupling also happens).  Compiled once and reused.
        self.activation_net: ReactionNetwork = build_activation_network(self.registry)
        self.full_net: ReactionNetwork = build_full_network(self.registry)

        # Cache frequently used indices.
        self._idx_active = self.registry.index("AA0.Resin")
        self._idx_correct = self.registry.index("AA.AA0.Resin")
        self._idx_isomer = self.registry.index("DAA.AA0.Resin")
        self._n = self.registry.n_species

    # ------------------------------------------------------------------ ODE
    def _make_rhs(
        self,
        network: ReactionNetwork,
        k_vec: np.ndarray,
        f_in: float,
        f_out: float,
        inlet_fn: Optional[Callable[[float], np.ndarray]],
        coupling: bool,
    ) -> Callable[[float, np.ndarray], np.ndarray]:
        """Build the right-hand side function for ``solve_ivp`` for one phase.

        The returned callable maps ``(t, y)`` to ``dy/dt`` where the state ``y``
        is the concentration vector with the reactor volume appended as the last
        element.
        """
        n = self._n
        S = network.S
        idx_a, idx_b = self._idx_active, self._idx_correct

        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            c = y[:n]
            volume = y[n]
            v_eff = volume if volume > _V_FLOOR else _V_FLOOR

            # Reactor-C conversion xi (eq. 11) drives the inhibition factor.
            if coupling:
                a = c[idx_a]          # active sites still uncoupled
                b = c[idx_b]          # correctly coupled this cycle
                denom = a + b
                xi = 1.0 - a / denom if denom > 1e-30 else 0.0
                # Numerical guard: keep xi inside [0, 1].
                if xi < 0.0:
                    xi = 0.0
                elif xi > 1.0:
                    xi = 1.0
            else:
                xi = 0.0

            # Reaction term  sum_r psi_{sr} R_r  =  S @ R.
            R = network.rates(c, k_vec, xi)
            dc = S @ R

            # Inflow term  (F_in / V) ([s]_in - [s])  (eq. 12).  Zero when
            # F_in == 0, so the same expression covers all four phases.
            if f_in != 0.0:
                c_in = inlet_fn(t) if inlet_fn is not None else 0.0
                dc = dc + (f_in / v_eff) * (c_in - c)

            dy = np.empty(n + 1, dtype=float)
            dy[:n] = dc
            dy[n] = f_in - f_out          # volume balance (eq. 13)
            return dy

        return rhs

    def _integrate(
        self,
        network: ReactionNetwork,
        k_vec: np.ndarray,
        c0: np.ndarray,
        v0: float,
        duration: float,
        *,
        f_in: float = 0.0,
        f_out: float = 0.0,
        inlet_fn: Optional[Callable[[float], np.ndarray]] = None,
        coupling: bool = False,
        n_out: int = 60,
        dense: bool = False,
    ):
        """Integrate one phase over local time ``[0, duration]``.

        Returns the SciPy solution object (with ``dense_output`` when ``dense``).
        """
        rhs = self._make_rhs(network, k_vec, f_in, f_out, inlet_fn, coupling)
        y0 = np.concatenate([c0, [v0]])
        t_eval = np.linspace(0.0, duration, n_out) if not dense else None
        sol = solve_ivp(
            rhs,
            (0.0, duration),
            y0,
            method=self.process.integrator,
            rtol=self.process.rtol,
            atol=self.process.atol,
            max_step=self.process.max_step,
            t_eval=t_eval,
            dense_output=dense,
        )
        if not sol.success:
            raise RuntimeError(f"ODE integration failed: {sol.message}")
        return sol

    # ----------------------------------------------------------- one cycle
    def simulate_cycle(
        self,
        cycle: CycleConditions,
        carry_over: CarryOver,
        v_c_init: float,
        index: int,
    ) -> CycleResult:
        """Simulate one full cycle and return its :class:`CycleResult`.

        Parameters
        ----------
        carry_over:
            Molar amounts of active/capped/inert resin entering this cycle
            (clean resin for cycle 1).
        v_c_init:
            Reactor C initial solvent volume for this cycle (eq. 17 swelling).
        index:
            1-based cycle number (for labelling the result).
        """
        reg = self.registry
        n = self._n

        # Rate constants for this cycle's amino-acid type.
        k_full = self.full_net.rate_constant_vector(
            cycle.rate_constants(self.process.base_rate_constants).as_dict()
        )
        k_act = self.activation_net.rate_constant_vector(
            cycle.rate_constants(self.process.base_rate_constants).as_dict()
        )

        # ---- Phase A1: activation alone in Reactor A ---------------------- #
        c_a0 = reactor_a_initial_concentrations(cycle, self.process, reg)
        v_a0 = self.process.v_a_init
        sol_a1 = self._integrate(
            self.activation_net, k_act, c_a0, v_a0, cycle.t_p1,
            coupling=False, n_out=60,
        )
        c_a1_end = sol_a1.y[:n, -1]
        v_a1_end = sol_a1.y[n, -1]          # == v_a0 (no flow in A1)

        # ---- Phase A2: Reactor A discharges over t_p2 --------------------- #
        # Constant outflow empties Reactor A in exactly t_p2 hours.
        f_out_a2 = v_a1_end / cycle.t_p2
        sol_a2 = self._integrate(
            self.activation_net, k_act, c_a1_end, v_a1_end, cycle.t_p2,
            f_out=f_out_a2, coupling=False, dense=True,
        )

        # The discharge composition feeding Reactor C is Reactor A's current
        # concentration; interpolate it from the dense A2 solution.
        def inlet_fn(t: float) -> np.ndarray:
            tau = 0.0 if t < 0.0 else (cycle.t_p2 if t > cycle.t_p2 else t)
            return sol_a2.sol(tau)[:n]

        # ---- Phase C2: Reactor C charged from A (coupling begins) --------- #
        c_c0 = reactor_c_initial_concentrations(cycle, carry_over, v_c_init, reg)
        f_in_c2 = v_a1_end / cycle.t_p2     # mirrors A2's outflow
        sol_c2 = self._integrate(
            self.full_net, k_full, c_c0, v_c_init, cycle.t_p2,
            f_in=f_in_c2, inlet_fn=inlet_fn, coupling=True, n_out=60,
        )
        c_c2_end = sol_c2.y[:n, -1]
        v_c2_end = sol_c2.y[n, -1]

        # ---- Phase C3: free coupling to completion ------------------------ #
        sol_c3 = self._integrate(
            self.full_net, k_full, c_c2_end, v_c2_end, cycle.t_p3,
            coupling=True, n_out=120,
        )
        c_final = sol_c3.y[:n, -1]
        v_final = sol_c3.y[n, -1]

        # Phase A2 was integrated with dense output (no fixed t_eval), so sample
        # it onto a regular grid for storage/plotting -- using the SAME grid for
        # both time and concentrations so their lengths always match.
        t_a2 = np.linspace(0.0, cycle.t_p2, 30)
        y_a2 = sol_a2.sol(t_a2)

        # ---- Package time-resolved trajectories (offset to a cycle clock) - #
        trajectories = {
            Phase.A1.value: PhaseTrajectory(
                "A1", "A", sol_a1.t, sol_a1.y[:n], sol_a1.y[n]),
            Phase.A2.value: PhaseTrajectory(
                "A2", "A", t_a2 + cycle.t_p1, y_a2[:n], y_a2[n]),
            Phase.C2.value: PhaseTrajectory(
                "C2", "C", sol_c2.t + cycle.t_p1, sol_c2.y[:n], sol_c2.y[n]),
            Phase.C3.value: PhaseTrajectory(
                "C3", "C", sol_c3.t + cycle.t_p1 + cycle.t_p2,
                sol_c3.y[:n], sol_c3.y[n]),
        }

        # ---- End-of-cycle quantities -------------------------------------- #
        final_conc = reg.to_dict(c_final)
        coupled_mol = (final_conc["AA.AA0.Resin"] + final_conc["DAA.AA0.Resin"]) * v_final
        initial_active = carry_over.active
        conversion = coupled_mol / initial_active if initial_active > 0 else 0.0

        t_rxn = cycle.t_p1 + cycle.t_p2 + cycle.t_p3          # eq. 1
        t_cycle = t_rxn + cycle.t_pcp                          # eq. 2

        return CycleResult(
            index=index,
            amino_acid_label=cycle.amino_acid.label,
            trajectories=trajectories,
            final_concentrations=final_conc,
            final_volume=float(v_final),
            pseudospecies_mol={},          # filled in by the build simulator
            conversion=float(conversion),
            initial_active_mol=float(initial_active),
            t_rxn=float(t_rxn),
            t_cycle=float(t_cycle),
        )

class SPPSBuildSimulator:
    """Simulate a complete N-cycle peptide build (the full forward problem)."""

    def __init__(
        self,
        build: PeptideBuild,
        registry: Optional[SpeciesRegistry] = None,
    ) -> None:
        self.build = build
        self.registry = registry or DEFAULT_REGISTRY
        self.cycle_sim = SPPSCycleSimulator(build.process, self.registry)

    def run(self) -> BuildResult:
        """Run every cycle in order and return the assembled :class:`BuildResult`."""
        process = self.build.process
        cycles = self.build.cycles
        nu = process.resin_total_mol

        tracker = PseudospeciesTracker()       # clean resin: gamma_target = 1
        # Cycle 1 starts on clean resin: all sites active, none capped/inert.
        carry = CarryOver(active=nu, capped=0.0, inert=0.0)

        cycle_results: List[CycleResult] = []
        resin_evolution: Dict[str, List[float]] = {c: [] for c in ALL_CLASSES}

        for i, cyc in enumerate(cycles, start=1):
            v_c_init = reactor_c_initial_volume(process, cycles, i)   # eq. 17

            cr = self.cycle_sim.simulate_cycle(cyc, carry, v_c_init, i)

            # Five-class allocation (eqs. 18-22) uses the START-of-cycle gamma.
            n_b = tracker.allocate(cr.final_concentrations, cr.final_volume)
            cr.pseudospecies_mol = n_b
            for cls in ALL_CLASSES:
                resin_evolution[cls].append(n_b[cls] / nu)

            # Prepare the next cycle: carry over solids (eqs. 14-16) and refresh
            # the active-site fractions (gamma) for the upcoming cycle.
            carry = tracker.carry_over(cr.final_concentrations, cr.final_volume)
            tracker.update_gamma()

            cycle_results.append(cr)

        metrics = compute_build_metrics(cycles, process, cycle_results, tracker.amounts)

        return BuildResult(
            cycles=cycle_results,
            metrics=metrics,
            resin_evolution={k: np.array(v) for k, v in resin_evolution.items()},
        )
