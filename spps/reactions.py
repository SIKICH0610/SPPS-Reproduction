"""
reactions.py
============
The SPPS reaction network: the chemistry of Table 2 expressed as data.

A :class:`Reaction` records *what reacts into what* (stoichiometry) and *how
fast* (rate law).  A :class:`ReactionNetwork` is an ordered collection of
reactions that, given a :class:`~spps.species.SpeciesRegistry`, compiles itself
into:

* a stoichiometric matrix ``S`` of shape ``(n_species, n_reactions)`` where
  ``S[s, r] = psi_{sr}`` is the net production (+) / consumption (-) of species
  ``s`` by reaction ``r`` (the symbol ``psi`` in the paper); and
* the bookkeeping needed to evaluate the rate vector ``R(c)`` quickly.

With those, the reaction contribution to the species ODE (the sum term in the
paper's eq. 12) is simply the matrix-vector product ``S @ R``.

Rate laws
---------
All rate laws are *elementary* (mass-action): the rate is the rate constant
times the product of the reactant concentrations.  The five resin-coupling
reactions ``rc1..rc5`` carry an extra *pseudo-inhibition* factor that models how
reagents struggle to reach active sites as the bead fills up:

* ``rc1..rc4``  multiply by ``(1 - xi)``
* ``rc5``       multiplies by ``(1 - xi)**2``

where ``xi`` is the Reactor-C conversion defined in eq. 11 (computed by the
simulator and passed in).

Note on ra13
------------
Table 2 prints reaction ra13 as ``DAA.DIC + Oxyma -> DAA.DIC + Urea``, which is
chemically inconsistent (the reactant is unchanged).  The surrounding text
states ra13 forms "the D-isomer activated ester and additional urea".  We
therefore implement the text-consistent version
``DAA.DIC + Oxyma -> DAA.Oxyma + Urea`` (the D-isomer analogue of ra2).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .species import SpeciesRegistry


# Inhibition flavours for the (1 - xi) factor on resin-coupling reactions.
INHIB_NONE = "none"     # ordinary mass-action, no inhibition factor
INHIB_LIN = "linear"    # multiply rate by (1 - xi)
INHIB_SQ = "square"     # multiply rate by (1 - xi)**2


@dataclass(frozen=True)
class Reaction:
    """A single elementary reaction with a mass-action rate law.

    Parameters
    ----------
    name:
        Identifier such as ``"ra1"`` or ``"rc5"``.
    reactants:
        ``{species_name: order}``.  These appear in the rate law as
        ``prod(c[species]**order)`` AND are consumed from the stoichiometry.
        A species may legitimately also appear in ``products`` (e.g. Oxyma in
        the cleaving reactions rc10-rc12 acts catalytically: it sets the rate
        but its net stoichiometry is zero).
    products:
        ``{species_name: order}`` produced by the reaction.
    k_key:
        Name of the rate constant in the kinetics table (e.g. ``"ka1"``).
    inhibition:
        One of ``INHIB_NONE`` / ``INHIB_LIN`` / ``INHIB_SQ``.
    """

    name: str
    reactants: Dict[str, float]
    products: Dict[str, float]
    k_key: str
    inhibition: str = INHIB_NONE


class ReactionNetwork:
    """An ordered set of reactions compiled against a species registry."""

    def __init__(self, reactions: List[Reaction], registry: SpeciesRegistry) -> None:
        self.reactions: List[Reaction] = list(reactions)
        self.registry = registry
        self._compile()

    # ----------------------------------------------------------- compilation
    def _compile(self) -> None:
        """Pre-build the stoichiometric matrix and per-reaction rate metadata.

        Doing this once (rather than inside the ODE right-hand side) keeps the
        integration loop fast and free of dictionary look-ups.
        """
        n_s = self.registry.n_species
        n_r = len(self.reactions)

        # Net stoichiometry matrix S[species, reaction] = psi_{sr}.
        self.S = np.zeros((n_s, n_r), dtype=float)

        # Per-reaction arrays describing the rate-law reactants.
        self._rx_reactant_idx: List[np.ndarray] = []
        self._rx_reactant_ord: List[np.ndarray] = []
        self._rx_k_key: List[str] = []
        self._rx_inhib: List[str] = []

        for r, rxn in enumerate(self.reactions):
            # Net stoichiometry: products add, reactants subtract.
            for name, coeff in rxn.products.items():
                self.S[self.registry.index(name), r] += coeff
            for name, coeff in rxn.reactants.items():
                self.S[self.registry.index(name), r] -= coeff

            # Rate-law reactant indices/orders (order = the value in the dict).
            idx = np.array([self.registry.index(n) for n in rxn.reactants], dtype=int)
            order = np.array(list(rxn.reactants.values()), dtype=float)
            self._rx_reactant_idx.append(idx)
            self._rx_reactant_ord.append(order)
            self._rx_k_key.append(rxn.k_key)
            self._rx_inhib.append(rxn.inhibition)

        self.n_reactions = n_r

    # ----------------------------------------------------------- evaluation
    def rate_constant_vector(self, k_table: Dict[str, float]) -> np.ndarray:
        """Resolve each reaction's ``k_key`` into a numeric array.

        Called once per cycle (constants are fixed during a cycle), so the ODE
        right-hand side can use a plain array instead of dictionary look-ups.
        """
        return np.array([k_table[key] for key in self._rx_k_key], dtype=float)

    def rates(self, c: np.ndarray, k_vec: np.ndarray, xi: float = 0.0) -> np.ndarray:
        """Evaluate the rate vector ``R`` at concentrations ``c``.

        Parameters
        ----------
        c:
            Concentration vector (length ``n_species``).
        k_vec:
            Rate constants aligned to the reactions (from
            :meth:`rate_constant_vector`).
        xi:
            Reactor-C conversion in [0, 1) for the inhibition factor.  Ignored by
            reactions whose inhibition is ``INHIB_NONE``.
        """
        R = np.empty(self.n_reactions, dtype=float)
        one_minus_xi = 1.0 - xi
        for r in range(self.n_reactions):
            idx = self._rx_reactant_idx[r]
            order = self._rx_reactant_ord[r]
            # Mass-action core: k * prod(c_i ** order_i).
            # np.prod over an empty array returns 1.0, which is correct for a
            # reaction with no concentration-dependent reactants.
            rate = k_vec[r] * np.prod(np.power(c[idx], order))

            inhib = self._rx_inhib[r]
            if inhib == INHIB_LIN:
                rate *= one_minus_xi
            elif inhib == INHIB_SQ:
                rate *= one_minus_xi * one_minus_xi

            R[r] = rate
        return R


# --------------------------------------------------------------------------- #
# Factory functions that build the actual SPPS reaction sets (Table 2).
# Keeping the chemistry here, as data, means the kinetics live entirely in
# kinetics.py and the structure entirely here.
# --------------------------------------------------------------------------- #

def build_activation_reactions() -> List[Reaction]:
    """Return the 13 activation reactions of set R^A (Table 2, top block).

    These occur in BOTH reactors (activation continues in Reactor C during
    coupling).  ra4 is reversible and is represented as two reactions
    (``ra4`` forward and ``ra4rev`` reverse).
    """
    return [
        # --- desired activation -------------------------------------------- #
        Reaction("ra1", {"AA": 1, "DIC": 1}, {"AA.DIC": 1}, "ka1"),
        Reaction("ra2", {"AA.DIC": 1, "Oxyma": 1}, {"AA.Oxyma": 1, "Urea": 1}, "ka2"),
        # --- water decomposition of the activated intermediate ------------- #
        Reaction("ra3", {"AA.DIC": 1, "H2O": 1}, {"AA": 1, "Urea": 1}, "ka3"),
        # --- Oxyma/DIC adduct -> cyclic byproduct + HCN (reversible step) --- #
        Reaction("ra4", {"Oxyma": 1, "DIC": 1}, {"Oxyma.DIC": 1}, "ka4"),
        Reaction("ra4rev", {"Oxyma.DIC": 1}, {"Oxyma": 1, "DIC": 1}, "ka4rev"),
        Reaction("ra5", {"Oxyma.DIC": 1}, {"Cyclic": 1, "HCN": 1}, "ka5"),
        # --- water decomposition of activated ester / adduct --------------- #
        Reaction("ra6", {"AA.Oxyma": 1, "H2O": 1}, {"AA": 1, "Oxyma": 1}, "ka6"),
        Reaction("ra7", {"Oxyma.DIC": 1, "H2O": 1}, {"Oxyma": 1, "Urea": 1}, "ka7"),
        # --- D-isomer (epimerization) generation & activation -------------- #
        Reaction("ra8", {"AA.Oxyma": 1}, {"DAA.Oxyma": 1}, "ka8"),   # ester epimerizes
        Reaction("ra9", {"AA.DIC": 1}, {"DAA.DIC": 1}, "ka9"),       # intermediate epimerizes
        Reaction("ra10", {"DAA.DIC": 1, "H2O": 1}, {"DAA": 1, "Urea": 1}, "ka10"),
        Reaction("ra11", {"DAA.Oxyma": 1, "H2O": 1}, {"DAA": 1, "Oxyma": 1}, "ka11"),
        Reaction("ra12", {"DAA": 1, "DIC": 1}, {"DAA.DIC": 1}, "ka12"),
        # ra13: text-consistent form (see module docstring).
        Reaction("ra13", {"DAA.DIC": 1, "Oxyma": 1}, {"DAA.Oxyma": 1, "Urea": 1}, "ka13"),
    ]


def build_coupling_reactions() -> List[Reaction]:
    """Return the 12 coupling reactions of set R^C (Table 2, bottom block).

    These occur in Reactor C only.  The first five act on resin active sites and
    therefore carry the pseudo-inhibition factor; rc5 uses the squared form.
    """
    return [
        # --- desired coupling (correct residue onto an active site) -------- #
        Reaction("rc1", {"AA.Oxyma": 1, "AA0.Resin": 1},
                 {"AA.AA0.Resin": 1, "Oxyma": 1}, "kc1", INHIB_LIN),
        Reaction("rc2", {"AA.DIC": 1, "AA0.Resin": 1},
                 {"AA.AA0.Resin": 1, "Urea": 1}, "kc2", INHIB_LIN),
        # --- undesired D-isomer coupling ----------------------------------- #
        Reaction("rc3", {"DAA.DIC": 1, "AA0.Resin": 1},
                 {"DAA.AA0.Resin": 1, "Urea": 1}, "kc3", INHIB_LIN),
        Reaction("rc4", {"DAA.Oxyma": 1, "AA0.Resin": 1},
                 {"DAA.AA0.Resin": 1, "Oxyma": 1}, "kc4", INHIB_LIN),
        # --- capping of active sites by the DIC adduct (dead end) ---------- #
        Reaction("rc5", {"DIC": 1, "AA0.Resin": 1},
                 {"CAP.AA0.Resin": 1}, "kc5", INHIB_SQ),
        # --- decomposition of activated species by residual piperidine ----- #
        Reaction("rc6", {"Pip": 1, "AA.Oxyma": 1}, {"AA.Pip": 1, "Oxyma": 1}, "kc6"),
        Reaction("rc7", {"Pip": 1, "AA.DIC": 1}, {"AA.Pip": 1, "Urea": 1}, "kc7"),
        Reaction("rc8", {"Pip": 1, "DAA.Oxyma": 1}, {"DAA.Pip": 1, "Oxyma": 1}, "kc8"),
        Reaction("rc9", {"Pip": 1, "DAA.DIC": 1}, {"DAA.Pip": 1, "Urea": 1}, "kc9"),
        # --- premature cleaving by Oxyma (Oxyma is catalytic: net zero) ----- #
        # Reactant Oxyma also appears as a product => sets the rate but is not
        # consumed; the resin site becomes inert and the chain leaves to liquid.
        Reaction("rc10", {"Oxyma": 1, "AA0.Resin": 1},
                 {"AA0": 1, "IN.Resin": 1, "Oxyma": 1}, "kc10"),
        Reaction("rc11", {"Oxyma": 1, "AA.AA0.Resin": 1},
                 {"AA.AA0": 1, "IN.Resin": 1, "Oxyma": 1}, "kc11"),
        Reaction("rc12", {"Oxyma": 1, "DAA.AA0.Resin": 1},
                 {"DAA.AA0": 1, "IN.Resin": 1, "Oxyma": 1}, "kc12"),
    ]


def build_full_network(registry: SpeciesRegistry) -> ReactionNetwork:
    """Activation + coupling reactions, compiled (used in Reactor C)."""
    return ReactionNetwork(
        build_activation_reactions() + build_coupling_reactions(), registry
    )


def build_activation_network(registry: SpeciesRegistry) -> ReactionNetwork:
    """Activation reactions only, compiled (used in Reactor A / phases A1, A2)."""
    return ReactionNetwork(build_activation_reactions(), registry)
