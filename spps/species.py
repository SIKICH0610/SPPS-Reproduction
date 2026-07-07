"""
species.py
==========
Registry of every chemical species tracked by the SPPS simulator.

The ODE integrator works on a flat numeric *state vector*.  This module is the
single source of truth that maps human-readable species names (e.g.
``"AA.Oxyma"``) to their integer position in that vector, and back again.  Every
other module imports the registry from here so that indices never get out of
sync.

Three physical categories are distinguished, because they behave differently
when liquid is transferred between reactors and when the reactor is drained:

* ACTIVATION species  -- dissolved in the liquid phase.  They exist in BOTH
  reactors and are what physically flows from Reactor A into Reactor C.
* SOLID (resin) species -- bound to the solid resin bead.  They live only in
  Reactor C, never flow, and their molar amount is carried over to the next
  cycle.
* CLEAVED species -- peptide chains that were accidentally cut off the resin and
  returned to the liquid phase.  They are washed away when the reactor is
  drained at the end of a cycle.

Reference: Walsh et al., Org. Process Res. Dev. (2026), Table 1 & Table 2.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Sequence

import numpy as np


# --------------------------------------------------------------------------- #
# Canonical species names, grouped by physical category.
# The ORDER here defines the order of the state vector.
# --------------------------------------------------------------------------- #

#: Liquid-phase species involved in the activation chemistry (set S for R^A).
#: These are present in both reactors and are transferred A -> C.
ACTIVATION_SPECIES: List[str] = [
    "AA",          # amine-protected amino acid (the building block being added)
    "DIC",         # N,N'-diisopropylcarbodiimide -- the coupling agent
    "Oxyma",       # ethyl cyanohydroxyiminoacetate -- the additive
    "H2O",         # trace water (drives hydrolytic decomposition side reactions)
    "Urea",        # diisopropylurea byproduct of DIC reactions
    "AA.DIC",      # O-acylisourea: the first activated intermediate
    "AA.Oxyma",    # the activated ester (the productive activated form)
    "Oxyma.DIC",   # Oxyma/DIC adduct (leads to the Cyclic + HCN side path)
    "Cyclic",      # oxadiazole cyclic byproduct
    "HCN",         # hydrogen cyanide (a hazardous byproduct -- worth tracking)
    "DAA",         # D-isomer (epimerized) amino acid
    "DAA.DIC",     # activated intermediate of the D-isomer
    "DAA.Oxyma",   # activated ester of the D-isomer
    "Pip",         # piperidine carried over from the deprotection step
    "AA.Pip",      # dead-end amino-acid/piperidine adduct
    "DAA.Pip",     # dead-end D-isomer/piperidine adduct
]

#: Solid-phase ("resin-bound") species.  Reactor C only; amounts carry over.
SOLID_SPECIES: List[str] = [
    "AA0.Resin",       # active sites = chains with an exposed amine ready to couple
                       # (aggregates the reactive target/deletion/isomer classes)
    "AA.AA0.Resin",    # a correct amino acid freshly coupled this cycle
    "DAA.AA0.Resin",   # a D-isomer amino acid freshly coupled this cycle
    "CAP.AA0.Resin",   # site permanently capped by the DIC adduct (dead)
    "IN.Resin",        # inert resin site left behind after premature cleaving
]

#: Cleaved chains that have returned to the liquid phase (washed away on drain).
CLEAVED_SPECIES: List[str] = [
    "AA0",       # cleaved bare chain
    "AA.AA0",    # cleaved chain that had a correct residue
    "DAA.AA0",   # cleaved chain that had a D-isomer residue
]


class SpeciesRegistry:
    """Maps species names <-> state-vector indices and builds/reads vectors.

    The registry is intentionally immutable after construction so that the index
    of any species is fixed for the whole program run.
    """

    def __init__(self) -> None:
        # Concatenate the three categories; this fixes the global ordering.
        self.names: List[str] = (
            list(ACTIVATION_SPECIES) + list(SOLID_SPECIES) + list(CLEAVED_SPECIES)
        )
        # Fast name -> index lookup.
        self._index: Dict[str, int] = {name: i for i, name in enumerate(self.names)}

        # Pre-compute boolean masks / index arrays for each category.  These let
        # the simulator cheaply answer questions like "which entries flow?".
        self.activation_idx: np.ndarray = np.array(
            [self._index[n] for n in ACTIVATION_SPECIES], dtype=int
        )
        self.solid_idx: np.ndarray = np.array(
            [self._index[n] for n in SOLID_SPECIES], dtype=int
        )
        self.cleaved_idx: np.ndarray = np.array(
            [self._index[n] for n in CLEAVED_SPECIES], dtype=int
        )

    # ----------------------------------------------------------------- basics
    @property
    def n_species(self) -> int:
        """Number of distinct species (length of the concentration vector)."""
        return len(self.names)

    def index(self, name: str) -> int:
        """Return the state-vector index of ``name`` (raises if unknown)."""
        try:
            return self._index[name]
        except KeyError as exc:
            raise KeyError(f"Unknown species: {name!r}") from exc

    # ------------------------------------------------------- vector <-> dict
    def zeros(self) -> np.ndarray:
        """Return an all-zero concentration vector of the right length."""
        return np.zeros(self.n_species, dtype=float)

    def vector(self, concentrations: Mapping[str, float]) -> np.ndarray:
        """Build a concentration vector from a ``{name: value}`` mapping.

        Species not mentioned in ``concentrations`` default to zero.
        """
        vec = self.zeros()
        for name, value in concentrations.items():
            vec[self.index(name)] = value
        return vec

    def to_dict(self, vector: Sequence[float]) -> Dict[str, float]:
        """Inverse of :meth:`vector`: turn a state vector into a named dict."""
        return {name: float(vector[i]) for i, name in enumerate(self.names)}


#: A module-level singleton is convenient because the species set is global and
#: fixed.  Modules that need a registry can simply import this one.
DEFAULT_REGISTRY = SpeciesRegistry()
