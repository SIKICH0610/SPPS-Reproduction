"""
kinetics.py
===========
Rate constants and the library of 12 reference amino-acid types (Table 4).

IMPORTANT -- read this:
    The paper deliberately does NOT publish the numeric rate constants it used
    ("we omit the details about exact kinetic constants utilized in each case").
    The values below are therefore ILLUSTRATIVE placeholders, hand-chosen so the
    simulator reproduces the *qualitative* regimes described in the paper:

        * coupling reaches ~99% conversion in minutes / hours / days
          for Fast / Moderate / Slow couplers, and
        * D-isomer impurity grows at None / Slow / Moderate / Fast rates,

    and so that target purity/yield land in a sensible 0.9-0.99 band.  They are
    NOT fitted to the paper's Table 6 numbers.  To match a real campaign, replace
    them with constants regressed from experimental kinetic data (see
    ``RateConstants`` -- every value is overridable).

Units (consistent throughout the package)
------------------------------------------
    time           : hours (h)
    concentration  : mol / L  (M)
    1st-order k     : 1 / h
    2nd-order k     : 1 / (M * h)

Amino-acid dependence (paper, "Benchmark Cases")
------------------------------------------------
    Only epimerization (ra8, ra9) and coupling (rc1, rc2, rc3, rc4) depend on the
    amino-acid type.  Every other constant is shared across all amino acids.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict


# --------------------------------------------------------------------------- #
# Coupling-speed presets.  Each maps to the dominant coupling constant kc1
# (the desired AA.Oxyma + resin reaction).  Other coupling constants are scaled
# off kc1 in RateConstants.for_amino_acid().
#
# Rough target for ~99% conversion (with the pseudo-inhibition rate law):
#   Fast ~ 0.5 h, Moderate ~ 6 h, Slow ~ 24 h.
# --------------------------------------------------------------------------- #
COUPLING_KC1: Dict[str, float] = {
    "F": 2000.0,  # Fast     -- minutes-to-~half-hour scale
    "M": 150.0,   # Moderate -- a few hours
    "S": 35.0,    # Slow     -- ~a day
}

# --------------------------------------------------------------------------- #
# Isomer (epimerization) presets.  Each maps to (ka8, ka9) -- the rate at which
# the activated ester (ra8) and the activated intermediate (ra9) epimerize.
# The paper notes ra9 runs ~an order of magnitude faster than ra8, hence
# ka9 ~= 10 * ka8.  "None" means the amino acid cannot epimerize (e.g. glycine).
# --------------------------------------------------------------------------- #
ISOMER_KA: Dict[str, tuple] = {
    "N": (0.0, 0.0),        # None     -- no epimerization
    "S": (5.0e-4, 5.0e-3),  # Slow     -- ~0.1% over days
    "M": (3.0e-3, 3.0e-2),  # Moderate -- ~1% over days
    "F": (1.2e-2, 1.2e-1),  # Fast     -- ~1% within hours
}


@dataclass
class RateConstants:
    """All rate constants k_r for the reaction network (keys match ``k_key``).

    Construct the shared baseline with :meth:`baseline`, then specialise it for a
    particular amino-acid type with :meth:`for_amino_acid`.
    """

    # --- activation: desired ------------------------------------------------ #
    ka1: float = 80.0     # AA + DIC -> AA.DIC                (fast activation)
    ka2: float = 120.0    # AA.DIC + Oxyma -> AA.Oxyma + Urea (fast)
    # --- activation: water decomposition ----------------------------------- #
    ka3: float = 0.05     # AA.DIC + H2O -> AA + Urea
    ka6: float = 0.02     # AA.Oxyma + H2O -> AA + Oxyma
    ka7: float = 0.05     # Oxyma.DIC + H2O -> Oxyma + Urea
    ka10: float = 0.05    # DAA.DIC + H2O -> DAA + Urea
    ka11: float = 0.02    # DAA.Oxyma + H2O -> DAA + Oxyma
    # --- activation: Oxyma/DIC adduct -> Cyclic + HCN ----------------------- #
    ka4: float = 2.0      # Oxyma + DIC -> Oxyma.DIC
    ka4rev: float = 1.0   # Oxyma.DIC -> Oxyma + DIC
    ka5: float = 0.10     # Oxyma.DIC -> Cyclic + HCN
    # --- activation: D-isomer generation (ka8, ka9 are AA-dependent) -------- #
    ka8: float = 1.0e-3   # AA.Oxyma -> DAA.Oxyma   (overwritten per amino acid)
    ka9: float = 1.0e-2   # AA.DIC  -> DAA.DIC      (overwritten per amino acid)
    ka12: float = 80.0    # DAA + DIC -> DAA.DIC
    ka13: float = 120.0   # DAA.DIC + Oxyma -> DAA.Oxyma + Urea

    # --- coupling: desired (AA-dependent) ----------------------------------- #
    kc1: float = 55.0     # AA.Oxyma + resin -> AA.AA0.Resin (overwritten)
    kc2: float = 27.5     # AA.DIC   + resin -> AA.AA0.Resin (overwritten)
    # --- coupling: D-isomer (AA-dependent; isomer couples like the L-form) -- #
    kc3: float = 27.5     # DAA.DIC   + resin -> DAA.AA0.Resin (overwritten)
    kc4: float = 55.0     # DAA.Oxyma + resin -> DAA.AA0.Resin (overwritten)
    # --- coupling: capping by DIC adduct ------------------------------------ #
    kc5: float = 2.0      # resin + DIC -> CAP.AA0.Resin
    # --- coupling: piperidine decomposition --------------------------------- #
    kc6: float = 5.0      # Pip + AA.Oxyma  -> AA.Pip + Oxyma
    kc7: float = 5.0      # Pip + AA.DIC    -> AA.Pip + Urea
    kc8: float = 5.0      # Pip + DAA.Oxyma -> DAA.Pip + Oxyma
    kc9: float = 5.0      # Pip + DAA.DIC   -> DAA.Pip + Urea
    # --- coupling: premature cleaving by Oxyma ------------------------------ #
    kc10: float = 0.005   # Oxyma + resin           -> AA0 + IN.Resin
    kc11: float = 0.005   # Oxyma + AA.AA0.Resin    -> AA.AA0 + IN.Resin
    kc12: float = 0.005   # Oxyma + DAA.AA0.Resin   -> DAA.AA0 + IN.Resin

    # ------------------------------------------------------------------ API
    def as_dict(self) -> Dict[str, float]:
        """Return ``{k_key: value}`` for every constant (consumed by the network)."""
        return {
            f.name: getattr(self, f.name)
            for f in self.__dataclass_fields__.values()  # type: ignore[attr-defined]
        }

    @classmethod
    def baseline(cls) -> "RateConstants":
        """The amino-acid-independent baseline set."""
        return cls()

    def for_amino_acid(self, coupling: str, isomer: str) -> "RateConstants":
        """Return a copy specialised for one amino-acid type.

        Parameters
        ----------
        coupling:
            ``"F"`` / ``"M"`` / ``"S"`` -- sets the coupling constants.
        isomer:
            ``"F"`` / ``"M"`` / ``"S"`` / ``"N"`` -- sets the epimerization
            constants ka8, ka9.

        Only the amino-acid-dependent constants (ka8, ka9, kc1-kc4) are changed;
        everything else is inherited from ``self``.
        """
        if coupling not in COUPLING_KC1:
            raise ValueError(f"Unknown coupling speed {coupling!r} (use F/M/S)")
        if isomer not in ISOMER_KA:
            raise ValueError(f"Unknown isomer speed {isomer!r} (use F/M/S/N)")

        kc1 = COUPLING_KC1[coupling]
        ka8, ka9 = ISOMER_KA[isomer]
        # Scale the secondary coupling constants off kc1 with fixed ratios:
        #   kc2 (AA.DIC route)        ~ 0.5 * kc1
        #   kc3 (D-isomer via DIC)    ~ 0.5 * kc1   (isomer couples like the L-form)
        #   kc4 (D-isomer via Oxyma)  ~ 1.0 * kc1
        return replace(self, kc1=kc1, kc2=0.5 * kc1, kc3=0.5 * kc1, kc4=kc1,
                       ka8=ka8, ka9=ka9)


@dataclass(frozen=True)
class AminoAcidType:
    """A reference amino-acid behaviour, named ``AA-CD`` (Table 4).

    ``coupling`` in {F, M, S}; ``isomer`` in {F, M, S, N}.  ``label`` is the
    paper's short code, e.g. ``"AA-MF"`` = Moderate coupling, Fast isomer.
    """

    coupling: str   # "F" / "M" / "S"
    isomer: str     # "F" / "M" / "S" / "N"

    @property
    def label(self) -> str:
        """Paper-style code, e.g. ``"AA-MF"``."""
        return f"AA-{self.coupling}{self.isomer}"

    def rate_constants(self, base: RateConstants | None = None) -> RateConstants:
        """Build the rate constants for this amino-acid type."""
        base = base or RateConstants.baseline()
        return base.for_amino_acid(self.coupling, self.isomer)


# The full 3 x 4 = 12 reference types (Table 4), keyed by their paper label.
AMINO_ACID_TYPES: Dict[str, AminoAcidType] = {
    f"AA-{c}{d}": AminoAcidType(coupling=c, isomer=d)
    for c in ("F", "M", "S")
    for d in ("F", "M", "S", "N")
}


def amino_acid(label: str) -> AminoAcidType:
    """Look up a reference amino-acid type by its label, e.g. ``"AA-MM"``."""
    try:
        return AMINO_ACID_TYPES[label]
    except KeyError as exc:
        raise KeyError(
            f"Unknown amino-acid type {label!r}. "
            f"Valid labels: {sorted(AMINO_ACID_TYPES)}"
        ) from exc
