"""
kinetics.py
===========
Rate constants and the library of 12 reference amino-acid types (Table 4).

IMPORTANT -- most constants are now REAL, from two Wang et al. papers:
    * ACTIVATION (ka1-ka7, ka10-ka13): REAL -- Wang et al., "Development of a
      Mechanistic Amino Acid Activation Reaction Kinetics Model...", Ind. Eng.
      Chem. Res. 2023, 62, 14986, Table 2 (20 C).
    * COUPLING ratios (kc1/kc2/kc3/kc4), CAPPING (kc5) and RACEMIZATION (ka8/ka9):
      REAL -- Wang et al., "Quality by design of solid-phase peptide/protein
      coupling reaction...", AIChE J. 2024, 70, e18453, Table 2 (20 C).
    With these, the model reproduces the optimization paper closely -- e.g.
    Benchmark 8 purity 0.943 vs the paper's 0.944.

    STILL EXTRAPOLATED (neither kinetics paper fits more than ONE coupling / one
    racemization, so these are decade-scaled, not measured):
      * the Fast / Slow COUPLING_KC1 scales (only Moderate is anchored = 191),
      * the Slow / Moderate ISOMER_KA scales (only Fast is anchored),
      * the premature-cleaving constants kc10-kc12 (the 'inert' pathway is an
        extension in the optimization paper, measured in neither kinetics paper),
      * temperature dependence (this model is isothermal at 20 C; the papers'
        Arrhenius Ea terms are not carried).
    Every value is overridable via RateConstants / COUPLING_KC1 / ISOMER_KA.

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
# The MODERATE anchor is REAL: Wang et al., AIChE J. 2024, 70, e18453, Table 2,
# kc1 = 3.19 L/mol/min x60 = 191 M^-1 h^-1 (fit for a moderate His coupling that
# reaches ~99.5% in ~6 h). Fast/Slow are still EXTRAPOLATED (neither paper fits
# a fast or slow coupler), scaled to the minute / day timescales.
COUPLING_KC1: Dict[str, float] = {
    "F": 3000.0,  # Fast     -- minutes-to-~half-hour scale   [extrapolated]
    "M": 191.0,   # Moderate -- ~6 h to 99.5%                 [REAL: Wang 2024]
    "S": 40.0,    # Slow     -- ~a day                        [extrapolated]
}

# --------------------------------------------------------------------------- #
# Isomer (epimerization) presets.  Each maps to (ka8, ka9) -- the rate at which
# the activated ester (ra8) and the activated intermediate (ra9) epimerize.
# The paper notes ra9 runs ~an order of magnitude faster than ra8, hence
# ka9 ~= 10 * ka8.  "None" means the amino acid cannot epimerize (e.g. glycine).
# --------------------------------------------------------------------------- #
# The FAST anchor is REAL: Wang et al., AIChE J. 2024, Table 2 fit a fast-
# racemizing His at ka8 = 4.45e-4 /min x60 = 0.0267/h (Oxyma-ester) and
# ka9 = 8.6e-3 /min x60 = 0.516/h (DIC-ester) -- i.e. ka9 ~= 20*ka8 (the paper
# states "ka9 is 20x greater than ka8"). Slow/Moderate are scaled down by
# decades (no separate data); None = cannot epimerize.
ISOMER_KA: Dict[str, tuple] = {
    "N": (0.0, 0.0),          # None     -- no epimerization
    "S": (2.67e-4, 5.16e-3),  # Slow     [extrapolated, 100x below Fast]
    "M": (2.67e-3, 5.16e-2),  # Moderate [extrapolated, 10x below Fast]
    "F": (2.67e-2, 5.16e-1),  # Fast     [REAL: Wang 2024 His anchor]
}


@dataclass
class RateConstants:
    """All rate constants k_r for the reaction network (keys match ``k_key``).

    Construct the shared baseline with :meth:`baseline`, then specialise it for a
    particular amino-acid type with :meth:`for_amino_acid`.
    """

    # === ACTIVATION constants: REAL values, from Wang et al. 2023 =========== #
    # Source: Wang, Agrawal, Buser, Embry, McFarland, Berglund, McClary Groh,
    # Viswanath, "Development of a Mechanistic Amino Acid Activation Reaction
    # Kinetics Model...", Ind. Eng. Chem. Res. 2023, 62, 14986-14996, Table 2
    # (fitted k0 at reference temperature 20 C).  Unit conversion to our system:
    #   paper's L/mol/min (= 1/(M*min))  ->  our 1/(M*h)   by x60
    #   paper's 1/min                    ->  our 1/h       by x60
    # This model is isothermal, so the 20 C values are used directly (the paper's
    # Arrhenius Ea terms are not carried).  Old illustrative placeholders in [ ].
    # --- activation: desired ------------------------------------------------ #
    ka1: float = 6.18       # AA + DIC -> AA.DIC          r1: 0.103 L/mol/min   [was 80]
    ka2: float = 2.124e5    # AA.DIC + Oxyma -> AA.Oxyma  r2: 3.54e3 L/mol/min  [was 120]
    # --- activation: water decomposition (hydrolysis) ----------------------- #
    ka3: float = 1128.0     # AA.DIC + H2O -> AA + Urea   r3: 18.8 L/mol/min    [was 0.05]
    ka6: float = 0.0345     # AA.Oxyma + H2O -> AA + Oxyma r6: 5.75e-4 L/mol/min [was 0.02]
    ka7: float = 0.90       # Oxyma.DIC + H2O -> Oxyma+Urea r7: 0.015 L/mol/min [was 0.05]
    ka10: float = 1128.0    # DAA.DIC + H2O   (D-analogue of r3; not measured)  [was 0.05]
    ka11: float = 0.0345    # DAA.Oxyma + H2O (D-analogue of r6; not measured)  [was 0.02]
    # --- activation: Oxyma/DIC adduct -> Cyclic + HCN ----------------------- #
    ka4: float = 0.90       # Oxyma + DIC -> Oxyma.DIC    r4: 0.015 L/mol/min   [was 2.0]
    ka4rev: float = 3.0     # Oxyma.DIC -> Oxyma + DIC    = k4/Keq (Keq=0.30 M-1)[was 1.0]
    ka5: float = 0.132      # Oxyma.DIC -> Cyclic + HCN   r5: 2.2e-3 1/min      [was 0.10]
    # --- activation: D-isomer generation (ka8, ka9 are AA-dependent) -------- #
    # Real anchor for ka8: Wang r8 (Leu Oxyma-ester racemization) = 2.95e-4 1/min
    # = 0.0177/h at 20 C.  ka8/ka9 stay AA-dependent (overwritten via ISOMER_KA),
    # since racemization varies strongly by residue (Wang fit Leu and His only).
    ka8: float = 1.0e-3     # AA.Oxyma -> DAA.Oxyma   (overwritten per amino acid)
    ka9: float = 1.0e-2     # AA.DIC  -> DAA.DIC      (overwritten; Wang: ester-only path)
    ka12: float = 6.18      # DAA + DIC -> DAA.DIC          (D-analogue of r1)   [was 80]
    ka13: float = 2.124e5   # DAA.DIC + Oxyma -> DAA.Oxyma  (D-analogue of r2)   [was 120]

    # --- coupling: desired (AA-dependent) ----------------------------------- #
    kc1: float = 55.0     # AA.Oxyma + resin -> AA.AA0.Resin (overwritten)
    kc2: float = 27.5     # AA.DIC   + resin -> AA.AA0.Resin (overwritten)
    # --- coupling: D-isomer (AA-dependent; isomer couples like the L-form) -- #
    kc3: float = 27.5     # DAA.DIC   + resin -> DAA.AA0.Resin (overwritten)
    kc4: float = 55.0     # DAA.Oxyma + resin -> DAA.AA0.Resin (overwritten)
    # --- coupling: capping by DIC adduct ------------------------------------ #
    kc5: float = 2.54e-3  # resin + DIC -> CAP  REAL: Wang2024 k_DICadduct 4.24e-5 [was 2.0]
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
        # Secondary coupling ratios from Wang et al., AIChE J. 2024, Table 2:
        #   kc2 (AA.DIC route)       = 0.082 * kc1  (DIC-ester couples ~12x slower)
        #   kc3 (D-isomer via DIC)   = kc2          (D-isomer couples like the L-form)
        #   kc4 (D-isomer via Oxyma) = kc1
        return replace(self, kc1=kc1, kc2=0.082 * kc1, kc3=0.082 * kc1, kc4=kc1,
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
