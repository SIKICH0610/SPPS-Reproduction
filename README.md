# SPPS Process Simulator

A Python reconstruction of the **forward model** from:

> M. E. Walsh, J. McClary Groh, M. R. Berglund, J. Wang, P. Agrawal, C. J. Smith,
> S. K. Viswanath, C. D. Laird, C. E. Gounaris,
> *"Simulation-Based Optimization of the Solid-Phase Peptide Synthesis Process"*,
> **Org. Process Res. Dev.** (2026). DOI: [10.1021/acs.oprd.6c00042](https://doi.org/10.1021/acs.oprd.6c00042)

Given a **recipe** (how much amino acid / Oxyma / DIC to charge, and how long to
react, for each cycle of a peptide build), the simulator integrates the SPPS
reaction-kinetics ODEs cycle by cycle and reports the build's **cost,
throughput, purity, and yield**.

This is the **forward problem** — the `SPPS(·)` black box of the paper. The
**optimization layer** that searches recipes (derivative-free / NOMAD-style)
will be built on top of this and is not included yet.

---

## What the model does (one paragraph)

Each cycle runs in two reactors: **Reactor A** pre-activates the incoming amino
acid, then discharges into **Reactor C**, which holds the resin and is where
coupling happens. The chemistry is the 25-reaction network of the paper's
Table 2 (13 activation + 12 coupling reactions). Within a cycle the time axis is
split into four **phases** (A1 → A2 → C2 → C3) so the model can represent the
transfer of liquid between the vessels. Across cycles, the model avoids the
`3^N` explosion of distinct chain histories by aggregating resin-bound chains
into **five pseudospecies** — `target, isomer, deletion, capped, inert` — and
carrying only their cumulative amounts forward.

---

## Installation

```bash
cd spps-forward
python -m pip install -r requirements.txt     # numpy, scipy, matplotlib, pytest
# (optional) install the package so `import spps` works from anywhere:
python -m pip install -e .
```

Requires Python ≥ 3.9. The examples write PNGs into `examples/output/`.

## Quick start

```python
from spps import PeptideBuild, ProcessParameters, SPPSBuildSimulator

# Benchmark 8 from the paper (a random 5-mer). Coupling times default to the
# standard protocol for each amino-acid speed.
build = PeptideBuild.from_labels(["AA-SM", "AA-FN", "AA-MF", "AA-FM", "AA-SN"])
result = SPPSBuildSimulator(build).run()

m = result.metrics
print(f"purity={m.purity:.3f}  yield={m.yield_:.3f}  "
      f"reaction time={m.total_reaction_time:.0f} h  cost={m.cost:.2f}")
```

Run the bundled examples:

```bash
python examples/run_single_cycle.py   # AA-MM single cycle  -> Figure-3-style plot
python examples/run_five_cycle.py      # Benchmark 8 build   -> Figure-4-style plot
python tests/test_smoke.py             # invariants (also: pytest)
```

---

## Package layout — one concern per module

| Module | Responsibility | Paper reference |
|---|---|---|
| `spps/species.py` | Species registry: names ↔ state-vector indices; liquid/solid/cleaved categories | Table 1 |
| `spps/reactions.py` | `Reaction` & `ReactionNetwork`: stoichiometry + mass-action rate laws; builds the activation & coupling sets | Table 2 |
| `spps/kinetics.py` | Rate constants + the **12 reference amino-acid types** (`AA-CD`) | Table 4 |
| `spps/config.py` | Input dataclasses: `CycleConditions`, `ProcessParameters`, `PeptideBuild` | Table 1 |
| `spps/phases.py` | The four phases (A1/A2/C2/C3) and their initial conditions | Table 3 |
| `spps/pseudospecies.py` | Five-class bookkeeping & cross-cycle update | eqs. 14–22 |
| `spps/simulator.py` | The ODE forward model: one cycle + the multi-cycle build | eqs. 11–13 |
| `spps/metrics.py` | Cost / throughput / purity / yield / PMI | eqs. 1–10 |
| `spps/results.py` | Result dataclasses (`CycleResult`, `BuildResult`, `BuildMetrics`) | — |
| `spps/plotting.py` | Figure 3 & Figure 4 reproductions | Figs. 3–4 |

### How the simulation flows

```
PeptideBuild ─▶ SPPSBuildSimulator.run()
                  │   for each cycle i:
                  │     ├─ SPPSCycleSimulator.simulate_cycle()
                  │     │     A1: activate in Reactor A           (ODE solve)
                  │     │     A2: discharge A  ──┐ inlet profile
                  │     │     C2: charge C    ◀──┘ + couple        (ODE solve)
                  │     │     C3: couple to completion             (ODE solve)
                  │     ├─ PseudospeciesTracker.allocate()  (eqs. 18–22)
                  │     └─ carry resin over to cycle i+1   (eqs. 14–17)
                  └─▶ compute_build_metrics()              (eqs. 1–10)  ─▶ BuildResult
```

---

## Equation → code map

| Paper | Where |
|---|---|
| eq. 11 — Reactor-C conversion `ξ` (inhibition) | `simulator.py`, inside `_make_rhs` |
| eqs. 12–13 — species & volume ODEs | `simulator.py::SPPSCycleSimulator._make_rhs` |
| Table 2 — reactions & rate laws | `reactions.py::build_activation_reactions / build_coupling_reactions` |
| Table 3 — phase initial conditions | `phases.py` |
| eqs. 14–17 — carry-over & swelling | `pseudospecies.py::carry_over`, `phases.py::reactor_c_initial_volume` |
| eqs. 18–22 — five-class allocation | `pseudospecies.py::allocate` |
| eqs. 1–3 — times | `results.py` (per cycle) + `metrics.py::total_time` |
| eq. 4 — throughput, eqs. 5–8 — cost | `metrics.py` |
| eqs. 9–10 — yield, purity | `metrics.py::compute_build_metrics` |

---

## About the rate constants

The optimization paper deliberately does **not** publish its numeric rate
constants (*"we omit the details about exact kinetic constants utilized in each
case"*). However, it is built on two upstream kinetics papers that **do** publish
theirs, and those values are now used here:

| Constants | Status | Source |
|---|---|---|
| Activation, hydrolysis, HCN formation (`ka1`–`ka7`, `ka10`–`ka13`) | **real** | Wang et al., *Ind. Eng. Chem. Res.* **2023**, 62, 14986, Table 2 |
| Coupling ratios (`kc1`–`kc4`), capping (`kc5`), racemization (`ka8`/`ka9`) | **real** | Wang et al., *AIChE J.* **2024**, 70, e18453, Table 2 |

Each constant carries an inline comment naming its source, the original value and
the unit conversion applied (the papers report `L/mol·min`; this package uses
`M⁻¹h⁻¹`, hence ×60). Values are quoted at the papers' reference temperature of
20 °C — this model is isothermal, so the Arrhenius *Eₐ* terms are not carried.

### Still estimated

Neither kinetics paper fits more than **one** coupling and **one** racemization,
so these remain scaled estimates rather than measurements:

- the **Fast / Slow** entries of `COUPLING_KC1` (only *Moderate* is anchored, = 191)
- the **Slow / Moderate** entries of `ISOMER_KA` (only *Fast* is anchored)
- the premature-cleaving constants `kc10`–`kc12` — the `inert` pathway is an
  extension introduced by the optimization paper and is measured in neither
  kinetics paper (it is also resin-dependent, so no universal value exists)
- reactor volumes and resin loading in `ProcessParameters` — set these to your
  own process values, as the coupling rate depends on concentration as strongly
  as it does on the rate constant

Every value is overridable via `RateConstants`, `COUPLING_KC1` and `ISOMER_KA`.

### Agreement with the paper

Using the published constants above (i.e. *not* tuned to produce these numbers):

| Type | Paper P / Y | This sim P / Y |
|---|---|---|
| AA-MM | 0.987 / 0.985 | 0.987 / 0.982 |
| AA-FN | 0.999 / 0.998 | 0.996 / 0.994 |
| AA-SF | 0.959 / 0.959 | 0.963 / 0.949 |

Five-cycle **Benchmark 8** under standard-protocol conditions:

| Metric | Paper (PRC) | This sim |
|---|---|---|
| Purity | 0.944 | **0.9425** |
| Yield | 0.924 | 0.910 |
| Total reaction time | 61 h | 59.5 h |

---

## Units

| Quantity | Unit |
|---|---|
| time | hours (h) |
| volume | litres (L) |
| concentration | mol/L (M) |
| amount | moles (mol) |
| 1st-order rate constant | 1/h |
| 2nd-order rate constant | 1/(M·h) |

Setting `ProcessParameters.resin_total_mol = 1.0` (the default) makes all molar
amounts read as **"per mole of resin"** (i.e. equivalents), which is convenient
for interpreting charges and the five-class fractions.

---

## Notes & assumptions (following the paper)

- **Deprotection** is assumed complete and is not modelled (the dominant source
  of deletions is incomplete *coupling*, which **is** modelled).
- **Intentional capping** between cycles is off by default.
- **Addition (double-coupling) impurities** are omitted (negligible under
  DIC/Oxyma chemistry).
- `ra13` is implemented in its chemically consistent form
  `DAA.DIC + Oxyma → DAA.Oxyma + Urea` (Table 2 prints an inconsistent variant;
  the text describes this one).
- **PMI** is reported as a transparent *molar* proxy; a true mass-based PMI just
  needs molar masses plugged in (the structure is identical).

---

## Roadmap

- [x] Forward simulator (this repo)
- [ ] Optimization layer — derivative-free bi-objective (cost vs. throughput) with a
  purity constraint and a Pareto sweep over `α`, built on this simulator as the
  `SPPS(recipe)` black box
- [ ] Calibration utilities to fit rate constants to experimental data

---

## License

MIT (see `pyproject.toml`).
