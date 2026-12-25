# Optimization tuning — the cross-engine quality dial

**Role:** contract
**Domain:** engines
**Companions:** [`engines/siesta.md`](?doc=engines/siesta.md) +
[`engines/pyscf.md`](?doc=engines/pyscf.md) (what each emitter *writes* — this doc
says what *values* to write and why); [`engines/transport.md`](?doc=engines/transport.md)
(the device's k-point grids and mesh for TranSIESTA — where transport overrides this
doc's general k-point grid and mesh guidance); [`science/validation.md`](?doc=science/validation.md)
(the settings gate that checks a job before you spend cluster time);
[`engines/overview.md`](?doc=engines/overview.md) (the engines map, and the
rules every engine shares).

This is the canonical answer to **"what value should this knob carry, for what
purpose, and why?"** — the reference the SIESTA/PySCF form-field `help` strings and
both engines' shipped ladders point at. It covers the parameters that genuinely depend on
what you're using the result for: optimizer algorithm, convergence thresholds, SCF
tolerance, mesh / basis / k-point grid quality, step caps. Knobs whose answer is the same
across all quality levels (charge auto-detect, log-file naming) are not here.

> Words used across the documents are defined once: the science terms in
> [`science/overview.md`](?doc=science/overview.md) § 8, the project's own words in
> [`README.md`](?doc=README.md). The glosses below are this chapter's, at the depth a
> value guide needs.
>
> **Vocabulary.** A **relaxation** (geometry optimization) walks the atoms downhill in
> energy; each step needs a **SCF** (self-consistent-field) solve of the electrons at
> the current geometry, from which the **forces** are derived. A **tier** is a named
> quality level (screening → publishable → tight). **eV/Å** and **Ha/Bohr** are the
> two force units the engines use (1 Ha/Bohr ≈ 51.4 eV/Å). Engine-specific keywords
> and how they're emitted live in [`engines/siesta.md`](?doc=engines/siesta.md) /
> [`engines/pyscf.md`](?doc=engines/pyscf.md); this doc is the *value* guide.
>
> A **functional** is the DFT recipe (its exchange–correlation, **XC**, approximation)
> that fixes the level of theory. The **Hessian** is the matrix of energy curvature
> (second derivatives) a quasi-Newton optimizer estimates to aim each step. **vdW** =
> van der Waals, the weak dispersion attraction between non-bonded atoms. The
> **density matrix** is the electron-distribution array whose step-to-step change
> measures SCF convergence. The **Brillouin zone** is a crystal's repeating
> momentum-space cell that **k-points** sample. **vib / IR / TS / NEB** = vibrational
> spectra, infrared intensities, transition-state search, and reaction-barrier
> (nudged-elastic-band) methods — the analyses that demand the tightest geometries.

---

## 1. The four tiers, and the three shipped stages

Every parameter here has a value at **each quality tier**. The tier names are stable
across engines:

| Tier | When to use | Result quality |
|---|---|---|
| **screening** | Triaging tens of candidates, debugging a workflow, checking a builder produced sane geometry. | Loose basis/SCF; geometry within ~0.05 Å, energy within ~5 kcal/mol — typical orders of magnitude, not measured here *(source needed)*. **Never publish.** |
| **loose preopt** | The first stage of a ladder — fixing obvious geometry sins (bad bonds, eclipsed conformers) before the expensive functional sees them. | Close enough that the publishable stage won't waste cycles undoing a bad initial guess. |
| **publishable** | The default for a paper on simple organic chemistry / single-stage surface relaxation. What Gaussian's `OPT` default gives; what reviewers expect. | Forces below ~0.04 eV/Å (the tier's own threshold, § 2.3); geometry to ~10⁻³ Å and energy to ~0.1 kcal/mol — typical orders of magnitude, not measured here *(source needed)*. |
| **tight** | Vibrational/IR analysis, transition-state search, NEB barriers to chemical accuracy — *or* production crystal/surface work (a different number; see § 2.3). | Forces at the SCF noise floor; the SCF + mesh must be equally tight. |

```mermaid
flowchart TD
    Q1{"Energy differences under 1 kcal/mol,<br/>OR vibrational/IR, OR TS search?"}
    Q1 -->|yes| T["tight<br/>(molecule: 0.001 eV/Å;<br/>crystal/surface: 0.01 eV/Å)"]
    Q1 -->|no| Q2{"Single-structure geometry / energy /<br/>property for a paper?"}
    Q2 -->|yes| P["publishable<br/>(~0.04 eV/Å SIESTA,<br/>~0.023 eV/Å PySCF)"]
    Q2 -->|no| Q3{"Input to a later expensive stage<br/>(e.g. gas-phase → TranSIESTA)?"}
    Q3 -->|yes| L["loose preopt for the coarse stage,<br/>publishable for the next"]
    Q3 -->|no| S["screening<br/>(is the geometry even sane?)"]
```

**A tier is a quality level; a stage is one deck of a ladder.** Three of the
four tiers ship as stages, each under a stage name, and the rest of the
documents call the shipped stages by those names — `coarse`, `medium`, `tight`:

| Tier | Shipped stage | SIESTA (`config/siesta.py`, `SIESTA_STAGE_PRESETS`) | PySCF (`config/pyscf.py`, `PYSCF_STAGE_PRESETS`) |
|---|---|---|---|
| screening | — none ships it | — | — |
| loose preopt | `coarse` | CG · force 0.05 eV/Å | `geom_gmax` 2.0×10⁻³ Ha/Bohr |
| publishable | `medium` | Broyden · force 0.04 eV/Å | `geom_gmax` 4.5×10⁻⁴ Ha/Bohr (geomeTRIC's `GAU`) |
| tight | `tight` | Broyden · force 0.01 eV/Å | `geom_gmax` 2.0×10⁻⁴ Ha/Bohr |

Every value of each stage is § 4's table; each value's authority is its section in § 2.

The stage names are one vocabulary for both engines and for a calculation kind's
own tiers (a SIESTA vibration's optical cutoff, § 4). What a new description
starts with, and the tiers each strategy writes, is § 4.

**Three stages, and no fourth** *(the user, 2026-09-03: "retire all of
them")*. `tight` already targets the SCF noise floor, so a stage past it would
have to be tighter than the thing the tiers call tightest — and a ladder that
loosens or repeats is worse than one that stops. What a specific study needs
beyond `tight` is that study's own stage, written as an override, not a fourth
name everybody carries.

---

## 2. Parameter-by-parameter

Each knob: **what it controls** / **per-tier values** / **per-engine keyword**.

### 2.1 Optimizer algorithm

**What it controls.** How the geometry updates between SCF calls. The algorithm sees
the gradient at the current geometry (maybe the last few) and decides the next step.

| Algorithm | Family | Strength | Weakness |
|---|---|---|---|
| **CG** (conjugate gradient) | line-search | no memory cost; well-behaved when forces are large (far from the minimum) | oscillates across a basin *near* the minimum, especially on stiff/coupled systems (metals, interfaces, vdW) |
| **Broyden / BFGS / L-BFGS** | quasi-Newton | builds a Hessian estimate across moves; converges in few steps where CG oscillates | keeps history vectors (memory); poisoned by bad early steps |
| **FIRE** | MD-inspired | robust on rough landscapes (random-built geometries); always descends in energy | slower than quasi-Newton near the minimum |

(Subspace methods — **GDIIS / RFO** — are excellent for transition-state search and
tight minima, but neither SIESTA nor molbuilder's PySCF defaults expose them.)

**Per-tier choice:** screening → CG or FIRE (far from the minimum, no good Hessian to
fit); loose preopt → **CG** (predictable per-step cost); publishable & tight →
**Broyden (SIESTA) / geomeTRIC=BFGS (PySCF)** (you're near the minimum, where CG's
oscillation dominates the cost — don't switch back to CG).

**Engine keyword:**

- **SIESTA** `MD.TypeOfRun` — `CG` / `Broyden` / `FIRE` (`none` = single-point, skip
  the relaxation block; molbuilder runs no molecular dynamics). The shipped ladder
  uses CG for its `coarse` stage, Broyden for `medium` and `tight`.
- **PySCF** — geomeTRIC, the one optimizer (translation-rotation-invariant internal
  coordinates, BFGS internally); [`engines/pyscf.md`](?doc=engines/pyscf.md) § 3 says why
  `berny` was retired.

**Worked example.** On the 2026-06-23 BDT/Au(111) junction (444 atoms, organic-on-
metal, vdW interface, `MD.MaxForceTol 0.04 eV/Å`), CG bounced between 0.087 and
0.54 eV/Å for 20+ moves over 12 h with no monotonic trend. Broyden with
`MD.MaxDispl 0.02 Å` converges the same system in ≤ 30 moves — the fix was the
optimizer + step cap, not the threshold. (Broyden: Johnson 1988; FIRE: Bitzek et
al. 2006 — References.)

### 2.2 Step displacement cap

**What it controls.** A hard ceiling on how far any single atom moves in one step —
catches line-search over-shoot and keeps the optimizer in the basin it started in.

| Tier | Cap | Rationale |
|---|---|---|
| screening | 0.30 Å | big steps cover ground on a clean landscape |
| loose preopt | **0.20 Å** | fine while gradients are large |
| publishable | **0.05 Å** | once forces ≈ 0.1 eV/Å, a 0.2 Å step routinely over-shoots (see § 2.1) |
| tight | **0.02 Å** | smallest step that still makes progress above the SCF noise floor |

For calibration, Gaussian's `OPT` defaults its step cap (`MaxStep=30`, the initial
trust radius) to 0.30 Bohr (≈ 0.16 Å); `Tight` tightens the convergence cutoffs, not
the cap.

- **SIESTA** `MD.MaxDispl` — **universal across CG / Broyden / FIRE** in SIESTA 5.4.2
  (`siesta/input.py` emits it for all three). 5.4.2 reads `MD.MaxCGDispl`
  (default 0.2 Bohr) and lets `MD.MaxDispl` override it (`read_options.F90`); the
  result is the one cap CG, Broyden (`broyden_optim.F`) and FIRE step by.
- **PySCF / geomeTRIC** — no direct cap; controlled via `dmax` (max displacement at
  convergence, § 2.4) plus the optimizer's own line search.

### 2.3 Force convergence threshold

**What it controls.** The "we're done" test: the maximum absolute force on any
unconstrained atom.

**"Tight" means two different numbers depending on system type** — conflating them
breaks one or the other: a 444-atom Au junction "tight" at 0.001 eV/Å never
converges; a small-molecule "tight" at 0.01 eV/Å is too loose for vibrations:

| System | Tight = | Why | Reference |
|---|---|---|---|
| **Crystal / surface / interface (≥ 50 atoms)** | **0.01 eV/Å** | the SCF noise floor grows with system size; chasing < 0.005 eV/Å is futile. The community production threshold for surface DFT. | VASP `EDIFFG = -0.01`; QE `forc_conv_thr 2e-4 Ry/Bohr` ≈ 0.005 eV/Å |
| **Molecule (≤ 50 atoms), vib/IR/TS/NEB** | **0.001 eV/Å** | vibrational analysis needs forces below the lowest physical mode's noise; IR needs stable Hessian eigenvectors | Gaussian `OPT=Tight` / geomeTRIC `GAU_TIGHT` (Schlegel 2011) |
| **Molecule production (≤ 50 atoms), energy + geometry** | **0.04 eV/Å (SIESTA) / ≈ 0.023 eV/Å (PySCF)** | the "publishable" tier — Gaussian's `OPT` default, what reviewers expect for non-vib papers | Gaussian's `OPT` default (PySCF); SIESTA's own `MD.MaxForceTol` default (SIESTA) |

Full per-tier values:

| Tier | Force convergence |
|---|---|
| screening | 0.10 eV/Å |
| loose preopt | 0.05 eV/Å (SIESTA `relax_force_tol`, the `coarse` stage) |
| publishable | **0.04 eV/Å (SIESTA) / 4.5×10⁻⁴ Ha/Bohr ≈ 0.023 eV/Å (PySCF)** |
| tight — crystal/surface | **0.01 eV/Å / ≈ 2×10⁻⁴ Ha/Bohr** (VASP `EDIFFG=-0.01`; safe for 100s of atoms) |
| tight — molecule vib/IR | ≈ 0.001 eV/Å (SIESTA) / 1.5×10⁻⁵ Ha/Bohr (geomeTRIC `GAU_TIGHT`; **never** on a 100+ atom metal — it chases SCF noise forever) |

**The shipped `tight` stage — and a vibration's relaxation, recommended at that
stage's values — uses the crystal/surface number** (0.01 eV/Å ≈
`geom_gmax 2×10⁻⁴ Ha/Bohr`), *not* `GAU_TIGHT`, precisely because a default named
tight has to be safe on large systems. Molecule vib/IR work opts into the very-tight
column by overriding those items on the stage in `task.json`.

**Cross-engine caveat.** SIESTA checks one criterion, PySCF five (Schlegel 2011),
and the same tier name is a different max-force number on each engine — § 3.0.

### 2.4 The five geomeTRIC criteria (PySCF)

The `geom_gmax` companion criteria. These are catalogue items, set per stage
through a stage's `overrides`, and they reach geomeTRIC as `convergence_gmax` /
`_grms` / `_dmax` / `_drms` / `_energy` kwargs:

| catalogue item | Loose (coarse) | Publishable (medium) | **Tight (tight, opt-in)** | Very-tight (molecule vib, opt-in) | Units |
|---|---|---|---|---|---|
| `geom_gmax` | 2.0×10⁻³ | 4.5×10⁻⁴ | **2.0×10⁻⁴** | 1.5×10⁻⁵ | Ha/Bohr |
| `geom_grms` | 1.3×10⁻³ | 3.0×10⁻⁴ | **1.0×10⁻⁴** | 1.0×10⁻⁵ | Ha/Bohr |
| `geom_dmax` | 7.2×10⁻³ | 1.8×10⁻³ | **1.0×10⁻³** | 6.0×10⁻⁵ | Å |
| `geom_drms` | 4.8×10⁻³ | 1.2×10⁻³ | **5.0×10⁻⁴** | 4.0×10⁻⁵ | Å |
| `geom_etol` | 1.0×10⁻⁵ | 1.0×10⁻⁶ | 1.0×10⁻⁶ | 1.0×10⁻⁶ | Hartree |

`geom_dmax` and `geom_drms` are in **Å**, the gradients in Ha/Bohr — the units
geomeTRIC reads them in (checked against its `geometric/params.py`). Past the
very-tight column, geomeTRIC's `GAU_VERYTIGHT` preset (`gmax` 2×10⁻⁶, for reaction
kinetics) is reached by stating the five `geom_*` items at its values on the stage.

**This table is the authority for these numbers.** `PYSCF_STAGE_PRESETS`
(`config/pyscf.py`) is the one place they are written down in code, and it is
written down FROM here — the first three columns, tier by tier. A value in the
code that disagrees with this table is a bug in the code.

The publishable column is geomeTRIC's `GAU` preset; the very-tight column is
`GAU_TIGHT` — ≈ 30× tighter on every gradient and displacement criterion (the energy
step is unchanged). All five values flow end-to-end: a stage's deck hands them to
geomeTRIC through its one relaxation call ([`engines/pyscf.md`](?doc=engines/pyscf.md) § 3), **and** the deck
gathers them, with its two iteration caps, into a `_CONVERGENCE_TARGETS` map
(forces in eV/Å, energy step in eV). The stage's `.molwatch.log` header carries
it as `# convergence.` lines, which the Results tab's trajectory inspector reads
to draw the threshold lines — nothing the user sets is dropped before the
plots. (geomeTRIC: Wang & Song 2016 — References.)

### 2.5 SCF tolerance

**What it controls.** How tightly the *electronic* problem is solved at each geometry
step. Forces come from the converged density; a sloppy SCF gives noisy forces and the
optimizer thrashes.

**Rule of thumb:** the SCF tolerance should be ~10× tighter than the force precision
you want at the end. Publishable force ≈ 0.04 eV/Å ≈ 10⁻³ Ha/Bohr → SCF stable to
~10⁻⁴ Ha/Bohr → SCF tol ~10⁻⁹ Ha (energy) or ~10⁻⁴ (density-matrix delta).

| Tier | SIESTA `DM.Tolerance` (dimensionless) | PySCF `mf.conv_tol` (Ha) |
|---|---|---|
| screening | 1×10⁻³ | 1×10⁻⁷ |
| loose preopt | 1×10⁻⁴ | 1×10⁻⁷ (the `coarse` stage) |
| publishable | 1×10⁻⁴ | **1×10⁻⁹** (the `medium` stage) |
| tight | 1×10⁻⁵ | 1×10⁻¹⁰ (the `tight` stage) |

A stage using § 2.4's very-tight column keeps `mf.conv_tol` at the `tight` stage's
1×10⁻¹⁰.

**Shipped default:** the catalogue's `dm_tolerance` is **1×10⁻⁵** (the tight value) as a
single global — SIESTA doesn't vary `DM.Tolerance` per stage, so the emitted `.fdf`
carries 1×10⁻⁵ unless you override it. PySCF *does* vary `scf_conv_tol` per stage
(1e-7 → 1e-9 → 1e-10). Tightening SCF on a warm-up (forces ~1 eV/Å) buys nothing — it
starts to matter as `force ≪ 0.1 eV/Å`. What each engine's SCF requires to call a cycle
converged, and how the Results tab draws each residual against its tolerance, is
[`web/trajectory.md`](?doc=web/trajectory.md) § 3.0; PySCF's two tests,
[`engines/pyscf.md`](?doc=engines/pyscf.md) § 7.1.

### 2.6 Real-space grid cutoff (SIESTA `MeshCutoff`)

**What it controls.** SIESTA discretises the Hartree + XC potentials on a real-space
grid; `MeshCutoff` sets the spacing via a plane-wave-equivalent kinetic cutoff.

| Tier | `MeshCutoff` (Ry) | Rationale |
|---|---|---|
| screening | 150 | sanity check only |
| loose preopt | 200–250 | forces to ~1% |
| publishable | **350** | forces below 0.01 eV/Å on organic systems (semicore metals want 400+ — see below) |
| tight (vib/phonons) | 500 (600 for first-row elements) | mesh egg-box noise below 0.001 eV/Å |

**Shipped default:** the catalogue's `mesh_cutoff` is **300 Ry** — one notch below the
350 publishable recommendation, so bump it for production organic/metal work.
**Semicore metals go higher:** a transport junction on Au (5s5p5d valence) wants
**400 Ry** (converge 300→500) — see [`engines/transport.md`](?doc=engines/transport.md) § 7.
The converged value depends on the basis (DZP numeric atomic orbitals — SIESTA's
basis, § 2.8 — converge faster than long-tail ones) — test by varying ±50 Ry; the
relative geometry should be stable within your tolerance [Soler2002].

### 2.7 k-point grid (SIESTA periodic systems)

**What it controls.** Brillouin-zone sampling. The count depends on cell size and
whether the system is metallic.

| System | Recipe |
|---|---|
| Molecule in vacuum (> 10 Å padding) | **Γ only** (`1 1 1`) — all other points are equivalent by translation |
| Organic-on-metal junction (BDT on a 4×4 Au(111) surface cell, § 6) | **4×4×1** screening, **6×6×1** publishable, **8×8×1** for I–V — a wider cell needs fewer (the N_k × a rule below); a transport junction's grids are in [`engines/transport.md`](?doc=engines/transport.md) § 7 |
| Bulk metal | **12×12×12** publishable, Monkhorst-Pack symmetry-reduced |
| Bulk semiconductor / insulator | **6×6×6** publishable (a gap needs fewer k-points than a DOS) |

Rule of thumb for publishable accuracy: N_k × a ≈ 30–50 Å along each periodic axis
(a k spacing 1/(N_k·a) of about 0.02–0.03 Å⁻¹, 2π not included) — 12 × 4.08 Å ≈ 49 Å
for bulk Au, 6 × 5.43 Å ≈ 33 Å for bulk Si; a metal sits at the upper end.
(For *transport*, the device's k-point grid is a different contract — `kz = 1` along
the open axis: [`engines/transport.md`](?doc=engines/transport.md) § 5, I8; why, § 0.2
there.) (Monkhorst & Pack 1976 — References.)

### 2.8 Basis set (PySCF; SIESTA uses NAOs)

A **basis set** is the fixed library of functions the orbitals are built from —
bigger = more flexible and accurate, but costlier. The `def2` family runs
double-zeta (`SVP`) → triple (`TZVP`, `TZVPP`) → quadruple (`QZVP`); *zeta* counts how
many functions describe each valence orbital.

| Tier | Basis | Rationale |
|---|---|---|
| screening / loose | `def2-SVP` | double-zeta is too small for publication — noticeably larger geometry/energy errors than triple-zeta on conjugated systems. The bare `cfg.basis` default. |
| publishable | **`def2-TZVP`** | the modern organic-chemistry standard; ECPs (effective core potentials — a heavy atom's core electrons replaced by a potential) bundled to Rn — in the basis file, applied only when named (`ecp = 'def2-TZVP'` with `ecp_atoms`, [`engines/pyscf.md`](?doc=engines/pyscf.md) § 3) |
| tight | `def2-TZVPP` / `def2-QZVP` | energy comparisons across structures; a final single-point after a publishable geometry |

**Density fitting (resolution-of-identity).** `cfg.density_fit` is **on by default**, so
molbuilder emits `mf = mf.density_fit()` — approximating the electron-repulsion
integrals via a small auxiliary basis for a large SCF speedup at negligible error on
hybrid DFT. `cfg.auxbasis` is `None` by default, so PySCF auto-picks the matching
JK-fit set — `def2-tzvp-jkfit` for a def2-TZVP orbital basis (the **JK** set, because
the default B3LYP is a hybrid and needs both Coulomb *and* exchange fitting); set
`cfg.auxbasis` to override. (Orbital basis: Weigend & Ahlrichs 2005; JK-fit auxiliary:
Weigend 2008 — References.) SIESTA's
numeric atomic-orbital basis (`PAO.BasisSize`) is a separate contract — see
[`engines/siesta.md`](?doc=engines/siesta.md).

### 2.9 Functional + dispersion (DFT)

**Not** tier-dependent — pick once for the chemistry, keep it across all stages. The
tier varies the convergence, not the level of theory.

| Choice | When |
|---|---|
| **`b3lyp` + `dispersion="d3bj"`** (the shipped default) | organic chemistry; the most-cited combo of the decade [Becke1993, Grimme2010, Grimme2011] |
| `wb97m-v` | charge-transfer character (donor-acceptor, transport junctions, π-stacks) — range-separated meta-GGA + VV10; dispersion is built in (no separate `disp`) (Mardirossian & Head-Gordon 2016) |
| `pbe0` | non-Becke hybrid; common in solid-state work |
| `m06-2x` | non-covalent interactions, thermochemistry |
| `r2scan` + `d3bj` | meta-GGA at ~B3LYP accuracy for GGA cost; emerging standard |

Plain `b3lyp` **without** a dispersion correction misses van der Waals binding, and
reviewers expect a correction such as D3(BJ) [Grimme2010, Grimme2011]; the line at
10 atoms is a rule of thumb *(source needed)*. Write the exact PySCF token in code (`wb97m-v`), the
conventional form in prose ("ωB97M-V"); the spelling traps are in
[`engines/pyscf.md`](?doc=engines/pyscf.md).

### 2.10 Maximum iteration counts

| Loop | Engine | Shipped default | Rationale |
|---|---|---|---|
| **Geometry (outer)** | PySCF `geom_max_steps` | coarse **50**, medium **200**, tight **100** | a warm-up needing > 50 has a wrong starting geometry — stop and inspect; 200 is the publishable safety margin |
| | SIESTA `relax_steps` | coarse **600**, medium **200**, tight **100** | written as `MD.Steps`, read for CG / Broyden / FIRE alike (5.4.2 lets it override `MD.NumCGsteps`); SIESTA's coarse budget is more generous than PySCF's |
| **SCF (inner)** | PySCF `mf.max_cycle` | **100** | plenty for a well-conditioned SCF; hitting 100 means the *system* is the problem (broken-symmetry open shell, level-shift needed) — 500 won't help |
| | SIESTA `MaxSCFIterations` | **1000** | a generous ceiling, the same value as SIESTA's own default (`read_options.F90`); each outer step runs at most this many inner cycles until `DM.Tolerance` is met; the catalogue allows 10–5000. |

### 2.11 Block size (SIESTA — the ScaLAPACK / ELPA distribution block)

> **Decided 2026-08-11 (user): `BlockSize` is a tunable parameter, measured by a
> benchmark and then chosen — like the GPU and core assignment beside it.** It is
> **not** a value molbuilder derives and hands you: it has the **two** states
> below.

**What it controls.** SIESTA distributes the Hamiltonian over MPI ranks in square
blocks of `BlockSize` orbitals. It is the one knob here that is about **parallel
efficiency rather than accuracy** — it cannot change the answer, only how long it
takes to get and whether the ranks are evenly fed.

**The guidance, and it is not tier-dependent — it is scale- and
hardware-dependent:**

| | Rule | Why |
|---|---|---|
| **Powers of two** | 16 · 32 · 64 · 128 | they align with cache lines and memory alignment on modern CPUs; a non-power-of-two block wastes both |
| **Small systems** (few orbitals) | **16 or 32** | a large block on a small matrix leaves late ranks with nothing — **load imbalance**, which costs more than the communication it saved |
| **Large systems** (thousands of orbitals) | **64 or 128** | fewer, bigger messages — **less ScaLAPACK communication overhead**, which is what dominates at scale |
| **Match the hardware** | pick a block the orbital count divides reasonably into, given the core count and the node's memory layout | a remainder block is a rank doing a fraction of everyone else's work |

**A rough sanity ceiling, not a formula:** with `N` **orbitals** over `R` ranks,
a block above `N / R` means some rank receives **no block at all**. It is a
ceiling to stay under, not a target to aim at.

> **Orbitals, not atoms** *(settled 2026-08-11, user)*. The block distributes the
> **Hamiltonian**, whose dimension is the orbital count; SIESTA's DZP basis is
> roughly ten orbitals per atom. So the bound is **`n_orbitals_est / mpi_np`**,
> the same estimate BENCH-MARKS records beside `n_atoms` ([`execution/job-contracts.md`](?doc=execution/job-contracts.md)
> § 3.3).

**A consequence worth seeing, because it is the whole reason this is not a
formula.** The ceiling moves with the **basis**, not only the hardware:

| | a 20-atom molecule | a 200-atom slab |
|---|---|---|
| orbitals (DZP, ≈10/atom) | 200 | 2000 |
| ceiling on **16** ranks | `200/16 = 12.5` → **8** | `2000/16 = 125` → **64** |
| ceiling on **4** ranks | `200/4 = 50` → **32** | `2000/4 = 500` → **256** |

Same hardware, same rank count, a tenfold difference in the answer — and
upgrading the basis on one system moves it again. That is why § 2.11's guidance is
*scale- and hardware-dependent*, and why a measurement beats a default.

#### Two states, because the engine already has an "auto"

> **Revised 2026-08-15 (user): *"SIESTA allows `auto` to be the value, so that's
> what it should be as default. Otherwise, it is a manual explicit value and/or
> benched result."***

**`BlockSize` has two answers.**

| state | what the deck says | when |
|---|---|---|
| **auto** — the default | *the keyword is not emitted at all* | SIESTA's own built-in automatic. The manual declares it: `BlockSize [integer] <automatic>` |
| **a number** | `BlockSize <your value>` | you benchmarked it, or you know this machine. **Honoured verbatim** |

**molbuilder computes no BlockSize for the deck.** A computed value is
meaningless on small systems (`BlockSize 1` below four atoms, the opposite of
the cache blocking the parameter exists for); a power-of-two type would snap a
benchmarked 24 down to 16; a preview in the browser would need a second copy of
the rule.

**Omitting a keyword is still a real answer** — the same shape as
`Diag.Algorithm ScaLAPACK`, which [`engines/siesta.md`](?doc=engines/siesta.md) § 7 also
emits as *nothing*. It is the default answer, and needs no sentinel.

#### The power-of-two rule, and what it actually applies to

The manual states it **twice, and only inside the ELPA solver options**:

> *"when using a **GPU-enabled version of ELPA** it is important to verify that
> **`Diag.BlockSize`** is a power of 2; if not, ELPA will only run on CPU."*

Three qualifiers it carries:

1. it is **`Diag.BlockSize`** — a different keyword, which merely *defaults* to
   `BlockSize`;
2. it applies **only to GPU-enabled ELPA**, not to ScaLAPACK and not to CPU ELPA;
3. SIESTA 5.4.2 enforces it itself — with `Diag.ELPA.GPU` on, `diag_option.F90`
   `elpa_gpu_block_size` rounds the diagonaliser's block **down** to a power of two,
   and the changed block turns on the 2D distribution (`Use2D`). The manual's
   *"only run on CPU"* does not describe 5.4.2.

> **Decided 2026-08-15 (user): *"we don't want silent CPU fallback. If GPU is
> enabled, we should align parameter with that target."*** So this is **not**
> softened into advice. Asking for a GPU and being given a CPU run that reports
> success is the silent-wrong-answer class this project refuses everywhere else.

**How it is met: when the GPU is on AND the diagonaliser is ELPA, SIESTA makes the
diagonaliser's block a power of two itself.** molbuilder writes a set value verbatim
under every target (`siesta/input.py` `_parallel_facts`) and rounds nothing; SIESTA
5.4.2 rounds `Diag.BlockSize` down under GPU ELPA (item 3 above), so a
non-power-of-two value never moves ELPA to the CPU.

`use_gpu` and `mpi_np` are both answered on the run card (the catalogue's
`staging` group, never drawn on a parameter form), and both are the person's. `use_gpu` is an ordinary option with a real default, chosen
on Task setup ([`web/task-setup.md`](?doc=web/task-setup.md) § 6.2, user ruling
2026-08-16). `mpi_np` is stated on the run card or with `prep --np`, and
refused at prep when stated nowhere. Nothing derives either from the machine.
The launch counts and the memory cap carry one catalogue flag, `allocation`
([`engines/template.md`](?doc=engines/template.md) § 6.4 lists them).

| where | what happens to `BlockSize` |
|---|---|
| **the run card** | auto by default; an explicit value taken at face value, never rounded — SIESTA rounds the GPU ELPA block itself (above) |
| **`bench`** | sweeps the points the job request's `bench` block declares. The deck's BENCH-MARKS block (SIESTA's `bench_fields`, `siesta/input.py`, built from the catalogue) declares `BlockSize` as `pow2`, with a window drawn from the deck's rank count (`_block_size_bounds`) — only when the deck carries a `BlockSize` |
| **`prep`** | writes the value verbatim, or no `BlockSize` line when it is unset |

The plain guidance in the table above (16 · 32 · 64 · 128) remains *guidance* for
CPU runs: powers of two align with cache lines whatever the solver.

#### Why it is worth benchmarking rather than deriving

**Manual tuning via short test jobs is what yields peak parallel efficiency**,
and no formula reaches it: the right block depends on the matrix, the rank count,
the interconnect and the node's memory layout at once. So `BlockSize` joins the
benchmark's swept axes — `bench-result.json`'s `choice` carries the measured
value alongside the rank and GPU counts, and, like them, it reaches a run when
the person writes it into `job-request.json`'s `execution` block, where `prep` reads
it ([`execution/job-system.md`](?doc=execution/job-system.md) § 7).

> **This is the same trade as the rest of this document, one level down.** A tier
> table tells you what value to *start* from; a measurement tells you what value
> is *right here*. For accuracy knobs the table is enough because physics is
> portable. For a parallel-efficiency knob it is not, because the hardware is not.

### 2.12 GPU + CPU coordination (SIESTA) — the background that guides a benchmark

*(Sources: the code paths, the manuals shipped inside this machine's own
`molbuilder-siesta-gpu` build, and the literature.  The launch mechanics
live in [`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 3.3; the
declaration rule in [`execution/generator.md`](?doc=execution/generator.md) § 4.3a;
this section is the* **why**, *so a benchmark matrix is designed rather
than guessed.  Vocabulary used below, once: an MPI* **rank** *is one
process of the parallel calculation; the* **deck** *is the engine input
file (the `.fdf`); a* **trial** *is one short benchmark run at one
combination of settings; and* **s/iter** *is the measured wall-clock
seconds per SCF iteration — the number every comparison ranks on.)*

**What the GPU actually accelerates — one step, not the run.** SIESTA
offloads exactly one thing to the GPU: solving the dense eigenvalue
problem at the heart of each SCF iteration, and only through the ELPA
solver (with an ELPA `diag_algorithm` the deck writes `Diag.Algorithm` +
`Diag.ELPA.GPU`; with ScaLAPACK it writes no `Diag.*` line and the GPU has no
solve to run — the run is still prepared as asked,
[`engines/siesta.md`](?doc=engines/siesta.md) § 7). Everything else — building
the Hamiltonian and overlap matrices on the real-space grid, updating the
density, computing forces — stays on the CPU ranks. So a "GPU run" is
really a CPU parallel run whose most expensive step (the O(N³)
diagonalization) is handed to the devices, **and the CPU ranks are never
idle passengers**: for a ~400-atom junction the grid work is a large
share of every SCF step and speeds up with MORE ranks, while the
eigensolver speeds up with GPU throughput and prefers FEWER ranks per
device. That tension — more ranks help one half of the step, fewer ranks
per device help the other — is the whole reason the number of ranks
sharing each GPU is something the benchmark *measures* instead of a fixed
rule.

**The coordinate: G × N × C, and what you declare.** A GPU trial is
described by three numbers: **G** devices, **N** ranks in all, and **C**
cores per rank, and named by them (`bench-G2N32C1`). The scheduler is
asked for `-n N` ranks, `-c C` cores each, and — through `--gres`, the
scheduler's request line for special resources such as GPUs — G devices.
Ranks and devices are independent requests; the ranks each device carries,
N/G, follow, and need not be whole. In the job request (`job-request.json`'s `bench`) you declare the portable
half, the device count itself included (*"explicit is what we need"*, the
user, 2026-08-21): G is never derived from the rank count.

```json
"bench": {
  "mpi_np":      [32, 64],
  "omp_threads": [1],
  "use_gpu":  [true, false],
  "gpu_count":   [1, 2, 4],
  "diag_algorithm": ["ELPA-1STAGE", "ELPA-2STAGE"]
}
```

— CPU trials at 32 and 64 total ranks; GPU trials at exactly 1, 2 and 4
devices; each solver crossing every cell — a trial per cell and solver, each
input file carrying its one solver. `mpi_np` is always the TOTAL rank count, N.
What prep does with each cell — kept with its fit said, an uneven split over the
devices said, a `gpu_count` on a CPU benchmark refused, a GPU benchmark without one
refused — is [`execution/generator.md`](?doc=execution/generator.md) § 4.3a (*The
grid*, *Fit on the one queue*); ELPA's equal-shares advice below is about speed,
which a benchmark measures, never a reason to refuse a cell. What a node of a queue
holds is the machine record's — the hardware probed where the GPUs are, or, behind a
login node with no GPU, the partition's GPU inventory (`gpu: {"a100": 4}`) that
`jobset probe` stores on the queue's row
([`execution/scheduler.md`](?doc=execution/scheduler.md) § 4).

**The whole picture, one diagram:**

```mermaid
flowchart TD
    subgraph YOU["job-request.json — what YOU declare (portable, no machine facts)"]
        MP["bench.mpi_np = [32, 64]<br/>TOTAL ranks per trial"]
        EG["bench.use_gpu = [true, false]<br/>run the bench on CPU, GPU, or both"]
        GC["bench.gpu_count = [1, 2, 4]<br/>devices per trial — EXPLICIT<br/>(absent → refused, naming it)"]
        VA["bench.diag_algorithm, block_size, …<br/>value settings → every trial's input file"]
    end
    subgraph MACHINE["environment.json — what the machine RECORDS"]
        TOPO["hardware: sockets × cores/socket,<br/>GPUs per node + GPU type<br/>(probed where the GPUs are)"]
        DOM["submission menu: partition/qos,<br/>GPU inventory {a100: 4} (probed),<br/>each machine's cores, memory, GPUs<br/>(probed)"]
    end
    PREP["prep bench — builds the grid of trials"]
    MP --> PREP
    EG --> PREP
    GC --> PREP
    VA --> PREP
    TOPO -->|"what a node holds, for each cell's fit<br/>(on a login node: the inventory answers)"| PREP
    DOM -->|"which partitions have GPUs?<br/>how many cores per node?"| PREP
    PREP --> CPU["CPU trials (G = 0)<br/>one per mpi_np × omp_threads"]
    PREP --> GPU["GPU trials<br/>G = your gpu_count, exactly<br/>N = mpi_np, the ranks in all —<br/>an uneven split over the G devices said<br/>C = omp_threads, declared beside mpi_np"]
    GPU -->|"each cell's fit on the queue said;<br/>a cell kept whatever it says"| GPU
    CPU --> TRIALS["× the value settings = the trials,<br/>each input file carrying its own values"]
    GPU --> TRIALS
    TRIALS --> SHELF["submit: trials with the SAME resource ask<br/>share one scheduler job sized to fit them<br/>exactly — independent jobs, CPU side then GPU side,<br/>each widest first; CPU jobs hold no GPU"]
    SHELF --> SUMM["summarize — run it any time:<br/>finished trials ranked, unfinished named,<br/>winner's ranks/cores/devices/values<br/>→ PRINTED for you to READ"]
    SUMM --> RUN["prep task + launch task:<br/>the file fills in whatever your flags<br/>don't state; at launch the run script uses<br/>the devices actually granted"]
```

**How many ranks should share one GPU — what the sources say.** ELPA's
own performance guide (the `documentation/PERFORMANCE_TUNING.md` inside
this stack's ELPA source tree) states three rules: give **every GPU the
same number of ranks** (on a 34-core, 3-GPU node use 33 ranks — 11 per
device — never 34); more than one rank per GPU is "the very common
situation"; and when ranks share a device, run **MPS** — NVIDIA's
Multi-Process Service, the mechanism that lets several processes compute
on one GPU *concurrently*, through the GPU's **Hyper-Q** hardware queues,
instead of taking turns — which the guide says
improves performance "quite dramatically" (started once per node; the
run script starts and stops a per-job MPS itself — when, and how to turn it
off, is [`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 3.3).  This
sharing regime is the measured territory of the ELPA2 GPU paper [Yu2021], and
MPS admits at most **48 processes per device** on the A100's generation
[NvidiaMPS]. **This stack's ELPA is built without NCCL** (checked in its build
log), so without MPS the ranks sharing a GPU serialise on its driver context —
which is why about 4 ranks per GPU with MPS is the point to state on the run
card for this kind of build — the run script has no default of its own
([`execution/architecture.md`](?doc=execution/architecture.md) § 5.2);
what NCCL is and when it would change this is answered at the end of this
section.

**The node arithmetic — the 48 is a ceiling, not a target.** The N ranks,
each holding C cores, must fit the node: **N × C ≤ cores** — per device,
N/G ranks on the cores beside it.
On a 48-core, 4-GPU node that is 12 cores per device, so `G4N48C1`
(12 ranks a device) fills the node exactly — while a 24-ranks-on-one-A100
layout (`G1N24C2`) spends the *whole node's* cores on one device and leaves
three idle. The MPS limit of 48 is what *can attach*, not what is fast:
once the GPU's compute units are fully busy, extra processes only wait in
line on the device. **Threads are not required for GPU sharing** — one
core per rank is a complete layout; giving each rank more cores (C > 1)
helps only the CPU phases of the step, and only as far as this SIESTA
build's OpenMP threading actually scales. **How many threads a rank gets
is yours to state**, on the run card or at prep, on CPU and GPU alike — nothing
fills it in ([`execution/architecture.md`](?doc=execution/architecture.md) § 5.2). The
math libraries are pinned to one thread in every mode, so the threads you state can
never oversubscribe the cores. On mainline SIESTA one thread a rank and more ranks
is usually the faster layout; a measurement tells — declare `omp_threads` as an
axis, and the winning C is reported for you to write into `execution`.  One
declaration measures the full-node layouts: `mpi_np: [24, 48]` ×
`omp_threads: [1, 2]` × `gpu_count: [1, 2, 4]` enumerates each rank count
over one, two and four GPUs — `G4N48`, `G2N48`, `G1N48` (48 ranks on one
device, at the MPS ceiling) among them — with one and two threads each; every
cell is kept with its fit said (a 48-rank, two-thread cell on a 48-core GPU node
fits no node there; [`execution/generator.md`](?doc=execution/generator.md) § 4.3a) —
and the verdict, not the ceiling, picks.

**Memory on the card is usually not the limit.** A ~440-heavy-atom
junction with a DZP basis is roughly a 6–7 thousand orbital problem; one
dense real double-precision matrix of that size is ~0.3–0.4 GB (complex:
~0.6–0.8 GB), so even
several ranks' working copies sit far below an 80 GB A100. What fills up
first is the GPU's compute capacity and the CPU↔GPU data transfers — and
*where* that happens depends on the hardware and the problem size, which
is exactly why the ranks-per-device number is measured by the bench
rather than assumed. The same reasoning gave `block_size` its treatment
in § 2.11.

**How the winner's G reaches the actual run.** The bench measures G; the
run *inherits* it — there is no fixed CPU-to-GPU ratio anywhere:
**(1)** the winner's whole shape, the device count included, is reported
in what `summarize` prints, for you to write into `execution` — where
a device count is stated as `gpu_count`, or at prep with `--gpus`. **(2)** A GPU run states its device count —
`gpu_count` on its run card, or `--gpus` at its prep — and one that states
none is refused at prep: there is no default
([`execution/gpu.md`](?doc=execution/gpu.md) G5). **(3)** At launch, the run script
counts the devices the scheduler actually granted, spreads the ranks over
the devices as evenly as they divide, pins each rank's memory to the socket that owns
its GPU, and starts MPS when ranks outnumber devices — so the run adapts
to the real allocation whatever the paperwork said.

#### Spending the benchmark budget — how to cut points without losing the answer

A trial costs its setup time plus 3 capped SCF iterations, and is killed if
it exceeds the per-trial time bound — but **only when you state one**
(`--trial-timeout`). Unstated, no per-trial bound exists. Nothing is derived
([`execution/submission.md`](?doc=execution/submission.md) S2), so no trial is killed by a bound nobody stated. The
rules below are each an economy: how to get the answer —
which configuration to run at — for the least machine time.

- **Warm-up is already excluded *inside* one run — never pay for a second
  run to skip it.** The timing keeps only the later iteration-to-iteration
  intervals ([`model/parse.md`](?doc=model/parse.md) § 5c), so
  program start-up, grid initialisation and the first iteration's one-time
  work never enter s/iter. Running each trial twice and keeping the second
  would double the cost and measure a *different* calculation — a run
  continued from existing files converges along another path, which is
  exactly why every trial is forced to start from scratch. The concern is
  real; it is answered inside one run, where it costs seconds.
- **Why exactly three iterations — and why not two** *(settled by the
  user, 2026-08-21, from measured experience)*. The instrument stamps the
  wall clock as each `scf:` line prints, so N iterations give N−1
  intervals — and **iteration 1's own duration, where the one-time setup
  lives, never forms an interval at all**. A cap of 2 would measure
  exactly ONE interval: iteration 2's, the one still adjacent to warm-up,
  which the reader discards whenever it can. **Three is the faithful
  minimum**: setup excluded by construction, the iteration-2 interval
  dropped, iteration 3 the one clean sample. Five buy nothing more:
  iterations 3–5 agree within seconds on a 444-atom junction (the user's
  measured runs), and **the bench reads scaling and dependency — where the
  curve bends — not tight rankings**, so two configurations within a few
  seconds of each other are a tie to break by other criteria (queue time,
  memory), never a ranking to defend with more samples. A record with more
  iterations averages every interval after the first.
- **Do not declare rank counts far below where the run will live.**
  Seconds per iteration grows roughly as 1/ranks until the scaling
  saturates, so a much-too-small trial of a large system can outlast its
  time bound — killed, its state `failed`, machine time spent, nothing
  learned. Bracket `mpi_np` around where you intend to run. Small
  ranks-per-device does **not** require small totals: K = mpi_np/G, so on
  4-GPU nodes `mpi_np: [16, 32]` already samples K = 4…8 — the ELPA
  guide's territory — while `mpi_np: 4` would buy only a slow CPU trial
  nobody plans to run.
- **Cut the cross product, keep the coverage.** Every value setting you
  declare with several points multiplies the whole grid
  ([`execution/generator.md`](?doc=execution/generator.md) § 4.3a), so:
  (a) leave `block_size` undeclared first — § 2.11's automatic pick
  adapts it to each trial's rank count, and the axis is worth declaring
  only when the verdict is close; (b) **stage the rounds**: round 1
  declares only the machine settings (ranks, devices) with the value
  settings held at one point each — that answers *what shape is fastest* —
  and round 2 declares the winning shape plus the value settings — that
  answers *which solver and block size at that shape*. A prepared
  benchmark is not prepared again: a second `prep bench` on the stage
  refuses, naming the state saved before its prep. Round 2 goes back to
  that state and prepares the benchmark anew; it re-measures the winning
  shape under each value, which is precisely the comparison wanted;
  (c) when one side's extra trials are the cost, bench one side at a time
  (`use_gpu` with a single point per round).
- **Nothing idles inside a submitted job**: trials with exactly the same
  ask — the same ranks, cores and devices — share one job sized to fit them,
  a **shelf**, and every value setting rides its shape's shelf, so a wide value
  axis costs trials, not queue submissions
  ([`execution/generator.md`](?doc=execution/generator.md) § 4.3a, *The shelves*).
- **Declare the ladder, stop when the trend is clear** *(user,
  2026-08-21: "if we know that the performance downgrades dramatically
  in the middle, we already know the answer")*. The shelves go CPU side
  first, then GPU side, each side widest first, each its own job with no
  ordering between them
  ([`execution/generator.md`](?doc=execution/generator.md) § 4.3a, *The shelves*), so
  the expensive measurements land first and a verdict need not wait for a device
  job still queued. Watch `launch/bench-group*.log` (each trial's start, finish,
  exit code and duration, live) or run `summarize bench` at any moment — **it is
  safe and honest while the bench runs**: finished trials are ranked, unfinished
  ones listed in their own state — queued, running, failed, not run — never a
  failure of the set, and a coverage line says how partial the verdict is
  (§ 4.3a there, *The summary*). When the curve has clearly bent, `scancel` the
  remaining jobs — or skip the verdict and set the run parameters yourself:
  explicit flags outrank everything, and the record keeps whatever completed. The
  declared matrix is an *upper bound* on cost, not a commitment; a trial sent is
  not sent again (§ 4.3a there, *A trial is launched once*).

**The record keeps what was asked and what actually ran** *(user question,
2026-08-21)*: every trial's rendered deck stays in its `bench-…/` folder, and a
trial whose ranks, threads or eigensolver, read back from its own output, differ
from what it asked — one that quietly fell back from the GPU — is barred from
winning; the block size SIESTA settled on is recorded, even where § 2.11's
*automatic* state wrote no `BlockSize`, and never counted as a difference
([`execution/generator.md`](?doc=execution/generator.md) § 4.3a, *The summary*).

**Would `WITH_NVIDIA_NCCL` help?** *(user question, 2026-08-21; read from
the stack's own source, ELPA 2023.11.001.)* **What it does, plainly**:
when several GPUs must exchange data in the middle of a solve, the normal
path copies each piece back to the CPU, passes it through MPI, and copies
it to the next GPU; NCCL (NVIDIA's inter-GPU communication library) lets
the **GPUs send to each other directly**, no CPU round trip. **What it
would buy *us* — one narrow thing**: in this exact ELPA version the NCCL
path exists **only inside the 1-stage solver** (`src/elpa1/`: the
tridiagonalization, the back-transformation and their vector exchanges;
nothing under `src/elpa2/`), one release after the changelog called it a
"proof of concept … not production ready". So a single-GPU trial gains
**nothing** (there is no GPU-to-GPU traffic to speed up), an
`ELPA-2STAGE` trial gains nothing in this version, and only **multi-GPU
`ELPA-1STAGE`** trials could — by shrinking the between-device cost that
decides whether 2 or 4 devices beat 1 at all, with the gain sized by the
wiring (NVLink, NVIDIA's direct GPU-to-GPU link, ≫ plain PCIe). Enabling
it is a **build experiment, not a switch**: the configure step needs
`--enable-gpu-ccl=nccl` and a NCCL library matching the CUDA toolkit at
build time, and it shifts the tuned regime toward one rank owning each
device — away from the MPS sharing this build's defaults are tuned for —
so its benchmark is its own round, and the rule below already covers the
honesty: GPU numbers belong to the build that produced them.

```mermaid
flowchart TD
    Q1{"Do the bench verdicts keep favouring<br/>multi-GPU ELPA-1STAGE trials?<br/>(2 or 4 devices winning over 1)"}
    Q1 -->|"no — 1 device or CPU wins"| STOP1["Leave NCCL off.<br/>It has nothing to accelerate:<br/>no GPU-to-GPU traffic (1 device),<br/>or no 1-stage path (2STAGE)."]
    Q1 -->|"yes"| Q2{"On a GPU node:<br/>nvidia-smi topo -m<br/>— the GPU-to-GPU cells?"}
    Q2 -->|"PHB / PXB / SYS<br/>(the GPUs talk over PCIe)"| STOP2["Gains are modest over PCIe —<br/>probably not worth a rebuild."]
    Q2 -->|"NV#<br/>(NVLink — direct GPU wiring)"| Q3{"module spider nccl<br/>— a NCCL matching the<br/>CUDA toolkit available?"}
    Q3 -->|"no"| STOP3["Nothing to build against<br/>without installing it — an<br/>environment change, the user's call."]
    Q3 -->|"yes"| GO["Rebuild molbuilder-siesta-gpu with<br/>--enable-gpu-ccl=nccl as an EXPERIMENT<br/>(user-approved environment change), then<br/>bench it as its own round — its numbers<br/>are its build's (the rule below)."]
```

**What crosses, and what stays yours.** Which part of a verdict carries to
another queue — the winning shape and mechanism, where the node is the same kind;
never a trial's measurements — is
[`execution/generator.md`](?doc=execution/generator.md) § 4.4a; on the GPU one more
condition holds: GPU numbers belong to the build that produced them. Nothing
applies the verdict: the report `summarize` prints is yours to copy, and the trade
between *fastest* and *soonest scheduled* stays unmade until you write it down
(§ 4.4 there).

---

## 3. Cross-engine parameter map

### 3.0 Tier ↔ tier — and the tiers do NOT line up numerically

*§ 3.1 below is a keyword map; this is the tier map.*

**The same tier name means a different force threshold on each engine**
*(measured 2026-08-11)*. At 1 Ha/Bohr = 51.42 eV/Å:

| tier (stage) | SIESTA `MD.MaxForceTol` | PySCF `gmax` | …in eV/Å | which is tighter on max force |
|---|---|---|---|---|
| **loose preopt** (`coarse`) | 0.05 eV/Å | 2.0×10⁻³ Ha/Bohr | **0.103** | **SIESTA, by 2×** |
| **publishable** (`medium`) | 0.04 eV/Å | 4.5×10⁻⁴ | **0.023** | **PySCF, by 1.7×** |
| **tight** (`tight`; crystal/surface) | 0.01 eV/Å | 2.0×10⁻⁴ | **0.0103** | *they coincide* |
| **very-tight** (molecule vib, opt-in) | — | 1.5×10⁻⁵ | **0.0008** | PySCF only |

**Read the last column downward: the two engines cross over.** PySCF's *loose*
stage is twice as permissive as SIESTA's on max force, its *publishable* stage is
nearly twice as strict, and at *tight* they land on the same number to 3%. That
is not sloppiness in either ladder — each tier was set from its own engine's
conventions (Gaussian's `OPT` defaults for PySCF; for SIESTA, its own
`MD.MaxForceTol` default at publishable and crystal-relaxation practice at tight)
and they simply do not scale together.

> **So "PySCF is stricter at the same tier" is true overall and false at loose,
> and the difference matters.** It is stricter because geomeTRIC demands **all
> five** criteria — max and rms gradient (`geom_gmax`, `geom_grms`), max and rms
> step (`geom_dmax`, `geom_drms`), and the energy change (`geom_etol`), the
> convention of Gaussian's `OPT` (Schlegel 2011) — while SIESTA checks **max
> force alone** (§ 3.1's *not checked* rows); so at the same max-force number a
> PySCF run takes more steps to declare success. At *publishable* and *tight* it
> is stricter on that one criterion too. **At *loose* it is not**, and a PySCF
> `coarse` geometry is correspondingly rougher than a SIESTA `coarse` one. That is
> fine — a warm-up is meant to be rough — but it is the wrong thing to assume when
> comparing the two.

**What this means when you port a calculation.** Matching tier *names* across
engines does not match the physics; matching the number does. If you need a
PySCF run to reach a SIESTA-`publishable` geometry, ask for **`gmax` 7.8×10⁻⁴**
(0.04 ÷ 51.42), not the `GAU` preset — and remember you also inherit the other
four criteria, so the run will stop later than the single number suggests.

### 3.1 Keyword ↔ keyword

For users who know one engine and want the other's equivalent.

| Concept | SIESTA | PySCF / geomeTRIC | Units |
|---|---|---|---|
| Geometry algorithm | `MD.TypeOfRun` | geomeTRIC, the one optimizer (≈ BFGS in internal coordinates; no item) | enum / — |
| Force convergence | `MD.MaxForceTol` | `convergence_gmax` (`geom_gmax`) | SIESTA eV/Å; PySCF Ha/Bohr |
| RMS-grad convergence | *(not checked)* | `convergence_grms` (`geom_grms`) | Ha/Bohr |
| Displacement convergence | *(implicit via `MD.MaxDispl`)* | `convergence_dmax`/`_drms` (`geom_dmax`/`geom_drms`) | Å |
| Energy-step convergence | *(implicit via SCF tol)* | `convergence_energy` (`geom_etol`) | Hartree |
| Step cap | `MD.MaxDispl` (universal) | *(geomeTRIC-internal line search)* | Å |
| SCF tolerance | `DM.Tolerance` | `mf.conv_tol` | dimensionless / Hartree |
| Max geometry steps | `MD.Steps` (universal) | `geom_max_steps` | integer |
| Max SCF cycles | `MaxSCFIterations` | `mf.max_cycle` | integer |
| Discretisation | `MeshCutoff` (Ry) | *(basis-determined)* | Ry / — |
| Basis | NAO via `PAO.BasisSize` (default DZP) | `cfg.basis` (Gaussian, default def2-SVP) | string |
| k-point grid | `kgrid_Monkhorst_Pack` | *(gas-phase only)* | tuple |

---

## 4. The shipped stage ladders

Both engines ship three tiers as stage presets. A description starts as one
stage, `coarse`, carrying no overrides — it runs the template's own values, not
the coarse tier's. `--stage-strategy` names the tiers it
is written with (`publishable`: coarse + medium; `vib-quality`: all three;
`loose-only`: coarse — the one table both engines read,
`config/stages.py::STAGE_STRATEGY_PRESETS`), and Task setup's presets add a tier later. No stage is
switched off.

**One rule builds it for every engine** (`jobset/ladder.py::engine_ladder(
engine, strategy)`): one `task.Stage` per tier of the engine's stage presets
— the table its record in the engine table names (`presets`:
`config/siesta.py::SIESTA_STAGE_PRESETS`, `config/pyscf.py::
PYSCF_STAGE_PRESETS`) — that tier's values as its `overrides`, the tiers the
strategy runs. The presets are the **one** place the values enter, so nothing
can drift from them. The stage names are `coarse` / `medium` /
`tight` on both engines (`config/stages.py::STAGE_NAMES`; § 1's table). The ladder is declared in `task.json`;
one deck per stage; which stages share a job:
[`execution/job-request.md`](?doc=execution/job-request.md) § 3.3.

**A calculation kind grades what its science grades.** These tiers grade a
relaxation; a kind that measures at a relaxed geometry has other settings to
grade, and its pair in the kind table carries its own tiers
([`execution/architecture.md`](?doc=execution/architecture.md) § 3.3,
`presets`): a SIESTA vibration's coarse / medium / tight are its optical
cutoff, 5 / 10 / 20 eV, and carry no relaxation setting — its relaxation is
this table's tight tier whichever of its own tiers a stage takes, the kind's
recommendation (§ 2.3;
[`engines/vibration.md`](?doc=engines/vibration.md) § 3.1). **The tiers a
calculation is offered come through one door**,
`jobset/ladder.py::tiers_of(kind, engine)`: the pair's own; none for a pair
with a ladder of its own and no tiers of its own (a PySCF vibration, a
transport calculation); else this table's. Task setup's preset menu and the
stage table's starting columns ask it
([`web/task-setup.md`](?doc=web/task-setup.md) § 5, § 9), so an optimization
is offered these tiers and a vibration never a relaxation's coarse tier.

> **No ladder carries a policy between stages, on either engine: the next stage
> runs when a person launches it.** Running out of steps means the same thing in
> both: the stage stops, and you decide — a SIESTA stage stops; a PySCF stage
> follows its `on_nonconvergence` (`halt` by default). A stage that exhausts its
> budget leaves its geometry behind, and the next stage runs on it because
> somebody looked at that result and launched it — or named both groups at one
> launch, a sequence of groups, which is that judgement made in advance: inside
> the one job each later group is launched when the one before has finished, and
> a run that does not finish ends the job there
> ([`execution/job-system.md`](?doc=execution/job-system.md) § 6.0, *A sequence of
> groups*). That is the judgement a policy would try to encode, made where the
> evidence is.
>
> Nothing links one stage to the next by itself — no scheduler dependency, no
> queued follow-on ([`execution/project-layout.md`](?doc=execution/project-layout.md)
> § 1.6) — so no field decides what happens between them. **`on_nonconvergence`
> is a PySCF field of one deck**: what THIS stage does when geomeTRIC reports its
> criteria unmet at the step budget — stop, re-enter from the geometry reached, or
> take it. That is a property of one deck, not of a link between two, and it is
> [`engines/pyscf.md`](?doc=engines/pyscf.md) § 3's to describe.

| Stage (tier) | SIESTA | PySCF |
|---|---|---|
| **`coarse`** (loose preopt) | CG · 600 steps · force 0.05 eV/Å · Δx 0.20 Å | `geometric` · 50 steps · `gmax` 2×10⁻³ · `conv_tol` 1×10⁻⁷ |
| **`medium`** (publishable) | Broyden · 200 · 0.04 eV/Å · 0.05 Å | `geometric` · 200 · `gmax` 4.5×10⁻⁴ · `conv_tol` 1×10⁻⁹ |
| **`tight`** (tight) | Broyden · 100 · 0.01 eV/Å · 0.02 Å | `geometric` · 100 · `gmax` 2×10⁻⁴ · `conv_tol` 1×10⁻¹⁰ |

> **These numbers restate the sections that own them, and each engine's
> authority is a different section.** SIESTA's force tolerance is § 2.3's
> table and its step budget is § 2.10's row; PySCF's five criteria are § 2.4
> and its SCF tolerance § 2.5. This table is here because a reader comparing
> two ladders wants them side by side; if it ever disagrees with one of those,
> that section wins.
>
> **What is checked is the deck each stage runs**: prepared on the road, the
> coarse, medium and tight stage's deck states § 2.3's force tolerance (SIESTA)
> and § 2.4's five criteria and § 2.5's SCF tolerance (PySCF) — rows of
> `tests/data/the_deck.toml`, their numbers copied from those tables. The rest
> — this table, and § 2.10's step budgets — are read by people only.

**The geometry flows from each stage to the next; the optimizer's history does
not cross a change of optimizer, and geomeTRIC's never crosses (§ 5). Both engines flow it the
same way: a stage ends, a person looks at it (or named the next group with it at
one launch, above), and the next stage's launch takes the newest finished run of
the stage before it, or the run named with `--from`.**

```mermaid
flowchart LR
    S1["coarse · loose preopt"] --> L1{{"you look at it"}}
    L1 -->|"launch task … --from &lt;run&gt;<br/>copies the geometry + density"| S2["medium · publishable"]
    S2 --> L2{{"you look at it"}} -->|"launch task …"| S3["tight · tight"]
```

What each engine copies at that boundary is its own vocabulary and the only thing
that differs: SIESTA's `.XV` and `.DM`, PySCF's `<JOB>_optimized.xyz` and
`<JOB>.chk` ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 4.2a).

What the values look like emitted — the `medium` stage of each engine, the
same tier in each engine's own syntax:

```python
# PySCF: <label>_02_medium.py -- this stage's targets, each a named constant
# beside its explanation, handed to geomeTRIC by the one relax call
_GEOM_ETOL = 1e-06
_GEOM_GRMS = 0.0003
_GEOM_GMAX = 0.00045
_GEOM_DRMS = 0.0012
_GEOM_DMAX = 0.0018
_GEOM_MAX_STEPS = 200
mf.conv_tol  = 1.0e-09
...
mol_eq, _GEOM_CONVERGED = _mb_relax(
        mf, _ON_NONCONVERGENCE, _GEOM_CONTINUE_RETRIES,
        ...
        convergence_energy    = _GEOM_ETOL,
        convergence_grms      = _GEOM_GRMS,
        convergence_gmax      = _GEOM_GMAX,
        convergence_drms      = _GEOM_DRMS,
        convergence_dmax      = _GEOM_DMAX,
        maxsteps              = _GEOM_MAX_STEPS,
```

```fdf
# SIESTA: the medium stage's (publishable) MD block
MD.TypeOfRun      Broyden
MD.Steps     200
MD.MaxForceTol    0.04 eV/Ang
MD.MaxDispl     0.05 Ang
```

Settings the shipped ladder leaves alone carry the catalogue's defaults: SIESTA
`DM.Tolerance` 1×10⁻⁵, `MeshCutoff` 300 Ry, `MaxSCFIterations` 1000,
`PAO.BasisSize` DZP, and the run setting `Diag.Algorithm` ELPA-1STAGE (SIESTA's
own is ScaLAPACK); PySCF `mf.max_cycle` 100, `def2-SVP`, `B3LYP`+`d3bj`,
`density_fit` on.

---

## 5. Restart / continuation

What a continuing stage takes, per engine — SIESTA's `.XV`, `.DM` and `.CG`, PySCF's
`<JOB>.chk` and `<JOB>_optimized.xyz` — is
[`execution/project-layout.md`](?doc=execution/project-layout.md) § 2.3.4; the one
field that sets the engine's restart keywords (`MD.UseSaveCG`, `MD.UseSaveXV`, …),
[`execution/run-identity.md`](?doc=execution/run-identity.md) § 4; which files carry
and when, [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 4.2a. The
tuning question is the optimizer's history:

**Why keep CG history on a resume but not across a change of optimizer.** CG's
conjugate basis builds up over moves; discarding it wastes ~5–10 moves of warm-up.
But when the optimizer changes — CG → Broyden, as the shipped ladder does from its
`coarse` stage to its `medium` (`config/siesta.py`, `SIESTA_STAGE_PRESETS`) — the CG
basis means nothing to the new optimizer, and the `.CG` is withheld
(`siesta/warm-files.toml`: `requires_same = "optimizer"`); Broyden and FIRE keep no
history file. A CG stage that only tightens `MD.MaxDispl` carries it. PySCF's
geomeTRIC keeps no step history across stages at all: each stage's starts afresh
from the geometry and density it is handed
([`engines/pyscf.md`](?doc=engines/pyscf.md) § 3).

---

## 6. Worked decision — BDT/Au(111) junction

Walking the 2026-06-23 case through the framework:

| Question | Answer | Leads to |
|---|---|---|
| Target use? | Transport (NEGF — the electron-transport method — on a relaxed geometry) | **publishable** tier for the relax (the NEGF is its own quality axis) |
| Material class? | organic-on-metal interface, vdW | **Broyden**, not CG (§ 2.1) |
| Cell? | 4×4×1 surface supercell | 6×6×1 k-point grid (§ 2.7) |
| Current state? | CG oscillating 0.09–0.5 eV/Å for 20+ moves | the *optimizer + step cap* are wrong, not the threshold |
| `medium` stage `.fdf` | `MD.TypeOfRun Broyden`, `MD.MaxDispl 0.02`, `MD.MaxForceTol 0.04`, `DM.Tolerance 1e-4`, `MeshCutoff 350 Ry` | publishable tier, **but the step cap is tightened to 0.02 Å** (the § 2.1 fix that kills the CG oscillation — the rest is the publishable column) |

---

## References

Works with an entry in `docs/science/references.bib` (the References index reads it,
[`web/tabs.md`](?doc=web/tabs.md) § 5.6) are
cited by key in the text (`[Soler2002]`); the others are cited by author and year,
and their full reference is here.

- **CG** — Hestenes & Stiefel, *J. Res. NBS* **49**, 409 (1952); Polak & Ribière, *Rev.
  Fr. Inf. Rech. Opér.* **3**, 35 (1969).
- **Modified Broyden** — Johnson, *Phys. Rev. B* **38**, 12807 (1988).
- **FIRE** — Bitzek et al., *Phys. Rev. Lett.* **97**, 170201 (2006).
- **Geometry-optimization review** (the five-criteria convention, `GAU_TIGHT` as a
  vibrational prerequisite) — Schlegel, *WIREs Comput. Mol. Sci.* **1**, 790 (2011).
- **geomeTRIC** (translation-rotation internal coordinates) — Wang & Song, *J. Chem.
  Phys.* **144**, 214108 (2016).
- **Redundant internal coordinates** — Pulay & Fogarasi, *J. Chem. Phys.* **96**, 2856 (1992).
- **SIESTA method** (PAO basis, `MeshCutoff`) — [Soler2002]: Soler et al., *J. Phys.: Condens.
  Matter* **14**, 2745 (2002).
- **k-point grid sampling** — Monkhorst & Pack, *Phys. Rev. B* **13**, 5188 (1976).
- **def2 basis family** — Weigend & Ahlrichs, *Phys. Chem. Chem. Phys.* **7**, 3297 (2005).
- **def2-universal-JK-fit auxiliary** (the hybrid-DFT auto-pick) — Weigend, *J. Comput.
  Chem.* **29**, 167 (2008). (The Coulomb-only *J-fit* set is Weigend, *PCCP* **8**, 1057, 2006.)
- **B3LYP** — [Becke1993]: Becke, *J. Chem. Phys.* **98**, 5648 (1993). **D3(BJ) dispersion** —
  [Grimme2010, Grimme2011]: Grimme et al., *J. Chem. Phys.* **132**, 154104 (2010); *J. Comput. Chem.* **32**, 1456 (2011).
- **ωB97M-V** — Mardirossian & Head-Gordon, *J. Chem. Phys.* **144**, 214110 (2016).
- **PBE0** — Adamo & Barone, *J. Chem. Phys.* **110**, 6158 (1999). **M06-2X** — Zhao &
  Truhlar, *Theor. Chem. Acc.* **120**, 215 (2008). **r²SCAN** — Furness et al., *J.
  Phys. Chem. Lett.* **11**, 8208 (2020).
- **Surface-DFT force convention** (`EDIFFG = -0.01`) — VASP's documentation of
  the `EDIFFG` tag; the value is a common setting in VASP surface work, cited in
  § 2.3 as a convention *(source needed: the page)*.
- **PySCF** — [Sun2020]: Sun et al., *J. Chem. Phys.* **153**, 024109 (2020).
- **ELPA2 GPU port** (the multi-rank-per-GPU + MPS regime § 2.12 samples) —
  [Yu2021]: Yu et al., *Comput. Phys. Commun.* **262**, 107808 (2021).
- **NVIDIA MPS** (concurrent kernel execution for ranks sharing a device; the
  48-client ceiling) — [NvidiaMPS]: NVIDIA, *CUDA Multi-Process Service: Overview*.
  The equal-ranks-per-GPU and
  daemon-once-per-node rules are ELPA's own, in the
  `documentation/PERFORMANCE_TUNING.md` of the ELPA source tree shipped
  inside the `molbuilder-siesta-gpu` build.
