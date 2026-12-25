# The SIESTA `.fdf` emitter

**Role:** contract
**Domain:** engines
**Companions:** [`engines/overview.md`](?doc=engines/overview.md) (the shared
engine-emit + boundary-condition contract);
[`ops/installation.md`](?doc=ops/installation.md) (how the
`molbuilder-siesta-gpu` env is *built* from CUDA/ELPA source — a deployment
concern); [`science/validation.md`](?doc=science/validation.md)
(the preflight that gates emission); [`model/structure.md`](?doc=model/structure.md)
+ [`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) (the
`Structure` + cell it consumes); [`engines/tuning.md`](?doc=engines/tuning.md) (the
value owner — what numbers the convergence/quality knobs should carry);
[`execution/job-system.md`](?doc=execution/job-system.md) (running a stage ladder
on a scheduler) + [`engines/stages.md`](?doc=engines/stages.md) (what a stage is,
and where its deck comes from); [`model/parse.md`](?doc=model/parse.md) (reading
what SIESTA wrote: its output lines § 5d.5, the run record § 5d).

This is how molbuilder turns a `Structure` + a `SiestaConfig` into a
**SIESTA-runnable `.fdf` text**. SIESTA is a periodic-DFT code [Soler2002]; a `.fdf`
("Flexible Data Format") is its plain-text input file. The engine describes the
deck — `spec_for(struct, config, *, names, calculation=…, …) ->
DeckSpec` (`siesta/input.py`) — and `jobset prep` hands that spec to
`script_emit.prepare_deck`, which validates, renders (`script_emit.render_deck`),
writes and checks it.

> **Vocabulary.** The project's own words are indexed in
> [`README.md`](?doc=README.md), *Words this repository uses in a specific way*;
> the science terms used across chapters (DFT, SCF, XC, DM, Ry, open/closed
> shell, k-points, pseudopotential, PAO, Makov–Payne) are
> [`science/overview.md`](?doc=science/overview.md) § 8, the glossary. SIESTA
> keyword names (`SystemLabel`, `MeshCutoff`, `Diag.Algorithm`, …) are glossed
> inline where they first appear. A few recurring ones up front: **XC** = the
> exchange-correlation functional (the DFT approximation that sets accuracy);
> **DM** = the density matrix (the electron distribution the SCF loop iterates
> on); **Ry** = Rydberg (an energy unit, 1 Ry ≈ 13.6 eV); **`.psml`** =
> SIESTA's XML pseudopotential file format; **MD** = molecular dynamics, the
> prefix of SIESTA's relaxation keywords (`MD.TypeOfRun`, `MD.Steps`); the
> **diagonalizer / eigensolver** is the routine that solves for orbital energies
> each SCF step (ScaLAPACK and ELPA, a dense-matrix eigensolver library, are two
> such); **molwatch** = molbuilder's engine-agnostic run-progress log; the **run
> script** = the shell script prep writes beside each deck, which enters the
> conda environment and starts SIESTA (written by the code's `runwrap`).

---

## 1. The two surfaces

The same emitter is reached two ways — a developer/CLI surface and the web form:

```mermaid
flowchart LR
    subgraph IN["inputs"]
        S["Structure<br/>(atoms + optional cell)"]
        C["SiestaConfig<br/>(config/siesta.py)"]
    end
    CLI["CLI: molbuilder jobset prep<br/>(via the template)"]
    WEB["web Structure-optimization tab<br/><i>collects parameters only —<br/>renders no deck</i>"]
    R["spec_for(struct, config, *, names, calculation) → DeckSpec<br/>siesta/input.py"]
    P["prepare_deck(spec, …)<br/>script_emit.py<br/><i>validate → render_deck → write → check</i>"]
    OUT["JOB.fdf<br/>(+ sibling JOB.molwatch.log,<br/> + copied &lt;label&gt;.psml)"]
    S --> R
    C --> R
    CLI --> R
    WEB -.->|"the parameters it collected,<br/>via the template"| CLI
    R --> P --> OUT
```


- **Backend (Python).** `spec_for(struct, config, *, names, …)` returns the
  deck's `script_emit.DeckSpec` — its layout, how each setting is spelled, the
  values its record carries and the rules the finished deck must satisfy — and
  the framework renders it (`script_emit.render_deck`). The public surface is
  `spec_for` and `config.siesta.SiestaConfig`; `pseudos.copy_pseudopotentials`
  copies `<label>.psml` by the name SIESTA opens and no other (`pseudos.psml_sources`, the rule every check asks; [`science/pseudopotentials.md`](?doc=science/pseudopotentials.md) C1a). A deck reaches disk one way —
  `jobset prep`, which calls `spec_for` → `script_emit.prepare_deck` (validate
  → render → write → check) on the machine that will run it, and writes the
  siblings the deck's own text promises
  (`siesta/seam.py::_siesta_sibling_artifacts`).

  > **No engine has a verb of its own** *(the user, 2026-08-11;
  > [`process/conventions.md`](?doc=process/conventions.md) § 3)*: a deck comes
  > from `molbuilder jobset prep`, which calls exactly these functions on the
  > machine that will run it, so no value only that machine knows is guessed.
- **Frontend (web).** The Structure-optimization tab **collects parameters and
  produces no artifact.** It makes two calls: `/api/build/schema/siesta`, which
  renders the form **from the catalogue** (`_shared.catalogue_to_form_schema`),
  and `/api/build/preflight`, which validates live and places each finding
  beside the control it is about
  ([`science/validation.md`](?doc=science/validation.md)). It renders no deck
  and writes no file; a deck comes from `prep`.

### 1.1 Where the config comes from — the emitter starts from the template

*(the user, 2026-08-11)* `jobset/prep.py` takes the
description plus its template and emits one deck per element of the resolved
`ParameterSet`, rebuilt into the class SIESTA's record names
(`SiestaConfig`), through its seam's `spec_for`: the seam hands back the deck's **form**, a `DeckSpec`, and
the framework renders, writes and checks it
([`execution/script-preparation.md`](?doc=execution/script-preparation.md) § 4.3).

> **The deck starts from the layered description** — the template's items,
> resolved through this stage and this machine into an ordinary `SiestaConfig`,
> which `prep` hands to `spec_for`.

**The seam does not move, and that is the point.** In
`spec_for(struct, config, *, names, …)` the config dataclass
stays the one object of settings handed to the engine — `names`, the stage's
(`runfiles.RunNames`), give its stage token and every name the deck prints —
and `prep` hands the same object to `script_emit.prepare_deck`, which is what
lets the *same* object be validated and rendered
([`engines/stages.md`](?doc=engines/stages.md) § 4 R1). What changes is the layer above
it — who builds that object, and from what.

```mermaid
flowchart LR
    T["<b>&lt;label&gt;.template.toml</b><br/><i>every parameter, one item each,<br/>each carrying its kind</i><br/>floor 2 · portable"]
    O["<b>task.json</b><br/>this stage's overrides"]
    M["<b>this machine</b><br/>ranks · GPUs · env<br/>floor 1"]
    C["<b>SiestaConfig</b><br/><i>an ordinary instance —<br/>not a new type</i>"]
    SP["<b>spec_for</b> → DeckSpec<br/>siesta/input.py"]
    V["validate(struct, cfg)<br/><i>render_deck's first step</i>"]
    R["<b>render_deck</b><br/>script_emit.py"]
    D["the deck"]
    T -->|"prep step 2"| C
    O -->|"prep step 2"| C
    M -->|"prep step 2"| C
    C --> SP --> V --> R --> D
    C -.->|"keywords: kind in {engine, deck}"| R
```

**Three things the emitter does not do:**

| | what the emitter does not do | why |
|---|---|---|
| **1** | **reading anything outside the config.** `molbuilder/siesta/` reads no `.stage` ([`engines/stages.md`](?doc=engines/stages.md) § 1.1: the emitter never learns the word) — and a person's own USER-CUSTOM text is not the emitter's to fetch either: the one writer, `script_emit.write_script`, merges it from the deck it replaces, and it is no item ([`engines/template.md`](?doc=engines/template.md) § 9.2) | the template is meant to be complete. Anything the emitter fetches for itself is a value the description does not record, and therefore a deck nothing can reproduce |
| **2** | **always computing, always emitting.** `BlockSize` unset writes no keyword, and SIESTA uses its own automatic; set, it is written verbatim — a `24` as `24` ([`engines/tuning.md`](?doc=engines/tuning.md) § 2.11) | an emitter that always writes a line cannot say *SIESTA's own automatic*, which is a legitimate scientific answer — the same shape as `Diag.Algorithm ScaLAPACK`, which § 7 also emits as nothing |
| **3** | **emitting items that are not its own as keywords.** Only `kind` in `{engine, deck}` becomes a keyword; `wrapper` and `produce` items reach the writer with the config and shape only its comments, its records and the order of its species (`species_order`) ([`engines/template.md`](?doc=engines/template.md) § 6) | *"a SIESTA producer must not try to emit a `wrapper` item as a keyword — SIESTA would not understand it"* |

**What it does not change:** every block in § 3, the charge contract (§ 4), the
spin contract (§ 5), the lattice and k-point grid (§ 6), and the eigensolver rules
(§ 7). Those are about turning a config into text, and that job is unchanged —
which is exactly why the config object is the right seam to keep.

Anything still open on this seam is in the one plan,
[`plans/plan.md`](?doc=plans/plan.md) (R3 — the contract holds the rule,
the plan holds the order).

---

## 2. Public API + a worked example

```python
@dataclass
class SiestaConfig: ...                                             # config/siesta.py

spec_for(struct, config, *, names,
         calculation, vibration=None,
         part=None, state=None, trial=None,
         point=None, scratch_dir=None, contours=None,
         citation=None) -> DeckSpec                                 # siesta/input.py
copy_pseudopotentials(species, lib, dest_dir, *, plan=None, say=True) -> list[str]  # pseudos.py → the species labels whose <label>.psml was MISSING
```

A deck is made on the road: `molbuilder describe` describes the calculation, and `prep`
writes the deck on the machine that will run it — a SIESTA run states its
ranks and the cores per rank, and on a machine with a queue its queue, time limit
and memory too (`--domain`, `--time`, `--mem`):

```bash
molbuilder describe --structure P/structure/hemeC.xyz --bundle P/optimization/hemeC \
    --engine siesta --calculation optimization --psml-lib pseudopotential
molbuilder jobset prep task --group 1 --bundle P/optimization/hemeC --target this \
    --np 4 --cpus-per-task 1
```

The deck `prep` writes opens with its *Run with* comment block
(`# === Run with ===`, written when verbose comments are on, the default),
then the runtime hints the run states (`# runtime.omp_threads_requested`,
`# runtime.max_memory_mb`), then the header from `SystemName` on; its records
— the machine-record banner, provenance, bench-marks — are its tail (§ 3
below; [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 3.1).
The header block reads:

```fdf
SystemName        hemeC
SystemLabel       hemeC
NumberOfAtoms     42
NumberOfSpecies   3
```

**The pseudopotentials travel with the calculation**: `describe --psml-lib`
copies them in (they are its data files), `prep` fetches from the same
`psml_lib` any the folder still lacks — the folder wins — and refuses to
render a deck whose pseudos are still absent, naming the elements and where it
looked for the library ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.5a). A deck whose
pseudopotentials are absent cannot run
([`process/conventions.md`](?doc=process/conventions.md) § 3).

---

## 3. What the `.fdf` contains (sections, in emission order)

The deck's spec lays these blocks out in order (`spec_for`'s layout), and
`script_emit.render_deck` writes them in that order: the engine body IS the
file's head ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 3.1, physics-first order) — after
its opening comments (§ 2), the file **begins at row 1 below**.  The reserved
blocks every deck ends with follow it as the tail, in [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 3.1's order: `user-custom` placeholder, the machine-record banner,
`provenance`, `bench-marks`, `atom-metadata` and `engine-offset` on every
deck, and `vibration` last on a force-constant deck — which is why
`tail -40` on any deck shows its record.  Parsers find every block by its
MARKERS, never by position, so this order is ergonomics, not interface.
`SystemLabel` is the basename SIESTA prefixes every output file with;
`MeshCutoff` sets the real-space integration grid
fineness (Ry); `PAO` = the pseudo-atomic-orbital basis.

| # | Section | Emitted from | Notes |
|---|---|---|---|
| 1 | Header | `SystemName` / `SystemLabel` / atom + species counts | `SystemName` == `SystemLabel` == `cfg.system_label` (same value, default `"siesta"`) |
| 2 | Lattice (3×3 Å) | `cell.to_engine` — the cell the structure states, or its vacuum box | § 6 |
| 3 | Species table | `%block ChemicalSpeciesLabel`, in the one species order every engine asks (`chemistry.species_order`: by atomic number, hydrogen placed as a chemist writes the formula; the `species_order` item, when set, verbatim — [`model/chemistry.md`](?doc=model/chemistry.md) § 3a) | |
| 4 | Atomic coordinates | `%block AtomicCoordinatesAndAtomicSpecies` (Å) | every atom, no reorder — but a vibration's call: held atoms first, from a sorted copy of the structure, the block read from `coordinates.fdf` beside the deck (`< coordinates.fdf`, [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 4) |
| 5 | **Held atoms** | `%block Geometry.Constraints` (1-based indices) | only if the structure holds atoms for its kind (`Structure.held_atoms`, handed the kind's `holds_for_spectrum`: a vibration's both held labels, every other kind's `frozen_atoms` label); the 3-stage boundary carrier (the labels: [`model/structure-annotations.md`](?doc=model/structure-annotations.md) § 2; the rule for every engine: [`engines/overview.md`](?doc=engines/overview.md) § 3) |
| 6 | Basis & grid | `MeshCutoff`, `PAO.BasisSize`, `PAO.EnergyShift` | |
| 7 | XC (+ dispersion template) | `XC.functional`, `XC.authors` | for an XC with no dispersion of its own, a commented template offering a vdW-aware XC, `DFTD3 T` (D3 [Grimme2010]) or the D2 pair potential in `MM.Potentials` (Grimme 2006) — checked against the manual and the parser, *Reference sources* below |
| 8 | SCF | `SolutionMethod`, `SCF.Mixer.Weight`, `SCF.Mixer.History`, `DM.Tolerance`, `SCF.H.Tolerance`, … | both SCF tests stated; the solution methods each kind offers; tolerances to two significant figures — *The SCF row*, below the table |
| 9 | Spin | `Spin <option>` (v5 single-line) + `Spin.Fix`/`Spin.Total` for a pinned count | `Spin` always, `non-polarized` included — § 5 |
| 10 | NetCharge | `NetCharge ±N` | always, at 0 too, beside where it came from; never on a transport stage (its junction is neutral by rule) — § 4 |
| 11 | k-point grid | `%block kgrid_Monkhorst_Pack` — the stage's k-point grid, counts and offset, from `kmesh.write` | § 6.1 |
| 12 | **Parallel (MPI)** | `BlockSize`, `Diag.ParallelOverK` | the ScaLAPACK/ELPA orbital-distribution block. **Tunable, and omitted entirely by default**, which is how SIESTA's own automatic is requested — the two states and the guidance are [`engines/tuning.md`](?doc=engines/tuning.md) § 2.11 |
| 13 | Diagonalizer | `Diag.Algorithm` / `Diag.ELPA.GPU` | § 7 |
| 14 | Geometry optimisation | `MD.TypeOfRun` (CG / Broyden / FIRE — Bitzek et al. 2006) + `MD.Steps` + `MD.MaxForceTol` + `MD.MaxDispl`. molbuilder runs no molecular dynamics *(the user, 2026-10-25)*: `MD.FinalTimeStep`, which bounds SIESTA's dynamics and which SIESTA reads at its own default on every run, is not written, and the section's note says so | skipped if `relax_type == "none"` |
| 15 | Output flags | `WriteForces`, `WriteCoorStep`, `WriteCoorXmol`, `SaveHS`, … | `WriteForces` and `WriteCoorStep` always `true`, on every kind: molbuilder reads each step's forces and coordinates back, so the stage fixes them (`role`, [`engines/template.md`](?doc=engines/template.md) § 6.4). `SaveHS` on by default, as SIESTA's own — off on a vibration, whose `.HSX` nothing reads ([`engines/vibration.md`](?doc=engines/vibration.md) § 3.1) |
| 16 | Troubleshooting block | inline tuning hints | only if `verbose_comments` |

**The SCF row (8).** The density matrix is mixed by Pulay's scheme, which
extrapolates from past iterations [Pulay1980]. **Both tests SIESTA 5 requires
of every SCF are stated**: `DM.Tolerance` bounds dDmax, the largest change of a
density-matrix element per cycle, and `SCF.H.Tolerance` bounds dHmax, the
largest change of a Hamiltonian element (eV); a cycle is converged when both
hold (`read_options.F90`; what the Results tab draws of them,
[`web/trajectory.md`](?doc=web/trajectory.md) § 3.0). An optimization and a
vibration offer the solution methods `diagon` and `OMM` (`offered`,
[`engines/template.md`](?doc=engines/template.md) § 6.3a); `transiesta` is a
transport device's, fixed by its stage. `DM.Tolerance`, `SCF.H.Tolerance` and
`DM.EnergyTolerance` are written with two significant figures (`1.0e-05`), as
PySCF's tolerances are ([`engines/pyscf.md`](?doc=engines/pyscf.md) § 7.1).

**The vibration kind's force-constant deck** — the deck of a `freq` stage's
force-constant phase (`fc`); the run's relaxation phase (`relax`) renders the
whole table — renders this table without row 14 — a
force-constant run relaxes nothing — plus a *Force constants* section and the
`MD.TypeOfRun FC` block, from a copy of the structure sorted held-first so
the free atoms are one `FC.First`..`FC.Last` range, with its own start
state: [`engines/vibration.md`](?doc=engines/vibration.md) § 5.3.

**Verbose comments (default on).** Every numeric parameter is preceded by a `# …`
block: what it controls (one sentence), a sensible range, and what to tweak when
it misbehaves. Removing/changing one of those comments is a spec change and
triggers a test update.

**One step count for every relaxation (SIESTA 5.4.2).** `MD.Steps` bounds
*every* relaxation mode — CG, Broyden **and** FIRE — and `SaveHS` writes the
Hamiltonian and overlap. SIESTA ignores a keyword it does not know without a
word, so each keyword the deck writes is one the manual names.

---

## 4. The charge contract

The charge is the electronic state's (`electronic_state.electronic_state`),
resolved once per deck in its one order — 0 on a transport stage (the leads set
the electron number), else a stated `net_charge` (0 included, a statement, not
a blank), else the charge the structure's run recorded (ES7), else the backbone
phosphate rule (`formal_charge_from_phosphates`):
[`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md)
§ 2a.1a; the rule itself is [`model/chemistry.md`](?doc=model/chemistry.md) § 1's.

`NetCharge ±N` is written **always**, at 0 too, on every deck but a transport
stage's — nothing reaches the engine by omission
([`engines/template.md`](?doc=engines/template.md) § 6.6) — with a comment naming
where it came from: *"NetCharge: -1 (detected: 1 deprotonated phosphate group)"*.
A transport deck writes none and says so in its comment
(`# NetCharge: not written -- +0 (rule).`), the junction neutral by rule.

**Vacuum adequacy — report, never mutate.** The cell comes from
`struct.resolve_cell()` (isolated axes = bbox + 2·vacuum — see
[`model/structure-periodicity.md`](?doc=model/structure-periodicity.md)); there is
**no `cfg.cell_padding`** field. Too little vacuum on an isolated axis is
**reported and never fixed for you**: the geometry is the user's, so molbuilder
says what is wrong and leaves it alone. The thresholds are
`VACUUM_MIN_NEUTRAL_ANG = 8.0` and `VACUUM_MIN_CHARGED_ANG = 25.0`
(`cell.py`, below the validator, so the box's notice of a defaulted vacuum
says the same number; `validation/siesta.py` judges by them, and the charged
one is also the deck's note, `siesta/input`). ≥ 25 Å keeps a charged molecule's density well clear
of its images; it does not make the image energy small. SIESTA gives any charged
cell a uniform compensating background — that makes the periodic electrostatics
finite, it corrects nothing — and the monopole's image energy falls only as
1/L: q²α/2L, ≈ 0.37 eV for q = 1 at L ≈ 55 Å — 25 Å of vacuum on each side of a
~5 Å molecule — in a simple cubic cell (α = 2.837 [MakovPayne1995]). The term is SIESTA's own where it applies it (`siesta: Emadel`, a
molecule in a simple, face- or body-centred cubic cell —
[`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md)
§ 2a.4). A neutral molecule needs ≥ 8 Å, enough that basis orbitals (4–7 Å per
atom at DZP) cannot reach across the gap, which is 2×vacuum.

The check is a **validator** (`_check_siesta_vacuum_adequacy`, emitting
`cell.vacuum_thin`). It is not a Python warning inside the emitter, because a
warning reaches only the server's stderr and no web user — a box far too thin
would reach SIESTA with nothing said. As an `Issue` the same advice reaches the browser panel and the CLI report alike;
that is clause **R5** of the delivery contract,
[`science/validation.md`](?doc=science/validation.md) § 4.1.

The **default vacuum gap** — 3 Å per side when no vacuum is set — is
[`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) § 6.1's:
it keeps the box well-formed, not converged, so a default-gap box is reported
thin, correctly; the two thin-gap checks in one currency (vacuum per side, the
image gap twice it) are its § 6.1a's.

**The Makov–Payne script (charged molecule).** When the resolved charge is not
0, **`prep` writes** a `makov_payne_correction.py` post-process script beside
every deck it writes — a stage's, and each phase folder of a vibration's run (a
transport stage's charge is 0 by rule, so it never gets one) — through
`siesta/seam.py::_siesta_sibling_artifacts` → `siesta/makov_payne.py`. After
the run it estimates the residual image-charge energy. It is not part of
the `.fdf` itself: the deck's own text instructs
`"${CONDA_PREFIX:?}/bin/python" makov_payne_correction.py`, the run's env
active — its own Python, by its path
([`ops/installation.md`](?doc=ops/installation.md) M6; the script carries no
interpreter line) — and that file has to exist, which is why one writer owns
both routes.

- **What it reads.** The stage's own output, `<label>_<NN>_<stage>.out` — its
  last energy, its cell and SIESTA's own `Emadel` — with SIESTA's one reading
  pass, from the monitor's bundle beside it in every run (`mb_monitor.pyz`), so
  it runs where molbuilder is not installed and reads the output as every
  other reader does.
- **It reports the structure's own energy** — the step each phase's rule names
  (`vibration_phases.PhaseRule.energy_step`): a run's last, but a
  force-constant run's first, its reference geometry before the displaced ones.
- **It adds only what SIESTA did not** — it reads `siesta: Emadel` first — and
  a charged slab or crystal, where the monopole formula does not hold, gets no
  script: [`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md)
  § 2b owns the rule.

---

## 5. The spin contract

An open-shell system (radical, transition metal, triplet) run without spin
polarisation **silently produces the wrong electronic structure**, so the spin is
never left to SIESTA's default: it is the electronic state's
([`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md) § 2a),
two template items shared with PySCF, where a blank means *work it out*.

- `spin_treatment`, in the engine-neutral words, spelled as SIESTA's **v5
  single-line keyword** (`siesta/layout.SPIN_SPELLING`): `restricted` →
  `Spin non-polarized`, `unrestricted` → `Spin polarized`, `non-collinear` →
  `Spin non-colinear`, `spin-orbit` → `Spin spin-orbit`. `Spin` is written
  **always**, `non-polarized` included. The v4 `SpinPolarized` keyword is never
  written. `spin-orbit` REQUIRES fully-relativistic pseudopotentials — the
  catalogue help and the pseudopotential check say so. `restricted-open` is a
  formalism SIESTA does not have, refused by name (ES4).
- `unpaired_electrons` — 2S, 0 to 10, or `free`. A pinned count beside
  `unrestricted` is the **two-line** pin (`Spin.Total` splits the electrons
  N↑ = (N + Spin.Total)/2, so it is the count of unpaired electrons):

  ```fdf
  Spin.Fix    .true.       # without this line, Spin.Total is silently ignored
  Spin.Total  2.0          # the unpaired-electron count, 2S
  ```

  `free` writes no pin: the moment floats, and SIESTA starts every atom at its
  largest moment, aligned (`m_new_dm.F90`). Under `non-collinear` or `spin-orbit`
  the count can only float — SIESTA stops on `Spin.Fix` there — and so under
  `unrestricted` on a transport stage, which TranSIESTA cannot hold (`m_ts_options.F90`):
  a count nobody stated floats, a stated one is written as stated and SIESTA's
  stop said beforehand, as information (ES6; the user, 2026-11-02), and
  `restricted` with a count above 0 is refused (ES5: two stated values that
  conflict).

The checks are the state's one family, asked for every engine and kind: parity
at the resolved charge for a finite system (ES3), the open-shell guard (ES9), a
metal-driven count warned until it is stated (ES8)
([`science/validation.md`](?doc=science/validation.md)).

---

## 6. Lattice & the k-point grid

**Lattice (§ 3, row 2).** The box is the structure's own — the cell it states, or its vacuum
box (isolated axes = bbox + 2·vacuum) — with the atoms placed in it by the one
placement door, `cell.to_engine`; the deck works out no box of its own, and a box
with no volume is refused in the cell checker's one sentence. The per-axis / periodicity behaviour (which axes are
periodic vs vacuum, `axis_kind`, `resolve_cell`) is the model's contract —
[`model/structure-periodicity.md`](?doc=model/structure-periodicity.md).

### 6.1 The k-point grid — one per stage, decided in one place

**What a k-point is.** In a periodic structure the electrons' waves repeat
from one copy of the cell to the next, apart from a phase shift; a k-point is
one such shift — one value of the electrons' wavevector k, in reciprocal
space. A calculation samples a regular set of them and averages. Every deck
molbuilder writes for SIESTA or tbtrans samples k on a **k-point grid**
(Monkhorst–Pack; Monkhorst & Pack 1976): a count and an offset along each axis of the cell, a
4 × 4 × 1 k-point grid for example. *(This section says "k-point grid", never
"mesh": in SIESTA the mesh is the real-space grid set by `MeshCutoff`.)*
`(1, 1, 1)` — Γ alone, the single point k = 0 — is right for an isolated
molecule in vacuum, where nothing repeats, and too coarse for a real crystal
([`engines/tuning.md`](?doc=engines/tuning.md) § 2.7 has the recipes). The counts and the offset are
calculation parameters — `kgrid`, `kgrid_displacement`, `tbt_k_grid`,
`electrode_kz` — never `Structure` fields.

**What the k-point grid is on a stage is decided in one place,
`molbuilder/kmesh.py`**, from two facts and the template's values: each axis's
kind, as the structure states it (`Structure.axis_kind`,
[`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) § 2),
and what the stage does along the calculation's transport direction (z).
`kmesh.mesh_for(cfg, axis_kind, kind=, rung=, program=)` returns a `KMesh` —
three `KAxis`, each carrying the axis's kind, its role on this stage, the
count and offset written, and the item that answered — worked out once per
deck and carried in its derived context; or nothing, when a value it needs is
not three numbers, which is the declared type's refusal to give. The deck's
writer, the settings gate and the derived settings read that one object; none
of them works the grid out again. A finished run's record keeps what its deck
wrote, read back from the deck itself.

| the axis | role | count | offset | answered by |
|---|---|---|---|---|
| periodic | sampled | `kgrid[i]` — on tbtrans, `tbt_k_grid[i]`, and when that is left blank, three times `kgrid[i]` where `kgrid[i]` is above 1 (`kmesh.transmission_start`; [`engines/transport.md`](?doc=engines/transport.md) § 0.3b) | `kgrid_displacement[i]` | the template — a blank transmission k-point grid, by its rule (`KMesh.derived`) |
| isolated | gamma | the same item | the same item | the template — above 1 it samples only the structure's periodic images, separated by vacuum, and is warned |
| a transport calculation's transport direction (z), on the seed, the device and the transmission | open | **1** | **0** | the axis: on the device and the transmission it is the open boundary, where the leads' self-energies take the place of a sum over k-points along z; on the seed, a long cell whose density is only the device's starting point ([`engines/transport.md`](?doc=engines/transport.md) § 0.2) |
| the same axis on a lead's stage | lead | `electrode_kz` | **0** | the lead's own item: a lead is periodic bulk metal along z, and its Hamiltonian and Fermi level are what the device's self-energy is built from; TranSIESTA compares its offset with the device's on every axis ([`engines/transport.md`](?doc=engines/transport.md) § 0.2) |
| an axis declared `transport` in any other calculation — relaxing a junction | sampled | as periodic | as periodic | the template: the deck is periodic along it *(user, 2026-09-30)* |

A transport calculation's transport direction is the cell's third vector,
`c`, along z: the composition states it (`transport/compose.py`,
`kmesh.TRANSPORT_AXIS`). **The seed takes one k-point there too**: it is
periodic along z, but its cell is long there, and its density matrix is only
the device's starting point
([`engines/transport.md`](?doc=engines/transport.md) § 0.2). The engines agree where
they force it: TranSIESTA's NEGF step and tbtrans put that axis at one k-point
with zero offset whatever a deck says (`ts_kpoint_scf.F90`,
`process_k_cell_displ`, in TS mode; `m_tbt_kpoint.F90`, `read_kgrid`: *"We
MUST kill all k-points in this direction"*). The seed, a plain SIESTA run, and
the device's own periodic start read the grid as written, so the rule writes
the one k-point itself on every open stage.

**One writer.** `kmesh.write(mesh)` is the only text a k-point grid has:
SIESTA's `%block kgrid_Monkhorst_Pack` and tbtrans's `%block TBT.k`, three
rows of counts, each with its offset column. SIESTA reads a row of one to four
values (`kpoint_t.F90`); tbtrans reads its block only when a row carries the
offset column — a row of three counts is not read, and T(E) is computed at Γ
alone (`m_tbt_kpoint.F90`, `read_kgrid`) — so the column is written always.
The list form, `TBT.k [3 3 1]`, carries no offset, so the block is written
always too — one form whether or not the grid is displaced. The
transmission deck carries two k-point grids: `TBT.k`, the transmission's own,
and the ladder's shared SCF block, which tbtrans reads only when `TBT.k` is
absent — kept as the deck keeps the other settings the ladder shares (Class A,
[`engines/transport.md`](?doc=engines/transport.md) § 2a.3).

**What reads the k-point grid.** `Diag.ParallelOverK`'s automatic answer —
*more than one k-point, and a solver other than ELPA* (SIESTA's manual: ELPA
*"is not compatible with Diag.ParallelOverK"*; set on with ELPA, it is written
as set and prep warns) — is counted on the grid the deck writes: a lead's
`kx ky 100`, not the template's `kx ky 1`. The dipole advisory reads no grid:
it asks the axes SIESTA computes on, a box of vacuum on every one
([`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) § 2.1).
A finished SIESTA run's recorded contract records its counts (`kgrid`, all three) and its offset (`kgrid_displacement`)
(`parse/contract.py`, `K_MESH_RECORD_KEYS`); a transport citation carries
both into the template, the transport axis laid on by the rule above.

**What a kind fixes.** On a kind with leads — a transport calculation —
no stage reads the third component of `kgrid`, `tbt_k_grid` or
`kgrid_displacement` as a choice: the open stages write 1 and 0, a lead
writes `electrode_kz` and 0. Which stages are leads is the kind table's
([`execution/architecture.md`](?doc=execution/architecture.md) § 3.3), asked by the stage's name.
`kmesh.fixed(item, kind)` names those components with the reason; the form
shows them locked, and every door refuses another value through the one
per-value door, `template.why_not`
([`engines/template.md`](?doc=engines/template.md) § 5.3).

**The checks — one each, on the k-point grids a deck writes** (`kmesh.check`,
all of a deck's grids at once: the offset is one value every grid shares, so
its finding is said once; a grid built from a value the per-value door
refused is not judged — that refusal stands alone).

| finding | severity | where it is decided |
|---|---|---|
| an isolated axis sampled with more than one k-point | warn — `k > 1` is the person's explicit statement *(user, 2026-08-20)*; the extra k-points sample only the structure's periodic images, separated by vacuum, cost for nothing | `kmesh.check`, the settings gate |
| on a transport calculation's SCF stages, an isolated axis sampled with more than one k-point **while the other axis of the electrode plane (x, y) is periodic** — a stripe | info — TranSIESTA stops the device: a lead that repeats along one axis of the electrode plane must take one k-point along the other, where it has no neighbours (`ts_electrode.F90`, `check_in_cell`: *"found incompatible k-grids"*), and the seed and both leads run first. Said beforehand, the deck written as set — the engine's stop is the engine's *(the user, 2026-11-02)*. A wire, isolated along both x and y, passes that check and is warned as above | `kmesh.check`, the settings gate — at the seed's `prep`, before anything runs |
| a sampled axis — periodic, or `transport` in a calculation that is not a transport one, where the deck is periodic along it *(user, 2026-09-30)* — with more than one k-point, whose periodic images sit ≥ 5 Å apart (the geometric gap: the cell's extent less the atoms' span on that axis) | warn — the geometric gap is the real vacuum, whether or not a vacuum was set, and images that far apart are usually meant to interact weakly or not at all; the finding names the gap and says *"if deliberate, carry on"*: a weak image interaction is a legitimate choice only the person can judge | `kmesh.check` |
| an offset on an axis sampled with one k-point | warn — it moves that one k-point off Γ (SIESTA and tbtrans read the offset modulo 1, so 1.0 is Γ again) | `kmesh.check` |
| a component a kind fixes, holding another value | refused — along z the device and the transmission are open, both engines take one k-point there, and the seed's density is only their starting point, while a lead samples z by its own count, `electrode_kz` ([`engines/transport.md`](?doc=engines/transport.md) § 0.2) | `kmesh.fixed` through `template.why_not` — every door |
| a count at or below 0, `electrode_kz`'s among them | refused — 0 samples nothing; a lead's count of 1 is warned by its range, below | the items' own limits, `above` ([`engines/template.md`](?doc=engines/template.md) § 5.3) — every door |
| `electrode_kz` below 50 or above 200 | warn — outside its recommended range, `[50, 200]` ([`engines/transport.md`](?doc=engines/transport.md) § 0.2); 50 is the SIESTA manual's floor ("at least >50 should easily be reachable"), not a proof of convergence: only raising it and seeing the lead's Fermi level stay put shows it has settled | its recommended `range` |
| on a transport calculation, a transmission k-point grid the person set **above the Γ point while the shared k-point grid is Γ alone** (1 × 1, no offset) | warn, never refused *(user, 2026-10-17: "We should let tbtrans handle it. Prep can detect and warn but user decide what to do")* — a device computed at Γ alone is saved in a form that works only at k = 0, so tbtrans either stops as it starts or runs on with an invalid T(E) (the cases, by example, and the two ways on: [`engines/transport.md`](?doc=engines/transport.md) § 0.3b) | `kmesh.check`, the settings gate, on the transmission's deck |
| on a transport calculation, a transmission k-point grid the person set **coarser than the shared k-point grid** along x or y | warn — T(E) needs at least the k-points the density was converged on, and usually many more (the manual: "much denser"); a blank one is three times the shared grid and never coarser ([`engines/transport.md`](?doc=engines/transport.md) § 0.3b) | `kmesh.check`, the settings gate, on the transmission's deck, which carries both grids |
| on a transport calculation, one k-point (k = 1) along a periodic direction of the electrode plane (x, y) | warn — a single k-point there treats every sideways copy of the cell as in phase; known to add false peaks to T(E) and shift the conductance by tens of per cent *(the user, 2026-10-09; [`engines/transport.md`](?doc=engines/transport.md) § 0.3b)*; said where the person sets the grid, never on a transmission grid worked out from the shared one | `kmesh.check`, the settings gate |

`k = 1` on a periodic axis states nothing and is checked not at all *(user,
2026-08-20)* — save on a transport calculation, the row above; a periodic axis
sampled more than once whose images sit closer than 5 Å is silent, everything
checking out.

**Where the image-gap check can be quiet.** The gap's arithmetic is exact for
an orthogonal cell with unwrapped coordinates, the common case: a skewed cell's
axis length overstates the distance between images across it, and wrapped
coordinates can hide the gap. Both err on the quiet side of a warning.

**Nothing judges an axis the person stated nothing about** — yet a junction
whose axis kinds were lost between tabs and kept its `2 2 1` grid is still
caught: each axis wrongly declared isolated and sampled twice earns the first
row's warning.

---

## 7. The eigensolver — `Diag.Algorithm` + the optional GPU accelerator

> **The cross-engine rules are [`execution/gpu.md`](?doc=execution/gpu.md)'s**
> (G1–G11: the person decides, G1, G2; it is the same calculation, G11; nothing
> falls back silently, G6; each engine renders the one item its own way, G1;
> the bench's grid-family axis, § 3.1), and
> [`engines/overview.md`](?doc=engines/overview.md) § 3a sets the two engines side by
> side — where each stops and why the moment differs. **This section is
> SIESTA's mechanism** — which keyword, which solver it requires, and why
> availability is settled at `prep` rather than at run time.

```mermaid
flowchart TD
    A{"Diag.Algorithm?"}
    A -->|ScaLAPACK| S["emit NOTHING<br/>(SIESTA's built-in default)<br/>env → molbuilder-siesta"]
    A -->|"ELPA-1STAGE / ELPA-2STAGE"| G{"use_gpu?"}
    G -->|"true"| GPU["Diag.Algorithm ELPA-…<br/>Diag.ELPA.GPU .true.<br/>env → molbuilder-siesta-gpu<br/><i>the only ask needing a source build</i>"]
    G -->|"false"| CPU["Diag.Algorithm ELPA-…<br/>Diag.ELPA.GPU .false.<br/>env → molbuilder-siesta<br/><i>CPU-ELPA runs in the packaged env</i>"]
    A -.->|"ScaLAPACK + use_gpu"| ASKED["emit NOTHING, the GPUs asked as stated<br/>env → molbuilder-siesta-gpu"]
```

Two **orthogonal** decisions:

1. **`Diag.Algorithm` — the eigensolver, independent of hardware.** `ScaLAPACK`
   (SIESTA's default divide-and-conquer) / `ELPA-1STAGE` / `ELPA-2STAGE` (**ELPA** =
   a dense-matrix eigensolver library; Marek et al. 2014). **ELPA runs on CPU *and* GPU.** Affinity
   (a hint, not a rule): GPU favours 1STAGE, CPU favours 2STAGE. **molbuilder's
   default is `ELPA-1STAGE`**, not SIESTA's own ScaLAPACK *(user, 2026-10-12:
   "we know that works better for most cases")* — so a deck states
   `Diag.Algorithm ELPA-1STAGE` unless the person picks another.
2. **`cfg.use_gpu` — an accelerator on top of an ELPA choice.** On → the ELPA
   solve runs on the GPU (`Diag.ELPA.GPU .true.`), GPU-only with no silent CPU
   fallback. Off with an ELPA algorithm → CPU-ELPA (`Diag.ELPA.GPU .false.`).
   With any other solver the deck carries no `Diag.*` line, and the run is
   prepared as asked — its GPUs asked, its environment the GPU build
   ([`execution/gpu.md`](?doc=execution/gpu.md) G3). The solver and the GPU are two of
   the person's choices; molbuilder couples neither to the other and says
   nothing of the pair *(the user, 2026-11-02)*.

**Emission:**
- `ScaLAPACK` → emit **nothing** (SIESTA's built-in default).
- `ELPA-*` → **always** emit `Diag.Algorithm <choice>` **and** an explicit
  `Diag.ELPA.GPU .true.`/`.false.`. E.g. CPU-ELPA:

  ```fdf
  Diag.Algorithm   ELPA-2STAGE
  Diag.ELPA.GPU    .false.
  ```

**The `.false.` is written explicitly**, never left to the engine's default
(SIESTA reads `Diag.ELPA.GPU` with a `.false.` default, `diag_option.F90`). A
CPU-ELPA job on Sol with the flag omitted crashed with `cudaGetLastError: unknown
error` (Sol job 57852378). `Diag.ELPA.GPU` alone (no
ELPA `Diag.Algorithm`) is silently ignored — both keywords are required.

### 7.1 GPU is just a different setting — best performance & what to look for

Turning on the GPU changes *where the eigensolve runs*, nothing about the chemistry.
The practical guidance:

- **When it pays off.** GPU-ELPA wins when the **diagonalization dominates** — a
  large, dense Hamiltonian — because ELPA is *one* call per SCF iteration; the rest
  (mesh integration, density-matrix mix, H rebuild) stays on the host. For small
  systems the GPU launch overhead isn't worth it — stay on ScaLAPACK or CPU-ELPA.
- **Sharing the GPU across ranks (MPS).** Several ranks share one GPU through
  NVIDIA's Multi-Process Service [NvidiaMPS], which this ELPA build needs because
  it links no NCCL (NVIDIA's multi-GPU collective library). When the run script
  starts it, and how to turn it off, is
  [`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 3.3; the rank
  count is the one the run states — there is no GPU default — and about **4
  ranks per GPU with MPS** is this build's tuned point
  ([`engines/tuning.md`](?doc=engines/tuning.md) § 2.12).
- **Numerical equivalence.** ELPA on the GPU and on the CPU, with the same
  `Diag.Algorithm`, agree to about 1e-6 eV in the total energy on A100 GPUs
  [Yu2021]; that molbuilder's own builds converge to the same total energy
  within about 1e-5 eV across their build options is stated with no run on
  record *(source needed)*. So develop and test on CPU-ELPA and run production
  on the GPU with the physics unchanged.

**What to look for.** The dangerous failure is a **silent CPU fallback**: ELPA can
quietly run every SCF step on the CPU while `nvidia-smi` still shows a clean, busy
GPU. The canary is `molbuilder envs validate molbuilder-siesta-gpu`'s
`elpa gpu codepath` probe — it runs a small ELPA solve and greps stderr for ELPA's
own "GPU requested but kernel is non-GPU" warning; no other probe catches this.
Also: the `cudaGetLastError: unknown error` crash on a CPU-ELPA job is the Sol
failure § 7 cites, with `Diag.ELPA.GPU` omitted; and old ELPA releases had a
multi-rank GPU-finalize deadlock (jobs hang after SCF iter 1), so if you rebuild the
env, keep ELPA recent.

### 7.2 Env routing keys on **GPU**, and on nothing else

**The two SIESTA envs split on provenance, not on hardware.**
`molbuilder-siesta` installs from packages on any machine.
`molbuilder-siesta-gpu` must be **built from source**, which some HPC sites do
not permit — that is the whole reason there are two of them.

**CPU-ELPA needs neither.** Measured 2026-08-13, an H2 probe in the packaged env:

| deck | result |
|---|---|
| `Diag.Algorithm ELPA-2stage` | exit 0 — E = −30.136019 eV |
| `Diag.Algorithm ELPA-1stage` | exit 0 — E = −30.136019 eV |
| `Divide-and-Conquer` | exit 0 — E = −30.136019 eV, identical |
| `ELPA-2stage` + `Diag.ELPA.GPU .true.` | **exit 1** — `ELPA_ERROR_ENTRY_NOT_FOUND`, *"diag: ELPA error on gpu set"* |

conda-forge's SIESTA links no external `libelpa`, but ELPA is compiled **into**
the binary through ELSI (279 defined ELPA symbols, zero undefined — the full
`elpa_api` / `elpa1_compute` / `elpa2_compute` set). Only the GPU entry is
absent, which is a **missing build option, not a missing device**.

So: a run that uses the GPU — its GPU request, whatever the solver — enters
the engine table's `gpu_environment` (`siesta-gpu`); every other run enters
`siesta`. The routing, and the names a person may set over it, are
[`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 2.3.

> **The solver never decides the environment**
> ([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 2.3 says why).
> **Knowing a keyword is not
> providing the capability:** the packaged binary carries `ELPA-1stage`,
> `ELPA-2stage` and `Diag.ELPA.GPU` as strings either way.

The `use_gpu` toggle is a *script-input* contract — it never queries env
presence; prep reads the target's record for the env and, when it lists none,
says so with the install command and prepares the job as asked
([`execution/gpu.md`](?doc=execution/gpu.md) G6). (How the `molbuilder-siesta-gpu` env is *built* — the CUDA/ELPA source
build, CMake flags, toolchain pinning — is a deployment concern documented under
`ops/`, not here.)

---

## 8. Continuing a SIESTA run — one deck per stage

What is SIESTA's own in a ladder of stages; the ladder itself — what a stage
is, how it is described, resolved and checked — is
[`engines/stages.md`](?doc=engines/stages.md)'s (§ 1.1–1.2, § 4), and which
stages share a job is
[`execution/job-request.md`](?doc=execution/job-request.md) § 3.3.

- **One complete deck per stage.** `prep` writes one ordinary `.fdf` per stage,
  named `<label>_<NN>_<name>.fdf` (`identity.stage_token`), and one run script
  beside each (`runwrap.render_run_wrapper`, the one writer); every verb names
  its stage, on a one-stage ladder exactly as on three
  ([`engines/stages.md`](?doc=engines/stages.md) § 6.5). The engine's config
  carries no stage list: a stage's `overrides` name any field of
  `SiestaConfig` — `mesh_cutoff`, `basis_size` and `kgrid` as freely as the
  four relaxation settings — and `resolve.py::effective_config` turns it into
  an ordinary `SiestaConfig`, so the one validator and the one deck writer take
  it unchanged ([`engines/stages.md`](?doc=engines/stages.md) § 4).
- **A later stage finds the earlier one's files by name.** `SystemLabel`
  stays unsuffixed across stages, so SIESTA's restart files — `.XV` (the
  geometry), `.DM` (the density matrix), `.CG` (the optimiser's state) — are
  found under the one label with nobody instructing it
  ([`execution/run-identity.md`](?doc=execution/run-identity.md) § 1); which
  files a stage takes from the one before is
  [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 4.2a.
- **The shipped ladders.** `jobset/ladder.py::engine_ladder("siesta",
  strategy)` builds one stage per entry of `SIESTA_STAGE_PRESETS`, its four
  values as the stage's `overrides`, named `coarse`, `medium`, `tight`
  (`config/stages.py::STAGE_NAMES`), for the stages the strategy runs
  (`config/stages.py::STAGE_STRATEGY_PRESETS`, the one table both engines
  read): `publishable` — `coarse` and `medium`, `loose-only` — `coarse`,
  `vib-quality` — all three. `coarse` is a CG relaxation to 0.05 eV/Å,
  `medium` a Broyden one to 0.04 eV/Å, `tight` a Broyden one to 0.01 eV/Å.
  The values, and the ladders side by side, are
  [`engines/tuning.md`](?doc=engines/tuning.md) § 2 and § 4; the presets are
  the one place those numbers enter.
- **No non-convergence policy.** A SIESTA stage that runs out of steps
  stops, and you decide what comes next from its output; nothing follows on
  a stage's verdict ([`execution/job-system.md`](?doc=execution/job-system.md)
  § 2, decision 6). PySCF's one policy, what a deck does when geomeTRIC's
  criteria are unmet at the step budget, is
  [`engines/pyscf.md`](?doc=engines/pyscf.md) § 3.
- **No form widget.** The engine's form draws the settings; the per-stage grid
  is Task setup's ([`web/form-schema.md`](?doc=web/form-schema.md)).

---

### 8.9 The time limit, on the command line

SIESTA 5.4.2 reads `MaxWalltime` and `MaxWalltime.Slack` (both in seconds, a
physical quantity with its unit) and checks the clock after every SCF
iteration and every geometry step (`siesta_init.F` reads them;
`siesta_forces.F90` and `siesta_move.F` check): with less than the slack left
it saves `.DM` and `.XV`, warns `GEOM_NOT_CONV` or `SCF_NOT_CONV`, and dies
with `OUT_OF_TIME: Time is up.` — a `die`, nonzero, no `>> End of run`.
**The deck never carries them**: the time limit is the launch's, stated after the
deck was written, so the run script passes both **on the command line** —
`siesta -fdf MaxWalltime=<left>:s -fdf MaxWalltime.Slack=<slack>:s <deck>`,
the binary's own `-fdf <label>=<value>[:<unit>]` override, in the words the
catalogue's `wall_slack` item gives the `siesta` program (`launch`,
[`engines/template.md`](?doc=engines/template.md) § 5) — what is left, from
`MB_WALL_S` and `MB_JOB_STARTED`, and the run card's `wall_slack`, which
SIESTA subtracts itself
([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 3.6). A
`tbtrans` launch gets none: the item names no words for it, and it checks no
clock. The output reads `failed` with the time limit as its cause, in SIESTA's own
line (`siesta_grammar.OUT_OF_TIME_MARKER`; the `SCF_NOT_CONV` warning it
prints on the way out is not the cause); the run script says what a launch
again does with the run — the next run continues warm from the files this
one saved, a point of a run of points not done starting again as its run's
rule says ([`execution/project-layout.md`](?doc=execution/project-layout.md)
§ 1.6.1). Every line a person sees of the time limit is
[`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 3.6's
table.

## 9. Sibling outputs

Alongside `<basename>.fdf`, **`prep`** also writes (unless
`cfg.write_molwatch_log=False`) a `<basename>.molwatch.log` — one *initial-state
preview block* (step 0: coordinates only, `kind: initial_preview`) so the Results
tab can render the structure before SIESTA produces any output. The `.molwatch.log`
format itself is engine-agnostic and specified in [`engines/pyscf.md`](?doc=engines/pyscf.md) § 4.

**A stage's log is named for the deck that produced it** —
`<label>_<NN>_<stage>.molwatch.log` beside `<label>_<NN>_<stage>.fdf`, seeded
by prep into the stage's first run. One rule, derived from the deck rather than
declared separately; the table for every
name in the system is [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.3
and the reasoning is [`engines/stages.md`](?doc=engines/stages.md) § 7.

The stage's names (`runfiles.RunNames`) take the stage's artifact token, and
every reader reads it back through `runfiles.parse`, with the run's label —
one spelling, no second regex.

For a charged molecule **`prep`** also writes the Makov–Payne script beside
every `.fdf` (§ 4). And each per-stage `.molwatch.log` carries
`# convergence.<token>.<key>: <value>` lines — the stage's targets under its
own token (`max_force_tol_eV_per_A`, `max_geom_iter`; the keys
`trajectory_log/keys.py`'s, one grammar) so the Results inspector draws the right threshold for the
running stage, and `# frozen_atoms: <i> ...`, the atoms the run holds
([`model/parse.md`](?doc=model/parse.md) § 5.3).

A verbose "Run with" header names the managed way first — `molbuilder jobset
launch task`, its group's first launch, and `launch task --stage <stage>`, the
stage alone (`identity.deck_launch`) — and then the plain
`"${CONDA_PREFIX:?}/bin/mpirun" -np N "${CONDA_PREFIX:?}/bin/siesta" < <deck>.fdf > <deck>.out`
(the GPU build's `siesta` by the folder its activation hook names), the env's own programs by their paths
([`ops/installation.md`](?doc=ops/installation.md) M6), to drive SIESTA yourself,
whose names come from
`runfiles` like every name a deck prints. The Results tab opens the run's own
`.out` before the seeded `.molwatch.log`
([`model/parse.md`](?doc=model/parse.md) § 5.5); how the `.out` is read — its
lines, its two SCF phases, how it ended — is [`model/parse.md`](?doc=model/parse.md) § 4a–4b, § 5d.5
and § 2b.


---

## 10. Forbidden patterns & tests

The emitter must **not**: (1) emit an `MD.TypeOfRun` block when
`relax_type == "none"` (that would force relaxation on a single-point job);
(2) truncate atom-coordinate lines (every `Structure` atom goes into the
coordinates block); (3) emit invalid SIESTA syntax for any standard config — every
variant tested must render end-to-end without raising.

**Tests:** the SIESTA rows of `tests/data/the_deck.toml` (`tests/test_the_deck.py`),
`test_review_fixes.py` (the thin-vacuum warning), `test_siesta_stages.py` (the ladder and its strategy
presets),
`test_k_point_mesh.py` (§ 6.1's k-point grid on every stage, through `molbuilder describe`
and `prep`), and `test_molwatch_preview.py` (the sibling log).

---

## References

Works with an entry in `docs/science/references.bib` (the References index reads it,
[`web/tabs.md`](?doc=web/tabs.md) § 5.6) are cited by key in the text; the
others are cited by author and year, and their full reference is here.

**Cited by key:**

- **[Soler2002]** — the SIESTA method (the chapter's opening).
- **[MakovPayne1995]** — the charged cell's image-charge energy (§ 4).
- **[Pulay1980]** — Pulay's density-matrix mixing (§ 3, *The SCF row*).
- **[Yu2021]** — ELPA on GPUs, and its agreement with the CPU path (§ 7.1).
- **[NvidiaMPS]** — NVIDIA's Multi-Process Service (§ 7.1).
- **[Grimme2010]** — DFT-D3, the `DFTD3 T` route of the dispersion template (§ 3 row 7).

**Not yet in the bibliography:**

- **Monkhorst–Pack** k-point grid (§ 6.1) — Monkhorst & Pack, *Phys. Rev. B*
  **13**, 5188 (1976).
- **ELPA** eigensolver (§ 7) — Marek et al., *J. Phys.: Condens. Matter*
  **26**, 213201 (2014).
- **FIRE** relaxation (§ 3 row 14) — Bitzek et al., *Phys. Rev. Lett.* **97**,
  170201 (2006).
- **DFT-D2** (the `MM.Potentials` template, § 3 row 7) — Grimme, *J. Comput.
  Chem.* **27**, 1787 (2006).

The Kleinman–Bylander pseudopotential form is
[`science/pseudopotentials.md`](?doc=science/pseudopotentials.md)'s.

### Reference sources — where the authoritative SIESTA documentation lives

molbuilder does not vendor the SIESTA manual (it is versioned with SIESTA, and
the Documents tab serves markdown, not PDF). Every SIESTA citation in these
chapters is to **SIESTA 5.4.2** [SiestaManual542] — the tag the project pins
and the packaged environment runs; the source tree is checked to be that tag,
not assumed: `git describe --tags` reports `5.4.2` at commit `e486d120`. When
an fdf keyword's meaning, units, or default is in question, these are the
sources that settle it, in descending order of authority:

| Source | Where | Settles |
| --- | --- | --- |
| Manual source (LaTeX) | `<siesta-gpu env>/opt/siesta-gpu-stack/src/siesta/Docs/tex/sections/` — one `.tex` per topic, e.g. `Options/Auxiliary_force_field.tex` for the `MM.*` keywords | The documented meaning, units, and defaults of every fdf entry |
| The block/keyword parser | same tree, `Src/*.F90` — e.g. `Src/molecularmechanics.F90` for `MM.Potentials` | What the binary *actually* does when the manual is ambiguous |
| Shipped utilities | `Util/` in the same tree; installed into the siesta env's `bin/` | Correct-by-construction input. `fdf2grimme <deck>.fdf` prints a complete D2 `MM.Potentials` block for the deck's species |
| Online manual | <https://docs.siesta-project.org> — the keyword reference at <https://docs.siesta-project.org/projects/siesta/en/latest/reference/> | Same content, current release |

**The manual and the source answer different questions, and each is wrong
alone.** The manual is the only place deprecation is recorded (its
`\fdfdeprecates` macro): SIESTA's parser accepts a deprecated keyword happily,
so a deck is checked against the manual, not against whether the run
succeeds. The source is the only place behaviour is recorded — which keyword
a run type actually bounds on, what a default really resolves to, and the
spelling SIESTA queries (`fdf_get('SaveHS', …)`, so `SaveHS` is what the fdf
echo log shows, not the manual's `Save.HS`). The findings that taught each
are [`engines/template.md`](?doc=engines/template.md) § 10b's. To re-derive
the deprecation list after a version bump:

```bash
grep -rhoP '\\fdfdeprecates\{[^}]+\}' <siesta>/Docs/tex
```

Two facts worth keeping in view because they differ between our two envs:

- The **CPU** build (`molbuilder-siesta`) is compiled with **DFT-D3** support
  (`DFTD3`, `DFTD3.UseXCDefaults`, `DFTD3.BJdamping`, …) and ships
  `fdf2grimme`. The **GPU** build (`molbuilder-siesta-gpu`) has neither: it
  carries the full manual + source tree instead.
- The manual is only present in the GPU env, because that one is built from
  source; the conda CPU env ships binaries and utilities without `Docs/`.

Checking a keyword against the parser rather than memory is what caught the
three errors in the emitted D2 example (species *numbers* not symbols; C6 in
`eV·Å⁶` not `J·nm⁶/mol`; `R0` the *sum* of the two atomic radii) — see
`_emit_dispersion_template` in `molbuilder/siesta/input.py`.
