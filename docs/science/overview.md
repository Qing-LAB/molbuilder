# Scientific correctness — the science domain

**Role:** overview and contract (§ 3, when a finding blocks and what may be
an error; § 4, the check catalogue and each check's severity)
**Domain:** science
**Companions:** [`science/validation.md`](?doc=science/validation.md) (the runtime
machinery), [`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md)
(the chemistry control surface + `(charge, spin)` science),
[`science/pseudopotentials.md`](?doc=science/pseudopotentials.md) (the `.psml` checks).
[`design.md`](?doc=design.md) (the spine — where this domain's promise is
summarised).

This is the **start-here** for the science domain and the home of the two
cross-cutting rules every science-aware surface obeys: **when a finding blocks**
(advisory while editing, enforcing at generation, § 3) and **what the
validation pass checks** (the catalogue, with each check's severity and why,
§ 4). The engine-specific machinery and the chemistry facts live in the
sibling docs below.

> **New to the vocabulary?** Terms like *SCF*, *open-shell*, *k-points*, *KB
> projector*, *frozen dataclass* — and every abbreviation the chapters use
> without spelling it out, the machine and scheduler ones among them — are
> defined in plain words in the **glossary at the end (§ 8)**, the one
> glossary of science terms; the project's own words are
> [`README.md`](?doc=README.md)'s, *Words this repository uses in a specific
> way*.

---

## 1. The map — start here

```mermaid
flowchart TD
    O["science/overview.md<br/>(you are here) — the promise · when it blocks · the check catalog"]
    V["validation.md<br/>the runtime machinery"]
    C["chemistry-correctness.md<br/>the (charge, spin) science + control surface"]
    N["normal-modes.md<br/>what a vibration count counts — and what it removes"]
    A["vibrational-averaging.md<br/>a property averaged over the molecule's vibrations"]
    R["vibrational-optical-response.md<br/>a SIESTA vibration's infrared and Raman"]
    S["relaxation-to-spectrum.md<br/>a relaxed geometry carried into a vibration and its frames"]
    P["pseudopotentials.md<br/>the .psml coverage checks"]
    J["junction-cell.md<br/>how long the junction's box is along z"]
    O --> V
    O --> C
    O --> N
    O --> P
    O --> A
    O --> R
    O --> S
    O --> J
```

| Doc | Open it when you… |
|---|---|
| [`science/validation.md`](?doc=science/validation.md) | need the checks' machinery — the `validation/` package, the one pass `validate()`, the structure's facts (`analyze_structure` → `ChemistryAnalysis`) and the electronic state's one family of findings (`check_electronic_state`) |
| [`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md) | are auditing whether the chemistry is right — the 5 control points, the spin/charge science, the pure primitives, the lesson of the hemeC-dithiol run (§ 2.5 there; the post-mortem itself archived, [`archive/2026-12-24-hemec-dithiol-post-mortem.md`](?doc=archive/2026-12-24-hemec-dithiol-post-mortem.md)) |
| [`science/normal-modes.md`](?doc=science/normal-modes.md) | touch anything that counts, filters, warns about or displays vibrational modes — why `3N−6` becomes `3·N_free − n_rigid(F)` when atoms are held, and why the leftover whole-body motions are removed before diagonalisation rather than detected after |
| [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) | want a property averaged over the molecule's vibrations — one mode in each of its states (thermal, n quanta, and states built in steps — and why a coherent drive is not modelled), the whole molecule as independent modes, the frames that compute the average — a mode's own Gauss rule or random snapshots — its assumptions, and, for the transmission a measurement sees, why a lopsided response gives a net change, and what one mode's frame set does not answer |
| [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md) | work on a SIESTA vibration's infrared or Raman — the two charge partitions, the dipole and polarizability change along a mode for light along a chosen direction, the displacement, and why Raman is a phase of the vibration run |
| [`science/relaxation-to-spectrum.md`](?doc=science/relaxation-to-spectrum.md) | carry a relaxed junction into a vibration that holds more atoms, under the same or cheaper settings — what holding saves, the force other settings leave at the same coordinates and what it does to the modes and the frames, which k-point settings belong to the model, and what to choose when the geometry must not move |
| [`science/pseudopotentials.md`](?doc=science/pseudopotentials.md) | work on `.psml` pseudopotential checks (coverage, XC, dead KB projector, generator-version) |
| [`science/junction-cell.md`](?doc=science/junction-cell.md) | set or check how long a slab's or junction's box is along z — why the atoms' extent alone is wrong, the stacking-period layer count, why the `-z` slab is translated and not flipped, and the seam verdict a committed box gets |

---

## 2. The promise

Generated SIESTA `.fdf` and PySCF `.py` outputs must be both **syntactically
correct** and **scientifically defensible**. A script that runs to completion but
converges to the *wrong electronic state* is worse than one that fails clearly —
silent chemical errors waste cluster time and erode trust in the toolchain.

The invariants here prevent the most common silent failures:

- wrong `(charge, spin)` for transition-metal complexes (→
  [`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md));
- bond-distance pathologies the user didn't see in the viewer (§ 4);
- cross-engine drift where the same chemistry gets different treatment in SIESTA
  vs PySCF ([`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md) § 2.4).

---

## 3. Validation is advisory while editing, enforcing at generation

The **same** checks run at two moments with two different consequences — this is
the contract for *when a finding blocks*. Where each gate stands on the road —
the live preflight, the cell gate at Send, the description's preflight, the
settings gate at prep, the parse gates — is [`workflow.md`](?doc=workflow.md) § 9.

```mermaid
flowchart LR
    subgraph EDIT["While editing — advisory"]
        E1["a load, a build, an edit<br/>/api/build/* · /api/modify/* · the cell door"]
        E2["validate_geometry(struct)<br/>validation/geometry.py"]
        E3["notices beside the structure, NEVER block"]
        E1 --> E2 --> E3
    end
    subgraph GEN["At generation — enforcing"]
        G1["script_emit.render_deck<br/>(the deck spec_for describes)"]
        G2["report(validate(struct, cfg))<br/>validation/__init__.py"]
        G3["raises ValidationError on any<br/>error-severity Issue → emission stops"]
        G1 --> G2 --> G3
    end
```

- **While editing** — the structure's own findings, the ones `molbuilder
  validate` says with no engine named (`validation.structure_findings`: the
  box's conditions and `validate_geometry`'s), run on every answer that
  carries a structure a person loads, builds or edits (`ok_structure_response`:
  `/api/build/*`, `/api/modify/*`, the cell door), and they — two atoms
  closer than they should be, an unusual hydrogen count — arrive as `notices`
  beside the structure, shown on the page, and **never block**, so a
  half-built structure isn't nagged into a dead end *(the user, 2026-11-10:
  "show them while editing")*.
- **At generation** — `report(validate(struct, cfg))` is the first step of
  `script_emit.render_deck`, before a line of any deck exists. `validate`
  (`validation/__init__.py::validate`) aggregates every applicable check via
  the engine registry; `report` (`validation/__init__.py::report`) prints
  warnings and advisories to stderr and **raises `ValidationError`**
  (`issues.py::ValidationError`) if any Issue is error-severity, stopping
  emission. **`report()` is the only gate**: asked at `prep` (its step 3.3)
  it is **the settings gate**, the name every chapter uses for it
  ([`workflow.md`](?doc=workflow.md) § 9, gate ④); the same verdict is shown
  earlier, never blocking, by the **live preflight** — the form's check on
  every edit (`/api/build/preflight`, gate ①).

Everything travels as the **L1** `Issue` dataclass (`issues.py::Issue`) — *L1* = the
lowest layer: pure data types with no I/O or engine logic:

```python
@dataclass(frozen=True)
class Issue:
    severity:       Severity              # "error" | "warn" | "info"
    message:        str
    where:          str = ""              # e.g. "geometry.min_distance" / "config.kgrid"
    stage:          Optional[str] = None  # a stage's label, beside where (engines/stages.md § 4 R2)
```

The card a finding is drawn on is not the Issue's: `_shared.issues_to_json`
adds `card` to the wire form (`template.card_of`), so the web UI routes the
finding to the card its field is drawn in.

The CLI mirrors this: `molbuilder validate <input> --engine siesta --calculation
optimization` emits the same `List[Issue]` as **JSON to stdout** for shell-driven
pre-flight checks. An engine's checks are always a kind's too, so `--engine`
asks `--calculation`: nothing judges a configuration as an optimization because
nobody said otherwise.

**What may carry `error` severity** is deliberately narrow — only what leaves
nothing to compute, a file the engine cannot open, what a deck or molbuilder's
records cannot express, and two stated values that conflict or a value stated
nowhere (a cell with no volume, a missing
pseudopotential, a spin treatment or count the kind does not offer on
its engine, `restricted` with unpaired electrons); nothing stops a
calculation the person set *(the user, 2026-11-18: "None of these things
should stop any calculation…"; 2026-12-04: "make sure that the current
validation, check-in, etc., they're all advisory")*. Every note serves one
purpose: before the run, a pointer to what may be worth checking in the
settings or the structure, so a calculation is not spent on an overlook —
whether to act on it is the person's *(the user, 2026-12-04)*.
Everything advisory stays `warn` — two atoms closer than any bond, however
close, among it — and so do a
closed shell stated on an open-shell structure and a spin count decided from a
metal's usual count: both are strong warnings about the state the SCF is asked
for, and neither stops it running. A value given to a setting that enters
nothing here, and held atoms the run will not honour, are `warn`; held atoms a
relaxation honours are said as `info`.

---

## 4. The validation-pass check catalog

Representative checks with their severity + rationale (E4). **The authoritative,
complete list is the code** (`validation/geometry.py`, `validation/siesta.py`,
`validation/pyscf.py`, `validation/metadata.py`) **+ its tests** — this catalog
states the *why* so the thresholds don't drift silently.

### Geometry (`validation/geometry.py`, every-edit)
| Check | Severity | Why |
|---|---|---|
| min atom–atom distance < 0.7 Å, however close | warn | two atoms overlap — too short for any real bond (the shortest, H₂'s, is 0.74 Å); said, never a stop: what the engine makes of it is the engine's |
| H/heavy ratio, on every structure with a heavy non-metal atom | info | **a reference number, never a verdict** — `H/heavy non-metal atoms: 4/8 = 0.50 (for reference: organic molecules usually sit at 0.6-1.5)`, counted by element (`chemistry.is_atom`) against the heavy **non-metal** atoms only (`chemistry.NONMETALS`): the reference range is organic molecules', so a junction's gold is no part of the count, and a structure with no non-metal heavy atom — a gold lead — gets no note. Whether hydrogens are missing is the scientist's to judge: an oxide or graphene has none by construction *(the user, 2026-10-11: "maybe just provide that ratio as a reference"; counted against the non-metals because a gold lead would read 0/75 and a junction 4/440)* |
| polymer residue listing reversed / no preceding O3′–P link | warn | reversed or disconnected backbone — a likely backend regression |

### Cell & periodicity (`cell.py::check` + `geometry.py` + `siesta.py`)

**Which severity a spatial check gets** *(decided 2026-07-29)*. Different
questions get different answers, and conflating them is how a tool becomes
either nagging or dangerous:

- **Is there *enough* space?** — `cell.vacuum_thin`, `cell.image_distance`,
  `cell.volume`: **warnings, never blocking.** The cell is well-formed; what
  is in question is the physics quality of the result, and that is the
  person's call — they may be probing convergence, reproducing a published
  tight-box run, or accepting image interaction on purpose. molbuilder
  states the number and the recommendation and gets out of the way: it never
  resizes the box and never refuses the run.
- **Will this engine use the cell?** — `cell.periodic_in_gas_phase`: a
  **warning**, by the same rule. The PySCF renderer builds a molecular
  `gto.M()` with no lattice and no k-points, so a structure with a repeating
  axis runs as an **isolated cluster** and the cell is dropped. That is not a
  rough version of what was asked for — it is a different calculation, legal
  and occasionally deliberate — so it is said, never stopped: the finding
  names the repeating axes, the lattice ignored and what comes out instead.
  It keys on `axis_kind`, not `pbc`: `axis_kind` is authoritative and never
  `None`; `pbc` is its derived view and collapses `transport` into the same
  `True` as `periodic` — both wrong for a gas-phase script, but a check
  written on `pbc` alone could not tell a lead from a crystal axis, which
  `config.kgrid` depends on.
- **Can this cell exist at all?** — `cell.no_volume` and `cell.unresolvable`:
  **errors**, from the one checker (`molbuilder/cell.py`), asked with the
  geometry's own checks by `validation.structure_findings` — the structural
  half of `validate()`, which `molbuilder validate` asks with no engine named,
  every finding of the box heard. Not a judgement about quality: a
  zero-volume lattice has nothing to place the atoms in, and makes SIESTA fail
  when it builds reciprocal vectors; a periodic axis with no lattice has no
  cell to write. Upstream of them the Modify card's Cell tab refuses the value
  typed (the frame contract,
  [`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) § 6.1).
- **A mirrored cell and a cell shorter than its atoms can exist, and are
  said** — `cell.left_handed` and `cell.unfittable`: **warnings** *(the user,
  2026-12-04: "make sure that the current validation, check-in, etc., they're
  all advisory")*. Each note names its way out: two vectors swapped, the cell
  made longer.

So: **adequacy is advisory, representability is blocking.** A check that
reports "your box is small" must not stop the run; a check that reports "this
box is not a box" must. Every id, and which surface each reaches — a load, the
Send, prep — is [`model/structure-periodicity.md`](?doc=model/structure-periodicity.md)
§ 6.1a (its table B); how the findings are delivered,
[`science/validation.md`](?doc=science/validation.md) § 4.1. The k-point grid's
consistency with the axes is the k-point grids section's, below.

| Check | Severity | Why |
|---|---|---|
| `cell.no_volume` (det ≈ 0) | **error** | the box has no volume — nothing to calculate in |
| `cell.unresolvable` — a `periodic` axis with no lattice | **error** at generation (a `warn` notice while editing, [`science/validation.md`](?doc=science/validation.md) R4) | there is no cell to write |
| `cell.left_handed` (det < 0) | warn | mirrored lattice vectors — SIESTA takes the volume's absolute value (`volcel.f`) and runs it; swap two if not meant |
| `cell.unfittable` | warn | the structure is longer than the cell along a direction that does not repeat — no corner can fit it, and the molecule meets its own image there, which SIESTA computes as set; along the transport axis TranSIESTA stops on a lead atom outside its cell, and on a device atom under a bias — its own stop, said before the run |
| cell volume / atom-bounding-volume < 3, on a box that is vacuum on all three axes | warn | cell suspiciously tight. Not asked of a crystal, a lead or a junction, which fill their cells by construction; a slab's or a wire's vacuum is measured per axis by the image-distance row below ([`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) § 2). The ratio 3: *(source needed)* |
| `cell.vacuum_thin` — the vacuum set (or defaulted to) under 8 Å per side, 25 Å charged | warn | the advice for converged isolated-molecule work; nested with the row below, which measures the gap achieved — the two in one currency, [`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) § 6.1a; the thresholds' basis, [`engines/siesta.md`](?doc=engines/siesta.md) § 4 |
| atom-to-nearest-image distance < 6 Å (`cell.image_distance`) | warn | atoms interact with their own periodic images; suggest a larger vacuum box (`geometry.py`). The 6 Å: *(source needed)* |
| `cell.periodic_in_gas_phase` — a repeating axis into a gas-phase PySCF script | warn | the cell is dropped and the run is an isolated cluster (above) |
| charged supercell (Makov–Payne [MakovPayne1995]) | warn | the image-charge error a charged cell carries, which padding alone does not remove ([`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md) § 2b) |
| net dipole > 1 D (debye, the dipole-moment unit), in a box of vacuum on every axis (each axis SIESTA computes on isolated — never the k count: a crystal or a junction sampled at Γ alone carries its images by design; [`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) § 2.1) | warn | image–image dipole (~1/L³); the fix is a **larger vacuum box** — *not* a dipole correction (SIESTA's `SlabDipoleCorrection` is for a 2-D slab, not a 3-D molecule). Estimate from `chemistry.estimate_dipole_moment_debye`, ±50 %. The 1 D: *(source needed)* |

### k-point grids (`kmesh.check`, on every k-point grid a deck writes)
A k-point is one value of the electrons' wavevector: in a periodic structure
the electron waves repeat from cell to cell up to a phase shift, and each
k-point is one such shift. A run samples a regular **k-point grid** of them —
a count along each axis, a 4 × 4 × 1 k-point grid for example — and averages.
*("Mesh" in SIESTA is the real-space grid, `MeshCutoff`, not this.)* The rules
and their severities are [`engines/siesta.md`](?doc=engines/siesta.md)
§ 6.1's, each with its reason and a transport calculation's among them, on
the k-point grid each stage writes — `kgrid`, a transmission's
`tbt_k_grid`, a lead's `electrode_kz`.

### Spin & charge — the electronic state's one family (`validation/chemistry.py::check_electronic_state`, every engine and kind)

Asked once by `validate()`, of the state the deck will be written from
([`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md) § 2a) — a
blank item is decided, never an absence. At most one finding per fact (ES9); the
first that holds wins.

| Check | Severity | Why |
|---|---|---|
| a treatment or a count the kind does not offer on this engine — SIESTA's restricted-open, PySCF's non-collinear / spin-orbit, a PySCF vibration's restricted-open or unrestricted, `free` on PySCF (ES4, ES6) | **error** | declared, not discovered (the catalogue's `offered`, [`engines/template.md`](?doc=engines/template.md) § 6.3a): the form does not offer it, and the gate refuses the RESOLVED value by name, saying where it came from, before a deck is written |
| a fixed count where SIESTA cannot hold one — under non-collinear or spin-orbit, and under unrestricted on a transport stage (ES6) | info | SIESTA stops on `Spin.Fix` unless the spin is collinear and polarized (`read_options.F90`), and TranSIESTA on any (`m_ts_options.F90`) — the engine's own stop, said before the run, the count written as stated, never refused (the user, 2026-11-02); a count nobody stated floats there instead |
| `restricted` with a count above 0 (ES5) | **error** | restricted means every electron paired |
| the count's parity against the electron count, for a finite system (ES3) | info; **warn** for SIESTA restricted with an odd count, which runs half-filled | PySCF stops on the pair at its start — its own stop, said, never refused (the user, 2026-11-02); a repeating cell's count per cell is not a spin |
| `restricted` stated where the structure implies an open shell (ES9) | warn | a closed-shell SCF on an open-shell system converges to a fictitious state (the hemeC guard) |
| `unrestricted` at 2S = 0 on a closed shell (ES9) | warn | a constrained singlet — the same answer as restricted at twice the cost; kept only for a broken-symmetry singlet |
| a count decided from a metal's usual count, the spin fields blank (ES8) | warn | the right count depends on the coordination, not the element — verify it and state it; the warning goes when the count is stated |
| a count somebody stated on an open-d metal | info | what it implies for each metal, to check against the chemistry |
| a charge stated on a transport calculation | warn | it has no effect: the boundaries are open and the leads set the electron number, so the deck writes no `NetCharge` — the junction is neutral by rule — the setting's "has no effect here" note (`metadata.check_inactive`) |

A triplet O₂ stated as such is not a finding: an open shell on an even count is
exactly what parity cannot see, and a person who stated it meant it. *(A
`propor: ERROR: IMAX = 0` abort is a defective pseudopotential's, not a missing
spin's: [`science/pseudopotentials.md`](?doc=science/pseudopotentials.md) C5 and § 2a.2.)*

### Transport, the calculation KIND (`validation/transport.py::validate_transport_kind`)

*([`engines/transport.md`](?doc=engines/transport.md) § 5 is the science; this
is where its checks sit in the pass.)*

Keyed on the calculation kind — the part its kind-table record names
(`validator`) — never on a config class: every stage resolves a `SiestaConfig`.
**The transport axis's k-point sampling is not here**: it is the
k-point grids section's, above, where the open axis, a lead's own count and the
transmission's grid are one rule each.

| Check | Severity | Why |
|---|---|---|
| `cell.transport_vacuum`: the room at the transport boundary above 1.5 of the lead's layer spacings | warn | a junction's leads continue into the image, so the room is one layer spacing of the lead; above 1.5 a severed lead, below 1/1.5 a collision (`cell.transport_collision`), each naming the cell length that closes it, the run going as set — the reverse of `cell.vacuum_thin`, hence keyed on the kind ([`engines/transport.md`](?doc=engines/transport.md) § 6.1c) |
| `cell.transverse_vacuum`: a lead that does not reach across a transverse axis declared periodic — its nearest atom there above 1.5 of its own bond, each lead on its own | warn | periodic says the crystal continues across the boundary; a wire or chain lead is declared isolated there instead, and its vacuum is then allowed ([`engines/transport.md`](?doc=engines/transport.md) § 6.1c) |
| `spin_treatment` non-collinear or spin-orbit, on every stage | info | TranSIESTA handles two spin channels at most and stops at the device's start (`m_transiesta.F90`), after the seed and both leads have run — its stop, said beforehand, the deck written as set (`transiesta.STOPS_ON_SPIN`) |
| `negf_neq_fermi_cutoff_kt` below 2.5, on the device | info | TranSIESTA stops the device under bias below 2.5 kT (`m_ts_contour_neq.f90`) — its stop, said beforehand, the deck written as set (`transiesta.MIN_NEQ_FERMI_CUTOFF_KT`) |
| `negf_eq_pole_ev` giving < 20 poles, 0 among them | info | TranSIESTA derives the pole count from the energy, `int(E / (π·kT))`, and stops below 20 after the queue wait — said before the run with the least energy at this temperature, never refused; an energy at or below 0 leaves TranSIESTA its own 8-pole count, said the same way |
| `electronic_temperature < 10 K` on a transport calculation | info | TranSIESTA stops below 10 K before it counts a pole (`m_ts_options.F90`) — its stop, said beforehand |

A junction's boundary checks run in the pass every prep runs, not in a command
somebody remembers: every deck of a transport calculation derives from one
citation. A lead's own k-point count is its item's limit and range, read on
every door (k-point grids, above).

### A setting's recommended range and its limit (`validation/metadata.py`)
Every catalogue item may carry a `range`, and a config field a `validate=`
callable; the generic metadata pass checks each value against them (e.g.
`mesh_cutoff` outside 100–1000 Ry → warn; the 150 Ry screening floor is
SIESTA's own check, `validation/siesta.py::_check_siesta_mesh_cutoff`). A range is a recommendation,
warned and never refused; a hard limit is the catalogue's `above`, refused on
every door through `template.why_not` — and a value refused there draws that
refusal alone, its range warning standing aside ([`engines/template.md`](?doc=engines/template.md) § 5.3). **Adding a catalogue item with a `range`
auto-adds its check** — no separate validator code:

```toml
# the catalogue item (data/catalogue.template.toml) — its range IS the check
[item.mesh_cutoff]
value = 300.0
range = [100.0, 1000.0]
tier  = "basic"            # + label / help / …
# validation/metadata.py reads the item's range and emits a warn Issue if the value is outside it
```

An item with `choices` is checked where its value is written, and more strictly:
the setting door refuses a value that is not one of them, naming the choices
(`template.accepts`) — `method = "RKS"` under today's `DFT` /
`HF` vocabulary would otherwise have been read as Hartree–Fock without a word
(2026-09-28).

### Pseudopotentials & chemistry
The `.psml` checks (C1–C6) are in
[`science/pseudopotentials.md`](?doc=science/pseudopotentials.md); the electronic state —
the charge and spin every engine reads, and its one family of findings — is in
[`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md) § 2a +
[`science/validation.md`](?doc=science/validation.md).

---

## 5. Cross-engine consistency

Every chemistry-dependent check is one shared helper read by every engine,
and the charge and spin are one class every surface reads, so no two
surfaces can disagree: the rule and its picture are
[`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md) § 2.4.

---

## 6. Generated-output style requirements

How a generated deck or script is written for a scientist to read and tune —
the verbose comments with their tuning hints and troubleshooting block, the
section headers, every tunable value visible with its catalogue note, and the
commented post-processing hook — is
[`engines/overview.md`](?doc=engines/overview.md) § 2's.

---

## 7. Settled questions

- `tests/test_science_gaps.py` pins the `PAO.EnergyShift` default and that a
  def2 basis on gold asks for its core potential; the dispersion and the
  open-shell stability check are rows of `tests/data/the_deck.toml`.
- PySCF's `geometric_solver` forwards geomeTRIC's `convergence_*` keywords
  into `geometric.optimize.OptParams`.

---

## 8. Glossary — plain language

**The one glossary of science terms** the chapters share, in plain words, and
every abbreviation they use without spelling it out — the machine and
scheduler ones too, in the last table. A chapter's own words stay in its own
list (each opens by pointing here); the project's own words — *run*,
*stage*, *held atoms*, *the settings gate* — are indexed in
[`README.md`](?doc=README.md), *Words this repository uses in a specific
way*. Where a word has a home that defines it in full, the row names it.

**Quantum-chemistry method**

| word | plain meaning |
|---|---|
| **DFT** (density functional theory) / **HF** (Hartree–Fock) | the two families of method that compute a molecule's electrons. molbuilder emits inputs for both (SIESTA does DFT; PySCF does DFT or HF) |
| **Kohn–Sham** | the one-electron orbitals and equations DFT solves in practice; a *Kohn–Sham state* is one of those orbitals with its energy |
| **SCF** (self-consistent field) | the iterative loop at the heart of DFT/HF that solves for the electrons; it *converges* when the answer stops changing between iterations. A wrong setup can converge to the *wrong* answer with no error |
| **XC functional** (exchange-correlation) | the specific DFT approximation for the electron–electron energy (e.g. PBE, PBEsol). A pseudopotential is built *for* one XC functional and must match the run |
| **LDA** / **GGA** | the two families of XC functional a pseudopotential file can declare: the local density approximation, and the generalised gradient approximation (PBE and PBEsol are GGAs); **vdW-DF**, a van der Waals functional, is run on GGA pseudopotentials ([`science/pseudopotentials.md`](?doc=science/pseudopotentials.md) C2) |
| **HOMO** / **LUMO** | the highest occupied and the lowest unoccupied molecular orbital; the energy between them is the **HOMO–LUMO gap** |
| **DOS** / **PDOS** | density of states — how many electron states lie at each energy — and its share projected on chosen atoms or orbitals |
| **CPHF** | coupled-perturbed Hartree–Fock (or Kohn–Sham): the linear-response equations PySCF solves for the Hessian and the polarizability |
| **Hessian** | the table of second derivatives of the energy with respect to the atoms' positions; its mass-weighted eigenvalues give the squared vibrational frequencies — in full, [`science/normal-modes.md`](?doc=science/normal-modes.md) § 10 |
| **RRHO** (rigid rotor, harmonic oscillator) | the textbook model a vibration's thermochemistry is computed in |
| **ZPE** (zero-point energy) | the energy a vibration keeps at absolute zero, half a quantum per mode |
| **PCM** (polarizable continuum model) | an implicit solvent: the molecule sits in a cavity of a dielectric continuum rather than among explicit solvent molecules |
| **SIESTA** · **PySCF** | the two engines molbuilder targets: SIESTA a periodic-DFT code (its input an `.fdf` deck), PySCF a molecular quantum-chemistry library (its input a `.py` script) |

**Units**

| word | plain meaning |
|---|---|
| **Ha** / **Eh** (hartree) | the atomic unit of energy, 27.2114 eV |
| **Ry** (Rydberg) | half a hartree, 13.6057 eV — the unit of SIESTA's real-space **mesh cutoff**, how fine its integration grid is |
| **μB** (Bohr magneton) | the unit SIESTA's `Spin.Total` uses for the net spin moment (≈ one μB per unpaired electron) |
| **D** (debye) | the unit of a dipole moment |

**Electrons and spin**

| word | plain meaning |
|---|---|
| **open shell** / **closed shell** | closed shell = every electron paired (non-magnetic); open shell = some electrons unpaired (magnetic). Transition metals (Fe, Mn, Co, …) are the common open-shell case; most organic molecules are closed shell. Why the pair is easy to get wrong: [`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md) § 2.1 |
| **spin (2S)** | molbuilder and PySCF count spin as **2S = the number of unpaired electrons** (the item `unpaired_electrons`): 0 = singlet, 1 = doublet, 2 = triplet, … This is *not* the multiplicity (2S+1) that ORCA and Gaussian report. **`free`** asks the moment to float to whatever the SCF finds (SIESTA only) |
| **restricted** / **restricted-open** / **unrestricted** | how the two spin channels are solved (the item `spin_treatment`): *restricted*, every electron paired in one set of orbitals (a closed shell); *restricted-open*, one set of spatial orbitals with some singly occupied (spin-pure; PySCF only); *unrestricted*, the two channels solved separately. **non-collinear** and **spin-orbit** (SIESTA) let the spin point in any direction, the second coupling it to orbital motion (**SOC**, spin–orbit coupling) |
| **parity** | the even/odd match: an even electron count needs an even 2S, an odd one an odd 2S. A mismatch is physically impossible in a molecule |
| **DM** (density matrix) | the electron distribution SIESTA seeds the SCF loop with. A polarized run given no initial moments starts every atom at its maximum atomic moment, aligned (`m_new_dm.F90`) — not at zero net spin, and not from `Spin.Total`, which under `Spin.Fix` pins N↑ − N↓ instead (`siesta_init.F`). (It is not built by `propor`, a vector-proportionality helper in the matrix-element table code) |

**Periodic (crystal) calculations**

| word | plain meaning |
|---|---|
| **PBC** / **periodic images** | periodic boundary conditions: the simulation cell repeats infinitely, and every atom has "image" copies in the neighbouring cells. A molecule in a too-small box interacts spuriously with its own images |
| **k-point** / **k-point grid** / **Γ-only** | periodic calculations sample reciprocal space at k-points — each one value of the electrons' wavevector (§ 4, *k-point grids*); `kgrid` sets how many per axis, the **k-point grid**. **Γ-only** (all `kgrid == 1`) is a single k-point — right for an isolated molecule, too coarse for a real crystal. *Mesh*, in SIESTA, is the real-space grid (`MeshCutoff`), never the k-point grid |
| **Makov–Payne** | the estimated spurious energy of a *charged* cell interacting with its own periodic images [MakovPayne1995]; when SIESTA applies it and what molbuilder adds, [`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md) § 2a.4, § 2b |

**Transport**

| word | plain meaning |
|---|---|
| **NEGF** (non-equilibrium Green's functions) | the method that solves an open junction: the device's SCF with the semi-infinite leads attached through their self-energies, under a bias if one is set ([`engines/transport.md`](?doc=engines/transport.md) § 0); **DFT–NEGF** is DFT solved that way |
| **TranSIESTA** · **TBtrans** | SIESTA's NEGF solver [Brandbyge2002], and the post-processor that turns its device solution into the transmission $T(E)$ |
| **MPSH** (molecular projected self-consistent Hamiltonian) | the converged junction Hamiltonian restricted to the molecule, whose eigenstates are the molecule's levels in the junction [Stokbro2003] ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 5.7.2) |
| **Au–BDT** | a gold–benzene-1,4-dithiol–gold junction: the molecule between two gold leads, bonded through its sulfurs — the junction the chapters measure on |

**Pseudopotentials** (heavy-atom core stand-ins)

| word | plain meaning |
|---|---|
| **pseudopotential** | a stand-in for an atom's chemically inert core electrons, so only the outer **valence** electrons are computed explicitly |
| **KB projector** (Kleinman–Bylander) | the mathematical form SIESTA stores a pseudopotential in [KleinmanBylander1982]; each valence orbital channel has a strength `ekb`, and `ekb = 0` means a *dead* (contributes-nothing) channel ([`science/pseudopotentials.md`](?doc=science/pseudopotentials.md) C5) |
| **PAO** (pseudo-atomic orbital) · **ECP** (effective core potential) | SIESTA's numerical basis set; PySCF's equivalent of a pseudopotential |

**Software terms**

| word | plain meaning |
|---|---|
| **dataclass (frozen)** | a plain typed record; *frozen* = immutable once created |
| **the wire** | the network boundary where these records become JSON |
| **engine record** | an engine's entry in the engine table (`data/engine_table.toml`); it names the engine's validator (`validator`), so adding an engine needs no change to the callers |
| **the live preflight** · **the description's preflight** | the validation pass a form runs on every edit (`/api/build/preflight`), shown and never blocking; and the description's own checks, at every describe — the two kept apart by name ([`workflow.md`](?doc=workflow.md) § 9, gates ① and ③) |
| **the settings gate** | the single point (`report()`) that can stop generation — at `prep`, before a line of any deck is written (§ 3) |

**Machines, schedulers and sign-in** — abbreviations the execution, web and
ops chapters use

| word | plain meaning |
|---|---|
| **MPI rank** | one process of a parallel run; a run "on 16 ranks" is 16 processes working together |
| **SM** (streaming multiprocessor) | one of a GPU's compute units; *SM compute %* is how busy they are |
| **BW** (bandwidth) | memory bandwidth, as in *GPU BW* |
| **SMT** (simultaneous multithreading) | hyper-threading: one physical core shown as two logical ones |
| **NUMA** (non-uniform memory access) | each processor socket has memory nearer to it, reached faster than the other socket's |
| **QoS** (quality of service) | SLURM's per-association policy: a job's time limit and caps ([`execution/scheduler.md`](?doc=execution/scheduler.md)) |
| **gres** (generic resource) | SLURM's name for a countable device a job asks for — here a GPU |
| **MIG** (Multi-Instance GPU) | NVIDIA's split of one card into isolated slices ([`execution/gpu.md`](?doc=execution/gpu.md)) |
| **SSO** (single sign-on) | sign-in through an identity provider — Google, or a CAS server such as a university's ([`ops/access-control.md`](?doc=ops/access-control.md)) |
