# Engines — the map & the shared contracts

**Role:** overview
**Domain:** engines
**Companions (the peer docs this maps):** [`engines/builders.md`](?doc=engines/builders.md),
[`engines/siesta.md`](?doc=engines/siesta.md), [`engines/pyscf.md`](?doc=engines/pyscf.md),
[`engines/transport.md`](?doc=engines/transport.md), [`engines/tuning.md`](?doc=engines/tuning.md),
[`engines/stages.md`](?doc=engines/stages.md), [`engines/template.md`](?doc=engines/template.md).
**Upstream/downstream:** [`model/structure.md`](?doc=model/structure.md) (the
`Structure` every engine consumes) + [`model/structure-annotations.md`](?doc=model/structure-annotations.md)
(the region labels and the two held labels) + [`model/structure-molstruct.md`](?doc=model/structure-molstruct.md)
(the `.molstruct.json` sidecar the boundary contract reads);
[`web/tabs.md`](?doc=web/tabs.md) (the selection UI);
[`execution/overview.md`](?doc=execution/overview.md) (running the emitted scripts —
start there for the whole execution domain);
[`architecture.md`](?doc=architecture.md) (where engines sit in the package as a whole).

An **engine** turns a validated `Structure` ([`model/structure.md`](?doc=model/structure.md)) plus a user
config into something a quantum-chemistry code will run: a SIESTA `.fdf`, a PySCF
`.py`, or a transport calculation's five derived decks
([`engines/transport.md`](?doc=engines/transport.md) § 1, § 6.1). The **builders** sit just upstream —
they *produce* the `Structure` from a sequence / SMILES / name. This doc is the
**map** of that layer and the **contracts every engine shares**, so the peer docs
can each stay focused on their own emitter.

---

## 1. The map — what each doc owns

| Doc | Owns |
|---|---|
| [`engines/builders.md`](?doc=engines/builders.md) | **Structure synthesis** — sequence / SMILES / name → a 3-D `Structure`; the pluggable nucleic-acid backend registry and per-backend quirk repairs. (Upstream of the emitters.) |
| [`engines/siesta.md`](?doc=engines/siesta.md) | The **SIESTA `.fdf` deck writer** — the block set + emission order, how the charge, spin, cell and k-point grid are written, and the `Diag.Algorithm` / GPU-ELPA / MPS eigensolver *setting*. |
| [`engines/pyscf.md`](?doc=engines/pyscf.md) | The **PySCF `.py` deck writer** — output-file set, one deck per stage (which stages share a job: [`execution/job-request.md`](?doc=execution/job-request.md) § 3.3), and the engine-agnostic **molwatch-log format** (which SIESTA also writes). |
| [`engines/vibration.md`](?doc=engines/vibration.md) | The **vibration calculation** — the master for its kind: what it computes on PySCF and on SIESTA, the road from a description to the result file, its parameters, the result file's contract and the invariants the code is checked against; the science is [`science/normal-modes.md`](?doc=science/normal-modes.md)'s. Its sub-documents are the next three rows. |
| [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) | A **SIESTA vibration's one run of points**, call by call: its shape, folders and files, the walk, its deck writer, a call that does not end normally, a launch again, the records, the result, each phase's settings. |
| [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) | A **SIESTA vibration's Raman**: the Raman step's two rules, the strength at a laser, and Raman in steps — the weights per mode, the *Refine Raman* stage and the table across the stages. |
| [`engines/vibration-record.md`](?doc=engines/vibration-record.md) | The **vibration record** — the `vibration` module: what the file holds and what is a view, the per-mode record, the probe, the data files and the reader. |
| [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) | **Frames from the modes** — a state for each mode, snapshots of the whole molecule, one mode's own frames, and the frame set they are written as. |
| [`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md) | **Reading a vibration in Python** — what a finished vibration holds and which call answers what, with worked examples: the modes atom by atom, the infrared and the Raman, the thermochemistry and the orbitals, the charges, the optical calls, the relaxation and the force constants, and atom indices. |
| [`engines/transport.md`](?doc=engines/transport.md) | The **TranSIESTA / NEGF engine** — the transport calculation: one citation of a finished junction run → five derived stages (seed · electrode_L · electrode_R · device · transmission), and the consistency contract across them (§ 5's invariants, held by construction or by the kind's own checks). Its sub-documents are the next four rows. |
| [`engines/transport-physics.md`](?doc=engines/transport-physics.md) | **The physics of a transport calculation in one page**, and a junction worked by hand on a hydrogen chain, with the contract of the example notebook that computes it. |
| [`engines/transport-results.md`](?doc=engines/transport-results.md) | **A transport calculation's results**: a device run's row while it runs, the record and the report, a point's digest, the data file and its export, the device's charges, the current's direction. |
| [`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) | **A transport calculation that reuses a finished one**: what is copied in and what is taken over, prep's copy and its manifest, a transmission point's shared energies. |
| [`engines/transport-tab.md`](?doc=engines/transport-tab.md) | **The Transport tab**, the parameter surface: choosing the citation, the shared panel and the per-stage tabs, the decks checked, the k-point grids. |
| [`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md) | **Reading a transport calculation in Python** — which file answers what, with worked examples: T(E), the conductance and the I–V, the DOS and a selection's PDOS, a frame set's average, the convergence, atom indices, and TBtrans's own file with sisl. |
| [`engines/reading-results.md`](?doc=engines/reading-results.md) | **Reading your results in a script or notebook** — every call of the one import, kind by kind, and which guide shows it at length. |
| [`engines/tuning.md`](?doc=engines/tuning.md) | The **cross-engine VALUES guide** — the single owner of what number each convergence / quality knob should carry, per tier. Every other doc that names a tier value defers here. |
| [`engines/optimization-postprocessing.md`](?doc=engines/optimization-postprocessing.md) | **Reading an optimization in Python** — what a finished or running optimization holds and which call answers what, with worked examples: finding the calculation, its steps in your atoms' order (energy, forces, SCF), the final geometry, one file as it stands, the whole calculation as one file, and atom indices. |
| [`engines/stages.md`](?doc=engines/stages.md) | What a **stage** is — molbuilder's idea, not any engine's — and `task.json`, the file that describes a ladder of them. |
| [`engines/template.md`](?doc=engines/template.md) | The **template** — a calculation's parameter catalogue: the TOML file holding every parameter with its value, the `kind` vocabulary that says which layer owns each one, and what *complete* and *lossless* mean for it. Shared by every engine; only the items differ. |

```mermaid
flowchart LR
    DESC["sequence / SMILES / name"] -->|"builders.md"| ST["Structure<br/>(+ labels, the held ones among them, via the sidecar)"]
    LOAD["load / Modify"] --> ST
    ST --> CFG["+ engine config<br/>(values ← tuning.md)"]
    CFG -->|"siesta.md"| FDF["SIESTA .fdf"]
    CFG -->|"pyscf.md"| PY["PySCF .py"]
    CFG -->|"transport.md"| TB["transport calculation<br/>(citation -> 5 stages)"]
    FDF --> RUN["run on a scheduler<br/>(execution/)"]
    PY --> RUN
    TB --> RUN
```

The rules **every engine shares** live outside any one deck writer, so they are
stated once. This document holds the held atoms and labels (§ 3) and the
checklist for adding an engine (§ 5); the rest it maps to their owners: the
reserved blocks every deck ends with, and the style every deck is written in (§ 2;
the blocks are [`execution/job-contracts.md`](?doc=execution/job-contracts.md)
§ 3.1's); where each engine checks the GPU (§ 3a; the rules are
[`execution/gpu.md`](?doc=execution/gpu.md)'s); and what the two ladders share, the
**tier values** (§ 4; [`engines/tuning.md`](?doc=engines/tuning.md)'s). The file
that carries a calculation's parameters from a browser to whatever machine will
run it, the **template**, is its own contract:
[`engines/template.md`](?doc=engines/template.md).

---

## 2. The reserved blocks every deck ends with, and the style every deck is written in

**Every deck — a SIESTA `.fdf` and a PySCF `.py` alike — ends with reserved
comment blocks, one module writing them all**, and a PySCF script opens with its
one block of live lines (RUN-SETTINGS). `script_emit.render_deck` writes them
after the engine body of every deck it renders, and each engine's `spec_for`
hands it the deck's form (`DeckSpec`), never a block — so a change to them lands
in every engine at once. Not every file carries every block: BENCH-MARKS is a
SIESTA deck's alone, VIBRATION a SIESTA force-constant deck's, SHARED a transmission deck's (its
own writer, `transport/deck.py`), RUN-SETTINGS a PySCF script's. Which blocks, their order, their format, which file carries
which and the writer of each (`script_emit.emit_*`):
[`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 3.1, each block
in its own section after it. [`engines/siesta.md`](?doc=engines/siesta.md) § 3 and
[`engines/pyscf.md`](?doc=engines/pyscf.md) describe how their body sits *inside*
these blocks.

**The decks are written to be read and tuned by a scientist, so their style is
part of correctness:**

- **Verbose comments** (`verbose_comments`, on by default): inline tuning hints
  beside each parameter, and a troubleshooting block at the end of the file.
- **Section headers** (`# --- Lattice ---`, `#  Build the molecule`, …) are part of
  every deck.
- **Every tunable value is visible**, with its catalogue item's own note beside it
  (`script_emit.deck_note`: what it is, its unit, a tier ladder where the item has
  one) — never hidden behind a function call.
- **The post-processing hook** — a commented-out section of follow-up calls,
  ready to uncomment — is written inline in the engine body by each deck writer,
  not as a reserved block: at the end of the SIESTA optimization and vibration
  `.fdf` (`siesta/input.py`) and of the PySCF optimization script
  (`pyscf/input.py`); a transport stage's deck and the PySCF vibration script
  carry none.

---

## 3. Held atoms and labels — the boundary-condition contract, no silent absorption

**To hold atoms still, label them in the viewer** — `frozen_atoms` for the
atoms every calculation holds, `frozen_for_spectrum` for more atoms a
vibration holds alongside them — or open a structure that already carries the
labels. The labels travel with the structure into every deck, and what is
drawn held is what the calculation holds. The rest of this section is the
contract that makes it so.

The **boundary conditions** of a run — which atoms are held, which regions
partition the system, a fixed cell when one exists — are **user input**, not something
an engine may quietly invent or drop. molbuilder routes them through a strict
three-stage contract, and any divergence between stages surfaces as a **visible
issue**, never as silent absorption.

> **The founding principle (user directive, 2026-05-21).** *"The starting facts /
> boundary condition of a simulation must be explicit, consistent, and fully respected
> from config to actual calculation… if labels are not consistent or not recognized,
> the script should give an explicit warning. No silent absorption of config."*

**Reference instance.** The held set is a **structure fact for every engine**:
the held labels of the `.molstruct.json` half of the pair — `frozen_atoms`, held
by every calculation, and `frozen_for_spectrum`, held with it by a vibration
alone ([`model/structure-annotations.md`](?doc=model/structure-annotations.md)
§ 2) — assigned in the viewer and never copied into a form. The three stages:

```mermaid
flowchart LR
    SEL["the viewer's selection panel<br/>(assign frozen_atoms / regions)"] -->|"writes the region"| SC[".molstruct.json<br/>(the structure's own half of the pair)"]
    SC -->|"Send: exportFile() in one read"| HO["the hand-over writes the pair<br/>beside task.1st.json"]
    HO -->|"prep reads the structure"| EMIT["the deck: every engine reads the region<br/>through one adapter and writes it verbatim"]
    EMIT --> SCRIPT["$freeze (PySCF) · Geometry.Constraints + the FC range (SIESTA)<br/>· the free-atom Hessian · the leads (transport)"]
    SC -.->|"the kind's checks"| PF["the live preflight: what is held, what survives it,<br/>what the engine does not consume"]
```

- **Stage 1 — intent is captured where the structure is.** The selection panel
  writes the labels into the sidecar's one `regions` store — `frozen_atoms` is
  one of them, a *reserved* label rather than a key of its own
  ([`model/structure-molstruct.md`](?doc=model/structure-molstruct.md) § 2); the
  vocabulary (`L-electrode` / `bridge` / `interface` / `frozen_atoms`) is
  [`model/structure-annotations.md`](?doc=model/structure-annotations.md)'s.
  A structure opened with the labels already in its sidecar carries them the
  same way. What is drawn held in the viewer is what the calculation holds: the Send
  button exports the model in one read, and there is no second copy for a
  person to edit into disagreement.
- **Stage 2 — every deck delivers the set verbatim.** The PySCF vibration
  deck reads it through `VibrationConfigView.frozen_indices`
  (`pyscf/vibration_deck.py`) into `FROZEN_ATOM_IDXS` — geomeTRIC's `$freeze`
  file for the relaxation, the free-atom Hessian after it; the SIESTA decks
  write `%block Geometry.Constraints` from the atoms their kind holds — the
  structure's one read, `Structure.held_atoms(for_spectrum=…)`, handed the
  kind's `holds_for_spectrum` (a vibration's both held labels, every other
  kind's `frozen_atoms`) — and the vibration deck the FC range beside it; a transport calculation asks the
  leads held, and says of a citation whose lead atoms are not which ones — a
  warning, the run going as set. No
  emitter infers or drops an index — the one union, a vibration's two held
  labels, is the structure's own read — and no generated script reads the
  sidecar at run time ([`engines/vibration.md`](?doc=engines/vibration.md)
  § 2.3; § 7 there, I6 — the held set has one source).
- **Stage 3 — labels are the user's.** molbuilder reads the labels it owns
  (the two held labels; a transport calculation's partition) and no other: any
  other label rides along untouched, and no preflight names it
  ([`science/validation.md`](?doc=science/validation.md) § 5). With one
  source — the region — there is nothing to diverge.

Each surfaces as a structured `Issue` in the form's panel, and the vibration
kind's checks add what holding means for the numbers: how many whole-body
motions survive the hold and are removed, and how many modes will be reported
([`science/normal-modes.md`](?doc=science/normal-modes.md) R7).

**Why it's structural, not a nicety.** A script that silently holds a
*different* set than the person marked isn't a rounding error — it's a
*different calculation*. The contract guarantees the person can read the
structure and the Issues panel and know exactly what will happen.

**Per-engine label consumption** — which sidecar labels each engine actually
uses. A label an engine doesn't consume rides along untouched in the script's
ATOM-METADATA block, read by nothing and named by no check:

| Label | builders | siesta / pyscf opt | vibration (both engines) | transport |
|---|---|---|---|---|
| `frozen_atoms` | — (the viewer's selection panel sets it) | holds in the relaxation (`Geometry.Constraints` / `$freeze`) | holds the relaxation and takes the Hessian over the free atoms only¹ | asks every lead atom held — a citation whose lead atoms are not in `frozen_atoms` is warned, naming them |
| `frozen_for_spectrum` | — (the viewer's selection panel sets it) | round-tripped in metadata (not consumed) | held with `frozen_atoms` — `held_atoms(for_spectrum=True)` — through the whole run¹ | round-tripped in metadata (not consumed) |
| `regions` (`L-electrode`/`bridge`/…) | — (the viewer's selection panel sets it) | round-tripped in metadata (not consumed) | round-tripped in metadata (not consumed) | **drives the whole derivation** |

¹ *partial Hessian* = second derivatives for the free atoms only, the block of
the whole system's energy. What that saves, and what it cannot, is read from
the engines' own code in [`engines/vibration.md`](?doc=engines/vibration.md)
§ 4.4 and § 5.7 — on PySCF the response equations and the derivative
integrals shrink with the free atoms and the exchange-correlation derivative
matrices do not; on SIESTA the count of force evaluations shrinks and each
stays whole-system.

---

## 3a. The GPU choice — where each engine checks it

The GPU rules are [`execution/gpu.md`](?doc=execution/gpu.md)'s, G1–G11, for
every engine: the person decides (G1, G2), it changes where the work runs and
not the calculation (G11), and nothing falls back silently (G6). SIESTA's
mechanism is [`engines/siesta.md`](?doc=engines/siesta.md) § 7–7.2, PySCF's
[`engines/pyscf.md`](?doc=engines/pyscf.md) § 2a. What this section keeps is the one
fact that is about the engines side by side:

### Where each engine stops, and why the moment differs

The rule is one — asked for and not available, the run stops, with no CPU
fallback in either engine ([`execution/gpu.md`](?doc=execution/gpu.md) G6); only the **moment it can be
enforced** differs, and that is decided by where the capability lives
([`execution/gpu.md`](?doc=execution/gpu.md) G8).

| | **SIESTA** | **PySCF** |
|---|---|---|
| the item | `use_gpu` — the one item both engines share, `kind="deck"` | `use_gpu` |
| what the flag turns on | `Diag.ELPA.GPU .true.` in the deck with an ELPA solver; with another the deck carries no `Diag.*` line, and the run is prepared as asked — the solver and the GPU are two of the person's choices | the script's SCF object moved onto the device after it is fully assembled (`runtime_info.to_gpu`, imported from `mb_pyscf.pyz`); a vibration script builds its SCF objects from gpu4pyscf's classes instead |
| **where the capability lives** | in the **environment** — only `molbuilder-siesta-gpu`'s ELPA has the GPU codepath | in the **device**, plus `gpu4pyscf` + `cupy` |
| **when it is checked** | **at `prep`** — an env is a fact the target's record states | **at run start** — you prep on a login node and run on a GPU node, so the device is not visible until the job is on it |
| **what happens if it is missing** | **prep says so and prepares the job** — a note naming the env and how to install it; the run script stops at its start without it ([`execution/gpu.md`](?doc=execution/gpu.md) G6) | **the script exits** — `SystemExit` with the reason and the two ways out |

**Neither engine can check at the other's moment**, which is why this is not an
inconsistency to be flattened: SIESTA's env is knowable before queueing, so
prep says so then and the run script stops at its start without it; PySCF's
device is *not* knowable before queueing, so the earliest stop is the first
second of the run. Both stop. Neither downgrades.

---

## 4. Staged optimization — what the two engines share, and what they do not

Both the SIESTA and PySCF deck writers ship a **three-stage relaxation ladder**
— `coarse`, `medium`, `tight` — and **they share the tier values and nothing
else.** A stage is not a property of a calculation, so no engine config
carries a stage list: the ladder lives in `task.json` as `task.py::Stage` —
`name` and `overrides`, which may name **any** field of the shared schema
([`engines/stages.md`](?doc=engines/stages.md) § 1.1–1.2). One deck per stage;
which stages share a job:
[`execution/job-request.md`](?doc=execution/job-request.md) § 3.3.

- **The tier values** (algorithm, steps, force / `gmax`, per stage) are
  [`engines/tuning.md`](?doc=engines/tuning.md) § 2's, each knob in its own
  section; both deck writers and this chapter defer to it, and § 4 there sets
  the two ladders side by side.
- **Neither ladder carries a non-convergence policy**
  ([`engines/tuning.md`](?doc=engines/tuning.md) § 4: the stage stops, and
  you decide). PySCF's per-stage `on_nonconvergence` — what *this* stage does
  when geomeTRIC reports its criteria unmet at the step budget — is
  [`engines/pyscf.md`](?doc=engines/pyscf.md) § 3's; SIESTA's absence of
  one, [`engines/siesta.md`](?doc=engines/siesta.md) § 8.

---

## 5. Adding a new engine

**A new engine is a record, not a registration: it adds records and a seam,
and no shared code branches on its name**
([`execution/architecture.md`](?doc=execution/architecture.md) § 3.3, rule
A18). A calculation on it is **described** (a `task.json` naming the kind, a
template carrying its catalogue rows) and **rendered** through its seam's
`spec_for` → `DeckSpec` → `prepare_deck`, floor 3's one writer. This is the
one checklist of what it adds; each row points to the chapter that holds the
detail.

| # | What a new engine adds | The rule |
|:--:|---|---|
| 1 | **A record in the engine table** (`molbuilder/data/engine_table.toml`, read by `engine_table.engine`): its config class, its settings check (`validator`), its reading of the same calculation (`same_calculation`), its seam, its deck's keyword reader where its deck states keywords, whether it has a benchmark lane (`benchmark`), its environments and the programs its runs start; and a part on each kind it runs in, in the kind table | [`execution/architecture.md`](?doc=execution/architecture.md) § 3.3 (every field) |
| 2 | **Its catalogue items** — every parameter it models, as rows of the one shared catalogue, each with the item keys an item has (`type`, `default`, `kind` and the rest) and an `engines` list; an item with no `engines` list applies to every engine | [`engines/template.md`](?doc=engines/template.md) § 5, § 6.3 |
| 3 | **Its seam's answers** — its own modules, joined by a seam constructor in its own package (as `siesta/seam.py` and `pyscf/seam.py` are) that builds `jobset/engines.py`'s `EngineSeam`: one answer for each question, by the prep step that asks it — one at describe, one at step 2, every other inside step 3. An answer of *nothing* is a recorded answer, never a gap | [`execution/script-preparation.md`](?doc=execution/script-preparation.md) § 4 |
| 4 | **Its files** — its rows in the file catalogue, its outputs' rows naming their readers, and its engine's own files in `runfiles.ENGINE_FILES`. A new folder is its creator's record (`calcdir.json`), a new file a catalogue row | [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.2 |
| 5 | **Its warm-file vocabulary** — the files a continuing stage may reuse, and what each is conditioned on; both engines ship a `warm-files.toml` | [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 4.2a |
| 6 | **The recipe of the environment its record names** | [`ops/env-framework.md`](?doc=ops/env-framework.md) § 3 |
| 7 | **Its electronic state and its settings checks** — the state's items in its config, the rules the settings gate asks of every engine's config, its validator, and how its deck writer spells the state | [`science/validation.md`](?doc=science/validation.md) § 6 |
| 8 | **The two label rules** below | § 3 |

**What it does not add:**

- **A run script of its own.** Its run script is the one every engine's is:
  the record decides each block, beside its catalogue items' declarations and
  its outputs' catalogue rows
  ([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 1).
- **The stage's words.** The stage's names (`runfiles.RunNames`) are a render
  argument, so one deck writer serves a whole ladder: the engine never learns
  the stage's word, and every name its deck writes or prints carries the
  stage's token ([`execution/run-identity.md`](?doc=execution/run-identity.md)
  § 3.2).
- **A calculation kind.** A new kind is a record in the kind table, its own
  modules, its catalogue items, its file catalogue rows and its warm-file
  sections ([`execution/architecture.md`](?doc=execution/architecture.md)
  § 3.3, *So a new kind is*).

**The two label rules.** To satisfy § 3, a new engine must:

1. **Read only the labels molbuilder owns** (Stage 3: the two held labels; a
   transport calculation's partition) — every other label rides along
   untouched, read by nothing and named by no check.
2. **Emit boundary conditions verbatim** from config (Stage 2) — no silent union, no
   run-time sidecar reads.

Tests must pin each: a future engine that silently absorbs or drops a label it
owns has to fail loudly.
