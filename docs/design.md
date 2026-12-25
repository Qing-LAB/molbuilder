# molbuilder — design

**Role:** overview
**Domain:** *(root — the spine)*
**Companions:** [`architecture.md`](?doc=architecture.md) (the reuse map —
the same system by *layer*, task → tool, and by *functional concern*, with the
four core types); [`README.md`](?doc=README.md) (the
doc index + the rules); [`plans/plan.md`](?doc=plans/plan.md) (open work);
[`process/package-layout.md`](?doc=process/package-layout.md) (where each file
lives).

> **What this is.** The design north-star — the mission, the stance, the
> architecture in brief, the load-bearing principles, the anti-patterns we
> refuse, and an index of the durable decisions. It is deliberately concise:
> the *detail* of each subsystem lives in its domain doc, and this file points
> there rather than restating it.

---

## Mission

molbuilder builds 3-D molecular structures from sequence / SMILES / name input,
modifies them into derived geometries (e.g. metal–molecule–metal nanojunctions),
and runs calculations on them with SIESTA and PySCF — a structure optimization,
a vibration (its modes, infrared and Raman) or a transport calculation — along
one road: describe the calculation, `prep` it on the machine that will run it,
`launch` it, and read its results in the Results tab or a notebook. It is a
single, internally-coherent toolkit covering the full pipeline:

```mermaid
flowchart LR
  SEQ["sequence /<br/>SMILES / name"] --> STR["Structure"]
  STR --> MOD["(modify)"]
  MOD --> DESC["describe<br/>template · task.json · job-request.json"]
  DESC --> PREP["prep, on the machine that runs it<br/>SIESTA .fdf · PySCF .py · run script"]
  PREP --> LAUNCH["launch<br/>here, or through its queue"]
  LAUNCH --> RES["Results tab · a notebook<br/>optimization · vibration · transport"]
```

The package consolidates what were originally two repos (`Qing-LAB/molbuilder`
build side + `Qing-LAB/molwatch` viewer side; merged 2026-05). The merge
collapsed the shared file-format contract (`.molwatch.log v1`), the shared core
dataclass (`Structure`), and the shared Flask + 3Dmol.js stack into one
codebase. History is reconstructable from `git log`; per-component contracts
live under `docs/`, indexed by [`README.md`](?doc=README.md).

### Stance — an assistant to the scientist, not a nanny

molbuilder is **an assistant to a scientist**, not an automatic
test/calculation system and not a push-button black box. It does **not own the
experiment, the design, or the recipe** — the scientist does. Its job is to
provide **background, support, and hints that reduce the burden** so the
scientist can focus on the science. Concretely, this stance binds every
feature:

- **Easy but explicit, never push-button.** Make the right thing easy *and
  visible* — surface the choice, the env, the parameter — never silently
  auto-decide on the scientist's behalf.
- **Don't twist the environment or the recipe.** No silent env re-routing, no
  hidden mutation of the user's input; offer a *setup to test* and let the
  scientist run and adjust it.
- **Generate setups + surface hints, not finished answers.** A benchmark offers
  the harness to measure; a preflight surfaces inconsistencies; an emitter
  writes a defensible *starting point* the scientist owns and tunes.

When a feature is tempted to decide something the scientist should decide, the
answer is to make that decision **explicit and documented**, not automatic.

---

## Architecture — three layers, four core types

The layers describe **import direction and responsibility**; the types describe
the **data that flows between layers**. This section is the brief; the two maps
below carry the detail.

**Three layers (the load-bearing invariant).** Higher layers may import any
lower layer; lower layers must never import a higher one. This is the single
most important architectural rule — without it the package recreates the
registry/abstraction tangle that was deleted in favour of dataclass-driven
introspection. Review keeps it ([`process/code-audit.md`](?doc=process/code-audit.md) § 1c (e); user,
2026-09-27: "a static code review problem").

**Which layer a module is, is read, never judged** — L1 is exactly
[`architecture.md`](?doc=architecture.md) § 3's index; L3 is `cli`, `web` and
`__main__`; every other module is L2. A new module is placed by the object it
owns (below), and the index is where that decision is written.

L1 is *nouns and their codecs*: `structure` is a structure, `identity` is how a
run id is written, `persist` is how a versioned document is written. L2 is
*verbs*: `prep` renders, `submit` submits, `parse` reads a run's output. L3 is
`cli.py` and `web/`; they call the same L2 verbs, each imported from its own
module.

**And an L1 module is named for the object it owns — every operation on that
object lives in it.** This is the half that keeps L1 from becoming a bag. If
you need a new operation on a duration, it goes where durations live; it does
*not* go in the module that happened to need it first.

> **What it costs when that rule is not applied.** `parse_duration` and
> `parse_memory` — "how a person writes a time limit" — sat in `jobset/ask.py`,
> a workflow module whose own docstring lists what lives in it and never
> mentioned them. They were dropped where they were first needed. The other
> half of the same subject, `parse_walltime` ("how SLURM writes a time limit"),
> sat in `scheduler/`. Two dialects of one quantity, two subpackages, nothing
> making their difference visible — and in 2026-08-24 the record reader was
> called on a human-written value, `sbatch` was handed `-t 4h`, and it refused
> the tool's own written value. Then `task.py` needed to canonicalise a time
> and had to import the entire job-submission package to do it — a circular
> import. **The import loop was the
> symptom; the wrong home was the defect.** They now live together in
> `scheduler/quantities.py` — one object, one module, all three dialects.

**`scheduler/` is L1 by the index** — stdlib-only, and nothing in it is shipped
beside a job: its machine records are JSON, read on this machine.

**Four core types are the lingua franca** — `Structure`, `Frame`, `Config`,
`Issue`; everything else is a verb operating on them. What each one is, and how
they pass between the parts of the backend, is
[`architecture.md`](?doc=architecture.md) § 3a.1.

**Where the detail lives:**
- [`architecture.md`](?doc=architecture.md) — the **reuse map**: task → tool,
  the subsystem index by layer (read before building anything), and the same
  backend by functional concern — data · construction · validation · execution
  and the engines' and kinds' own packages — with the four core types (§ 3a).
- [`process/package-layout.md`](?doc=process/package-layout.md) — the file-level
  map of the whole tree.

---

## The server is shared — who may do what

A laptop tool and a group server are the same program; what differs is who can
reach it. `serve` reads and writes a real `projects/` tree, so the moment it
leaves loopback there are separate questions to answer — *do I know who
this is* (opt-in SSO; molbuilder stores no passwords and learns only an email),
*does this traffic look like probing* (a per-IP limiter, on by default, that judges
behaviour, never identity), *may this person read and clear the block list*,
*may this person stop the process everyone shares*, *may this person run code
on this machine* — and, for a run reporting from another machine, *did this
program sign what it sent*.

They are separate gates because they are separate questions, and one answer would be
wrong for at least one of them. The design rule they share is this project's
stance applied to access: **the safe state is the one you get by doing
nothing.** Every default is the restrictive reading, so a forgotten config line
loses a button and never hands a stranger the files — and where a capability
cannot be exercised safely, it is **absent rather than refused** (with no
supervisor to bring the server back the reload route does not exist — 404 — so
a misconfiguration reads as *the button is missing*, never as *anyone can
restart the server*).

The whole framework — the gates, the rules underneath, the known sharp edges
(TLS is not authentication; the admin routes need sign-in on) — is
[`ops/access-control.md`](?doc=ops/access-control.md). How to turn any of it on
is [`ops/deployment.md`](?doc=ops/deployment.md).

---

## Design principles

These are load-bearing. Don't violate one without updating this document.

1. **The catalogue is the one home of a parameter's facts.** A parameter's label, unit, range, choices
   and help live in `data/catalogue.template.toml`, and the form is generated
   from it; a config class holds a field's name, type and validators, its
   default the catalogue's ([`engines/template.md`](?doc=engines/template.md) § 2.1a).
   This extends to the client and wire: **one**
   workspace store and **one** server response shape
   (`_shared.structure_answer`) — no code path may update part of the
   workspace and not the rest. See [`web/form-schema.md`](?doc=web/form-schema.md),
   [`web/workspace.md`](?doc=web/workspace.md), [`web/web-api.md`](?doc=web/web-api.md).
2. **CLI scripts are small, focused, composable.** Each subcommand does one
   job and chains through files / stdin / stdout (`-` = stdin/stdout);
   machine output → stdout, human summary + progress → stderr. The `scripts/`
   directory obeys the same discipline: **name = job**, end-to-end from a base
   system, no script a prerequisite to another, errors point at the next
   command not a doc, inventoried in
   [`process/package-layout.md`](?doc=process/package-layout.md) § 1 (the
   `scripts/` row). See
   [`process/conventions.md`](?doc=process/conventions.md),
   [`ops/installation.md`](?doc=ops/installation.md).
3. **The web UI is a portal, not a separate product.** It calls the same Python
   API the CLI calls and holds no logic not exposed elsewhere. Every tab shares
   the embeddable 3D viewer, the field-metadata-driven form renderer, the
   projects sidebar, and the common CSS shell. See
   [`web/overview.md`](?doc=web/overview.md), [`web/tabs.md`](?doc=web/tabs.md).
4. **Generated outputs must be syntactically correct AND scientifically
   defensible.** An FDF that SIESTA accepts but silently produces wrong physics
   is a bug; a PySCF script that converges to a broken-symmetry saddle for an
   open-shell system is a bug. Code review must check real keywords, defensible
   value ranges, and open-shell / charged / periodic special cases. See
   [`science/overview.md`](?doc=science/overview.md).
5. **Generated outputs are tunable by manual editing.** Generated scripts use
   plain object APIs, keep all configuration in scope at the natural location,
   and provide post-processing hook placeholders. Verbose-comments mode (default
   ON) inlines tuning hints next to every parameter; section headers are
   mandatory so `Ctrl-F` works for a newcomer. See
   [`engines/overview.md`](?doc=engines/overview.md).
6. **Validation is advisory while editing and enforcing at generation;
   `report()` is the only gate that blocks, and what may carry `error` is
   narrow** — [`science/overview.md`](?doc=science/overview.md) § 3; the
   machinery, [`science/validation.md`](?doc=science/validation.md).
7. **A job's folder runs without molbuilder installed.** What a job runs is
   in its folder: the deck, its run script, and molbuilder's own code the job
   calls, shipped beside them as those modules' own files — the monitor
   (`mb_monitor.pyz`), a SIESTA vibration's steps around each call and its
   finish (`mb_vibration.pyz`), and the code a PySCF script imports (`mb_pyscf.pyz`,
   [`engines/pyscf.md`](?doc=engines/pyscf.md) § 3). Prepare it for the
   machine that runs it — on that machine, or here with `--target`
   ([`execution/preparing-for-another-machine.md`](?doc=execution/preparing-for-another-machine.md))
   — copy the folder there, and it runs with only the engine's env (for
   PySCF: `pyscf`, `geometric`, `ase` and `netCDF4`, `envs/recipes.py`). See
   [`execution/job-contracts.md`](?doc=execution/job-contracts.md).
8. **Don't reinvent wheels.** CLI parsing → click; routing → Flask Blueprints;
   numerics → NumPy; form rendering → vanilla HTML + the existing 3Dmol viewer
   (no SPA framework); validation → plain functions over the catalogue's facts.
   Adding a dependency is a decision, not a default — each new third-party
   dependency needs a one-line justification in this file's Decisions table,
   naming the wheel it replaces; the default is to add none.

---

## Anti-patterns we refuse

Considered and rejected; do not reintroduce.

- **Reverse imports** — an import that points up a layer
  ([`architecture.md`](?doc=architecture.md) § 3) recreates the registry tangle.
- **Custom CLI / registry / dispatch frameworks** on top of click/argparse. One
  was deleted; stay deleted.
- **Builder-pattern wrappers around dataclasses**
  (`StructureBuilder().with_atoms(…).build()`) — plain dataclasses + freestanding
  `build_*` functions stay.
- **Generic plugin discovery via setuptools entry points** — a small known set
  of formats/backends; an explicit registry each package fills by `register()`
  (`parse/registry.py`) is easier to audit.
- **Parallel field-metadata tables** in CLI or web — read the catalogue
  (`template.items_of`).
- **Sync-from-async wrappers in the generated script** — it is a plain top-to-
  bottom Python file; no event loops, no observability imports.
- **Parallel client-side state stores for the workspace structure** — three
  shipped in 2026-05/06 and caused every consistency bug the 2026-06-07
  workspace audit found (decision row 2026-06-07);
  extend the one workspace dispatcher instead.
- **Hand-rolled per-endpoint response shapes** for Structure-returning
  endpoints — four drifted (the missing `atoms` key was the costliest); every
  such endpoint uses `_shared.structure_answer`, the structure sent once.
- **Retyping a table a dependency already ships** — atomic masses, atomic
  numbers, covalent radii, isotope data. Before writing one, look: this program
  already depends on ASE, and `ase.data` carries all four. `chemistry.py` names
  them (`atomic_mass`, and the `atomic_numbers` lookup inside `total_electrons`)
  rather than copying them, so there is one source of truth and no table that
  can quietly go stale — a wrong mass on element 34 would be found by a user,
  never by a test. The pull is real: the vibrational-mode composition
  (2026-08-05, [`web/spectra.md`](?doc=web/spectra.md) § 4.2) needed masses in a
  browser panel, and the obvious move was a JavaScript periodic table. The right
  move was to notice the server already had the answer.

---

## Decisions

Durable decisions are recorded chronologically. The **full log — 113 entries,
2026-04 → 2026-07, verbatim with every rationale** — is archived at
[`archive/2026-07-28-decisions-log.md`](?doc=archive/2026-07-28-decisions-log.md).
The load-bearing decisions that shape the current architecture, and where each
now lives in full:

| Date | Decision | Now documented in |
|---|---|---|
| 2026-12-10 / 12-11 | **Every file is read key by key; its version is a note.** A reader asks each key what it is — present, absent, unknown, or one whose meaning changed since the file was written — and shows what it can decode; nothing is read or refused for the number a file states, save the version floor below which an old result or data file is not read; prep and launch make sure what they act on is present and consistent. A version moves only when a change breaks a calculation or a reader *(the user, 2026-12-10: "the version is really just a warning sign … it is entirely the caller to decide"; 2026-12-11: "we judge at key/value/api level instead of version number level for all access")* | [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b |
| 2026-12-04 | **Every check is advisory.** A note shows, before the run, what may be worth checking in the settings or the structure, so a calculation is not spent on an overlook; whether to act is the person's. A refusal only where molbuilder cannot write what the engine reads, two stated values conflict, or a value is stated nowhere *(the user, 2026-12-04: "make sure that the current validation, check-in, etc., they're all advisory")* | [`science/overview.md`](?doc=science/overview.md) § 3 |
| 2026-11-18 | **Nothing stops a calculation the person set.** A scientific finding is said and the run goes as set; an engine's own stop is said beforehand, as information, and the deck written as asked *(the user, 2026-11-18: "None of these things should stop any calculation…")* | [`science/overview.md`](?doc=science/overview.md) § 3 |
| 2026-10-29 | **A project directory has one layout** — a directory per stage, a directory per run inside it, so every state stays on disk and the saved history is insurance, never the only way back. The `flat` layout, which kept a calculation's stages and runs in one folder told apart by filename, is gone: a description stating it is refused by name, and nothing writes it (the user: *"simply deny anything that's flat and don't generate anything flat"*) | [`execution/project-layout.md`](?doc=execution/project-layout.md) § 1 |
| 2026-10-05 | **The PySCF script imports every molbuilder function it runs; none is copied into it.** The core count, the progress-log writer, the structure codec, the relaxation, the vibration's rules, writer and selector travel beside it in `mb_pyscf.pyz`, each module's own file, as the monitor's and the SIESTA finish's do; what stays written in the script is its anchor -- the folder it sits in, which finds the bundle -- and the run itself: its values, the dressers built from its settings, the set-up, the branchless IR and Raman formulas. The copies were tested only through the code generated from them (user: *"we could use one code base and maintain it rather than through generated python code"*; *"move the rest into the bundle"*) | [`engines/pyscf.md`](?doc=engines/pyscf.md) § 3 |
| 2026-08-11 | **Everything is a job set, and there is no second way in.** `molbuilder run` and `molbuilder fdf` are **deleted, not deprecated** — each rendered a finished artifact straight from flags, skipping the description and finishing a deck on a machine that cannot know the rank count. One calculation and a hundred go through `molbuilder describe → prep → launch` | [`process/conventions.md`](?doc=process/conventions.md) § 3 · [`execution/job-system.md`](?doc=execution/job-system.md) § 1 |
| 2026-08-11 | **The deck template is one TOML file**, `<label>.template.toml` — every parameter with its value and a `kind` naming the layer that owns it. Replaces the `.fdf`-with-metadata-in-comments design, whose value was stored **twice** so the file could disagree with itself | [`engines/template.md`](?doc=engines/template.md) |
| 2026-08-11 | **`BlockSize` is a tunable knob, not a derived value** — set it, leave it for `prep` to propose, or omit the keyword and let SIESTA use its own default. **Its bound is the ORBITAL count over ranks, not the atom count**; a contract had said atoms while its own PROVENANCE example said orbitals, a factor of ten apart | [`engines/tuning.md`](?doc=engines/tuning.md) § 2.11 |
| 2026-08-11 | **The run directory is defined by what it does** — it hands the engine everything it needs and holds everything it produces. Every file in it is *rendered* from the description or *copied* in; a stage directory means the science changed, a `run-` directory beyond the first means you launched the stage again — warm, from its last run, or `--cold`, from nothing | [`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.0, § 1.5b |
| 2026-08-11 | **One workflow, flexible in the directions [`execution/architecture.md`](?doc=execution/architecture.md) § 0 names** — surface, environment, engine, calculation kind, job kind — where **every axis is a value read at one point, never a branch**: benchmarking is `prep` whose parameters are a set (2026-08-12), and transport is a calculation kind of its own (2026-08-11, user — it is not getting edges) | [`execution/architecture.md`](?doc=execution/architecture.md) § 0 |
| 2026-08-07 | **A ladder is described in `task.json`, one deck per stage** — SIESTA's on 2026-08-07, so no engine config carries a stage list (amended 2026-08-17: PySCF's too; 2026-08-18: it runs as SIESTA's does, one deck per stage, so a person can look between stages; reverses the 2026-06-23/25 staged-optimization parity) | [`engines/stages.md`](?doc=engines/stages.md) § 1.1, § 1.1a |
| 2026-08-06 | **Nothing starts a stage but you.** A group is prepped and launched when you say — alone, or in a sequence of groups you name at one launch — so a chain never continues by itself from a geometry you have not looked at. Whatever a run continues from is a **real file copied in**, and *which* run is something you say | [`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.6, [`execution/job-system.md`](?doc=execution/job-system.md) § 1 |
| 2026-08-06 | **The browser writes a portable package; `prep` on the target finishes it.** Forced, not stylistic: `BlockSize` is bounded by the orbital count over the rank count and written *inside* the `.fdf`, and the eigensolver picks both the numerics and the conda environment — so a deck finished on a laptop is guessing. `prep` is a **hub you return to**, not step four of a line | [`execution/project-layout.md`](?doc=execution/project-layout.md) § 2 |
| 2026-08-06 | **bash is a bootstrap, not a program.** A run script does two things — make the environment right, and exec — because activation mutates the calling shell and the engine's launch must be its direct child. Everything that computes, decides or arranges files is Python's, on the host, before the run script is invoked | [`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 2.2a |
| 2026-08-06 | **The checkpoint system gets a contract, not just a guide** — its rules, each written so a test can assert it: a history with a hole in it is worse than none, because the hole is invisible until somebody needs what was in it | [`execution/checkpointing.md`](?doc=execution/checkpointing.md) |
| 2026-07-24 | **Validation-barrier correctness audit** — every flag re-verified against the physics; fixed the Makov-Payne sign, pseudopotential C5 (semilocal block), the meta-GGA grid discriminator, spin-parity bounds, transport `kz` | [`science/validation.md`](?doc=science/validation.md), [`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md), [`science/pseudopotentials.md`](?doc=science/pseudopotentials.md) |
| 2026-06-25 | **Run-checkpoints via git + `.binsnapshots`** (why git over a home-grown snapshot module; single-user / lowest-dir scope; no auto-commit so compute nodes never need git) | [`execution/checkpointing.md`](?doc=execution/checkpointing.md) (§ 5 using it, § 7 restoring, § 9 when molbuilder saves) |
| 2026-06-25 | **SIESTA's relaxation step budget is written for every run, whatever the optimiser** — today as `MD.Steps`, which SIESTA 5.4.2 reads for CG, Broyden and FIRE alike | [`engines/tuning.md`](?doc=engines/tuning.md) § 2.10, [`engines/siesta.md`](?doc=engines/siesta.md) |
| 2026-06-24 | **`install-env.sh` is a thin shim** over `molbuilder envs …` (one source of truth for subcommands); GPU bootstrap/rebuild wrappers folded in | [`ops/installation.md`](?doc=ops/installation.md) |
| 2026-06-17 | **HTTP four-bucket status semantics** (success / scientific-advisory / protocol error / server fault; the scientific-advisory case stays HTTP 200 + `ok:false`); ~~the **run-bundle handoff** (`POST /api/results/bundle`) closes the workflow-continuation gap~~ — **retired 2026-08-29**: citations replaced it ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 5) | [`web/web-api.md`](?doc=web/web-api.md), [`execution/job-contracts.md`](?doc=execution/job-contracts.md) |
| 2026-06-14/15 | **SIESTA-GPU build-env isolation** — CUDA toolkit lives in the env not on the host; build-from-source recipe via a `BuildSpec` extension | [`ops/installation.md`](?doc=ops/installation.md) |
| 2026-06-13 | **Validator-package split** (the seven-module `validation/` package) + the test-strategy doc | [`science/validation.md`](?doc=science/validation.md), [`process/testing.md`](?doc=process/testing.md) |
| 2026-06-07 | **Workspace state unification** — one client dispatcher, one server response shape, and the work kept as files on the server supersede the three drifting mirrors | [`web/workspace.md`](?doc=web/workspace.md), [`web/overview.md`](?doc=web/overview.md) |
| 2026-05-01 | **Parser output is `Frame` / `Trajectory`, not `Structure`** — promoting parsers to yield `Structure` would silently drop energies/forces/lattice/scf | [`model/parse.md`](?doc=model/parse.md) |
| 2026-05-01 | **Configs are L1 nouns** (`config/` package) — a field's name, type and validators; the catalogue holds the rest, its default among them; kept below the deck writers | [`web/form-schema.md`](?doc=web/form-schema.md), [`engines/overview.md`](?doc=engines/overview.md) |
| 2026-05-01 | **click + Flask Blueprints, no custom framework**; **self-contained generated scripts** ~~(emitter pasted, not imported)~~ — **amended 2026-10-05**: what is self-contained is the job's folder; the PySCF script imports the emitter from `mb_pyscf.pyz` beside it | [`process/conventions.md`](?doc=process/conventions.md), [`execution/job-contracts.md`](?doc=execution/job-contracts.md) |
| 2026-04-30 | **Merge `molwatch` into `molbuilder`** — already coupled by file format, web stack, and author; one repo removes the drift surface | *(history — see the archived log)* |

New durable decisions are appended here *and* recorded in full in the contract
named in the last column; open
*plans* live in [`plans/plan.md`](?doc=plans/plan.md), never here (a contract holds
decisions, the plan holds plans).

---

## Process rules

- **Doc and code move together.** Any change to the principles or decisions here
  ships in the same PR as the code change — drift between this doc and the code
  is a bug.
- **Tests are derivable from the spec.** The per-component contracts under
  `docs/` ([`README.md`](?doc=README.md), *The doc rule*) are written so tests
  follow from them without reading the implementation.
- **Code review checks three things beyond code quality:** target-tool
  correctness for generated SIESTA/PySCF outputs, scientific defensibility of
  defaults, and the layering invariant (no import that points up a layer,
  [`architecture.md`](?doc=architecture.md) § 3).
- **Every commit keeps the suite green**: the tests the change touched pass
  before it is committed ([`process/testing.md`](?doc=process/testing.md) § 7);
  no intermediate-broken-state commits — split a refactor finer instead.
- **A new dependency needs a one-line justification** in the Decisions table
  (principle 8).

The enforced, mechanical versions of these rules — the guard tests, the exit
codes, the CLI surface — are in [`process/conventions.md`](?doc=process/conventions.md)
and [`process/testing.md`](?doc=process/testing.md).
