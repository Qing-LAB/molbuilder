# Backend architecture — the four concerns: the assessment, archived 2026-12-24

**Role:** record
**Domain:** archive

> **Not a source of truth.** `backend-architecture.md` as it stood at 2.116.3
> — the Python backend read by functional concern (data · construction ·
> validation · execution), an assessment of each concern and a verdict —
> moved here whole on 2026-12-24, when its live parts were folded into
> [`architecture.md`](?doc=architecture.md) § 3a (the person's choice of
> 2026-12-24, in the documents review of 2.116.4). **§ 3a superseded it** and
> is now the one home of the four core types and how they pass between the
> concerns, the concern table, each concern's job and modules, which execution
> module knows about an engine, the pipeline between the concerns and the
> rules for placing new code — each made true against the code there: the
> monitor reads a run through the parse layer's readers, not SIESTA `.out`
> markers (§ 5's table below); OpenBabel and RDKit are imported through
> `chemistry.require` (§ 3, nit 1); `validate` takes the structure too (§ 8);
> the engines' and the kinds' own packages, which § 1's table left out while
> § 6 drew them as a fifth group, have a column of their own; and the seam W3
> is said in words, W5 dropped (this document filed `script_emit` under data
> already). What lives only here is history: each concern's assessment, the
> two construction nits, the seams W3 and W5 as seams, and § 7's verdict that
> no new separation is needed.

> **What this is.** A map of the Python backend organised by **functional
> concern** — how the code separates *managing data*, *constructing
> structures*, *scientifically validating* a job, and *running the workflow*.
> It is the concern-lens complement to [`architecture.md`](?doc=architecture.md),
> which indexes the same modules by **layer** and points at each authoritative
> doc. This file answers a question the layer index does not ask head-on: *are
> the four backend concerns cleanly separated, and where do they leak into each
> other?*
>
> **The short answer:** yes — the separation is real and mostly clean. It rides
> on the load-bearing L1/L2/L3 import-direction rule (kept by review,
> `process/code-audit.md` § 1c (e)) plus the four core types as a shared
> vocabulary.
> Data management and structure construction are well isolated. Scientific
> validation is one pass for every engine and kind (§ 4). One execution seam
> remains, W3 (§ 5).

---

## 1. Two axes: layers × concerns

The backend is organised on **two orthogonal axes**, and both matter:

- **Layer** (reviewed): *import direction* — the rule, the L1 index it is
  reviewed against and each indexed module's role and doors are
  [`architecture.md`](?doc=architecture.md) § 3's.
- **Concern** (this doc): *functional responsibility.* Every L2 verb belongs to
  exactly one of four concerns. The concern is **not** enforced by a test — it
  is a design intent this document records so new code lands in the right
  module.

The concern axis cuts *across* layers. "Data management" owns L1 types **and**
L2 codecs; "scientific validation" owns L1 primitives **and** the L2 validation
pass. So a module's **layer** tells you *who it may import*; its **concern**
tells you *what job it does*. Keep both straight.

| Layer | Data management | Construction | Validation (science) | Execution (workflow) |
|---|---|---|---|---|
| **L3** surfaces | `web/blueprints/*` · `cli.py` — every surface is *deserialize → verb → serialize* | | | |
| **L2** domain verbs | `parse/` · `sidecars/` · `workingcopy_structure` · `script_emit` · `projects` | `peptide` · `nucleic` · `smiles` · `pubchem` · `modify` · `builders/backends` | `validation/` (the pass; the electronic state's one family) · `pseudos` | `jobset/` · `bench/` · `runwrap` · `envs/` · `diagnostics` · `runtime_config` · `transport/` (compose · stages · record) · `checkpoint` *(git-backed, parameterized glob tables)* |
| **L1** core types | `structure` · `frame` · `selection` · `config/` · `trajectory_log` · `persist` · `issues` | *(none — construction is all L2 verbs)* | `chemistry` · `residues` · `electronic_state` (the one charge-and-spin answer) | |

The four core types — `Structure`, `Frame`, `Config`, `Issue` — are the wire
between concerns: **construction** emits a `Structure`; **validation** reads a
`Structure`+`Config` and returns `List[Issue]`; the engine emitters render a job
from `Structure`+`Config`; **execution** runs it; **data management** owns the
round-trip of all of them to and from disk. § 6 draws the full pipeline.

---

## 2. Data management

**Job:** own every representation of structure / trajectory / config data and
its serialization — in memory (the dataclasses), on the wire (`to_dict`, and
`to_wire` for what the server derives beside it), and on
disk (the codecs). No domain logic: a data module never validates chemistry,
builds geometry, or runs a job.

**Its modules**: `structure.py` · `frame.py` · `selection.py` · `config/` · `trajectory_log/` · `persist.py` · `parse/` · `sidecars/` · `workingcopy_structure.py` · `script_emit.py` · `projects.py` — each one's role and doors in
[`architecture.md`](?doc=architecture.md) § 3.

**Assessment: clean.** No data module imports execution, validation, or
construction code; every dependency points *down* to the L1
`Structure` / `selection` / `frame` authorities or *sideways* within the
read/write codec pair (`sidecars/` write ↔ `parse/sidecars/` read, resolved
with lazy imports). The structure-authority consolidation — one codec
(`Structure.to_dict` / `from_dict` / `to_wire`), sidecar `to_dict` spreading
`**fields` with no hand-listing — is effectively complete. Detail:
[`model/structure.md`](?doc=model/structure.md),
[`execution/job-contracts.md`](?doc=execution/job-contracts.md) (the data
vocabulary).

The CLI's load/save path goes through `StructureCodec` too — `xv2xyz`
included.

---

## 3. Structure construction

**Job:** synthesize or edit geometry — `sequence` / `SMILES` / `name` in,
`Structure` out; or `Structure` in, edited `Structure` out. A builder never
persists to a project file (the codec does that) and never runs the formal
validation pass (that gate is at generation time).

**Its modules**: `peptide.py` · `nucleic.py` · `builders/backends/` · `smiles.py` · `pubchem.py` · `modify.py` — each yields a `Structure`
(a backend that cannot run, `BackendUnavailable`); each one's role and
doors in [`architecture.md`](?doc=architecture.md) § 3.

The construction surfaces are in [`engines/builders.md`](?doc=engines/builders.md).

**Assessment: clean, with two consistency nits.** Every builder returns a
`molbuilder.Structure`; none persists to the workspace (backends only write
scratch files into a `TemporaryDirectory` to feed an external tool). Build-time
chemistry (H-addition, phosphate protonation, the backbone self-check,
duplex clash relief) lives inline **by design** — it is structure *cleanup*,
not the scientific *gate*; what a build finds is said by the one check after it
(`validation.builders.check_built`, through the build door `builders.build`), and `modify.py` documents the boundary (it defers
zero-offset enforcement to `validate_geometry`). The nits, all minor:

1. **Non-uniform external-tool gating.** Four tools, four idioms: `_threedna` (a
   bespoke filesystem detection chain), `_amber` (defers to `diagnostics` +
   `envs.run_tool`), `_rdkit` (`importlib.util.find_spec`), OpenBabel-in-`smiles`
   (inline `try/import`). Only `_amber` reaches into the execution/env layer,
   and only for external-process routing — not `jobset` / `runwrap`.
2. **One return-type wart.** `smiles.build_from_smiles(…, return_backend=True)`
   returns an ad-hoc `(Structure, str)` tuple instead of a bare `Structure`.

---

## 4. Scientific validation — the concern that had real gaps

**Job:** answer "is this job scientifically defensible before we emit it?" —
chemistry (spin/charge parity, open-shell/metal), pseudopotential coverage,
engine-keyword sanity (k-grid, cutoff, basis, boundary conditions). The intended
contract ([`science/validation.md`](?doc=science/validation.md),
[`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md)):
**one shared chemistry analyzer**, and **one `validate()` pass per engine** that
a surface calls once.

### What is unified (was already good, still good)

The chemistry invariant — the charge and spin a calculation carries, the place
silent errors hide — is genuinely single-sourced: one class,
`electronic_state.electronic_state`, decides it from the structure's facts
(`chemistry.analyze_structure`, engine-agnostic) for the form, the checks and
every deck; its findings are one family, `validation/chemistry.py::check_electronic_state`,
asked once by `validate()` for every engine and kind
([`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md) § 2a).
`pseudos.check_coverage` is the single pseudopotential owner (C1–C6). No engine
reimplements the chemistry.

### One pass for every engine and kind

- **One `validate()` for every engine and kind.** A surface calls
  `validate(struct, cfg, calculation=…)` once. A kind's science is its
  record's `validator` in the kind table: every transport stage resolves a
  `SiestaConfig` and passes the SIESTA validator and the transport kind's
  `validate_transport_kind` in that one call; a vibration's science is
  `validate_vibration_kind`.
- **One grid-level check, shared by both PySCF sites.**
  `validation.pyscf.check_dft_grid_level(cfg, context=…)`, called by the
  optimization's check and the vibration's render gate; the message is
  context-selected (opt forces vs Hessian frequencies).

**The render gate is the science alone.** The vibration deck's gate is
`validation/spectra.py::spectra_render_checks` (grid, amplitude, the held
atoms; the charge and spin are the electronic state's family), run by the render path and by `validate()` through the
kind's own step (`validation/spectra.validate_vibration_kind`, the kind
table's `validator`).

---

## 5. Workflow / execution

**Job:** run a set of related jobs on any target — stage laddering, scheduling,
env dispatch, launcher emission, checkpointing, benchmarking. A calculation
that builds on a finished run **cites** it, and `prep` composes from the
citation.
The design intent ([`execution/job-system.md`](?doc=execution/job-system.md)):
**everything after the *producer* is engine-agnostic** — the core never parses a
`.fdf`, and sees only opaque script filenames.

| Module | Engine knowledge? |
|---|---|
| `jobset/` (`model` / `materialize` / `prep` / `plan` / `submit` / `summarize` / `agreement` / `ledger` / `_cli`) | **none** (correct) |
| `jobset/runstatus.py` | none — derives from the engines' `warm-files.toml` ([`job-contracts.md`](?doc=execution/job-contracts.md) § 4.2a) |
| `bench/` | none of its own — its result reader, `bench/result.py`, reads a run through `parse/` |
| `runwrap.py` | none of its own — every block is the engine record's (`engine_table`) |
| `runtime_config.py` | — (see W3) |
| `diagnostics.py` | env-category tables (config, fine) |
| `envs/` | — (clean) |
| `checkpoint.py` | engine glob tables, *parameterized* (fine) |
| `monitor.py` | siesta `.out` markers (by design — bare-env) |

Each one's role and doors: [`architecture.md`](?doc=architecture.md) § 3.

**Assessment: the core is exemplary; the edges couple to a specific engine.**
The `jobset/` core is a model of the separation — pure engine-agnostic verbs, no
data / science / construction reach-ins, all engine knowledge held by producers.
The coupling smells live at the edges. These are **known seams, not load-bearing
bugs** — the backend works and the layering holds. They are deferred boundary
debt (the difference between "separated in practice" and "separated by contract,
uniformly"), catalogued here so a future refactor knows where the seams are:

| # | Seam | Where |
|---|---|---|
| W3 | `runtime_config` reads the web server's sections (`auth`, `tls`, `rate_limit`, `admin`) beside the calculations' (`launch`, `envs`, `env_init`, `checkpoint`, `paths`) — two concerns in one reader | `runtime_config.py` |
| W5 | **A module misfiled under "workflow."** `script_emit.py` is really a **data** serializer (it reaches into `sidecars` and `structure`), not an execution verb — this doc files it under § 2 for that reason. | `script_emit.py` |

The run script names no engine (`engine_table`); the warm-file table is the
engines' `warm-files.toml`; transport is its own kind through the ordinary
verbs.

A scheduler is a kind: a block in `scheduler/kinds.toml` and its readers
([`execution/scheduler.md`](?doc=execution/scheduler.md) § 6a). The job's own
values in `jobset/model.py::Resources` (`mpi_np`, `time`, `mem`, `gres`,
`domain`) are spelled as SLURM reads them — a time limit `D-HH:MM:SS`, memory
`120G`, a GPU ask `gpu:N` whose count the header takes — the one seam a kind
that reads another spelling would meet.

---

## 6. The cross-concern pipeline

The concerns compose into one flow. The arrows are the **only** sanctioned
inter-concern calls, and each carries a core type:

```mermaid
flowchart LR
  subgraph C["CONSTRUCTION"]
    B["build_peptide / dna /<br/>smiles / name / modify"]
  end
  subgraph V["VALIDATION"]
    VA["validate(struct, cfg)<br/>→ Issue list"]
  end
  subgraph E["engine emit"]
    EM["spec_for → DeckSpec /<br/>script_emit.render_deck → text"]
  end
  subgraph X["EXECUTION"]
    RUN["jobset prep / submit<br/>runwrap · envs"]
  end
  subgraph D["DATA (read-back)"]
    RB["parse.dirs.job.run_status<br/>→ how the run is doing"]
  end
  B -->|Structure| VA -->|gated Structure+Config| EM -->|input text| RUN -->|runs the job| RB
```

Read it as: **construction** produces a `Structure`; **validation** gates it
against a `Config`; the engine emitter (a construction-adjacent verb) renders the
input text; **execution** runs it; **data management** parses the results back
into `Frame`s and their one run reading, `TrajectoryResult`. **Data management owns the round-trip of every
arrow to and from disk** — `StructureCodec` (`.xyz`+`.json`), the sidecars
(`.molstruct` / `.spectra`), `script_emit` (the reserved blocks),
and `persist` (the `@major` schema check). The `Issue` list is advisory while
editing and enforcing at generation — `report()` is the only hard gate.

---

## 7. Verdict

**Do we need a new logical separation?** No. The four concerns already have
distinct homes, enforced downward by the L1/L2/L3 rule and wired by the four core
types. Data management and structure construction are clean; scientific
validation was the one concern with real gaps and they are now closed (§ 4). What
remains is W3 at the execution edge (§ 5) and a little hygiene (§ 3 nits,
W5) — deferred boundary debt, not
load-bearing bugs. None of it changes the concern *homes*; it makes them
uniform. If any of these are scheduled, they become entries in
[`plans/plan.md`](?doc=plans/plan.md).

---

## 8. Keeping the separation (the boundary contract)

When adding backend code, place it by concern **and** layer:

- **A new builder** returns a `Structure` and nothing else. It may clean up
  chemistry inline; it must not persist, and must not run `validate()`.
- **A new scientific check** goes in `validation/` (or `chemistry.py` if it is an
  irreducible per-structure primitive), registered so a single `validate(cfg)`
  reaches it. Never inline a new `preflight` outside the registry.
- **A new execution verb** stays engine-agnostic if it is post-producer; engine
  knowledge belongs in a *producer* — `prep`, through the engine seam
  (`jobset/engines.engine_seam`, each engine's in its own package). Never parse a
  `.fdf` in the `jobset` core.
- **A new data codec** routes through the `Structure` authority
  (`to_dict` / `from_dict` / `to_wire`) and is read by key through its
  family (`persist.Family`, `persist.by_key`); never hand-list metadata
  fields or hand-roll a schema check.

The import direction is review's (`process/code-audit.md` § 1c (e)). This
document is the concern-level intent above it; keep it in sync when a concern
boundary moves.
