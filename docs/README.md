# molbuilder — documentation

**This is the ONE index.** Every document under `docs/` outside `archive/` is
listed here, one line each, and the archive by its own index's one line. If a
doc is not listed here it does not exist. **That is a review
rule, not a gate.**

> **New here?** Start at
> [`ops/getting-started.md`](?doc=ops/getting-started.md) — from a fresh
> clone to a first calculation: which config files must exist on which
> machine (local, cluster, notifications, sign-in), in what order, each
> step handed to the document that owns it.

> **Working on molbuilder's code?** Read [`design.md`](?doc=design.md) (why
> it is built this way), [`workflow.md`](?doc=workflow.md) (how the parts
> compose), [`architecture.md`](?doc=architecture.md) (which module to reuse;
> the import layers), [`execution/architecture.md`](?doc=execution/architecture.md)
> (who owns each decision), then
> [`process/conventions.md`](?doc=process/conventions.md),
> [`process/testing.md`](?doc=process/testing.md) and
> [`process/code-audit.md`](?doc=process/code-audit.md).

## Words this repository uses in a specific way

The project's word index: one row per word a reader meets across chapters,
its meaning in one line, and the ONE section that defines it. The index
defines nothing beyond that line, so it cannot drift from the sections it
points to. Science terms (SCF, k-points, NEGF, ZPE, …) are the science
glossary, [`science/overview.md`](?doc=science/overview.md) § 8. A chapter's
own word list keeps only words used in that chapter and opens by pointing
here.

**Floor and layer are two different axes.** A *floor* says which role owns a
decision; a *layer* says which module may import which. They overlap without
matching: `jobset` is one layer (`L2`) and spans floors 1 and 3–7. And a
*route* such as `prep` is neither: it is the order things happen in, crossing
floors.

| word | what it means here | defined in |
|---|---|---|
| **floor** (1–7) | which role owns a decision, from 1 (names and plain facts) to 7 (surfaces); a floor may call down and return up, never reach across. Kept by review, not a test | [`execution/architecture.md`](?doc=execution/architecture.md) § 1; each floor and its modules § 2.1, the row a module docstring's *Floor N* names |
| **layer** (`L1`–`L3`) | import depth — which module may `import` which | [`execution/architecture.md`](?doc=execution/architecture.md) § 1; the module index an import is reviewed against, [`architecture.md`](?doc=architecture.md) § 3 |
| **version floor** | the oldest layout of a result or data file a reader still reads (`persist.FLOOR`); a file written before it is not read. Always said with *version*: it is not the *floor* above | [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b |
| **door** | the one function a fact is read or written through; no other code reads or writes it | [`execution/architecture.md`](?doc=execution/architecture.md) § 3.2 |
| **calculation** · **task** | one folder, described once and asked to run by its job request; *task* is the calculation as the verbs name it (`jobset prep task`) | [`execution/job-system.md`](?doc=execution/job-system.md), *The words* |
| **stage** | one step of a calculation's ladder (`coarse`, `relax`, `device`), named in the description | [`execution/job-system.md`](?doc=execution/job-system.md), *The words* |
| **group** | the stages one number names in the job request, prepared and launched together as one job | [`execution/job-system.md`](?doc=execution/job-system.md), *The words* |
| **run** | one launch of a stage, a folder of its own (`run-0`, `run-1`); to continue is to launch again | [`execution/job-system.md`](?doc=execution/job-system.md), *The words* |
| **run of points** · **point** | one run whose work is several engine runs, each a point in its own folder | [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1 |
| **monitor plugin** | a function the configuration names to run when something happens to a run: it keeps the run's results and summary current, and never decides anything about the calculation | [`execution/monitor-plugins.md`](?doc=execution/monitor-plugins.md) § 3, § 4 |
| **run's summary** | the file, added to and never rewritten, that holds the facts of a run's result and what could not be read; a view reads it beside the run's index, which says how each point stands | [`execution/monitor-plugins.md`](?doc=execution/monitor-plugins.md) § 5 |
| **warm** · **cold** | a run that starts from the restart files an earlier run left, or from the deck alone | [`execution/job-system.md`](?doc=execution/job-system.md), *The words* |
| **restart files** | the files a continuing run takes (density, geometry, optimiser history), per engine; `warm-files.toml` lists them | [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 4.2; the list, § 4.2a |
| **saved state** · **checkpoint** | a saved copy of the whole calculation folder (`molbuilder checkpoint`); *prep's checkpoint N* is something else, a numbered row of the prep protocol | [`execution/checkpointing.md`](?doc=execution/checkpointing.md); prep's checkpoints, [`execution/job-system.md`](?doc=execution/job-system.md) § 5.0 |
| **run script** | the shell script prep writes for a stage and the compute node runs (`.run.sh`); the code's older name, *wrapper*, survives in `runwrap` | [`execution/job-system.md`](?doc=execution/job-system.md), *The words* |
| **bundle** | a zip app that travels beside a job (`mb_monitor.pyz`, `mb_vibration.pyz`, `mb_pyscf.pyz`) — never a calculation folder, though the CLI flag is `--bundle` | [`execution/architecture.md`](?doc=execution/architecture.md) § 3.3, *What ships beside a job* |
| **catalogue** | the master list of every setting molbuilder knows, for every engine, with its type, range, unit, default and help | [`workflow.md`](?doc=workflow.md) § 2 |
| **template** | one calculation's copy of the catalogue, narrowed to its engine, with the answers filled in | [`workflow.md`](?doc=workflow.md) § 2 |
| **description** | what a calculation computes: the template + `task.json`, citing its structure pair | [`workflow.md`](?doc=workflow.md) § 2 |
| **job request** | how and where a calculation runs, `job-request.json` beside the description; nothing in one is read as the other | [`workflow.md`](?doc=workflow.md) § 2 |
| **deck** | the engine's own input file (`.fdf`, `.py`) | [`workflow.md`](?doc=workflow.md) § 2 |
| **deck writer** | the code that writes a stage's deck; *prep* is the act | [`execution/script-preparation.md`](?doc=execution/script-preparation.md) § 4 |
| **queue** | where a queued job goes on a machine; `domain` is only the key's name | [`execution/scheduler.md`](?doc=execution/scheduler.md) § 4 |
| **held atoms** | the atoms a calculation keeps still; the two labels that hold them are `frozen_atoms` and `frozen_for_spectrum` (the Spectrum tab's *Frozen atoms*) | the rule, [`engines/overview.md`](?doc=engines/overview.md) § 3; the labels, [`model/structure-annotations.md`](?doc=model/structure-annotations.md) § 2 |
| **structure pair** | a structure's `.xyz` and its `.molstruct.json` (the *sidecar*), written and read together | [`model/structure-molstruct.md`](?doc=model/structure-molstruct.md) § 5 |
| **index** · **number** | an atom's index counts from 0 (code, files, messages); its number counts from 1 (what a page shows) | [`model/atom-index.md`](?doc=model/atom-index.md) § 1 |
| **user order** · **engine order** | the atoms in the order the person's file lists them, and in the sorted copy an engine runs | [`model/atom-index.md`](?doc=model/atom-index.md) § 4.1 |
| **label** · **run id** | the name you typed, normalised — the stem of every file beside the deck — and the id `<label>_<formula>` in `task.json`'s `run` block | [`execution/run-identity.md`](?doc=execution/run-identity.md) § 2.0a |
| **hand-over** | two, each named with its owner: a tab's hand-over of its work to Task setup (`task.1st.json`), and a run's hand-over, the files it copies from other runs (`materialize.HandOver`) | a tab's, [`web/handover-procedure.md`](?doc=web/handover-procedure.md); a run's, [`execution/job-system.md`](?doc=execution/job-system.md) § 5.4 |
| **take-over** | a point copied whole from another run (`materialize.take_over`) — no hand-over | [`execution/job-system.md`](?doc=execution/job-system.md) § 5.4 |
| **live preflight** · **description's preflight** | the checks while a tab is edited (gate ①), and the checks every describe runs on a description before it is written (gate ③) | [`workflow.md`](?doc=workflow.md) § 9 |
| **cell gate** | the box checked when a tab hands its work to Task setup (gate ②): a refusal writes nothing, a notice asks to be read | [`web/handover-procedure.md`](?doc=web/handover-procedure.md) § 2.1 |
| **settings gate** | the settings check at prep (gate ④), enforcing where editing only advised | [`science/overview.md`](?doc=science/overview.md) § 3 |
| **folder answer** | where a run's state is read back for a folder (`runs.folder_answer`) | [`model/parse.md`](?doc=model/parse.md) § 5 |
| **completeness** | what a run's result is fit for — one word beside its state, asked before the result is read | [`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2, *What a run's result is fit for* |
| **the Raman across the stages** | a SIESTA vibration's Raman read across its stages, each mode's strength from the stage with the finest cutoff that computed it; *merged* names only the one column the Results tab composes | [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 4, item 5 |
| **mirrored pairs** | snapshots of the molecule drawn in ± pairs, each followed by its mirror (`antithetic=True`) | [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 3.3 |
| ***record*** | always with its noun, never bare — the kinds below | each row's section |
| · **machine record** | a machine's `environment.json`: what it offers | [`configuration.md`](?doc=configuration.md) § 5 |
| · **launch record** | a run's `run.json`: that it was launched, and how; later, once found, how it ended | [`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.6.3 |
| · **folder record** | a directory's `calcdir.json`: where it sits | [`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.4a |
| · **run record** | what ran, with what, and how it went, read from a finished run | [`model/parse.md`](?doc=model/parse.md) § 5d |
| · **relaxation record** | what an optimization run says about its final geometry | [`model/parse.md`](?doc=model/parse.md) § 5b.1 |
| · **vibration record** | every per-mode quantity of a vibration, from the `vibration` module | [`engines/vibration-record.md`](?doc=engines/vibration-record.md) |
| · **engine record** | an engine's row of the engine table (`data/engine_table.toml`): what molbuilder knows of that engine — its config class, its validator, its seam | [`execution/architecture.md`](?doc=execution/architecture.md) § 3.3 |
| · **order record** | the permutation between the user order and an engine's sorted copy | [`model/atom-index.md`](?doc=model/atom-index.md) § 4.1 |
| · **composition record** | when a transport prep composes its stages again, and when it refuses | [`engines/transport.md`](?doc=engines/transport.md) § 1.1, *The composition record* |
| · **transport record** | a transport calculation's collected results (`record.collect_record`), from which its report is composed | [`engines/transport-results.md`](?doc=engines/transport-results.md) § 3 |
| · **the ledger** | the calculation's `jobset-decisions.log`: every refusal, question, answer and what each prep and launch found | [`execution/job-system.md`](?doc=execution/job-system.md), *The words* |

## Structure — domains, not document kinds

Documents are grouped by **domain** (the subsystem a reader works on), not
by kind of contract. Kind is expressed in the filename suffix and the
header, inside the domain.

| Folder | Domain |
|---|---|
| *(root)* | The spine: this index, [`design.md`](?doc=design.md) (mission · principles · decisions), [`architecture.md`](?doc=architecture.md) (the reuse map: task → tool, the backend by layer and by concern), [`workflow.md`](?doc=workflow.md) (how the parts compose), [`configuration.md`](?doc=configuration.md) (who writes which configuration file, and where). **The one plan is [`plans/plan.md`](?doc=plans/plan.md)** — rule R3 |
| `model/` | The data model (its core types L1; the parse stack and sidecars L2, [`architecture.md`](?doc=architecture.md) § 3): Structure, periodicity, annotations and region labels, the structure files and their load and save, sidecars, chemistry, the parse stack, the results data files, the atom-index convention |
| `science/` | Scientific correctness: validation machinery, chemistry correctness, pseudopotential standards, the junction cell, and the science behind the vibration — normal modes, vibrational averaging, the optical response, a relaxed geometry carried into a vibration — with the reference articles it rests on (`science/refs/`) |
| `engines/` | Each engine's deck writer (SIESTA, PySCF), the structure builders, the calculation kinds (vibration and its frames, transport/TranSIESTA) and the guides to reading each kind's results in Python, **and the cross-engine contracts**: tier values, what a stage is, and the template every engine's parameters travel in |
| `execution/` | Running calculations: the jobset protocol (describe, prep, launch, status), the job request, the folder on disk and the file formats, the run script at run time, runs of points, reports, saved history, the scheduler and GPUs, the benchmark — routed by [`execution/overview.md`](?doc=execution/overview.md) |
| `web/` | The whole front end: the tabs, the viewers (MolView, VibrationView, the spectrum chart), the workspace, the projects sidebar, the Results tab and its viewers, the forms, the UI and stylesheet contract, the web API |
| `ops/` | First steps, installing, the environment machinery, serving the app, who may do what |
| `process/` | How we work: code conventions and versioning, test strategy, audit playbook, CLI conventions, package layout, screenshots, the changelog |
| `plans/` | **One file: [`plans/plan.md`](?doc=plans/plan.md)** *(user: "We don't need ten plan files scattered")*; R3 names it |
| `archive/` | History, date-prefixed. **Not a source of truth.** |

## The rules

- **R1 — one index, never lagging.** Every non-archive doc has exactly one
  line here, added **in the same commit** that adds, moves, merges, or
  archives the doc. The master index is updated at EVERY step — it is never
  allowed to drift from the tree, and review looks for unindexed and dangling
  entries (an index kept as a separate chore rots).
- **R2 — provenance header.** Every doc starts with a header block naming
  its **Role** (`contract` | `guide` | `overview` | `plan` | `process` |
  `science reference` | `investigation` | `audit report` | `reference` |
  `record` | `index` — a
  doc may carry two, e.g. `guide and contract`; `reference` is a **snapshot
  of an external fact** like a
  facility's topology: consulted, never binding, no number from it
  hard-coded; `science reference` is the reasoning and measurements behind a method,
  binding where a contract cites it; `investigation` is a dated question
  answered against the code, and `audit report` a dated systematic review), its
  **Domain** (folder), and its **Companions** (linked related docs). A
  contract is the sole source of truth for its surface; a guide explains it
  in plain language and never contradicts it. A page that summarizes other
  contracts defers to each on that contract's own rules; on what the summary
  itself owns (its § 0 table), the summary wins — `workflow.md` on how the
  parts compose, `configuration.md` on who writes which file and where.
- **R3 — contracts don't hold plans, and there is exactly one plan.** Durable
  decisions stay in contracts; every open item lives in
  [`plans/plan.md`](?doc=plans/plan.md) and nowhere else.
  **A contract states the rule and points at the plan for status** — one
  pointer, and it names [`plans/plan.md`](?doc=plans/plan.md), never the
  archive.
- **R4 — one archive.** Superseded content moves to `archive/` with a
  `YYYY-MM-DD-` prefix; the archive README says what superseded it.
- **R5 — names carry the vocabulary.** File names use the system's canonical
  terms (the shared JSON vocabulary lives in
  [`model/structure.md`](?doc=model/structure.md) § 2.2 for a structure's
  metadata, in [`model/atom-index.md`](?doc=model/atom-index.md) § 5.1 for the atom
  index fields every file holding atoms states, and in
  [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6 for the rest) and must not collide
  across meanings — e.g. a calculation folder is a *calculation*, never a
  "bundle", though the CLI still addresses it as `--bundle`
  ([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.0). **Sub-documents share the master's filename as a prefix**, so
  the hierarchy is visible in the name itself: a master `structure.md` has subs
  `structure-periodicity.md`, `structure-annotations.md`, … (a filename prefix,
  not a subdirectory — the name alone shows the parent).
- **R6 — born here.** New documents are created in this structure only. (The
  legacy tree that predated it is archived under `archive/old_docs/`; the
  2026-07 migration that got us here is closed — see
  [`archive/MIGRATION.md`](?doc=archive/MIGRATION.md).)
- **R7 — internal links use the document-module convention.** The Documents
  tab serves docs through the module (`/documents?doc=<path>`), **never** as a
  raw `.md` path — a raw relative `.md` href 404s in the rendered view. So a
  link between docs points its target at `?doc=` followed by the
  docs-root-relative path — e.g. [`model/structure.md`](?doc=model/structure.md).
  Index links follow the same form.
  **The label is the path the link opens** — the docs-root-relative path in
  code type, a section number after the link, never inside it:
  [`execution/job-system.md`](?doc=execution/job-system.md) § 5.0. Two chapters
  may share a file name (`architecture.md`, `overview.md`), so a label without
  its folder can name another chapter than the one it opens. A chapter named
  as a pointer is a link, not a path in code type.
  The link form stands on review like the rest of this page.
  **No `#` heading-anchor links.** For a same-doc section pointer use plain
  text ("see § 8"), not `[…](#…)`.

### The doc rule — still the point of all of this

> Tests must be derivable from the spec without reading the implementation.
> Code reviews must verify code matches spec, not code matches reviewer's
> expectations.

## Editorial rules — how documents are written and merged

These bind every write to this tree.

- **E1 — structure first, never just append.** Before merging or updating
  a document, map the overall structure — its topics, its table of
  contents, and its siblings' — and reorganize so the information sits
  logically. Adding a new section onto old scaffolding because it is easy
  is exactly how the previous tree rotted. A merge is a re-architecting of
  the combined content, not a concatenation.
- **E2 — Mermaid diagrams wherever they explain.** Data structures
  (`classDiagram`), dependencies and workflows (`flowchart`), API designs,
  protocol sequences (`sequenceDiagram`) — if a picture explains it, the
  picture is required, and it is Mermaid (renders in the Documents tab).
  ASCII diagrams are converted when a doc is touched.
- **E3 — plain language, full rigor.** Translate jargon into simple
  language with concrete scenarios ("when you click X, Y happens") — but
  lose NOTHING: every constraint, number, edge case, and decision
  rationale survives the translation. Simplify the words, never the
  content. A coined shorthand may only be used after the sentence that
  defines it.
- **E4 — scientific content is evidence-based, and enriched.** Where a doc
  makes a scientific argument (defaults, validation thresholds, method
  choices), the physical/chemical foundation and the reference trail are
  respected — preserved on merge, and ENRICHED where thin: state the basis,
  cite the method/literature, keep defensible defaults *with their
  justification*. A scientific claim without its foundation is drift
  waiting to happen.
- **E5 — organize by the reader's surface, with worked examples.** When a
  doc (especially a merge) serves both the **Python/CLI backend** and the
  **JS/user frontend**, organize its body by those surfaces so each
  developer lands directly in their part — a clearly-labelled backend
  section (the dataclass/codec/CLI use) and a frontend section (the JS
  module / UI use), rather than one undifferentiated contract. Give each
  surface **runnable example code** (a Python snippet, a JS snippet, a CLI
  line — real, not pseudocode) and a **diagram** (E2) of how the two sides
  exchange data across the wire. The test of a good doc here is that a
  backend dev and a frontend dev each find "how do I use this, with an
  example" in under a minute. (Single-surface docs keep their natural
  structure — this binds the two-surface ones.)
- **E6 — the rule first, its history in one line, never as a story**
  *(user, 2026-08-28: key information has to come out — keywords, a
  diagram, an example; reading a record to find a rule is tiring)*. The
  *why chosen* survives; the narration of how it was found moves to the
  audit or the archive if it is longer than a sentence. Scientific
  validation is the exception: its reasoning IS the content and keeps full
  depth.
- **E7 — a command is spelled `molbuilder <verb>`**, in every document: the
  command `bootstrap` puts in `~/.local/bin`, which runs molbuilder on the
  host env's own Python, in any folder, nothing activated
  ([`ops/installation.md`](?doc=ops/installation.md) § 4).

## Reorganization protocol (any doc move or merge)

Moving or merging a doc is a **review gate**, not a file move. The editorial
rules above apply to every step in full:

1. Read it against the current code — fix drift or archive it.
2. Map the structure first (E1): this doc's TOC + its target-domain
   siblings'; decide the merged/reorganized shape before writing.
3. Merge overlaps with sibling docs instead of carrying duplicates.
4. Extract any plan/status content into [`plans/plan.md`](?doc=plans/plan.md) (R3).
5. Rewrite where needed: plain language (E3), Mermaid diagrams where they
   explain (E2), scientific foundations preserved + enriched (E4).
6. Add the provenance header (R2) and the index line here (R1) — same
   commit, always.
7. Repoint inbound references — other docs, code comments, tests — to the
   new path in the **same commit** (grep-verified, per file; no blind
   rewrite). **Nothing enforces this, by choice**: a test that asserts the
   repository's shape rather than a result is not kept. So grep-verify a move
   in the same commit.

## Index

*(bottom-up by domain)* — one row per document. **Where a thing lives** — a
route, a module, a file a calculation writes, a constant or a citation — is
answered by the four indexes of the Documents tab's **Indexes** folder, built
from the code each time one is read ([`web/tabs.md`](?doc=web/tabs.md) § 5.6).

| Doc | Role | Owns |
|---|---|---|
| [`README.md`](?doc=README.md) | index | This index: the two reading paths in (a user's, a developer's), the project's word index, the folder layout, the rules every document follows, how documents are written and moved, and one row per document. |
| [`workflow.md`](?doc=workflow.md) | contract | How the parts fit together: the words for the parts it composes, who reads and writes each file, step order, where answers enter, the whole road and its validation gates. |
| [`configuration.md`](?doc=configuration.md) | contract | Which files are configuration, who writes each and how, where each is looked for and which one wins, what a first install seeds, every `molbuilder.json` key, the machine record and where each machine fact comes from, and the two keys that say whether a proxy is in front (§ 8). |
| [`design.md`](?doc=design.md) | overview | The mission, the stance toward the person, the architecture in brief, who may do what on the shared server, the load-bearing principles, refused anti-patterns, the durable decisions and the process rules. |
| [`architecture.md`](?doc=architecture.md) | contract | The reuse map: which existing tool serves each task, every subsystem by import layer — the L1 index an import is reviewed against — and the same backend by concern: the four core types, what each part does, which execution module knows an engine, and where new code goes; each pointing to its owning document. |
| [`model/overview.md`](?doc=model/overview.md) | overview | Start-here map of the model documents — what each covers and when to open it — and where the shared vocabulary lives. |
| [`model/atom-index.md`](?doc=model/atom-index.md) | contract | How atoms and frames are counted and ordered: an index from 0 in code, files and messages (a frame's number from 1 in messages), a number from 1 on the display, an engine's own numbering; the sorted copy an engine runs and its order record; the invariants I1–I9 and the one API across the orders; the atom index map every file holding atoms states (F1–F7). |
| [`model/structure.md`](?doc=model/structure.md) | contract | The `Structure` object: how it is serialized and sent, geometry files, the load and save doors on the server, and a map of the browser's (their behaviour is [`web/projects.md`](?doc=web/projects.md) § 3). |
| [`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) | contract | Per-axis box behaviour: the cell, where atoms sit in it, each axis's kind, vacuum padding, the one placement rule every engine follows (§ 6.0), the rules every change to the box keeps (§ 6.1), and how the box is made and what is said about it. |
| [`model/structure-annotations.md`](?doc=model/structure-annotations.md) | contract | Per-atom labels and values: the channel model, how they are saved, how they become engine input, which labels mean electrodes, and the two held labels and what they hold. |
| [`model/structure-molstruct.md`](?doc=model/structure-molstruct.md) | contract | The `.molstruct.json` file beside a saved structure: its layout, schema versions, the geometry check on reading, its pairing with the `.xyz`. |
| [`model/chemistry.md`](?doc=model/chemistry.md) | contract | Chemistry helpers on a `Structure`: the phosphate charge rule, protonation, adding hydrogens, species labels and order, clash relief, and the dipole. |
| [`model/datafiles.md`](?doc=model/datafiles.md) | contract | The framework for every NetCDF results file: self-describing values, one name per axis, units and what a number and a count are (`units.finite_number`, `whole_number`, and how a refusal quotes a value, `given_words`; § 2c), writing, reading, tables, exports and a chart's drawn data, and the catalogue of every name held. |
| [`model/parse.md`](?doc=model/parse.md) | contract | Reading output files into typed results: parser base class, result types, registry, time fields that name their clock, how a run ended, the folder answer (§ 5), a run's record, the `effective-parameters` block (§ 5d.3a), the readers of TBtrans's, `.EPSIMG` and `.EIG` files, adding a parser. |
| [`science/overview.md`](?doc=science/overview.md) | overview | The science domain's start-here map, when a validation finding blocks and what may be an error (§ 3), the catalogue of checks the validation pass runs with each one's severity (§ 4), and the science glossary (§ 8). |
| [`science/validation.md`](?doc=science/validation.md) | contract | The validation machinery: a structure's chemistry facts (§ 2), its one electronic state (§ 3), the checks, deck writers and card that read them (§ 4), the delivery contract every finding keeps (§ 4.1), how a new engine is joined (§ 6) and where each validator lives (§ 7); what each check judges, and at which severity, is [`science/overview.md`](?doc=science/overview.md) § 4. |
| [`science/normal-modes.md`](?doc=science/normal-modes.md) | contract | How many of a vibrational calculation's numbers are vibrations when atoms are held, how the rest are removed, a band's strength, the two engines against the partial-Hessian protocol, the acceptance test a run must pass, and BDT worked free and held. |
| [`science/refs/README.md`](?doc=science/refs/README.md) | index | The reference articles held behind the normal-modes contract, those not held, and what each claim rests on. |
| [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) | science reference | Averaging a property over the molecule's vibrations: one mode in each of its states (thermal, n quanta, and states built in steps — and why a coherent drive is not modelled), the whole molecule as independent modes, the frames that compute the average — a mode's own Gauss rule or random snapshots — and its assumptions. |
| [`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md) | science reference | The method for a SIESTA vibration's infrared and Raman response to light along a chosen direction, where each number comes from (§ 0.3), its checks and assumptions, what it costs, and the seventeen claims the chapters make about the Raman numbers on both engines (claim 1–17, § 8a), each with what it rests on. |
| [`science/relaxation-to-spectrum.md`](?doc=science/relaxation-to-spectrum.md) | science reference | A relaxed junction's geometry carried unmoved into a vibration that holds more atoms, under the same or cheaper settings, and on into frames and transport: what holding saves, the force other settings leave and what it does, which k-point settings are the model, and the choices for a geometry that must not move. |
| [`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md) | contract | Where a calculation's chemistry can go wrong, the charge-and-spin science, the one cross-engine rule (§ 2.4), the electronic state's contract (§ 2a, ES1–ES10), each species' needs (§ 2b), and the audit checklist (§ 3). |
| [`science/pseudopotentials.md`](?doc=science/pseudopotentials.md) | contract | What molbuilder checks in a set of .psml pseudopotentials, why, at which severity, and what it does not check. |
| [`science/junction-cell.md`](?doc=science/junction-cell.md) | contract | How long a junction's or slab's box must be along z, which fcc metals it supports and their lattice constants, measuring one from your own relaxed bulk (§ 2a–§ 2c), the stacking and registry its boundary must keep, and how the length is set on the Modify card's Cell tab (§ 6). |
| [`engines/siesta.md`](?doc=engines/siesta.md) | contract | The SIESTA .fdf deck writer: its sections, the charge, spin, cell, k-point grid and eigensolver rules, continuing a run (one deck per stage, the restart files a later stage finds, the time limit on the command line), the files beside it, and where the SIESTA manual and source settle a keyword. |
| [`engines/pyscf.md`](?doc=engines/pyscf.md) | contract | The PySCF script writer: its output files, the GPU and its run-time probe, its run rules, one deck per stage, the shared progress-log format, the publication-quality parameter guide, and what to do when an SCF will not converge. |
| [`engines/vibration.md`](?doc=engines/vibration.md) | contract | The vibration calculation on PySCF and SIESTA — the master: what each computes, the road to its result file, its parameters, the result file, invariants, the activity rule (§ 6.6), validation and tests; its SIESTA run, that run's Raman and the vibration record are its three sub-documents below. |
| [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) | contract | A SIESTA vibration's one run of points, call by call: its shape, folders and files, the walk, the one deck writer, a call that does not end normally, a launch again, the records and the monitor, the result, each phase's settings, its tests. |
| [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) | contract | A SIESTA vibration's Raman: the Raman step's two rules, the strength at a laser with its verdict and export, and Raman in steps — the weights per mode, the *Refine Raman* stage, the Raman across the stages and how it is built, owner by owner — with a worked example on the 312-atom junction; its tests. |
| [`engines/vibration-record.md`](?doc=engines/vibration-record.md) | contract | The vibration record — the `vibration` module, what it owns and who calls it: what the file holds and what is a view, every per-mode quantity in one table (§ 3), the probe, the data files and the reader, `postprocess.vibration` and its calls (`with_masses`, `with_set_turned`, `aligned_to`), its validation and its rules. |
| [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) | contract | Frames from the modes — the motion toolkit: a state for each mode, snapshots of the whole molecule, one mode's own frames, and the frame set they are written as; what a calculation over frames reads of it; the carried runs and the example notebook (§ 6.1); the generic tools' rules (§ 9.1). |
| [`engines/reading-results.md`](?doc=engines/reading-results.md) | guide | Reading your results in a script or notebook — every call of the one import, kind by kind, what it reads and where it is shown at length. |
| [`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md) | guide | Reading a finished vibration's results in Python — modes, each mode's mechanics, frames, the bond check, infrared and Raman with the Raman across a calculation's stages (§ 3), thermochemistry, charges, optical calls, the Results tab's files written by a script — with worked examples, and the generic tools beneath them, each call worked (§ 10). |
| [`engines/transport.md`](?doc=engines/transport.md) | contract | The transport calculation: stages derived from one cited junction and when a prep composes them again (§ 1.1, *The composition record*), the k-point grids, the parameter map and directory structure, running it from the command line, electrodes from region labels, the consistency invariants, the deck rules, the baseline; its sub-documents below. |
| [`engines/transport-physics.md`](?doc=engines/transport-physics.md) | guide and contract | The physics of a transport calculation in one page, and a junction worked by hand — every matrix, every file, the same steps run by SIESTA on a hydrogen chain — with the contract of the example notebook that computes it. |
| [`engines/transport-results.md`](?doc=engines/transport-results.md) | contract | A transport calculation's results: a device run's row while it runs, the atoms in the user order, the record and the report composed from it on read, a point's digest, the frame dimension, the data file and its export, the device's charges and `TS.dQ`, and the current as the junction's total. |
| [`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) | contract | A transport calculation that reuses a finished one: what is copied in and what is taken over, describing and extending it, a frame set of the same junction, prep's copy and its manifest, a transmission point's shared energies, what is never copied, its page. |
| [`engines/transport-tab.md`](?doc=engines/transport-tab.md) | contract | The Transport tab, the parameter surface: choosing the citation, the shared panel and the per-stage tabs, a value nobody chose, the decks checked, the markers and their doors, one panel per engine, and the k-point grids as the page shows them. |
| [`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md) | guide | Reading a transport calculation's results in Python — transmission, conductance, I–V, DOS, convergence, atom indices, TBtrans's own file through sisl — with worked examples. |
| [`engines/builders.md`](?doc=engines/builders.md) | contract | Building a 3-D structure from a sequence, SMILES or name: notation, nucleic-acid backends, clash and hydrogen controls, the command line, Python and the web panels. |
| [`engines/tuning.md`](?doc=engines/tuning.md) | contract | What value each convergence and quality setting carries per tier, the shipped ladders, the cross-engine map, restarting, a worked decision for a BDT/Au(111) junction, and their references. |
| [`engines/optimization-postprocessing.md`](?doc=engines/optimization-postprocessing.md) | guide | Reading an optimization's results in Python — finding it, its steps, energies, forces, SCF, final geometry, exported file, atom indices — with worked examples. |
| [`engines/stages.md`](?doc=engines/stages.md) | contract | What a stage is, how its settings resolve, where each field lands, the `task.json` file that describes the stages and the hand-over file `task.1st.json` that precedes it (§ 6.5a), the description's preflight (§ 6.6), and what prep must write. |
| [`engines/template.md`](?doc=engines/template.md) | contract | A calculation's parameter file (the template): its format, each item's fields and owning layer, rendering a deck from it, the chain from the catalogue to the deck traced call by call, and why the design is this shape. |
| [`engines/overview.md`](?doc=engines/overview.md) | overview | The engines map and its shared rules: held atoms and labels, the style every deck is written in (its reserved blocks are [`execution/job-contracts.md`](?doc=execution/job-contracts.md)'s), where each engine checks the GPU (the rules are [`execution/gpu.md`](?doc=execution/gpu.md)'s), what ladders share, adding an engine (the one checklist). |
| [`execution/overview.md`](?doc=execution/overview.md) | overview | The way into the execution chapters: a calculation's steps, each chapter found by question, and every chapter's role. |
| [`execution/project-layout.md`](?doc=execution/project-layout.md) | contract | The calculation folder on disk: its levels, who creates and stamps each folder, a folder's record, a run's record files, how a benchmark nests in its stage, every file's manifest, where the saved history sits, the invariants. |
| [`execution/job-contracts.md`](?doc=execution/job-contracts.md) | contract | Every format molbuilder writes and its name: where a run is started (no `cd`), the file catalogue and name grammar, the projects tree, its topics and its example notebooks' folder, the run script's and the deck's blocks, the restart files (`warm-files.toml`), the persisted-file registry, how a file of another version is read, key by key (§ 6.1b), and every naming rule. |
| [`execution/architecture.md`](?doc=execution/architecture.md) | contract | Who decides what in the execution code: the floors, the objects that travel between them, one door per fact (§ 3.2), the declarations and what ships beside a job (§ 3.3), the four routes, where each launch value is fixed (§ 5.2), the rules A1–A18 (§ 7), and the vocabularies and where one becomes another. |
| [`execution/generator.md`](?doc=execution/generator.md) | contract | The benchmark: a run as a set of one, what bounds a sweep, its grid and trials, choosing the winner, its result file. |
| [`execution/script-preparation.md`](?doc=execution/script-preparation.md) | contract | Prep's steps to a launchable folder and why their order is forced; the questions an engine answers and the one pipeline every deck writer is on; the pipeline log; a worked example for an engine author. |
| [`execution/asu-sol.md`](?doc=execution/asu-sol.md) | reference | A dated snapshot of ASU Sol's published hardware, partitions and QoS, and the Sol examples the design was drawn against. |
| [`execution/checkpointing.md`](?doc=execution/checkpointing.md) | guide and contract | A calculation folder's saved history: the checkpoint commands and panel, when molbuilder saves, the rules a save and restore keep. |
| [`execution/preparing-for-another-machine.md`](?doc=execution/preparing-for-another-machine.md) | guide | Preparing a calculation here for another machine's record, what travels with it, and what to do when that machine changes. |
| [`execution/scheduler.md`](?doc=execution/scheduler.md) | contract | What a machine offers and where a job goes: the queue model, the fit, placement, the header and send line of each scheduler kind, what is read back from a scheduler, and the account's own jobs listed and cancelled for the Jobs tab. |
| [`execution/submission.md`](?doc=execution/submission.md) | contract | The sending rules: what a person sees and is asked before a job goes, and how jobs reach a scheduler. |
| [`execution/gpu.md`](?doc=execution/gpu.md) | contract | How a GPU decision travels: whose question each GPU choice is, every GPU name, the rules, one calculation walked through. |
| [`execution/running-a-job.md`](?doc=execution/running-a-job.md) | contract | What a generated run script does on the node from start to end — the standalone rule, the resources it works out at run time, what reaches it from outside — and how a run's state is read back, and what its result is fit for, its completeness. |
| [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) | contract | One run holding many engine runs: its words, how a point runs and the kind's pick, what a planned point's folder holds, the data that drives it (the kind table, the declaration, the run's index, the folders), its operations, the run's state, when a point reports, the count and the pace, its doors, and adding a new kind. |
| [`execution/monitor-plugins.md`](?doc=execution/monitor-plugins.md) | contract | The work done because something happened to a run: the events, the table of plugins, what a plugin may do, the run's summary and its lock, and what a view reads. |
| [`execution/run-reports.md`](?doc=execution/run-reports.md) | contract | How a running job reports: the monitor beside each run, its events and senders, the channels file, report cards, the listener. |
| [`execution/run-identity.md`](?doc=execution/run-identity.md) | contract | Whether a calculation continues: the label and its normalisation, the run id and what it is tied to, engines' restart groups. |
| [`execution/worked-example.md`](?doc=execution/worked-example.md) | guide | One two-stage calculation walked end to end, from describing it to saving and going back, on a workstation and cluster. |
| [`execution/job-system.md`](?doc=execution/job-system.md) | contract | The jobset protocol: its words (the run script and the ledger among them), groups and their states, the next step, prep's checkpoints in order (§ 5.0), the printed commands, what a stage takes and launching again (§ 5.4), launching here or on a cluster, from the terminal or the Jobs tab, `molbuilder jobs` and the Jobs tab's list and acts, the benchmark verbs, and every refusal. |
| [`execution/job-request.md`](?doc=execution/job-request.md) | contract | job-request.json, how and where a calculation runs: every key, the memory a run needs shown beside the ask, which stages share a job, what may change after launch, when two decks are the same calculation, and how a record of another version is read (§ 8). |
| [`web/molview.md`](?doc=web/molview.md) | contract | The 3D structure viewer every tab embeds: what it holds, its layers and doors, what is picked out and drawn beside it (§ 9.5), how a frame is drawn, worked examples, and its tests. |
| [`web/vibrationview.md`](?doc=web/vibrationview.md) | contract | The normal-mode animator: its one door, how an amplitude and the convention it is read in are carried (the size is chosen on the spectrum page, [`web/spectra.md`](?doc=web/spectra.md) § 4.1), how a mode's rows are spread over the structure with the held atoms drawn still, frame-based playback, and animation export. |
| [`web/spectrumchart.md`](?doc=web/spectrumchart.md) | contract | The spectrum chart: drawing the modes, mirroring the page's selection, turning a click into a mode, and its own stylesheet. |
| [`web/workspace.md`](?doc=web/workspace.md) | contract | Keeping a tab's unsaved work on the server so a reload or Retract brings it back, and what it never does. |
| [`web/projects.md`](?doc=web/projects.md) | contract | The projects sidebar: browsing and picking files, the byte-level file layer, and the one door that opens and saves structures. |
| [`web/presenters.md`](?doc=web/presenters.md) | contract | The Results tab's viewer registry: which viewer opens which file, the contract a viewer meets, and how to add one. |
| [`web/runtime.md`](?doc=web/runtime.md) | contract | How browser modules find each other whatever order they load in, and the catalogue of small helpers every page shares. |
| [`web/notifications.md`](?doc=web/notifications.md) | contract | The app-wide notification bar: its calls, where messages appear, and the one message source built into it. |
| [`web/form-schema.md`](?doc=web/form-schema.md) | contract | How every engine-option form is generated from the parameter catalogue: the field-metadata tags and the rule for adding one, the round trip, the calls, field kinds and grouping, a worked example. |
| [`web/handover-procedure.md`](?doc=web/handover-procedure.md) | contract | How a parameter tab hands its work to Task setup on disk: the steps, what the hand-over file names, the cell gate and the pseudopotential gate. |
| [`web/task-setup.md`](?doc=web/task-setup.md) | contract | The Task setup tab, card by card (a reading map opens it): where it saves, what came over, the stage table, the machine — the queue card (§ 6.1a), the measure and run cards, why the GPU is decided here — the files it writes and the path a value takes to them, saving behind a checkpoint, *Tell me how it is going*, and preparing group by group. |
| [`web/this-machine.md`](?doc=web/this-machine.md) | contract | The This machine tab: the machine's notification channels, its report listener, and how their secrets are kept. |
| [`web/jupyter.md`](?doc=web/jupyter.md) | contract | The JupyterLab tab: reaching it through molbuilder's own port, starting and stopping it, its controls, what it exposes, its env. |
| [`web/web-api.md`](?doc=web/web-api.md) | contract | The server's HTTP routes: the answer envelope and status codes, what may run inside a request, security settings and how a path from the browser is fenced, every route under the chapter that owns it, the long answers in full (§ 5a–§ 5d), and the shapes no module owns. |
| [`web/ui-contract.md`](?doc=web/ui-contract.md) | contract | How every page looks and behaves as one app: stylesheet layers, a sealed module's own sheet, colour tokens, responsive layout, what may be inline, the page busy fence, dialogs, reading a server answer, and the checklist for changing the UI. |
| [`web/results.md`](?doc=web/results.md) | contract | The Results tab: what each kind of folder opens, picking a file and mounting its viewer, a calculation's ladder and every run in it, the transport report's page, every chart's framework — plot box, theme, palette (§ 1.3) — the calculation's and each chart's export, the Run panel and its Load card, the file card, following a live run, the server-load strip. |
| [`web/trajectory.md`](?doc=web/trajectory.md) | contract | The optimization-run viewer: feeding frames to the 3D viewer, what converged means — every test at each level — the convergence plots and targets, run status, live updates, exports. |
| [`web/spectra.md`](?doc=web/spectra.md) | contract | Describing a vibrational calculation and reading its spectrum: the chart and the bar above it, each mode's views, how big a mode is drawn (§ 4.1), a mode's frame set, the standalone tab, the routes, live updates, held atoms travelling with the structure, and where every number comes from. |
| [`web/bench-summary.md`](?doc=web/bench-summary.md) | contract | A benchmark sweep on one page while it runs: the comparison charts, a card per trial, and where each figure comes from. |
| [`web/tabs.md`](?doc=web/tabs.md) | contract | How the tab pages are put together: the tab list and shared shell, the Molbuilder, Structure optimization, Transport and Jobs pages, the Documents reader and its indexes (§ 5.6), the save flow, and the server's check that every label names an atom of the structure. |
| [`web/overview.md`](?doc=web/overview.md) | overview | The web map: the module rules, the layers, every module with its document and conversion status, and where to start. |
| [`ops/getting-started.md`](?doc=ops/getting-started.md) | guide | From a fresh clone to a first calculation: every setup file, which machine, in what order, each step's owning document. |
| [`ops/installation.md`](?doc=ops/installation.md) | guide and contract | Installing molbuilder and its engines: the environment model and the package-manager rules M1–M6 (§ 1a) the code cites by id, the one install command and the Python every env is built on, which backend lives where, building the GPU SIESTA. |
| [`ops/env-framework.md`](?doc=ops/env-framework.md) | contract | The machinery under installation: the environment registry, recipes as data, the install pipeline and its order, audit, repair, the shell shim. |
| [`ops/access-control.md`](?doc=ops/access-control.md) | contract | Who reaches the server and what they may do: each gate and its question, the rules beneath them, what each proxy key trusts (§ 4.2), the known sharp edges, the gates' tests. |
| [`ops/deployment.md`](?doc=ops/deployment.md) | guide | Running the web server: the serve commands and the supervisor, the production shape behind a proxy, turning on sign-in, the rate limiter's settings and admin routes, restarting from the browser, which `molbuilder.json` keys a server uses (each key's rule: [`configuration.md`](?doc=configuration.md) § 4). |
| [`process/package-layout.md`](?doc=process/package-layout.md) | reference | Where everything lives: the repository and package mapped by domain, each area linked to its owning document, the tests' layout, packaging. |
| [`process/conventions.md`](?doc=process/conventions.md) | process | How code is written and invoked: the conventions and what holds each, when the version number moves, the command line's conventions. |
| [`process/changelog.md`](?doc=process/changelog.md) | record | What each version changed in the files molbuilder writes, one dated line per version, newest first. |
| [`process/testing.md`](?doc=process/testing.md) | process | How the project tests itself: tiers and layers, what earns a test, an artifact lint against a source pin, JavaScript and browser tests, the road runs and their named exceptions, the shared test doors, the runner, the commit gate. |
| [`process/code-audit.md`](?doc=process/code-audit.md) | process | How to run a systematic code review: principles, what review carries that tests cannot, the deletion protocol, known traps, checklists, the standing pass that checks diagrams against the code. |
| [`process/screenshots.md`](?doc=process/screenshots.md) | process | The README screenshots: how each image in docs/img is captured, the demo project they share, and when to re-capture. |
| [`plans/plan.md`](?doc=plans/plan.md) | plan | Every open item, said once: where work stands, what runs next in order, the choices only the person can make, what only the person's Sol runs can show, what comes after the finish line, the rules in force, the finish line, and how a release closes. |
| [`archive/README.md`](?doc=archive/README.md) | index | The archive's own index — the one row for everything under `archive/`: what was archived when, and what replaced it. |
