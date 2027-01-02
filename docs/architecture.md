# molbuilder — the reuse map (task → tool)

**Role:** contract
**Domain:** *(root — the spine)*
**Companions:** [`design.md`](?doc=design.md) (mission · principles · decisions — the narrative
sibling); [`README.md`](?doc=README.md) (the doc index + the rules);
[`plans/plan.md`](?doc=plans/plan.md) (open work);
[`process/package-layout.md`](?doc=process/package-layout.md) (where each file
lives); [`process/conventions.md`](?doc=process/conventions.md) (the code
conventions, and the provenance header this map rests on). The L1/L2/L3
layering rule is this chapter's own, § 3.

> **Read this BEFORE building anything.** It is the single map of the major
> infrastructure, modules, and APIs that already exist — so we stop
> reinventing or patching around a tool we already own. It is an **index**:
> each entry gives the role, the layer, the public API entry point, and the
> **authoritative doc** to read for detail. When the linked doc and this
> summary disagree, the linked doc wins — keep this one thin and route to it.
> § 3 reads the modules by import layer; § 3a reads the same modules by the
> job each does, with the four core types that pass between them.

---

## 1. The rule: find it here before you build it

Before writing a new helper, doctor, parser, launcher, config reader, or
persistence format, **find the capability in § 2 (task → tool) or § 3
(subsystem index) and reuse it.** If nothing fits, build the new thing as
**shared infrastructure** — a named module with its own doc and named
adopters — not a local patch. (This is the standing "don't reinvent wheels"
principle; the narrative rationale lives in [`design.md`](?doc=design.md).)

Two habits make the reuse rule work:

- **Read the provenance header first, never judge code dead from a glance.**
  The house style opens each code file with a `MODULE · ROLE · USED-BY`
  header naming who depends on it. It is **advisory today** (no test pins it;
  partial adoption — see [`process/conventions.md`](?doc=process/conventions.md)
  § 2), but it is still the first thing to read: trace the callers before you
  decide a function is removable. A surface glance is not evidence.
- **The two surfaces are the only top layer.** `cli.py` and `web/` (L3) call
  the *same* lower-layer verbs — never a private copy. If you are about to
  hand-roll logic in a blueprint or a CLI command, the verb you want almost
  certainly already exists one layer down. Review keeps this
  ([`process/code-audit.md`](?doc=process/code-audit.md) § 1c (e)); § 3 is organised by that layer.

---

## 2. Task → existing tool (check here first)

| I need to… | Use | Do NOT | Detail |
|---|---|---|---|
| Check an env is present / has the right GPU · CUDA · ELPA codepath | `molbuilder envs {bootstrap,clean,doctor,init-config,install,list,repair,validate}` (`envs/`); `scripts/install-env.sh bootstrap` is the shell shim that hands off to `envs bootstrap` | write a new doctor / checker | [`ops/installation.md`](?doc=ops/installation.md) |
| Read `molbuilder.json` (launch mode · env names · paths · the server's sections) — and a machine's facts (its queues, its activation) from its record | `runtime_config.get_launch_mode` / `get_envs` / `get_paths` / `write_config_scope`; the record through `scheduler.machine_for` (a calculation's own copy alone, `scheduler.record.calculation_environment`), its queues through `scheduler.record.queues_of` | re-parse the JSON yourself | [`configuration.md`](?doc=configuration.md) § 4–5 |
| Emit a run script / `.sbatch` for a job | `runwrap.render_wrappers` / `write_run_wrapper` / `render_sbatch` | hand-write shell / sbatch | [`execution/running-a-job.md`](?doc=execution/running-a-job.md), [`execution/job-system.md`](?doc=execution/job-system.md) |
| Persist a versioned JSON artifact (`molbuilder/<name>@<major>`) | its `persist.Family` beside its schema, read by `persist.read_record` (one object, by key through `by_key`, its keys checked by `check_keys`, its notes said by `said`) / `write_json` (atomic, `written_by()` spread in; into a prep's plan with `plan=`) | hand-roll the schema check, the key reading or the IO | [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b |
| Persist the user's *unsaved* browser edits across tab switches / reload | the **workspace's byte storage** (`lib/workspace/` → `/api/workspace-storage/*`) — format-blind opaque snapshots | auto-save to, or directly bond an edit to, the project `.xyz` / `.json` | [`web/workspace.md`](?doc=web/workspace.md) |
| Save the edited structure to a project file (choose a folder, then a name) | **`projects.molviewFiles.save("project", …)`** → `/api/structure/save` (server writes the `.xyz`+sidecar pair) | a bespoke second file stack | [`web/tabs.md`](?doc=web/tabs.md) § 6 |
| Write ANY structure file or its sidecar to disk — a `.xyz` and its sidecar, the one geometry molbuilder writes (a `.pdb` is read, never written) | **`StructureCodec.write`** / `files` / `source_files` — from the web: the save, the hand-over (every file or none, `describe.publish`); an upload is no such write — the person's files placed as they came, each read where it is read | write its bytes through `/api/files/write`, or write the two halves separately | [`model/structure.md`](?doc=model/structure.md) § 2.4 |
| Change the unit cell · vacuum · axis kinds · the box's origin | **`POST /api/structure/periodicity`** (web; the ONE door, `molview.data.commitPeriodicityOp` client-side) or **`periodicity_gate.apply_edit`** (Python) — the ops `vacuum` · `axis_kind` · `cell` · `box_corner` · `block` | write `cell` / `engine_offset` / `vacuum` / `axis_kind` directly, or compute a box in JS | [`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) § 6.1–6.2 |
| Ask what box a structure actually has (to draw it, or to emit it) | `struct.resolve_cell()` — the box, a computed **view**; `cell.engine_offset(struct)` — where the atoms sit in it (the offset the structure states, else the rule's centring); `cell.to_engine(struct)` — the cell and coordinates every engine is handed; `Structure.to_wire`'s `box_corner` — where a viewer draws it | read raw `cell` / `engine_offset` and assume `(0,0,0)`, or re-derive a bbox yourself | [`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) § 3, § 6.0 |
| Parse an engine `.out` / sidecar into typed data | `parse.parse` / `parse.detect`; `runs.folder_answer` (a folder → what it is and holds, [`model/parse.md`](?doc=model/parse.md) § 5) and `runs.run_of` (the run a file belongs to, [`execution/architecture.md`](?doc=execution/architecture.md) § 3.2); `parse.dirs.job.run_status` (how a run dir is doing); an engine's output lines through its grammar and reading pass ([`model/parse.md`](?doc=model/parse.md) § 4a) | write a bespoke parser, or a second pattern for a line the grammar already reads | [`model/parse.md`](?doc=model/parse.md); decoded-run view → [`execution/running-a-job.md`](?doc=execution/running-a-job.md) |
| Run a *set* of related jobs (stage ladder / sweep) | the `jobset/` framework + `molbuilder describe` and `molbuilder jobset {prep,launch,status,summarize,consolidate,scratch,probe,machines,export}` | reimplement dir isolation / sbatch chaining | [`execution/job-system.md`](?doc=execution/job-system.md) |
| Do something because a run moved on, a point ended or a run ended — write its result, its summary | a monitor plugin: one function and one entry in the kind table's `plugins`; engine files read through the parser module | call it from the run script, a step or a page yourself; open an engine's file in it; write the run's summary from it | [`execution/monitor-plugins.md`](?doc=execution/monitor-plugins.md) |
| Read a calculation — its description, template and plan | `calculation.open(base)` → `Calculation`, opened once per verb and passed whole; each record through its owner's door, which takes the folder (`task.of`, `job_request.of`, `template_file.of`, `JobSet.of`) | join a record's name to a folder, or read `task.json` / `job-set.json` yourself | [`execution/architecture.md`](?doc=execution/architecture.md) § 3.2, rule A16 |
| Know what a **stage** is, and what may vary between two of them | [`engines/stages.md`](?doc=engines/stages.md) — a stage is molbuilder's device, not the engine's; SIESTA has no idea a deck is the second of three | invent a per-tab notion of "stage" | [`engines/stages.md`](?doc=engines/stages.md) |
| Lay out (or read) a whole **calculation directory** | [`execution/project-layout.md`](?doc=execution/project-layout.md) — the one layout (a directory per stage and per run), who writes each level, and what `prep` resolves on the target | compose a stage's or run's folder yourself, or finish a deck on the laptop | [`execution/project-layout.md`](?doc=execution/project-layout.md) |
| Name a calculation, or decide whether a run **continues** | [`execution/run-identity.md`](?doc=execution/run-identity.md) — continuing is what the engine does when it finds warm files keyed by the id it was given | derive an id from anything a run produced | [`execution/run-identity.md`](?doc=execution/run-identity.md) |
| Benchmark GPU/CPU knobs on a target | `molbuilder jobset {prep,launch,summarize} bench <stage>` — benchmarking is `prep` whose parameters are a set; the machine it measures is the record `molbuilder jobset probe` writes | reinvent the sweep / adapters | [`execution/generator.md`](?doc=execution/generator.md), [`execution/job-system.md`](?doc=execution/job-system.md) |
| Snapshot / restore / branch a run dir (with big-binary safety) | `checkpoint.Repo` + `molbuilder checkpoint {init,save,list,tag,restore,config}` — **six verbs, and there is no `branch`** (a fork is what happens when you save from a restored state, [`execution/checkpointing.md`](?doc=execution/checkpointing.md) § 7.1); `checkpoint.save_before(path, what, engine=)`, the one save every act that changes a calculation calls first. An engine's scratch (`warmfiles.is_scratch`, the one answer) is in neither store and a restore removes it; `molbuilder jobset scratch` lists it and empties it from every run not going | shuffle files by hand | [`execution/checkpointing.md`](?doc=execution/checkpointing.md) — § 5 using it, § 7 restoring, § 9 when molbuilder saves; the whole chapter is what the history must guarantee — **read it before changing anything in `checkpoint.py`** |
| See the whole thing done once, end to end, with a real molecule | [`execution/worked-example.md`](?doc=execution/worked-example.md) | infer the workflow from four contracts at once | [`execution/worked-example.md`](?doc=execution/worked-example.md) |
| Build a calculation on a finished run (relax → transport) | **cite it** — `molbuilder describe --slot junction=<path>`: the folder of a finished optimization's run, read through the run door as the Results tab reads it, or a structure pair's `.xyz` recording the optimization (one frame or a frame set) (`compose.classify_citation`, its condition `CITATION_CONDITION`); `prep` composes from the citation (`transport/compose.py`) | copy geometry ad hoc; write a second packer of a run's files for the next calculation | [`engines/transport.md`](?doc=engines/transport.md) § 3.1; [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 5 (the closure) |
| Build a structure (peptide / DNA / RNA / SMILES / name) | `molbuilder {peptide,dna,rna,smiles,name}`, through the one build door `builders.build` (`peptide.py` / `nucleic.py` / `smiles.py` / `pubchem.py` / `builders/backends/`; its findings `validation/builders.py`) | new geometry code | [`engines/builders.md`](?doc=engines/builders.md) |
| Emit a SIESTA / PySCF input | `jobset prep`: the engine describes the deck — `siesta.input.spec_for` · `pyscf.input.spec_for`, from `SiestaConfig` / `PySCFConfig`, return a `script_emit.DeckSpec` — and `script_emit.prepare_deck` validates, renders (`render_deck`), writes and checks it | template strings; **or a CLI verb** — there is no engine verb, no `molbuilder fdf` and no `molbuilder run` ([`process/conventions.md`](?doc=process/conventions.md) § 3).  A deck is rendered by `jobset prep`, on the machine that will run it | [`engines/siesta.md`](?doc=engines/siesta.md) § 1.1 · [`engines/pyscf.md`](?doc=engines/pyscf.md) |
| Carry a calculation's **parameters** from a browser to the machine that runs it | `<label>.template.toml` — one TOML file, every parameter with its value and a `kind` saying which layer owns it | invent a second description file, or finish the deck early | [`engines/template.md`](?doc=engines/template.md) |
| Decide a calculation's charge and spin | `electronic_state.electronic_state` — the one answer for the form, the checks and every deck | reading `cfg.net_charge` / the spin fields raw, a per-engine rule | [`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md) § 2a |
| Validate chemistry / open-shell / pseudos before emit | `validation/` (the one `validate()` pass; `check_electronic_state` for the charge and spin), `chemistry.analyze_structure` (the facts), `pseudos.check_coverage` | ad-hoc checks | [`science/validation.md`](?doc=science/validation.md), [`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md), [`science/pseudopotentials.md`](?doc=science/pseudopotentials.md) |
| Warn the user about something scientific | return an `Issue` from a validator — it reaches the web panel *and* the CLI report | `warnings.warn` (server stderr only — no web user ever sees it) | [`science/validation.md`](?doc=science/validation.md) § 4.1, R5 (a finding never travels as `warnings.warn`) |
| Put a validation finding on screen | **`molbuilder.validationFindings.render(issues, {panel, formScope})`** (`lib/validation-findings.js`) | a per-tab renderer (there were four, each losing findings) | [`science/validation.md`](?doc=science/validation.md) § 4.1, R2 (one client module receives every finding), [`web/ui-contract.md`](?doc=web/ui-contract.md) § 5.1 |
| Send a structure to a validating / emitting endpoint | **`molview.data.exportFile()`** — coordinates + labels + cell, in the server's words, for the frame on screen, in ONE read | a page-local `state.xyz` mirror; a server-side disk re-read; **or a body that repeats the labels and the cell beside the structure** (that is a second read, however fresh) | [`web/molview.md`](?doc=web/molview.md) § 9.3a; [`science/validation.md`](?doc=science/validation.md) § 4.1, F1 (one fact holder, read once) and F2 (the server reads the request body alone) |
| Find which envs exist on this machine, and the env a category runs in | `diagnostics.get_capabilities().env_for_category(...)` — cores and GPUs are not its: they are the machine record's (`jobset probe`, [`configuration.md`](?doc=configuration.md) § 5, M-4) | probe by hand | [`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 2.3 |

---

## 3. Subsystem index (by layer)

**Layer key.** **L1** core types (import nothing above them) · **L2** domain
verbs (may import L1) · **L3** surfaces (cli / web; may import both).
**Which is which is read, never judged:** L1 is exactly the index below; L3
is `cli` and `web`, and `__main__`, the `-m molbuilder` entry, which
calls `cli`; every other module is L2. **The package root**
(`molbuilder/__init__.py`) loads before every module inside it, so it imports
only L1 — `structure` — and re-exports no builder: each caller imports the
builder it uses from its own module, so a core module loads no builder. This is
the load-bearing invariant — it is what stops the registry/abstraction tangle
from growing back — and **review keeps it** ([`process/code-audit.md`](?doc=process/code-audit.md) § 1c (e)),
against the index below, *(user, 2026-09-27: "a static code review problem")*.
What it prevents at run time shows up by itself: an upward import at a module's
top closes a cycle that fails every import of that module, and a file that
ships beside a job and reaches into molbuilder fails there, where molbuilder is
not installed (`tests/test_monitor_watches_a_live_run_e2e.py` runs it). An upward import inside a function loads only when it is called, so
no run shows it: review reads every import, a function's included. No test
reads the package's imports — a scan of the package's own source earns no place
([`process/testing.md`](?doc=process/testing.md) § 3b, *What does NOT earn a
place*). **The proof is a workflow that finishes end to end** *(user,
2026-09-27)*: the road tests that launch real runs through `molbuilder
describe → prep → launch` in each engine's own env and assert the monitor's
closing report — one per engine, `tests/test_siesta_vibration_e2e.py` (SIESTA)
and `tests/test_vibration_e2e.py` (PySCF). The rule is what lets `cli` and `web` share one
API without circular imports (the thin-shell note,
[`process/conventions.md`](?doc=process/conventions.md) § 3).

```mermaid
flowchart TB
  subgraph L3["L3 · surfaces — the only top layer"]
    CLI["cli.py"]
    WEB["web/ (Flask blueprints)"]
  end
  subgraph L2["L2 · domain verbs"]
    ENG["siesta/ · pyscf/ · transport/ · builders/"]
    EXE["jobset/ · bench/ · runwrap · runtime_config · envs/"]
    RW["parse/ · runs · sidecars/ · script_emit · validation/"]
  end
  subgraph L1["L1 · things, and how each is written"]
    GEO["geometry — structure · structure_pair · cell · selection<br/>periodicity_gate · chemistry · electronic_state · residues<br/>engine_atom_index"]
    RES["results — frame · trajectory_log · runtime_info · issues<br/>report_fields"]
    JOB["the job as described — task · job_request · template · template_file · kmesh<br/>calcdirs · config · identity · runfiles · wrapper_log · monitor_log · paths<br/>warmfiles · annotations_fdf · deck_record · atom_permutation · kind_table · engine_table"]
    MACH["the machine — scheduler (records · queues · the fit<br/>· the quantities a job asks for)"]
    INF["infrastructure — persist · config_dir · constants · units<br/>pipeline_log · references · reload_protocol · serve_daemon"]
  end
  L3 -->|calls the same verbs| L2
  L2 -->|reads/writes| L1
```

**The L1 index, grouped by the object each module owns.** This is the one list
of L1 modules — the map an import is reviewed against — so it states no count.
The diagram above draws the same set: a picture that
disagrees with the index is how *"which layer does this go in?"* becomes a
guess.

| the object | modules | what they own |
|---|---|---|
| **geometry** | `structure` · `structure_pair` · `cell` · `selection` · `periodicity_gate` · `chemistry` · `electronic_state` · `residues` · `engine_atom_index` | atoms and positions; **the saved structure pair's refusals** (`structure_pair`, stdlib, travelling with the codec and the structure — [`model/structure-molstruct.md`](?doc=model/structure-molstruct.md) § 4); the cell; an atom selection; chemical facts; **the charge and spin a calculation carries** (`electronic_state` — the config classes import it; [`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md) § 2a); how an atom is numbered for a given engine |
| **results** | `frame` · `trajectory_log` · `runtime_info` · `issues` · `report_fields` | a per-step physics record, the `.molwatch.log` format, the runtime facts a run reports, a validation finding, **what a run's report may carry and which runs can state each field** ([`execution/job-request.md`](?doc=execution/job-request.md) § 3.5 — L1 and stdlib because it travels inside `mb_monitor.pyz` with the monitor, and `task` checks a description against it) |
| **the job as described** | `task` · `job_request` · `template` · `template_file` · `kmesh` · `calcdirs` · `config` · `identity` · `runfiles` · `wrapper_log` · `monitor_log` · `paths` · `warmfiles` · `annotations_fdf` · `deck_record` · `atom_permutation` · `kind_table` · `engine_table` | **what each calculation kind and each engine decides** (`kind_table`, `engine_table`, each reading its data file — [`execution/architecture.md`](?doc=execution/architecture.md) § 3.3); `task.json` and `job-request.json` (`task`, `job_request` — stdlib and L1 at load, [`execution/job-request.md`](?doc=execution/job-request.md) § 7); **every parameter an engine takes, the template format and the one door for a setting's value** (`template`, `template_file` — [`engines/template.md`](?doc=engines/template.md) § 5.4); the k-point grid a kind fixes (`kmesh`); **a directory's own account of where it sits** (`calcdirs`, `calcdir.json` — L1 for `task`'s reason: a calculation root needs no record, its description already says it is one; [`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.4a); the engine-knob dataclasses (`config`); how a run id is written (`identity`); **the run-file name grammar and the catalogue of what molbuilder writes** (`runfiles`); the run script's session log and the monitor's two files — their words and one reader each, which travel beside the job (`wrapper_log`, `monitor_log`); the layout, where every file sits in it, and the search for each name it composes (`paths`, [`execution/project-layout.md`](?doc=execution/project-layout.md) § 4.5); the warm-file rules (`warmfiles`); the fdf annotation strategies (`annotations_fdf`); **the molbuilder blocks a deck carries — their grammar and their one reader** (`deck_record`; `script_emit` writes them — [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 3.1) and **the order record** (`atom_permutation`, [`model/atom-index.md`](?doc=model/atom-index.md) § 3) — these two stdlib (and numpy) and L1 because a job reads them beside itself ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.5) |
| **the machine** | `scheduler` | what a machine offers and what a job may ask of it — records, queues, the fit, placement, emission, and **the quantities a job asks for and every dialect each is written in** (`quantities.py`) |
| **infrastructure** | `persist` · `config_dir` · `constants` · `units` · `pipeline_log` · `references` · `reload_protocol` · `serve_daemon` | versioned documents; the one per-user config directory; **the physical constants**; the words a unit may be written in, molbuilder's units table and **what a number is**, as every door reads one (`units` — [`model/datafiles.md`](?doc=model/datafiles.md) § 2c); the prep pipeline's record; the bibliography; the two constants the supervisor and its child agree on; and the supervisor itself (daemon, pidfile, log roll) with the server's address rules it and the command line share (`is_loopback`, `url_host`) — L1 because it must never import the application it restarts |

> **`constants` sits lower than everything, because it imports nothing at
> all** — which is the point of it. The Bohr radius was written out eight
> times in three different values, and two `.XV` readers using two of them
> gave the same file coordinates 4e-7 apart. A number every layer may reach
> for cannot itself reach anything, or asking for one would drag a
> dependency into the layer that asked.
>
> **`units` sits beside it and imports only it**, and holds the other half:
> the *dialects* — which words an energy, a length or a temperature may be
> written in, and the one door that turns one into a number. Same argument
> `scheduler/quantities.py` makes for a time limit and a memory size, and it
> is a codec on a basic unit for the same reason. It holds molbuilder's own
> **units table** too — each unit molbuilder writes, its spelling at the end
> of a quantity's name and on a page (`UNITS`, `UNIT_IN_NAME`,
> `UNIT_ON_A_PAGE`), and the one reader of the unit a name carries
> (`unit_of_name`), asked by a data file's variables (`ncdata`) and a
> structure's rows (`structure`, [`model/structure.md`](?doc=model/structure.md)
> § 2.2d), both of which travel with it, and by the vibration frame sets'
> vocabulary (`vibration_frames`), each row's unit read from its name
> ([`model/datafiles.md`](?doc=model/datafiles.md) § 2c). And it holds
> **what a number is**, as every door reads one
> ([`model/datafiles.md`](?doc=model/datafiles.md) § 2c): one finite real number (`finite_number` — never a truth
> value, a text, NaN or an infinity), a whole number (`whole_number`), and
> text that spells a finite number (`finite_number_in_text`, what a request
> or a command line carries) — each door refusing in its own words, and
> quoting what it was given one way (`given_words`: a numpy number as the
> plain number it holds). It is
> written without numpy, which it never imports: it travels in the
> monitor's bundle, which carries none.

**The rule these two carry, and it is one rule.** A physical constant has one
home and a unit word has one vocabulary, because the cost of getting either
wrong is paid somewhere else entirely — a wrong factor is invisible in the
result and wrong by a fixed ratio in every number after it.

| | |
|---|---|
| **A value** | lives in `constants`, and is DERIVED from a sibling wherever it can be (`RYDBERG_EV = HARTREE_EV / 2`), so two spellings cannot drift. Where two conventions genuinely differ, the name carries which one — `HARTREE_BOHR_EV_ANGSTROM_ASE`, because the CODATA-derived value is 0.36 ppm away and force numbers must agree with the thresholds drawn over them |
| **A unit word** | lives in `units`, in the table for its quantity. No reader keeps its own word list; that is where a word goes missing, and a missing word is not an error but a number returned in the wrong unit |
| **What a MISSING unit means** | belongs to the reader, because it is a fact about the format: a bare energy in an `.fdf` is Ry, one in a tbtrans contour block is eV. The reader passes its `default=`; passing none means a bare value is refused |
| **An unknown word** | is refused, never passed through |
| **Bare arithmetic** — `x * BOHR_ANGSTROM`, where the unit is fixed and known and no word is being read | fine, and the common case. The rule is about where the NUMBER came from, not about wrapping every multiplication: `units` is for reading a unit WORD out of a file |

**A second spelling is legal in exactly two places, and each has one
answer.** These are mechanisms, not exceptions — the value still comes from
the one home:

* a **generated standalone script**, which runs where molbuilder is not
  installed → *interpolate* the value in from `constants`
  (`siesta/makov_payne.py` is the exemplar: it interpolates
  `HARTREE_EV` and `BOHR_ANGSTROM` in by name);
* the **browser**, which cannot import Python. A value is **served**, table
  or scalar — [`process/code-audit.md`](?doc=process/code-audit.md) § 3.6's
  ruling (*"shipping a periodic table into JavaScript is the same mistake
  with a longer commute"*) — in the reply the page already fetches:
  `web/blueprints/modify.py` serves the lattice parameters, and
  `/api/spectra/load` carries what the spectrum page converts and names
  with (`web/blueprints/spectra.py::_page_constants` — Hartree in eV and in
  kcal/mol, each engine's name, the frame counts the doors offer), so the
  browser holds no copy and nothing needs pinning *(user, 2026-09-27: one
  source per fact)*.

A class a generated script needs is no second spelling either: it travels
beside the script as its own file and imports `constants` like any module
(`MolwatchEmitter`, [`engines/pyscf.md`](?doc=engines/pyscf.md) § 3).

A value enters `constants` **in the same change that routes its call
sites**, or not at all: a second home standing beside an unrouted first one
is the thing this is meant to prevent.

Anywhere else, import it. There is no lint: the rule belongs in the document
that owns the concept, and the drift is caught by reading the diff — this
table is that rule.

Reading the table is how you answer *"where does this new function go?"* —
find the object it acts on, and that is the module. A function that acts on a
duration goes where durations live (`scheduler/quantities.py`), not where it
was first needed; [`design.md`](?doc=design.md) records what it cost the one time that rule was
not applied.

The four core types (`Structure`, `Frame`, `Config`, `Issue`) are the wire
between subsystems. What each part hands the next, and the same backend seen
through the *functional-concern* lens — data · construction · validation ·
execution, and the engines' and kinds' own packages — are § 3a's.

### Execution & scheduling

| Module | L | Role | Public API entry points | Doc |
|---|---|---|---|---|
| `jobset/` | L2 | engine-agnostic **staged execution**: a set of related jobs sharing a package | `prep_task` / `prep_bench` (the prep entries); `plan_launch` → `send_launch` (the one launch entry); `jobset_status` (`jobset/runstatus`); `render_plan`; `JobSet.of` / `write`; CLI `molbuilder jobset {prep,launch,status,summarize,consolidate,scratch,probe,machines,export}` — describing is `molbuilder describe`, outside the group | [`execution/job-system.md`](?doc=execution/job-system.md); each entry's floor, [`execution/architecture.md`](?doc=execution/architecture.md) § 2.1 |
| `bench/` | L2 | a benchmark's result: each trial's point, what it asked against what it ran, the winner, written as `bench-result.json` (read back by no code) | `BenchPoint`, `build_bench_result`, `choose_winner`; the sweep itself is `molbuilder jobset prep bench`, its summary `molbuilder jobset summarize` | [`execution/generator.md`](?doc=execution/generator.md), [`execution/job-system.md`](?doc=execution/job-system.md) |
| `runwrap` | L2 | **run-script** emitter: `.run.sh` + `.sbatch` (env activation, MPI/OMP, memory, GPU pinning), and the bundles that travel beside a job — the monitor's, a SIESTA vibration's Python (`mb_vibration.pyz`, the steps around each call and the plugin that writes the result, [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 3), and the code a PySCF script imports (`mb_pyscf.pyz`, [`engines/pyscf.md`](?doc=engines/pyscf.md) § 3) | `render_wrappers`, `write_run_wrapper`, `render_sbatch`; `BUNDLES` (one row per bundle) and its doors `bundle`, `members`, `build`, `verbs` | [`execution/running-a-job.md`](?doc=execution/running-a-job.md), [`execution/job-system.md`](?doc=execution/job-system.md) |
| `runtime_config` | L2 | reader for `molbuilder.json` (launch / envs / paths / the server's sections) | `get_launch_mode`, `get_envs`, `get_paths`, `write_config_scope` | [`configuration.md`](?doc=configuration.md) § 4 |
| `diagnostics` | L2 | which envs exist, the machine config, where the manager is; env-for-category routing | `get_capabilities().env_for_category(...)` | [`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 2.3 |
| `monitor` | L2 | stdlib-only progress/utilization sampler for every engine, shipped next to each job in one file with the readers it reads through (`mb_monitor.pyz`, `runfiles.MONITOR_BUNDLE`) | `"$_mb_py" -I mb_monitor.pyz …` (on the job's Python, isolated — `BUNDLE_PYTHON_FLAGS`): watch a run; `… ending OUTPUT [--stderr FILE] [QUESTION]` (how it ended — the run script's `_mb_ending`); `… deck READER DECK` (the deck as its engine's keyword reader reads it); `molbuilder monitor` | [`execution/run-reports.md`](?doc=execution/run-reports.md) § 2–2.3 (what it reads and says; every verb's line), [`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.1 |

The way into running a job is [`execution/overview.md`](?doc=execution/overview.md)
— a calculation's steps, each with the chapter that owns it, and the chapters
found by question.

### Persistence, parsing, data exchange

| Module | L | Role | Public API entry points | Doc |
|---|---|---|---|---|
| `persist` | L1 | the **reading framework** — every file read by key, its version a note — and atomic JSON IO | `Family`, `KeyChange`, `Retired`, `by_key`, `read_record`, `check_keys`, `said`/`notes`, `acting`/`reading`, `file_label`, `ActingRefused`, `write_json` | [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b |
| `run_plugins` | L1 | a run's events, the plugins that run at each, its summary and the lock its job holds; travels in the job's bundles | `raise_event`, `table_of`, `read_summary`, `keeper` | [`execution/monitor-plugins.md`](?doc=execution/monitor-plugins.md) |
| `parse/` | L2 | unified **read stack**: FileParsers → typed `ParseResult`; under the engine parsers, stdlib grammar tables and reading passes that travel with the monitor | `parse.{detect,parse}`; `parse.dirs.job.run_status`; `parse.engines._run_ending.ending_of` | [`model/parse.md`](?doc=model/parse.md) |
| `runs` | L2 | **the run a file belongs to, and its files** — what a folder is in its calculation, the run it speaks for, what each file is (the catalogue's row, read back with the run's label), and the folder answer the Results tab asks | `runs.{place_of,run_of,state_of,record_of,about,openable,engine_at,folder_answer}` — one folder each (floor 2) | [`execution/architecture.md`](?doc=execution/architecture.md) § 3.2; [`model/parse.md`](?doc=model/parse.md) § 5 |
| `sidecars/`, `script_emit` | L2 | write-side JSON sidecars + the reserved-block emitter, and the deck conductor every engine's deck goes through | `sidecars.molstruct.{to_dict,dumps,load,apply_to_structure}`; `script_emit.{DeckSpec,render_deck,prepare_deck,write_script}`, `script_emit.emit_*` | sidecar → [`model/structure-molstruct.md`](?doc=model/structure-molstruct.md); blocks → [`execution/job-contracts.md`](?doc=execution/job-contracts.md) |
| `workingcopy_structure` | L2 | the paired `.xyz` + `.molstruct.json` file door — one generator, one adapter per destination | `StructureCodec.{pair,files,write,load}` | [`model/structure.md`](?doc=model/structure.md) § 2.4 |
| `projects` | L2 | the projects tree's layout and naming authority | `validate_name`, `projects_root`, `project_dir`, `list_structures` | [`web/projects.md`](?doc=web/projects.md); [`execution/project-layout.md`](?doc=execution/project-layout.md) |
| `config/` | L1 | the engine-knob **dataclasses** (`SiestaConfig` / `PySCFConfig`) — the lingua franca | `config.siesta.SiestaConfig`, `config.pyscf.PySCFConfig`; `config/stages.py`, the stage strategies both share | [`engines/overview.md`](?doc=engines/overview.md); the JS form, built from the catalogue → [`web/form-schema.md`](?doc=web/form-schema.md) |

### Safety, checkpoints, validation

| Module | L | Role | Public API entry points | Doc |
|---|---|---|---|---|
| `checkpoint` | L2 | git-backed **snapshot/restore of a whole calculation folder**; files over a size limit are stored beside git in a content-named archive, and an engine's scratch in neither — a restore removes it (safety-critical) | `Repo.{init,save,restore,status,states,standing_at,resolve,tag,tags,classification,calculation}`; `save_before` (the save `prep`, Task setup's Save and a group's first launch call first); CLI `molbuilder checkpoint …`. **No `branch`** — a fork is what happens when you save from a restored state | [`execution/checkpointing.md`](?doc=execution/checkpointing.md) (§ 5 using it, § 7 restoring, § 9 when molbuilder saves) |
| `validation/` | L2 | scientific-correctness analyzers + the per-engine `validate()` pass | `validation.validate(struct, cfg, calculation=…)` (one gate for every engine and kind) | [`science/validation.md`](?doc=science/validation.md), [`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md) |
| `pseudos` | L2 | PSML pseudopotential parse + coverage/version checks (C1–C6) | `pseudos.check_coverage` | [`science/pseudopotentials.md`](?doc=science/pseudopotentials.md) |
| `chemistry`, `residues` | L1 | structure analysis (the metals, charge, residues) | `chemistry.analyze_structure` (→ `ChemistryAnalysis`, facts) | [`model/chemistry.md`](?doc=model/chemistry.md), [`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md) |
| `electronic_state` | L1 | the charge and spin a calculation carries — one class, every engine and kind | `electronic_state(struct, cfg, kind=)` (→ `ElectronicState`) | [`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md) § 2a |

### Environments, engines, builders

| Module | L | Role | Public API entry points | Doc |
|---|---|---|---|---|
| `envs/` | L2 | the **environments toolkit** (presence + verify-cmd + GPU / CUDA / ELPA readiness) | `molbuilder envs {bootstrap,clean,doctor,init-config,install,list,repair,validate}` | [`ops/installation.md`](?doc=ops/installation.md); NEVER build a new doctor |
| `siesta/`, `pyscf/` | L2 | per-engine input emitters + stage rendering | `siesta.input.spec_for` · `pyscf.input.spec_for` → a `script_emit.DeckSpec`, which `jobset prep` renders, writes and checks (`script_emit.prepare_deck`); both package markers re-export nothing, so a reader of what travels beside a job loads no deck writer | [`engines/siesta.md`](?doc=engines/siesta.md), [`engines/pyscf.md`](?doc=engines/pyscf.md) |
| `builders/`, `peptide`, `nucleic`, `smiles`, `pubchem` | L2 | structure synthesis | `build_peptide` / `build_dna` / `build_rna` / `build_from_smiles` / `build_from_name` | [`engines/builders.md`](?doc=engines/builders.md) |
| `modify` | L2 | atom-level edits of a structure, each returning a new `Structure` | `delete_atoms`, `add_atom`, `orient_along_axis`, `add_slab`, … | [`web/tabs.md`](?doc=web/tabs.md) § 2 |
| `oscillator` | L2 | one harmonic oscillator of a frequency, in its own unit $x = Q/Q_{\mathrm{zp}}$ — its amplitude, Bose–Einstein's mean, its levels and operators — and the mechanics every mode's numbers take; travels with `vibration` | `Oscillator`, `level_wavefunction`, `level_density`, `position_matrix` — the whole list and the modules it imports, [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9 | [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9.1 |
| `oscillator_state` | L2 | a mode's state built in steps — a start and its events, a chain of them, reduced, placed on an `Oscillator` ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2e); travels with `vibration`, which assigns a chain to a mode | `Chain`, `ground`, `level`, `thermal`, `OscillatorState` — the whole list, [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9 | [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9.1 |
| `distribution` | L2 | one coordinate's distribution — made from a state by its route, or a person's own — and every number taken from it (density, averages, quantile, Gauss rule, draws, weights for points placed elsewhere); travels with `vibration` | `of_state`, `Distribution`, `points_weights` → `PointWeights`, `rule_nodes` — the whole list, [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9 | [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9.1 |
| `sampling` | L2 | the seed's keyed random streams, and the statistics of arrays at the weights given — a mean and its error, independent or in pairs; travels with `vibration` | `normal_stream`, `mean_with_error`, `pair_means`, `WEIGHT_SUM_TOLERANCE` — the whole list, [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9 | [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9.1 |
| `vibration` | L2 | a harmonic mode's numbers on the oscillator's mechanics, and the molecule on the generic tools — a state assigned to each mode, the motion and its snapshots, the modes at other masses, the Raman step's rule, the probe; travels beside a job in `mb_vibration.pyz` and `mb_pyscf.pyz` (`runwrap.BUNDLES`) and imports nothing built on it | `Vibration` (`mode`, `motion`, `with_masses`, `with_set_turned`, `aligned_to`), `Mode` (`oscillator`, `probe`, `assign_state`), `is_imaginary`, `DegenerateSet`, `RAMAN_STEPS` / `raman_step_q`, `projected_on_mode`, `Probe`; a person's door `postprocess.vibration(path)` — every call, [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 2 and § 6, who asks which, [`engines/vibration.md`](?doc=engines/vibration.md) § 6.11 | [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 2, § 6; [`engines/vibration.md`](?doc=engines/vibration.md) § 6.11; [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 2; [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2b |
| `vibration_frames` | L2 | the motion toolkit's frame sets, the host's: their rows' vocabulary, the one frame-set writer and its reader, the result a path names and which run was read (`result_file_of`), a folder read as its run's `Vibration`, the doors' named choices made a chain. Its imports point down alone, never into transport; it is no `jobset` module and sits on no floor of [`execution/architecture.md`](?doc=execution/architecture.md) § 2.1 — imports and callers, [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1 | `write_frame_set`, `read_frame_set`, `result_file_of` → `NamedResult`, `frameset_from_mode`, `readout` — the whole list, [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1, § 5 | [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) |
| `frameset` | L2 | a multi-frame structure's rows, as written, and the two rules of a frame set, their one home: two frames or more, and the weights' rule (every frame's a finite number, their sum 1 within `sampling.WEIGHT_SUM_TOLERANCE`) — nothing of transport | `read` → `FrameRows`, `weights_of`, `sum_broken`, `weights_said`, `with_weights`, `equal_weights`, `WEIGHT_ROW`, `FEWEST_FRAMES`, `TWO_FRAMES_OR_MORE`, `FrameWeightsError` | [`model/structure.md`](?doc=model/structure.md) § 2.2f |
| `frame_average` | L2 | a multi-frame transport calculation's frames combined after it ran — the weighted average at each voltage, its summary lines, the frame set the record cites, the data file's frame part, a page's answer, and a data file's frames averaged at weights given — by the frames' one row, `weight`, and what a frame set is, two frames or more (`frameset`) | `average_block`, `summary_lines`, `citation_block`, `answer`, `averaged_at`, `ASSUMPTIONS` | [`engines/transport-results.md`](?doc=engines/transport-results.md) § 5 |
| `postprocess` | L2 | the one import of a person's script or notebook: hands on the doors that own each question — the parse registry, the run door, the data files' readers, the export, the vibration's views, the motion toolkit, the generic tools, the projects tree — adding no rule of its own | its `__all__` (listed for a person in [`engines/reading-results.md`](?doc=engines/reading-results.md), with whose each is in `help(molbuilder.postprocess)`) | [`model/parse.md`](?doc=model/parse.md) § 3 |
| `spectra/` | L2 | the vibration kind's own modules — its result, and how it is read, written, derived and exported, each module and what it owns listed once, in [`engines/vibration.md`](?doc=engines/vibration.md) § 8.1's file map. The package re-exports nothing: each caller imports the module that owns what it asks; what travels beside a job is `runwrap.BUNDLES`' | `molbuilder describe --calculation vibration`, then `molbuilder jobset …`; `molbuilder jobset export`; a script's doors in `postprocess` (`vibration`, `infrared_view`, `raman_view`, `raman_stages`, `raman_queue`, `next_optical_call`, `read_raman_order`, `activity_classes`, `read_spectra_data`, `read_optical_data`, `read_raman_data`, `export`); `/api/spectra/load` | [`engines/vibration.md`](?doc=engines/vibration.md) § 8.1 (the file map), [`web/spectra.md`](?doc=web/spectra.md) |
| `transport/` | L2 | the transport calculation, TranSIESTA's multi-run workflow: one citation → five stages; a calculation that reuses a finished one (`reuse.py`, its describe), a point's energies and their one join (`energies.py`), a window fitted to a finished grid (`window.py`) | `molbuilder jobset …` (`--calculation transport`; there is no calculation-kind verb); `molbuilder describe --reuses` | [`engines/transport.md`](?doc=engines/transport.md) |

### Core types (L1) & surfaces (L3)

- **L1 core types**: `structure`, `frame`, `issues`, `selection`,
  `runtime_info`, `trajectory_log` — the data model: `Structure`, the one
  structure codec and key-namer (`to_dict` / `from_dict` / `to_wire`,
  `from_xyz` / `to_xyz` / `from_pdb`, `resolve_cell`); `Frame`, a step's
  physics; `selection`'s rule algebra (`Rule`, `evaluate`, `to_json` /
  `from_json`); `trajectory_log`'s progress-log format (`format`, `keys`,
  `emitter`).
  See [`model/overview.md`](?doc=model/overview.md) and
  [`model/structure.md`](?doc=model/structure.md).
- **L3 surfaces**: `cli` (`molbuilder …`; the thin-shell-over-the-web-API
  doctrine + the full command catalogue →
  [`process/conventions.md`](?doc=process/conventions.md) § 3) and `web`
  (Flask blueprints → [`web/web-api.md`](?doc=web/web-api.md); the whole front
  end → [`web/overview.md`](?doc=web/overview.md)).

---

## 3a. The same backend by concern — the four core types, and what each part does

§ 3 says which module may import which. This section reads the same modules
by **the job each does** — managing data, constructing structures, validating
the science, running the workflow — and names the four core types that pass
between them. The concern is **not** enforced by a test: it is a design intent,
written here so new code lands in the right module (§ 3a.9).

### 3a.1 The four core types

**Four core types are the lingua franca**; everything else is a verb operating
on them:

| Type | Role | Layer |
|---|---|---|
| `Structure` | geometry + metadata (the one codec + key-namer) | L1 |
| `Frame` | a per-step physics record (energy / forces / lattice / scf) | L1 |
| `Config` (`SiestaConfig` / `PySCFConfig` / …) | the engine-knob **dataclasses** — a field's name, type and validators; its default and every other fact the catalogue's ([`engines/template.md`](?doc=engines/template.md) § 2.1a) | L1 |
| `Issue` | a validation finding (`error` / `warn` / `info`) | L1 |

They are the wire between the concerns. **Construction** emits a `Structure`;
**validation** reads a `Structure` + `Config` and returns `List[Issue]`; the
engine's deck writer — a producer, § 3a.7 — renders a job from `Structure` +
`Config`; **execution** runs it; **data management** parses the results back
into `Frame`s and their one run reading, `TrajectoryResult`, and owns the round
trip of all of them to and from disk at every step. § 3a.8 draws it.

### 3a.2 Two axes: layer and concern

- **Layer** (reviewed): *import direction* — the rule, the L1 index it is
  reviewed against and each indexed module's role and doors are § 3's.
- **Concern** (this section): *the job a module does.* Each L2 module does the
  job of one of four concerns — or, being one engine's or one kind's own, holds
  that engine's or kind's part of them: the producers (§ 3a.7).

The concern axis cuts *across* layers. Data management owns L1 types **and**
L2 codecs; scientific validation owns L1 primitives **and** the L2 validation
pass. So a module's **layer** tells you *who it may import*; its **concern**
tells you *what job it does*. Keep both straight. The table names the main
modules of each; § 3's rows say every module's job.

| Layer | Data management | Construction | Validation (science) | Execution (workflow) | Producers — an engine's or a kind's own |
|---|---|---|---|---|---|
| **L3** surfaces | `web/blueprints/*` · `cli.py` — every surface is *deserialize → verb → serialize* | | | | |
| **L2** domain verbs | `parse/` · `runs` · `sidecars/` · `workingcopy_structure` · `script_emit` · `projects` | `peptide` · `nucleic` · `smiles` · `pubchem` · `modify` · `builders/` | `validation/` (the pass; the electronic state's one family) · `pseudos` | `jobset/` · `calculation` · `bench/` · `runwrap` · `envs/` · `diagnostics` · `runtime_config` · `checkpoint` | the engines' `siesta/` · `pyscf/`; the kinds' `transport/` · `spectra/` · `optimization/` |
| **L1** core types | `structure` · `frame` · `selection` · `config/` · `trajectory_log` · `persist` · `issues` | *(none — construction is all L2 verbs)* | `chemistry` · `residues` · `electronic_state` (the one charge-and-spin answer) | | |

### 3a.3 Data management

**Its job:** own every representation of structure, trajectory and config data
and its serialization — in memory (the dataclasses), on the wire (`to_dict`,
and `to_wire` for what the server derives beside it), and on disk (the
codecs). No domain logic: a data module never validates chemistry, builds
geometry, or runs a job.

**Its modules:** `structure` · `frame` · `selection` · `config/` ·
`trajectory_log/` · `persist` · `issues` · `parse/` · `runs` · `sidecars/` ·
`workingcopy_structure` · `script_emit` (the reserved blocks, and the conductor
every deck goes through) · `projects` — each one's role and doors in § 3.

**Its rules:** a structure has one codec — `Structure.to_dict` / `from_dict` /
`to_wire` — and a sidecar's `to_dict` spreads its fields, never a hand-listed
copy; the command line's load and save go through `StructureCodec` too,
`xv2xyz` included. A dependency points *down* to the L1 authorities —
`Structure`, `selection`, `frame` — or *sideways* within a read/write codec
pair: `sidecars/` writes a file, `parse/sidecars/` reads it, and the import
between the two is made inside the function that needs it, not at load (the
codec pair's way). Detail: [`model/structure.md`](?doc=model/structure.md),
[`execution/job-contracts.md`](?doc=execution/job-contracts.md) (the data
vocabulary).

### 3a.4 Structure construction

**Its job:** synthesize or edit geometry — a sequence, a SMILES or a name in,
a `Structure` out; or a `Structure` in, an edited `Structure` out. A builder
never persists to a project file (the codec does that) and never runs the
formal validation pass (that gate is at generation time).

**Its modules:** `peptide` · `nucleic` · `builders/` (the build door
`builders.build` and its backends) · `smiles` · `pubchem` · `modify` — each
yields a `Structure` (a backend that cannot run, `BackendUnavailable`); each
one's role and doors in § 3; the construction surfaces in
[`engines/builders.md`](?doc=engines/builders.md).

**Its rules:** a backend writes scratch files only into a
`TemporaryDirectory`, to feed an outside tool. Build-time chemistry (adding
hydrogens, phosphate protonation, the backbone self-check, a duplex's clash
relief) lives inline **by design** — it is structure *cleanup*, not the
scientific *gate*; what a build finds is said by the one check after it
(`validation.builders.check_built`, through the build door `builders.build`),
and `modify` documents the boundary: an added atom placed on top of another is
`validate_geometry`'s finding, said, not refused. A Python package a builder
imports comes through one door, `chemistry.require`
([`engines/builders.md`](?doc=engines/builders.md) § 1); only AmberTools'
backend reaches the environment layer (`diagnostics`, `envs.run_tool`), to run
an outside program — never `jobset` or `runwrap`.

### 3a.5 Scientific validation

**Its job:** answer *"is this job scientifically defensible before it is
written?"* — the chemistry (the charge and spin, an open shell, a metal), the
pseudopotentials' coverage, the engine's settings (k-point grid, cutoff, basis,
boundary conditions). Its contract is
[`science/validation.md`](?doc=science/validation.md) and
[`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md):
**one shared chemistry analyzer**, and **one `validate()` pass** a surface
calls once.

**One answer for the charge and spin.** Where silent errors hide, one class
decides: `electronic_state.electronic_state`, from the structure's facts
(`chemistry.analyze_structure`, engine-agnostic), for the form, the checks and
every deck; its findings are one family,
`validation/chemistry.py::check_electronic_state`, asked once by `validate()`
for every engine and kind
([`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md)
§ 2a). `pseudos.check_coverage` is the one pseudopotential owner (C1–C6). No
engine reimplements the chemistry.

**One pass for every engine and kind.** A surface calls
`validate(struct, cfg, calculation=…, stated=…)` once; an engine's checks are
the part its engine-table record names (`validator`), a kind's science the
part its kind record names — every transport stage passes the SIESTA
validator and `validate_transport_kind` in that one call
([`science/validation.md`](?doc=science/validation.md) § 7). When a finding
blocks — advisory while editing, enforcing at generation — is
[`science/overview.md`](?doc=science/overview.md) § 3.

### 3a.6 Execution

**Its job:** run a set of related jobs on any target — stage ladders,
scheduling, entering the environment, writing the run script, saving the
history, benchmarking. A calculation that builds on a finished run **cites**
it, and `prep` composes from the citation. **Everything after the deck writer
is engine-agnostic**: shared code asks an engine's or a kind's record and
compares no name ([`execution/architecture.md`](?doc=execution/architecture.md)
§ 3.3, A18). Who decides what inside this concern — the seven floors, and the
four routes that cross them — is
[`execution/architecture.md`](?doc=execution/architecture.md) § 2 and § 4.

Which execution module knows about an engine:

| Module | Engine knowledge |
|---|---|
| `jobset/` (`model` / `materialize` / `prep` / `plan` / `submit` / `summarize` / `agreement` / `ledger` / `_cli`) | none — but for the one line launch writes into a deck, matched to the line stating its keyword by the fdf reader's key rule (`materialize.write_deck_line`, `parse.fdf.fdf_key`) |
| `jobset/runstatus.py` | none — derives from the engines' `warm-files.toml` ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 4.2a) |
| `bench/` | none of its own — its result reader, `bench/result.py`, reads a run through `parse/` |
| `runwrap` | none of its own — every block is the engine record's (`engine_table`) |
| `runtime_config` | none — it reads the web server's sections (`auth`, `tls`, `rate_limit`, `admin`) beside the calculations' (`launch`, `envs`, `env_init`, `checkpoint`, `paths`): two concerns in one reader ([`configuration.md`](?doc=configuration.md) § 4) |
| `diagnostics` | the env-category table (`TOOL_TO_CATEGORY`), configuration |
| `envs/` | none of its own — what each environment holds is its recipe, data (`envs/recipes.py`, [`ops/env-framework.md`](?doc=ops/env-framework.md)) |
| `checkpoint` | the engines' always-large globs, as configuration — `molbuilder.json`'s `checkpoint.engines.<engine>`, its defaults `runtime_config`'s ([`configuration.md`](?doc=configuration.md) § 4) |
| `monitor` | none of its own — it reads a run through the parse layer's readers (`parse.dirs.job.run_status`, `_run_ending`), which travel beside it in its bundle |

The run script names no engine (`engine_table`); the warm-file table is the
engines' `warm-files.toml`; transport is its own kind through the ordinary
verbs. A scheduler is a kind: a block in `scheduler/kinds.toml` and its
readers ([`execution/scheduler.md`](?doc=execution/scheduler.md) § 6a). The
job's own values in `jobset/model.py::Resources` (`mpi_np`, `time`, `mem`,
`gres`, `domain`) are spelled as SLURM reads them — a time limit
`D-HH:MM:SS`, memory `120G`, a GPU ask `gpu:N` whose count the header takes —
the one seam a kind that reads another spelling would meet.

### 3a.7 The producers — an engine's or a kind's own modules

**Engine knowledge belongs in a producer.** The engines' packages — `siesta/`
and `pyscf/`: each its deck writer (`spec_for`), its seam, its stages and its
warm files — and the kinds' — `transport/`, `spectra/` (the vibration's) and
`optimization/`: each its stage builders, its steps, its result and its
export, as far as it has them — hold everything that is one engine's or one
kind's. The shared code reaches each through its record, the engine table or
the kind table, and compares no engine's or kind's name
([`execution/architecture.md`](?doc=execution/architecture.md) § 3.3, A18);
`prep` reaches an engine through its seam (`jobset/engines.engine_seam`, each
engine's in its own package,
[`execution/script-preparation.md`](?doc=execution/script-preparation.md)
§ 4). An engine's and a kind's science checks sit in `validation/` under its
name (`validation/siesta.py`, `pyscf.py`, `transport.py`, `spectra.py`), named
by the same records (§ 3a.5).

### 3a.8 The pipeline between the concerns

§ 3a.1's flow, drawn. The arrows are the **only** sanctioned calls between
concerns, and each carries a core type:

```mermaid
flowchart LR
  subgraph C["CONSTRUCTION"]
    B["build_peptide / dna /<br/>smiles / name / modify"]
  end
  subgraph V["VALIDATION"]
    VA["validate(struct, cfg)<br/>→ Issue list"]
  end
  subgraph E["PRODUCER (engine emit)"]
    EM["spec_for → DeckSpec /<br/>script_emit.render_deck → text"]
  end
  subgraph X["EXECUTION"]
    RUN["jobset prep / launch<br/>runwrap · envs"]
  end
  subgraph D["DATA (read-back)"]
    RB["parse.dirs.job.run_status<br/>→ how the run is doing"]
  end
  B -->|Structure| VA -->|gated Structure+Config| EM -->|input text| RUN -->|runs the job| RB
```

**Data management owns the round trip of every arrow to and from disk** —
`StructureCodec` (the `.xyz` and its `.molstruct.json`), the sidecars
(`.molstruct`, `.spectra`), `script_emit` (the reserved blocks), and `persist`
(every file read by key, its version a note).

### 3a.9 Keeping the separation — where new code goes

When adding backend code, place it by concern **and** layer:

- **A new builder** returns a `Structure` and nothing else. It may clean up
  chemistry inline; it must not persist, and must not run `validate()`.
- **A new scientific check** goes in `validation/` (or `chemistry` if it is an
  irreducible per-structure primitive), reached by the one
  `validate(struct, cfg, …)` — an engine's through the part its engine record
  names (`validator`), a kind's through its kind record's
  ([`science/validation.md`](?doc=science/validation.md) § 7). Never a new
  `preflight` a caller must remember to call beside it.
- **A new execution verb** stays engine-agnostic if it runs after the deck
  writer; engine knowledge belongs in a *producer* (§ 3a.7) — `prep`, through the engine seam
  (`jobset/engines.engine_seam`, each engine's in its own package). Never
  parse a `.fdf` in the `jobset` core.
- **A new data codec** routes through the `Structure` authority
  (`to_dict` / `from_dict` / `to_wire`) and is read by key through its family
  (`persist.Family`, `persist.by_key`); never hand-list metadata fields or
  hand-roll a schema check.

The import direction is review's
([`process/code-audit.md`](?doc=process/code-audit.md) § 1c (e)); this section
is the concern-level intent above it — keep it in step when a concern boundary
moves.

---

## 4. Persisted artifacts & schemas

The concentrated registry of on-disk names + the `molbuilder/<name>@<major>`
schema strings + the config↔scheduler parameter vocabulary is the **data
vocabulary** in [`execution/job-contracts.md`](?doc=execution/job-contracts.md).
New persisted artifacts MUST be registered there. Every file is read by
key through the one door, `persist.by_key`, by what its reader declares —
its `persist.Family`, beside its schema in its own module: a JSON record by
`persist.read_record` (its keys checked by `check_keys`), a TOML one by
`by_key` over what it parses to, a NetCDF data file through `ncdata`
(`checked`, `read_file`) — each note said by `persist.said`, each acting
verb's refusal an `ActingRefused`
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b;
[`model/datafiles.md`](?doc=model/datafiles.md) § 3a). The structure save file itself
(`.molstruct.json`, its envelope and schema versions) is
[`model/structure-molstruct.md`](?doc=model/structure-molstruct.md).

---

## 5. Where the deeper design lives

This index is deliberately thin — it routes you to the authoritative doc.

- **The narrative design** — mission, the L1/L2/L3 architecture, the design
  principles, the anti-patterns we refuse, and the decisions index — is
  [`design.md`](?doc=design.md), the narrative spine sibling.
- **The execution domain's internal shape** — which of its floors owns which
  decision, the routes that cross them, and the objects that travel between
  them — is [`execution/architecture.md`](?doc=execution/architecture.md). It is
  a **finer** grouping than the L1/L2/L3 index above: `jobset` is one import
  tier here and spans six floors there (1 and 3–7).
- **The domain docs are the authoritative per-subsystem source** for every row
  above, each folder's way in:
  [`model/overview.md`](?doc=model/overview.md) (the L1 data model),
  [`science/overview.md`](?doc=science/overview.md) (correctness),
  [`engines/overview.md`](?doc=engines/overview.md) (the emitters + builders),
  [`execution/overview.md`](?doc=execution/overview.md) (running jobs),
  [`web/overview.md`](?doc=web/overview.md) (the front end + web API),
  [`ops/getting-started.md`](?doc=ops/getting-started.md) (install + serve,
  from a fresh clone), [`process/package-layout.md`](?doc=process/package-layout.md)
  (where everything lives; the process chapters — conventions, testing,
  audit — are listed in [`README.md`](?doc=README.md)'s index).
- **The forward plan** is [`plans/plan.md`](?doc=plans/plan.md). Closed decisions live in [`design.md`](?doc=design.md).

Keep this map in sync when a **major** subsystem or public entry point is
added; per-detail changes belong in the linked docs, not here.
