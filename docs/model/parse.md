# The parse stack — turn a file or directory into typed data

**Role:** contract
**Domain:** model
**Module:** `molbuilder/parse/` · **Tests:** `tests/parse/` (~106 tests).
**Companions:** [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) (a run of points: its words, data, operations and doors); [`structure.md`](?doc=model/structure.md) (a `StructureResult` carries a `Structure`);
`engines/siesta.md` + `engines/pyscf.md` (the decks whose outputs the leaf
parsers read — the SIESTA family's output lines are § 5d.5 here);
[`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.3 (what the
monitor reads through this package's readers).  The **write** side (the inverse — turning data
back into files) is `sidecars/molstruct.py` and `script_emit.py`, not this
module.  A calculation that builds on a finished result cites it and prep
composes (`execution/job-contracts.md` § 5); nothing in this package hands a
run folder to the next calculation.

One package answers a single question: **"what is in this path, as a Python
object?"** — for a file, a text body, or a whole run directory. It is the sole
read-side source of truth; every consumer (web blueprints, CLI, tests) imports
from here and queries the registry rather than knowing which parser to call.

> **Why it exists.** One package reads every file, so a new engine or output
> type is a parser in it, never a parallel path beside it: **one ABC, one
> frozen-dataclass result hierarchy, one registry**.

### How results are organized — read this first

**A run's files are the calculation reporting itself**, one aspect per file,
each at one stage of its life: the deck is what was asked; `run.json`, that it
was sent; the engine's output (`.out`, `.pyscf.log`), its own account as it
went; the progress log, its steps; the monitor's log and `util.csv`, the
machine's account; the wrapper's log, the host and what reached stderr;
`.concluded`, how the process exited. The catalogue (`runfiles.WRITTEN`) says
which file is which. **They do not conflict**: two files stating related facts
are two aspects of one run — the ranks asked and the ranks the engine ran on,
say — never two answers to reconcile.

| layer | what it is | where |
|---|---|---|
| one reader per file | each format's grammar and its one reading pass; the registry picks the reader for a path | § 4a, § 3 |
| what a folder is | the directory parser: a run, a container, a run's scratch or a folder not marked; which file is its result | § 5, `web/results.md` § 0 |
| one run's report | from that run's own files: its trajectory (§ 3), how it is doing (`status`, § 2b), what ran with what and how it went (`record`, § 5d) | `parse/dirs/`, `/api/watch/*` |
| a higher level's report | a ladder, a benchmark, a transport calculation — each built by its own module from its rungs' or trials' files, through the same readers, and shown by its own presenter | `jobset/runstatus.py`, `jobset/summarize.py`, `transport/record.py` |

**Each report answers its own question and none is built from another**: a
run's record is not a bench trial's row, and a transport report is not a
ladder. What they share is the readers, so the same file says the same thing
in every report that reads it.

---

## 1. The ABC

`molbuilder/parse/base.py`:

| ABC | Input → output | Detection |
|---|---|---|
| **`FileParser`** | one file path → one `ParseResult` | `can_parse(path)` — the registry auto-detects |

It declares `name` / `label` / `output` (the concrete `ParseResult` subclass it
returns) and a `hint` (what to point at when `can_parse` is `False`). The
registry refuses a directory by name: this floor knows no calculation
(`execution/architecture.md` § 2.1), so a run folder is answered one level up,
by the run door, `molbuilder.runs.folder_answer` (§ 5).

---

Two optional parts of a parser beside its `name`, `label`, `hint` and `output`:
`keeps_atom_index_map` — `True` on a parser whose kept reading states its atoms'
indices: its `parse` takes `atoms=`, the run's atom index map, from the caller
that knows the run (`atom_index.parsed`, asked as `postprocess.parse`, § 5e); `footgun_hint_for(filename)` —
when no parser claims a file the registry asks each, and any answer joins
`UnknownFormatError`'s message; `None` by default.

### 1a. `parse/` is for FOREIGN formats — a block we wrote is its writer's

**The boundary, and why the module has a registry at all.** `parse/` reads
what something else produced: a `.out` that might be SIESTA or PySCF, a
`.XV`, a `.MD.nc`. Detection is the reason it exists — *every consumer
queries the registry rather than knowing which parser to call.*

**A reserved block in a molbuilder-generated script is not foreign.**
molbuilder writes it, into a file molbuilder generated, and every caller
already knows which block it wants. There is nothing to detect, so applying
detect-and-dispatch to a question with one possible answer buys ceremony and
no safety: a block has one possible reader. **A block belongs to its grammar**
— `script_emit` writes it, `deck_record` reads it (the person's USER-CUSTOM zone
aside, which only a new generation reads back), and
`execution/job-contracts.md` § 3.1 owns the format.

*A block has one reader, its grammar's (`deck_record`); a second door onto the
same block would be a second answer. The extractors are the way in.*

## 2. The `ParseResult` hierarchy

Every parser returns a **frozen dataclass** on a shared base
(`molbuilder/parse/types.py`). A consumer type-narrows by `isinstance` or by the
`result_kind` discriminator string.

```mermaid
classDiagram
    class ParseResult {
        schema_version : int
        parsed_at : str
        parser_name : str
        source : str
        result_kind : str
    }
    class TrajectoryResult {
        frames · lattice · run_state ·
        runtime_info · parse_warnings
        result_kind = "trajectory"
    }
    class StructureResult {
        structure : Structure · cell · parse_warnings
        result_kind = "structure"
    }
    class SidecarResult {
        payload · schema
        result_kind = "sidecar"
    }
    class InstrumentResult {
        metrics · parse_warnings
        result_kind = "instrument"
    }
    class EngineParamsResult {
        params · blocks · parse_warnings
        result_kind = "engine-params"
    }
    class TransmissionResult {
        channel · energy_ev · dos · orbital ·
        atom · firsto · version · kept
        result_kind = "transmission"
    }
    class DielectricResult {
        energy_ev · eps2 · spin · energy_range_ev ·
        f_sum · drude_wp2_ha2
        result_kind = "dielectric"
    }
    class EigenvaluesResult {
        fermi_ev · eigenvalues_ev · spin ·
        homo_lumo_gap_ev
        result_kind = "eigenvalues"
    }
    ParseResult <|-- TrajectoryResult
    ParseResult <|-- StructureResult
    ParseResult <|-- SidecarResult
    ParseResult <|-- InstrumentResult
    ParseResult <|-- EngineParamsResult
    ParseResult <|-- TransmissionResult
    ParseResult <|-- DielectricResult
    ParseResult <|-- EigenvaluesResult
```

**The four envelope fields are built in ONE place** —
`ParseResult.envelope(parser_name, source)`. Every result's envelope comes
from it, so the timestamp and the source are written one way — the timestamp
by `persist.utc_iso`, to the millisecond.

Plus **`ParseWarning`** (`types.py`) — a fail-soft warning (`source`,
`line_no`, `snippet`, `error`, `category`) any parser can attach to its result
instead of raising.

**A frame's `lattice`** is kept for a cell that changes step by step; no reader
fills it. The cell a run states is the trajectory's `lattice`, and a run's box
is the last step's, or else the trajectory's (`runs.steps_of`).

- **The discriminator.** Each concrete subclass sets `result_kind` to a fixed
  string (`"trajectory"`, `"structure"`, `"sidecar"`, `"instrument"`,
  `"engine-params"` — § 5d.3 — `"transmission"` — § 5e —
  `"dielectric"` — § 5f — and `"eigenvalues"` — § 5g).
  A consumer narrows on it (`atom_index.parsed` does); no reader rebuilds a
  result from JSON. Adding a kind =
  a new subclass + a new discriminator value (rule below).
- **Why frozen.** No defensive copies at API boundaries; hashable (dict/set
  usable); trivial `asdict()` serialisation; `result == expected` test pinning
  with no `__eq__` override.

---

## 2a. Time fields name their clock

Engines report time in whatever frame of reference suits them. A `.molwatch.log`
carries the writer's own `time.time()`; a SIESTA `.out` states the time of day
only at its two ends, and its `timer:` lines time its routines, not the run —
the *IterSCF* line is printed once, after the run's first SCF iteration, with
that iteration's time (SIESTA's `siesta_forces.F90`, `print_timings`: *"the
first SCF loop only"*; a TranSIESTA device prints `TS` too, after its first
NEGF iteration). **Neither is convertible into the other from the file
alone.**

So the *field name* carries the frame of reference, and there is no neutral
name for "some time value".

**P-T1 — a time field names its clock.** No field is called `wall_time`. Every
time-valued field on a parse result ends in one of two suffixes, and the suffix
**is** the contract:

| suffix | quantity | answers | rendered as |
|---|---|---|---|
| `wall_clock_s` | absolute Unix epoch seconds | *at what time?* | a date |
| `elapsed_s` | seconds since the run began | *how far in?* | a duration |

One more is an engine's own word, not a clock this rule names: `eta_s`, the
time an engine says is left, as of its line — TBtrans's *ETA in S s*; only an
engine's estimate fills it, and it is said as an estimate wherever it is shown
(`run-reports.md` § 4.1a).

Only a parser that read a real clock reading out of the file may fill
`wall_clock_s`.

**The suffix says WHAT; a prefix says WHICH WINDOW.** `elapsed_s` bare means
*since the run began* — that is the suffix's whole promise, and a duration
measuring some other span may not wear it unqualified. A narrower window
takes a prefix naming itself: `monitored_elapsed_s` starts when the monitor
starts and ends when the monitor stops, which is neither the run's start nor
its end, so the prefix is what lets the suffix keep its promise. The prefix
is not decoration and not a namespace — **if you cannot name the window, the
field is not ready to be added.**

**What is pinned of the rendered format, and what is not.** P-T4 fixes the
KIND — an epoch renders as a date, a duration as a duration. **A length of
time a run says of itself is said by one rule** — its wall time on the Run
panel, a transmission's loop, the monitor's elapsed time, an engine's time
left and the trajectory badge's *total*: `web/ui-contract.md` § 4, written in
JS (`lib/time-ago.js`'s `timeSpan`) and in Python
(`report_fields.span_words`), each asked the same rows (*2026-10-16*). A
benchmark's measured times keep the second (`jobset/summarize.py::
_fmt_duration`, `4m05s`): a measurement compared across trials.

**P-T2 — `None` means "this engine cannot say", and is a correct final answer.**
A parser never converts one kind to fill the other's hole, and never substitutes
a value it did not read. SIESTA's `wall_clock_s` and `elapsed_s` are `None`
forever — no step carries a clock. The run's two ends are a different reading and have their own
names, `run_start_local` / `run_end_local` in `runtime_info`: naive, because
SIESTA prints the node's local time with no zone (§ 5d.2). That is
output, not missing data — and it is what lets a consumer fall back to the
file's `mtime` deliberately instead of rendering nonsense confidently. Only
where the file states no time: an ended run is dated by `run_end_local`, and
the trajectory badge does so (`web/trajectory.md` § 4).

**P-T3 — derivation happens once, downward only.** `elapsed_s` may be derived
from an epoch series (`t[i] - t[0]`), because a run's start is knowable from the
frames themselves. `wall_clock_s` may **never** be derived from `elapsed_s` —
the file does not contain the missing addend. Each derivation has exactly one
home:

| derivation | the one place it happens |
|---|---|
| `elapsed_s` from a frame's epoch series | `parse/engines/_helpers.py::trajectory_payload` |
| `monitored_elapsed_s` of each sample and each SCF iteration, on the monitor's clock | `runs.load_of` (the Load chart's, `web/results.md` § 3a); the window's length, `util_csv_metrics` |

No other layer computes either field.

There is **no** cross-stage derivation: stages are separate runs and nothing
joins them (`job-contracts.md` § 2.3) — and summing stages' elapsed would
count the queue wait once per stage, since each stage's log opens with a frame
written at prep.

**P-T4 — a consumer asks for the quantity it means, and takes `None` for an
answer.** Epoch is formatted as a date, elapsed as a duration, and neither as
the other — but formatting is only the most visible half. *Arithmetic counts
too*: dividing a cumulative time by a count is meaningful for a duration and
nonsense for a date, so an epoch never enters a rate except as the difference
of two stamps of one clock within one SCF — the timing rule's (§ 5c). The page's seconds per
iteration are the timing instrument's, per phase (§ 5c), never a figure the
browser computes — the viewer is served the run record's own reading
(`parse.dirs.record.scf_timing_of`).

> A convenience that spans both clocks is where a date gets divided by a
> count: name the quantity instead.

> **Why this exists.** One bare time field filled with an epoch by one engine
> and with elapsed seconds by another renders a SIESTA run 360 s in as a date
> at epoch zero, while differences still look right — so the field name
> carries the clock.

---

## 2b. How a run ENDED is not whether it succeeded

A parser reads a file and reports what is in it. **Whether the science is any
good is the reader's judgement, never the parser's**: a benchmark deck that caps
its SCF on purpose (`MaxSCFIterations 3`, `SCF.MustConverge .false.`) ends
perfectly well without converging, and a parser that graded it would refuse to
show data it holds.

**P-S1 — `run_state` answers HOW THE RUN ENDED.** It is a fact about the
process, drawn from markers in the file. It is not a grade. The vocabulary is
closed, and each run-output role (§ 5.5) states it its own way:

| value | means | SIESTA-family `.out` | PySCF stdout `.pyscf.log` | progress log `.molwatch.log` |
|---|---|---|---|---|
| `running` | not finished — no ending yet | no ending marker | no end line, no traceback | no footer |
| `ended` | the engine reached its own end | `>> End of run` — that line only: SIESTA prints `Job completed` beside it, so a second marker adds nothing | the deck's end line (`pyscf/end_lines.py`), read at column 0 | `# concluded:` — and beside it `# relaxed: yes\|no`, the relaxation's own verdict (`RunEnding.relaxed`, the geometry column's) |
| `stopped` | it did not reach its end | a fatal marker (`siesta_grammar.FATAL_MARKERS`) | a Python traceback | `# error:` |
| `out_of_memory` | the kernel or scheduler killed it for memory | an out-of-memory marker | — | — |
| `unknown` | no evidence either way — a format with no ending markers at all, such as `.MD.nc` | — | — | — |

**A run's verdict is its own files'** — the speaking output's word first,
then each other output of the same run's (`RunStatus.verdict`): a PySCF
relaxation's stdout states no geometry verdict, its progress log's footer
does, and the two are one run's, so `status`, the Results ladder and the
monitor say *geometry yes* or *NO* for it as for a SIESTA run's.

**A file with no ending is `running` — not finished — however long it has been
quiet** (user, 2026-09-26: *"It shows what it is"*). Nothing in the FILE tells
running from died quietly. The `<stem>.concluded` beside it says the process
ended on its own, and with what code; its absence cannot tell still-running
from force-stopped. The monitor, which sees the PID go, says `failed — stopped
before its end`. There is no stale state and no age rule.

**P-S2 — convergence is REPORTED, never a verdict.** `scf_converged` is
`True` / `False` / `None` (never ran an SCF, or the format cannot say), and
**nothing derives `run_state` from it.** Not converging is a normal, often
deliberate outcome: a capped benchmark, a relaxation step mid-flight, a scan
that budgets its iterations. A reader composes the sentence — *"ended · not
converged · 3 iterations"* — from two independent facts. **Convergence is per
SCF phase** (§ 4b): `phases` holds each phase's, and `scf_converged` is the LAST
phase's — a device's periodic initialization converging does not speak for its
NEGF loop, so a new phase clears it, as `SCF cycle continued` does — and so
does a new SCF block of the same phase (a relaxation's next move, a
force-constant run's next displacement): its convergence is unanswered until
it says, so an output cut inside a block reads `None`, never the block
before's `True` *(found 2026-10-18 on two runs the scheduler cut mid-block)*.

**P-S3 — a parser never withholds what it parsed.** Frames, energies, forces,
timings and iteration counts are returned whatever the ending: a `.out` cut off
mid-run still returns its frame, its forces and its SCF cycles beside
`run_state="running"`.

**P-S4 — one reader per question.** *"Did this run end, and how"* has exactly
one answer, and every door below asks the same code. A consumer that scans for
`Job completed` itself has made a second answer, and it will disagree.

### The answer — `RunEnding`

The marker strings live with their format: SIESTA's in the family's grammar
(`siesta_grammar`, § 5d.5); the PySCF decks' end lines in `pyscf/end_lines.py`,
which both decks print from (§ 5.5); the progress log's footer is read through
`molwatch_grammar`, its lines the log's own vocabulary (`trajectory_log.keys`),
which the log's writer writes from. `parse/engines/_run_ending.py` imports them and owns the
dispatch; its answer is one frozen record:

| field | holds |
|---|---|
| `run_state` | P-S1's vocabulary |
| `scf_converged` | the LAST SCF phase's convergence (P-S2) |
| `phases` | each SCF phase's, keyed `periodic` / `negf`, `True` / `False` / `None`: `SCF Convergence by …` is `True`; `SCF_NOT_CONV:` or `SCF did NOT converge` is `False`; `SCF cycle continued` is `None` again |
| `phase_words` | each of those phases in its words, `{phase: words}` — the reading pass's (`runtime_info["scf_phase_words"]`, the grammar's `SCF_PHASE_WORDS`) for the phases the run ran alone, so every surface names a phase as the SCF plot does; empty where the run names none |
| `relaxed` | `True` on `outcoor: Relaxed …`, `False` on `outcoor: Final (unrelaxed) …`, `None` for a run that relaxes nothing |
| `doing` | **where a run still going is, in words** — the one sentence the monitor's status line and the run door's *running* detail say it in, composed by the reading pass's one rule (`SiestaReader._where_words`, read by its `now()` and its `finish()` alike; the words `parse/engines/transiesta.py`'s): the row in flight's phase and iteration, *periodic SCF iteration 3*, *NEGF SCF iteration 12* (`scf_words`); or, until a TranSIESTA device's first SCF row, its set-up (`setup_words`, from the `transiesta` facts): *checking the leads' cells* · *computing the R lead's surface Green's function (estimated 49.170 GB)* · *the L lead's surface Green's function computed* · *the leads' surface Green's functions computed* — or *reused*, a later frame's point at the same voltage reading the run's files (`engines/transport.md` § 2a.11) · *…; the charge distribution at the switch*, where a point starting from a `.TSDE` goes at once (a first point's periodic rows speak between its leads' files and that line). `None` when the output states none of it, and for a TBtrans output once its set-up speaks: its loop is `tbtrans.loop_words`'s, said where a surface asks for it (§ 5d.5), never set-up words — a transmission checks the leads' cells too and computes no file, so the set-up would read *checking the leads' cells* through its whole loop. A PySCF progress log's reading pass (`MolwatchReader.now`) says its last row's iteration in the same words, *SCF iteration 12* — PySCF's one SCF phase unnamed — for the monitor's line; its ending reads the footer alone, so the run door's *running* says none. *(user, 2026-10-19: Sol's device job spent its hours computing the leads' Green's functions, its row saying only* running*)* **A part that begins with a line of its own speaks once it begins**: a row of the grammar's table of an output's parts (`siesta_grammar.PARTS`, [`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.8) — the part's words and its note, *SIESTA's optical calculation -- it prints nothing until it ends* — until the SCF's next row or the run's end; the reading pass's `part` names it (absent while the SCF speaks), and `scf_converged` states the last SCF's verdict, for the monitor *(the user, 2026-10-28: a Raman call two hours into it read* periodic SCF iteration 6*)* |
| `cause` | what stopped it: the FIRST fatal line's marker — the lines after it are SIESTA's `die` cascade, and an out-of-memory marker outranks the rest — or `scf_not_conv` when SIESTA states the SCF's failure fatal, `(required)` |
| `error_message` | the sentence a person reads: the `SCF_NOT_CONV:` line when it came before the stop — it names the cause, the fatal lines after it are `die`'s cascade — else the first fatal line, or where that is `die`'s own *Stopping Program from Node*, its reason, the line before it (`siesta_grammar.DIE_MARKER`); with what it may mean where the one table knows the message (`siesta_grammar.STOP_MEANINGS`, [`engines/transport.md`](?doc=engines/transport.md) § 6.3); for PySCF, the exception line |
| `max_force` · `max_force_all` · `stress_voigt_kbar` · `forces_not_computed` | what the run's last step stated of its forces and stress — the reading pass's `now()` keys of those names (§ 4a), read with the ending in the one pass; `None` for an output that states none (a PySCF output, a progress log) |

`_run_ending.CONCLUDED` — `ended`, `stopped`, `out_of_memory` — is *the run is
over*: `ended` with `FAILED_STATES`, the two states the SIESTA family's fatal
markers name (`siesta_grammar.FATAL_MARKERS`), which every reader asks for
*did it fail?*.

### The doors onto it

| door | answers | cost · asked by |
|---|---|---|
| `ending_of(path, *, stderr=None)` | the ending of any run-output file, dispatched on its ROLE through the reader its catalogue row names (`runfiles.reads_of(role, "ending")`, § 5.5): an `.out` through the SIESTA reading pass (§ 4a) — with `stderr`, the file SIESTA's stderr went to, read after the output when the output states no ending, because `die` flushes stdout on node 0 alone; a PySCF stdout through its decks' end lines; a progress log through its footer | one pass, stdlib, no Frames · `run_status`, which passes a SIESTA output's session log, its run's `<base>.runwrap.log`; the wrapper's door below; the bench summary |
| `"$_mb_py" -I mb_monitor.pyz ending OUTPUT [--stderr FILE] [QUESTION]` | `out-of-time`, by exit status (0 yes, 1 no, 2 unreadable); `advice`, the advice for the cause in words (exit 1 for none); with no question, the ending in words | the run script's `_mb_ending`: its failure hint (`execution/running-a-job.md` § 3.5) |
| `run_status(run_dir, basename, *, launch=, launched_in=)` | a run's state, from its outputs' endings, how it ended — `runrecord.ending`, the one door — and its `run.json`; each output's ending read once per version of the file (its size and modification time, `_run_ending.ending_of`), and an output that states how it ended takes its own parse's reading (`keep_reading`, through the one read, `siesta_reader.read_output`), so a run asked about again and again — a Results viewer following it — costs a look at its folder, and a load reads its file once | `execution/running-a-job.md` § 4.2 |
| the registered parsers (§ 3) | frames, energies, forces — and the same `run_state` and `scf_converged`, from the same grammar | callers that want the arrays |

SIESTA's lines are read one way. The registered parser builds its Frames from
the reading pass (§ 4a); `ending_of` asks the same pass for the ending alone,
because a whole run reading is too much to reach one string. Every row the
catalogue calls run output (`runfiles.WRITTEN`'s `output` column) names its
`ending` reader, checked when the catalogue loads, so a role with no reader
stops the first import, not a status poll of a running job.

**One vocabulary per layer**, each mapped from the one below:

| a file's `run_state` | a directory's `run_status` — state · detail | the monitor, once the PID is gone |
|---|---|---|
| `ended` | `running` · *the engine's output ended; the job has not concluded* — until the job concludes: `finished` when it exits 0, `failed` when its job says it ended (its scheduler's own line, or the answer written once into its launch record) or the monitor's record says it was stopped (`running-a-job.md` § 4.2) | `finished` (rc 0) / `failed` |
| `stopped` | `failed` · stopped before its end | `failed` |
| `out_of_memory` | `failed` · out of memory | `failed` |
| `running`, `unknown` | `finished` or `failed` by the `.concluded` code; without one, `failed` when its job says it ended — · stopped by the scheduler: *its words*, from its scheduler's line in the job's error file (`execution/scheduler.md` R16), or the answer about its job written once into its launch record, in that answer's words — else `failed` · stopped before its end, no exit recorded, when the monitor's closing record says its process went; else `running` | the directory's answer, asked after it writes that record |
| — no output yet | `pending` (no `run.json`) · `queued` (launched, its start not begun) · `running` · *started, no output yet* (its session log) — each `failed` as above when its marker, its job or its monitor says it ended: a run whose job ended before its start began, · *never started: …*; one started and silent past its wall, · *stopped before its end: nothing was written for longer than its wall …* (`execution/running-a-job.md` § 4.2) | — |

While the PID lives the monitor says `running` (`execution/run-reports.md` § 2.3).

**Worked examples** — the lines, and what `ending_of` answers for an `.out`
holding them:

```text
MaxSCFIterations 3 · SCF.MustConverge .false.          a capped benchmark
  SCF_NOT_CONV: SCF did not converge in maximum number of steps.
  >> End of run:  25-AUG-2026  10:12:03
  -> run_state "ended", scf_converged False, cause None

the same cap under SCF.MustConverge, SIESTA's default
  SCF_NOT_CONV: SCF did not converge in maximum number of steps (required).
  Stopping Program from Node:    0
  -> run_state "stopped", cause "scf_not_conv", error_message the SCF_NOT_CONV line

propor's refusal of the orbital distribution
  propor: ERROR: IMAX = 0
  Stopping Program from Node:    3
  -> run_state "stopped", cause "propor: error" -- the first fatal line; the rest is die's cascade

TranSIESTA's own check of a lead, as the device starts
  Electrode connectivity is not perfect, refer to the manual for achieving a perfect electrode.
  Stopping Program from Node:    0
  -> run_state "stopped", cause "stopping program from node", error_message the reason
     -- what it may mean: a lead's Hamiltonian reaches past its neighbouring cell ...
```

## 3. The registry + public API

`molbuilder/parse/__init__.py` re-exports the ABC, the registry, the errors and
five results (`TrajectoryResult`, `StructureResult`, `SidecarResult`,
`InstrumentResult`, `EngineParamsResult`); `TransmissionResult`,
`DielectricResult` and `EigenvaluesResult` are imported from
`molbuilder.parse.types`. The dispatch
lives in `registry.py`.

```mermaid
flowchart TD
    P["parse(path)"] --> D["detect(path)"]
    D -->|"path is a file"| FP["the ONE FileParser whose<br/>can_parse is True"]
    D -->|"path is a directory"| DIR["raise UnknownFormatError<br/>(a run folder is the run door's)"]
    D -->|"none match"| ERR["raise UnknownFormatError<br/>(lists every parser + hints)"]
    D -->|"two or more match"| AMB["raise AmbiguousFormatError<br/>(registration order is NOT precedence)"]
    FP --> R["ParseResult"]
```

| Function (`registry.py`) | Does |
|---|---|
| `detect(path)` | return the FileParser whose `can_parse(path)` is `True`; a directory is refused by name — a run folder is the run door's (`runs.folder_answer`, § 5); `UnknownFormatError` if none match — listing every registered parser with its hint, and each parser's foot-gun nudge — / `AmbiguousFormatError` if more than one does, naming the parsers that claim it |
| `directory_refusal(path)` | the one sentence a folder is refused with where one file of a run is read — `detect`'s refusal, and what the command line's file readers (`watch parse`, `watch tail`, `runtime-info`) print before reading, exit 2, `watch tail` before its poll; the folder named by its resolved name, so `.` gives its own |
| `parse(path)` | `detect` + `parse` in one call |
| `register(parser)` | add a parser at module-init time (idempotent; not for runtime registration) |

**One layer a notebook imports — the post-processing layer,
`molbuilder.postprocess`** *(the user, 2026-10-23: "this has to be part of
the module … that the user would be able to import and use as a unified
layer for post-processing")*. This package is floor 1 and knows no
calculation, so the layer sits above it and above the run door, and only
gathers what is already there, one import for a person's script:

| name | what it is, and whose |
|---|---|
| `parse(path)` | the registry's parse, with whose order it is (`atom_index.parsed`): an engine's file, a run's file → its result, **in the file's own order, the map on the answer** (`result.atom_index_map`, on a reading of a structure or of a run's steps, each `Structure` on it carrying the order record of the pair or run that holds the file, [`model/overview.md`](?doc=model/overview.md) § 2.2b) — a TBtrans data file handed its run's map by the atom index (`atom_index.parsed`), which knows the run, so the reading it keeps states both columns (§ 5e) |
| `read_steps(path)` | the steps a run finished, **in the user order**, from its output (`.out`, `.molwatch.log`: `runfiles.run_output_roles`) or its folder, which asks the run door's choice (`runs.openable`) and, where that is a result holding no step (a PySCF vibration's), the run's own output that holds them, the engine's account before its progress log (`runfiles.result_roles`): `elements` (chemical symbols), `positions_ang` and `forces_ev_per_ang` by step and atom, `energy_ev`, `max_force_ev_per_ang` and `max_force_free_ev_per_ang` by step, `charges_e` by partition, step and atom, `stress_voigt_kbar` by step and component, `final_energy_ev`, `relaxation` (§ 5b.1), `held_atoms`, `first` and `last` as `Structure`s with the run's labels and box, `applied_offset_ang`, `atom_index_map`, `run_state`, `scf_converged`, `scf_rows` (each step's SCF rows, its engine's columns) and `scf_criteria`, `said`, `output_file` (`runs.steps_at`). A log's input geometry, a step still being computed and one the run stopped inside are no steps; a path that is not there, a file the run does not write its steps into, a result that holds none, and a run that has finished none are refused by name (`RunStepsError`) |
| `list_runs(calculation)` | the ladder's (`jobset.runstatus.runs_of`): every run of a calculation, as folders, stage by stage and each stage's starts in turn: the ladder's order, not always the order they ran in |
| `openable(folder)` | the run door's choice (`runs.openable`, § 5): `(path, trail)` — the file a viewer opens in a run's folder, the run's result (a vibration run's `<label>.spectra.json`), as the Results tab opens it, `None` where there is none; `trail` how it was chosen |
| `read_structure(path)` | a structure pair through the codec's read, **in the user order** — an engine's record (a calculation's `junction.xyz`) put back through its order record — as `(structure, atoms, said)`: `atoms` the atom index map of the structure returned (an engine's record's map relisted by user index, `AtomIndexMap.as_listed_by_user`), `said` what the read says, a line each ([`model/overview.md`](?doc=model/overview.md) § 2.2a, I8; § 2.2b) |
| `atom_index_map(path)` | `atom_index`'s: which index a file's atoms are listed by, and both indices of each ([`model/overview.md`](?doc=model/overview.md) § 2.2b); where nothing states them, refused by name (`AtomIndexUnknown`) in words true of the path, with the way on — a run kept without its deck (a carried run) names its result, a file molbuilder wrote, which states its own; a run of points' root names its points; a folder that is no run names the runs below it |
| `read_xv(path)` · `read_xv_cell(path)` | the coordinate readers' (`parse.coords`): SIESTA's own `.XV`, read alone: the structure **in the engine's order, listed by engine index** — row `i` is SIESTA's atom `i`, not your atom `i` where the run sorted them (a transport calculation's seed, device and transmission runs; a SIESTA vibration's runs) — and the cell, tolerating a corrupt atom list. `atom_index_map(path)` is the way to your atoms |
| `projects_root()` · `project_dir` · `topic_dir` · `structure_dir` · `list_projects()` · `list_topics(project)` · `list_structures(project, topic)` | where a calculation is: the tree's own functions (`projects`) ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.5), each name checked; `structure` means the calculation level |
| `read_transport_data(path)` | a transport calculation's data file, `<label>.transport.nc` (`transport.datafile.read_data_file`), with its atom index map |
| `read_spectra_data(path)` | a vibration result's data file, `<label>.spectra.nc` (`spectra.datafile.read_spectra_data`), with its atom index map |
| `read_steps_data(path)` | `stepsdata`'s (`stepsdata.read_data_file`): a calculation's runs and their steps — an optimization's `<label>.optimization.nc`, a vibration's `<label>.steps.nc`, what an export writes — its groups `/runs`, `/steps`, `/steps/scf` ([`model/datafiles.md`](?doc=model/datafiles.md) § 9.5), with its atom index map |
| `infrared_view(path, *, direction=None, partition=None, activity_share=None)` | from a folder of the vibration calculation — its run's, or another read as the run it names, said first in the view's `said` and in what that run then refuses (`NamedResult.refusals_name_the_run`) — or either result file (`vibration_frames.result_file_of`, [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1): the infrared the spectrum viewer derives: on a SIESTA result, the free atoms' — the atoms the vibration moved — from their charges, by partition (Hirshfeld when unsaid); on a PySCF result, the whole system's, from the dipole change it stored — along the direction where atoms are held, its orientation average where none is — no partition named (`spectra.infrared`, [`engines/vibration.md`](?doc=engines/vibration.md) § 4.6, § 5.10 ②) |
| `read_optical_data(path)` | a SIESTA vibration's optical calls' data file, `<label>.optical.nc` (`spectra.optical_data.read_optical_data`), with its atom index map |
| `raman_view(path, *, laser_nm, broaden_ev=None, activity_share=None, cut_ev=None)` | from a folder of the vibration calculation or either result file, as `infrared_view` (`vibration_frames.result_file_of`): the Raman of a SIESTA vibration at a laser, from its optical calls' data file: the spectrum viewer's one derivation (`spectra.raman.raman_view_of`, [`engines/vibration.md`](?doc=engines/vibration.md) § 5.11, part 10); with `cut_ev`, its spectra cut there (§ 5.12) |
| `raman_stages(calculation, *, laser_nm, broaden_ev=None, activity_share=None)` | a SIESTA vibration's calculation, named by its folder or any folder or file inside it (`calculation.at`): its Raman across its *Refine Raman* stages, the Results tab's table (`spectra.raman_stages.raman_stages`, [`engines/vibration.md`](?doc=engines/vibration.md) § 5.12, item 5) |
| `read_raman_order(stage)`, `next_optical_call(run)` | a stage's `raman-order` weights as its run reads them (`siesta.vibration_phases.stage_weights`), and the optical call a run walks next -- each named by its folder or any folder or file inside it, a path not there refused -- as its index records it (`vibration_phases.recorded_next`; § 5.12, item 4 there) |
| `read_raman_data(path)` | an exported Raman view, `<label>.raman.nc` (`spectra.raman.read_raman_data`): its numbers, each mode's row, the Raman step and the cut |
| `read_chart_data(path)` | what one chart drew, `<label>.<chart>.nc` — the chart's own Export's file (`chartdata.read_data_file`, [`model/datafiles.md`](?doc=model/datafiles.md) § 9.7): its attributes, `chosen` the record of what was chosen, and every group by its path, a row per curve |
| `export(calculation, to, *, fmt="netcdf", **asks)` | the one road to an export on disk (`calculation_export.export_into`), as `molbuilder jobset export` and the Results tab's Export make it: `calculation` its folder or any file or folder inside it — a vibration's export of the run the path names, said ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.11, part 10) — `to` a folder outside it, `asks` its kind's by their names in the kind table; answered as a `WrittenExport` (`path`, `files`, `size`, `said`), nothing written into the calculation ([`model/datafiles.md`](?doc=model/datafiles.md) § 5a); a path in no calculation — a result file copied out of its run — refused by name in the calculation door's words, the command's and the page's too (`calculation.at`, `NotACalculation`): a file is read alone, by its own reader |
| `RAMAN_STEPS` · `raman_step_q(rule, mode_rows, *, delta_ang, frequency_cm1, has_imag, zero_point_fraction=None)` · `raman_step_words(rule, *, delta_ang=None, zero_point_fraction=None, imaginary_modes=())` | `vibration`'s, handed on: SIESTA's Raman step — its two rules, a mode's push $\delta Q$ by a rule and the rule it was taken by, and the step in its one wording ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.11, part 9) |
| `activity_classes(modes, *, activity_share=None)` | `spectra.derived`'s: each mode's `ir_active`, `raman_active` and `activity_class` from the rows a vibration result states, at the share asked (its default when unsaid) — the classes the load door serves ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.6) |
| `degenerate_set_totals(values, sets)` | `vibration`'s: each degenerate set's total of a per-mode number — `values` `{mode number: number}`, `sets` a vibration's `degenerate_sets` — the same in every turn of the set ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.5, § 6.11, part 6) |
| `pdos(data_file, point, *, atoms=None, labels=None, regions=None, orbitals=None)` | the transport package's (`tbtnc.pdos_from_files`): a transport point's PDOS of a mixed selection — atoms, labels, regions — from its data file and the digests it names beside it, summed as the report sums ([`engines/transport.md`](?doc=engines/transport.md) § 2a.12, *A PDOS of the atoms you choose, from the files*) |
| `reaveraged(path, chain_or_distribution)` | an analysis of a mode's own frame set's transport results, from its data file `<label>.transport.nc`, averaged for another state than the set's — a chain of steps or a distribution — nothing written: two calls joined, no rule of the layer's — the motion toolkit's weights of the set's rows (`weights_for_set` below, on `frame_rows`) and transport's averaging of the file's frames at those weights (`frame_average.averaged_at`, each voltage by the record's own rule); answered as `{bias_v, energy_ev, transmission, conductance_g0, conductance_change_percent, weights, said, assumptions}` — at each voltage the averaged T(E), G/G0 at E_F and its change in per cent of frame 0's, NaN where it has none; `weights` the one weights result, `dist.PointWeights`; `said` the weights' words then the average's; `assumptions` transport's own, then the set's, for the state it was written for. The binding's rule, what is said and what is refused are the toolkit's ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 2, § 7; [`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md) § 3.2) |
| `write_frame_set(path, frames_or_snapshots)` · `write_frame_set(path, positions_ang, weights, *, vibration, rows=(), frame_rows=(), frame0_rows=None)` | the motion toolkit's one frame-set writer (`vibration_frames.write_frame_set`): a mode's frames, a snapshot set, or a person's own frames written as a frame-set pair a transport calculation cites, answered as `Written(path, n_frames, said)` ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 5) |
| `read_frame_set(path, *, vibration=None)` | the toolkit's reader (`vibration_frames.read_frame_set`): a written set back as written, every frame, frame 0 included — `Frames`, `Snapshots` or a person's frames (`FrameSet`) — its vibration the one given, or the run its `vibration_run` row names reopened by `vibration_frames.vibration_of_run` ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 5) |
| `frame_rows(data_file)` | a transport data file's frame-set rows — the structure's and each frame's, as the frame set wrote them — read from the structure it cites (`structure_json`) through the structure's door (`frameset.read`), answered as its `FrameRows` — `structure`, `frames`, `weights`, `warnings`, `value(name, frame)`, `meaning(name, of_frames=False)` — or `None` for a junction that states no rows at all, of one frame or of many (`frameset.read`) ([`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md) § 3.2) |
| `averaged_at(data_file, weights)` | transport's averaging of a data file's frames at weights a person gives (`frame_average.averaged_at`, handed on): each frame's results read from the file, averaged at the weights — one finite number per frame, frame 0 first, summing to 1 ([`model/structure.md`](?doc=model/structure.md) § 2.2f's rule) — each voltage by the record's own rule, nothing written ([`engines/transport.md`](?doc=engines/transport.md) § 2a.12) |
| `with_weights(structure, weights)` · `equal_weights(structure)` | the frame set's weights assigned (`frameset.with_weights`, `frameset.equal_weights`, handed on): a new structure, each frame's `weight` row set — the weights given, or $1/F$ on every frame, frame 0 included — refused by the weights' rule, and one structure, which has no frames to weigh ([`model/structure.md`](?doc=model/structure.md) § 2.2f) |
| `weights_for_set(rows, chain_or_distribution)` | the motion toolkit's weights of a mode's own set's rows for a state (`vibration_frames.weights_for_set`, handed on): `rows` as `frame_rows` reads them, the chain or distribution placed on the set's mode, an open start the set's own temperature; answered as a `dist.PointWeights` (`weights`, `beyond`, `exact_to_degree`, `own`, `below_zero`, `said`). The rule, what is said first and what is refused are the toolkit's ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 2, § 7) |
| `vibration(path)` | a vibration result's modes to compute with — a `vibration.Vibration`, each mode a `vibration.Mode`, the molecule's motion and its snapshots from it (`v.motion`; the modes that move a list, or chosen in steps, `v.mode_selection().window(low_cm1, high_cm1).only([…]).add([…]).drop([…])`, each step acting on what the step before left) — from a folder of its calculation or its result file, the toolkit's one door telling them apart (`vibration_frames.vibration_of`): a result file through its reader (`sidecars.spectra.read_vibration_result` → `SpectraResults.vibration`, `v.result_sha256` the JSON's whichever file, `sidecars.spectra.result_sha256_of`), a folder through the run door as the run it names (`vibration_frames.vibration_of_run`: the run, the JSON's sha256, the structure, frame 0's relaxation record or why none, and `v.said` which run was read where the folder is not its own — a folder inside the run, its stage's, its calculation's — said first, too, in what that run then refuses, [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1): each atom's move for a coordinate and back, a state's density, moments, spread and frames, the mode at another frequency, in the user's order; which call takes the record's temperature when given none: the toolkit's table ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 2) |
| `outermost_move(path, *, mode, chain_or_distribution, nodes=None)` | the motion toolkit's (`vibration_frames.outermost_move_of`, `vibration` joined to it, no rule of the layer's): a vibration's mode — its run's own folder or its result file, read as `vibration` reads it; a bare number cannot say which run it read, so the toolkit's door refuses a vibration read from another folder of the calculation (its stage's, its own, a call's) by name, naming the run's folder to give, `vibration(path).said` saying which run a folder names — the mode by its number — bound to the chain or distribution (an open start the vibration record's temperature), and how far a frame set of that state moves the atom that moves most at its outermost frames, for a `nodes`-point rule (3 when unsaid), in Å ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 5; [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4); `None` for an imaginary mode, what binding refuses refused |
| `Oscillator(frequency_cm1)` | one harmonic oscillator of a frequency — its zero-point amplitude, its quantum, Bose–Einstein's mean number of quanta and its inverse, the classical spread (the manual: [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9.1, module 1) |
| `states` | a mode's state built in steps (`oscillator_state`) — the starts `ground()`, `level(n)`, `thermal(...)`, `classical_thermal(...)`, the events `.add_quantum()` and `.remove_quantum()`, and `chain.on(oscillator)` → the state, its list of chances and its mean (the manual: [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9.1, module 2) |
| `dist` | one coordinate's distribution (`distribution`) — `dist.of_state(state)`, or a person's own `Gaussian`, `QuantumAdded`, `Level`, `LevelList`, in the unit they are given, or any of them in another unit (`d.scaled(s)`, `dist.Scaled`) — its density, averages, quantile, own frames, draws, weights for points placed elsewhere (`dist.PointWeights`), its words and its record (`to_record`, `dist.from_record`) (the manual: [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9.1, module 3) |
| `oscillator` | one harmonic oscillator's mechanics on a wavenumber, its levels' wavefunctions, densities and averages, and the ladder and position operators (the manual: [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9.1, module 1) |
| `sampling` | random streams and the statistics of results at the weights given — `normal_stream`, `mean_with_error`, `pair_means`, `even_odd_parts` (the manual: [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 9.1, module 4) |

`from molbuilder.postprocess import parse, atom_index_map,
read_transport_data` — molbuilder's own doors ask the same functions at
their own floors; nothing in the layer is a second reader, **and it adds no
rule of its own: each name hands its question to the doors that own it** —
named in its row — and returns their answer, at most joining two (a data
file and its atom index map; a structure in your order and that order's
map) — a keyword unsaid left to its owner's default, never a copy of it.
Every file it
opens, it opens through the one door, one access a handle (§ 5e, *One door
for every NetCDF file*). It imports with
the notebook env's packages alone ([`web/jupyter.md`](?doc=web/jupyter.md)
§ 7), and the worked examples a person starts from are the post-processing
documents ([`engines/optimization-postprocessing.md`](?doc=engines/optimization-postprocessing.md),
[`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md),
[`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md)).

**Errors** (`errors.py`), on a `ParseError` base: a parser's refusal of the
file it was handed, `FileUnreadable`, which carries the mark of a file its
reader cannot read (`persist.FileRefused`, § 6); and the registry's
`UnknownFormatError` and `AmbiguousFormatError`, no file's refusal, which
carry none.

*A row names the function, never a line number: a line number measures where
a thing sits and rots on the next edit of a file this document does not own.*

### Using it — worked examples

**Parse a file** — detect + read, narrowing on `result_kind`:

```python
from pathlib import Path
from molbuilder.postprocess import parse    # the layer a script imports (§ 3)

r = parse(Path("projects/BDT/optimization/BDT.out"))
r.atom_index_map.listed_by                   # 'engine_index': whose order it is
if r.result_kind == "trajectory":            # a SIESTA / PySCF / molwatch .out
    # A SIESTA run's last frame is its final geometry, with no energy of its
    # own: the last energy is on the frame before it.
    print(next(f.energy for f in reversed(r.frames) if f.energy is not None))
    print(r.run_state)      # § 2b: "running"|"ended"|"stopped"|"out_of_memory"|"unknown"
    print(r.scf_converged)  # True | False | None -- a FACT, not a verdict
elif r.result_kind == "structure":           # a .XV / *_optimized.xyz / a saved pair
    print(len(r.structure.elements), r.cell)  # atom count, 3×3 cell or None
```

**A run's steps, in your atoms' order** — `parse` answers the file as it
stands; a run that sorted its atoms lists them by engine index, so ask this
whenever a row should be one of your atoms:

```python
from molbuilder.postprocess import read_steps

steps = read_steps("projects/BDT/optimization/BDT/01_coarse/run-0")
steps.positions_ang[-1, 0]     # your atom 0, at the last step, Å
steps.forces_ev_per_ang[0, 0]  # the force on it at the first step, eV/Å; NaN if none
steps.final_energy_ev          # the last energy of a finished step, eV
steps.relaxation["converged"]  # its largest force within its tolerance; relaxation is None for a run that relaxed nothing
steps.last                     # the last geometry, a Structure: labels, box, your order
```

The worked examples for each kind are the post-processing documents:
[`engines/optimization-postprocessing.md`](?doc=engines/optimization-postprocessing.md),
[`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md),
[`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md).

**Read a sidecar:**

```python
r = parse(Path("water.molstruct.json"))       # -> SidecarResult
print(r.schema, r.payload)                     # e.g. "molstruct/v17", {...}
```

**Ask how a run directory is doing** — not a parse, a small verb over
several parses (`running-a-job.md` § 4.2):

```python
from molbuilder.parse.dirs import run_status        # the package's door (R-RO2)

st = run_status(Path("projects/BDT/optimization/01_relax/run-0"), "BDT_01_relax")   # the run's stem
st.state, st.detail          # ("finished", "ended, exit 0") -- a RunStatus
st.active_source             # "BDT_01_relax.out"
```

**Extract the reserved blocks from a `.fdf` / `.py` body** — **not this
package.** The blocks are molbuilder's own, read by their grammar's module,
`deck_record` (which travels beside a job):

```python
from molbuilder.deck_record import extract_atom_metadata, read_provenance_block

extract_atom_metadata(fdf_text)   # the block dict, or None if absent
read_provenance_block(fdf_text)   # the PROVENANCE block, or None
```

**Skip detection when you already know the type** — call the parser class's
`parse()` directly. *(Never to build a run's structure: that asks the run door,
§ 5.3 — decided 2026-10-14, `model/overview.md` § 2.2a.)*

---

## 4. Package layout

```
molbuilder/parse/
├── base.py        # the ABC                   (FileParser)
├── types.py       # ParseResult + 8 subclasses + ParseWarning
├── registry.py    # _FILE_PARSERS, detect/parse/register
├── errors.py      # ParseError, FileUnreadable, UnknownFormatError, AmbiguousFormatError
├── contract.py    # what a DIRECTORY records about itself:
│                  #   contract_of  — the electronic contract its deck states (§ 5b)
│                  #   relaxation_of — what the run did to its geometry (§ 5b.1)
│                  #   *_record_said — each record in words, its writer's (§ 5b, § 5b.1)
│                  #   engine_of    — WHICH ENGINE RAN (`running-a-job.md` § 4.2)
├── fdf.py         # a SIESTA deck read back, by fdf's own label rule
├── _log.py        # parse-side logging helper
│
├── engines/       # engine output → FileParsers, over the reading layer (§ 4a)
│   ├── siesta.py · pyscf.py · molwatch.py   # registered → TrajectoryResult
│   ├── xyz.py                 # registered: any other XYZ with no sidecar, read alone → TrajectoryResult (below)
│   ├── siesta_fdflog.py       # registered: fdf.<stamp>.log → EngineParamsResult (§ 5d.3)
│   ├── siesta_mdnc.py         # registered: a run's .MD.nc — sibling upgrade (§ 5a)
│   ├── siesta_grammar.py      # SIESTA's lines, FC steps, charges (§ 5d.5)  ─┐
│   ├── molwatch_grammar.py    # the progress log's lines                     │ stdlib;
│   ├── siesta_reader.py       # SiestaReader — the SIESTA reading pass        │ travel in
│   ├── molwatch_reader.py     # MolwatchReader — the progress-log pass       │ mb_monitor.pyz
│   ├── _section_rules.py      # the line-rule engine both passes run on      │ (§ 4a)
│   ├── _run_ending.py         # HOW A RUN ENDED — one reader per role (§ 2b) ─┘
│   ├── siesta_frames.py       # the reading made Frames, the parser's one conversion — numpy; travels in mb_vibration.pyz (§ 4a)
│   ├── tbtrans.py             # TBtrans's loop in words · its k-averaged text files (§ 5e) — not registered; travels
│   ├── tbtrans_nc.py          # registered: a TBtrans data file → TransmissionResult, its reading kept beside it (§ 5e)
│   ├── siesta_epsimg_reader.py # SIESTA's .EPSIMG, its one reader — numpy; travels in mb_vibration.pyz (§ 5f)
│   ├── siesta_epsimg.py       # registered: an optical calculation's spectrum → DielectricResult (§ 5f)
│   ├── siesta_eig_reader.py   # SIESTA's .EIG, its one reader — numpy; travels in mb_vibration.pyz (§ 5g)
│   ├── siesta_eig.py          # registered: an SCF's eigenvalues → EigenvaluesResult (§ 5g)
│   ├── transiesta.py          # where a run is, in words (§ 2b `doing`) — not registered; travels
│   ├── siesta_contract.py     # a SIESTA deck's settings, for the recorded contract (§ 5b)
│   ├── siesta_record.py       # the `.out`'s record fields: build, launch, solver, pseudopotentials, TBtrans's loop (§ 5d.1b)
│   ├── siesta_fc.py           # SIESTA's .FC force constants, for the vibration kind
│   └── _helpers.py            # TrajectoryResult → the viewer's dict
│
├── coords/        # geometry files → StructureResult (FileParsers)
│   ├── siesta_xv.py           # .XV (+ cell)
│   ├── pyscf_geom.py          # *_optimized.xyz
│   ├── pdb.py                 # .pdb
│   ├── pair.py                # a .xyz with its .molstruct.json, read whole through the codec (below)
│   └── _helpers.py            # StructureResult envelope · the codec's read, wrapped as a parser's FileUnreadable
│
├── instruments/   # what the WRAPPER measured → InstrumentResult (FileParsers, § 5c)
│   ├── reports.py  # registered reports-log: the listener's reports/<user>.jsonl; read_reports answers GET /api/notify/reports; report_of, the one rule of what reads, the clean-up asks too
│   ├── scf_timing.py · monitor.py · util_csv.py
│   ├── scf_timing_rows.py     # the timing log's rows, by phase — stdlib, travels (§ 4a)
│   ├── utilisation.py         # the § 5a resolver: monitor's means over the csv's
│   └── _helpers.py
│
├── sidecars/      # molbuilder JSON sidecars → SidecarResult (FileParsers)
│   ├── molstruct.py · spectra.py · transport.py · fc_sweep.py · notified.py
│   ├── run_points.py          # registered `run-points-json`: a run of points' index, read through
│   │                          #   its one reader, `runpoints.read_index` (execution/runs-of-points.md § 2.3)
│   └── _helpers.py
│
└── dirs/          # what a run folder's files say, read on floor 1 (§ 5)
    ├── rundir.py              # openable_in (a folder read without its run) · run_state_of
    ├── job.py                 # run_status → how a run directory is doing — stdlib, travels
    ├── record.py · setup.py   # run_record → the run record (§ 5d)
    └── run_info.py            # run_info → the `info` block (composer)
```

**Each XYZ file is read by the reader that is for it, by its name — and a pair by its sidecar**:
geomeTRIC's `<stem>_geom_optim.xyz` by `pyscf`, with its run's progress log
and the engine's own log, named on the stem its name begins with (§ 5.3); a
PySCF deck's `<label>_initial.xyz` and `<label>_optimized.xyz` by
`pyscf-geom`; a `.xyz` with its `.molstruct.json` beside it — a saved
structure or frame set, a calculation's `<label>.source.xyz`, a transport
calculation's `junction.xyz` — by `structure-pair` (`parse/coords/pair.py`),
read whole through the codec's one read door, every frame, as a
`StructureResult`: the pair is the file, and its box, labels, `info` and order
record are its sidecar's ([`structure.md`](?doc=model/structure.md) § 2.3;
the user, 2026-11-10: *read the pair whole*); any other XYZ — SIESTA's
`<label>.xyz` and `.ANI`, another tool's file — by `xyz`
(`parse/engines/xyz.py`), one frame or many, read alone: each frame's atoms
and positions, as a `TrajectoryResult`, and nothing from its comment line,
which is free text. A viewer of a run's frames — the `watch` verbs, the
trajectory route — refuses a pair by name, as it refuses a `.pdb`: a saved
structure is no run's frames; a file uploaded to the trajectory route comes
alone, with no sidecar beside it, and is read by `xyz`. What makes a file an XYZ — a positive atom count, a
comment line, atom lines of a symbol and three numbers — is `xyz`'s one
check, which `pyscf` reads with too; `xyz` and `structure-pair` ask one question of a file, whether it is an XYZ no reader claims by its name (`unclaimed_by_name`), and split such files by the sidecar. `Structure.from_xyz` reads an XYZ for
building ([`structure.md`](?doc=model/structure.md)). **A deck's initial coordinates
are not read at all**: a viewer's starting structure is the trajectory's frame 0,
from the same file every later frame comes from.

### 4a. The reading layer — one grammar, one reading pass, every reader

**Every line an engine prints has ONE reader.** A format's lines — each pattern
and the function that reads its values — are a grammar table; the format's
reading pass walks a file with it; and everything that reads that format asks
the pass or the table. Three hand-kept patterns for one SCF row is how
TranSIESTA's NEGF loop went unseen by all three at once.

```mermaid
flowchart LR
    SG["siesta_grammar<br/>SIESTA · TranSIESTA · TBtrans lines"]
    MG["molwatch_grammar<br/>the progress log's lines"]
    EL["pyscf/end_lines<br/>the PySCF decks' end lines"]
    SR["SiestaReader"]
    MR["MolwatchReader"]
    RE["_run_ending<br/>ending_of"]
    TR["scf_timing_rows"]
    SG --> SR
    MG --> MR
    SR -->|"finish(): the ending alone"| RE
    MG -->|"the footer"| RE
    EL --> RE
    SG -->|"row pattern, rendered into awk"| TEE["the wrapper's SCF-timing tee"]
    TEE -->|"<stem>.scf-timing.log"| TR
    SR -->|"finish()"| PA["the registered parsers → TrajectoryResult"]
    MR -->|"finish()"| PA
    MR -->|"read_log(path).finish()"| SIB["geomeTRIC's trajectory beside the log (§ 5a) · the atom index door"]
    MG -->|"the stamped SCF rows"| TR
    SR -->|"now(), fed as the file grows"| MON["the monitor"]
    SR -->|"now(): TBtrans's loop, said by tbtrans.loop_words"| REC
    MR -->|"now()"| MON
    TR --> MON
    RE --> RS["run_status"]
    RS --> MON
    RS --> REC["the run record (§ 5d)"]
    RE -->|"mb_monitor.pyz ending"| WR["the wrapper: failure hint"]
```

* **The reading pass is the parser, minus the arrays.** It keeps every rule and
  all the parser's state as plain Python records; the registered parser feeds
  it the whole file and builds Frames from `finish()`. So the Results tab and a
  report sent at 3 a.m. cannot say different things about one file. **The
  arrays are one conversion too**: a SIESTA reading becomes Frames and the
  parser's `TrajectoryResult` by `siesta_frames.trajectory_of` — numpy,
  travelling in `mb_vibration.pyz` with the result types (`parse_types`
  beside the job) — which a SIESTA vibration's record step asks of its
  `relax` call's output as well (§ 5b.1), so the record it writes into the
  run's index and the one a viewer makes of the same output count the same
  steps.
* **Stdlib only, and it travels.** The grammars, the passes, `_section_rules`,
  `scf_timing_rows`, `_run_ending`, `tbtrans` (TBtrans's loop in words, § 5d.5),
  `wrapper_log`, `monitor_log` and `dirs/job.py` import
  nothing of ours but each other, `transiesta`, `runfiles`, `identity`,
  `report_fields` (the span rule's words), `engine_atom_index` (the held atoms'
  numbering), `trajectory_log.keys`, `pyscf/end_lines`, `parse/fdf` with
  `constants` and `units`, and the floor every reader a catalogue row names is
  resolved through (`runfiles.reader` → `runpoints.part`, with `calcdirs`,
  `paths`, `persist`, `runrecord`, `quantities`) — each module naming what it
  needs beside it in its `TRAVELS_WITH`. They ship inside
  `mb_monitor.pyz` beside every job (`runwrap.members`), each
  importing the next from the package or from the bundle; what the monitor
  reads through them is [`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.3's.
* **A format of ours keeps its words in one module.** Its writer renders them and
  its reader's patterns are built on them, so a word reworded is reworded for its
  reader too: `trajectory_log.keys` for the progress log, `wrapper_log` for the
  session log, `monitor_log` for the monitor's two files (§ 5c).
* **The deck's echo is not the run speaking.** SIESTA copies its input between
  `*** Dump of input data file ***` and `*** End of input data file ***`,
  comments included, and every reader skips it (`siesta_grammar.input_echo_edge`);
  PySCF echoes its deck too, so its end lines are read at column 0.
* **What a step is, the output says** — `Begin <kind> = N` (§ 5d.5) — so no
  reader is told which calculation it is reading.

**The readers' API.** Both take a line at a time and can be asked at any moment:

| | `SiestaReader(*, warn=None)` | `MolwatchReader(*, stage=None)` |
|---|---|---|
| reads | a SIESTA-family `.out` | a `.molwatch.log`; `stage` picks a staged header's targets |
| `feed(line, line_no=None)` · `feed_text(text)` | one line without its newline · a whole text | the same |
| the file | `siesta_reader.read_output(path, *, warn=None)` | `molwatch_reader.read_log(path)` — each THE ONE WAY its whole file is read: line by line, each line fed with its number, as UTF-8; a reader fed and not yet finished, so every reader of the whole file reads one version of it one way — a progress log's footer alone is scanned by the ending reader (`read_conclusion`), its stamped SCF rows alone by the timing figures (§ 5c) |
| `now()` | where the run is, as read so far; commits nothing | the last finished step block |
| `finish()` | `{steps, live_scf, doing, lattice, run_state, scf_converged, phases, relaxed, cause, error_message, runtime_info, held, warnings}` — `held`, the 1-based atoms the output says the run held, and `runtime_info.frozen_atoms` the same atoms 0-based through the engine index API (`engine_atom_index`), stated here once for every reader of the pass; `runtime_info.system_label`, the label the run read; `runtime_info.scf_criteria` and `.scf_residuals` among them, and `.forces_not_computed` for a run that computes none — with the last forces and stress as `now()` states them (`max_force` · `max_force_all` · `stress_voigt_kbar`, or `forces_not_computed`, below); each step's `forces`, `max_force` (every atom's), `max_force_constrained` (the free atoms'), `stress_voigt_kbar`, and `charges` — `{hirshfeld, voronoi}`, every atom's partial charge in the deck's order, for each block the step printed (`Charge.Hirshfeld` / `Charge.Voronoi`), `None` where it printed none | `{blocks, engine, run_state, error_message, runtime_info}` — `runtime_info.scf_criteria` and `.scf_residuals` among them |
| also | `criteria(negf=None)` — each phase's `{column: {tolerance, unit, required}}` | `targets()` — the rung's convergence targets; its criteria are `molwatch_grammar.scf_criteria(runtime_info)` — `{"scf": {dE, \|g\|: {tolerance, unit, required}}}`, PySCF's `conv_tol` and `conv_tol_grad` as the deck read them back, in eV |

**What each SCF row measures is declared once an engine** — `siesta_grammar.
SCF_RESIDUALS` (dDmax, dHmax, a NEGF loop's dQ) and `molwatch_grammar.
SCF_RESIDUALS` (dE, \|g\|, and \|ddm\|, which PySCF reports and does not
converge on): each residual's name, its row key, its unit and the criterion
that bounds it. Both readers' `now()` read it, and `finish()` serves it as
`runtime_info.scf_residuals` — the transport record carries a rung's beside its
criteria — so every surface that shows an SCF draws and quotes what the run
declares ([`web/trajectory.md`](?doc=web/trajectory.md) § 3.0). **Each SCF
phase's words are declared beside them** — `siesta_grammar.SCF_PHASE_WORDS`
(*periodic*, *NEGF*), served by SIESTA's `finish()` as
`runtime_info.scf_phase_words`, carried by the transport record beside the
residuals and by the run's ending (`RunEnding.phase_words`) — so every surface
names each phase as the run does — the SCF plot, the convergence targets, the
progress line (`doing`), the monitor's status line, the Run panel (§ 5d.6) —
and none names one of its own; a PySCF run's rows state no phase, its one SCF.

`now()` states a key only when the output does:

| key | `SiestaReader.now()` | `MolwatchReader.now()` |
|---|---|---|
| `phase` · `cycle` · `energy` | the latest SCF row: `periodic` or `negf`, its iteration, its E_KS | — · the last step's last SCF cycle · the last step's energy |
| `dDmax` · `dHmax` · `dq` | the latest row's residuals, `dq` in the NEGF phase | — |
| `residuals` | {`dDmax`, `dHmax`, `dQ`: (value, tolerance, unit)}, each beside the tolerance its phase states | {`dE`, \|g\|, `ddm`: (value, tolerance, unit)}: dE and \|g\| beside PySCF's tolerances, in eV like the values; `ddm` has none |
| `step` · `step_kind` · `steps_done` · `step_moves` | from `Begin <kind> = N`: step N begins once N are done; whether that kind is a geometry move, by the grammar's `MOVES_GEOMETRY` — an optimizer's `opt. move` is; a force-constant displacement is not, nor an MD step, which no kind of molbuilder's runs (`execution/run-reports.md` § 2.2) | the block's index · — · the finished blocks, the preview excluded · `True`: every block is a geometry step (`molwatch_grammar.STEPS_MOVE_GEOMETRY`) |
| `max_force` · `max_force_all` | the latest step's — the one in flight once it has printed them, else the last that did, its stress with them — largest force component on the free atoms — those the run does not hold — SIESTA's `Max … constrained` — and over every atom, its plain `Max`; SIESTA prints both after every step's forces (`write_subs.F`), the two the same when nothing is held | the last step's · — |
| `forces_not_computed` | a TranSIESTA run that says it computes no forces (`ALL FORCES AFTER TRANSIESTA HAS RUN ARE WRONG`, below): the sentence every surface says in their place — and then no `max_force`, `max_force_all` or `stress_voigt_kbar`, nor any step's forces | — |
| `stress_voigt_kbar` | the latest step's stress tensor as SIESTA prints it — `Stress tensor Voigt[x,y,z,yz,xz,xy] (kbar)`, six numbers in that order | — |
| `criteria` · `targets` | per phase, as `criteria()` · the `redata:` limits | — · as `targets()` |
| `scf_cycles` · `last_cycle` · `scf_rows` | — | the last step's SCF cycles, its last cycle, all rows so far |
| `loop` | the program's own loop beside the SCF, as its output accounts for it — TBtrans's k-point × energy loop: its size, the spin passes it says it will make, and each pass begun — its channel, TBtrans's estimate while it runs, its measured time once it completed, its currents (§ 5d.5) | — |
| `done_pct` · `eta_s` | the pass underway's: TBtrans's share of that pass done, in per cent, and the time it says that pass has left — its latest progress line, its first estimate `0` per cent done; absent when no pass is underway, a completed pass's estimate ending with it | — |
| `doing` | where the run is, in words (§ 2b) | *SCF iteration N* |
| `transiesta` | a TranSIESTA device's set-up facts, `runtime_info["transiesta"]`'s, once any was read (§ 5d.5) | — |
| `part` · `scf_converged` | a part of the output that began with a line of its own and is underway — a row of `siesta_grammar.PARTS` by name (§ 5d.5), until the SCF's next row or the run's end; and the last SCF's verdict, `True` / `False` as its convergence line said — what the monitor says an ended SCF's facts by ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.8) | — |

The monitor feeds each file only what it gained since its last wake and picks
the pass by the file's ROLE — the reader its catalogue row names for `live`
(`.out` → `SiestaReader`, `.molwatch.log` → `MolwatchReader`), as its `ending`
reader says how a file ended (§ 2b) — and the words of a program's loop by the
same row's `loop_words` (`.out` → `tbtrans.loop_words`), so the summary line
names no program.

### 4b. What the SIESTA family's SCF lines mean

**One row per SCF iteration**, with the same columns in both loops under a names
row (`Src/write_subs.F`):

| column | what it is |
|---|---|
| `Eharris` | the Harris–Foulkes energy — the total energy estimated from the iteration's input density; it and `E_KS` meet at self-consistency |
| `E_KS` | the Kohn–Sham total energy of the iteration — the energy molbuilder reads, plots and reports |
| `FreeEng` | `E_KS − T·S`, the free energy at the electronic temperature: what the forces are consistent with when the occupations are smeared |
| `dDmax` | the largest change of any density-matrix element between the iteration's input and output — dimensionless, bounded by `DM.Tolerance` |
| `dHmax` | the largest change of any Hamiltonian element, in eV — `H(out) − H(in)` when mixing H, the change of `H(in)` from the last step when mixing the DM; bounded by `SCF.H.Tolerance` |
| `Ef` | the Fermi level in eV (two columns under `Spin.Fix`); for a transport lead, the energy the junction is read against |

The run states what must converge — `redata: Require <X> convergence for SCF`
and `redata: <X> tolerance for SCF` (`Src/read_options.F90`). `SCF Convergence
by <criteria>` says it did; `SCF_NOT_CONV:` says the iteration cap came first,
fatal when the line ends `(required)`.

**A TranSIESTA device runs two SCF loops in one `.out`:**

1. **Periodic** (`scf:`) — SIESTA's ordinary closed-boundary SCF, run first by
   default (`TS.SCF.Initialize diagon`; the output says *"transiesta:
   Initialization run using siesta"*). It only gives the open problem a
   starting density.
2. **NEGF** (`ts-scf:`) — the open-boundary loop: the leads enter as
   self-energies and the density is integrated along a complex energy contour
   ([`engines/transport.md`](?doc=engines/transport.md) § 2). Before each row
   TranSIESTA prints:
   * `ts-q:` — the charge in each region: the device `D`, each electrode `E<i>`,
     each electrode–device coupling `C<i>`, the buffer `B` — then `dQ`, the
     total's excess over the charge the cell should hold (and `Qup-Qdn` when
     polarized). A correct contour conserves charge: TranSIESTA's own tolerance,
     `TS.SCF.dQ.Tolerance`, defaults to 1/1000 of the non-buffer charge
     (`Src/m_ts_options.F90`).
   * `ts-Vha:` — the shift of the Hartree potential TranSIESTA subtracts to hold
     it fixed at the electrode plane (`TS.Hartree.Fix`, `Src/m_ts_hartree.F90`).
     `dhscf.F` applies it in the periodic loop too, so both phases print it; a
     healthy loop settles near one value.

**Why every figure is per phase.** The two loops solve different problems, so
the periodic loop converging says nothing about the NEGF loop. SIESTA prints
`SCF Convergence by …` at the end of each and takes one back with `SCF cycle
continued` — TranSIESTA's charge still off, or fewer iterations than
`SCF.MinIterations`. So convergence is per phase and the headline is the last
phase's (§ 2b); a device's energy is its NEGF phase's; and a rate is timed
within one phase, because the gap between the last periodic row and the first
NEGF row holds the switch and the whole first NEGF iteration (§ 5c).

```mermaid
sequenceDiagram
    participant O as a device output
    participant R as SiestaReader
    O->>R: build header, Running on N nodes, Start of run
    O->>R: transiesta - Initialization run using siesta
    loop periodic SCF
        O->>R: ts-Vha, then an scf row
    end
    O->>R: SCF Convergence by DM+H criterion
    O->>R: transiesta - Charge distribution, target = N
    loop NEGF SCF
        O->>R: ts-q names and values, ts-Vha, then a ts-scf row
    end
    O->>R: SCF Convergence, or SCF cycle continued
    O->>R: forces, Max, End of run
```

---

## 5. The directory door — the run door's, composed from this floor

A run directory is answered **one level up**: `molbuilder.runs.folder_answer`
(`execution/architecture.md` § 3.2, floor 2) composes the readers that live
here — `job.run_status` asked with its launch record (`rundir.run_state_of`),
the run record (`record.run_record`, § 5d), the registry per file — with what
only a reader of the calculation knows: what the folder IS, the description it
belongs to, the label its files are named on, and the run it speaks for.
`/api/results/dir` serves it. **A question that must see the whole directory
goes there; one that does not, does not**: `run_status` for one run,
`engine_of` and `runfiles.find` each have one home already. **It answers one
folder**: a view over several — a calculation root's ladder, a run of points
as a reader sees it — is floor 6's, served beside this answer by the route
(`execution/architecture.md` § 3.2).

### 5.0 The answer — one reader per field

| field | the question | who reads it |
|---|---|---|
| `place` | what the folder is — a run, a container, a run's scratch, or not ours — its calculation, and where it sits: what it is, its stage, run, trial and point (`calcdirs.where`, `execution/project-layout.md` § 1.4a, *Where am I*); `of_points`, whether it is a run of points' root, read with its view; `says`, what the page says of a folder with nothing of its own to open (`runs._PLACE_SAYS`) | the Results page (the empty state, § 1.4a) |
| `engine` · `openable` | which engine ran — the description's; which file the viewer loads | `/api/results/dir` → the Results viewer |
| `engine_words` · `noun` | the engine's words and the calculation's noun, from the engine and kind tables — each `null` where the folder names none | the Results heading (`web/presenters.md` § 2) |
| `status` | how it is doing (`running-a-job.md` § 4.2) — the run the folder speaks for, `null` for a container or a folder not ours | `/api/results/dir` — served, not yet shown for a run folder (`web/results.md` § 0.4) |
| `attempts` | what was tried | `/api/results/dir` → the refusal a person reads |
| `record` | what ran, with what, and how it went (§ 5d), its deck's `path` whole | `/api/results/dir` → the Run panel (`web/results.md` § 3a) |
| `files` | per file its whole `path`, its role, label, stage — read back with the run's label — whether a parser reads it, and what it is (`about`, the catalogue's line or *not written by molbuilder*) | the picker; the file card (`web/results.md` § 3b) |
| `report` | the file the folder opens when it lies outside it — a transmission run's, its calculation's report, `task.json`, as its kind's record declares (`execution/architecture.md` § 3.3) — as a `files` row with its `path`; `null` for every other folder. The point it opens it at is the point the folder is (`point_of`, floor 4) — at a run of points' root, its view's point at work's — served beside this answer (`views_of`, `execution/architecture.md` § 3.2) | the picker, which lists the report first; the file card (`web/results.md` § 2, § 3b) |

**What the directory IS decides what is asked of it** (`project-layout.md`
§ 1.4a). A container is not a run: no `status` and no `record`, though its own
product may still be `openable`. A run of ours is asked everything, even before
it has written a byte. A folder no calculation claims holds no run of ours:
its files are listed, the registry says what it can open, and nothing is
claimed or asked of it — none of its files is opened for the person
(`openable` is `null`); they pick one.

**`status["active_source"]` is a bare filename and `openable` is a path,
deliberately.** The status names which of the folder's outputs spoke — a name
in the folder it describes, `run_dir`, right beside it; `openable` is what a
reader opens — the Results viewer through the file door, `/api/results/dir`
sending it, and a report row's `path`, as they are. They answer different
questions (§ 5.1).

**No field is added without naming its reader in this table.**

### 5.1 `active_source` and `openable` are different questions

They look like one and are not, and conflating them is the trap this section
exists to mark.

- **`active_source`** (in `status`) is *whose run-state is this directory's
  status*. Only files that may speak vote: every engine stdout (`.out`,
  `.pyscf.log`), which exists because the process started, plus each
  `*.molwatch.log` **whose footer concludes the run** — a seeded log without a
  conclusion would otherwise outvote a real result (§ 5.5). Of those, the
  stdout speaks where the run printed one, the progress log where it printed
  none.
- **`openable`** is *what should a person see*: the calculation's product, then
  the engine's own output, then the progress log (§ 5.5) — or what the kind's
  record declares a folder of its rung opens: for a transmission run, its
  calculation's report (§ 5.0's `report`), at its point (§ 5.2).

So a directory whose run has written only its seeded log has an `openable` and
no `active_source`; that is correct in both directions.

**`active_source` is the folder's own run's** — the run door's one rule
(`execution/architecture.md` § 3.2): its files, named once on its stage's stem.
A run folder is one start
([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.6.1), so
it holds one set of them and nothing chooses among runs — never by the newest
file, which a copied or restored folder reorders. A role names one file of
the run; a templated role's family is read in its names' order, the first by
name (`runs.Run.file`).

### 5.2 `openable` — the CALCULATION decides, and the registry vets

The run door's `openable` asks **five** questions of five owners, of the one
folder it is handed, and the first one decides whether the others apply at
all — a folder of ours is opened at its run's own result, read back with the
run's label, or at what its kind declares a folder of that rung opens
(`runs.folder_answer`); a folder stamped a run that lies in no stage's
`run-<n>/` is no run of ours, and is read without its run, by dotted role
alone (`parse/dirs/rundir.py::openable_in`); a folder no calculation claims
opens nothing:

| question | owner | reader |
|---|---|---|
| **what is this directory?** | the **directory** | `calcdir.json`, or `task.json` at a root (`calcdirs.where`) |
| what calculation is this? | the **calculation** | `of` → its `task.json` |
| does its kind say what a folder of this place opens? | the **kind's record** — what its root opens, and a rung's folder where that is not its own result | `kind_table.kind` ([`execution/architecture.md`](?doc=execution/architecture.md) § 3.3) |
| what does it produce? | the **catalogue** | `runfiles.result_roles` |
| can anything open it? | the **registry** | `detect()` |

**What each folder is asked, and what it opens** — the one rule, every reader
of a folder asking it: the run door answers the folder itself, and the views it
is read with beside it are floor 6's (`views_of`,
[`execution/architecture.md`](?doc=execution/architecture.md) § 3.2):

| the folder (`calcdirs.where`) | its own answer — the run door | the views it is read with — floor 6 | what a reader opens |
|---|---|---|---|
| **a run** — an attempt, a point of a run of points | everything: its state, its record | a point's folder, the run of points' view of its run and the point it is | its run's result (the catalogue's result roles); where its kind's record declares its rung's folder opens otherwise, that — a transmission run's folder, its calculation's report, at the point the folder is (a rung that runs once: its one point) |
| **a calculation's root** | no state, no record | its ladder — its stages, each stage's every run | what its kind's record says its root opens — a transport calculation's description, through which its report is opened; else a result at the root, where one is |
| **a run of points' root** — a stage's attempt whose rung runs per point | no state, no record; its own result, or nothing — a transmission run's, its calculation's report (`openable`) | the run of points' view: its state and count, the point at work and that point's record | the view's: the run's own result once its root holds one, until then the point at work's |
| **a benchmark's folder** | no state, no record | — (its trials compared, the bench summary) | its sweep's `job-set.json` |
| **any other container** — a stage's folder, a trial holding its attempts | no state, no record: its runs are the folders below it | — | a result in it, where one is |
| **the engine's scratch** — a device run's `tsgf/` | nothing | — | nothing |
| **a transmission point's `shared/`** | read with the point it lies in | the point it lies in (`point_of`) | what that point opens |
| **a folder no calculation claims** | nothing claimed: read alone | — | nothing: its files are listed, each as the registry reads it, and the person picks one (`openable` is `null`) |

> **What the directory is comes first**: the description lies above the
> run-directory wall (`project-layout.md` § 1.0), so a run folder is not asked
> for `task.json`; the directory states what it is (§ 1.4a), and a stage folder
> or a `pseudos/` folder is never parsed for a result it does not hold.

**"I don't know" is one of its answers, and it narrows the others rather
than refusing them** (`project-layout.md` § 1.4a). A directory with no record —
one written before this rule, or an attempt copied out of its calculation — is
read ALONE: its files, and which of them a parser claims — none of them
opened for the person and no run state asked (§ 5.0). What it cannot answer is
everything relational — which calculation, which rung, which siblings, what
its kind declares — and **the door says which of the two answers it is
giving**, so a partial answer is never mistaken for a complete one. The
question that remains — which of its files a parser claims — is
directory-local and was always answerable without help.

**There is no preference order to tune.** A vibration run is *for* its
`.spectra.json` (on SIESTA written at the run's root by the force-constant
call's record step and again by the finish, `engines/vibration.md` § 5.11, part 3); an optimization for its trajectory — each its calculation's result
roles in the catalogue; a transport calculation for its report, opened through
its description, `task.json` — its kind's record (the record is composed on
read; `<label>.transport.json` is `summarize task`'s copy). The same file is the
live view during the run and the
result after it, so nothing switches at conclusion: an optimization's rule
applied to a spectrum run would open a progress log holding one
`initial_preview` block.

**A file `detect()` refuses is never offered.** That is § 5.5's two questions
applied to one answer, and it is load-bearing: a file no parser claims would
be refused by the caller's next step, `detect()`.

**A directory that does not say what it is holds no run of ours** — no
`calcdir.json` in it and no `task.json` at it (`execution/project-layout.md`
§ 1.4a). Its files are listed and the registry says which it can open; the door
claims none of them as molbuilder's, opens none, reads no label off a deck and
asks it no run state. *(the user, 2026-10-03: input molbuilder does not take)*
Within a run of ours the run's label comes from its description through the
run door, and its files are read back through `runfiles`.

`attempts` carries the trail. It is not decoration: it is the body of the
refusal a person reads when nothing matched, and it moves with the search so
the message cannot drift from it.

### 5.3 What this door does NOT own — and what no file parser guesses

**A file parser reads its own file.** It may open a companion only where the
companion is named from something the file itself states — a SIESTA run's
history, `<SystemLabel>.MD.nc` beside it, named by the label the `.out` prints
on its `reinit: System Label:` line (§ 5a); a geomeTRIC trajectory's run files,
named on the stem its own name begins with (`<stem>_geom_optim.xyz`:
`<stem>.molwatch.log` and PySCF's own `<stem>.log`). A file that names no run
reads only itself. That is reading, not searching, and it stays in the parser:
a FileParser never depends on the directory composer.

**What a run DECLARED is not a companion, and no parser looks for it.** The held
atoms, the regions, the axis kinds and the cell the atoms were placed in are the
run's deck's records, read through the run's one door, `declared(run)`
(`execution/architecture.md` § 3.2), by the door that builds a view —
`runs.view_of`, which the trajectory load, `xv2xyz --from-run` and the
transport citation ask, and the codec reading an engine's own structure
file.

**And the order the atoms are in** *(2026-10-14 —
[`model/overview.md`](?doc=model/overview.md) § 2.2a)*. A
reordered run's files are in its engine's order; a parser reads them so and
says nothing about it — the order is what the run declared, its deck's order
record (`atom_order`), and the run door attaches it to every structure
`view_of` builds (I5). The parsers stay the engine's file view; a bare file
reader (`watch parse`, `watch tail`, `runtime-info`) reads a file, not a run,
and says so — a line on stderr, of a file a run of ours holds in its engine's
order — and a bare `xv2xyz`, which writes a pair, refuses an `.XV` a
reordered run of ours holds, naming `--from-run`. **No door builds a run's
structure from a parser class it imports** — it asks the run door: a door that
builds from a run's geometry, `runs.steps_of`, the transport citation's and
the Molbuilder tab's. The job's own Python, where molbuilder is not installed,
reads its calls' output through SIESTA's one reading pass and keeps it in the
deck order every call of the run shares (`engines/vibration.md` § 5.11,
part 3).

**The atoms a run holds are stated by its own output, the same for both
engines** *(user, 2026-10-04: "there is no reason why siesta can manage to
store the information while pyscf fails to do that")*. A SIESTA run's `.out`
echoes what the engine held — `siesta: Constraint (N): pos` and the ranges
below it, which SIESTA 5.4.2 heads with `Constraints applied in the following
order:` when there are several blocks and with nothing above a single one —
and a run's progress log carries `# frozen_atoms: <i> <j> …`, 0-based in
the deck's order (the engine's, for a reordered run — decided 2026-10-14,
the run door's order record says which): prep's preview writes it for either engine, and a PySCF
run's script writes the same line when it starts. Each reader reads them as its
own content (`runtime_info.frozen_atoms`); a reader of a PySCF trajectory file
takes them from the run's progress log it already reads.

> **No lookup by name for what a run declared**: a structure pair sits at the
> calculation root, named for its structure, never beside a run's output, so a
> name composed beside an artifact to find its held atoms finds nothing — the
> run's own output and the run door answer instead.

### 5.4 The directory door must

**walk** the directory, **compose readers that own their formats**, and
**apply the cross-file rules** no single reader can see — the stage rule and
the status state machine. It
must **never implement a format inline**: add the missing reader instead.

**Which reader depends on the QUESTION, and there are two families.**

| question | owner | why not the other |
|---|---|---|
| *what typed result does this file hold?* | the **registry** — `detect`+`parse` | it is the only thing that may decide WHICH parser, so a registration change propagates |
| *how did this run end?* | `parse/engines/_run_ending.py::ending_of` — one reader per ROLE | it is a substring scan, and the registry's answer costs a whole run reading to reach one string |

*The registry answers WHICH PARSER; a question that needs one string of a
file asks that file's role reader — building every Frame to keep one field is
8.5× slower over 119 real folders, and opening a parse log per file would
write into a folder merely looked at.*



### 5.5 A run's output, and what a person can open — two questions

*Why: a PySCF spectrum deck writes no progress log, so its stdout is the only
evidence of how it ended — a file no question reads leaves a finished run
reading `running`.*

#### The two questions are different, and they have different owners

| | *what is this run's OUTPUT?* | *what can a PERSON open?* |
|---|---|---|
| owner | the **catalogue**, `runfiles.WRITTEN` | the **registry**, `detect()` |
| decided by | a declared column | a parser's `can_parse` |
| example that is one and not the other | `.pyscf.log` — output; **no parser claims it** | `.spectra.json` — openable; **not run output** |

**Conflating them is the trap.** A discovery chain that "asks the catalogue"
hands the viewer a file `detect()` refuses; a status probe that asks the
registry misses the stdout that says how the run ended. **Neither question
gets the other's answer, and `openable` gets no catalogue column.**

#### A run directory holds four logs. They are not interchangeable.

| file | what it is | the question it answers |
|---|---|---|
| `<job>.log` | the engine's OWN logger | SCF history, read as a companion |
| `<job>_geom_optim.xyz` | the trajectory | frames — `PySCFOutFileParser` claims this, **not** the stdout |
| `<job>.molwatch.log` | molbuilder's progress log, SEEDED at prep | live progress; how it ended *once its footer concludes* |
| `<job>.pyscf.log` / `.out` | the wrapper's **stdout capture** | **how the run ended** — finished, crashed, killed |

#### The vocabulary — one column, three values

```python
class Artifact:
    #: Does this file carry evidence of how the run went, and of which kind?
    #:   "stdout"   -- exists because the PROCESS started, so it speaks
    #:                 whether or not it has ended.
    #:   "progress" -- SEEDED at prep, so it speaks only once its footer
    #:                 concludes; otherwise a seed outranks a real result.
    #:   None       -- not run evidence.  It may still be VIEWABLE, which is
    #:                 the registry's question, not this column's.
    output: Optional[str] = None
```

Three rows carry it: `.out` (`stdout`, `engine="siesta"`), `.pyscf.log`
(`stdout`, `engine="pyscf"`), `.molwatch.log` (`progress`). Derived views
beside the catalogue's other views: `run_output_roles()`, `stdout_roles(engine=None)`,
`engines()`.

**Why a column and not a boolean.** `output == "stdout"` **is** § 5.1's rule
*"an engine's stdout speaks before it ends; a seeded log does not."* A boolean
would force `run_output_roles()` to append `.molwatch.log` as a literal —
putting membership back in a function while the row says nothing, which is
the split that caused this.

#### How a file ended — one reader per ROLE, never per engine

```python
# each run-output row of runfiles.WRITTEN names its reader:
#   reads=(("ending", "molbuilder.parse.engines._run_ending:…"), …)
def ending_of(path, *, stderr=None) -> RunEnding   # role from `runfiles.role_of`,
                                                   # reader from `reads_of(role, "ending")`
```

**Dispatch is on the role. That is load-bearing:** a directory whose engine is
unknown, or which holds two engines' outputs, needs no special case — each
file is read by its own reader and § 5.1 picks the speaker.

**A format molbuilder GENERATES does not get a sniffed reader.** Its end line
is a string we print, so the **emitter's package declares the constant and the
reader imports it** — the `ROLE_GEOM_TRAJ` pattern (`runfiles.ROLE_GEOM_TRAJ`, read by `parse/engines/pyscf.py`).
The PySCF decks' two end lines are `pyscf/end_lines.py`'s: both decks print
them, `_run_ending` imports them, and the module is stdlib so it travels with
the monitor (§ 4a). The progress log's footer is read through
`molwatch_grammar`. **A foreign failure is sniffed**, each in its own role's
file: SIESTA's fatal markers (`siesta_grammar.FATAL_MARKERS`) in a `.out`,
Python's traceback in a PySCF stdout. They are not shared — SIESTA's are
SIESTA's sentences, and read in a PySCF log they would call a log that merely
quotes one *out of memory*. A `SystemExit` leaves no fingerprint at all; the
run's `.concluded` code answers it (§ 2b).

#### The rules

**R-RO1 — the vocabulary binds WRITERS AND READERS.** No code outside
`runfiles` may spell a run-output role: not a tuple, not an `.endswith`, not
a glob, **and not a line of generated text.** The writer half is real: the
PySCF deck's header tells a person driving PySCF by hand where its stdout
goes, and names that file from the catalogue's role
(`pyscf/input.py::emit_run_with`, `PYSCF_STDOUT_ROLE`). A generated program (shell, an emitted script, browser JS) takes its
roles from the Python site that renders it, and **that site is bound.**

**R-RO2 — one import surface per question.** Everything asked about a run
directory is imported from the package that owns it: `molbuilder.parse.dirs`
for status, discovery and the directory's own account of itself
(`run_status`, `openable_in`, `run_state_of`); `molbuilder.parse.contract`
for the engine and the recorded contract. The words a status is made of —
the state sets (`LIVE_STATES`, `FINAL_STATES`, `NOT_ENDED_STATES`) and an
ending's words — are imported from `parse.dirs.job`, where they are defined.
Two modules take the doors from their own modules: the run door
(`runs.py`), which composes the package's answers, and the monitor, which
travels beside a job.

#### What a viewer should open — the CALCULATION decides

The door's question is answered as the others are: by delegation, not by a
ladder — § 5.2's five questions, five owners, and its table of what each
folder opens.

**There is no preference order to tune.** A vibration run is *for* its
`.spectra.json` — a PySCF deck rewrites it atomically at each phase boundary
and it carries its own `phase_*` flags, so it is the live view during the run
and the result after it; a SIESTA vibration's run writes it at its root
once its force-constant call has ended and the modes are derived, and
again at the finish (`engines/vibration.md` § 5.11, part 3), so until then
each call's own output is what opens, in the call's folder, and after it
the spectrum. An
optimization is for its trajectory. Neither switches
at conclusion: a spectrum has no geometry sequence to log — its progress log
holds one `initial_preview` block (1340 bytes on a CO2 spectrum run).

**And within a kind, the engine's own output is offered before the seeded
progress log** (`result_roles`: the roles naming the calculation, then the
`stdout` roles a parser claims, then the `progress` roles). The seed is
written at prep and speaks only once the run writes into it — PySCF's deck
does, SIESTA's never does *(measured 2026-09-24 on every SIESTA relaxation in
the fixture project: a 613-byte seed holding one `initial_preview` block
beside a 34 KB `.out` with the whole relaxation in it, and the door offered
the seed)*. PySCF's stdout no parser claims, so for a PySCF run the progress
log is still what opens.

**The door never offers a file `detect()` refuses.** That is this section's
two questions applied to one answer: *what is a run's output* is the
catalogue's, *what can a person open* is the registry's.

#### The door, and the route through `detect()`

The run door's `folder_answer` **is** the front door (§ 5): it composes
`run_status`, the run's result, the run record and each file's reading into one
answer. **A directory does not reach `detect()`**: the registry refuses one by
name, and every caller that reads frames asks `answers_a_trajectory()` of a
file's parser rather than assuming.

#### Adding an engine: one row, and its readers

One `runfiles.WRITTEN` row (`engine=`, `output="stdout"`) naming its readers
(`reads`: its `ending`, and its `live` pass, `loop_words`, `stops`, `scf_rows`
where it has them), each `module:NAME` — every `ending` reader is in the
shared `_run_ending` (the SIESTA family's reading pass beside it, the PySCF
deck's end lines and the progress log's grammar imported), every `timing`
reader in `scf_timing_rows`, a live pass in its family's reader. Nothing else is touched for *how the run ended*,
and the readers travel beside the job by that row
([`execution/architecture.md`](?doc=execution/architecture.md) § 3.3); the
engine's parser and its reading pass are § 6's recipe *(the user, 2026-11-03:
"One column on the catalogue row")*.

#### Enforcement

**The catalogue checks its own rows when it loads**: every run-output row names
an `ending` reader; a row names only the questions `runfiles.READ_QUESTIONS`
lists, once each, each `module:NAME`; only a run output names `ending`,
`stops` or `stderr_apart`; and only a row named on the label names readers,
which are asked by its role. A row left unread, or a reader named for a question nobody asks, stops
the first import with the row named — which keeps "one row" true across the
layer split; whether each name resolves is its test's, on the machine and
from the bundle beside a job (`tests/test_the_rows_readers.py`). The rest of R-RO1 is a review
obligation, not a lint: a source grep that hunts hand-written call sites is
disqualified by `process/` convention, and the scope is `molbuilder/**.py`
only — a fixture must be allowed to spell a real filename.


## 5b. The recorded contract — the run's own deck defines the answer

`contract.contract_of(deck, source=…)` reads back **what a run was actually
run with** — the `info.calculation` block: the engine, the fields the deck
states (and only those) and its electronic state, which SIESTA's defaults
answer where the deck is silent (no `NetCharge`: 0; no `Spin`: restricted, 0
unpaired), the deck named so it names its run (`source`, below),
its `sha256`, and the record in words (`said`).

**The run's own deck, handed by its caller** — the run door's
(`runs.declared(run).deck`, `execution/architecture.md` § 3.2), as the labels
and the box are (§ 5.3): each run reads its own deck, never another
stage's. **The deck is read by the reader its role names** (its catalogue
row's `contract`: an `.fdf`, the SIESTA family's
`siesta_contract.contract_fields`), and the record's engine is that role's
(`runfiles.engine_of_role`). A deck that states nothing, a deck whose role has
no reader — a PySCF deck — or no run of ours is `None` — a missing contract
block is an ordinary state, never a guess. Transport's citation asks
the run door too: a cited folder is the run it speaks for, its deck that run's
([`transport.md` § 3.1](?doc=engines/transport.md); W56-2, 2026-10-09).

**The record speaks the catalogue's names** *(user, 2026-10-02: "if only three
readers for D2, i'd rather unify the names, rather than having a drift from
contract")*. A key is the setting's catalogue item, in the catalogue's unit,
so every reader takes it as it stands. **Which settings these are is the
catalogue's**: the items its `citation` tag names, and the electronic state,
which a run always carries (`contract.recorded_keys`); the contract keeps only
how they group — the electronic state (`STATE_RECORD_KEYS`), the k-point mesh
(`K_MESH_RECORD_KEYS`), and how the run's SCF converged (`SCF_RECORD_KEYS`,
2026-10-09: TD6's starting values for every transport SCF stage,
`transport.md` § 3.1). The readers: the vibration
check (`contract_fields_of(cfg)` gives the level of theory about to run in the
same names, so a difference reads *"mesh_cutoff: relaxed with 300, this run
400"* — the k-point grid as the run's own deck will write it, `kmesh.mesh_for`
on the structure's axes, *"kgrid: relaxed with [1, 1, 1], this run [4, 4,
1]"*; the SCF settings are not a level of theory and are not compared) and
the transport citation (`transport/citation_defaults.py`), which reads a cited
run's deck through this door and a cited pair's record as this door wrote it.
A deck that states no level of theory has no record, whatever its SCF
settings. Which engine and which deck the values came from is the block's own
`engine`, `source` and `source_sha256`: `source` the deck as the run door
names it (`runs.Run.record_name`, § 5b.1's rule) — by its place in the
projects tree — and `said`, the record in words, naming that deck
(`contract.calculation_record_said`): *The level of theory SIESTA ran with, as
P/…/03_fine/run-0/AuBDTAu_03_fine.fdf states it.* MolView's Metadata
page shows the words among the record's fields
([`web/molview.md`](?doc=web/molview.md) § 8.4a) — it composes nothing
([`execution/job-system.md`](?doc=execution/job-system.md) § 5.4, *One place
on each surface*).

*Nothing reads any other name for these settings (the user: "don't care about
old projects").*

### 5b.1 The relaxation record — what the run says about its final geometry

`contract.relaxation_of(output, source=…)` reads back **what the run did to the
geometry it left**, from the run output a viewer has open — the
`info.relaxation` block:

| key | what it is |
|---|---|
| `engine` · `source` | which engine ran — the run door's answer for a view (`runs.engine_at`: a folder of a calculation, its description's; else what its files declare), `engine_of` of its folder for a file read on its own (`null` where neither is known) — and the output file the numbers were read from, **named so it names its run**, by the one rule of [`execution/job-system.md`](?doc=execution/job-system.md) § 5.4: where molbuilder writes the record with the projects tree at hand — the run door's view of a run's file (the Results tab, a pair saved from it, `xv2xyz --from-run` on the command line) — by its place in the tree (`runs.Run.record_name`: *P/…/03_fine/run-0/AuBDTAu_03_fine.out*), a file of a point taken over by the point that computed it — read off its run's own index alone: that point's place (`runpoints.taken_from_folder`, a finished calculation's a reuse takes from by its place in the tree as the index holds it) and the file's name as that point's stage names it (`runfiles.RunNames.restaged`) (*the run that computed it*, the user, 2026-12-10) — a file outside the tree by its full path (`projects.address`), and a point whose index does not read by its own place, so the name never costs the record; where a run writes it beside the engine, which does not know the tree — a SIESTA vibration's `relax` call — from its calculation's folder, the call spelled as a run of the calculation is (`runrecord.RunRef`: *02_freq/run-0/relax/CO2_02_freq.out*), read in that calculation's own result. The writer's caller hands the name; `parse/` asks no door |
| `said` | the record in words, naming its run — *Relaxed on SIESTA in P/…/03_fine/run-0 to 0.0100 eV/Å in 45 geometry step(s).* — composed by its writer (`contract.relaxation_record_said`), the clause the vibration's check says of it too (`contract.relaxation_record_words`, [`engines/vibration.md`](?doc=engines/vibration.md) § 2.2); MolView's Metadata page (a long line in full on hover) and the spectrum viewer's *Relaxation* row show them as written |
| `n_steps` | the geometry steps the run took (the last frame's step index) |
| `force_tolerance_ev_ang` | the run's **own** criterion, as the engine echoed it — `convergence_targets.max_force_tol_eV_per_A`, by the log's one rule (`trajectory_log.keys.targets_of`) |
| `max_force_ev_ang` · `max_force_free_ev_ang` | the last step that reported forces: the **largest absolute Cartesian component** over every atom, and over the atoms the run **moved** — the held set excluded, from that step's per-atom forces (the engine's own `Max` / `Max … constrained` lines, which are that same component, when the step carries no per-atom block). The component, not a per-atom norm: it is what SIESTA's `MD.MaxForceTol` tests and what both read-backs judge by (V1.30); a norm would call a run the engine converged "not converged" by up to √3 |
| `held_atom_keys` | the atoms the run held (`runtime_info.frozen_atoms`), as their `Structure.geometry_lines()` — element and rounded position — which is how a consumer compares held sets, because a deck's copy may list the atoms in another order. The record names atoms by their lines, never by an atom index: an index in a reordered run's engine order would outlive a restore *(plan V1.42)* |
| `converged` | the moved atoms' largest component within the run's tolerance (when a run held nothing the two figures are one figure). A run whose last step reports no force at all has no record |
| `run_state` | how the run ended (§ 2b) |
| `geometry_sha256` | the **last frame's** `Structure.geometry_fingerprint()` — sha256 over the **sorted** `geometry_lines()` (element and position rounded to a millionth of an ångström, negative zero folded), so it is the same whatever order a copy lists the atoms in — so a consumer can tell whether the coordinates in front of it are the ones this record is about. A rigid shift is not folded in: a pair exported from a run carries the run's cell, and no deck shifts a structure that states one |
| `edited_by_hand` | *absent* as the run wrote it; the time a person changed the record on MolView's Metadata page ([`web/molview.md`](?doc=web/molview.md) § 8.4a) — from then on its values are the person's word, not the run's, and the relaxation check says so. The contract (`info.calculation`) is stamped the same way |

**The file a viewer has open, or `None`.** The record is read from the output
its caller hands it — the run door's choice for a folder (`runs.openable`,
what the Results tab opens) or the file a person pointed at — so it describes
the file in front of them. `parse/` sits below the run door and searches for
nothing itself. A run that relaxed nothing — a
force-constant run, a single point, a seed nothing wrote into — echoes no
force tolerance and has **no record**; no output, or one that does not parse,
is `None`, never a guess.

**Read once per load.** The trajectory viewer's load hands the file it opened
and its parse on (`run_info(named=…, deck=…, output=path, traj=parse)`, which
asks `relaxation_of(path, source=named(path), traj=parse)`) and composes the
run's view once, for
the structure envelope it answers with; the record parses the
file itself only for a caller that has not (the codec's read of an engine's
own structure file in a run, which hands the run door's choice for the run's
folder, `runs.openable`; `model/structure.md` § 2.4). So the two doors answer
one record of one file.
The stop reason the viewer shows is the parse's own `cause` (§ 2b), not a
second read.

The composer (`dirs/run_info.py`) puts it beside `calculation`; a run's file
opened for a person carries both in its `info` — the trajectory viewer's
envelope (its run's view), and an engine's own structure file read through
its run's view (`model/structure.md` § 2.4) — so a pair exported from a
finished relaxation carries them, and a pair a person saved keeps its own
record, never its folder's run's ([`web/molview.md` § 8.4a](?doc=web/molview.md);
the user, 2026-11-10: the run's record worked out once); `molbuilder xv2xyz
--from-run` asks the same composer of the run that holds the `.XV` — its own
deck, its own output (`Run.stdout`) — so a pair saved on the command line
carries the same block (2026-10-09: the CLI's road to a citable pair,
`transport.md` § 3.1). **The consumer that asked
for it** is the vibration kind ([`engines/vibration.md` § 2.2](?doc=engines/vibration.md)):
a structure stated relaxed is checked against its own record —
`validation/sidecar.py::check_relaxation_record`, the fingerprint first, then
the engine and the recorded contract (`contract_fields_of(cfg)` puts the
calculation about to run in the same vocabulary), then the largest remaining
force against *that calculation's* tolerance, then the held set. *(the user:
"if the info meta data is present, we should display it and check against
tolerance of calculation.")*

## 5a. Sibling upgrade — when a second file sharpens the first

Some engines write the *same* physics twice: once into the human-readable log,
once into a structured sidecar. When they do, the parser for the log reads the
sidecar and **replaces values in frames it already built** — it does not build
a second trajectory.

Two parsers do this today, PySCF's from two siblings:

| primary | sibling | what the sibling supplies |
|---|---|---|
| `engines/pyscf.py` | `<base>.molwatch.log` | convergence targets, the SCF's criteria and what each SCF row measures, run state, the atoms the run holds (§ 5.3) — the log read through its one read, `molwatch_reader.read_log` (§ 4a), so the two files of one run state them alike |
| `engines/pyscf.py` | `<base>.log`, PySCF's own (§ 5.5) | each step's SCF history — the log's run that ends at the step's own energy, never the run at its position: the log holds runs no step is, an open-shell deck's stability check before the first and the SCF every relaxation deck runs again at the relaxed geometry after the last, so the steps take the tightest stretch of runs matching them in order (2.77.5; F12's reviews, P-D2) |
| `engines/siesta.py` | the run's own `<SystemLabel>.MD.nc` | coordinates + per-step energy, in full precision |

**The rules, which are what keep this from becoming a second source of truth:**

1. **The primary file owns the frame list.** Count, order and indexing come
   from the log and are never re-shaped. The sibling only swaps values into
   frames that already exist.
2. **Absence is ordinary.** No sibling, an unreadable one, or one that matches
   nothing must parse *exactly* as the primary alone. A sidecar is an
   improvement, never a dependency — so a run from a build that doesn't emit
   it loses nothing.
3. **Never invent.** A field the sibling lacks stays as the primary had it
   (or stays `None`); it is never back-filled from a neighbouring step.
4. **Say what happened.** Record the upgrade in `runtime_info` — which file,
   how many frames changed — so a surprising number in the UI can be traced to
   a file rather than to a guess; and a sibling there that did not read, by
   name and why. SIESTA's history: `mdnc_source`, `mdnc_frames_matched`,
   `mdnc_coords_upgraded`, `mdnc_energies_upgraded`, or `mdnc_error`. A
   geomeTRIC trajectory's progress log: `molwatch_source` or `molwatch_error`;
   PySCF's own log, `<stem>.log` — not its stdout capture, `<stem>.pyscf.log` —
   `pyscf_log_source` with `pyscf_log_scf_upgraded`, the steps it gave an SCF
   history, or `pyscf_log_error`. No sibling, no key.

### The SIESTA case, and the trap in it

The history is netCDF, written whenever `WriteMDhistory` is on and the
binary was built with `-DCDF` (both true for the packaged `molbuilder-siesta`),
and each run's is its own: SIESTA writes `<SystemLabel>.MD.nc` in the run's
folder, which holds one start and into which no hand-over copies a history
(`execution/job-contracts.md` § 2.2).
It matters because the `.out` is a Fortran-formatted text file: it prints
`E_KS(eV) = -30.4405` — **four decimals**, coarser than the step-to-step energy
change near convergence — and its fixed-width columns collide when values grow
(`-1.929956131.029438`) or overflow to `**********`, which is why
the family's grammar (`siesta_grammar`) carries both a separator-inserting
pattern and a structural column slicer (`scf_floats_by_columns`). Typed netCDF arrays have neither failure mode.

**But a `.MD.nc` row is not a step.** Measured on a real relaxation
(2026-08-15):

```
row k :  xa   = the geometry AFTER move k+1   ("predicted", per the manual)
         etot = the energy OF geometry k      (the one just evaluated)
```

Pairing them by row index — the obvious implementation — attaches every
geometry to the previous geometry's energy. Nothing raises, the frame count is
right, and on a converging run the plot still looks reasonable. The correct
pairing is `xa[k]` with `etot[k+1]`, and the last row has no energy yet.

Two more properties shape the reader:

- **There is no row for the input geometry.** So the merged trajectory keeps
  the `.out`'s own frame 0 — the structure the user submitted, and the frame
  every other one is read against.
- **A row is matched to its frame by coordinates**, not by index
  (`align_to_reference`): the `.out` repeats its final geometry, so index
  arithmetic would pair that repeat with nothing or with the wrong row. Each
  history holds its own run's rows alone — SIESTA appends to whatever lies
  under its name, and a run folder is one start
  ([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.6.1)
  into which nothing copies a history.

Units come from each variable's own `unit` attribute (`xa` is Bohr while
`volume` is `Ang**3` *in the same file*), and an unrecognised unit is refused
rather than assumed — a wrong factor is invisible in the result and wrong by a
fixed ratio in every number downstream.

Reading goes through the one door for every NetCDF file
([`model/datafiles.md`](?doc=model/datafiles.md) § 4, `ncdata.reading`), netCDF4's — which every env that reads it carries (the
host's for the data files; `molbuilder-pySCF` since its result's data file,
[`engines/vibration.md`](?doc=engines/vibration.md) § 6.10, *Where it is written, and what that needs*).

---

## 5c. Instruments — what the WRAPPER measured, not what the engine wrote

`parse/engines/` reads what the *engine* produced. The **wrapper** measures the
run too, and writes files of its own beside the deck (`running-a-job.md` § 4.1),
each named once on the stage's stem, one set per run: the monitor's
`<stem>.monitor.log` and `<stem>.util.csv` for every engine, and the
SCF-timing tee's `<stem>.scf-timing.log` — cut from the output whose SCF rows
it stamps, which the file's own catalogue row names (`cut_from`: a SIESTA-family
`.out`, so the row's engine is that output's), beside the grammar's patterns
for that output's rows (the output's row's `scf_rows`). Being
the wrapper's output rather than the engine's is no reason to read them a
different way, so they are read here. A PySCF deck stamps its own SCF rows —
each `scf_history` row of its progress log ends with the epoch the cycle
finished — so the SCF timing of a PySCF run is read from that log, by the same
rule (below).

**`InstrumentResult` carries `metrics`, a one-level dict of what the instrument
measured** (plus the `parse_warnings` every result has). One level, not one
type: a value is a number where the instrument measured one, a string where it
read a word the wrapper wrote, and the `[MACHINE]` line arrives as one
`machine` dict because it is one reading of one line — split into sibling keys,
three could survive a partial parse. It is not a `SidecarResult`: what
separates them is the SOURCE — an instrument reads what the wrapper measured, a
sidecar what molbuilder serialised — not the shape of the payload.

| file | parser · reader | `metrics` |
|---|---|---|
| `*.scf-timing.log` | `scf-timing` · `scf_timing_rows.scf_timing_metrics` | `s_per_iter`, `iters_measured`, `rows` — the last phase's; with both phases, also `s_per_iter_<phase>`, `iters_measured_<phase>`, `rows_<phase>` |
| `*.molwatch.log` — a PySCF run's stamped `scf_history` rows | `scf_timing_rows.progress_log_timing_metrics` | the same figures, in the run's one phase, `scf` |
| `*.monitor.log` | `monitor-log` · `monitor_metrics` | `machine` {`node`, `cores`, `mem_gb`, `gpu`} from `[MACHINE]` (`scheduler.md` R12); `bound` (`gpu` / `host` / `mixed`), `stated_cpu_mean_pct` and `stated_gpu_sm_mean_pct` from `[UTIL-SUMMARY]`; `basis_said` (the line's own words: what every percentage is a fraction of), `mem_basis`, `mem_peak_kernel_gb`, `mem_limit_gb` from the last `[UTIL-BASIS]` — the monitor states it as its samples start, and again as it closes with the kernel's peak; `ended_at`, `ended_why` from the monitor's closing record — absent for a monitor that never closed |
| `*.util.csv` | `util-csv` · `util_csv_metrics` | the samples' `mem_peak_sampled_gb` (the largest sample of the job's memory), `monitored_elapsed_s`, `cpu_mean_pct`, `gpu_sm_mean_pct`, `gpu_vram_peak_gb` |
| `reports/<user>.jsonl` | `reports-log` · `read_reports` | reports (newest first), total, skipped — the reports a run's monitor sent, as the listener received them; a line that is no object, or whose `sent_at` is no number of seconds, is skipped and counted |

**Seconds per iteration: one rule, each engine's stamped rows**
(`scf_timing_rows.timing_figures`; `timing_of(path)` asks the reader the
file's role names for `timing`, and the run record, the trajectory viewer, the benchmark and
the monitor all ask it). A row is `(epoch, phase, begins an SCF)`: from the tee
for the SIESTA family, from a PySCF progress log's `scf_history` blocks — one
block per SCF, its first row the one that begins it. **They are timed within one
phase.** Each tee line is
`<epoch> <iscf> <the row as SIESTA printed it>`, and the row states its phase
(§ 4b). A rate comes from consecutive rows of one phase within one SCF: the
step into an iteration-1 row spans a step boundary, the step from the last
periodic row to the first NEGF row holds TranSIESTA's switch and the whole
first NEGF iteration, and a phase's first interval is dropped as warm-up. The
headline is the last phase's — a device's NEGF loop, the part it runs until it
converges. **A run's timing file is chosen by one door**
(`scf_timing_rows.timing_file`, over the roles `timing_roles` names): a run
whose output is one the file catalogue cuts a tee from (`cut_from` — a
SIESTA-family `.out`) is timed by that tee alone, none before its first row,
since its progress log is prep's seed; any other run by the progress log its
deck stamps (a PySCF run's) — asked by the run record, the monitor, the
Results load and the benchmark summary alike.
**Each iteration, by the same rule** (`scf_timing_rows.iteration_seconds`):
the seconds each iteration took, at the epoch it ended, in its phase — the
deltas the mean is taken over, before the warm-up drop, which is the mean's.
Each row reader answers its rows to the file catalogue's `timing_rows`
question as well as its figures to `timing`, so the rows are read once, by
the reader that reads them for the mean; `iterations_of(path)` asks them by
the file's role. The Load card's chart draws them (`web/results.md`
§ 3a).

**A run's samples, as one series** (`util_csv.util_csv_series`): each
sample's epoch (`wall_clock_s`), and each of the `util.csv`'s columns as the
monitor declares them (`monitor_log`'s `CSV_*`) as the list of its samples'
values, a blank cell `null` — the run's samples whole, for the Load chart; its
means stay `util_csv_metrics`'. The run door's `load_of` puts them on the
monitor's clock once, `monitored_elapsed_s` (P-T1: the monitor's window, from
its first sample), the iterations with them, and names each curve by its row of
the chart table.

**The monitor sharpens the CSV — § 5a, not a second reader.** Utilisation is
*"the monitor's own means where it stated them, the samples where it did
not"* (user ruling, 2026-09-03). That is exactly the sibling upgrade: the
CSV parser answers from its own bytes, and a caller holding both prefers
the monitor's stated figure. Neither file re-reads the other.

### 5c.1 The measurement map — one quantity, one source, one API

**Read this before adding a measured field.** Every number a run produces is
below, with the file it comes from and the API that extracts it. The map
exists because the failure mode here is not a wrong number, it is a *second*
number: a quantity measured twice from two artifacts, given two names, that
disagree in exactly the case a person most needs to trust it.

```mermaid
flowchart LR
  subgraph W["the WRAPPER measured it — parse/instruments/"]
    T["<code>&lt;stem&gt;.scf-timing.log</code>"] --> TP["<code>scf-timing</code><br/><code>scf_timing_metrics</code>"]
    M["<code>&lt;stem&gt;.monitor.log</code>"]   --> MP["<code>monitor-log</code><br/><code>monitor_metrics</code>"]
    U["<code>&lt;stem&gt;.util.csv</code>"]      --> UP["<code>util-csv</code><br/><code>util_csv_metrics</code>"]
  end
  subgraph E["the ENGINE wrote it — parse/engines/"]
    O["<code>&lt;stem&gt;.out</code>"]                        --> OP["<code>siesta</code> / <code>pyscf</code>"]
    ML["<code>&lt;label&gt;_&lt;NN&gt;_&lt;stage&gt;.molwatch.log</code>"] --> MLP["<code>molwatch</code><br/><code>MolwatchLogFileParser</code>"]
  end
  subgraph L["nobody wrote it — it is live"]
    PROC["the running process"] --> RM["<code>run_monitor</code><br/><code>JobStatus.elapsed_s</code>"]
  end

  MP --> RES["<code>utilisation(monitor, csv)</code><br/><b>the one door</b><br/>+ <code>util_basis</code>"]
  UP --> RES
  RES --> SUM["<code>summarize.parse_point</code><br/><code>BenchPoint.metrics</code>"]
  TP  --> SUM
  OP  --> SUM
  SUM --> TBL["the bench table + <code>bench-result@1</code>"]
  RES --> REC["the run record (§ 5d)<br/>→ the Run panel"]
  TP  --> REC
  MP  --> REC
  MLP --> WATCH["<code>/api/watch</code> → the browser<br/>the running badge's duration"]
  RM  --> NOTE["the notification card"]
```

**The time quantities, and why none is redundant.** Each measures its own
window from its own input:

| field | window it measures | its ONE source | the API | who reads it |
|---|---|---|---|---|
| `wall_clock_s` | an absolute instant | the molwatch emitter's epoch | `MolwatchLogFileParser` | the Finished badge's timestamp |
| `elapsed_s` | since the **run** began | the frame epoch series, `t[i] − t[0]` | `parse/engines/_helpers.py::trajectory_payload` — the one home P-T3 allows | the badge's *total* while a run is going, and a file of no run's (`web/trajectory.md` § 4); `molbuilder watch parse` / `watch tail` |
| `engine_elapsed_s` | the **engine**, launch to exit | the wrapper's `benchmark: <program> wall <s>s` line | `wrapper_log.read_wrapper_log` | the run record (§ 5d.2): the Run panel's wall, and the badge's *total* once a run has ended (`runstatus.run_answer`) |
| `monitored_elapsed_s` | since the **monitor** started | `util.csv` rows, `epochs[-1] − epochs[0]` — the window's length; each sample's and each SCF iteration's, `t − epochs[0]` | `util_csv_metrics`; each sample's and iteration's, `runs.load_of` | the bench table's `monitored` column; the Results tab's Load chart (`web/results.md` § 3a) |
| `JobStatus.elapsed_s` | since the run began, **so far** | the live process clock, `now − start` — for a point of a run of points, since the run's first computed call (`monitor._run_clock`) | `monitor.py::run_monitor` | the notification card, `[MONITOR]` log lines |
| `call_elapsed_s` | since this call or point began | the live process clock | `monitor.py` | the report card's *this call* / *this point* |
| `job_started_wall_clock_s` | the instant the run's **job** started | the session log's `job: started at <epoch>` line — `MB_JOB_STARTED`, the job header's, or a run here's own, its run script's | `wrapper_log.read_wrapper_log` | the run record (§ 5d.2): the Run panel's *started 2h ago*, and the time left counted from it |
| `job_limit_elapsed_s` | the job's time limit, counted from the **job's** start | the same line's `time limit <s>s` — the wall the launch told the job (`MB_WALL_S`, `running-a-job.md` § 3.6): a queued job's, the one its launch record holds; a run here's, its card's; a run told no wall states *no time limit* and has none | `wrapper_log.read_wrapper_log` | the run record: the Run panel's *of its 4h time limit* |
| `run_start_local` · `run_end_local` | the run's two ends, as the node's local time of day | the `.out`'s `>> Start of run` / `>> End of run` | `siesta_grammar.read_launch_line` | the run record (§ 5d.2) |
| `loop_elapsed_s` | one spin pass of TBtrans's k-point × energy **loop** — not the engine's wall: its set-up before the loop is outside it | the `.out`'s `tbt: Completed in S s`, one per pass | the reading pass, `now()["loop"]["passes"][i]["loop_elapsed_s"]` (§ 5d.5) | the progress words (`tbtrans.loop_words`); summed over a point's passes, the transport record's point `loop_elapsed_s` and the rung's `measured.loop_elapsed_s` — the rung row's time a finished point's loop took (`engines/transport.md` § 2a.12) |

`[UTIL-SUMMARY]` carries no duration — CPU and per-GPU means and a bound
verdict, nothing else (`monitor.py::UtilAccum.summary`) — so no window
has a second source to reconcile.

**Where two sources genuinely do exist, one door already reconciles them.** The
*means* — `cpu_mean_pct`, `gpu_sm_mean_pct` — are in both the monitor's summary
and the CSV. `utilisation(monitor, csv)` is the only place that chooses, and it
stamps **`util_basis`** (`monitor-summary` | `util-csv` | `mixed`) so a
reconstruction is never mistaken for an exact figure. Peak VRAM and
`monitored_elapsed_s` come from the CSV either way — the summary does not carry
them. Do not add a second chooser; call the door.

**Memory has one peak, the job's** *(user, 2026-09-26: the peak relevant to
the calculation)*: `mem_peak_gb`, which `utilisation()` takes from the
kernel's own counter where the job has a cgroup of its own — the monitor states
it on its closing `[UTIL-BASIS]` (`mem_peak_kernel_gb`) — and otherwise from
the largest sample (`mem_peak_sampled_gb`, `util.csv`): a run started directly
is measured on its process tree, which has no kernel counter.
`mem_peak_from` says which. `mem_limit_gb` and `mem_basis` say what the figures
are fractions of. The run record and the bench summary carry this one peak
(§ 5d.1a).

**The rule this map is here to enforce.**

> A measured quantity has ONE source, ONE extractor and ONE name, and the name
> ends in the suffix P-T1 requires. Before adding a field, find the quantity in
> the table above. If it is there, call its API. If it is not, add a row.

**And the name has to reach the reader**: a column is headed with the field it
prints, because a rename that stops at the field fixes the half nobody reads.

## 5d. The run record — what ran, with what, and how it went

**One record per run, composed from what the run left**, each fact from the
file that states it through that file's one reader: a record that repeated the
deck would hide the defaults nobody chose, and one that read a device's two SCF
phases as one would hide a loop that diverged.

### 5d.1 The record, and where it lives

`runs.folder_answer(<run directory>)["record"]` (§ 5.0), composed on read
by `parse/dirs/record.py::run_record` for the run the folder speaks for -- its
label, stage and stage deck named by the run door — never written as a second store,
so it cannot drift from its sources. **Cheap reads only**: it is composed on
every folder scan, so it never builds a trajectory. It reads the `.out`'s head
and tail through the grammar (§ 5d.5) — a TBtrans output whole, through the
reading pass: its loop's own account, a line every `TBT.Progress` per cent —
the endings `run_status` already scanned
(§ 2b), SIESTA's `fdf` log, the wrapper log, the instruments (§ 5c), the deck,
`run.json`, `.gathered-from` and `.concluded`.

**One run, one set of files.** A run folder is one start
([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.6.1),
and the record describes it from its files, each named once on the stage's
stem; SIESTA's `fdf.<stamp>.log`, whose stamp is the `.out`'s `>> Start of
run` to the second — SIESTA opens the log in that second; and the session log,
`<base>.runwrap.log`. `run.json`, `.continued-from`, `.gathered-from`, the deck
and the pseudopotential files are the run's too; the run it continued from is
named in those records (§ 1.6.3 there), never in a file's name.

**A run's files are found by molbuilder's names, so the run is ours or it is
not one.** A SIESTA run made by hand — `input.fdf`, `siesta.out` — or an output
copied without its deck has no record: its output's name carries no label the
folder's decks state. *(input molbuilder does not take — the user, 2026-10-03)*

| part | the question | read by |
|---|---|---|
| **computation** | what ran, where, for how long, on how much | the Run panel |
| **setup** | every parameter the engine read: the default, what the run asked for, what the engine used | the Run panel; the electronic-state read-back once it is built (`science/chemistry-correctness.md` ES10 — after the finish line, `plans/plan.md` *Decided* 2) |
| **deck** | which file ran, its hash, whether it is still the stage's deck, what it was gathered from | the Run panel; the transport record |
| **verdict** | how it ended, whether each phase converged, what was asked and not used | the Run panel; the transport record |
| **load** | the run's samples file and how many samples it holds | the Results tab's Load card, under the Run panel, which asks its curves of their own route by that file (`runs.load_of`, `web/results.md` § 3a) |

The SCF iterations are not in the record: the SCF plots read them from the
trajectory the viewer loads (`web/trajectory.md`), and the Load chart each
iteration's seconds from the run's timing file (§ 5c, *Each iteration, by the
same rule*).

### 5d.1a The shape

A plain JSON-ready dict, served as it is. **A field is present only when a file
in the run states it**; a missing field is the record saying it could not
check, and the panel shows nothing for it rather than a guess. **The launch
part is `run.json`'s keys as written**, its nulls answers, never "could not
check": no job id and no queue for a run here (`job-contracts.md` § 6.1),
which the panel says; and a run that continued from no run, said beside it
in the one composer's words, `continued_from_none`
(`runrecord.no_run_said`, `execution/job-system.md` § 5.4). A field whose
none is the server's sentence carries it so, `<field>_none`, and the panel
draws it in its field's row; a field the server words beside it carries
`<field>_words` — a memory figure in the one spelling of a size
(`parse.instruments.utilisation.memory_words`: the monitor's figures are GB,
said by `units.size_words`), a switch in the catalogue's *on* /
*off* (`template.choice_words`) — drawn in its row in place of the value.

```text
record
├── computation
│   ├── engine           program · version · build{…} · binary · python
│   ├── solver           algorithm · elpa_gpu · diag_blocksize · distribution · parallel_over_k ·
│   │                    parallel_over_k_words
│   ├── host             hostname · user · cwd · conda_env · python · node_phys_cores ·
│   │                    node_sockets · node_cores_per_socket ·
│   │                    machine{node, cores, mem_gb, mem_gb_words, gpu}
│   ├── launch           mode · command · job_id · launched_at · placed_on ·
│   │                    continued_from · continued_from_none · taken_over_from ·
│   │                    started_from · sequence · ranks_asked ·
│   │                    threads · ranks · threads_engine
│   ├── time             job_started_wall_clock_s · job_limit_elapsed_s ·
│   │                    run_start_local · run_end_local · engine_elapsed_s · s_per_iter ·
│   │                    iters_measured · s_per_iter_<phase> · iters_measured_<phase> · rows_<phase> ·
│   │                    progress · estimated_at
│   ├── memory           mem_peak_gb · mem_peak_gb_words · mem_peak_from · util_basis · basis_said ·
│   │                    cpu_mean_pct · gpu_sm_mean_pct · mem_basis · mem_limit_gb ·
│   │                    mem_limit_gb_words
│   └── exit             code · at · note (what the wrapper added: a failed finish, a finish that cannot load) — or, for a marker line that does not read, said (the line as it lies)
├── setup
│   ├── rows             [{item, items, keys, default, asked, used, differs}]
│   ├── engine_only      [{key, value | readings, in_deck}]
│   └── pseudopotentials [{species, file, uuid, sha256, xc_family, xc_authors, relativistic, generator}]
├── deck                 path · sha256 · current · gathered_from
├── load                 samples_file · samples
└── verdict              state · detail · ended · converged{phase} · phase_words{phase} · max_force_free_ev_ang ·
                         max_force_held_ev_ang · stress_voigt_kbar ·
                         stress_in_plane_kbar[[xx, …], [yy, …], [xy, …]] · forces_not_computed ·
                         findings [{id, text}]
```

`verdict.state` and `detail` are `run_status`'s words for the directory
(§ 2b's map); `verdict.ended` is its output's `run_state` once it states an
ending (§ 5d.6) and `converged` its phases'. **`deck.path`
is whole** — the absolute path the Run panel's **View** opens, joined to
nothing (`web/results.md` § 0.3); what the run continued from and what its
deck was gathered from are as the run's records state them, said as words.

### 5d.1b How it is composed — a declared table, one reader per file

**The record is not written per engine.** `parse/dirs/record.py` holds one
table, `contributors()`: each row names the record fields it answers, the file it
reads by its role — its engines are those that write that role
(`runfiles.engine_of_role`), never typed — and the reader it asks, the file's
family's own — the shape of
`runfiles.WRITTEN` (a file is a row) and of an output's `ending` reader
(dispatch on what the file IS); the reader of a role's own row is the one its
catalogue row names (`reads`' `record`). The composer walks the table, asks each row whose file the
run has, and merges what comes back; a row whose file cannot be read costs its
own fields, never the record. **Engines differ only in which files exist**, so
a run of any kind gets every fact its files state, and an engine added tomorrow
is rows, not a code path. **A reader that asks only some of the record names
them** (`run_record`'s `fields`, through the run door's `runs.record_of`):
only the rows that answer one of those paths are read, and only those paths
kept — the memory a stage needs reads a run's peak, the ranks and threads its
wrapper launched and its node, never its output
([`execution/job-request.md`](?doc=execution/job-request.md) § 3.1a); with no
`fields`, every row, as the Results tab asks. A run output's row is its
catalogue row's: the reader that row names for `record`, stating the fields it
answers (its `fields`), so a new engine's output is one catalogue row and
nothing here (`record.contributors`).

| row | the file | its reader, beside its format (§ 1a) | engines | answers |
|---|---|---|---|---|
| `.out` | `<base>.out`, head and tail; a TBtrans output whole | its row's `record` reader, `parse/engines/siesta_record.out_fields` — its family's grammar's line readers (§ 5d.5); a TBtrans output through the reading pass and its loop's own account (`tbtrans.loop_record`, `tbtrans.loop_words`) | the `.out`'s: SIESTA family | `computation.engine` (program, version, build) · `solver` · `launch.ranks` · `time.run_start_local` · `time.run_end_local` · `time.progress` · `time.estimated_at` — a TBtrans output's account of its loop in words (`tbtrans.loop_words`, § 5d.5), the output read whole through the pass — it is the loop's own account, a line every `TBT.Progress` per cent — and said with the run's state, the `ending` row's door (`RunFiles.status`): over, the loop completed or where it stopped; and, while a pass's estimate stands, when the output last spoke (its modification time: TBtrans writes a progress line and then nothing until the next); `setup.pseudopotentials` |
| `ending` | every run output | the endings `run_status` scanned (§ 2b) | any | `verdict.state` · `detail` · `ended` · `converged` · `phase_words` · `max_force_free_ev_ang` · `max_force_held_ev_ang` · `stress_voigt_kbar` · `stress_in_plane_kbar` · `forces_not_computed` (§ 5d.6) |
| `wrapper-log` | `<base>.runwrap.log`, the run's session log | `wrapper_log.read_wrapper_log` | any | `computation.host` · `launch.ranks_asked` · `launch.threads` · `engine.binary` · `time.engine_elapsed_s` · `time.job_started_wall_clock_s` · `time.job_limit_elapsed_s` |
| `instruments` | the run's timing file (`scf_timing_rows.timing_file`: `.scf-timing.log`, a PySCF run its `.molwatch.log`'s stamped rows) · `.monitor.log` · `.util.csv` | the instruments, through `instruments.metrics_of` — a file that does not read tells less, a defect in a reader is not caught — and `utilisation` (§ 5c) | any | `computation.time.s_per_iter` · `iters_measured`, and per phase `s_per_iter_<phase>` · `iters_measured_<phase>` · `rows_<phase>` (`periodic`, `negf`) · `memory` · `host.machine` · `load` (the `util.csv`'s whole path and its count of samples) |
| `.log` | `<base>.log`, PySCF's own logger | its row's `record` reader, `parse/engines/pyscf.record_fields` — its family's reader, `read_pyscf_sys_info` | the `.log`'s: PySCF | `computation.engine` (program, version, python) · `launch.threads_engine` |
| `run-json` | `run.json` | `runrecord.launch_record` | any | `computation.launch` (mode, command, job_id, launched_at, placed_on, continued_from — the run it continued from, `execution/job-system.md` § 5.4 — and, for a run that continued from no run, continued_from_none, the one composer's sentence (`runrecord.no_run_said`); for a point, where it came from by the one composer (`runrecord.point_source`), stated only where a record says it — taken_over_from (its run index's `taken_from`), continued_from or started_from (its own `.continued-from`); and sequence, the sequence of groups whose job sent it, `execution/job-system.md` § 6.0) |
| `concluded` | `<base>.concluded` | the marker `run_status` found through `runrecord.ending`, read by `runrecord.read_concluded` | any | `computation.exit` |
| `deck` | the deck · `.gathered-from` | `deck_record.same_calculation` · `runrecord.read_gathered_from` | any | `deck` |
| `setup` | the parameters fence (§ 5d.3a) · the deck · the engine's log of what it read — SIESTA's `fdf.<stamp>.log`, paired by its output's start (found by the output's row, its `used_log`) | `deck_record.read_parameters_fence` · `script_emit.parameter` · the `siesta-fdf-log` parser | any that writes the fence | `setup.rows` · `setup.engine_only` · `verdict.findings` |

**The table is configuration, not reconciliation.** Each row names the file
that states a fact and the reader that reads it; the files are one run's
aspects and do not disagree (the top of this document), so the table decides
*where each fact is read*, never *which of two answers wins*. That is § 5c.1's
"one source per quantity" made a property of the declaration: a row
contributes the fields it declares and no others, and `record.py` refuses a
table in which two rows are given one field (or one inside another's) for an
engine both serve, the first time the table is asked (`contributors()`) — a
mistake in the table, caught before any record is read.

**The bench summary is a different report**, a comparison of trials
(`web/bench-summary.md`): it builds each trial's row from that trial's files
through the same readers (the instruments' `metrics_of`, `utilisation`, the ending) and is
not composed from this table *(user, 2026-09-26: a benchmark's presentation is
different by nature)*.

**The panel is generic too** (`web/results.md` § 3a): it
renders the record's parts from a table of labels and formatters keyed by
field, so a new field is a label, not a panel change.

### 5d.2 Computation — the sources that are not obvious

Each quantity's file is § 5d.1b's; these are the ones whose choice needs a
reason:

| quantity | why that source |
|---|---|
| engine · version · build | the `.out`'s build header, which SIESTA and TBtrans both print — its `Executable` line says which of the two ran (`siesta_grammar.program_of`) |
| solver | the `.out`'s `diag:` lines — `Src/diag_option.F90`'s `print_diag` prints what SIESTA resolved after reading its options, not what the deck asked |
| ranks asked · ranks run | the wrapper's `ranks / omp` line is written BEFORE the launch, so it is what was asked; the `.out`'s `* Running on N nodes` is what the engine ran on (serial mode is one) |
| start · end | the `.out`'s `>> Start of run` / `>> End of run`: the node's local time, with no zone (§ 2a) |
| engine elapsed | the wrapper's `benchmark:` line — the engine's own wall, launch to exit (§ 5c.1) |
| job started · time limit | the wrapper's `job:` line — the job's start, its header's or, for a run here, its run script's own (`MB_JOB_STARTED`), and the wall the run script tells its engine (`MB_WALL_S`): a queued job's, the same value its launch record holds (`placed_on.time`, both from what the launch sent), and a run here's from its card — the time limit that bounds the engine's run, which the launch record does not hold for a run here |

A PySCF run writes no SCF-timing log — the tee reads the SIESTA family's rows —
but its deck stamps each SCF row of its progress log, so its record states
seconds per iteration from those, by the same rule (§ 5c); its memory and
utilisation come from the monitor's files, as any run's do.

### 5d.3 Setup — three columns from the run itself, and a difference is a finding

For every parameter the engine read: **the catalogue default · what this run
asked for · what the engine used** — each as THE RUN recorded it, never
recomputed from today's catalogue:

| column | SIESTA · TranSIESTA · TBtrans | PySCF |
|---|---|---|
| default | the wrapper's parameters fence (§ 5d.3a), which lists the catalogue's default of every item the rung reads, at launch — the one default for the calculation (`template.default_of`, [`engines/template.md`](?doc=engines/template.md) § 5.4: a vibration's relaxation at the tight values the kind recommends); a run from before the fence has none, and the column is empty | the deck's fence |
| asked | the deck, per keyword and with its unit (`script_emit.parameter(..., deck_text=)`) | the deck's fence |
| used | SIESTA's `fdf.<stamp>.log`, through the `siesta-fdf-log` parser: the value it read, or every reading of a key read to several values | the deck's fence, read off the live objects |

**The rows** are the catalogue items the engine declares for this calculation
and stage (`script_emit.declarations(engine, calculation=, stage=)`) that write
a keyword — an item that writes none is the launch's, in the computation part
— and items that share one block (the three k-grid items, the three
transmission-window items) are one row. **Then `engine_only`**: the keys the
engine read that no catalogue item writes — the defaults nobody chose — each
with `in_deck`, whether the deck carried its label. **Then the
pseudopotentials**: per species, the file the `.out` says it read and its
`PSML uuid`, the file's sha256, and what its header states
(`pseudos.parse_psml_header`).

**`differs` is one rule**: the deck set the item, and the engine did not end up
with it. The deck's spelling is compared with the log's `# above item
originally:` where SIESTA converted it, numbers at fdf's printed precision,
logicals in one vocabulary, blocks row by row. The launch — ranks, threads,
the solver — is not compared here: the record states what was asked
(`launch.ranks_asked`, `launch.threads`) beside what ran (`launch.ranks`,
`solver`); the benchmark summary compares them by its own rule
(`bench.result.compare_asked_to_ran`). **An item the deck does not set cannot differ**: its
asked column reads *engine default*, and its used column is the engine's
reading or readings.

**`EngineParamsResult`** is what the `siesta-fdf-log` parser returns for
`fdf.<stamp>.log`. Its `params` and `blocks` are keyed by fdf's own label rule
— case, `.`, `-` and `_` ignored (`parse/fdf.py`) — so a deck's
`kgrid_Monkhorst_Pack` finds the log's `kgrid.MonkhorstPack`:

| `params[label]` | holds |
|---|---|
| `key` | the key as the log spells it |
| `value` · `number` · `unit` | the reading, with its number and unit when it is a quantity |
| `default` | `True` when the log marks it `# default value`: the deck does not carry the LABEL — the value may still inherit another's (`SCF.DM.Tolerance` reads `DM.Tolerance`) |
| `original` | the deck's spelling, from `# above item originally:` |
| `readings` | instead of one reading: every distinct one, in order, for a key read to several values |

`blocks[label]` holds each `%block`'s rows, verbatim: the lines libfdf writes with
one leading space. A line at column 0 inside a block is a lookup of its own, and
goes in `params` — `LatticeConstant` inside `%block LatticeVectors`,
`TS.Elec.L.UsedAtoms` inside `%block TS.Elec.L` — and a block echoed with no
`%endblock` (`Optical.Vector`) holds the rows it wrote. An example, from a
TranSIESTA device's log:

```text
MeshCutoff          150.0000000             Ry
# above item originally: MeshCutoff          150.0000000     Ry
SCF.DM.Tolerance         0.1000000000E-04     # default value
TS.Contours.Eq.Pole         0.1102479665     Ry     # default value
TS.Contours.Eq.Pole         0.2507105650     Ry     # default value
  -> meshcutoff        number 150.0, unit "Ry", default False, original "150.0000000     Ry"
     scfdmtolerance    number 1e-05, default True
     tscontourseqpole  readings [0.1102479665 Ry, 0.2507105650 Ry] -- no one value
```

The pole energy is a key nobody set: TranSIESTA read it at 1.5 eV, then — with
no `contour.eq` — as the continued fraction's own π·60·kT·0.7, and ran the
second: 42 poles. Which reading a call site used is that call site's, so `used`
never picks one.

### 5d.3a The parameters fence — one block, both engines

The `effective-parameters` block is one format (§ 1a), written through one
emitter and read by one reader (`script_emit.parameter_row`,
`deck_record.read_parameters_fence`). A row per catalogue item the rung reads — its
engine's, its calculation's, read by its stage, or by the one role a point of
a run of points plays, as a SIESTA vibration's call does (`script_emit.declarations`, by
the one rule `template.reads`) — and the record's reader takes the stage's
declared items, each with what its fence and its deck state, showing none that
neither states, so a call's rows are what its role reads; a PySCF
deck writes its own fence, its items narrowed by calculation (`pyscf/layout.py`) — `[item, default, asked, used]` — each one JSON array
after `#   `, so a blank value or one with spaces cannot shift a column; `null`
is *this writer cannot know*. The block's first line says what the columns
are (`script_emit.PARAMETER_COLUMNS_LINE`) — prose, which the reader skips,
as it skips every line that is not a row. **PySCF's deck** fills it line by line (`pyscf.script_input.PARAMS_NAME`) — a report, set aside with the deck's others when two decks are asked whether they are the same calculation ([`execution/job-request.md`](?doc=execution/job-request.md) § 6) — and prints it after setup with all
three columns, `used` read off the live objects; the vibration deck prints it
after its SCF is dressed and before the equilibrium SCF runs. **SIESTA's
wrapper** prints it at launch, in its log beside the deck it is about to run,
with the default alone — SIESTA has not started, so `asked` is the deck's and
`used` the `fdf` log's.

### 5d.4 The deck as run

Its name and sha256 · `current`, whether the stage's deck is still the
calculation it ran — the run settings aside, a re-prep for its job request
keeping it so (`deck_record.same_calculation`, [`job-request.md`](?doc=execution/job-request.md) § 6) — against the deck prep wrote, in the folder
prep wrote it in — the stage's, a bias point's within it, or a vibration
call's phase folder (`runs.Run.prepared`), where the run door places
it; a benchmark trial's record states none, its deck
rendered into its run. That deck is read with the files beside the run's own,
so what a deck reads from a file beside it — a vibration call's coordinates,
which its job writes by design ([`engines/vibration.md`](?doc=engines/vibration.md)
§ 5.11, part 1) — is the run's, and only what prep fixes is compared: one
answer, `runs.Run.current`, which the record and the run's check report
(`Run.report`) both give · for a gathered rung, what was taken from which run,
read from `.gathered-from` — a point of a run of points, its run's at
`run-<n>/` and its own (`runrecord.read_gathered_from`, beside its writer
`write_gathered_from`), each entry said in the one composer's words
(`said`, `runrecord.gathered_said`: *T.DM from 01_seed/run-0*) — the provenance a transport record cites, never a newest-file guess.

### 5d.5 The grammar — the SIESTA family's output lines

**One table of the lines SIESTA, TranSIESTA and TBtrans print** —
`parse/engines/siesta_grammar.py`, stdlib, every pattern read off SIESTA
5.4.2's own writer and named beside it — **and each line's ONE reader**. Every
reader of the family's output takes its lines from here (§ 4a): the reading
pass, the ending scan, the timing rows, the benchmark's
rank count, the SIESTA parser's `can_parse` and the run record (which program
wrote an output, `program_of`), and the wrapper's SCF-timing tee, whose awk
pattern is rendered
from `SCF_ROW_ERE` (a POSIX ERE that is also a Python regex). Matching is
case-blind throughout (user, 2026-05-28).

| lines, and SIESTA's writer | grammar | read by | yields |
|---|---|---|---|
| the SCF row of both phases — `scf:` / `ts-scf:` — and the `iscf` names row (`write_subs.F`) | `SCF_ROW`, `SCF_ROW_ERE`, `SCF_HEADER`, `PHASE_PERIODIC`, `PHASE_NEGF` | `scf_row`, `scf_header`, `scf_floats`, then `cycle_from_header` (or `cycle_positional` before any names row) | a cycle: `{cycle, energy, dDmax, dHmax, ef, phase}` — `energy` is E_KS; under `Spin.Fix`, `ef_up` and `ef_dn` in place of `ef`, each spin channel's own, which `fermi_levels(cycle, channels)` reads per channel |
| before each NEGF row: `ts-q:` names and values, `ts-Vha:` (`ts_charge.F90`, `m_ts_hartree.F90`) | `TS_Q_ROW`, `TS_Q_TOTALS`, `TS_VHA` | `ts_q_line`, `ts_q_row` | on the next row: `charges` {`D`, `E1`, `C1`, …}, `dq`, `qup_minus_qdn`, `vha_ev` |
| convergence: `SCF Convergence by`, `SCF cycle continued`, `SCF_NOT_CONV:` (and its `(required)`), `SCF did NOT converge` | `SCF_CONVERGED_MARKER`, `SCF_CONTINUED_MARKER`, `SCF_NOT_CONV_MARKER`, `SCF_NOT_CONV_REQUIRED`, `SCF_NOT_CONVERGED_MARKER` | the reading pass | each phase's convergence (§ 2b) |
| criteria: `redata: Require … convergence for SCF`, `redata: … tolerance for SCF`, TranSIESTA's echoed tolerances (`read_options.F90`, `m_ts_options.F90`) | `SCF_REQUIRE`, `SCF_TOLERANCE`, `SCF_CRITERION_OF`, `TS_CRITERIA` | `read_criterion_line`, `negf_criteria` | `{phase: {column: {tolerance, unit, required}}}` |
| limits: `redata: Force tolerance`, `Max. number of SCF Iter`, … | `TARGET_LINES` | `read_target_line` | `convergence_targets` |
| a step: `Begin Broyden opt. move = N` (or CG, FIRE), `Begin FC step = N`, `Begin MD step = N` (`state_init.F`); a single point prints none — and which of those kinds move the geometry | `STEP_BEGIN`, `MOVES_GEOMETRY` | the reading pass | `step_kind`, `step`, `step_moves` |
| a force-constant run's steps after its reference: each displaced atom along x, y, z, side −1 before +1 (`Src/fc`) | `FC_STEP_PATTERN`; `fc_step_count(n)`, the run's steps over n atoms | the `.FC` reader (`siesta_fc`), the vibration's finish and its result's charges check, the run's size words ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.4) | — |
| a step's forces, `Atomic forces (eV/Ang):` and its rows — and again, after the step's `Max` lines, each row prefixed `siesta:`, the same forces (`write_subs.F`) | `FORCES_BEGIN` | the reading pass | the step's `forces` |
| a step's partial charges, `Hirshfeld Atomic Populations:` / `Voronoi Atomic Populations:` and one row per atom — its number, its charge in e, its electrons, [its spin,] its species — then a dashed rule and the total (`partial_charges.F90`), printed after the step's SCF when the deck asks (`Charge.Hirshfeld` / `Charge.Voronoi`) | `PARTIAL_CHARGES_BEGIN`, built from `CHARGE_PARTITIONS` — each partition's record word, the deck line that asks for it, the word SIESTA prints and its citation; `charge_partition(word)` its row for either word | the reading pass (its `partial_charges` section); the vibration deck, its result, the Methods paragraph ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.10 ②) | the step's `charges`, each partition by its record word |
| the forces' closing `Max` / `Max … constrained` (`write_subs.F`, printed both, always: every atom's largest component, then the free atoms') | `MAX_FORCE` | the reading pass | `max_force_all`, `max_force` |
| TranSIESTA computing no forces: `ts: *** ALL FORCES AFTER TRANSIESTA HAS RUN ARE WRONG ***` (`m_ts_options.F90`), printed when it does not update forces — every molbuilder device, whose continued-fraction equilibrium contour switches them off whatever the deck asks (`m_ts_options.F90`, *"the forces are not updated, dispite the user requests"*); it then sets the energy-density matrix to zero (`m_transiesta.F90`), which the stress is built from too (`overfsm.f90`) | `TS_FORCES_WRONG` | the reading pass, before the `ts:` echo rule | `forces_not_computed` |
| the stress after each step's forces: `Stress tensor Voigt[x,y,z,yz,xz,xy] (kbar):` and six numbers (`write_subs.F`) | `STRESS_VOIGT` | the reading pass | `stress_voigt_kbar` |
| how a run ends: the fatal markers, `>> End of run`, the relaxation's `outcoor:` heading | `FATAL_MARKERS`, `PROPOR_MARKER`, `RUN_END`, `RELAXED_MARKER`, `UNRELAXED_MARKER` | the reading pass, which `_run_ending.ending_of` asks | § 2b |
| the deck's echo, `*** Dump of input data file ***` … `*** End of input data file ***` (`reinit_m.F90`) | `INPUT_ECHO_BEGIN`, `INPUT_ECHO_END` | `input_echo_edge` | lines skipped |
| the build header, SIESTA's and TBtrans's (`version-info-template.inc`) | `EXECUTABLE`, `BUILD_*`, `PROGRAMS` | `read_build_line`; `program_of` — which of the two wrote it, by its first `Executable` line | `{executable, version, architecture, compiler, parallelisations, <feature>: True}` |
| launch lines: `* Running on N nodes` or serial, `ProcessorY, Blocksize`, `>> Start of run`, `>> End of run` (`runinfo_m.F90`, `timestamp.f90`) | `RUNNING_ON`, `RUNNING_SERIAL`, `PROCESS_GRID`, `RUN_START`, `RUN_END` | `read_launch_line`, `local_time` | `n_mpi_processes`, `processor_y`, `blocksize`, `run_start_local`, `run_end_local` — naive ISO |
| the orbital count, `initatomlists: Number of atoms, orbitals, and projectors: <na> <no> <nkb>` (`Src/atomlist.f`) — a lead run's is what the device's file estimate is built on (`engines/transport.md` § 2a.11) | `ORBITAL_COUNT` | the reading pass | `runtime_info["n_orbitals"]`, `runtime_info["n_atoms_stated"]` |
| the solver, `diag: <label> = <value>` (`diag_option.F90`) | `DIAG_LINE`, `DIAG_FACTS` | `read_diag_line` | `{algorithm, elpa_gpu, diag_blocksize, distribution, parallel_over_k}` — `parallel_over_k` a bool, the printed `T` / `F` read by fdf's words (`parse.fdf.fdf_logical`), `elpa_gpu` SIESTA's GPU key as printed (`no-gpu`) |
| the pseudopotentials: `Processing specs for species`, `Reading pseudopotential information in PSML from:`, `PSML uuid` | `PSML_SPECIES`, `PSML_FROM`, `PSML_UUID` | `read_psml_lines` | `[{species, file, uuid}]` |
| TranSIESTA once per run: the `ts:` start-up echo, the charge distribution at the switch, the electrode checks, each lead's surface Green's function begun (`Calculating surface Green functions for: L`), its file's estimated size (`Estimated file size: 49.170 GB`) and written (`Done creating '<file>'.`, `m_ts_electrode.F90`) — or found and read instead (`Using GF-file '<file>'`, `m_ts_gf.F90`, the lead its name carries as our decks name the file, `runfiles.SIESTA_TSGF`) | `TS_ECHO*`, `TS_CHARGE_START`, `TS_CHARGE_ROW`, `TS_PRINCIPAL_CELL`, `TS_GF_*` | the reading pass | `runtime_info["transiesta"]`: `options`, `electrodes` (each with `principal_cell`, `gf_started`, `gf_file_size`, `gf_done`, `gf_reused`, the recursion's iteration statistics), `contours` (one segment per chemical potential or contour part), `charge_at_switch`; the live reading's `now()["transiesta"]` holds the same facts whenever a `ts:` line was read, and `now()["doing"]` the words of where the run is (§ 2b) |
| a part of the run that begins with a line of its own: `Optical: Performing optical calculation` (`Src/optical.F`), which prints nothing more until its spectrum is written | `PARTS` (`OutputPart`: the part, the line, its words, its note), `output_part` | the reading pass, one rule over the table (`_part_begins`) | `part`, and `doing` the part's words and note |
| `siesta: Emadel`, SIESTA's own Makov–Payne term (`write_subs.F`) | `EMADEL` | the reading pass | `runtime_info["emadel_ev"]` |
| TBtrans set up (`Util/TS/TBtrans/`): the transverse k-points and how they were chosen (`m_tbt_kpoint.F90`); the passes it says it will make — `tbt: Calculate spin UP and DOWN`, `tbt: Calculate spin = UP` or `DOWN`, `tbt: Non-polarized Hamiltonian` (`m_tbt_options.F90` 757–769), its whole loop once per channel (`m_tbtrans.F90`); its energies, `ts: <part> contour points = N` under `ts: >> TBtrans contour <<` (`m_tbt_contour.F90` 551–564) — TranSIESTA prints the same words for its own contours, so only that section's are TBtrans's | `TBT_KPOINTS`, `TBT_KMETHOD`, `TBT_SPIN`, `TBT_CONTOUR_BEGIN`, `TBT_CONTOUR_POINTS` | `tbt_channels`; the reading pass | `now()["loop"]` — the program's own loop beside the SCF, TBtrans's: `k_points`, `k_method`, `channels` — the passes, in `TBT_CHANNELS`' names — and `energy_points`, summed over its contours |
| TBtrans, each pass: its data file opened, `tbt: Initializing data file: <label>.TBT_UP.nc` (`m_tbt_save.F90` 513, a NetCDF-4 build), the name carrying the channel's tag; `tbt: Initial ETA in S s` once its first k-point and energy are done, then `tbt: Calculated N %, ETA in S s` each time another `TBT.Progress` per cent of the pass's loop is (5 by default; `m_tbt_trik.F90` 883–900, 1554; `m_tbt_options.F90` 486–487); `tbt: Completed in S s` (`m_tbt_trik.F90` 1646); then its currents, the `V [V] / I [A]` and `V [V] / P [W]` lines (`m_tbt_save.F90`) | `TBT_DATA_FILE`, `TBT_INITIAL_ETA`, `TBT_PROGRESS`, `TBT_COMPLETED`, `TBT_CURRENT`, `TBT_POWER` | `tbt_channel_of`; the reading pass | `now()["loop"]["passes"]`, one per pass begun — at its data file, or at its first estimate in a build that writes none: its `channel` (its file's tag, else the next the set-up names); `done_pct` (`0` at the first estimate) and `eta_s` while it runs — each line is written at the start of an energy point, so the last is short of 100 % — gone at its `Completed in`, which states `loop_elapsed_s`; its `currents` [{`from`, `to`, `voltage_v`, `current_a`, `power_w`}]. A time that is not a number is not stated (no `eta_s`: TBtrans divides by the share done, and at `TBT.Progress 0` its line at 0 % says `Infinity`). `now()`'s own `done_pct` · `eta_s` are the pass underway's |
| TBtrans's k-averaged text files, per channel (`m_tbt_save.F90` `name_save`): the transmission, its eigenchannels, the device's DOS, a lead's spectral and bulk DOS | `TBT_CHANNELS` (each channel's tag, the catalogue's `tbt` field); the names `runfiles.TBTRANS_AV*` by quantity, `tbtrans.AVERAGED` | `tbtrans.averaged_files`, `tbtrans.read_averaged` (§ 5e) | `{channel: {quantity: file}}`; each file's energies and columns |

**TBtrans's loop, in words** — `tbtrans.loop_words(now()["loop"], over=…)`,
the one sentence the monitor's summary line, the run record and the transport
report say it in (`over`: the run is over, its state the run door's). Each pass
is named by its channel and its place among the passes the set-up names; a
time is said by the span rule (`report_fields.span_words`, `web/ui-contract.md`
§ 4); a percentage as TBtrans printed it, its trailing zeros dropped:

| the loop | live | over |
|---|---|---|
| set up, no pass begun | *setting up its loop: 1 k-point × 401 energies, 2 passes (spin up, spin down)* — its size once its k-points and its energies are both stated, its passes once they are | *stopped while setting up its loop of 1 k-point × 401 energies, 2 passes (spin up, spin down)* |
| a pass begun, before its first estimate (its data file opened; its first energy point can take long) | *spin up (1 of 2): begun, no estimate yet, then spin down* | *stopped during spin up (1 of 2), before its first estimate* |
| a pass underway | *spin up (1 of 2): 40 % done, about 3h left (TBtrans's estimate), then spin down* — and once one completed, *spin down (2 of 2): 40 % done, about 3h left (TBtrans's estimate); spin up (1 of 2) completed in 6h* | *stopped during spin down (2 of 2) at 40 %; spin up (1 of 2) completed in 6h* |
| between passes | *spin up (1 of 2) completed in 6h; spin down (2 of 2) next* | *spin up (1 of 2) completed in 6h; stopped before spin down (2 of 2)* |
| every pass completed | *completed: spin up (1 of 2) in 6h, spin down (2 of 2) in 6h* | the same |

A pass is named by its channel's words — `spin up`, `spin down`, `unpolarized`,
one for each of `TBT_CHANNELS`' names — and its place among the passes the
set-up names; where the output names no passes, by its channel and its place
alone — *spin up (pass 1)*, or *pass (pass 1)* with no channel named either.

**A pass still to come is named, never timed**: TBtrans's estimate covers the
pass underway, and only a pass already done is measured. *Each pass is its
own: a finished run's last progress line is short of 100 % (above), so a
completed pass is said by its `Completed in`, never by its last percentage.*

`tbtrans.py` is not a registered viewer file: it says TBtrans's loop and finds
its transmission files; the output's lines are the reading pass's. It travels
beside every job (§ 4a), for the monitor's summary line. `transiesta.py` is
its sibling for where a run is (§ 2b, `doing`): the SCF row's words and a
device's set-up; the reading pass composes them (`_where_words`) and it too
travels beside every job.

**The phases, as the reading pass keeps them** (what they mean is § 4b):

| phase | its rows | attached to each cycle |
|---|---|---|
| `periodic` | `scf:` — E_KS, dDmax, dHmax, Ef | in a device, `ts-Vha:` |
| `negf` | `ts-scf:` — the same columns | `ts-q:` — the region charges, `dq`, and `qup_minus_qdn` when polarized — and `ts-Vha:` |

A new phase is not a restart: the periodic cycles stay beside the NEGF loop's,
and the new phase starts with its convergence unanswered. A device's step energy
is its last finite NEGF row's E_KS, never the periodic initialization's.

**Worked example** — lines from a TranSIESTA device's `.out`, and what the
readers take from them:

```text
* Running on 10 nodes in parallel.
>> Start of run:  25-SEP-2026  19:49:36
        iscf     Eharris(eV)        E_KS(eV)     FreeEng(eV)     dDmax    Ef(eV) dHmax(eV)
   scf:    7  -437029.337796  -437029.337796  -437029.456473  0.000007 -2.408334  0.000279
SCF Convergence by DM+H criterion
transiesta: Charge distribution, target =   2092.00000
ts-q:         D        E1        C1        E2        C2         dQ
ts-q:  1091.437   509.494   -25.472   509.494   -25.468 -0.291E+02
ts-Vha: -0.18656448E+02 eV
ts-scf:    1  -498887.159627  -501136.521108  -501136.521108 28.835878 -2.408334 92.400865
```

| line | reader | yields |
|---|---|---|
| `* Running on 10 nodes …` · `>> Start of run: …` | `read_launch_line` | `n_mpi_processes` 10 · `run_start_local` `2026-09-25T19:49:36` |
| `reinit: System Label: H2` | `SYSTEM_LABEL` · the `system_label` rule | `runtime_info["system_label"]` `H2` — the label SIESTA names its own files from, which the history's sibling is read with (§ 5.3) |
| `siesta: Constraint (1): pos`, then `[ 1 -- 4, 7 ]` | `CONSTRAINT_LINE` · the `constraint` rule, its ranges line read by `constraint_atoms` | `held` {1, 2, 3, 4, 7} — 1-based as SIESTA echoes them; the reading pass translates them through `engine_atom_index` into `runtime_info["frozen_atoms"]`, for every reader of the pass |
| the `iscf` names row, then `scf:    7 …` | `scf_header`, then `scf_row` → `cycle_from_header` | `{cycle 7, energy −437029.337796, dDmax 7e-06, ef −2.408334, dHmax 0.000279, phase "periodic"}` |
| `SCF Convergence by DM+H criterion` | the reading pass · the ending scan | the periodic phase converged: `phase_converged["periodic"]` · `RunEnding.phases["periodic"]` = True |
| the `ts-q:` pair · `ts-Vha:` | `ts_q_line` + `ts_q_row` · `TS_VHA` | held for the next row: `charges` {D 1091.437, E1 509.494, C1 −25.472, …}, `dq` −29.1 · `vha_ev` −18.66 |
| `ts-scf:    1 …` | `scf_row` → `cycle_from_header` | `{cycle 1, energy −501136.521108, dDmax 28.84, dHmax 92.40, phase "negf"}` with the held values; `now()` gives `residuals` {dDmax, dHmax, dQ} beside the NEGF tolerances |

The first NEGF iteration is 29.1 electrons short of 2092 — 1.4 %, before any
mixing — and its couplings are negative: two symptoms of § 5d.6 at once.

### 5d.6 Verdict — how it ended, whether each phase converged, what was not used

* **How it ended** — `verdict.state` and `detail` for the directory, and
  `verdict.ended` for its output (§ 2b): the output's `run_state` once it
  states an ending — `ended`, `stopped` or `out_of_memory`
  (`_run_ending.CONCLUDED`). An output with no ending yet is running, not
  ended, so it states no `ended` (§ 5d.1a: a field is present only when a
  file states it) — how the run is doing is `verdict.state`'s.
* **Converged** — `verdict.converged`, per phase (§ 2b, § 4b), and each phase
  in its words, `verdict.phase_words` (the ending's, `RunEnding.phase_words`):
  what the Run panel names a phase by, in its converged line and its
  per-phase figures. A TranSIESTA device's convergence is its NEGF phase's.
* **Forces and stress** *(the user, 2026-10-17; plan F14)* — the run's last
  step, from its `RunEnding` (§ 2b): `verdict.max_force_free_ev_ang`, the largest
  force component on its free atoms, those it does not hold; `verdict.max_force_held_ev_ang`, the
  largest over every atom, **stated only when it is the larger** — a held atom
  carries it; `verdict.stress_voigt_kbar`, the stress tensor as SIESTA prints
  it, raw, Voigt order (xx, yy, zz, yz, xz, xy) in kbar — and beside it its
  components in the (x, y) plane, a transport run's electrode plane,
  `verdict.stress_in_plane_kbar` `[[name, kbar], …]` — xx, yy, xy, each named
  and ordered by the tensor's one order (`siesta_grammar.VOIGT`), a list
  because the order is part of the fact: what the Run panel shows. **A TranSIESTA run
  that computes no forces states none of them**: `verdict.forces_not_computed`
  is the sentence in their place, *TranSIESTA does not compute forces in this
  run (it says they are wrong), and so not the stress either*.
* **Findings** — each `{id, text}`, the sentence with its number in it:
  `asked-not-used` (§ 5d.3), and the symptoms:

| symptom | fires when |
|---|---|
| a set-up fault, not mixing | the first NEGF step's \|dQ\| exceeds 0.1 % of the total charge — visible after ONE iteration |
| charge not conserved | \|dQ\| stays above 0.1 % of the total charge — TranSIESTA's own default tolerance, `TS.SCF.dQ.Tolerance` (§ 4b) |
| unphysical coupling | an electrode–device coupling charge is negative |
| potential runaway | \|ts-Vha\| stays beyond 1 eV once the NEGF loop's first iterations have passed, or keeps growing within the phase — the first iterations swing: a converging device went −1.39 → +1.95 eV before settling near 0.4 eV |
| stagnation | dDmax and dHmax stop falling for 20 iterations, or oscillate |
| near the cap | past 80 % of the iteration limit |

**The monitor reports the live state and warns on the live symptoms, and never
stops a run** (`execution/run-reports.md` § 5). *The symptoms and the
divergence verdict are not built — after the finish line (`plans/plan.md`,
Decided 2); the record's one finding is `asked-not-used`.*

### 5d.7 Where it is read

* **The Results tab's Run panel** (`web/results.md` § 3a) — for every kind of
  run. The picker carries the record from
  `/api/results/dir` in its selection event; `lib/results/run-panel.js`
  renders it. A viewer may state a fact the panel states, read through the
  same reader (§ 3a there: one source, and a repeat is not a fault).
* **The SCF plots** stay the trajectory's (`web/trajectory.md`): a device's two
  phases are drawn apart, each residual against the criterion its phase states
  — dHmax against the H tolerance, dDmax against the DM tolerance, the NEGF dQ
  against the charge tolerance (§ 5d.5's criteria lines).
* **The transport record** composes the rungs' records
  (`engines/transport.md` § 2a.12).
* **The memory a stage needs** reads, of each run of the stage, its memory
  peak and where it was read, the ranks and threads its wrapper launched and
  its node (`jobset.memory`, [`execution/job-request.md`](?doc=execution/job-request.md)
  § 3.1a) — those fields alone (§ 5d.1b).
* **The electronic-state read-back** — after the finish line (`plans/plan.md`
  *Decided* 2) — will
  compare the state asked with the one used (`science/chemistry-correctness.md`
  ES10); nothing reads it yet.
* **The monitor's reports** carry the same state, read by the same stdlib
  readers (§ 4a, `execution/run-reports.md` § 2.3).

## 5e. TBtrans's files — one reader each, and a costly reading kept beside its file

*(The user, 2026-10-22: "make this part of the parser of siesta engine would
be my feeling"; "we should use a unified api support rather than handcrafted
code to do this"; "we can let the result to generate the digest - when it is
in the transport directory it can show this progress/function so user can
allow it and/or refresh it"; "no need to modify further the script side";
"Does the digest contain all the metadata information such that even when
the user tried to look at this first using their own script, they can
directly go for the digest if that's all they need?")*

**What TBtrans writes.** A transmission run writes, beside its `.out`, its
**data file** `<label>.TBT.nc` (`.TBT_UP.nc` and `.TBT_DN.nc` for a polarized
point) — every quantity per k-point, energy and orbital, in Ry and Bohr — and
its **k-averaged text files**: `.TBT.AVTRANS_<pair>`, `.TBT.AVTEIG_<pair>`,
`.TBT.AVDOS`, `.TBT.AVADOS_<lead>`, `.TBT.AVBDOS_<lead>`
(`runfiles.TBTRANS_AVTRANS` …, by quantity `tbtrans.AVERAGED`) — written from the same variables, averaged
over the k-points with the same weights (`m_tbt_save.F90`,
`state_cdf2ascii`), their energies printed to five decimals. *Reading a data
file once per quantity costs minutes: on Sol's AuBDTAu point, a 1.6 GB file
stored as 113 × 401 pieces per table took 231,000 reads and four minutes a
report on `/scratch` (2026-10-22) — so one reader, one pass.*

**One reader per file, in the SIESTA family's engines:**

| file | its reader | answers |
|---|---|---|
| a k-averaged text file | `tbtrans.read_averaged(path)`, found by `tbtrans.averaged_files(folder, label, pair=, leads=)` — stdlib, it travels (§ 4a) | the energies as printed and each column, in the file's order |
| a data file | `tbtrans_nc` — a registered FileParser, `tbtrans-nc` → `TransmissionResult` (`result_kind` `transmission`), reading through sisl; its files found by `tbtrans_nc.data_files(folder, label)` | its channel; its energies at full precision, in eV, **ascending**; the device's DOS averaged over the k-points with TBtrans's weights, **per device orbital**, its rows with the energies — read one k-point at a time, one pass over the table (46,450 reads on that point, 5 s here, measured), summed in double precision; each column's orbital (sisl's `o_dev`, sorted) and its atom; the geometry's first orbital of each atom; and the version of the file it read |

**A point's averages are the text files' values on the data file's
energies** — `tbtrans_nc.point_averages(folder, label, pair=, leads=)`, per
channel: T(E), the eigenchannels, the device's total DOS, the first lead's
spectral DOS and each lead's bulk DOS, matched to the data file's energies by
their order within half the printed decimal (`tbtrans.PRINTED_HALF_DECIMAL_EV`)
and refused when the two are not one grid; the printed energies where the
folder holds no data file. They are the data file's own averages to the
text's printed precision — 5×10⁻⁸ relative on that point — and cost a few
kilobytes. The run's transmission round reads the same text files with no data
file, and puts each printed energy on the point's grid by the same half decimal
([`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.9,
`transport.run_words`). **The DOS per orbital** — a region's DOS, a selection's PDOS — has
no text file: it is the `TransmissionResult`'s.

**Both ascending, one order for every reader.** TBtrans prints every
k-averaged text file sorted by energy (`m_tbt_save.F90` `state_cdf2ascii`,
its pivot) and keeps the data file's energies contour by contour, in the
order its deck lists them — one order for a single window, two for a point
that shares energies on a finer grid, whose deck lists the new energies as
interleaved contours (`engines/transport.md` § 2a.16). So the parser holds a
data file's energies ascending, the DOS rows with them, and `energies(path)`
answers them so.

**A data file's reading is kept beside it** — the digest,
`<label>.TBT.digest.nc` (`.TBT_UP.digest.nc`, …; the catalogue's
`.{tbt}.digest.nc`). § 2b reads a run's output once per version of the file
— its size and modification time — and keeps the reading in memory; a data
file's reading costs minutes on a cluster's file system, so `tbtrans-nc`
keeps it **on disk**, stating the version it was read from — the parser its
one writer and its one reader:

| asked | answers |
|---|---|
| `kept_state(path)` | without reading the data file: `kept`, `missing`, `out of date` (a digest that is not a reading of the file as it is) or `being read` (its claim) — with the data file's size, and the words every surface says it in (`Kept.to_wire`) |
| `kept(path)` | the kept reading when it is of the file as it is — never a read of the data file — else `None` |
| `parse(path)` | the kept reading when it is current — a claim beside it whose reader is gone removed, any with `take_over`; else the data file read, its reading kept, and answered |
| `parse(path, fresh=True)` | the data file read again, whatever is kept |
| `parse(path, progress=…)` | the same, telling `progress(k, n)` as each k-point is read — in its caller's thread: a parser starts none (§ 7, rule 3) |
| `parse(path, take_over=True)` | another reading's claim removed, and the file read in its place (below) |

A digest is written through the variable record every NetCDF file
molbuilder writes shares (`ncdata`: each variable's kind, units, words and
source — [`model/datafiles.md`](?doc=model/datafiles.md) § 2–3) and handed
whole to the one writer (`persist.write_bytes`), so a
reading cut short leaves none; a digest of another version is no kept
reading. Whether one is current is
read from its attributes alone, never its tables.

**The digest describes itself, so a person's own script may read it alone**
(NetCDF-4, `molbuilder/tbt-digest@5`, every variable with its units and what
it is, every axis a row of [`model/datafiles.md`](?doc=model/datafiles.md) § 2a with its coordinate; its title, schema,
the molbuilder that read it and its source — the files its variables were
read from — § 2b): the device's DOS per orbital, k-averaged once, on the
energies TBtrans wrote at full precision; the geometry it is of, each atom's
element read from the Hamiltonian TBtrans read beside it
(`<label>.TS.HSX`, when it is there and is the data file's geometry — the
data file states no elements); the k-points and their weights; each lead's
name, chemical potential and temperature; TBtrans's own k-averaged
transmission, eigenchannels, total DOS and the leads' DOS, each naming the
text file it came from; and the data file's name, size, time and what it
states of itself. Every variable and attribute, with what it is: [`model/datafiles.md`](?doc=model/datafiles.md) § 9.6. A digest is
opened by the one opener every data file is (`ncdata.opened`) and read at
its own schema alone — a cache no family reads, the one schema compared by
hand ([`execution/job-contracts.md`](?doc=execution/job-contracts.md)
§ 6.1b): one of another schema, or one that does not open — damaged — is no
kept reading, no version of it a note for the person, and the next reading
writes it anew; any other error is an error, never a silent reading
again. **Its atoms are listed by engine index** — TBtrans's geometry,
TranSIESTA's order, the device run's — **and it carries its atom index map**
([`model/overview.md`](?doc=model/overview.md) § 2.2b):
`atoms_listed_by` `engine_index`, `atom_index_base` `0`, and per atom
`engine_atom_index` and `user_atom_index` — **handed to the parser by the
caller that knows the run** (`tbtnc.read_points` asks the run door for the
point's map; a point's `shared/` files take the point's; the post-processing
layer's `parse` asks `atom_index_map`), the parser knowing no calculation
(floor 1); `device_orbital_atom` and `device_atom` count by engine
index, marked so. A data file no run of ours holds has no run to answer: its
digest states `engine_index` and no user index, its `atom_index_why` saying
so (F3). **A digest
that states no user index for a file a run of ours holds reads as out of
date** — the next reading writes it whole. **What it does not hold, it says**: each orbital's type
is the device run's `<label>.ORB_INDX`, which the data file does not state.

**One reading of a data file at a time, wherever it is asked** *(the user,
2026-10-22: "how do you avoid accidental multiple digest generator to
run?")*. Two tabs, a second click, the server and `summarize task` on the
command line — on any node that shares the file system — may each ask. A
reading starts by **claiming** the data file: it creates
`<digest>.reading` through the one writer, exclusively
(`persist.write_bytes(…, exclusive=True)`: a unique file beside it, linked
into place or refused), stating the host, the process and when the kernel
started it (`joblist.started_of`), when the reading began and how far it is
— k-point *i* of *n*, rewritten as it goes; the claim is removed
once the digest is in place. **Any other asker finds it and does not read**:
`kept_state` answers `being read`, with the claim, and `parse` refuses by
name (`ReadingClaimed`) — so the page shows that reading's progress, the
server's own or another process's, and `summarize` says who is reading and
goes on without that point's DOS by region. **A claim whose reader is gone**
— on this host, its process no longer there, or another process now under
its id, or this very process reading no such file (a claim copied or
restored with its folder) — is stale: the next asker removes it, and reads
or answers the kept reading. **One on another host** cannot be asked
whether its process lives: it stands, the page saying since when and how
far, and *Take over* — `take_over`, on the person's word — removes it and
reads in its place; a reading whose claim is taken over stops at its next
k-point. Nothing guesses a timeout.

**Every NetCDF file this parser opens goes through the one door** — one
access, one handle, closed before the next; the measured failures that make
the rule, and the rule for every data file molbuilder keeps, are
[`model/datafiles.md`](?doc=model/datafiles.md) § 4. This parser's long
reading is a series of accesses, one k-point an access (113 opens on Sol's
AuBDTAu point: 1.4 s held, 5.6 s reopened, on this workstation's disk) — so
the page's other requests run between its steps and never meet a held
handle — each step checking the data file is the version the reading began
with, and refusing a file that changed rather than mix two.

**A data file's tables are read on a person's word, never as a side effect
of looking — and only a finished point's.** The run door, the run record and
a folder's file list read no data file; the transport report reads the text
files, the kept readings and, where a point's reading is not kept, the data
file's energy list alone (a small read, the full precision the text files are
put on), and says of each finished point's reading whether it is kept,
offering to read it (`engines/transport.md` § 2a.12); `summarize task` reads
the ones missing or out of date, saying so (`transport.tbtnc.read_points`). A
running point's data file is TBtrans's while it writes, and a stopped one's
is partial: neither is read.

## 5f. An optical calculation's spectrum — SIESTA's `.EPSIMG`

**What SIESTA writes.** A deck with `OpticalCalculation true` makes SIESTA,
after its SCF, compute the imaginary part of the dielectric function for a
field along `Optical.Vector` — first-order perturbation theory over the
self-consistent states, the transitions between them (`Src/optical.F`;
[`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 3.1) — and write `<label>.EPSIMG`: a header of `##` lines, each title
followed by its value line — the energy range in eV, the number of spin
components, and per spin the f-sum rule and the Drude term's plasma
frequency squared in Ha² — then one row per energy, the photon energy ħω in
eV and ε₂ for each spin component. The energies are `wmin + (i-1)·dw`,
`dw = Optical.Broaden / 10` (`Src/optical.F:287`). Beside it SIESTA writes
`<label>.contrib.EPSIMG`, each band pair's share at each energy: the
engine's scratch ([`execution/job-contracts.md`](?doc=execution/job-contracts.md)
§ 4.2a), read by nothing.

**One reader, every caller:**

| file | its reader | answers |
|---|---|---|
| `<label>.EPSIMG` | `siesta_epsimg_reader.read_epsimg(path)` — numpy and its siblings; it travels in `mb_vibration.pyz` (`runwrap.members`) | the photon energies, ascending; ε₂ over `(spin, energy)`; the spin channels, in the SIESTA family's names (`siesta_grammar.CHANNELS_BY_SPIN_COMPONENTS`: `unpolarized`; `up`, `down`); the header's range, f-sum and Drude term per channel |

The registered parser, `siesta-epsimg` → `DielectricResult` (`result_kind`
`dielectric`), answers through it — a person's script through
`postprocess.parse`, the Results tab's file card — and an optical call's
record step reads the file with the same function beside the job
([`engines/vibration.md`](?doc=engines/vibration.md) § 5.11, part 8). **It is
claimed by its first line**, never by its name alone: `.contrib.EPSIMG` ends
the same way. **Refused by name**: a header missing a title or its value,
a spin count other than one or two, a header line after the rows, a file
with no rows, a value that is not a number, a row of another width than the
header's channels make, energies not ascending, and rows that do not run
the header's range at either end — a file cut short by a call stopped while
it wrote, which read whole would end the spectrum early with nothing said.
**Its reading is not kept**: a file is a few megabytes of text, read in a
fraction of a second (50,001 rows, 0.15 s, measured on the CO₂ end-to-end
run's frames).

## 5g. An SCF's eigenvalues — SIESTA's `.EIG`

**What SIESTA writes.** Every SCF leaves `<label>.EIG`, the Kohn–Sham
eigenvalues it ended with, as sisl reads it too (`sisl.io.siesta.eigSileSiesta`):
the Fermi level in eV alone on the first line; the number of bands, of spin
components and of k-points on the second; then each k-point — its index,
then its eigenvalues in eV, every band of the first spin component and then
of the second, running on over the lines after it. A listed file of the
run's ([`execution/job-contracts.md`](?doc=execution/job-contracts.md)
§ 4.2a): never carried to the next SCF, kept with a call taken over.

**One reader, every caller:**

| file | its reader | answers |
|---|---|---|
| `<label>.EIG` | `siesta_eig_reader.read_eig(path)` — numpy and its siblings; it travels in `mb_vibration.pyz` (`runwrap.members`) | the Fermi level; every eigenvalue over `(spin, k-point, band)`; the spin channels (`siesta_grammar.CHANNELS_BY_SPIN_COMPONENTS`); and `Eig.homo_lumo_gap_ev(fermi_by_channel_ev)`, each channel's Kohn–Sham HOMO–LUMO gap about its Fermi level — the lowest eigenvalue above it, over the k-points, less the highest below; on a metal the spacing of the levels there |

The registered parser, `siesta-eig` → `EigenvaluesResult` (`result_kind`
`eigenvalues`, the gap taken about the file's own Fermi level), answers
through it — a person's script through `postprocess.parse`, the Results
tab's file card — and an optical call's record step reads the file with the
same function beside the job, its gap taken about each channel's Fermi level
the call's output states, kept in the optical data file
([`engines/vibration.md`](?doc=engines/vibration.md) § 5.12). **It is
claimed by its name and its first two lines.** **Refused by name**: a first
or second line not shaped so, a spin count other than one or two (a
non-collinear or spin-orbit run; an optical deck molbuilder writes computes
one channel or two), a value that is not a number, and a k-point holding
fewer eigenvalues than the counts make, or fewer k-points — a file cut
short.

## 6. Adding a parser

The shape every parser follows — a real minimal `FileParser` (mirrors
`parse/sidecars/transport.py`): read a file, return a typed result via the
sub-package's envelope helper. The file is a row of the catalogue first
(`runfiles.WRITTEN`, its `ROLE_*` constant; [`job-contracts.md`](?doc=execution/job-contracts.md)
§ 2.2a), and the parser names it by that constant and claims it by its role.

```python
# molbuilder/parse/sidecars/mykind.py
from pathlib import Path
from molbuilder.parse.base import FileParser
from molbuilder.parse.types import SidecarResult
from molbuilder.runfiles import ROLE_MYKIND, role_of   # ".mykind.json", its row
from molbuilder.mykind import FAMILY        # what its reader declares: version, floor, rows
from ..errors import FileUnreadable          # a parser's refusal of its file, marked
from ._helpers import build_sidecar_result   # fills the envelope: schema_version,
                                             # parsed_at, parser_name, source
from ._helpers import read_record            # the record read by key (persist), its
                                             # refusals the parser's own


class MyKindError(FileUnreadable):
    """A ``.mykind.json`` that does not read, naming the file."""

class MyKindSidecarFileParser(FileParser):
    name   = "mykind-json"
    label  = f"molbuilder {ROLE_MYKIND} sidecar"
    hint   = f"files ending in {ROLE_MYKIND}"
    output = SidecarResult

    @classmethod
    def can_parse(cls, path: Path) -> bool:
        return role_of(path.name) == ROLE_MYKIND and path.is_file()

    @classmethod
    def parse(cls, path: Path) -> SidecarResult:
        payload = read_record(path, family=FAMILY, refused=MyKindError)
        return build_sidecar_result(payload=payload, kind="mykind",
                                    parser_name=cls.name, source=path)
```

**A result's tag is its format's name and the version of the payload its reader hands
over** (`build_sidecar_result` composes it from the payload's own `schema`, or its
integer `schema_version`) — never typed by hand. A record is read by key at any
version and its version said ([`execution/job-contracts.md`](?doc=execution/job-contracts.md)
§ 6.1b); a reader that hands its record over in today's shape (the structure pair, a
description, a plan) tags it today's version.

**It claims by its role and refuses on parse.** `can_parse` asks the name
alone, never the file's version — a benchmark's plan, `job-set.json` as a
ladder's is, by its name and its place, a benchmark's folder
(`calcdirs.where`; `job-set-sweep`); a transport calculation's description,
`task.json` as every calculation's is, by its name and its kind, its own
`calculation` read as the file holds it (`transport-task`): a record of
another version is listed as this parser's, and opened, `parse` reads it by
key, its version said (`read_record`, through `persist.by_key` and the
family it is handed; [`job-contracts.md`](?doc=execution/job-contracts.md)
§ 6.1b); one below its family's floor, or one that does not read, `parse`
refuses in its reader's words — what it found and the way on, its family's
(`Family.oldest_way`): a transport calculation's `<label>.transport.json`
before version 19, *jobset summarize task writes it again* (the command as a
person types it); a run of points' index, a run's
`notified.json`, a benchmark's plan and a transport calculation's
description, each with its reader's words. A
`can_parse` that read the version would hide the file — listed as no
parser's, opened *No registered file parser knows how to handle …* — where
the person was owed why it does not open. Every refusal of its file a parser
raises carries the mark of a file its reader cannot read
(`persist.FileRefused`) — a `ParseError`'s file refusal,
`parse.errors.FileUnreadable`, or its reader's own marked type — so the
command line and the web server say it at their edge.

Then **register it at import** in the sub-package's `__init__.py`
(`from .mykind import MyKindSidecarFileParser` → `register(MyKindSidecarFileParser)`)
and add an L2 test under `tests/parse/`.

Per parser kind, the specifics:
- **Engine output parser** (`parse/engines/`) — three layers (§ 4a): the
  format's **grammar table**, each line with its one reader; a **reading pass**
  over it (`feed` · `now` · `finish`); and the registered **FileParser**, which
  feeds the pass the whole file and builds `TrajectoryResult` arrays from
  `finish()`. The first two are stdlib; the output's catalogue row names them
  (`reads`: `ending` for a run output, § 5.5; `live` for a pass the monitor
  runs; `loop_words` where its program reports a loop), and by that row the
  modules it names travel beside the job (`runwrap.members`) —
  each with the modules it states it needs beside it, its `TRAVELS_WITH`
  (its grammar, the rule engine it runs on). `can_parse` sniffs content markers in the **first few
  hundred lines** (SIESTA scans 300; molwatch keys off the first 5) — not a
  fixed byte window. An engine's own account of its settings is an
  `EngineParamsResult` (`siesta_fdflog.py`, § 5d.3).
- **Sidecar FileParser** (`parse/sidecars/`): `can_parse` matches the
  `.<kind>.json` suffix; the result's `schema` is `"<kind>/v<N>"`. The
  readers of a calculation's OWN records -- a transport calculation's
  `task.json` (`transport-task`) and a benchmark's `job-set.json`
  (`job-set-sweep`) -- read through their owners' doors, so they sit on
  those records' floors (`molbuilder/task_reader.py`, floor 2;
  `molbuilder/jobset/sweep_reader.py`, floor 3) and the registry, on floor
  1, imports neither: each surface registers both as it starts
  (`calculation.register_readers` -- the web app, the command line; the
  test suite's conftest as a surface would).
- **Instrument FileParser** (`parse/instruments/`): `output =
  InstrumentResult`; `can_parse` matches the wrapper's own suffix
  (`.scf-timing.log`, `.monitor.log`, `.util.csv`); the result carries
  `metrics`, a one-level dict (§ 5c). Where two instruments describe
  one figure, the choice is a **resolver** beside them (§ 5a) — never one
  parser reading the other's file.
- **Directory readers** (`parse/dirs/`): **compose readers that own their
  formats** (forbidden pattern #1 below), never parse files inline, and know
  no calculation — the run they are about is named by their caller, the run
  door. The
  reserved `.fdf` / `.py` blocks are not a parser kind: `deck_record`'s
  readers read them (§ 1a).

---

## 7. Forbidden patterns

These stop the next round of parallel parse paths:

1. **Directory readers compose readers that own their formats — no inline
   file-level parsing.** Need a new file read? Add the reader first. WHICH reader is the
   question's: the registry for *what typed result does this file hold*,
   `_run_ending.ending_of` for *how did this run end* (§ 5.4 carries the
   split and the measurement behind it). (A convention today, not yet
   lint-enforced.)
2. **The block readers do NO I/O.** They take a string; a path-taking caller
   reads the file and passes the body — some callers hold the text from a
   request body rather than a path. Held by review.
3. **FileParsers do not spawn subprocesses, network calls, or threads** —
   parsing is pure local-file I/O; background work belongs to the JobMonitor.
4. **`ParseResult` subclasses are frozen.** Never mutate after construction; use
   `dataclasses.replace(result, …)`.
5. **A new `ParseResult` subclass requires a new `result_kind` value + a doc
   update** — one shape, one discriminator.
6. **Adding a curated key list** (e.g. `engine_body_summary`) requires a doc
   update + a test — these lists are the load-bearing contract for downstream
   consumers.
7. **No engine-specific code outside `parse/engines/` and `parse/coords/`.** The
   composer stays engine-agnostic; engine logic lives in the leaf parsers.
8. **No time field without a clock in its name** (§ 2a). `wall_clock_s` is an
   epoch, `elapsed_s` counts from the run's start, and a value the file does not
   carry stays `None` rather than being converted from the other kind.
9. **No silent absorption.** A token the parser does not recognise is recorded
   AND flagged — a `ParseWarning` (§ 2), or a refusal where the value is
   load-bearing — never quietly accepted as what the run did. A future print
   shape from an engine must surface as something a reader can see; the
   alternative is a value that looks measured and is not. The SIESTA reading
   pass carries it for the build's parallelisations and the solver's algorithm
   (`parse/engines/siesta_reader.py`), each naming the vocabulary it validated
   against.
10. **One engine line, one reader** (§ 4a). A line of an engine's output is
    matched only through its grammar — `siesta_grammar`, `molwatch_grammar`,
    `pyscf/end_lines` — never by a second pattern; a generated program (the
    wrapper's awk) takes its pattern rendered from the table.
11. **The reading layer is stdlib-only, and it travels** (§ 4a). A grammar, a
    reading pass, and every module of the monitor's bundle
    (`runwrap.members(MONITOR_BUNDLE)`) import nothing but the stdlib and
    each other, and read the same whether imported
    from the package or from `mb_monitor.pyz`.
12. **The run record never builds a trajectory** (§ 5d.1). It reads what its
    rows' readers state; the SCF plots read the trajectory the viewer loads.

