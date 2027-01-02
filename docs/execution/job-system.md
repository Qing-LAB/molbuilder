# The job system — the jobset protocol

**Role:** contract
**Domain:** execution
**Owns:** the jobset words (calculation, task, stage, group, run, run of points, warm and cold, saved state, run script, the ledger); the task acted on group by group; the states of a stage and a group, and the acts that move them; *Changed since prepared*; the next step; the prep protocol (§ 5.0); the verbs' grammar and printed commands (§ 5.3); what a stage takes, `--from` / `--cold` / `--gather`, and launching again (§ 5.4); the launch protocol (§ 6.0), from the terminal or the Jobs tab; a sequence of groups; `molbuilder jobs` and the Jobs tab's list and acts (§ 6.0a); every refusal and its way on; the benchmark verbs (§ 7)
**Read with:** [`execution/running-a-job.md`](?doc=execution/running-a-job.md) (a run at run time, and its states, § 4.2) · [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) (a run of points) · [`execution/job-request.md`](?doc=execution/job-request.md) (the request's keys, groups § 3.3) · [`execution/project-layout.md`](?doc=execution/project-layout.md) (the folder on disk) · [`execution/checkpointing.md`](?doc=execution/checkpointing.md) (saved states, § 9) · [`execution/scheduler.md`](?doc=execution/scheduler.md) (placement and the header) · [`execution/job-contracts.md`](?doc=execution/job-contracts.md) (file formats) · [`execution/architecture.md`](?doc=execution/architecture.md) (the floors and doors) · [`execution/submission.md`](?doc=execution/submission.md) (nothing sent unseen, one job at a time) · [`execution/generator.md`](?doc=execution/generator.md) (the benchmark) · [`execution/worked-example.md`](?doc=execution/worked-example.md) (one calculation, end to end)

---

## The short version

**Everything is a job set**: one calculation is a job set of one, a ladder or
a benchmark a bigger one, and the same verbs drive each (§ 1).

- You **describe** a calculation once, and its job request gives each stage a
  **group** number (*The task*, § 5.1).
- **`jobset prep task`** prepares the groups you pick, for the machine whose
  record it names, deciding everything before it writes anything (§ 5.0).
- **`jobset launch task`** sends **one** job — the next group whose upstream
  has finished, or one stage again — shown, and asked once (§ 6.0, § 5.4).
  The Jobs tab sends a ready group, or a failed stage launched again, the
  same way, one job a click (§ 6.0, *From the Jobs tab*).
- **`jobset status`** says where every stage stands, and the line that moves
  each group (*The next step*). Every verb is in one table (§ 5.3).
- **Nothing starts a stage but you**, or a sequence of groups you name at one
  launch. Every run is kept; going back is a `checkpoint restore` (*How the
  checkpoint supports you*). Every refusal names its way on.

**Reading map.** The section numbers are fixed by the code that cites them, so
the categories interleave:

| you want | read |
|---|---|
| **the rules, as you use molbuilder** | *Runs, stages and checkpoints* (the words, the task, the states, the next step, every refusal, what molbuilder does and what stays yours, the checkpoint) · § 5.0 prep · § 5.1 describe · § 5.3 the verbs · § 5.4 what a stage takes, and launching again · § 6.0 launch, and *A sequence of groups* · § 6.0a `molbuilder jobs` · § 7 the benchmark |
| **the design — why it is built this way** | § 1 what the job system is · § 2 the six decisions · § 4 where the plan comes from |
| **the developer's reference** | § 3 the plan's fields · § 5.2 what prep lays on disk · § 6.1 when a header is written · § 7.1 the benchmark's one composer · § 8 what this contract does not own · § 9 the layers |

---

## Runs, stages and checkpoints — the contract

> *"the contract really should be a rule for the user: what you should do and
> what you should not do otherwise things could be broken, and here are the
> tools for you to keep track of intermediate known good states"* · *"run
> continue warm or cold is user's decision, and error or not, that's user's
> responsibility"* (user, 2026-10-07)

**molbuilder is a research tool, not a guard.** It keeps your runs apart,
tells you truthfully where each stands and how it ended, and keeps the states
you can go back to. It never decides for you whether a result is good, whether
to run again, or how. This block is the contract for runs and stages; the
numbered sections say how each part works.

### The words

The project's word index is [`README.md`](?doc=README.md), *Words this
repository uses in a specific way*; science terms are in
[`science/overview.md`](?doc=science/overview.md) § 8. The words below are
this chapter's own.

| word | what it is |
|---|---|
| **calculation** | one folder, described once by `task.json` and its template, and asked to run by its job request, `job-request.json` ([`execution/job-request.md`](?doc=execution/job-request.md)) |
| **task** | the calculation, as the verbs name it: `jobset prep task`, `launch task`, `summarize task` |
| **stage** | one step of the calculation's ladder — `coarse`, `relax`, `device` — named in the description |
| **group** | the stages one number names in the job request: stages that take nothing from each other, prepared together and launched together as one job (*The task*) |
| **run** | one launch of a stage. Every launch is a new run, numbered on from the last, each its own folder: `01_coarse/run-0`, `run-1`, … A run is one start of its run script; to continue it is to launch again ([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.6.1). The code names a run's folder its *attempt*, and `status` heads that column so |
| **run of points** · **point** | a run whose work is several engine runs, each a **point** in a folder of its own below the run: a transport stage's frames × voltages, a SIESTA vibration's calls. One launch, one job walking its points, one state ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md)) |
| **warm** / **cold** | what a run starts from. **Warm**: the restart files (density, geometry, optimiser history — [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 4.2a) a run left. **Cold**: none of them; the engine starts from the deck alone |
| **saved state** | a checkpoint of the whole calculation folder — an id, a note, the time ([`execution/checkpointing.md`](?doc=execution/checkpointing.md)): `molbuilder checkpoint save / list / restore / tag`. Not *prep's checkpoint N*, a numbered row of the prep protocol (§ 5.0) |
| **run script** | the shell script prep writes for a stage and the compute node runs, `<label>_<NN>_<stage>.run.sh`: it enters the engine's environment and runs the engine, from start to end ([`execution/running-a-job.md`](?doc=execution/running-a-job.md)). The code calls it *wrapper* (`runwrap`, prep's `STEP 4 · WRAPPERS`) |
| **the ledger** | the calculation's `jobset-decisions.log`: every check that refused, every question and its answer, what each prep and launch found and each run took (§ 5.0, § 6.0) |

### The task — prepared group by group, launched group by group

> *"we can let prep to prep the whole task and ask the user which stage it
> intend to do"* (user, 2026-10-07) · *"the stages should have a group number
> assigned to it"* (user, 2026-10-11)

**The verbs act on the task — the calculation `task.json` describes — group
by group.** Each stage states a group number in the job request
([`execution/job-request.md`](?doc=execution/job-request.md) § 3.3): the stages with one
number are **one job**, prepared together and launched together.

**A group is stages that take nothing from each other**, run one after
another in one job; what its members share — one queue, the same counts — is
[`execution/job-request.md`](?doc=execution/job-request.md) § 3.3's. **Stages that build
on each other are separate groups.** To have them go unattended in one job,
name them at one launch: a **sequence of groups**, where each later group is
launched in its turn, taking what it builds on then (§ 6.0, *A sequence of
groups*).

```
jobset prep task      # the groups, and which are prepared; prepare the one(s) you pick
jobset launch task    # send the next group whose upstream has finished -- one job
jobset status         # every stage: where it stands, and what is next
jobset summarize task # read a result that gathers stages (a transport I-V, a sweep, Raman refined)
jobset prep bench <stage> · launch bench <stage> · summarize bench <stage>
                      # a benchmark measures ONE stage, named (§ 7)
```

#### What a stage takes, and when

**What a stage takes from the stages before it is files, copied in at its
first launch** — an optimization ladder's restart files, a transport stage's
inputs, a displacement sweep's relaxation. No stage's deck depends on another
stage's run, so **every stage is prepared any time**, and what it takes is
copied when the run it comes from exists. **By default it takes the newest run
of what it builds on, which must have finished**; `--from` and `--cold` choose
otherwise, and a stage launched again follows the same rules. Each kind's
rules are § 5.4.

#### The states, and what moves them

*R-P…* (prep) and *R-L…* (launch) in the tables below are the refusal ids of
*Every refusal, and its way on*, below.

**Three things have a state, and nothing stores it.** A **stage**, its
**group** and each **run** of a stage are read from the files every time —
`task.json`, `job-set.json`, the run folders and their records — by one door
each: the ready door (`ready.task_state`, `ready.readiness`,
`ready.GroupAnswer`) for a stage and a group, the run doors
(`materialize.ever_launched`, `parse.dirs.run_status`) for a run
([`execution/architecture.md`](?doc=execution/architecture.md) § 3.2). `status`, `prep`,
`launch`, the Results tab and Task setup all ask the same doors, so they cannot
disagree.

**Five acts change what the doors read.** Every edge in the diagrams below
names its act and, after the `·`, who makes it:

| act | who | what it writes |
|---|---|---|
| **`prep task`** | `prep_task` | a group's files and rows; for a calculation that reuses a finished one, the runs of the groups it copies in |
| **`launch task`** | `send_launch` | fills a run and sends it |
| **the run** | the scheduler and the run script | its output and its conclusion |
| **`checkpoint restore`** | `checkpoint` | the whole folder, put back |
| **the description and its job request** | Task setup's Save, `molbuilder describe`, or either file by hand | what each stage's files are compared with, which stages there are and how they are grouped — never a stage's files |

**What marks each state.** No file holds a state, and none is named for one.
A state is read from the files the acts write: some by a file being there — a
stage's row, a run's launch record — some by what one says — the row's
members, the marker's exit code. Every such file is a row of the manifest
([`execution/project-layout.md`](?doc=execution/project-layout.md) § 5), which names its
writer and the one door that reads the file:

| what | it is | when the files say | the door that reads the state |
|---|---|---|---|
| a stage | **described** | the description names it (`task.json`'s `stages`; its group, `job-request.json`'s) | `task.of`, `job_request.of` |
| | **prepared** | its job's row is in `job-set.json` — the row's `group` and `members` name the job prep formed it in, which launch sends and `status` shows (§ 3) | `Calculation.job` |
| | **ready to launch** / **waits for** | the newest run of each stage it builds on has finished / has not | `ready.first_launch_takes` |
| | *grouped otherwise now* — a note beside its state, never a state of its own | the job request groups it otherwise than its row's `group` and `members` say, or numbers that group otherwise: it launches in the job prep formed, by prep's number | `ready.regrouped` |
| | **launched** | a run of it has a launch record, `run.json` | `materialize.ever_launched` (`runrecord.launch_record`) |
| a group | **prepared** / **launched** | the job prep formed: its rows' `group` and `members` / a member is launched | `ready.GroupAnswer` — the one answer every verb and surface reads (below) |
| | **its job holds a stage removed** | a member's row is a stage the description no longer holds, beside one it holds; a job of removed stages alone is not listed | `ready.left_the_description` |
| | **its members changed** — the job request's group, as prep forms it | a launched member's row names other members than the job request's group holds | `ready.launched_without` |
| | **goes in job N** | a sequence still going holds it and has not launched it yet (§ 6.0, *A sequence of groups*) | `ready.held_by_sequence` (`joblist.is_going`) |
| a run | **pending** — opened, not launched | its `run-<n>` folder is there, stamped by its `calcdir.json` (`role: run`; a run of points' run, `container` — its points are the runs), with no `run.json` | `paths.attempts_in`, `runrecord.launch_record` |
| | **queued** · **running** · **finished** · **failed** · **unreadable** | the run door's reading of its launch record, session log, output and conclusion marker, in the order of evidence ([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2); *converged* is its own column, never the state | `rundir.run_state_of` (`parse.dirs.run_status`) |
| a point, a run of points | *done*, *not run*, *left out*, and the run's own state | [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 4 | `continuation.points_state` |

**What a run started from is a record, not a state**: the run it continues
from, its `run.json`'s `continued_from`; a transport stage's inputs, each from
its run, `.gathered-from`; a point's start, its `.continued-from`; a point taken
over, the index's `taken_from` — each written once (§ 5.4).

*A stage* — the ready door's answer (`ready.readiness`):

```mermaid
stateDiagram-v2
    direction TB
    state "described" as described {
        state "preparable" as preparable
        state "waits before it can be prepared" as waitsprep
        [*] --> preparable
        [*] --> waitsprep : a template that does not resolve, or put into a launched group
        waitsprep --> preparable : the template fixed, or a group of its own · Save
        preparable --> waitsprep : the template edited so it does not resolve, or put into a launched group · Save
    }
    state "prepared, never launched" as prepared {
        state "ready to launch" as ready
        state "waits for a run it builds on" as waits
        [*] --> ready
        [*] --> waits
        waits --> ready : that run finished · the run
        ready --> waits : that stage launched again, or prepared again · send_launch, prep_task
    }
    state "launched" as launched
    state "its launch record does not read" as unreadable
    state "removed" as removed
    [*] --> described : molbuilder describe, or Task setup's Save · describe
    described --> prepared : prep task --group N · prep_task
    described --> launched : prep task --group N, a group a transport calculation reuses, its runs copied in · prep_task
    launched --> described : restore the state saved before the prep that copied it in · checkpoint
    prepared --> prepared : prep task --group N again, its group whole · prep_task
    prepared --> launched : its group's first launch · send_launch
    launched --> launched : launched again — alone, or its group whole · send_launch
    launched --> launched : prep task --group N, its job request changed — what it computes the same · prep_task
    launched --> prepared : restore the state saved before its group's first launch · checkpoint
    prepared --> described : restore the state saved before its prep · checkpoint
    prepared --> unreadable : its run.json edited, and not readable · by hand
    launched --> unreadable : its run.json edited, and not readable · by hand
    described --> removed : the description drops it · Save
    prepared --> removed : the description drops it · Save
    launched --> removed : the description drops it · Save
    removed --> described : restore the state saved before it was removed · checkpoint
    removed --> prepared : restore the state saved before it was removed · checkpoint
    removed --> launched : restore the state saved before it was removed · checkpoint
```

| state | what `status` shows | what may come next |
|---|---|---|
| **described**, preparable — no row in `job-set.json` | *described* — what its first launch will take | `prep task --group N` |
| **described**, waits before it can be prepared — a template that does not resolve, or a stage put into a group launched without it | *described* — *waits before it can be prepared:* and why | the template fixed; a group of its own (R-P5) |
| **prepared, ready to launch** — its row, its deck and scripts rendered from the records **as they stood when you prepared it**, its first run opened with its own files, nothing taken | *pending* — *ready to launch*, what it takes, and which molbuilder prepared it when another did | its group's first launch; or prepared again |
| **prepared, changed since prepared** — its records resolve now to other values than its prep recorded | *pending* — *changed since prepared:* each value, `was → now` | prepared again: nothing ran; or launched as it was prepared, the change said (*Changed since prepared*) |
| **prepared, waits for** a run it builds on — not finished, or not there; or the stage it was prepared to continue from is removed from the description | *pending* — *waits for:* and what; a stage removed, its group's prep line | that stage launched or let finish; or prepared again — a stage removed, its prep takes what it continues from now |
| **prepared, grouped otherwise now** — the job request regroups it, or numbers its group otherwise, after its prep | its own state, and the job request's grouping or number beside it — *it launches as prepared*, by prep's number | launched in the job prep formed; or prepared again, every group the old job's members are in now named in one prep (R-P6) |
| **launched** — a run of it has a `run.json` | the newest run's state, *converged* in its own column; *changed since prepared* when its records changed | launched again; prepared again for its job request; a change to what it computes (below) |
| **its launch record does not read** | *unreadable* — the record's own words | what the words say; nothing launches or prepares it until it reads (R-L21) |
| **removed** — no longer in `task.json`; its folder, runs and number kept | not listed — but beside a member its job holds still described, *its job holds a stage removed*; `jobset scratch` still lists the scratch folders its runs keep | the state saved before it was removed, restored: it is back as it was ([`execution/project-layout.md`](?doc=execution/project-layout.md) § 4.2) |

**What may come next for a launched stage:** launched again — alone, or its
group whole: warm, `--cold`, `--from`, `--gather` (§ 5.4); prepared again for
its job request, what it computes kept
([`execution/job-request.md`](?doc=execution/job-request.md) § 5); a change to what it
computes is written and said, and computed by another stage, an extension, or
its group started from the beginning (*Changed since prepared*, *Changed after
it ran*).

##### Changed since prepared

*(the user, 2026-10-25)* **A stage is *changed since prepared* when its
records no longer give what it was prepared with.** Prep records, for each
stage it prepares, the values it prepared it with — every setting the stage
reads, as resolved for it (the template ⊕ the stage's overrides; a setting
its kind does not carry or its stage does not read is no value of its deck,
`template.reads`; a run setting is its run card's, `template.run_settings`),
its points (a stage of points' frames and
voltages) and its run card (the job request's values that reach it) — in
`prepared-with.json` at the calculation's root, merged per stage as
`job-set.json` is. `status`, Task setup and the Results ladder resolve the
same values from the records as they read now — a read that renders and
writes nothing — and name each that differs: `mesh_cutoff: 300 → 400`.

- **What a stage continues from is compared too** *(the user, 2026-12-07:
  "say it")*: the stage its row in `job-set.json` says its first launch
  takes a run of — prep wrote it there, and launch reads it there
  (`continuation.source_stage`) — against the stage the description has
  it continue from now (`ladder.stage_before`). A stage added above a
  prepared one is said so: *continues from: nothing → `warmup`*. It is
  read from the row, never recorded a second time. It is asked of a stage
  never launched: once launched, its first launch has taken what it
  continues from, and a stage put above it is not an insertion
  ([`execution/project-layout.md`](?doc=execution/project-layout.md) § 4.2). A stage it was
  prepared to continue from that the description no longer holds is no
  such difference: nothing continues from a stage removed, so the stage
  waits for its prep (*The states*).
- **A stage's points are compared off its row too**: the ones prep wrote
  (its row's `point_folders`, the kind's prepared points) against the ones
  the description gives now, by their folders, said in words —
  *points: 0 V → 0 V, 0.2 V* (`prepared_with`, `PointsOf.described`).
  They are read from the row, never recorded a second time.
- **Only what the person changed is a difference.** A deck a newer molbuilder
  words otherwise is none, nor an item a newer molbuilder added or retired, nor
  one a stage did not read when prepared or does not read now — a default a
  release moves for another kind or another stage is no change of this
  stage's — nor a point it words otherwise: points are compared by their
  folders. A run-card
  value stated or taken away is one: *run card mpi_np: not stated → 4*.
- **A value prep's command line gave is said with it.** Prep records beside a
  stage's values the ones its flags gave (`--np`, `--time`, …; the record's
  `flags`), never compared: a flag is no change. A run-card value changed
  since that a flag gave its job instead is said with the flag: *run card
  mpi_np: 4 → 6 (prepared with --np 8)*.
- **What cannot be compared now is said, never a change and never a
  wait** (`prepared_with.Comparison.uncompared`). There are five cases:
  1. a record that does not read — not JSON, another file's schema, or an
     entry missing a value: said in its reader's words, naming the file and
     the way back (the state saved before the last prep, or the file removed
     and every group prepared again); a prep refuses over it in the same
     words;
  2. a record of another version: read by key, its version said
     ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b);
  3. a record holding no entry for a prepared stage: the file named;
  4. a description that does not give the stage's values now — one that
     does not resolve: said in its reader's words;
  5. in a calculation `launch task` and `status` open as prepared (§ 3), a
     template or job request missing or not reading (`Calculation.unread`).

  Each is said beside the stage as *not compared with what it was prepared
  with: …*; the stage stands as its own records say.
- **A launch decides nothing by comparing**: it sends what prep wrote
  (§ 6.0; the one line it writes itself, a continued force-constant call's
  first atom, [`execution/architecture.md`](?doc=execution/architecture.md) § 2.2), a
  group named or not — `launch task`, `--group N` and `--stage`
  alike *(the user, 2026-12-07: "why would launch task behave differently
  whether it is supplied with --group or not? this does not make sense")*.
  **The change is said before it runs**, each stage's line in `status`'s
  words beside what the launch shows: *stage: changed since prepared: … --
  this launch runs it as it was prepared*, and so for one not compared
  (`submit.changed_since_prepared`); and so is a stage whose runs one it sends
  gathers, changed since its own prep — taken as it ran, never refused
  (a transport stage's upstream, [`engines/transport.md`](?doc=engines/transport.md)
  § 6.1): *device, whose run transmission takes: changed since prepared:
  mesh_cutoff: 140 → 160*. To compute the change instead, prepare it again
  first — `status` and Task setup lead with that prep.
- **The job request grouping a job's stages otherwise since its prep** is
  said the same way (`ready.regrouped`): *`coarse` was prepared in one job
  with `medium`, and the job request's group 1 is `coarse` now -- it launches
  as prepared; preparing it again takes the new grouping*, with that prep —
  every group the old job's members are in now (R-P6). So is the job request
  numbering the job's group otherwise, its members the same: *`coarse` was
  prepared as group 1, and the job request numbers it 2 now -- it launches as
  group 1; preparing it again takes that number*. Each command is printed
  with the number it reads: `prep task --group` the job request's,
  `launch task --group` the one prep gave the job (`commands.prep_of`,
  `JobSet.group_of`). The launch sends the job prep formed, a group named or
  not (§ 3).

The way on:

- **never launched** — *prepare it again*: nothing ran, and prep writes its
  files anew (`prep task --group N`);
- **launched, its job request changed alone** — the run card, the allocation,
  the notification: *prepare its group again; its runs are kept*, as a run
  out of memory goes on with a bigger request
  ([`execution/job-request.md`](?doc=execution/job-request.md) § 5);
- **launched, changed in what it computes** — its runs computed the
  description as it was, and stay so: **a stage's runs are of one
  calculation**, so prep does not prepare a launched stage again as another
  — a stage that builds on it takes its runs as they ran, and the results
  read them so. Task setup's Save writes such a change and says this
  (*Changed after it ran*, below). To compute it as described now: another
  stage with these values, where the kind's stages are not fixed; more
  voltages of a transport calculation, an extension
  ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 4); or **start
  the group from the beginning**: save the folder as it stands, so its runs
  are kept in a saved state; go back to the state saved before the group's
  first launch, which holds every run the group builds on — its description
  and job request go back with it, so a change made since is made again
  there; the restore names the runs made since that save — the group's own,
  what built on them, any other stage's launched since — before it goes
  back, and the save the lines start with keeps them; prepare the group
  again, by the number prep gave its job. The three lines are printed whole, the state
  named by its id (`commands.redo_launched`) — here for a transport
  calculation whose device, its group 2, has run:

```
molbuilder checkpoint save -p /…/projects/P/transport/S -m 'group 2 (device) as launched, before going back'
molbuilder checkpoint restore -p /…/projects/P/transport/S 4f9ca71
molbuilder jobset prep task --group 2 --bundle P/transport/S
```

##### Changed after it ran

*(the user, 2026-12-08: "what can/cannot be allowed should be logically
defined, and don't assume users to be reckless or stupid"; "just be explicit
to user that what could broken")* **A calculation's three records each mean
one thing, and each has one writer.** The description and its job request —
the template, `task.json`, `job-request.json` — are what you want computed
next: you write them, on Task setup or by hand, whatever has run. Prep's
records — `job-set.json`'s rows, `prepared-with.json`, the decks — are what
each stage is prepared to compute: only prep writes them, and launch sends
them (§ 3) — but for the one line launch writes into a run's copy of a deck, a
continued force-constant call's first atom
([`execution/architecture.md`](?doc=execution/architecture.md) § 2.2). The runs are
what was computed: nothing rewrites them. **Whatever names what was
computed reads prep's records or the runs, never the description** — the
results, the data files, a stage's continuation or gather, what an extension
says its finished calculation computed (its voltages and their treatment,
`Extension.computed`); whatever plans what comes next reads the
description — prep.

So nothing about what has run refuses an edit. Of each stage that has run —
launched, or copied in from a finished calculation — a description that
differs is said, from the comparison above (`ready.changed_after_run`,
`prepared_with.changes`):
before and after Task setup's Save
([`web/task-setup.md`](?doc=web/task-setup.md) § 8), and by `status` beside
the stage while it stands. **The one thing not done is structural**: prep
does not prepare a stage that has run as another calculation in its folder
(R-P5, *Every refusal*), since its runs, its continuations and the
results that read them would then hold two calculations under one name; its
ways on are the ones above.

*A group* — the stages one number of the job request holds, as prep forms
it, matched to what is prepared by its members, never its number
(`ready.GroupAnswer`). **Once formed, a group is the job prep formed**: its
rows' `group` and `members` (§ 3) are what `launch task` sends and `status`
shows, whatever the job request says now — the job request grouping its
stages otherwise is a note beside it, *it launches as prepared*, and the prep
that takes the new grouping (*Changed since prepared*):

```mermaid
stateDiagram-v2
    direction LR
    state "not prepared" as np
    state "prepared, never launched" as pr
    state "prepared, grouped otherwise now — launched as prepared" as ch
    state "launched, its members fixed" as la
    state "launched, its members changed — a member removed, or grouped otherwise now" as lc
    state "goes in job N — a sequence still going holds it" as sq
    [*] --> np
    np --> pr : prep task --group N · prep_task
    np --> la : prep task --group N, a group a transport calculation reuses, copied in · prep_task
    la --> np : restore the state saved before the prep that copied it in · checkpoint
    pr --> pr : prep task --group N again, whole · prep_task
    pr --> ch : the job request regroups a member · Save
    ch --> pr : prep task, every group the old job's members are in · prep_task
    ch --> la : launch task --group N, the job prep formed, the note said · send_launch
    pr --> la : launch task --group N, whole — the folder saved first · send_launch
    la --> la : a member launched again alone, or the group again whole · send_launch
    la --> la : prep task --group N, its job request changed — what it computes the same · prep_task
    la --> pr : restore the state saved before its first launch · checkpoint
    la --> lc : a stage put in or taken out, or a member removed from the description · Save, or by hand
    lc --> la : the members put back as launched · Save
    lc --> pr : restore the state saved before its first launch · checkpoint
    pr --> sq : launch task --group A --group … naming it · send_launch
    la --> sq : a sequence naming it, to launch it again · send_launch
    sq --> la : its turn in the job — its own launch inside · send_launch
    sq --> pr : the job ends, or is stopped, before its turn · the job / jobs stop
    sq --> la : the job ends before its turn, a group launched before · the job / jobs stop
    pr --> np : restore the state saved before its prep · checkpoint
    ch --> np : restore the state saved before its prep · checkpoint
```

**One answer for a group, which every verb and surface reads.** The ready
door reads the groups twice, once each way (`ready.task_state(calc)`): the
job request's (`groups`), which `prep task` and Task setup form and offer; and
the groups as **launch sends them and `status` shows them** (`listed`,
`ready.listed_groups`) — each job prep formed, by the number and members its
rows record (`ready.formed_groups`), then, for the stages no prep has formed a
job of, the job request's group they are in. Each group's `ready.GroupAnswer`
gives:

- the group's state — one of the diagram's, by its name there (`said`);
- whether it **may be prepared now** (`preparable`) and, when not, why
  (`why`; a launched group whose members changed says so in the one rule's
  words, `members_changed` — `ready.launched_without`, `ready.joined_launched`;
  a job prep formed holding a stage the description no longer holds,
  `ready.left_the_description`);
- whether a launch that names no group **may send it now** (`launchable`).

Beside it, a stage's **way on** is composed once (`ready.way_back`): a
stage never launched, its group's prep; a launched one, its group's prep for
how it runs, the state saved before its group's first launch for what it
computes.

`prep task`'s offer and its refusals (R-P5, R-P22, R-P23), `launch task`'s
offer and its refusals (R-L6, R-L7, R-L9, R-L10), the command line's question, `status`'s
next step and Task setup's boxes all read it — **none decides a group's state,
or words its way on, itself**. `prep task` offers every group that may be
prepared now and needs a prep — not prepared as described, a member's run not
on disk, never launched and changed since its prep, or waiting on its own prep:
prepared by an older molbuilder, whose prep launch refuses, or to continue from
a stage the description no longer holds (`GroupAnswer.needs_prep`,
`ready.ITS_PREP_CLEARS`);
`launch task` offers every group prepared as described, never launched,
each member's run on disk and its upstream finished — changed since its prep
or not, the change said (*Changed since prepared*).

**A launched group's members are fixed**: the job ran with them. Task setup
says what a stage put into it, or a member moved to another group, means —
beside the row, and Save writes it and says it in the answer's words
(*Changed after it ran*). A group whose members changed — a stage put in or
taken out, a member removed from the description — is **launched, its
members changed**: its prep refused (R-P5, *Every refusal, and its way on*). Grouped otherwise —
at Save, or by hand — it launches as prep formed it, the note said; **a job holding a stage
the description no longer holds** is offered by no verb and its launch whole
refused (R-L7) — launched whole it would run the stage removed, which nothing
launches (*The states*). The way on: each member launched again alone, the
members put back, or the state saved before the group's first launch
restored; never launched, its group prepared again, which forms the job
without it.

*A run* — one launch of a stage, each a folder, `run-0`, `run-1`, …; what
happens to it once launched is the run door's
([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2):

```mermaid
stateDiagram-v2
    direction LR
    state "pending — opened, not launched" as op
    state "launched — queued, running, finished or failed (execution/running-a-job.md § 4.2)" as la
    state "unreadable" as un
    [*] --> op : prep opens run-0 · prep_task — a launch again opens run-N · send_launch
    [*] --> la : prep copies a finished calculation's run in, a transport calculation reusing it · prep_task
    op --> op : prep again, or a send refused — the next fill empties it whole · prep_task, send_launch
    op --> la : the send went — its run.json written · send_launch
    la --> un : its run.json edited, and does not read · by hand
    la --> [*] : a restore to a state before it · checkpoint
    op --> [*] : a restore to a state before it · checkpoint
```

**A pending run** — prep's `run-0`, or a `run-N` a launch opened whose send
was refused — is **emptied whole** by whatever fills it next, then filled as
that act says ([`execution/project-layout.md`](?doc=execution/project-layout.md)
§ 1.6.3). It is not yet a run in the sense of *The words* — a refused send
writes no `run.json` — but it is the stage's newest, so a stage that builds on
it waits for it (an older run never stands in). `status` names it with the
launch that fills it: prep's `run-0`, its group's launch (a group goes whole
the first time); a `run-N` a refused send opened — *opened by a launch whose
send was refused* — `launch task --stage S`. A first send refused saved the
folder's state first; the next one saves again when anything changed.

**A run of points** — a stage that sweeps the bias, a SIESTA vibration's
stage — is one run with one state, read by one rule that `status`, the
gather, `jobset scratch` and the transport record all ask
(`continuation.points_state`): its states, *not run*, and the count of its
points are [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 4.

#### The next step — every group, where it stands, and the line that moves it

*(The user, 2026-10-15: "the current design is clear about the first step, but
unclear about the follow up".)*

**One answer for the whole task, from the ladder door** (`runstatus
.jobset_status`, its `steps`): every group as launch sends it, by number
(`ready.listed_groups`: each job prep formed, then the job request's groups
of the stages not prepared), with its stages, a few words for where it stands, and the
line that moves it — or what it waits for, when no line can. The words are
read off its members' rows, the same rows `status` prints, so the two cannot
disagree; every line is composed by `commands`, a `molbuilder jobs` line by
`identity.jobs_as_typed`. Its wire form, which the
Results tab reads, is `steps: [{group, stages, state, words, lines, next,
modes, stage}]`. **`modes` are the modes the row may be launched in from a
page**, made with the row (`runstatus.GroupStep`): on a row *ready to
launch* and a *failed* row whose line launches its stage again, the modes
its machine takes (`commands.modes_taken`, § 5.3); `[]` for a calculation set
to another machine (`commands.launches_here`) and for every other row.
**`stage` is the stage a *failed* row's line launches again** — the one its
`launch task --stage S` names — and null on every other row, so a page names
the launch as the line does: that stage, else the group. The Jobs tab draws
*Run here* and *Submit* from `modes` and names the launch by `stage`
([`web/tabs.md`](?doc=web/tabs.md) § 4a).
A group's row is the first of these that applies, read top to bottom:

| the group's members | the group says | the line |
|---|---|---|
| a job prep formed holding a stage the description no longer holds, beside one it holds (a job of removed stages alone is not listed) | **its job holds a stage removed** — which stage | its way on (`ready.left_the_description`): never launched, its group's prep, which forms the job without it; launched, each other member launched again alone |
| a member not prepared, the group preparable | **not prepared** | `prep task --group N`, with any group it must be prepared with |
| a member not prepared, the group not preparable | **waits before it can be prepared**, and what for | — |
| held by a sequence still going that has not launched it yet | **goes in job N** — after group K | `molbuilder jobs status` |
| never launched, what each member takes there | **ready to launch** — and which molbuilder prepared it, when another did | `launch task --group N`, one line per mode the machine takes |
| never launched, a member waiting | **waits for** the run it takes — its stage, its group, where it stands | —; a member prepared to continue from a stage removed, its group's prep, which takes what it continues from now; one an older molbuilder prepared, its group's prep ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b, *Refused at acting*) |
| launched, a run queued or running | **queued** or **running** *in job N*, *let it finish* — N the job launched from this machine that holds the run (`joblist.holding`, § 6.0a); none on its list (sent from another machine, its id never printed, or its address not written), the words alone | `molbuilder jobs status` and `molbuilder jobs stop N`, each a line — a run waited on at its terminal, `jobs status` alone: it is stopped there (§ 6.0a); no job on the list, `status` |
| launched, a launch record that does not read | **unreadable**, naming the stage, in its reader's words | — |
| launched, a run failed — ended with an error, or stopped before its end | **failed**, naming the stage | `launch task --stage S`, warm or `--cold`; or its way on first (below) — a job an older molbuilder prepared, its group's prep ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b, *Refused at acting*) |
| launched, a pending run — a refused send's `run-N`, or a first run prepared again in a launched group | the stage, *opened by a launch whose send was refused* — or prep's words | the launch that fills it (`commands.launch_pending`) — a job an older molbuilder prepared, its group's prep (§ 6.1b there) |
| every member's newest run finished, one with something its kind's pick would run ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.2, *The kind's pick*, rule 10) | **finished** — *launch it again*, the run's count beside it, which names what is to come — a job an older molbuilder prepared, its one sentence in their place (`calculation.Calculation.older_prep`); the next step | `launch task --stage S` — a job an older molbuilder prepared, its group's prep ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b, *Refused at acting*) |
| every member's newest run finished | **finished** | — |
| any other state | that state, naming the stage | — |

**After its step, a job prep formed says what is not as prepared** — never
in its step's place (`runstatus._noted`): a member changed since its prep,
each value `was → now`, or not compared and why, *it launches as prepared*
(launched: *its runs computed it as prepared*), with its way on — never
launched, or changed in its run card alone, its group's prep; changed in what
it computes, the three lines (*Changed since prepared*); and the job request
grouping its stages otherwise, *it launches as prepared*, with the prep that
takes the new grouping (`ready.regrouped`). While a member runs, the words
alone.

**A failed group's line**: `launch task --stage S` launches the failed stage
again — warm from its own latest run, or `--cold` starting it over (§ 5.4).
**Warm goes on from where that run stopped**, or from the beginning where it
left nothing, said so (§ 5.4, *A stage launched again*).
Below it comes its way on, to change it first (`ready.way_back`): a run out
of memory or time limit goes on with its job request changed and its group prepared
again; a change to what it computes is the three lines.

**The next step is the first group not finished** — or finished with
something its kind's pick would run (the table's *launch it again* row) —
marked *next*, its lines under it; the groups after it each say where they
stand. With every group finished and none with something to pick, the last
group says so — and, for a calculation whose result gathers its stages,
names `summarize task`: one door, asked by the step and by the
verb alike (`summarize.sum_of`, the summary the kind table names for the
calculation's kind on its engine — a transport calculation's, a SIESTA
vibration's displacement sweep and Raman across its *Refine Raman* stages).
A value only the person knows that the summary reads — the laser a Raman
across the stages is read at — is asked for in words after the line, which
runs as printed (§ 5.3; `summarize.asked_of`). A benchmark keeps its own
next step (§ 7).

**Shown where the next step is asked, and nowhere else:**

- **`status`** ends with it; `status <stage>` shows one stage in full and no
  next step (§ 5.3);
- **`launch task`** ends with it, read after what it sent;
- **the Results tab's ladder card** draws it, read only
  ([`web/results.md`](?doc=web/results.md) § 2.4);
- **Task setup's Prep card** lists it under the groups, read from the folder
  whatever the page last did ([`web/task-setup.md`](?doc=web/task-setup.md)
  § 11); `prep task` at the terminal ends with the launch it makes possible,
  or — a prep that opened no run — this answer;
- **the Jobs tab's Launch card** draws it, a group *ready to launch* and a
  *failed* stage whose line launches it again offered *Run here* and
  *Submit* there, as its row's `modes` say
  ([`web/tabs.md`](?doc=web/tabs.md) § 4a).

For a transport calculation, its device just sent:

```text
each group, and what is next:
  group 1  seed, electrode_L, electrode_R  finished
  group 2  device                          running in job qlabsrv-312877, let it finish -- next:
           molbuilder jobs status
           molbuilder jobs stop qlabsrv-312877
  group 3  transmission                    waits for: the transmission stage consumes lowbias_local.TS.HSX from device's newest run, 04_device/run-0, which is running.  Let it finish
```

and once the device has finished:

```text
each group, and what is next:
  group 1  seed, electrode_L, electrode_R  finished
  group 2  device                          finished
  group 3  transmission                    ready to launch -- next:
           molbuilder jobset launch task --group 3 --bundle AuBDTAu/transport/lowbias_local
```

Once the transmission has finished, the last group says *finished -- every
group has; gather the results -- next:* `molbuilder jobset summarize task
--bundle AuBDTAu/transport/lowbias_local`. A SIESTA vibration with a
*Refine Raman* stage asks for its laser beside the line:

```text
           molbuilder jobset summarize task --bundle P/spectrum/CO2   # then the same with --excitation-nm and your laser's wavelength in nm, for the Raman across the stages
```

#### Every refusal, and its way on

**Every refusal comes before anything is written**, names the way on in lines
you can type, and is written down in `jobset-decisions.log` — but a dry run's
and a preview's, which write nothing. The send's own refusals (R-L25, R-L35)
come after its save, with nothing launched. A reader's refusal — a record that
does not read, a job no file can be named for, a calculation's own
`warm-files.toml` that does not read — is the verb's, in its reader's words,
never a traceback. The command line's usage refusals — a word where none is
taken, `--stage` twice, `--group` with `--stage`, an answer that is no group's
number, a `--time`, `--mem` or `--gpus` that is no amount — are said where
they are typed, and written down too. The numbers missing from the sequence
name no refusal.

| | when | the way on | decided in |
|---|---|---|---|
| **R-P1** | the folder is not a described calculation, or is one of its stage or run folders; or it has no job request | `molbuilder describe`; the calculation's own folder; no job request — a description before 2.27.0 among them: Task setup's Save | `calculation.open` (`calculation.refusal`) |
| **R-P2** | `task.json`, its template or `job-request.json` does not read, or a stage states no group; or a key prep uses is not stated, or not known in the version it was written by ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b) | its reader's words and the way on: the record put right, or saved again on Task setup | `task.of`, `job_request.of` |
| **R-P3** | no group named and nobody to ask; or none to offer | the line that picks the groups offered (`ready.prep_offer`); none offered: `status` | `_cli._ask_which_groups`, `prep._prep_groups` |
| **R-P4** | a group the job request does not hold | the groups it holds | `prep._prep_groups` |
| **R-P5** | a launched member's deck, rendered now, is not the same calculation as its runs ran, or its points are not — a launched stage of points now run once among them, every point taken away ([`execution/job-request.md`](?doc=execution/job-request.md) § 6), each difference named; or a stage put beside a launched group, or taken out of one | another stage with these values, or an extension for more voltages (*Changed since prepared*); the state saved before the group's first launch, its description going back with it; a stage put in: a group of its own; one taken out: put back | `prep._prep_groups` (`ready.launched_without`, `deck_record.same_calculation`) |
| **R-P6** | a job whose members changed has members in groups not picked | every group to pick, in one line | `group.formed_again` |
| **R-P8** | the description fails its own checks (the description's preflight) — a stage sharing a group with one it builds on among them | the check's words: a new group; or, for an independent stage, its `restart` set to `clean` | `prep.checked` (`validation.task.preflight`) |
| **R-P9** | no machine record answers, or it states no activation | the record named, or probed again | `prep.checked` (`machine.require_activation`) |
| **R-P10** | a launch value not stated (ranks, cores; with a header, queue, time limit, memory), or a queue the record does not list | the value to state; the record's queues, with their machines and the fit | `prep.plan_stage` (`placement`) |
| **R-P12** | a deck's own checks refuse it; a data file it needs is missing | the check's words | `prep.plan_stage` (`prep_calculation`) |
| **R-P13** | a job walking several members — a group, a benchmark's shelf (its trials that ask exactly the same resources, sent as one job — [`execution/generator.md`](?doc=execution/generator.md) § 4.3a, *The shelves*) — whose members do not ask the same of what they share | the same values for each, or groups of their own | a group, `prep.group_header` (`group.envelope`); a benchmark, `prep.prep_jobset` (`shelves.shelf_request`) |
| **R-P14** | a Prep whose plan differs from the one previewed | preview again | `prep._prep_groups` |
| **R-P15** | the folder's state cannot be saved | the save's words | `checkpoint.save_before`, said by `jobset/ledger.save_then_carry_out` |
| **R-P16** | the structure is missing, or not the one described; or the copy of it the calculation keeps does not read — not one pair, or one a later molbuilder wrote ([`engines/stages.md`](?doc=engines/stages.md) § 6.3; a copy of an older version reads, [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b) | the structure put back, or the calculation described anew — from the structure it was made from | `rung.structure_for` |
| **R-P17** | a run's GPU request disagrees with itself: GPUs used and none counted, or counted and not used | the count stated, or no GPU | `prep.plan_stage` (`model.gpu_request`) |
| **R-P19** | a description stating a layout other than the one, `"shape": "flat"` among them ([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1) | the calculation described again | `task.of` — at describe, at Save and at every read |
| **R-P20** | a stage the description no longer holds has a launch record that does not read | the record's own words | `prep.prep_calculation` (`materialize.ever_launched`) |
| **R-P21** | a transport junction record that is not usable while a stage is launched — one of another citation, or one whose composed junction does not read; with none launched, prep composes the junction again from its citation ([`engines/transport.md`](?doc=engines/transport.md) § 1.1); a calculation composed before 2.10.0 is refused at every prep ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b, its row) | why, in its reader's words — for a calculation composed before 2.10.0, a new transport calculation of the same junction described and run — and the state saved before the launched group's first launch; none launched: a prep of its groups | `gather.no_usable_record` |
| **R-P22** | `--one-job` that cannot make one job (below) | the groups' run cards alike on what differs, or each group sent alone | `prep.sequence_header` (`group.sequence_request`), `prep._prep_groups`, `_cli.prep_cmd` |
| **R-P23** | a group a sequence still going holds (§ 6.0): its job is about to launch the files it was prepared with | the prep once that job has ended, or `molbuilder jobs stop` of the job first | `prep._prep_groups` (`ready.held_by_sequence`) |
| **R-P24** | another prep of the calculation is writing, or a preview is reading it — a second click, a second tab, the terminal and the page at once: one prep of a calculation at a time ([`web/task-setup.md`](?doc=web/task-setup.md) § 11.2) | the prep again once it has ended | `prep._one_prep_at_a_time` (`config_dir.prep_lock`) |
| **R-L1** | nothing is prepared | `prep task` for the first group | `_cli._nothing_prepared`, asked by `_cli._launch` and `_cli._launch_unit` |
| **R-L2** | no prepared group can go, and no stage was launched | each group says what it waits for | `_cli._launch_unit` |
| **R-L3** | nobody to ask which — several groups could go, or none can and stages launched before are offered | one line for each | `_cli._launch_unit` |
| **R-L4** | no `--mode` and no `launch.mode`, or a `launch` block that does not read; a flag the mode or the launch does not take (below) | the launch with each mode | `_cli._launch` (`_refuse_flags_without_effect`, `commands.LAUNCH_FLAGS`) |
| **R-L5** | the stage named is described and not prepared; or the group named is a job prep formed a member of which has no row — removed, its row dropped by a later prep, and written into the description again | its group's prep, then its launch; the group's, the state saved before that member was removed, restored (*The states*) | `_cli._refuse_unprepared`; the group, `submit._the_group` |
| **R-L6** | a stage never launched named alone while the job prep formed it in holds others | the group's launch | `submit._the_group` |
| **R-L7** | a job prep formed holding a stage the description no longer holds, launched whole | launched: each other member launched again alone; never launched: its group's prep, which forms the job without it | `submit._the_group` (`ready.left_the_description`) |
| **R-L9** | `--from`, `--cold` or `--gather` on a group of several | `--stage`, for a member launched again | `submit._the_group` |
| **R-L10** | a group no prep formed — by the plan's numbers (§ 3), whatever the job request numbers now | the job request's group of that number: its members' launch where each was prepared, by the number prep gave it, or its prep; else the groups prepared | `submit._the_group` |
| **R-L11** | at a first launch, or a launch again with `--gather`: what it builds on is not usable (below) | that stage launched, or let finish; or the restore; for the junction, a prep of the calculation's groups | `ready.first_launch_takes` (`continuation`, `gather`); with `--gather`, `submit._gathered_now` |
| **R-L12** | `--from` or `--cold` at the first launch of a vibration stage that continues from none — it builds on the calculation's structure ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.9) | launch it; `--cold` is a launch again's ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6) | `continuation.cannot_be_named` |
| **R-L13** | `--from` on a transport stage, or `--cold` at its first launch — but a stage of points of a calculation that reuses a finished one, where `--cold` takes none of its points over ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 6) | `--gather` or `--cold`, launched again | `continuation.cannot_be_named`, `ready.first_launch_takes` |
| **R-L14** | `--gather` at a first launch, on a stage that is not a transport stage, on a stage that gathers nothing (the seed, a lead), or with `--from`; `--from` with `--cold` | the flag that does it, or none | `submit._plan_member`, `continuation.cannot_be_named` |
| **R-L18** | a run of points launched again warm with every point done — or, its kind picking, finished with nothing left to pick (a vibration with no mode on left: its words say to raise a weight in the stage's `raman-order`); or, at its first launch over a reused finished calculation, nothing left to walk | warm: `--cold`, or the kind's words; over a finished calculation: its group prepared again, which copies it in, or `--cold` | `submit._points_walk` (`_none_left`; [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 3) |
| **R-L21** | a record the plan reads does not read, or a job of the plan no file can be named for (below) | the record's own words; a run of points' index, `--cold` beside them (a cold launch reads none) | each reader (`runrecord.LaunchRecordError`, `naming.NamingError`, `warmfiles.WarmFilesError`), refused once by `submit.plan_launch` (`_refusal_kinds`); a run of points' index, by `submit._points_walk` |
| **R-L22** | at the send, the folder is not what it was when planned — the plan made again from it now differs, or is refused; from the Jobs tab, the plan made at Send is not the plan shown (§ 6.0, *From the Jobs tab*) | launch again, to see the new plan | `submit.send_launch` (`_same_folder`) |
| **R-L23** | at the send, nobody to ask and no `--yes` | `--yes` | `submit.send_launch` |
| **R-L24** | the folder's state cannot be saved | the save's words | `checkpoint.save_before`, said by `jobset/ledger.save_then_carry_out` |
| **R-L25** | the scheduler refuses the request | the scheduler's words; each run stays pending, and the next launch fills it anew | `submit._go` |
| **R-L27** | the description does not read | its reader's words | `calculation.open` |
| **R-L28** | a stage, or a benchmark trial, with no run open | a stage: its group prepared again, or the restore; a trial: the state saved before the benchmark's prep | `submit._plan_member`, `submit._plan_trial` |
| **R-L29** | a benchmark trial's deck that would not start cold | the state saved before the benchmark's prep | `agreement.check_trial_starts_cold` |
| **R-L30** | launched again, the inputs gathered for its run are gone | `--gather` | `submit._carry_the_gather` |
| **R-L31** | a stage, group, run of points or benchmark shelf sent to a queue with no header — prepared with `--no-sbatch`, or for a machine with no queue (§ 6.1) | its group prepared again, with a header; a benchmark: the state saved before its prep | `submit._no_sbatch` |
| **R-L35** | the line could not be run at all | its words | `submit._go` |
| **R-L36** | a stage the description does not hold | the stages it holds | `_cli._described_stage` |
| **R-L37** | `--from` naming what cannot be taken (below) | a run that has run, and holds what the stage takes; at a vibration stage's first launch, neither flag | `continuation.cannot_be_named`, `materialize.continuation_files`, `ready.first_launch_takes` (`continuation.carried_points`) |
| **R-L38** | the calculation's copy of its machine's record is missing, does not read, or names no machine | a calculation is launched after its prep, which copies the record and names its machine; one naming no machine: the state saved before its first prep, and prep again naming the machine; the record's words | `submit._machine_of` (`record.calculation_environment`) |
| **R-L39** | a benchmark trial named that was launched before | `summarize bench`; to measure it again, the state saved before the benchmark's prep | `submit._plan_trial` |
| **R-L40** | a benchmark whose trials — of the side `--only` names — are all launched, or `--only` a side the sweep has none of | `summarize bench` | `submit._all_launched`, `submit._plan_shelves` |
| **R-L41** | `launch bench` on a calculation that takes no benchmark, with no stage named, on a stage with no benchmark prepared, a trial the sweep does not hold (a trial is named by its point, `G1N4C6`), or a kind that is not the set's | the benchmark's prep; the stages with one; the sweep's trials; the set's kind | `_cli._stage_bench_dir` (`prep_inputs.bench_refusal`), `_cli._load_bench_set`, `_cli._pick_trial`, `_cli._check_kind` |
| **R-L43** | a benchmark's trials in more than one container, or not shelved as its prep shelved them | the state saved before the benchmark's prep | `submit._one_container`, `shelves.shelves_of` |
| **R-L44** | a job sent to a queue, or asked of it, whose header states no time limit and no `--time` restates one — prep writes one into every header, so this one was edited since | prepared again where nothing of it was launched, or the state saved before the edit; `--time` for this launch alone | `submit._sbatch_request` |
| **R-L45** | a sequence of groups that cannot go, or a group a sequence still going holds (below) | the group's prep; `molbuilder jobs stop` of the job that holds it; `prep task --group … --one-job`; the stage launched alone | `submit._plan_sequence`; a group launched alone, `submit._planned` (`ready.held_by_sequence`) |
| **R-L46** | `--in-sequence` or `--in-job` typed otherwise than a sequence's walk types them (below) | the sequence's own launch; the groups left sent again | `_cli.submit_cmd`, `submit.Inside.of` (`sequence.read_record`), `submit._planned` |
| **R-L47** | a launch again, warm, from its own stage's run still going that holds none of the files the stage takes yet (§ 5.4, *A stage launched again*) — the refusal names that run as still going, in its kind's words | let it end and launch again, or `--cold` | `materialize.continuation_files` |

What the longer rows hold:

- **R-P22, `--one-job` that cannot make one job**: fewer than two groups; a
  benchmark; every group named launched already; a launched group named whose
  members are not the ones it was prepared with; groups whose own requests
  name two queues, or GPU groups asking two GPU counts or binding their GPUs
  differently — one job sits in one queue, with one set of GPUs.
- **R-L4, the flags a launch does not take** (`commands.LAUNCH_FLAGS`, one
  table): `--foreground` with a queue, `--time` here; `--cold`, `--from`,
  `--gather` on a benchmark, whose trial starts cold from its deck; `--only`
  and `--trial-timeout` on a task or with a named trial, `--only` here,
  `--trial-timeout` under `ask`.
- **R-L11, what it builds on is not usable**: the newest run of what it
  builds on has not finished, is not there, or holds none of the files the
  stage takes; a transport stage's upstream is not prepared, a run of points
  has points short of done, holds no point the stage's point takes its files
  from — a device run once, at 0 V, asked at a voltage added since, every way
  to compute it named (*Changed since prepared*) — or the run did not run the
  same engine input as the
  deck prep wrote for that stage
  ([`engines/transport.md`](?doc=engines/transport.md) § 6.1), every
  difference named — a change to the description since is said beside the
  launch (*Changed since prepared*), never refused; the junction a transport
  stage is composed from has no usable record (in R-P21's words).
- **R-L37, what `--from` cannot take**: no run of this calculation's stages;
  a run never launched, the pending run this launch fills among them; a run
  holding none of the files the stage takes (a stage whose override says
  `restart: clean` takes none); a run of points holding none of the points its
  kind carries done (a displacement sweep's later stage: the relaxation; a
  *Refine Raman* stage: the force constants too);
  `--from` or `--cold` at the first launch of a vibration stage that
  continues from none.
- **R-L21, a record that does not read**: a run's launch record,
  `.continued-from` or `.gathered-from`; a run of points' index, read by a warm
  launch again — its way on the `--cold` line too, which reads none; a job of the plan no file can be
  named for — a deck named on no stage, or not on its label; the calculation's
  own `warm-files.toml` — not TOML, not stamped `molbuilder/warm-files@1`,
  another engine's, or a section or row the vocabulary does not take.
- **R-L45, a sequence that cannot go**: a group of it not prepared; a group a
  sequence still going holds, launched alone or in another sequence; under
  `submit` or `ask`, no header prep wrote for exactly these groups; a flag that
  speaks for one stage (`--stage`, `--cold`, `--from`, `--gather`).
- **R-L46, the walk's own flags**: `--in-sequence` and `--in-job` are taken
  only together, with one `--group`, with `--mode direct --foreground --yes`
  and no `--stage`, naming a sequence whose launch record is in `launch/`;
  inside the job, a group prep no longer forms as the sequence was sent with
  (prepared again since: groups are matched by their members) is refused
  too.

A benchmark's prep refuses as a task's, and besides: a calculation that takes
no benchmark, a stage not named, and a benchmark prepared already — its way
back the state saved before its prep (`prep.prep_bench`).

#### Worked examples

*A transport calculation*, `lowbias`, its groups the defaults — 1 1 1 2 3 —
on a workstation:

| step | you type | seed · electrode_L · electrode_R (group 1) | device (2) | transmission (3) |
|---|---|---|---|---|
| 0 | `molbuilder describe`, or the Transport tab's Describe | described, preparable | described, preparable | described, preparable |
| 1 | `prep task --group 1 --group 2 --group 3` | prepared, ready to launch — takes nothing; the state saved first, `… · before prep task group 1 (seed, electrode_L, electrode_R), group 2 (device), group 3 (transmission)` | prepared, **waits for** seed's newest run, `01_seed/run-0`, not launched | prepared, **waits for** device's |
| 2 | `launch task` (it offers group 1 alone) | launched — one job, three runs one after another; the state saved first, `… · before launch task group 1 (seed, electrode_L, electrode_R)` | waits for seed | waits |
| 3 | — group 1 finishes | finished | **ready to launch** — takes `lowbias.DM` from `01_seed/run-0`, each lead's `.TSHS` from its run | waits for device |
| 4 | `launch task` (it offers group 2) | finished | launched — the state saved; the three files copied into `04_device/run-0`, with `.gathered-from` | waits for device's run, running |
| 5 | — the device finishes; you change its `mixing_weight` on Task setup | finished | finished, *changed since prepared: mixing_weight: …* (Save's answer below) | ready to launch — takes the device's newest run as it ran |

At step 5, Save writes the change and says what it means for what has run:

> the device has run, its runs stay as they ran, prep does not prepare it again
> as described now, the transmission takes its runs as they ran; to compute it,
> the state saved before the first launch of group 2 (device), its description
> going back with it.

*An optimization ladder*, `coarse → medium → tight`, `tight`'s override
`restart: clean` — so `tight` builds on nothing, and its groups are 1 2 2:

| step | you type | coarse (1) | medium, tight (2) |
|---|---|---|---|
| 1 | `prep task --group 1 --group 2` | prepared, ready | medium **waits for** coarse; tight ready — the group waits for its member |
| 2 | `launch task --group 2` | prepared | refused before anything is sent (R-L11): medium continues from coarse, which has not run — launch group 1; to start medium otherwise (`--from`, `--cold`), give it a group of its own first |
| 3 | `launch task` | launched, then finished | ready to launch |
| 4 | `launch task` | finished | launched — one job: medium from `01_coarse/run-0`, tight from its deck |

*A refused send*: `coarse` ran; `launch task --stage coarse --mode submit`
opens `01_coarse/run-1`, fills it warm from `run-0`, and `sbatch` refuses the
request (R-L25). `run-1` stays pending; `status` names it so and gives
`launch task --stage coarse`; medium's first launch waits for it.
`launch task --stage coarse --cold --mode submit` empties `run-1` and sends it
cold; `run-0` stays what it was.

### What molbuilder does for you

1. **Before every prep that writes, and before a group's first launch
   (whatever its flags), it saves the folder's state**, and tells you which —
   so the state before any prep, and before a group's first launch, every run
   that group builds on in it, is one `checkpoint restore` away. A prep with
   nothing to write saves nothing (§ 5.0, prep's checkpoint 2a), nor does a
   launch again; in a sequence of groups each first launch saves on the job's
   node (*A sequence of groups*). Which act saves, and the note each writes,
   are [`execution/checkpointing.md`](?doc=execution/checkpointing.md) § 9.
2. **It keeps every run.** A new launch never writes into an earlier run's
   folder: its output, logs, restart files, launch record and conclusion stay
   what they were.
3. **It launches any stage again, however its last run stands** — finished,
   failed, stopped or still going — **warm by default, or cold when you say `--cold`**
   (§ 5.4, *A stage launched again*). Before anything is sent it shows the
   exact line, which run it follows, how that run stands and what is copied,
   and asks once; warm, it goes on from where the last run stopped — from
   the beginning where that run left nothing, said so — and it refuses only
   a run of points' warm launch with every point already done (R-L18), and a
   warm launch from a run still going that holds none of the files the stage
   takes yet (R-L47).
4. **It tells you where each stage and run stands, from one door.** `jobset
   status`, the Results tab and every reader that needs a run's state ask
   the same doors (*The states*): pending, queued, running, finished or
   failed — with the reason the run gave, or that it stopped before its end —
   and, in a column of its own, whether it converged (`SCF yes` / `NO`,
   `geometry yes` / `NO`): a run can finish and not converge; a run not
   finished shows what its output has reported so far, beside the state that
   says so. It says what
   launching again would do; it does not tell you whether to.
5. **It writes every decision down** — what each prep and launch found, what
   each run continued from, what you were asked and what you answered — in
   the calculation's `jobset-decisions.log`.
6. **It starts the engine once per run.** A run whose SCF did not converge,
   whose relaxation used its steps, or that stopped at its time limit ends there; to
   continue it is to launch the stage again, as 3 says
   ([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.6.1;
   [`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 3.5).

### What stays yours

* **Whether a run is good enough to use** — its convergence, its geometry, its
  physics. molbuilder reports; you judge.
* **Whether to launch again, warm or cold, and when.**
* **Which stages share a job, and when the next group goes.** You number the
  groups; `launch task` sends a group only once what it builds on has
  finished, and takes the newest run of what each stage builds on, saying
  which. You can name any run with `--from` — taken as said; launch states
  what it sees there, failed or not converged — or none with `--cold`
  (§ 5.4). Whether that run is worth building on is yours to judge.
* **Keeping a state you trust** — `molbuilder checkpoint save -m "…"` at any
  moment, and `checkpoint tag` to name it.

### How the checkpoint supports you

Each run keeps its own copy of the deck and scripts it ran with, so every
run's record stays true to what ran.

- **A stage prepared and never launched is changed by preparing it again**,
  its group whole.
- **How a launched stage runs** — its queue, time limit, memory, ranks, its run
  settings — **is changed the same way**: change its job request and prepare
  its group again. Each deck must stay the same calculation as its runs ran,
  and the next launch sends the new request
  ([`execution/job-request.md`](?doc=execution/job-request.md) § 5).
- **What a launched stage computes** — a setting of the description, the
  machine, the run it builds on — is not changed in its folder: its runs stay
  as they ran; to compute it as described now is *Changed since prepared*,
  *The way on*.

A group a transport calculation copied in from a finished one was launched by
no launch of this calculation: its way back is the state saved before the prep
that copied it in ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md)
§ 6).

**Going back is not losing**: restoring a state and working from it is how you
**branch** — the state you left stays listed, and you can restore it again
([`execution/checkpointing.md`](?doc=execution/checkpointing.md) § 7.1).

**A stage you remove from the description** leaves its files where they are,
untouched, and its number stays taken (`tight` stays `03_tight`); nothing
preps or launches it — beside a member its job holds still described,
`status` says *its job holds a stage removed*, and `jobset scratch` lists the
scratch its runs keep. A launched one keeps its row in `job-set.json`, so
described again it is what it was, launched; and the job prep formed it in
is no longer launched whole (R-L7) — launched, its other members are launched
again alone; never launched, its group prepared again forms the job without
it. To have the calculation as it was, restore a state saved before you
removed it ([`execution/project-layout.md`](?doc=execution/project-layout.md) § 4.2).

### Use the jobset commands

These promises hold for what the `jobset` commands do. A deck or run script
run by hand, a file edited in a run's folder, a folder copied elsewhere —
molbuilder reads what it finds and says what it sees, but it did not write it
and cannot vouch for it. Use the checkpoint verbs rather than bare `git` in a
calculation folder ([`execution/checkpointing.md`](?doc=execution/checkpointing.md)
§ 2.0).

---

## 1. What the job system is

> **Everything is a job set** *(decided 2026-08-11, user)*. One calculation is
> not a smaller, different thing than a ladder or a sweep — **it is a job set
> of one**, and it goes through these commands, not a shortcut beside them.
> There is no `molbuilder run`.

A single result usually needs a **sequence** of runs — relax a molecule
loosely, then tightly — and getting runs onto a cluster adds chores: scheduler
headers, a folder per stage, restart files carried between stages, and knowing
what resources run a calculation fastest. The job system makes that a
described, repeatable thing: you say *what* you want as data, and molbuilder
lays it out, sends it and watches it, the same way on a laptop or a cluster.
**What it does not do is decide that one stage should follow another; that is
yours** (§ 2, decision 6).

It sits **above** the single run script
([`execution/running-a-job.md`](?doc=execution/running-a-job.md)): every job it sends is
one such run script, or a walk of several. Three kinds of "many jobs" are the
same object, a `JobSet` (§ 3):

- a **ladder** — one calculation in stages, each a job you start once you have
  looked at the one it builds on;
- a **benchmark sweep** — one stage run at many resource settings, to find the
  fastest (§ 7);
- a **linked ladder** — a transport calculation's seed, leads, device and
  transmission, each taking files from the ones before it
  ([`engines/transport.md`](?doc=engines/transport.md)).

Where the job system sits among molbuilder's other parts, and which chapter
answers which question, is [`execution/overview.md`](?doc=execution/overview.md)'s.

---

## 2. The design logic — why it is built this way

Six decisions shape everything below.

**1. Describe work as data; keep the engine out of the verbs.** A `JobSet` is
a plain data object (a JSON file), not code. Prep derives it from the
description through each engine's **seam** (its own package's, `siesta/seam.py` and `pyscf/seam.py`, each an `EngineSeam` of `jobset/engines.py`), and the
verbs (`prep` / `launch` / `status`) act on it **without knowing which engine
it targets**. So one small set of verbs drives SIESTA ladders, PySCF ladders
and benchmark sweeps alike, and a new engine is one engine seam, not a new
orchestrator ([`execution/script-preparation.md`](?doc=execution/script-preparation.md) § 4, the seam's questions).

**2. Reuse the single run script unchanged.** Each job is launched by the
`.run.sh` / `.sbatch` pair of
[`execution/running-a-job.md`](?doc=execution/running-a-job.md), built by the same
function. So everything true of a single run — environment routing, restart,
GPU pinning, the monitor — is true of every job in a batch. The framework adds
orchestration *around* the run script, never *inside* it.

**3. The machine's facts come from the machine's record.** The description
names no machine. The facts of the machine a calculation runs on — how a shell
enters an environment, how many cores a node has, which queues exist — come
from that machine's record, read at `prep` and baked into the scripts. Prep
reads the record of the machine you name (`prep --target`): it can prepare a
calculation **here, for there**
([`execution/preparing-for-another-machine.md`](?doc=execution/preparing-for-another-machine.md)),
and you need not know the cluster's layout to send to it.

**4. Fail early, never guess.** A launch value stated nowhere — ranks, cores,
and on a machine with a queue the queue, time limit and memory — is refused at prep
([`execution/architecture.md`](?doc=execution/architecture.md) § 5.2), never filled in;
so no header is written incomplete. A malformed plan — an unknown `kind`,
duplicate job names, a restart-file condition naming a trait the job never
declares — is refused at prep by `JobSet.validate()`. Nothing is discovered halfway
through a cluster run.

**5. molbuilder informs; the user decides.** Nothing resumes a failed or
interrupted run by itself. `status` says where each stage stands and what
launching again would do; **you** launch again. So no surprise re-run quietly
writes over hours of results.

**6. The order is a person's, not the data's.** **Nothing in a `JobSet` says
"start this one after that one."** A ladder and a sweep differ in how their
folders are named and whether a person is meant to take them in order —
neither waits for the other. Whether stage 2 should start is a judgement about
stage 1's result, and nothing in the data can make it: a stage is a long job,
and one that continues by itself can spend a week refining a geometry you
would have rejected in a minute. So every group may be prepared at once, and
one `launch` sends one job. Naming several groups at one launch is that
judgement made in advance, and recorded as such (§ 6.0, *A sequence of
groups*).

**What this costs.** A branching graph — a "diamond" — has no
representation. If one is ever needed, it is something a person asks for at
launch, never a field a description stores.

---

## 3. The plan — `job-set.json`, and what each field means

A `JobSet` is the whole plan of a calculation's jobs, saved as `job-set.json`
at its root (`molbuilder/jobset/model.py`). Prep writes it whole, merged per
stage; its format — the schema string, the keys every job carries, the
refusal of a job missing one — is
[`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1's. A benchmark's
sweep keeps its own `job-set.json` in its stage's `bench/` folder.

**There is no edge in it.** No job waits for another, and none names
another as its dependency (decision 6): a job's `continues_from` records the
stage whose newest run its first launch takes, as its prep resolved it — what
that launch reads, never an order the plan keeps.

| field | what it means |
|---|---|
| `kind` | `ladder` or `sweep`. **Both are sets of independent jobs**: the kind says how their folders are named — `<NN>_<stage>` against `<NN>_<stage>/bench/bench-<point>` ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.3) — and whether a person takes them in order. Never that one waits for another |
| `shared` | files every job needs that never change between jobs — the pseudopotentials — **copied** into each job's folder as real files ([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.6.5) |
| `name` · `script` | a job's name keys its folder **and** its scheduler job name (`-J <label>/<job>`), so a queue listing reads as the layout does; `script` is its deck, inside that folder, named on its label (a transport lead's own) and its stage's token, `<label>_<NN>_<stage>.<ext>` — the folder's `NN` read back off the deck, never counted (`naming.job_dir_names`); a deck with no token is refused (R-L21) |
| `resources` | the job's launch values — queue (`domain`), time limit, memory, ranks (`mpi_np`), cores per rank (`cpus_per_task`), GPUs (`gres`), and the run's own riders — the seven fields that become no scheduler flag (`max_memory_mb`, `wall_slack`, `use_gpu`, the four `notify_*`) — each `null` when **unstated**, which nothing fills in. The names are the scheduler's vocabulary ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.2) |
| `warm` · `traits` | what this job would take **from whatever run it is continued from** — never from a named job. Each `warm` entry is a file name; `requires_same` names a trait both runs must agree on for the file to mean anything, compared as opaque strings against `traits` ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 4.2a) |
| `point` | a benchmark trial's coordinate, as data (`{}` for a stage): `summarize` reads it, never the folder name |
| `finish` | the bundle of the kind's steps and its plugin — a SIESTA vibration's `mb_vibration.pyz`, its steps run around each engine by the run's report steps ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 2.1); `null` otherwise |
| `resumes` | whether a launch again continues from what the last run left — the kind's `resumes` in its engine's `warm-files.toml`; the run script reads it to say what a launch again will do ([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 3.5) |
| `scratch_dir` | the folder in the run that holds its engine's scratch — a transport device's `tsgf` — emptied by its walk; `null` otherwise |
| `placement` | where prep placed a job prepared for a queue: the queue, bound on the record (`domain`, `partition`, `qos`), and where each value came from, per field (`from`: `flag` — a prep flag; `run card`; `bench card` — the benchmark's own; `allocation` — the job request's) — what its header renders and launch sends to (§ 6.0); `null` with no queue |
| `group` | **the number of the group it was prepared in** ([`execution/job-request.md`](?doc=execution/job-request.md) § 3.3) — with `members`, the job prep formed: what `launch task --group N` sends and `status` shows, never the job request again; the job request grouping it otherwise since is a note (*Changed since prepared*). Every job one number: at each prep, a job prepared before that is still one of the job request's groups whole takes that group's number now; one the job request has grouped otherwise since keeps its own, unless a job prep forms now takes it — then the next number no job holds. `null` for a benchmark's trial |
| `members` | the stages of the group it was prepared in, in ladder order; `null` for a group of one |
| `phases` | a SIESTA vibration stage's phases, by name, in the order its run walks them ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 3); `null` otherwise |
| `carried` | the phases its run takes over from the stage it continues from, by name, as its prep resolved them — a SIESTA vibration's later stage the relaxation, a *Refine Raman* stage the force constants too ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 4, item 2); `null` for a stage of no run in phases |
| `point_folders` | **a transport stage's points**, by their folders (`f001/v0.2`), in the listing order — frames outer, each frame's voltages as its prep listed them: what launch opens and walks, and every reader of its runs' points reads — never the description's frames and voltages again ([`engines/transport.md`](?doc=engines/transport.md) § 2a.11); `null` for a stage that runs once and every other kind's stage |
| `program` | the binary that runs the deck, when not the engine's own — a stage's own program: a transport ladder's transmission is `tbtrans`; `null` for the engine's |
| `prepared_by` | **the release of molbuilder that prepared this job**, stamped in its row by the prep that wrote the row (`persist.release`, the release the plan's `written_by` states) and kept as it was by a prep of another group, as the row is. A row where it is absent or `null` — a kept older row is written with it `null` — was prepared before 2.120.0: its reading is the row of [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b's table of keys, never a key declared in `added`. What says whether a job's copied code is older than a rule its launch needs (`calculation.Calculation.older_prep`, [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b) — never the plan's `written_by`, which every prep rewrites. **Two records say which molbuilder prepared a job, each for its own reader**: this key, read only by its presence, by `older_prep`; and the deck's `generator-version` ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 3.2), which `status`'s *prepared by* words read (`ready._prepared_by_another`, `Readiness.prepared_by`). Neither is compared with a release: versions are never ordered ([`process/conventions.md`](?doc=process/conventions.md) § 2a) |
| `beside_deck` | **the files that travel beside its deck**, by name, as its prep listed them (`runfiles.beside_the_deck`: the catalogue's travelling rows by the stage's names — the bundles, a charged SIESTA deck's post-run script, the run script, the header, a call's coordinates file — then its `finish`): what every launch copies into a run with the deck (`materialize.bring_files`), never worked out again |
| `continues_from` | **the stage whose run its first launch continues from by default**, as its prep resolved the description: an independent stage's stage before it, unless it starts clean; a displacement sweep's later stage and a *Refine Raman* stage, its first (§ 5.4). What that launch, and every page that says what it will take, reads — never the description again (`continuation.source_stage`). `null` when it builds on no stage's run: the first stage, one set `restart: clean`, a linked stage that continues from none, a stage whose inputs its kind gathers, a benchmark's trial |

**It says WHAT, and from which stage by default — never FROM WHICH RUN**,
and that is the whole design of `warm` and `continues_from`. Which run a job
continues from is decided at its first launch — the newest run of the stage
its row names, which must have finished, or a run named with `--from`, or
none with `--cold` (§ 5.4) — by a person who has looked; prep, which runs
long before, is not asked to know. The stage is prep's: resolved once from
the description it prepared, so a launch acts on what prep wrote and reads
no template *(the user, 2026-12-07: "we want task to be
template-independent after prep")*. `requires_same` exists for the
optimiser's history (§ 4.1).

**After prep, a prepared stage is read from prep's records alone** — its row
here, its folder (deck, scripts, coordinates, pseudopotentials,
`calcdir.json`; found by its row, `Calculation.home`, whatever the
description holds since), `prepared-with.json` and its group's header in
`launch/` —
*(the user, 2026-12-07: "launch should not need config file, it should only
require prep info. in addition, group should be already explicitly claimed so
launch should not get lost. we should also allow jobset status to correctly
present what prep shows if the prep is done")*. The template, the job request
and the description's settings are **compared with it, never needed**: a
difference is said beside the stage (*Changed since prepared*), and so is one
of them missing or not reading — `launch task` and `status` open a prepared
calculation as prepared (`calculation.open(as_prepared=True)`,
`Calculation.unread`): what did not read is said as why nothing was compared,
never a refusal. What prep and Task setup do — form the next job from the
description — still needs the description, and they refuse what does not read
as before.

**`null` is a value, and it does not mean "zero" or "off".** It means
**unstated**, and prep never leaves a launch value the job needs unstated: it
refuses instead (R-P10). What stays `null` is what this job does not use. The
fields are written out even when null, so the file shows every question that
was answered, not a default nobody chose. A `mem` of `"0"` is SLURM's "the
whole node's memory".

**`JobSet.validate()`** checks every plan before prep writes it (`prep.prep_jobset`, `materialize`): the `kind` is
known, the job names are unique (their folders and `-J` names would collide),
and every `requires_same` names a trait the job declares — a condition on a key
that is not there could never be met, so the file would never be carried.

### 3.1 A real `job-set.json`

Prep wrote this one for a one-stage SIESTA optimization of H₂, prepared for a
test SLURM record's `cpu` queue and run here with `--mode direct` (a test
calculation; formatting compacted):

```json
{
  "schema": "molbuilder/job-set@2",
  "written_by": "2.120.0",
  "name": "h2_siesta", "engine": "siesta", "kind": "ladder",
  "shared": ["pseudos/H.psml"],
  "jobs": [{
    "name": "coarse", "script": "h2_siesta_01_coarse.fdf",
    "resources": {"domain": "cpu", "time": "0-01:00:00", "exclusive": null,
                  "mem": "4G", "gres": null, "gpu_binding": null,
                  "use_gpu": false, "mpi_np": 1, "cpus_per_task": 1,
                  "wall_slack": 600, "notify_on_scf": null,
                  "notify_every_hours": null, "notify_channels": null,
                  "notify_report": null, "max_memory_mb": null},
    "warm": [{"name": "h2_siesta.XV"}, {"name": "h2_siesta.DM"},
             {"name": "h2_siesta.CG", "requires_same": "optimizer"}],
    "traits": {"optimizer": "cg"},
    "point": {}, "finish": null, "resumes": true, "scratch_dir": null,
    "placement": {"domain": "cpu", "partition": "cpu", "qos": "public",
                  "from": {"domain": "flag", "time": "flag", "mem": "flag",
                           "mpi_np": "flag", "cpus_per_task": "flag"}},
    "group": 1, "members": null, "phases": null, "carried": null,
    "prepared_by": "2.120.0", "program": null, "continues_from": null,
    "beside_deck": ["h2_siesta_01_coarse.run.sh",
                    "h2_siesta_01_coarse.sbatch", "mb_monitor.pyz",
                    "makov_payne_correction.py"],
    "point_folders": null
  }]
}
```

Read back in plain words: *a SIESTA ladder named `h2_siesta`, one
pseudopotential shared; its stage `coarse` asks one rank of one core for up to
an hour and 4 GB on the `cpu` queue, every value from a prep flag; and if it is
ever continued from a run, it takes that run's `.XV` coordinates and `.DM`
density matrix — and its `.CG` history only if that run also used CG; being
the first stage, it continues from no stage's run by default
(`continues_from: null`) — a `medium` after it would name `coarse`; beside
its deck travel its run script, its scheduler header and the helpers the
catalogue puts beside a deck; it runs once, with no points.*
**Notice what it does not say: when a stage runs, or which run it takes.**

What the file becomes on disk is
[`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.1's tree; a
sweep's tree, its trials named by their settings, is § 1.5a there.

---

## 4. Where the plan comes from — derived at prep

A `JobSet` is never written by hand, and never shipped beside the description.
**`prep` derives it from the description and its job request** — the
template, `task.json` and `job-request.json` — for the machine the calculation
is set to, from that machine's record. Its steps are
[`execution/script-preparation.md`](?doc=execution/script-preparation.md) § 3.0's: the
description resolved against the machine into a `ParameterSet` — **always a
list**, a run the list of one and a benchmark the list of N
([`execution/generator.md`](?doc=execution/generator.md) § 5) — then one deck and run
script rendered per element, and the plan written down.

```mermaid
flowchart LR
    D["the description and its job request<br/>(template + task.json + job-request.json)"] -->|"resolve.py"| PS["ParameterSet<br/>(a list — one element = a run)"]
    PS -->|"prep task: one element per stage"| L["JobSet (ladder)<br/>the root's job-set.json"]
    PS -->|"prep bench: the grid as N elements"| S["JobSet (sweep)<br/>the stage's bench/job-set.json"]
```

### 4.1 A ladder's stages, as jobs

**Every engine's ladder is the same object: N decks, one row of the plan per
stage**, sent group by group, with a person looking between the groups
([`engines/stages.md`](?doc=engines/stages.md) § 1.1a). The ladder lives in `task.json`, never in an engine config
([`engines/stages.md`](?doc=engines/stages.md) § 1.1). Prep makes one job per
stage of the description, its deck `<label>_<NN>_<stage>.<ext>`, through the
engine seam (`jobset/engines.engine_seam`, SIESTA's `siesta/seam.py`; SIESTA's stage knowledge,
`siesta/stages.py`). Three things are derived, each a design decision:

- **A stage that runs out of steps without converging simply stops**, and you
  decide what to do about it — which is what you do between stages anyway.
- **The restart-file declaration (`warm`) is chosen for correctness.** Each stage declares
  what it would take from a run it continues from, and **a stage whose
  description says `restart: clean` declares nothing**: it continues from
  nothing. A continuing SIESTA stage declares `.XV` (coordinates), `.DM`
  (density matrix) and `.CG` (the conjugate-gradient optimiser's state), the
  last with `requires_same: "optimizer"` — **a CG state is meaningless to a
  Broyden stage, so carrying it blindly would corrupt the restart**. The
  comparison is made at the launch that takes the files, between this stage
  and **the run it continues from** — by default, or named with `--from`,
  which may be a stage two stages back or an earlier run of this same stage.
  Which files each kind carries, and when, is
  [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 4.2a's.
- **Resources are per stage** — each stage's run card states its own over the
  calculation's, and nothing is filled in
  ([`execution/architecture.md`](?doc=execution/architecture.md) § 5.2) — so a coarse
  stage and a tight stage are sized apart.

**The shipped ladder** is coarse, medium and tight, and `molbuilder describe
--stage-strategy` picks which it starts with — which tiers each strategy runs
is [`engines/tuning.md`](?doc=engines/tuning.md) § 4, and each stage's values
and their scientific reasons are that chapter's.

### 4.2 A benchmark sweep

`jobset prep bench <stage>` builds a **sweep** — one independent trial per
point of a resource grid, handed to the same steps as a longer
`ParameterSet`, nothing carried between points. Because a sweep is just
another `JobSet`, the same verbs run it: benchmarking is a `prep` whose
parameters are a set rather than a point. The trials' pins are
[`execution/generator.md`](?doc=execution/generator.md) § 4.2's, the grid, the shelves
and the winner § 4.3a's; the verbs are § 7.

---

## 5. The workflow — describe, prep, launch, status, summarize

You describe a calculation once; then prep, launch, look, and launch the next
— or measure first, with a benchmark. The commands are § 5.3's table.

```mermaid
flowchart TD
    D["<b>describe</b><br/>template · task.json · job-request.json"]
    PB["<b>prep bench</b> &lt;stage&gt;<br/>the trials"]
    SB["<b>launch bench</b> &lt;stage&gt;<br/>measure the machine"]
    SM["<b>summarize bench</b> &lt;stage&gt;<br/>a report: its execution block<br/>is yours to copy into job-request.json"]
    PR["<b>prep task</b><br/>the groups you pick: each deck rendered,<br/>each run-0 opened with the stage's own files"]
    SR["<b>launch task</b><br/>the next group whose upstream finished:<br/>save · COPY what each stage takes · send"]
    L["<b>look</b><br/>status · the Results tab"]
    D --> PR
    D -. optional .-> PB --> SB --> SM -. "you write job-request.json" .-> PR
    PR --> SR --> L
    L -->|"good — the next group"| SR
    L -->|"not good — restore the state saved before its group's first launch, then prep it anew"| PR
```

**`prep` prints what it resolved, and `launch` shows what it decides**: prep
shows the decks, the jobs and what each stage's first launch will take; launch
shows which run each stage takes and how it ended, what it copies, and the
exact line it sends — and asks before anything is sent.

### 5.0 The prep protocol — the agreement, and every checkpoint in order

> **This is the one statement of the prep protocol.** Both doors run it — the
> command line's `jobset prep` and Task setup's **Preview** / **Prep** for the
> task and for a benchmark ([`web/task-setup.md`](?doc=web/task-setup.md)
> § 11) — through one entry, `prep.prep_task` (a task's groups) and
> `prep.prep_bench` (one stage's benchmark). What prep does inside, step by
> step, is [`execution/script-preparation.md`](?doc=execution/script-preparation.md)
> § 3.0's.

The entry does the whole act and returns what it found and decided **as
data**; it asks nothing. **The asking is each door's**: the terminal asks
which groups to prepare, offering ticked every group not prepared as
described that may be prepared now (`ready.GroupAnswer`); Task setup ticks the
same groups. `--group N`, repeated for several, answers without a terminal;
with no terminal and none named, the prep is refused, naming the line that
picks them (R-P3) — nothing is prepared unseen.

#### Before prep: a described calculation

A calculation is described **once**, and prep only reads that description.
A parameter tab hands its work to Task setup
([`web/handover-procedure.md`](?doc=web/handover-procedure.md)); you complete
it there and save, which writes `task.json` and `job-request.json` beside the
template ([`web/task-setup.md`](?doc=web/task-setup.md) § 2, § 8) — or
`molbuilder describe` writes the same files (§ 5.1). A Save that changes a
described calculation saves the folder's state first. What the calculation
**is** — its name, engine, structure and label — is read-only once described.

#### The agreement

1. **You state; molbuilder checks.** Every value a run is launched with — its
   ranks and threads; a GPU run's GPU count; and where a header is written its
   queue, time limit and memory — is stated by you, in the job request or on the
   prep's command line ([`execution/architecture.md`](?doc=execution/architecture.md)
   § 5.2 lists them). A run that uses a GPU and states no count, or states a
   count and uses none, is refused (R-P17; [`execution/gpu.md`](?doc=execution/gpu.md)
   § 1.1). The machine's record **checks** each value and supplies none.
2. **You choose the machine, once.** A calculation is set to the machine of
   its first prep — the one `--target` names (`--target this` for the machine
   you are on). With no other machine's record on file, a first prep naming
   none is for this machine; with **any** other machine's record on file, it is
   refused, listing every record and `--target this` — this machine always
   counts as a choice (`AmbiguousTarget`;
   [`execution/preparing-for-another-machine.md`](?doc=execution/preparing-for-another-machine.md)
   § 4, C1). That choice does not change; preparing it for another machine is a new prep
   from a saved state ([`configuration.md`](?doc=configuration.md) M-3).
   Prep never measures a machine: its record is there, or prep refuses and
   prints the probe that writes it.
3. **Everything is decided before anything is written.** A half-written
   folder is worse than none: every rule about what a folder contains stops
   being true of it — and the run directory it half-occupies may already hold
   the restart files of a previous calculation. So prep first makes its whole plan — every check, every
   value, the text of every file, every folder and what goes into it — with
   nothing written in the calculation (prep's checkpoints 1–4b). A refusal can
   only come from there, and writes nothing but its line in the ledger. Then
   the folder's state is saved (5); then the plan is written, which decides
   nothing and refuses nothing (6).
4. **A launched stage keeps what it computes; how it runs may change**
   *(the user, 2026-10-21)*. Prep renders it again for a changed job request,
   each deck the same calculation as its runs ran
   ([`execution/job-request.md`](?doc=execution/job-request.md) § 5); a change to what
   it computes is a rollback *(user, 2026-10-02: "refuse it, redo via
   rollback")* — *How the checkpoint supports you*.
5. **You advance it, a group at a time** — or several named at one launch.
   Prep prepares the groups you pick; `launch` sends one group's job once what
   it builds on has finished, or one job launching several groups in turn
   (§ 6.0, *A sequence of groups*); nothing starts a stage but you.
6. **Every decision is written down** — each check that refused, each
   question and its answer, what each stage will take — in the calculation's
   `jobset-decisions.log`.

#### The checkpoints, in order

A checkpoint here is a row of the protocol, cited elsewhere as *prep's
checkpoint N*; the folder's saved state is checkpoint 5's save
([`execution/checkpointing.md`](?doc=execution/checkpointing.md)).

| # | checkpoint | passes when | otherwise |
|:--:|---|---|---|
| | ***the plan — nothing is written*** | | |
| 1 | **a described calculation** | the folder holds `task.json`, its job request and its one template, each read | R-P1, R-P2, R-P19 |
| 2 | **the groups picked** | each group picked is one the job request holds; for `prep bench <stage>`, the stage named, one the benchmark can measure | R-P3, R-P4; a benchmark's own refusals |
| 2a | **prepared before: as written, or the same calculation** (below) | a group never prepared; or prepared, never launched; or launched, each member's deck the same calculation as its runs ran — and held by no sequence still going | R-P5, R-P6, R-P22, R-P23 |
| 3 | **the description's own checks** — the description's preflight ([`engines/stages.md`](?doc=engines/stages.md) § 6.6), once per prep (`prep.checked`) | no error; warnings are shown and carried in the answer. No member of a group builds on another (`group.check_groups`) | R-P8 |
| 4 | **the machine, and each job's placement** (below) | the record answers and states its activation; every launch value is stated; each job is **placed** on the queue it names, its fit printed | R-P9, R-P10 |
| 4a | **no value taken from another run** | prep reads no other stage's run: what a stage takes is copied at its first launch (§ 5.4) — but, for a transport calculation that reuses a finished one, that calculation's runs, to copy a group in ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 6) | the reuse's own refusals |
| 4b | **the steps, planned** (below) | every member planned into **one plan** by the one member planner (`prep.plan_stage`), in ladder order; each job that walks several members, its one header placed | R-P12, R-P13, R-P16, R-P17, R-P20, R-P21, R-P22 |
| | ***the save*** | | |
| 5 | **the save** ([`execution/checkpointing.md`](?doc=execution/checkpointing.md) § 9) | the folder's state saved, always, once the whole plan stands: a new state when anything changed, its note led by the time (`2026-10-03 14:05:12 · before prep task group 1 (coarse), group 2 (medium)`); nothing new when nothing changed, and the state it stands at named. A prep whose every group has nothing to write (2a) saves nothing | R-P15 |
| | ***the writing — nothing is decided*** | | |
| 6 | **the plan written** (below) | the one plan, as it was made; each member's row in `job-set.json` last of its own files — the moment the stage is prepared | — nothing refuses. An error writing (a full disk, a folder it may not write) leaves the stage not prepared, said in one sentence naming the file it stopped at and the way back — the state saved at 5, with the command that restores it — never a traceback, and never a refusal; the ledger records each change made before it and the one that failed (`planned.Plan.carry_out_or_say`) |
| 7 | **the ledger** (`jobset-decisions.log`) | written after the save — so the state saved holds no line of this prep: the question that picked the groups and its answer, the description's preflight notes, the save, the groups prepared and which config files answered; with `--one-job`, *sequenced*; for a reused calculation, *copied in* for each run copied | — |

**2a — a group prepared before.**

- **A group is its members, never its number**: a job whose members are no
  longer one group is formed again in one prep, every group its members are
  in now named — naming only some is refused, naming the others (R-P6;
  `group.formed_again`). The rule is
  [`execution/job-request.md`](?doc=execution/job-request.md) § 3.3's.
- **Prepared, never launched**: it is still the description's, so it is
  prepared again **whole** — its rows replaced, its files rendered again, its
  first runs emptied whole and opened anew — **unless it is already as this
  prep would write it now**. Then it has **nothing to write** *(the user,
  2026-10-23: "if nothing actually needs to be saved or nothing has changed,
  the prep should correctly just state what can be done next")*: every file
  each member's run takes, by the catalogue (`runfiles.WRITTEN`'s `kind` — an
  input it reads, or a file derived for the stage or its run: its deck,
  scripts and headers, the bundles beside them; never a record), each first
  run's deck the same calculation (`deck_record.same_calculation`), its row,
  its members, its record of what it was prepared with and its group's header
  (`prep.prepared_differs`, `prep.as_written`), their stamps aside. The answer
  says so, naming the group, with its next step; nothing is saved, written or
  recorded for it. One that differs is prepared again whole, its answer naming
  each file that differs.
- **Launched**: it is prepared again **only for its job request** — its files
  rendered again, its rows replaced, its runs untouched — and only when each
  member's deck, rendered now, is the same calculation as the deck its runs
  ran, its points the ones they ran
  ([`execution/job-request.md`](?doc=execution/job-request.md) § 5, § 6). Otherwise it
  is refused, naming each difference and every way to compute it as
  described (R-P5, *Changed since prepared*). A stage put into a launched
  group, or taken out of one, is refused the same way.
- **Held by a sequence still going** (§ 6.0, *A sequence of groups*): refused,
  naming the job's stop (R-P23) — its job is about to launch the files it was
  prepared with.
- **With `--one-job`**, a launched group named is read as prepared, not
  prepared again (R-P22). A sequence is one job: nothing to write when every
  group of it stands and its one header is as written, else every group of it
  is prepared.
- **For `prep bench`**, the stage's bench folder holds no sweep yet.

**4 — the machine, and the placement.**

- **The record** is read once per prep (`prep.checked`): the calculation's own
  copy of its machine's record — or, at its first prep, the record of the
  machine `--target` names. A first prep naming none is for this machine only
  while no other machine's record is on file; with any on file it is refused,
  listing them (agreement 2).
- **The stage resolves** — its parameters and the job they make, once: the
  record, the description and the template each read once, every later step
  reading what was read.
- **Each job is placed** on the queue it names, its whole request with it,
  and its **fit** on the record printed — the nodes that hold it, and each
  limit it is over with its numbers (`placement.placed`). **Never refused for
  the fit**: the scheduler decides, and its answer is shown. A queue named
  nowhere, or one the record does not list, is refused (R-P10). Where the
  queue comes from, what is placed and what is recorded are
  [`execution/scheduler.md`](?doc=execution/scheduler.md) § 5.1 and R6's; the placement
  is recorded on the job (`placement`, § 3), the fit nowhere.
- **A benchmark** states its queue, time limit and memory before its grid is
  enumerated; it measures on that one queue
  ([`execution/generator.md`](?doc=execution/generator.md) § 4.3a).

**4b — the steps, planned.** The structure loads and matches what was
described; the data files are there; every deck passes its two gates —
**validate** the resolved values, and **check** the text exactly as it will be
written; every run script renders; the plan's new row merges; each run and
what it receives are known
([`execution/script-preparation.md`](?doc=execution/script-preparation.md) § 3). Each
member sees what the members before it plan (their rows in `job-set.json`).
Each job that walks several members gets one request, placed on its queue,
and its header in the plan (`prep.walk_header_of`):

- a group of several — its members sharing one request
  (`prep.group_header`; what they share,
  [`execution/job-request.md`](?doc=execution/job-request.md) § 3.3);
- a run of points — one job walking every point
  ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md));
- a benchmark's shelves — each its trials' shared request
  (`shelves.shelves_of`);
- with `--one-job`, the sequence's one header — the groups' own requests
  together (`prep.sequence_header`; § 6.0, *A sequence of groups*).

A kind's own steps pass too — a transport junction composed, its record
round-tripped through its codec in a scratch folder outside the calculation.

**6 — the plan written.** Nothing is planned again. Every file of the plan;
each stage's first run opened
([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.6.2) with the
stage's own files — nothing from another stage's run, which its first launch
copies in; a group a reused calculation supplies opens no run, its members'
runs copied whole, each launch record last; at the calculation's first prep,
its copy of the machine's record. **In the order the plan holds them**: each
member's files — a run of points' walk header in its stage's `launch/`, a
benchmark's shelves' headers in its own, among them — then its pipeline log,
then its row in `job-set.json`, the moment that stage is prepared
(`prep._plan_calculation`); then each group's header and a sequence's, in the
calculation's `launch/` folder; then the runs a reused calculation copies in;
then `job-set.json` merged with the plan's numbers (§ 3), `prepared-with.json`, and
`STAGE-PLAN.md` last (`prep._prep_groups`; `planned.Plan.carry_out` writes in
that order). **Every file prep lays beside a deck is
prep's** (`runfiles.beside_the_deck`, the catalogue's rows that travel, for
the deck's engine and kind — its bundles, a charged SIESTA deck's correction
script, its run script and header, a SIESTA vibration call's coordinates
file): one
an earlier prep wrote that this prep does not — a header for a queue since
dropped, a correction script for a charge since made 0, the bundle of a
finish the job no longer has or of another engine (every bundle,
`runwrap.BUNDLES`) — is taken away, never left to be sent, run or read as this
prep's. A stage the description no longer contains keeps its files, untouched
([`execution/project-layout.md`](?doc=execution/project-layout.md) § 4.2). It is the
discipline a structure pair's move keeps — both files or neither
([`model/structure-molstruct.md`](?doc=model/structure-molstruct.md), *Atomicity*) —
applied to a whole calculation: build, check, then write.

Each refusal node names its row in the refusal table (*Every refusal, and its way on*, above):

```mermaid
flowchart TD
    A["prep task  [--group N …]"] --> B{"task.json, its template and<br/>job-request.json read,<br/>every stage's group stated?"}
    B -- no --> R1["R-P1 · R-P2"]
    B -- yes --> C["the groups shown, each stage's state<br/>ready.task_state"]
    C --> D{"groups named?"}
    D -- "no — a terminal" --> Q["asked which: every group that needs<br/>a prep, and preparable, offered"]
    D -- "no — nobody to ask, or none to offer" --> R3["R-P3"]
    D -- yes --> E
    Q --> E{"groups the job request holds?<br/>with --one-job, two or more, not all launched?<br/>every group a changed job's members are in named?<br/>no stage put into, or taken out of, a launched group?<br/>no group a sequence still going holds?"}
    E -- no --> R4["R-P4 · R-P5 · R-P6 · R-P22 · R-P23"]
    E -- yes --> K["the description's preflight, the machine,<br/>which files answered — once<br/>prep.checked"]
    K -- "a refusal" --> R8["R-P8 · R-P9"]
    K --> F["each member planned into the one plan, nothing written:<br/>its inputs · its launch values, placed ·<br/>its decks and run-0<br/>prep.plan_stage"]
    F -- "a refusal" --> R10["R-P10 · R-P12 · R-P13 · R-P16 – R-P21"]
    F --> SC{"each launched member's decks, rendered now,<br/>the same calculation as its runs ran?"}
    SC -- no --> R5["R-P5"]
    SC -- yes --> G["each group of several: one shared request,<br/>its one header placed on its queue<br/>(a run of points' walk and a benchmark's shelves<br/>are their member's, in F)"]
    G -- "a refusal" --> R13["R-P13"]
    G --> GS["--one-job: the sequence's one header —<br/>the groups' own requests together<br/>prep.sequence_header"]
    GS -- "a refusal" --> R22["R-P22"]
    GS --> NW
    G --> NW{"each group prepared and never launched:<br/>its members' decks, scripts and rows and its header<br/>as this plan writes them now?"}
    NW -- "every group" --> NWA["nothing to write: each said, with the next step —<br/>no state saved, nothing written, no record"]
    NW -- "the others" --> H{"a preview?"}
    H -- yes --> P["the plan shown — nothing written"]
    H -- no --> PI{"a Prep naming a previewed plan:<br/>the plan made now?"}
    PI -- no --> R14["R-P14"]
    PI -- yes --> S["the folder's state saved, once —<br/>… · before prep task group 1 (seed, electrode_L, electrode_R), group 2 (device)"]
    S -- "a refusal" --> R15["R-P15"]
    S --> W["the plan written as it was made: each member's deck,<br/>scripts and run-0, its row naming its job's members;<br/>each group's header; a changed job's old header removed"]
    W --> X["the record: the question, the save, the description's notes,<br/>each member prepared, each group"]
    X --> Y["the answer: what each stage's first launch will take,<br/>each group's one job, and the launch with nothing named"]
```

#### A preview

**A preview is the same entry, stopping before the save.** It shows the plan
— the answer a prep gives, said as what it would do: what it found (the
decks' own checks among it); for each stage, what its first launch will take
and from which stage (*"at launch: continues from &lt;stage&gt;'s newest run,
which must have finished: would copy &lt;files&gt;"*, § 5.4); which config files answered; every
file it would write; and the launch values the job would be launched with,
from the text it rendered (the header where a scheduler runs it, else the run
script) — or the refusal prep would give, with what it found. Nothing is
saved, written or recorded.

Task setup's **Preview** is this, and its **Prep** runs the entry again naming
the preview's plan by its identity (`jobset.planned.Plan.identity`: every file
it would write with its stamps masked, and what each copy or move takes, by
its file's path, size and time). When the plan made now differs — the folder,
the machine's record, a library file it takes, or molbuilder itself changed
between — it refuses, saying to preview again (R-P14). A Prep naming no plan
is not taken.

#### What prep answers

**What you get back** is the whole of what was found and decided. The entry
returns a `PrepAnswer` per stage, and **what a person reads of them is composed
once (`prep.prep_said`): the terminal prints those lines and Task setup draws
the same lines**, a preview's said as what it would do. What the prep did once
stands above the stages: the state saved, which configuration files answered, a
reused calculation's manifest, and a note every stage prepared says alike. Each
stage's own lines follow, a group's one job after its last member. The terminal
ends with the launch to type; the page's card lists each group's next step
instead ([`web/task-setup.md`](?doc=web/task-setup.md) § 11).

| in the answer | what it is |
|---|---|
| `findings` | the description's preflight notes ([`engines/stages.md`](?doc=engines/stages.md) § 6.6); an error refuses instead |
| `notes` | what the inputs said: a bench's grid — enumerated, left out, kept; a run's GPUs over its ranks; what a rendering says and does not refuse; what the kind says of the stage it prepares (`Rung.said`: a SIESTA vibration's count and sizes, a transport junction's inverted pair) |
| `saved` | the folder's state saved before the writing (prep's checkpoint 5), or the one it already stood at, and its note; none for a prep with nothing to write |
| `unchanged` | a stage of a group prepared, never launched, and already as this prep plans it: the sentence both doors say |
| `differs` | a stage prepared again: each file, its row and its group's header that differ from what this prep writes now; empty for a first prep |
| `dirs` | the folders this prep's jobs run in |
| `provenance` | which configuration file supplied each setting ([`configuration.md`](?doc=configuration.md) § 2.2) |
| `machine` | the machine it is prepared for |
| `deck_findings` | what each deck's checks said — also written to the deck's `<deck>.validation.txt` |
| `attempt` | the first run it opened and what it brought in — the stage's own files |
| `takes` | what the stage's first launch will take, and from which stage (§ 5.4) |
| `copied` | a transport calculation reusing a finished one: its manifest — each group copied in or prepared here, and why ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 7) |
| `points` | a run of points' point folders: a transport stage's frames × voltages, a SIESTA vibration's calls |
| `need` | the stage's memory need at the ranks it is prepared with, or that nothing has measured it ([`execution/job-request.md`](?doc=execution/job-request.md) § 3.1a) — a hint that refuses nothing |
| `placement` | the queue it was placed on, and where each value came from |
| `fit` | the fit of what it sends on that queue's machines; none for a benchmark or a member of a group of several, whose shelves and group say theirs |
| `shelves` | a benchmark's: each shelf's name, its header's lines, its fit |
| `resources` · `deck` | what the stage will launch with, and its deck |
| `pipeline_log` | the step-by-step record of the plan and the writing ([`execution/script-preparation.md`](?doc=execution/script-preparation.md) § 4.5) |
| `group` | a member of a group of several: the group's one job — its members in order, its header in `launch/`, its fit |
| `sequence` | the last answer of a prep with `--one-job`: the sequence's one job — its groups, its header, its fit, and each group asking less than it |
| `preview` · `plan_id` · `writes` | a preview's: the plan, named, and every file it would write |

**The save is the entry's own, and it asks nothing** — the one function every
act that changes the folder calls first (`checkpoint.save_before`). The
terminal prints the state and its note, the tab shows them, and the ledger
records it. Everything prep reads of the machine is read in the plan, so every
refusal about that machine comes before the save.

**A refusal carries what the entry had found** (`PrepError`'s `findings` and
`notes`) — a bench refused because *no cell is left* points at its cells left
out. The command line prints them before the refusal's sentence; the tab's
route returns them beside it. A plain `ValueError` / `KeyError` the steps raise
for what is the person's to fix is refused the same way on both doors; a
`TypeError` is a bug, and looks like one.

**Where `prep bench` refuses the description itself** — a transport
calculation, an engine the bench lane does not speak — one function says so
for every door (`prep_inputs.bench_refusal`). A bench that does not state its
grid is refused too, naming what to state
([`execution/generator.md`](?doc=execution/generator.md) § 4.3a).

#### After prep

`launch` acts on a prepared group (§ 6.0). It shows the exact command of
everything it will send and asks before sending it
([`execution/submission.md`](?doc=execution/submission.md) S4). Then you look —
`status`, the Results tab — and decide what to launch next.

### 5.1 Describe

**`molbuilder describe` writes the description** (the template and
`task.json`), its job request (`job-request.json`) and the data files into the
calculation folder. Nothing
in it names a machine, so it means the same wherever you copy it. It is no job
verb: describing says what a calculation is, and `molbuilder jobset`
prepares, launches and observes it
([`execution/job-request.md`](?doc=execution/job-request.md) § 9).

```bash
molbuilder describe --structure BDT-Au/structure/bdt.xyz \
    --bundle BDT-Au/optimization/bdt-relax --engine siesta \
    --calculation optimization --stage-strategy publishable \
    --psml-lib pseudopotential
```

- **Every path is an address from the projects root**, so the line works from
  anywhere ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.5b) —
  the pseudopotential library too; `describe` takes no positionals.
- **The engine and the kind are stated, every time** (`--engine`,
  `--calculation`): nothing is guessed from a folder's name.
- **The folder is a calculation's place**: one above it — the projects root,
  a project, a bare topic — is refused naming it, a calculation living under a
  topic ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.5;
  `describe.refuse_place`, which every door that describes asks).
- **The folder is a calculation's own**: one that already holds a
  description, one inside another calculation's folder and one holding a
  calculation below it are refused before anything is written, naming the
  other calculation by its address — describe it in a folder of its own
  beside it; a calculation that builds on another's result cites it
  ([`execution/project-layout.md`](?doc=execution/project-layout.md) § 7, invariant 2a;
  `describe.refuse_described`, which every door that describes asks).
- **The description is checked here**: the whole preflight, on the template
  and the job request it writes, refused with the field named before anything
  is written ([`engines/stages.md`](?doc=engines/stages.md) § 6.6).
- **The pseudopotentials are covered here** for a kind described from its
  structure, as the hand-over covers them: the engine's describe findings,
  of the folder it writes into
  ([`web/handover-procedure.md`](?doc=web/handover-procedure.md) § 2.2) — a
  SIESTA species with no `.psml` in that folder or in `--psml-lib`, or no
  `--psml-lib` at all, is refused by name, nothing written. A kind described
  from a citation brings them by its own rule
  ([`engines/transport.md`](?doc=engines/transport.md) § 3.1).
- **A kind described from a citation or from a calculation it extends** is
  described by its own describe — its record's `describe` part
  ([`execution/architecture.md`](?doc=execution/architecture.md) § 3.3), the one the
  kind's tab takes too; the command line collects the flags, refuses the ones
  the kind says do not apply, and prints what it answers.
- **The job request it writes holds each stage's group and nothing else.** The
  queue, time limit, memory and each run's card are stated on Task setup's cards or
  in the file; a launch value stated nowhere is refused at prep
  ([`execution/architecture.md`](?doc=execution/architecture.md) § 5.2).

### 5.2 What prep lays out on disk

The tree prep lays out is
[`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.1's: a folder per
stage holding its deck, its run script and header (built by the same
builder as a single run's), its pseudopotentials and the bundles that travel
beside the deck (`mb_monitor.pyz` always; a finish's; beside a PySCF deck,
`mb_pyscf.pyz` — one list, `runwrap.bundles_for`), each a real copy; and the
stage's `run-0`, opened with the stage's own files. **A job folder holds its
own inputs and no link into a sibling's** — why a copy and never a link is
[`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.6.5.

### 5.3 The grammar and the printed commands

> **This section is the authority for what you type.** What happens on disk is
> [`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.6's; the one prep
> entry both doors call, and what it answers, are § 5.0's.

#### The grammar

```
molbuilder jobset prep task    [--group N ...]  [options]   # the groups picked; --one-job: and their sequence's header
molbuilder jobset launch task  [--group N]      [options]   # one group; nothing named, the one that can go
molbuilder jobset launch task  --group N --group M ...      # several: ONE job launching each in turn (§ 6.0)
molbuilder jobset launch task  --stage NAME     [options]   # one stage: launched again alone, or a group of one
molbuilder jobset consolidate    [--stage NAME]   [options]   # no kind, as `status`: one stage's newest run, or every stage's, its result brought in line with its files
molbuilder jobset <verb> bench <stage> [<trial>]  [options]
                    │      │       │        │
                    │      │       │        └─ launch bench only: which trial, by its
                    │      │       │           point's name (`G1N4C6`; its folder adds
                    │      │       │           `bench-`).  Omitted: every trial not yet
                    │      │       │           launched, on its shelf's job
                    │      │       └─ which stage, by its NAME (`tight`) or its
                    │      │          NUMBER with a `#` (`'#3'`, the NN of `03_tight`)
                    │      └────────── what is prepared or launched: `task` (the
                    │                  calculation) or `bench` (one stage measured)
                    └───────────────── prep · launch · summarize — the verbs that take a kind
```

- **On `task`, `--group N` names a group** — repeated for several at prep; at
  launch one, or several sent as one job (§ 6.0, *A sequence of groups*).
  **`--stage NAME` names one stage**: a member launched again alone, or the
  first launch of a group of one.
- **`--from`, `--cold` and `--gather` speak for one stage**: `--stage NAME`, or
  a `--group N` holding one stage (§ 5.4).
- **A name is matched in any case** — `TIGHT` is `tight`
  ([`engines/stages.md`](?doc=engines/stages.md) § 2). A name and a `#N` reach
  one resolver; a bare number and the token are legal stage names, so neither
  doubles as a number.
- **`#N` is the stage's `seq`, never its row.** With stage 2 disabled the
  ladder is `01_coarse` and `03_tight`, so `#3` is *tight* and there is no
  `#2` — the number in the folder, the deck's file name and `status`'s `seq`
  column ([`engines/stages.md`](?doc=engines/stages.md) R5). **Quote it in
  bash**: an unquoted `#` begins a comment, so `--stage #3` arrives with no
  value and is refused; type `'#3'`. A sweep's trials have no order and
  resolve by name only.
- **The kind is a positional, not a `--bench` flag**, because `prep bench` and
  `prep task` are peers: measuring and running are the same act over
  different parameters.
- **Every verb that acts on a calculation takes it as `--bundle`** — its
  address from the projects root — or runs from inside its folder; `probe`
  and `machines` take none.

#### The verbs

| verb | what it does | key flags | it writes | where |
|---|---|---|---|---|
| `molbuilder describe` | the description and its job request | `--structure`, `--bundle`, `--engine`, `--calculation`, `--stage-strategy`, `--psml-lib` | the template, `task.json`, `job-request.json`, the data files | § 5.1 |
| `jobset prep task` | the groups shown; the ones picked prepared — every one that needs a prep offered | `--group N`, `--one-job`, `--target`, `--domain`, `--np`, `--cpus-per-task`, `--gpus`, `--time`, `--mem`, `--max-memory-mb`, `--env`, `--no-sbatch` | a saved state; each member's deck, scripts and `run-0`; `job-set.json`; `prepared-with.json`; `STAGE-PLAN.md`; the ledger | § 5.0 |
| `jobset prep bench <stage>` | the machine's record read, the grid enumerated, the trials rendered into the stage's `bench/` | `--target`, `--domain`, `--time`, `--mem` | a saved state; the sweep's trials, their shelves' headers, its `job-set.json` and `STAGE-PLAN.md` in `bench/` | § 7 |
| `jobset launch task` | one group; several as one job launching each in turn; or one stage again | `--group N`, `--stage NAME`, `--mode direct\|submit\|ask`, `--from`, `--cold`, `--gather`, `--foreground`, `--time`, `--yes`, `--dry-run` | at a group's first launch, a saved state; each run filled; `run.json`; the job's address; the ledger | § 6.0, § 5.4 |
| `jobset launch bench <stage> [<trial>]` | under `submit`, the trials not yet launched as one job per shelf; under `direct`, each here in turn, in one walk; a named trial alone | `--mode`, `--only cpu\|gpu`, `--trial-timeout`, `--time`, `--yes`, `--dry-run` | each trial's `run.json`; the walk's script and log | § 6.0, § 7 |
| `jobset summarize task` | a transport calculation's bias points into `<label>.transport.json` ([`engines/transport-results.md`](?doc=engines/transport-results.md)); a SIESTA vibration's force-constant stages into `<label>.fc-sweep.json` ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.9), and with `--excitation-nm` its Raman across its *Refine Raman* stages into `<label>.raman-stages.json` ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3.1, item 7); an option refused where the calculation has nothing it applies to; any other calculation refused — its outputs *are* its results | `--tolerance-cm1`, `--excitation-nm` — the summary's own options (`summarize.SumOption`) | that record, or those two | *The next step* |
| `jobset consolidate` | the stage's newest run's results and summary made again from the run's own files, by its plugins — a launched run no going job keeps; no `--stage`, every stage's newest run, one line each (below) | `--stage NAME`; `--force`, though a job still going keeps the run's summary | each run's result files and summary, at its root, and only a run's ending, once, in its launch record, when it finds the run ended (§ 6.0a) — no ledger line: it decides nothing | below |
| `jobset summarize bench <stage>` | the trials' measurements, the winner, and the report — printed | — | `bench/bench-result.json` | § 7.1 |
| `jobset status [<stage>]` | every stage, where it stands, and each group's next step; with a stage, that stage in full | — | only a run's ending, once, in its launch record, when it finds the run ended (§ 6.0a) | below |
| `jobset scratch` | an engine's scratch the runs hold, listed; with `--empty`, the files no run still going keeps, removed after one question | `--empty`, `--yes` | the ledger, when it removes | below |
| `jobset export` | a transport calculation's every result, as NetCDF or as CSV tables, from what is already there; a vibration calculation's data files and, with `--excitation-nm`, its Raman view, its verdicts at `--relative-threshold`; an optimization's every finished step | `--format netcdf\|csv`, `--to`, and what the calculation's kind asks, an option each from the kind table's rows ([`model/datafiles.md`](?doc=model/datafiles.md) § 5a) | into the folder `--to` names, never inside the calculation | [`engines/transport-results.md`](?doc=engines/transport-results.md) § 7; [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2 |
| `jobset probe` | this machine's record, measured — `--name` for a cluster you prepare for; `--set` and `--scheduler` declare what the probe cannot see | `--write`, `--name`, `--set`, `--scheduler`, `--yes` | `environment.json`, or `environments/<name>.json` | § 7; [`configuration.md`](?doc=configuration.md) § 5 |
| `jobset machines` | the machine records prep can target, each with where it lives | — | nothing | [`execution/preparing-for-another-machine.md`](?doc=execution/preparing-for-another-machine.md) |
| `molbuilder jobs status` · `log <id>` · `notify <id> off\|on` · `stop <id>` · `forget <id>` · `clean <before>` | the jobs launched from this machine, each member's state and a queue job's files; its files' last lines; its messages off or on; stop one; remove one's address, or every one's launched before a date, on your word | `--lines`, `--out`, `--err`, `--yes` | the ledger, for a notify, a stop, a forget, a clean; `notify-off` set or taken away in each of the job's runs; the job's address removed | § 6.0a |
| `molbuilder checkpoint save · list · restore · tag · init · config` | the folder's saved states; `config` says which files go where | `-p`, `-m` | the folder's history | [`execution/checkpointing.md`](?doc=execution/checkpointing.md) § 5 |

**`consolidate` — a run's result brought in line with its own files**
*(the person, 2027-01-01: "i am not going to launch again if there is no
need. i need a definite answer to fix any situation"; "it's not finish,
rather it's a consolidate"; "this should be reserved for all kinds of shit
hole clean up in the future")*. `molbuilder jobset consolidate --stage
freq --bundle P/spectrum/CO2` takes the stage's newest run and
writes its result and summary from the run's own files on disk,
with this release's code in molbuilder's own process —
never the job's copied bundle. It launches nothing and computes nothing,
and it never changes, moves or deletes a call's or the engine's own files.
It serves a launched run; where the run holds nothing a result can be
written from, it says so. **What it
does is the run's plugins'**: it raises the event `asked`, and they make the
run's results and its summary again from the run's own files
([`execution/monitor-plugins.md`](?doc=execution/monitor-plugins.md) § 2, § 3). Launch
raises `filled` for each run it fills (§ 6.0, step 4), so a run that took its
force constants over shows its modes through every day it waits in a queue.
**One writer at a time**: a job that keeps its run's summary holds that run's
lock. `consolidate` goes on where that job has ended, stops where it is
still going and names it, and with `--force` rebuilds all the same
([`execution/monitor-plugins.md`](?doc=execution/monitor-plugins.md) § 6). **What the verb says**, one line
for each stage it took — with no `--stage`, every stage's newest run in
turn: the stage, its state and its line — whichever of the pair the one
composer sets, the composer the ladder's row and the stage's view ask too
([`execution/architecture.md`](?doc=execution/architecture.md) § 3.2, *a stage's line*;
[`web/results.md`](?doc=web/results.md) § 2.4), from the files just written; nothing written where the stage's newest run is
not launched — a stage with no run yet says its state, a pending run its
`no_result` sentence; for a write that failed, or a run that does not read, *FAILED* first and the failure's words. Every kind's
run has a summary, so there is always something to make again; a run
prepared before the summary existed gets its result alone. **It takes no kind**, as `status`, `scratch`
and `export` take none: it acts on a calculation's runs as they are, the
calculation named by `--bundle`. **It exits 0 where nothing failed, 1 where a
write failed, a run does not read or a job still going stopped it** — the shape of `launch`'s lines for its members (§ 6.0,
*A run here, waited on*: *FAILED* first, exit 1 when any failed). What an ended run may
still receive is [`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.5's list.

**The definite rule — what a run needs before its result can be read**:

- **A run whose job writes its result at every point** — a job prepared
  with the release that brings the writing to its kind
  ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b, the older-prep row), today a
  SIESTA vibration's from 2.120.0:
  nothing — but where a write failed, as its summary says, and
  no later event mended it, `consolidate`, which mends it for good: the run's
  state never depends on it. However it stops — finished, at its
  time limit, killed — its result is current to its last call.
- **A run whose job was prepared before that release** — an older run,
  while it is its stage's newest — queued, running or ended:
  `consolidate`, run once, writes its result from the calls done. Its job
  writes it at most twice, after its force constants and at its end, so
  run it again for the calls done since, and once after the job has ended.
- **Launching again is for computing more, never for reading a result.**
  When an older job is continued, launch refuses it and names its group's
  prep ([`execution/job-contracts.md`](?doc=execution/job-contracts.md)
  § 6.1b, *Refused at acting*); prepared again and launched warm, the new
  run takes every done call over, and launch writes its result as it fills
  it.

A worked case is [`engines/vibration.md`](?doc=engines/vibration.md) § 5.5.

**The summary's options.** `summarize task` reads the options its
calculation's summary declares (`summarize.SumOption`: its name, its help,
the rule that says why a calculation has nothing it applies to — a function of
the calculation answering that sentence, `None` where the option applies —
and, where a file needs the option, the words the next step asks for it in,
`asks`). The summary itself is `summarize.TaskSum`, extended for each kind,
never a second one beside it; the declaration is the kind table's `sum`
part, [`execution/architecture.md`](?doc=execution/architecture.md) § 3.3.
Each flag is the option's name with dashes, by the one rule the
export's options follow (`commands.option_flag`: `excitation_nm` → `--excitation-nm`).
The verb refuses an option by its rule, in its words; an option the summary of
the calculation's kind on its engine does not read is refused, naming the
kinds whose summary reads it — a benchmark's summary among the refusers. The
next step's line (`runstatus._steps`) stays a line you can run — `summarize
task` and the calculation — and after its `#` asks in words for each option
the calculation needs. One composer writes it, `commands.summarize_line`,
which a summary's own asking line takes too, keeping the options the person
typed as typed. A transport calculation's summary reads no option.

#### What molbuilder prints, you can type

**The program is named as you type it**: `molbuilder <verb> …` — the
`molbuilder` command `bootstrap` puts in `~/.local/bin`, which runs molbuilder
on the host env's own Python with nothing to activate, from any folder, once
`~/.local/bin` is on `PATH` ([`ops/installation.md`](?doc=ops/installation.md)
§ 4). Never a bare `python`, which activation does not put first
([`ops/installation.md`](?doc=ops/installation.md) M6). An env command —
`bootstrap`, `install`, `repair`, as `doctor`'s *next:* lines name them —
stays the install script by the checkout's full path
([`ops/installation.md`](?doc=ops/installation.md) § 2). **One spelling** *(the user, 2026-11-21: "Spell in full, one
printer")*, `identity.as_typed` (`identity.PROG`), for every molbuilder
command a person is told to type: the verbs' and their refusals', a layer
below `jobset` (a machine record's refusal, a run script's banner, a deck's
header), the CLI's `--help` — its `Usage:` line; its examples are written
as typed, `molbuilder <verb> …` — and the pages (the template context's `molbuilder_typed`, read by `molbuilder.typed`
in the runtime script every page loads first). A job's own line runs
molbuilder on the job's Python, `"$_mb_py" -m molbuilder …`
(`identity.run_as`), never through the `molbuilder` command.

**A command molbuilder prints** — a deck's header, a *next:* line, a remedy, a
refusal's list — **names the stage by its NAME**: never the token (`03_tight`
is itself a legal name, of another stage), never `#N` (a pasted line would lose
it to bash). A deck's header holds only the token, so it prints the name
through `identity.command_stage`. A benchmark trial's deck names its own
launch, `launch bench <stage> <trial>`.

**Every printed command is composed in one place**: `jobset/commands.py`, for
what the verbs and their refusals print.

- **The calculation is named by its address from the projects root**
  (`--bundle`, quoted as a shell needs it), every time, as `checkpoint`'s
  folder (`-p`) is: a line is pasted where its reader is, and an omitted
  `--bundle` means the working folder
  ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.5b).
- **A launch's mode is stated** — unless the calculation is launched on this
  machine and this machine's `launch.mode` names one — as one line per mode
  its machine takes, each saying what it does with the machine named as its
  record names it: `# runs directly on sol`, `# submits to sol's queue`
  *(the user, 2026-10-25: "just claim what it is doing: submitting to execute
  on sol")*. **The modes a machine takes are one answer**,
  `commands.modes_taken`: `direct`, and `submit` where its record's kind has
  a queue — asked by every launch line (`commands.launch_lines`), by the
  refusal for want of a mode (`_cli.each_mode`, R-L4) and by the next step's
  `modes` (*The next step*).
- **A refusal that asks for a stage offers the stages the verb takes**
  (`'#N'` quoted) and the command for the first.
- **One command a line**, any prose after `#`.
- **A launch offered again in another mode** — an ask's answer, a refusal for
  want of a mode or of a header — is the whole command, its flags as typed
  that the mode reads (`commands.launch_with`), never "the same command with
  `--mode X`".
- **A name or a value only the person knows** (a machine's, a laser's
  wavelength) is asked for in words, never a `<placeholder>`: the line runs
  as printed, and the words after its `#` say what to add — *then the same
  with `--excitation-nm` and your laser's wavelength in nm, for the Raman across
  the stages* (`summarize.SumOption.asks`, composed by
  `commands.summarize_line`).
- **A text read later** — a deck's header, a result's remedy — says a launch
  through `identity.launch_as_typed`, the same for every engine: as typed from
  the calculation's folder, naming no folder, with what the mode means beside
  it; a deck's header names its group's first launch and the stage alone
  (`identity.deck_launch`).
- **A layer below `jobset`** (a machine record's refusal, a run script's banner)
  cannot import the composer, and prints plain text by the same rules; the way
  back it names is `identity.way_back_words`'s.

#### The verb that reads

```bash
molbuilder jobset status --bundle BDT-Au/optimization/bdt-relax   # every stage, where it stands, what is next
molbuilder jobset status                     # the same, from inside the folder
molbuilder jobset status tight               # ...and ONE stage in full
molbuilder jobset status '#3'                # the same stage, by its number
```

**The table is the description's ladder**: one row per stage `task.json`
names, in its order and with its number, from the moment it is described — so
it lists stages before anything is prepared, each with its group and its state
(*The states*). It ends with **the next step** (*The next step*). Here is a
SIESTA optimization whose one stage was launched twice and finished, then a
PySCF one prepared and not launched (two test calculations):

```text
JOB-SET STATUS -- h2_siesta (siesta)

  seq  stage   group  attempt  state     converged     warm files                                detail
  ---  ------  -----  -------  --------  ------------  ----------------------------------------  -------------
  1    coarse  1      run-1    finished  geometry yes  h2_siesta.XV, h2_siesta.DM, h2_siesta.CG  ended, exit 0

each group, and what is next:
  group 1  coarse  finished
```

```text
JOB-SET STATUS -- h2_pyscf (pyscf)

  seq  stage   group  attempt  state    converged  warm files  detail
  ---  ------  -----  -------  -------  ---------  ----------  -----------------------------------------------------------------------
  1    coarse  1      run-0    pending  -          -           ready to launch -- continues from no run -- the calculation's structure

each group, and what is next:
  group 1  coarse  ready to launch -- next:
           molbuilder jobset launch task --group 1 --bundle my-project/optimization/h2_pyscf
```

**`status <stage>` answers a different question**: not *where is this
calculation up to*, but *what is this stage* — its deck, what it declares it
may take, the resources it asks for — and *what happened to it*: which run it
is on, how it was launched, what it continued from, how it ended. This is the
look before a launch. For the first calculation above:

```text
STAGE 01_coarse -- finished

  deck            h2_siesta_01_coarse.fdf
  declares        h2_siesta.XV, h2_siesta.DM, h2_siesta.CG
  resources       domain=cpu, n=1, c=1, t=0-01:00:00, mem=4G
  attempt         run-1   (of run-0, run-1)
  launched        direct at 2026-11-01T04:19:56Z
  command         bash h2_siesta_01_coarse.run.sh -np 1 -omp 1
  continued from  no run -- the calculation's structure
  converged       geometry yes
  warm files      h2_siesta.XV, h2_siesta.DM, h2_siesta.CG
  detail          ended, exit 0

Directory: 01_coarse/run-1
```

- **None of it is inferred**: a run is a folder and a launch is a record
  ([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.6.3).
  `continued from` is said every time: *no run -- the calculation's
  structure*, or, for a run that gathered its inputs, *no run -- what it
  gathered* (`runrecord.no_run_said`); a run of points' point rows say which
  point each took over from (*taken over from*).
- **A prepared stage that waits** says what for, under *It waits:* after its
  directory, with the commands that move it, as a stage not prepared does
  (`runstatus.render_stage_status`).
- **A stage removed from the description** is not listed but in its job's
  row, beside a member still described, as *The states* says (*removed*); what
  happens to its folder is *How the checkpoint supports you*.
- **The Results tab's ladder is the same answer**
  ([`web/results.md`](?doc=web/results.md) § 2.4) — its wire form,
  `JobSetStatus.to_dict`, carries the groups `prep task` would offer
  (`offer`) and the next step (`steps`).
- **A benchmark's sweep** is read against the calculation it measures
  (`jobset_status(calc, sweep=…)`), and its next step is its own verbs (§ 7).
- **Any other folder** inside a calculation — a stage's, a run's — is refused,
  naming the calculation's own folder (R-P1). A plan with no description
  beside it is no calculation of molbuilder's, and is refused
  ([`execution/architecture.md`](?doc=execution/architecture.md) § 7, A16).
- **`status` never resumes anything** (decision 5). To watch one run live,
  open it in the Results tab
  ([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4).

#### `jobset scratch` — an engine's scratch, listed and emptied

*(the user, 2026-10-20: "give me a tool before you ask me to do all these
trouble to clean up")*

**An engine's scratch** is what the engines' shipped file vocabularies name so
(`molbuilder/<engine>/warm-files.toml`, never a calculation's own copy; the
one answer, `warmfiles.is_scratch`,
[`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 4.2a): TranSIESTA's
leads' Green's functions, `*.TSGFL` and `*.TSGFR`, and an optical call's
breakdown of its spectrum by transition, `*.contrib.EPSIMG`; PySCF names none.
It is recomputed by every run, never carried, never taken over, never saved
([`execution/checkpointing.md`](?doc=execution/checkpointing.md) S1). A run of points'
walk empties its run's scratch folder (`Job.scratch_dir`) as each round
begins and as it ends; a run that stopped first leaves it, and scratch a kind
keeps beside a run's own files stays until `jobset scratch --empty`.

- **`jobset scratch` lists** every such file below each stage's folder —
  each the description holds, and each prepared since removed
  (`Calculation.homes`) — by name and size, never reading a file (`materialize.scratch_in`): a
  line per file — its stage, its size, its path — then the count and the
  total; then each file a run still going keeps, `  kept: <path> -- <why>`;
  then, when any file is free, the line that empties them. With none, it says
  *no engine scratch in &lt;folder&gt;.*
- **What a run still going keeps is asked of each run** — the run the file
  lies in (`paths.run_folder_of`), never its stage's newest — by one answer
  that removes nothing (`runstatus.scratch_answer` → `ScratchAnswer`:
  `found`, `kept` with why, `free`). A run keeps its scratch while a job
  launched from this machine that lists it is going, or this machine cannot
  tell (`joblist.is_going`, § 6.0a); while the run door reads it queued or
  running; and while its state does not read.
- **`--empty` removes the free files** after one question naming how many and
  how much, *remove them? [y/N]*; `--yes` answers it. With nobody to ask
  nothing is removed and the verb refuses. With none free it says *nothing to
  remove.*; after removing, *removed N file(s), X GB.* The question, its
  answer and what was removed are written to the ledger. Nothing but what the
  vocabularies name scratch is ever touched.

#### One job at a time, and the mode

**`launch` hands a scheduler one job per invocation** — a stage, a group, or a
sequence of groups walked inside one job; a benchmark one job per shelf.
Never a queue flood: the rule, and why, is
[`execution/submission.md`](?doc=execution/submission.md) § 1, *One job at a time*. `--mode direct` runs each
job here, one after another — which is not submission at all.

**`--mode` is the channel, not the layout**: `direct` (a local `bash`),
`submit` (the machine's scheduler) or `ask` (the scheduler asked when the line
would start, nothing sent). Unstated, it falls back to `launch.mode` in
`molbuilder.json`; unset in both is a refusal (R-L4), never a guess from the
detected scheduler ([`configuration.md`](?doc=configuration.md) § 4). The
results are kept on disk one way, whichever mode sends the job.

### 5.4 How a ladder advances — what a stage takes, and launching again

**Every ladder runs the same way** — `prep task` its groups, then `launch
task`, a group at a time, or several named at one launch as one job — and
nothing starts a stage but you. What differs is **what a stage starts from**.
Which ladder a kind has is read off its record in the kind table: a kind whose
stages are named by role is linked, one without roles independent
([`execution/architecture.md`](?doc=execution/architecture.md) § 3.3).

**What a stage takes is files, taken at its first launch** — the files the run
reads when it starts: an optimization ladder's restart files (SIESTA's `.XV`,
`.DM`, the optimiser's history; PySCF's `_optimized.xyz` and `.chk`), a
transport stage's inputs (the seed's `.DM`, the leads' `.TSHS`, the device's
`.TS.HSX`); a stage of points that continues from another stage takes calls over
whole instead — a displacement sweep's later stage the first stage's `relax` call, a *Refine Raman* stage its `fc` call too, which plans the stage's own optical calls again ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.2). **No stage's deck
depends on another stage's run**, so every stage is prepared any time and what
it takes is copied when the run it comes from exists.

| | **independent stages** | **linked stages** |
|---|---|---|
| what they are | one calculation tuned several ways — an optimization's `coarse → medium → tight` | different jobs, each using another's output — transport's seed and leads → device → transmission |
| the stages | named by you, as many as you like ([`engines/stages.md`](?doc=engines/stages.md) § 2) | the kind's own, each by its role ([`engines/template.md`](?doc=engines/template.md) § 6.4) |
| what a stage starts from | **the stage before it**: its newest run's geometry, density and — for the same optimiser — history. The first stage, and a stage whose `restart` is `clean`, start from the calculation's structure | **the kind's inputs** (below) |
| when what it builds on has not finished | prepared all the same; its launch refuses before anything is sent, names what to do, and offers the choice of `--from` or `--cold` — a launch says these for one stage, so a member of a group of several is told to give it a group of its own. A run that finished without converging is taken; the launch says what it converged (*geometry NO*) | its launch refuses before anything is sent, naming the stage to run first |
| another source | any run by `--from`, none by `--cold`, at the launch | none — see below |

**A linked kind's inputs**, by kind:

- **transport** — files at the first launch: the device takes the seed's
  density and the leads' Hamiltonians, the transmission the device's, each
  from the newest run that ended so and ran the same engine input as the deck
  prep wrote for that stage ([`engines/transport.md`](?doc=engines/transport.md)
  § 2a.11). `--from` is refused, and `--cold` at a first launch (R-L13);
  launched again, `--gather` takes the inputs anew, and `--cold` starts it with
  none of its own files, keeping what it gathered.
- **a SIESTA vibration's first stage** — nothing: its run relaxes first and
  hands the geometry to its own force-constant call
  ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 3).
  `--from` and `--cold` at its first launch are refused (R-L12); launched
  again, warm takes over every call done in its last run and `--cold` runs them
  all again ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md)
  § 6).
- **a displacement sweep's later stage** — the first stage's relaxation, its
  `relax` call taken over from the first stage's newest run, which must have
  finished — as an independent stage takes the stage before it's: `--from` a
  run whose relaxation it takes over, `--cold` none, the stage then relaxing on
  its own ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.9);
- **a *Refine Raman* stage** — the first stage's force constants, and its
  relaxation where it ran one, from the same run, by the same rule: its own
  optical calls planned on them at its own optical settings, `--cold` taking
  nothing and computing its own ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md)
  § 4, item 2).

**What crosses between stages when a deck is a reordered copy.** A call that
takes another's geometry — a SIESTA vibration's force-constant call taking its
`relax` call's — is written by the run's plan step through SIESTA's one
reading pass, in the one deck order both calls share
([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 3). A restart
file crosses as it is: every deck of one calculation is written from its one
structure, pinned by its description's fingerprint
([`engines/stages.md`](?doc=engines/stages.md) § 6.3), so writer and reader
list the atoms in one order.

#### What *finished* means, and how a choice is recorded

**By default, a stage takes the newest run of what it builds on, which must
have finished — its completeness *complete*
([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2) — one
rule for every kind.** An older run never stands in,
because a run launched again to tighten is the one you mean *(the user,
2026-10-25: "newest, must be finished")*. *Finished* is the run door's answer,
as `status` gives it: the run ended on its own with exit code 0, and nothing in
its output says the engine stopped
([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2).

- **The launch reads that run before sending anything.** One still running,
  stopped without its conclusion marker, or failed is refused in the run
  door's words, naming what to do (R-L11). One that finished without
  converging is taken, and the launch says what it converged, in the status
  column's words (*geometry NO*).
- **A transport stage's gather keeps a second check**: the upstream run ran the
  same engine input as the deck prep wrote for that stage, comments and
  molbuilder's records aside
  ([`engines/transport.md`](?doc=engines/transport.md) § 6.1); it waits,
  naming the way, when it did not. The description changed since is said
  beside the launch (*Changed since prepared*), never a second deck rendered.
- **A transport calculation that reuses a finished one** takes more, and
  earlier: its prep copies in each group the finished calculation computed as
  this one would now, as launched runs of this calculation, and a stage of
  points prepared here takes over, at its first launch, the finished points it
  would compute the same. One result is reused only when it finished in that
  calculation's newest run *(the user, 2026-10-25: "One rule: reuse
  completes")*; the rules are
  [`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 1's.

**The person can still force one**, two ways, both stated rather than refused
*(user: "yes, … but user can force a structure still")*:

- **a run named with `--from`** (Task setup's *Continue from*) is taken as
  said: the launch states what it sees there — *failed*; what the run says it
  converged, in the status column's words (*geometry NO*, [`model/parse.md`](?doc=model/parse.md)
  § 2b) — and refuses only what cannot be done (R-L37);
- **a structure stated relaxed** (`already_relaxed`,
  [`engines/vibration.md`](?doc=engines/vibration.md) § 2.2): the frequency
  stage takes it as given, the record it carries shown and checked, never
  required.

**What a stage builds on is decided once — at the launch that takes it — and
recorded where it lands.** A run it continues from is one `Continuation`: the
run, and what it was, recorded in the ledger (`continues`). A transport stage's
inputs are its kind's gather — each file and the run it came from — recorded
in the ledger (`gathers`). A first launch that takes nothing is recorded so
(`starts-cold`, and whether `--cold` asked it). Nothing picks the source again
later unless you ask at a launch (`--from`, `--gather`). `STAGE-PLAN.md` says
what each stage's first launch will take — the line both prep doors print.

#### One hand-over

*Hand-over* here is a run's hand-over, `materialize.HandOver` — not a tab's
hand-over to Task setup ([`web/handover-procedure.md`](?doc=web/handover-procedure.md)).

**What a run takes from other runs is one hand-over**, whoever decided it
(`materialize.HandOver`): the run that takes; each file, with the run it comes
from; and its record, one per fact — `run.json`'s `continued_from`, a point's
`.continued-from`, `.gathered-from`
([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.6.3). One
function carries every hand-over out, `materialize.hand_over`: it copies the
files and writes the record.

```mermaid
flowchart LR
    subgraph D["who decides what a run takes — the doors and the planners"]
        C["continuation — the run a stage continues from:<br/>a first launch, a launch again, --from"]
        G["gather — a transport stage's inputs:<br/>a first launch, --gather"]
        K["a launch again — the inputs its last run<br/>was given, carried on"]
        P["the points' walk — a point's start,<br/>a point continued, the run continuing"]
    end
    H["HandOver<br/>the run that takes · each file and its run · its record"]
    X["materialize.hand_over"]
    C & G & K & P --> H --> X
    X --> CP["the files, copied —<br/>with the launch's plan, or by the walk<br/>just before the point runs"]
    X --> R["run.json's continued_from · a point's .continued-from · .gathered-from<br/>runrecord.write_launch · write_continued_from · write_gathered_from"]
    PL["a planner's step, in the job —<br/>a planned point's start, as it opens the point"] --> R
```

- **When the files are copied**: with the launch's plan, written at the send
  after the yes — except a point's start (a device point's `.TSDE`, a
  vibration's `fc` call's `.DM`), which the walk copies just before the point
  runs, since the point before it may finish in the same walk
  ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 3).
- **When the record is written**: with the files. A planned point's start —
  one no launch can know — is recorded by its planner's step in the job as it
  opens the point, through the same writer (`runrecord.write_continued_from`).
  A point taken over — from this calculation's run, or from a finished one a
  transport calculation reuses, for a warm, a carried and a reused take-over
  alike — is no hand-over: the one copier (`materialize.take_over`) copies it
  whole, and the run's index records where from (`taken_from`, the one record,
  [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 2.3); the runs a prep copies in are none either, each recorded in
  `.copied-from` ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 6).
- **How a run is named in a record** — one spelling, written and read one way
  (`runrecord.RunRef`): its folder from the calculation's, `01_coarse/run-0`,
  a point's `04_device/run-0/v0.2`.
- **Who reads the record**: `runrecord.read_continued_from` (`status`'s rows
  for a run's points, the Run panel's point) and `runrecord.read_gathered_from`
  (`status`, the transport record, the Run panel). A run's own `continued_from`
  is its `run.json`'s, which the Run panel, `status <stage>` and the steps data
  file read. A point taken over is read from the index (`runpoints.taken_from`).

#### A stage launched again

**Any stage may be launched again, however its last run stands** — finished,
failed, stopped or still going — alone with `--stage`, or its group whole with `--group N`.
The next `run-<n>` is opened through the one opener; the earlier runs stay as
they are.

- **Warm, the default**: it continues from **that stage's own latest launched
  run** — the next run opened with the restart files it left. Whether warm
  continues is `Job.relaunch_continues`: its kind resumes (`resumes` in its
  engine's `warm-files.toml`, [`execution/job-contracts.md`](?doc=execution/job-contracts.md)
  § 4.2a — a PySCF vibration's does not) and the stage takes something from a
  run (`restart: clean` takes nothing). A stage that does not continue starts
  over from its deck. A warm launch again is one `Continuation`, carried out as
  every hand-over is, and recorded (`continues`).
- **`--cold`**: it takes nothing from a run of its own; the next run is opened
  with none of them.
- **A transport stage keeps the inputs its first launch gathered** (the leads'
  Hamiltonians, the seed's density), copied with their record — unless you ask
  for them anew with `--gather` (the newest run of each stage upstream, under
  the same gates). Warm, a file it carries from its own run stands: a device
  continues from its own density, not the seed's.
- **A run of points** takes over, warm, every point done in its latest run —
  a bias sweep's points, a SIESTA vibration's calls — and walks the rest, each
  point short of done again from its start or, where its kind says so, continued
  from the restart files its own last run left; cold, it walks every point
  ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 3). Its ledger
  says so on the launch's `launched` line, the one shape for every take-over —
  which points it takes over, from which run (its own, a carried, a reused
  calculation's), and which it walks (`walks`); its `continues` line names the
  files it takes, never a call or a point.
- **`--from` and `--gather`** are decided at that launch and recorded as a
  first launch's are.
- **Warm goes on from where the last run stopped, and needs something left
  to run** *(the person, 2026-12-22: "whether or not --cold is set, the
  calculation continue or restart from previous run should correctly
  understand next immediate calculation step"; "if run-0 did not finish
  anything, then say it … what matters is run-1 knows what's next"; "we want
  a consistent system/framework")* — for every kind of run alike, a run of
  one and a run of points. **A run that has ended left nothing to go on from when a launch
  again takes nothing from it**: a run of one, none of the files the stage takes; a run
  of points, no point done there to take over and no point not done that
  goes on from what it left (`continuation.warm_left`) — the one fact that
  also leaves the new run's `run.json` naming no run it continued from, as a
  cold launch's does. Such a run starts from the beginning, and launch,
  `status`, prep and Task setup say so in one sentence: *01_coarse/run-0
  left nothing to go on from, so it starts from the beginning*. A run still
  going has not left what it will leave: each of the four asks its state
  first, whether it has ended (`continuation.ended_with_nothing`), and never
  says a run still going left nothing. A launch again from a run still
  going goes on from what it has left so far; where it holds none of the
  files the stage takes yet, the opener refuses, and its refusal names that
  run as still going, its state as `status` says it (`job.status_words`;
  R-L47). A run of
  points that left something is launched as it always is: its points done
  there taken over; each point not done whose relaunch is *continue* going
  on from what it left; the rest walked from their start, as a first run
  walks them — among them a point that left nothing, and one its kind says
  cannot go on from what it left, a force-constant call whose runs hold no
  free atom whole, or every one, said with its kind's reason, *the force
  constants, not done, start over -- 01_freq/run-0 finished none of them*
  ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 2.2,
  `continues_at`). A point walked from its start is recorded, and said, as a
  first run's walk does it
  ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 3). A run of points with
  every point done (R-L18) is refused warm, naming
  `--cold`. Nothing else about how a run ended is refused, or asked about.

#### An explicit choice, and what launch prints

**An explicit choice is taken as said**: `--from <NN_stage/run-n>` names any
run of this calculation; `--cold` starts from the calculation's structure.
What cannot be taken is refused **before anything is written**: a run that is
not one of this calculation's, `--from` with `--cold`, the transport and
vibration cases above, and `--from` or `--cold` on a benchmark, whose trial
starts cold from its deck. Either way, `launch` prints which run the stage
continues from — before the question, and once sent — and the ledger records
it:

```text
  medium: WOULD launch it into run-0: it continues from 01_coarse/run-0 (the stage before it; concluded rc=0 at Thu Sep 24 02:38:51 PM MST 2026; geometry yes): would copy H2.XV, H2.DM
  takes      medium         [launched into run-0: it continues from 01_coarse/run-0 (the stage before it; concluded rc=0 at Thu Sep 24 02:38:51 PM MST 2026; geometry yes): copied H2.XV, H2.DM]
```

The optimiser's `H2.CG` is carried only between stages that use the same
algorithm — the shipped ladder's coarse is CG and its medium Broyden. A file it
takes that was written as that run's job ended — a kill may have caught it
mid-write — carries `-- WARNING: written as the job ended (…)` after its name,
in both lines and in the ledger (`written_as_ended`); the launch goes as asked
([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 3.6).

**Both doors offer the same choice**: the terminal's flags, and Task setup's
**Continue from** in the group's tab, which puts it on the launch line and
shows the default — or why launch would refuse it — before anything is sent
([`web/task-setup.md`](?doc=web/task-setup.md) § 11).

The two-stage walk — both groups prepared, the first launched, looked at,
the second launched — is [`execution/worked-example.md`](?doc=execution/worked-example.md)
§ 6–§ 8.

#### How a continuation is said — four words, one composer each, one place on each surface

> The person's decisions (2026-12-09), on a survey of every surface. *(The person: "the consistency between the
> continuation etc should be visible and clarified otherwise".)*

**Four words, one meaning each**, used by the command line, the pages and the exports alike:

| word | what it says | defined in |
|---|---|---|
| **continues from** — *continued from* once the run is open | a stage's run and the one run it builds on: the stage before it's, the first stage's (a later stage of a displacement sweep or a *Refine Raman* stage), a run named by `--from`, or its own latest run (a launch again); and a point continued from its own last run's point (relaunch *continue*) | *One hand-over* above: `run.json`'s `continued_from`; a point continued, its `.continued-from` |
| **takes over** · **taken over** | a call or a point copied whole from another run — of this calculation, or of a finished one a transport calculation reuses — and not run again | [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.2; the run's index, `taken_from` (§ 2.3 there), a reused point's too ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 6) |
| **started from** | inside a run, the point a point took its files from — its start; said of a point alone | [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.2, *start*: the point's own `.continued-from` |
| **`--cold`** | a launch that takes nothing it would continue from — no run's files, no run's calls; a transport stage launched again keeps what it gathered | *A stage launched again* and *An explicit choice* above |

No surface prints *copied* of a call or a point: *copied* is said of files (`H2.XV`, `H2.DM`) and of a whole run prep
copies in from a finished calculation it reuses (*copied in from*, [`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 6). A transport
calculation *cites* a frame set ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 0): a citation,
nothing taken over. No other word says any of these.

**One composer for each sentence**; every surface says it in that composer's words:

| what is said | its words | composed by |
|---|---|---|
| what a stage will continue from while it reads no run — prep's preview and its answer, `status` of a stage not prepared, `STAGE-PLAN.md` | ``at launch: continues from `coarse`'s newest run, which must have finished: would copy H2.XV, H2.DM`` — or `: would take over the relaxation`; a stage that takes nothing, `at launch: continues from no run -- the calculation's structure` (`runrecord.no_run_said`); a transport stage, ``at launch: takes T.DM from `seed`'s newest run, which must have finished`` | `jobset/ready.at_launch`; a prepared stage that takes nothing, `ready._takes_lines` |
| a launched run, on its row (`status <stage>`, the Results ladder) | `continued from 01_coarse/run-0` — its launch record's run | the ladder's run rows `jobset/runstatus._continued_said`, `status <stage>`'s row `runstatus.render_stage_status`; the word `runrecord.CONTINUED_FROM` |
| what a prepared stage would continue from (`status`, Task setup's *Continue from*), and what a launched run continued from | `continues from 01_coarse/run-0 (the first stage; concluded …; geometry NO)` — the run named, how it ended and what it converged, a run that finished without converging said so (*An explicit choice* above); the relation the ladder's (*the stage before it*, *the first stage*, the stage by name, *named*, *its own latest run*) | `jobset/continuation.Continuation.line` (*would* before the launch) |
| ↳ a run of points launched again: what its walk takes over | `would take over every call done in 02_freq/run-0 (its own latest run; …)`, in the kind's unit (`runrecord.took_over_said`) | `Continuation.line` |
| ↳ each call not done there that its walk continues from the restart files it left | after it, `; the relaxation, not done, would continue from it` — the files and the kind's answer, the two parts of `continuation.warm_left` (`continuation.resumed_in`, `commands.resumed_from_it`) | `Continuation.line` |
| ↳ how far that call got, where its kind says | after it, `; the force constants, not done, would continue from it: 8 of 12 free atoms done, goes on at SIESTA's atom 37 -- the stopped atom's 3 movements run again` — the declaration's `continues_at`, its one set of words, which the walk's line says too ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 2.2) | `Continuation.line` |
| the files it takes | `: would copy H2.XV, H2.DM` before the launch, `: copied …` once sent | `Continuation.line` |
| the calls or points it takes over | `: would take over the relaxation, the force constants` before the launch, `: took over …` once sent, each with its run — the size line prep prints beside the time limit names the phase, ``would take over relax from `freq` `` | `runrecord.took_over_said` — read by `ready.at_launch`, `Continuation.line`, the walk and a reuse (`transport/reuse.Takes`) |
| a run that continues from no run | `continues from no run -- the calculation's structure` (a first stage, a stage set `restart: clean`, `--cold`, a launch again whose kind does not resume, a launch again whose last run left nothing to go on from); `no run -- what it gathered` (a transport stage) | `runrecord.no_run_said` — on the records' floor, so the Run panel's reader asks it too; read by `status <stage>` and the Run panel |
| a point taken over | `taken over from 01_freq/run-0/relax` — the point, from its index entry's `taken_from` (`runpoints.taken_from`), a reused point's too; never *started from* | `runrecord.point_source` — read by `status <stage>`'s point rows, the Results ladder, the Run panel and the transport record (`came_from`) |
| a point's start, or a point continued from its own last run | `started from 01_freq/run-1/fc` — a point of the same run; `continued from 01_freq/run-0/relax` — its own last run's point (relaunch *continue*); both from its `.continued-from` | `runrecord.point_source` |
| a point with no start of its own | `from what it gathered` (a transport stage's point), `from what prep wrote` | `runrecord.own_start_said` — read by `status <stage>`'s point rows and the transport record's chain (`continuation.point_rows`' `came_from`) |
| a run copied in | `copied in from P/transport/O/01_seed/run-0` — the finished calculation's run, tree-relative; said of the run, and of its stage, never of its points | `runrecord.copied_in_said` — read by `status`, the Results ladder, the transport record and Task setup |
| what a launched stage's next launch will take | `launch it again -- it takes over every call done in its own latest run, or --cold runs them all again` — in the kind's unit (*call*, *point*) | `jobset/commands.relaunch_words`, in the kind's unit (`kind_table.run_of_points`), its facts asked once by `continuation.relaunch_said`, which prep, `status` and Task setup's *Continues from* (`continuation.continues_said`) ask |
| ↳ each call not done there that its walk continues from the restart files it left | after it, `…latest run, the relaxation, not done, continuing from it, or --cold …` (`continuation.resumed_in`) | `commands.relaunch_words` |
| ↳ a kind that does not resume | `it starts over` | `commands.relaunch_words` |
| ↳ a run — of one, or of points — whose latest run has ended and left nothing to go on from | `launch it again -- 01_coarse/run-0 left nothing to go on from, so it starts from the beginning` — launch's own line says the same sentence | `commands.left_nothing_said` |
| ↳ a call that ran and cannot go on from what it left | after the run's sentence, its kind's reason, `; the force constants, not done, start over -- 01_freq/run-0 finished none of them` (`continues_at`) — on launch's own line, after the start its walk names | `commands.relaunch_words` |
| ↳ a call that never began; a run still going | nothing; a run still going is said in its kind's words | `commands.relaunch_words` |
| a gathered input | `T.DM from 01_seed/run-0` — one spelling | `runrecord.gathered_said` — read by `status`, `status <stage>`, `launch`, the Run panel and the transport record |
| the count | a call or point taken over counted so: `relax taken over · fc taken over · optical 7 of 11 done (4 taken over)`; `7 of 12 points done, 3 taken over (3 frames × 4 voltages)` | each kind's count (`siesta/vibration_phases.count_words`, `transport/run_words.count_words`), one tally (`runpoints.tally`), the word `runrecord.TAKEN_OVER` |
| a structure stated relaxed | *Structure is already relaxed*, the catalogue's label — quoted as the catalogue writes it wherever it is said, as a form's other labels are (*Compute IR*, *Raman for*); `phase_relaxation` stays *not requested* ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.9) | the catalogue |

**One place on each surface**:

- **Task setup** — the stage table's *Continues from* column: each stage's relation as the edited records say it,
  and, once the stage has run, its own latest run — what prep recorded is the Prep card's (`prepared_with`); the
  stage's *Continue from* choice, the launch's own answer
  ([`web/task-setup.md`](?doc=web/task-setup.md) § 5, § 11).
- **The command line** — `prep` and `status` say a stage's continuation before its launch (*at launch*, *would*);
  `launch` before the question and once sent; `status <stage>` a run's *continued from* row, read from its
  `run.json` for every kind, and, for each point, *taken over from*, *continued from* or *started from*.
- **The Results tab** — the ladder's run row says the run it continued from, or the run it was copied in from, and
  each point taken over is marked so; the Run panel's *Continued from* row, its none sentence the composer's, and a point's *Taken over from*,
  *Continued from* or *Started from* row
  ([`web/results.md`](?doc=web/results.md) § 2.4, § 3a); the spectra viewer's *Relaxation* row names the run a
  relaxation ran in, or was taken over from, in its record's own words (the result's `relaxation.record`,
  [`engines/vibration.md`](?doc=engines/vibration.md) § 6.2; [`web/spectra.md`](?doc=web/spectra.md) § 9b.3,
  the row *the run summary: the relaxation*).
- **MolView's Metadata page** — a structure's relaxation and calculation records in words, each naming the run it
  came from: the words and the run written into the record by its writer (the records' `source`,
  [`model/parse.md`](?doc=model/parse.md) § 5b), so the Metadata tree, which draws every key as it lies
  ([`web/molview.md`](?doc=web/molview.md) § 8.4a), shows them unchanged, a long line in full on hover — the viewer
  composes nothing.
- **The exports and `postprocess`** — each kind's data file states each run's `continued_from` (the steps file's key,
  the one spelling), each point's start (`started_from`) and each point taken over with the run it was taken from: a vibration's optical file by
  `computed_in`, the run that computed each call or the one a launch took it over from
  ([`model/datafiles.md`](?doc=model/datafiles.md) § 9.3); a transport file's provenance chain naming a point taken
  over as taken over, not as started from (§ 9.1); a vibration's result, the run its relaxation was taken over
  from; `postprocess` answers them from the file.

---

## 6. Launching — one entry, here or on a cluster

### 6.0 Plan, show, ask, send, record

`launch` is built as `prep` is (§ 5.0): **one entry decides everything before
anything is sent, and the send decides nothing** — `submit.plan_launch`, then
`submit.send_launch`. **The terminal or the Jobs tab launches**, both through
this entry, so each rule of this section holds for both: the terminal's
`jobset launch`, and the tab's *Run here* and *Submit* (*From the Jobs tab*,
below).

| # | step | what happens |
|:--:|---|---|
| 1 | **the plan** — nothing is written | the machine, the work, its submissions and each member, planned (below); the exact lines and scripts to send. Every refusal is a row of the refusal table |
| 2 | **show** | the exact command of every submission and every value of the header it sends, a time limit `--time` restates marked as this launch's (`Submission.request`); what each member takes, and from which run — [`execution/submission.md`](?doc=execution/submission.md) S4 |
| 3 | **ask** | one question for the whole plan, a run here asked as a submission is *(user, 2026-10-05)*. `--yes` answers it in advance; with nobody to ask nothing goes and the launch is refused (R-L23). On the Jobs tab, Send on the plan shown is the answer (*From the Jobs tab*). `--dry-run` stops here and writes nothing, the ledger included. `--mode ask` puts the plan's lines to the scheduler instead and writes down what it asked — what it asks and how its answer reads are [`execution/submission.md`](?doc=execution/submission.md) S4's, *Asking without sending* |
| 4 | **send** — nothing is decided | the folder checked against the plan (below); **a group's first launch saves the folder's state** ([`execution/checkpointing.md`](?doc=execution/checkpointing.md) § 9); the plan's writes carried out — a write that fails stops the launch with nothing sent, said as prep says it (§ 5.0, prep's checkpoint 6), the state saved here named where there is one; each run filled; then the event `filled` raised on each, its plugins' failure said and the send going on (below); each submission sent through one function |
| 5 | **the ledger** (`jobset-decisions.log`) | every refusal; the questions and their answers; the save before a group's first launch (`saved`); what each member took (`continues`, `gathers`, `starts-cold`; a run of points', `walks`, every point it takes over and from which run); each submission sent and its job id, a run here with its pid, and the job's address (`job`, § 6.0a) |

**1 — the plan.**

- **The machine, first, for every mode**: the calculation's own copy of its
  machine's record, read once for the whole launch (`submit._machine_of`,
  through `record.calculation_environment`; R-L38). Its scheduler kind spells
  every line, and decides nothing.
- **The work** (`submit._the_group`): a prepared group, whole at its first
  launch, or one stage launched again; a benchmark's trials not yet launched.
- **Its submissions**, from the submission builders (§ 9.1) — each one
  scheduler job, or one process here, walking one or more members: a run is
  one member; a group, its stages in ladder order; a run of points, its points;
  a benchmark's shelf, its trials not yet launched. Each sends the one
  header its prep wrote for it.
- **Each member**, from the one member planner (`submit._plan_member`; a
  benchmark's trial, `submit._plan_trial`): the run it runs in — prep's first
  run, or the next one — and what it takes (§ 5.4), with the gates: every
  upstream it takes from has finished; a trial starts cold (R-L29).
- **What prep wrote is sent as it is** — nothing planned again, nothing
  compared, no template or job request read: what each member continues from
  by default is its row's (`Job.continues_from`, § 3), the job a group sends
  its rows' (`Job.group`, `Job.members`) *(the user, 2026-10-17, 2026-10-25,
  2026-12-07)*. A stage whose records changed since its prep is said so by
  `status` and Task setup, and by the launch beside what it sends, a group
  named or not (*Changed since prepared*). The placement is the job's own,
  recorded at prep (*The placement*, below).

**4 — the send.** The folder is checked against the one the plan was made from:
the plan is made again from the folder as it is (`plan_launch`'s `again`) and
compared line by line — each submission's line and where it runs, each member
and what it takes, every file the send writes or copies and every file read
where it lies, each by its size and write time. A member launched, a run ended
or a file changed since is refused, saying which, and to launch again to see
the new plan (R-L22). Then a group's first launch saves; the launch's questions
and answers are written after the save, so the state holds no line of this
launch. Then each run is opened or filled through the one opener, a pending run
emptied whole first ([`execution/project-layout.md`](?doc=execution/project-layout.md)
§ 1.6.2–§ 1.6.3), with its points' `.continued-from` and its `.gathered-from` (§ 5.4); a
submission with several members gets its walk script; every script is on disk
before anything goes. **The event `filled` is then raised on each run filled**
([`execution/monitor-plugins.md`](?doc=execution/monitor-plugins.md) § 2), once the
plan is carried out and before the send: the run's summary begins, and its
pair's plugin writes the run's result wherever the run already holds what it writes
from — a SIESTA vibration's run that took its force constants over
([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8) — and nothing otherwise. **It is not one of
the plan's writes**: it reads the run as the plan left it on disk, and its
failure stops nothing — the send goes anyway, as at a point (molbuilder's
stance). A failure is said in launch's own words (`submit.launch_results`)
on the terminal and on the Jobs tab's Send, its way on `jobset
consolidate`. Each submission goes out — `sbatch`, or the process here
— through one function (`submit._go`), each member's `run.json` written by the
one writer.

**5 — who writes the ledger.** The entry writes it (`submit.plan_launch`,
`send_launch`, `ask_launch`); the verb writes the refusals it says before it
calls the entry — a flag that means nothing for the mode, a stage not
prepared. **The questions the verb asked before the plan** — which group,
which stage — go to the entry with the plan (`plan_launch`'s `held`): written
before the plan's refusal when it refuses, at once under `--mode ask`, and
otherwise with the send's own question, after the save. One whose answer the
verb cannot act on is written by the verb as it refuses (`_cli._launch_unit`);
a dry run writes none.

**What `launch task` sends**:

- **the next group** — one prepared as described and never launched, each
  member's run on disk, whose every member's upstream has finished — a
  member changed since its prep goes as it was prepared, the change said, as
  it does named. When several can go it asks which
  (`--group N` answers): one job per invocation. A group goes whole the first
  time; a member is launched alone only again.
- **When no prepared group can go, it offers the stages launched before**, to
  launch one again (§ 5.4), beside what each waiting group waits for.
  `--stage NAME` names one; `--group N` sends a launched group again whole.
- **Several `--group`**: one job launching each in turn (*A sequence of
  groups*, below).

Each refusal node names its row in the refusal table (*Every refusal, and its way on*, above):

```mermaid
flowchart TD
    A["launch task  [--group N … | --stage S]<br/>[--from R | --cold | --gather]"] --> L0{"a job set prepared,<br/>its description read?"}
    L0 -- no --> R1a["R-L1 · R-L27"]
    L0 -- yes --> M{"its mode, and every flag<br/>the mode and the launch take?<br/>commands.LAUNCH_FLAGS"}
    M -- no --> R4["R-L4 · R-L46 — --in-sequence / --in-job, the walk's alone"]
    M -- yes --> B{"named?"}
    B -- nothing --> O{"ready.task_state: groups prepared as described,<br/>never launched, upstream finished"}
    O -- one --> MR
    O -- several --> Q["asked which — one job a launch"] --> MR
    O -- none --> RL{"stages launched before?"}
    RL -- yes --> QS["offered, to launch one again —<br/>beside what each waiting group waits for"] --> SA
    RL -- "no, or nobody to ask" --> R1["R-L1 · R-L2 · R-L3"]
    B -- "a group" --> MR
    B -- "several groups" --> MR
    B -- "a stage" --> SA{"held by the description,<br/>and prepared?"}
    SA -- no --> R5["R-L5 · R-L36"]
    SA -- yes --> MR
    MR{"the calculation's copy of its machine's record reads?<br/>submit._machine_of — first, once, every mode"}
    MR -- no --> R38["R-L38"]
    MR -- "yes, several groups" --> SQ{"a sequence: each group as its own launch asks it —<br/>prepared, held by no sequence still going;<br/>no one-stage flag; to a queue, the header prep wrote<br/>for exactly them<br/>submit._plan_sequence"}
    SQ -- no --> R45["R-L45"]
    SQ -- yes --> SQP["the first group planned as its own launch plans it now;<br/>the walk — each group's own launch, in order —<br/>and the sequence's launch record"]
    SQP --> SH
    MR -- yes --> GC{"the work, submit._the_group: a job prep formed, by its number,<br/>every member prepared, as launched or as prepared;<br/>a stage never launched, alone in its group;<br/>--from, --cold, --gather for one stage;<br/>held by no sequence still going — but its own;<br/>inside one, the group the sequence was sent with"}
    GC -- no --> R7["R-L5 · R-L6 · R-L7 · R-L9 · R-L10 · R-L45 · R-L46"]
    GC -- yes --> MB["each member planned, nothing written<br/>submit._plan_member (a trial: submit._plan_trial)"]
    MB -- "a refusal" --> R14["R-L14 · R-L21 · R-L28"]
    MB --> F{"its first launch?"}
    F -- yes --> T{"what it builds on is there?<br/>ready.first_launch_takes"}
    T -- no --> R11["R-L11 – R-L14 · R-L37"]
    T -- yes --> F0["run-0 emptied whole, prep's files back as they lie,<br/>and what it takes"]
    F -- "no — again" --> AG["from its newest launched run, warm;<br/>--cold nothing; --from a run, --gather anew —<br/>each checked as a first launch is"]
    AG -- refused --> RL11["R-L11 – R-L14 · R-L30 · R-L37"]
    AG --> FN["run-N: new, or the one a refused send opened,<br/>emptied whole — then filled"]
    F0 --> PL["the submission: one job, a group's walk,<br/>a run's points' walk —<br/>the header its prep wrote"]
    FN --> PL
    PL -- refused --> R19["R-L18 · R-L29 · R-L31 · R-L44"]
    PL -- "the scheduler asked: mode ask" --> AK["each line asked of the scheduler, its kind's ask —<br/>nothing saved or sent; what was asked recorded"]
    PL --> SH["shown: each member, what it takes and from which run;<br/>the exact line, every value of its header"]
    SH -- "a dry run" --> DRY["nothing asked, nothing written —<br/>the ledger included"]
    SH --> ASK{"yes? — a run here: in the background,<br/>or the other way (--yes answers it)"}
    ASK -- no --> NO["nothing sent — the question and its no recorded"]
    ASK -- "nobody to ask" --> R23["R-L23"]
    ASK -- yes --> SF{"the folder as it was planned?<br/>the plan made again from it"}
    SF -- no --> R22["R-L22"]
    SF -- yes --> SV["a group's first launch: the folder's state saved, and said —<br/>… · before launch task group 2 (device)"]
    SV -- "a refusal" --> R24["R-L24"]
    SV --> WR["the questions recorded; the plan written:<br/>each run filled, its points' .continued-from, its .gathered-from;<br/>then the event filled on each run — a plugin's failure said, the send going on"]
    WR --> SEND["sbatch, or the process here — one job"]
    SEND -- refused --> R25["R-L25 · R-L35 — each run stays pending"]
    SEND -- went --> REC["each member's run.json — launched;<br/>the job's address (§ 6.0a)"]
    REC --> WT{"a run here, waited on?"}
    WT -- yes --> HE["each member's ending, read through the status door:<br/>finished — or FAILED, or UNREAD when it cannot be read: exit 1"]
    WT -- no --> NX
    HE --> NX["the next step: every group, where it stands,<br/>the line that moves it — runstatus.jobset_status"]
```

#### A run here starts in the background

*(user, 2026-10-09: "let it run in the background instead of having to wait
for it … check the log and output later on"; 2026-10-16: "make it default but
also explicitly changable in the question")*

**`launch … --mode direct` starts its process and leaves it**: its own
session, so closing the terminal does not end it; the send returns once the
process exists, the ledger's `launched` line carrying `background` and its pid.
`submit._go` starts the run script with `subprocess.Popen(…,
start_new_session=True)`, its standard input, output and error on
`/dev/null`: the run leads a session and a process group of its own, with no
terminal, whoever started it.

- **The question offers the other way**: *launch in the background?
  [Y/n/foreground(F)]* — Enter, `y` or `yes` goes as shown, `n` or `no` sends
  nothing, `f` or `foreground` runs it in the foreground and waits. Under
  `--foreground` the plan is the waited-on run and the question *launch in the
  foreground? [Y/n/background(B)]*. `--yes` takes the plan as shown. The
  ledger keeps the question as asked and its answer.
- **What it says**: shown, *about to start here, in the background:* (or
  *about to run here, waited on:*); a dry run, *WOULD start in the background*
  (or *WOULD run*); sent, *started in the background*, its pid, and **how to
  stop it** — `molbuilder jobs stop <id>` (§ 6.0a), as a queue job's line says
  it beside its id. A signal to the run's own process group (above) reaches
  the engine; to the run script alone it would wait for the engine to end.
- **Nothing it prints is lost**: the run script copies everything it prints
  into its `<stem>.runwrap.log` as its first act, the engine's own output is
  the run's `<stem>.out` (SIESTA) or `<stem>.pyscf.log` (PySCF), and a walk sends its own standard error and each
  member's output to its log under `launch/`. The launch prints the folder to
  read — or the walk's log — and the next step; for a benchmark, the
  `summarize bench` that reads its trials once they have run.
- **`--foreground` on a queue is refused** — under `submit` a scheduler's job
  runs without anyone waiting on it, under `ask` nothing is sent — and a
  queue's flag on a run here (`--time`) likewise, each with the launch as typed
  for each mode this machine takes (R-L4; `commands.launch_with`).

#### A run here, waited on

*(user, 2026-10-13: "if you already know a job fails why … do you not report
failure?")* **A run here, waited on, ends the launch with how it ended.** When
the process ends, the launch reads each member's state — its stage's row of
`jobset status` (`identity.stage_key`) — through the one status door
(`parse.dirs.run_status`; *finished* and *failed* as
[`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2 defines them) and
prints it in that door's words on its submission's line, *FAILED* first when a
member did not finish. A state that cannot be read after the run ended is
said so, *UNREAD* with why: the send went, so it is never a refusal. **The
launch exits 0 when every member finished, 1 when any failed or its ending
could not be read**, so a script that trusts the exit status is told what
happened. Left in the background, the launch exits 0 having said *started*.

**A run here is told its time limit**, as a sent job is told its header's: the time limit
its job states, `MB_WALL_S` in seconds — how the run uses it is
[`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 3.6's. One stating
none runs until it is done. Inside a sequence's queue job, a group's runs are
told the job's time limit instead (*A sequence of groups*).

#### From the Jobs tab

*(the person, 2026-12-26: "let user to run direct or submit job when a job dir
is selected"; "first, the direct run is designed to run in background so the
script should have taken care of it.")*

**What the tab sends** ([`web/tabs.md`](?doc=web/tabs.md) § 4a), in the mode
its button names, `--mode direct` or `--mode submit`, nothing else:

- **a group *ready to launch*** (*The next step*), named by its number — what
  `launch task --group N` sends, each member taking what prep recorded for
  it;
- **a failed stage launched again**, where its group's next step says so —
  a run *failed* (`launch task --stage S`, warm) — named by its stage, its
  row's `stage` (*The next step*): what `launch task --stage S` sends, the terminal's default relaunch (§ 5.4)
  *(the person, 2026-12-27: "Yes, offer it", asked of a run that failed or
  hit its time limit)*. A stage *finished — launch it again* stays the
  terminal's.

`--cold`, `--from`, `--gather`, `--time`, a sequence of groups and a benchmark
stay the terminal's. **A calculation set to another machine is offered
neither**, its rows' `modes` empty (*The next step*): it is launched there
([`execution/preparing-for-another-machine.md`](?doc=execution/preparing-for-another-machine.md)
§ 1a), as its rows' lines say (§ 5.3). The tab adds no refusal of a launch
to the entry's: the terminal's launch is unchanged.

- **The plan, then the send — two requests.** The first makes the plan and
  answers it as step 2 shows it, the plan named (`plan_id`, from the lines the
  send compares, `LaunchPlan.made_from`); nothing is written, the ledger
  included. The second, Send, names that plan: the entry makes the plan again
  from the folder as it is, and one that is not the plan shown is refused:
  show it again, to see the new plan (R-L22). Task setup's Prep names its
  preview's plan the same way ([`web/web-api.md`](?doc=web/web-api.md)
  § 5b.2). A Send that names no plan is refused before the entry. **Both
  run in a process of their own, as Task setup's Prep does**, so a click
  always runs the code installed on disk, a few seconds a click *(the
  person, 2026-12-28: "separate process like prep")*: the one way a page
  runs an entry apart, its request naming the launch
  ([`web/task-setup.md`](?doc=web/task-setup.md) § 11.2); its seconds are the
  three-second rule's exception beside Prep's
  ([`web/web-api.md`](?doc=web/web-api.md) § 1a).
- **Send is the answer to step 3's question**, written in the ledger as the
  terminal's *yes* — the question and its answer, after the save, as a launch
  at the terminal writes them. A plan shown and never sent writes nothing. One
  job a click ([`execution/submission.md`](?doc=execution/submission.md), *One
  job at a time*).
- **A run sent from the tab goes to the background, always** — the tab offers
  no foreground — through the one sender, as *A run here starts in the
  background* (above) says; so it outlives the server. The answer comes once
  the run's process exists, and nothing waits on the run.
- **What ends the server leaves the run.** A restart ends the server's own
  process alone, and a stop the supervisor with it
  ([`ops/deployment.md`](?doc=ops/deployment.md) § 1.0b). Under `serve
  foreground`, Ctrl-C reaches the terminal's process group and closing that
  terminal reaches its session
  ([`ops/deployment.md`](?doc=ops/deployment.md) § 1.0d); the run has left
  both, and the process that sent it ended once it answered. **The one
  limit**: a manager that ends every process of
  the server's service — systemd stopping a unit the server runs under, a
  container stopped — ends a run the tab started with it. A run launched at a
  terminal is not in that service.
- **The run starts from the server's environment**, which the process that
  sends it takes ([`web/task-setup.md`](?doc=web/task-setup.md) § 11.2), as a
  terminal's starts from its shell's, and its run script sets what the engine runs with
  ([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 3.2;
  [`ops/deployment.md`](?doc=ops/deployment.md) § 1.0f).

#### A benchmark's walk

**A benchmark's trials sent together go as one submission walking them in
order**, through the benchmark's own script (`launch/<name>.run.sh`, written by
`submit._walk_script`): each trial `cd`ed into and its own run script run with
its own counts, timed, under the per-trial bound when one is given
(`--trial-timeout`). A trial that fails leaves the rest to run; the walk exits
nonzero when any failed. Stopped by the person — Ctrl-C at a launch waited on,
a lost terminal, `molbuilder jobs stop`, a cancel — it starts no further trial;
what it did not reach is measured again from the state saved before the
benchmark's prep.

**Sent to a queue, a benchmark goes one job per shelf**, sent one at
a time, its trials one after another inside it; run here, the trials not yet
launched go in one walk. The shelves — what makes one, their order, a refusal
that stops none of the others, `--only`, and how a trial killed at its bound
reads — are [`execution/generator.md`](?doc=execution/generator.md) § 4.3a's, *The
shelves*.

**A transport bias sweep is not a benchmark** *(user, 2026-10-05: "bias scan
is its own mechanism — this is parameter sweep, not some … computation
resource experiment")*: it is one calculation swept over a parameter — one run
of points ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md)). What it
shares with a benchmark's walk and a group's is the walk script alone, each
with its own settings.

#### A sequence of groups

*(the user, 2026-10-20: "how about we allow submission of multiple groups in
sequence for one job? this would simply require us to design the job script
to understand to execute the script under each group in sequence, so the lower
level logic stays the same")*

**What it is.** `launch task --group 1 --group 2 --group 3` — two groups or
more — sends **one job** that launches each group named, in the description's
order, as `launch task --group N --mode direct` would launch it on the job's
node: inside the one job, one after another. **Each group is
planned when its turn comes**, so it takes what it builds on from the runs the
groups before it have just finished, under every gate of a first launch.
**Nothing below the group changes**: a group's walk, a run of points' walk,
each member's run script, what each run takes and the ledger are the ones a
group sent alone has; only what each run records of the job it rode, and the
time limit it is told inside a queue job, are the sequence's. **Every group, the
first included, is launched inside the job** by its own `jobset launch
--in-sequence` (*The walk*), so **each group's first launch saves the folder's
state there, on the job's node**, as a group sent alone saves at its first
launch; the launch that sends the sequence saves nothing, and a group the
sequence launches again saves nothing
([`execution/checkpointing.md`](?doc=execution/checkpointing.md) § 9). A group whose launch is refused, or whose run does
not finish, ends the job there: the groups after it build on it. Naming several
groups is the decision to go on without looking between them, and the launch's
one question names every group.

**Its header is prep's** (`prep task --group 1 --group 2 --group 3
--one-job`). Prep prepares the groups named that are not launched, as `prep
task` does — never a group a sequence still going holds (R-P23) — and writes
the sequence's one header, `launch/<label>_sequence-<every member's
token>.sbatch` (`runfiles.GroupNames.of_sequence`). Its request is the groups'
own requests together (`group.sequence_request`):

- **one queue**, every group's;
- the **largest** ranks, cores per rank, GPUs and memory any group asks for;
- the **time limits summed**;
- the node whole when any group asks it;
- the GPUs alike — one count, one binding — since a group using GPUs runs its
  ranks over every GPU the job holds.

Two queues, or GPU groups asking two counts or bindings, is no sequence: the
prep refuses `--one-job`, naming them (R-P22). The header is placed and its fit
said like every header, never a veto, and the fit names each group that uses
less than the job holds — it runs with its own run card inside it, the rest
of the job's cores and GPUs idle meanwhile. A group named that is launched already is
read as prepared, and its request is part of the sum. A machine with no queue
has no header to write: a sequence run here needs no `--one-job`. **A group of
it prepared again — alone, or in another sequence — takes the sequence's header
away** (`group.sequence_headers_holding`): that header summed the group's
request as it was; until `prep … --one-job` writes it again, a launch of the
sequence under `submit` or `ask` is refused, naming that line (R-L45).

**The launch** takes the groups in ladder order, whatever order they are named
in, and refuses before anything is sent: a group not prepared; a group a
sequence still going holds, naming `molbuilder jobs stop`; under `submit` or
`ask`, no header prep wrote for exactly these groups, naming the `prep …
--one-job` line; and the flags that speak for one stage (R-L45). A bare
`launch task` offers no group a sequence still going holds. The plan shown is
the first group's, made as its own launch makes it now; each group after it is
shown by its stages, *launched in this job when group K has finished, taking
what it builds on then*. `--time` restates the job's time limit; `--dry-run` shows
and writes nothing; `--mode ask` asks the scheduler about the sequence's line.
The send writes the sequence's walk, `launch/<seq>.run.sh`, and its launch
record, `launch/<seq>.launch.json` — both before the job goes, since the job
reads them — then sends the header (`submit`), or runs the walk here
(`direct`, in the background unless `--foreground`). The ledger's `launched`
line names the groups (`sequence`); every line of each group's launch inside
it names the sequence (`in_sequence`) and the job (`in_job`). A launch record
that could not be stamped as the job went is said on the launch's line and in
the ledger (`record_unwritten`); the job went all the same.

##### The walk

**The walk is the one walk script** (`submit._walk_script`), each step a
group's launch (a `WalkCommand`). **It runs molbuilder in molbuilder's own
environment, entered as every job enters its environment**
(`runwrap.env_bootstrap`; [`execution/running-a-job.md`](?doc=execution/running-a-job.md)
§ 2.2a): before its first step it runs the preamble of the machine record the
calculation was prepared with — every path a line of it sources on its own checked first, a line
that fails stopping the walk — and that record's activation of `molbuilder`.
molbuilder's python is then the environment's own, `$_mb_py`; a walk whose
activation did not give it — `CONDA_PREFIX` not naming `molbuilder`, or no
python there — stops before any group, its log saying which. The environment
is installed on that machine, as every engine's is:

```bash
<the record's preamble>
<the record's activation> molbuilder
_mb_py="${CONDA_PREFIX:+$CONDA_PREFIX/bin/python3}"
( cd "<molbuilder's folder>" && "$_mb_py" -m molbuilder jobset launch task --group 2 \
    --bundle "<the calculation's full path>" --mode direct --foreground --yes \
    --in-sequence <seq> --in-job "${MB_JOB_ID:-$(hostname)-$$}" )
```

- It runs from the folder molbuilder's package was imported from, which the
  job's node must see (a cluster's shared home).
- `--in-job` is the job's id as its shell knows it: the scheduler's,
  `MB_JOB_ID`, in a queue job; run here, `<host>-<pid>` (one template,
  `joblist.HERE_ID`) — so each group's runs join the job's entry
  `molbuilder jobs` lists.
- A step that exits nonzero stops the walk; its log, `launch/<seq>.log`, holds
  every group's launch as it printed it, and each group's own walk keeps its
  own log.
- **The time limit each run is told**: sent to a queue, the job's — the sequence's
  time limit, every group's summed — counted from the job's start, so a later group
  counts what the groups before it left; run here, each run its own card's.

**A group's launch inside it** (`--in-sequence <seq> --in-job <id>`, which the
walk alone types: refused with any mode but `direct --foreground`, R-L46) is
planned, shown, sent and recorded as any launch, and asked nothing. **Each run
it sends records the job it rides**, read off the sequence's launch record:
launched in a queue job, `mode: submit`, that job's id, the line that sent it,
where its scheduler writes the job's error file, and the queue, time limit and memory
it was sent with; run here, `mode: direct` and the walk's line. So every reader
of a run reads it as a run of that job, and a job cancelled or killed reads its
runs failed, as any job's do. It writes **no address of its own**: it adds its
runs to the sequence job's address (§ 6.0a); runs it could not add are said on
its line and in the ledger (`not_on_address`). It reads how its runs ended as
any launch waited on does — a run of points by its points alone.

**The sequence's launch record**, `launch/<seq>.launch.json` (its format,
[`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1): the groups, each
with its number and stages in order; the mode; the line that sends the job; the
queue, time limit and memory it is sent with and the scheduler's kind and error-file
folder (both `null` run here); and, written by the one sender the moment the
job goes, when it went and the scheduler's job id. What each run records of the
job is read from here, never composed a second time.

**Status** reads a group the job holds and has not launched yet as **goes in
job N** — after the group before it in the job — its line `molbuilder jobs
status`; a group it has launched is read from its runs. One answer says it, for
status, prep, launch and the Results tab (`ready.held_by_sequence`): a group is
the job's while the job is going (§ 6.0a) and it has launched it by neither its
address nor the group's own runs, whose launch records name the sequence. A job
this machine cannot ask about holds nothing, `molbuilder jobs status` saying
so. **A launch inside the job reads a run of points its job sent by its
points** (`joblist.inside`): never as *running (between two points)* or
*queued* by asking the job — its own, still going — so the gather's gates and
the next step it prints say what the points say.

**To go on after a stop**, send the groups left: `launch task --group K …
--group last`, its header written by `prep task --group K … --one-job`, which
reads a launched group as prepared. A sequence that ended before a group leaves
that group as it was. Each launched group goes again as its own launch again
would — from its own newest run, a transport stage with what its last run
gathered (`--gather`, one stage's, is not taken in a sequence) — while a
group's first launch takes what it builds on from the runs the groups before it
have just finished.

#### The placement

**The placement is decided once, at prep, and recorded on the job** (§ 5.0,
prep's checkpoint 4; § 3, `placement`); **launch sends the header prep wrote**, places
nothing again, and may restate one value only — a submitted job's time limit,
`--time`. How a job is placed, its fit, what the launch records of the request
and the send line are [`execution/scheduler.md`](?doc=execution/scheduler.md) R9, § 5.1
and § 6a's.

### 6.0a The jobs launched from this machine — `molbuilder jobs`

*(user, 2026-10-16: "can we keep the status of running jobs the same way as we
keep status of running server? … and we can use similar verb to stop a task if
we need to"; the person, 2026-12-06: "i think we should provide message in the
returned jobset status or launch so that the user knows the jobs verbe for the
other operation. i don't think we need another add to jobset which would be
duplicated work" — no `jobset stop`: the calculation's verbs name the jobs
verbs, below)*

**Every launch leaves an address, the way a server leaves its pidfile**
(`molbuilder serve status`, [`ops/deployment.md`](?doc=ops/deployment.md) § 1.0a
(the pidfile) and § 1.0b (`status`)).
The one sender (`submit._go`) writes it the moment a submission goes — a run
here once its process exists, a queue job once the scheduler gives its id (a
job whose id `sbatch` did not print gets none) — one file per submission in
molbuilder's state folder, `<state dir>/jobs/`
([`configuration.md`](?doc=configuration.md) § 3.1, *The tree* (`jobs/`), and § 2.1d),
kept past a logout.
A run here's is named `<host>-<pid>.json`, a queue job's `<cluster>-<id>.json`
— a home folder two clusters share holds both clusters' jobs of one number
*(the user, 2026-10-22)* — or by its number alone where its cluster was not
read (`joblist._file_of`); every file is read by what it says, never by its
name (`joblist.find`, `address_of`). The ledger's `launched` line names it
(`job`). **The launch's line names it with its stop**, `molbuilder jobs stop
<id>`, for a run left in the background and a queue job alike, and so does
the next step for a group whose job is one of those and going (*The next
step*); a run waited on is stopped at its terminal. A file that
could not be written is said on the launch's line instead, and a run left in
the background is then named by its pid, `kill -- -<pid>`.

**It holds an address, never a state.** Its format is
[`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1's
(`molbuilder/job@1`); what each field means:

| field | what it is |
|---|---|
| `id` | what `jobs stop` names: `<host>-<pid>` for a run here; a queue job's id as `squeue` lists it — a number two clusters' jobs share answered for by the cluster this machine's scheduler serves, and refused naming both where it serves neither |
| `how` | `here` (with `background`: left in the background, or waited on) or `queue` |
| `host` | the node it was launched on: a pid means something only there |
| `pid` · `started` | a run here: its process, and when the kernel started it (Linux's `/proc`) — together what tells the run from a later process given the same pid |
| `job_id` · `cluster` | a queue job: the scheduler's id, and the cluster it was sent to as the scheduler names it (`ClusterName`) |
| `calculation` | the calculation's folder |
| `members` | each member's stage → its run (`runrecord.RunRef`), whose launch record its state is asked through (`runrecord.launch_record`) — a sequence's, added by each group's launch inside it |
| `sequence` | a sequence of groups: each group it launches, in order, with its stages, and the sequence's name; `null` otherwise |
| `launched_at` | when it went — UTC, to the second, `…Z`: the run records' one clock (`runrecord.stamp`), so a run's launch record compares with it |

**What it is doing is read fresh, each time** — one answer
(`joblist.is_going`), which `molbuilder jobs` asks of each job; whether a
sequence still going holds a group asks it (`ready.held_by_sequence`); so do
`jobset scratch` and a run of points' state (`continuation.points_state`).

- **A run here** is going while its process is — the same host, pid and start.
  A machine with no `/proc` says it cannot tell.
- **A queue job** is going while the scheduler lists it in a state not ended,
  said with that state and the scheduler's reason when it gives one — *the
  scheduler lists it: PENDING (QOSMaxWallDurationPerJobLimit)*, its own words,
  so a job it took and will never start says why
  ([`execution/scheduler.md`](?doc=execution/scheduler.md) R6). One it lists ended is
  said so — *the scheduler lists it ended: FAILED (NonZeroExitCode)* — until
  the scheduler forgets it; then the run's own state says how it ended
  ([`execution/scheduler.md`](?doc=execution/scheduler.md) R16).
- **Asked where**: its kind's queries, run where the calculation's copy of
  its machine's record says the command is, on its own cluster — another
  cluster's job is said *sent to cluster C: ask there* (`joblist.asked_here`).
  **Asked once for all** *(the person, 2026-12-27: "Once for all")*: the
  scheduler is asked once for every job the account has on it — its kind's
  list of the account's own jobs
  ([`execution/scheduler.md`](?doc=execution/scheduler.md) § 6a) — and that one
  answer says each job it holds going, in its state and reason; a job it
  does not hold is asked alone, by its kind's `listed` query, in every
  state. When the account's list does not read, each job is asked alone by
  `listed`, as before. That is the one answer, `joblist.listed_now`:
  `molbuilder jobs`, the run door and every other caller ask it and hear the
  same answer. Each question is asked at most once per ten seconds in a
  process — a job's whole answer, the account's list
  (`joblist.the_accounts_jobs`) and a job asked alone
  (`joblist.asked_lately`) — so a read of the list asks the scheduler once,
  not once per job. An act that cancels a job — a queue job's Stop, a
  Cancel — forgets those answers (`joblist.asked_anew`), so the read after
  it asks anew and shows what the act did. A record naming no query command, or a command that does not
  run here, says it cannot ask; a copy that does not read or names no machine
  is said in its own refusal's words.
- **Each member's own state is its run's** — that run, never its stage's
  newest — through the one door whichever kind it is
  (`continuation.read_run`). A run no longer on disk — a restore went
  back past it — is said so.
- **A job that has ended** — a queue job the scheduler no longer lists, a run
  here whose process is gone with no marker written — is written into its
  run's launch record by this very look, so the run reads `failed` from then
  on and the two agree ([`execution/running-a-job.md`](?doc=execution/running-a-job.md)
  § 4.2, *Asked once, written once*).

**`molbuilder jobs status`** lists every file: its id, how it went, when, the
calculation, and each member with its state in the status door's words — here,
a transmission left in the background, then once it was stopped:

```text
qlabsrv-312877  run here on qlabsrv, in the background, pid 312877 -- its process is going
  launched 2026-10-16T22:06:45Z; its calculation:
  molbuilder jobset status --bundle P/transport/S
    transmission  05_transmission/run-0  running
```

```text
qlabsrv-312877  run here on qlabsrv, in the background, pid 312877 -- its process has ended
  launched 2026-10-16T22:06:45Z; its calculation:
  molbuilder jobset status --bundle P/transport/S
    transmission  05_transmission/run-0  failed -- stopped before its end: …
  ended -- said once; its address is removed
```

- **A sequence lists its groups**: the job's name says so (*a sequence of
  groups 1, 2, 3*), then each member of the groups it has launched with its
  state, then each group it has not reached yet, *not launched yet*. A group
  is launched by the sequence when its address, or its runs' launch records,
  say so (`ready.sequence_sent`, the one answer the next step and every launch
  and prep ask too).
- **A job that has ended is shown once — how each member ended — and its file
  removed**; its run folder and the calculation's ledger keep its history. A
  run waited on is shown by its own launch, which removes its file then;
  stopped at its terminal, the launch waits for the run script's own close —
  twice the ten seconds its exit trap gives its monitor
  (`runwrap.MONITOR_STOP_S`) — reads the run once and removes its file; a run
  not ended by then keeps its file for `jobs status` to ask.
- **A run here launched on another host** is said so — *on HOST: ask there* —
  and never removed by `status` or signalled here: removed only on your word
  (`forget`, `clean`, below); a file that does not read is said, with its path,
  and kept.

**`molbuilder jobs stop <id>`** — the line a launch prints beside each job it
leaves going, a run in the background or a queue job, and the next step beside
a group whose job, one of those, is going — shows what it will stop (the calculation, its members, the
pid or the job id) and asks *stop it? [y/N]*; `--yes` answers in advance, and
with nobody to ask nothing is stopped. The question and its answer are written
in the calculation's ledger, a *no* too. A file named for the id that does not
read is refused in its words, its path named — never *no job &lt;id&gt; is on
file* ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1).

- **A run here** is checked to be the process launched (host, pid, start), and
  checked again once the answer is given; SIGTERM goes to its process group,
  so it reaches the engine. A run waited on is stopped at its terminal, with
  Ctrl-C, and `jobs stop` says so.
- **A queue job**: its kind's cancel, from where the record says the command
  is.
- The ledger records the stop (`stopped`, and how), and the verb says it —
  *stopped: SIGTERM to its process group, &lt;pid&gt; -- `molbuilder jobs
  status` says how it ended*, or the line it ran, `/usr/bin/scancel 62039301`
  on SLURM. The run then reads *failed — stopped before its end* by its own
  files.

**`molbuilder jobs log <id>`** *(the person, 2026-12-18: "some times it is
hard to explore and find the correct slurm err/log files for each job")* — a
queue job's own output and error files, the scheduler's (`slurm.<id>.out`,
`slurm.<id>.err`), found where its runs' launch records say the scheduler
writes the job's error file (`scheduler.stderr`, the folder the run door reads
for how the job ended, [`execution/scheduler.md`](?doc=execution/scheduler.md) R16) —
a sequence of groups' where its own launch record says, so a job that ends
before its first group starts is named too: each file's path, then its last
30 lines — `--lines N` more or fewer, `--out` or `--err` the one. A file not
written yet — the job still queued — is said so. A run here writes no
scheduler files: its output is in its run's folder, which `log` names. **`jobs
status` names the two files** beside each queue job; a launch record that
does not read names none, its member's line saying why.

**`molbuilder jobs notify <id> off|on`** *(the person, 2026-12-18: "Is that
for a selected job? That's what I need, not a global switch")* — one job's
messages to its channels, switched while it runs: each run's `notify-off`
file ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 3.0a) set, or
taken away, in each of its runs' folders, each said; its events are still recorded
with its runs. A sequence of groups' job holds only the runs its groups have
started, so a group started later takes it when it is said again; a run no
longer on disk is said so, and passed over. The ledger records it (`off` or
`on`).

**`molbuilder jobs forget <id>`** and **`molbuilder jobs clean <before>`** —
a job `jobs status` cannot ask about is never said ended, so its file stays
and every command that reads the list reads it again: a queue job whose
cluster an older molbuilder did not record, a calculation whose record of its
machine is gone, a run here on another host. **The person says it is over**
*(the person, 2026-12-18: "jobs clean time_stamp, with time_stamp meaning all
finished/error record before that is cleaned up"; "your forget is fine for
individual id too")*:

- **`forget <id>`** removes one job's file — shown as `stop` shows it, and
  asked *forget it? [y/N]*;
- **`clean <before>`** removes the file of every job launched before
  `<before>` — a date, `2026-11-01`, or a date and time, `2026-11-01T12:00`,
  this machine's local time — each shown as `forget` shows it, why it is
  taken for over in its words (ended, or not asked), then asked once.

Either reads each job's members first, as `status` does — an ended job's
look writes its runs' ending, so a run never reads *running* for ever
([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2). `--yes`
answers in advance, and with nobody to ask nothing is removed, the question
written in each job's ledger; **a job molbuilder sees still going is never
removed** — `forget`
refuses it, naming `jobs stop`; `clean` keeps it and says so; a file that does
not read is kept and said, its path named. What goes is the address alone:
its runs, their launch records and the calculation's ledger keep its history,
and the ledger records the removal (`forgotten`).

**The Jobs tab is a surface of these verbs too** *(the person, 2026-12-26: "i
think we can allow the tab to manage/cancel the job"; 2026-12-27: "yes, allow
cancelling any of my queue jobs")* — [`web/tabs.md`](?doc=web/tabs.md) § 4a,
its routes [`web/web-api.md`](?doc=web/web-api.md) § 4, *Jobs*:

- **Its list is one entry, `status`'s**: `molbuilder jobs status` prints it
  and the tab's route serves it, as the CLI and the web call one function
  ([`process/conventions.md`](?doc=process/conventions.md) § 3) — each job read
  as the bullets above say, the scheduler asked once for all (*Asked where*),
  however many pages ask, the server being one process. The entry removes an
  ended job's address, once, there, so a job that has ended is shown once, by
  whichever look finds it, the tab's or a terminal's. Beside them, the
  account's other jobs on this machine's scheduler, listed and cancelled as
  [`execution/scheduler.md`](?doc=execution/scheduler.md) § 6a, *The account's
  own jobs*, says.
- **Its acts are these verbs' acts** — `stop`, `notify`, `log`, `forget`;
  `clean` stays the terminal's. **Each act is one entry, which the terminal's
  verb and the tab's route both ask.** It answers whether it takes a job —
  the same check it refuses by — and the list's `acts`, for each job, is
  that answer: a job the list shows ended, its address removed by that read,
  is taken by none, each act's words the ones it refuses a job not on file
  with. Where the verb asks, the entry's show does nothing and writes
  nothing, and the act is done on the *yes*; it writes the act's lines in the
  calculation's ledger as the verb writes them — its question and *yes*
  where it asks one, and what was done — as launch's entry writes its own
  (§ 6.0). A surface collects what was said and prints or serves it, so a
  click and a typed line leave the same lines; what each click does is
  [`web/tabs.md`](?doc=web/tabs.md) § 4a's.
- **Who may**: every route of the tab asks the gate that guards running code
  on this machine ([`ops/access-control.md`](?doc=ops/access-control.md)
  § 2.0).

The address is floor 1's (`molbuilder/joblist.py`); whether the scheduler
lists a job, the account's own jobs, and the cancel are
`molbuilder/scheduler/queue.py`'s; the list and each act's entry are
`molbuilder/job_acts.py`'s, asked by two surfaces, the verbs
(`molbuilder/jobs_cli.py`) and the Jobs tab's routes
([`execution/architecture.md`](?doc=execution/architecture.md) § 2.1).

### 6.1 On a cluster — when a header is written

**Every job prep writes for a machine with a queue gets a header**, every value
in it stated (R-P10). It is withheld in two cases only — a machine with no
queue (`workstation`), or `prep --no-sbatch` — and a job with no header sent to
a queue is refused, each case with its own way back (R-L31,
`submit._no_sbatch`). The header, the two layers it hands off through, the send
line (`sbatch -J <label>/<job> …`) and when there is no header are
[`execution/scheduler.md`](?doc=execution/scheduler.md) § 6a's; what the run script does
with what it is sent is [`execution/running-a-job.md`](?doc=execution/running-a-job.md)
§ 3.

---

## 7. Benchmarking — the verbs, and what a trial ran

Before you commit a long run to a node, you want to know which GPU count, rank
count and cores per rank run *this* calculation fastest on *this* machine. The
benchmark measures it, and it is the job system pointed at a resource grid:
`prep` whose parameters are a set (§ 4.2).

```mermaid
flowchart LR
    D["molbuilder describe<br/>the calculation"]
    P["jobset prep bench &lt;stage&gt;<br/>the machine's record read →<br/>the grid as trial decks in<br/>&lt;NN&gt;_&lt;stage&gt;/bench/"]
    R["jobset launch bench &lt;stage&gt;<br/>one job per shelf<br/>(a named trial alone)"]
    S["jobset summarize bench &lt;stage&gt;<br/>trials → bench/bench-result.json,<br/>and the report: the execution block to copy"]
    PR["jobset prep task --group &lt;N&gt;<br/>reads execution — what you wrote"]
    D --> P --> R --> S --> PR
```

- **The machine's record** (`environment.json`, `molbuilder/environment@3`) is
  written by `jobset probe --write` on that machine — its scheduler and where
  its commands are, its topology resolved to the compute node's real cores and
  GPUs, the queues you can reach — or `--name` for a cluster you prepare for.
  It holds facts only: what was probed, and the activation and preamble that
  machine's `molbuilder.json` declares, copied in. A probe never chooses a
  queue for you ([`configuration.md`](?doc=configuration.md) § 5, M-1;
  [`execution/preparing-for-another-machine.md`](?doc=execution/preparing-for-another-machine.md)).
- **The trials** are the stage's science made measurable: each deck rendered
  from the description with the benchmark's pins laid over it, on a
  `(G, N, c)` grid — GPUs, ranks in all, cores per rank — stated in the job
  request. The pins are
  [`execution/generator.md`](?doc=execution/generator.md) § 4.2's; the grid and its
  folder names § 4.3a's.
- **A trial executes only through `jobset launch bench`** — run inside its
  shelf's job on a queue, alone when named, or run here in the benchmark's one
  walk (§ 6.0, *A benchmark's walk*) — its launch recorded in its own
  `run.json`. A trial is launched once; measuring it again is the state saved
  before the benchmark's prep, restored, and a prep anew (R-L39).
- **`jobset status` on the sweep** lists its trials and its own next step: the
  sweep's launch while a trial is not launched — a shelf its queue refused
  among them, whose trials stay pending for the launch to send
  ([`execution/generator.md`](?doc=execution/generator.md) § 4.3a); *let them finish*
  while one is queued or running; `summarize bench` once every trial's run has
  ended — and only then: a trial whose launch record does not read is said by
  name first, with its way on (R-L21). **`summarize bench` ends with the same
  step while a trial has not ended, winner or not** — one composer,
  `runstatus.sweep_next` *(the person, 2026-12-18: "cli should provide some
  assistence … some cli command that would contineu submission")*. Its
  verdict with no finished, timed trial, kept in `bench-result.json`, says
  only how many trials stand in each state.
- **The winner** is the fastest, by steady-state seconds per SCF iteration,
  of the trials whose state is `finished` and that ran what they were asked
  to run (`bench.result.choose_winner`; the rule is
  [`execution/generator.md`](?doc=execution/generator.md) § 4.3a's). It recommends
  no memory and no time limit: those are the person's to state. **The recorded choice
  is a report, applied by nobody**: its `execution` block is yours to copy into
  `job-request.json`, and the next `prep task` reads what you wrote and nothing
  else. `summarize bench` names that step — and after it, while a trial has
  not ended, the sweep's own (above).

**A trial that ran something else cannot win**: what each trial really ran is
read back from its own output and compared with what it asked for, and a
mismatched trial stays in the record, barred only from winning — the rule and
its reasons are [`execution/generator.md`](?doc=execution/generator.md) § 4.3a's, *The
summary*; the Results panel shows both
([`web/bench-summary.md`](?doc=web/bench-summary.md)).

### 7.1 One analysis, two presentations, nothing in between

**The measurement is composed once and shown twice.** There is no third
implementation and no file between the composer and either reader.

```mermaid
flowchart LR
    A["the trials' own artifacts<br/>(scf-timing.log · monitor.log · util.csv · the deck)"]
    C["summarize.bench_record<br/>= the points, then the verdict,<br/>then how the winner computed"]
    V["sweep_view<br/>+ jobset_status, which reads"]
    R["run_summarize_jobset<br/>+ writes bench-result.json"]
    W["the Results panel<br/>GET /api/bench/summary"]
    T["the terminal<br/>jobset summarize"]
    A --> C
    C --> V --> W
    C --> R --> T
```

**Both readers ask the same composer, `bench_record`** — the winner's mechanism
(`_winner_mechanism`) included — so one sweep has one verdict whichever door
you came through. **They differ after it, only in what they do with the
record**: `sweep_view` adds live per-trial status and returns, opening no saved
file, so the panel recomputes on every request and can show a sweep
mid-flight; `run_summarize_jobset` writes `bench-result.json` and hands back a
report the command line prints — the terminal reading the sweep's status too,
for its next step while a trial has not ended (`jobset_status`,
`runstatus.sweep_next`; § 7).

| reader | how it gets the summary | writes a file? |
|---|---|---|
| the Results panel | `/api/bench/summary?path=<job-set.json>` → `sweep_view` → `bench_record` | **no** |
| the terminal | `jobset summarize bench <stage>` → `run_summarize_jobset` → `bench_record` | **`bench-result.json`**, then prints the report |

**The terminal prints the report; it writes no text file beside it** *(user,
2026-09-04: "that can be simplified by integrating that into the CLI, which
basically prints out instead of writing to a text")*.

**`bench-result.json` is the sweep's archival record** — the trials, their
measured numbers, the machine each ran on, and the verdict — and the one thing
persisted. It is what survives if the trials' artifacts are archived or
deleted. **No code reads it back**: what a run uses is what the person wrote in
`execution` (`prep_inputs.prep_run_inputs`), so nothing carries a verdict into
a launch. That is its normal condition — the record exists to outlive the
artifacts it was computed from *(user, 2026-09-06: archiving a sweep is a
use)*.

---

## 8. What this contract does not own

| fact | its owner |
|---|---|
| a run's states (queued, running, finished, failed), the order of evidence, what *finished* means | [`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2 |
| the run script at run time — counts, time limit, after a failure | [`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 3 |
| a point's and a run of points' states, *not run*, the walk | [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 3, § 4 |
| when molbuilder saves the folder's state, and the note | [`execution/checkpointing.md`](?doc=execution/checkpointing.md) § 9 |
| using the checkpoint, and branching | [`execution/checkpointing.md`](?doc=execution/checkpointing.md) § 5, § 7.1 |
| the request's keys; what a group's members share; a launched stage's request change | [`execution/job-request.md`](?doc=execution/job-request.md) § 3.3, § 5 |
| a record of another version: read by key, its version a note | [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b |
| placement, fit, the header lines and the send line | [`execution/scheduler.md`](?doc=execution/scheduler.md) R6, § 6a |
| nothing goes out unseen; one job at a time | [`execution/submission.md`](?doc=execution/submission.md) S4; § 1, *One job at a time* |
| file formats and schema strings; file and folder names; restart files (`warm-files.toml`) | [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1, § 6.3, § 4.2a |
| the folder tree on disk; one start per run; copy, never link; a run's record files | [`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.1, § 1.6.1, § 1.6.5, § 1.6.3 |
| prep's steps, inside | [`execution/script-preparation.md`](?doc=execution/script-preparation.md) § 3.0 |
| "stated or refused at prep" — the value ladder; the code doors | [`execution/architecture.md`](?doc=execution/architecture.md) § 5.2, § 3.2 |
| the machine record against the ask; `launch.mode` | [`configuration.md`](?doc=configuration.md) § 5, § 4 |
| the benchmark's grid, shelves, pins and winner | [`execution/generator.md`](?doc=execution/generator.md) § 4.3a, § 4.4b |
| a stage's scientific values | [`engines/tuning.md`](?doc=engines/tuning.md) |
| the one worked walk-through | [`execution/worked-example.md`](?doc=execution/worked-example.md) |
| what is built and what is owed | [`plans/plan.md`](?doc=plans/plan.md) |

---

## 9. A developer's map

### 9.1 Prep and launch — one framework, layer by layer

Both verbs are built the same way, and each layer has one role:

- a **surface** collects what the person said and prints the answer;
- **one entry** per verb is what both surfaces call;
- **the work** says which members it acts on;
- **one member planner** per verb plans a member;
- a **run filler** fills that member's run — one run folder, or a run of
  points;
- for a launch, a **submission builder** says how the members are sent,
  asking the member planner for each;
- then the folder is **saved, the plan written, the job sent, the records
  written**.

Underneath, the **doors** answer facts and never write — one door per fact, the
index [`execution/architecture.md`](?doc=execution/architecture.md) § 3.2. Every layer
above the doors decides; nothing is written until the plan is whole, so a
refusal writes nothing but its line in the ledger.

```mermaid
flowchart TB
    subgraph S["surfaces — collect what was said, print the answer"]
        CLI["the terminal<br/>_cli.prep_cmd · submit_cmd · status_cmd"]
        WEB["Task setup<br/>/api/task-setup/prep · /folder · /commands"]
        JOBS["the Jobs tab<br/>/api/jobs/launch"]
    end
    subgraph E["entries — one per verb"]
        PE["prep.prep_task · prep.prep_bench"]
        LE["submit.plan_launch → submit.send_launch"]
    end
    subgraph W["the work — which members"]
        PW["the groups picked, formed again whole<br/>(group.formed_again)"]
        LW["the group or the stage named, or offered<br/>(submit._the_group · ready.TaskState.launch_offer)"]
    end
    subgraph M["the member planner — one per verb"]
        PM["prep.plan_stage<br/>inputs · resolve · place · steps planned"]
        LM["submit._plan_member<br/>_first_launch · _launch_again · a trial's _plan_trial"]
    end
    subgraph F["the run filler — one run folder, or a run of points"]
        F1["one run folder<br/>materialize.prepare_attempt"]
        F2["a run of points<br/>materialize.open_sweep_run"]
        F3["what it takes from other runs — one hand-over<br/>materialize.hand_over (HandOver)"]
    end
    subgraph B["the submission builder — how members are sent"]
        B1["one member, one job<br/>submit._plan_stage"]
        B2["a group's members, one job walking them<br/>submit._plan_group"]
        B3["a run's points, one job walking them<br/>submit._points_walk"]
        B4["a benchmark's trials<br/>submit._plan_shelves · _plan_bench_here"]
    end
    subgraph X["save, write, send, record"]
        SV["checkpoint.save_before"]
        PL["planned.Plan.carry_out"]
        GO["send_launch → submit._go — the one sender · run.json"]
        LG["ledger"]
    end
    subgraph D["the doors — answer, never write (execution/architecture.md § 3.2)"]
        RD["ready · continuation · gather"]
        RU["the run doors<br/>materialize.ever_launched · parse.dirs.run_status"]
        GR["group · naming · ladder"]
        CM["commands<br/>every printed line"]
    end
    CLI --> PE & LE
    WEB --> PE
    JOBS --> LE
    PE --> PW --> PM --> F1 & F2
    LE --> LW --> B1 & B2 & B4
    B1 & B2 & B4 --> LM --> F1 & F2
    F1 & F2 --> F3
    B1 --> B3
    B3 --> F3
    PE --> X
    LE --> X
    PW -.asks.-> D
    PM -.asks.-> D
    LW -.asks.-> D
    LM -.asks.-> D
```

| layer | its role | `prep` | `launch` |
|---|---|---|---|
| surface | collect what was said — the flags, a question's answer — and print the answer; decides nothing | `_cli.prep_cmd`, `POST /api/task-setup/prep` | `_cli.submit_cmd` (`_launch_unit` puts the question), `POST /api/jobs/launch` (its Send is the answer, *From the Jobs tab*) |
| entry | the verb's one function, whichever surface called; owns the save and the record | `prep.prep_task`, `prep.prep_bench` | `submit.plan_launch` → `submit.send_launch` |
| the work | which members: prep, the job request's groups, matched by their members; launch, the jobs prep formed, by the plan's numbers | `prep._prep_groups` (`group.formed_again`; R-P5, R-P6) | `submit._the_group`: the job named or offered, or one stage again |
| member planner | one member — what it is, what it takes, its checks, its run — planned with nothing written | `prep.plan_stage`: inputs, resolved, launch values stated and placed, the steps planned (`prep_calculation`) | `submit._plan_member`: `_first_launch` (from the ready door) or `_launch_again` (from `materialize.newest_launched`); a trial, `_plan_trial` |
| run filler | fill the member's run | `prep_calculation` opens the stage's first run with the stage's own files (`materialize.prepare_attempt`, `open_sweep_run`) | the same openers, then prep's own files back (`_prep_files_back`) and what it takes, each one hand-over (`materialize.hand_over`): a continuation, a gather (`materialize.gather_into`), or the inputs its last run was given (`_carry_the_gather`); a run of points' take-overs and starts (`_points_walk`) |
| submission builder | how the members are sent | — prep sends nothing; every job's header is planned with its members (`prep.walk_header_of`) | `_plan_stage` (a run of points to `_points_walk`), `_plan_group`, `_plan_shelves`, `_plan_bench_here`, `_plan_sequence` |
| save, write, send, record | only once the plan is whole | `checkpoint.save_before`, `Plan.carry_out`, `_record_prepared` | `send_launch`: the folder as planned, the save at a group's first launch, `Plan.carry_out`, `filled` raised on each filled run (`run_plugins.raise_event`; § 6.0, step 4), `_go`, each member's `run.json` |

**One `prep task`, through the layers** — two groups picked:

```mermaid
sequenceDiagram
    participant S as surface (prep_cmd / Prep)
    participant E as prep.prep_task
    participant R as ready (door)
    participant P as prep.plan_stage
    participant F as prep_calculation (filler)
    participant X as checkpoint · Plan · ledger
    S->>S: calculation.open — the calculation, once (prep's checkpoint 1)
    S->>R: task_state(calc) — the groups, each stage's state
    R-->>S: TaskState (prep_offer)
    S->>E: prep_task(calc, "task", groups=…, asked=…)
    E->>E: the groups the job request holds — a changed job's formed again whole
    E->>R: launched_without / held_by_sequence — refused (R-P5, R-P23)
    E->>E: checked — preflight, machine, provenance (3, 4)
    loop every member of every group picked
        E->>P: plan_stage(described, "task", stage, plan=the one plan)
        P->>F: prep_calculation — decks, scripts, run-0, its row
        F-->>P: what it planned
        P-->>E: PrepAnswer (what its first launch takes)
    end
    E->>E: each launched member: the same calculation, or refused (R-P5)
    E->>E: each group of several — the members' shared request, placed, its header
    E->>E: nothing to write? — the groups as written left out
    E->>X: save_before (once) — then carry_out — then the record
    E-->>S: the answers, the saved state, the next line
```

**One `launch task`, through the layers** — a group's first launch:

```mermaid
sequenceDiagram
    participant S as surface (submit_cmd)
    participant E as submit.plan_launch
    participant W as submit._the_group
    participant M as submit._plan_member
    participant R as ready · gather (doors)
    participant B as submission builder
    participant X as send_launch
    S->>S: calculation.open — the calculation, once
    S->>R: task_state — launch_offer (asked which, when several)
    S->>E: plan_launch(calc, mode=…, group=N, …)
    E->>E: _machine_of — the calculation's copy of its machine's record, read once, first
    E->>W: the members — matched by membership, fixed once launched
    E->>B: _plan_group(calc, members, …)
    loop every member
        B->>M: _plan_member — its first launch
        M->>R: first_launch_takes — the run it builds on, or the gather
        R-->>M: what it takes, or the refusal
        M->>M: run-0 emptied, prep's files back, what it takes
        M-->>B: the member
    end
    B->>B: the walk — the header its prep wrote
    B-->>E: the LaunchPlan — one submission
    E-->>S: LaunchPlan — shown, asked once
    S->>X: send_launch(plan, said=…)
    X->>X: the folder as planned (the plan made again) — save — carry_out — `filled` raised on each run — sbatch — run.json each
```

### 9.2 Where each responsibility lives

Every `jobset` module, its floor and its entry points are
[`execution/architecture.md`](?doc=execution/architecture.md) § 2.1's table; the door for
each fact is § 3.2 there. The ones this chapter leans on: `jobset/prep.py`
(the prep entries and the member planner), `jobset/submit.py` (the launch
entry, the submission builders, the one sender), `jobset/ready.py` (the task's
and each group's answer), `jobset/continuation.py` and the pair's gather
part (what a run takes; a transport stage's, `transport/gather.py`),
`jobset/materialize.py` (the run opener and the hand-over),
`jobset/runstatus.py` (`status` and the next step), `jobset/commands.py`
(every printed line), `jobset/group.py` (a group, its
shared request, a sequence's), `joblist.py` (§ 6.0a) and `jobset/ledger.py`
(`jobset-decisions.log`). **To add an engine**, you write one engine seam
([`execution/script-preparation.md`](?doc=execution/script-preparation.md) § 4) and nothing else: the
verbs, the opener, the sender and the status layer pick it up (decision 1).
