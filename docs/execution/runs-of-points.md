# Runs of points — one run, many engine runs

**Role:** contract
**Domain:** execution
**Owns:** the run-of-points rules, stated once — the words, the data and configuration that drive a run of points, its operations, rules, readers and doors: what *ran*, *done*, *failed*, *not run* and *still to run* mean, the run's state, when a point's end sends an event, and the count and the pace.
**Read with:** [`execution/job-system.md`](?doc=execution/job-system.md) § 5.4 (what a stage takes, launching again) and § 6.0 (the launch) · [`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.4a (a folder's record) and § 1.6.1 (one start per run) · [`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2 (a run's states) · [`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.4, § 2.8, § 2.9 (what a run says) · [`execution/architecture.md`](?doc=execution/architecture.md) § 3.3 (the kind table) · [`engines/transport.md`](?doc=engines/transport.md) § 2a.11 and [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) (each kind's own)

> *The user, 2026-10-30*: *"make sure this unification is a framework level, api level work, use config file and
> dir design to drive this, abstraction helps to unify the two, and clear contract and config file/data design
> would allow correct parser processing"*; *"clarify the definition of terms such that we can better design the
> abstraction and data/config support to drive such logic and provide flexibility for extension"*; *"and define
> operations/parsing tasks that is needed for such design, such that the api level can provide unified support"*.

## The short version

Some runs are more than one engine run. A transport stage swept over the frames of a cited set and a list of
voltages runs TranSIESTA once per frame and voltage; a SIESTA vibration runs SIESTA once to relax, once for the
force constants and once for each optical frame. Each is still **one run**: one launch, one job, one folder
`run-<n>/`, one state, one report. Its engine runs are its **points**, each in a folder of its own below the run.

- **The words** (§ 1) each have one sense; **the data** (§ 2) is four declarations — the kind table's record, the
  kind's declaration, the run's index, the folders' records — so nothing in the shared code names a kind.
- **The operations** (§ 3) are eighteen, each done by one door; **the rules** (§ 4) are asked on both sides — the
  job, which has no molbuilder installed, and this machine — by the same pieces.
- A point the walk never started is **not run**, never *failed* (§ 4.5). The walk runs a point only while every
  point it needs, up its chain, **ran** (§ 4.3). The run is **finished** when every point is done (a vibration) or
  every point ran (a transport stage), a point left out counting as either (§ 4.4).
- A kind may **pick** which of its planned points run, and when: before each, its pick names the next; naming none
  ends them, those never picked **left out** (§ 1.2, *The kind's pick* — a vibration's Raman calls by the stage's
  weights).
- **The walk starts no point the time its job has left cannot hold** at its phase's pace: before every point, one
  report step asks; where it cannot, the walk ends there, before its time limit, the points not started **not run**
  and the run's `finish` said (§ 4.8).
- A point's end sends the run's `finish`, a `milestone` or a `part_failed`, or nothing (§ 4.6); the count and the
  pace are one rule (§ 4.7).

| you want | read |
|---|---|
| the idea, on one example | *In one example* |
| the words and the rules | § 1, § 4 |
| how it is driven by data, and how it runs | § 2, § 3 |
| developer reference: readers, doors, adding a kind | § 5, § 6, § 7 |

## In one example

A device run of a junction cited with 2 frames, at 0 V and 0.2 V: four points, one job (`T` the calculation's
label, its device stage `04_device`).

| step | what happens | what it writes | op. (§ 3) |
|---|---|---|---|
| **prep** | writes each point's deck and run script, and opens the run | the prepared folders `04_device/f000/v0/`, `f000/v0.2/`, `f001/v0/`, `f001/v0.2/`; the run `04_device/run-0/`, a folder for each point | 1 |
| **launch** | plans the walk: two rounds, 0 V then 0.2 V; each 0.2 V point starts from its frame's 0 V point | the index `run-0/T_04_device.points.json`, four points; the walk `launch/T_04_device-sweep.run.sh` | 2, 5, 7 |
| **the walk** | runs `f000/v0` and `f001/v0` from what the run gathered; then `f000/v0.2` and `f001/v0.2`, each from its frame's 0 V `.TSDE`, copied just before it runs | each point's output in its folder; its start, end and exit in the index | 8, 9, 10 |
| **the events** | where the description asks for reports: `start` as the first point starts; `milestone` as the 0 V round ends; `finish`, with the run's state, once no point is left | `run-0/notified.json` | 9, 10 |
| **status** | say `f001/v0.2` exited 1: the run *failed*, naming it, *frame 2 of 2 · 0.2 V*, and why; its count *3 of 4 points done, 1 failed (2 frames × 2 voltages)*; its next step, a launch again | nothing | 12 – 16 |
| **launch again** | warm: opens `run-1/`, takes over the three points done in `run-0` — copied whole, each naming the point that computed it — and walks `f001/v0.2` again, from the `.TSDE` of `f001/v0` taken over | `run-1/` and its own index | 2, 3, 5 |

The 0 V milestone reads *0 V -- frame 1 of 2: converged in 41 NEGF iterations; frame 2 of 2:
converged in 38 NEGF iterations*.

---

## 1. The words

The project's word index is [`README.md`](?doc=README.md), *Words this repository uses in a specific way*; science
terms are in [`science/overview.md`](?doc=science/overview.md) § 8. The words below are this chapter's own.

Every word below is used in one sense only, in this chapter, in the data keys (§ 2) and in the doors' names (§ 6).
The kinds' own words map onto them in the last two columns.

### 1.1 The run and its points

Where each of these lies on disk, and the one door that names each, is § 2.4.

| word | what it is | a transport stage | a SIESTA vibration |
|---|---|---|---|
| **run of points** | a run — one launch of a stage, `run-<n>/` — whose work is several engine runs, each in a folder of its own below the run; walked by one job, it reports as one run, and its state is its points' | a device or transmission run over frames × voltages | the stage's one run |
| **point** | one engine run of a run of points: a folder below the run that is a run folder of its own — its deck, run script, monitor, output, session log and conclusion — named by its path below the run, its **folder** (`rel`) | `f001/v0.2` | `relax`, `fc`, `optical/f003` |
| **unit** | what the kind calls one point in a person's words | *point* | *call* |
| **listing order** | the order the run's points are listed in everywhere — `status`, the index, the Results ladder, the first point short of done | frames outer, each frame's voltages in the description's order | `relax`, `fc`, then the optical frames in the order they were planned |
| **prepared point** | a point whose deck prep writes, in its **prepared folder** below the stage | every point: `04_device/f001/v0.2/` | `relax`, `fc`: `01_freq/relax/`, `01_freq/fc/` |
| **planned point** | a point the run's own job adds while the run goes, by the after-step of its **planner** (§ 1.2), in a **container** below the run; its deck is its container's prepared folder's, copied from the run's own copy in the container | — | each optical frame, planned by `fc`, in `optical/`, its deck `01_freq/optical/`'s |
| **container** | a folder below the run that holds planned points — a container folder ([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.4a), opened with the run, holding the run's own copy of its points' prepared files, from which each is filled — and the job's programs its points run, one copy (§ 1.2, *What a planned point's folder holds*) | — | `optical/` |
| **phase** | what work a point does — one kind of deck. Points of one phase cost alike, so a pace and a count are a phase's. (A run's phase, not a part of an engine's output, [`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.8) | the stage: every point one phase | `relax`, `fc`, `optical` |
| **round** | the points walked together and reported together: every point of a round runs before the next round's, and the last of a round to end says the round's outcome | one voltage at every frame | one phase |

### 1.2 How a point runs

| word | what it is | a transport stage | a SIESTA vibration |
|---|---|---|---|
| **start** | what a point starts from: another point of the run — its **source** — and the files it takes from it; one run's hand-over (`materialize.HandOver`; § 3, op. 5) — not the page's hand-over to Task setup — recorded in `.continued-from` (below) | the closest earlier voltage in its frame, its `.TSDE`; a frame's first voltage none (its gathered seed) | `fc` from `relax`'s `.DM`; an optical frame from `fc`'s `.DM`; `relax` none |
| **need** | a point that must have **ran** (§ 1.3) before this one runs: its start's source, and any whose result it reads. Up the chain, a need that ended without running ends what builds on it | its start's source | `fc` needs `relax`; an optical frame needs `fc` |
| **taken over** | a point **done** in the stage's newest launched run, copied whole into the new run by a warm launch and not run again — its one record its index entry's `taken_from`, the point that computed it (one hop, § 2.3); or one carried from another stage, or taken from a finished calculation a reuse names (below) | `f000/v0`, done in `run-0`, copied whole into `run-1` | the first stage's `relax` call, taken over by a displacement sweep's later stage |
| **relaunch** | what a launch again does with a point short of done: **again**, from its start, or **continue**, from its own last state (below) | again | `relax` continue, from its last geometry; `fc` continue, from the whole atoms the runs before it finished, its first atom written by launch ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6); the optical frames again |
| `wall` | **one** — the run's points share the stage's one time limit, counted from the run's start; **each** — every point is told the card's time limit, the job's time limit their sum ([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 3.6) | each | one |
| **the walk** | the job's script that runs the run's points round by round, `launch/<stem>-sweep.run.sh`: a **walk step** for each prepared point it runs, a **loop step** for each container — the planned points there, as its kind's pick names them, before each (*The kind's pick*, below) | | the optical calls its pick names, by the stage's `raman-order` weights ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3) |
| **the kind's steps** | the kind's own work in the job around a point's engine, verbs of the job's bundle: **before**, **after** and, where the kind picks, **pick** (below) | none | `plan` (before), `record` (after), `pick` (before each optical call, in `optical/`) — § 8 |
| **report steps** | the two steps around every point's engine — `point started`, `point ended` — which stamp the index, run the kind's steps in their place, and say the run's events; and the **time check** before every point the walk starts, `point fits` (§ 4.8) | | |

- **A start's record**, `.continued-from`: a prepared point's is written by launch, a planned point's by its
  planner's step as it opens the point (by launch, when it opens it again). The files are copied by the walk just
  before the point runs. A point with no start begins from what its run gathered, or from what prep wrote. A point
  **continued** from its own last run (§ 3, op. 4) has one too, naming that run's point — said *continued from*.
  **A point taken over has none**: where it came from is its index entry's `taken_from`, the one record (§ 2.3).
- **Relaunch**: **again** — from its start, as the first walk ran it; **continue** — from its own last state,
  its job's restart files handed over from its last run's folder, and, where its kind says it goes on, that place
  written by launch into its deck (`continues_at`, § 2.2). A point its last run left none of those files, or one
  its kind says cannot go on from what it left (`continues_at`), is walked from its start, as *again*: one
  question, `continuation.warm_left`, asked by the walk and the run's record; the words ask its two parts — the
  files and the kind's answer — to say each (`continuation.resumed_in`).
- **The kind's steps**: *before* writes what the engine reads; *after* records what the point came to — and, for a
  planner, plans its points; the *pick* names the next of a container's points (below). None
  writes the run's result: that is its plugins' ([`execution/monitor-plugins.md`](?doc=execution/monitor-plugins.md)).
- **The next point.** A container's planned points run as its kind's pick names them, one at a time, in a file in
  the container's folder, `next-point` (`runfiles.NEXT_POINT_FILE`; *The kind's pick*, below): a kind that plans
  points into a container picks them. **The shell decides nothing**: it reads one name.
- **The time check**, before every point the walk starts — a walk step's prepared point, and each point a pick
  names once it is named: the walk runs the **fits script** prep writes beside every point's run script, every
  kind's, by the one renderer of the finish and pick scripts (`<label>_<NN>_<stage>.fits.sh`, its catalogue row;
  one copy in a container, as the pick script), its report step `point fits <the point's folder>`. It answers
  whether the time the job has left holds the point (§ 4.8): exit 0, and the point starts; any other, and the walk
  starts no further point and goes to its end. The shell reads its exit and decides nothing.
- **A point carried**: for a stage that **continues from** another, a point its kind carries, done in that
  stage's run, is taken over with each file named for the stage it now lies in.
- **A planner carried plans again.** What a planner planned in another stage's run belongs to that run's
  computation and is never carried, so a planner taken over from another stage's run plans this stage's points
  again: the walk runs its step after the engine alone — no engine — in its folder, before its container's loop
  step, from the **plan script** prep writes beside every point's run script as it writes the finish script
  (`<label>_<NN>_<stage>.plan.sh`), its report step `point planned`: the kind's after-step on the point as
  computed, told a clean exit, its failure the point's `step_error` and the run's end; where it plans nothing left
  to run, the run's end (a SIESTA vibration's *Refine Raman* stage, [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md)
  § 3). The first pick after it, its next-point written, is the walk begun (*The kind's pick*, rule 3). **So does a planner
  taken over from the stage's own run that took it over too** (its entry's `taken_from`) **and lists no point it
  planned** (`runpoints.taken_over_unplanned`, which `stage_rows` asks too): that run's planning never ran — its job stopped before it — or failed, and a launch again
  plans this stage's points from it, said *«planner» taken over, planning this stage's «unit»s again*.

#### 1.2a The kind's pick

*(the person, 2026-12-19: "the weight is assigned to a mode by the user, and if this is an unfinished mode in the
current running, it will participate in the next round of weight-based selection"; "consolidate, and check again
for logic, practical and framework level design"; [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md)
§ 3)*

A kind **picks** where its kind table's `steps` name the moment **`pick`** — a verb of its bundle, the one answer
to *this kind picks*; its record's **`queue`** part (§ 2.1) is the rule the pick runs, composed on the job and on
this machine alike (rule 4). Its
containers are planned as every container is and walked by its pick — the one way a container is walked *(the
person, 2026-12-19: no name order kept for a kind that does not pick: none plans into a container)*. These rules
are this design's one home; [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3.2 points here.

1. **The planner plans every point** (op. 11): the pick chooses which of them run, and when.
2. **The pick is made on the job, before each point.** Prep writes a **pick script** beside every point's run
   script, as it writes the plan script and the finish script (`<label>_<NN>_<stage>.pick.sh`, its catalogue
   row; rendered by `runwrap.render_step_alone`, its report step `point pick`); the launch copies it, with the
   finish script and the bundles prep wrote beside them, into the run's container; **the loop step runs it there
   each time round, before it reads `next-point`**. What the pick reads — a file the person changes while the run
   goes — so counts from the very next point, the first of a walk included. Launch writes no first pick; the
   after-step writes none. A job an older molbuilder prepared is refused at launch
   ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b).
3. **The pick names the first turn of what is to come** (rule 4) **and writes `next-point`**: a planned point's
   name, and the loop step runs it; nothing, and the loop
   step ends — no name order, no fallback. It stamps the point it names (`picked`, on its index entry) and
   never names a point so stamped: a point is picked at most once a run. The first pick's `next-point` is the
   walk begun, the mark a requeued job reads (§ 3, *the walk starts once*). The point it names is then asked the
   time check, as every point a walk starts is (§ 4.8).
4. **What is to come: each point's place** (the field `turn`) — 0 the point the pick would name next, 1 the one
   after, and so on; none for a point the pick would not run, one it has named already, or one ended. **A point's
   state says what happened to it** in the run (§ 1.3), **its place what is to come**: two answers, never one word
   for both. **What is to come is never stored: it is composed from the stage's files as they are now, wherever
   it is said** *(the person, 2026-12-30: "yes, make the message read the file each time. but i don't want this to
   be a patch")* — by the kind table's record's **`queue`** part (§ 2.1), the kind's composer, given the run's
   rows, the index's facts and the stage's folder. `runpoints.with_queue` lays its turns on the rows, with what
   the kind says beside each (a vibration: its mode's weight and where it comes from), so the shared code reads
   them without naming a kind: what is left to run (§ 4.7) and the kind's count. Neither the turns nor those
   words are written into the index (§ 2.3); what the pick decided is (`picked`, rules 3 and 9; `facts.next`,
   § 2.3).
   - **On the job, for the run it is in**: one door, `runpoints.rows_and_queue(index, run_dir)` →
     `(rows, queue)` — the rows `rows_of` judges, with what is to come laid on them, composed by the `queue` part
     the index names (§ 2.3), resolved
     beside the job (`runpoints.part`), at that moment, and that queue; for a kind that does not pick, its rows
     as they are and no queue. **Every reader of a turn on the job asks it**: the pick, which names its first
     turn (rule 3); the monitor's count — a member's line and every event's — the pace and the time-limit
     warning ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.8).
   - **On this machine, for the stage's newest run alone**: while its walk goes, as the walk will go on; once its
     walk has ended, as a launch again would walk it (rule 10) — the record's `queue` part resolved here
     (`jobset.points.record_part`, over `kind_table.part`). An older run's rows carry no turn: they read as it ended. `continuation.points_state`
     asks it — the one reader that knows whether the walk has ended and which run is the stage's newest — before
     each count it makes: while the walk goes, over the rows `point_rows` gives; once it has ended, after
     `never_reached`; the rows it returns carry the turns.
5. **Left out.** At the run's end after an empty pick — on the job (rule 6), or the end alone a launch runs
   (rule 10) — every point of the container **never picked** and not ended is stamped **left out** (`left_out`,
   with the kind's reason — a vibration's *its mode is off*): it did not run, by the kind's choice — never *not
   run*, never short of done. A point picked and not ended is *not run*; so is every point not ended of a walk
   ended otherwise — the time limit, the scheduler's or the walk's own before it (§ 4.8), a stop, a pick that
   failed (§ 4.5) — and the run's words name the first short of done in listing order (§ 4.4), which may be one
   the pick would not have run. **How the last pick ended** is the index's top-level **`pick_ended`** (§ 2.3,
   beside `finish`): `empty`, with the kind's reason for what it leaves out, or `failed`, with why — written by
   the pick, or by a launch whose own pick found nothing (`empty`, with the reason the record's `queue` part
   gives with its empty answer, rule 10). The run's end reads it, so the shared close names no kind.
6. **The run's end runs once**: at the end of the point that leaves no point still to run (§ 4.6) — a point left
   out has ended; at the time check that ends the walk (§ 4.8); else at the loop step's end, where the walk runs
   the finish script in the container — `point finish`, as op. 17 runs it alone: the index closed (rule 5's stamps
   included) and stamped `finish`, the run's `finish` sent, the event `ended` raised — unless the index already holds a
   `finish`.
7. **The run's state**: finished when every point is done or left out (§ 4.4).
8. **A pick that fails** — its report step `point pick` — records `pick_ended: failed` and why, says it in the
   walk's log and exits non-zero; the loop step ends and the run's end runs (rule 6), stamping each point not
   ended *not run*, *the pick failed: …* (`runpoints.close`): the run is failed, its first point short of done
   named. `point finish` joins `point ended` as a writer of § 2.3's `not_run`, `left_out` and `finish`. A point
   the pick names that the time left cannot hold ends the walk at the time check, which runs the run's end itself
   (§ 4.8); the loop's `point finish` then finds it ran.
9. **Who reads what the job decided.** A picking container's `left_out`, `not_run` reasons and `picked` stamps
   are the index's alone (§ 2.3: never a second record of what a point computed — its folder says that — but the
   job's decisions about a point are the index's): **on the job** by `runpoints.rows_of`, whose `ended`, `state`
   and `done` `close`, `run_state` and `still_to_run` read — a point left out has ended, and is not still to run;
   **on this machine** by the readers § 2.3 names. Of what is to come the index holds none (rule 4). **_Left
   out_ is a run's state word** wherever one is checked or
   shown: `parse/dirs/job.py`'s `RUN_STATES` and `FINAL_STATES`, `_run_ending.ENDED_WORDS`, a run's states in
   [`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2, and the pages' state maps
   (`trajectory/core.js` `_badgeKind`, `state-chip.js`). `runpoints.tally` counts taken over, failed, not run and
   not done — a point left out in none of them, as a done one is; the kind counts its points left out from its
   rows.
10. **A launch again** takes the done points over and opens the rest again, left-out points among them (op. 2,
    op. 6). It asks the same pick, **dry, on this machine, as the next walk will see the run** — the done points
    taken over, none picked yet — through the record's `queue` part (rule 4): something to pick, and the loop step is
    walked, the job's pick deciding each point; nothing to pick and no other point to walk, and **no point runs**:
    **refused where the run is finished** — naming `--cold` where every point is done, as op. 17 does; in the
    kind's words of why nothing is left where some point is left out (a SIESTA vibration's *no mode on is left to
    run: raise a weight in `<NN>_<stage>/raman-order`*, [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md)
    § 3.1, item 4) — **else** the new run takes the done points over and opens the rest again, as above, and its
    walk's one step is **the run's end alone** (`point finish`, op. 17's), in the container as rule 6 runs it, the
    launch writing `pick_ended: empty` — so the end stamps rule 5's *left out* on every point not done: a run whose
    call failed, its mode then set off, ends finished. For a picking kind op. 17's end alone always runs in the
    container. The next step asks the same dry pick ([`execution/job-system.md`](?doc=execution/job-system.md),
    *The next step*).

#### 1.2b What a planned point's folder holds

*(the person, 2026-12-19: "why the program files, if identical, not able to share across calculation folder? isn't
it just the data that is different?")*

| what | where it lies | why there, and whose |
|---|---|---|
| its coordinates, its start's record, its folder's record | the point's own folder | its planner writes them for it |
| its deck and its run script | the point's own folder | copied in (the travelling rows, below) |
| the calculation's shared package (SIESTA's pseudopotentials) | the point's own folder | its engine reads it only from the folder it runs in |
| the job's programs — the monitor's bundle and the kind's — and the scripts that run in the container (the finish and pick scripts) | **one copy, in the container**, the run's own (§ 1.1), which every planned point in it uses | the run's |
| the plan script | beside the planner's run script | its planner's |

Nothing else lies in a planned point's folder.

- **One folder names the programs.** The run script names the folder its programs are in once, `_mb_programs`
  ([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 1, step 7): for a planned point it is `..`,
  its container. Every start of a program goes through it — so a program missing or not loading stops the point
  before its engine, the words saying where it looked; the words of a step that failed name its program by its
  file name alone.
- **The travelling rows.** The catalogue marks the travelling rows a planned point gets (`runfiles`, a column of
  its rows); `runfiles.beside_the_deck(…, planned=True)` is the one list of them — the marked rows alone, the
  bundle of its kind's steps not appended — read by the planner's step as it opens a point (op. 11) and by a launch as it opens
  one again (op. 6, `materialize.bring_files` told that list, never prep's `Job.beside_deck`); op. 17's end alone
  copies nothing into a planned point (§ 1.2a, rule 10).
- **Real copies.** [`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.6.5 holds: every file is
  a real copy — the container lies in the run and travels with it, a path inside the run, never a link — and
  nothing writes a program. A prepared point — `relax`, `fc`, a transport point — keeps its copies.
- *Why*: the programs are the same in every point and about 1 MB in each folder; a run planning every mode of 300
  plans 601 points.

### 1.3 How a point and the run are judged

**A point that stopped runs again** *(the person, 2027-01-01: "for whatever
reason if a run of a point in the series stops, the safest way is to allow it to
run again in the continued execution, or it should not be cited because fail
reasons can be different")*: a point short of done, whatever stopped it, is never
taken over — a warm launch takes over only the points done (§ 1.1, *taken over*)
and runs the rest again, warm where the person launches warm — from what its
last run left, as its kind's row says, so it may finish quickly; the start is the
person's choice *(2027-01-01: "it can start warm as the user choose it and it may
quickly finish - that's user's choice and it is allowed")* — and a vibration's
result cites a call's spectrum only where the call is done
([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8). A force-constant call continued over
runs is that call run again, from the whole atoms its runs finished
([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6).

| word | what it is |
|---|---|
| **ran** | the point's run finished: its engine exited 0 and its own steps succeeded — converged or not. A point taken over ran, unless its kind's step run on it again here failed (§ 4.1) |
| **done** | it ran, its verdict says converged where its verdict counts, and it holds what it must — its products, each with the words its absence is said in |
| **failed** | it ran and ended with an error: its engine exited non-zero, or its own step failed |
| **not run** | its job ended and the walk never started it — no start of its own in its folder (its session log), whatever its job came to — its reason beside it (§ 4.5). Never *failed*: it did not run *(the user, 2026-10-30: "definitely not 'failed'")* |
| **not done** | it ran to its end, and is not done: not converged where that counts, or a file it must leave missing |
| **short of done** | any point not *done* — it failed, is not run, or ran and is not done — what the run's state names the first of (§ 4.4) |
| **queued** | launched and not started yet: its job waits in the queue, or the walk has not reached it; *pending* before any launch |
| **left out** | its kind's pick never chose it, and its run ended on a pick that found nothing — its reason beside it (§ 1.2, *The kind's pick*, rule 5). Never *not run*, never short of done: it did not run, by the kind's choice |
| **ended** | it ran or failed, it was taken over, it is not run, or it is left out |
| **not ended** | not ended yet — pending, queued or running, its result still to come: the one word (`runpoints.NOT_ENDED`) a reader says such a point by beside the ended ones — a transport record's pending points, the Raman view's side with no result ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2) |
| **still to run** | not ended, and every need up its chain that has ended ran (§ 4.3) |
| **the run finished** | by the kind's rule — **done**: every point done (a vibration's: its result is built from them all); **ran**: every point ran, converged or not (a transport stage's: the converged column says the rest) — a point left out counting as either. Otherwise failed, naming the first point short of done |

Every printed line says a point by its own word, as the count does (§ 1.4): a failed part's and a failed run's
words name the point's state — *mode 7 (4271 cm⁻¹), +δQ: failed -- exit 1*, *…: not run -- …*, *…: not done --
finished, not converged (SCF NO)*, each word composed by one function (`runpoints.state_word`, asked by
`runpoints.not_done_words`, a transport round's words and `status`'s point rows) — and count the wider set *short of
done*, *9 of 121 calls short of done*, or *not done* where every one of them ran to its end (`run_state`, § 4.4); the
run script's line after a point's failure says *this point failed: a launch again …*
([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 3.5). A reuse, which judges another calculation's results by
the done door alone, says the wider word and the door's reason — *… is short of done -- stopped before its end*
([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 1).

```mermaid
stateDiagram-v2
    direction LR
    state "taken over" as TakenOver
    state "not done" as NotDone
    state "not run" as NotRun
    state "left out" as LeftOut
    [*] --> Queued: launched (pending before)
    [*] --> TakenOver: done in the newest run, copied whole (warm)
    Queued --> Started: point started
    Queued --> NotRun: the walk ended without starting it
    Queued --> LeftOut: the run ended on a pick that never chose it
    Started --> Failed: its engine exited non-zero, or its own step failed
    Started --> Ran: its engine exited 0, its own steps succeeded
    TakenOver --> Ran
    Ran --> Done: converged where it counts, holds what it must
    Ran --> NotDone: not converged where it counts, or a file missing
```

| | a transport stage | a SIESTA vibration |
|---|---|---|
| what a point must hold | the device: `.TS.HSX`, `.TSDE`; the transmission: `.TBT.nc` (or `.TBT_UP.nc` and `.TBT_DN.nc`); and `shared/` with its record where the point shares energies with a finished point | `relax`: nothing; `fc`: `.FC`; an optical frame: `.EPSIMG` |
| whose verdict counts | every point's | `fc`'s and an optical frame's; never the relaxation's — it is done finished, converged or not |

### 1.4 How the run speaks

| word | what it is | a transport stage | a SIESTA vibration |
|---|---|---|---|
| **the index** | the run's one record of its points as the job sees them, at the run's root (§ 2.3) | | |
| **count** | the run's progress, in the kind's words; beside the points done, how many were *taken over*, and how many *failed*, are *not run* and ran but are *not done* — and, the kind's own, *left out* — each said where there are any *(the user, 2026-10-29)*; where its kind picks, what is to come | *7 of 12 points done, 3 taken over, 1 failed, 2 not run, 1 not done (3 frames × 4 voltages)* | *relax taken over · fc taken over · optical 7 of 11 done (4 taken over, 2 failed)* |
| **outcome** | what a point came to, in its kind's words, written by its after-step; a **round's outcome** is the kind's words over the round's points | the round's: each frame's NEGF iterations, or its G/G₀ at E_F and the frames' average | the relaxation's moves and largest force; the force constants' modes, stationarity and the frames planned |
| **events** | `start`, `milestone`, `part_failed`, `finish` — when each is sent is § 4.6; what each says is [`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.9 | | |

---

## 2. The data — what drives it

A run of points is declared per **kind on its engine** — a SIESTA vibration, a SIESTA transport stage — the kind
table's `run_of_points(kind, engine)` (`kind_table.run_of_points`). Four declarations, each with one door; nothing
in the shared code names a kind, a phase or a file of one.

| declaration | holds | its door |
|---|---|---|
| the kind table's record of the kind's run of points on its engine (configuration, § 2.1) | what never changes for the kind on its engine: its unit, when its run is finished, its time limit, its words, the composer of what is to come where it picks, its steps, its declaration | `kind_table` (`run_of_points`) |
| the kind's declaration (code, floor 4, § 2.2) | what the kind's points are: which, what each must hold, where each starts, what a relaunch does, its containers | `jobset.points` (`points_of`) |
| the run's index (data, § 2.3) | the run's points as the job sees them — each self-describing, so the job judges every point with no molbuilder installed | `runpoints` (`read_index`) |
| the folders' records (§ 2.4) | which folder is the run, a point, a container | `calcdirs.where` |

### 2.1 The kind table — what a kind's run of points is, on its engine

```toml
[transport.on.siesta.points]
declaration = "molbuilder.transport.points:POINTS"
unit        = "point"
finished    = "ran"
wall        = "each"
count       = "molbuilder.transport.run_words:count_words"
outcome     = "molbuilder.transport.run_words:round_outcome"

[vibration.on.siesta.points]
declaration = "molbuilder.spectra.vibration_points:POINTS"
unit        = "call"
finished    = "done"
wall        = "one"
count       = "molbuilder.siesta.vibration_phases:count_words"
outcome     = "molbuilder.runpoints:outcomes"
queue       = "molbuilder.siesta.vibration_phases:queue_of"
steps       = { before = "plan", after = "record", pick = "pick" }
```

| key | what it says | read by |
|---|---|---|
| `declaration` | the kind's declaration (§ 2.2), a part of floor 4 | every floor-4 door below |
| `unit` | the unit (§ 1.1) | prep's words, launch's words and refusals; copied into the index |
| `finished` | `done` or `ran` (§ 1.3) | `status`; copied into the index |
| `wall` | `one` or `each` (§ 1.2) | prep (the header's time limit), the walk (the run's start stated once) |
| `count` | the count's words, a part of floor 1 that travels beside the job | `status`, the monitor, the events; copied into the index |
| `outcome` | a round's outcome, a part of floor 1 that travels | the events; copied into the index |
| `queue` | what is to come in a picking kind's containers (§ 1.2, *The kind's pick*, rule 4), `(rows, facts, stage_dir) -> runpoints.Queue`: the points its pick would run, in order, the kind's reason for one it leaves out, its words when none is left, and what it says beside each — from the run's rows, the index's facts and the stage's files as they are now; a part of floor 1 that travels; named where `steps` names `pick`, none for a kind that does not pick — a `queue` without `pick` refused | what is to come wherever it is said (§ 1.2, rules 4 and 10; `to_come`, § 2.2); copied into the index |
| `steps` | the kind's steps, verbs of the job's bundle (`Job.finish`) — each one of the steps its bundle's module runs (its row's verbs, `runwrap.verbs` — not `loads`, the run script's question before the engine), or prep refuses it, naming the steps there are; absent where the kind does no work between points. `pick` makes the kind one that picks (§ 1.2, *The kind's pick*), and is refused without a `queue` | prep renders them into each point's run script, and `pick` into a pick script beside it |

A kind on its engine without the table runs each stage once. The door refuses a key it does not know, a value outside its words
and a part not named `module:NAME`, naming the file and the key. A part is resolved where it is asked
([`execution/architecture.md`](?doc=execution/architecture.md) § 3.3), and a part that does not resolve is refused there,
naming it: on this machine by `kind_table.part` — a task's record's part by `jobset.points.record_part`; beside the
job by `runpoints.part`, among the modules that travel beside it — the module's last name, as the bundle holds it
(`runwrap.members`); a part's module that states another name there (`TRAVELS_AS`) is refused when the bundle is
gathered, naming the record.

### 2.2 The declaration — what a kind's points are

`jobset.points.PointsOf`, one per kind on its engine, named by the record's `declaration`. Each part answers one question; the
shared code asks it and nothing else.

| part | answers | transport | SIESTA vibration |
|---|---|---|---|
| `rung_points(calc, stage, read=None)` | the prepared points, in the listing order — `()` for a stage that runs once | a frame of the cited set × a voltage, where either varies: a prepared stage's as its job lists them (`Job.point_folders`), one not prepared the description's (`transport.stages.described_points`) | `relax` and `fc`, as the stage's job lists its phases (`Job.phases`) |
| `described(calc, stage, read=None)` | the points the description gives the stage now, where they can differ from the prepared ones — what *Changed since prepared* compares (`prepared_with.values_of`); `None`: the prepared ones | the description's frames and voltages (`transport.stages.described_points`) | `None` — its calls come from its job's phases |
| `runs_points(calc, stage)` | whether the stage runs as a run of points, asked before any prep as after: the run card's words about its time limit are read while the time limit is typed (§ 1.2); `None`, for a kind whose stages' points say so, asks `rung_points` | not stated: the points it has | yes, every stage |
| `points_in(calc, stage, run)` — the opened calculation whole, as `rung_points` takes it | the points a run holds, each with its folder | the prepared points whose folders the run holds | the index's points; before the launch wrote one, the prepared points of the plan the calculation holds |
| `entry(calc, stage, point, deck)` | the kind's part of the point's index entry: its words, phase, round and facts — `deck` the path of the deck prep wrote for it | its words, the stage, its voltage, `{frame, frame_words, volts, bias_v, window}` | its words, its phase twice, `{name, mode, side, frequency_cm1, dq_amu12_ang}` |
| `point_of(entry)` | the point an index entry is | a frame and a voltage | a call |
| `must_hold(calc, stage, point, folder, deck=None)` | what the point must hold to be done, each with the words its absence is said in — `deck` a prepared deck's path where no run holds the point's deck yet | the stage's products; `shared/` where its deck shares | its phase's products |
| `verdict_counts(point)` | whether its verdict counts toward done | yes | its phase's |
| `start_of(calc, stage, point, points)` | its start — source and files — and its needs, among the run's points | the closest earlier voltage in its frame, the stage's `along` files; the transmission none | its phase's seed and needs (`PHASES`) |
| `relaunch_of(point)` | `again` or `continue` | again | its phase's (`PhaseRule.relaunch`) |
| `continues_at(calc, stage, point, last)` | where a point continued from its own last run goes on, or that it cannot go on from what it left, and why (below) | none | an `fc` call: the next free atom (below); the `relax` call none |
| `parts_of(folder)` | the runs a point's steps are read across, in order, each with the steps of its output it gives and that output — a point read in its own run, its folder alone | its folder alone | an `fc` call continued over runs: its parts (below); every other call, its folder alone |
| `containers(calc, stage)` | each container: its point (its folder and prepared folder), its planner, the inputs its planning writes into each planned point (its kind picks its points, § 1.2) | none | `optical/`, planned by `fc`, each frame's `coordinates.fdf` |
| `to_come(calc, stage, *, source=None)` (`source`, what its caller holds of the run it takes from) | what a stage will run before its run plans its points — not launched yet, or launched taking its planners over and not planned yet — where its kind knows them then — rows as the record's `queue` part reads them (§ 2.1), each with its turn; `[]` otherwise. What its caller already read of the run it takes from is handed in and never read again — used only where it is of the run the kind's rule names, as `stage_rows` uses a `reading=`; otherwise, or nothing handed, it reads (§ 6) | none | a *Refine Raman* stage's optical calls, from the force constants it takes over — a run launched cold takes none, its calls coming with its own |
| `run_facts(calc, stage, *, carried, deck)` | the kind's facts about the run, for its index — `carried`, those of the run whose planner this launch took over; `deck`, a prepared point's deck's path | what its points compute, the leads' pair, the spin, the frames' weights | the phases it walks; the selection, carried; the stage's own `vibration` block, read off its prepared force-constant deck, which a planner carried plans by (`vibration`; [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 4, item 2) |
| `one_point()` | the one point a run of a stage is when the stage runs once — what `point_of` answers for the run of a stage whose folder opens its calculation's report at a point ([`execution/architecture.md`](?doc=execution/architecture.md) § 3.2) | at 0 V and no frame (`Point()`) | none |
| `carried(calc, stage, point)` | whether `stage`, continuing from another (below), takes `point` over from that stage's run rather than computing it — as its prep recorded it (`Job.carried`) | no point | the `relax` call for every later stage, and the `fc` call for a *Refine Raman* stage (`vibration_phases.carried_phases`; [`engines/vibration.md`](?doc=engines/vibration.md) § 5.9; [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 4, item 2) |

- **`continues_at(calc, stage, point, last)`** — `last` is that run's point folder. It answers where a point
  continued from its own last run goes on: the line launch writes into the point's deck, with its comment, and how
  far it got, in one set of words — launch's line, the walk's, and after *continue from it* in `status` and prep
  (`continuation.resumed_in`); or that the point cannot go on from what it left, and why —
  `continuation.warm_left` then hands it nothing, and launch walks it from its start, as *again* (§ 1.2); `None`
  for a point its handed files carry on alone. **A SIESTA vibration's `fc` call** goes on at the next free atom,
  its deck's `FC.First`, the comment *continues 01_freq/run-0/fc: 8 of 12 free atoms done*, and the words *8 of 12
  free atoms done, goes on at SIESTA's atom 37 -- the stopped atom's 3 movements run again*; its runs holding no
  free atom whole, or every one, it cannot go on: *the force constants, not done, start over -- 01_freq/run-0
  finished none of them*, *… -- every free atom is in 01_freq/run-0, but the call was not recorded done*
  (`spectra/vibration_points`' `POINTS.continues_at`, counting over `siesta_vibration.call_parts`, the line's text
  `siesta/vibration_deck`'s; [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6).
- **`parts_of(folder)`, a SIESTA vibration's `fc` call continued over runs**
  ([`web/trajectory.md`](?doc=web/trajectory.md) § 4): from each run before the one opened, the steps its part
  gives (`siesta_vibration.CallPart.gives_steps`: the reference from the first run that gives an atom, then each
  atom's six movements, up to where the next run took over); then every movement of the run opened; of a call
  taken over, every run's — its runs `siesta_vibration.call_parts`'s, each output named as its run's stage names
  it. A call one run gave whole, taken over or not, and every other call: its folder alone.

The stage a stage **continues from** is the one its kind's rule names, the kind table's `continues`
(`ladder.stage_before`, resolved at prep and recorded on its job, `Job.continues_from`, which every reader asks through `continuation.source_stage`; [`execution/job-system.md`](?doc=execution/job-system.md) § 5.4). A point is the kind's own type — `transport.stages.Point`, `siesta.vibration_phases.Call` — and every one answers
`rel` (its folder below the run), `prepared` (its prepared folder below the stage), `words()` and `to_wire()`.

### 2.3 The run's index — what the job sees

`run-<n>/<stem>.points.json` — one per run, on the stage's stem (`<label>_<NN>_<stage>`); schema
`molbuilder/run-points@1`; one module writes and reads it (`runpoints`, which travels beside the job), one registry
parser offers it as an aspect of the run ([`model/parse.md`](?doc=model/parse.md) § 5). **What the job saw, never a
second record of a point's state**. **To show a run, this machine reads the index**, by the rule of
[`execution/monitor-plugins.md`](?doc=execution/monitor-plugins.md) § 7. **To act on one**, it reads every point from its
own files (§ 5) and asks the index only what the job decided about a point — where it was taken over from, a taken-over planner's step error, a picking
container's `picked` and `left_out`, and the `not_run` of a walk whose end was the job's own decision, its pick
failed or out of time (`runpoints.own_not_run`, § 4.5) — and whether the run's end is through (`finish`, § 4.4) — by `continuation.point_rows`, `continuation.never_reached`,
`continuation.points_state`, `runs._as_a_point` and `runpoints.state_word`. Of what is to come the index holds none (§ 1.2, rule 4). The job, which
has no molbuilder installed, judges each point by what its entry says of it.

```json
{
  "schema": "molbuilder/run-points@1",
  "stage": "freq",
  "unit": "call", "finished": "done",
  "count": "molbuilder.siesta.vibration_phases:count_words",
  "outcome": "molbuilder.runpoints:outcomes",
  "queue": "molbuilder.siesta.vibration_phases:queue_of",
  "facts": {"phases": ["relax", "fc", "optical"],
            "selection": {"asked": {"modes": "all"}, "applied": [1, 2, 3, 4], "delta_ang": 0.04}},
  "points": [
    {"rel": "fc", "words": "the force constants", "phase": "fc", "round": "fc",
     "needs": ["relax"], "must_hold": [["CO2.FC", "CO2.FC"]], "verdict_counts": true,
     "planned_by": null, "taken_from": null,
     "started": "2026-10-30T09:12:04", "ended": "2026-10-30T09:31:40", "exit": 0,
     "verdict": {"of": "SCF", "converged": true}, "step_error": null, "not_run": null,
     "outcome": "the force constants: 4 modes, none imaginary; …; 9 optical calls planned",
     "facts": {"name": "fc", "deck_sha256": "…", "coordinates_from": "relax/CO2_01_freq.out, its last geometry step"}},
    {"rel": "optical/f002", "words": "mode 1 (667 cm⁻¹), −δQ", "phase": "optical", "round": "optical",
     "needs": ["fc"], "must_hold": [["CO2.EPSIMG", "CO2.EPSIMG"]], "verdict_counts": true,
     "planned_by": "fc", "taken_from": null,
     "started": null, "ended": null, "exit": null, "verdict": null, "step_error": null, "not_run": null,
     "picked": null, "left_out": null, "outcome": null,
     "facts": {"name": "f002", "mode": 1, "side": -1, "frequency_cm1": 667.2, "dq_amu12_ang": 0.181}}
  ],
  "pick_ended": null,
  "out_of_time": null,
  "finish": null
}
```

| key | what it says | written by | read by |
|---|---|---|---|
| `stage`, `unit`, `finished`, `count`, `outcome`, `queue` | the kind table's record (§ 2.1), copied — the job has no kind table; `queue` `null` for a kind that does not pick | launch | the report steps, the monitor; `queue`, `runpoints.rows_and_queue` (§ 1.2, rule 4) |
| `facts` | the kind's facts about the run (`run_facts`) | launch; a planner's after-step adds its own (the selection); the kind's pick its last (`next`, a SIESTA vibration's `{call, mode, weight}`) | the kind's words and steps |
| `points` | every point, in the listing order: launch's, then each planned point after its planner's step appends it | launch; a planner's after-step | everyone |
| `rel`, `words`, `phase`, `round`, `facts` | which point, in words, its phase, its round (`entry`), what the kind knows of it | launch; the planner; the kind's own steps add to `facts` (`runpoints.note`) | the rules, the words |
| `needs` | its needs, as folders, of the points this walk runs (`start_of`) | launch; the planner | still to run (§ 4.3), close |
| `must_hold`, `verdict_counts` | what it must hold and whether its verdict counts (`must_hold`, `verdict_counts`) | launch; the planner | done (§ 4.2) |
| `planned_by` | its planner's folder, for a planned point | the planner | launch again (§ 3, op. 2) |
| `taken_from` | the point that computed it, for a point taken over — its folder in the run that computed it (`<NN>_<stage>/run-<n>/<rel>`), one hop; taken from the finished calculation a reuse names, its folder from the projects tree — which of the two, where it lies (`runpoints.taken_from_folder`, the one reading) | launch | ran, the clock, the count, `status`, the Run panel, the vibration's result writer (the optical file's `computed_in`, the relaxation's run), `reuse.origin`, a record naming the point that computed it (`runs.Run.record_name`, [`model/parse.md`](?doc=model/parse.md) § 5b.1) |
| `started` | its start | `point started` | the clocks, the pace |
| `ended`, `exit`, `verdict` | its end, its engine's exit — or a before-step's that failed and started no engine — and what its output says it converged (`{of, converged}`, or `null` where it says nothing) | `point ended` | ran, done |
| `step_error` | what its own step could not do, `{what, error}` | the kind's step; `point started` from a before-step's exit, `point ended` from an after-step's, `point planned` from the after-step run alone (§ 1.2) | ran; a failure's reason |
| `not_run` | why the ended walk never ran it (§ 4.5) | the run's end: `point ended`, the run's last; `point finish`; `point planned`, a planner taken over that failed or planned nothing; or `point fits`, as it ends the walk (§ 4.8) | ended, the count |
| `picked` | when the kind's pick named it — at most once a run (§ 1.2, *The kind's pick*, rule 3) | the kind's pick | what is to come (rule 4), and the readers of rule 9 |
| `left_out` | the kind's reason its pick never chose it (rule 5) | the run's end, after an empty pick | ended, the count, the readers of rule 9 |
| `outcome` | what it came to, in its kind's words | its after-step | a round's outcome |
| `finish` | when the run's end ran, `{ended}`; `null` before. An older job's also holds its finish step's start and exit, which nothing reads | `point ended`, the run's last, `point finish`, `point planned` where planning failed or left nothing to run, or `point fits` ending the walk (§ 4.8) | `continuation.points_state` (whether the run's end is through, § 4.4); `point finish` (the run's end runs once); `concluded`, which then raises `ended` ([`execution/monitor-plugins.md`](?doc=execution/monitor-plugins.md) § 2) |
| `pick_ended` | how the last pick ended, at the index's top level: `{how: empty, why: the kind's reason}`, `{how: failed, why}`, or `null` (rule 5) | the kind's pick, `point pick` on its failure, launch for a run's end alone | the run's end (`runpoints.close`); the job's own reason (`runpoints.own_not_run`, § 4.5) |
| `out_of_time` | the walk ended before its time limit, at the index's top level: `{why: the time left, the slack and the pace}`, or `null` (§ 4.8) | `point fits`, as it ends the walk | the run's end (`runpoints.close`); the job's own reason (`runpoints.own_not_run`, § 4.5) |

A point **taken over** carries its earlier entry's `facts`, `outcome` and `verdict` (`runpoints.CARRIED`) and none of its stamps: it did
not run in this run — a planner that plans again (§ 1.2) writes its `outcome` anew, and a failure of that step is its own
`step_error`, which makes it failed (§ 4.1). Its folder is the computation's copy and holds no record of where it
came from — `taken_from` says it.
Every write rewrites the file whole, atomically.

### 2.4 The folders — the structure, level by level

Every run of points has the same levels. This section is their definition: what each level is, how it is named and
by whom, what record it carries, what it holds, and the one door that composes it and the one that reads it. What a
folder record is, and the grammar that reads and composes it for every folder, is
[`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.4a.

**A transport stage — the device, two frames × two voltages:**

```text
T/                                    the calculation (task.json)
└── 04_device/                        STAGE FOLDER              container
    ├── f000/v0/   f000/v0.2/         PREPARED FOLDERS          container
    ├── f001/v0/   f001/v0.2/           each point's deck and run script, as prep wrote them
    ├── launch/                       LAUNCH FOLDER             container
    │     T_04_device-sweep.run.sh  .sbatch  .log    the walk, its header, its log
    └── run-1/                        RUN                       container
        │ run.json  notified.json  T_04_device.points.json  T_04_device.monitor.log
        │ plugins.json  T_04_device.summary.jsonl  T_04_device.summary.lock (while its job goes)
        │ .gathered-from                          what its points gathered, each file with its run
        ├── tsgf/                     SCRATCH                   scratch
        ├── f000/                     FRAME FOLDER              container
        │   ├── v0/                   POINT                     run
        │   └── v0.2/                 POINT                     run   (+ shared/  SHARED  shared)
        └── f001/
            ├── v0/                   POINT                     run
            └── v0.2/                 POINT                     run
```

**A SIESTA vibration — relaxation, force constants, optical frames:**

```text
CO2/                                  the calculation (task.json)
└── 01_freq/                          STAGE FOLDER              container
    ├── relax/  fc/  optical/         PREPARED FOLDERS          container
    │     each phase's deck, run script, coordinates.fdf and bundles, as prep wrote them
    ├── launch/                       LAUNCH FOLDER             container
    │     CO2_01_freq-sweep.run.sh  .log
    └── run-1/                        RUN                       container
        │ run.json  notified.json  CO2_01_freq.points.json  CO2_01_freq.monitor.log
        │ plugins.json  CO2_01_freq.summary.jsonl  CO2_01_freq.summary.lock (while its job goes)
        │ CO2.spectra.json  CO2.spectra.nc  CO2.optical.nc        the kind's result, at the run's root
        ├── relax/                    POINT                     run
        ├── fc/                       POINT                     run
        └── optical/                  CONTAINER                 container
            │ CO2_01_freq.fdf  CO2_01_freq.run.sh  coordinates.fdf  mb_*.pyz  *.psml   the run's copy
            │ CO2_01_freq.pick.sh  CO2_01_freq.fits.sh  CO2_01_freq.finish.sh   the pick, the time check and the run's end, run here
            │ next-point                                                   the call the pick named (§ 1.2)
            ├── f000/                 PLANNED POINT             run
            ├── f001/                 PLANNED POINT             run
            └── …
```

**The levels**:

| level | what it is | its name — and who names it | its record (`calcdir.json` role) | what it holds | composed by |
|---|---|---|---|---|---|
| **stage folder** | one stage of the calculation | `<NN>_<stage>` — `Calculation.home(stage).dir`: a prepared stage's as its plan names it, else `naming.stage_home` | container | its prepared folders, its runs, `launch/` | prep |
| **prepared folder** | where prep writes a point's deck and run script — what every run copies | the point's `prepared`: a transport point's own folder (`f001/v0.2`), a vibration call's phase (`fc`, `optical`) | container | the deck, the run script, the files beside them (`runfiles.beside_the_deck`) | `RunPlace.prepared(rel)`; at prep, `calcdirs.prepared_folder` |
| **launch folder** | the job that walks the run | `launch` — `runfiles.LAUNCH_DIR`; its files `<stem>-sweep.*`, the same module's `GroupNames.of_points` | container | the walk script, its header, its log | launch |
| **run** | one launch of the stage: the run of points | `run-<n>` — `paths.attempt_name(n)`, `paths.attempt_dir` | container | its launch record, its notification record, its index, its monitor log, its gathered inputs' record, the kind's result — each named by the catalogue (`runfiles`) | the run opener (`materialize.open_sweep_run`), at prep for `run-0`, at a launch after |
| **point** | one engine run of the run | the point's `rel` (below) | run | its own copies of the deck and run script, its output, session log, monitor log, conclusion; its `.continued-from` / `.gathered-from` | `RunPlace.point(rel)` |
| **frame folder** | a transport run's level above its voltages, where both vary — where only the frame varies, the frame's folder is its point | `f<NNN>` — `paths.frame_token` | container | the frame's points | the run opener |
| **container** | a folder below the run for points the job plans | the planned phase's name (`optical`) — `Call(phase).rel` | container | the run's copy of its points' prepared files — the deck, the run script, the files beside them, the shared package — and its planned points | the run opener, with the run (`PointsOf.containers`, `materialize.open_sweep_run`) |
| **planned point** | a point the job adds while the run goes | `<container>/f<NNN>` — `paths.frame_token` of its place in the planning (`Call.rel`) | run | as a point | the planner's own step, through the part of the run opener that travels with the job (`calcdirs.record`, `planned.bring`) at `RunPlace.point(rel)`, from its container's copy; a launch again at the same, from the same |
| **scratch** | the engine's scratch of the run | the stage's `scratch_dir` (`tsgf`) — declared in `warm-files.toml`, `Job.scratch_dir` | scratch | the round's leads' surface Green's functions | the run opener, `RunPlace.scratch(name)` |
| **shared** | a transmission point's energies shared with a finished calculation | `shared` — `SHARED_DIR` of `transport.energies` | shared | the finished point's files, `.copied-from` | the reuse (`reuse.shared_into`, `carry_shared`) |

A point's `rel` is a transport point's `f<NNN>/v<V>` — `f<NNN>` where only the frame varies, `v<V>` where only the
voltage does (`paths.frame_token`, `task.bias_token`; `stages.Point.rel`) — or a vibration call's phase (`relax`,
`fc`; `vibration_phases.Call.rel`).

Every level is read by `calcdirs.where`, which answers its *what*: the stage folder *stage*, the launch folder
*support*, the run *attempt* (its *run_folder* itself), the scratch *scratch*, the shared folder *shared*, and every
other level *point* — with its path below the stage or the run (*point*) and, below a run, the run it is in
(*run_folder*).

**Every name has one source.** A folder's name is the door in its row; a file's name is the catalogue's
(`runfiles`: `RunNames.name(role)`, `compose`, `fixed_name`, its constants) — the index `runpoints.index_path`, the
deck `Job.script`, a phase's products `vibration_phases.must_hold`. No code spells a folder or a file another way.

**Two halves of one grammar, in one module** (`calcdirs`):

- **reading** — `calcdirs.where(folder)` answers which calculation, stage, run and point a folder is (*root*,
  *stage*, *run_folder*, *point*). The way from a point up to its run is this answer: the job, the monitor and the
  kind's steps ask it; nothing rendered states it a second time but for the engine, which reads only its deck — a
  device deck names its run's scratch by the way up from its point (`stages.Point.to_run`,
  [`engines/transport.md`](?doc=engines/transport.md) § 2a.11).
- **composing** — `calcdirs.RunPlace`, a run's places built from its own folder: `RunPlace.of(run_dir)`, or
  `RunPlace.at(folder)` from any folder of the run (through `where`). Every folder a run of points holds or reads is
  composed by it from the point type's own words — which folder (`rel`, below the run; `prepared`, below the stage)
  — and nowhere else:

  | asked | answers | e.g. |
  |---|---|---|
  | `place.point(rel)` | a point's folder below the run — a container's too; the run itself for a point with no level (`""`) | `04_device/run-1/f001/v0.2`, `01_freq/run-1/optical/f003` |
  | `place.prepared(rel)` | a point's prepared folder below the stage (`calcdirs.prepared_folder(stage_dir, rel)` before any run is open, at prep) | `04_device/f001/v0.2`, `01_freq/optical` |
  | `place.scratch(name)` | the run's scratch folder | `04_device/run-1/tsgf` |
  | `place.walked(rel)` | a folder below the run as the walk script names it from the stage folder | `run-1/f001/v0.2`, `run-1/tsgf` |

  A `rel` that is absolute or climbs out (`..`) is refused by name.

```python
from molbuilder import calcdirs
place = calcdirs.RunPlace.of(stage_dir / "run-1")
place.point("f001/v0.2")            # .../04_device/run-1/f001/v0.2
place.prepared("f001/v0.2")         # .../04_device/f001/v0.2
place.walked("f001/v0.2")           # "run-1/f001/v0.2"
w = calcdirs.where(place.point("f001/v0.2"))
(w.run_folder, w.point)             # (.../04_device/run-1, "f001/v0.2")
```

**The two halves are inverses**: of every point folder `RunPlace` composes, `where` reads back the same run
(*run_folder*) and the same point (*point*) — checked on the real runs of both kinds (their e2e).

---

## 3. The operations

In the order of a run's life. Each is done by one door, on one side — this machine, or the job.

```mermaid
flowchart TD
    subgraph here["this machine"]
        O1["1 prepare the points (prep)"] --> O2["2 plan the walk (launch)"]
        O2 --> O3["3 take a point over"]
        O2 --> O4["4 continue a point"]
        O2 --> O6["6 open a planned point again"]
        O2 --> O7["7 write the index"]
        O3 --> O5["5 hand a start (recorded)"]
        O4 --> O5
        O6 --> O5
        O1 --> OP["the opener: prep's run-0, each launch's run<br/>(materialize.open_sweep_run)"]
        OP --> CP[("each container's copy of its<br/>points' prepared files, in the run")]
        OP -.->|"at a launch, before the walk is planned"| O2
        CP --> O6
    end
    subgraph job["the job"]
        O8["8 walk, round by round"] --> O18["18 the time check, before every point"]
        O8 -->|"a container whose kind picks"| PK["the pick: the next point, by the kind's rule (§ 1.2)"]
        PK -->|"a point named"| O18
        O18 -->|"it fits"| O9["9 a point started"]
        O9 --> ENG["its engine"]
        ENG --> O10["10 a point ended"]
        O10 --> O11["11 plan points (a planner)"]
        O11 --> O8
        O10 -->|"points left"| O8
    end
    O7 --> O8
    CP -->|"the run's own copy (engines/vibration-siesta-run.md § 2)"| O11
    O5 -->|"files copied just before the point runs"| O9
    O10 -->|"none left: the run's finish"| R["12 to 16 judged, counted and read: status, the views"]
    PK -->|"none named: the run's end, in the container, once"| R
    O18 -->|"out of time: the run's end, once; no further point"| R
```

| # | operation | where · when | reads | writes | door |
|---|---|---|---|---|---|
| 1 | **prepare the points** | this machine · `prep` | the declaration's prepared points; the record's `steps` | each prepared point's deck and run script — its report steps, and the kind's steps where it has them — in its prepared folder; the run's first folder, its points and containers opened — each container with the run's copy of its points' prepared files | the conductor (`prep`), `materialize.open_sweep_run` |
| 2 | **plan the walk** | this machine · `launch`, before the question | the stage's newest launched run: each point by the done rule, its index (the points it took over, the points each planner planned); a run continuing from another stage's run, that run and its index instead | nothing: the plan — which points are taken over, which are walked, each walked point's start and needs, the rounds' order, the loop steps | `submit._points_walk` |
| 3 | **take a point over** | launch · the send | the done point's folder | its copy but the engine's scratch, its folder's stamp, a launch record and the records of where it came from (`.continued-from`, `.copied-from`) — what it was given, its `.gathered-from`, kept: where it came from is its index entry's `taken_from` (op. 7), the one record | `materialize.take_over` — the one copier, for a warm, a carried and a reused take-over |
| 4 | **continue a point** | launch · the send | its last run's folder | its job's restart files, and its record; where its kind says it goes on, that line of its deck (`continues_at`, § 2.2) — a point handed no file is walked from its start (op. 5) instead | `materialize.hand_over`; the deck's line, the kind's `continues_at`, written by `materialize.write_deck_line` |
| 5 | **hand a start** | launch records it; the walk copies it | the source's files | the record now; the files just before the point runs — a planned point's by its loop step | `materialize.hand_over` (`walk=True`), the walk |
| 6 | **open a planned point again** | launch · the send | its container's copy of its prepared files, in this run; the inputs its planning wrote in the last run | its folder, its deck and those inputs — never the last run's outputs — and its start's record (op. 5) | `materialize.open_run`, `bring_files`, `materialize.hand_over` |
| 7 | **write the index** | launch · the send | the declaration's entries, the kind table's record | the index — never a next-point: the walk's pick writes each; with nothing to pick, how the pick ended (`pick_ended`, § 1.2, rule 10) | `runpoints.empty_index`, `add_point`; `submit._points_walk` |
| 8 | **walk** | the job | the walk script | the walk's log | `submit._walk_script` |
| 9 | **a point started** | the job · before the engine | the index | `started`; the before-step's work; the run's `start`, once | `mb_monitor.pyz point started` |
| 10 | **a point ended** | the job · after the engine | the index; the point's output | `ended`, `exit`, `verdict`; the after-step's work and `step_error`; the run's end — `not_run`, `finish` — and its events | `mb_monitor.pyz point ended` |
| 11 | **plan points** | the job · a planner's after-step — or, where the walk plans its points again, that step alone (§ 1.2) | what its point computed; its container's copy of the points' prepared files; a carried planner's stage's own facts in the index | each planned point's folder, its inputs, its start's record (its planner, op. 5), its entry | the kind's after-step, through `runpoints.add_point` and the part of the run opener that travels with the job (`calcdirs.record`, `planned.bring`); alone, the plan script's `mb_monitor.pyz point planned` (`runwrap.render_step_alone`) |
| 12 | **judge a point** | both sides | the job: its entry and its files; this machine: its own files | — | `runpoints.rows_of`; `continuation.point_done` |
| 13 | **the run's state** | both sides | the points judged; this machine: the jobs launched from it | — | `runpoints.run_state`; `continuation.points_state` |
| 14 | **count** | both sides | the points judged, the index's `facts` | — | the record's `count` |
| 15 | **say where the run is** | the job · each point's monitor | the index; where its kind picks, the stage's files, for what is to come (§ 1.2, rule 4) | its status line: the count, this point, the clocks, the pace, what is left | `monitor`, through `runpoints.rows_and_queue` |
| 16 | **read a run of points** | this machine · `status`, Task setup, the Results views, the transport record | to show a run, its index ([`execution/monitor-plugins.md`](?doc=execution/monitor-plugins.md) § 7); to act on it, each point's own files, the run's launch record, the index's `taken_from` and planned points — once per answer | — | `continuation.points_shown`; `continuation.read_points` (`point_rows`, `points_state`); `runstatus` (`points_view`, `every_run`, `views_of`) |
| 17 | **refuse a warm launch with nothing to run; run the run's end alone** | launch · the job | every point done — or, a picking kind's, nothing left to pick (§ 1.2, rule 10), some point short of done | the refusal, naming `--cold` — or, some point left out and the run finished, in the kind's words; or, a picking kind's run not finished (§ 4.4), the finish script run in its container — the index closed, `finish` sent | `submit._none_left`, `submit._points_walk`; `runwrap.render_step_alone`, `monitor` (`point finish`) |
| 18 | **check the time before a point** | the job · before each point the walk starts, after the pick names it | the index — the point's phase, the pace of that phase in this run; the run's launch record and the job's start; the engine's slack | nothing, where the point fits; else `out_of_time` and the run's end — each point not ended `not_run`, `finish` (§ 4.8) | the fits script's `mb_monitor.pyz point fits` (`runwrap.render_step_alone`); the walk's step before each point (`submit._walk_script`) |

**Plan the walk (2), in full.**

- **Which points.** The run's opened points and, warm, each point the newest launched run's index lists as
  **planned by** a point this launch takes over — a planner's points belong to its computation: taken over with it,
  and planned anew when it runs again.
- **Warm**, every point done in the newest launched run is taken over (3); the rest are walked — a planned point
  opened again (6), a point whose relaunch is *continue* given its restart files (4) and, where its kind says so, the
  line of its deck it goes on from (`continues_at`, § 2.2), every other walked point its start (5) — a *continue*
  point its last run left none of its restart files, or one its kind says cannot go on from what it left, among them,
  as *again*, said as a first run's walk says it — one that ran, its kind's reason after it (`continues_at`).
  **Cold**, nothing is taken over.
- **What the run continues from.** Warm, its own newest launched run; or the run it carries points from — but only
  where it takes something from it: a point taken over, or a walked point's restart files. That is its launch
  record's `continued_from` (`run.json`), the run's one record of it. Points that start over take nothing: the run
  is launched, and not said to continue from the last.
- **Nothing to continue from is no refusal** *(the person, 2026-12-22)*. Warm, each point not done whose
  relaunch is *continue* is read where its last run left it: it goes on from what it left, or, where it left
  nothing, from its start. A run a launch again takes nothing from — no point done there, no point going on from
  what it left — has left nothing to go on from once it has ended, by the one definition and sentence
  ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.4, `commands.left_nothing_said`): it is walked as
  its first run was, and said so as a run of one is; a point that ran and cannot
  go on from what it left is said with its kind's reason (`continues_at`). The run that finished nothing shows what it holds, as any run
  does: what matters is that the next run knows what is next.
- **Another stage's points.** A run that **continues from another stage's run** — a first launch's default, or a run
  named by `--from` — takes over the points its kind carries for the stage, done there
  (`continuation.carried_points`), each file named for this stage (`runfiles.RunNames.restaged`), its entry what
  that run knew of it, and nothing of its own stage's runs — never what a carried planner planned there, which it
  plans again (§ 1.2): its step alone, before its container's loop step. A first launch of a calculation that reuses a finished one takes that one's points over by its
  kind's reuse part, which the walk asks as prep does — `takes_over`, the walk leaving out each point its answer `covers` —
  and a kind whose description names none takes nothing over ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md)
  § 6; [`execution/architecture.md`](?doc=execution/architecture.md) § 3.3).
- **The walk's order.** Round by round — the rounds in the order the listing first meets them, each round's points
  in the listing order — a step for each walked prepared point, needing its walked needs, and a loop step for each
  container whose planned points or planner this walk runs. Where the stage keeps the engine's scratch in a folder of
  the run's own, the walk empties it as each round begins and when it ends.
- **The walk starts once**, as every run does ([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.6.1): a
  walk started again in a run any of whose points it walks already holds a start — its session log, or the next-point
  file of a container whose kind picks, its first pick's (§ 1.2) — refuses before
  it starts a point, naming the launch that opens the next run; a job its scheduler requeued ends so, without
  running.

**A point started (9), in full.** Stamp its start. Run its before-step, where its kind has one: **its failure is
the point's** — `step_error` stamped, the verb exiting with its code, the engine not started, and the run script
running `point ended` with it. Send the run's `start` unless the run's notification record holds one.

**A point ended (10), in full.** Stamp its end, its engine's exit and its verdict, read from its output. Run its
after-step, where its kind has one: the step reads its point already stamped — so it asks the one rule whether its
point is done — and, after a clean engine, **its failure is the point's**: `step_error` stamped where the step wrote
none, the verb exiting with its code, the conclusion naming the failed step; after a failed engine, its failure is
logged and the conclusion is the engine's. Then, by the rules of § 4: no point left to run — close the index
(§ 4.5), stamp `finish`, and send `finish` with the run's state; otherwise a `milestone` or a `part_failed`, or nothing (§ 4.6).

**Refuse a warm launch with nothing to run (17), in full.** Every point done in the newest launched run: refused,
naming `--cold`: the run is finished, whatever became of its result, which `jobset consolidate` writes. Where a
picking kind has points short of done and nothing left to pick, the done points are taken over and **no point runs**:
the walk's one step is the run's end, which stamps the rest *left out* (§ 1.2, *The kind's pick*, rule 10). That step
is the run's **finish script** (`<label>_<NN>_<stage>.finish.sh`, the catalogue's row), which prep writes beside each
point's run script where the kind picks, and the launch copies, its prep's, into the run's container with the bundles
that prep wrote beside it. It enters the job's environment and exports the run's notification policy as the run
script does (`runwrap.notify_policy_exports`), then runs the report step `point finish`: the index closed and
stamped, `finish` sent, the event `ended` raised.

**What keeps the run's result and summary current is no step.** Once a point's conclusion is written, and when
the run ends, the job's script raises that event, and the plugins its table names run
([`execution/monitor-plugins.md`](?doc=execution/monitor-plugins.md)); none of them can fail the point. A
kind's steps are its calculation's own: planning, picking.

**The report steps never fail a point** for their own sake: an index that does not read or a message that is not
sent is logged in the point's session log. Only the kind's own steps fail it.

---

## 4. The rules

One rule each, asked on both sides by the same pieces.

### 4.1 Ran

A stamped point ran when its engine's exit is 0 and it has no `step_error`; a point taken over ran, unless its kind's
step run on it again here failed — a planner planning again (§ 1.2), its `step_error` — the job's rows and
`status`'s alike (`runpoints.taken_over_failed`); a point the walk never ran did not. On this machine: its run finished by the one status door — its conclusion marker's code 0 and no
stop in its output ([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2, *What finished means*). The
conclusion's code is the engine's, or the failed step's after a clean engine, so the two sides agree.

### 4.2 Done

It ran, and `_run_ending.not_done_why(verdict, counts, missing)` has nothing to say: its verdict converged where it
counts, and it holds every `must_hold` file. Why not, in that function's words — *finished, not converged (SCF NO)*,
*finished without CO2.FC* — or, for a point that did not run, its exit and its step's failure: *exit 1*, *the
force-constant analysis failed: …*. A point taken over is done when it holds what it must. A point
whose record it is judged by does not read — a transmission point's deck's record of what it shares — is
not done, in its reader's words (`continuation.point_done`), never the whole status refused.

### 4.3 Still to run

Not ended, and for each need: up its chain, the first that has ended ran (`runpoints.still_to_run`) — a point left out
has ended (§ 1.2, *The kind's pick*). So a device
voltage that fails ends the chain that starts from it, and the walk goes on with every other frame — *a voltage that
does not finish ends the chain that starts from it* ([`engines/transport.md`](?doc=engines/transport.md) § 2a.9) —
while one that finished unconverged hands its state on, though not done. A relaxation that fails leaves the force
constants unrun. The walk script asks the same of its steps (each step's `needs`).

### 4.4 The run's state

**On the job**, once no point is left to run (`runpoints.run_state`):

- `finished` — by the record's `finished`: **done**, every point done; **ran**, every point ran
  (`_run_ending.points_state`) — a point left out counting as either (§ 1.2, *The kind's pick*, rule 7), and never
  named in the words. Otherwise `failed`.
- **A result not written never changes it**: the run's calculations are done or they are not
  ([`execution/monitor-plugins.md`](?doc=execution/monitor-plugins.md) § 4, rule 5).
- Its words name the first point short of done in the listing order, by its own word (`runpoints.not_done_words`)
  — *&lt;words&gt;: failed -- &lt;why&gt;*, *&lt;words&gt;: not run -- &lt;why&gt;* for one the walk never
  started, *&lt;words&gt;: not done -- &lt;why&gt;* for one that ran to its end — and, when more than one is short
  of done, *k of N &lt;unit&gt;s short of done*, or *not done* where every one of them ran to its end.

**On this machine**, the same rule over its rows (`continuation.points_verdict` asks `run_state`), with what only
this machine can see (`continuation.points_state`): `running` while a point runs, or while the run's end is not through and a job
launched from this machine that holds the run is going (`joblist.going_of`) — between two points, or *its step after the
engine at work*: a run is over once its index is closed and its job has let go of its summary, its plugins done
([`execution/monitor-plugins.md`](?doc=execution/monitor-plugins.md) § 6), so what reads as over has its result's last state on disk; `queued` while nothing the run walks
itself has started, or while a planner taken over has still to plan and its job goes — *failed* once that job is over,
*it ended before its calls were planned*; and a point the ended walk never began read *not run* (§ 4.5). **A reader never chooses
between this and the run door**: it asks the one door that answers a run's state whichever kind,
`continuation.read_run`, which reads a run of points' state by this rule and any other run's by the run door
— before the result; who asks the run door itself is
[`execution/architecture.md`](?doc=execution/architecture.md) § 3.2's (*a run's state, whichever kind*).

### 4.5 A point the walk never ran

Once no point is left to run, each point not ended is stamped `not_run` (`runpoints.close`) — but where the last
pick found nothing, a planned point it never picked is *left out*; where it failed, each reads *the pick failed:
…*; and where the walk ended out of time, *its time limit: …* (`out_of_time`, § 4.8) — every other, its reason
(`runpoints.why_not_run`):

- *it builds on &lt;words&gt;, which failed* — the first need up its chain that failed; or
- *the run ended before it reached this point* (`runpoints.NEVER_REACHED`).

It reads **not run** — never *failed*: the point did not run; the run is failed, its first point short of done
named. Three readers say the same:

- **the job**, at its last `point ended` — or the time check that ends the walk — stamping the index as above;
- **`status`**, over its rows, which carry each point's `needs` from the index (`continuation.never_reached`) and
  the job's own reason (below);
- **the point's own folder, read alone** — the run door, which reads no run of points
  ([`execution/architecture.md`](?doc=execution/architecture.md) § 2.1):
  - **when it says *not run***: once the folder holds no start of its own (its session log) and its job is over —
    its end read *failed* (the answer about its job, its scheduler's or its process gone, written once into its
    run's launch record), or its walk over as its run's row reads it: no job launched from this machine holds its
    run going (`joblist.going_of`) and, where the walk started no point it walks itself (the index's start stamps,
    `runpoints.walk_began`), the walk ended before a point (`runs.ended_before_a_point`);
  - **its words**: *its run ended without starting it* (`runs.state_of`, `runpoints.NOT_STARTED`) — where its
    walk's end was the job's own decision, the job's reason (below); which other reason it was is its run's rows';
  - **a point its kind's pick left out** reads *left out* and the kind's reason (§ 1.2a, rule 9), never *not run*.

**The job's own reason, one rule.** Where the walk's end was the job's own decision — its pick failed (`pick_ended`,
§ 1.2a, rule 8) or its time check ended it (`out_of_time`, § 4.8) — a point's entry's `not_run` is its reason, *the
pick failed: …* or *its time limit: …*; for any other end, none, and each reader's own words stand.
`runpoints.own_not_run(index, entry)` gives it, and both readers on this machine ask it: `status`'s rows
(`continuation.point_rows`) and the run door (`runs._as_a_point`).

A point's *not run* is counted only once the walk has ended, so a member monitor's line, its own point running,
never says it ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.8).

### 4.6 What a point's end says

After `point ended` has stamped the point and run its after-step, the one rule `runpoints.said`:

| the point | points left to run | sent |
|---|---|---|
| any | none | `finish`: the index closed (§ 4.5), the run's state (§ 4.4) and its words, and the outcome of this point's round |
| its round has no point left to run | yes | `milestone`: the round's outcome (the record's `outcome`), else *&lt;words&gt;: done* — or, for a point short of done, its own word and why (§ 4.4) |
| short of done | yes | `part_failed`: *&lt;words&gt;: failed -- &lt;why&gt;*, or *&lt;words&gt;: not done -- &lt;why&gt;* for one that ran to its end, once per **reason** |
| any other | yes | nothing — the count is the periodic report's |

- **Points left to run** are the points still to run (§ 4.3); a round has no point left when none of its points is
  still to run (`runpoints.round_ended`).
- **A failure's reason** is the point's exit where it was not 0 (*exit 1*), else what its own step could not do
  (its `step_error`'s `what`), else the rule's words (*finished without CO2.EPSIMG*) (`runpoints.reason`) — never an
  error's own text, which can name the point's own files. A `part_failed` whose reason the run has already reported
  is not sent again: points of one run often fail alike — once the time limit is reached every point started after it
  stops, and a file every point needs, missing, fails each the same way — so the run speaks of its failures as one
  run. The `notify` verb keeps each reported reason in the run's notification record
  ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.5).
- **Every event carries the run's count** and, once a point has started, the run's clock
  ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.4, § 2.8). What each message says, word for word, is
  [`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.9.

### 4.7 The count and the pace

- **The count** is the record's `count` part over the points judged and the index's `facts` (`runpoints.count`):
  one shape of row on both sides — the point's facts and its judgement, and, where its kind picks, what is to come,
  composed as the count is said (§ 1.2, *The kind's pick*, rule 4): on the job the rows `runpoints.rows_and_queue`
  gives, on this machine those `continuation.points_state` gives. It says, beside the points done, how many
  were taken over, failed, are not run and ran but are not done (§ 1.4) — one tally for every kind
  (`runpoints.tally`), a point taken over the one its index entry names (`taken_from`).
- **The pace** is a phase's: the mean time of the points of the phase underway that this run computed — that ran
  here, never one taken over, as the run's clock counts them.
- **What is left** is the points of that phase still to run (§ 4.3) — a point that ended without being done is not
  walked again; where its kind picks, a planned point only where its pick named it or it has a turn: the one
  underway and those to come (`runpoints.left_to_run`, over the door's rows; § 1.2, *The kind's pick*, rule 4) —
  and the time they need at the pace, beside the time limit's time left.
- **Said in the unit**, with the phase before it where the run has more than one phase: *each optical call takes 2h
  (1 done) -- the 120 left need about 10d at that pace*, *each point takes 40m (3 done)*. How the status line and a
  card say it is [`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.8.

### 4.8 The walk starts no point the time left cannot hold

*(The person, 2026-12-30, after a Sol job's optical call began with 2h 36m left at a pace near 4h and the scheduler
stopped it with no `finish`: "yes, write the time-limit design into the documents"; of a first version that asked
only before a picked point: "this sounds like a hack or patch for one specific case rather than a framework
support for predicted time out".)*

**One door, asked before every point any walk starts**: `point fits <the point's folder>`, the report step of the
fits script (§ 1.2, *The time check*), which the walk runs before each walk step's prepared point and before each
point a pick names, once it is named (§ 1.2a, rule 3) — every kind alike, a transport sweep's points and a
vibration's calls. It reads:

- the point's phase, from its index entry, and that phase's **pace** in this run (§ 4.7, `runpoints.pace`);
- **the time the job has left**, as the monitor counts it
  ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.1b), less the engine's slack
  (`MB_WALL_SLACK_S`, [`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 3.6), exported by one door,
  `runwrap.wall_slack_export`, that each point's run script and the fits script both render — as the notification
  policy's is (`runwrap.notify_policy_exports`, § 3, op. 17).

**Where the time left, less the slack, is under the pace, the walk ends there**, before its time limit:

- the door records `out_of_time` in the index (§ 2.3), its why the time left, the slack and the pace in § 4.7's
  words — *its time limit: 2h 36m was left, 10m of it the engine's slack, and each optical call takes 3h 50m (18
  done)*;
- it runs the run's end, once (§ 1.2a, rule 6; § 4.6): each point not ended *not run* with that why (§ 4.5) —
  the point it was asked about among them, and every planned point never picked — the run *failed*, its words naming its first point short of done (§ 4.4), its `finish` sent;
- it says so in the walk's log and exits non-zero: the walk starts no further point and goes to its end — a
  round's scratch emptied as at any end, a picking container's `point finish` finding the run's end ran.

**Where nothing judges the point, it starts as always**: a phase with no point computed in this run yet (a
vibration's `relax` and `fc`, its first optical call; a sweep's first point), or a job whose time limit is not
counted (a run here, a record that does not read, § 2.1b). A door that cannot read what it judges by says why in
the walk's log and lets the point start; a fits script that cannot run its step at all ends the walk unsaid, the
run read as a walk killed (§ 4.5). **It stops nothing that runs**: a point started goes on to its end. A launch
again takes the done points over and walks the rest, as after any walk that ended (§ 3, op. 2). The pace and the
count are one each, the monitor's: `runpoints.pace`, which the status line asks too, and the monitor's count of
§ 2.1b. A job prepared before the time check — its files beside its deck hold no fits script — is refused at
launch, its group prepared again ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b,
*Refused at acting*).

---

## 5. What is read, and by which reader

Every file has one reader; every side asks it.

| what | file | reader | who asks |
|---|---|---|---|
| the run's index | `<stem>.points.json` | `runpoints.read_index` — another schema refused by name; the registry parser `run-points-json` | the report steps, the kind's steps, the monitor; launch (the newest launched run's, and the run another stage's points are taken over from); `status` (taken over, planned points; a picking container's `left_out` and `picked`, § 1.2 rule 9; the job's own `not_run`, `runpoints.own_not_run`, § 4.5); the run door (a point left out, or the job's own `not_run`: `runs.state_of`, through `runpoints.own_not_run`); a refusal naming a run's points, in its order (`runs.points_listed`, `atom_index`) |
| what is to come, where the kind picks | the stage's files as they are now — a SIESTA vibration's `raman-order` | the record's `queue` part (§ 2.1; § 1.2, rule 4) — the kind's composer, which reads them | on the job, `runpoints.rows_and_queue`; on this machine, `continuation.points_state` (§ 1.2, rules 4 and 10) |
| where a point is | `calcdir.json` and the folders' names | `calcdirs.where` (its composing half, `calcdirs.RunPlace`, places every folder this table's readers are handed) | the report steps, the kind's steps, the monitor; the run door |
| how a point's run ended | its conclusion marker | `runs.concluded` (the run door, `rundir.run_state_of`, with the run's launch record) | `status` (`continuation.point_rows`) |
| what its output says it converged | its output | `_run_ending.verdict_of` | `point ended` (stamped); `status` (through `run_status`) |
| what it holds | its folder | `_run_ending.holds` | both sides |
| what it started from | `.continued-from` — every point with a start, a planned point's written by its planner's step; a point continued from its own last run | `runrecord.read_continued_from` | `status`; the run record (`parse.dirs.record`, the Run panel's *Started from*, or *Continued from* for a point continued) |
| where a point taken over came from | the index's `taken_from` | `runpoints.taken_from`; of a point's folder alone, `runpoints.point_taken_from` (the Run panel's record, `reuse.origin`, the steps data file, `runs.Run.record_name`); where it lies, `runpoints.taken_from_folder` | launch (one hop), `status`, the Run panel, the vibration's result writer, `reuse.origin`, a record naming the point that computed it |
| what the run gathered | `.gathered-from` | `runrecord.read_gathered_from` | `status`, the record |
| the run's launch, and the run it continued from | `run.json` | `runrecord.launch_record` | `status`; the Run panel; the steps data file; each point's monitor (the time limit) |
| what the run has said | `notified.json` | `runrecord.read_notified` | the `notify` verb; each point's monitor |
| whether its messages are off | `notify-off` | `runrecord.notify_off` | the `notify` verb; each point's monitor; the Run panel, through the folder answer at the run's root and each point's folder ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 3.0a) |
| a round's outcome | the round's points' files, or their stamped outcomes | the record's `outcome` part | `point ended` |

---

## 6. The doors

| door | floor | what it offers |
|---|---|---|
| `runpoints` | 1, travels in `mb_monitor.pyz` and every bundle whose steps write the index | the index, its stamps, its rules and its words (below) |
| `kind_table` | 1 | `run_of_points(kind, engine)` — the record of § 2.1; a part resolved on this machine, `part` |
| `calcdirs` | 1, travels | the folders (§ 2.4): `where`, `read_with`, `RunPlace`, `prepared_folder` (below) |
| `jobset.points` | 4 | `PointsOf`, `points_of(task)`, `record_of(task)`, `record_part(task, key)` (the part the task's record names under `count` or `queue`, resolved on this machine, § 2.1), `rung_points_of`, `carried_of` (the points a stage takes over from the run it continues from), `walls_of`, `point_of(calc, folder)` (the point a folder is) |
| `jobset.submit` | 5 | `_points_walk` — the one walk, which refuses a run with every point done; `_none_left`, a picking kind's with nothing left to pick; `_walk_script` — its time check before every point it starts (§ 4.8) |
| `jobset.continuation` | 4 | the run's one reading, `read_points` → `PointsReading` (below); a run's state, whichever kind, `read_run` (§ 4.4), and its result with its state, `run_result` and a stage's `stage_result` ([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2), each taking a reading its caller holds as `stage_rows` does; a stage's points, `stage_rows(calc, stage, run=None, reading=None, source=)` → `(run, reading, to_come)` — its newest launched run and its reading (a caller's reading of `run` used where `run` is that run), and its declaration's `to_come` where no run was launched or its run took its planners over and lists no point they planned yet — a run computing its planners itself, or one that does not read, none — a kind that is no run of points none; `point_done`, `point_rows`, `points_state`, `points_verdict`, `never_reached`; the restart files a point continued takes, `warm_left`, and whether a run left nothing to go on from, `left_nothing`, and has ended so, `ended_with_nothing` (§ 3); `carried_points` — what a run continuing from another stage's takes over |
| `jobset.runstatus` | 6 | a run of points as a reader sees it: `points_view`, `every_run`, `views_of`, `run_reading`, `run_answer`, `point_steps` (below) |
| `monitor` | travels | `point started`, `point ended`, `point finish` (the run's end alone, § 3, op. 17, and at a picking container's loop's end — once), `point planned` (a planner's after-step alone, § 1.2), `point pick` (the kind's pick, its failure recorded, § 1.2), `point fits` (the time check before every point, the walk ended out of time, § 4.8), `notify`; a member's line |
| `runwrap` | 3 | each point's run script: its monitor a member, its report steps, the kind's steps as their arguments — rendered by SIESTA's launch block, the engine every run of points runs on; the finish script, a picking kind's: the run's end alone, where nothing is left to pick (§ 3, op. 17) and at its container's loop's end (§ 1.2, rule 6), the plan script, a planner's after-step alone, the pick script (§ 1.2), and the fits script, every kind's (§ 4.8) — each by one renderer, `render_step_alone` — each sent with this prep's bundles beside it; the notification policy each exports as the run script does, by one door (`notify_policy_exports`), and the time-limit slack the fits script exports as the run script does, by one door (`wall_slack_export`, § 4.8); every program a script starts named through one setting, `_mb_programs`, `..` for a planned point (§ 1.2, *What a planned point's folder holds*) |
| `jobset.materialize` | 4 | `take_over` — the one copier of a point taken over: its files whole but its stamp, a launch record and the records of where it came from; what it was given kept (§ 3, op. 3); `write_deck_line` — the one line launch writes into a continued point's deck (§ 3, op. 4) |

- **`runpoints`** — the index: `index_path`, `index_of`, `read_index`, `index_at`, `write_index`, `empty_index`,
  `add_point`, `entry_of`, `planned_by`, `taken_over_unplanned` (planners taken over that planned nothing, § 1.2),
  `taken_from` (a point's entry's, the index found by its role in the run's
  folder); the stamps: `stamp_start`, `stamp_end`,
  `stamp_step_error`, `stamp_finish`, and a kind's own step's facts and outcome, `note`; the kind's pick: `Queue`,
  `pick`, `pick_empty`, `pick_failed`, `write_next_point`, `with_queue` (a queue's turns and the kind's words beside
  each, laid on the rows), `rows_and_queue` (a run's rows with what is to come laid on them by the `queue` part the
  index names, and that queue — the one door every reader of a turn on the job asks, § 1.2, rule 4), `COMING` (the
  key those words are under), `PICK_EMPTY`, `PICK_FAILED`; the walk out of time: `out_of_time` (§ 4.8); the rules:
  `rows_of`, `left_to_run`, `pace` (a phase's, § 4.7), `own_not_run` (a point's entry's `not_run` where its walk's
  end was the job's own decision, its pick failed or out of time — the one rule `status`'s rows and the run door
  ask, § 4.5),
  `step_error_words` (what a point's own step could not do), `taken_over_failed` (a point taken over whose step
  run on it again here failed, § 4.1) — each read alike by the state door, `walk_began`, `tally`,
  `still_to_run`, `why_not_run`, `close`, `run_state`, `round_ended`, `said`, `reason`; the words: `count`,
  `round_outcome`, `outcomes`, `not_done_words`, a point's words once it has ended — `DONE`, `NOT_DONE`,
  `FAILED`, `NOT_RUN`, `LEFT_OUT`, `ENDED_WORDS`, spelled beside `_run_ending.points_state` and read from there by
  the index's readers and the words that count a run's points (`transport.run_words`,
  `siesta.vibration_phases.count_words`, the transport record) — `RAN` and `NEVER_REACHED`; a point not
  ended yet, `NOT_ENDED`, the word a reader names it by beside the ended ones (the transport record, the
  Raman view); a part resolved beside the job: `part`.
- **`calcdirs`** — `where` reads which run and which point a folder is, and whether it is a run of points' root
  (`Where.of_points`); `read_with` the point a `shared/` folder is read with; `RunPlace` composes the folders —
  `point`, `prepared`, `scratch`, `walked`; `prepared_folder` at prep.
- **`jobset.runstatus`** — `points_view` (a run's state, count, point at work and what it opens), the ladder's
  every run (`every_run`), the views a folder is read with (`views_of`), the one reading of the run of points a file
  belongs to — at its root, or in a folder below it, one of its calls' — the run's folder absolute whatever path
  named the file — (`run_reading`, with the calculation it opened — which `run_answer`, the Spectra page's weights and a view
  of a result named by its file share), how the run a file belongs to is doing (`run_answer`), a point read across its runs — a force-constant
  call continued over runs — its steps whole, with the sentence that says where they came from, `parts_said`
  (`point_steps`, over the declaration's `parts_of`; [`web/trajectory.md`](?doc=web/trajectory.md) § 4) — each run's
  points read once per answer.
- **`continuation.read_points`** answers pending, unreadable, or the points' state with its rows and launch record —
  what every **act** on a run of points asks: launch again, the gather, the transport record and its digest, a
  reuse. **`continuation.points_shown`** answers the same form from the run's index
  ([`execution/monitor-plugins.md`](?doc=execution/monitor-plugins.md) § 7): what every **view** asks — `status`, the
  Results tab, Task setup, the Jobs tab, the Spectra load — and hands on as the `reading` the doors above take.

---

## 7. A new kind of run of points

1. the kind's record in the kind table, on its engine (§ 2.1);
2. its declaration (§ 2.2) and its point type, which answers `rel` and `prepared` — which folder, below the run and
   below the stage; where that is, `calcdirs.RunPlace` composes (§ 2.4) — `words()` and `to_wire()`;
3. its words — `count`, and `outcome`: its own where its rounds say more than their points' outcomes, else
   `molbuilder.runpoints:outcomes` — and, where it picks, its `queue` part (§ 1.2, *The kind's pick*, rule 4), in a
   module that travels beside the job by its record (`runwrap.members`);
4. where the kind works between its points, its steps: verbs of its job's bundle — `<before> <deck>`, `<after>
   <deck> <output> --exit <rc>`, and, where it plans points into a container, `<pick> <deck>`
   (§ 1.2, *The kind's pick*), with its pick script's catalogue row — named in
   its record; each finds its point by its folder (`calcdirs.where`) and the point's entry in the index;
5. its kind on its engine, on the catalogue's index row (`runfiles.ROLE_POINTS`, `calculation`), and an engine whose launch block
   renders the report steps (SIESTA's).

Nothing in the walk, the index, the report steps, `status` or the monitor changes.

---

## 8. Each kind's own

- **A transport stage** ([`engines/transport.md`](?doc=engines/transport.md) § 2a.11): its points — a frame of the
  cited set and a voltage; a round, one voltage at every frame; the leads' surface Green's functions in the run's
  `tsgf/`, emptied as each round begins; a point that shares energies with a finished calculation's point ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 8).
- **A SIESTA vibration** ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md)): its phases — the relaxation,
  the force constants, the optical frames — and its `PHASES` table; its steps: the coordinates, the analysis, the
  frames planned, the pick of the call to run next, its plugin writing the result and the data file; a force-constant call continued
  over runs — where it goes on, and its parts, read whole ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6).
