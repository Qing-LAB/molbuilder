# Monitor plugins — keeping a run's results and summary current

**Role:** contract
**Domain:** execution
**Owns:** the work done because something happened to a run — the events, the table that says which plugin runs at which event, what a plugin may do, the run's summary and who may write it, and what showing a run reads.
**Read with:** [`execution/run-reports.md`](?doc=execution/run-reports.md) (what the monitor samples and the messages it sends) · [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) (how points are walked and judged) · [`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2 (a run's state) · [`model/parse.md`](?doc=model/parse.md) (the readers) · [`execution/job-system.md`](?doc=execution/job-system.md) § 5.3 (`jobset consolidate`)

**Status:** built; what is left is [`plans/plan.md`](?doc=plans/plan.md), *What runs next*, item 2.

> *The user, 2027-01-01*: *"the monitor is a framework … using that as a mechanism to do the correct
> cleanup/maintainance/report"*; *"through a unified api … a consolidated report/summary without having to work
> through every point every time we visit the dir"*; *"the decision on running a script/plugin during monitor's
> wake up time should be very straightforward and defined by config"*; *"can't we make them appendable"*; *"with a
> .lock we can avoid anyone else to overwrite it accidentally and can only enforce it through consolidate verb"*.

## The short version

- Five **events** can happen to a run. A table in the configuration says which **plugin** runs at which event, how
  often at most, and for how long at most. The monitor decides nothing else.
- A plugin turns what the engine wrote into the run's own records, **reading each point once**, and reads an
  engine's file only through the parser module.
- The run's **summary** is one file that lines are added to. It holds the facts of the run's result and what its
  plugins could not read. How each point stands is the run's index, which the job already keeps. Every view reads
  the two; none walks the points.
- **One writer at a time**: a job holds a lock on its run's summary and results, and `jobset consolidate` is the one
  way past it.
- No plugin can stop a calculation.

---

## 1. The runs there are

A run has one of two shapes, and a calculation is one or more stages of them.

| calculation | its stages | each stage's run |
|---|---|---|
| optimization, SIESTA or PySCF | one, or several, each continuing from the one before | **a run of one** |
| vibration, PySCF | one (`freq`), or more a person adds | **a run of one** |
| vibration, SIESTA | one (`freq`), or more: a displacement sweep, *Refine Raman* | **a run of points**: relax, force constants, optical calls |
| transport: seed, leads | linked: each takes files from the ones before | **a run of one** |
| transport: device, transmission | linked, as above | **a run of points** over frames and voltages; for one frame at one voltage, **a run of one** |
| a benchmark of a stage | its trials, side by side | **a run of one** each |

- **A run of one** is one engine run, with one output. **A run of points** is one launch whose job runs the engine
  many times, each time in a folder of its own ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md)).
- **Several stages are not a third shape.** Each stage has runs of its own, and its newest is the one that counts.
- **Groups and sequences change nothing here.** Each member stage has its own folder, run script, monitor, launch
  record, summary and lock. When a job carrying several stages is killed, each is read by its own records: one that
  finished says so, the one at work shows what it had, and one not reached has not started. A sequence launches its
  later groups from inside its job, and *filled* (§ 2) happens there, through the same function.

**Four levels, two small files a run.** A *point* is its entry in its run's index. A *run* is its index and its
summary. A *stage* is its newest run. A *calculation* is its stages, in order. A vibration of two stages and 300 calls
is therefore shown from four files. What a kind adds up across its stages stays `summarize task`'s, asked by a person.

## 2. The events

| event | when | who raises it |
|---|---|---|
| `filled` | a run's folder is filled and its job not sent yet | launch |
| `step_finished` | the engine finished a step of its work: a geometry step, or an SCF where there is none | the monitor, on a wake |
| `point_ended` | a point's end and its conclusion are recorded, or its planner planned further points | the point's run script |
| `ended` | the run's work is over: a run of one's engine stopped, or a run of points' index is closed | the script that ends it |
| `asked` | a person asks for a rebuild | `jobset consolidate`, or *Rebuild* on the Results tab |

- **`point_ended` and `ended` do not wait for a wake.** The next point would already be running, so the job's own
  script raises them, through the same function and the same table, **after the point's conclusion is written**: a job
  killed while a plugin works leaves a point that reads as it ended.
- **A job killed at its time limit raises nothing more.** Its records stand as its last event left them, and its
  state is the run door's answer as for any run: the scheduler asked once, the ending written once in the launch
  record ([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2). § 7 says how a view
  reads the points of such a run.

## 3. The table

One entry for each plugin, in the kind table (`data/kind_table.toml`): a pair's own under its pair, and the one
every run has under `every_run`.

```toml
[every_run.plugins.summary]                 # every run's summary (§ 5)
run     = "molbuilder.run_plugins:summary"
when    = ["filled", "step_finished", "point_ended", "ended", "asked"]
every   = "1m"
timeout = "30s"

[vibration.on.siesta.plugins.spectrum]      # a SIESTA vibration's result
run     = "molbuilder.spectra.siesta_vibration:add_calls"
when    = ["filled", "point_ended", "ended", "asked"]
timeout = "5m"
```

| key | what it says | left out |
|---|---|---|
| `run` | the plugin, `module:NAME`; one that runs in a job travels with it | refused |
| `when` | the events it runs at, from § 2 | refused |
| `every` | at `step_finished`, the shortest time between two runs of it | at every one |
| `timeout` | how long it may take in a job before it is stopped | refused |

**What happens at an event**, the same wherever it is raised:

1. take the entries whose `when` names the event, in the table's order, the pair's before `summary`;
2. leave out one whose `every` has not passed;
3. run each in turn, each stopped at its `timeout`;
4. add what each answered to the summary.

Prep copies the entries into the job's folder, so a job keeps the table it was prepared with. A key the table does
not know, an event outside § 2 or a plugin that does not resolve is refused by prep, naming the entry.
A benchmark's trial measures a run and computes no result of its pair, so its table holds what every run has alone.

## 4. What a plugin may do

1. **It is handed the run, the event, and at `point_ended` the point.** It asks nothing of a person or a page.
2. **It does only what is missing.** It compares what the run holds with what its records hold, and adds the rest.
   So the same call adds one new point, catches up after a failure, and at `asked` starts from nothing. Run twice,
   it changes nothing the second time.
3. **It reads each point once**: when that point ends, or as launch hands it over. One that did not read is read again
   at the next event, and a vibration's force-constant call again each time its result is written. Only `asked` reads
   them all.
4. **It writes only the run's own results**, through the writer that owns each file. It never writes a deck, an
   engine's file, another run, or the summary: it returns its entries, and the framework adds them.
5. **It never stops a calculation, and never changes how one ended.** A plugin that fails, or is stopped at its
   `timeout`, is logged and said in the summary, and the next event tries again. A run whose points are done is
   *finished*, its result written or not; a result not there is said beside the state, with `jobset consolidate`
   named.
6. **It deletes nothing.** Emptying scratch is `jobset scratch`, on a person's word.

**The result is the plugins' alone**: no kind has a step that writes it, so nothing writes it twice and nothing
counts a failed write as a failed calculation *(the person, 2027-01-01, in place of the finish step agreed on
2026-12-09, before `consolidate` existed)*.

**A plugin is not a kind's step.** A kind's `steps`
([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 2.1) are part of the calculation: they write a
call's coordinates, plan the optical calls, pick the next one, and their failure is the point's. A plugin only
records what was computed.

### 4.1 An engine's file is read through the parser module, and only there

A plugin never opens an engine's file, spells its name or matches a line of it. It asks for the file **by its
role**, at one door, and gets typed data or a stated reason:

- the file catalogue's row names the reader of each role (`reads`,
  [`model/parse.md`](?doc=model/parse.md) § 5.5);
- the data goes out through the existing writers of each data file ([`model/datafiles.md`](?doc=model/datafiles.md)).

Each reading has one of six outcomes, the same for every plugin and every engine. Every outcome but `read` is added to
the summary with its point, and `jobset status` and the Results tab show it in the same words.

| outcome | what it means | what follows |
|---|---|---|
| `read` | the data is whole | it is added |
| `missing` | the engine did not write the file | said; the point's other files are still read |
| `incomplete` | the file stops short | said; nothing of it is used as if it were whole |
| `refused` | the reader cannot read it | its reason said; the other points are kept |
| `mismatch` | it reads, and does not fit the other points, as another grid of photon energies | both values said; that point is left out of the data |
| `error` | anything unexpected | its type and words said and logged; the run goes on |

A point whose file did not read is still a finished calculation. The next event asks again, and so does
`consolidate`.

## 5. The run's summary

`<stem>.summary.jsonl`, in the run's folder: one line for each thing that happened, **added at the end and never
rewritten**. A line written as a job is killed can only be cut short; a reader passes over it, and the next writer
starts on a new line.

| a line about | says | the key it is read by |
|---|---|---|
| the file | its schema, the run, who started it and when: the first line | — |
| the run's result | its facts, as numbers and names: the steps done and the force aimed at, the number of modes, the phases held | the newest wins |
| a plugin | why it failed, or the outcome of a reading that was not `read` (§ 4.1), with its point; a later success is a line too | the newest for that plugin and point wins |

Every line carries its time. A line that would repeat what the newest of its key says is not added.

- **It holds facts, never sentences.** Each pair names its facts once (`result_facts`, a part that travels with the
  job); the `summary` plugin asks it. At `step_finished` it is handed what the monitor has already read — but by a point's
  monitor, whose run's facts are in its result file; at every other
  event it reads the result's own file, or, where the kind has none, the output once, by the monitor's own reading
  pass. The line
  a person reads is composed when it is shown, by the pair's `result_line` and `no_result`
  ([`web/results.md`](?doc=web/results.md) § 2.4), from those facts, the index and the run's state. So a sentence
  such as *it is still running* is never left behind on a job that was killed.
- **How a point stands is not in it.** The run's index has it, written by the job's own steps
  ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 2.3); a second copy could only go out of date.
- **It is derived.** Nothing in it is found nowhere else, and `consolidate` makes it again from the run.

**The results are kept the same way, each by how it changes:**

| what | how it is written |
|---|---|
| what is computed once: a vibration's modes, frequencies and force constants | once they are known, again when the calls to come are planned, and at the end. Not at each call |
| what grows with each point: the optical spectra | the new call is added to a copy of the data file, and the copy takes its place. A reader always meets a whole file, and a job killed meanwhile leaves the last one |
| how far the run is | the run's index, by the job's own steps |

So the phase a result states for work still under way is read beside the index, through the one door that answers
where each phase stands (`spectra.results.phases_of`, [`engines/vibration.md`](?doc=engines/vibration.md) § 4.9).

## 6. One writer at a time

`<stem>.summary.lock`, in the run's folder, says that a job keeps this run's summary and the results its plugins
write: the job's number, its machine and when it took it. **Only a job holds it**, and only that job's own monitor adds to the summary as
steps finish: `molbuilder monitor`, which a person points at a run, takes no lock and writes nothing of the run's
result or summary. Reading needs no lock.

| moment | the lock |
|---|---|
| launch fills a run | none: the job is not sent yet, and nobody else writes there |
| the job starts | the job takes it, whatever is there |
| the job ends normally | the job releases it, after `ended` |
| the job is killed | it stays, naming a job that is gone |

**`jobset consolidate` takes no lock. It looks at the one there:**

| the lock | `consolidate` |
|---|---|
| none, or its job has ended | rebuilds, without asking |
| its job is still going, or cannot be asked about from this machine — launched from another, and the run still reads live | stops, and names the job |
| the same, with `--force` | rebuilds all the same |

- **It names each file of the run that did not read**, under the stage's line, and writes the result without it. With
  no result to show, that is the failure it reports, and so is a run whose own records do not read.
- **A lock is never believed alone**: whether its job is going is the run door's one answer
  ([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2), the one `jobset status` shows.
- **A rebuild writes new files beside the old ones and puts each in its place once whole.** Interrupted, it leaves
  everything as it was, and nothing to clear. It runs in molbuilder's own process, never inside a job.
- **A point that ends during a forced rebuild** may be missing from the files the rebuild puts in place. The job's
  next event adds it (§ 4, rule 2); after the last event, `consolidate` does.
- **Inside one job**, a point's monitor and its run script take turns on the file, as they do on `notified.json`
  ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.5).
- **A run prepared before this release** carries no plugins, so it has no summary and no lock, and none is written
  for it by launch or by `consolidate`. It is shown from its index, and its line from its own files. `consolidate`
  writes its result at any time, also while it runs, and again after it ends, since its job writes it at most twice
  ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8).

The lock guards against accidents by molbuilder's own programs, not against a file changed by hand.

## 7. Showing, and acting

| | reads |
|---|---|
| **showing**: `jobset status`, the ladder, the Results tab, Task setup, the Jobs tab | the run's index for its points, its summary for its result's facts, and the run door for whether the run is going |
| **acting**: launching again, a hand-over, a gather, a citation, `consolidate` | the run's own files, each point judged by the one done rule |

**How a view reads a point** — the index's entry, and whether the run has ended; the first row that fits decides:

| the index says | the run is still going | the run has ended |
|---|---|---|
| taken over | done, unless its own step failed here | the same |
| left out, or not run with a reason | as written | as written |
| ended | finished, not done or failed, by the one done rule | the same |
| started, not ended | running | **failed**, where it was stopped |
| not started | queued | not run |

- **It opens two points' folders at most**: the one at work or stopped, which also tells whether the run has ended
  where no record says so yet, and the first one short of done, whose own words say why. For the others it checks
  that each file a done point must hold is there, and opens none. `status` of one stage also reads the one-line start
  record of each started point whose start the index does not hold.
- **The ladder's list of every point** ([`web/results.md`](?doc=web/results.md) § 2.4) names each one's files by the
  rules one folder is asked by, and asks of the file a point opens only whether a parser takes it. Its *check report* compares decks once for each folder prep
  wrote: a planned point's deck is its container's, so a hundred optical calls are one comparison.
- **The index can be seconds away from the files**: a point killed before its first stamp reads *not run*, and one
  killed between its end and its conclusion reads as it ended. An act reads the files, so it is never misled.
- **A transport run copied in from a finished calculation** holds that calculation's index, whose points can be more
  than this one describes or named otherwise
  ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 6). It is shown from its points' own files, as
  an act reads it.

What a view shows can be behind. It can never make a launch take a wrong point.

**Two examples:**

- **`jobset status` on a vibration of 145 Raman calls.** It opens each stage's newest index and summary,
  asks the scheduler once, and opens the folder of the call at work.
- **Opening that stage's folder in the Results tab.** The page reads the index, the summary, the modes
  and the one data file. The Raman at the laser a person picks is computed from that data file as it is opened. No
  finished call's output is read. An optimization's step plots still come from its output, since those are the output's own contents.

## 8. What it costs a calculation

Measured on 2027-01-01, on a copy of a gold junction's vibration with 51 optical calls of about 23 minutes, on a
local disk.

| | measured |
|---|---|
| writing the result by reading all 51 calls again | 10.2 s, growing with every call |
| reading the new call alone: its spectrum, its eigenvalues, its output | 0.16 s |
| starting Python, with numpy | 0.2 s |
| a run's plugins as its 51st call ends, both, each in its own process | 2.4 s: `spectrum` 1.5 s, `summary` 0.9 s, most of it Python loading their modules |
| the same at the run's end, its result written with them | 3.4 s |
| `consolidate`, every call read again | 10.7 s; the first time in a new process, 16 s |

- **In a run of points** a plugin runs after one engine run and before the next. It takes no core from the engine;
  the allocation waits for it. Reading each point once keeps that wait nearly the same at the last point as at the
  first.
- **While an engine runs** only the monitor works, at the lowest priority (`nice` 19). A plugin at `step_finished`
  is handed what the monitor has already read and reads no output again.
- **No plugin in a job asks the scheduler anything.**

**What showing it costs**, the same run, the same day, the same disk: its two result files open in 0.27 s together;
going through its 51 calls' folders takes 0.4 s and lists or opens files hundreds of times, which grows with every
call and weighs most on a cluster's shared disk; reading its index and checking each call's file takes 0.003 s.
As built, no view of it opens more than one of its points' folders: `jobset status` takes 0.14 s and opens none, the
ladder 0.5 s, its run's folder 0.24 s; each opened 52 before, the ladder in 2.9 s.

## 9. Where each piece lives

| the question | the answer |
|---|---|
| raise an event | `run_plugins.raise_event(run, event, point=None)`, the one entry: in the job from the monitor's bundle, here from molbuilder |
| the table, checked | `kind_table.plugins_of(kind, engine)` |
| the lock | `run_plugins.take(run)`, which a job's writers ask before they write; `run_plugins.keeper(run)`, the job that keeps the run, which `consolidate` asks |
| a run of points as it is shown | `continuation.points_shown(calc, stage, run)` → the same `PointsReading` as an act's `read_points`, composed by § 7's rule |
| add a line, read a summary | `run_plugins.add`, `run_plugins.read_summary` |
| read an engine's file by its role | the parser module's door over the catalogue's `reads` ([`model/parse.md`](?doc=model/parse.md) § 5.5) |
| rebuild | `materialize.consolidate`, raising `asked` ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.3) |

**A new kind** declares its result's facts and its one line, and a plugin if its engine writes no result itself. **A new plugin** is one
function that keeps § 4 and one entry in § 3's table. The monitor, the walk, `status` and the pages do not change.
