# Trajectory viewer — watching an optimization run

**Role:** contract
**Domain:** web
**Companions:** [`web/results.md`](?doc=web/results.md) — the Results-tab shell that
hosts this viewer; [`web/presenters.md`](?doc=web/presenters.md) — how a run file
picks this viewer; [`web/molview.md`](?doc=web/molview.md) — the 3D viewer that owns
the movie; [`web/web-api.md`](?doc=web/web-api.md) — the `/api/watch/*` routes;
[`execution/running-a-job.md`](?doc=execution/running-a-job.md) — the run that
produces the file.

Open a geometry-optimization run on the Results tab and this viewer shows it as
a **3D movie of the relaxation, with live convergence plots** that update while
the run is still going. It lands here when you pick a `.molwatch.log`, a SIESTA
`.out`, or a `*_optim.xyz` file. It is a Results-tab viewer only.

**How to read this chapter.** For what you see and do: § 1 (the movie and the
force arrows), § 2 (the plots), § 3 (the targets, and what *converged*
means), § 4 (is it done) and § 6 (export). For the code: § 5 (the polling
and what a poll may change), § 7 (the routes and the module) and § 8 (the
tests).

## 1. What it is — it feeds the 3D viewer, and draws the plots

The trajectory viewer (`lib/trajectory/core.js`) doesn't draw the 3D scene
itself. It mounts the shared **MolView** viewer read-only
([`web/molview.md`](?doc=web/molview.md)) and *feeds* it the frames and the
per-atom forces. MolView owns everything you interact with in the 3D box — the
playback bar, the frame slider, the loop and speed, the unit cell, atom labels,
selection, and measurements. The trajectory viewer's own job is the **plots,
the run badge, the SCF line, and the live polling**.

Three force controls do belong to the trajectory viewer (they shape the arrows
MolView draws): a **scale** (Å per eV/Å), a **minimum** (hide arrows below a
force), and **exclude the held atoms** (the page's *Exclude frozen*: skip the
forces on the atoms the run held still, which only balance the constraint —
this affects the arrows only; hiding atoms in the 3D box is MolView's).

**It shows the file you opened, and a PySCF relaxation opens on its log.**
`/api/watch/load` returns exactly the file asked for. The Results tab's menu
offers a PySCF relaxation as one entry, its `.molwatch.log`: the log is the
run's master and absorbs the run's other files — the input echoed back and the
geometry reached (`<label>_initial.xyz`, `<label>_optimized.xyz`) and
geomeTRIC's stream (`<label>_<stage>_geom_optim.xyz`) — by the trajectory
presenter's `absorbs()` (`lib/inspectors/trajectory.js`;
[`web/results.md`](?doc=web/results.md) § 2.3, *The master absorbs its
satellites*). Absorption narrows the menu, not what can be opened: hand the
viewer the `.xyz` path and it renders the `.xyz`. The two differ by one frame
on purpose — measured, 6 frames for the `.molwatch.log` against 5 for the
`.xyz`. The log's first record is `step_index: 0, kind: initial_preview`, the
geometry as handed in, before any SCF, so it has no energy and plots as a
null; the `.xyz` carries geomeTRIC's iterations only. Both counts are right
for what they are; which you see is decided by which file you opened.

> **This is the trajectory surface, and there is no second one**
> *(the user, 2026-09-03, of the other trajectory viewers: "retire all of
> them")*. A relaxation and an
> MD run both arrive as frames with forces, which is exactly what this reads —
> a second viewer would be a second answer to *show me the frames*, and the
> thing that would actually differ (editing a trajectory) belongs to whatever
> writes one, not to the reader.

## 2. The four plots

Below the movie are up to four plots, each answering one question about the run:

| Plot | Shows | Answers |
|---|---|---|
| **Total energy** | energy vs optimization step | is it settling to a minimum? |
| **Max force** | the largest force vs step | is the geometry converging? |
| **SCF energy** | energy across the current step's SCF cycles | is this step's electronic loop settling? |
| **SCF residuals** | every residual the engine converges on, each in its own unit and against its own tolerance line (log scale) — SIESTA's dDmax and dHmax, a NEGF loop's dQ; PySCF's \|g\| and dE (§ 3) | is the electronic loop converging, on every test it must pass? |

Two of them hide themselves when there's no data (the SCF plots only appear once
a run reports SCF cycles), and the grid reflows to fill the gap. **Two rules
every one of them draws by, from the one chart theme** (`lib/plot-theme.js`):
a chart with more than one trace names them in a legend under its x-axis
title, its bottom margin grown to hold it (`legendBelow`), and every threshold
a chart is judged against is a dashed line labelled on itself at its right end,
on a linear axis or a log one (`thresholdMark` — Plotly places a label on a log
axis by its log10, a line by its value).

**A SIESTA run's max-force plot has two lines** — a thin dashed line for *all
atoms* (informational, the held ones included) and a solid line for the *free
atoms* (the convergence signal): SIESTA states both after every step, and with
nothing held the two lie on each other. A PySCF run that holds no atoms states
the one, and its plot has one line. **A TranSIESTA
device computes no forces** ([`model/parse.md`](?doc=model/parse.md) § 5d.5): its run carries none, so
there is no max-force line and no force arrow, and the plot's place says
*TranSIESTA does not compute forces in this run (it says they are wrong),
and so not the stress either* —
the reading pass's sentence, `runtime_info.forces_not_computed` *(the user,
2026-10-17)*.

**A cycle carries its `phase`, and the SCF plots draw the phases apart.** A
TranSIESTA device converges a periodic SCF for its starting density, then runs
the NEGF loop with open boundaries; the two energies are not on one scale (a
TranSIESTA device measured on 2026-09-25: 7 periodic cycles near
−437,029 eV, then 1000 NEGF cycles near −205,444 eV; its `.out` is
[`model/parse.md`](?doc=model/parse.md) § 5d.5's worked example), so
each phase is a trace on its own iteration axis, named in the run's words for
it — `runtime_info.scf_phase_words`, the engine's one declaration beside its
residuals (*periodic*, *NEGF*; [`model/parse.md`](?doc=model/parse.md) § 4a). The last is shown by default
and the SCF line (§ 4) names it; a run with one phase — every relaxation, every
PySCF run — draws one trace ([`model/parse.md`](?doc=model/parse.md) § 5d.5).

## 3. Convergence targets

The viewer reads the **targets the run was chasing** and draws them as green
threshold lines — so you can see how far the max force or the SCF residual still
is from the goal. You don't have to keep the input file around: the targets come
from the run's own **output**. A SIESTA run echoes them into its `.out` (the
`redata:` preamble), and a PySCF/geomeTRIC run — whose bare `*_optim.xyz` carries
no targets — gets them from the sibling `*.molwatch.log` the builder writes next
to it. The *Convergence targets* band above the viewer says beside its title which
of these it read them from ("from SIESTA input echo (redata:)", "from the run
log's header").
A run that relaxes nothing chases no force target, so none is drawn and no band
is shown: a SIESTA single point's or force-constant run's seeded log carries no
targets, because `prep` writes them only for a deck that relaxes
(`jobset/prep._seed_trajectory_log`) — and a force-constant run nudges atoms, it
relaxes nothing ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.1).

A summary band above the plots names the targets and the current distance. When a
value sits far above its target, the plot switches to a **log y-axis** so the
early approach is readable; as it converges the curve heads toward the line.

**The targets reach the page as said** *(2026-10-18)*: every watch answer
(`/api/watch/load`, `/api/watch/data`, an upload) carries `targets` —
`{source, force_tol_ev_ang, said: [[label, text], …]}` — composed by the
server from the run's `convergence_targets` through the log's one reader
(`trajectory_log.keys.targets_of`: the one stage's leaf of a nested block,
or SIESTA's flat echo as it stands) and the one table of the keys' words and
units (`keys.LEAF_ROWS`: *max |F|* in eV/Å, *rms |F|*, *max displ* in Å,
*rms displ*, *energy step* in eV, *max SCF iterations*, *geom steps cap*, each
reading as the table says: a count whole, a tolerance to three figures); the
page draws the rows and the threshold line from that answer and spells no key.

### 3.0 What converged means — two levels, every test at each

*(user, 2026-10-13: "contract document of what convergence conditions are
extracted, ploted and their meaning etc should be updated")*

| level | converged when | extracted from | drawn |
|---|---|---|---|
| **each SCF** — the electrons, inside every geometry step and every single point | **every residual the engine requires is below its tolerance in the same cycle.** SIESTA 5: dDmax ≤ `DM.Tolerance` **and** dHmax ≤ `SCF.H.Tolerance` (`read_options.F90`: both required unless the Harris energy is the criterion, which molbuilder never sets; both written in every deck, [`engines/siesta.md`](?doc=engines/siesta.md) § 3, row 8). A TranSIESTA device's NEGF loop: the same two at TranSIESTA's own tolerances, and dQ ≤ the charge tolerance where the run converges the charge. PySCF: dE ≤ `conv_tol` **and** \|g\| ≤ `conv_tol_grad` | each cycle's row of the output (the residuals); the criteria from the run's own echo — SIESTA's `redata:` lines, TranSIESTA's `ts:` echo, PySCF's read-back — into `runtime_info.scf_criteria` | the **SCF residuals** plot: every residual, each against its dashed tolerance line; the **SCF energy** plot beside it |
| **the geometry** — a relaxation | the largest force on a free atom is below the force tolerance (SIESTA's `MD.MaxForceTol`; geomeTRIC's criteria for PySCF) | each step's forces, free atoms and all atoms; the target from the `redata:` echo or the progress log's header | the **Max force** plot with its target line; the **Total energy** plot |

**The levels depend on each other.** A step's forces are computed from that
step's converged density, so an SCF stopped loose gives noisy forces and the
optimizer chases the noise — which is why molbuilder's density-matrix
tolerance starts a decade under SIESTA's own (`1e-5`, the item's help). **A
residual left off the plot is a test left unseen**: the plot draws every one
the engine requires, never one standing for the rest.

**Each SCF residual is judged against its own criterion, per phase** —
`runtime_info.scf_criteria`, `{phase: {residual: {tolerance, unit, required}}}`,
one structure for every engine. A line is drawn only for a criterion the run
requires (SIESTA's `Require H/DM convergence for SCF`). What each column of
SIESTA's SCF rows means, and a device's two loops, are
[`model/parse.md`](?doc=model/parse.md) § 4b:

| residual | measures | bounded by | read from |
|---|---|---|---|
| dDmax | the largest change of any density-matrix element between an iteration's input and output (dimensionless) | the DM tolerance | `redata: DM tolerance for SCF`, required when `redata: Require DM convergence for SCF = T`; TranSIESTA's `ts:` echo |
| dHmax | the largest change of any Hamiltonian matrix element (eV) | the H tolerance | `redata: Hamiltonian tolerance for SCF` (eV), required likewise; the `ts:` echo |
| dQ | a NEGF loop's charge error: the total charge's excess over the charge the cell should hold (electrons) | the charge tolerance | the `ts:` echo, `SCF charge tolerance`; required when it echoes `SCF converge charge T` |
| dE | PySCF's energy change between cycles (eV) | its energy tolerance | what the deck read back (`scf_conv_tol`) |
| \|g\| | PySCF's orbital-gradient norm — an energy (eV), not a force: dE over dimensionless orbital rotations | its gradient tolerance | what the deck read back (`scf_conv_tol_grad`) |

How each engine's criteria and residuals reach the plot:

- **PySCF states both tolerances in Hartree and requires both**
  (`scf.hf.kernel`); left unset, `conv_tol_grad` is derived as
  √`conv_tol` ([`engines/pyscf.md`](?doc=engines/pyscf.md) § 7.1). Both
  PySCF decks read them back off their solver into the progress log's
  runtime header (`pyscf/input.emit_scf_criteria_readback`), and the progress
  log's reader states them in eV, the unit of the residuals beside them, under
  the run's one phase, `scf` (`molwatch_grammar.scf_criteria`). A row that
  states no phase is judged in the run's one phase.
- **The residuals drawn are the ones the run declares** —
  `runtime_info.scf_residuals`, each engine's one declaration
  ([`model/parse.md`](?doc=model/parse.md) § 4a), which the SCF line (§ 4)
  and the transport report's convergence card read too; the page keeps no
  list.
- **Each is drawn in its own unit**, named in the legend (dDmax is a pure
  number; no one unit serves the axis), with the dashed line of each
  criterion the phase on screen requires, in the residual's colour. The
  summary band lists every criterion.
- **An energy change is a criterion only for PySCF.** Both engines' rows
  carry an energy change between cycles; only PySCF's is drawn as a
  criterion. PySCF's \|ddm\| — reported, bounded by nothing — is quoted by
  the run's report and not drawn.

## 4. Is it done, and how fast?

**First, the panel's own status line** (`#trajectory-status`, below the
badge, above the convergence targets). It carries what nothing else on the panel says: a load that was
refused and why, a viewer that could not mount, a poll that failed (until the
next poll is answered) — and, on
an ordinary load, only where the unit cell came from when the run supplied
it, and, for a force-constant call continued over runs, which runs its
steps came from, the server's sentence as sent (below). It is otherwise empty. It does not repeat the file's modification time or a
frame count — the badge above carries the run's time, and the frame bar its
frames.

The **run badge** reads **the run** the file belongs to — the state the server
sends with it ([`web/results.md`](?doc=web/results.md) § 4.1), the one the Run
panel and `jobset status` read: *Finished*, *Stopped* (failed — the reason
beneath: the output's own stop where it states one, else the run's own words,
such as *stopped before its end: no exit recorded*), *Queued*, *Not launched*,
*Not run* (a point its run's walk ended before starting: over, and never
started), *Left out* (a point its run's pick never chose: over, and never
started, the kind's reason beneath), *Record unreadable* (the reader's own words beneath, naming the file and the
way out), else *Running*. A file that belongs to no run — an upload — is read by its own
ending (`run_state`, [`model/parse.md`](?doc=model/parse.md) § 2b): `ended` is
*Finished*; an ending that did not reach its end *Stopped* — the server says
which (`data.stopped`, from the one door's two, `_run_ending.FAILED_STATES`:
`stopped`, `out_of_memory`); `unknown` -- a plain structure file, which states none -- no badge, anything else *Running*.
*(Reading the run, not the file alone, keeps the badge and the Run panel
from disagreeing while a job still derives its result after its output
ended.)* It carries a detail line beneath it with two different facts:

| detail | reads | where it comes from |
|---|---|---|
| **when** — "ended 14:32" | a *time of day* | for a run that has stopped moving, the end its output states — SIESTA's `>> End of run`, `run_end_local` — else the run's own per-step clock, else the file's modification time |
| **total** — "total 2h" | a *duration*, said by the one span rule ([`web/ui-contract.md`](?doc=web/ui-contract.md) § 4) | a run that has ended: its own length, the engine's wall time from launch to exit its record states — the Run panel's — served with the run's state (`runstatus.run_answer`; [`web/results.md`](?doc=web/results.md) § 4.1), none where its record states none; a run still going, or a file of no run: how far into the run its last step was — none where no step states a clock (a SIESTA `.out`) |

**Those are two separate readings and neither substitutes for the other.**

- **A PySCF run** writes a real timestamp into its `.molwatch.log`, so it can
  say when.
- **A SIESTA `.out`** states the time of day only at the run's two ends
  (`>> Start of run`, `>> End of run`), and no step carries a clock: its
  `timer:` lines time its routines — *IterSCF* is printed once, after the
  run's first SCF iteration, with that iteration's time (a TranSIESTA device
  prints `TS` too, after its first NEGF iteration). So an ended SIESTA run is
  dated by its own `>> End of run` — the node's clock, shown as written, since
  a time with no zone cannot be converted — and only a running one falls back
  to the file's mtime, the one evidence there is of its latest line. The two
  ends are in the run record too ([`model/parse.md`](?doc=model/parse.md)
  § 5d.2).
- **The mtime is when the FILE last changed**, which a copy moves, so a run
  that states its end is dated by that end, never by the mtime: a run copied
  three days after it ended would otherwise read "ended" at the copy's time.
- **An engine with no clock says so.** The parser says *"this engine cannot
  tell you the time of day"* rather than handing over its elapsed seconds: a
  duration handed over as a time of day shows a run six minutes old as
  **"last result Dec 31, 5:06 PM"** — six minutes after epoch zero
  ([`model/parse.md`](?doc=model/parse.md) § 2a).

**The SCF line** says where the electronic loop is: the step, the SCF cycle and
its iteration count, the residual and ΔE, and for a device its phase (§ 2).
**Its words are the engine's record's**: the line's heading (*SIESTA DFT SCF
progress*, *PySCF SCF progress*), the word its steps are counted by (*CG/MD
step*, *Geom-opt step*) and what the panel says before the run's first energy
— each engine's `viewer_words` in the engine table, served with the file
(`/api/watch/load`'s `viewer_words`); a run no engine declares, the panel's
neutral *SCF progress*. The page branches on no engine's name.
**The step is SIESTA's number; the frames are not the steps** *(the person,
2026-12-21: no change, said here)*. A SIESTA run's SCF line and its energy
and force charts number a step as SIESTA does, from 0 — its `.out`'s
*Begin CG opt. move = N* — while the frame bar counts frames from 1
([`web/molview.md`](?doc=web/molview.md) § 11.5). A relaxation's frames are each step's
geometry and, after the last, the geometry the run ends on (*Relaxed* or
*Final (unrelaxed) atomic coordinates*), which carries no energy, forces or
SCF of its own: the road's H2 relaxation, steps 0–6, shows *CG/MD step 6*
beside 8 frames, its eighth the seventh's geometry. A force-constant call
continued over runs numbers its steps as the call's (below).

**A force-constant call continued over runs shows the whole call** *(the
person, 2026-12-22: "for fc calculation, all position and the fc
calculation for each movement of atoms should show up in the result tab")*.
When a force-constant call stopped at its time limit and a later run
continued it ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6,
and its example), opening that later run's `fc` shows the whole
call, numbered 0, 1, 2, … as if one run had made it all: from the runs
before it, the steps its force constants are read from — the reference, then
each atom's six movements, up to where the next run took over — and then
every movement of the run opened, as it made them: each as it finishes, the
one in flight, or the one it stopped inside; its own reference step is a
frame only while it is in flight, as the call's next step (below), and none
once it ends. In the example, run-1's `fc` shows 73 frames, steps 0–72:
run-0's reference and its 48 movements of the first 8 free atoms (steps
0–48), then run-1's 24 movements of the last 4 (steps 49–72). The status line
says *steps 0–48 from 01_freq/run-0/fc; the rest this run's* — while run-1's
own `.out` numbers its movements from 1 again.
A relaxation continued is not joined: each run shows its own steps, its
last geometry what the next run takes.

- **Movements made twice are shown once.** Run-0's movements of the atom
  it stopped in (3 of the 9th atom's six, in the example) are not frames;
  run-1's, which made that atom again whole, are.
- **The step in progress is numbered as the call's next step.** While
  run-1 converges its own first SCF, that step is the call's step 49, in
  flight — listed as a step in progress is, kept out of the plots, the SCF
  line and its charts showing it; once it ends it is no frame — the
  reference shown is run-0's, the same geometry — and run-1's first movement
  is step 49.
- **Each run shows the call up to itself.** Run-0's `fc`, opened, shows its
  own 52 steps — the reference, 48 movements of 8 whole atoms and 3 of the
  9th, the 3 that run-1 makes again — and the movement it stopped inside,
  *Stopped*. While run-1
  works, its movements appear one by one after run-0's 49 frames. A later run that took the call over — run-2, after the optical
  calls ran out of time — shows the call it took over, its status line
  *steps 0–48 from 01_freq/run-0/fc, 49–72 from 01_freq/run-1/fc*. A call
  one run made whole, or a call that started over, shows its own steps and
  no such line, as does a run whose earlier run's output no longer reads.
- **The rest of the panel is the opened run's own**: the badge, its times,
  the rate, the stop reason and the notes.
- **How it is read.** Each run's output is read by its own parser, and one
  view joins them, `runstatus.point_steps` — floor 6, over the run door,
  beside `run_answer`. The watch route asks it each time it parses, and a
  notebook's `read_steps` asks it too, so the tab and the notebook give one
  answer
  ([`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md)
  § 7). The view composes the status line's sentence once: the watch
  answer carries it as `parts_said`, and the page shows it as sent
  ([`web/web-api.md`](?doc=web/web-api.md) § 5c, `/api/watch/load`).

**Its rate is not its own.** Seconds per iteration have one source, the
SCF-timing instrument, one phase at a time
([`model/parse.md`](?doc=model/parse.md) § 5c): the server reads the run's
timing log with the output it belongs to, through the reader the run record
reads it by (`parse.dirs.record.scf_timing_of`), and the line shows the
figure for the phase its current row is in — the number the Run panel shows,
spelled by the same helper (`lib/time-ago.js`'s `measuredSeconds`,
[`web/ui-contract.md`](?doc=web/ui-contract.md) § 4;
[`web/results.md`](?doc=web/results.md) § 3a). The memory cap a PySCF run's
script set is said in the one spelling of a size, the server's
(`memory_cap_words`, `units.size_words`). A PySCF run's rows are stamped by
its deck, in its progress log, and timed by the same rule; an output read alone
has no stamped rows and shows none. A rate is never computed from a
timestamp: a PySCF log carries epochs, and a date divided by a count is not a
duration.

A **stopped** run — a crash, SIESTA stopping because its SCF had to converge
and did not, a kill its monitor saw — settles like a finished one: the badge
shows **Stopped**, with the reason beneath, and the polling stops
([`web/results.md`](?doc=web/results.md) § 4.1). A run that reaches its end without
converging, where its deck allows that, is **Finished**: convergence rides
beside the badge, never inside it ([`model/parse.md`](?doc=model/parse.md)
§ 2b: convergence is reported, never a verdict).

## 5. Live updating

The viewer **loads once** (`POST /api/watch/load`), renders, and then — while
the run is live, queued or running — **polls every 15 seconds**
(`GET /api/watch/data`). Each poll sends the last timestamp it saw and the file
it shows, whole — so a server restarted under an open viewer, which holds no
file, takes that one up as a load would, and the viewer goes on without a
reload *(the person, 2026-12-07: "option 1")*; the server
replies "nothing changed" with how the run is doing (and the viewer waits, or
stops once the run is no longer live), or "here's the new data" (and the viewer
appends the new frames and redraws only what moved). How the run is doing is
the server's answer, from the one door, and the file the viewer stops on is the
file's last ([`web/results.md`](?doc=web/results.md) § 4.1).

```mermaid
flowchart TD
  P["you pick a run in Results"] --> LOAD["POST /api/watch/load — the server parses it, and says how the run is doing"]
  LOAD --> R["render: the 3D movie + the four plots + the badge + the SCF line"]
  R --> Q{"is the run live? — queued or running"}
  Q -->|"no"| DONE["no polling — Finished, Stopped or Not launched"]
  Q -->|"yes"| POLL["every 15s — GET /api/watch/data with the last timestamp and its file<br/>unchanged → how the run is doing · changed → append frames + replot"]
  POLL -->|"the run is no longer live"| DONE
  POLL -.->|"still live"| POLL
```

Appending is the cheap path: the movie keeps playing, the camera holds still,
and your frame position stays put (if you were watching the newest frame, it
follows the tail). **A poll that does not provably extend the movie rebuilds
it** from the whole series instead, and you see the brief "Updating view…"
overlay. That is the poll that turns a **single**-frame load into a trajectory
(an append to a movie not yet made is a rebuild,
[`web/molview.md`](?doc=web/molview.md) § 10.10), and every poll that is no
provable continuation of the frames the viewer holds (`canAppend` in
`lib/trajectory/core.js`):

- the atom count or the cell changed;
- the frames shrank;
- the last frame it holds was rewritten — the step in flight at the last
  read, now finished;
- the movie's frame count is not the one the viewer recorded — an append that
  did not land.

A poll that only appends frames appends them, and one that brings nothing new
touches nothing in the movie. **The rebuild is the host
replacing what its viewer shows**: the viewer is MolView mounted read-only,
which takes a second install only when its host says it means it
([`web/molview.md`](?doc=web/molview.md) § 9.4, `enforce`), so every install this
viewer makes says so.

**Coming back to the tab asks once.** A page shown again from the browser's
cache, or a tab made visible again, sends one `GET /api/watch/data` at once —
live run or not — so a frame written while you were away shows within one
round trip rather than at the next 15-second tick, and a page restored from
the cache never keeps the frames it held when you left. It
is one ask, not a restart of polling: a run no longer live is still not polled.
Coming back is the page turning visible, the one event the viewer listens to,
as the Results tab's picker does ([`web/results.md`](?doc=web/results.md) § 2.1,
*Come back to the browser tab*).

**Refresh is a clean reload**, not a nudge: it re-runs the whole load, so the
movie opens again at its newest frame, as a load opens it, and the camera
refits — the same reset a file-switch does, by the Results tab's rule
*Reload = open the same file again*, with its two guards (a late reply from a
previous file never paints into the current view; partial frames are listed
but kept out of the plots): [`web/results.md`](?doc=web/results.md) § 4.

### 5.1 Omitting a field and clearing it are different answers

A poll's reply is applied field by field, and **a field the server leaves out
is kept, not cleared** — `undefined` means *no news*. Clearing something takes
an explicit `null`.

That is what lets the two calls carry different amounts. The **load** always
sends frame 0's envelope, `structure` — the structure once, with what the run
says about it: the labels its deck declared, its box (the output's lattice,
else the deck's record) and its `info` — composed by the server from the run's
one view ([`web/web-api.md`](?doc=web/web-api.md) § 1, *the structure sent once*). A **poll** always
omits it, because that answers *what does this directory say about the
structure it ran on?*, and that does not change while frames arrive. A poll
that sent it anyway would rewrite it on every tick; a poll that sent it as
`null` would erase what the load recovered.

An uploaded file has no run directory to search: its envelope is its own
frames and the lattice the file states, and its `notices` say nothing of a
run.

## 6. Export

A run's steps and each step's SCF cycles are the calculation's: its
**Export**, in the Results tab's top line
([`web/results.md`](?doc=web/results.md) § 1.1), hands them over — every run's
steps on one grid and each step's SCF rows, as NetCDF or as tables
([`model/datafiles.md`](?doc=model/datafiles.md) § 9.5) *(the user,
2026-11-17: "Into the calculation Export")*. Each of the viewer's four charts
— the energy, the largest force, the SCF energy and residuals — carries its
own Export besides: its picture, and the numbers it draws, as it draws them
([`web/results.md`](?doc=web/results.md) § 1.2).
The calculation's Export keeps each run's own steps — a force-constant call continued over
runs is exported run by run, as its runs made it, where the viewer (§ 4)
shows the call whole.

## 7. Under the hood, briefly

- Two endpoints: `POST /api/watch/load` (parse a run) and
  `GET /api/watch/data?path=…&mtime=…` (poll for growth, naming its file) — see
  [`web/web-api.md`](?doc=web/web-api.md) § 5c. Beside the parse, each answer carries
  the engine's words (`viewer_words`), and its `data` whether the file's own
  ending did not reach its end (`stopped`) and the run's memory cap in words
  (`memory_cap_words`). A folder handed to the load opens the
  file the run door picks (`runs.openable`); a folder whose result is no
  trajectory — a transmission run's, its calculation's report — is refused
  naming that file and the Results tab, which shows it.
- **One file is watched at a time, its parse kept with its mtime.** The server
  holds the current file's parse and the mtime it was read at
  (`blueprints/watch.py`, `_state`); a poll whose file has the same mtime is
  answered from it, and a file whose mtime advanced is parsed again whole — a
  force-constant call continued over runs with its earlier runs' outputs, which
  have ended, joined to it by floor 6's view over the run door,
  `runstatus.point_steps` (§ 4) — their parses kept with their mtimes as the
  current file's is, so only the growing file is parsed again.
- The viewer is a small **state machine** (idle → loading → loaded / watching →
  error). All the "which state resets what" rules — why a file-switch clears the
  view but keeps your preferences, why Refresh is a full reload — live in that
  machine; [`web/results.md`](?doc=web/results.md) § 4 has the plain-language summary.
- **How the module is wired.** The trajectory viewer's `lib/trajectory/core.js`
  loads as an ES module, imports MolView, and keeps its body an IIFE — a
  function that runs once, as the script loads — which publishes
  `window.molbuilder.trajectoryInspector` for the classic adapter
  `lib/inspectors/trajectory.js`, a plain (non-module) script that registers it
  with the Results tab's viewer registry. Such a module is a **hybrid**
  ([`web/overview.md`](?doc=web/overview.md) § 4); the registry is
  [`web/presenters.md`](?doc=web/presenters.md).

## 8. Test map

- `test_siesta_run_in_the_viewer_e2e.py` — § 4 on a SIESTA relaxation the road
  makes: the SCF line's rate is the run record's (the timing log, one reader),
  and the badge dates the run by its `>> End of run` and says its *total* as
  the record's engine wall time, in its folder; and every
  element the viewer draws into, looked up on the panel the server sends,
  answers — one element, at the moment it is asked, as the run opens and as
  § 1's three force controls are used.
- `test_coming_back_to_the_tab_e2e.py` — § 5's one ask on coming back: a
  page restored from the back/forward cache makes one scan and one
  `/api/watch/data`, and a tab made visible again sends `/api/watch/data`
  at once.
- `test_the_viewers_follow_a_real_run_e2e.py` — on what the server said of
  real runs: § 4's badge and § 5's follow read the run the server sends (the
  settle, and a quiet poll's answer — [`web/results.md`](?doc=web/results.md)
  § 10 lists the server's half); § 5's rebuild reaching the read-only viewer,
  the viewer's own `rebuildModel` against MolView's real read-only model as a
  real run grows; the two clocks, on real answers — the badge's "when" reads
  the timestamp series and a running run's "total" the duration series,
  neither standing in for the other, an ended run's "total" its answer's
  engine wall time; and § 1's one entry per run
  (`test_a_run_is_one_entry_whatever_its_label_looks_like`): the real
  trajectory presenter's `absorbs()` keeps one entry for a PySCF relaxation,
  its `.molwatch.log`.
- `test_siesta_vibration_e2e.py` — § 4's whole call, on a force-constant
  call the road stops and a later run continues: the later run's frames are
  the call's, `parts_said` names the runs they came from and the status line
  shows it, the
  stopped run shows its own steps, and a notebook's `read_steps` gives the
  same steps.
