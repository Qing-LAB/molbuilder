# Vibration on SIESTA — one run of points: relaxation, force constants and Raman

**Role:** contract
**Domain:** engines
**Sub-document of:** [`engines/vibration.md`](?doc=engines/vibration.md) — its master, the
vibration calculation on both engines; this document is its SIESTA route's
one run (the master's § 5 holds the route's force constants, deck, result writer,
displacement sweep and the modes for the current).
**Companions:** [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md)
(a run of points: its words, data, operations and doors — the rules every
such run keeps); [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) (this run's Raman: how far each optical call pushes,
the strength at a laser, Raman in steps);
[`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
(the method of the optical calls); [`engines/siesta.md`](?doc=engines/siesta.md)
(the deck writer); [`execution/job-system.md`](?doc=execution/job-system.md)
§ 5.4 (one hand-over); [`execution/run-reports.md`](?doc=execution/run-reports.md)
(the run's events); [`web/results.md`](?doc=web/results.md) and
[`web/trajectory.md`](?doc=web/trajectory.md) (the run on the Results tab).
**Open items:** [`plans/plan.md`](?doc=plans/plan.md).

This document owns what a SIESTA vibration's one run is and does, call by
call: its shape (§ 1), its folders and files on disk (§ 2), how the walk
joins its phases (§ 3), the one deck writer (§ 4), a call that does not end
normally (§ 5), a launch again — warm, the calls done taken over, a
force-constant call continued over runs (§ 6) — the records and the run's
state (§ 7), the monitor (§ 7a), the result it writes (§ 8) and the
stage's settings for each phase (§ 9), with where each piece lives (§ 10),
the check its design was drawn against (§ 11) and its tests (§ 12). The
rules every run of points keeps are
[`execution/runs-of-points.md`](?doc=execution/runs-of-points.md)'s; the
Raman — how far each optical call pushes, the strength at a laser, the
weights and the *Refine Raman* stage — is [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md)'s.

**Where to start.** A person whose run stopped, or who launched it again,
reads § 5 and § 6; a developer, § 2–§ 4, § 7, § 7a and § 12.

---

## 0. The run in one paragraph, and the words used here

A SIESTA vibration is **one run**, as a PySCF vibration is: its relaxation,
its force constants and its Raman are phases of one job — one prep, one
launch, one result in PySCF's shape. SIESTA [Soler2002, Garcia2020] is a separate program, so each
phase is one or more **SIESTA calls**, and each call runs in a folder of its
own (§ 2 says why). The run keeps every call's own records, writes one
result and reports as one run. The science of the Raman is
[`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 3.

**Section numbers.** The sections are numbered 1 to 13, with a 7a. A bare
§ number is this document's own; another document's section is named with
it — [`engines/vibration.md`](?doc=engines/vibration.md) § 6 is the result file. A word the master's
glossary defines ([`engines/vibration.md`](?doc=engines/vibration.md) § 12) keeps its meaning here.

**The words of this document.** A word the whole repository uses — *run*,
*stage*, *run script*, *held atoms* — is in the word index of
[`README.md`](?doc=README.md); a science term (SCF, DFT, k-point grid), in
[`science/overview.md`](?doc=science/overview.md) § 8. This list holds only
the SIESTA run's own words:

- **call** — one run of the SIESTA program, in a folder of its own. The
  run machinery calls it a **point**, and a run made of such calls a **run
  of points**: [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md)
  owns those words, the run's index and the rules every such run keeps;
  this document says only what is the vibration's own.
- **phase** — one of the run's three kinds of call: `relax`, `fc` (the
  force constants) and `optical`. `relax` and `fc` are one call each;
  `optical` is one call per frame. The result's flags say what it holds
  of each: `phase_relaxation` for `relax`, `phase_frequencies` (and
  `phase_ir`) for `fc`, `phase_raman` for `optical` (§ 8).
- **optical call** — a SIESTA call with its optical calculation on
  (`OpticalCalculation`). It computes the molecule's optical response at
  one geometry: ε₂(ω), the imaginary part of its dielectric function — how
  strongly it absorbs light at each photon energy. The run makes one at the
  reference geometry and two for every mode, pushed $+\delta Q$ and
  $-\delta Q$ along it, and runs those of the modes the stage's weights put
  on ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3); a mode's Raman strength is how the response changes
  between the two. The word *optical* is SIESTA's: `optical/` is the folder
  of these calls, `[optical]` the settings they read.
- **frame** — one optical call's geometry and its ε₂, one row of the data
  file `<label>.optical.nc`. Frame 0 is the reference geometry.
- **the walk** — the job's own bash script: it runs `relax` and `fc`, then
  each optical call the pick names, until it names none (§ 3; [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3).
- **this machine** — the one where prep and launch run; **the compute
  node** — the machine the job runs on (the same machine when it runs here).
  It is never a *node* of a mode, a probe geometry along it
  ([`engines/vibration.md`](?doc=engines/vibration.md) § 12).
- **the run's index** — `<label>_01_freq.points.json`, at the run's root:
  the run's one record of its calls as the job saw them (§ 2).
- **the bundles** — `mb_vibration.pyz` and `mb_monitor.pyz`: zips of
  molbuilder's own code that travel beside every prepared deck — an optical
  call runs its container's copy — since the job's Python has no molbuilder
  installed. `mb_vibration.pyz` holds the vibration's own steps (`plan`,
  `record`, `pick`); `mb_monitor.pyz`
  the monitor and the two **report steps** every call runs around SIESTA
  (§ 3).
- **a call's start** — the file a call starts from, its **seed** (a
  density, `.DM`, from the call before it), and `.continued-from`, the small
  record in its folder naming the call that file came from. Whatever a call
  or a run takes from another run is one **hand-over** — the files copied,
  and that record written
  ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.4, *One
  hand-over*) — except a call taken over, which is copied whole and is no
  hand-over (§ 6).
- **taken over** — a call done in an earlier run, copied whole into a new
  run instead of run again, by the one copier, `materialize.take_over`; the
  run's index records where it came from (§ 6).
- **warm** · **cold** — a launch again that takes over each call done
  (the default), or none (`--cold`) (§ 6).
- **plan step** · **record step** · **pick** — the vibration's own steps,
  run in place of the report steps: before a call, after it, and before each
  optical call (§ 3). None writes the run's result: that is the run's
  result writer's.
- **the result** — `<label>.spectra.json` and its NetCDF twin
  `<label>.spectra.nc`, at the run's root ([`engines/vibration.md`](?doc=engines/vibration.md) § 6).
- **the run's result writer** — the one function that writes the run's
  result and the optical data file it cites: the vibration's monitor
  plugin, `spectrum` ([`execution/monitor-plugins.md`](?doc=execution/monitor-plugins.md)).
  What it writes when is § 8's. The
  result's own file is written through *the result's one writer*,
  `sidecars.spectra.write_spectra_payload` ([`model/datafiles.md`](?doc=model/datafiles.md) § 9.2).
- **the kind table** — `molbuilder/data/kind_table.toml`: what each kind of
  calculation is on each engine; here, the vibration's run of points, its
  steps and its export's asks.
- **the ledger** — `jobset-decisions.log`, at the calculation's root: every
  decision a verb took, in order
  ([`execution/checkpointing.md`](?doc=execution/checkpointing.md)).

## 1. The shape — PySCF's run, in SIESTA's calls

**One stage, `freq`, on both engines: one prep, one launch, one run, one
job.** PySCF's run is one script whose phases call PySCF inside its own
process ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.1). SIESTA's run is a list of calls, walked in order by one
job. Prep fixes every setting in each phase's deck except one: the force
constants' first atom, which launch writes where a call continues over runs
(§ 6). The job works out only
coordinates — as PySCF's script does with `mol.set_geom_` — and writes them
into `coordinates.fdf` beside the deck, which the deck reads with libfdf's
own include syntax, `%block AtomicCoordinatesAndAtomicSpecies <
coordinates.fdf` (checked on H₂, § 11).

| phase | PySCF, inside its one process | SIESTA, its calls | runs when |
|---|---|---|---|
| `relax` | Phase 0, geomeTRIC ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.2) | one relaxation, the held atoms fixed; its settings are § 9's | the structure is not stated relaxed (`already_relaxed`, [`engines/vibration.md`](?doc=engines/vibration.md) § 2.2) |
| `fc` | Phases 1–2: the equilibrium SCF, the Hessian ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.3–4.5) | one force-constant call ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.3–5.4), with the charges SIESTA prints at every step when *Compute IR* is on ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.3); then Python: the modes ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.5) | always |
| `optical` | Phase 3, the polarizability sweep ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.6) | one single point with the optical calculation per frame: the reference geometry, then $+\delta Q$ and $-\delta Q$ along every mode, those of the modes off left out ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3) | *Compute Raman* is on (§ 9) |
| the finish | the script writes the result | Python: the run's index closed and its `finish` sent; then the run's result writer, a last time (§ 8) | always |

**One stage, one model.** Every phase of one calculation computes with the
same basis, functional, real-space mesh and k-point grid, so a relaxation never serves
modes taken at another model — say, a relaxation at a 5×5×1 k-point grid and
400 Ry serving modes at 1×1×1 and 300 Ry. A **displacement sweep** ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.9)
is the one case that measures several models at one geometry, on purpose:
its later stages take the first stage's `relax` call over, so the
relaxation is computed once (§ 6). A **Refine Raman** stage ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 4) takes
the first stage's `fc` call over too, and its optical calls alone run at its
own optical settings: one model, the Raman refined.

## 2. On disk — the stage, and one run holding every record

**The carried CO₂** ([`engines/vibration.md`](?doc=engines/vibration.md) § 0) keeps only what a reader of its result needs;
which files, and why each, is
[`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 6.1.
**A run you make holds the whole tree.** Below, a run of the carried
CO₂'s description, with every file prep and launch write for it (the
label is `CO2`, the stage `01_freq`; `…` marks files left out):

```text
CO2/                                    THE CALCULATION
  task.json  job-request.json  job-set.json  prepared-with.json
  CO2.template.toml  CO2.source.xyz  CO2.source.molstruct.json
  STAGE-PLAN.md                         prep's plan of the stage, in words
  jobset-decisions.log                  the ledger
  pseudos/  C.psml  O.psml              the pseudopotentials
  01_freq/                              THE STAGE -- prep writes it
    C.psml  O.psml
    relax/  fc/  optical/               one folder per phase the settings turn on, each with:
                                          CO2_01_freq.fdf             the phase's deck (§ 4)
                                          CO2_01_freq.run.sh          its run script
                                          CO2_01_freq.finish.sh       the run's end alone (§ 6; a copy in the run's relax/, fc/ and optical/)
                                          CO2_01_freq.pick.sh         the pick, before each optical call (engines/vibration-raman.md § 3)
                                          CO2_01_freq.fits.sh         the time check, before each call (execution/runs-of-points.md § 4.8)
                                          CO2_01_freq.plan.sh         the fc call's record step alone (engines/vibration-raman.md § 5; beside each call with a step after it)
                                          coordinates.fdf             the structure's coordinates
                                          CO2_01_freq.validation.txt  prep's checks of the deck
                                          mb_vibration.pyz  mb_monitor.pyz    the bundles
    plugins.json                        the run's plugins (execution/monitor-plugins.md § 3; a copy in the run)
    launch/
      CO2_01_freq-sweep.run.sh          the walk -- launch writes it (§ 3)
      CO2_01_freq-sweep.log             the walk's log
    run-0/                              THE RUN -- one job
      calcdir.json  run.json            the folder's record; the launch record
      CO2_01_freq.points.json           the run's index (below)
      plugins.json  CO2_01_freq.summary.jsonl   its plugins, and the summary they keep
      CO2_01_freq.summary.lock          while its job goes (execution/monitor-plugins.md § 6)
      notified.json                     the notifications sent for the run (§ 7a)
      CO2_01_freq.monitor.log           the run's own monitor log (§ 7a)
      CO2.spectra.json  CO2.spectra.nc  the result (§ 8)
      CO2.optical.nc                    every optical call's ε₂, each added as it ends (§ 8)
      relax/                            A CALL -- a run folder of its own:
        CO2_01_freq.fdf  CO2_01_freq.run.sh  coordinates.fdf  mb_*.pyz  *.psml   the stage's copies
                                        (an optical call holds no mb_*.pyz: it runs optical/'s)
        CO2_01_freq.out                 SIESTA's output
        CO2_01_freq.runwrap.log         the session log
        CO2_01_freq.monitor.log  CO2_01_freq.util.csv  CO2_01_freq.scf-timing.log
        CO2_01_freq.molwatch.log        the run as it happens
        CO2_01_freq.concluded           how the call ended
        CO2.XV  CO2.DM  …               SIESTA's own files
      fc/                               the same, with .continued-from and CO2.FC
      optical/                          a container: the run's own copy of the stage's optical/ files,
                                        the programs its calls run, and next-point, the call the
                                        pick named (engines/vibration-raman.md § 3)
        f000/  f001/  …  f008/          one folder per optical call, 1 + 2 × 4 modes: the same, with CO2.EPSIMG
```

**Each call has its own folder** because SIESTA names its files by the
label: two calls in one folder would write over each other's `.DM` and
`.XV`. **Each call is a run folder** (its `calcdir.json` says so,
[`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.6.1),
so it has what any run has: its own run script, monitor, session log, SCF
timing log and conclusion. The `optical/` folder between the run and its
optical calls is a **container**: no SIESTA call runs in it — only the
pick, before each call, and the run's end where no call's end ran it, a
call never picked ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3). **Once per run,
at its root**: the launch record, the index, the plugins and their summary, the result and
the optical data file. `coordinates.fdf` carries no label: its name is fixed, and the
list of a run's files names it, so the file card and the checkpoint know it.

**A run keeps its files.** The optical calls are opened while the run goes,
so the run holds its own copy of what they run from: when the run is
opened, its `optical/` container gets the stage's `optical/` files — the
deck, the run script, `coordinates.fdf`, the bundles — and the calculation's
pseudopotentials, and every optical call is filled from that copy. A prep of
the stage while the run is queued or going therefore changes only the next
launch ([`execution/job-request.md`](?doc=execution/job-request.md) § 5).
The code that plans the optical calls is the run's own too: the `fc` call's
record step runs from the bundle in the run's `fc/` folder. The container's
copy holds no result: the Results tab opens nothing in it, and lists its
files by their rows in the run-file catalogue (`runfiles`).

**The run's index** holds one entry per call. An optical call's, from the
run above (abridged: `…` marks keys left out):

```text
{
  "rel": "optical/f005",
  "words": "mode 3 (1245 cm⁻¹), +δQ",
  "phase": "optical",
  "round": "optical",
  "needs": ["fc"],
  "must_hold": [["CO2.EPSIMG", "CO2.EPSIMG"]],
  "verdict_counts": true,
  "planned_by": "fc",
  "taken_from": null,
  "started": "2026-12-01T05:38:48Z",  "ended": "2026-12-01T05:38:57Z",  "exit": 0,
  "verdict": {"of": "SCF", "converged": true},
  …
  "facts": {
    "mode": 3,  "side": 1,  "frequency_cm1": 1244.6154290282764,
    "dq_amu12_ang": 0.11950605856944498,
    "coordinates_from": "the reference geometry displaced by +1 δQ along mode 3",
    "seed": "CO2.DM",  "seed_from": "fc, copied by the walk",
    …
  }
}
```

Every key but `facts` is every point's (its round — the points walked and
reported together, a vibration's call's round its phase — what it needs,
what it must leave, whether its verdict counts, who planned it, the stamps
the report steps write, and the keys left out here, `step_error`, `not_run`
and `outcome`; [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md)
§ 2.3). The **facts** are the vibration's: the call's mode and side, its
frequency and $\delta Q$, where its coordinates and its seed came from, and
its deck's and coordinates' sha256; the `relax` call's entry adds the
relaxation record, the `fc` call's the number of modes. The run's own facts,
at the index's top, are the phases it walks and the selection as asked and
as applied, with $\delta$ and the Raman step:
`{"phases": ["relax", "fc", "optical"], "selection": {"asked": {"modes": "all", …}, "applied": [1, 2, 3, 4], "delta_ang": 0.02116708843612, "step": {"rule": "force_constant_step", "zero_point_fraction": null}}}`.

**Who makes each folder and file.** Everything that can be known before the
job runs is made on this machine, by prep or launch, and every hand-over is
launch's decision, written in the ledger
([`execution/job-system.md`](?doc=execution/job-system.md) § 5.4). The compute node
makes only what cannot be known before the force constants exist: the
optical calls.

| who | where | makes |
|---|---|---|
| **prep** | this machine | the stage folder, `01_freq/`: one folder per phase the settings turn on — `relax/` unless the structure is stated relaxed, `fc/`, and `optical/` when *Compute Raman* is on — each with its deck, run script, `coordinates.fdf`, deck checks and bundles; `launch/`, with the queue's header where the job is queued; and the first run, `run-0/`, opened: its `relax/` (when on) and `fc/` calls and its `optical/` container, each filled from the stage |
| **launch** | this machine | each later run, `run-<n>/`, opened the same way; the run's launch record, `run.json`; the walk and its log in `launch/`; the run's index, listing every call it can know; each prepared call's `.continued-from` where it starts from another call; on a launch again, the calls it takes over, copied whole (§ 6), and the rest opened again with what is their own — a force-constant call it continues, the first atom it goes on from, written into its deck (§ 6); where its dry pick finds nothing, how the pick ended ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3) |
| **the walk** | the compute node | each call's run script, in order; each call's seed, copied into its folder just before it runs (§ 3) |
| **each call's run script** | the compute node | SIESTA's run in the call's folder — its output, its logs, its conclusion, SIESTA's own files — with the two report steps around it (§ 3) |
| **the record step after the `fc` call** | the compute node | the modes; each optical call planned, every mode's — its folder filled from the run's `optical/` copy with what is its own, its coordinates, its `.continued-from` and its index entry (§ 3's per-phase table) |
| **the pick, before each optical call** | the compute node | the call to run next, `optical/next-point`, its stamps in the index; nothing when no mode on is left ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3) |
| **you** | the machine the job runs on | the stage's `raman-order`, any time — the weights the next pick reads, and the run's next message says ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3) |
| **the `spectrum` plugin** — as each call ends, and at the run's end | the compute node | the result and the optical data file at the run's root, wherever its force constants are in hand (§ 8) |
| **launch, for every run it fills** ([`execution/job-system.md`](?doc=execution/job-system.md) § 6.0, step 4) | this machine | the run's result, by the same plugin, before the job starts, wherever the force constants are in hand — a run that took them over: a launch again's, every call it took over in it; a *Refine Raman* stage's, its Raman *empty* until its planning (§ 8) |

**Where each datum is stored.** The run stores what it computed; what is
computed from that when asked — the Raman strength at a laser — is never
written into the run ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2).

| data | file | where |
|---|---|---|
| SIESTA's own files of a call | `.out`, `.FC`, `.DM`, `.EPSIMG`, … | the call's folder, never moved |
| what each call is, what it starts from, how it ended as the job saw it; when the run's end ran | the run's index, `<label>_01_freq.points.json` | the run's root |
| the notifications sent for the run | `notified.json` | the run's root |
| the modes, the charges, the relaxation record, the optical calls' citation | the result, `<label>.spectra.json` and `.spectra.nc` | the run's root |
| every optical frame's ε₂(ω); the settings the calls read; each frame's mode, side, $\delta Q$, positions and SCF facts | `<label>.optical.nc` | the run's root |
| the walk's log | `<label>_01_freq-sweep.log` | `01_freq/launch/` |

**Why `-sweep` in the walk's names.** Every run of points' walk is named
`<label>_<stage>-sweep…` — a transport bias sweep's too. The name has
nothing to do with the displacement sweep of [`engines/vibration.md`](?doc=engines/vibration.md) § 5.9.

## 3. How the phases are joined — the walk, shell and Python

One run, in the order its steps happen: launch on this machine, then the
job's walk running each call's run script, whose report steps run the
vibration's own steps around SIESTA and write the run's index:

```mermaid
sequenceDiagram
  autonumber
  participant L as launch, on this machine
  participant W as the walk, bash
  participant R as the relax call
  participant F as the fc call
  participant O as each optical call
  participant X as the run's index
  participant D as the run's result files
  L->>X: every call it can know, relax and fc
  L->>W: the job starts
  W->>R: the time check, then its run script
  Note over R: the plan step, then SIESTA relaxes,<br/>then the record step
  R->>X: its end, and the relaxation record
  W->>F: relax's .DM copied in, the time check, then its run script
  Note over F: the plan step writes coordinates.fdf<br/>from relax's last geometry,<br/>then SIESTA nudges every free atom
  F->>X: the record step: its end, and each optical call planned at ±δQ
  F->>D: then the run's result writer:<br/>the modes, and the calls planned
  loop the walk's loop, each optical call the pick names
    W->>X: the pick, in optical/: the call to run next, by the weights
    W->>O: fc's .DM copied in, the time check, then its run script
    O->>X: its end
    O->>D: then the run's result writer:<br/>this call's ε₂ added to the data file
  end
  Note over O,D: the run's end, once: at the last call's end,<br/>when the pick names none, a call never picked left out,<br/>or at a time check the time left cannot hold,<br/>each call not ended not run — the index closed,<br/>then the run's result writer, a last time
```

**The walk** is a bash script launch writes into `launch/`. It activates no
environment and runs no Python itself: the job's Python runs inside each
call's run script, with the job's own environment
([`execution/scheduler.md`](?doc=execution/scheduler.md) § 6a). An excerpt
of the run above's walk, its logging left out:

```bash
: "${MB_JOB_STARTED:=$(date +%s)}"
export MB_JOB_STARTED
if ( cd run-0/relax && bash CO2_01_freq.fits.sh . ) >> "$LOG" 2>&1; then        # the time check
    run_member "freq@relax" "run-0/relax" bash "CO2_01_freq.run.sh" -np 8 -omp 1 && _ok_0=1 || …
fi
if [ "${_ok_0}" -eq 1 ]; then
    if cp -f run-0/relax/CO2.DM run-0/fc/; then
        if ( cd run-0/fc && bash CO2_01_freq.fits.sh . ) >> "$LOG" 2>&1; then
            run_member "freq@fc" "run-0/fc" bash "CO2_01_freq.run.sh" -np 8 -omp 1 && _ok_1=1 || …
        fi
    …
fi
if [ "${_ok_1}" -eq 1 ]; then
    while :; do
        if ! ( cd run-0/optical && bash CO2_01_freq.pick.sh ) >> "$LOG" 2>&1; then …; break; fi
        _want=""
        if [ -f run-0/optical/next-point ]; then IFS= read -r _want < run-0/optical/next-point || true; fi
        [ -n "${_want}" ] || break     # the pick named none: the calls end
        _d=run-0/optical/"${_want}"/
        …
        if ! cp -f run-0/fc/CO2.DM "$_d"/; then …; continue; fi
        ( cd run-0/optical && bash CO2_01_freq.fits.sh "${_want}" ) >> "$LOG" 2>&1 || break
        run_member "freq@optical@$_n" "$_d" bash "CO2_01_freq.run.sh" -np 8 -omp 1 || true
    done
    ( cd run-0/optical && bash CO2_01_freq.finish.sh ) >> "$LOG" 2>&1 || …   # the run's end, once
fi
```

- `MB_JOB_STARTED` is the run's start, set once, so every call's time
  limit counts what is left of the whole run's (§ 7a).
- Each call is one `run_member` line: its name, its folder, its run script.
- **Before each call**, `relax` and `fc` and each optical call the pick names, the walk runs the time check, the
  fits script — the call's own copy, an optical call's the one in `optical/` — its folder its argument. A call
  the time the job has left cannot hold, at the pace of its phase's calls this run computed, is not started: the
  walk starts no further call and ends there, before its time limit, the calls not run saying why
  ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.2, *The time check*; § 4.8).
- **Each call's seed is copied by the walk just before it runs**: `fc` gets
  the relaxation's `.DM`, every optical call the force constants' `.DM`. A
  force-constant call continued from its last run gets that run's own
  instead, handed over by launch with the plan (§ 6). No Python step
  copies a file.
- **The loop** walks the optical calls the force constants planned —
  folders that did not exist when launch wrote the walk — **as the pick
  names them**: before each call the pick script, in `optical/`, names the
  next by the stage's weights in `next-point`, and the loop runs it; naming
  none ends the calls, and the run's end runs in `optical/`
  ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.2,
  *The kind's pick*; [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3).
  On a launch again it passes over the calls taken over. It runs only after
  `fc` -- on a *Refine Raman* stage, after the `fc` call it took over has
  planned this stage's calls again ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 4); one optical call failing stops
  no other (`|| true`).
- What builds on a failed call does not run (§ 5).

Its log counts the walk's three steps — `relax`, `fc` and the loop — and
holds a line as each call starts and ends; the run of § 2's:

```text
[walk] 2026-11-30T22:36:19 start steps=3 per-step-bound=none job=none node=… alloc_ntasks=unset alloc_cpus=unset
[walk] 2026-11-30T22:36:19 -> freq@relax starts
[walk] 2026-11-30T22:36:45 <- freq@relax finished rc=0 took=26s
[walk] freq@fc: starts from run-0/relax/CO2.DM
[walk] 2026-11-30T22:36:45 -> freq@fc starts
[walk] 2026-11-30T22:37:33 <- freq@fc finished rc=0 took=48s
[walk] 2026-11-30T22:37:33 -> freq@optical@f000 starts
…
[walk] 2026-11-30T22:39:48 done fails=0
```

**Each call's run script** is prep's SIESTA run script for its phase: the
environment, `mpirun` with its ranks and binding, `MaxWalltime` from what is
left of the job's time limit, the output copied to its SCF timing log, its
own monitor (§ 7a), its ending judged, its conclusion. Around SIESTA it
runs **the two report steps** every point of a run of points runs
([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 3):
`mb_monitor.pyz point started` before SIESTA and `point ended` after it,
whether SIESTA succeeded or not. They stamp the run's index, send the run's
events, and **run the vibration's own steps in their place** — verbs of
`mb_vibration.pyz`, run with the job's own Python, as the kind table names
them (`steps = { before = "plan", after = "record", pick = "pick" }`):

| step | runs | does |
|---|---|---|
| `plan <deck>` | before SIESTA, from `point started` | writes the call's coordinates where they come from another call (the per-phase table below), and records in the call's index entry its deck's and coordinates' sha256, where the coordinates came from and its seed — a continued call's, its last run's, handed over by launch. **If it fails, the call fails**: SIESTA is not started, and the conclusion names the step — *finish failed (mb_vibration.pyz plan)* |
| `record <deck> <out> --exit <rc>` | after SIESTA, from `point ended`, whether SIESTA succeeded or not, once the call's end, exit code and verdict are stamped | writes what the call came to (the per-phase table below), asking the one done rule whether the call is done (§ 6). After a clean SIESTA, **if it fails, the call fails** — *finish failed (mb_vibration.pyz record)*. It sends nothing: the run's events are the report step's |
| `pick <deck>` | in the run's `optical/`, from `point pick`, before each optical call (the pick script) | names the call to run next by the stage's weights as they are then in `optical/next-point`, stamping it picked; nothing when no mode on is left, its end recorded ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3; [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.2, *The kind's pick*). It sends nothing |

No step knows whether it is first or last: the index and the notification
record decide, so a launch again that runs three optical calls finishes
after its third and sends one `finish`. **The shell runs SIESTA, always
through a run script prep wrote; Python decides coordinates and writes
records.** No setting is chosen in the job: each is in the deck prep wrote,
or launch wrote — a continued force-constant call's first atom (§ 6).

**Each phase, step by step.** Here $R_0$ is the force-constant run's
reference geometry, $Q$ a mode's coordinate (in amu½·Å), $\delta Q$ the
push along it ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 1), and $L$ the mode's vector: each atom's move per unit
$Q$, a row of x, y and z per atom, zero on a held atom ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 2
and § 6). This table is the one statement of what each phase's call reads
and writes:

| phase | its coordinates (the plan step) | its seed (copied by the walk) | what the record step writes |
|---|---|---|---|
| `relax` | the structure, its held atoms listed first ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.2) — prep's `coordinates.fdf`, copied with the folder | none — or, when a launch again runs a `relax` call that was not done, that call's own last files (§ 6) | into its index entry, the relaxation record — its moves, its largest force, the fingerprint of the geometry reached — read from its output. The `fc` call's plan step reads the geometry itself from that output |
| `fc` | the relaxed geometry, read from the `relax` call's output; the structure itself when it is stated relaxed | `relax`'s `.DM`; its `.continued-from` written by launch — or, when a launch again continues an `fc` call not done, that call's own last `.DM`, handed over by launch, which also writes its first atom (§ 6) | the modes counted and the optical calls planned (below), read from the call whole (§ 6) |
| `optical` | frame 0: $R_0$; each other frame: $R_0 \pm \delta Q\,L$, written by the `fc` call's record step as it planned the call (`vibration.displaced`, the rule a frame set is written by too) | `fc`'s `.DM` — $R_0$'s density, from which every displacement of the force-constant run started ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.3; frame 0 then converges in one SCF iteration, § 11); its `.continued-from` written by the `fc` call's record step, or by launch when it opens the call again | its ε₂(ω) and its SCF facts, into `<label>.optical.nc`, by the run's result writer, as it ends (§ 8) |

**The `fc` call's record step**, and what follows it, in order:

1. **The modes.** The analysis ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.5) derives the modes and the charges,
   read once from the force-constant call.
2. **The optical calls planned** — one per frame, for every mode ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3), each mode pushed $\pm\delta Q$ by the Raman step ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 1). For
   each call: its folder, opened and filled from the run's `optical/` copy
   with what is its own — its deck, its run script, the pseudopotentials,
   never the programs; its `coordinates.fdf`, $R_0 \pm \delta Q\,L$;
   its `.continued-from`, naming this run's `fc`; its index entry, with its
   mode, side and $\delta Q$.
3. **The step**, its rule, $f$ and $\delta$, into the index's `selection`;
   a mode the zero-point rule could not take is named in the call's
   session log.
4. **The result**, once the call's end is recorded, by the run's result writer
   (§ 8), at the run's root: the optical data file, `<label>.optical.nc`, no
   frame computed yet — where calls are planned — and the result citing it,
   the modes and the charges, its Raman phase `empty` where optical
   calls are planned, *not requested* with *Compute Raman* off.
   The first call to run is the pick's, before it ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3).

**What the steps rest on.** The phases table,
`siesta/vibration_phases.PHASES`, is data: each row holds the phase's name,
its deck part, the setting that turns it on, where its coordinates and its
seed come from, what makes its call done (§ 6), its section of `warm-files.toml` (the restart files it carries),
the phases it needs, what a launch again does with a call not done, and the
phase whose call plans its calls. Prep writes the decks and run scripts from
it. The SIESTA vibration's points declaration
(`spectra/vibration_points.py`, named in the kind table) answers every
reader of the run's calls from it — the walk, `status`, the Results tab.
Each call's index entry carries what it must hold and whether its verdict
counts, so the job judges it with no molbuilder installed
([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 2.2,
§ 2.3). The steps read the call's row and call the same functions prep and
the run's result writer use, with nothing of their own but the verb that walks the table:

| what it does | module | who else calls it |
|---|---|---|
| reads the previous call's output: the relaxed geometry; the force-constant run's reference geometry, charges and version | `parse/engines/siesta_reader.py`, SIESTA's one reading pass, with `siesta_frames.py` | every reader of a SIESTA output |
| reads the force-constant call whole — its parts (`call_parts`), each run's `.FC` into the Hessian, and $\delta$ | `spectra/siesta_vibration.read_force_constant_run`, each `.FC` by `parse/engines/siesta_fc.py` | the record step after the force constants, which plans the optical calls; the run's result writer, whenever it writes the result (§ 8); the displacement sweep ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.9) |
| the modes | `spectra/vibrational_analysis.py` → `results.result_modes` → `normal_modes.vibrational_modes` | the PySCF route ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.5) |
| which modes | `spectra/selection.select_modes`, on *Raman for* as the deck's `vibration` block states it — on SIESTA, which modes are on where the stage's `raman-order` gives no line (`selection.mode_weight`, [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3) | the PySCF route |
| the frames $R_0 \pm \delta Q\,L$, and $\delta Q$ | `vibration.displaced`; `vibration.raman_step_q` ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 1) | the frame-set maker ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.10 ③) |
| the coordinates file | `siesta/deck_lines.coordinates_rows` | every SIESTA deck, TranSIESTA's too |
| a call's folder: made, stamped, filled from the run's copy | `calcdirs.record` and the copier, `jobset/planned.bring` | launch, on this machine |
| every file's name | `runfiles` | every writer and reader of a run's files |
| the phases table, a call, its index entry, the count's words | `siesta/vibration_phases.py` | `status`, launch, prep, the monitor, the Results tab |
| the run's index and its rules — ran, done, still to run, the run's state | `runpoints` ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 2.3, § 4) | launch, the report steps, the monitor, `status` |

The verbs live in `spectra/siesta_vibration.py`, the SIESTA route's
job-side module: the counterpart of the PySCF script's phase code ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.1),
one module reading a table rather than code written per deck.

## 4. The one deck writer, every frame — nothing is a template

Each phase's deck is written at prep by the writer of every SIESTA deck,
`siesta/input.spec_for(…, calculation="vibration", part=)`, from the
structure with its held atoms listed first ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.2). What every geometry of
one structure shares is written once: the labels, the held atoms in
`Geometry.Constraints`, the atom-order record, and the cell and placement in
the `ATOM-METADATA` and `engine-offset` record blocks ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.3). So one deck
serves every call of a phase. What differs per call is its coordinates, in
`coordinates.fdf`, and what the call is, in the index and the data file — a
force-constant call continued over runs its first atom too, in its run's
copy of the deck (§ 6) — as
PySCF records its displacements in its result, not in its script. The three
decks share the stage's one name, `<label>_01_freq.fdf`, each in its phase's
folder, and `part` chooses their sections:

| part | its sections | its record blocks |
|---|---|---|
| `relax` | the relaxation settings (§ 9) | atom metadata and engine offset; no `vibration` block |
| `fc` | [`engines/vibration.md`](?doc=engines/vibration.md) § 5.3's force-constant section and block — with the charges at every step when *Compute IR* is on — and the start state | atom metadata, engine offset and the `vibration` block (below) |
| `optical` | a single point (`MD.TypeOfRun CG`, `MD.Steps 0`) that reads the density it finds and never a saved geometry (`DM.UseSaveDM .true.`, `MD.UseSaveXV .false.`); the optical section from § 9's settings, each keyword checked against SIESTA's manual before it is written ([`engines/vibration.md`](?doc=engines/vibration.md) § 7, I21) | atom metadata and engine offset; no `vibration` block |

Each deck names the bundle its steps run from.

**The `vibration` block** states what no SIESTA keyword states, so nothing
is stated twice ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.10, part 1): $\delta$ is `FC.Displacement`, the
light's direction the optical deck's `Optical.Vector`. The carried CO₂'s
`fc` deck holds it as [`engines/vibration.md`](?doc=engines/vibration.md) § 5.3 shows, with each key's meaning.
`raman` holds *Raman for* and its range, the Raman step and its fraction
([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 1) — `null` with *Compute Raman* off. The block's reader
(`deck_record.extract_vibration_record`) refuses no key; the force
constants' reader (`read_force_constant_run`), which the run's result
writer reads through at every write, refuses a block with no `raman` or no
`masses_amu` (`VIBRATION_RECORD_ASKED`), naming *prepare the stage again*.

**Every reader of a deck follows its include.** `parse/fdf.py`'s
`read_deck` inlines `%block Label < Filename` from beside the deck, as
SIESTA's own fdf reader does, and every reader of a deck's file reads
through it: the atoms a deck holds, the engine atom index, the
same-calculation check, the deck's geometry difference, prep's read-back
check, and the run script's echo of what SIESTA will read. `read_fdf`,
handed text that still holds an include, refuses it, naming `read_deck`.
Prep writes **the structure's** `coordinates.fdf` beside every phase's deck,
so each is a whole deck prep's checks read; every call's folder gets its own
file, which is what SIESTA reads.

## 5. When a call does not end normally

The words for a call's state — *failed*, *not run*, *not done* and the
rest — are [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md)
§ 1.3's.

- **What builds on a failed call does not run.** No force constants after a
  failed relaxation; no optical call after failed force constants. An
  optical call that fails leaves the others to run, since each builds only
  on `fc`. Which phase builds on which is the phases table's, written into
  the walk (§ 3).
- **A call the walk never ran is *not run*, never *failed***: it did not
  run. Once no call is left it is stamped with why — *it builds on the
  relaxation, which failed* — and the count says it beside the calls that
  failed ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 4.5).
- **A relaxation that stopped at its step cap without converging is done**
  — a `relax` call is done once it finished, converged or not (§ 6). The
  force constants run on it, and the result's stationarity verdict warns
  ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.5). To relax further: launch again with `--cold`, or restore the
  state saved before the first launch
  ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.0) and
  prepare it with more steps.
- **The run's result writer writes what exists**, at the run's end as
  at every point: the modes when `fc` is done — with no force constants
  done it writes nothing, and the run's state says why; a mode's Raman when both its sides
  are done, else the reason.
- **The run's state** (§ 7) is *failed*, naming the first call short of
  done and why; a call the walk never started is named
  *not run*.

## 6. Launched again — warm takes over every call done

**Every launch is a new run.** What a new run reuses is the rule every run
of points keeps ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md)
§ 3, *Plan the walk*); launch decides it on this machine (§ 2), and each
call reads the decision:

- **warm**, the default, **takes over** each call that is **done** in the
  stage's latest run: the call's folder is copied whole into the new run,
  except the engine's scratch and passing files no copy carries (an optical
  call's `.contrib.EPSIMG`, § 8), and the run's index names the call that
  computed it (`taken_from`, one hop) — the one record;
- **cold** (`--cold`) takes nothing over.

**When a call is done** is its phase's rule:

| phase | done when |
|---|---|
| `relax` | it finished, converged or not (§ 5) |
| `fc` | it finished, its SCF converged, and its `.FC` lies beside it — the analysis refuses force constants whose rows are not 6 × (free atoms) × (all atoms) ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.5); of a call continued over runs, its last run so, its runs together covering the free atoms (below) |
| `optical` | it finished, its SCF converged, and its `.EPSIMG` lies beside it |

In every phase, a call whose own step failed is not done: its conclusion
names the failed step, so it did not finish ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 4.1).

**One rule, asked in two places.** This machine asks it, for `status` and
for launch's take-over; the job asks it over the run's index, for what the
record step and the run's result writer build on, for the run's state the report step
sends, and for where a call's monitor says its run is
([`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.8). Both
read the same three things, each carried in the call's index entry:

- whether the phase's verdict counts;
- the verdict, read from the call's output by one reader and stamped into
  the index by `point ended`;
- the sentence for a call that finished but is not done: *finished, not
  converged (SCF NO)*, *finished without `<label>.FC`*.

So a call the job counts done is one `status` counts done. **A call needs a
converged SCF to be done even when *Abort if the SCF hits its cycle cap*
(`scf_must_converge`) is off**: that setting only lets SIESTA carry on past
an SCF that did not converge; the call is still not done, in both places.

**A call not done runs again in the new run** as its phase's row below
says — from its start, or continued from its last run, launch copying that
run's files by the row's section of `warm-files.toml`. **The stage's job lists the
files a launch again hands over, for each phase that continues**
(`siesta_rung.job_facts`, from each phase's section of `warm-files.toml`): the
relaxation's `.XV .DM .CG` where the stage relaxes, the force constants'
`.XV .DM` in every stage — a stage stated relaxed too — and none where the
stage starts clean. Prep's plan of the stage (`STAGE-PLAN.md`, its *restart
files it declares* column) and `status <stage>` name them:

| phase | a call not done, launched again | its section of `warm-files.toml` |
|---|---|---|
| `relax` | continues from its own last geometry, density and optimiser history, copied into the new run's `relax/` by launch — one hand-over, its `.continued-from` naming the last run's call: *continued from* — as any relaxation launched again does (`restart`, `continue` by default) | `[optimization]` |
| `fc` | continues from the whole atoms the runs before it finished, at the atom launch writes into its deck (below) — one hand-over, its `.continued-from` naming the last run's call: *continued from*; a call with nothing to go on from walked from its start (below) | `[vibration]` ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.3), `resumes = true` |
| `optical` | again, from this run's `fc/` density, as the loop seeds it | `[optical]`: `.EPSIMG` its product; `.contrib.EPSIMG` the engine's scratch, kept beside the call ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 4.2a); `resumes = true` |

**A force-constant call continued over runs** *(the person, 2026-12-22:
"force constant is a designed step by ourselves … there is no reason why we
cannot continue a fc calculation from one of the designed movement"; "we
should not bump up version or change file/dir format"; "for fc calculation,
all position and the fc calculation for each movement of atoms should show
up in the result tab and also for the next optical calculation")*. A
force-constant call is $1 + 6\,n_{\mathrm{free}}$ SCFs ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.4): on a junction
of 12 free atoms at about 80 min an SCF, about 97 h, past a 72 h time limit. A
call not done continues from the **whole atoms** the runs before it
finished:

- **Why the parts join exactly.** Each block of `.FC` is one movement's
  $(F_{\mathrm{ref}} - F)/(\pm\delta)$, and an atom's force constant along
  an axis is the mean of its two sides, $-[F(+) - F(-)]/2\delta$ ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.5): the
  reference force cancels within each pair of sides, and an atom's six
  movements are made in one run. Every movement's SCF starts from the
  reference density ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.3), so two runs at one geometry, of one
  calculation but for their range, give the table one run gives, to the
  SCF's tolerance.
- **Where it goes on is launch's decision** — what can be known before the
  job runs is made on this machine (§ 2). SIESTA starts a force-constant
  run at an atom (`FC.First`) and moves each atom six times, so the next run
  starts at the first free atom the runs before it did not finish whole: its
  last run's `FC.First` and the whole atoms that run's `.FC` holds ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.4).
  Launch, as it hands the call its last run's files, writes that atom into
  this run's copy of the deck — the `FC.First` line as the deck writer
  spells it (`siesta/vibration_deck`), with a comment beside it,
  *continues 01_freq/run-0/fc: 8 of 12 free atoms done*; `FC.Last` as
  prepared — one of its planned writes beside the files it hands over
  (`materialize.hand_over`). It is the one line launch writes into a deck
  ([`execution/architecture.md`](?doc=execution/architecture.md) § 2.2).
  The atom, the comment and launch's words are one answer, the
  declaration's `continues_at` (`spectra/vibration_points`, over the call's
  parts below;
  [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 2.2),
  so they cannot disagree; launch's line says it, and the ledger keeps that
  line. The atom is said as SIESTA's — its number in the deck, held atoms
  first, never the person's own ([`model/atom-index.md`](?doc=model/atom-index.md) § 4.1). The movements
  the stopped atom finished, five at most, run again;
  launch's words count them — *the stopped atom's 1 movement runs again*,
  *… 3 movements run again* — and say nothing of them where the run stopped
  before its next atom's first movement ended.
  Each run's deck says what its SIESTA ran. Nothing else is compared: a
  launched stage's runs are one calculation — prep refuses another
  ([`execution/job-system.md`](?doc=execution/job-system.md) R-P5, *Every
  refusal*) — and the call's coordinates are the relaxation's, taken over
  whole.
- **What it starts from**: the files launch hands over — the last run's
  `.DM`, the reference density converged ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.3) — and the coordinates every
  force-constant call has: the relaxation's, or the structure's where the
  stage is stated relaxed (§ 3).
- **Nothing to go on from: it starts over, and says so.** A call whose
  runs hold no free atom whole — its last run stopped in the reference SCF
  or the first atom's movements, which run again either way — or hold every
  one (their last SIESTA ended, its record step did not) starts over. So
  does a call its last run left none of the files — the job ended before
  it, or the stage is set to start clean — as any point of a run of points
  does ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md)
  § 1.2). Each is walked from its start, as in a first run: nothing handed
  over, its range whole, its start the relaxation's density, recorded as a
  first run's is (*started from* the relaxation's call; *from what prep
  wrote* where the stage is stated relaxed). One question decides it,
  `continuation.warm_left`, which asks the kind's `continues_at`, so the
  walk, the words and the run's record agree. A call that ran is said with
  its reason — *the force constants, not done, start over -- 01_freq/run-0
  finished none of them*; *…, start over -- every free atom is in
  01_freq/run-0, but the call was not recorded done*; a call that never
  began, its relaxation having used the time, is said no more than in a
  first run. Never a refusal.
- **Each run keeps what its SIESTA did.** No file is copied, merged or
  rewritten. run-0's `fc/` holds its whole atoms and the movements of the
  atom it stopped in, and reads *failed* as it ended; run-1's holds its own
  reference step and the atoms it moved, its `.continued-from` naming
  run-0's call. A run whose force constants a later run continues is part
  of that call, and is kept with it.
- **The call's parts** are one function's, which travels with the job
  (`siesta_vibration.call_parts`): from a call's folder back — a call taken
  over to the call it was taken from (its index entry's `taken_from`, one
  hop), then each run's `.continued-from` while it reads *continued from*
  (`runrecord.point_source`), never past *started from*, the call's start
  in its first run — the call's runs in order, **each giving its whole atoms
  from its `FC.First`, up to the next run's `FC.First` or as far as its
  `.FC` holds whole atoms, whichever comes first**. A run that finished no
  whole atom gives none. A call one run gave whole — taken over or not — is
  read where it is opened, as before: it has no parts to say, and its
  result cites its own deck. Launch's count is read from the parts, and so
  are the Results tab's frames of the runs before the one opened — that run
  shows each of its own movements, the one it is in or stopped inside too
  ([`web/trajectory.md`](?doc=web/trajectory.md) § 4).
- **The call is read whole, by its one reader**, `read_force_constant_run`
  ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.5), which asks the parts: each run's force constants for the atoms it
  gives; the reference geometry and forces from the reference step of the
  first of its runs that gives an atom (the same geometry in every run, so
  the Results tab's frames and the analysis share one reference); each
  movement's charges from the run that gave its atom; the nudged range the
  call's whole; the deck's `vibration` block — the masses, *Raman for*, the
  temperature, the molbuilder that prepared it — from its last run's deck,
  the one prepared for the run that computes now. Every reader of the force
  constants reads through it: the record step after the call (the modes,
  the optical calls planned), the run's result writer, once the call is
  done (§ 8; [`engines/vibration.md`](?doc=engines/vibration.md) § 5.5) — and the displacement sweep ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.9). Its
  identity, wherever force-constant calls are compared (the merged Raman
  table's *one call*, [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 5), is its last run's call; its result cites its
  first run's deck, whose range is the call's ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.2, `config`).
- **The range is the run's**: SIESTA's own reading of *the same
  calculation* sets `FC.First` aside, as it sets the run settings aside —
  two decks that differ only in the atom a force-constant run starts at are
  one calculation ([`execution/job-request.md`](?doc=execution/job-request.md)
  § 6, its owner). So a continued run's deck is still the stage's: the Run
  panel's *Deck* row and its *check report* read as before (`runs.Run.current`,
  [`model/parse.md`](?doc=model/parse.md) § 5d.4). Prep's check of a
  launched stage is unchanged by it: a changed set of held atoms changes
  `Geometry.Constraints` and the coordinates, which it still reads.
- **Done** is the last run's, by the table above, and the runs together
  covering the free atoms: the record step's reading refuses runs that do
  not, its failure the call's `step_error`.
- **On the Results tab** each run's `fc/` stays on the ladder as its own
  call, the result at the run's root is the whole call's, and the call's
  frames are the steps its force constants are read from in the runs
  before — the reference, then the movements — then every movement of the
  run opened
  ([`web/trajectory.md`](?doc=web/trajectory.md) § 4).

**An example, step by step** — the junction this was made for. Say its deck
has 40 atoms: 28 gold atoms held, listed first, and 12 free, SIESTA's atoms
29–40. Say each SCF takes 82 minutes; the run card's time limit is 72 hours,
and SIESTA stops itself 10 minutes before it.

1. **run-0 runs out of time.** Its force constants start with `FC.First 29`,
   `FC.Last 40`. In its time SIESTA finishes 52 SCFs — the reference, the
   six movements of each of the first 8 free atoms (48), and 3 movements of
   the 9th — and stops during the 9th atom's fourth movement. `run-0/fc/`
   holds its output, steps 0–51 (the reference and 51 movements); its
   `JUNC.FC`, the header and 51 blocks of 40 rows — 8 whole atoms and 3
   blocks of the 9th; and its `JUNC.DM`, the reference density. The call
   reads *failed*, stopped at its time limit, and the run has no result.
2. **You launch the stage again.** Launch reads run-0's `fc/`: its deck starts at SIESTA's atom 29 and
   its `.FC` holds 8 whole atoms, so the call goes on at SIESTA's atom 37.
   Its line says *runs the force constants (from run-0/fc: JUNC.XV, JUNC.DM;
   8 of 12 free atoms done, goes on at SIESTA's atom 37 -- the stopped
   atom's 3 movements run again)*. It writes `FC.First 37`, with its comment, into
   `run-1/fc/`'s copy of the deck, and hands it run-0's `JUNC.DM`.
3. **run-1 runs.** SIESTA reads that density, so its reference SCF
   converges in a few iterations, then moves atoms 37–40: 24 movements,
   about 33 hours. `run-1/fc/` holds its own output (steps 0–24), its own
   `JUNC.FC` (24 blocks) and its `.continued-from`, naming
   `01_freq/run-0/fc`. Nothing in run-0 is changed.
4. **The record step reads the call whole** — atoms 29–36 from run-0's
   `.FC`, 37–40 from run-1's, the reference from run-0's step 0 — computes
   the modes, writes the result at `run-1/` and plans the optical calls. The
   result states `fc_range_engine_1based` `[29, 40]` and cites run-0's deck,
   which starts at 29.
5. **On the Results tab**, run-1's `fc` shows 73 frames, steps 0–72: steps
   0–48 from run-0, the rest run-1's, as its status line says — *steps 0–48
   from 01_freq/run-0/fc; the rest this run's*. Run-0's 3 movements of atom
   37, made again in run-1, are not shown. Run-0's `fc`, opened, shows its
   own 52 steps and the movement it stopped inside, *Stopped*. While run-1
   works, its movements appear one by one after run-0's 49 frames. In a notebook, `read_steps(".../run-1/fc")` gives the same 73
   steps, and `read_steps(".../run-0/fc")` run-0's 52 finished ones.
6. **If the optical calls run out of time in run-1**, the next launch takes
   the force constants over into run-2, and run-2's `fc` still shows the
   whole call, its status line *steps 0–48 from 01_freq/run-0/fc, 49–72 from
   01_freq/run-1/fc*.

**Which calls a run took over** is launch's decision, recorded in the run's
index (each entry's `taken_from`), and `status` reads it there. A `relax`
call or an `fc` call continued warm ran in its own run — walked here,
continued from its last run's files — so it was not taken over. A call taken over keeps its
entry's facts and outcome, and no stamp: it did not run in this run — a
*Refine Raman* stage's taken-over `fc` call runs its step after the engine
alone, to plan the stage's optical calls: it writes its outcome anew, and
that step's failure is the call's `step_error`, which makes it failed
([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 2.3,
§ 4.1; [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 4, item 2).

**The optical calls belong to the force constants that planned them** — the
vibration's case of what a run reuses
([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 3,
*Plan the walk*).

- A launch again takes over only the optical calls its index lists as
  planned by an `fc` call it takes over, with the selection they applied; an
  `fc` call run again plans its optical calls anew.
- The walk's loop passes over the optical calls taken over.
- A planned optical call **not done** runs again from the run's `optical/`
  copy of the stage's files and the coordinates its planning wrote: launch
  opens its folder with the last run's call's inputs (its
  `coordinates.fdf`), never its outputs, and writes its `.continued-from`,
  naming this run's `fc`; the loop seeds it from this run's `fc/`.

**What launch says.** It shows its plan and asks once: each call taken
over, in its words, with the run it is taken over from
(`runrecord.took_over_said`); then the calls still to run, by the call that
planned them, their folder and how many. A force-constant call continued is
said with how far it got — the declaration's `continues_at`
([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 2.2) —
and on `status`, prep's preview and Task setup's *Continues from* as a
relaxation continued is (`continuation.resumed_in`). The words, case by
case:

| when | where it is shown | the words |
|---|---|---|
| calls taken over — a run of eleven optical calls (five modes) stopped after its first optical call | launch's line | *it takes over the relaxation, the force constants, the equilibrium from 01_freq/run-0; runs the calls planned by the force constants, in run-1/optical/ (10 not done, its pick choosing which run)* |
| the same run, once it ends | `status`, the calls taken over counted in the run's count (`vibration_phases.count_words`; [`execution/job-system.md`](?doc=execution/job-system.md) § 5.4, *the count*) | *relax taken over · fc taken over · optical 11 of 11 done (1 taken over)* |
| a force-constant call continued | launch's own line, the walk's | *runs the force constants (from run-0/fc: JUNC.XV, JUNC.DM; 8 of 12 free atoms done, goes on at SIESTA's atom 37 -- the stopped atom's 3 movements run again)* |
| the same call | `status` (its line for the failed group), prep's preview and Task setup's *Continues from* — the same words, after the run's sentence | *the force constants, not done, continuing from it: 8 of 12 free atoms done, goes on at SIESTA's atom 37 -- the stopped atom's 3 movements run again* |
| a force-constant call that starts over | launch's line: the start a first run's walk names, then its reason | *runs the force constants (from the relaxation's JUNC.DM; the force constants, not done, start over -- 01_freq/run-0 finished none of them)* |
| the same call | `status`, prep and Task setup's *Continues from*: its reason after the run's sentence | *the force constants, not done, start over -- 01_freq/run-0 finished none of them* |

**When nothing is left to run** — every call done, or, its weights putting
no unfinished mode on, nothing left to pick ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3;
[`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.2,
*The kind's pick*, rule 10):

- **and every call is done or left out** — the run is finished, and a warm
  launch is refused: where some call was left out, saying *no mode on is
  left to run: raise a weight in `<NN>_<stage>/raman-order`*; where every
  call is done, naming `--cold`. Its result has no part in it: one not
  there, or behind, is `jobset consolidate`'s (§ 8);
- **and a call is short of done** — one of a mode now off failed, or the
  walk ended before it — the calls done are taken over, the rest opened
  again, and no call runs: the walk's one step is the run's end alone, in
  `optical/`, which stamps the calls not done *left out* *(the person,
  2026-12-09)*.

**A displacement sweep's later stage continues from the first stage**
([`engines/vibration.md`](?doc=engines/vibration.md) § 5.9) — the stage the kind table's `continues` names: the first, where
both stages relax. It takes over the `relax` call, as an independent stage
takes its restart files
([`execution/job-system.md`](?doc=execution/job-system.md) § 5.4):

- at its first launch, from the first stage's newest run, which must have
  finished;
- from a run named by `--from`, at a first launch or a launch again;
- nothing with `--cold`: the stage then relaxes on its own.

What is taken over is copied whole by the one copier (`materialize.take_over`) — no hand-over:

- the call's folder whole, except the engine's scratch and passing files;
- **each file renamed for the stage it now lies in**: its output, its
  conclusion and its logs carry this stage's name, so this stage's readers
  find them;
- its index entry's `taken_from` naming the call that computed it, the entry
  carrying what that run knew of it — the relaxation record the run's result writer puts in
  the result.

The remedy for a geometry off its stationary point names the stage whose
run relaxed, and this stage's own launch again ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.5). A run that
continues from another stage's run takes nothing of its own stage's runs;
launched again warm, the stage takes over its own calls done, the
relaxation among them. A sweep's stages never continue from each other's
`.XV`: a force-constant run's `.XV` holds its last displacement, not the
relaxed geometry ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.3).

## 7. The records, the state, and what the parser reads

**Every file is read by its own reader**, as any point of a run of points
is ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 5);
this table names only what is the vibration's:

| what | read by | the vibration's part |
|---|---|---|
| a call's folder | its folder record (`calcdirs.where`) says it is a point below the run; its state comes from its own files and the run's launch record | none: it reads as a transport point does — its own output, session log, monitor log, conclusion; but the frames of a force-constant call continued over runs, which the Results tab reads across the call's runs (§ 6; [`web/trajectory.md`](?doc=web/trajectory.md) § 4) |
| a call's output | the SIESTA output parser: the trajectory for `relax`, the force-constant reader for `fc`'s `.FC`, the `.EPSIMG` reader ([`model/parse.md`](?doc=model/parse.md) § 5f) | the `.EPSIMG` reader |
| the run's state | the run of points' rule ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 4.4), over each call's own files | its words: the count (below), composed by `vibration_phases.count_words`, which travels beside the job, so the run's `finish` and this machine's `status` count alike |
| a call, in words | the vibration's call type, `vibration_phases.Call`: its phase, name, mode, side and words, the same on the wire | *the relaxation*, *the force constants*, *the equilibrium*, *mode 3 (1245 cm⁻¹), +δQ* |
| the run's index | its one reader, `runpoints.read_index`; the Results tab lists it as a part of the run | the run's facts and each call's (§ 2) |
| `notified.json`, at the run's root | the monitor's own reader ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.5) | none: every event sent for the run (§ 7a) |
| the run's folder, `run-<n>/` | the run reader ([`execution/architecture.md`](?doc=execution/architecture.md) § 3.2) | what the run opens: its result at the root once the run's result writer has written it (§ 8), else the result of the call at work. A file at the root answers as the run, so a viewer of the result follows the run while it goes. The stage's folder opens its newest run's result, never a call's ([`web/results.md`](?doc=web/results.md) § 0.1) |

**The run's state, in the vibration's words** — the run of points' rule
says which state; the vibration says it so:

- **pending** — a call the index lists whose folder is not opened yet.
- **queued** — no call the run walks has run, and its job is not over. The
  index lists `relax` and `fc` from launch, so the time before the first
  call reads *queued*, never *finished, 0 of 0*.
- **running** — a call runs; or, while its job goes, the walk is between
  two calls or a step after an engine is at work, the writer of the result
  among them ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 4.4).
- **finished** — every call is done or *left out* (its mode off, [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3).
  A result not at the run's root is said beside the state, with `jobset
  consolidate` named, and never changes it.
- **failed** — naming the first call short of done, in its words, and why,
  where its own step said; a call the walk never started reads
  *&lt;words&gt;: not run -- &lt;why&gt;*.

**The count.** The optical calls appear as the `fc` call's record step plans
them, so the count says *optical: after fc* before and *optical 3 of 11
done* once they exist; where `fc`'s planning is done and recorded (the
index's `facts.selection`) and no optical call was planned — a run of no
mode, or one planned before every mode was — *optical: no call planned*.
It ends with what is to come, composed as
[`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.2, *The kind's pick*, rule 4 says: the
next call in its own words and its weight, and how many modes on are
left — *next mode 2 (200 cm⁻¹), −δQ (weight 5) · 3 modes on left*. Beside the calls
done it says, where there are any,
how many a warm launch took over, how many failed (ran and ended with an
error), how many are not run (the ended walk never started them — never
counted failed) and how many were left out (the pick never chose them, their
mode off): *(4 taken over, 2 failed, 1 not run, 4 left out)* ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md)
§ 1.3, § 1.4). A phase of one call says *done*, *taken over* where a launch
took it over, *not done* where it ran and is not done, else its call's state —
*relax taken over*, *fc failed*, *fc not run*. The count of
the run above, as it went: *relax running · fc queued · optical: after fc*,
then *relax done · fc queued · optical: after fc*, and at its end *relax
done · fc done · optical 9 of 9 done*.

## 7a. The monitor — one per call, the run reporting as one run

**Each call's run script starts its own monitor**, as every run script does
([`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.3, § 2.4).
The monitor:

- watches that script's process;
- reads that call's output and SCF timing log, through the readers shipped
  beside it;
- writes that call's `.monitor.log` and `util.csv` — `[MACHINE]`,
  `[STATUS]`, `[WALL]`, `[UTIL-SUMMARY]`;
- is stopped by the script's trap at the call's end (SIGTERM).

So a call's folder reads exactly as a transport point's does.

**A member of its run.** A call has no launch record of its own, so each
call's monitor is started as a **member** of its run (`--member`, written in
the call's run script): no `start`, no `finish`, its clock and its time
limit the run's — the rule every point of a run of points keeps
([`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.4, § 2.1b).
For a member:

- **the time limit**: the monitor finds the run by its folder's record,
  reads the run's one launch record, and counts the time left as a run's
  monitor does. `MB_WALL_S` and `MB_JOB_STARTED` reach SIESTA as for any
  run.
- **the run's start**: on a queue the job's header sets `MB_JOB_STARTED`
  once; run here, the walk sets it once, at its start
  ([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 3.6).
  So every call's `MaxWalltime` counts what is left of the run's time
  limit, and a run here is given its card's time limit for the whole run,
  not per call.
- **where the run is**:
  - the run's count and the call's own, from the run's index, through its
    one reader and the one done rule, in the count's words (§ 7) — read
    again only when the index changes; what is to come as
    [`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.8 says;
  - the run's clock, from its first call this run computed, and the call's
    own clock, each named;
  - the pace of the current phase's finished calls and the calls left —
    *each optical call takes 2h*, the phase named since the run has more
    than one — and one early warning when they need more time than the run
    has left ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.1b, § 2.8);
    the walk starts no call the time left cannot hold at that pace
    ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 4.8).
- **the events**: the run speaks as **one run**, never once per call,
  however many calls it has (a junction's run has 121). Its events are its calls' report steps', by the rules every run of points
  keeps ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md)
  § 4.6); a phase is one round:

| occasion | sent by | how |
|---|---|---|
| **it started** | `point started` of whichever call starts first, once | `mb_monitor.pyz notify start --dir <the run>`: one event, through the channels and card the monitor uses, with the run's identity, written into the run's notification record (§ 7), which is what says it was sent |
| **a step finished** (`notify.on_scf_converged`) | the `relax` call's monitor, for each move of the geometry SIESTA states ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.2) | the other calls send none: the `fc` call's nudges move no geometry — their count and pace are the periodic report's — and an optical call is a single point |
| **a phase ended, and the run goes on** | `point ended` of the call that ends the phase, when the run still has calls to run | `mb_monitor.pyz notify milestone --dir <the run> --detail …`, with the phase's outcome as its calls' record steps wrote it into the index: for the relaxation, whether it converged, its moves and its largest force against its tolerance; for the force constants, the modes, the imaginary ones, the stationarity verdict and the optical calls planned ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.9). The optical phase's end is the run's end, sent as `finish` |
| **a call short of done, and the run goes on** | `point ended` of a call short of done by the one rule (§ 6), when its phase still has calls to run | `mb_monitor.pyz notify part_failed --dir <the run> --detail … --reason …`: the call's words and why, once per reason — a reason the run has already reported is not sent again ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.9) |
| **every few hours** (`notify.every_hours`) | the call's monitor | timed **from the run's notification record**: the clock counts from the last event sent for the run, which the member monitor reads there and writes its own into — so a run of many short calls speaks every few hours, never once per call ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 2, § 2.5) |
| **its time limit is near** | the call's monitor | from the run's launch record, the run found by its folder's record: the early warning once for the run, and the message an hour before the time limit once for the job, each recorded ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.1b) |
| **it ended** | `point ended` of the call that leaves none to run; `point finish` in `optical/`, at the optical loop's end or as a launch again's one step (§ 6); `point planned`, where a *Refine Raman* stage's taken-over `fc` call plans again and that planning fails or leaves no call to run ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 4, item 2); or `point fits`, before a call the time left cannot hold ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 4.8) — once | in order: the index closed — a call the walk never ran stamped *not run*, with why, one the pick never chose *left out*; then `mb_monitor.pyz notify finish --dir <the run> --state … --detail …`, with the run's state from the one rule over the index (§ 7) — *failed* with the first call not done and how many are — and the outcome of the phase that call ended ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.9) |

Every event carries the run's count — at the start, the calls launch
listed, before any has ended — and, once a call has started, the run's
clock, which the `notify` verb reads from the index the step has just
written ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.4). The run's own monitor log records each event
the run sent, as a `[NOTIFY] (stub)` line — the log's own record of the
event, written whether or not a channel is set up to receive it
([`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.5). From the run of § 2 (its milestone after the force
constants cut short here):

```text
[2026-11-30T22:36:24-0700] [NOTIFY] (stub) start: running | the run: relax running · fc queued · optical: after fc | the run 2s
[2026-11-30T22:36:45-0700] [NOTIFY] (stub) milestone: running (the relaxation converged in 5 moves: the largest force on the free atoms 0.003498 eV/Å (tol 0.01)) | the run: relax done · fc queued · optical: after fc | the run 22s
[2026-11-30T22:37:33-0700] [NOTIFY] (stub) milestone: running (the force constants: 4 modes, none imaginary; … 9 optical calls planned) | …
[2026-11-30T22:39:47-0700] [NOTIFY] (stub) finish: finished | the run: relax done · fc done · optical 9 of 9 done | the run 3m
```

**This is a run of points' rule, not Raman's**: a transport sweep's points
run the same two report steps around their engine and the same member
monitors ([`execution/run-reports.md`](?doc=execution/run-reports.md)
§ 2.4); the report never fails a point, only the kind's own steps can
([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 3).

**The walk's own log** (`launch/<label>_01_freq-sweep.log`, § 3) counts
the walk's steps and holds one line per call — start, end, exit code — and
the Python steps' lines; a monitor's log is its call's.

**The Results tab** follows a call's folder by that call's state, and the
run's folder by the run's state (§ 7):

- its list of runs shows the run's own row — *run-0*, its state and count,
  opening its result where its root holds one — then every call under it;
- each call's row is named by its run and the call in its one wording, the
  words the index carries: *run-0 · the force constants*, *run-0 · mode 3
  (1245 cm⁻¹), +δQ* on the carried CO₂
  ([`web/results.md`](?doc=web/results.md) § 2.5);
- the Run panel names the call at work the same way
  ([`web/results.md`](?doc=web/results.md) § 3a).

## 8. The result — the structure PySCF's has, SIESTA's values in it

**One result type, two routes** ([`engines/vibration.md`](?doc=engines/vibration.md) § 6): a SIESTA result is a `SpectraResults`
like a PySCF result. The viewer reads three things from the result's own
record, which both engines write the same way, and never the engine's name
([`web/spectra.md`](?doc=web/spectra.md) § 3.3, § 9b.3):

- **whether each strength was asked.** The Raman's from `phase_raman`:
  *not requested* is a run that never asked (*Compute Raman* off), on
  either engine. The infrared's is read once, by the load
  (`spectra.infrared.asked`, served as `infrared_asked`), from the first of
  these the result holds:
  - an infrared the result states — then it was asked;
  - a `config` that states the setting, `compute_ir` (PySCF's) — then that
    setting;
  - otherwise `phase_ir` — *not requested* is *Compute IR* off, `empty` or
    `complete` an infrared asked.

  Why a result carries no infrared, from its own facts, is served as
  `infrared_absent`.
- **how each strength was computed**, by its route. SIESTA's are
  `ir_route` `charges` and `raman_route` `optical`, derived at load from what
  the run stored (the free atoms' charges at the light direction and
  partition asked; the Raman at the laser asked); PySCF's are `analytic` or
  `finite-difference`. A PySCF run states `ir_route` `none` until its
  Hessian is done, and `raman_route` `none` while it sweeps, beside its
  phase `empty`, so a result reads as asked and not held yet.
- **the probe**: PySCF's alone, asked by its `es_mode_selection`, which a
  SIESTA `config` never holds. On SIESTA it reads *not computed on this
  route*, and its `phase_es` stays *not requested* — the one capability one
  route lacks.

**A SIESTA result's `config`** names the engine, the kind and the stage, and
the force-constant deck it was computed from: its name and sha256, every
keyword and block the deck states except the geometry (the functional, the
basis, the real-space mesh, the k-point grid, the species…), and each species'
pseudopotential by name and sha256 ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.2). *Raman for* as asked and the
modes planned are the optical citation's and the index's (`selection`'s
`asked` and `applied`); which were left out is each call's state (below).

| field | PySCF | SIESTA, this run |
|---|---|---|
| `phase_relaxation` | *empty* → *complete*; *not requested* under *Structure is already relaxed* ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.9) | the `relax` call: *complete* in every result the run writes — the first is written once the force constants are in hand — its record's `n_steps` in `relaxation.n_steps`, `enabled` true; *not requested* under *Structure is already relaxed* |
| `phase_frequencies` | *empty* → *complete* | *complete*: the `fc` call and its analysis, done before any result is written |
| `phase_ir` · `ir_route` | the dipole sweep; `analytic` or `finite-difference` | *complete* once the charges are stored (`partial_charges`), `ir_route` `charges`: the infrared derived from them when asked ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.10 ②). *not requested* with *Compute IR* off, `ir_route` `none` |
| `phase_raman` · `raman_route` · `raman_fd_step_ang` | the polarizability sweep; `finite-difference`; `SWEEP_STEP_ANG` | at every write, by the one rule below (*The Raman phase*) — `raman_route` `none` where every call was left out, no mode on ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3), or where *Raman for*'s range kept no mode. `raman_route` **`optical`**: SIESTA's optical calculation at $\pm\delta Q$ along each mode. `raman_fd_step_ang` is $\delta$ under the force-constant displacement, `null` under the zero-point fraction, where each mode's push is its own $\delta Q$ in `optical` ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 1) |
| a mode's `raman_activity_a4_amu` | the Placzek activity, stored | **null in the file**: the strength depends on the laser and the width the person asks ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2), so it is computed when asked and served beside the result — the load's `raman` view, as its `infrared` view serves the charges' infrared. The page shows the view's value where the load computed one, else the file's (PySCF's) — in the modes table's Raman column and the chart's Raman lane |
| `optical` | — | the citation a reader of the result needs: the data file's name and sha256, the light's direction, $\delta$, **the Raman step** (`step`: its rule and $f$, [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 1), the selection as applied, and per mode its $\delta Q$. $\varepsilon_2$ lives in the data file alone |
| `partial_charges`, `engine_metadata`, `relaxation` | as [`engines/vibration.md`](?doc=engines/vibration.md) § 6 states | as [`engines/vibration.md`](?doc=engines/vibration.md) § 6 states; `relaxation` from the `relax` call's own record |

**The result while the run goes.** It is kept by the run's result writer, the
pair's monitor plugin `spectrum`: when it runs, what it may do, its lock and how a failure is said
are [`execution/monitor-plugins.md`](?doc=execution/monitor-plugins.md)'s. What is the
vibration's own:

- **What it writes, each by how it changes.** The result,
  `<label>.spectra.json` and `<label>.spectra.nc`, through the result's one
  writer (`sidecars.spectra.write_spectra_payload`): the modes, the
  charges and the calls planned — once the force constants are in
  hand, again once the optical calls are planned, and at the run's end. The
  optical data file it cites, `<label>.optical.nc`
  (`spectra.optical_data`): the new call added at each optical call's end.
  Both at the run's root.
- **The citation's sha256 is the data file's as the result was last
  written.** While the run goes, the data file has grown since; a view takes
  its numbers, and the sha256 it states, from the data file itself.
- **It reads one call at a time**: the call that ended, its spectrum and its
  eigenvalues by their roles; the force-constant call as it ends, and again
  each time the result is written. Each
  optical call's state is its row's, by its mode and side
  (`siesta.vibration_phases.side_states`).
- **The force constants are in hand** where the run's `fc` call is done by
  the one done rule (§ 6), computed in this run or taken over from an
  earlier one: one predicate over the run's rows, beside `side_states` in
  `siesta.vibration_phases` (`force_constants_in_hand`), which travels with
  the job and imports on this machine. The plugin, the
  sentence of a run that holds no result (the pair's `no_result`), the
  run's count (§ 7) and the Raman queue's newest run whose `fc` call is
  done ask it, none spelling it again. **The plugin writes wherever it holds**; before, it
  writes nothing, and the run's folder opens the call at work (§ 7).
- **The Raman phase — the one rule**, while the run goes read from its
  index, and stated in the result at the run's end, with *Compute Raman* on: *complete*
  once every optical call the planning kept has run, done or failed, or was
  left out by the pick — each by its row's state (`runpoints.rows_of`'s
  `state`: *finished*, *failed*, *left out*); a call *queued*, *running* or
  *not run* — one its walk never reached, whether the job was killed or
  the index closed at a time check — leaves it *empty*, so a run stopped
  mid-phase leaves it `empty` whatever stopped it
  ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.9). Not the
  rows' `ended`: a call stamped *not run* at the index's close is ended,
  and never ran. **The planning has run** where the force constants are in
  hand and its record is written in the index's facts (`facts.selection`):
  one function beside the predicate (`planning_ran`), asked by
  the writer and the run's count (§ 7). Before it — a *Refine Raman*
  stage's taken-over `fc` call not planned yet
  (`runpoints.taken_over_unplanned`), or a run stopped before its planning
  — the phase is *empty*, and the Methods sentence says Raman was asked and
  its optical calls are not planned yet, never that none ran
  ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2, *The Methods paragraph*); once the planning ran, *complete* with `raman_route`
  `none` where no call was kept: every one left out, no mode on, or *Raman
  for*'s range kept no mode (the table above). *Not requested* with
  *Compute Raman* off.
- **What a person sees**:
  - a first run's modes appear when its `fc` call ends, and its Raman grows
    with every optical call;
  - a run that took its force constants over shows its modes from the moment
    launch fills it: a launch again's with every call it took over; a *Refine
    Raman* stage's with its Raman `empty` until its planning;
  - a run stopped at its time limit holds every call computed until then.
- **A run whose job still runs older code** — prepared before 2.120.0, its job's code copied at its prep (§ 2) —
  writes the result at a first run's `fc` record step and at its finish,
  and only the optical data file after each call between them, so the
  result's citation of that file is out of date until its finish writes
  both, or `consolidate` does; the numbers are read from the data file
  itself. A launch again's run that took its force constants over holds
  no result before its finish, or `consolidate`; a *Refine Raman* stage's
  holds it from its planning, its Raman `empty`, only the optical data
  file rewritten after.
- **The optical calls' states, as this machine's readers say them**, are
  read from the run's index to show them, and from the calls' folders to
  act on them, through the run's one reading
  ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 2.3,
  § 4.4); the optical data file and the result hold what each call computed.
  Who reads a call's state, and what an export writes of it, is
  [`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2.
- The writer writes each frame in the person's atom order — the order of
  the structure they gave — using the reference the run's `fc` call gives:
  its structure, atom index map and masses, read from that call's own
  files, whether this run computed it or took it over (§ 6).

**The optical calls' data file, `<label>.optical.nc`.** Its title states the
calculation in words, as the file holds it: *SIESTA's optical calculation:
the imaginary part of the dielectric function, eps2, for a field along the
direction /settings states -- first-order perturbation over the
self-consistent states, with no local field (independent states) -- at the
force-constant run's reference geometry and at +dQ and -dQ along every
mode planned, those of the modes off left out*, and the sections that say
more. Under `/settings`
it holds every SIESTA parameter the calls read, and the Raman step — its rule
and $f$ beside $\delta$. Its schema is `molbuilder/optical-data@6`, every version from the version floor, molbuilder 2.72.3, read by key ([`model/datafiles.md`](?doc=model/datafiles.md) § 9.0.8), and every group,
variable and attribute it holds is § 9.3 there.

- **Each frame holds what its call computed**, the file's fill value where
  it computed none; each call's state, above.
- **Refused by name**: a frame whose spectrum lies on another grid of photon
  energies than the others', or on other spin channels than the deck's spin
  computes — the calls share one deck.
- **Its photon-energy axis**, `photon_energy_ev`, is the light's energy
  $\hbar\omega$, a different quantity from `energy_ev`, which is measured from
  the leads' Fermi level ([`model/datafiles.md`](?doc=model/datafiles.md)
  § 2a). Its length is set by the run's resolution (§ 9).
- **The disk it costs**, the person's to own: at the default resolution and
  cutoff each `.EPSIMG` is about 383.4 KB of text (§ 9), 45.3 MB for a
  junction's 121 frames, carried with every done call and saved by every checkpoint.
  `.contrib.EPSIMG` — each pair of electronic states' share at each energy
  (SIESTA's `Src/optical.F`) — is SIESTA's scratch (`[optical]`'s
  `scratch`): kept beside the call, never carried and never saved. Prep
  says the sizes beside the count (§ 9).

## 9. The settings — one stage's card, a section per phase

**The phases and the catalogue's roles.** The kind table names the
vibration's three roles, each computing an SCF
([`execution/architecture.md`](?doc=execution/architecture.md) § 3.3); each
phase has one, and a catalogue item's `stages` list names the role, so the
**phase whose deck writes it**:

| phase | role (an item's `stages`) | what it computes |
|---|---|---|
| `relax` | `relaxation` | the relaxed geometry |
| `fc` | `force_constants` | the force constants, and the charges at every step |
| `optical` | `optical` | each frame's ε₂(ω) |

An item whose `stages` is the named set `"scf"` reaches every phase. The
stage's one resolved configuration feeds every phase's deck, each part
taking its items (§ 4); an override on the stage applies to every phase,
and Task setup offers the stage as one row. A SIESTA vibration's stage
carries every role (`stage_roles = "every"` in the kind table), a PySCF
vibration's `force_constants` alone. Prep holds the kind table and the
phases table to each other before any deck is written: a phase whose role
the kind does not name is an error in the shipped tables, raised as one.

| phase | its settings |
|---|---|
| every phase | the vibration's model: basis, functional, real-space mesh, k-point grid, SCF |
| `relax` | `relax_type`, `relax_steps`, `relax_force_tol`, `relax_max_displ`, `restart`; *Structure is already relaxed* (`already_relaxed`) turns the phase off |
| `fc` | `fc_displacement`; with *Compute IR* on, the charges SIESTA prints at every step (`Charge.Hirshfeld`, `Charge.Voronoi`), the infrared's source ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.3, § 5.10 ②); **the Raman step** and *Raman for*, written in this phase's `vibration` block, since its record step plans the optical calls (below) — a *Refine Raman* stage's own block too, read in place of the taken-over call's ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 4, item 2); *Refine Raman* (`raman_refine`), a later stage's switch that takes this phase over instead of computing it ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 4) |
| `optical` | planned when *Compute Raman* is on, for every mode — those on run ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3); its settings below |

**The optical phase's settings** — each a catalogue item, written into the
optical deck, and each keyword checked against SIESTA's manual
[SiestaManual542] before it is written ([`engines/vibration.md`](?doc=engines/vibration.md) § 7, I21):

- **Raman for**, `raman_modes` — `all`, every mode, or `range`, the modes
  within `raman_freq_min_cm1`–`raman_freq_max_cm1`: the setting both engines
  share ([`engines/vibration.md`](?doc=engines/vibration.md) § 3.1), applied in the job by the one selector (`select_modes`).
  No mode is skipped for its symmetry, by decision ([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md) § 3.2).
- **Light along**, `optical_direction` — `Optical.PolarizationType
  polarized` and `Optical.Vector`; z by default — one direction, fixed
  before the run, by decision ([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md) § 3.2, *The light's direction*).
- **Optical k-point grid**, `optical_mesh` — `Optical.Mesh`. Unset, the
  deck writes the stage's own k-point grid's counts (Γ alone, `1 1 1`, for a
  molecule — what SIESTA takes for a cell it judges one), Γ-centred: no
  `Optical.OffsetMesh` is written, SIESTA's default is no offset, so a k-point
  grid offset is not carried and the optical sum runs over the SCF's
  k-points only where that offset is 0.
- **Optical resolution**, `optical_broaden` — `Optical.Broaden`, 0.027 eV
  by default, written in eV, which SIESTA reads in any energy unit. SIESTA
  spreads each transition as a Gaussian of this width, on a grid a tenth of
  it, and writes only the spread spectrum (`Src/optical.F`). The width a
  person reads is applied when the result is presented, never narrower than
  this ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2). At the defaults: 7,408 photon energies up to the cutoff,
  about 383.4 KB of `.EPSIMG` text a call, and 57.9 KB in the data file per
  spin channel. It shares the cutoff's unit, so the count line divides one by
  the other (`siesta.vibration_phases.run_size_words`).
- **Optical spectrum cutoff**, `optical_energy_max` —
  `Optical.Energy.Maximum`, 20 eV, the tight tier ([`engines/vibration.md`](?doc=engines/vibration.md) § 3.1), written in eV, a
  basic setting (the form never dims it, [`web/form-schema.md`](?doc=web/form-schema.md)
  § 1.2: the tiers' own setting, the first a person decides): the
  top of the photon-energy axis the calculation runs on; a pair of states
  whose energy gap lies above it is skipped, and the spectrum ends there. It
  lies well above the laser and at what a fuller basis describes (DZP about
  10 eV, a fuller one about 20 eV); SIESTA's own default, 10 Ry (136 eV),
  adds only transitions into the basis's unphysical high states. The optical
  step's time is the number of pairs it computes: on a 312-atom gold
  junction, 40.8 eV took 8.1 h at its equilibrium point on 16 ranks, and
  20 eV would compute 42 % of those pairs, 10 eV 15 %
  ([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
  § 3.1b). SIESTA's source spells it `Optical.EnergyMaximum`;
  fdf ignores `.`, `_`, `-` and case in a label, so both spellings are one
  keyword.
- **Optical bands**, `optical_bands` — `Optical.NumberOfBands`: how many
  electronic states the optical sum takes; every one by default.
- **The Raman step** — how far each optical call pushes along its mode, by
  which of two rules: [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 1.

## 10. Where each piece lives

The run's pieces — the kind table's record of the run of points, the phases
table, the walk, the folder opener, the monitor's report steps, the job's
own steps, the result, the view and the export — are in [`engines/vibration.md`](?doc=engines/vibration.md) § 8.1's file map,
one table for the whole calculation.

## 11. What the design was checked against — H₂ in a 10 Å box

One shell script ran the three phases through one call function on SIESTA
5.4.2 of the packaged environment, each SIESTA call in its own folder,
every deck's coordinates read from `coordinates.fdf` beside it, and
molbuilder's own readers between the phases (`siesta_reader`, `read_fc` and
`hessian_from_fc`, `vibrational_modes`): 46 s in all, on 2 ranks.

| checked | measured |
|---|---|
| `%block AtomicCoordinatesAndAtomicSpecies < coordinates.fdf` | honoured: every output's first geometry is its coordinates file's, to the printed digits |
| the phases chained by the density | `fc` read `relax`'s `.DM` (*Attempting to read DM from file... Succeeded*); frame 0 read the force-constant run's `.DM` and converged in **one** SCF iteration — that file is the reference step's density ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.3) — a displaced frame in four |
| the relaxation | 6 steps, 25 SCF iterations, 11 s; the bond 0.775 Å |
| the force constants | 13 steps, 41 SCF iterations, 19 s; 13 Hirshfeld and 13 Voronoi blocks; one mode, 4271 cm⁻¹ |
| the optical single points | 3.5–5.4 s each. `.EPSIMG`: 100,001 rows (5.3 MB) at `Optical.Broaden` 0.001 Ry, 10,001 (0.53 MB) at 0.01, 1,001 at 0.1. `.contrib.EPSIMG` 30 kB. `Optical.NumberOfBands` defaulted to every electronic state (10) |
| the polarizability | $\alpha_{zz}(0)$ = 1.32 Å³ at frame 0, 1.36 Å³ at 633 nm — against the molecule's measured 0.80 Å³ mean and 1.0 Å³ along the bond: independent states, no local field ([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md) § 3.3) |
| the Raman strength | $\partial\alpha_{zz}/\partial Q$ = 4.84 Å²/amu½ static, 5.08 at 633 nm; $R(\hat z)$ = 23.4 and 25.8 Å⁴/amu — not zero for H₂'s one mode, which is Raman-active and infrared-silent |
| the broadening composed after the run ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2, step 2) | **exact**: the 0.001 Ry run's $\varepsilon_2$ widened by a Gaussian of $\sqrt{\sigma^2 - \sigma_{\mathrm{run}}^2}$ gives, at 0.01 Ry, $\alpha(0)$ 1.3208 and $\alpha(633\ \mathrm{nm})$ 1.3552 Å³, the direct 0.01 Ry run's 1.3208 and 1.3552; at 0.1 Ry, 1.3290 and 1.3648, against 1.3290 and 1.3648. The integral of $\varepsilon_2$ is 0.3290 either way; the f-sum 1.0027. The width itself moves $\alpha$ — by 0.6 % between 0.0136 and 1.36 eV — which is why every number states it |

Not measured here: a junction's optical cost and its `.contrib.EPSIMG` size
(every transition at every energy bin above 10⁻⁵), measured on one junction
frame on the machine that runs it
([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md)
§ 5.1).

## 12. Tests — each with the silent failure it catches

Each test below says what it runs and its kind — **e2e**, a real SIESTA run
made through `jobset init → prep → launch`, or **API**, molbuilder's own
calls with no engine — and the failure it catches, which would otherwise
pass unseen. The run they make: the test suite's CO₂ at 150 Ry ([`engines/vibration.md`](?doc=engines/vibration.md) § 0;
`tests/test_siesta_vibration_e2e.py` — the carbon held, *Raman for* the
modes above 1000 cm⁻¹, the two stretches, so five optical calls). The
tests of the Raman step, the strength at a laser, the weights and the
*Refine Raman* stage are [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 6.

1. **The SIESTA vibration run** — the test suite's CO₂ at 150 Ry, not
   stated relaxed (e2e). Catches:
   - a phase not joined to the one before: the index's `fc` coordinates'
     sha256 must be `relax`'s output's;
   - a call not made through its run script: its output, session log,
     monitor log and conclusion must be in its folder, each read as a point
     of the run;
   - the index, the result and the data file disagreeing;
   - a data file that does not read, by its reader and by
     `xarray.load_dataset`;
   - the result's phases and route wrong for the run: `phase_relaxation`
     *complete*, `phase_raman` *complete*, `raman_route` `optical`;
   - the run's state read *queued* before the first call, and *finished*
     once every call is done;
   - the run's notification record missing its start, a milestone after the
     relaxation and after the force constants — each saying its phase's
     outcome and the run's count — or its finish ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.9); a
     failed part reported more than once per reason;
   - **the symmetry** lost: the antisymmetric stretch must read $R(\hat z)$
     ≈ 0 beside the symmetric one — CO₂'s mutual exclusion.
2. **The same run, launched again warm** after the person stopped it once an
   optical call had started (`jobs stop`) — and a copy of it launched again
   cold, stopped, then launched warm (e2e). Catches:
   - a launch again running a done call again: `relax` and `fc` must be
     taken over, each index entry naming the run that computed it
     (`taken_from`), the entry keeping that run's facts and no stamp of its
     own, no `.continued-from` in the call's folder, and the launch running
     only the optical calls;
   - an optical call's record standing on what only a run computing its own
     force constants writes.
3. **A deck with `%block … < coordinates.fdf`**, read through the fdf
   reader, against the same deck written inline, and the atoms read from it
   (API). Catches the include not read — every deck reader would see no
   atoms.
4. **A displacement sweep's later stage**, added on Task setup in a group of
   its own, through `describe → prep → launch --dry-run` (the prep
   protocol's rows; API). Its prep says it takes the relaxation over from
   the first stage; in the first stage's group it is refused; its first
   launch waits for the first stage; `--cold` takes nothing; `--from` names
   a run, refused when that run holds no relaxation done. Catches a later
   stage that relaxes on its own by default, or shares a job with the stage
   it builds on.
5. **A file of one stage's run renamed for another stage**, over every name
   `runfiles` makes (API). Catches a call taken over keeping the
   first stage's names, so the later stage's readers find no output in it.
6. **The same sweep on the test suite's CO₂** (e2e): its `freq_half` stage's
   run takes `freq`'s `relax` call over, its record naming the call that
   computed it, its output found by the run reader. Catches the take-over
   not made, or made with names no reader finds.
7. **The test suite's CO₂ opened in the Results tab**: its list of runs
   (`tests/test_siesta_vibration_e2e.py`; e2e). Catches every call's row
   reading `run-0` alone — eight rows a person cannot tell apart.
8. **The test suite's CO₂ stated relaxed**, its structure saved with a note
    of the person's and an earlier run's `calculation` and `relaxation`
    records: the result's structure ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.10, part 1; e2e). Catches the person's
    notes dropped, or the earlier run's records carried as this run's.
9. **`consolidate`** on two copies of the stopped CO₂ run (item 12's
    `stopped` fixture; `tests/test_siesta_vibration_e2e.py`, one maker,
    `_consolidated`; e2e), its stage's folder opening nothing and naming
    `molbuilder jobset consolidate --stage freq --bundle …`. In one, run-1 is
    as its own job left it, its two result files gone and its lock naming a
    job that has ended: the Results tab's *Rebuild* goes on without asking,
    and the summary ends with the facts it had. In the other, run-1 is as an
    earlier molbuilder's job leaves it — no result at its root, no plugins'
    table, no summary and no lock, each call's copy of the job's bundle
    refusing to run, stood by one function, `_as_an_earlier_job_left_it`: the
    line, typed as named, runs in molbuilder's own process
    ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.3), and
    leaves no summary and no lock. The run's root then holds what the job
    itself had written — the same modes, and a spectrum for exactly the
    optical calls the stop read done — its relaxation *complete* and its
    Raman *empty* by the optical route, citing the optical data file beside it
    byte for byte; no call's file changed; and the stage's ladder line is
    answered (`::test_consolidate_writes_a_stopped_runs_result_from_its_calls`).
    **Beside a job still going** it stops and names that job, both result
    files as they were; with `--force` it rebuilds, and the run ends with every
    call's spectrum all the same
    (`::test_a_rebuild_beside_a_running_job_stops_and_names_it_unless_forced`).
    Catches a `consolidate` that writes nothing, a run that relaxed
    written *not requested*, a Raman asked written as none or whole, a
    call's file written over — and the writer run from the job's copied
    bundle, not in molbuilder's own process. The reference geometry's
    largest force against the tolerance the verdict was taken against
    (`engine_metadata.reference_force_criterion_ev_ang`) — on the sweep's
    later stage, the one the relaxation it took over ran to — is the force
    constants' milestone message's
    ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.9),
    and its guard of 2.94.1 is checked where that message is:
    `freq_half`'s milestone in
    `::test_a_displacement_sweep_compares_every_stages_force_constants`.
10. **A force-constant call stopped and continued over runs** (§ 6) —
    the test suite's CO₂ stated relaxed, its run stopped by its line once
    its `fc` call has eight or more movements (run-0), again after two more
    (run-1), then once the call is done and an optical call has begun
    (run-2), and launched once more to its end (run-3)
    (`tests/test_siesta_vibration_e2e.py`, `continued_fc`; e2e). It checks:
    - **where it goes on**, launched again from run-0 and from run-1: the
      new run's deck's `FC.First` the first free atom not whole, its
      `FC.Last` the same; launch's line and `status` saying how far the
      call got; the run's `.continued-from` naming the call it continues;
      the deck still *the same calculation*. Catches a call walked from its
      start again — every atom done computed again — or going on inside an
      atom;
    - **the result one run gives**: run-3's result read across the runs —
      its nudged range the call's whole, the deck it cites the first run's,
      its Hessian and its frequencies within what the SCF tolerance allows
      of the same call one run made. Catches a call read from its last run
      alone, an atom's force constants missing or counted twice.

    The Results tab's side of the same runs is
    [`web/trajectory.md`](?doc=web/trajectory.md) § 8's.
11. **A force-constant call that finished no atom** — the test suite's
    CO₂, relaxing, its run stopped once its `fc` call has begun and before
    a free atom is whole (`tests/test_siesta_vibration_e2e.py`,
    `stopped_in_fc`; e2e): `status` says *the force constants, not done,
    start over -- 01_freq/run-1 finished none of them*, and launch's dry
    run takes the relaxation over and says the same inside the start's
    parentheses. Catches a call said to continue from nothing, and a run
    whose relaxation is done said to have left nothing to go on from.
12. **The result current at every point** — the stopped CO₂ run
    (`tests/test_siesta_vibration_e2e.py`, the `stopped` fixture; e2e),
    stopped once its first optical call ended: run-1's root result read
    directly — `runs.on_label_at(stopped.attempt("freq", 1), ROLE_SPECTRA)`,
    parsed by `parse_spectra_json`, never through `_the_run`, which asks a
    finished run — holds its modes, and the optical data file beside it
    (`ROLE_OPTICAL`) a spectrum for exactly the calls the stop read done,
    with nothing run by hand; each call's state as a view shows it is the one
    an act reads; and no view opens a finished optical call's folder
    (`::test_a_stopped_run_says_its_calls_and_its_raman_line_as_its_run_answers`;
    the fixture waits for the next call's engine output, so the last call's
    plugins have run). Catches a result written only at its `fc` call and its
    end, and a view that reads a killed run otherwise than a launch does.
13. **Launch writes a taken-over run's result** — on a copy of the test
    suite's CO₂ (`tests/test_refine_raman_e2e.py`, the `refine_sent`
    fixture; e2e) with a *Refine Raman* stage added, prepared and launched
    with an activation that fails, so no call starts and anything at the
    new run's root is launch's (as `_launched_h2`,
    `tests/test_raman_order.py`): the refinement's run root holds
    `<label>.spectra.json`, its `config.stage` *refine*, its frequencies
    *complete*, `phase_raman` `empty`, and the Methods sentence saying its
    Raman was asked and its calls are not planned yet, never that none ran
    (`::test_a_launched_refinement_holds_its_result_before_its_job_starts`).
    On the road it cannot run: the writer reads the `fc` call's output,
    which the shipped example run does not carry, and a tier-1 test holds
    no engine output ([`process/testing.md`](?doc=process/testing.md) § 0).
    Catches a launched run whose folder opens nothing through the days it
    waits in a queue. A write that fails is
    `tests/test_run_plugins.py`'s, for every plugin.

---

## 13. References

Cited by key; entries and their verification records are in
`science/references.bib`. Used here: [Soler2002, Garcia2020] (SIESTA, the
program each call runs, § 0) and [SiestaManual542] (the manual each optical
keyword is checked against, § 9).
