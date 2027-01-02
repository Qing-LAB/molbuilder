# Frames from the modes — the motion toolkit

**Role:** contract — the API and framework that turn a vibration's modes into
frames: how the molecule moves, its snapshots, a mode's own frames, the frame
set they are written as
**Domain:** vibration → frames
**Companions:** [`engines/vibration.md`](?doc=engines/vibration.md) (the
foundation: the vibration calculation and every mode's data, § 6.3) and
[`engines/vibration-record.md`](?doc=engines/vibration-record.md) (every per-mode quantity, from one module);
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
(the theory: every state, the whole molecule, why each recipe is right, with
worked numbers); [`model/structure.md`](?doc=model/structure.md) § 2.2f (the
multi-frame structure, the container); [`engines/transport.md`](?doc=engines/transport.md)
§ 2a.9 and [`engines/transport-results.md`](?doc=engines/transport-results.md) § 5 (a calculation over frames);
[`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md)
§ 2a, § 2b (the calls, worked), § 10 (the generic tools of § 9.1, worked).

*(The user's decisions, 2026-11-23: the research is the person's, and
molbuilder supports it rather than packaging a fixed result; it gives the
calls to choose the modes and the random numbers and weights; the transport
calculation does not design the frames — the two are kept apart; and the
vibration calculation is the foundation, recording every mode's data.)*

**Who reads what.** A person writing frames or analysing a set starts at
the guide ([`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md)
§ 2b, § 2c, § 10); here § 2–§ 5 are the rules, § 6.1 the example notebook,
§ 9.1 the generic tools' rules.

What each release built is its row in
[`process/changelog.md`](?doc=process/changelog.md).

---

## 0. Where it sits — three parts, one direction

**Words used here.** A word the whole repository uses — *run*, *stage*,
*held atoms* — is in the README's word index
([`README.md`](?doc=README.md)); a science term, in
[`science/overview.md`](?doc=science/overview.md) § 8. The toolkit's own
words are each defined once, here; a later section adds its detail:

- a **mode** is one pattern of motion of the molecule, named by its number
  from 1 (`index_1based`); its coordinate $Q$, in amu½·Å, moves atom $A$ by
  $Q\,\mathbf L_A$, where $\mathbf L_A$ is that atom's row of the mode's
  pattern $\mathbf L$, in amu⁻½, normalised so
  $\sum_A m_A\lvert\mathbf L_A\rvert^2 = 1$ (zero on a held atom);
- its **zero-point amplitude** $Q_{\mathrm{zp}} = \sqrt{\hbar/2\omega}$ is
  the spread of $Q$ at absolute zero; a coordinate in that unit is
  $x = Q/Q_{\mathrm{zp}}$, the unit the generic tools work in (§ 9.1);
- a mode's **state** says how it moves — thermal at a temperature, $n$
  quanta, one photon added to a warm mode; a **chain** is a state written
  before it is placed on a mode: a start and the events after it, with no
  frequency yet (§ 2);
- a **frame** is one fixed geometry of the molecule, computed as an
  ordinary static calculation; a **frame set** is a few frames, each with
  its weight, written as one **pair** of files — an `.xyz` and its
  `.molstruct.json` — in the project's structure topic, the folder
  (`<project>/structure/`) where saved structures live (§ 5); frame 0 is
  the relaxed geometry;
- a **snapshot** is a frame in which every mode moves at once, each drawn
  at random from its own state (§ 3.3);
- a **Gauss rule** of a state is the fewest frames, with their weights,
  that reproduce the state's averages $\langle Q^k\rangle$ up to a given
  power — $m$ frames up to $k = 2m - 1$; a mode's own frames are its
  state's Gauss rule (§ 4);
- a **row** is one named value a set states — its rule, its seed, each
  frame's weight — with its unit and meaning (§ 5.1);
- a transport calculation **cites** a frame set when it takes the set as
  its structure, its settings copied from frame 0's relaxation record
  ([`engines/transport.md`](?doc=engines/transport.md) § 3.1); a set
  that states no such record is no *transport citation*;
- the **probe** is PySCF's orbital energies computed again at a few
  geometries along a mode — its probe **nodes**, the frames of the mode's
  thermal state ([`engines/vibration.md`](?doc=engines/vibration.md)
  § 4.8);
- *science § n* below is
  [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
  § n, the theory every rule here follows.

```mermaid
flowchart LR
    V["the vibration calculation<br/>(engines/vibration.md)<br/>every mode: frequency, pattern L,<br/>masses, Q_zp, the record's values"]
    K["the motion toolkit<br/>(this chapter)<br/>a state for each mode →<br/>snapshots, one mode's frames,<br/>or the person's own frames"]
    S["a multi-frame structure<br/>(model/structure.md § 2.2f)<br/>frames + each frame's weight<br/>+ the maker's rows, as written"]
    T["a calculation over frames<br/>(engines/transport.md § 2a.9)<br/>each frame computed and kept,<br/>Σ weight × result"]
    V --> K --> S --> T
```

| part | owns | does not |
|---|---|---|
| **the vibration calculation** | computing the modes and recording every mode's data in the result ([`engines/vibration.md`](?doc=engines/vibration.md) § 6) | decide how the molecule moves |
| **the motion toolkit** | describing how the molecule moves — a state for each mode — and turning it into frames with weights, by the person's choice of modes, states, recipe and count; writing them as a frame set with rows that say what was done | run a calculation, average one, or choose the model for the person |
| **the frame set** | the frames, each frame's `weight`, and every other row its maker wrote, carried as written ([`model/structure.md`](?doc=model/structure.md) § 2.2f) | mean anything to the calculation but the weights |
| **a calculation over frames** | computing each frame as an ordinary static calculation, keeping every frame's result, and stating $\sum_f w_f\,X_f$ ([`engines/transport.md`](?doc=engines/transport.md) § 2a.9; [`engines/transport-results.md`](?doc=engines/transport-results.md) § 5) | know where the frames came from, or design, interpret or re-weight them |

**The dependency runs one way.** The toolkit reads the vibration's result
and writes a frame set; a calculation reads the frame set. Transport — its
record, its data file, its composition — reads a set through the frame-set
container (`frameset`, `frame_average`) and asks nothing of the toolkit but
the one value of the weights' rule, the sum's tolerance, which the
toolkit's statistics hold because they travel beside a job
(`sampling.WEIGHT_SUM_TOLERANCE`); what a number is, it asks of `units`.
**Of a structure it cites, transport reads what it reads of every structure**
— its atoms, labels and box, frame 0's `info.calculation` (the settings it
takes its own from, required) and a relaxation record of its geometry
(`info.relaxation`) ([`engines/transport.md`](?doc=engines/transport.md)
§ 3.1) — and **none of the maker's own rows or `info` keys**: not
`vibration_run`, not `info.state` or `info.sampling`, nothing of § 5.1 but
each frame's `weight`. **The electrode check is transport's.** The one check of the frames that
needs transport's own knowledge — that no electrode atom moves beyond the
leads' tolerance — is asked when a calculation cites the set, which runs as
set and says which atoms
([`engines/transport.md`](?doc=engines/transport.md) § 2a.9); the toolkit's
writer checks what it owns (§ 5). A set's rows are its own information:
transport's pages show each by its stored name, value and unit and
interpret none ([`engines/transport-tab.md`](?doc=engines/transport-tab.md) § 2).

**The model is the person's.** Which modes move, in which state, with which
recipe and how many frames, is a research decision; the toolkit gives each
piece correctly and lets them be combined, states every choice in the frames
it writes, and never decides one. Transport is the same calculation whatever
the frames are.

---

## 1. Where each piece lives, and what it reads

**A script needs one import**, `molbuilder.postprocess` — the one import of
a person's script ([`model/parse.md`](?doc=model/parse.md) § 3):

```python
from molbuilder.postprocess import vibration, states, dist, write_frame_set, read_frame_set
```

It hands on the vibration's reader, `vibration`; the frame-set writer and
reader; beside them `frame_rows`, `weights_for_set`, `reaveraged` and
`outermost_move`; and the generic tools — `Oscillator`, `states`, `dist`,
`oscillator`, `sampling` (§ 9). What `reaveraged` joins, and what it
answers, is § 7.

**What `v` knows.** `v = vibration(path)` takes a folder of the vibration
calculation — its run's, or another read as the run it names (below) — or
either result file in its run — its JSON or its `.nc`, one answer. **What a
`Vibration` holds of the result** — its modes and each mode's stored values,
what every mode shares (the free atoms, every atom's mass, element and
position, the record's temperature, the modes' temperatures), the force
constants and `with_masses`, the bonds and their widths, and a probed mode's
probe — **is [`engines/vibration-record.md`](?doc=engines/vibration-record.md)
§ 6's (*Reading it, and computing with it*), field by field, with its
diagram of the objects a person computes with**. This chapter adds what a
frame set needs of where the vibration came from, filled when the path is
read:

| attribute | what | filled by |
|---|---|---|
| `v.read_path` | the path read, as given | the read |
| `v.run` | the vibration run's folder — the run the folder read names; `None` where a result file was read | a folder read |
| `v.said` | which run was read, one sentence, where the folder named is not that run's own — *read CO2/01_freq/run-0, the stage's newest run*; `()` else | a folder read |
| `v.result_sha256` | **the result JSON's sha256** — the `.nc` states it as `json_sha256`, so it is the same whichever file was read: the set's provenance row (§ 5) | the read, either file |
| `v.relaxation_calculation` | **the settings of the relaxation frame 0's geometry came from** — frame 0's `info.calculation`, which a transport citation takes its own settings from ([`engines/transport.md`](?doc=engines/transport.md) § 3.1, § 2a.7): where the vibration's own run relaxed it, its `relax` call's settings ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 1); where the structure was stated already relaxed, the record that structure states (its `info.calculation`, written when it was saved from its optimization); `None` where there is none | a run's folder read |
| `v.relaxation_said` | why `v.relaxation_calculation` is `None`, in the words a set written of it says | a run's folder read |

Why the relaxation's record and not the vibration's own settings: on a gold
junction bridged by benzene-1,4-dithiol, the vibration ran at a 1×1×1
k-grid and 300 Ry and its relaxation at 5×5×1 and 400 Ry, and a transport
calculation citing a set stamped with the vibration's settings took the
cheaper ones.

**Which paths it reads** *(the user, 2026-12-02: "read that run, and say
which" — "it has to be explicit. I don't like implicit operations")*. A
folder of a vibration calculation is read as **the run it names**, by one
rule, `vibration_frames.result_file_of`, which this section owns and every
vibration door and the export ask
([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2 for
the export's own part), with its run: the result, the JSON's sha256, the
structure and frame 0's relaxation record.

| the folder named | the run read | said |
|---|---|---|
| a run's own folder, `01_freq/run-0` — a run, or a run of points' root | that run | nothing |
| a folder inside a run — a call's, `run-0/fc`; a point's | that run | *read CO2/01_freq/run-0, the run CO2/01_freq/run-0/fc lies in* |
| a stage's folder, `01_freq`, or one in it outside its runs | the stage's newest run | *read CO2/01_freq/run-0, the stage's newest run* |
| the calculation's folder | its first stage's newest run | *read CO2/01_freq/run-0, the newest run of CO2's first stage* |
| a result file at a run's root, `run-0/CO2.spectra.json` | that run's, the file itself | nothing |
| a result file in no run — a copy elsewhere, an export's output, a stage's or the calculation's folder, a folder inside a run | none | refused by name (below) |

**Every door says which run it read** where it is not the folder named,
in the answer the person reads: `vibration` in `v.said`, the views
(`raman_view`, `infrared_view`) first in their `said`, the frame-set doors
— `frameset from-mode` and *Write frame set…* — first among the notes they
print, and the export in its `said`
([`model/datafiles.md`](?doc=model/datafiles.md) § 5a). One rule answers
them all: `vibration_frames.result_file_of(path)` → `NamedResult(path, run,
said, reading)` — the result file, the run's folder, the sentence, and the
one reading of the run of points the result belongs to, each call's state
by which a view of its Raman says a call (`None` for a run of one) — which
the vibration doors and the export (`spectra.export.result_path`) ask, its
file part the Spectra page's load too
([`web/spectra.md`](?doc=web/spectra.md) § 7). A result file named belongs to the run
of points the one reading finds it in (`runstatus.run_reading`,
[`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 6): at
its root, by whatever path it is named. **It reads
the run's state first, then its result**, through the one function every
reader of a run's result asks — `continuation.run_result` for a run named,
`continuation.stage_result` for a stage's folder or the calculation's
([`execution/architecture.md`](?doc=execution/architecture.md) § 3.2;
[`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2, *What a
run's result is fit for*): a run holding its result is read as the Results tab
reads it, going or ended; one holding none is said in the one sentence
below. The export, handed a file, asks it of the folder the file lies in
([`model/datafiles.md`](?doc=model/datafiles.md) § 5a), where the vibration
doors read a file as a result file or refuse it. **What the run read then
refuses says which run it was, first** *(the user, 2026-12-02: a refusal
after the resolution names the run too)*: every read a door makes of the
run it resolved, in the same call, is held by
`NamedResult.refusals_name_the_run()`, so what that call then refuses — a
file the run lacks or a result of an older schema (`vibration` itself), a
laser or a direction that is none (the views), a mode the result does not
hold (the frame-set doors), a laser for a result with no spectrum to take
it to (the export) — is refused with the sentence first,
*read CO2/01_freq/run-0, the stage's newest run: the result has no mode 99:
its modes are numbered 1 to 4*; the same refusal, of the same kind, with
nothing before it where the run's own folder or a result file was named.
A `Vibration` is answered once its run is read, so a later call on it —
`vibration("methanol/01_freq").mode(99)`, the stage's folder read — refuses
in its own words, *the result has no mode 99: its modes are numbered 1 to
12*, the run read said already in `v.said`.
`postprocess.outermost_move` answers a bare number, which cannot say which
run it read, so it takes a run's own folder or a result file in it alone: a
vibration read from another folder of the calculation is refused by name
by the toolkit's door (`outermost_move_of`, § 4), naming the run's folder
to give, and that `vibration(path).said` says which run a folder names (*…
is not a run's own folder, and outermost_move answers a number, which
cannot say which run it read -- name the run's folder, …/CO2/01_freq/run-0,
or its result file; vibration(path).said says which run a folder names*).
The sentence of a run that holds no result is its pair's `no_result` part
([`execution/architecture.md`](?doc=execution/architecture.md) § 3.3) —
each vibration pair's composing the one sentence, the run named and its
state said (`_no_result_at`), with its own way on — handed the calculation
as its verb opened it and `got`, the run's `RunResult` whole, as
`continuation.run_result` answered its caller, never read again (A8): its
state and detail and, a run of points, its one reading. The pair's part
is asked for a run whose state was read; a run whose calculation does not
open, or whose state cannot be read, has no `RunResult` and gets the run
door's own sentence (below). **A SIESTA vibration's**, its words
composed by `vibration_frames.no_result_words(calc, got)`: *pending*, its state's own
way on (its next launch fills it anew); *queued* or *running*, the run's
result writer writes it once its force constants are in hand
([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8) — the one predicate, asked over
`got.reading`'s rows; ended, it ended without one, its session log saying
why; and, launched — queued, running or ended — where its force constants
are in hand and the run is its stage's newest
(`materialize.latest_attempt`), `jobset consolidate` named — when a run
needs it is the definite rule's
([`execution/job-system.md`](?doc=execution/job-system.md) § 5.3). A pending run holds no result
`consolidate` could change, and a run that is not its stage's newest is
never sent to it, which takes the newest alone: ended without one, its
stage's newest run is named. **A PySCF vibration's**
(`pyscf_no_result_words`): not ended, its script writes it as it starts
([`engines/vibration.md`](?doc=engines/vibration.md) § 4.1); ended, it ended without one. **Where they
live**: both vibration pairs' `no_result` and `result_line` parts are the
vibration's own, in its package — `spectra.ladder_line`, declared in the
kind table as every vibration part is
([`execution/architecture.md`](?doc=execution/architecture.md) § 3.3, a kind's own module in its kind's
package). Each `no_result` part asks this module for its words — SIESTA's
`no_result_words`, PySCF's `pyscf_no_result_words` — the reader's own
sentence composers, which name the run and say its state
(`_no_result_at`); the run door here asks the pair's part through the kind
table, never a composer by its kind's name. The displacement sweep's record
says it ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.9), the run door, the ladder's row and the stage's
folder where its newest run holds none
([`web/results.md`](?doc=web/results.md) § 0.1, § 2.4) — each through the pair's part, never
`_no_result_at` itself. A run is
named one way in every sentence: the calculation's folder's name and the
path below it, as the ledger spells it (`CO2/01_freq/run-0`). The run's
folder a `Vibration` and a `NamedResult` hold (`run`) is the folder itself,
a path; the state its resolution read, the `NamedResult`'s `run_state`
(and a result file's whole answer, `run_answer`), is what its views and its
export say *yet* by, never read again; a Raman view's `run` is another
fact — the run its optical calls
record they were computed in, as that file states it, which its export
writes (`computed_in`).

**A result file is read in its run** *(the person, 2026-12-31: "reading a
.json outside a result dir without any sign of additional information is
simply not the right way to do it")*: either of its two, at its run's
root, whichever kind of run, a run of one (PySCF) or a run of points
(SIESTA), is read itself, with the JSON's sha256, its run's one reading and how
its run is doing, asked once (`runstatus.run_answer`), by
`vibration_frames.result_in_its_run(path, *, run_of_points=None)`, the
rule's file part, which `result_file_of` and the Spectra page's load ask
(`run_of_points` the run's `runstatus.RunReading`, where the caller read it
already). Its refusals are the file's place alone
(`vibration_frames._placed_in_its_run`), read before any of its run, so a
door that reads the run once more — `vibration(path)` reads none, *Write
frame set…* reads it through the run's folder — reads it once per answer
([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 6). A calculation
copied whole, wherever it lies, carries its records, so its runs and their
results read there as at home (`calcdirs.where`, its folders stating their
place). **A result file is its run's where it lies at the run's root**
(`vibration_frames._placed_in_its_run`, which asks `runs.on_label_at` —
where the run's own steps write its result, the one home of where a run's
result lies); **any other is a result file in no run** — a copy elsewhere, a run's folder copied without its calculation,
an export's output, one in a stage's or the calculation's folder
(`calcdirs.Where`'s `run_folder` none), one in a folder inside a run — and
is **refused by name**, in one sentence written once (`vibration_frames.IN_NO_RUN`):
*…/copies/CO2.spectra.json: a result file in no run -- a vibration result
is read in its run: name its run's folder (…/01_freq/run-0) or the result
file there; or read this file as a record, as it is --
postprocess.read_spectra_data for a .spectra.nc, postprocess.parse for a
.spectra.json*. The record readers
([`model/parse.md`](?doc=model/parse.md) § 3) read any copy as the record
it is, wherever it lies; none of a run's words — a call's state, the run
read — is said of a file no run holds.
**Refused by name** too (`FrameSetError` for a folder): a folder no run of
ours lies in, or a path that is neither, naming both forms it reads — not there
(`SpectraJsonNotFoundError`, a `FileNotFoundError`), a file of another name
(`SpectraJsonError`); at the run door, which reads a folder alone, a file —
naming the folder of the run it lies in — or nothing there; a calculation
of another kind, named as a sentence names it (*methopt is an
optimization, not a vibration*); a displacement sweep's own folder, its
stages each a run of its own — no one result is the folder's, before any
stage has run too — by the sweep's one rule
(`displacement_sweep.why_no_sweep`) — name a stage's folder or a run's
(*CO2 sweeps the displacement over 2 stages, each a run of its own -- name
one: a stage's folder (its newest run is read) or a run's*;
`SeveralResultsRefused`, whose `fact` the export says with a way on of its
own); a folder of a
stage the description no longer holds, or a run in it — its runs' state is
read through the description (*CO2/01_freq is a folder of the stage freq,
which CO2's description no longer holds -- put the stage back in the
description to read its runs*); a stage with no run yet (*H2/01_freq has no run yet: there is no
result to read*); and
**a run that holds no result, named, with its state** as `run_result`
answered it — pending: *CO2/01_freq/run-1
holds no vibration result yet (CO2.spectra.json): its state is pending
(opened by a launch whose send was refused -- not launched; its next launch
fills it anew)*; queued or running: *… holds no vibration result yet
(CO2.spectra.json): its state is running -- it is written once its force
constants are in hand*; ended: *… holds no vibration
result (CO2.spectra.json): its state is failed (…) -- it ended without
one; the run's session log says why*; launched — queued, running or
ended — its force constants in hand, the stage's newest run: *… -- molbuilder jobset consolidate
--stage freq --bundle P/spectrum/CO2 writes it from its calls*; ended, a
run not its stage's newest: *… -- it ended without one; its stage's
newest run is CO2/01_freq/run-1*; a state that cannot be read — its
launch record does not read (`unreadable`), or its calculation does not
open — *… holds no vibration result (CO2.spectra.json), and its state
cannot be read: …*, never called ended — never another run's result read
in its place. What the result's reader refuses — a result of an older
schema among it ([`engines/vibration.md`](?doc=engines/vibration.md)
§ 6.1) — is passed on, the run said first.
The `frameset from-mode` command reads a folder so. *Write frame set…*
hands the result the page shows, read in its run
(`vibration_frames.frameset_from_result`): at its run's root, through the
run's folder, so — its set naming its run. `read_frame_set` reopens a
set's vibration from the run its `vibration_run` row names (§ 5).

**What a set says of its provenance**, said and never refused:

- a vibration read from its result file, in its run, writes a set with no
  `vibration_run` row and no `info.calculation`, said in short sentences
  (`vibration_frames._no_run_said`): what it names and the one reason
  below, why — read from its file, not its run's folder — and the way on,
  read the run's folder — *this frame set names no vibration run and
  carries no record of its relaxation, so a transport calculation, which
  takes its settings from that relaxation, cannot cite the set: the
  vibration was not read from its run's folder but from CO2.spectra.json.
  To write one it can cite, read the run's folder, vibration(run_folder).*;
- a PySCF run's deck, which records no relaxation settings, and a
  structure stated already relaxed that states none, write a set with its
  `vibration_run` and no `info.calculation`, said so.

Both cases give one reason, in one wording
(`vibration_frames.TRANSPORT_CANNOT_CITE`): *a transport calculation, which
takes its settings from that relaxation, cannot cite the set* — it cannot
cite such a set until its relaxation is recorded. The sentence each case
prints is the writer's own (the second, on the carried methanol, in
§ 3.4's example).

**Each object knows where it came from**: a `Mode` carries its result
(`m.vibration`, left out of the mode's repr and comparison, so `Vibration` →
`Mode` → `Vibration` never recurses), a `ModeDistribution` its mode, and
`Frames` the mode's state they were made from (`f.mode_distribution`), so the
writer (§ 5), `write_frame_set(path, f)`, reaches the run, the structure and
the state's rows. A distribution alone, of no mode, has its own frames in
$x$ (its Gauss rule, § 9.1) and no geometries.

**Modes are named by their number**, `index_1based` — the number the
result, the spectrum tab and a frame set's `mode_index_1based` use — in the
toolkit's calls as in the record's: `assign_state(7, …)`, `modes=[7, 8]`,
`mode_selection().add([7])`.

**A scaled vibration, and one at other masses** —
`v.with_frequency_scale(0.96)` and `v.with_masses({5: 2.01410177812})` —
are the record's calls; what each does, its rules and its example are
[`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6. What the
toolkit adds: every set made from such a vibration says so — its
`frequency_scale` row, its `mass_amu` channel and its `mass_source` row
(§ 5.1) — and a set read back is brought to its own masses and its own
scale (§ 5).

**For developers — the modules, and what travels with a job.**

| module | where it runs | holds |
|---|---|---|
| `oscillator` | beside a job too (it travels with `vibration`) | one harmonic oscillator of a frequency (§ 9.1 module 1) |
| `oscillator_state` (`states`) | beside a job too | a mode's state built in steps: a chain, and the state it gives on an oscillator (§ 9.1 module 2) |
| `distribution` (`dist`) | beside a job too | one coordinate's distribution (§ 9.1 module 3) |
| `sampling` | beside a job too | keyed random streams; a mean and its error (§ 9.1 module 4) |
| `vibration` | beside a job, in `mb_pyscf.pyz` and `mb_vibration.pyz`, and on the host | the molecule: its modes, a state assigned to a mode, the motion and its snapshots, the frames, the bond check |
| `vibration_frames` | on the host only | frame sets: the one writer and reader, the rows' vocabulary, a folder of a vibration calculation read as the run it names and as its vibration, what the command line and the page share |

All six are import layer L2 ([`README.md`](?doc=README.md), *layer*).

**What travels with a job.** `vibration` runs beside a job in two bundles
— `mb_pyscf.pyz`, the zip of molbuilder's own modules a PySCF script
imports, and `mb_vibration.pyz`, the one a SIESTA vibration's own Python
steps import (what each carries and the rule for joining one,
[`execution/architecture.md`](?doc=execution/architecture.md) § 3.3, *What
ships beside a job*) — so it imports
molbuilder's modules two ways, inside molbuilder and by their bare names
beside a job, and only those its `TRAVELS_WITH` lists:

- the constants (`constants`) and the four generic modules above;
- `spectra.selection`, the frequency-window rule molbuilder's per-mode steps
  choose by, and the one wording of a window (beside a job the file
  `mode_selection.py`);
- `spectra.normal_modes`, which `with_masses` diagonalises with;
- `spectra.activity`, the activity rule the selection's `select` step keeps
  modes by (§ 3.1), and whose share words the Raman step's wording uses;
- `structure`, the one spelling of a frame and of an atom in a message;
- `units`, the units table's spelling of a unit on a page and what a
  number is ([`model/datafiles.md`](?doc=model/datafiles.md) § 2c).

On the host alone it asks `chemistry`'s mass words, for `mass_source`. Of
the generic modules, `oscillator` imports the constants and `units`,
`oscillator_state` and `distribution` each import `oscillator` and `units`,
and `sampling` `units` alone — nothing else of molbuilder.

**`vibration` holds** the molecule, built on the generic tools:

- `Mode` — its oscillator `m.oscillator`, and `m.assign_state(chain_or_distribution)`
  → a `ModeDistribution` (§ 2): its draws, frames, weights and moves; `Frames`,
  a mode's own frames (§ 4);
- `Vibration` — `displaced({...})`, the one rule $\mathbf R^0 + \sum_k
  Q_k\mathbf L_k$ ([`engines/vibration-record.md`](?doc=engines/vibration-record.md)
  § 2); `with_frequency_scale(...)` and `with_masses({...})`; and
  `motion(chain_or_distribution)`, the molecule's motion;
- `Motion` and `Snapshots`, the motion and its snapshots (§ 3); `ModeSelection`,
  the modes that move chosen in steps (`v.mode_selection()`, § 3.1);
  `ModeTable`, every mode of a motion and its state (`motion.mode_table`,
  § 3.1);
- the analyses of a snapshot set's results (§ 7);
- the bond check over the bonds its reader hands it (`v.bonds`,
  `BondStretches`, § 4.1).

**`oscillator` holds the mechanics every mode's numbers take**, each with
its one home there: `zero_point_amplitude_amu12_ang`,
`bose_einstein_mean_quanta`, `bose_einstein_temperature`,
`spread_of_quanta`, `thermal_spread_amu12_ang`,
`classical_spread_amu12_ang`, `checked_temperature_k` (§ 9.1 module 1). They
are read by `vibration`, by the result's writers (`spectra.derived`,
`spectra.normal_modes`), by the spectrum tab's server code
(`web.blueprints.spectra`) and by `vibration_frames`, and handed to a
person's script as `postprocess.oscillator`.

**`vibration_frames` holds** what needs the host. Its imports point down
alone, never into transport: `vibration` and the generic tools, the
result's own `spectra.derived` and `spectra.normal_modes` (the check on
read's rule of two frequencies), the structure, its pair and its codec,
`frameset`, the units table, the result's reader (`sidecars.spectra`) and
its files' roles (`runfiles`), the one refusal of an unknown key
(`persist`), and for the run a folder names the run door (`runs`), the
layout's doors (`identity`, `jobset.naming`, `jobset.materialize`,
`jobset.ledger`'s spelling of a folder, `jobset.errors`), the one door for
a run's state (`jobset.continuation`, `calculation`, `parse.dirs.job`),
where a folder lies and the run a file belongs to, read once with how it is
doing (`calcdirs`, `jobset.runstatus.run_reading`,
`jobset.runstatus.run_answer`), the kinds' words (`kind_table`),
the displacement sweep's one rule (`spectra.displacement_sweep`), the
projects tree and the SIESTA calls' names (`siesta.vibration_phases`), and
a printed command's spelling — the `consolidate` line its sentence names
(`jobset.commands`: `command`, `option_flag`). It
sits on no floor of
[`execution/architecture.md`](?doc=execution/architecture.md) § 2.1 — it imports floor 6's `runstatus`, so
what it holds is asked by floor 6 and above, never below — the `no_result`
parts that ask its sentences among them (§ 1, *Where they live*): its
callers are the surfaces, `postprocess`, the Spectra page's load, which
asks its rule for a result file in its run (`result_in_its_run`), the
export (floor 6), which asks
its one rule of the run a path names and holds its reads in the which-run
sentence (`NamedResult.refusals_name_the_run`), the displacement sweep's
record (`spectra.displacement_sweep`, the sentence of a run that holds no
result, through the pair's `no_result` part, which the run door, the
ladder and the stage's view ask too) and the tool that
carries the example runs
(`tools/make_example_runs.py`, the run a calculation's folder names). It imports with the notebook
env's packages (`molbuilder-jupyternb`, numpy beside molbuilder's own
modules), so the example notebook runs it there
([`web/jupyter.md`](?doc=web/jupyter.md) § 7):

- the rows' vocabulary (`ROWS`, § 5.1), and a set's `assumptions` row
  (`assumptions_of_a_mode` for a mode's own set; a snapshot set's beside it);
- the result a path names and which run was read, `result_file_of(path)` →
  `NamedResult(path, run, said, reading)` — a folder of a vibration calculation the
  result of the run it names, a result file itself (*Which paths it reads*,
  above) — the one rule `vibration_of`, `vibration_of_run`,
  `postprocess.raman_view`, `postprocess.infrared_view` and the export ask,
  refusing a path that is neither by naming both forms (`TWO_FORMS`), a
  displacement sweep's folder by `SeveralResultsRefused`; each read after
  it held by `NamedResult.refusals_name_the_run()`, the which-run sentence
  first in what it refuses; a run that holds no result in its pair's
  `no_result` sentence;
- the sentences the vibration pairs' `no_result` parts ask for (§ 1,
  *Where they live*): SIESTA's `no_result_words(calc, got)`, PySCF's
  `pyscf_no_result_words(calc, got)`;
- a folder read as its run's `Vibration`, `vibration_of_run(folder)`: the
  run's result through the result's reader, the run, the JSON's sha256
  (`sidecars.spectra.result_sha256_of`), the structure and frame 0's
  relaxation record (`runs.view_of`, `parse.contract.contract_of`), and
  `said`, refusing by name (`FrameSetError`, the way on naming the run's
  folder) what `result_file_of` refuses;
- either form read as a `Vibration`, `vibration_of(path)`, which
  `postprocess.vibration` hands on; `vibration` itself never reads a run's
  folder;
- the one frame-set writer and its reader (`write_frame_set` → `Written`,
  `read_frame_set` → `Frames`, `Snapshots` or `FrameSet`, each carrying the
  set's rows as written, `rows`; § 5);
- the weights of a set's rows for a state (`weights_for_set`, § 7);
- a mode's outermost move for any state, by the mode's number
  (`outermost_move_of`, § 4);
- what the command line and the page share (§ 6): their named choice turned
  into a chain (`doors_chain`; the page's ask read by `read_state_ask`,
  its keys `STATE_ASK_KEYS`, a refusal `StateRefused`); a mode's own set
  written — from a folder, the command line's (`frameset_from_mode`), or
  from the result a page shows, in its run (`frameset_from_result`), each
  → `ModeFrames`, the frame counts offered
  `vibration.OFFERED_NODES`, which the probe offers too); and what a state
  means for a mode before its set is written (`readout`, which the page shows
  under its dialog), its quanta said beyond `HARMONIC_LIMIT_EV`.

**No call of `vibration` reaches `vibration_frames`**: the foundation's
module never depends on the module built on it. A set read back carries its
rows as written on `Frames` and `Snapshots` (`rows`, § 5), which the reader
fills and `vibration` only stores.

---

## 2. One mode's state — a chain or a distribution, assigned to the mode

*(The user's rule, 2026-11-26: one consistent layer of calls for generic
needs, every special case a combination of its tools.)* A mode's state is
made with the generic tools
(§ 9): a **chain** — a start and the events after it, in the order they
happen (`states.thermal(temperature_k=300).quantum_level_up()`) — or a
**distribution** of $x = Q/Q_{\mathrm{zp}}$ of the person's own
(`dist.LevelList(p)`, …). **Assigning it to a mode** gives it the mode's
numbers; the molecule adds only what needs atoms or the mode's number.

**The examples in this chapter run on the carried methanol** — the PySCF
run molbuilder ships (§ 6.1) — copied first into a scratch projects tree as
project `P`'s calculation `spectrum/methanol`, never into yours, by the
first lines below. They run in one Python session, in the order they
appear; each output is what running it printed, numpy at four decimals. Its
atoms, from 0: C 0, O 1, the three methyl H 2–4, the hydroxyl H 5. Mode 1
(338.09 cm⁻¹) is the soft torsion that turns the hydroxyl H about the C–O
bond; mode 3 (1107.89 cm⁻¹) is the C–O stretch. On a run of your own,
leave out the scratch lines and name its folder.

```python
>>> import os, shutil, tempfile
>>> from pathlib import Path
>>> import numpy as np
>>> np.set_printoptions(precision=4, suppress=True)
>>> from molbuilder import data_dir
>>> from molbuilder.postprocess import vibration, states, structure_dir
>>> os.environ["MOLBUILDER_PROJECTS"] = str(Path(tempfile.mkdtemp()) / "projects")   # a scratch projects tree
>>> carried = data_dir() / "examples" / "vibration-frames-run"
>>> _ = shutil.copytree(carried / "methanol", structure_dir("P", "spectrum", "methanol"))
>>> run_folder = structure_dir("P", "spectrum", "methanol") / "01_freq/run-0"
>>> v = vibration(run_folder)
>>> m = v.mode(3)                                 # the C–O stretch
>>> d = m.assign_state(states.thermal(temperature_k=300.0).quantum_level_up())   # of a 300 K sample, the molecules that absorbed one photon
>>> d.words
'thermal at 300 K (0.00495 mean quanta); one quantum level up'
>>> round(d.mean_quanta, 4), round(d.spread_amu12_ang, 4), d.temperature_from
(1.0099, 0.2144, 'given')
>>> d.distribution.words                          # its distribution of Q, in amu½·Å
'one quantum added to a thermal state of 0.00495 mean quanta, scaled by 0.1234'
>>> d.draw(4, seed=1)                             # four coordinates from the mode's own stream of seed 1
array([-0.0894,  0.1036, -0.2571, -0.1604])
>>> d.frames(5).q_amu12_ang[:, 0], d.frames(5).weights     # its own five frames (§ 4)
(array([ 0.    ,  0.2236, -0.2236,  0.4062, -0.4062]), array([0.2304, 0.3524, 0.3524, 0.0324, 0.0324]))
>>> m.assign_state(states.thermal()).words        # an open start: the record's temperature, said
"thermal at 300 K (0.00495 mean quanta), the record's temperature"
```

`d.distribution` answers as every distribution does — `.pdf(q)`,
`.cdf(q)`, `.moment(k)`, `.quantile(p)`, `.gauss_rule(n)` (§ 9.1 module 3);
`d.state` is the chain placed on the mode's oscillator (`.populations`,
`.mean_quanta`, `.words`); `d.weights_at(q)` gives the weights of frames
placed elsewhere (§ 7).

**What assigning does** (`m.assign_state(chain_or_distribution)` → a
`ModeDistribution`):

1. a chain is placed on the mode's oscillator, `m.oscillator` —
   `Oscillator(m.frequency_cm1)` — its thermal start's mean quanta from the
   mode's frequency, an open temperature its caller's (the table below), and
   its distribution taken by `dist.of_state`: a closed form where the chain
   makes one of the distribution families of § 9.1 module 3 (a bell curve,
   one quantum added to a bell curve, a level), its list otherwise; a
   distribution given is taken as it is, in $x$, the person's;
2. the distribution is put in the mode's unit, $Q = Q_{\mathrm{zp}}\,x$ —
   `distribution.scaled(Q_zp)`, a generic distribution of $Q$ in amu½·Å, so
   its density, averages, quantile, own frames and re-weighting are the
   generic tools' own;
3. its draws are keyed by the mode's number (§ 3.3).

**Refused by name**: a mode of no positive frequency — an imaginary one, or
one at 0 cm⁻¹, which is no imaginary mode ([`engines/vibration-record.md`](?doc=engines/vibration-record.md)
§ 2) — which has no oscillator, named at its frequency, *mode 1,
at -120 cm⁻¹, has no positive frequency (imaginary, or zero): it has no
harmonic state*; anything but
a chain or a distribution; what placing a chain refuses (§ 9.1).

| `d.` | answers |
|---|---|
| `mode` | the mode |
| `chain` | the chain as given; `None` for a distribution given |
| `state` | the chain placed on the mode's oscillator, an `OscillatorState`; `None` for a distribution given |
| `given` | the distribution given, in $x$, as given — what its words and record read; `None` for a chain |
| `distribution` | the distribution of $Q$ in amu½·Å: the one in $x$ (`given`, or `dist.of_state(d.state)`) scaled by $Q_{\mathrm{zp}}$, a `dist.Scaled` whose `base` and `scale` are flattened (§ 9.1) — for a distribution given already scaled, its own base and the two scales multiplied |
| `temperature_k`, `temperature_from` | the temperature of the state's start — a thermal or classical one's — and where it came from: `"given"`, `"the record's"`, `"the motion's"` (`vibration.GIVEN`, `THE_RECORDS`, `THE_MOTIONS`); `None` for a start of no temperature (the ground state, a level, a mean) and a distribution given. A set's rows re-weighted at an open start take the set's temperature, said in § 7's own words — no assigned state holds it |
| `spread_amu12_ang`, `mean_quanta` | $\sqrt{\langle Q^2\rangle}$; the state's mean number of quanta (`d.state.mean_quanta`), `None` for a classical state or a distribution given |
| `words` | the state in words: the chain's steps, a temperature taken said right after the start's temperature (*thermal at 300 K (0.621 mean quanta), the record's temperature; one quantum level up*), or the distribution's own words, said as the person's |
| `atom_rms_ang` | each atom's r.m.s. move, $\sqrt{\langle Q^2\rangle}\,\lvert\mathbf L_A\rvert$ — 0 for a held atom ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2b.2) |
| `draw(size, *, seed, start=0)` | coordinates `start` … `start + size − 1` of the mode's own stream of `seed`, `sampling.normal_stream((seed, mode, 0), …)`, each the distribution's `draw` of one standard normal number — so $-z$ gives $-Q$ exactly and a shared seed couples every state alike ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 5.5); the motion draws every mode so (§ 3.3) |
| `frames(nodes=3)` | the mode's own frames, as geometries (§ 4) |
| `weights_at(q_amu12_ang, *, written=None)` | the weights of frames at `q_amu12_ang` (§ 7) |
| `outermost_move(nodes=3)` | the largest atom move of the outermost frames (§ 4) |
| `to_record()` | what a set records of it, to assign it again when read back (§ 5) |

**A temperature not given** — an open start, `states.thermal()` or
`states.classical_thermal()`, takes its caller's, said in
`d.temperature_from` and in its words (the user's rule,
[`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 9, item
6). This is the rule's one table; a holder stating none is refused by name
(*name a temperature: the record states none*):

| call | an open start takes |
|---|---|
| `m.assign_state(...)`, `v.motion(...)`, `postprocess.outermost_move(...)` | **the vibration record's** (`v.record_temperature_k`), `"the record's"`; the motion says it too (§ 3.1) |
| `motion.assign_state(k, ...)` | **the motion's** — its background's start's — `"the motion's"`; for a motion whose background has no temperature (the ground state, a level, a mean, a distribution), the record's |
| `vibration_frames.weights_for_set(rows, ...)`, `postprocess.reaveraged(...)` | **the frame set's own `temperature_k` row**, `"the set's"`, said first (§ 7) |
| the `frameset from-mode` command, *Write frame set…* | asked every time (§ 6) |

A chain naming its own temperature or mean takes no other; one with no
thermal start — the ground state, a level — has no use for one.

**The cases, as chains** — each a combination of the starts and the events
(§ 9.1; the science of each, [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2e), written as `states.` calls without it:

| case | chain | a number to check: the mean after it, a warm start holding $\bar n = 1$ |
|---|---|---|
| thermal at $T$ | `thermal(temperature_k=T)` | mean 1 (a 200 cm⁻¹ mode at 300 K holds 0.621) |
| thermal at the caller's temperature | `thermal()` | its `temperature_from` the record's, the motion's or the set's |
| an effective temperature, a mean $\bar n$ | `thermal(mean_quanta=n̄)` | mean $\bar n$ |
| the mode put directly in its level $n$ — no temperature, nothing before it | `level(n)` | mean $n$ |
| one photon on a cold mode | `ground().quantum_level_up()` — the same state as `level(1)` | mean 1 |
| of a warm sample, the molecules that absorbed one photon | `thermal(temperature_k=T).quantum_level_up()` | mean 3 |
| of a warm sample, those that absorbed two photons | `thermal(temperature_k=T).quantum_level_up().quantum_level_up()` | mean 5 |
| of a warm sample, those that gave one quantum up (an anti-Stokes photon) | `thermal(temperature_k=T).quantum_level_down()` | mean 2 |
| those that absorbed a photon, then gave one up | `thermal(temperature_k=T).quantum_level_up().quantum_level_down()` | mean $10/3$ |
| the classical bell curve | `classical_thermal(temperature_k=T)` | no quanta |

**A level, or a quantum level up?** `level(n)` puts the mode directly in its
level $n$, with no temperature and nothing before it: *mode $k$ excited by
one quantum* is `level(1)`. An event acts on the state before it and keeps
**only the molecules it happened to**: `thermal(temperature_k=T).quantum_level_up()`
is, of a sample at $T$, the molecules that took up one quantum at the mode's
frequency — a photon absorbed, a Stokes photon scattered, an electron losing
$\hbar\omega$ — each exactly one level up; `quantum_level_down()` keeps those
that gave one up — an anti-Stokes photon, an electron gaining $\hbar\omega$.
Neither is every level shifted by one, nor the whole sample under the
light. **Read for one molecule:** a molecule whose mode has just gone one
level up, nothing relaxed since and its other modes as they were — a
snapshot of it finds the mode in level $n$ with the chance $p'_n$ (§ 9.1's
*The events*): methanol's C–O stretch at 300 K, level 1 in 99.0 % and
level 2 in 1.0 % of such snapshots — a level drawn, never one level fixed.
So the two are different states: a thermal mean $\bar n$ one quantum level
up leaves $2\bar n + 1$, not $\bar n + 1$ (the table above). The events are
named for what happened to the molecule, `quantum_level_up` and
`quantum_level_down` *(the person, 2026-12-29: "add_quantum is really not
clear physically, it sounds more like a math operation")*. Why,
and how closely the two agree on a stiff mode, is
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2e.2.

A set records the start and the step (`info.state`), the start's
temperature (the `temperature_k` row) and its own mean (in the
`assumptions` row), and the mean after the step (`mean_quanta`, § 5.1).

Each step can be swapped: a colder mode is another `temperature_k`, a third
photon one more `.quantum_level_up()`. **A quantum two modes share is no chain
of one mode's steps** — a photon raising a combination of a degenerate
pair, or of two modes closer than the photon can tell apart: the two
coordinates then move together, which a state per mode loses. A degenerate
pair is turned first, so the photon's combination is one mode
(`v.with_set_turned`, [`engines/vibration-record.md`](?doc=engines/vibration-record.md)
§ 6: the coefficients $\hat{\mathbf e}\cdot\partial\mu/\partial
Q_i$ toward the light's direction): the photon then raises that mode, the
one across it stays thermal
([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2c.2), and its frames record the turn and read back assigned to it (§ 5). Two modes of
nearby frequencies need a joint state over both modes' levels
([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2e.5), which no tool here builds. **The command line's choices are three
of these** — thermal at a temperature, thermal of a mean, $n$ quanta
(§ 6); what the spectrum tab's dialog offers is
[`web/spectra.md`](?doc=web/spectra.md) § 4.3's; any other chain is a
script's.

---

## 3. The molecule's motion, and its snapshots

### 3.1 A state for every mode

In the harmonic picture the modes move **independently** — the probability of
one set of coordinates $(Q_1, \dots, Q_N)$ is the product of each mode's own
([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2c.1). So the molecule's motion is a state for each mode, each drawn on its
own:

```python
>>> # A mode's state: thermal equilibrium at 300 K.
>>> thermal_at_300_k = states.thermal(temperature_k=300.0)
>>> v.motion(thermal_at_300_k).said               # every real mode thermal at 300 K
()
>>> v.motion(states.thermal()).said               # an open start: the record's temperature, said
("the temperature is the record's, 300 K",)
>>> chosen = v.mode_selection()                   # every real mode
>>> # The torsion, below 500 cm⁻¹, out:
>>> chosen = chosen.select_wavenumber(low_cm1=500.0)
>>> chosen = chosen.drop([12])                    # the O–H stretch out
>>> chosen
ModeSelection(modes 2, 3, 4, 5, 6, 7, 8, 9, 10 and 11: every real mode; from 500 cm⁻¹ up; mode 12 dropped)
>>> # Each mode chosen thermal at 300 K:
>>> motion = v.motion(thermal_at_300_k, modes=chosen)
>>> # Mode 3, the C–O stretch, set apart: thermal at 300 K, then just gone one quantum level up --
>>> # a level drawn per snapshot (level 1 in 99.0 %, level 2 in 1.0 %), not one fixed level;
>>> # exactly level 1 is states.level(1) (§ 2, A level, or a quantum level up?).
>>> motion = motion.assign_state(3, thermal_at_300_k.quantum_level_up())
>>> sorted(motion.distributions)                  # {mode number: its ModeDistribution}
[2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
>>> motion.said
('the modes chosen: every real mode; from 500 cm⁻¹ up; mode 12 dropped',)
>>> motion.set_apart_modes
'mode 3: thermal at 300 K (0.00495 mean quanta); one quantum level up'
>>> v.motion(thermal_at_300_k, modes=v.mode_selection().pick([1]).select_wavenumber(low_cm1=500.0))
Traceback (most recent call last):
  ...
ValueError: the mode selection holds no mode -- nothing would move: every real mode; only mode 1; from 500 cm⁻¹ up
```

`modes=` takes mode numbers too — `v.motion(thermal_at_300_k, modes=[2, 3, 4])`.

**One decision per statement.** Every step — a selection's, `v.motion`,
`motion.assign_state` — returns a new object and leaves the one it was
called on as it was, so a motion is built a statement at a time, each line
one decision and its comment, as above, and shown at any line
(`motion.mode_table`, below). A chain on one line is the same calls; this
chapter and the template (§ 6.2) write them a line each, and give by its
keyword every argument whose meaning a bare value hides — a window's ends,
a temperature, the seed, the pairs (`select_wavenumber(low_cm1=500.0)`,
`thermal(temperature_k=300.0)`, `sample(64, seed=…, antithetic=…)`); a
mode's number needs none (`drop([12])`, `assign_state(3, …)`).

| choice | how | said in the set |
|---|---|---|
| which modes move | `modes=` — mode numbers, or a mode selection built in steps; every real mode when unsaid | the `modes` row; the selection's steps in `info.sampling`'s `mode_selection` |
| each mode's state | `v.motion(chain_or_distribution)` — one chain or distribution assigned to every mode that moves (§ 2) | the `temperature_k` and `quantum` rows |
| a mode set apart | `motion.assign_state(modes, chain_or_distribution)` — a mode's number, a list of numbers, or a selection | the `set_apart_modes` row (§ 5.1) |
| a classical motion with a mode set apart | the mode set apart keeps its own state; the others are classical | `quantum` (the background's); each set-apart mode's own in `info.sampling` |

**Which modes move — a selection in steps.** `v.mode_selection()` starts
as every real mode, and each step acts on what the step before left, in the
order written:

- `select_wavenumber(low_cm1=None, high_cm1=None)` keeps the modes whose
  wavenumber, in cm⁻¹, is inside the window, either end `None` for open —
  the rule molbuilder's per-mode steps choose by (`spectra.selection`; an
  imaginary mode's frequency negative), said in the one wording of a window
  the Methods paragraph and the PySCF deck use too
  (`spectra.selection.frequency_range_words`: *from 500 cm⁻¹ up*, *up to
  2000 cm⁻¹*, *from 500 to 2000 cm⁻¹*; an open window *every frequency*);
- `select_freq(low_thz=None, high_thz=None)` — the same step by frequency,
  in THz: its ends converted to cm⁻¹ by the units table (`units.ENERGY_EV`,
  as `units.convert` converts) and run through the same window rule
  (`spectra.selection.select_modes`), said by `frequency_range_words` given
  the unit the ends were given in — the one wording of a window, extended
  to its unit — THz spelled by its row in the units table (`units._TABLE`,
  its `UNIT_ON_A_PAGE` among the columns), a row added with the code that
  first writes it ([`model/datafiles.md`](?doc=model/datafiles.md) § 2c);
- `pick([...])` keeps, of the modes the steps before left, only those
  listed (*only mode 1*);
- `add([...])` and `drop([...])` put modes in and take them out;
- `select(activity="ir" | "raman", relative_threshold=None,
  excitation_nm=None, partition=None, direction=None)` keeps, of the modes
  the steps before left, those the channel marks active — the modes light
  of that kind excites: a molecule absorbs an infrared photon into a mode
  the infrared marks active, and Raman scattering leaves its quantum in a
  mode the Raman marks active (the light's own selection rule — unlike the
  probe's, which follows $\partial\varepsilon/\partial Q$ and so ranks no
  mode by activity, [`engines/vibration.md`](?doc=engines/vibration.md)
  § 4.8). The marks are the activity rule's, one for both channels and both
  engines (`spectra.activity`;
  [`engines/vibration.md`](?doc=engines/vibration.md) § 6.6), at
  `relative_threshold`, a share of the strongest real mode's strength (a
  ten-thousandth when unsaid, read by `activity.read_share`), on the
  strengths the vibration's own run computed:
  - a PySCF result's infrared as `infrared_view` takes it — its stored
    dipole change, along `direction` where atoms are held — and its Raman
    activities as stored, through no view (`raman_view` refuses a route
    other than SIESTA's optical one);
  - a SIESTA run's infrared from its charges, as `infrared_view` takes them
    — `partition` and `direction` that view's;
  - a SIESTA run's Raman at `excitation_nm`, the laser's wavelength in nm,
    at the run's own broadening, as `raman_view` composes it — no default:
    a SIESTA Raman is the polarizability's change at the laser, refused
    without one, saying so
    ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2).

  The result's reader on the host (`SpectraResults.vibration`, which a
  folder's read and a result file's both pass) hands the vibration what
  this step reads of its result — the strengths above, asked at the step
  with its settings, since `partition`, `direction` and `excitation_nm`
  arrive only there — as it hands it `v.bonds` (§ 4.1;
  [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6).
  The reader is handed the result file's path for the views beside
  `read_path` — the folder road knows it (`result_file_of`), and a SIESTA
  Raman finds its optical calls' file beside the result file. `vibration`,
  which travels beside a job, computes no view itself.

  **A setting that does not apply is said, not used, never refused**:
  `excitation_nm` on a PySCF result, whose Raman strengths are static — the
  same at every laser — or with `activity="ir"`; `partition` and
  `direction` where the infrared view does not use them — a PySCF result's
  `partition`, a free molecule's `direction`
  ([`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md)
  § 3, *Which asks a view uses*) — or with `activity="raman"`, whose light
  is the run's own. The step is said by the cut's line — the cut in the
  channel's unit and its share in words (*IR-active above 12.4 km/mol, a
  tenth of the strongest*), built by one function of `spectra.activity`
  that the views' sentence (`activity.cut_words`) and this step both ask;
  a mode its channel has no strength for — not computed — is not kept, and
  said. The views themselves stay a person's door to the spectra
  ([`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md)
  § 3), no argument of the selection;
- `mode_numbers()` → the mode numbers the selection keeps, a plain list in
  the result's order — to print, to loop over, or for a call that takes a
  list; a selection that keeps no mode refused, as a motion refuses it
  (*the mode selection holds no mode -- nothing would move: …*). A motion
  takes the selection itself, so none is needed to build one. A selection
  holds no state: the states are the motion's (`mode_table`, below).

**A mode's number is this result's.** Modes are numbered by ascending
frequency, so another calculation of the structure — another method,
isotope or step — may number the same motion otherwise, two modes close in
frequency trading places. `v2.aligned_to(v1)` numbers `v2`'s modes as
`v1`'s, each match's overlap stated
([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6); a
window and the activity choose by what carries from one calculation to the
next.

On the carried methanol, a PySCF result: its stored infrared, marked at a
tenth of the strongest, and its stored Raman, which needs no laser:

```python
>>> by_infrared = v.mode_selection().select_wavenumber(low_cm1=500.0)   # the torsion out
>>> by_infrared = by_infrared.select(activity="ir", relative_threshold=0.1)
>>> by_infrared
ModeSelection(modes 2, 3, 5, 9, 10, 11 and 12: every real mode; from 500 cm⁻¹ up; IR-active above 12.4 km/mol, a tenth of the strongest)
>>> by_raman = v.mode_selection().select(activity="raman", relative_threshold=0.1)
>>> by_raman.mode_numbers()
[6, 8, 9, 10, 11, 12]
```

Which modes to trust — a soft mode from a held-atom calculation, say
([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2c.5) — is the person's: the selection only carries it out. An imaginary
mode among them is left out, said. **Refused by name**: a selection or
`modes=` holding no mode, or only imaginary ones — nothing to move; a number
the result holds no mode of; a window backwards; a selection of another
vibration; `select` with an `activity` that is neither `"ir"` nor
`"raman"`, a `relative_threshold` that is no share (`activity.read_share`'s
words), or a SIESTA run's Raman with no `excitation_nm`; and `select` on a
vibration at other masses (`with_masses`) or with its modes turned or
aligned (`with_set_turned`, `aligned_to`) — the strengths are those of the
modes the run computed, at its own masses, which such a vibration's modes
are not
([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6):
choose its modes by number or wavenumber.

**Each mode's state.** `states.thermal(...)` is quantum, zero-point motion
included; `states.classical_thermal(...)` the classical bell curves; an open
start takes the record's temperature, said. `motion.temperature_k` is its
start's temperature, `motion.temperature_from` where it came from, and
`motion.classical` whether the start is classical; a background of no
temperature (the ground state, a level, a mean, a distribution) states
none.

**A mode set apart.** `motion.assign_state(modes, chain_or_distribution)`
assigns the state to each mode `modes` names — a mode's number, a list of
numbers, or a selection, as `modes=` takes them — an open start taking the
motion's temperature, said. **Each mode named is in the state on its own**,
drawn on its own: `assign_state([9, 10, 11], states.level(1))` gives each
C–H stretch one quantum, three quanta in all, not one quantum shared among
them (*Degenerate modes*, below). An imaginary mode a selection names is
left out, said, as `v.motion` leaves it. `assign_state(k, d)` takes instead
a `ModeDistribution` of mode $k$ already assigned, as it is — the way a mode
at a measured frequency joins the motion:
`motion.assign_state(k, m.with_frequency(f).assign_state(...))`. It
**replaces** each mode's state: a mode is in **one** state, its own; a mode
outside `modes=` is added; every included mode set apart is a motion too.
A `ModeDistribution` of another mode, or of another vibration, is refused by
name — two vibrations are one by their content (the modes, the masses, the
geometry, the free atoms and the frequency scale), so a second read of the
same result is the same vibration. A `ModeDistribution` given with a list or
a selection is refused too: it is one mode's. In a classical motion, a mode
set apart keeps its own state: `assign_state(k, states.level(1))` stays
quantum, `assign_state(k, states.classical_thermal())` is classical at the
motion's temperature.

**Degenerate modes — each mode is drawn on its own.** A quantum two modes
share is not treated by this path; how such a pair is set up by hand is
§ 2's.

`motion.assign_state` returns a new motion, as `Mode.with_frequency`
returns a new mode. A held atom never moves: the modes are over the free
atoms ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.3), and the
electrodes' own vibrations are not among them.

**`motion.said`**, shown in its repr, summary sentences:

- how the modes were chosen, where a selection chose them — its steps in
  order (*every real mode; from 500 cm⁻¹ up; mode 12 dropped*);
- the modes left out as imaginary — those still out of the motion, so a mode
  added later at a measured frequency (`assign_state(k, d)`) is no longer said
  left out;
- the temperature taken from the record;
- a mode set apart again, the later call's state replacing the earlier.

**What a motion holds, mode by mode** — `motion.mode_table`, a `ModeTable` *(the person,
2026-12-29: "after the setting are done, the user can list/inspect what's
included and the actual config for each included mode")*: one row for every
mode of the vibration, in the result's order — those that do not move among
them, so what was left out shows beside what was put in — shown as a table
with `motion.said` under it: in a notebook a formatted table, by `print`
aligned text (below) *(the person, 2026-12-29: "having print in nice form
would be useful")*. For analysis, `.rows` gives the same rows as dicts, and
`.to_dataframe()` a pandas table indexed by mode number, to sort, filter or
plot — pandas imported only there, its absence said by name:

| key | what it holds |
|---|---|
| `mode`, `frequency_cm1` | the mode's number and its frequency — the motion's, at its masses and scale |
| `moves` | whether it moves; a mode that does not stays at the relaxed geometry |
| `set_apart` | whether its state is its own (`motion.assign_state`), not the background's |
| `state` | its state in words (`d.words`, § 2); for a mode that does not move, *at the relaxed geometry*, or *imaginary: no harmonic state*. The words alone: the printed table adds *— its own* after a mode set apart's (`set_apart`) |
| `mean_quanta` | its mean number of quanta (`d.mean_quanta`); none for a classical state, a distribution given, or a mode that does not move |
| `spread_amu12_ang` | $\sqrt{\langle Q^2\rangle}$ (`d.spread_amu12_ang`) |
| `largest_atom_rms_ang` | the largest of its atoms' r.m.s. moves (`d.atom_rms_ang`) |

Every mode thermal at 300 K but the torsion and the O–H stretch, left out,
and the C–O stretch set apart in its level 1:

```python
>>> moving = v.mode_selection().drop([1, 12])     # the torsion and the O–H stretch out
>>> # The rest thermal at 300 K, a motion of its own:
>>> shown = v.motion(thermal_at_300_k, modes=moving)
>>> # The C–O stretch: one quantum exactly.
>>> shown = shown.assign_state(3, states.level(1))
>>> print(shown.mode_table)
mode    cm⁻¹  state                                       mean quanta  σ (amu½·Å)  largest atom r.m.s. (Å)
   1   338.1  at the relaxed geometry
   2  1070.6  thermal at 300 K (0.00592 mean quanta)      0.00592      0.1262      0.0719
   3  1107.9  1 quantum exactly — its own                 1            0.2137      0.0572
   4  1171.8  thermal at 300 K (0.00364 mean quanta)      0.00364      0.1204      0.0709
   5  1365.2  thermal at 300 K (0.00144 mean quanta)      0.00144      0.1113      0.0781
   6  1469.1  thermal at 300 K (0.000872 mean quanta)     0.000872     0.1072      0.0754
   7  1475.0  thermal at 300 K (0.000848 mean quanta)     0.000848     0.1070      0.0737
   8  1494.3  thermal at 300 K (0.000773 mean quanta)     0.000773     0.1063      0.0709
   9  2961.8  thermal at 300 K (6.78e-07 mean quanta)     6.78e-07     0.0754      0.0504
  10  3012.4  thermal at 300 K (5.32e-07 mean quanta)     5.32e-07     0.0748      0.0501
  11  3105.5  thermal at 300 K (3.4e-07 mean quanta)      3.4e-07      0.0737      0.0679
  12  3824.0  at the relaxed geometry
the modes chosen: every real mode; modes 1 and 12 dropped
>>> table = shown.mode_table.to_dataframe()
>>> # The moving mode holding the most quanta:
>>> table.loc[table.moves, "mean_quanta"].idxmax()
3
```

### 3.2 A snapshot, and a geometry from several modes

One snapshot is one possible geometry of the molecule. Each mode's coordinate
is drawn from its own state, and every atom moves by all of them at once:

$$
Q_k \sim P_k(Q) \ \text{for every mode } k, \qquad
\mathbf R_A = \mathbf R_A^0 + \sum_k Q_k\,\mathbf L_{k,A} .
$$

The motion composes each mode's draw from its state's own (`d.draw`, § 2)
with the numbers § 3.3's streams give it
([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2c.3, the steps worked through to the average).

**The geometry for coordinates the person gives** is the same rule, one
call: `v.displaced({7: 0.12, 9: -0.05})` — every atom at
$\mathbf R^0 + \sum_k Q_k\mathbf L_k$, the modes by number, $Q$ in
amu½·Å ([`engines/vibration-record.md`](?doc=engines/vibration-record.md)
§ 2). It is what every recipe is built on, and what a person's own
model uses (§ 3.4).

### 3.3 Many snapshots — the frames, each weighted equally

The motion of § 3.1 — modes 2 to 11 thermal at 300 K, the C–O stretch
holding one photon — drawn 64 times in mirrored pairs (the pictures — one
atom over many snapshots, and a mirrored pair —
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2d.7):

```python
>>> snaps = motion.sample(64, seed=20261123, antithetic=True)
>>> snaps.mode_index_1based                       # the columns' modes, in the result's order
array([ 2,  3,  4,  5,  6,  7,  8,  9, 10, 11])
>>> snaps.q_amu12_ang.shape, snaps.atom_moves_ang.shape, snaps.positions_ang.shape
((65, 10), (65, 6, 3), (65, 6, 3))
>>> snaps.weights[:3]                             # frame 0 at weight 0, then 1/64 each
array([0.    , 0.0156, 0.0156])
>>> snaps.max_atom_displacement_ang[:3], snaps.max_atom_mode_index_1based[:3]
(array([0.    , 0.2059, 0.2059]), array([ 0, 10, 10]))
>>> for line in snaps.said: print(line)
the largest single-atom move is 0.2988 Å, frame 26 of 65, mode 4 moving it most; each mode's spread (amu½·Å): mode 2 0.126, mode 3 0.214, mode 4 0.12, mode 5 0.111, mode 6 0.107, mode 7 0.107, mode 8 0.106, mode 9 0.0754, mode 10 0.0748, mode 11 0.0737
the straight-line move of the snapshots' modes stretches O–H (atom indices 1 (O), 5 (H)) by 0.0456 Å beyond its first-order change at frame 15 of 65, 0.67 times that bond's zero-point width (0.0682 Å)
>>> more = snaps.more_snapshots(64)               # the next 64: the same motion, seed and pairs, a set of its own
>>> more.start, more.seed, more.antithetic        # it begins where `snaps` ended
(64, 20261123, True)
>>> both = motion.sample(128, seed=20261123, antithetic=True)
>>> np.array_equal(more.q_amu12_ang[1:], both.q_amu12_ang[65:])   # the two sets are the 128 drawn at once
True
>>> motion.sample(63, seed=20261123, antithetic=True)
Traceback (most recent call last):
  ...
ValueError: mirrored pairs need an even number of snapshots: n = 63
```

- `q_amu12_ang` — (frames, modes): frame 0 all zero, then each snapshot's
  coordinate along each mode;
- `atom_moves_ang` — (frames, atoms, 3): each atom's move, the displacement
  map; `atom_moves_ang[i]` is every mode's `Mode.displacement` at frame
  $i$'s coordinate, summed, $\sum_k Q_k\mathbf L_k$;
- `positions_ang` — each frame's geometry, `atom_moves_ang[i]` added to
  frame 0, the relaxed geometry;
- `max_atom_displacement_ang`, `max_atom_mode_index_1based` — each frame's
  largest single-atom move, and the mode moving that atom most (0 for
  frame 0);
- `weights` — 0 for frame 0, then $1/N$ each;
- `said` — summary sentences (below). The set is written by § 5's writer.

| choice | rule | why ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)) |
|---|---|---|
| how many, `n` | the person's; with pairs, even — an odd `n` with `antithetic=True` is refused by name, the two settings conflicting; `sample(2, antithetic=True)` is one pair, whose error has nothing to be taken from, said | the average's error falls as $1/\sqrt N$; the spread of the results says how many are needed, and a small effect needs many (§ 5.5) |
| `seed` | **required**, a whole number, 0 or more, written with the frames. **One stream per mode, keyed by the mode's number**, never its place among those included: `numpy.random.default_rng([seed, mode, 0])` its normal numbers; `[seed, 0, j]` is no mode's (no mode is numbered 0), free for a person's own draws. **Each stream is drawn in one block** | keyed by the mode's number, so a `modes=` subset or a mode set apart leaves every other mode's draws as they were — a set and its variation in one mode, one seed, differ by that mode's draw alone; drawn in one block, so a set continues (`more_snapshots`); the same frames on the same numpy and result, so the set states the generator and numpy's version (`rng`) — why each matters, [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2d.6 (a set against its baseline, § 5.5) |
| `mirrored_pairs`, or `antithetic` | **mirrored pairs** — **the person's explicit choice, no default**, by either name: the plain one, or the statistics' own, the same choice *(the person, 2026-12-29: "both has audiences")*; both given refused by name, and the set records it in its one row, `antithetic` (§ 5.1). On, each snapshot is followed by its mirror, every normal number $z \to -z$, so every $Q_k \to -Q_k$ | within each pair the odd part of a response cancels exactly; whether that helps the set depends on which part dominates, which a paired set's own results say (§ 5.5) |
| more later, `snaps.more_snapshots(n)` | **a set continued from itself**: the next `n` snapshots of the seed's sequence, from where the set ends — its motion, seed and pairs the set's own, none given again, so a continuation can never be drawn from another seed; a set of its own, its `start` row the first snapshot it holds. A set read back continues the same way, its motion assigned again from its record (§ 5); one whose motion cannot be assigned again is refused, said why. With pairs, `n` even, as `sample`'s *(the person, 2026-12-29: "if it is 'continue' why would you allow 'seed='?"; "more_snapshots is fine")* | **more frames later**: the streams are drawn in blocks, so `sample(2N)` begins with `sample(N)`'s frames for every kind of mode, pairs included, and the set's `more_snapshots(N)` is the next $N$, written as their own set: two sets, their two calculations' results put end to end and averaged as § 7 says (`sampling.mean_with_error`, from pair means where paired) |

Each snapshot's weight is $1/N$: the probabilities are in how the
snapshots were drawn, not in the weights. The set stores them, and every
analysis of its results reads them there (§ 7), never counting the frames
for itself. **One indexing rule**: a
`Snapshots`, like a `Frames`, stands for the set as written — in memory as
read back, item $i$ is frame $i$, frame 0 the relaxed geometry at weight 0
(§ 5) included; the sentences count from 1 (§ 5, *Two ways of counting*).
The snapshot drawn $j$-th (from 0) is frame $j + 1$; with pairs, frames
$2j-1$ and $2j$ are a pair ($j = 1 \dots N/2$). Every analysis of § 7 takes
**one value per frame, frame 0 first** — a calculation's data file's values
whole — and leaves out the reference itself, which the object knows by its
weight 0; the person never slices.

**What is said with them, never refused** (`snaps.said`, shown in its
repr):

- the largest single-atom move over the set, its snapshot and the mode
  moving it, beside each mode's spread — a soft mode at a high temperature
  can push an atom further than the harmonic picture holds
  ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
  § 7), which the person reads against a bond length, the arrays above
  giving every snapshot's;
- **the bond check over the set** (§ 4.1, `snaps.bond_stretches`): each
  snapshot's straight-line stretch of each bond, its first-order part taken
  over every mode the set moves; the largest over the set said in one line.

**A snapshot set's bond line is its farthest snapshot.** The line names the
one snapshot and bond whose straight-line stretch is the largest against its
width, so it speaks for the set's tail, not its typical frame — and a larger
set reaches further into the tail, so the line grows with $N$ — or holds,
a larger set of one seed beginning with the smaller's snapshots (`more_snapshots`,
above) — while the typical snapshot stays where it was. How much it grows,
with the torsion among the modes and without it, is
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2b.6. Its sentence, where the farthest passes a width, says how many
snapshots do — *in 4 of 512 snapshots*, the reference left out (§ 4.1). What
to make of it is the person's: the arrays —
`snaps.bond_stretches.straight_line_stretch_ang` over
`zero_point_width_ang`, frame by frame — give each snapshot's.

### 3.4 A person's own model

The recipes are two of many. A two-mode grid to see a cross term, one
mode's own frames on top of snapshots of the rest, frames from a model of the
person's own — each is built from the two calls every recipe uses: the
geometry (`v.displaced`, § 3.2) and the writer (§ 5). A
two-mode set by the product of the two modes' own Gauss rules, exact to
degree 5 in each mode, its centre first — here modes 2 and 3 of the
methanol:

```python
>>> from molbuilder.postprocess import write_frame_set, topic_dir
>>> f2 = v.mode(2).assign_state(thermal_at_300_k).frames(3)
>>> f3 = v.mode(3).assign_state(thermal_at_300_k).frames(3)
>>> pairs = [(a, b) for a in f2.q_amu12_ang[:, 0] for b in f3.q_amu12_ang[:, 0]]
>>> grid = [v.displaced({2: a, 3: b}) for a, b in pairs]          # (0, 0) first
>>> w = [wa * wb for wa in f2.weights for wb in f3.weights]       # (0, 0) at 4/9
>>> grid_set = write_frame_set(
...     topic_dir("P", "structure") / "methanol-m2xm3.xyz", grid, w, vibration=v,
...     rows=[{"name": "sampling_rule", "value": "gauss-hermite x gauss-hermite",
...            "note": "modes 2 and 3 thermal at 300 K, each its own 3-point rule"},
...           {"name": "assumptions",
...            "value": "Harmonic modes 2 and 3, thermal at 300 K, independent; "
...                     "every other mode at the relaxed geometry; exact to "
...                     "degree 5 in each mode.  Frames of a vibration: the "
...                     "electrons cross fast against it, no inelastic step; "
...                     "the state the same at every voltage"}],
...     frame_rows=[[{"name": "q2_amu12_ang", "value": a, "note": "position along mode 2"},
...                  {"name": "q3_amu12_ang", "value": b, "note": "position along mode 3"}]
...                 for a, b in pairs])
>>> grid_set.n_frames, grid_set.said
(9, ("methanol's run does not record the settings it relaxed the structure with (a PySCF run's input records none), so a frame set made from it carries none, and a transport calculation, which takes its settings from that relaxation, cannot cite the set",))
```

The writer adds what every set needs (§ 5) whatever made the frames: the
provenance, the masses, frame 0's `info.calculation`, each frame's measured
rows. The weights are the person's — every frame's, summing to 1, here the
product of two rules' — and the writer refuses any other by the weights'
rule ([`model/structure.md`](?doc=model/structure.md) § 2.2f). Its first frame is the relaxed geometry here, so no frame 0 is added.

---

## 4. One mode's frames — a deterministic set

For one mode on its own — how much exciting this mode changes the result — a
few deterministic frames do far better than snapshots: the **Gauss rule of
the state's own distribution**, $m$ frames that reproduce the state's
averages $\langle Q^k\rangle$ for every $k \le 2m-1$
([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2a.3, the steps and the three- and five-frame formulas worked; § 2b.4) —
every state's, in the order below; the writer is § 5's. The C–O stretch's
three frames at 300 K:

```python
>>> f = v.mode(3).assign_state(thermal_at_300_k).frames(nodes=3)
>>> f.q_amu12_ang[:, 0], f.weights                # (0, +q, -q) at 0, ±√3 σ; 2/3, 1/6, 1/6 for a bell curve
(array([ 0.    ,  0.2147, -0.2147]), array([0.6667, 0.1667, 0.1667]))
>>> f.positions_ang.shape, f.exact_to_degree      # each frame's geometry, R + Q L
((3, 6, 3), 5)
>>> f.max_atom_displacement_ang
array([0.    , 0.0575, 0.0575])
>>> for line in f.said: print(line)
the outermost frames move an atom by at most 0.0575 Å (frame 2 of 3, q = +0.2147 amu½·Å)
the straight-line move of mode 3 stretches C–H (atom indices 0 (C), 2 (H)) by 0.0015 Å beyond its first-order change at frame 2 of 3, 0.02 times that bond's zero-point width (0.0765 Å)
>>> from molbuilder.postprocess import outermost_move
>>> # Before any set is written:
>>> round(outermost_move(run_folder, mode=3, chain_or_distribution=thermal_at_300_k), 8)
0.0574591
>>> round(outermost_move(run_folder, mode=3, chain_or_distribution=thermal_at_300_k.quantum_level_up(), nodes=5), 4)
0.1087
```

| state | the rule — the distribution's own `gauss_rule` (§ 9.1), in amu½·Å |
|---|---|
| a bell curve — thermal, classical | Gauss–Hermite: three frames at $0, \pm\sqrt3\,\sigma$, weights $\tfrac23, \tfrac16, \tfrac16$ (drawn on the bell curve in science § 5.1) |
| any other — $n$ quanta, one photon on a warm mode, a list | the Gauss rule of its own density — a weight the frame's share of the average, not the chance of finding the molecule there (science § 2b.4, § 2e.3) |

**One mode a set**: another mode is another set, cited by its own
calculation, and how the modes' results are weighed against each other is the
person's; many modes at once are snapshots (§ 3), or a model of the person's
own (§ 3.4). **A thermal set is stated by its temperature or its mean**
([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 5) — the junction's temperature, or
for a mode pumped at random moments its effective one,
`oscillator.bose_einstein_temperature(frequency_cm1, mean_quanta)` (or the
mode's own, `m.oscillator.bose_einstein_temperature(mean_quanta)`, § 9.1)
turning a measured number of quanta into it; a set made of the mean,
`states.thermal(mean_quanta=n)`, states the mean and no `temperature_k`
row (§ 5.1).

**What the frames move is said**: each frame's largest single-atom move,
and the outermost frames' on the set's rows — the check a person reads
against a bond length.

- **The outermost move** — the largest displacement of any atom in the
  outermost frame — has one formula, this one,
  $d_{\mathrm{out}} = \lvert q_{\mathrm{out}}\rvert\,\max_A\lvert\mathbf L_A\rvert$:
  $q_{\mathrm{out}}$ the outermost frame's coordinate in the mode's state's
  own rule — $q_{\mathrm{out}} = \sqrt3\,\sigma$ for three frames of a
  thermal state — and $\max_A\lvert\mathbf L_A\rvert$ the mode's largest
  atom row. Its one home is `vibration.outermost_move_ang(q, mode_rows)`
  — the largest $\lvert q\rvert$ of the coordinates given, either side,
  times the mode's largest row — which `d.outermost_move(nodes=3)` asks at
  the state's own rule, the probe at its nodes
  ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 4) and
  the PySCF script as it probes; the atom that row is,
  `vibration.most_moving_atom(mode_rows)`. Above, the C–O stretch's
  $q_{\mathrm{out}} = 0.2147$ amu½·Å moves its most-moving atom 0.0575 Å,
  and the frames say it: `f.outermost_words`, *the outermost frames move
  an atom by at most 0.0575 Å (frame 2 of 3, q = +0.2147 amu½·Å)*, first
  in `f.said`.
- `postprocess.outermost_move(path, *, mode, chain_or_distribution,
  nodes=None)` gives it before a set is written, the mode by its number, the
  path a run's own folder or either result file in its run; it asks
  `vibration_frames.outermost_move_of(v, mode, chain_or_distribution, *,
  nodes=None)` — an imaginary mode's `None`, a refusal `FrameSetError`,
  among them a vibration read from a folder that is not its run's own
  (`v.said` says one): a bare number cannot say which run it read (§ 1). One
  photon on the C–O stretch at five nodes reaches 0.1087 Å.
- the set's `max_displacement_ang` row is the same number.

**And what they do to each bond** — each bond's straight-line stretch
against its own zero-point width, said in one line with the numbers, the
sentence where it exceeds the width (§ 4.1).

**The order and the symmetry**: the node at $Q = 0$ first,
then each pair nearest first, its positive side first — $(0, +q_1, -q_1,
+q_2, -q_2, \dots)$ — one order for every set. Every distribution here is
symmetric, $P(-Q) = P(Q)$ (§ 9.1), so each rule is made exactly symmetric: an odd rule's
middle node is 0 exactly and each pair $\pm q$ exactly, whatever the
eigensolver returns — $q = (x_+ - x_-)/2$ from the pair's two nodes, the
pair's two weights averaged — and frame 0 of an odd set is the relaxed
geometry bit for bit. An even rule's `Frames` stands for its set as written
(§ 3.3's rule): the relaxed geometry as frame 0 at weight 0, then the rule's
nodes (§ 5).

**The excitation's own effect** is a difference of two states at one
temperature ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 6, with the numbers): best from two sets, each by its own rule — the
thermal state's and the photon's, `thermal(temperature_k=T)` and
`thermal(temperature_k=T).quantum_level_up()`; one set's
results re-weighted to the other state (`weights_at`, § 7) are exact to a
lower degree than each state's own rule (§ 7 says which), so that route
needs five frames at least.

### 4.1 What a straight line does to each bond — the bond check

*(The user's choices: the check gives its numbers and a sentence,
2026-11-27; the bonds are found by the covalent radii × 1.2, 2026-11-28.)*

**What it is.** A normal mode is the straight-line, first-order form of
motions in curved coordinates — bonds, angles, torsions (Wilson, Decius
and Cross, [Wilson1955] in
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2b.6). A frame puts every atom at
$\mathbf R^0 + Q\,\mathbf L$, a straight line: an atom pushed across a bond
lengthens it, where the real motion — a turn — keeps it. The check says, at
each frame, **the straight-line stretch** of each bond — how far the
straight line stretches it beyond the mode's own first-order motion of it,
the user's words *"how far the straight-line push stretches each bond"*,
defined once in science § 2b.6 — against that bond's own **zero-point
width**, the spread of its length in the ground state of every mode.

**Why it is needed.** The toolkit's checks against the harmonic formulas
(§ 8: each rule exact to its degree, the weights, the averages) hold
however far the frames reach; this one reads the model against the
molecule. One photon on the carried methanol's torsion at 300 K, in three
frames, meets every one of those checks while its outer frames stretch the
O–H bond far past its zero-point width — a hindered rotation drawn as a
straight line (the numbers, worked:
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2b.6). Said, never refused; the user's stance on soft modes — *"we never,
almost never, work with soft modes, that would be inaccurate, error prone,
and just arbitrary"* — is the person's to apply, this check what shows
where. The theory, derived, with its pictures — the arc against the line,
and a mode's frames placed by their Gauss rule — is
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2b.6 and § 5.1.

```mermaid
flowchart TD
    G["the result's geometry,<br/>elements and box"] --> BO["the bonds found: covalent radii × 1.2,<br/>nearest image across the box<br/>(chemistry.bonds_of)"]
    BO --> VB["every bond with a free atom<br/>(v.bonds, v.bond_images_ang)"]
    VB --> BR["each mode's change per unit Q on each bond:<br/>s_k = (L_k,a − L_k,b) · e_ab<br/>(vibration.bond_rates)"]
    BR --> W["each bond's zero-point width:<br/>w = √(Σ_k s_k² Q_zp,k²)<br/>(v.bond_zero_point_widths_ang)"]
    Q["the frames' coordinates q:<br/>a mode's set, a snapshot set,<br/>the probe's nodes, any q given"] --> BS["each bond's change at each frame, split in two:<br/>first order Σ_k s_k q_k, and the straight-line stretch<br/>(vibration.bond_stretches_of)"]
    BR --> BS
    W --> BS
    BS --> OUT["the numbers, always, and one line<br/>(BondStretches)"]
    OUT --> T{"a straight-line stretch<br/>beyond its bond's width?"}
    T -->|"yes"| SENT["the sentence: the frames<br/>leave the harmonic picture there,<br/>in how many of them"]
    T -->|"no"| LINE["the line alone"]
    SENT --> WHERE["said in f.said, snaps.said, p.said,<br/>Written.said, the command line's note,<br/>the page's readout and probe panel"]
    LINE --> WHERE
```

**The equations.** For a bond $a$–$b$ — $b$'s image $\mathbf R_b + \mathbf t_{ab}$
the bond reaches, $\mathbf t_{ab}$ zero inside the cell — of length
$r = \lvert\mathbf R_a - \mathbf R_b - \mathbf t_{ab}\rvert$,
$\hat e_{ab} = (\mathbf R_a - \mathbf R_b - \mathbf t_{ab})/r$, and modes
$k$ at coordinates $q_k$ — one mode for a mode's own set and the probe, every
mode moved for a snapshot:

$$
\Delta r = \Big\lvert\,\mathbf R_a - \mathbf R_b - \mathbf t_{ab} + \sum_k q_k(\mathbf L_{k,a} - \mathbf L_{k,b})\Big\rvert - r,
\qquad
s_k = (\mathbf L_{k,a} - \mathbf L_{k,b})\cdot\hat e_{ab},
$$

$$
\underbrace{\textstyle\sum_k s_k\,q_k}_{\text{first-order part}}
\qquad
\underbrace{\Delta r - \textstyle\sum_k s_k\,q_k}_{\text{the straight-line stretch}\ \ge\ 0}
\;\approx\; \frac{d^2}{2r}\ \ (\text{a move } d \text{ across the bond}),
\qquad
w_{ab} = \sqrt{\textstyle\sum_{k\ \mathrm{real}} s_k^2\,Q_{\mathrm{zp},k}^2},
$$

$s_k$ mode $k$'s change of the bond's length per unit $Q_k$, Å per
amu½·Å (`m.bond_change_per_q_per_amu12`); $w_{ab}$ the bond's own zero-point width, over every real mode of the
result, temperature-independent — the formula derived in
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2b.6. The straight-line stretch is never below zero, exactly (the same
section shows why), so it is always said as a stretch. **The
sentence**: where a straight-line stretch exceeds its bond's width
($1\times$), one sentence — the bond, the stretch, the width, the frame —
that the frames leave the harmonic picture there, and in how many of the
set's frames a stretch exceeds its bond's width — a snapshot set's counted
over its snapshots, its reference left out (§ 3.3): *in 2 of 3 frames*, *in 4
of 512 snapshots*, *in 1 of 1 frame* *(the person, 2026-12-24)*.

**The bonds** are the vibration's bond rule, `chemistry.bonds_of` — two
atoms bonded when closer than $(r_a + r_b)\times 1.2$, ASE's covalent radii
[Cordero2008] (its measured cases, [`model/chemistry.md`](?doc=model/chemistry.md)
§ 4) — every bond with a free atom
([`engines/vibration.md`](?doc=engines/vibration.md) § 5.10 ①); why the
page's sentence under the viewer keeps its nearest-neighbour yardstick is
[`web/spectra.md`](?doc=web/spectra.md) § 4.2's. **Across the cell's
boundary by the nearest image**, along each axis the calculation repeats
(which axes those are: [`model/structure-periodicity.md`](?doc=model/structure-periodicity.md)
§ 2; the engine's, `cell.engine_axis_kinds` — none on PySCF, a molecule in
free space): a pair's separation is its nearest image's (`cell.nearest_image`,
the one image rule), and that image's vector is the bond's — its direction
and the length its change is measured from ($\mathbf t_{ab}$ above, whole
lattice steps, `v.bond_images_ang`). **One bond per pair**, the nearest
image's: a pair bonded through two exactly opposite images, as in a 2×2
layer, loses nothing — the two vectors are opposite, so their
first-order parts are opposite, their widths equal and their straight-line
stretches agree to second order; a pair bonded through images at another
angle keeps the nearest one alone. A bond to an atom's own image never changes, its two
ends moving alike, and is not listed. The rule is found on the host where
the result is read and handed to the `Vibration` (`v.bonds`); `vibration`,
which travels beside a job, holds no table.

**What it does** — `vibration.bond_stretches_of` is the one per-bond rule,
`vibration.bond_rates` its first-order part; every holder of frames below
asks it through its vibration, with its own frames' coordinates:

```text
bonds      ← v.bonds (pairs a < b, every one with a free atom), t_ab ← v.bond_images_ang
L          ← the modes' patterns over every atom (modes x atoms x 3), held atoms' rows zero
q          ← the frames' coordinates (frames x modes)
for each bond a-b:  sep ← R_a - R_b - t_ab;  r ← |sep|;  e ← sep / r
    s_k ← (L_k,a - L_k,b) . e                       for each mode k        (bond_rates)
    change ← |sep + sum_k q_k (L_k,a - L_k,b)| - r    at each frame
    first  ← sum_k q_k s_k;   stretch ← change - first      (never below 0)
    width  ← sqrt(sum over every real mode k of the result: (s_k Q_zp,k)^2)
the largest ← the frame and bond whose stretch / width is largest (a bond of no width and a stretch, first)
the line   ← "the straight-line move of <whose> stretches <bond> by <stretch> beyond its first-order
              change at <frame or node>, <stretch / width> times that bond's zero-point width (<width>)"
said       ← (the line + ": more than that width, so the <frames or nodes> leave the harmonic picture there,
              in <how many pass a width> of <the frames; a snapshot set's snapshots> <frame(s), node(s) or snapshot(s)>")
              where stretch > width at the largest; () else
```

**Where it is asked** — one rule, every place a mode's frames or the
probe's nodes are made or shown:

| holder | the check | where it is said |
|---|---|---|
| a mode's own set, `f = d.frames(n)` | `f.bond_stretches`, its frames | `f.said`: the line (the sentence where it exceeds) |
| a snapshot set, `snaps` | `snaps.bond_stretches`, every snapshot, the first-order part over every mode it moves | `snaps.said`: the line for the farthest snapshot over the set (§ 3.3) |
| the probe, `m.probe` | `p.bond_stretches`, its nodes; `p.outer_straight_line_stretch_ang`, each bond's at the outermost pair | `p.said`, shown on the probe's panel ([`web/spectra.md`](?doc=web/spectra.md) § 3.1) |
| any coordinates, `m.bond_stretches(q)` | `q` one number or a list, a frame each | its `said` |
| the writer, `write_frame_set(path, frames)` | a recipe's frames' check | `Written.said`: the sentence where it exceeds; a person's own frames, no mode coordinate to split by, carry none |
| what a state means for a mode before its set is written, `readout(m, chain)` | the outermost frames of each offered rule | `straight_line_stretch`, the line for each frame count, shown under the page's dialog (§ 6) |
| the `frameset from-mode` command, *Write frame set…* | the set written | the line printed, and the sentence as a note where it exceeds (§ 6) |

The bonds' own numbers — each bond, its length and width, each mode's
change per unit $Q$ — are a script's (`v.bonds`,
`v.bond_zero_point_widths_ang`, `m.bond_change_per_q_per_amu12`); the
spectrum tab's load serves the readout's line and the probe's, not them.

The check is said when a set is made — by these holders, the writer's notes,
the command line's and the page's lines — and stored nowhere: a set's rows
carry no bond row.

**`BondStretches`** — what each holder answers:

| `bs.` | answers |
|---|---|
| `atoms`, `elements`, `image_ang` | each bond's `(a, b)`, its two elements, and the translation of $b$'s image it reaches, whole lattice steps (zero inside the cell; its words say *across the cell's boundary* otherwise) |
| `length_ang`, `zero_point_width_ang` | each bond's length at the relaxed geometry and its zero-point width, Å |
| `change_ang`, `first_order_ang`, `straight_line_stretch_ang` | (frames, bonds): each bond's change at each frame, its first-order part, its straight-line stretch, Å |
| `largest` | `(frame, bond)` of the largest straight-line stretch against its width; `None` with no bond |
| `beyond` | whether that stretch exceeds its bond's width |
| `words`, `said`, `line` | the line with the numbers; the sentence, `()` where nothing exceeds; the sentence where it exceeds, else the words |

**Refused by name**: a bond call on a `Vibration` that states no bonds —
built by hand without them; the result's reader always states them —
`v.bond_zero_point_widths_ang` and `m.bond_stretches` among them; the
holders' `bond_stretches` is then `None`, their `said` without the line. An
imaginary mode's coordinates are taken as given by `m.bond_stretches`: it
has a pattern, and no zero-point amplitude to add to any bond's width.

**An example**, on the carried methanol at 300 K, its torsion (mode 1,
338.09 cm⁻¹) and its C–O stretch (mode 3, 1107.89 cm⁻¹), three frames
each — the session of § 2:

```python
>>> v.bonds                                       # C–O, three C–H, O–H
((0, 1), (0, 2), (0, 3), (0, 4), (1, 5))
>>> v.bond_zero_point_widths_ang
array([0.0466, 0.0765, 0.0779, 0.0779, 0.0682])
>>> f = v.mode(1).assign_state(thermal_at_300_k).frames(3)
>>> bs = f.bond_stretches
>>> bs.largest                                    # (frame, bond) from 0: frame 2 of 3, O–H
(1, 4)
>>> # Frame 3 of 3, q = −0.4725, its mirror: O–H alike.
>>> bs.straight_line_stretch_ang[2], bs.first_order_ang[2]
(array([0.0003, 0.0079, 0.006 , 0.006 , 0.0929]), array([ 0.    ,  0.    ,  0.0019, -0.0019,  0.    ]))
>>> print(bs.said[0])
the straight-line move of mode 1 stretches O–H (atom indices 1 (O), 5 (H)) by 0.0929 Å beyond its first-order change at frame 2 of 3, 1.36 times that bond's zero-point width (0.0682 Å): more than that width, so the frames leave the harmonic picture there, in 2 of 3 frames
>>> v.mode(3).bond_change_per_q_per_amu12         # the C–O stretch: each bond's change per unit Q
array([ 0.3352, -0.0044, -0.0118, -0.0118,  0.0084])
>>> v.mode(3).bond_stretches([0.2147, -0.2147]).first_order_ang
array([[ 0.072 , -0.001 , -0.0025, -0.0025,  0.0018],
       [-0.072 ,  0.001 ,  0.0025,  0.0025, -0.0018]])
>>> v.mode(3).assign_state(thermal_at_300_k).frames(3).bond_stretches.said
()
```

The torsion's change of O–H is all straight line and passes the bond's
width — said; the C–O stretch's change of C–O is all first order — its line
stated, nothing said. What the numbers mean, and how they grow with the
frames and the temperature, is
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2b.6. A mode's sign is fixed by one rule
([`engines/vibration.md`](?doc=engines/vibration.md) § 4.5): the
run's mode 3 lengthens C–O for $Q > 0$.

---

## 5. The frame set it writes

**One writer**, a function of `vibration_frames` handed on by
`postprocess`, in two forms:

- `write_frame_set(path, frames)` for the recipes — `frames` a `Frames` or a
  `Snapshots`, which bring their vibration, their state and their rows;
- `write_frame_set(path, positions_ang, weights, *, vibration, rows=(),
  frame_rows=(), frame0_rows=None)` for a person's own frames — `rows` a
  list of `{name, value, unit, note}`, the structure model's row,
  `frame_rows` one such list per frame given
  ([`model/structure.md`](?doc=model/structure.md) § 2.2d–2.2f:
  `set_customized`, `with_frames`), and `frame0_rows` the person's rows for
  a frame 0 the writer prepends; each row's unit in one place
  ([`model/structure.md`](?doc=model/structure.md) § 2.2d: blank where its
  name carries it, any spelling for a number whose name carries none — `"1"`
  for a count — none for a text).

```mermaid
flowchart LR
    subgraph MADE["frames made"]
        F1["a mode's own frames<br/>d.frames(n): Frames"]
        F2["snapshots<br/>motion.sample(...): Snapshots"]
        F3["a person's own positions,<br/>weights and rows"]
    end
    F1 --> W["write_frame_set(path, ...)"]
    F2 --> W
    F3 --> W
    W --> PAIR["the pair: .xyz and .molstruct.json<br/>every frame, its weight, the rows"]
    PAIR --> R["read_frame_set(path)"]
    R --> V1["its vibration: the one given,<br/>or the run its vibration_run names, reopened"]
    V1 --> V2["with_masses, where the set's<br/>mass_amu is not the result's"]
    V2 --> V2b["its modes made the combinations<br/>info.mode_coefficients records;<br/>none, the modes as diagonalised"]
    V2b --> V3["with_frequency_scale,<br/>to the set's frequency_scale"]
    V3 --> K{"what the rows state"}
    K -->|"info.sampling"| S["Snapshots"]
    K -->|"a mode's own rule"| FR["Frames"]
    K -->|"anything else"| FS["FrameSet"]
```

**Writing refuses by name** (`FrameSetError`), nothing written:

- a pair already at the path — asked before anything is read: a
  calculation citing a pair is pinned to it, so a pair is never written
  over;
- a name the structure's codec does not write — molbuilder writes a pair as
  a `.xyz` with its sidecar; a `.pdb` is read, never written — the way on
  the name it writes (`StructureCodec.refused_name`: *Name it set.xyz.*,
  the pair's `.xyz` where its sidecar's name, `set.molstruct.json`, was
  given);
- a person's row — in `rows`, `frame_rows` or `frame0_rows` — named like
  one of the rows the writer writes itself: each frame's `weight` and
  measured moves (`displacement_ang`, `max_atom_displacement_ang`) and the
  provenance (`vibration_run`, `vibration_result_sha256`, `mass_source`,
  `frequency_scale`) — the names read off the writer's own builders, and
  asked before the structure's own checks of a row;
- a recipe's frames whose mode's state records nothing to assign again — a
  distribution of a person's own class, which can be drawn from and placed
  but not read back (§ 9.1's `to_record`);
- a person's frames given without their vibration or their weights, or not
  shaped `(frames, atoms, 3)` over the vibration's atoms, or with weights
  or frame rows not one per frame;
- weights that are not every one a finite number or do not sum to 1 within
  the container's tolerance (the weights' rule,
  [`model/structure.md`](?doc=model/structure.md) § 2.2f, asked of the rows
  `frameset.read` reads);
- a row that is no mapping `{name, value, unit?, note?}`, in `rows`,
  `frame_rows` or `frame0_rows`;
- a set of one frame — a frame set holds two frames or more
  ([`model/structure.md`](?doc=model/structure.md) § 2.2f): one frame is the
  relaxed geometry alone, the structure itself;
- a recipe's frames given the weights, vibration or rows it brings.

**Writing a set you read back** is refused by name where it cannot be
written as the recipe it came from — write it again as a person's frames,
its positions and weights, leaving out the writer's own rows:

- a mode's set read back with no state for its mode — read without its
  vibration (given it, its state is assigned again), or one that records no
  state;
- a snapshot set read back without its vibration (given it, it is written
  again);
- a person's set read back, a `FrameSet`.

A snapshot set read back and written again keeps the `rng` row it was
written with (§ 5.1) — the generator and numpy that drew its frames, never
the numpy of the process writing it again.

A vibration read from its result file writes a set with no `vibration_run`,
said (§ 1).

Both go through the structure's one writer. `path` is a path as Python takes
one — from the projects tree's path calls (`topic_dir`, `structure_dir`),
which check each name, so the set lands in the structure topic a transport
citation reads and a mistyped topic is refused by name; the command line and
the page read theirs from the projects tree (§ 6). It returns `Written(path, n_frames, said)`: the pair
written, its frame count — a prepended frame 0 among them — and what it said.
A recipe's object already stands for the set as written (§ 3.3), so its
items are the file's frames one for one; a person's frames given without the
relaxed geometry first are the file's frames 1 … after the prepended one.

| it writes | how |
|---|---|
| **frame 0, the set's reference** ([`model/structure.md`](?doc=model/structure.md) § 2.2f) | the relaxed geometry — this rule's one home (below) |
| **a prepended frame 0's rows** | for a recipe, every frame row its other frames state, at its value there: `q_amu12_ang` 0 (a mode's own set's; a snapshot set's per-mode coordinates are `info.sampling`'s, frame 0's all zero), `node_sigma` 0, `displacement_ang` 0, `max_atom_displacement_ang` 0, `weight` 0; for a person's frames, the writer's own measured rows computed there, `weight` 0, and the person's `frame0_rows` — a person's frame row absent at frame 0 said |
| **each frame's `weight`**, the one row a calculation reads | as given, every frame's a finite number and their sum 1 within the container's tolerance ([`model/structure.md`](?doc=model/structure.md) § 2.2f) — a recipe's always (a rule's weights sum to 1, a snapshot's are $1/N$, a prepended frame 0's 0), a person's refused by name otherwise: each weight read by the one rule of a number (`units.finite_number`, [`model/datafiles.md`](?doc=model/datafiles.md) § 2c — a truth value, a text, NaN or an infinity no weight), the first that is none named by its place and said as a refusal quotes a value (`units.given_words`, the same section: numpy's NaN as *nan*), *weight 2 of those given is True, no finite number: the weights given are each frame's share of the average -- …*, before anything is built |
| **each frame's measured rows**, for every set | `displacement_ang`, `max_atom_displacement_ang` — computed from the coordinates alone |
| the provenance, as rows | `vibration_run`, `vibration_result_sha256` (the JSON's, § 1), `mass_source` (the vibration's, `v.mass_source`), `frequency_scale` where one was applied |
| **the maker's assumptions**, one row | `assumptions` (below) |
| the masses | the pair's `mass_amu` channel, every atom's — the vibration's (`v.masses_amu`): the result's own, or those `with_masses` gave |
| what made the frames, as rows with their meanings | § 5.1's; for a set the person built, the rows and frame rows the person gives |
| **what the state was assigned from**, a mode's own set | `info.state`, the mode's state's record (below) |
| per-frame coordinates along every mode, a snapshot set | `info.sampling`, everything that made its frames (below) |
| **its modes as combinations**, where a degenerate set was turned or two calculations aligned | `info.mode_coefficients`, `[[number, [[diagonalised number, coefficient], ...]], ...]`: every mode of the vibration by its number and its coefficients that are not zero on the modes as diagonalised (`v.mode_coefficients`, [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6); absent where every mode is its own |
| frame 0's `info.calculation` | `v.relaxation_calculation` (§ 1) |

**Frame 0** is the relaxed geometry:

- a mode's own set with an odd rule has its node there, at the rule's
  weight;
- an even rule's set and a snapshot set get it prepended at weight 0;
- a person's frames keep their first frame as frame 0 where it **is** the
  relaxed geometry as a pair holds positions — within the structure's one
  rule of two places (`structure.SAME_PLACE_ANG`, $10^{-6}$ Å: a pair's six
  decimals, so a set read back and written again is the set it was) — the
  relaxed geometry written there exactly, as
  `v.displaced({})` or a node at $Q = 0$ gives it (§ 4: every rule's middle
  node is 0 exactly); a first frame farther off is no frame 0 and gets it
  prepended at weight 0. Rows given for a prepended frame 0
  (`frame0_rows`) where the first frame is frame 0 itself have no frame to
  land on: they are not written, said — its rows are the first frame's, in
  `frame_rows`.

Exact in memory; the file holds every position to $10^{-6}$ Å, as every
pair does.

**The `assumptions` row** states the harmonic modes, each mode's state,
their independence, for snapshots the statistics of a finite set, and what
frames of a vibration assume — the electron fast against the vibration, no
inelastic step or polaron shift in a frame average, one state at every
voltage: science § 7's items 1–4, the sentences it asks to be stated beside
the numbers, carried as written by any calculation like every row. A
person's set carries the person's own `assumptions` row, or none, said.

**`info.state`**, a mode's own set — the mode's state's record,
`d.to_record()`, assigned again when the set is read back:

- a chain's: `{"chain": [{"step", "values"}, …], "temperature_k",
  "temperature_from"}` — the chain as given, its steps in order, and the
  temperature an open start took;
- a distribution's: `{"distribution": {"family", …}}` — its family and
  numbers (§ 9.1).

*Example*, one photon on a 200 cm⁻¹ mode at 300 K: `{"chain": [{"step":
"thermal", "values": {"temperature_k": 300.0}}, {"step": "quantum_level_up",
"values": {}}], "temperature_k": 300.0, "temperature_from": "given"}`,
beside the rows `temperature_k` 300, `mean_quanta` 2.24, `quantum` 1,
`sampling_rule` `gauss`, no `quanta` row, and `assumptions` holding
*thermal at 300 K (0.621 mean quanta); one quantum level up* — a thermal set at
300 K writes `temperature_k` 300 too, told apart by `info.state`,
`sampling_rule` and its words.

A step a set records under its former name is translated by
`read_frame_set` before the record reaches `Chain.from_record`, and said
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b,
*Read, under a former name*).

**`info.sampling`**, a snapshot set — everything that made its frames,
read back by `read_frame_set`, its motion rebuilt whole, each mode's record
assigned again:

- `modes`, the modes included; `background`, the motion's chain or
  distribution, its record as above, with `temperature_k`,
  `temperature_from` and `classical`; `frequency_scale`;
- `states`, each mode's state's record, with its mode's `frequency_cm1`;
  `set_apart`; `mode_selection`, the steps that chose the modes, where a
  selection chose them; `left_out`; `notes`; `antithetic`;
- `q_amu12_ang`, each frame's coordinate along each mode, indexed as the
  set is written (frame 0's all zero).

The pair's `info` and channels travel with it wherever a structure travels —
into a composed junction, and with the junction's structure into a transport
calculation's sidecar and data file (`structure_json`), cited whole as the
structure ([`model/structure.md`](?doc=model/structure.md) § 2.2f).
Transport reads of it what § 0 says, and of the maker's nothing.

**What it checks is what it owns**: the same atoms, order, labels and box in
every frame, and every held atom where frame 0 has it — true by
construction for the recipes, every $\mathbf L$ zero on every held atom; a
person's frames moving a held atom are written and said, never refused.
The electrode check is transport's (§ 0); the bond check's sentence is
§ 4.1's, in `Written.said`.

**A mode at a scaled frequency** (`m.with_frequency(...)`,
`v.with_frequency_scale(...)`) writes the frequency and $Q_{\mathrm{zp}}$ its
frames were placed for, and its unscaled frequency beside them — the
result's own, the harmonic one at the vibration's masses, or, for a mode a
turn or an alignment made of several, its combination's
(`result_frequency_cm1`, § 5.1).

**Reading a set back** — `read_frame_set(path, *, vibration=None)` —
returns the set **as written, every frame, frame 0 included**, as one of
three kinds:

- **a `Frames`** — a mode's own set: its `mode_distribution` its recorded
  `info.state` assigned again to its mode at the set's frequency, of its
  vibration — the one given, or the run its `vibration_run` names reopened
  through `vibration_of_run` (§ 1); `None` where that run does not read,
  said. A mode's set that records no `info.state` — a person's frames
  written in the toolkit's rule's rows — gives its frames, weights, coordinates and moves whole, said once that it
  records no state, its run not reopened and no vibration asked for: its
  rows are not read as a state. A set is a `Frames` only where it states the toolkit's own rule
  (§ 4) — `sampling_rule` `gauss-hermite` or `gauss` and `sampling_nodes`,
  its degree $2m - 1$ — its mode's number, frequency and zero-point
  amplitude, and every frame's coordinate, each count as its writer writes
  one: `sampling_nodes` and `mode_index_1based` whole numbers, integers of
  1 or more by the one rule of a count (`units.whole_number`) — a `3.0`, a
  `2.5` or a truth value makes it a person's set, read as written and said,
  never truncated to another mode's set;
- **a `Snapshots`** — a sampled set, from its `info.sampling`, each mode's
  recorded state assigned again. A snapshot set molbuilder 2.82–2.84 wrote,
  its motion recorded with no `background`, is read as a person's set (a
  `FrameSet`, below), its frames and weights as written and its motion's
  record (`info.sampling`) said, not read;
- **a `FrameSet`** — any other: a set a person built otherwise, in the
  vocabulary's names or not, its positions, weights and rows as written;
  said only where it states a mode's or a snapshot set's rows not written
  the toolkit's way.

**One shape for all three**, item $i$ frame $i$ as in memory (§ 3.3):
`q_amu12_ang` (frames × modes — one column for a mode's own set),
`mode_index_1based` (modes,), `positions_ang` (frames, atoms, 3), `weights`,
`max_atom_displacement_ang`, `max_atom_mode_index_1based` (frames,), `said`,
and `rows` — the set's rows as written, the structure's own reader's
(`frameset.read`, a `frameset.FrameRows`: the structure's rows, each
frame's, the weights), which `weights_for_set` takes (§ 7); `rows` is
`None` on a set made in memory, written or not. `exact_to_degree` is on
`Frames`; `seed` and `antithetic` on `Snapshots`.

**Two ways of counting frames.** A set's arrays count its frames from 0:
item $i$ is frame $i$, `[0]` the relaxed geometry. Every sentence molbuilder
prints — a set's `said`, the command line's lines, the page — counts them
from 1, as *frame k of n* (as [`model/structure.md`](?doc=model/structure.md)
§ 2.2e names a frame to a person). So the *frame 26 of 65* in § 3.3's first
line is `snaps.positions_ang[25]` — and in that mirrored set
`snaps.positions_ang[26]` is its mirror, the opposite move — and the *frame
1 of 3* of a three-frame set is the relaxed geometry, `[0]`. No call takes
a frame by number; an array is indexed from 0:

```python
>>> int(np.argmax(snaps.max_atom_displacement_ang)), round(float(snaps.max_atom_displacement_ang[25]), 4)
(25, 0.2988)
>>> bool(np.allclose(snaps.q_amu12_ang[26], -snaps.q_amu12_ang[25]))
True
```

**A set's geometries are the file's.** A `Snapshots` read back holds them
as `written_positions_ang`, and its `positions_ang` are those, so
`write_frame_set(path, back)` writes them again. Where its motion is assigned again,
its frames are made again from each frame's coordinates on its vibration's
modes — its moves, its largest moves and its bond check those — and a
disagreement with the file's beyond the pair's $10^{-6}$ Å is said in one
sentence, never put in their place. A mode's own set read back is the same:
its `positions_ang` the file's; where its state is assigned again, its frames made again
on its mode, a disagreement said the same way. A mode's own set is read back at
the temperature its state was assigned at, its source as recorded.

**Its vibration, checked and brought to the set** — in this order:

1. a vibration given that is no vibration, or not the set's — its result's
   sha256 not the set's `vibration_result_sha256` — is refused by name,
   whichever kind the set is, as a motion refuses another vibration's state
   (§ 3.1); a run reopened whose result is not the set's reads the set
   without it, said with the way on — give the vibration it was written
   from;
2. **a set at other masses** — its `mass_amu` channel not its vibration's
   masses — has its vibration brought to the set's masses, so its state
   is assigned to the modes at the masses it was written at:
   - `with_masses` on every atom of the channel, each other atom keeping
     its mass;
   - the mode's frequency is the mode's own at those masses wherever the
     set's agrees with it within the tolerance the result's check on read
     gives two frequencies — their eigenvalues within $10^{-6}$ of the
     largest ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.6),
     since another process's eigensolver may give the last bits otherwise.
     It is never a frequency given beside the mode, which a set written
     again would state as a scale;
   - within a degenerate set this machine's eigensolver may turn the modes
     otherwise than the writer's did; each mode's direction is § 4.5's rule,
     the same as where the set was written but for a mode decided at its
     1 % edge ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.5;
     [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6); the set's frames stay the file's;
   - where `with_masses` refuses — a channel naming an atom the vibration
     has not — the set is read without its vibration, said;
3. its modes are made those the set moved: where it records them as
   combinations of the modes as diagonalised — a degenerate set turned,
   two calculations aligned (`info.mode_coefficients`) — those
   combinations, on the vibration's modes at the set's masses; where it
   records none, the modes as diagonalised, whatever turn or alignment the
   vibration given holds (`Vibration._rebuilt`, the one door);
4. a vibration at another frequency scale than the set's is brought to the
   set's (its `frequency_scale` row).

A recorded state or motion that cannot be assigned again — a hand-edited step,
say — is said, the set read without it. Read without its vibration — none
given, and the run its `vibration_run` names not read, or none named — a
set still gives its geometries, weights, moves and analyses, its words
saying why it has no vibration (first in `said`).

**Refused by name** (`FrameSetError`): a structure of one frame, which is
no frame set; a set whose weights break the rule — a frame stating none, one
not a number, a sum off 1 — naming them and the way on,
`frameset.with_weights` or `frameset.equal_weights`
([`model/structure.md`](?doc=model/structure.md) § 2.2f); a set that states
no frame set's rows; a pair that does not read; a pair named by its
sidecar, the way on its `.xyz` (*set.molstruct.json is a pair's sidecar: a
frame set is read from its .xyz, set.xyz*); a folder, or a file no
structure reader opens — a run's folder, its result — in the toolkit's
words (*run-0 is a folder: a frame set is read from its pair's .xyz, the
.molstruct.json beside it*).

**An example** — § 4's C–O stretch set, and a set of the O–D stretch of
CH₃OD, written and read back:

```python
>>> from molbuilder.postprocess import read_frame_set
>>> out = topic_dir("P", "structure")
>>> written = write_frame_set(out / "methanol-m3-300K.xyz", f3)    # § 3.4's three frames of mode 3
>>> written.n_frames
3
>>> back = read_frame_set(out / "methanol-m3-300K.xyz")            # its run reopened from its vibration_run row
>>> type(back).__name__, back.mode_distribution.words
('Frames', 'thermal at 300 K (0.00495 mean quanta)')
>>> back.weights, back.q_amu12_ang[:, 0]
(array([0.6667, 0.1667, 0.1667]), array([ 0.    ,  0.2147, -0.2147]))
>>> back.rows.value("sampling_rule"), back.rows.value("sampling_nodes"), back.rows.value("mass_source")
('gauss-hermite', 3, 'standard atomic weights')
>>> vd = v.with_masses({5: 2.01410177812})                         # the hydroxyl H a deuterium: CH₃OD
>>> vd.mass_source
'standard atomic weights but atom index 5 (H) 2.01410177812 amu'
>>> round(vd.mode(9).frequency_cm1, 2)                             # the O–D stretch
2784.12
>>> _ = write_frame_set(out / "methanol-OD-300K.xyz", vd.mode(9).assign_state(thermal_at_300_k).frames(3))
>>> od = read_frame_set(out / "methanol-OD-300K.xyz")              # the run's vibration, brought to the set's masses
>>> od.rows.value("mass_source"), round(od.mode_distribution.mode.frequency_cm1, 2)
('standard atomic weights but atom index 5 (H) 2.01410177812 amu', 2784.12)
```

### 5.1 The vocabulary, row by row

The vocabulary is the toolkit's — one table in `vibration_frames` (the names,
kinds, units and meanings) — and a person's script may write the same
names. Every row the toolkit writes carries its meaning as its `note` — the
table's meaning below, in plain text, one meaning a row: where a row reads
differently by the kind of set, its meaning says each kind's reading
(`quantum`, `temperature_k`: a mode's own set's state, a snapshot set's
background) — **the set's own information, its own** —
no other module interprets it, and transport's pages show each row by its
stored name, value and unit alone
([`engines/transport-tab.md`](?doc=engines/transport-tab.md) § 2). A row's unit is said in one place
([`model/structure.md`](?doc=model/structure.md) § 2.2d): a name that carries
its unit (`frequency_cm1`, `temperature_k`, `displacement_ang`,
`zero_point_amplitude_amu12_ang`) leaves `unit` blank, and a number whose name
carries none — a count, a share — states `1` there. The table's last column
gives the unit a row's name carries (`Row.unit`, `units.unit_of_name`),
and a dash where the name carries none. Two rows are sentences — the maker's `assumptions` and a snapshot
set's `set_apart_modes`.

| where | name | kind | meaning | unit |
|---|---|---|---|---|
| the `.xyz` | every frame's coordinates | given | frame 0 the relaxed geometry the modes were taken at, the set's reference; frames 1… displaced along the modes | Å |
| the `mass_amu` channel | each atom's mass | given | the masses the modes' coordinates are weighted by — the vibration result's own, `equilibrium.masses_amu`, which the vibration's deck stated and its analysis weighted the Hessian by, or, for a vibration at other masses (`v.with_masses`), those, its modes diagonalised at them; every atom, a positive finite number | amu |
| the structure's rows | `vibration_run` | given | the vibration run the modes were read from — its folder in the projects tree; absent for a vibration not read from its run's folder, said | — |
| | `vibration_result_sha256` | given | the sha256 of that run's result JSON | — |
| | `mass_source` | given | which masses the `mass_amu` channel holds, by name, and so which $Q$ is measured with; `standard atomic weights`, a molbuilder vibration's: the isotope-averaged standard atomic weights (`chemistry.atomic_mass`) the vibration's deck stated, as its result states them; for a vibration at other masses, each atom whose mass is not the result's and its mass — `standard atomic weights but atom index 3 (H) 2.01410177812 amu` (`v.mass_source`); every $\mathbf L$ is normalised with the masses the channel holds, $\sum_A m_A \lvert\mathbf L_A\rvert^2 = 1$ | — |
| | `frequency_scale` | given | the factor every mode's frequency was scaled by (`v.with_frequency_scale`), each pattern kept; absent when none | — |
| | `assumptions` | given | the maker's assumptions, in words — what the weights' average holds under: harmonic modes, each mode's state, the modes' independence, for snapshots every mode not included at the relaxed geometry (an imaginary one named: no harmonic state) and a finite set's statistical error, and what frames of a vibration assume — the electron fast against the vibration, the state the same at every voltage ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 7, items 1–4); a person's set, the person's own | — |
| | `sampling_rule` | given | the recipe, by name, that placed the frames and gave their weights: `gauss-hermite` — a bell curve's Gauss rule, a thermal or classical state's, or a bell curve the person gave; `gauss` — any other distribution's own Gauss rule ($n$ quanta, a photon on a warm mode, a list), its state in `info.state`; `monte-carlo` — snapshots of every included mode drawn from its state, each frame of weight $1/N$; a set the person built, the person's words | — |
| | `sampling_nodes` | given | a mode's own set: $m$, the rule's number of nodes, one frame at each (for example 3: a thermal set's $q = 0, \pm\sqrt3\,\sigma$, weights $\tfrac23, \tfrac16, \tfrac16$) | — |
| | `samples` | given | a snapshot set: $N$, the snapshots drawn — the frames after frame 0 | — |
| | `seed` | given | a snapshot set: the seed, a whole number 0 or more, each mode's stream is keyed by (with the mode's number) | — |
| | `start` | given | a snapshot set: the first snapshot of the seed's sequence drawn — 0, or where a set continues another (`more_snapshots`), its snapshots `start` … `start + samples − 1` | — |
| | `rng` | given | a snapshot set: the generator, `numpy PCG64, SeedSequence([seed, mode, 0])`, and numpy's version — the same seed gives the same frames on the same numpy and the same result | — |
| | `antithetic` | given | a snapshot set: 1 when each snapshot is followed by its mirror (frames $2j-1$ and $2j$ a pair), 0 when every snapshot is drawn alone | — |
| | `modes` | given | a snapshot set: the modes included, by number ("every real mode" when all) — how a selection chose them in `info.sampling`'s `mode_selection` | — |
| | `set_apart_modes` | given | a snapshot set: each mode given a state of its own, in words — its state, then its frequency where it is not the unscaled one, each its own clause, as `Motion.set_apart_modes` says them: "mode 7: 1 quantum exactly; mode 7 at 672 cm⁻¹, the result's 700; mode 15: thermal at 77 K (0.0244 mean quanta), the motion's temperature" holds mode 7's state, mode 7's frequency and mode 15's state — at other masses "…, the harmonic one at the vibration's masses 700", and for a mode a turn or an alignment made of several "…, its combination's unscaled 700"; absent when none | — |
| | `quantum` | given | 1 when the set's state is quantum — zero-point motion included — 0 when classical: a mode's own set its chain's (absent for a distribution the person gave, which says neither); a snapshot set its background's, where a mode not set apart keeps it (absent where every mode is set apart), each set-apart mode's own in `info.sampling` | — |
| | `mode_index_1based` | given | a mode's own set: which mode, counted as the vibration result counts it (`index_1based`) — of a vibration turned or aligned, as that vibration numbers it, `info.mode_coefficients` stating what it is made of | — |
| | `frequency_cm1` | given | a mode's own set: the wavenumber its frames were placed for — the result's own, the harmonic one at the set's masses (`mass_source`), or a scaled one, the unscaled then in `result_frequency_cm1`; of a turned or aligned mode, its combination's (`info.mode_coefficients`) | cm⁻¹ |
| | `result_frequency_cm1` | given | a mode's own set at a scaled frequency: the mode's harmonic wavenumber before the scale — as the result states it, or at the set's masses where they are not the result's; of a turned or aligned mode, its combination's; absent when `frequency_cm1` is unscaled | cm⁻¹ |
| | `zero_point_amplitude_amu12_ang` | given | a mode's own set: the zero-point amplitude $Q_{\mathrm{zp}} = \sqrt{\hbar/2\omega}$ at `frequency_cm1` | amu½·Å |
| | `temperature_k` | given | the temperature of the state's start — a thermal or classical one's, whatever follows it (`info.state`'s steps say what does: a set of one photon on a warm mode states the warm mode's temperature): for a mode pumped at random moments its effective temperature, the one whose thermal state holds the same mean number of quanta ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2a.1; `oscillator.bose_einstein_temperature`); a snapshot set's background's, where a mode not set apart keeps it. Absent for a start of none — the ground state, a level, a thermal state named by its mean — and a distribution given | K |
| | `quanta` | given | a mode's own set of $n$ quanta exactly — a chain whose one form is a level, `level(n)` or the ground state with $n$ quanta added: $n$ | — |
| | `mean_quanta` | derived | a mode's own set: the state's mean number of quanta **after every step** `info.state` records — a thermal start's own mean is said in the `assumptions` row (*thermal at 300 K (0.0361 mean quanta); one quantum level up* beside `mean_quanta` 1.072 on a 700 cm⁻¹ mode) — in closed form where its chain is a family, $\sum_n n\,p_n$ of its list otherwise (§ 9.1); absent for a classical state and a distribution given, which count none | — |
| | `spread_amu12_ang` | derived | a mode's own set: the r.m.s. of the state the frames sample, $\sigma = \sqrt{\langle Q^2\rangle}$ — $Q_{\mathrm{zp}}\sqrt{2\bar n+1}$ for a quantum state of mean $\bar n$ ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md) § 2a) | amu½·Å |
| | `max_displacement_ang` | measured | a mode's own set: the outermost move — the largest displacement of any atom in the outermost frame, § 4's one formula (`d.outermost_move`) — the check against a bond length | Å |
| each frame's rows | `displacement_ang` | measured | the frame's plain displacement from frame 0, one number per frame, $\sqrt{\sum_A\lvert\Delta\mathbf R_A\rvert^2}$ over every atom — no masses; the atoms' move vectors themselves are the toolkit's `atom_moves_ang` | Å |
| | `max_atom_displacement_ang` | measured | its largest single atom's, $\max_A\lvert\Delta\mathbf R_A\rvert$ | Å |
| | `q_amu12_ang` | derived | a mode's own set: the frame's position along the mode, the mass-weighted normal coordinate — one number for the whole mode, every atom displaced by $q\,\mathbf L_A$: its size $\sqrt{\sum_A m_A\lvert\Delta\mathbf R_A\rvert^2}$, its sign the side of frame 0 it sits on; a node of the rule, or 0 for a prepended frame 0. A snapshot set's per-mode coordinates are its `info.sampling`'s | amu½·Å |
| | `node_sigma` | derived | a mode's own set: the same position in units of the state's spread, $q/\sigma$ | — |
| | `weight` | given | the frame's share of the average: `Σ_f weight_f X_f` is the recipe's estimate of the average of `X` over the motion the set samples — a Gauss rule's weight at its node (a share, not a chance: § 4's table), $1/N$ for a snapshot, 0 for a prepended frame 0 | — |

*Given* is stated by the vibration result, the person or the recipe; *measured* is
computed from the coordinates alone; *derived* is computed from the others by
the formula shown.

---

## 6. Who calls it

| caller | what it asks |
|---|---|
| a person's script or notebook | any of it, through `molbuilder.postprocess` |
| the command line, `frameset from-mode` | a mode's own set, its state asked every time (below) |
| the spectrum viewer's *Write frame set…* on the selected mode ([`web/spectra.md`](?doc=web/spectra.md) § 4.3, the page's own design) | a mode's own set, and before it what each frame count would do (below) |
| the PySCF probe, at the frame rule's nodes ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.8, and [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 4) | a mode's own nodes (§ 4) for its thermal state at the probe's temperature, by `vibration.probe_rule` — the state's Gauss rule a mode's own set is made by — at the counts the command line and the page offer (`vibration.OFFERED_NODES`) |
| the example notebook (§ 6.1) | the pieces § 6.1 lists |
| the snapshot template (§ 6.2) | a person's own vibration's snapshots: the motions of § 3 in their calls, what a set would do, and the set written |

**The command line and the page share one path.** From either, a mode's
set always asks for its state: the record's temperature is never assumed
there (§ 2's table).

1. The choice the person named becomes a chain: a temperature
   `states.thermal(temperature_k=T)`, a mean `states.thermal(mean_quanta=N)`,
   $n$ quanta `states.level(N)`; none, two, or a value that is none is
   refused by name, and so is a value that is no number — a truth value, a
   text (`units.finite_number`, the one rule of a number; a number of
   quanta a whole number, never `2.0`) — (`vibration_frames.doors_chain`,
   refusing with `StateRefused`; the page's write and its load answer read
   their asks into the same chain, by `STATE_ASK_KEYS` and
   `read_state_ask`). A refused value is named in the doors' own words —
   *the number of quanta is a whole number, 0 or more; -1 is not one* —
   at the command line and to a script (a script's `2.5` alike; the command
   line's `--quanta` takes a whole number alone, so `2.5` there is its
   option's usage error); the page names its box by its
   label instead, handing the doors its words (`spell`;
   [`web/spectra.md`](?doc=web/spectra.md) § 4.3).
2. `vibration_frames.frameset_from_mode(run, *, mode, out, chain, nodes)`
   reads the folder `run` names as its run (§ 1, *Which paths it reads*:
   another folder of the calculation read as the run it names, said first
   among the notes and first in what that run then refuses), assigns the
   chain to the mode (§ 2), takes its frames
   and writes them by the one writer (§ 5) — the frame count one of
   `OFFERED_NODES` (three, five or seven; `vibration.DEFAULT_NODES` when
   unsaid), a whole number (`3.0` refused, as a mode's number is), and the
   pair's name refused by name before the run is read. The page's door,
   `vibration_frames.frameset_from_result(result, *, mode, out, chain,
   nodes)`, takes the result the page shows instead, read in its run (§ 1),
   through the run's folder, as above — then writes as above, its
   refusals in the same order.
3. Many quanta — more than 1 eV in the mode, $\langle n\rangle hc\tilde\nu$
   (`HARMONIC_LIMIT_EV`) — are said in a note, the set written as asked,
   never refused; how the page's dialog asks first is
   [`web/spectra.md`](?doc=web/spectra.md) § 4.3's.

**The command line** — spelled as molbuilder prints it:

```text
molbuilder frameset from-mode RUN --mode M (--temperature T | --mean-quanta N | --quanta N) [--nodes 3|5|7] --out PAIR.xyz
```

`RUN` is the vibration run's folder — or another folder of its
calculation, read as the run it names and said in the first note, and
first in a refusal of that run (§ 1) —
and `PAIR.xyz` the pair, each a path inside your projects tree, a relative one read from the tree's top —
`P/spectrum/methanol/01_freq/run-0` below — as `jobset`'s `--bundle` is
read ([`execution/job-contracts.md`](?doc=execution/job-contracts.md)
§ 2.5b). A
refused state is a usage error (exit 2). It prints the mode's state in the
set's words, its mean quanta and
$\sigma/Q_{\mathrm{zp}}$, each frame — named from 1 (§ 5, *Two ways of
counting*) — with its $q/\sigma$, largest atom move and weight, the bond
check's line (§ 4.1, `ModeFrames.straight_line_stretch`), and notes:
which run was read, where `RUN` is not its folder, the provenance, and the
bond check's sentence where a straight-line stretch exceeds its bond's
width. On the torsion of a copy of the carried
methanol placed in a project `P` of your projects tree:

```text
$ molbuilder frameset from-mode P/spectrum/methanol/01_freq/run-0 --mode 1 --temperature 300 --out P/structure/methanol-m1-300K.xyz
wrote …/projects/P/structure/methanol-m1-300K.xyz -- mode 1, 3 frames (and its .molstruct.json)
  thermal at 300 K (0.246 mean quanta)
  it holds 0.2463 quanta on average; its spread is 1.222 times its zero-point amplitude
  frame 1 of 3: q/σ +0.0000, largest atom move 0.0000 Å, weight 0.666667
  frame 2 of 3: q/σ +1.7321, largest atom move 0.4044 Å, weight 0.166667
  frame 3 of 3: q/σ -1.7321, largest atom move 0.4044 Å, weight 0.166667
  the straight-line move of mode 1 stretches O–H (atom indices 1 (O), 5 (H)) by 0.0929 Å beyond its first-order change at frame 2 of 3, 1.36 times that bond's zero-point width (0.0682 Å)
note: methanol's run does not record the settings it relaxed the structure with (a PySCF run's input records none), so a frame set made from it carries none, and a transport calculation, which takes its settings from that relaxation, cannot cite the set
note: the straight-line move of mode 1 stretches O–H (atom indices 1 (O), 5 (H)) by 0.0929 Å beyond its first-order change at frame 2 of 3, 1.36 times that bond's zero-point width (0.0682 Å): more than that width, so the frames leave the harmonic picture there, in 2 of 3 frames
```

The C–O stretch, `--mode 3`, prints its state as *thermal at 300 K
(0.00495 mean quanta)*, its spread 1.005 times its zero-point amplitude,
its outer frames moving an atom 0.0575 Å, its line a C–H's 0.02 widths, and
only the provenance note.

**The page** — *Write frame set…* on the selected mode: its state, the
number of frames, and what they would do, shown under the dialog before
anything is written. That readout is `readout(m, chain)`, served with the
spectrum tab's load answer as each mode's `frameset` block (the state asked
as `frameset_state`): the state's mean quanta, its spread against its
zero-point one, the outermost move for each offered frame count and its
sentence — the frames' own, *the outermost frames move an atom by at most
0.4044 Å (frame 2 of 3, q = +0.4725 amu½·Å)* (`outermost_words`,
`vibration.Frames.outermost_words`), which the page shows as served — the
bond check's line for each (`straight_line_stretch`, § 4.1), and its
words. The set is written by `POST /api/spectra/frameset`, through steps
1–3 above.

### 6.1 The example notebook

`vibration-frames.ipynb` — **molbuilder's own, shipped with it** in
`molbuilder/data/examples/`, saved with its outputs, titled *How does a
vibration change a molecular property?* (the user's revision, 2026-12-11) —
runs the vibration module's calls on two
real vibrations: the record and its views
([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6
(*Reading it, and computing with it*); [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 1 and § 2; [`engines/vibration.md`](?doc=engines/vibration.md) § 6.6), and
the pieces of this chapter, each listed below, so it is a check as well as
a demonstration — an example that opens a calculation's result folder and
makes its plots as a demonstration, an example and a test of these calls,
as the user asked (2026-11-23):

- **where a person meets it**: in the projects tree's `notebooks/examples/`,
  where the `examples` command and every installation write molbuilder's
  example notebooks
  ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.5)
  and the JupyterLab tab opens them, its marimo form
  (`vibration-frames.marimo.py`, made from it by that section's rule) beside
  it. Both run on `molbuilder-jupyternb`, molbuilder's source on its path as
  [`web/jupyter.md`](?doc=web/jupyter.md) § 7 states — frame sets are made
  there through the toolkit;
- **its input — two vibration runs, carried in molbuilder's package**,
  each made as a person makes one — `describe`, then `jobset prep`, then
  `jobset launch` — by `tools/make_example_runs.py`, in a projects tree and
  a configuration of its own, which then runs the notebook and saves it
  with its outputs — the snapshot template (§ 6.2) it leaves unrun, as
  shipped — and writes each one's marimo form (each step alone by its
  `--only`: `runs`, `carry` — carrying again from the runs its tree holds,
  computing nothing — `notebooks`, the marimo forms written after them, or
  `forms`, the marimo forms alone, running nothing), each on today's settings — its template holds the settings a
  calculation described today does, each the person left at today's value,
  so the tool makes it again for a release that moves a default or adds a
  setting (`tests/test_the_shipped_examples.py`):
  - **the carried methanol** — PySCF, staggered, B3LYP/def2-SVP with
    D3(BJ), nothing held — twelve modes, among them a stiff,
    infrared-active C–O stretch and the soft torsion that turns the
    hydroxyl hydrogen about the C–O bond; its record's temperature 300 K;
    - infrared and Raman for every mode — so its infrared is the finite
      difference the Raman loop takes, not the analytic one
      ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.6);
    - the probe on every mode at 300 K and three nodes, so the stiff modes
      and the soft one are read side by side and no mode's number is typed
      before the run;
  - **the carried CO₂** — the molecule the test suite uses
    (`support.road.CO2`), its carbon held, at 500 Ry; the run
    `tests/test_siesta_raman_step_e2e.py` makes again ([`engines/vibration.md`](?doc=engines/vibration.md) § 0 names
    every CO₂ run):
    - a 500 Ry mesh, on which every infrared and Raman verdict is the
      centre of inversion's — along the axis only the antisymmetric
      stretch absorbs, and only the symmetric stretch scatters (on the
      test suite's CO₂, at 150 Ry, the two stretches mix and both read
      active in both channels);
    - Raman for its four modes at the default step, on eight ranks of one
      thread;
    - its pseudopotentials the suite's checked-in PseudoDojo set
      (`tests/fixtures/psml/`, its README the provenance), copied into the
      tool's own tree, never read from a person's library.

  Of each run, what a person's script reads is carried into
  `molbuilder/data/examples/vibration-frames-run/<name>/`, each file found
  by the function that names it — never a name typed — and nothing else of the
  run. **No engine output a step is read from is carried, so no run's
  steps.** `read_steps`
  refuses a carried run — on the carried CO₂'s force-constant call,
  *`…/01_freq/run-0/fc` holds none of its run's output files -- a run's
  steps are read from its own output* — and an export of the carried CO₂
  says, in its `said`, *no CO2.steps.nc: it is made from the runs' own
  output files, and none of CO2's runs has one with a step in it*.

  | carried, from the calculation's folder | found by | why |
  |---|---|---|
  | `task.json`, `job-request.json`, `<label>.template.toml` | `task.path_of`, `job_request.path_of`, the template's path (`calculation.open`'s `template.path`) | the calculation opens with the three (`calculation.open` refuses it without its job request or its template), and an export asks it |
  | `01_freq/calcdir.json` | `runfiles.CALCDIR_FILE` in the stage's folder, the folder above the run the result lies in | the stage folder's own record of what it is ([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.4a): a path inside the stage's folder — the folder itself among them — names the calculation it lies in, so an export handed `01_freq` finds its calculation (the notebook's A13 exports from it) |
  | `01_freq/run-0/calcdir.json` | `runfiles.CALCDIR_FILE` in the run the calculation's folder names (`vibration_frames.result_file_of`) — the stage's one run, so its newest | the run's own record of its folder — a run, or a run of points' root: a path inside it names that run (`calcdirs.where`), the run an export by that path is of (`spectra.export.result_path`, by the same rule) |
  | `01_freq/run-0/<label>.spectra.json`, `<label>.spectra.nc` | `vibration_frames.result_file_of` of the calculation's folder, the one rule of a path a script's `vibration` and the export ask; `runs.on_label_at` for the data file beside it | the result and its data file, which the export copies and `read_spectra_data` reads |
  | `01_freq/run-0/<label>.optical.nc` — the SIESTA run's | `spectra.raman.optical_data_of`, the file the result cites | the optical calls a Raman view is composed from, at any laser |
  | `01_freq/run-0/<label>_01_freq.points.json` — the SIESTA run's, at its run of points' root | `runs.points_index_of` | the run's index: its points in the listing order ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.1, § 2.3), which a reader naming them — a refusal of the run's folder — lists them in |
  | `01_freq/run-0/fc/calcdir.json`, `fc/<label>_01_freq.fdf`, `fc/coordinates.fdf` — where the result lies at a run of points' root, the SIESTA run's | `vibration_phases.force_constants_call` and its run's deck (`runs.Run.deck`), and the coordinates that deck reads beside it (`runfiles.COORDINATES_FILE`) | the call that measured the result: the run reader (`runs`) finds the result's run by it (refused without it: *holds CO2.spectra.json but no run that measured it*) |
  | `01_freq/run-0/relax/calcdir.json`, `relax/<label>_01_freq.fdf`, `relax/coordinates.fdf` — where the run relaxed | `vibration_phases.relaxation_call` and its run's deck, the same way | the call that relaxed the structure: frame 0's relaxation record is its deck's (`v.relaxation_calculation`), the deck named by its place in the tree |
  | what each run's state is read from — the methanol's run of one: `01_freq/run-0`'s launch record and conclusion marker; the CO₂'s run of points: its launch record at `01_freq/run-0`; each call's conclusion marker — `relax`, `fc`, each `optical/f<NNN>`; what the done door asks each to hold, `fc/CO2.FC` and each `optical/f<NNN>/CO2.EPSIMG`; and each optical call's folder record, `optical/f<NNN>/calcdir.json` (`relax`'s and `fc`'s are carried above) | `runrecord.launch_record_path`; the marker by its role, `runfiles.ROLE_CONCLUDED`; what a call must hold, `points.PointsOf.must_hold`; an optical call's folder record, `runfiles.CALCDIR_FILE` in each point's folder the index lists | a script reads a run's state before its result (`result_file_of`, § 1), and a run of points is *finished* only with every call done ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 4.2, § 4.4): so each carried run reads as it ended, *finished*, and the CO₂'s Raman view keeps its strengths |

  The notebook reads those folders from molbuilder's package
  (`molbuilder.data_dir()`) — never from the person's tree, where they would
  show as calculations — and copies both into a temporary projects tree, a
  new one each time its setup cell runs. To read a vibration of one's own — in a copy
  saved under another name, since an example changed is replaced at the next
  `examples` command or installation
  ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.5) —
  `methanol_calc` names that calculation's folder (the one holding its
  `task.json`), and `co2_calc` a SIESTA one's with Raman on. What is this
  methanol's or this CO₂'s alone says so where it stands:
  - the run holding each result, `01_freq/run-0` — a first launch's; on a
    calculation of one's own, `run_folder` and `co2_folder` name the run
    that holds its result, `run-<n>`, every launch a new run
    ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6);
  - the run's settings — nothing held (A2), every mode probed at 300 K
    (A8);
  - the mode counts, and the torsion warm against the stiff modes;
  - the C–O bond the stiff mode is found by and the bond check reads;
  - the methanol's mirror plane, and the CO₂'s centre of inversion and its
    modes' numbering, which the verdicts follow;
- **what it is for** — the user's rule (2026-11-30): the notebook is kept
  in step with the vibration module and explains its every call, design
  choice and consideration, worked on the carried runs, every number
  computed there; a release that changes any of them changes the notebook
  with it. Its words are plain, each term defined where it is first used;
  it imports from
  `molbuilder.postprocess` — the names the chapters show
  (`projected_on_mode`, `is_imaginary`, `largest_move`) among them —
  `molbuilder.data_dir` for the carried runs, and `xarray` for a data file
  read as labelled arrays;
- **the calls it does not show, and why** — it shows every public name of
  the record ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6)
  and of the guide
  ([`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md))
  but these:
  - `read_steps` on a run's steps, and `read_steps_data` on an exported
    `.steps.nc` — the carried runs keep no steps (above), so the notebook
    shows `read_steps`' refusal alone; on a run of one's own, the guide's
    § 7 shows `read_steps` and its § 9 `read_steps_data`;
  - `reaveraged`, `frame_rows` and `averaged_at` — they read a
    calculation's results over a frame set, and no carried run holds one
    (§ 7; [`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md)
    § 3.2);
  - `v.structure`, `v.species_labels`, `v.regions` and `v.engine_cell_ang`
    — the structure's own fields, shown one by one (`positions_ang`,
    `element_symbols`, the shares by label); neither run names a region, and
    a molecule has no box;
  - the generic tools' functions the vibration's calls do not stand on — a
    level's wavefunction, the ladder matrices, a distribution of a person's
    own — are § 9.1's, each with its own example in the guide's § 10; the
    structure model's weight tools, `with_weights` and `equal_weights`, are
    [`model/structure.md`](?doc=model/structure.md) § 2.2f's; the rest of
    `postprocess` belongs to the other kinds' guides;
- **its output**: every file it writes — frame sets, exports — into that
  temporary tree, so it runs from the top twice;
- **its checks**: every number computed, never typed; every check an
  `assert` against a closed form, CODATA's constants or a measured number,
  its tolerance said with its reason — science § 2e.6's one epsilon where two
  numbers are one to rounding (magnified by what a difference of two nearly
  equal numbers loses, where it takes one); CODATA's constants against
  molbuilder's within $10^{-8}$ — molbuilder's are CODATA 2018's
  (`molbuilder.constants`), the notebook's `scipy.constants` the 2022
  edition in the environment it runs in, and the two editions set the
  zero-point amplitude's constant $C$ (science § 2b.1) $1.4\times10^{-9}$
  apart; five standard errors of a statistic whose error
  the science gives (for the model response $X(Q)\,X(-Q) = 1$, so a paired
  set's pair-mean variance is $\tfrac12(\langle X^2\rangle + 1) - \langle
  X\rangle^2$, its error known before the draw); a draw's distribution
  function within $10^{-9}$ of its normal number's (science § 2d.5); a
  rule's remainder past the degree it is exact to; a measured number's
  tolerance from what it measures — and every figure a cell tagged `plot`.
  The numbers it prints are its own: this section names what each section
  checks, never the numbers;
- **its sections**, a markdown cell each saying what it shows, its equation,
  the design choice and its consideration, then the calls on the carried
  runs and their checks — numbered A1–A14 and B1–B10 as the two tables below
  list them, and ordered for a reader: an opening (*From a vibration result
  to a property average*, tried on the methanol's C–O stretch with three
  frames; the framework in four steps; how the theory maps onto
  molbuilder); **Part A**, *Which vibrations should we sample?* (A1–A5);
  **Part B**, *How accurately can frames reproduce a known average?* (B1–B7,
  B10), closed by *What the checks establish*; two supplements of the runs'
  further results — **S1**, optical response, electronic probes and isotopes
  (A6–A9), **S2**, the constrained CO₂ and SIESTA's own results (A10–A12,
  A14); a **software appendix** holding each section's checks of files,
  paths, mode numbers, selection steps and refusals, then the export (A13),
  more frames later (B8) and a set read back (B9); each section's detailed
  derivation and implementation notes; and its scientific readings.
  **Part A — what a vibration run computed, and the views of it**:

  | section | what it shows, and the calls | what it checks | its figure |
  |---|---|---|---|
  | **A1** the vibrations, and where they came from | `vibration(run)` for both runs, where each came from, the data file, and which run a folder is read as | each folder read as the run's own record; a mode's number read by the one rule; the sha256; the rank rule (note below) | — |
  | **A2** each mode's mechanics | each mode's $Q_{\mathrm{zp}}$, atom moves, reduced mass and force constant, displacements, a mode at another frequency | each against CODATA or the record's own numbers, within its stated tolerance (note below) | each mode's motion by atom — C, O, the methyl H, the hydroxyl H |
  | **A3** each mode at 300 K | each mode at 300 K, the torsion, the frames' two ways of counting, `v.mode_selection()` and its steps by number and frequency | $\sigma$ and $\bar n$ against CODATA and the stored row; the torsion's hindered rotation; a selection's steps (note below) | $\sigma_{300\,\mathrm K}/Q_{\mathrm{zp}}$ by frequency, the torsion marked |
  | **A4** the C–O stretch, found from the run — Part B's photon put on a stiff mode, the user's choice (2026-11-27) | the mode changing the C–O length most per unit $Q$; `projected_on_mode`; its infrared by `infrared_view`; one photon on it | its change per unit $Q$ three ways — $(\mathbf L_{\mathrm C} - \mathbf L_{\mathrm O})\cdot\hat{\mathbf u}$, the projection of the bond length's derivative, the bond check's own $s$ — within one epsilon; every mode stated by [`engines/vibration.md`](?doc=engines/vibration.md) § 4.5's rule; the mode with one photon on it holding under science § 7's 1 eV mark (a mark, not a bound), its frames' moves printed beside the bond | — |
  | **A5** the bond check (§ 4.1) | `v.bonds`, `v.bond_images_ang`, `v.engine_axis_kinds`, `v.bond_zero_point_widths_ang`, `f.bond_stretches`, `m.bond_stretches(q)` | the bonds from the covalent radii × 1.2, no image in a molecule; the widths from CODATA; each frame's change, first-order part and exact straight-line stretch rebuilt from the geometry; the sentence where a stretch passes a width — on the torsion, and none on the C–O stretch; the width the same at 0 K, where the torsion's frames stay within it | O–H along the torsion and C–O along the stretch, the width's band and the outer frames of 3, 5 and 7 |
  | **A6** infrared and Raman strengths, and which modes are active ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.6, § 6.6) | the record's dipole changes, strengths and activities; `infrared_view`, `activity_classes`; the selection's `select(activity=)` | each strength's prefactor; the activity rule written out against both answers; the selection's modes the view's marks; the mirror's symmetry (note below) | both channels on a log scale, with the cuts at two shares |
  | **A7** the polarizability, and PySCF's Raman | `equilibrium.polarizability_ang3`; the activities $45a'^2 + 7\gamma'^2$; each mode's stored polarizability change, `polarizability_derivative_ang2_per_amu12` | $\alpha$ symmetric and positive, the mirror's two zeros; its invariants from its components and from its eigenvalues; no activity below zero; each activity Placzek's invariant of its stored tensor; the measured mean (CRC) printed with its ratio | — |
  | **A8** the probe ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 4; science § 5.6) | `m.probe` on every mode, its views, `p.at(temperature_k=)` | the probe nodes and weights against Gauss–Hermite; the marks, averages and shifts; `.at` against its closed form (note below) | the HOMO and LUMO at the nodes of the C–O stretch and the torsion, over the thermal density on a second axis |
  | **A9** other masses ([`science/normal-modes.md`](?doc=science/normal-modes.md) § 3.2a) | `v.with_masses`, three isotopologues, a frequency scale | the stored block diagonalised in numpy; the O–D estimate; the product rule; the ¹⁸O ratios; the activity step refused at other masses (note below) | the three isotopologues' modes; ¹³C's C–O stretch, its overlap and its change as stated and turned |
  | **A10** SIESTA's infrared from the charges | SIESTA's infrared from the charges along x, y and z, by Hirshfeld and Voronoi; the selection by it | the atom order; $\partial\boldsymbol\mu/\partial Q$ rebuilt from the charges; the marks; the modes told apart (note below) | the four modes along x, y, z and by Voronoi, on a log scale |
  | **A11** SIESTA's Raman at a laser ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2) | `raman_view(co2, excitation_nm=633)` at two shares, worked by hand on the stored spectra; the gap and the cuts lower; the selection by it | each push and its geometry; $R$ and the verdicts; $\alpha$ by hand; the gap and the cuts (note below) | the strengths at the laser and static, the cut, the band floor and the widest gap; where the polarizability comes from — the spectrum, and the polarizability up to each energy, static and at the laser |
  | **A12** the Raman step ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 1) | `RAMAN_STEPS`, `raman_step_q`, `raman_step_words`; the view's step | both rules on every mode; the view's pushes; an imaginary mode falling back; the refusals (note below) | $\delta Q/Q_{\mathrm{zp}}$ per mode under both rules |
  | **A13** the export ([`model/datafiles.md`](?doc=model/datafiles.md) § 5a; the run it is of, [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2) | `export` from the result file and from the stage's folder; `read_raman_data`; the command line | the three files, nothing written into the calculation; which run each export read; the refusals (note below) | — |
  | **A14** modes of one frequency ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.5; [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6) | `v.degenerate_sets`, a set turned, the set totals, `aligned_to` | the CO₂'s bends one set; a quarter turn; the pair's total; ¹⁸O; the ¹³C stretch aligned (note below) | — |

  *Notes to Part A* — each long row whole:

  - **A1** the vibrations, and where they came from — *What it shows, and the calls:* `vibration(run)` for both runs — `v.read_path`, `v.run`, `v.result_sha256`, `v.relaxation_calculation` and `v.relaxation_said` (none for the PySCF run, said; the relax call's settings for the SIESTA one); the data file by `read_spectra_data` and as labelled arrays (`xarray`); the mode count; `vibration` of the stage's folder and of the calculation's, and `v.said`, which run each was read as (§ 1, *Which paths it reads*); a mode's number, `v.mode(n)` ([`model/datafiles.md`](?doc=model/datafiles.md) § 2c). *What it checks:* each folder read as the run's own record — its run, its sha256, its frequencies — `v.said` the sentence naming that run, empty for the run's folder and the result file; a numpy integer taken as a mode's number, `2.0`, a truth value and a text refused by name, numpy's `2.0` in the same words as Python's (the same section); the sha256 against the result's bytes; the data file read as a vibration giving the same sha256, and read as data and as arrays the JSON's frequencies, eigenvectors and force constants exactly; the rank rule ([`science/normal-modes.md`](?doc=science/normal-modes.md) § 3.1) written in numpy against both runs' counts and their stated removed motions.
  - **A2** each mode's mechanics — *What it shows, and the calls:* $Q_{\mathrm{zp}}$, each atom's zero-point move and the largest, the shares of the motion (`m.motion_shares(by=...)`), Gaussian's reduced mass and force constant, `m.displacement(q)` and at a number of zero-point amplitudes, `m.coordinate(moves)`, `m.displaced(q)`, `v.displaced({k: q})`, the zero-point energy; `m.with_frequency`, `v.with_frequency_scale`, `v.frequency_scale`, `m.result_frequency_cm1`. *What it checks:* each against CODATA within $10^{-8}$ or the record's own numbers within one epsilon; a coordinate to moves and back; the geometry along one mode and several, $\mathbf R^0 + \sum_k q_k\mathbf L_k$; a mode at another frequency, its pattern kept and its $Q_{\mathrm{zp}}$ CODATA's there; every mode scaled, the unscaled kept, two scales compounding; the zero-point energy against the stored thermochemistry.
  - **A3** each mode at 300 K — *What it shows, and the calls:* `m.assign_state(states.thermal(temperature_k=300))`, the record's `m.thermal` row, `m.oscillator` (`Oscillator`); `states.thermal()` and `s.atom_rms_ang`; the torsion, the softest mode; the frames' two ways of counting (§ 5); the modes Part B moves, `v.mode_selection()` and its steps — `select_wavenumber`, `select_freq`, `pick`, `add`, `drop` — and `mode_numbers()`, the torsion left out of Part B's snapshots, the user's choice (2026-11-27). *What it checks:* $\sigma$ and $\bar n$ against CODATA (science § 2d.3), the stored row and the oscillator, and the temperature back from $\bar n$; an open start taking the record's temperature; the torsion warm against science § 2e.2's table, most of its motion on the hydroxyl H; its outer frames' H–C–O–H dihedral and O–H length printed — a hindered rotation, outside the harmonic picture (science § 7, item 1) — and the mode with one photon on it holding under the 1 eV mark; a selection's steps against the same steps on the list, a window in THz the same as in cm⁻¹ and said in THz, and an empty selection's `mode_numbers()` refused.
  - **A6** infrared and Raman strengths, and which modes are active ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.6, § 6.6) — *What it shows, and the calls:* the record's dipole changes, infrared strengths, activities and routes; `infrared_view(run, relative_threshold=)`, `activity_classes(modes, relative_threshold=)`; `v.mode_selection().select(activity="ir" | "raman", relative_threshold=)` on the stored strengths. *What it checks:* each infrared strength $42.2561\,\lvert d\boldsymbol\mu/dQ\rvert^2$, the prefactor CODATA's to its last figure; the view's vector the record's, the three axes' mean the average; the activity rule written out — the band floor, the cut, the verdicts, the widest gap and its word — against both answers at a ten-thousandth, a hundredth and a tenth, and against the stored classes; the selection's modes, by either channel, the modes the view and the stored strengths mark active at the same share, its words the cut's line; an `excitation_nm` given on the PySCF run said, not used, the modes the same; every mode symmetric or antisymmetric under the mirror, its dipole change in the plane or across it, within $10^{-4}$.
  - **A8** the probe ([`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 4; science § 5.6) — *What it shows, and the calls:* `m.probe` on every mode — the record's nodes, weights, energies, averages, shifts and marks; the views, `p.largest_move_ang` among them; `p.at(temperature_k=)`. *What it checks:* the nodes and weights against `scipy`'s Gauss–Hermite rule at the mode's own spread; the marks by their rule; the averages and shifts from the stored energies, and the views' blanks beside a mark by [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 4; the slope, coupling, Huang–Rhys factor, the even part's share, noise ratio and harmonicity from the stored energies; the largest move at the outer nodes by § 4's one formula; `.at` at the record's temperature giving the record's weights, at 77 and 600 K the closed form, the share beyond $\operatorname{erfc}(Q_+/\sigma'\sqrt2)$; the torsion `noise` on every orbital, by the mirror, its nodes past the O–H width.
  - **A9** other masses ([`science/normal-modes.md`](?doc=science/normal-modes.md) § 3.2a) — *What it shows, and the calls:* `v.with_masses({atom: amu})`, `masses_given_amu`, `mass_source`, `result_masses_amu`, `hessian_eh_per_bohr2`, `engine_axis_kinds`; with a frequency scale; a mass that is no number refused. *What it checks:* the stored block diagonalised in numpy — at the record's masses the stored modes, on both runs, and at CH₃OD's and CD₃OD's masses `with_masses`'s modes, by the reader's rule of two frequencies; the masses given stated, the result's own kept beside, no probe at other masses, an atom's own mass again changing nothing; the selection's activity step on CH₃OD refused, by number and wavenumber the way named; the O–D stretch against the two-body estimate $\tilde\nu_{\mathrm{OH}}\sqrt{\mu_{\mathrm{OH}}/\mu_{\mathrm{OD}}}$, within the share of the O–H stretch's motion on atoms other than O and H; a frequency scale and other masses compounding in either order; the C–H stretches moved by less than 0.5 cm⁻¹; the Teller–Redlich product rule within $10^{-3}$, the block's whole-body leak printed as the reason; CO₂ with both oxygens ¹⁸O every ratio $\sqrt{15.999/17.99916}$, the held carbon ¹³C changing nothing; a mass that is no number refused; every mode of the CO₂ (as stored and with both oxygens ¹⁸O), CH₃OD and CD₃OD stated by A4's rule, and with ¹³C on the methanol's carbon the C–O stretch stated the other way — matched by its overlap, each mode a unit vector in its own masses' metric, its C–O change per unit $Q$ turned by that overlap's sign to the result's.
  - **A10** SIESTA's infrared from the charges — *What it shows, and the calls:* `atom_index_map`; the data file's `partial_charges` group as labelled arrays; `m.eigenvector_canonical_per_amu12` beside the every-atom form; `infrared_view(co2, direction=, partition=)` along x, y and z, Hirshfeld's and Voronoi's; the view of the stage's folder; `w.mode_selection().select(activity="ir", direction=, partition=)`. *What it checks:* the stage folder's view the run's own, which run first in its `said`; your atom order against SIESTA's, the held atoms first in SIESTA's; the view's $\partial\boldsymbol\mu/\partial Q$ and $\partial q/\partial Q$ rebuilt from the charges at each push, for both partitions, within one epsilon; each strength $3\times42.2561\,(\hat{\mathbf e}\cdot\partial\boldsymbol\mu/\partial Q)^2$; the marks by A6's rule; the modes told apart by their patterns — the bends, the antisymmetric stretch (one C–O shortens as the other lengthens), the symmetric (both lengthen) — along z only the antisymmetric stretch active, across it the bends, their sum the same along x and y; the symmetric stretch at $\eta^2$ of the band within 10 %, $\eta$ the two stretches' mixing; the two partitions printed; the selection along z the view's active modes along z, an `excitation_nm` given with it said, not used.
  - **A11** SIESTA's Raman at a laser ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2) — *What it shows, and the calls:* `read_optical_data`; `raman_view(co2, excitation_nm=633)`, at a ten-thousandth and a millionth; `w.mode_selection().select(activity="raman", excitation_nm=633)`, and without a laser; the view of the stage's folder, and a laser of −5 nm asked of it; the static strength and the strength at the laser, one formula with two weights, by hand on the stored spectra, with what each weight gives a gold pair at the Fermi level ([`science/vibrational-optical-response.md`](?doc=science/vibrational-optical-response.md) § 3.2a); the relaxed geometry's HOMO–LUMO gap, and the same view on the spectra cut at 0.45, 0.50 and 0.55 of the cutoff (`raman_stages`, § 3.1a there). *What it checks:* the stage folder's view the run's own, which run first in its `said`, and the laser refused with that run named first; each optical call's push the view's and its geometry $\mathbf R^0 \pm \delta Q\,\mathbf L$ in your atom order; the photon's energy against CODATA; $R$ the real part's change squared plus the imaginary part's; the cut a share of the strongest and the verdicts by A6's rule at both shares; the one band the symmetric stretch, the antisymmetric at $\eta^2$ within 10 %; no mode active in both channels; the two files it was read from by their sha256; the polarizability static and at the laser, and each mode's change, by hand within rounding of the view's; nothing absorbing up to twice the laser's energy, the imaginary part zero, and the laser's polarizability over the static between 1 and $\omega'^2/(\omega'^2-\omega_L^2)$ at the lowest energy that absorbs; the gap within three widths of the spectrum's first transition, every cut above it and twice the laser's energy, and each active mode's move by hand the door's; the selection's modes the view's active ones at the same laser and share, and with no `excitation_nm` refused, saying a SIESTA Raman needs the laser.
  - **A12** the Raman step ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 1) — *What it shows, and the calls:* `RAMAN_STEPS`, `raman_step_q`, `raman_step_words`; the view's `step`, `step_words`, `dq_amu12_ang`, `largest_move_ang`. *What it checks:* on every mode of both runs the force-constant step $\delta/\max_A\lvert\mathbf L_A\rvert$ and half the zero-point amplitude, and $\delta Q_{\mathrm{fc}}/Q_{\mathrm{zp}} = \delta/u_{\mathrm{zp}}$, $u_{\mathrm{zp}}$ the mode's largest zero-point atom move (`m.largest_zero_point_move_ang`); the view's pushes its run's rule's, each moving its most-moving atom $\delta Q\,\max_A\lvert\mathbf L_A\rvert$ — half its zero-point move under the run's default; an imaginary mode falling back, named, on a made-up case; a rule that is neither, and the zero-point rule with no fraction, refused by both calls in one wording.
  - **A13** the export ([`model/datafiles.md`](?doc=model/datafiles.md) § 5a; the run it is of, [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2) — *What it shows, and the calls:* `export(calculation, to, *, fmt="netcdf", **asks)` from the result file and from the stage's folder, `said`, `read_raman_data`; which run, in words — the run the path names: a path inside a run that run, a stage's folder its newest, a run with no result refused; `read_steps`' refusal on the carried runs; the command line, as typed. *What it checks:* the three files, nothing written into the calculation, the data files copied as written; `said` a sentence for the steps it holds without; the `.raman.nc` read back equal to the view composed now; from the stage's folder at a millionth, both stretches active in the file; both exports `run-0`'s — its data file as written, its result and optical file cited by sha256 — the one from the stage's folder saying which run it read (*read CO2/01_freq/run-0, the stage's newest run*), the one from the result file saying none — the carried CO₂'s stage having run once, so the result file and the stage's folder name one run (two runs told apart: `tests/test_a_scripts_export.py`); a misspelled ask, another kind's ask and a laser for the PySCF methanol refused by name, nothing written.
  - **A14** modes of one frequency ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.5; [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6) — *What it shows, and the calls:* `v.degenerate_sets`, `DegenerateSet`, `m.degenerate_partners`, the result's `degenerate_sets` and the data file's `/modes/degenerate_sets`; `w.with_set_turned(modes, rotation)`, `mode_coefficients`; `infrared_view(...).degenerate_set_totals`, `postprocess.degenerate_set_totals`; `methanol_13c.aligned_to(v)`, `alignment` (`overlap`, `overlap_with_set`). *What it checks:* the methanol no set, the CO₂'s bends one (modes 1 and 2) in the result, its data file and the partners; a quarter turn about the axis, built by hand, carrying one bend wholly onto the other and each stretch onto itself; the pair turned toward x, the first combination carrying the pair's whole dipole change along x and the second none, both at the set's frequency, a stretch untouched; the pair's total along x the members' sum; one ¹⁸O keeping the pair a set; the ¹³C methanol's C–O stretch aligned from its mode 3, turned over, its overlap A9's and its set's its own, its C–O change the result's sign.

  **Part B — frames from the modes**, every snapshot set moving the stiff
  modes A3 chose, one photon on A4's stretch, against **a model response,
  said as a model**: $X(Q) = e^{\sum_k a_kQ_k}$ over the modes the snapshots
  move, each $a_k = c_k/\sigma_k$ of a chosen $c_k$ — 0.6 on the C–O stretch,
  its sign the one that makes $X$ fall as the C–O bond lengthens,
  $\pm 0.15$ on every other. The 0.6 is a model's:
  [`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
  § 4.3's example of a strongly lopsided response, $a\sigma = 0.6$ for a
  contact bond, put on the stretch the photon excites — not methanol's
  tunnelling; read as a decay with the C–O length,
  $2\kappa = a/\lvert dR_{\mathrm{CO}}/dQ\rvert$, which the notebook prints,
  a model's number. Its average over every state is a closed form (science
  § 2b.5: a thermal mode's $e^{a^2\sigma^2/2}$; its $n$-quanta row summed
  over a list's chances, § 2e.1, $\sum_n p_n\,e^{\lambda^2/2}L_n(-\lambda^2)$,
  $\lambda = aQ_{\mathrm{zp}}$; the molecule's the product of each mode's
  own):

  | section | what it shows, and the calls | what it checks | its figure |
  |---|---|---|---|
  | **B1** the model response | the closed forms, from lists built with numpy by science § 2e.2's rules | Mehler's sum: the thermal list's form the bell curve's, within one epsilon; the stretch's $c$ signed against A4's $s_{\mathrm{CO}}$, so $X$ falls as the C–O bond lengthens | — |
  | **B2** each mode's draws against its state's density | `d.draw(N, seed=)`, `sampling.normal_stream` — the C–O stretch thermal and with two quanta | each draw where its distribution function reaches its normal number's (science § 2d.5); the mean square and the fourth moment science § 2b.3's | the draws over the density |
  | **B3** two kinds of quanta, and one photon on the C–O stretch | `states.level(1)`, `states.thermal(mean_quanta=1)`, `.quantum_level_up()`, `.quantum_level_down()` | two distributions, two Gauss rules (science § 2b.4's $0, \pm\sqrt5\,Q_{\mathrm{zp}}$ at 0.4, 0.3, 0.3; the bell curve's $0, \pm3\,Q_{\mathrm{zp}}$ at $\tfrac23, \tfrac16, \tfrac16$); the photon's mean $2\bar n + 1$ and its share in level 1 $1/(\bar n + 1)^2$; the events' lists against science § 2e.2's rules | the densities and rules; the events' lists |
  | **B4** one snapshot's displacement map, every atom's covariance, and the bond check on snapshots | one snapshot's displacement map, every atom's covariance, the bond check on 4000 snapshots | the covariance against science § 2d.3; each straight-line stretch rebuilt; the share beyond a width (note below) | the map seen across the C–O bond and along it, the mirror plane edge-on, every atom labelled; the covariance; each snapshot's largest stretch in widths |
  | **B5** the average against its closed form as $N$ grows | `motion.assign_state(k_s, thermal_at_300_k.quantum_level_up())` — `k_s` the C–O stretch's number, A4's — and `snaps.standard_error`; `motion.assign_state` over a list; `motion.mode_table` printed, `.rows`, `.to_dataframe()` | the stretch's column the photon's own draws; the average within five of the error known before the draw at every $N$; the stated error its pair means'; a list's modes each in the state on its own; the table's rows each mode's state, its print and frame the same rows | the average and its error by $N$, a small set's own error said to understate a long-tailed response's |
  | **B6** a mirrored pair's cancellation, and `parts` | `sample(..., mirrored_pairs=True)` — `antithetic=` the same choice under its statistics name — and `snaps.parts` | an odd response cancelling exactly; $X(Q)X(-Q) = 1$; the two parts' variances against science § 5.5's; the two names giving one set, both given refused | the pairs; the parts |
  | **B7** a set against its variation in one mode | one seed, the stretch set apart | every other mode's column identical; the difference against the closed forms', its error smaller than two seeds give | one seed against two |
  | **B8** more frames later | `snaps.more_snapshots(N)`, `write_frame_set`, `sampling.pair_means`, `sampling.mean_with_error` | the same seed drawn further; two sets written, read back and put end to end with their stored weights (§ 7's worked lines) the one set's of both; each writer's words carrying its set's provenance, and its bond line where a snapshot passes a width | the running average across the two sets |
  | **B9** a set written and read back; sets at other masses and a frequency scale; a set of one's own | `read_frame_set`; sets at other masses and a frequency scale; a set of one's own (§ 3.4) | the set as written, within $10^{-6}$ Å; the masses' and the scale's rows read back on their modes (note below) | the file's own geometries frame by frame |
  | **B10** a mode's own set, two states, each by its own rule, against one re-weighted | `d.frames(5)`, `weights_at(q, written=)`, `weights_for_set`, `outermost_move`, `d.outermost_move`; `outermost_move` of the stage's folder | each set's moments to degree 9 within one epsilon and its average within the rule's remainder; the re-weighting's share beyond said, and worse than the photon's own set; the outermost move by § 4's one formula before any set is written, both calls, an open start the record's temperature; a folder that is not a run's own refused by name, naming the run's folder to give (§ 1) | the two states' densities, each set's weights and the re-weighted ones |

  *Notes to Part B* — each long row whole:

  - **B4** one snapshot's displacement map, every atom's covariance, and the bond check on snapshots — *What it shows, and the calls:* `v.motion(thermal_at_300_k, modes=stiff).sample(4000, seed=, antithetic=False)`, `snaps.bond_stretches`. *What it checks:* each atom's covariance against science § 2d.3's, element by element; each snapshot's straight-line stretch rebuilt from its geometry less every mode's first-order part; the set's line its farthest snapshot (§ 3.3), its sentence counting frames from 1 where the arrays count from 0; the share beyond a width, the farthest and the median printed, each set labelled — the independent snapshots, and the mirrored pairs at 64, 512 and 4000, each beginning with the smaller's snapshots, its farthest at least as far.
  - **B9** a set written and read back; sets at other masses and a frequency scale; a set of one's own — *What it shows, and the calls:* `read_frame_set`, `rows`, `written_positions_ang`; `read_structure(...).get_channel("mass_amu")`; a set from `v.with_frequency_scale`; the writer's second form, `write_frame_set(path, positions, weights, vibration=, rows=, frame_rows=)`, on a grid of `v.displaced` geometries (§ 3.4). *What it checks:* the set as written — frames, weights, rows, geometries within $10^{-6}$ Å; CH₃OD's O–D stretch's own set, its `mass_amu` channel and `mass_source` row, read back on the mode at its masses; CH₃OD's snapshots read back on their motion at them; a scaled set's `frequency_scale` row, read back on the scaled mode; the grid read back as a `FrameSet`, its weights as given and its geometries within $10^{-6}$ Å.

  *What the checks establish*, after Part B, says what the checks show
  together; what each section checks is these two tables.

**Its test**, `tests/test_vibration_frames_notebook_e2e.py` (the carried
runs in the test suite: [`process/testing.md`](?doc=process/testing.md) § 6,
*The carried runs*), runs **every notebook molbuilder ships**, each named
here:

- this one;
- transport's by hand, with no run of the person's named, its last cells
  skipped
  ([`engines/transport-physics.md`](?doc=engines/transport-physics.md)
  § 2.11, *The notebook*);
- the snapshot template (§ 6.2), as shipped — every cell saying what to
  fill in, nothing written — and filled as a person fills it, on a copy of
  the carried methanol: each motion of its section 2 built, one set drawn,
  written and read back. Filled, it runs once, in a tree of its own: a
  second run meets the set the first wrote, a pair already at the path,
  which the writer refuses (§ 6.2, section 4);
- each one's marimo form
  ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.5):
  marimo's converter's making of the notebook, every code cell of it as
  written, no function a later cell calls reading a `_` name of its cell,
  every link between its parts reaching an anchor, run to its end in
  marimo's kernel, as its editor runs it.

Each notebook — the filled template aside, run once — is run as a person
opens it: written into a projects tree of the test's own as installation
writes them (`projects.write_examples`), each run from its folder there by
`nbclient` on `molbuilder-jupyternb`'s own Python named by its path
(`nbclient` and `nbformat` declared in that env's recipe,
[`ops/installation.md`](?doc=ops/installation.md) § 3), its kernel's
environment `jupyter.notebook_environment`'s on a base cleared of
molbuilder's settings — its saved outputs cleared first, *Run All* twice in
one kernel, every code cell run with no error, every cell that draws (tagged
`plot`) drawing its figure, the notebook's own asserts the checks, and the
tree holding afterwards exactly the examples written, as written. Its saved
outputs are not compared: they hold the last digits of the numpy the tool ran
it on, which an upgrade of that env changes with nothing wrong.

### 6.2 The snapshot template

`vibration-snapshots.ipynb` — **molbuilder's own, shipped with it** beside
the example (§ 6.1) in `molbuilder/data/examples/`, and written to the
projects tree's `notebooks/examples/` by the same door
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.5)
*(the person, 2026-12-29: "yes, add the template notebook to the plan")* — is
the short one a person fills in: the snapshots of **their own** vibration,
written into their project. It holds § 3's pieces and nothing else; the
tutorial, the theory and the checks stay the example's, which it points to.
It is shipped with no outputs: it has no run of its own to show, and
`tools/make_example_runs.py` leaves it unrun, its marimo form still written
(§ 6.1).

**Its sections**, each a few lines of § 3's calls in their order — which
modes, their state, then the modes given a state of their own — the numbers
in them the person's to change *(the person, 2026-12-29: "select a single
mode, select multiple mode, each can assign the quantum number, select
thermal mixture of all, select thermal mixture then exclude selected mode
and allow setting those mode to specific quantum number or just exclude
them")*:

1. **Your run** — `RUN`, the vibration run's folder, named by its place
   in the tree (`structure_dir("<project>", "spectrum", "<calculation>") /
   "01_freq" / "run-<n>"`, the same in Jupyter and marimo), or another
   folder of its calculation, read as the run it names (§ 1, *Which paths it
   reads*); `PROJECT`, the project a set is written into. The
   vibration read (`v = vibration(RUN)`, `v.said`) and its modes: number,
   frequency, and each channel's mark.
2. **The motions**, one cell each, a statement for each decision (§ 3.1),
   each motion by a name of its own, the cell ending with its table
   (`mode_table`, § 3.1) — every mode, whether it moves, and its state. A
   motion keeps a plain name though no cell but `MOTION`'s may read it as
   shipped: each is offered to `MOTION` (section 3), which a person changes
   to read it
   ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.5);
   a name only its own cell reads starts with `_`:

   ```python
   # One mode, in its level: no other mode moves.
   one_mode = v.motion(states.level(2), modes=[3])                # mode 3: two quanta exactly

   # Several modes, each in its own level: no other mode moves.
   several_modes = v.motion(states.level(1), modes=[3])           # mode 3: one quantum exactly
   # Mode 9 added: two quanta exactly.
   several_modes = several_modes.assign_state(9, states.level(2))

   # Every mode thermal.
   all_thermal = v.motion(states.thermal(temperature_k=300.0))

   # Every mode thermal, classical: no zero-point motion.
   all_classical = v.motion(states.classical_thermal(temperature_k=300.0))

   # Every mode thermal but those left out, which stay at the relaxed geometry.
   _moving = v.mode_selection()                                   # every real mode
   _moving = _moving.drop([1, 12])                                # modes 1 and 12 out
   thermal_left_out = v.motion(states.thermal(temperature_k=300.0), modes=_moving)

   # Every mode thermal but those set apart, each in its own level.
   thermal_set_apart = v.motion(states.thermal(temperature_k=300.0))
   # Mode 3: one quantum exactly.
   thermal_set_apart = thermal_set_apart.assign_state(3, states.level(1))
   _stretches = v.mode_selection().select_wavenumber(low_cm1=2900.0, high_cm1=3200.0)
   # Each mode in the window: one quantum exactly.
   thermal_set_apart = thermal_set_apart.assign_state(_stretches, states.level(1))
   ```

   The numbers are the person's to change; the modes are named by number,
   or chosen by the selection's steps — `select_wavenumber`, `select_freq`,
   `pick`, `add`, `drop`, `select` (§ 3.1). What each call means is § 2's
   (*A level, or a quantum level up?*) and § 3.1's.
3. **What a set would do** — `MOTION`, the motion chosen of those above by
   its name (`MOTION = thermal_set_apart`);
   `N`, `SEED` and `MIRRORED_PAIRS` (§ 3.3: the seed required, the pairs the
   person's explicit choice); `snaps = MOTION.sample(N, seed=SEED,
   mirrored_pairs=MIRRORED_PAIRS)` and what it says — its largest single-atom
   move, the mode moving it most, and the bond check (`snaps.said`) — the
   person's to read against the molecule, never refused.
4. **The set written** — `NAME`; `write_frame_set(topic_dir(PROJECT,
   "structure") / f"{NAME}.xyz", snaps)` by the one writer (§ 5), its own
   sentences (`Written.said`), and read back (`read_frame_set`). A pair
   already at the path is the writer's refusal, in its words.

**Until `RUN` names a vibration** each cell says what to fill in and does
nothing, and so do the cells that draw until `MOTION`, `SEED` and
`MIRRORED_PAIRS` are given, so *Run All* finishes anywhere — as transport's notebook does
([`engines/transport-physics.md`](?doc=engines/transport-physics.md)
§ 2.11). A setting the toolkit refuses is refused in its words, where it is
asked. Its kernel is `molbuilder-jupyternb`, and it imports from
`molbuilder.postprocess` alone.

**Its test** is § 6.1's, which runs it as shipped and, once, filled
(§ 6.1, *Its test*).

---

## 7. What it does not do — and the analyses of a set's results

It runs no calculation and averages none: the result of a calculation over
the frames, and its average at the frames' weights, are that calculation's
([`engines/transport-results.md`](?doc=engines/transport-results.md) § 5). These
analyses of those results are the toolkit's:

```mermaid
flowchart TD
    SET["a frame set written (§ 5)"] --> CALC["a calculation over its frames<br/>transport: one result per frame"]
    CALC --> DF["its data file: one value per frame,<br/>frame 0 first, each frame's weight"]
    DF --> FR["postprocess.frame_rows(data_file)<br/>the set's rows"]
    FR --> WS["postprocess.weights_for_set(rows, chain)<br/>a mode's own set: weights for another state"]
    WS --> AV["frame_average.averaged_at(data_file, weights)<br/>transport's average at those weights"]
    WS -.-> RA["postprocess.reaveraged(path, chain)<br/>the two calls joined"]
    AV -.-> RA
    DF --> SE["snaps.standard_error(values)<br/>a snapshot set's average and its error"]
    DF --> PA["snaps.parts(values)<br/>a paired set's even and odd parts"]
    SE --> SM["sampling: mean_with_error,<br/>pair_means, even_odd_parts"]
    PA --> SM
```

**The weights for another motion — a mode's own set.** The same frames'
results averaged for another state — another temperature, $n$ quanta, a
photon on the warm mode: the weights from each frame's coordinate and the
state, assigned to the mode
([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 5.4):

`d.weights_at(q_amu12_ang, *, written=None)` answers the one weights
result, `dist.PointWeights` — `weights`, `exact_to_degree`, `own`, `beyond`,
`below_zero`, `said`; `written` the frames' own weights, where they have
them. The C–O stretch's five frames for 300 K, re-weighted to 600 K:

```python
>>> f5 = v.mode(3).assign_state(thermal_at_300_k).frames(5)
>>> pw = v.mode(3).assign_state(states.thermal(temperature_k=600.0)).weights_at(f5.q_amu12_ang[:, 0])
>>> pw.weights                                    # each frame's weight for 600 K, summing to 1
array([0.5   , 0.2326, 0.2326, 0.0175, 0.0175])
>>> pw.exact_to_degree, pw.own, pw.below_zero     # m - 1 = 4 at least, one more for symmetric frames
(5, False, ())
>>> round(pw.beyond, 5)                           # the share of 600 K's motion beyond the outermost frames
0.00745
>>> for line in pw.said: print(line)
0.745 % of the state's motion lies beyond the outermost frames (q from -0.3542 to +0.3542 amu½·Å), averaged by values the frames never computed
```

- `weights` — each frame's weight for that state, summing to 1;
- `beyond` — the share of the state's motion beyond the outermost frames,
  both sides;
- `exact_to_degree` — the degree to which the weights reproduce the
  state's averages of $1, Q, Q^2, \dots$, each average checked within the
  one epsilon science § 2e.6 gives and derives. This is the one statement
  of the three degrees; § 4 and § 9.1 point here:
  - at least $m - 1$: the $m$ averages the weights are solved for;
  - one more for an odd number of symmetric frames and a symmetric state:
    for odd $m$ the state's average of $Q^m$ is zero, and so is the
    frames' when they are symmetric;
  - $2m - 1$ where the $m$ frames are the state's own Gauss rule (§ 4;
    science § 5.1);
- `said` — said with the weights, never refused:
  - **frames placed for the state asked** — its own Gauss rule, or frames
    whose weights for this state are the weights they were written with
    (`weights_at(q, written=…)`, which `weights_for_set` passes from a
    set's rows; an even rule's set with its prepended frame 0 at weight 0
    among them) — are not said to reach short or to be blind: a set
    re-weighted to its own state is the rule it was written with;
  - **frames placed for another motion** — counted on every frame, so
    frames whose weights happen to fall on a shorter rule of this state (a
    frame at weight 0) still are — are said with the share of the state
    beyond the outermost frames, and, for three frames, which carry only
    the curvature, that the re-averaged number is blind to the state's
    shape; one or two frames are said to be exact only to their degree
    ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
    § 5.4, items 1 and 2);
  - **any frames** — a weight below zero, past rounding, the frame named
    from 1 (*frame 1 of 7's weight is −1.005*; § 5, *Two ways of
    counting*). A weight within the one epsilon of zero (science § 2e.6),
    as an even rule's prepended frame 0 comes out, is no weight below zero
    — a response not smooth over the motion (a level crossing $E_F$) is
    said by no rule: the frames' own values show it (science § 5.4, item
    4).

Two frames at one position are refused by name — no weights separate them.

**The weights of a set's rows for a state** —
`vibration_frames.weights_for_set(rows, chain_or_distribution)`, handed on
by `postprocess` as `postprocess.weights_for_set`:

- **`rows`** — the frame set's rows, a `frameset.FrameRows`: as
  `postprocess.frame_rows` reads them from a calculation's data file
  ([`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md)
  § 3.2), or as a set read back carries them (`read_frame_set(path).rows`,
  § 5). `frame_rows` the function and the writer's `frame_rows=` keyword
  are one name for one thing, the rows each frame states: the function's
  answer holds them in `.frames`, one list of `{name, value, unit, note}`
  per frame, beside the structure's own — the shape the keyword takes, as
  `Structure.with_frames(…, frame_rows=)` does;
- **what it does** — the chain or distribution placed on the oscillator of
  the set's mode, at its `frequency_cm1` and in its
  `zero_point_amplitude_amu12_ang` (§ 2's assignment without the molecule: the
  rows state the mode); each frame's coordinate read from the rows, frame
  0's included; the weights by the distribution's own `weights_at`, given
  the set's written weights, said as `d.weights_at` says them;
- **said first**, where the set decides it — an open start takes the set's
  own `temperature_k` row, named: *the set's temperature, 300 K (its
  temperature_k row), taken for thermal at 300 K (0.00495 mean quanta)*.
  Each row the weights read is taken in the unit its name carries
  ([`model/structure.md`](?doc=model/structure.md) § 2.2d: a row is made
  so);
- **refused by name** — what is no frame set's rows (a path, say — naming
  what it was given by its type, and the two ways a script has rows:
  `postprocess.frame_rows(data_file)` and `read_frame_set(path).rows`); no
  rows — one structure; rows whose weights break the
  rule ([`model/structure.md`](?doc=model/structure.md) § 2.2f), naming
  them; a snapshot set, its frames having no single mode's coordinate and
  its weights equal; a set stating no mode's frequency and zero-point
  amplitude, or a frame stating no coordinate; an open start, of a set that
  states no temperature, naming the temperature to give. What kind a set
  is — a snapshot set or a mode's own — is the reader's one rule (§ 5),
  asked here too.

§ 5's C–O stretch set, read back, re-weighted to 600 K and at its own
temperature:

```python
>>> from molbuilder.postprocess import weights_for_set
>>> hot = weights_for_set(back.rows, states.thermal(temperature_k=600.0))
>>> hot.weights, hot.exact_to_degree
(array([0.6201, 0.1899, 0.1899]), 3)
>>> for line in hot.said: print(line)
10.5 % of the state's motion lies beyond the outermost frames (q from -0.2147 to +0.2147 amu½·Å), averaged by values the frames never computed
three frames carry only the curvature: up to it every state of one spread agrees, so the re-averaged number is blind to the state's shape
>>> own = weights_for_set(back.rows, states.thermal())      # an open start: the set's temperature
>>> own.weights, own.own
(array([0.6667, 0.1667, 0.1667]), True)
>>> own.said
("the set's temperature, 300 K (its temperature_k row), taken for thermal at 300 K (0.00495 mean quanta)",)
```

**`postprocess.reaveraged(path, chain_or_distribution)` joins two calls
and adds nothing**: those weights, and transport's own averaging of a data
file's frames at weights given, `frame_average.averaged_at(data_file,
weights)` ([`engines/transport-results.md`](?doc=engines/transport-results.md) § 5),
each voltage by its own rule. It answers with `averaged_at`'s keys:
`weights` the `PointWeights`; `said` the weights' words, then the
average's; and `assumptions` — transport's own, then the set's
`assumptions` row, named for the motion it was made for, not the one asked
(*the set's own, for the state it was written for: …*, science § 7, never
dropped); nothing for a set that states none. It needs a transport
calculation's data file over the set, which the carried runs hold none of.

**A snapshot set is not re-weighted** for another motion: the weights for
another distribution of independent draws are likelihood ratios, and the
frames needed grow by their mean square, with every mode whose state
changes ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 5.5, the derivation). Another motion is another set.

**The error of a snapshot set's average**, by the rule of
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 5.5, from values one per frame, frame 0 first — a calculation's data
file's values whole (§ 3.3's rule) — any trailing axes, a T(E) per frame
giving its error per energy. A property any frame gives stands in for a
calculation's result here: § 3.3's 64 paired snapshots' C–O length, frame
0's included:

```python
>>> co = np.linalg.norm(snaps.positions_ang[:, 1] - snaps.positions_ang[:, 0], axis=1)
>>> co.shape, round(float(co[0]), 4)                # one value per frame, frame 0 the relaxed 1.4070 Å
((65,), 1.407)
>>> est = snaps.standard_error(co)
>>> round(float(est.value), 5), round(float(est.error), 6), est.n
(1.40736, 6e-05, 64)
>>> parts = snaps.parts(co)                         # the C–O length is mostly odd in Q: the pairs cancel it
>>> round(float(parts.even), 5), round(float(parts.odd), 5)
(0.00034, 0.0769)
```

- `snaps.standard_error(values)` → `Estimate(value, error, n)`: the average
  at the weights the set stores (`snaps.weights`: written, or as drawn),
  its error and the snapshots counted — for independent frames from the
  frames, for pairs from the pair means, each pair its two frames' weight;
  frame 0, at weight 0, adds nothing. A value missing (NaN, a frame whose
  calculation did not finish) drops that frame — with pairs, its pair — the
  rest's weights scaled back to sum 1, and says both (`Estimate.said`);
  none left, or one, is said, its error NaN;
- `snaps.parts(values)` → `Parts(even, odd, said)`: two spreads, in the
  values' own unit — `even` the spread of the pair means, `odd` the spread
  of the pairs' half-differences; a small `even` beside a large `odd` means
  the pairs cancelled most of the scatter, as for the C–O length above. A
  pair with a value missing is dropped and said; a set drawn without pairs
  is refused by name;
- the arithmetic itself is `sampling`'s — `mean_with_error`,
  `pair_means`, `even_odd_parts` — which a person's own arrays take
  directly with their weights — a data file's `weight` beside `frame`, the
  set's own — one value per snapshot in the order drawn, frame 0 left out
  (`sampling`, § 9.1 module 4, groups mirrored pairs two by two and refuses
  an odd count). Two sets of one motion — the seed drawn further,
  `more_snapshots` — put end to end keep their pairs, each set an even count, each
  set's weights scaled by its share of the whole — $N_a/(N_a+N_b)$ and
  $N_b/(N_a+N_b)$ for two sets drawn alike, as every weight is its maker's
  to state (science § 5.5):

  ```python
  import numpy as np
  import xarray as xr
  from molbuilder.postprocess import sampling
  s1 = xr.load_dataset("set1.transport.nc", group="summary")   # the transport data file over set 1
  s2 = xr.load_dataset("set2.transport.nc", group="summary")   # and over set 2
  g1 = s1.conductance_g0.sel(bias_v=0.0).values   # set 1: frame 0, then its 64 snapshots
  g2 = s2.conductance_g0.sel(bias_v=0.0).values   # set 2, the seed drawn further: frame 0, then 64
  w1, w2 = s1.weight.values, s2.weight.values     # each set's stored weights: 0, then 1/64 each
  both = np.concatenate([g1[1:], g2[1:]])         # frame 0 of each left out: 128 values, 64 pairs
  w = np.concatenate([w1[1:], w2[1:]]) / 2        # each set half the whole: 1/128 each
  pairs = sampling.pair_means(both, w)            # (both[0]+both[1])/2, …: 64 means, each pair's weight
  value, error = sampling.mean_with_error(*pairs) # the average and its error, from the pairs
  even, odd = sampling.even_odd_parts(both, w)    # the pair means' spread, the half-differences' spread
  ```

- `read_frame_set(path)` (§ 5) gives the `Snapshots` of a set
  written before, so a calculation's results pair with it by the file.

---

## 8. How it is validated

The science's expectations — every closed form a test takes, the
displacement covariance and each state's average of $e^{aQ}$ among them —
are
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2b.5's, never molbuilder's own output. The tests that hold the toolkit to
them, file by file:

- `tests/test_oscillator_states.py` — the generic tools of § 9.1: each
  chain's list, the events' means, the cut, the routes against each other
  and against the science's closed forms, the draws, the refusals and the
  words, the search from deliberately wrong starts, the precision, the
  statistics of snapshots, a distribution in another unit, the records of a
  distribution and of a chain; and the rules every door shares:
  - the one door of a number (`units.finite_number`): one finite real,
    Python's or numpy's, its float, anything else `None`, never raising
    (`test_the_one_door_of_a_number`, which holds what is none: a truth
    value, a text, NaN, an infinity, …); every door that reads a number —
    a temperature, a thermal or classical start's, a mean, a frequency, …
    — asking that door, a finite real taken and one value that is none
    refused by name in the door's own words
    (`test_a_number_is_one_finite_real_never_a_truth_value_or_a_text`);
  - the weights' sum to 1 within one tolerance, `sampling`'s, at both doors
    — the statistics and the container (`frameset`), which imports it: half
    the tolerance over taken by both, twice over or under refused by both
    (`test_the_weights_sum_to_1_within_one_tolerance_at_both_doors`);
  - an $m$-point Gauss rule exact to degree $2m - 1$ and not beyond, the one
    statement of it and its reverse (`distribution.rule_degree`,
    `rule_nodes`), a count that is no whole number refused
    (`test_a_rule_of_m_points_is_exact_to_degree_2m_minus_1`);
  - a bell curve of spread 0 a point at 0 at every chance, its ends too
    (`test_a_point_at_rest_sits_at_zero_at_every_chance`);
  - points no weights can separate — none, two at one position — refused
    by the one check, in its caller's words
    (`test_points_no_weights_separate_are_refused_in_the_callers_words`);
- `tests/test_vibration_mechanics.py` — § 2's assignment (an open start's
  temperature and its words, a distribution given, the refusals; the assigned
  distribution the generic one in $Q$, its moments against the closed
  forms, its frames and its draws on the mode's own stream); `weights_at`;
  the motion (its background assigned to every mode, a mode set apart and the
  temperature it takes) and its snapshots, the modes chosen in steps, a
  held atom still in every snapshot, beside the modes' own rows; how a
  refusal quotes what it was given (`units.given_words`, § 9.1): a numpy
  number as the plain number it holds, an array as its list, past 1000
  items by its ends, a long double as its number, a class as Python
  writes it — at a count, a temperature, a frequency, a scale, a width, a
  mass, a share, a coordinate, a rotation, a window's ends, a chain's
  oscillator, a record typed by hand
  (`test_a_numpy_value_refused_is_said_as_the_plain_number`);
- `tests/test_vibration_frames.py`:
  - the vocabulary's unit rule; a set that records no state;
  - `weights_for_set` — a set's own state its own rule; an even rule's set
    at its own state saying nothing of another
    (`test_an_even_rules_set_at_its_own_state_says_nothing_of_another`);
    the state named; the set's temperature taken and said;
  - the writer and the reader for each recipe's kind of set — a mode's own
    set in each state, a scaled one, snapshots with modes set apart,
    classical, scaled, of some modes, of modes chosen in steps — written
    with its rows and read back as written; a mode's own set's weights from
    its rows its state's own; a snapshot set's motion whole (its words, the
    modes set apart, the steps that chose its modes, drawn again the same);
  - a mode set's derived rows against science § 2b.3's closed forms; a
    person's frames and a person's set in the vocabulary's names; the
    refusals and what is said; the outermost move the written row's, and
    its call by a mode's number — a folder that is not a run's own refused
    there, its answer a bare number
    (`test_the_outermost_move_refuses_a_folder_that_is_not_a_runs_own`);
  - what a set records of the state it was assigned from, and its reading back
    — a mode's set of one photon on a warm mode, a person's list, a
    snapshot set with a photon mode set apart drawn again bit for bit, a
    set that records no state read without it, a person's own
    distribution class refused;
  - the command line's and the page's choice as one chain, and their
    readout for each choice against the closed forms, its outermost move's
    sentence for each frame count; sets at other masses (below);
  - which run a folder names (§ 1), on the carried CO₂: its run's folder,
    a call's folder in it, its stage's and its calculation's, each read as
    the run and said by `vibration`, the views and the frame-set door
    (`test_a_folder_of_a_vibration_calculation_is_read_as_the_run_it_names`);
    a stage whose newest run holds no result refused by every road to it,
    naming the run and its state
    (`test_a_run_that_holds_no_result_is_refused_naming_it_and_its_state`);
  - frame 0's relaxation record on the carried SIESTA CO₂ (§ 1): its relax
    call's deck, named by its place in the tree and said in words
    (`test_a_siesta_runs_relaxation_record_is_its_relaxation_calls_deck`);
  - a re-weighted snapshot set analysed at the weights its file stores, by
    § 9.1's closed form
    (`test_a_snapshot_sets_analyses_take_the_weights_it_stores`); a set
    whose run's result is no longer the one it was written from, read
    without its vibration and said (§ 5), and a snapshot set written again
    keeping its `rng` row, are seen by no test;
- `tests/test_row_units.py` — a row's unit in one place;
- `tests/spectra/test_what_a_temperature_means.py` — the readout at a
  temperature, the science's § 5 table;
- `tests/spectra/test_blueprint.py` — the command line's and the page's
  refusals before a run is read;
- `tests/test_vibration_mechanics_e2e.py` — a real run's folder read as its
  vibration, the result's sha256 from either file, a set's provenance and
  relaxation record, the set reopening its run; the command line in each
  state and its refusals;
- `tests/test_spectrum_results_e2e.py` — the page's readout for each run's
  own result against the script's call; *Write frame set…* in the browser;
- the example notebook's run (§ 6.1).

| what | the test |
|---|---|
| each state's drawing | its sample moments and distribution against the state's closed form — a two-sided Kolmogorov test against `cdf`; one normal number per draw for every state, from the mode's own stream; one photon on a warm mode among them |
| the motion's draws | § 2b.5's covariance of the snapshots' coordinates and atom moves; a held atom still in every snapshot, bit for bit, and written so (`test_snapshots_keep_a_held_atom_still`) |
| mirrored pairs (`antithetic=True`) | each pair's coordinates sum to zero; a response odd in $Q$ averages to zero exactly; the pair-mean error against the true error of an even and an odd response; `parts` splitting them |
| the seed | the same seed, the same frames; `sample(2N)` beginning with `sample(N)`; `more_snapshots` continuing a set, and a set read back; a mode set apart leaves every other mode's column unchanged |
| the modes chosen | a selection's steps in order — `select_wavenumber`, `pick`, `add`, `drop` — each acting on what the step before left, `pick` keeping of those only the modes listed; the same steps in another order the same list where they commute; an empty selection, a mode the result has none of, a window backwards, and another vibration's selection refused by name (`test_the_modes_that_move_are_chosen_in_steps`, `test_a_mode_selection_that_moves_nothing_is_refused_by_name`) |
| re-weighting | frames for one bell curve re-weighted to a wider one (science § 5.4): its averages reproduced to the degree $m$ for an odd number of symmetric frames, the share beyond its closed form $\operatorname{erfc}(q_{\max}/\sigma\sqrt2)$, each weight below zero said with its frame named from 1; a state's own frames weighted for it its own rule — the rule's weights, exact to degree $2m - 1$, nothing said of an odd rule's, no zero weight said below zero (`test_a_states_own_frames_weighted_for_it_are_its_own_rule`); an even rule's set, its written weights given, saying nothing of another motion |
| a mode's own frames | each rule exact to its stated degree; the bell curve's three at $0, \pm\sqrt3\sigma$; the order; each rule symmetric bit for bit — an odd rule's middle node exactly 0 and its middle frame bit for bit $\mathbf R^0$, $q_- = -q_+$ for every pair, on the thermal, $n$-quanta and one-photon rules; an even rule's set with the relaxed geometry as frame 0; `outermost_move` for each state |
| the bond check (§ 4.1) | on a model hydroxyl and the carried methanol (below) |
| the assignment | an open start the record's, the motion's or the set's temperature, said; a chain's own temperature `"given"`; a distribution given the person's; a record stating none, an imaginary mode and anything but a chain or a distribution refused by name; the assigned distribution's moments $Q_{\mathrm{zp}}^k\langle x^k\rangle$ against the closed forms |
| the records | a set written and read back assigned again — its state, words, mean, spread and own frames; the § 5 example's `info.state` exactly; a distribution's and a chain's record made again; a set that records none read without its state, said once |
| the indexing | every analysis on one value per frame, frame 0 first, the same in memory and read back; `standard_error` and `parts` leaving frame 0 out |
| the weights | every analysis at the weights the set stores — a snapshot set read back weighing each frame as its file does, its average and error the statistics' own at them; the statistics' mean and error at weights of their own, a value at weight 0 adding nothing, the weights refused by name where they are not one finite number per value, 0 or more, summing to 1; the writer refusing a person's weights off 1, the reader a set whose weights break the rule, re-weighting refusing rows whose own weights break it |
| the frame set | written and read back through the structure's writer and reader: frames, weights, every row with its meaning, a prepended frame 0's rows at 0, a set read back carrying its rows as written (`rows`); a person's frames whose first is the relaxed geometry written without a second copy |
| a set at other masses | written stating its masses and read back at them (below) |
| the example notebook | `tests/test_vibration_frames_notebook_e2e.py` — what it runs and checks is § 6.1's |

**The bond check** (§ 4.1):

- on a hydroxyl hydrogen free on a held oxygen, its three modes known on
  paper (`tests/support/model_vibration.py`'s `model_hydroxyl`): the
  stretch's change all first order, its straight-line stretch 0; the turn's
  first-order part 0, its straight-line stretch $\sqrt{r^2 + d^2} - r$; the
  bond's width $Q_{\mathrm{zp}}/\sqrt{m_{\mathrm H}}$ from CODATA, the same
  at 0, 300 and 3000 K; the held oxygen's bond kept and the two held atoms'
  left out; the sentence at 300 K, none at 0 K; a snapshot's straight-line
  stretch, its change less every mode's first-order part; the probe's outer
  nodes;
- across a cell's boundary by the nearest image along a periodic or
  transport axis, none along an isolated one (`model_hydroxyl_across`,
  `test_a_bond_across_the_cells_boundary_is_found_by_its_nearest_image`),
  and a molecule inside a periodic cell reaching no image;
- the model molecule's line naming the bond furthest past its own width,
  not the one stretched most in Å (`model_vibration`); the writer's note and
  the readout's line (`tests/test_vibration_mechanics.py`,
  `tests/test_vibration_frames.py`); the bond rule's measured cases
  (`tests/test_chemistry.py`);
- the carried methanol run (§ 6.1) through every way in —
  `postprocess.vibration`, `frameset from-mode`, the readout the spectrum
  tab's load serves at the record's temperature — the torsion's O–H
  stretch against its width said, the C–O stretch silent
  (`tests/test_the_bond_check.py`).

**A set at other masses** (`tests/test_vibration_frames.py`):

- a mode's own set written from a vibration at other masses
  (`v.with_masses`) states them — its `mass_source` row naming each atom
  changed and its mass, its `mass_amu` channel every atom's — and read back
  with the run's vibration, at the result's masses, is brought to the
  set's, its state assigned to that mode again
  (`test_a_set_at_other_masses_states_them_and_reads_back_at_them`);
  a set of a degenerate pair's turned mode, and of an isotopologue's mode
  aligned to another calculation, reading back assigned to the motion it moved
  (`test_a_set_of_a_turned_or_aligned_mode_reads_back_bound_to_its_motion`);
- with a frequency scale too, its `frequency_cm1` is the scaled one and its
  `result_frequency_cm1` the harmonic one at the set's masses, never the
  result's own
  (`test_a_set_at_other_masses_and_a_scale_says_whose_frequency_it_keeps`);
- a snapshot set at other masses reads back at them, a redraw of it the
  file's frames (`test_a_snapshot_set_at_other_masses_reads_back_at_them`);
- a set read in another process, its mode's frequency one unit in the last
  place off, is assigned to the mode at its own frequency, no scale stated
  (`test_a_set_at_other_masses_read_elsewhere_keeps_its_modes_frequency`).

The modes at other masses themselves — the two-body problem, the product
rule, a held atom's mass, the refusals — are
[`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 7's.

---

## 9. The generic tools

*(The user's design, 2026-11-25 and 2026-11-26: the calls answer generic
questions — the mathematics and the quantum mechanics of one oscillator —
and the problems molbuilder is used for are worked as combinations of them
in an example notebook a person can retune for another problem; one
consistent layer of calls for generic needs, every special case a
combination of its tools.)* Four modules hold the toolkit's
mathematics — the quantum mechanics of one oscillator, a mode's state built
in steps, the statistics of one coordinate, random sampling — and know
nothing of molecules; § 2's assignment puts them on a mode, and every case is a
combination of them (§ 2's table of chains; the example notebook, § 6.1). The
theory, with figures and worked numbers, is
[`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
§ 2e.

```mermaid
flowchart TB
    subgraph G["generic: numpy, math, the constants and the units table, nothing molecular"]
        O["1 · oscillator<br/>one oscillator of a frequency:<br/>its levels, ħω, Q_zp, Bose–Einstein"]
        S["2 · oscillator_state<br/>chains of steps, and states:<br/>a start, the events, its list"]
        D["3 · distribution<br/>one coordinate's distribution:<br/>density P, cumulative F,<br/>averages, frames, draws"]
        R["4 · sampling<br/>keyed random streams,<br/>a mean and its error"]
        O --> S
        O --> D
        S -.->|"a placed state, read by its fields"| D
    end
    subgraph X["molbuilder's own, travelling with vibration"]
        SEL["spectra.selection<br/>the frequency window, and its words"]
        NM["spectra.normal_modes<br/>modes from the force constants"]
        ACT["spectra.activity<br/>the activity rule the selection keeps modes by,<br/>a share in words"]
        STR["structure<br/>a frame and an atom in words"]
        UN["units<br/>a unit on a page,<br/>what a number is"]
    end
    V["5 · vibration<br/>the modes, a state assigned to a mode,<br/>the motion and its snapshots,<br/>the bond check, the probe's record,<br/>other masses, the Raman step's rule"]
    F["6 · vibration_frames, host only<br/>frame sets: write, read, rows, words,<br/>the command line's and the page's choices"]
    P["molbuilder.postprocess<br/>the one import of a person's script"]
    G --> V
    X --> V
    UN --> G
    V --> F
    F --> P
    V --> P
```

An arrow runs from a module to one that imports it. Modules 1–5 **travel**
with a job in `mb_pyscf.pyz` and `mb_vibration.pyz` (§ 1) — numpy, `math`, the
constants and of `units` the table (`units.UNIT_ON_A_PAGE`, the one spelling
of a unit in a sentence: `oscillator`'s refusals say *cm⁻¹* by it) and the
rule of a number (`units.finite_number`, `units.whole_number`, and how a
refusal quotes a value, `units.given_words`,
[`model/datafiles.md`](?doc=model/datafiles.md) § 2c), and for `vibration` the five modules of molbuilder's own drawn
beside it — and module 6 is the host's. **Each module imports only the ones
above it** in the drawing: `oscillator_state` and `distribution` each import
`oscillator`, and `sampling` none of the four — each asks `units` for the
rule of a number; `distribution` reads a placed state by its fields
(`of_state`) and imports no `oscillator_state`. 1–4
compute nothing of molecules or frame sets — their notes name the
molecule's use where that is why a rule stands, the rule itself a generic
one — `vibration` builds on them, `vibration_frames` on it. A person
reaches every tool through `molbuilder.postprocess`
([`model/parse.md`](?doc=model/parse.md) § 3), which hands on `Oscillator`,
the state module as `states`, the distribution module as `dist`, the
`oscillator` and `sampling` modules under their names, and the vibration's
reading and writing functions.

### 9.1 The generic tools — their rules

The rules of § 9's four modules — **`oscillator`**, **`oscillator_state`**,
**`distribution`**, **`sampling`** — call by call: **what it is**, its
**equation**, **what it does** step by step, and what it **refuses** by
name. Their use — the one import, the road from a state to frames and
snapshots, a first example end to end, and each call's example under the
call's name, its output what running it printed — is the guide's § 10,
[`engines/vibration-postprocessing.md`](?doc=engines/vibration-postprocessing.md).

**Four facts shape every call.**

- **The unit.** A state lives in the oscillator's own unit,
  $x = Q/Q_{\mathrm{zp}}$ — the coordinate $Q$ (amu½·Å) over the mode's
  zero-point amplitude. A **spread** is the root-mean-square
  $\sqrt{\langle x^2\rangle}$; the ground state's is 1 in $x$. A number in
  $x$ times $Q_{\mathrm{zp}}$ is a coordinate in amu½·Å, and a coordinate in
  amu½·Å over $Q_{\mathrm{zp}}$ is one in $x$.
- **A quantum state is its list.** A snapshot is one geometry: each mode's
  coordinate is one random draw from its state's density $P(x)$, at a
  moment of its own motion that is random too. Averaged over that moment,
  every quantum state is a list $p_n$ — the chance of finding $n$ quanta in
  the mode — and its density is $P(x) = \sum_n p_n\,\psi_n(x)^2$,
  symmetric, $P(-x) = P(x)$ ([`science/vibrational-averaging.md`](?doc=science/vibrational-averaging.md)
  § 2e.1). The classical bell curve, kept for comparison, counts no quanta:
  it is a distribution of the coordinate alone (science § 2e.5).
- **A count is an integer** — a level, an average's order, a number of
  frames, a size, a start and a stream key's entries, 0 or more (`nodes` 1
  or more), and a mode's number, 1 or more (`v.mode(2.0)` is refused,
  [`engines/vibration-record.md`](?doc=engines/vibration-record.md) § 6) —
  read by the project's one rule of a count, `units.whole_number(raw, what,
  least)` ([`model/datafiles.md`](?doc=model/datafiles.md) § 2c).
- **A number is one finite real number** — a temperature, a mean, a
  frequency, a spread, a scale, a mass, a weight, a chance on a level, and a
  coordinate where points are placed: the frames weights are asked at
  (`weights_at`), the bond check's and the outermost move's — read by the
  project's one rule of a number, `units.finite_number`, a refusal quoting
  what it was given by `units.given_words`
  ([`model/datafiles.md`](?doc=model/datafiles.md) § 2c). Each call refuses
  in its own words, naming its argument and keeping its own range.
  A distribution's
  density, distribution function, quantile and draw are evaluated where
  numpy reads its points (`pdf(x)`, `cdf(x)`, `quantile(p)`, `draw(z)`):
  they are the functions a person's own distribution implements too
  (§ 3.4), so no rule of a number stands in front of them.

---

#### 1 · `oscillator` — one harmonic oscillator of a frequency

**Assumed throughout:** the harmonic picture — a parabolic potential and
equally spaced levels $\hbar\omega$ apart. It holds while a mode carries
well under about 1 eV (80 quanta at 100 cm⁻¹, 8 at 1000 cm⁻¹); beyond,
the bond is breaking (science § 7, item 1).

##### `Oscillator(frequency_cm1)`

**What it is:** one harmonic mode of wavenumber $\tilde\nu$ (cm⁻¹), the
oscillator a chain is placed on.

| asked of it | equation | unit |
|---|---|---|
| `.frequency_cm1` | $\tilde\nu$, as given | cm⁻¹ |
| `.zero_point_amplitude_amu12_ang` | $Q_{\mathrm{zp}} = \sqrt{\hbar/2\omega}$, $\omega = 2\pi c\tilde\nu$ — the unit of $x$ | amu½·Å |
| `.quantum_ev` | $\hbar\omega = hc\tilde\nu$ | eV |
| `.bose_einstein_mean_quanta(temperature_k)` | $\bar n = 1/(e^{\hbar\omega/k_BT} - 1)$, 0 at 0 K — the mean quanta in equilibrium at $T$ | quanta |
| `.bose_einstein_temperature(mean_quanta)` | $T = \hbar\omega \big/ \big(k_B\ln(1 + 1/\bar n)\big)$, 0 K at 0 — the temperature whose thermal state holds $\bar n$: a mode pumped at random moments, its effective temperature | K |
| `.classical_spread(temperature_k)` | $\sqrt{2k_BT/\hbar\omega}$ — the classical bell curve's width, no zero-point motion ($k_BT/\omega^2$ its variance in $Q$) | $x$ |

**Refuses:** a frequency that is not one positive number — an imaginary
mode has no oscillator; a truth value, a text or an array is no frequency;
a temperature that is not a number of kelvin, 0 or more; a mean below 0.

##### The mechanics on a wavenumber

The same formulas as module functions, in amu½·Å — `oscillator.<name>` in a
person's script (`from molbuilder.postprocess import oscillator`):

| call | what it is | equation | refuses |
|---|---|---|---|
| `zero_point_amplitude_amu12_ang(frequency_cm1, has_imag=False)` | a mode's zero-point amplitude | $\sqrt{\hbar/2\omega}$; `None` for an imaginary mode (`has_imag`) or a frequency not above 0, which has no harmonic width | a frequency that is no number |
| `bose_einstein_mean_quanta(frequency_cm1, temperature_k)` | the mean quanta in equilibrium | $\bar n = e^{-y}/(1 - e^{-y})$, $y = \hbar\omega/k_BT$ — no overflow for a stiff mode in the cold, no digits lost for a soft one in the heat; an array of frequencies gives an array | a temperature that is not a number of kelvin, 0 or more; a frequency not above 0 |
| `bose_einstein_temperature(frequency_cm1, mean_quanta)` | the temperature of a mean | $T = hc\tilde\nu \big/ \big(k_B\ln(1 + 1/\bar n)\big)$ | a frequency not above 0; a mean below 0 |
| `spread_of_quanta(zero_point_amplitude, quanta)` | the spread a mean number of quanta gives, in every state | $Q_{\mathrm{zp}}\sqrt{2\bar n + 1}$, in the unit of the amplitude given | an amplitude that is no number; a mean below 0 |
| `thermal_spread_amu12_ang(zero_point_amplitude, frequency_cm1, temperature_k)` | the thermal bell curve's spread | $Q_{\mathrm{zp}}\sqrt{2\bar n(T) + 1} = Q_{\mathrm{zp}}\sqrt{\coth(\hbar\omega/2k_BT)}$ | as `bose_einstein_mean_quanta` |
| `classical_spread_amu12_ang(frequency_cm1, temperature_k)` | the classical bell curve's spread | $\sqrt{k_BT}/\omega = Q_{\mathrm{zp}}\sqrt{2k_BT/\hbar\omega}$, 0 at 0 K | as `bose_einstein_mean_quanta` |
| `checked_temperature_k(raw)` | the temperature check every call here uses | the number, in kelvin | anything but a number of kelvin, 0 or more |

##### `level_wavefunction(n, x)`, `level_density(n, x)`

**What they are:** level $n$'s wavefunction and its density — where the
coordinate is when the mode holds exactly $n$ quanta.

$$
\psi_n(x) = \frac{He_n(x)\,e^{-x^2/4}}{(2\pi)^{1/4}\sqrt{n!}},
\qquad \int\psi_n(x)^2\,dx = 1,
\qquad \text{density } \psi_n(x)^2 ,
$$

$He_n$ the probabilists' Hermite polynomials ($He_0 = 1$, $He_1 = x$,
$He_2 = x^2 - 1$). **What it does** — the stable three-term recurrence in
$\xi = x/\sqrt2$, never a factorial or a power that overflows:

```text
h_0 = π^(-1/4);   h_1 = √2 ξ h_0
h_(k+1) = √(2/(k+1)) ξ h_k − √(k/(k+1)) h_(k−1)
    whenever |h| passes 1e100: divide h_k and h_(k−1) by 1e100, add 100 ln 10 to a kept log-scale
ψ_n(x) = h_n · exp(log-scale − ξ²/2) / 2^(1/4)
```

**Refuses:** $n$ not a whole number, 0 or more.

##### `level_moment(n, k)`

**What it is:** an average of level $n$, $\langle n\rvert x^k\lvert n\rangle$,
exactly (to rounding) — 0 for an odd $k$, and for even $k$

$$
\langle x^2\rangle_n = 2n+1, \qquad \langle x^4\rangle_n = 3(2n^2+2n+1), \quad\dots
$$

**What it does:** $x = \hat b + \hat b^\dagger$ applied $k/2$ times to the
level, on the window of levels it reaches, then the squared length:

```text
v = |n⟩ on the levels max(0, n − k/2) … n + k/2
repeat k/2 times:  v ← x v          (x moves each level one up and one down: ⟨j|x|j+1⟩ = √(j+1))
⟨n|x^k|n⟩ = v · v
```

**Refuses:** $n$ or $k$ not a whole number, 0 or more.

##### `lowering_matrix(lo, hi)`, `raising_matrix(lo, hi)`, `position_matrix(lo, hi)`

**What they are:** the ladder operators and the position on the levels
`lo` … `hi − 1`, as matrices:

$$
\hat b\lvert n\rangle = \sqrt n\,\lvert n-1\rangle,\qquad
\hat b^\dagger\lvert n\rangle = \sqrt{n+1}\,\lvert n+1\rangle,\qquad
\hat x = \hat b + \hat b^\dagger .
$$

Exact on every vector they move without leaving the window. **Refuses:**
a window not upward (`hi ≤ lo`), or an end that is no whole number.

---

#### 2 · `oscillator_state` (`states`) — a mode's state, built in steps

**What it is:** a **chain** is a start and the events after it, in the
order they happen, written without a frequency — it has no numbers until
`.on(oscillator)` places it, and then it is a **state** with a list. Each
method returns a new chain; nothing is changed in place.

```mermaid
flowchart LR
    S["a start<br/>ground(), level(n),<br/>thermal(...), classical_thermal(...)"] --> EV{"another event?"}
    EV -->|"a quantum gained"| A[".quantum_level_up()"]
    EV -->|"a quantum lost"| R[".quantum_level_down()"]
    A --> EV
    R --> EV
    EV -->|"none: the chain is written"| ON[".on(Oscillator(ν̃))"]
    ON --> ST["OscillatorState<br/>.populations, .mean_quanta, .words"]
```

Any number of events, in any order, each acting on the state the steps
before it left — or none: a start alone is a chain.

##### The starts

| call | what it is | assumes | its list | refuses |
|---|---|---|---|---|
| `ground()` | the ground state, the zero-point motion alone | — | $p_0 = 1$ | — |
| `level(n)` | the mode put directly in its level $n$ — $n$ quanta exactly, no temperature and nothing before it | the mode holds exactly $n$: on a stiff mode, $n$ quanta absorbed from its ground state (§ 2) | $p_n = 1$ | $n$ not a whole number 0 or more |
| `thermal(temperature_k=T)` | the mode in equilibrium at $T$ | equilibrium with the surroundings | $p_n = \bar n^{\,n}/(\bar n+1)^{n+1}$, $\bar n$ Bose–Einstein's at $T$ on the oscillator | both a temperature and a mean; a temperature that is not a number of kelvin, 0 or more; a mean below 0 |
| `thermal(mean_quanta=n̄)` | many quanta added at random moments and relaxed, named by its mean — an effective temperature | that steady random excitation | the same list, of that $\bar n$ | as above |
| `thermal()` | a thermal state whose temperature is given where the chain is placed (`.on(..., temperature_k=)`) | as above | as above | as above |
| `classical_thermal(temperature_k=T)`, `classical_thermal()` | the classical bell curve, for comparison — at 0 K a point at rest; `classical_thermal()` its temperature given where the chain is placed | no zero-point motion | none — a classical state counts no quanta | a temperature that is not a number of kelvin, 0 or more |

##### The events: `.quantum_level_up()`, `.quantum_level_down()`

**What they are:** one quantum gained or lost, **detected** — an absorbed
photon, a Stokes photon scattered or a tunnelling electron losing
$\hbar\omega$ (added); an anti-Stokes photon or an electron gaining
$\hbar\omega$ (removed) — and **the molecules it happened to**: of the
state before, only those that gained (lost) the quantum, each exactly one
level up (down); not every level shifted, and not the whole sample, most of
which gains nothing (§ 2's *A level, or a quantum level up?*). **Assumed:** the
event is quicker than the mode relaxes (its energy lifetime), so it acts on
the state as it stands.

$$
\text{added: } p'_n = \frac{n\,p_{n-1}}{\langle n\rangle + 1};
\qquad
\text{removed: } p'_n = \frac{(n+1)\,p_{n+1}}{\langle n\rangle}.
$$

A detected event picks each level by the chance it happens there —
$n+1$ for a quantum added, $n$ for one removed — so the mean moves by
$1 + \mathrm{Var}(n)/(\langle n\rangle+1)$ when a quantum is added and by
$-1 + \mathrm{Var}(n)/\langle n\rangle$ when one is removed: a thermal
state of $\bar n$ goes to $2\bar n + 1$ and to $2\bar n$ — a detected
removal raises its mean, the event being likelier where more quanta are.

**Refuses:** either event on a classical start (it counts no quanta); a
quantum removed from a state that holds none — the ground state, a thermal
start typed at exactly 0 K or of no mean quanta. A removal such a start
cannot make after other events
(`thermal(temperature_k=0).quantum_level_up().quantum_level_down().quantum_level_down()`)
is refused where its list is first asked.

##### `.reduced()`

**What it is:** the chain in its one form, so two chains that make one
state compare equal: the ground state or a level with quanta added or
removed straight after it is that level; `level(0)` is the ground state; a
thermal start keeps its temperature, 0 K too. **Refuses:** the ground state
with a quantum removed.

##### `.on(oscillator, temperature_k=None, precision=1e-16)` → an `OscillatorState`

**What it is:** the chain on a mode of that frequency. **What it does:**

```text
refuse an oscillator that is no Oscillator, a precision not between 0 and 1
start ← the chain's first step
if temperature_k is given and the start (thermal or classical) names its own temperature:
    refuse unless they are equal
if temperature_k is given and the start names its own mean:
    refuse — a mean and a temperature would name the start twice
if the start (thermal or classical) names neither: start.temperature ← temperature_k   (refused if none is given)
any other start (the ground state, a level): temperature_k is not used
if the start is thermal: start ← thermal of mean n̄(T) on this oscillator, or of the mean it names; the state keeps T
chain ← its reduced form
refuse a quantum removed straight after a start that, as typed, holds none (a thermal one judged at its T, never at its mean)
→ the state; its list is built the first time it is asked (below)
```

**Refuses:** the steps above name each.

**How the list is built and cut** (`.populations_for(order)`, science
§ 2e.2, § 2e.4). A thermal start and every event after it come from one
formula, $p_n \propto c(n)\,t^n$ with $t = \bar n/(\bar n+1)$, so nothing
is divided by the mean (a 3000 cm⁻¹ mode at 4 K, $t = e^{-1079}$, gives its
limit, the ground state's list):

```text
if the start is a level n:          p = (0, …, 0, 1)                       p_n = 1
elif it holds no quanta (the ground state, a thermal start typed at 0 K or of no mean quanta):
    p = (1)
    for each event, in order:
        added:   q_n = n p_(n−1)          removed:   q_n = (n+1) p_(n+1)
        refuse if q is all 0;  p = q / Σq
else (thermal, mean n̄, t = n̄/(n̄+1)):
    c(n) = 1 for n ≥ 0
    for each event, in order:
        added:   c(n) ← n c(n−1)          removed:   c(n) ← (n+1) c(n+1)
    p_n ∝ c(n) tⁿ, built out (doubling the levels) until the levels beyond hold
        less than 1e-4 × precision of ⟨x^order⟩
cut:  T_n = p_n (2n+1)^(order/2);   keep levels 0 … N−1, N the first with Σ_(n≥N) T_n < precision · Σ T_n
renormalise; read-only
```

$k$ removals from a thermal state alone are $\binom{n+k}{k}(1-t)^{k+1}t^n$.
The default order is 12, $\langle x^{12}\rangle$, the highest even average
seven frames reproduce; science § 2e.6 says why each number.

| asked of an `OscillatorState` | answers |
|---|---|
| `.populations` | the list, cut for $\langle x^{12}\rangle$ — a removal its start cannot make after the events before it refused by name here, and wherever the list is asked (`.mean_quanta`, `dist.of_state`) |
| `.populations_for(order)` | the list cut for $\langle x^{\mathrm{order}}\rangle$ — a classical state refused, counting no quanta |
| `.mean_quanta` | $\bar n$ — in closed form where known: a level $n$; the ground state 0; a thermal state $\bar n$; with one quantum added $2\bar n + 1$, removed $2\bar n$ — else $\sum_n n\,p_n$; `None` for a classical state |
| `.temperature_k` | the temperature its thermal start was placed at, or its classical start's; `None` for any other start |
| `.words` | each step in words |
| `.chain`, `.oscillator`, `.precision`, `.steps`, `.is_classical` | its reduced chain, a thermal start holding its mean alone; the oscillator; the share of the averages its list may leave out; the chain's steps; whether it starts classical |

##### `Step`, `Chain`

A `Chain(steps)` holds a tuple of `Step`s, the start first — `Step(name,
values)` one start or event by its name (`ground`, `level`, `thermal`,
`classical_thermal`, `quantum_level_up`, `quantum_level_down`) and its values as
`(key, value)` pairs sorted by key, so two steps that are one compare equal
(`step.get(key)`, `step.with_values(...)`); `chain.start` its start,
`chain.is_classical` whether it starts classical, `chain.temperature_open`
whether its thermal start names neither a temperature nor a mean. **A chain
built by hand is checked as the starts and the events check them**: a first
step that is no start, a key it does not take or a value it refuses, a
thermal start naming both a temperature and a mean, a later step that is no event or holds a value, a quantum added or removed on
a classical start — each refused by name, so a misspelled step is never
computed as another.

##### `chain.with_temperature(temperature_k)`, `words_with_source(source)`

**What they are:** an open start's temperature filled — the filling `.on`
makes before it places the chain, here for a chain that stays unplaced (a
motion's background) — and a chain's or a placed state's words with where
that temperature came from said right after it (`source`, the holder's
name: *thermal at 300 K (0.621 mean quanta), the record's temperature*;
`None` says none), the one wording of a temperature taken (§ 2).
**Refuses:** a temperature for a start that names its own temperature or
mean, and one that takes none (the ground state, a level).

##### `chain.words`, `chain.to_record()`, `Chain.from_record(record)`

**What they are:** a chain in words — each step saying what it states, a
start left open saying so; placed on an oscillator, its state's words add
the thermal start's mean quanta — and the chain as a frame set records it
(§ 5): its steps in order, each `{"step": name, "values": {...}}`, the chain
as given. `Chain.from_record` makes the chain again **by the starts and the
events themselves**, so a record is checked as they check, by today's
step names alone — a set's step under a former name is translated before
it arrives, by `read_frame_set` (§ 5). **Refuses:** what is no list of steps, a first step
that is no start, a later one that is no event or holds a value, a start's
values that are no mapping or hold a key it does not take, and what a start
refuses.

---

#### 3 · `distribution` (`dist`) — one coordinate's distribution

**What it is:** the statistics of one coordinate, in the unit it is given —
a state's in $x$. Every distribution is a `Distribution`, the base each
family fills in — its own `pdf`, `cdf`, `moment` and `gauss_rule`, a
family's own `quantile` and `draw` where it has one — and every one here is
symmetric about 0. A mode's state is one of them, put in the mode's unit
(§ 2's assignment, `scaled`). **Every distribution answers:**

| call | equation | what it does | refuses |
|---|---|---|---|
| `pdf(x)`, `cdf(x)` | $P(x)$; $F(x) = \int_{-\infty}^x P$ | the family's closed form, or its table (below) — arrays in, arrays out | — |
| `moment(k)` | $\langle x^k\rangle = \int x^k P(x)\,dx$, 0 for odd $k$ | exactly, in closed form or level by level | $k$ not a whole number 0 or more |
| `quantile(p)` | the $x$ with $F(x) = p$ | the bell curve's closed, $\sigma\Phi^{-1}(p)$; every other's by a bracketed Newton search (below) | — |
| `gauss_rule(nodes)` | $m$ = `nodes` points $x_i$ and weights $w_i$ with $\sum_i w_i x_i^k = \langle x^k\rangle$ for every $k \le 2m-1$ — the degree `rule_degree(m)` states, `rule_nodes(d)` its reverse, the one statement of it | the distribution's own Gauss rule (below) | `nodes` not a whole number 1 or more |
| `draw(z)` | the $x$ with $F(x) = \Phi(z)$, $\Phi$ the standard normal's distribution | one coordinate per standard normal number (below) | — |
| `weights_at(points, written=None, *, noun="point", coincident=None)` | the weights with which `points` reproduce the averages | `points` in the distribution's own unit — a state's $x$, so a written set's coordinates in amu½·Å over $Q_{\mathrm{zp}}$; `points_weights` (below) with this distribution's `moment` and `cdf`, its refusals in the words `noun` and `coincident` give | as `points_weights` |
| `scaled(a)` | the distribution of $y = a\,x$, $a$ the scale | a `Scaled` (below) | as `Scaled` |
| `words` | the distribution in words | a family says what it is (*a bell curve of spread 1.3*, *1 quantum exactly*, *a list over 3 levels, 1 mean quantum*); a `Scaled`, its base's and its scale (*a bell curve of spread 1, scaled by 1.3*); a person's own class, its class's name | — |
| `to_record()` | what a frame set records of it, to make it again (§ 5) | its family and its numbers — `{"family": "Gaussian", "sigma": …}`, `QuantumAdded`'s `nbar`, `Level`'s `n`, `LevelList`'s `populations`, `Scaled`'s `scale` and `base` | a distribution of a person's own class: it can be drawn from and placed, not read back |

**The families** — each a closed form, and the list for everything else:

| family | what it is | $P(x)$ and $F(x)$ | its Gauss rule | refuses |
|---|---|---|---|---|
| `Gaussian(sigma)` | a bell curve — a thermal state ($\sigma = \sqrt{2\bar n+1}$) or a classical one | $P = e^{-x^2/2\sigma^2}/\sqrt{2\pi}\,\sigma$, $F = \Phi(x/\sigma)$; $\sigma = 0$ a point at 0, its quantile 0 at every chance | Gauss–Hermite scaled by $\sigma$; `quantile` $\sigma\Phi^{-1}(p)$, `draw` $\sigma z$ | a spread below 0, or no number |
| `QuantumAdded(nbar)` | one quantum added to a thermal state of $\bar n$ | with $\sigma^2 = 2\bar n + 1$ the thermal bell curve's variance, $y = x/\sigma$: $P = \big(\tfrac{\bar n}{\sigma^2} + \tfrac{\bar n+1}{\sigma^2}\,y^2\big)\,\phi(y)/\sigma$, $F = \Phi(y) - \tfrac{\bar n+1}{\sigma^2}\,y\,\phi(y)$; $\langle x^k\rangle = \sigma^{k}(k-1)!!\,\big(\tfrac{\bar n}{\sigma^2} + \tfrac{\bar n+1}{\sigma^2}(k+1)\big)$ | the bell curve's and the one-quantum shape's $(m{+}1)$-point rules pooled, then that measure's $m$-point rule | $\bar n$ below 0 |
| `Level(n)` | $n$ quanta exactly | $P = \psi_n(x)^2$; $F$ from the level's table | Lanczos on $\hat x$ from $\lvert n\rangle$ | $n$ not a whole number 0 or more |
| `LevelList(populations)` | a list over the levels — any quantum state, or a person's own model | $P = \sum_n p_n\,\psi_n(x)^2$, every level from one sweep of the recurrence; $F$ from one table of the whole list; $\langle x^k\rangle = \sum_n p_n\langle x^k\rangle_n$ | each level's $(m{+}1)$-point rule pooled with its $p_n$, then that measure's $m$-point rule | a chance below $-10^{-12}$ of the largest (a speck within it taken as 0); none above 0 |

$\phi(y) = e^{-y^2/2}/\sqrt{2\pi}$. Each family keeps what it was made of:
`Gaussian.sigma`; `QuantumAdded.nbar`, with `.var` $= \sigma^2$ and the two
shares, `.w_bell` $= \bar n/\sigma^2$ and `.w_quantum` $= (\bar n+1)/\sigma^2$;
`Level.n`; `LevelList.populations`, the list given divided by its sum — so
a person's own model need not be normalised. A level's or a list's table is built
the first time $F$, a draw or a quantile asks it: the density on
$\pm(\sqrt{2n_{\max}+1} + 9)$ in $\xi = x/\sqrt2$, cut in $2(n_{\max}+20)$
panels, each by 40-point Gauss–Legendre, the running integral kept at every
panel's edge (science § 2d.5, § 2e.6).

##### `Scaled(base, scale)`, `d.scaled(scale)` — a distribution in another unit

**What it is:** the distribution of $y = a\,x$, $x$ drawn from `base` and
$a$ the scale (`.scale`) — a
mode's state in amu½·Å is its distribution of $x = Q/Q_{\mathrm{zp}}$ scaled
by $Q_{\mathrm{zp}}$ (§ 2):

$$
P_y(y) = \frac{P_x(y/a)}{a},\qquad F_y(y) = F_x(y/a),\qquad
\langle y^k\rangle = a^k\langle x^k\rangle ,
$$

its quantile, Gauss rule and draws the base's times $a$, its weights for
points placed elsewhere the base's way, in $y$. A `Scaled` of a `Scaled` is
one, the scales multiplied; `.base` and `.scale` say what it is. **Refuses:**
a base that is no distribution, a scale that is no positive number.

##### `from_record(record)`

**What it is:** a distribution made again from its record (`to_record`,
§ 5), its family made with its numbers, so it is checked as the family
checks them. **Refuses:** what is no record of a family, or a family's
record missing a number.

##### `of_state(state)`

**What it is:** a state's distribution, by the route its reduced chain
takes — the closed form where the chain is a family, the list otherwise
(each the other's check, science § 2e.3). **Refuses:** a chain alone, its
numbers not yet known — place it first.

```mermaid
flowchart LR
    C["a state's reduced chain"] --> H{"which?"}
    H -->|"ground, or thermal"| B["the bell curve<br/>(Gaussian)"]
    H -->|"thermal → one quantum added"| Q["bell curve × quadratic<br/>(QuantumAdded)"]
    H -->|"n quanta"| N["its level<br/>(Level)"]
    H -->|"classical thermal"| K["the classical bell curve<br/>(Gaussian; at 0 K a point)"]
    H -->|"any other quantum chain"| L["its list<br/>(LevelList)"]
```

##### `gauss_rule(nodes)` — a distribution's own frames

A **frame** is one geometry of a set, with its weight; a distribution's own
$m$ frames are the points and weights of its Gauss rule — the fewest points
that reproduce its averages $\langle x^k\rangle$ up to $k = 2m-1$.

**What it does** — the $m$-point Gauss rule of a measure from its
three-term recurrence, Golub and Welsch's step [GolubWelsch1969]:

```text
Lanczos on the measure (its points x and probabilities, or x̂ on the levels from |n⟩):
    q₀ = the start;  for j = 0 … m−1:
        α_j = q_j · (x q_j);   w = x q_j − α_j q_j − β_(j−1) q_(j−1)   (fully reorthogonalised for a discrete measure)
        β_j = |w|;   q_(j+1) = w / β_j
J = the tridiagonal matrix with α on its diagonal, β beside it
the rule's points = J's eigenvalues; its weights = the squares of each eigenvector's first component
```

A list's rule pools every level's own $(m{+}1)$-point rule, weighted by its
$p_n$: that discrete measure has the list's averages to degree $2m+1$, so
its $m$-point rule is the list's own, exact to degree $2m-1$ (science
§ 2e.3). **The points come lowest first**, as a distribution has no
geometry; a mode's frames put the same points middle first, then each pair
nearest first, its positive side first (§ 4, *The order and the
symmetry*).

##### `quantile(p)` and `draw(z)` — one coordinate from one normal number

**What they do:** a draw turns one standard normal number $z$ into one
coordinate, the point where the distribution's chance reaches $z$'s. The
lower tail is taken always and the sign restored, so $-z$ gives exactly
$-x$ (a mirrored pair is exact) and the far tails keep their digits:

$$
x = -\operatorname{sign}(z)\;F^{-1}\!\Big(\tfrac12\operatorname{erfc}\big(\lvert z\rvert/\sqrt2\big)\Big)
\qquad(\text{the bell curve: } x = \sigma z).
$$

```mermaid
flowchart LR
    Z["z, a standard<br/>normal number"] --> T["p = ½ erfc(|z|/√2)<br/>its lower-tail chance"]
    T --> F["x₋ = F⁻¹(p) ≤ 0<br/>the quantile"]
    F --> X["x = −sign(z) · x₋"]
```

The quantile, for every family but the bell curve, is one bracketed Newton
search (science § 2d.5, § 2e.6):

```text
bracket [lo, hi] holding the answer (a table's panel; else ±12 spreads), start x inside it
repeat at most 200 times:
    miss = F(x) − p;   if miss = 0: x is the answer, kept
    narrow the bracket by the miss's sign
    newton = x − miss / P(x)
    x ← newton if it is inside the bracket and at most half the last step, else the bracket's middle
    stop once the step is within four units of the last digit of max(1, |x|)
```

##### `points_weights(points, moment, cdf, scale, written=None, *, noun="point", coincident=None)` → `PointWeights`

**What it is:** the weights with which frames placed **elsewhere** — for
another state, or by hand — reproduce this distribution's averages
(science § 5.4). **What it does:**

```text
m points x_i in the distribution's unit, each a finite number (datafiles § 2c):
    else refused first     — "each <noun>'s coordinate is a finite number, never a truth
                             value or a text; got …"  (the one reading of points' coordinates,
                             which a mode's weights, the bond check and the outermost move ask)
refused, THE ONE CHECK of points no weights can be found for, in the caller's words where given:
    none                   — "weights need one <noun> at least"
    two at one position    — coincident(i, j) or "two <noun>s sit at one position",
                             then ": no weights separate them"   (a frame set's words: § 7)
moment(k) and cdf(x): the distribution's functions;  scale: a length near its spread
    (weights_at passes √⟨x²⟩) — the points are divided by it inside the solve only, so the
    system stays well scaled; the weights do not depend on it
solve  Σ_i w_i x_i^k = ⟨x^k⟩   for k = 0 … m−1            (the Vandermonde system)
exact_to_degree = the highest d, m−1 … 2m−1 = rule_degree(m), for which every k ≤ d is reproduced
                  within ε = 1e-12 of max(Σ_i |w_i x_i^k|, |⟨x^k⟩|, 1)
own         = (d = 2m−1) or the weights equal `written` within ε  — the points are the distribution's own rule
beyond      = F(min x) + 1 − F(max x)   — the share of the distribution outside the outermost points
below_zero  = the i with w_i < −ε
said        = ()  — the words are said by whoever reads the points: for a frame set,
              § 7's — the one weights result
```

Frames re-weighted are exact to a lower degree than a state's own frames
(`exact_to_degree`, § 7) — so a change of state read from one set needs
five frames at least (science § 6).

---

#### 4 · `sampling` — random streams, and the statistics of results

`vibration` asks it for every mode's stream and the arithmetic of
`Snapshots.standard_error` and `parts`. **The statistics take the weights
given, one per value, summing to 1** — a set's stored weights, never counted
out by the function (science § 5.5).

##### `normal_stream(key, size, start=0)`

**What it is:** standard normal numbers `start` … `start + size − 1` of the
stream `key` — a mode's key is `(seed, mode, 0)`, `mode` its number from 1
(§ 3.3, which also gives the key free for a person's own streams;
science § 2d.6). Keys that differ only by trailing zeros are one key —
numpy pads a seed with zeros — so `(7, 1)` draws mode 1's numbers.
**What it does:**

```text
generator = numpy.random.default_rng(list(key))      # PCG64, seeded through SeedSequence: another key, an independent stream
return generator.standard_normal(start + size)[start:]   # drawn in one block from the first
```

So a larger set begins with a smaller one's numbers, and a set continued
from `start` is the same numbers a longer set would have drawn. **Refuses:**
a key that is not a sequence of integers 0 or more; a size or start that
is not an integer 0 or more.

##### `mean_with_error(units, weights)`

**What it is:** the mean over independent units at their weights and its
statistical error, over the first axis, any trailing axes kept (a value per
energy, say):

$$
\bar v = \sum_i w_i v_i,\qquad
\sigma_{\bar v}^2 = \Big(\sum_i w_i^2\Big)\,
\frac{\sum_i w_i\,(v_i - \bar v)^2}{1 - \sum_i w_i^2}
\;=\; \frac{s^2}{N}\ \text{at } w_i = \tfrac1N,\quad
s^2 = \frac{1}{N-1}\sum_i (v_i - \bar v)^2
$$

(science § 5.5 derives it). The mean is NaN with no unit, the error with
fewer than two of weight above 0. **Refuses:** weights not one finite
number per unit, one below 0, or a sum off 1 by more than $10^{-6}$ —
`sampling.WEIGHT_SUM_TOLERANCE`, the one value, which the container
imports (`frameset`, [`model/structure.md`](?doc=model/structure.md)
§ 2.2f), held here because this module travels beside a job and the
container does not (the user, 2026-12-02).

##### `pair_means(values, weights)`, `even_odd_parts(values, weights)`

**What they are:** for a set of mirrored pairs — one value per snapshot,
each snapshot followed by its mirror, frame 0 (the relaxed geometry a
written set starts with, at weight 0) left out, the weights one per value:

- `pair_means(values, weights)` → `PairMeans(means, weights)`, the pairs'
  means and weights, the independent units of a paired set. Pair $j$'s
  weight is its two values', $W_j = w_{2j-1} + w_{2j}$, and its mean
  $(w_{2j-1}v_{2j-1} + w_{2j}v_{2j})/W_j$ — at equal weights
  $\big((v_1+v_2)/2,\ (v_3+v_4)/2,\ \dots\big)$; a pair of weight 0 adds
  nothing, its mean its two values' plain one;
- `even_odd_parts(values, weights)` → `(even, odd)`, the set's scatter
  split in two. Each is the spread $s_W$ of one unit per pair, $y_j$, at
  the pairs' weights — its square
  $s_W^2 = \sum_j W_j(y_j - \bar y)^2/(1 - \sum_j W_j^2)$, so $s_W$ is the
  sample standard deviation $s$ at equal weights — NaN with fewer than two
  pairs (science § 5.5):
  - `even`, of the pair means — the response's even part;
  - `odd`, of the half-differences $(v_1-v_2)/2,\ (v_3-v_4)/2,\ \dots$ —
    its odd part, which the pairs cancel.

These are the scatter of the units, not the mean's error: that is
`mean_with_error(*pair_means(values, weights))`.
**Refuses:** an odd count of values (most often frame 0 left in), and the
weights as `mean_with_error` refuses them.
