# Presenters — picking the right viewer for a file

**Role:** contract
**Domain:** web
**Companions:** [`molview.md`](?doc=web/molview.md) — the structure viewer one
presenter mounts; [`projects.md`](?doc=web/projects.md) — the file layer every
presenter reads through. `results.md` — the Results tab that *uses* this
registry (its file picker and viewer state live there); the
trajectory-engine and spectra docs — the heavy rendering engines two presenters
wrap.

When you open a file on the **Results** tab, something has to pick the right way
to show it — a 3D structure for a `.xyz`, a trajectory movie for a
`.molwatch.log`, a spectrum for a `.spectra.json`, a sweep summary for a
`job-set.json`, a transport report for a transport calculation's `task.json`, a displacement sweep for
a `.fc-sweep.json`. This module is that switchboard: a small **registry** of
**presenters**, one per file type, and the rule that picks the matching one and
mounts it. (A markdown editor and a plain text pane are registered too, and
mount nowhere today — § 3.)

> **In the code** this module is `window.molbuilder.inspectors` (in
> `lib/inspectors/`), and most of its files are classic scripts; `structure.js`,
> `spectra.js`, `transport.js` and the trajectory engine import as modules but
> register through the global — **hybrids**. `plans/plan.md` holds no item for
> the rename or the conversion. This doc uses the name **presenter**, because
> "inspector" collides with `mountInspector` inside the engines and with the
> viewers' own inspect panels; where it points at code it uses the
> `inspectors` names.

## 1. The pieces — a switchboard and eight viewers

The **registry** is the switchboard. Each **presenter** is a small self-contained
viewer for one kind of file. Today there are eight:

| Presenter | The file you open | The viewer you get | Shows in the Results dropdown? |
|---|---|---|---|
| `structure` | `.xyz`, `.pdb` | a read-only 3D structure (the MolView viewer) | yes — *Structure* |
| `trajectory` | `.molwatch.log`, `.out`, `_geom_optim.xyz` | a trajectory **movie** + energy/force plots + SCF progress | yes — the engine's words and the calculation's noun, *SIESTA optimization* / *PySCF vibration*; else *Trajectory* (§ 2) |
| `spectra` | `.spectra.json` | a modes table, the mode's animation and a **chart** — the spectrum where a strength was computed, the mode positions where none was (a SIESTA result; `spectra.md` § 2) | yes — *Vibrational spectrum* (either engine's) |
| `bench-summary` | `job-set.json` (exact basename) | a **bench sweep** summary + chart, polled | yes — *Benchmark sweeps* |
| `transport` | a transport calculation's `task.json` (the registry's `transport-task` parser; `<label>.transport.json` is `summarize`'s copy, opened as a file) | the transport **report**, composed on read: T(E) per channel, DOS and PDOS, the I–V, each rung's convergence and the provenance chain ([`results.md`](?doc=web/results.md) § 2.5) | yes — *Transport* |
| `fc-sweep` | `*.fc-sweep.json` | a SIESTA vibration's **displacement sweep**: each force-constant stage — what it varied (with units), the displacement used, its stationarity, modes and SIESTA, and its own files — each mode's frequency per stage with the change, the shapes' overlap and the mode it matched, the force-constant changes, and the stages without a result with their state (`engines/vibration.md` § 5.9) | yes — *Spectrum* |
| `markdown` | `.md` | a markdown **editor** with a live preview + Save | no |
| `source` | `.fdf`, `.py`, `.log`, `.json`, `.txt` | a plain **paginated text** pane | no |

*The first column is the `name` each presenter registers under. Which of
them each kind of file opens in, is listed by and is headed under is asked of
the live Results page, in the order the page registered them — rows of
`tests/data/presenters.toml`; this table is kept true by review.* A file in
no row opens in no viewer — SIESTA's `.ANI` among them: its steps are the
run's, which `trajectory` shows from the run's log.

The six that say "yes" mark themselves as *results*, so they show up in the
Results tab's file dropdown. The two that say "no" (markdown, plain text) are
catch-alls — if they claimed a spot in the dropdown they would flood it with
config files and READMEs.

> *`trajectory` and `spectra` are built by `makePartialInspector`, which
> sets `isResult` and `coverWhileLoading` to `true`, so their registration
> alone does not show them as results; the count here is what the registry
> answers.*

> The rungs are separate folders you navigate into one at a time — the
> presenter summarises them, it does not merge them. The picker asks
> `GET /api/results/dir` what is in a directory (over `parse.dirs`;
> `results.md` § 2.3), and what reaches a presenter as `meta` is that answer.

## 2. How a viewer is chosen — the presenter contract

The registry doesn't hard-code the file types. Each presenter is a small object
that declares four things (and four optional ones), and calls `register` once:

- `name` — a unique key.
- `displayName` — the label a user sees.
- `match(file, meta)` → **does this presenter handle this file?** (checked in
  registration order — the first to say yes wins).
- `mount(host, file, ctx)` → **draw yourself** inside the given element; return a
  small handle with a `dispose()`.
- *(optional)* `isResult` — `true` puts this presenter's files in the Results
  dropdown.
- *(optional)* `resultCategory(file, meta)` — the group heading the dropdown
  files sit under. Defaults to `displayName`. A presenter matching more than one
  workflow's outputs discriminates per file here — `trajectory` claims `.out`,
  `.molwatch.log` and geomeTRIC's `_geom_optim.xyz`, and names the engine that
  ran them.
- *(optional)* `absorbs(master, other, masterMeta, otherMeta)` — **"`master`
  subsumes `other`"**: both are result-class files in the SAME directory and
  `other` is a working part of the run `master` reports, so only the master
  gets a dropdown entry
  ([`results.md`](?doc=web/results.md) § 2.3). *`absorbs` is what makes one
  PySCF relaxation one menu line instead of five; it cannot express a
  five-directory transport ladder.*
- *(optional)* `coverWhileLoading` — `true` for a presenter whose first paint
  comes late — it fetches and mounts a 3D viewer: `structure`, `trajectory`,
  `spectra` — so the Results controller covers the panel until it announces
  its load ended ([`results.md`](?doc=web/results.md) § 3).

**`meta` is the server's answer about this file**, and it is the last argument
to `match`, `resultCategory` and `absorbs` alike: `{role, label, stage, parser,
engine, engine_words, noun}` from `/api/results/dir` ([`parse.md`](?doc=model/parse.md) § 5.5) — the
catalogue's role, *which run this file is part of and which rung*, the
registry's verdict, the engine that ran in the DIRECTORY, and the words a heading
is made of: the engine's (the engine table's `words`) and the calculation's
noun (the kind table's) — § 2's heading reads those two, never `engine`. A presenter that
has it prefers it to reading the filename, and for three of these there is no
filename answer at all:

- the **role** is the catalogue's own vocabulary rather than a run-output suffix
  spelled a second time here (`parse.md` R-RO1);
- **`label` and `stage`** come from reading the name back with the label the
  deck states (`runfiles.parse`), which is the only way the label/role boundary
  can be found — a role may contain `_` and so may a label
  ([`results.md`](?doc=web/results.md) § 2.3);
- the **engine** is a fact about the run directory that no filename carries.

**A run's viewer claims nothing without it** (2026-10-18): `trajectory`
claims a file the catalogue names — its `role` — that one of its three parsers
reads, the registry's `parser` (the progress log's, SIESTA's output's,
geomeTRIC's trajectory's): the role says the file is a run's of ours and not a
copy, the parser that it holds a run's steps. geomeTRIC's trajectory is the one
XYZ its reader is for, by its name ([`parse.md`](?doc=model/parse.md) § 4);
SIESTA's own `<label>.xyz` is read by `xyz` and a calculation's
`<label>.source.xyz`, a pair, by `structure-pair`, and neither is a run's
steps. The sidecar viewers (`spectra`, `fc-sweep`,
`bench-summary`, `transport`) claim on the registry's `parser`; a file no
viewer claims so is left to what its FORMAT says — a `.xyz` or `.pdb` no run
viewer claims is a geometry, the structure preview's, whether a catalogue row
names it or not; a `.json` or `.log` the text pane's. No suffix read off a
name stands in for the answer. `engine: "unknown"` is the directory declining to name one, which
reads the same as an answer without an engine: `trajectory`'s heading reads
the engine's words and the calculation's noun, both served with the folder
answer from the two tables (`engine_words`, `noun`) — *SIESTA optimization*,
*PySCF vibration* — and *Trajectory* without them — the file is
still named for what it IS, and neither the engine nor the kind is claimed.
No engine is guessed from a suffix: a guess files a SIESTA run under *PySCF
optimization* while the plot title, which asks the server, says SIESTA.

The registry's own surface is small: `register`, `pick` (the first presenter
whose `match` is true), `pickResult` (same but only presenters marked
`isResult` — the file picker uses this), `mount`, `list`, and
`createDefaultContext(host, onExportAsks)` — the standard `ctx` below, `onExportAsks` the page's hand for what a presenter's export takes (`exportAsks`). A `match` that
throws is logged and skipped, so one broken presenter can't jam the switchboard;
a `mount` that throws falls back to a clean error card in the panel.

**Every presenter reads and writes files through one shared reader.** `mount` is
handed a `ctx` with five helpers. Three touch files and all go through the
projects file layer ([`projects.md`](?doc=web/projects.md)) — `readFile`,
`readRange` (a byte window, for large files), and `writeFile` (timestamp-safe,
so a concurrent edit on disk is caught); the fourth, `showError`, just renders an
error card in the panel. Presenters never hand-roll their own `/api/files/*`
calls; that shared reader is the one file door. The fifth,
**`exportAsks(fn)`**, hands the page what the presenter shows that its
calculation's Export takes — `fn()` the values of its kind's number asks as
they are on screen (the vibration's laser, width and share, as its Raman
view applied them; `{}` while no laser is applied) — read by the page's one Export
bar as a button is pressed ([`results.md`](?doc=web/results.md) § 1.1)
*(the user, 2026-11-16: "Every kind" -- the Export the page's, in its top
line, drawn from the kind's rows)*. A presenter draws no Export of its own;
the page forgets what it handed over whenever it puts the presenter away.

## 3. How the switchboard runs

The Results tab's controller drives it. When you choose a file:

```mermaid
flowchart TB
    U["you pick a file on the Results tab"] --> CTRL["Results controller"]
    CTRL -->|"who shows a file named like this?"| REG["the registry (the switchboard)"]
    REG -->|"the matching viewer"| CTRL
    CTRL -->|"put away the old viewer, then mount the chosen one"| PANEL["the viewer, in the panel"]
    PANEL -->|"reads the file's bytes through the shared reader"| PROJ["projects.readFile / readRange"]
    PANEL --> OUT["draws it: 3D structure · trajectory movie · spectrum · bench sweep · I–V table · displacement sweep"]
```

1. The controller asks the registry which presenter matches the filename.
2. It **puts away** whatever was showing (calls the old handle's `dispose()` —
   dropping timers, listeners, and the old DOM) **before** mounting the new one.
3. It mounts the chosen presenter into the panel.
4. For a presenter that says its first paint comes late (`coverWhileLoading`:
   structure, trajectory, spectra) it shows a "parsing…" cover and lifts it
   when the presenter signals it has painted — or that it could not load its
   file, which it says in its own status line. The table viewers (bench
   sweep, transport, displacement sweep) draw at once and signal the same
   way, which drops the dropdown's "Parsing…" line. Every presenter, and the
   registry's error card, signals through the one door,
   `inspectorLifecycle.announceReady(name, detail)` (`lib/inspectors/
   lifecycle.js`), once the browser has painted.

**The markdown editor and the text pane never reach this panel.** They are
`isResult: false`, so the dropdown never lists them, and nothing mounts a
viewer here except the dropdown ([`results.md`](?doc=web/results.md) § 2.1 —
a double-click opens the sidebar's own file viewer). No other page loads the
registry, so they mount nowhere; they are kept registered by decision
(2026-09-28) until the user decides whether the markdown editor returns to the
Results tab.

The registry is a **Results-tab** switchboard. Other tabs mount their viewers
directly — the Modify/Spectra/Transport tabs call the MolView or spectra
mount themselves, and the **Documents tab renders markdown through a separate
shared renderer** (`markdown-render.js`), not through this registry.

## 4. Thin viewers over heavy engines

Six of the eight presenters are simple, but two — **trajectory** and
**spectra** — are *thin adapters* over big rendering engines:

- the **structure** presenter mounts the whole MolView viewer read-only in one
  call (it opens the file through the projects door, so labels and cell ride
  along) — no separate engine;
- the **trajectory** presenter fetches its panel layout and hands off to the
  trajectory engine (`lib/trajectory/core.js`) — which loads the frames, keeps
  polling while the job runs, and draws the 3D movie plus the energy/force and
  SCF plots;
- the **spectra** presenter hands off the same way to the spectrum engine
  (`lib/spectra/core.js`) — the chart and modes table, following a run still
  going until the run ends — a phase flag never stops it ([`spectra.md`](?doc=web/spectra.md) § 7);
- **bench-summary** is self-contained: it reads a sweep's `job-set.json`,
  renders the trials and a chart, and re-polls on its own cadence;
- **transport** is self-contained too: for a transport calculation's
  `task.json` it asks `/api/transport/record`, which composes the record from
  the rungs as they are now, and draws the report — T(E), DOS, the I–V, each
  rung's state with the ladder's chip and its convergence — once; while a
  point's digest is being read it asks that reading's line again every 2 s,
  and fetches the record again when the reading ends
  ([`results.md`](?doc=web/results.md) § 2.5);
- **fc-sweep** likewise: for a `<label>.fc-sweep.json` it asks
  `/api/spectra/sweep`, which reads the record through its reader, and draws
  the stages' and modes' tables, once, each stage without a result in the
  words the route serves beside it — a record of another version is read
  by key, its notes shown in the page's notifications, and one that does
  not read is that reader's refusal, shown in its words (bench-summary, transport and
  fc-sweep build their elements through one shared helper, `lib/dom.js`);
- **source** (plain text) and **markdown** are small and self-contained.

The two engines are large enough to be their own subject — this doc names them
and stops there; their internals belong with the Results/Spectra tab docs.

## 5. A worked example — open a `.molwatch.log`, watch the movie

1. You pick `run_1.molwatch.log` in the Results file dropdown.
2. The controller asks the registry "who handles this?". It checks each viewer's
   `match` in order; the **trajectory** viewer (registered before the generic
   text viewer, so it wins) says yes, because the directory's answer names the file's role and its parser (§ 2) — a name alone matches nothing.
3. The controller shows a "parsing…" cover, puts away whatever was mounted, and
   hands the panel to the trajectory viewer.
4. That viewer is a thin wrapper: it fetches its panel layout and calls the
   trajectory engine to draw.
5. The engine loads the frames, then checks for new ones every 15 seconds,
   drawing the 3D movie + the energy/force plots + the SCF-progress row. It
   signals "ready", the cover lifts, and the movie plays — updating live as the
   running job writes more frames.

(Contrast: pick `input.fdf` and no special viewer claims it, so the catch-all
text viewer gives you a plain scrollable pane.)

## 6. Adding a new viewer

Because the registry dispatches on each presenter's own `match` rule, adding a
new file type is **one new presenter module plus one `register` call** — no
editing a central list. A presenter that wants a slot in the Results dropdown
sets `isResult: true` and gives a `resultCategory`.

## 7. What is ES-module-converted, and what isn't

This module is the file-viewer registry. Its current state:

| File | Today |
|---|---|
| `structure.js`, `spectra.js`, `transport.js` | hybrid — modules that import, but register via the global |
| `lib/trajectory/core.js` (engine) | hybrid — imports MolView, publishes a global |
| `registry.js`, `_partial_inspector_factory.js`, `lifecycle.js`, `trajectory.js`, `bench-summary.js`, `fc-sweep.js`, `markdown.js`, `source.js` | classic scripts |
| `lib/spectra/core.js` (engine) | classic script |

So four of the module's **thirteen** files — the **eleven** in
`lib/inspectors/` and the **two** engines outside it — import as modules
(still global-registered = hybrid), and the rest are classic; `plans/plan.md`
holds no item converting them or renaming `inspectors`.

> *`lifecycle.js` is not a presenter — it is the mount/listen/dispose helper
> both engine cores share; a list of files is never written from a list of
> viewers.*

## 8. Test map

- `test_inspector_registry_e2e.py` — which viewer each kind of file opens in,
  is listed by and is headed under, asked of the live page in the order it
  registered the presenters (`tests/data/presenters.toml`, § 1–§ 2, a row for
  every presenter's answer in § 1's table); and the mount/dispose lifecycle.
- `test_results_blueprint.py` — the page and its partials as served.
- The structure/trajectory/spectra viewers are covered by their own viewer and
  engine tests.
