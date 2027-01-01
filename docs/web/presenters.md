# Presenters — picking the right viewer for a file

**Role:** contract
**Domain:** web
**Companions:** [`web/molview.md`](?doc=web/molview.md) — the structure viewer one
presenter mounts; [`web/projects.md`](?doc=web/projects.md) — the file layer, whose
structure door (`parser.openMolecule`) that presenter reads through; [`web/results.md`](?doc=web/results.md) — the Results tab that *uses* this
registry (its file picker and viewer state live there);
[`web/trajectory.md`](?doc=web/trajectory.md) and
[`web/spectra.md`](?doc=web/spectra.md) — the two large viewers two presenters
wrap.

When you open a file on the **Results** tab, something has to pick the right way
to show it — a 3D structure for a `.xyz`, a trajectory movie for a
`.molwatch.log`, a spectrum for a `.spectra.json`, a sweep summary for a
`job-set.json`, a transport report for a transport calculation's `task.json`, a displacement sweep for
a `.fc-sweep.json`. This module is that switchboard: a small **registry** of
**presenters**, one per file type, and the rule that picks the matching one and
mounts it.

> **In the code** this module is `window.molbuilder.inspectors` (in
> `lib/inspectors/`), and most of its files are classic scripts; `structure.js`,
> `spectra.js`, `transport.js` and the trajectory viewer's core import as
> modules but register through the global — **hybrids** (§ 7).
> [`plans/plan.md`](?doc=plans/plan.md) holds no item for the rename or the
> conversion. This doc uses the name **presenter**, because "inspector"
> collides with `mountInspector` inside the two large viewers and with the
> viewers' own inspect panels; where it points at code it uses the
> `inspectors` names.

## 1. The pieces — a switchboard and six viewers

The **registry** is the switchboard. Each **presenter** is a small self-contained
viewer for one kind of file. Today there are six:

| Presenter | The file you open | The viewer you get | Shows in the Results dropdown? |
|---|---|---|---|
| `structure` | `.xyz`, `.pdb` | a read-only 3D structure (the MolView viewer) | yes — *Structure* |
| `trajectory` | `.molwatch.log`, `.out`, `_geom_optim.xyz` | a trajectory **movie** + energy/force plots + SCF progress | yes — the engine's words and the calculation's noun, *SIESTA optimization* / *PySCF vibration*; else *Trajectory* (§ 2) |
| `spectra` | `.spectra.json` | a modes table, the mode's animation and a **chart** — the spectrum where a strength was computed, the mode positions where none was (a SIESTA result; [`web/spectra.md`](?doc=web/spectra.md) § 2) | yes — *Vibrational spectrum* (either engine's) |
| `bench-summary` | `job-set.json` (exact basename) | a **bench sweep** summary + chart, polled | yes — *Benchmark sweeps* |
| `transport` | a transport calculation's `task.json` (the registry's `transport-task` parser; `<label>.transport.json` is `summarize`'s copy, opened as a file) | the transport **report**, composed on read: T(E) per channel, DOS and PDOS, the I–V, each stage's convergence and the provenance chain ([`web/results.md`](?doc=web/results.md) § 2.5) | yes — *Transport* |
| `fc-sweep` | `*.fc-sweep.json` | a SIESTA vibration's **displacement sweep**: each force-constant stage — what it varied (with units), the displacement used, its stationarity, modes and SIESTA, its own files, and its run's state where that run is not *complete* — each mode's frequency per stage with the change, the shapes' overlap and the mode it matched, the force-constant changes, and the stages without a result with their state ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.9) | yes — *Spectrum* |

*The first column is the `name` each presenter registers under. Which of
them each kind of file opens in, is listed by and is headed under is asked of
the live Results page, in the order the page registered them — rows of
`tests/data/presenters.toml`; this table is kept true by review.* A file in
no row opens in no viewer — SIESTA's `.ANI` among them: its steps are the
run's, which `trajectory` shows from the run's log.

Each marks itself as a *result*, so it shows up in the Results tab's file
dropdown; an input, a log or a README is in no row, and opens in the sidebar's
own file viewer.

> *`trajectory` and `spectra` are built by `makePartialInspector`, which
> sets `isResult` and `coverWhileLoading` to `true`, so the flags are not in
> `trajectory.js`'s or `spectra.js`'s own code — the factory adds them; the
> count here is what the registry answers.*

> A calculation's stages and runs are each a folder of their own. A
> calculation root lists them in its ladder and opens a picked run in place
> ([`web/results.md`](?doc=web/results.md) § 2.4); no presenter merges folders
> — the transport report composes its record from the stages on read (§ 4).
> The picker asks `GET /api/results/dir` what is in a folder (over
> `parse.dirs`; [`web/results.md`](?doc=web/results.md) § 2.3), and what
> reaches a presenter as `meta` is that answer.

## 2. How a viewer is chosen — the presenter contract

The registry doesn't hard-code the file types. Each presenter is a small object
that declares four things (and four optional ones), and calls `register` once:

- `name` — a unique key.
- `displayName` — the presenter's own name.
- `match(file, meta)` → **does this presenter handle this file?** (checked in
  registration order — the first to say yes wins).
- `mount(host, file, ctx)` → **draw yourself** inside the given element; return a
  small handle with a `dispose()`.
- *(optional)* `isResult` — `true` puts this presenter's files in the Results
  dropdown.
- *(optional)* `resultCategory(file, meta)` — the group heading the dropdown
  files sit under, and the name the header gives the file it opens (the kind
  beside the folder, [`web/results.md`](?doc=web/results.md) § 1): one name for
  one file in the menu and the header *(the user, 2026-12-21)*. Defaults to
  `displayName`. A presenter matching more than one
  workflow's outputs discriminates per file here — `trajectory` claims `.out`,
  `.molwatch.log` and geomeTRIC's `_geom_optim.xyz`, and names the engine that
  ran them.
- *(optional)* `absorbs(master, other, masterMeta, otherMeta)` — **"`master`
  subsumes `other`"**: both are result-class files in the SAME directory and
  `other` is a working part of the run `master` reports, so only the master
  gets a dropdown entry
  ([`web/results.md`](?doc=web/results.md) § 2.3). *`absorbs` is what makes one
  PySCF relaxation one menu line instead of five; it cannot express a
  five-directory transport ladder.*
- *(optional)* `coverWhileLoading` — `true` for a presenter whose first paint
  comes late — it fetches and mounts a 3D viewer: `structure`, `trajectory`,
  `spectra` — so the Results controller covers the panel until it announces
  its load ended ([`web/results.md`](?doc=web/results.md) § 3).

**`meta` is the server's answer about this file**, and it is the last argument
to `match`, `resultCategory` and `absorbs` alike: `{role, label, stage, parser,
engine, engine_words, noun}` from `/api/results/dir` ([`model/parse.md`](?doc=model/parse.md) § 5.5) — the
catalogue's role, *which run this file is part of and which stage*, the
registry's verdict, the engine that ran in the DIRECTORY, and the words a heading
is made of: the engine's (the engine table's `words`) and the calculation's
noun (the kind table's) — § 2's heading reads those two, never `engine`. A presenter that
has it prefers it to reading the filename, and for three of these there is no
filename answer at all:

- the **role** is the catalogue's own vocabulary rather than a run-output suffix
  spelled a second time here ([`model/parse.md`](?doc=model/parse.md) R-RO1);
- **`label` and `stage`** come from reading the name back with the label the
  deck states (`runfiles.parse`), which is the only way the label/role boundary
  can be found — a role may contain `_` and so may a label
  ([`web/results.md`](?doc=web/results.md) § 2.3);
- the **engine** is a fact about the run directory that no filename carries.

**A run's viewer claims nothing without it** (2026-10-18): `trajectory`
claims a file the catalogue names — its `role` — that one of its three parsers
reads, the registry's `parser` (the progress log's, SIESTA's output's,
geomeTRIC's trajectory's): the role says the file is a run's of ours and not a
copy, the parser that it holds a run's steps. geomeTRIC's trajectory is the one
XYZ its reader is for, by its name ([`model/parse.md`](?doc=model/parse.md) § 4);
SIESTA's own `<label>.xyz` is read by `xyz` and a calculation's
`<label>.source.xyz`, a pair, by `structure-pair`, and neither is a run's
steps. The sidecar viewers (`spectra`, `fc-sweep`,
`bench-summary`, `transport`) claim on the registry's `parser`; a file no
viewer claims so is left to what its FORMAT says — a `.xyz` or `.pdb` no run
viewer claims is a geometry, the structure preview's, whether a catalogue row
names it or not; a `.json` or `.log`, no viewer's. No suffix read off a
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

**Every presenter reads its file through its own door** — the structure through
`projects.parser.openMolecule`, the others through their routes — and never
hand-rolls an `/api/files/*` call. `mount` is handed a `ctx` with two helpers:
`showError`, which renders an error card in the panel, and
**`exportAsks(fn)`**, hands the page what the presenter shows that its
calculation's Export takes — `fn()` the values of its kind's number asks as
they are on screen (the vibration's laser, width and share, as its Raman
view applied them; `{}` while no laser is applied) — read by the page's one Export
bar as a button is pressed ([`web/results.md`](?doc=web/results.md) § 1.1)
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
    PANEL -->|"reads the file through its own door"| PROJ["its route, or the structure door"]
    PANEL --> OUT["draws it: 3D structure · trajectory movie · spectrum · bench sweep · I–V table · displacement sweep"]
```

The controller picks the presenter, puts the old one away (`dispose()`)
before it mounts the new one, and covers the panel for a presenter whose
first paint comes late; every presenter signals when it has painted through
one door — [`web/results.md`](?doc=web/results.md) § 3.

The registry is a **Results-tab** switchboard. Other tabs mount their viewers
directly — the Molbuilder, Spectrum and Transport tabs call the MolView or spectra
mount themselves, and the **Documents tab renders markdown through a separate
shared renderer** (`markdown-render.js`), not through this registry.

## 4. Thin presenters over the two large viewers

Four of the six presenters are simple, but two — **trajectory** and
**spectra** — are *thin adapters* over large viewers of their own:

- the **structure** presenter mounts the whole MolView viewer read-only in one
  call (it opens the file through the projects door, so labels and cell ride
  along) — no separate viewer;
- the **trajectory** presenter fetches its panel layout and hands off to the
  trajectory viewer (`lib/trajectory/core.js`) — which loads the frames, keeps
  polling while the job runs, and draws the 3D movie plus the energy/force and
  SCF plots;
- the **spectra** presenter hands off the same way to the spectrum viewer
  (`lib/spectra/core.js`) — the chart and modes table, following a run still
  going until the run ends — a phase flag never stops it ([`web/spectra.md`](?doc=web/spectra.md) § 7);
- **bench-summary** is self-contained: it reads a sweep's `job-set.json`,
  renders the trials and a chart, and re-polls on its own cadence;
- **transport** is self-contained too: for a transport calculation's
  `task.json` it asks `/api/transport/record`, which composes the record from
  the stages as they are now, and draws the report — T(E), DOS, the I–V, each
  stage's state with the ladder's chip and its convergence — once; while a
  point's digest is being read it asks that reading's line again every 2 s,
  and fetches the record again when the reading ends
  ([`web/results.md`](?doc=web/results.md) § 2.5);
- **fc-sweep** likewise: for a `<label>.fc-sweep.json` it asks
  `/api/spectra/sweep`, which reads the record through its reader, and draws
  the stages' and modes' tables, once, each stage without a result in the
  words the route serves beside it — a record of another version is read
  by key, its notes shown in the page's notifications, and one that does
  not read is that reader's refusal, shown in its words (bench-summary, transport and
  fc-sweep build their elements through one shared helper, `lib/dom.js`).

The two large viewers are their own subject — this doc names them and stops
there; their internals belong to [`web/trajectory.md`](?doc=web/trajectory.md)
and [`web/spectra.md`](?doc=web/spectra.md).

## 5. A worked example — open a `.molwatch.log`, watch the movie

1. You pick `run_1.molwatch.log` in the Results file dropdown.
2. The controller asks the registry "who handles this?". It checks each
   presenter's `match` in order; the **trajectory** presenter says yes,
   because the folder answer names the file's role and its parser (§ 2) — a
   name alone matches nothing.
3. The controller shows a "parsing…" cover, puts away whatever was mounted, and
   hands the panel to the trajectory presenter.
4. That presenter is a thin adapter: it fetches its panel layout and calls the
   trajectory viewer (`lib/trajectory/core.js`) to draw.
5. The trajectory viewer loads the frames, then checks for new ones every 15 seconds,
   drawing the 3D movie + the energy/force plots + the SCF-progress row. It
   signals "ready", the cover lifts, and the movie plays — updating live as the
   running job writes more frames.

(Contrast: `input.fdf` is claimed by no viewer, so the dropdown does not list it;
a double-click opens it in the sidebar's own file viewer.)

## 6. Adding a new viewer

Because the registry dispatches on each presenter's own `match` rule, adding a
new file type is **one new presenter module plus one `register` call** — no
editing a central list. A presenter that wants a slot in the Results dropdown
sets `isResult: true` and gives a `resultCategory`.

## 7. What is ES-module-converted, and what isn't

This module is the file-viewer registry. Its own files' state (every
module's status: [`web/overview.md`](?doc=web/overview.md) § 6):

| File | Today |
|---|---|
| `structure.js`, `spectra.js`, `transport.js` | hybrid — modules that import, but register via the global |
| `lib/trajectory/core.js` (the trajectory viewer) | hybrid — imports MolView, publishes a global |
| `registry.js`, `_partial_inspector_factory.js`, `lifecycle.js`, `trajectory.js`, `bench-summary.js`, `fc-sweep.js` | classic scripts |
| `lib/spectra/core.js` (the spectrum viewer) | classic script |

So four of the module's **eleven** files — the **nine** in
`lib/inspectors/` and the **two** large viewers' cores outside it — import as modules
(still global-registered = hybrid), and the rest are classic; [`plans/plan.md`](?doc=plans/plan.md)
holds no item converting them or renaming `inspectors`.

> *`lifecycle.js` is not a presenter — it is the mount/listen/dispose helper
> both large viewers' cores share; a list of files is never written from a list of
> viewers.*

## 8. Test map

- `test_inspector_registry_e2e.py` — which viewer each kind of file opens in,
  is listed by and is headed under, asked of the live page in the order it
  registered the presenters (`tests/data/presenters.toml`, § 1–§ 2, a row for
  every presenter's answer in § 1's table, the heading asked of
  `resultsFilePicker.headingOf`); the header naming the file on screen by its
  heading as it opens, after a tab return and after a sidebar walk, on a real
  SIESTA relaxation (`::test_the_header_names_the_file_on_screen_as_the_menu_heads_it`);
  and the mount/dispose lifecycle.
- `test_results_blueprint.py` — the page and its partials as served.
- The structure, trajectory and spectra viewers are covered by their own
  tests.
