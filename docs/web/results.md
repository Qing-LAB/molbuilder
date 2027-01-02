# Results tab — opening a finished calculation

**Role:** contract
**Domain:** web
**Companions:** [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) (a run of points: its words, data, operations and doors); [`web/presenters.md`](?doc=web/presenters.md) — the registry that
picks the viewer (this tab drives it); [`web/trajectory.md`](?doc=web/trajectory.md) and [`web/spectra.md`](?doc=web/spectra.md) — the two
heavy viewers this tab hosts (their own docs); [`web/bench-summary.md`](?doc=web/bench-summary.md)
— the bench sweep's page, which this tab also hosts; [`web/projects.md`](?doc=web/projects.md)
— the sidebar's file layer, which sets this tab's scope; [`model/parse.md`](?doc=model/parse.md)
§ 5 — the folder answer behind `/api/results/dir`, this tab's primary server
call; [`web/web-api.md`](?doc=web/web-api.md) — that route, plus `/api/watch/*` and
`/api/system/load`.

You ran a calculation; you open it on the **Results** tab. The tab is a
**dispatch shell**: a file picker across the top, and one panel below that
becomes *whatever viewer fits the file you picked* — a 3D structure, a trajectory
movie, a spectrum, a bench sweep, a transport run's I–V table, or a vibration's
displacement sweep. The tab draws no file itself — every file
type is a viewer's — only the Run panel (§ 3a) and the server-load strip (§ 6).

## 0. The tab as a system — read this first

**What it is.** You open a folder; the tab shows the result that folder holds,
in the way that kind of result is read. It is three parts in a row: the
**server** says what the folder is and what each file in it is; the **picker**
lists what can be opened and opens the folder's own result; a **presenter** —
one per kind of result — shows it.

```mermaid
flowchart LR
  F["the folder's files<br/>each one aspect of the calculation,<br/>at one stage of its life"] --> R["one reader per file<br/>parse/, the registry"]
  R --> D["the folder answer — runs.folder_answer:<br/>what the folder IS, which file is<br/>its result, what each file is"]
  D --> API["GET /api/results/dir"]
  API --> P["the picker: lists the openable files,<br/>opens the folder's result"]
  P --> C["the controller: picks the presenter<br/>for that file, mounts it"]
  C --> V["the presenter: fetches its own data,<br/>read through the same registry"]
```

### 0.1 Each kind of folder, and what it is shown as

| the folder is | the picker opens | shown by | its data |
|---|---|---|---|
| **one run** — a run's own folder (`run-<n>`) | the run's result: its product if it made one (a spectrum, an optimized structure), else the engine's output (`<label>_<stage>.out`; a PySCF run's stdout no parser claims, so its progress log opens — [`model/parse.md`](?doc=model/parse.md) § 5.5), else its progress log (§ 2.3) | the viewer for that file — trajectory (steps, energy, forces, SCF, how the run ended), spectra or structure | `/api/watch/*` parses the one file through the registry ([`web/trajectory.md`](?doc=web/trajectory.md)) — a force-constant call continued over runs, each of its runs' outputs by that run's own parser, joined by floor 6's view over the run door, `runstatus.point_steps` ([`web/trajectory.md`](?doc=web/trajectory.md) § 4); `/api/spectra/*`; the structure's file door |
| **a run of points' root** — a SIESTA vibration's `run-<n>/`, holding its calls' folders ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 2); a bias sweep's `run-<n>/`, holding its points' ([`engines/transport.md`](?doc=engines/transport.md) § 2a.11) | the run's own result where its root holds one — a vibration's spectrum, written by the run's result writer once its force constants are in hand ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8) — and until then the result of the point at work (§ 3a); the run's index — every run of points' one, offered by its registry parser `run-points-json` ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 2.3) — and its notification record listed beside it as aspects, never opened first; each point's folder opens as one run | the spectra viewer, or the point's own; the Run panel of the point at work, under the run's count (§ 3a) | as one run's; the run of points' view (§ 0.2) |
| **a stage's folder** — `<nn>_<stage>/`, holding its runs | **the stage's result** — its newest run's, read through `continuation.stage_shown`, its state first ([`model/parse.md`](?doc=model/parse.md) § 5.2, the one home of what it opens); where it is missing, its pair's `no_result` sentence, why and the way on (§ 2.4); each run's folder listed beside it, opened as one run when picked | the viewer for that result, as the run's folder shows it | `/api/results/dir` → the stage's view (`jobset/runstatus.py`, `views_of`) over `continuation.stage_shown` |
| **a calculation root** | a result file at the root if it holds one, **beside** the **ladder** — each stage's state and **every run of the calculation**, any of which is opened here when picked (§ 2.4) | the ladder card, and the picked run's presenter | `/api/results/dir` → `ladder` (`jobset/runstatus.py`) |
| **a benchmark** | its `job-set.json` (`kind: sweep` — a ladder's `job-set.json` is not openable) | the bench summary: its trials compared ([`web/bench-summary.md`](?doc=web/bench-summary.md)) | `/api/bench/summary` (`jobset/summarize.py`) |
| **a transport calculation** | its **`task.json`** — the description is the report's handle, as a benchmark's `job-set.json` is (the registry's `transport-task` parser claims only a transport calculation's); `<label>.transport.json` is `summarize task`'s copy for the command line; no viewer here lists it, and the sidebar's file viewer shows it. A **transmission run's** result is this report at its point, as its kind's record declares ([`execution/architecture.md`](?doc=execution/architecture.md) § 3.3): its ladder row opens the report with that bias selected (§ 2.4), and so does the run's own folder — the run door answers it with the calculation's `task.json`, the run of points' view with the point (§ 2) | the transport report: each stage's state (the ladder's own answer, its chip and detail), the I–V table, each point pending or failed in its run's words, and what is not drawn | `/api/transport/record` — composed on read from the stages as they are now ([`engines/transport-results.md`](?doc=engines/transport-results.md) § 11), never the copy `summarize task` wrote |
| **a SIESTA vibration with a displacement sweep** | its `<label>.fc-sweep.json`, once `summarize task` has written it | the sweep: each force-constant stage and what it varied, each mode's frequency per stage, the force-constant changes, the paths of each stage's own files ([`engines/vibration.md`](?doc=engines/vibration.md) § 5.9) | `/api/spectra/sweep`, the record read through its reader |
| **a folder no calculation claims** — the page says *not marked as part of a calculation* | nothing: no file in it is claimed as a run's, so none opens on its own — the files a viewer shows read alone are listed, and you pick one ([`model/parse.md`](?doc=model/parse.md) § 5.0); a vibration result there, in no run, is refused by the Spectra page's load, its way on said ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1) | as above, for the file picked | as above |
| **a folder whose own record does not read** — its `calcdir.json`, or its calculation's description | as a folder no calculation claims: none of its files opens on its own, and you pick one — but the page says that record's words where it says what the folder is (`place.says`), never *not marked* ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1) | as above | as above |
| **a device run's `tsgf/`** (role `scratch`, [`engines/transport.md`](?doc=engines/transport.md) § 2a.11) | nothing: the page says *the engine's scratch of the run above*, and the sidebar lists what it holds; no file in it opens | — | — |
| **a transmission point's `shared/`** (role `shared`, [`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 8) | the point's report, as the point above it opens: the sidebar says *the energies this point shares with* the point its `.copied-from` names | — | — |

**A result is opened at its stage** *(the person, 2026-12-31: "nobody
knows which is the right level of dir to open")*: the stage's folder opens
the stage's result, and the ladder's row for the stage says it in one line
(§ 2.4), so a run continued over runs is looked at where it evolves, never
by guessing which run holds what. A run's folder stays for looking into
one run — its calls or points, its files, how it ended.

**A single run and a higher-level report are different by nature.** A run is
reported from its own files. One exception: a force-constant call continued
over runs shows the call's frames from the runs before it too, since they
are one calculation; the rest of its report — its output file, its state,
how it ended — is its own ([`web/trajectory.md`](?doc=web/trajectory.md) § 4). A ladder, a benchmark and a transport calculation
are built from their stages or trials, each by its own presenter, and each
answers its own question — *which stage is next*, *which setting is fastest*,
*what is the conductance*. They are never merged into one report.

### 0.2 How it is built

| part | module | what it does |
|---|---|---|
| the folder answer | `runs.py` — the run door's `folder_answer`, of the one folder ([`execution/architecture.md`](?doc=execution/architecture.md) § 3.2, floor 2); each field with its reader, [`model/parse.md`](?doc=model/parse.md) § 5.0 | where the folder is (`place`, from `runs.place_of` over `calcdirs.where`: run · container · scratch · not marked; its calculation, what it is, and the stage, run, trial and point it sits in, the point as its folder — [`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.4a, *Where am I*), its engine (the description's), the file to open (`openable`, the run the folder speaks for at its result) — a transmission run's, its calculation's report, with that report's own row (`report`, § 2); for a run, its `status` (§ 0.4) and its `record` (§ 3a); per file, its whole path, its role, label, stage, whether a parser reads it (`parser`) and what it is (`about`, § 3b) |
| the views | `jobset/runstatus.py`, floor 6 — `views_of`, the one door that says which views a folder is read with ([`execution/architecture.md`](?doc=execution/architecture.md) § 3.2), over the run door and a run of points' rows (`continuation.point_rows`); `point_steps`, a force-constant call continued over runs read whole ([`web/trajectory.md`](?doc=web/trajectory.md) § 4) | at a calculation root, the **ladder** (`jobset_status`, each stage's every run inside it, § 2.4); at a stage's folder, **the stage's result** (`stage`: `continuation.stage_shown`, and where it holds none the kind's `no_result`, § 0.1); at a run of points' root and each of its points' folders, the **run of points' view** (`points_view`): its state and count, the point at work with its record and the file it opens, what the run opens (§ 3a); at a folder of a stage with points, **the point it is** (`point_of`, § 2) |
| the route | `web/blueprints/results.py::api_results_dir`, floor 7 | the folder answer **whole**, and beside it what `views_of` answers — `ladder`, `points`, `point`, `stage`; it lists no field of either and decides no view, so a field a door adds reaches the page with nothing changed here |
| the picker | `lib/results/file-picker.js` | scans the folder the sidebar scopes, drops files nothing can read and files no presenter calls a result, opens `openable` — at a run of points' root, the view's `points.opens`; at a stage's folder, the view's `stage.opens` — the file's row, listed first in the menu as the file the folder opens from outside itself, as the point at work's is — and where it is `null`, the view's `stage.no_result` said (§ 0.1) — and announces the choice with `place`, `ladder`, `points`, `point`, `record`, `no_result` (at a stage's folder, its newest run's), the folder's `files` and where the file lies by the answer (`lies`: one of the folder's files, the report it opens, the point at work's file, a run picked off the ladder, the stage's newest run's result) |
| the file card | `lib/results/file-card.js` (§ 3b) | what the file in hand is — the dropdown's, or one clicked in the sidebar inside the folder whose files the card holds (after a run is picked off the ladder, that run's folder): what it holds and who wrote it, or *not written by molbuilder* |
| the Run panel | `lib/results/run-panel.js` (§ 3a) | the run the folder's files came from — its `record` — above whichever presenter is mounted; what it shows at a stage's folder, and where it is hidden, § 3a's |
| the controller | `results/viewer.js` | picks the presenter for the announced file, disposes the old one, mounts the new one; with nothing to show, the card that says what the folder is, and its ladder |
| the presenters | `lib/inspectors/*.js`, through `registry.js` ([`web/presenters.md`](?doc=web/presenters.md)) | one per kind of result; each loads its own data |
| their data | trajectory: `/api/watch/load`, `/api/watch/data` (`watch.py`) · spectra: `/api/spectra/*` · bench: `/api/bench/summary` · transport: `/api/transport/record`, composed on read · the displacement sweep: `/api/spectra/sweep` | each reads its file through the registry — the readers the rest of molbuilder uses ([`model/parse.md`](?doc=model/parse.md)); the displacement sweep's page asks its record's reader, the registry's `fc-sweep-json`, so a record of another version is read by key, its notes shown in the page's notifications, and one that does not read is the page's refusal in its words, never drawn as current |

### 0.3 The rules that keep it right

- **A run's files do not conflict.** Each is the same calculation reporting
  one aspect at one stage of its life — the deck what was asked, `run.json`
  that it was sent, the engine's output its own account, the monitor the
  machine's, `.concluded` the exit — and the catalogue (`runfiles.WRITTEN`)
  says which is which. Two files stating related facts are two aspects, not
  two answers to reconcile.
- **One reader per file, one presenter per kind of result** — not one
  presenter for everything, and never a second reader beside a file's own.
- **The folder's kind decides its report.** A run's report is not a ladder's,
  a benchmark's or a transport calculation's, and none is built from another.
- **The server says what a file is; the browser does not guess from its
  name** (§ 2.3).
- **The page shows what it is sent, and composes no path.** Every path the
  page opens or sends back is whole — a file's, a run's folder, the file a
  ladder row opens, the deck a record names: the absolute path the server
  resolves a request's path to — so the page joins none to another; a name it
  only shows (a run's `run-0`, a stage's folder) stays a name. **It knows where
  a file lies by the answer it holds, never by a path's prefix or a base
  name**: a file of the folder is one of its `files`, the report is the
  `report` row, the point at work's file its own row, a picked run's folder
  its row's `dir`; a row that opens its calculation's report says so
  (`opens_report`). Its own translations are MolView's frame display, the
  one wording of a point (`lib/results/point-words.js`, § 2.5, *Frames*), and a path
  it only shows, from the projects folder as the sidebar names it
  (`projects.relativeToProjects`). Which
  presenter shows a file stays the presenter registry's ([`web/presenters.md`](?doc=web/presenters.md)).

### 0.4 How a run is doing — where the page shows it

- **`status`**, on the same answer — how the run is doing, `run_status` with
  the run's launch record
  ([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2) —
  is served; the page reads not this field but the run record's
  `verdict.state`, the same `run_status`, and shows it as the Run panel's
  verdict (§ 3a). The trajectory viewer's badge shows the run's state as the
  server sends it with the file (§ 4.1); only a file that belongs to no run
  shows its own ending.

## 1. What the page is

`/results` renders a template and does the rest in the browser. Its controller
(`results/viewer.js`) owns one mount point (`#inspector-host`) and one live
viewer handle; on each selection it **picks** the viewer for the file,
**disposes** the previous one and **mounts** the new one. Beside that it draws
the header readout — the folder, the kind (the file's heading in the
dropdown, [`web/presenters.md`](?doc=web/presenters.md) § 2), and the
calculation's Export (§ 1.1) — the loading cover, and — at a calculation root — the
ladder card, a run picked off it opened in place (§ 2.4). All the file-type knowledge lives in the
viewers (the "presenters", [`web/presenters.md`](?doc=web/presenters.md)), not here —
so adding a result type is a new presenter module, never an edit to this
controller.

```mermaid
flowchart TD
  U["you pick a file (the dropdown opens the one<br/>the server calls this directory's result)"] --> EV["a file-selected event"]
  SC["the folder's scan"] -. "its run record" .-> RP["the Run panel (§ 3a)"]
  EV --> CTRL["results/viewer.js — dispose the old viewer, mount the new one"]
  CTRL -->|"who shows a file named like this?"| REG["the presenter registry"]
  REG --> ENG["the matching viewer renders into the one panel"]
  ENG --> S["a 3D structure · a trajectory movie + plots · a spectrum + modes · a bench sweep · an I–V table · a displacement sweep"]
  ENG -. "if the run is still going" .-> POLL["it polls for new data — every 15s (trajectory) / 2s (spectra)"]
  POLL -. "new data" .-> ENG
```

### 1.1 The calculation's Export, in the top line

*(The user, 2026-11-16: "Every kind" -- one Export bar, the Results page's
own.)* **Whatever the selection shows — a calculation's root, a run, a
result file — the top line carries its calculation's Export**, beside the
folder and the kind, when the calculation's kind exports: a transport
calculation, a vibration, an optimization. The controller asks the
calculation's offer for the selection's path (`GET /api/export/offer`,
[`model/datafiles.md`](?doc=model/datafiles.md) § 5a) and draws the one bar
(`projects.exportBar`, what it holds [`web/projects.md`](?doc=web/projects.md)
§ 5). A selection in no calculation, or in one whose kind exports nothing,
has none; an offer that did not read is said in its place. **One bar stays while the selection stays in its calculation**, what its last export said beside it, and it exports the selection on screen, which the controller hands over as it does what a viewer shows below (`at`). **What a viewer shows that the export takes
is the viewer's to hand over** (`ctx.exportAsks`, what each viewer hands,
[`web/presenters.md`](?doc=web/presenters.md) § 2) — read as a button is
pressed, so the export is of what is on screen. The bar is put away with the
selection: a newer selection's answer replaces it, and a viewer put away
takes what it handed over with it.

### 1.2 Each chart's own Export

*(The user, 2026-11-17: "Own menu, always seen"; "Server, one composition"; "Go ahead"; "need clear api separation instead of code directly inserted everywhere".)* **Every chart drawn
through the plot box with a name carries an *Export ▾* button, always
shown, at the right of a strip of its own above the drawing**
*(the user, 2026-11-19: "think of where the best to put the export button so it
will not overlap")* — the drawing starts below the strip, so the button covers
nothing the chart draws at its top: Plotly's toolbar, a pointer readout, a
curve (`lib/chart-export.css`). *Picture* — PNG or SVG, the chart as it stands on
screen (Plotly's own image of it); *Data* — NetCDF or CSV, the numbers the
chart draws now, after the person's choices (a frame, a voltage, one frame
or all), **exactly as drawn**: a residual's absolute value as its log axis
plots it, a polarized point's T↑ + T↓ as the curve is, each column's words
saying how it was made. Curves the legend hides are in it, flagged hidden.
**Plotly's toolbar is shown, on hover** — zoom, pan, zoom in and out,
autoscale, reset — less its picture button, a chart's picture being its
Export's, and less box and lasso select, no chart here acting on a selection,
and its logo and its share button, each a way off the page (the share button
sends the chart's numbers to Plotly's cloud): the plot box's rule
(`lib/plot-box.js`), and the sealed spectrum's own ([`web/spectrumchart.md`](?doc=web/spectrumchart.md) § 5.3).
**The chart table's thirteen charts**: the
trajectory viewer's energy, largest force, SCF energy and residuals; the
transport report's T(E), DOS, I–V and convergence card (which draws the SCF
energy and residuals again); the vibration's spectrum, orbital levels and
thermochemistry over temperature and in parts; the bench sweep; the Load
card's chart, under the Run panel (§ 3a).

**One exporter, one table, one writer — a chart only says what it draws:**

| part | where | knows |
|---|---|---|
| the button, the picture, reading the curves, sending them | `lib/chart-export.js` | no chart |
| what each kind of curve is — its name, units and words, and its x's | the chart table, `data/chart_table.toml` (`chartdata`) | no page |
| the file | `POST /api/export/chart`, `chartdata.export` through the data-file framework ([`model/datafiles.md`](?doc=model/datafiles.md) § 5b) | the table |
| a chart | its own drawing code | its name, the selection it was drawn from and the person's choices, handed to the one draw it makes (`plotBox.draw(el, traces, layout, config, {chart, path, chosen})`); each curve's tag, on the curve it builds (`tag`); a threshold's tag, through the one threshold door (`thresholdMark(…, tag)`); where Plotly does not hold its data, or holds it in another unit than its chart-table x, `data()`, and a sealed drawing's `picture(fmt)` (below) |

**A chart whose curves Plotly does not hold as its data** — or holds in
another unit than its chart-table x, the Load card's chart drawing in
hours what its data states in seconds (§ 3a) — hands them itself, in the same
shape, through two optional members of what it gives the draw: `data()` —
`{curves, marks}` — and, for a sealed drawing, `picture(fmt)`. A spectrum drawn as mode positions alone draws no value:
its Data has nothing to export, and says so; the modes' frequencies are the
vibration's data file's. The orbital levels draw each level as dashes, so they hand
each orbital across the probe's nodes, along the coordinate; SpectrumChart is sealed, so the spectra page
installs the button in the wrap around it (`chartExport.install`) and reads the
module's one read-only door, `drawn()` ([`web/spectrumchart.md`](?doc=web/spectrumchart.md)
§ 8.3), tagging each lane's bands and curve by the lane it declared.

**What is read**, as the button is pressed: each curve of the chart with a
tag — its x and y values as Plotly holds them (or as its `data()` hands them),
its legend name, whether the legend hides it — and each threshold line with a tag, its value; a curve
with none (a tie line, a decoration) is no data. **What is sent**: the
selection the chart was drawn from (`path`), the chart's name, the choices
(`chosen()`) — only what the chart is of: a stage that runs once its
stage alone, a device's stage its point, the trajectory's SCF charts the
step they draw — the curves and the thresholds. The answer is downloaded as
the calculation's Export is: `<label>.<chart>.nc`, or its tables as one zip
`<label>.<chart>-csv.zip`, `<label>` the calculation's; a picture is named
alike, `<label>.<chart>.png`, the label as the calculation's Export offer
states it (`GET /api/export/offer`). A refusal is said beside the button,
through the one status writer. A chart drawn without a name has no button.

### 1.3 Every chart's framework — one SCF plot, one theme and palette, one box

Every chart the Results tab draws — the trajectory viewer's, the transport
report's (§ 2.5), the spectra viewer's level diagram and thermochemistry, the
bench sweep's and the Load card's (§ 3a) — goes through the same few modules,
never a copy of them:

* **One SCF plot**, `lib/scfplot/scfplot.js`, draws into the element it is
  given, each phase its own trace, named in the run's words for it (served
  beside its residuals, `scf_phase_words`, [`model/parse.md`](?doc=model/parse.md));
  the trajectory viewer and the transport report (§ 2.5) both draw through it.
* **One Plotly theme**: every chart here reads its colours and its font from
  the tokens through one small helper, `lib/plot-theme.js` (`plotTheme()` —
  grid, axis, ink, the muted ink, the success colour of a target line, a hover
  label's ground, edge and words, the series palette, `--font-sans` — and
  `themedLayout()`; a hover label from them, `hoverLabel()`): the transport
  report's, the SCF plot, the bench chart, the trajectory's energy and force,
  the Load card's chart (§ 3a), and the spectra viewer's level diagram and
  thermochemistry (`_esTheme`). A token that is not there is said, never
  covered by a second copy of its value.
* **One series palette**: a chart's curves are told apart by `--series-1` …
  `--series-5` (blue, orange, green, pink, purple — distinct on the dark card
  and to the common colour-vision deficiencies), the n-th curve or bar the
  n-th colour, a chart of one curve the first — the Load card's chart the n-th
  device's (§ 3a); a severity keeps its meaning, the target line's success
  colour, never one curve among others *(the user, 2026-10-10)*. SpectrumChart
  keeps its own sealed palette
  ([`web/spectrumchart.md`](?doc=web/spectrumchart.md) § 11).
* **One Plotly box**: every chart on this page — the transport report's, the
  SCF plot, the spectra tab's level diagram and thermochemistry, the bench
  chart, the trajectory's energy and force, the Load card's chart — is drawn
  through one door, `lib/plot-box.js` (`molbuilder.plotBox.draw`, `say`,
  `release` — `draw` taking, for a chart that exports, its name, path and
  choices (§ 1.2); `say` the sentence a box shows in place of its chart, why
  there is none), into a box that states its size:
  - the module's markup makes the element a box (the `plot-box` class beside
    its own — `draw` refuses any other), so it stands at its size before a
    drawing and after one — a chart drawn with its own Export adds the
    Export's strip above the drawing at its first draw (§ 1.2), and keeps it;
  - `lib/plot-box.css` gives it a stated height, content-box sizing (what
    Plotly reads is the area it draws in, a frame around it the module's) and
    no minimum width wider than its track (`min-width: 0`); the module's own class says the height
    (`--plot-box-h`, a token);
  - the chart is redrawn when **its box** changes — a sidebar folding, a tab
    shown, a grid reflowing — never on the window's resize alone, and a box
    with no size, in a hidden tab, is fitted when it is shown: a chart drawn in
    a hidden tab at the library's default width never shrinks back, and pushes
    what follows past the card's edge;
  - **each y-axis title is fitted to its panel** by
    [`web/spectrumchart.md`](?doc=web/spectrumchart.md) § 6.2's rule *(the
    person, 2026-12-23)* — the Load card's three stacked lanes, the bench
    chart's panels, the thermochemistry pair, a chart of one panel — at every
    draw and every redraw for the box, the caller's own words kept and broken
    again each time.

  SpectrumChart keeps its own sealed door to the same rules
  ([`web/spectrumchart.md`](?doc=web/spectrumchart.md) § 6.2, § 11).

## 2. Picking a file

The picker (`lib/results/file-picker.js`) asks **one route** — `GET
/api/results/dir` — what is in the current project folder, and shows what comes
back. Two gates decide the menu, in this order:

1. **the server's**: each file arrives carrying `parser`, the answer to *can
   anything here read this file* (`parse.registry.detect`). `null` is dropped —
   the browser must not offer a file nothing can open.
2. **the presenter's**: of what survives, the files some viewer marks as a
   result (`isResult`, [`web/presenters.md`](?doc=web/presenters.md) § 2).

What is left is listed newest first, grouped by kind (the group with the newest
file floats to the top). **The opened file is the server's answer, not the
newest** — `openable`, from the run door (`runs.folder_answer`), which opens
the run the folder speaks for at what its *calculation* produces, and looks at
no date ([`model/parse.md`](?doc=model/parse.md) § 5.1–§ 5.2). The picker mirrors your pick to
the sidebar so the highlight matches — a file inside the folder; a report
outside it is not mirrored, and the sidebar keeps the row it last highlighted.

**A transmission run's folder answers its calculation's report.** TBtrans
writes no file a viewer reads on its own — its result is the report at its
point (§ 0.1), as its kind's record declares — so the run door answers such
a folder with the calculation's `task.json` (`openable`), and the point the
folder is, `{frame, of, bias_v}` (`point_of`) — a stage that runs once, its one
point — the point the ladder's row for the run names too (§ 2.4). The menu lists the report first, under its heading, and
opens it with that point selected, as the ladder row's *open* does; the
folder's own files stay listed below it, and the meta line gives the report
its age alone, counting the folder's own files. The header says so —
*&lt;folder&gt; — its result is its calculation's report, &lt;the report&gt;* — and does
not flag it as a file outside the folder. A return to the tab, reading the
folder again, keeps the point you picked since. The Run panel above it is the
transmission run's record — TBtrans's loop among it (§ 3a) — and the file
card knows the report: its row rides with the folder's files (§ 3b).
TBtrans never updates the progress log the run script seeds at launch, so a
transmission run's folder never opens it.

A filename guess cannot stand in for the door: over 110 real run directories
(our own measurement, 2026-09-18, commit 62233ac19, before the picker asked
the door) it offered 13 files no parser reads, hid 155 a parser handles, and differed
from the door's pick on 18 of 96.

### 2.1 The sidebar sets the scope; the dropdown decides what you see

These are the only two controls that touch what this tab displays, and they do
**different jobs**, so the division is written out in full:

| You do this | What happens |
| --- | --- |
| **Navigate the sidebar to another folder** | **nothing here.** The panel stays on the folder it is bound to, and the header says the sidebar has moved on |
| **Single-click a file** in the sidebar | the **file card** says what it is (§ 3b), when it is in the folder whose files the card holds — the panel's, or the run picked off the ladder; nothing else here changes — a single click is a preview, and the mounted viewer stays |
| **Double-click a file** in the sidebar | opens it in the sidebar's own **file viewer** (the same modal the View button opens). It does **not** reach this panel |
| **Pick from the dropdown** | that file is mounted, and everything below follows it |
| **Reload from the sidebar's folder** | **binds the panel to wherever the sidebar is now**, lists that folder's results, and opens the file on screen again (§ 4). This is the sidebar's whole authority over this tab |
| **Come back to the browser tab** | re-reads the folder already bound, **once**, so files written while you were away appear; it does **not** re-point. Coming back is the page turning visible, the browser's `visibilitychange` to `visible` — a tab brought to the front, or a page restored from the back/forward cache, which turns visible just before its `pageshow`. The picker and each viewer that asks on coming back listen to that one event |
| **Open the tab** | binds the panel to the folder this tab was last pointed at and scans it **once**. `pageshow` fires on every load; on a fresh load it only binds a panel the mount found no folder for; a restore is a coming back (the row above) |

**A double-click shows a file; it never mounts one here.** A double-click runs
the active tab's *use this file* action; on this tab that action is the
sidebar's file **viewer**, not a mount: the panel is built from the
list and the list is re-read only when you ask, so a sidebar gesture that
mounted something would put back the coupling Reload replaced. You can look
inside any file you like without disturbing what you are reading.

The two gestures are the sidebar's two channels — a single click is
`onChange`, a double click `onCommit`
([`web/projects.md`](?doc=web/projects.md) § 2); this tab draws the file card
from the first and opens the sidebar's file viewer on the second. Not every
tab has a double-click action: the Transport tab follows neither sidebar
channel ([`web/tabs.md`](?doc=web/tabs.md) § 1, *Why the tabs don't hand each
other data*).

**The panel owns a folder; Reload is the only thing that moves it.** The
button says *"Reload from the sidebar's folder"* and not *Refresh*: a name
that described the effect on the listing would say nothing about *where
from*, which is the part a person has to know. Browsing
is browsing — scrolling the sidebar around to see what is where cannot disturb
a result you are reading. What you get back is an explicit gesture.

**The dropdown dictates the display within that folder.** The four plots, the
run-state badge, the convergence-target card, the 3-D structure and the
trajectory all render the dropdown's current selection and nothing else. There
is no second route to a mounted viewer: nothing mounts a remembered file
before the scan.

> **Why the header names the folder.** A panel bound to one folder while the
> sidebar shows another would draw another run's numbers with nothing on
> screen saying so — a live job shown as a finished one, plausibly. The header
> names the folder and says when the sidebar has moved on. Following the
> sidebar is the other way to keep the panel honest; **if the header readout
> ever goes away, the subscription has to come back** — `results/style.css`
> carries the same warning.

### 2.2 One scan, one choice, one announcement

Everything the picker does is one pass, and the shape matters: **deriving
"which file is current" twice, by two different routes, lets the menu and the
panel disagree.**

```mermaid
flowchart TD
  T["opening the tab (its initial bind) · Reload (bind to the sidebar) ·<br/>tab re-entry (re-read) — each ONE scan"] --> S["scan it — list the folder,<br/>keep the result-class files, newest first —<br/>a report outside it, a transmission run's, first"]
  S --> E{"any results?"}
  E -->|"none"| N["say so in the menu AND announce<br/>'nothing selected' — the panel clears"]
  E -->|"some"| K{"is the file we were<br/>already showing one of them?"}
  K -->|"yes"| KEEP["keep it"]
  K -->|"no"| D{"did the server name one<br/>as this directory's result?"}
  D -->|"yes"| NEW["open that one"]
  D -->|"no"| NONE["list them, open none — the menu's<br/>first row says nothing here is the result"]
  NONE --> A
  KEEP --> ONE["<b>one</b> chosen file"]
  NEW --> ONE
  ONE --> A["label the menu with it<br/><b>and</b> announce it — same value, one step"]
  A --> M["the viewer mounts what was announced"]
```

**The chosen file is computed once and used for both.** The menu's label and the
mounted viewer are two uses of one value, never two derivations of "the right
one". Announcing without labelling — or labelling without announcing — is the
bug, not an optimisation.

> **Why one value.** Two orderings of the same files — ties broken by name in
> one, by category in the other — agree until several results share a
> timestamp, which is what a job does when it flushes its outputs in one
> second; the menu would then name one file while another is shown. A folder
> with no results must announce *nothing selected*, or the previous run stays
> on screen.

### 2.3 A run is one result, not a pile of files

A calculation writes several files, and they are **not peers**. One of them is
the result; the rest are its working parts — the input echoed back, the seed the
next run warm-starts from, the optimizer's own per-stage streams, the engine's
verbose log. The menu lists **the result**, once.

**The master absorbs its satellites.** A presenter that recognises a master file
also says which files in the same folder that master subsumes; those do not get
their own entry. So a PySCF relaxation is one line in the menu, not five.

**Which files are one run is READ, never cut out of the names.** A run file is
`<label>_<stage><role>`
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.2a), and
the boundary between the label and the rest cannot
be found from the string alone — a role may contain `_` (`_geom_optim.xyz`) and
so may a label. The server reads each name back with its run's label — the
description's, through the run door ([`execution/architecture.md`](?doc=execution/architecture.md)
§ 3.2) — and sends `label`, `stage` and `role` per file (`/api/results/dir`), so
a presenter asks *same run?* as an equality:

| the satellite | what it shares | how it is told apart |
|---|---|---|
| `<label>_initial.xyz` · `<label>_optimized.xyz` | the label | it **carries between stages**, so it has no stage |
| `<label>_<stage>_geom_optim.xyz` | the label | it is **this stage's**, so its stage is the master's |

That second column is why a stage matters here at all: a ladder is *N* results,
one per stage ([`engines/stages.md`](?doc=engines/stages.md) § 1.1a), so `03_tight`'s master must leave
`01_coarse`'s stream to `01_coarse`'s own master.

**A run's parts are told by their readers** — `pyscf-geom` (the input echoed
back, the geometry reached) and `pyscf` (geomeTRIC's trajectory) — which
claim only them, each by its name ([`model/parse.md`](?doc=model/parse.md)
§ 4). SIESTA's own `<label>.xyz` is no part: `xyz` reads it, and it lists
under *Structure*, opened in the structure preview with the box its run had
([`model/structure-periodicity.md`](?doc=model/structure-periodicity.md)
§ 6.0).

> A label cut from a stem by pattern matches leftmost: `au_2_bdt_02_fine`
> would read as label `au`, none of the run's satellites would match, and a
> different job named `au` would have its files absorbed. So the label is the
> server's reading, never a cut.

Two rules keep this from hiding anything:

- **Absorption needs the master present.** A satellite is only dropped when the
  file that subsumes it is in the same listing. Delete the master, or run a job
  that never wrote one, and the satellites list normally — you can always reach
  what is on disk.
- **The sidebar still shows every file.** Absorption narrows *the result menu*,
  which is a question about what you'd want to inspect. It is not a permissions
  or visibility rule; open any file from the sidebar as always.

#### The door the picker asks

> `GET /api/results/dir` is the HTTP surface over the run door's
> `folder_answer` — **one route, one question, one answer per directory.** Its
> fields and each one's reader are [`model/parse.md`](?doc=model/parse.md)
> § 5.0, and what this tab reads of them is § 0.2's table. What a directory is
> decides what is asked of it, and that rule is the run door's
> ([`model/parse.md`](?doc=model/parse.md) § 5.2), not the route's: a
> container has no state and no record — a run of points' root is read as its
> run of points instead (`points_view`, § 0.2) — and a folder no calculation
> claims is listed, with nothing claimed and no state asked. The route serves
> the folder answer whole, with the views `views_of` reads the folder with
> beside it (§ 0.2), and decides none of it. The picker is its browser
> consumer and decides nothing from a filename;
> [`web/presenters.md`](?doc=web/presenters.md) § 2 is where the answer becomes
> each viewer's `meta`.
>
> **It is not a second ladder reader**: for a calculation root it answers
> `ladder` by consuming `jobset/runstatus.py::jobset_status`, the one ladder
> door (§ 2.4), and copies none of it.

- **A file-selected event is the single source of truth.** When you choose from
  the dropdown, it fires a `fileSelected` event that the controller listens for.
- **Reload re-scans the folder and opens the file on screen again** (§ 4). The
  picker stays visible even when a folder has zero results, so Reload is
  always reachable, and it re-scans automatically when you return to the tab
  (so a file written while you were away shows up).

### 2.4 A calculation root shows its LADDER

A calculation root — the directory holding `task.json` — is a
container, so it has no run state and no record
([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.4a); what it has
is a **ladder**: N stages, each a run directory below it. Each stage's run writes
its own result in its directory — a vibration's spectrum in its `freq` stage's run
([`engines/vibration.md`](?doc=engines/vibration.md) § 5.5); only a
calculation that GATHERS its stages into one result has one at the root — a
transport calculation's report, composed on read from its stages as they are
and opened through its `task.json` (§ 0.1), and a SIESTA vibration's
displacement sweep, once `summarize` has compared its force-constant stages
(§ 5.9 there).

`GET /api/results/dir` answers such a root with its `ladder` — the ladder door
the CLI's `status` verb reads, consumed, never copied — and its `ladder` is
`null` for anything else (a stage's directory). The ladder lists every stage of the
description with its group's number, before anything is prepared too. **What a
stage's row says:**

| the stage | its row |
|---|---|
| not prepared yet | *described* |
| prepared, not launched | *ready to launch*, or *waits for* a run it builds on ([`execution/job-system.md`](?doc=execution/job-system.md), *The task*) |
| queued | its **standing**, one line in the scheduler's words — asked only where this machine sent the job: at its address on the jobs list, on the cluster it was sent to, the one rule `molbuilder jobs` asks by ([`execution/job-system.md`](?doc=execution/job-system.md) § 6.0a); from any other machine, *ask on &lt;machine&gt;* |
| sent, still running | how long since its folder was last written |
| sent, and the scheduler here no longer lists it | written down as ended by the look that found it, and *failed* on every machine from then on ([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2, *Asked once, written once*) |
| sent, its newest write older than its time limit | *failed*, on any machine (§ 4.2 there, *Past its time limit*) |
| a bias sweep's stage — one run of points | its state and count are the rule `status` asks (`continuation.points_state`, [`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 4.4, § 4.7) — a sequence's group launch reading its own job's run by its points instead ([`execution/job-system.md`](?doc=execution/job-system.md) § 6.0); its converged column *SCF NO* when a point did not converge; its detail naming the first point not done |
| a run a transport calculation copied in from a finished one it reuses | as any run, *copied in from* the run its `.copied-from` names beside its state, on the stage's row and the run's; where that record does not read, *copied in from* left blank and the reader's words beside the state — never on its points, which say what each was taken over from ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 1, [`execution/job-system.md`](?doc=execution/job-system.md) § 5.4) |

**Each stage's row says its result, in one line, and opens it** *(the
person, 2026-12-31: "no fucking summary is correctly presented"; 2027-01-01,
on each kind's line: "Every kind declares its line")*: beside its count, one
line its pair declares
([`execution/architecture.md`](?doc=execution/architecture.md) § 3.3) — never a branch on a kind's
name. **The ladder
reads each stage's newest run as it is shown**, its index and its summary,
and no run's outputs
([`execution/monitor-plugins.md`](?doc=execution/monitor-plugins.md) § 7): the count comes from the index, the
line from the facts the summary holds, the state from the run door. A run
prepared before the summary existed is asked for its facts from its own
files. *Rebuild*, beside the stage's line, asks for what `jobset
consolidate` does, and says under the table what came of it: the line, each
file of the run that did not read, or the job's name where one still going
keeps the run. **Which of the two is asked**: where the run's result has facts, the
pair's `result_line`, one line of what the count does not say; where it has
none yet, the pair's `no_result` sentence, for a pair that declares one,
which says none where the run holds its result; a stage with no run,
neither — its state says it. **One function answers it** as the line is
shown (`runstatus.stage_line`,
[`execution/architecture.md`](?doc=execution/architecture.md) § 3.2, *a stage's line*), answering
`(result_line, no_result)`, each `None` where it is not asked: the ladder's
row, the stage's view and the `jobset consolidate` verb all ask it
([`execution/job-system.md`](?doc=execution/job-system.md) § 5.3). The row's *open* opens what the stage's
folder opens (§ 0.1). Each pair's, the door its line asks named, in the
words the person agreed *(2027-01-01: "Ok")*:

| the pair | its line (`result_line`) | its newest run holding no result (`no_result`) |
|---|---|---|
| a SIESTA vibration | *N modes*, from its result — its count says its calls, *optical k of M done* | its pair's part, in `spectra.ladder_line`, its words `vibration_frames.no_result_words` ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1, *Where they live*) |
| a PySCF vibration | *N modes · infrared · Raman* — the phases it holds, through `spectra.results.phases_of` ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.9), never its `phase_*` flags read apart | its pair's sentence ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1): its script writes it as it starts ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.1) |
| an optimization, SIESTA or PySCF | *N steps, forces below F eV/Å* — its steps and its target, its facts the same numbers as its relaxation record's `n_steps` and `force_tolerance_ev_ang` ([`model/parse.md`](?doc=model/parse.md) § 5b.1) — what the converged column does not say | none declared |
| a transport calculation's seed, or a lead | *N SCF steps*, N the SCF iterations its output holds as the SIESTA reading pass counts them (`siesta_reader.read_output`, the reader the SCF plots ask; the run's record holds none, [`model/parse.md`](?doc=model/parse.md) § 5d.1) — what the converged column does not say | none declared |
| a transport calculation's device | none declared: its count says it | none declared |
| a transport calculation's transmission | none yet: its report states no one line a row could ask | none declared |

**For developers — the ladder on the wire.** `ladder: {complete,
first_incomplete, stages: [{name, seq, state, detail, dir, attempt, …}],
offer, steps}` is `JobSetStatus.to_dict`, the one wire form of
`jobset_status`; each stage carries `group`; and on the Results tab's
ladder view (`runstatus.ladder_view`, which adds them) `result_line` and
`no_result` — the line above and the sentence above, each `null` where it
is not asked, as the stage view's `no_result` is
([`execution/architecture.md`](?doc=execution/architecture.md) § 3.2) —
`plugins`, the sentences its run's summary holds of what its plugins could not
do ([`execution/monitor-plugins.md`](?doc=execution/monitor-plugins.md) § 4.1), shown in
the row's detail, and what the stage's folder opens — `opens`, the file its newest
run opens as that file's row (`runs.file_row`, every path whole, § 0.3),
`opens_report` and `opens_at` as a run's row states them (below) — and
`folder`, that folder whole; Task setup's ladder, which shows none of
them, asks the view without them; *Rebuild* is `POST /api/results/rebuild`, the
stage's folder its body ([`web/web-api.md`](?doc=web/web-api.md)); its `dir` stays the stage folder's name; and
its `state` reads
`described` until it is prepared. A queued stage's standing is the kind's `standing` query through
the run door (`runs.standing_of`;
[`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2):
`{asked_on, listed: true, state, reason, start, priority, say}` as the
scheduler states it, `{asked_on, listed: false, say}` when it no longer lists
the id, and `{asked_on: null, say: "ask on <machine>"}` from any other
machine — the row shows `say`. A copied-in run's words are `copied_said`, the
one composer's (`runrecord.copied_in_said`), and a record that does not read
is `start_unread`, as a point's.

The page's empty-state card draws it: one row per stage in ladder order — its
name whole, a name longer than its column broken inside its own cell, so the
table stays within the card (a stage's name is one word of any length,
[`engines/stages.md`](?doc=engines/stages.md) § 2; the UI review, 2026-11-09) —
the state in the one state chip (`lib/state-chip.js`), in `jobset status`'s words
([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2) — *not run*, a
point its ended walk never started, in the warn tone, never the bad tone
of *failed* ([`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.3); *left out*, a point its
kind's pick never chose — a vibration's call of a mode off — in the plain
tone, nothing wrong, its reason in its detail (*its mode is off*;
[`execution/runs-of-points.md`](?doc=execution/runs-of-points.md) § 1.2, *The kind's pick*) — whether its run
converged (`SCF yes` / `NO`, `geometry yes` / `NO` for a relaxation, `—` before
its output says or for a run that converges nothing, TBtrans's) beside it, then
the detail — and after it, ` · ` between them, a queued stage's standing (above)
and a device stage's line about the leads' surface Green's function files
(`tsgf`, the status door's, [`engines/transport.md`](?doc=engines/transport.md)
§ 2a.11); the title says how many stages, and *every stage finished* once they
have; the stage to resume from is the highlighted row. **Under the rows, the
next step** — the ladder answer's `steps`, [`execution/job-system.md`](?doc=execution/job-system.md),
*The task*, *The next step*: the next group's words and the lines that move it,
as the terminal prints them — a group another molbuilder prepared says so in
its words, and its prep line follows the launch line, *`# if the launch
refuses it, first`* — and each later group's words: a group a sequence still
going holds, *goes in job N — after group K* (one job launching several
groups in turn, [`execution/job-system.md`](?doc=execution/job-system.md)
§ 6.0, *A sequence of groups*), its runs read as any once it is launched. It is a hint, read
only — the page launches nothing — and it **says when it was read**, *What
is next — read at 14:05; Reload reads it again* — the read's own time, which a redraw of the same reading (a run
picked off the ladder, *back to the calculation*) keeps: the panel reads the ladder again when the tab is shown again or the
folder reloaded, never on a timer, so a run that ends while you watch is not
shown ended until then *(the user, 2026-10-15)*.
A person who opens a five-stage transport calculation therefore sees which of
the five is outstanding — [`engines/transport-results.md`](?doc=engines/transport-results.md) § 3, *The ladder's state*
— and what to type to go on, instead of *pick a file*. A stage's result is opened by opening the
stage's directory (§ 0.1); the calculation's product, when present — a transport root's `task.json`
from `molbuilder describe` on — is what `openable` picks at the root.

**Every run of the calculation, in one place, picked in place** *(user,
2026-10-03: "this gives a bird's eye of one parent task dir that can
have different run results in one place such that result tab would be able to
show them (don't have to get into individual run dir to probe, and rather
result can display the result by simply select which run to pick")*. The
root's answer lists every run of the calculation under its stage — each stage's
runs, a benchmark's trials, a run of points as the run it is — with its state
and count and the file it opens (its own result, else the point at work's),
and each of its points below it, each with its state, its folder and the file
it opens. The states are `status`'s reading of each run, which reads **every**
run, so a launched run that has not ended is never hidden behind a newer one.
**A transmission run's row opens its calculation's report**: its result is the
report at that bias (§ 0.1), and its row's *open* re-announces the calculation
with that point — its frame and its voltage — as the report's selection
(§ 2.5), never a file of its own (TBtrans writes none a viewer reads); when the
panel shows another file of the calculation, the ladder says so: *open the
report first — choose* the file the row opens, as the sidebar names it, *in the
Result file menu* *(the user, 2026-10-10)*.

**For developers — a run's row on the wire.** The ladder's view (`views_of`)
holds each stage's runs in it (`runstatus.every_run`; a run of points' rows
read once, `continuation.points_shown`) under each `stages[]` row as `runs: [{run,
frame, of, bias_v, dir, state, converged, detail, opens, opens_report, opens_at,
deck, validation, copied_from, copied_said, start_unread, came_from}]`, every
path whole; a stage whose runs do not list carries `runs: []` and why
(`runs_unread`), the other stages kept.

| field | what it is |
|---|---|
| `run`, `dir`, `state`, `converged`, `detail` | the run's name and its folder; its state — `status`'s reading of the run (`run_state_of`) — whether it converged, and its detail |
| `frame`, `of`, `bias_v` | a point's frame index, the set's frame count and its voltage — the point's one wire form (`stages.Point.to_wire`). A transmission run once, at one voltage, carries its one point — `bias_v` 0, its frame and set `null` — as the report opens it (`point_of`); another run-once stage carries all three `null`. A SIESTA vibration's call carries its phase, its name and, for an optical call, its mode, side and frequency beside them (`vibration_phases.Call.to_wire`, [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 7) |
| `opens` | the run door's answer for that folder (`runs.openable`) — for a transmission run, the root's `task.json`, with its `point` |
| `opens_report` | the row opens its calculation's report (§ 2); its *open* hands the report's handle the point (`selectPoint({frame, bias})`) |
| `opens_at` | the point a row's report opens at — its own, or a run of points' point at work's |
| `deck`, `validation` | the deck the run read and the check report prep wrote beside it (below) |
| `copied_from`, `copied_said`, `start_unread` | a copied-in run's source and its words (the table above) |
| `came_from` | a run's *continued from*, the run its launch record names (`runstatus._continued_said`); a point's, where it came from (`continuation.point_rows`, [`execution/job-system.md`](?doc=execution/job-system.md) § 5.4) |

**Picking a run shows its result in this panel** — the file that run's own
folder would open, with its Run panel: the page asks the run door for that
folder (`/api/results/dir`) and announces its file with the root's ladder kept
— while the sidebar stays on the calculation, the record read in the run's
own folder, its deck named whole (the Run panel's **View** opens it as sent),
and the Result file menu's first row saying which, `(showing <file>, a run picked
from the ladder)`, so the menu never names a file that is not shown (§ 2.2);
a folder that does not answer is said under the ladder, and a pick overtaken
by a later one or by a new selection is dropped; *back to the calculation*
re-announces the root, and the menu names the root's file again. **The pick
outlives a look at the calculation**: Reload, or coming back to the tab, reads
the ladder and asks the run door for the picked run again — Reload opening what
it answers afresh, coming back keeping the view when it is the same file — and a
run that opens nothing now, or no longer answers, leaves the pick: the
calculation is shown and the reason said under the ladder. A file chosen in the
Result file menu is shown in the run's place and leaves the pick too. A transmission row's *open* re-announces the
calculation at its point instead, with no Run panel — that run's record,
TBtrans's loop among it, is shown in the run's own folder (§ 2). A calculation's
own product — a transport I–V, a displacement sweep — is shown **with** the
ladder, never instead of it, and its rows name the run and the point each
fact came from.

**And what each run read, and what was checked before it was written** *(the
user, 2026-10-11: "this would give the view a logical starting place so the
user see the summary and guide to go down to other places")*. Each run's row
carries two more buttons, under *files*: **input** — the deck the run read,
in its own folder (`Run.deck`) — and **check report** — the `.validation.txt`
prep wrote beside the deck it copied, in the folder prep wrote it in
(`Run.report`, in `Run.prepared`, § 3a) — while that deck is
the same calculation as the one the run read (`deck_record.same_calculation`,
the record's `current`, [`execution/job-request.md`](?doc=execution/job-request.md) § 6): a re-prep for a job request
keeps it so, and the check there is the run's too — asked once for each
folder prep wrote, a planned point's being its container's
([`execution/monitor-plugins.md`](?doc=execution/monitor-plugins.md) § 7); one that changed the
calculation draws an earlier run no *check report*. Each opens in the
sidebar's file viewer, as the Run panel's **View** does (§ 3a); the panel
keeps its result. The server names both files, whole, on each run of
`runs[]` (`deck`, `validation`, `runstatus.every_run`); a button whose file is
not there is not drawn. So a transport calculation's every input — each
stage's, each frame's and each voltage's — is one click from the ladder.

### 2.5 A transport calculation's report

> *"we need the result to render not just the single numbers, but plot the scf
> converging process, display the structure of the device of the selected frame
> (transport support multiframe), and synced with the selected frame, the
> transport TE plot, and PDOS plot etc. … use cards, tabs, and modules we have
> already built such as molview and embedded plotly … in a good css system"*
> (user, 2026-10-07)

**What it is.** A transport calculation's root shows one report of the whole
calculation, **below the ladder card** (§ 2.4 — with the ladder, never instead
of it): the report is the root's product, composed on read
(`/api/transport/record`) whether or not `summarize task` has written
`<label>.transport.json`, so a ladder in progress has one
([`engines/transport-results.md`](?doc=engines/transport-results.md) § 11, *Composed on read*). The root opens it
through its **description**, `task.json` (§ 0.1) — never through the record
file, which exists only after a first `summarize task`.

**The PDOS by region** shows only the regions whose atoms are in TBtrans's
device region — which atoms those are: [`engines/transport-results.md`](?doc=engines/transport-results.md) § 6, *How each DOS
is made, said in the file*, and § 8, *The device's charges*.

#### Spin

**A spin-polarised calculation shows each spin and their total, told apart by
colour and legend** *(the user, 2026-10-11: "use color/legend to correctly
present up and down spin and total current")*. Every number is the record's
— the sums too — and the colours are the plot theme's (`plotTheme()`): spin
up the first series colour, spin down the second, the total the ink, bold:

| chart | a polarized point | from |
|---|---|---|
| T(E) | the selected point's **$T_\uparrow$**, **$T_\downarrow$** and **$T_\uparrow + T_\downarrow$ (total)**; the other voltages' totals as thin curves in the muted ink; under *all frames* each frame's $(T_\uparrow + T_\downarrow)/2$, the transmission the frames' average is of, the axis saying so | `channels.up` · `channels.down` · `transmission_total`; `transmission` |
| DOS | the device's DOS **↑**, **↓** and **total**; the regions, the leads and your selections as totals; the eigenchannels per spin, *channel k ↑* / *↓* | `dos.by_spin.{up,down}.total` · `dos.total`; `dos.by_label` … summed over the two channels; `dos.by_spin.{up,down}.eigenchannels` |
| I–V | **$I_\uparrow$**, **$I_\downarrow$** and **I total** | `iv.current_up_a` · `iv.current_down_a` · `iv.current_a` |

The DOS reads both of the run's channels — TBtrans's k-averaged text files
of each (`<label>.TBT_UP.AVDOS`, `<label>.TBT_DN.AVDOS`, …) and, for the
regions, each data file's digest (`<label>.TBT_UP.digest.nc`, `.TBT_DN.digest.nc`;
[`model/parse.md`](?doc=model/parse.md) § 5e) — each quantity summed over the
two and each spin's own total and eigenchannels kept beside
(`tbtnc.point_dos`); a selection's PDOS is the two digests' sum. Under the
low-bias approximation each spin's current is the record's own integral of
that spin's T(E, 0), beside the total
([`engines/transport-results.md`](?doc=engines/transport-results.md) § 10).
**A non-polarized calculation draws one curve per quantity**, its axes saying
*T (each spin, ↑ = ↓)* and *DOS (states/eV, each spin)*, so a polarized run's
$T_\uparrow + T_\downarrow$ and DOS ↑ + ↓ stand where a non-polarized run's
$2T$ and $2 \cdot \mathrm{DOS}$ would — why (TBtrans's T and DOS carry no spin
factor; the conductance quantum carries the 2):
[`engines/transport-results.md`](?doc=engines/transport-results.md) § 4 (the
DOS), § 10 (the conductance and the current). A polarized DOS axis says *↑ + ↓ unless marked* on one
frame — the regions, the leads and your selections are the two spins summed —
and *↑ + ↓* under all frames, where every curve is a total. Under the
low-bias approximation every computed current is dashed, and on one frame its
legend says it is *computed from T(E, 0)*; under all frames each legend names
its frame.

#### Selections

**Two selections, each with one owner** — the spectra tab's pattern (one state
owner, every view mirroring it through a door that says its cost —
[`web/spectrumchart.md`](?doc=web/spectrumchart.md) § 5.1–§ 5.2):

| selection | its one owner | what follows it |
|---|---|---|
| **the frame** — which structure of the calculation's frame set (one structure: MolView hides its bar) | MolView's model: `data.setCurrentFrame(i)` / `data.onFrameChange(fn)` ([`web/molview.md`](?doc=web/molview.md) § 6.4), once the junction is in it — nothing keeps its own copy; until then, or when the junction cannot be opened, the report holds the frame a pick asked for | the structure, every chart's *one frame* view, the points table's row, the device's convergence and a selection's PDOS — and in *all frames* the frame drawn bold |
| **the bias point** — one of the sweep's voltages (one for a single-bias calculation) | the report: one `bias`, set by clicking a curve, an I–V point or a row of the points table — a row and the ladder setting the frame too, through its owner (`selectPoint({frame, bias})`) | the highlighted curve in T(E) and DOS, the marked I–V point, the points table's row, and the device convergence tab, which shows that point's device run |

#### Layout

**The layout** — the page's cards (`.card`, `.card-row`; [`web/ui-contract.md`](?doc=web/ui-contract.md)
§ 4) and panel tabs (`.panel-tabs`, `.panel-tab`, `.panel-tabpanel`), every
colour a token, the presenter owning its sheet (`lib/inspectors/transport.css`).
The device's convergence shows its two phases: the periodic start, then NEGF
(non-equilibrium Green's functions: the device's SCF with the leads attached,
[`engines/transport.md`](?doc=engines/transport.md) § 0):

```
┌ the ladder card (§ 2.4) ─────────────────────────────────────────────────┐
└──────────────────────────────────────────────────────────────────────────┘
┌ Transport — <label> ── … · frames · points · not ended · not run · failed┐
│ ┌ Device (MolView, read-only) ─────┐ ┌ [ T(E) | DOS | I–V ] ───────────┐ │
│ │ the device's structure at the     │ │ T(E): one curve per bias, log T, │ │
│ │ selected frame, its box, its      │ │ E − E_F; the selected bias bold, │ │
│ │ labels (L-electrode · bridge ·    │ │ its eigenchannels beneath; DOS:  │ │
│ │ R-electrode) on the Selection     │ │ total, PDOS by label, PDOS of    │ │
│ │ page; select atoms here for PDOS  │ │ selections you add; leads' DOS;  │ │
│ │ the frame bar when there          │ │ I–V: the curve, its points       │ │
│ │ are several frames                │ │ clickable, the table below it    │ │
│ └───────────────────────────────────┘ └──────────────────────────────────┘ │
│ ┌ Frame set (several frames only) ────────────────────────────────────────┐ │
│ │ its count, its rows as stored (name · value · unit); a row per frame    │ │
│ └─────────────────────────────────────────────────────────────────────────┘ │
│ ┌ Convergence [ seed | electrode L | electrode R | device ] ─────────────┐ │
│ │ each stage's SCF: energy and residuals per iteration; the device's two  │ │
│ │ phases — periodic start, then NEGF — as separate traces; its NEGF E_F,  │ │
│ │ iterations, charge; each residual's tolerance; how the run ended (chip) │ │
│ └─────────────────────────────────────────────────────────────────────────┘ │
│ ┌ Stages and provenance ──────────────────────────────────────────────────┐ │
│ │ one row per stage: state chip, detail (the transmission's loop at its   │ │
│ │ running point, the points after it, a finished point's loop)            │ │
│ │ E_F, energy, iterations,                                                │ │
│ │ converged, the run it came from; the                                    │ │
│ │ chain — relaxation → seed, leads → device → transmission, read from     │ │
│ │ each stage's `.gathered-from`; the DFT–NEGF caveat                      │ │
│ └─────────────────────────────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────────────────────────┘
```

Below the width where two cards fit side by side, the cards stack in this
order. A card whose data is not there says why in one line — *the transmission
has not run* — never a blank plot.

#### Parts and their data

**Each part, and where its data comes from** — every number from a door that
exists or is named here; nothing worked out in the browser. The middle column
is what you see and the file it comes from; the last, the route, the wire key
and the code that serve it; a numbered note under the table holds what does
not fit a cell:

| part | what you see, and the file it comes from | door |
|---|---|---|
| ladder, stage states | each stage's state and detail, drawn in the one chip; a stage the description holds none of, in the record's words (*not in this description*) | `/api/transport/record`: `stages[]`, the status door's state and detail |
| the head's counts | how many points have a transmission, are not ended, not run or failed — the record's own words, the line `summarize task` prints | `/api/transport/record`: `point_counts_said` |
| a transmission's loop | each point's TBtrans output, through the reading pass, in its one sentence — on the stage's row and on the point's line ¹ | `/api/transport/record`: a point's `progress` `{said, estimated_at}`; the transmission stage's, its running point's, with that point (`frame`, `of`, `bias_v`), the points still to come after it (`after`) and the last finished point with its loop (`measured`: its point and `loop_elapsed_s`, its passes' loops summed, [`model/parse.md`](?doc=model/parse.md) § 5c.1). The sentence is `tbtrans.loop_words` ([`model/parse.md`](?doc=model/parse.md) § 5d.5) — what the point's run record states as `computation.time.progress` · `estimated_at` (§ 5d.1b) |
| device structure | the device run's own structure — the composed junction with its `.molstruct.json` (labels, cell, `engine_offset`), the frame the engine had ([`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) § 6.0) — opened in the user order, its notice saying so; a junction that does not read is said where it would be drawn | MolView mounted read-only (`owner: "results:transport"`), the structure presenter's door (`projects.parser.openMolecule`, `lib/inspectors/structure.js`) with `openMolecule(…, {restore: true})`, the load route's `restore`; `junction_unread` — the rules: [`engines/transport-results.md`](?doc=engines/transport-results.md) § 2, § 11 |
| T(E) | per point and spin channel, from `.TBT.AVTRANS_<L>-<R>` (and `TBT_UP` / `TBT_DN`) | `points[].transmission` in the record — per spin channel, $(T_\uparrow + T_\downarrow)/2$ for a polarized point — each channel kept in `channels` and their sum in `transmission_total` (`record.point_transmission`) |
| DOS and PDOS | the device's DOS, the leads' DOS and the PDOS by region, from the transmission run's files, each read by the SIESTA family's parser ² | per point in the record as `dos: {total, by_label: {label: [...]}, lead_spectral: {L: [...]}, lead_bulk: {L: [...], R: [...]}}` on the data file's energies, $E - E_F$ (`tbtnc.point_dos`) — `by_label` present only when the point's digest is kept; a block holding no curve is no DOS, its `dos_why` said instead (`tbtnc.NO_CURVE`: TBtrans wrote none, or not every part of a sharing point's grid holds one) |
| a point's digest | each finished transmission point's data files, their reading kept or not — one line per data file at the top of the DOS tab, with its buttons ³ | `GET /api/transport/digest?path=` the readings' states, nothing read; `POST /api/transport/digest` `{path, fresh, take_over}` reads them in the request (`tbtnc.read_points`), and answers each folder a kept digest lies in, whole (`digest_folders`, announced to the sidebar, [`web/projects.md`](?doc=web/projects.md) § 2); per point in the record as `digest` — what a digest is, when it is read and what the record states of it: [`engines/transport-results.md`](?doc=engines/transport-results.md) § 4 |
| PDOS of a selection | the same per-orbital DOS, summed over **the atoms you choose**, optionally only their orbitals of one type — *PDOS of chosen atoms*, below | `GET /api/transport/pdos?path=&point=&frame=&atoms=&orbitals=` (`frame` a frame set's index) — stateless, read from that point's digest and the device run's `.ORB_INDX` on request, on the data file's energies; the atoms in the user order, as the junction is drawn (`transport.record.selection_pdos`; [`engines/transport-results.md`](?doc=engines/transport-results.md) § 2); refused by name while the digest is not kept (`tbtnc.NOT_READ`), and for a calculation whose junction does not read ([`engines/transport-results.md`](?doc=engines/transport-results.md) § 11) |
| eigenchannels | `TBT.T.Eig` (4 by default): the transmission of each channel at each energy — eigenvalues only; TBtrans writes no channel wavefunctions with this deck — drawn under T(E) on the same axis | from TBtrans's k-averaged `<label>.TBT.AVTEIG_<L>-<R>`, on the data file's energies: per point `dos.eigenchannels: [[...], ...]` |
| I–V | the table and the curve, drawn from the same arrays | `/api/transport/record`: `iv` in the record |
| convergence | each stage's SCF history, phase-tagged — the periodic start or NEGF | in the record: per stage `scf: [...]` — `cycle, energy, delta_E, dDmax, dHmax, ef, phase` (`periodic` / `negf`), and on a NEGF row the charges, `dq` and `vha_ev` (the SIESTA reader, `siesta_reader.py`) — read by the same parse the record already makes of each stage's output. `/api/watch/*` cannot serve it: it holds one file for the whole server, the trajectory viewer's |
| device NEGF figures | the NEGF phase's E_F, iterations, and charge — the periodic start's never shown as the device's ([`engines/transport-results.md`](?doc=engines/transport-results.md) § 8) | in the record's device stage, read from the same parse |
| provenance chain | the run each stage came from; a stage copied in from the finished calculation this one reuses, *copied in from* that run; each point, what it started from — a point taken over, the point it was taken over from | in the record: `provenance.chain` — each stage's `.gathered-from` (`runrecord.read_gathered_from`), a copied-in stage's words (`copied_said`, `runrecord.copied_in_said`), each point's `came_from`, its run index's `taken_from` (`runpoints.taken_from`; [`execution/job-system.md`](?doc=execution/job-system.md) § 5.4, [`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 1) |
| export | the calculation's **Export**, in the Results tab's top line (§ 1.1), seen as the report opens ⁴ | `GET /api/export?path=&format=` (`&dos_per_orbital=1` with `netcdf`) — composed on request from what is there (`transport.export`), no data file read; the bar itself [`web/projects.md`](?doc=web/projects.md) § 5 |
| what a point was taken over from, and what it shares | a calculation that reuses a finished one: each point taken over, the point it was taken over from, and what it shares — the finished point, the energies it holds and those its own run computed — said under the points table in the manifest's words; the run copied in it lies in is said on its stage, never of the point ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 7) | `points[].came_from`, `points[].taken_from`, `points[].shared` in the record — and `points[].copied_from`, the run a point copied in lies in, the data file's |

¹ **A transmission's loop, as shown.** The stage's row: *at 0.2 V: unpolarized
(1 of 1): 40 % done, about 3h left (TBtrans's estimate) · estimated 10m ago — 3
more points after it; the loop at 0 V took 6h*; the point's line: its `said`
and the age. A point is named as every page names one
(`lib/results/point-words.js`), a time and an age as every page says them
(`lib/time-ago.js`, [`web/ui-contract.md`](?doc=web/ui-contract.md) § 4).
Which points carry it and what each holds:
[`engines/transport-results.md`](?doc=engines/transport-results.md) § 3, *A
transmission says how far its loop is*.

² **Which DOS, from which file** ([`model/parse.md`](?doc=model/parse.md) § 5e;
[`engines/transport-results.md`](?doc=engines/transport-results.md) § 4):
- **DOS** — the device's total density of states, its Green-function DOS
  (`TBT.DOS.Gf`), from TBtrans's k-averaged `<label>.TBT.AVDOS`;
- the **left** lead's spectral DOS (`TBT.DOS.A`, `.TBT.AVADOS_<L>` — TBtrans
  writes it for the first electrode only unless `TBT.DOS.A.All`, which the
  catalogue does not carry); both leads' bulk DOS (`TBT.DOS.Elecs`,
  `.TBT.AVBDOS_<lead>`);
- **PDOS** — the same DOS split by region, summing each label's orbitals
  (L-electrode, bridge, R-electrode — the labels molbuilder owns,
  [`web/molview.md`](?doc=web/molview.md) § 6.6), so the bridge's PDOS shows
  where the molecule's levels sit against E_F — from the point's **digest**,
  the data file `<label>.TBT.nc`'s device DOS per orbital, k-averaged once and
  kept beside it.

³ **The digest line.** Each line reads *its point: its file (its size) — kept /
not read yet / out of date / being read by whom, k-point i of n, since when*.
**Read the DOS per orbital** shows when one is not kept and not being read, or
its reading's process on this host is gone; **Read again** reads every one,
kept or not; **Take over** shows when one is being read on another host. While
any reading runs — this tab's, another tab's, `summarize task`'s, another
host's — the line is asked again every 2 s and the rest of the report stays in
use; when it ends, each folder a digest lies in is announced to the sidebar
and the record is fetched again, by the one step the first load takes — the
head's counts and the I–V table drawn again, the regions drawn, a selection's
PDOS asked again.

⁴ **The export's three formats.** For a transport calculation *NetCDF* ·
*NetCDF with DOS per orbital* · *CSV* — every result of the calculation as it
stands, downloaded: `<label>.transport.nc`, or the tables and their
`README.txt` as `<label>.transport-csv.zip`, or the data file with each point's
digest as `<label>.transport-netcdf.zip` — what a PDOS of chosen atoms is read
from in a notebook ([`engines/transport-results.md`](?doc=engines/transport-results.md)
§ 7, *Export*). The server's sentence beside the buttons says how many points
export without their DOS by region and the way to read them (the DOS tab's
*Read the DOS per orbital*).

#### PDOS of chosen atoms

**PDOS of the atoms you choose** *(user, 2026-10-07: "what if we want to be
able to show PDOS of selected atoms/labels? such as S atom, or carbon atoms or
some pi system we are interested in?")*. The DOS tab draws the total and the
three regions by default, and **any set of atoms you select** as a curve of
its own:

**Three numbered steps, in the order a person takes them** *(the user,
2026-10-23: "start with like first select the group of atoms you would like
to extract information from, and then you have to like say give a name to
this selection, and then add this to the plot" — a name box beside a button
read as if typing the name selected the atoms)*:

1. **Select atoms in the Device view** (the card on the left) — MolView's
   Selection page, as anywhere else: atoms picked one by one, *by element*
   (every S, every C), *by label* (any label of the structure, the user's
   included — a label is only a set of atoms here, read and never
   interpreted). **A line under the step says what is selected now** —
   *Selected now: 2 atoms (#13 S, #14 S)* — each atom's number as the view
   shows it and its element — or *none yet* — following the selection
   through MolView's handle (`data.selection.get()`, `subscribe`); the report
   keeps nothing of its own.
2. **Which orbitals** — one menu: *all*, *s*, *p*, *d*, *p_x*, *p_y*, *p_z*.
   The curve is then the selected atoms' orbitals of that type. Each
   orbital's type is the device run's own `<label>.ORB_INDX`, which SIESTA
   writes by default (`WriteOrbitalIndex`, read in `read_options.F90`): one row
   per orbital — its atom, species, `n`, `l`, `m`, zeta, whether it is a
   polarization orbital, and its name (`s`, `px`, `pz`, `dxy` …). **A π
   system** is the selected atoms' *p_x*, *p_y* or *p_z* — the one
   perpendicular to the ring, which is exact when the ring lies in a
   coordinate plane. TBtrans writes each orbital's own DOS and not the terms
   between orbitals (the DOS per orbital, `m_tbt_tri_scat.F90` [Papior2017];
   [`engines/transport-results.md`](?doc=engines/transport-results.md) § 4), so
   a *p* orbital pointing any other way cannot be formed;
   the step says so in one line under the menu.
3. **Name the curve and add it** — the name (`S`, `ring C`; left empty,
   *selection N*) and *Add to the plot*, which stays disabled until step 1
   has atoms. A point whose DOS per orbital is not kept says so here, naming
   the *Read the DOS per orbital* above, before anything is asked.

**The curves on the plot** are listed under the steps, each with its atom
count and orbitals, its colour the next of the plot theme's, several
overlaid, each removable; they follow the selected bias point and frame like
every other curve, and stay while the report is open. **Computed on the
server, on request** — the per-orbital DOS summed over those atoms'
orbitals, from the point's digest (the data file's DOS per orbital,
k-averaged once — the DOS tab's digest line above). Nothing is precomputed
for selections nobody asked for.

**Which index the atoms carry, said where they are picked**
([`model/atom-index.md`](?doc=model/atom-index.md) § 5): one line in the Device
view — *Atoms are numbered as in your structure (user index + 1). The
engine's own files list them by engine index — the digest, and `.TBT.nc` as
sisl reads it, counted from 0; `molbuilder atom-index` shows both, and the
post-processing document how to use them* — the last a link to the kind's
`export_doc` ([`engines/transport-postprocessing.md`](?doc=engines/transport-postprocessing.md)),
which the record route answers beside the record.

#### What it reuses, and what it does not do

**Shared, not copied.** The report draws through the page's chart framework
— the one SCF plot, the plot theme and its series palette, the plot box with
its fitted y-axis titles (§ 1.3) — and besides it reuses:

* **MolView unchanged**: mounted read-only, the frame through its own API. It
  does not colour atoms by label in the scene today; the labels are on its
  Selection page, and `by label` selects a region. Colouring the regions in
  the scene is MolView's to add if wanted — a separate decision, not part of
  this view.
* **The state chip** is the ladder's (`molbuilder.stateChip`, `lib/state-chip.js`).

**What it does not do.** It decides nothing about the physics: no fit, no
smoothing, no number the record does not carry. A curve it cannot draw — a
point not run, an output not written — is said in its card.

#### Frames

**The frame family — the frame an axis of every result** *(the user,
2026-10-10: "frame is orthogonal to all those
calculations so the logical way to present it is that each presentation of
T(E), DOS etc would be able to either plot results from different frames in
one plot with legends, or select a frame for display"; the record's half is
[`engines/transport-results.md`](?doc=engines/transport-results.md) § 5: each point names its frame and carries that frame's rows,
the I–V a `frame` column, the record the frames' `average`)*. The frame is an
axis, as the voltage is, and **every chart card carries the one frame control**
— *one frame* or *all frames* — one component, shown only when the
calculation holds several frames:

| chart | *one frame* — the frame bar's | *all frames* — a legend entry each |
|---|---|---|
| T(E) | that frame's curve at each voltage, the selected voltage bold — as for one structure | every frame's T(E) at the selected voltage; beside them, dashed, the frames' average at it when the frames' weights meet their rule (`record.average`; [`model/structure.md`](?doc=model/structure.md) § 2.2f), and under the card the averaged conductance, its change from frame 0's, the weights' sum and the assumptions — what is said of the weights is the frame-set card's (below) |
| DOS | that frame's total, regions, leads and your selections, at the selected voltage | every frame's total DOS at the selected voltage |
| I–V | that frame's curve, the selected voltage marked | one curve per frame |
| convergence, the device | that frame's device run at the selected voltage | every frame's device SCF at the selected voltage, on one axis |

The seed and the leads have no frame, so their convergence tabs carry no
control. **The points table** lists every (frame, voltage) — each row named
as the frame bar counts, *Frame 2 of 3 · 0.2 V* — and a click moves the frame
bar and the selected voltage together; **the ladder's rows** name the frame
the same way and open the report at that point. A legend entry clicked hides
its curve — Plotly's own legend, nothing built. **The selected frame's
`customized` rows** are MolView's Metadata page's, which follows the frame bar
([`web/molview.md`](?doc=web/molview.md) § 6.4) — never a second copy here.
**The frame set, as it stores itself**: for a cited set of several frames,
a *Frame set* card below the device and the curves — the Transport tab's
(`lib/frameset/card.js`): its count, its rows as the set stores them —
each row's stored name, value and unit — and a table of each frame's rows
numbered as the frame bar numbers them, every row the frames the calculation
ran state, none interpreted, so a pair moved or deleted since takes nothing
from the card; with what is said of the weights, the one place the report
says it, and, in the warning tone, when either file of the cited pair at the
record's path, its `.xyz` or its `.molstruct.json`, is not as the record
pinned it. Its data is `/api/transport/record`'s `frame_set` — the composed
junction's frames and rows as the calculation ran them
(`frame_average.answer`) and `said`, the citation's words, the pair's files
against the record's `files` mapping
([`engines/transport-tab.md`](?doc=engines/transport-tab.md) § 2).
**The PDOS of a selection** is asked at the selected frame and voltage
(`/api/transport/pdos`, its `frame`) — once the frame has settled: while
MolView's movie plays the charts follow each frame from the record and no
PDOS is asked, and its stop asks at the frame it stopped on
([`web/molview.md`](?doc=web/molview.md) § 9.2). **One selection model, one lookup,
one wording**: the frame is MolView's and the voltage the report's, a point is
found by the pair of them and nothing else, and every place a point is named
— the legend, the table, the ladder — says it as `lib/results/point-words.js`
does, the frame bar's numbers through MolView's `toDisplay`; the ladder's row
for a SIESTA vibration's call, by the same module, in the words its wire
form carries — *the relaxation*, *the force constants*, *the equilibrium*,
*mode 3 (2548 cm⁻¹), +δQ*, a mode's frequency in whole wavenumbers, one a
hair below zero 0 (`Call.words`, the one wording of a call, the run's index
and `status` say it too; `runPointWords` names any run's point from its wire
form). The device's
*all frames* is the one SCF plot drawing several runs on one axis
(`lib/scfplot/scfplot.js`, which takes a list of runs, one or many).

## 3. Showing the file

The controller asks the registry "who shows a file named like this?", puts
away whatever was mounted **before** it mounts the new one — the old handle's
`dispose()`, dropping its timers, listeners, 3D contexts and old DOM so nothing
leaks — and mounts the chosen viewer into the one panel. For a viewer whose presenter says
its first paint comes late (`coverWhileLoading`, a field of its record,
[`web/presenters.md`](?doc=web/presenters.md) § 2: trajectory, structure,
spectra) it first drops a near-opaque **"parsing…"
cover** over the panel — the page's own background at 78 % with a blur — so
the *previous* scene can't be mistaken for the new result while it loads; the
cover lifts when the viewer signals it has painted, or failed to (a viewer
that cannot load its file says so in its own status line, and signals too), or after a 15-second
safety timeout. The table viewers (bench sweep, transport, displacement
sweep) draw at once and signal the same way, which drops the dropdown's
*Parsing…* line. Every viewer, and the registry's error card, signals through
the one door, `inspectorLifecycle.announceReady(name, detail)`
(`lib/inspectors/lifecycle.js`), after the browser has painted.

**A reordered run is shown in the engine's order, marked**
*([`model/atom-index.md`](?doc=model/atom-index.md) § 4)*: a SIESTA vibration's stages and the transport stages (all but
the electrode stages, which run on a cell of their own) run on a reordered
copy; their frames, forces, held atoms and labels agree with each other in
the engine's order, and the viewer says so above its tabs — *The atoms are
listed in the engine's order (held atoms first)*, or *(TranSIESTA's order)*,
*; a save or a download writes them in the user order* — from the structure it
holds, at every redraw, never a notice that a poll would clear: the server
words it from the order record (`atom_permutation._SORT_KEY_WORDS`), as it
works out the resolved box. Saving or exporting from it writes the user
order, restored, and says so ([`model/atom-index.md`](?doc=model/atom-index.md) § 4.2, I1); the transport report draws its junction
restored, said by the load's notice. **A run prepared before 2.10.0** states no order: the load
says so — the trajectory tab's status line, kept on every summary line it
writes — and a save, download or hand-over from it writes the structure as
the engine listed it ([`model/atom-index.md`](?doc=model/atom-index.md) § 4.2, I9; user, 2026-10-14: "Write it, warned").

The six viewers you can land in — structure, trajectory, spectra, bench
sweep, transport report, displacement sweep — and the file each opens are
[`web/presenters.md`](?doc=web/presenters.md) § 1's table, checked against the
registrations. Each sits on page-shell's `.card` surface: the structure,
spectra and the three record viewers as one card each, the trajectory viewer's
3-D view on one, with its run badge, notes and plots around it.

A file no viewer claims is not listed; a double-click opens the sidebar's own
file viewer instead (§ 2.1).

## 3a. The Run panel — what ran, with what, and how it went

**A viewer shows a file; the Run panel shows the run the files came from.**
When the folder the picker is bound to is a run of ours — a run directory
([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.4a; a folder no
calculation claims holds none, [`model/parse.md`](?doc=model/parse.md) § 5.0) —
`/api/results/dir` carries its `record` ([`model/parse.md`](?doc=model/parse.md) § 5d), and
the panel sits between the picker and the viewer: the same panel for an
optimization, a vibration, each transport stage and a PySCF run, whichever of
the run's files is open — or, in a transmission run's folder, its
calculation's report (§ 2). It is not a presenter — no file picks it — and it is
hidden where there is no record: a calculation root, whose ladder is
§ 2.4's, and a folder with no run in it. **At a stage's folder it shows the
stage's newest run's record** — the stage view's `record`
([`execution/architecture.md`](?doc=execution/architecture.md) § 3.2), from that run's one reading
(`continuation.stage_shown`'s `RunResult`); of a run of points, the stage
view's `points`, the same view its root's panel shows (below), its count and
the point named first — so the
folder that opens the stage's result says which run it came from.

**A run of points' folder shows the point at work** *(the user, 2026-10-28:
"go with your recommendation")* — a SIESTA vibration's `run-<n>/`, whose
points are its calls, and a bias sweep's run. The folder is not one run: its
points are, each in a folder of its own, so it has no record of its own. The
run of points' view (floor 6, `points_view`, served beside the folder
answer as `points`, `{state, detail, at_work: {point, dir, record, opens} | null,
opens}`) carries **the point the run is at** — the point that is
running; else the last, in the walk's order, whose run holds an engine output;
none before any has — with that point's record, its one wire form, its folder
and the row of the file it opens, each path whole. The panel leads with the
run's count — the view's detail, *relax done · fc done · optical 7 of 21 done* —
and names the point in the page's one wording (`lib/results/point-words.js`,
§ 2.5, *Frames*), *at work: mode 12 (1250 cm⁻¹), −δQ* while the run runs, *the last
to run: …* once it does not; its Deck section is that point's. **What the folder opens is the view's** (`points.opens`): the run's
own result once its root holds one, until then the point at work's file,
listed first by its row — the relaxation's trajectory while it runs.
Re-read with the directory, as every record is: a Reload shows the point the
run has moved on to, and the run's result once it is written.

**A fact has one source; the page may show it twice.** The panel and a
viewer that states the same fact read it from the same file through the same
reader — the trajectory viewer's runtime line (SIESTA version · solver) and
the panel's engine and solver are both the SIESTA family's line readers on the
one `.out` (`siesta_grammar`) — so the two cannot disagree, and the viewers
keep their lines: a run directory copied out of its calculation keeps them too
*(user, 2026-09-27: "the key is to have information source unified rather than
worrying about repeats")*. What must not happen is one fact computed from two
kinds of evidence — a rate estimated from timestamps beside the SCF-timing
instrument's, an end time taken from a file's modification time beside the
output's own `>> End of run`.

**Closed, it is one line** — under it the messages' line where the run has one (below) — the engine and version, the ranks, **when the
job started and its time limit**, how it ended, whether each phase converged,
and how many findings — so it never pushes the result off the screen *(the
person, 2026-12-17: "make the summary text … clear about when the job started,
how long it can run (wall time etc)")*. The start is the job's, as its session
log states it, said as an age (*started 2h ago*); its date stands in
Computation. The limit is the time limit the job was told — the launch's, as
the run script tells its engine
([`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 3.6), a run
here's from its card where the card states one. What the line says of it:

| the run | the line says |
|---|---|
| running | the time its job has **left** of its time limit, counted from the job's start as the monitor counts a queued job's, at each drawing of the panel — *2h left of its 4h time limit* |
| running, past its time limit | *its 4h time limit reached* |
| ended | what the engine **took** of it — *took 3h of its 4h time limit* |
| stopped before the engine's wall time was written — a scheduler's kill at the limit, a stop | *its 4h time limit* |
| told no time limit | *no time limit* — *took 25s, no time limit* |
| its session log states no start (written before the line was) | the engine's wall time alone |

*Sources:* the start `time.job_started_wall_clock_s` and the limit
`time.job_limit_elapsed_s`, from the same session-log line; what the engine
took `time.engine_elapsed_s`; an age by the one helper `timeAgo`, each length
by `timeSpan` ([`web/ui-contract.md`](?doc=web/ui-contract.md) § 4); the count
of time left as [`execution/run-reports.md`](?doc=execution/run-reports.md)
§ 2.1b counts it.

**Open, it has four sections**, in the order a person asks them when a number
looks wrong:

| section | what it shows | from |
|---|---|---|
| **Verdict** | how the run ended — its one ending, since a run is one start ([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.6.1) · each phase's convergence · each finding as a sentence with its number · the last step's largest force on its free atoms and, when it is the larger, on the held atoms · the stress in the (x, y) plane, a transport run's electrode plane — its xx, yy and xy components, in kbar, as the engine printed them, beside the tensor kept raw (`stress_in_plane_kbar`) — or, for a TranSIESTA device, the sentence that it computes no forces or stress ([`model/parse.md`](?doc=model/parse.md) § 5d.6) | `verdict` |
| **Setup** | one table — parameter · default · asked · used ([`model/parse.md`](?doc=model/parse.md) § 5d.3) — the rows where asked ≠ used first and marked; an item the deck does not set reads *engine default*; a key read to several values shows them all, and the engine's own echo beside them; then, folded with its count, the keys the engine read that no catalogue item names; then the pseudopotentials | `setup` |
| **Computation** | engine, build and solver · host and environment · the launch asked beside the ranks the engine ran on — and, for a run a sequence's group sent, the sequence that sent it, by its name, its job the sequence's (`computation.launch.sequence`) · where the run came from, in the one composer's words ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.4): *Continued from* the run its launch record names, or the sentence of a run that continued from none (`continued_from_none`); a point, *Taken over from* the point its run's index names (`taken_over_from`), else *Continued from* or *Started from* its own start — stated only where a record says it ([`model/parse.md`](?doc=model/parse.md) § 5d.1a) · the job's start and the time limit it was told (*Job started*, *Time limit*) · start, end, engine wall time, seconds per iteration by phase · TBtrans's account of its loop and, while its estimate stands, when it was made (a transmission) · peak memory against its limit, each a size in the server's words, and what each percentage is a fraction of, in the monitor's words (`basis_said`) · the exit | `computation` |
| **Deck** | its path and sha256 · whether it is still the stage's current deck (`runs.Run.current`) and, for a gathered stage, what was taken from which run — each as [`model/parse.md`](?doc=model/parse.md) § 5d.4 states it · **View**, which opens it in the sidebar's file viewer (`projects.showPreview`) | `deck` |

**Its messages, off or on** *(the person, 2026-12-18: "result tab can expose the switch too for
the current selected run")*. Under its head the panel says whether the run's messages go to its
channels — *messages to its channels: on*, or *off — its events still recorded, sent to none* — with
one button that switches them, *Switch off* or *Switch on*: the run's switch, `notify-off` in its
folder ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 3.0a), the one `molbuilder jobs notify`
sets — a point's, its run's; at a run of points' root, the run's. Its state is the folder answer's
`notify_off` ([`model/parse.md`](?doc=model/parse.md) § 5.0), carried in the picker's selection
beside the record; the button sends `POST /api/results/notify` and draws the state the server answers,
a refusal said beside it — sent for the folder the answer was read for, a run picked off a
ladder alike, never the scope the page is bound to. A folder in no run shows no line; nor does a
run of points' root before any of its points has run, the panel there having no record yet — its
switch is then a point's folder's, or `molbuilder jobs notify`'s.

#### The Load card

**The Load card, under the Run panel, draws the run's samples** *(the
person, 2026-12-17: "a summary of the utils.csv when present to show the
overall history of loads of the system such that it helps to visually diagnose
if parameters are set in optimial way"; "move those plot into their own
foldable card/panel below run so it does not have to come all the way down
below a long text details and user can open it easily")*.

*What you see.* **Its own fold**: closed, one line — its toggle, *336 samples ·
use, memory and SCF iterations over the run's time*; open, the samples' file
and count, the chart, and under it the monitor's words for what each
percentage is a fraction of. It opens and closes on its own, and the Run
panel's fold leaves it as it is. It is offered where the run's record names
the run's `util.csv` — the run the Run panel shows, a run picked off a ladder
or a run of points' point at work alike — and reads its samples only as it is
opened, so a closed card reads none. **One chart, three lanes on one time
axis** — the time since the run's monitor wrote its first sample, drawn in
hours — each lane one unit, so no chart holds two scales:

| lane | its curves | each a fraction of, or against |
|---|---|---|
| **use, %** | the CPU; each GPU's compute and memory bandwidth | what the job holds ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.1a) |
| **memory, GB** | the job's; each GPU's | the job's limit, a dashed line, where the monitor states one; for a run here, which no queue placed, the node's memory, said as the node's; else none |
| **seconds per SCF iteration** | each iteration of the run's timing file, a point at the moment it ended, each phase in the run's words | — |

- **Colour follows the device** — the job's own the first of the series
  palette, each GPU the next — so a GPU's use and its memory read as one thing
  measured twice, its memory bandwidth dotted in its colour; the iterations
  take the colours after.
- **A sample holds until the next.** The monitor writes a row only when a
  value moves, or after its keepalive
  ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.1), so a
  curve is drawn as steps, never a slope between two samples — the rule its
  time-weighted means are taken by. The iterations are timed by the one rule
  the panel's mean is, each iteration within one SCF of one phase.
- **Facts, no verdict**: what a lane says — the CPU well under what the job
  holds, memory near its limit, iterations slowing as memory climbs — is the
  person's to read. The card's words stay the monitor's summary, in
  Computation (the person's ruling of 2026-09-03).
- The chart is drawn again with each scan, as the whole panel is (*It is
  re-read with the directory*, below), its zoom and the curves hidden from its
  legend with it; a file picked from the same scan carries the record the
  panel holds, and the panel stays as it is. The words under the chart are the
  monitor's, less the two sizes the panel states in the one spelling of a size
  — the limit, the kernel's peak. A run of points' panel shows its point at
  work's samples, as it shows that point's record.

*For developers.* The card reads the record's `load` rows (`samples_file`,
`samples`); its curves are asked of `GET /api/results/load`
([`web/web-api.md`](?doc=web/web-api.md) § 4) by the `util.csv`'s whole path
(§ 0.3). The time axis is `monitored_elapsed_s`, handed to the chart's Export
in the seconds the server sends, through the Export's `data()` (§ 1.2). The
lanes' curves: `cpu_pct`, `gpu<i>_sm`, `gpu<i>_memutil`; `mem_gb`,
`gpu<i>_vram_gb`; the limit `mem_limit_gb`, from the monitor's `[UTIL-BASIS]`
line, written as its samples start, and a run here's node memory from
`[MACHINE]`'s `mem_gb`. **The server names each curve** — its row of the chart
table, its words, its device — from the monitor's own declaration of its
columns (`monitor_log`'s `CSV_*`); the page names none. The steps rule is
`util_csv`'s; the iterations' timing is `scf_timing_rows`
([`model/parse.md`](?doc=model/parse.md) § 5c); the card's words are
`instruments.utilisation`'s. **Built from the page's framework alone** (§ 1.3):
the plot box, the theme and its series palette, a threshold's dashed line
(`thresholdMark`), the chart's own Export (§ 1.2) — `run-load` in the chart
table; its module is `lib/results/run-load.js`.

**Generic, so a new fact is a label.** The panel does not know engines or
kinds. It walks the record's parts and renders each field through one table
of labels and formatters keyed by the field's name — a duration as a
duration, a time of day as a time of day — and a field the server words
beside it, `<field>_words` (a size by `units.size_words`, a switch by the
catalogue's *on* / *off*), in those words, as a field's none the server says
(`<field>_none`) is said in its row — so a field
the backend starts stating appears with one label added, and a field the
record leaves out ([`model/parse.md`](?doc=model/parse.md) § 5d.1a: not stated,
so not shown) leaves no row. A field the table has no label for yet shows
under its own name, so nothing the record states is hidden; the table's order
is the rows' order.

**It is re-read with the directory**, not on a timer: the picker's scan is
the one source (§ 2.1). The picker carries the record in the same selection
event as `place` and `ladder` (§§ 2.3–2.4), and forgets it at the start of
every scan, so a failed or superseded scan cannot leave one folder's record
under another folder — the fault § 2.1's *Why the header names the folder*
warns of. A live run's panel shows the
record as of the last scan; Reload refreshes it with the menu.

*Module:* `lib/results/run-panel.js` renders into `#results-run-panel`,
listens to the picker's selection event — and to its scope event, because a
scan that fails announces nothing: from the moment the panel is bound to
another folder it is hidden until that folder's scan lands — and owns
`lib/results/run-panel.css`; it draws the Load card too, into
`#results-load-panel` in the panel's own classes, whose chart is
`lib/results/run-load.js`, mounted as the card opens and released with it. `results/viewer.js` does not know it: § 1 keeps it to pick,
dispose and mount.

## 3b. The file card — what a file is, and who wrote it *(user, 2026-10-04)*

*("we can have a UI component where it would respond to the currently selected
file under a directory: if it is part of a manifest file, it can explain where
this file comes from and what it contains. if it is generated by the engine,
then the UI would just say this is not part of the file generated by
molbuilder.")*

**One line about the file in hand, beside the picker.** The file in hand is the
dropdown's, or a file single-clicked in the sidebar inside the folder whose
files the card holds (`projects.onChange`, [`web/projects.md`](?doc=web/projects.md) § 2) — the panel's, or,
after a run is picked off the ladder, that run's folder while the sidebar stays
on the calculation; a click changes the card and nothing else — the mounted
viewer stays (§ 2.1). A file clicked in another folder leaves the card as it
was.

| the file is | the card says |
|---|---|
| **one molbuilder writes** — a row of the catalogue, read back with its run's label | what it holds, who writes it and when: *"the marker the run script writes when the job ends. Written by the run script, as the run ends; or its exit trap, when the script fails on its own before it."* |
| **one half of a saved structure pair**, in a folder no calculation claims — a structure with its sidecar beside it, or that sidecar | what it holds and who saves it — Save on the Molbuilder tab, or Export on the Results tab (`runs._saved_pair_row`) |
| **a file of a calculation whose description does not read** — its `task.json` refused by its reader — **or of a folder whose own record does not read** (its `calcdir.json`, `calcdirs.unread`) | *whose file this is cannot be said here*, then the reader's own words — the way out among them — never *not written by molbuilder*: the folder is a calculation's, and what its files are waits on its description *(the user, 2026-10-13: every file of three spectrum calculations described before the stage groups read as not molbuilder's)* |
| **anything else** — the engine's, SLURM's, a person's | *not written by molbuilder* |

**The words are the catalogue's, and the card composes none.** Each file of
`/api/results/dir`'s answer carries `about` — `{ours, what, writer, when, kind}`
(`kind`, what losing the file costs, the catalogue row's —
[`execution/project-layout.md`](?doc=execution/project-layout.md) § 5 —
or `structure` for a saved pair; a catalogue row's answer also its wire
form's `name`, `level`, `where` and `only`, `runfiles.row_words`),
`{ours: null, unread}` (the reader's refusal of the folder's description,
or of the folder's own record, `runs.place_of`'s `problem`), or `{ours: false}` — the run door's `about(path)`
([`execution/architecture.md`](?doc=execution/architecture.md) § 3.2) over the
one catalogue, `runfiles.WRITTEN`
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.2), whose
rows are also the contract's manifest
([`execution/project-layout.md`](?doc=execution/project-layout.md) § 5) and the
Task setup card. A file is the catalogue's only when its name reads back with
its run's label, so SIESTA's `fdf.<stamp>.log` is not taken for a log of ours
by its suffix. In a transmission run's folder, the report the menu lists
first rides with the folder's files, so the card says what `task.json` is.

*Module:* `lib/results/file-card.js` renders into `#results-file-card`, listens
to the picker's selection event and to `projects.onChange`, reads the `about`
the picker's scan already holds — no request of its own — and owns
`lib/results/file-card.css`.

## 4. What a mounted viewer remembers

Each viewer keeps a small amount of state, and it's worth knowing the shape
because it explains how Reload behaves. A viewer holds: the **parsed file**
(replaced whole on a file switch; the spectra viewer lays on it only the
views a person asks of the same file, § 4.2), your **per-file view** (which
frame or which mode you're looking at — reset when you switch files; on the
spectra viewer, the weights typed and not written, kept over the follow's
redraws and dropped with the file, [`web/spectra.md`](?doc=web/spectra.md) § 3.4), and your
**per-session preferences** (which survive a file switch). While the run is
live — on the spectra viewer, or the newest run of a stage it shows a weight
column for ([`web/spectra.md`](?doc=web/spectra.md) § 3.4) — a **poll timer** is
running (§ 4.1).

The one rule to remember: **"Reload = open the same file again."** Reload is
not a special path — the viewer showing the file is put away and mounted
afresh, the exact same clean reload a file switch does (cancel anything in
flight, clear derived data, reset the view, keep your preferences), every
viewer the same way. So a trajectory opens again at its newest frame, as a
load opens it, and the camera refits; what a viewer holds only for itself
starts over (the movie's speed and loop, the force scale); preferences kept in
the workspace survive it (the spectra viewer's,
[`web/spectra.md`](?doc=web/spectra.md) § 7). Two guards back it up: a **late response from a
previous file can't write into the current view**, and **partial frames** the
parser flags as in-progress are shown in the list but kept out of the plots.

### 4.1 A viewer follows the run, and the server says how the run is doing

A viewer showing a file **follows the run the file belongs to** — the spectra
viewer also each run its weight columns speak of ([`web/spectra.md`](?doc=web/spectra.md)
§ 3.4), each stage's `live` served with them: it polls
while the run is **live** — queued or running — and stops when it is not:
finished, failed, *not run* (a point its ended walk never started), *left
out* (a point its run's pick never chose), or never launched, when nothing
more will arrive. *Live* is
the run's state, and that state has one door: `run_status`, built on how the
run's process ended (`runrecord.ending` —
[`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2,
[`execution/architecture.md`](?doc=execution/architecture.md) § 3.2), the answer the
Run panel and `jobset status` give.

**What the field is.** The server sends it with the file:
`/api/watch/load`, `/api/watch/data` and `/api/spectra/load` each carry
`run: {state, detail, completeness, its_run_words, live, engine_elapsed_s}`
for the run the file belongs to — `completeness` what its result is fit
for (`job.completeness_of`), `its_run_words` its state said beside the
file in the one wording, its joiner with it — *; its run: failed -- …*
(`job.its_run_words`) — and, once it is not live,
`engine_elapsed_s` its own length, the engine's wall time from launch to
exit its record states — the Run panel's — or `null`
([`web/web-api.md`](?doc=web/web-api.md) § 5a gives each key).

**How it is read.** By one door, `runstatus.run_answer`: the run door's
state for a run's file, the run of points' one reading for a file of a
run of points no call's own — its folder, and the run its name reads back
to — and, on the Spectra page's load, for its result at the run's root
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1). A run whose
launch record does not read — or a run of points whose records do not, at
its root — is `unreadable`, never live, the file named in its `detail` —
the viewer stops and says it.

**When it is `null`.** On the watch routes, for a file that belongs to no
run — an upload, a folder no calculation claims. The Spectra page's load
never answers `null`: a result in no run is refused
([`web/web-api.md`](?doc=web/web-api.md) § 5a).

**A viewer never decides from the file's own ending**: an output that states its end belongs to a job that may
still be deriving its result, and one killed mid-step states nothing at all,
so a viewer that decided by the file would follow it until the page closed.

**The end is read before the file's last read.** When the server finds the
run no longer live, it reads the file again if it has changed since the read
before — so what a viewer stops on is the file's last state, in the answer
that says the run is over; a run that stops — a crash, a kill its monitor
saw — stops the polling in the same step as a finish.

**What a poll costs.** On the trajectory routes (`/api/watch/*`) the run's
state is asked whenever the file has nothing new — a load, and a poll that
finds it unchanged; a poll that brings new content leaves it as it was, since
the run was writing. The spectra load asks it at every load and every poll. Each output's
ending is read once per version of the file (`_run_ending.ending_of` keeps it
by the file's size and modification time), so a quiet poll costs a look at
the run's folder; and an output that states how it ended takes the ending
its own parse just read, so a load reads its file once.

### 4.2 For developers — the buckets, and how they are written

**The buckets have names in the code — five, not the four described above.**
Read from `lib/trajectory/core.js`, which is the shipped implementation:

| bucket | holds | reset |
|---|---|---|
| `fileState` | path, mtime, label, the parsed data | replaced **atomically** on each `LOADING → LOADED` |
| `viewState` | per-file interaction (first fit, picks; the spectra viewer's weights typed, `weightsTyped`) — **not the playhead**, MolView owns that | on a file switch |
| `uiPrefs` | per-session knobs — empty on the trajectory viewer, whose playback knobs are MolView's; the spectra viewer's view preferences ([`web/spectra.md`](?doc=web/spectra.md) § 7) | never — this is the "survives a file switch" half |
| `lifecycle` | the poll timer, the abort controllers and the poll's count of passing failures; the spectra viewer's animation temperature's pause and its ask (`thermalTimer`, `thermalAbort`); the spectra viewer's weights written, each stage's column answered and when it landed (`weightsWritten`) | on `LOADING` — the temperature's pause and ask aside, which run on, the temperature typed still the person's, one typed while the load is on its way asked once the load's answer is drawn — and every one on dispose (`IDLE`); the failure count again by each answer laid (`APPLY`) |
| `derived` | recomputed from `fileState` — empty on both viewers today | with `fileState` |

#### What "atomically" means

**A name and the data that belongs to it are written together, or neither
is.** `transition("APPLY", …)` will not accept a payload without a `path`,
and drops one whose path is not the file on screen — whatever the viewer is
doing when the answer lands: a trajectory viewer polls while it follows a
run, and again when the browser tab comes back into view, a file that
settled or stopped included. **One answer names the file instead of being
checked against it: a load's.** The trajectory viewer takes the name the
server read (below) — it may differ from the one asked for — and every later
answer must name that one. A poll that finds nothing new (`changed: false`)
carries no name: the viewer gives it the name of the file it polled for,
read when the poll went out.

**Where the name comes from — and it is NOT the same on both sides.**
Getting this backwards would break a viewer completely, so it is spelled
out:

| viewer | the name compared | where it comes from |
|---|---|---|
| trajectory | `r.path` | the SERVER's reply — `/api/watch/load` and `/api/watch/data` carry it when they send a file, the file the server actually read |
| spectra | the requested path | the browser's own string, echoed by `fetchResults(path)` — **`/api/spectra/load` returns no `path` at all** |

Either way `APPLY` compares against `state.fileState.path`, and either way
a stale reply is refused because its own name no longer matches rather than
because a number moved.

> **Do not "tidy" the spectra side into using a server-echoed path.** There
> is none to use, and adding one would not be equivalent:
> `blueprints/spectra.py` resolves the request through
> `_resolve_within_roots`, which expands `~` and follows symlinks. The echoed
> absolute path would then differ from the string the viewer was handed
> whenever either applies, `APPLY` would drop
> **every** payload, and the viewer would render nothing at all — in
> silence, because a dropped payload is a `return`, not an error. The
> spectra guard is correct precisely because one string feeds both sides.

**The guard is the path.** The status banner, the consecutive-error count and
`stopWatch` each ask *is `path` still `state.fileState.path`?* A fetch still
in flight when the viewer is put away fails it, because `fileState.path` is
null by then. A path cannot tell two loads of the *same* file apart;
`signal.aborted`, checked beside it, does.

Two consequences worth stating, because they are the point:

- **an anonymous write cannot be expressed.** `APPLY` throws without a
  path, so "write this data" with no file attached is not a thing a future
  caller can accidentally do;
- **there is one door per panel to the load endpoint**: every load and every
  poll goes through `fetchResults`, which returns the answer paired with the
  name it asked for, and `loadByPath(path)` takes the dropdown's pick as its
  argument.

**Both halves are proved on runs the road made** *(user ruling, 2026-09-03:
"e2e means you can calculate a CO2 molecule within 5 min and use that output
to do this")*: the trajectory viewer draws a real H2 relaxation
(`test_siesta_run_in_the_viewer_e2e.py`) and the spectra viewer a real CO2
vibration's spectrum, picked from the dropdown
(`test_siesta_vibration_e2e.py::test_the_results_tab_shows_a_siesta_vibrations_free_atoms_infrared`)
-- a load whose caller lost its `path` draws nothing. The guards themselves
are fed what the server answered while real runs ran
(`test_the_viewers_follow_a_real_run_e2e.py`): an answer for another file and
one after dispose, through both arms of the trajectory's `applyNewData` --
the one for an answer with nothing new among them -- and an answer refused
draws nothing: another file's frames never reach a movie that could take
them.

`derived` is the one the prose above folds into "the parsed file", and it is a
separate bucket for a reason: it is **recomputed**, never written by a
handler, so it resets with its source and cannot outlive it.

One `transition(target)` moves between `IDLE`, `LOADING`, `LOADED`,
`WATCHING` and `ERROR`. **The file and its name are written only inside
it** (`APPLY`), and so is every reset of `lifecycle` and `derived`;
`viewState` and `uiPrefs` are the two an event handler may touch directly,
because a frame scrub and the toggle that hides the held atoms (the
trajectory viewer's *Exclude frozen*) are not state transitions.
**Beside it, by name, the writes it does not make** — each the one door's
own, so none can write another file's data:

- **a weights write** (*Write weights*, [`web/spectra.md`](?doc=web/spectra.md) § 3.4):
  the column it answers, kept in `lifecycle.weightsWritten` and laid on the
  shown file's weights only while its file is the one on screen — over a
  follow's answer that left before it too, that answer's column dropped,
  the rest of it drawn;

- **a request's own handles**: the abort controller a load, a poll, an
  *Update* or an animation temperature makes for its own request, the
  poll's in-flight mark, set as the request leaves, and the animation
  temperature's pause before it asks (`loadAbort`, `watchAbort`,
  `watchInFlight`, `viewsAbort`, `thermalAbort`, `thermalTimer`, each in
  the `lifecycle` bucket) — `transition` is what aborts and clears them: a
  load every one but the temperature's pause and ask, which run on — the
  temperature typed is still the person's, and one typed while the load
  is on its way is asked once the load's answer is drawn, never taken
  before the server has ([`web/spectra.md`](?doc=web/spectra.md) § 4.1); dispose every one, so
  nothing writes a choice once the panel has gone;
- **the spectra viewer's views, laid on the file on screen**: an answer to
  *Update* replaces the results' views — the infrared and the Raman, what
  each could not give, the share said back, each mode's marks and class,
  the Methods paragraph ([`web/spectra.md`](?doc=web/spectra.md) § 2.1), the table across the stages
  and each stage's weights (§ 3.3, § 3.4 there) — and an answer for the
  animation's temperature each mode's thermal spread and the temperature
  they are at (§ 4.1 there): the file has not changed, so the parsed file's
  other fields stay as they are; each lays its answer only while its own
  file is still the one on screen.

> **Both shapes exist in the source, on purpose.** The render code still reads
> the flat `state.X` names, and the buckets carry
> getter/setter aliases so those keep working — the storage moved, the callers
> did not. It is a bridge, not a second design: there is one home for each
> value and the alias reads it.

## 5. A finished run is cited

A calculation that builds on a finished result cites it
([`execution/project-layout.md`](?doc=execution/project-layout.md) § 7,
invariant 2a); a transport calculation's citation is
[`engines/transport.md`](?doc=engines/transport.md) § 1 (what can be cited:
§ 3.1 there).

## 6. Watching the machine — the server-load strip

Below the viewer sits the always-visible **Server load** card — what
the machine itself is doing, as opposed to what your calculation produced. It
mounts on this tab and no other, because this is the tab you sit on while a run
proceeds; putting it on every page meant every page paid for a 1 Hz hardware
probe nobody was reading.

**It is collapsed on your first visit.** You click the `≡` pill to open it, and
that choice is kept while this browser tab is open (it resets when the tab
closes, and another browser tab starts collapsed — a page's layout, not a
setting). The default is deliberate: an expanded strip would cover the bottom
of the plots on every fresh visit, so you opt in to it rather than it opting
you in.

While it is open, it asks the server for a fresh reading **once a second** and
keeps the last **600 readings — ten minutes** — as a sparkline behind each
number. It stops asking entirely when you collapse it, and pauses while the
browser tab is in the background: a hidden widget doing 1 Hz server work is pure
waste. Each cell colours its line by the current value — green below 50%, amber
below 80%, red at 80% and above.

### 6.1 The five cells, and the question each answers

| Cell | Number on the strip | The question it answers |
| --- | --- | --- |
| **CPU** | busy %, and `~N/M cores` | Is this machine's CPU busy, and on how many cores? (A run's own share of what it holds is the Load card's, § 3a; [`execution/run-reports.md`](?doc=execution/run-reports.md) § 2.1a.) |
| **RAM** | busy %, and used/total GB | Is this box about to run out of memory? |
| **GPU** | SM compute % — SM, the GPU's streaming multiprocessors | Are GPU kernels actually running? |
| **GPU BW** | memory-controller % — BW, the GPU's memory bandwidth | Is the GPU waiting on memory rather than computing? |
| **VRAM** | busy %, and used/total GB | Will a bigger system fit on this card? |

The GPU cells only appear when the server reports a usable GPU (§ 6.3).

### 6.2 The detail block is the part that diagnoses

Under each number is a text block that is always on screen, never a hover
tooltip: a tooltip re-positions on every 1 Hz redraw and cannot be read. The
blocks carry the numbers a percentage alone hides:

- **CPU** — how many physical cores this box has, how many logical ones if SMT
  (simultaneous multithreading, hyper-threading) is on, and how many core-equivalents are busy right now. *Why it matters:*
  "50%" on a 20-physical / 40-logical box could mean ten cores pinned or twenty
  threads half-idle; `~10.0/20 cores` says which. It also prints the Unix load
  average over 1, 5 and 15 minutes and flags **`[over-subscribed: load > physical
  cores]`** — a run queue that is queueing looks identical to a healthy one at
  100% CPU, and only the load average tells them apart.
- **CPU, per socket** — on a multi-socket box, one row per socket. When one
  socket is above 70% and another more than 50 points below it, the block says
  **`[asymmetric: likely NUMA-pinned to one socket]`** — NUMA, non-uniform
  memory access: each socket has memory nearer to it. *Why it matters:* a
  SIESTA-GPU run pins its ranks to the socket nearest the GPU, so the other
  socket sitting idle is the sign the pin is **working** — aggregate CPU% reads
  that same healthy state as "the machine is half-used". Both sockets half-busy
  is the bad case: ranks spread across sockets, paying the interconnect penalty.
  (Absent on single-socket hosts and wherever `lscpu` can't be read.)
- **RAM** — used and total in GB.
- **GPU / GPU BW / VRAM** — one breakdown per device: name, SM compute %, memory
  bandwidth %, VRAM used/total, power draw, temperature, SM clock and memory
  clock. *Why those four extras matter:* power dropping mid-run means a thermal
  or power cap has engaged, and the SM clock falling while utilisation stays at
  100% is usually the underlying cause. The GPU BW cell adds the reading that is
  hardest to guess: **high bandwidth with low SM compute means the kernel is
  waiting on memory, not computing — more ranks won't help, a smaller block size
  might.** Fields the chip doesn't expose show as `—` rather than a zero.

### 6.3 When the GPU cells are missing

An empty GPU list has two causes, and they are opposite news:

```mermaid
flowchart TD
  Q["server reports no GPUs"] --> A{"is there an nvidia-smi<br/>to ask?"}
  A -->|"no — this is a CPU-only install"| CPU["cells hidden, nothing said<br/>(nothing is wrong)"]
  A -->|"yes, and it failed or timed out"| ERR["cells hidden AND a warning line<br/>under the strip saying why"]
```

The server tells them apart with a `gpu_error` field on every reading: `null`
when this host simply has no GPU support installed (no `nvidia-smi` to ask), and
the reason as text when `nvidia-smi` **is** there — meaning this box is meant to
have a GPU — and could not answer: its own words when it exits with an error, or
that it timed out. Only the second case prints anything, because only the second
case is something being wrong.

A silent empty strip reads as *this machine has no GPU*: a driver whose
userspace library runs ahead of the loaded kernel module leaves `nvidia-smi`
dead, and every GPU calculation submitted meanwhile fails, since CUDA reaches
the driver the same way.

**You do not have to open the card to find out.** A fault that is only visible
inside a folded-away card is a fault nobody sees, and the card is folded by
default — so when the reading comes back faulted, the `≡` pill itself turns
amber and grows a `!`, and hovering it gives the reason. That is the one part of
the card that is always on screen. To get it, a collapsed card makes **exactly
one** request when the page loads and reads nothing from it but `gpu_error` —
one request per page load, not a stream, so the "collapsed means no polling"
rule still holds.

One more thing to know when you see that warning: **the server asks the driver
again every few seconds** (a reading is kept 3 s, and `nvidia-smi` runs as a
child process with a time limit, so a stuck driver never holds the server). Fix
the host and the next reading clears the warning — nothing needs restarting.
The server log carries the same message at warning level on each reading that
fails, so it is also in the terminal you started the server from.

## 7. A worked example

You just ran a SIESTA geometry optimization; its run folder is
`projects/BDT/optimization/<calculation>/<stage>/run-0/`. Open the **Results** tab and pick that folder:
the picker opens what the run door answers, the run's `<label>_<stage>.out`,
and the controller mounts the **trajectory** viewer — a 3D movie of the relaxation plus energy and max-force
plots. The structure the viewer holds carries the run's own periodicity,
composed on the server (`/api/watch/load`: the cell from the output logs, the
axis kinds from the run's own deck, `runs.declared`) — so what MolView's Cell
page shows, and what an Export → Data writes, is the run's stated intent
rather than a browser guess. Because the run is
still going, the viewer polls `/api/watch/data` every
15 seconds and appends new frames live.

When it converges, **you do nothing here** — the next calculation CITES this one.
You open the tab that owns it (Transport, for a junction) and pick this run;
`prep` fuses the final geometry with the labels itself, with the sort and the
gates a hand-made copy never had (§ 5).

## 8. When there's nothing to show

If no presenter is registered at all, the error goes to the browser console
and every file falls to the fallback card; if the registry did not load, the
picker bar is hidden. Neither leaves a blank panel. If the folder simply has no results yet, the picker
shows a placeholder and stays put — Reload remains one click away.

## 9. Where the module stands — classic scripts

The Results shell — `results/viewer.js` and `lib/results/file-picker.js` — is
classic script on `window.molbuilder.*`, loaded in order by the runtime
registry. Which front-end modules are ES modules is
[`web/overview.md`](?doc=web/overview.md) § 6;
[`plans/plan.md`](?doc=plans/plan.md) holds no item converting these.

## 10. Test map

- `test_results_blueprint.py` — the page + the registered presenter set + script
  order.
- `test_coming_back_to_the_tab_e2e.py` — coming back to the tab (§ 2.1,
  *Come back to the browser tab*; [`web/trajectory.md`](?doc=web/trajectory.md) § 5) on a real run: a page
  restored from the back/forward cache makes one scan and one
  `/api/watch/data`; a tab made visible again asks `/api/watch/data` at once.
- § 2, a transmission run's folder:
  `test_transport_on_a_real_junction_e2e.py::test_a_transmission_runs_folder_opens_its_report_at_its_point`
  (the run door's answer, every point of the road's two calculations) and
  `::test_the_results_tab_opens_a_transmission_folder_at_its_point` (the
  menu, the point selected, the header, the Run panel's loop, your pick kept
  on a rescan).
- `test_results_views.py` — the folder answer and the views it is read
  with, through the route, on a road-made vibration and optimization: each
  folder's own state, the run of points' view at its root and its points'
  folders, the point a folder is, the ladder's every run, and every path
  whole (§ 0.2, § 0.3, § 2.4, § 3a); the switch of a run's messages read and
  set through `/api/results/notify`, a point's folder switching its run's.
- § 0.1, a stage's folder:
  `test_results_views.py::test_a_stages_folder_opens_its_newest_runs_result`
  — on the carried CO₂, the page's reading of its stage folder opening its
  newest run's result, path whole, and the stage's view
  (`body.get("stage")`: the route sends the views at the top level, so it
  fails at the assertion, never with a `KeyError`) opening it as that
  file's row; a run-1 opened beside it by a refused send, holding none:
  nothing opened, the pair's `no_result` sentence naming run-1. On a real
  run, `tests/test_siesta_vibration_e2e.py::test_consolidate_writes_a_stopped_runs_result_from_its_calls`:
  a stopped run as an earlier molbuilder's job leaves it, no result at its
  root — nothing opened, the sentence naming `jobset consolidate` for its
  calculation and stage, and that line, typed, writing it.
- § 2.4, a stage's line: the same real run — before the write, run-1
  holding no result while run-0 holds one: its row's `no_result` the
  stage view's sentence and its `result_line` `None`
  (`row.get("result_line")`), never the older run's line; after it, its
  `result_line`, the line the verb prints, and no `no_result`. The
  carried CO₂ holds no plan, so its row reads *described* and asks
  neither (§ 2.4).
- `test_run_panel_messages_js.py` — the Run panel's switch on the served
  page: a run's folder selected, a run picked off its ladder, and a file of
  the same scan picked after a switch (§ 3a).
- § 1, the header's kind:
  `test_inspector_registry_e2e.py::test_the_header_names_the_file_on_screen_as_the_menu_heads_it`
  — the file's heading in the menu, as it opens, after a tab return and after
  a sidebar walk, on a real SIESTA relaxation.
- `test_results_file_picker_e2e.py` — a tab return's rescan of the file on
  screen leaves no *Parsing…* up (§ 2.1, § 2.2).
- `test_siesta_stopped_run_e2e.py::test_the_run_panel_says_what_ran_and_why_it_stopped`
  — the Run panel (§ 3a) on a SIESTA run the road makes and stops: the closed
  line, the four sections and the Load card, the deck's View, and hidden for a container and
  under a rebind whose scan fails.
- `test_siesta_optimization_run_e2e.py::test_the_run_panel_says_when_the_job_started_and_draws_its_load`
  — the closed line's start and *no time limit* for a run told no time limit; the
  Load card's three lanes, each title within its lane (§ 1.3), its reference
  line, its basis words and its Export, its time drawn in hours, a file picked from the same scan keeping it,
  on the road's H2 relaxation;
  `::test_the_runs_load_is_its_samples_and_the_iterations_its_mean_is_taken_over`
  — the route's answer against the run's own files; and
  `::test_a_run_picked_off_its_ladder_draws_its_own_load` — a run opened from
  its calculation's ladder draws its own Load.
- `test_wall_reaches_the_engine_e2e.py::test_the_record_says_when_the_job_started_and_its_time_limit`
  and `::test_the_run_panel_says_the_wall_a_run_here_was_told` — the job's
  start and the 20 s time limit a run here was told, in the record and in the
  closed line.
- `test_trajectory_transition_js.py` and `test_spectra_transition_js.py` —
  § 4.2 run on each viewer's own state machine: each transition, what it
  clears and the timer it leaves running, and the flat names writing
  through to their buckets.
- § 4.1, the run followed by the server's answer: `test_the_viewers_follow_a_real_run_e2e.py` (the trajectory's
  settle, badge and poll loop and the spectra viewer's follow, each fed what the
  server said of real runs as they ran, finished and failed, and of a
  calculation prepared and never launched).
