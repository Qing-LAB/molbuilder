# molbuilder — project profile (contract-discipline)

- code globs: `molbuilder/*.py`, `molbuilder/**/*.py`, `molbuilder/**/*.js`, `molbuilder/**/*.css`, `molbuilder/**/*.html`, `molbuilder/**/*.toml`, `molbuilder/**/*.sh`, `tests/*.py`, `tests/**/*.py`, `tests/data/*.toml`, `tools/*.py`, `scripts/*.sh`
- destructive commands: refuse
- busy lock: `.test-progress/*.lock`
- python: conda env molbuilder
- src: .
- package: molbuilder
- env: MOLBUILDER_CONFIG_DIR={run}/config, MOLBUILDER_PROJECTS={run}/projects
- plan: `docs/plans/plan.md`
- ask first: sbatch, conda install, conda create, conda remove
- tool traces:

## What it is for

Stated in `docs/design.md`, *Mission* and *Stance*; every design is judged
against it first, and only the person changes it.

- **Purpose**: a scientist builds a molecular structure and runs an
  optimization, a vibration or a transport calculation on it with SIESTA or
  PySCF, and reads its results in the Results tab or a notebook.
- **Who does what**: molbuilder writes the setups, runs them, reads them back
  and says what may be worth checking. The experiment, the recipe and every
  scientific choice are the person's; what molbuilder chose for them is said.
- **Shape**: one road for every calculation — describe, prep, launch, status —
  bending only on the axes of `docs/execution/architecture.md` § 0; what
  differs is a record, never a branch; the command line and the pages call the
  same functions; a job's folder runs without molbuilder installed.
- **What goes first**: the calculation goes on, over any check, report or
  upkeep of molbuilder's own; what was computed is never lost or changed; a
  true statement over a complete-looking one; fewer pieces over covering a
  case nobody meets.
- **How it is used**: `docs/workflow.md` § 5 and § 9, the whole road once in
  `docs/execution/worked-example.md`.

## Where the rules live

- The contracts under `docs/` are the rules, grouped by domain
  (`docs/README.md`, *Structure*); each chapter's header names its role and
  domain (R2) — a guide explains, a reference is never binding — and the
  index's *Owns* column says what each chapter owns; the owner of a rule is
  the contract that states it. `docs/toc.json` is their index, regenerated
  by `GET /api/docs/toc`; its only hand edits are a new folder's group and a
  top-level document's spine line (`docs/web/tabs.md` § 5.3). `docs/archive/` is history, not rules.
- `docs/architecture.md` § 3 indexes the modules by layer and object;
  `docs/execution/architecture.md` names each module's floor and the door
  (the one function) other code asks for each fact — "one home" means a fact
  is stated at its door and asked everywhere else.
- In `docs/execution/`: `job-contracts.md` owns the file catalogue
  (`runfiles`), run files, warm files and scratch; `checkpointing.md` the
  saves; `job-system.md` and `job-request.md` the jobs; `runs-of-points.md`
  the run of points — the walk, the index, the declaration
  (`jobset.points.PointsOf`), the kind's pick and what a planned point's
  folder holds (§ 1.2b); `run-reports.md` a run's messages and who sends each; `monitor-plugins.md`
  what runs when something happens to a run, the run's summary and its lock,
  and what a view reads.
- Durable decisions, with their reasons: `docs/design.md`, *Decisions*; the
  person's words on an open item: that item in the plan. Words: the index in
  `docs/README.md`.

## Prior art

None named: molbuilder settles a question from its own chapters and the
engines' manuals (SIESTA's under its env's `Docs/`, PySCF's), read before any
design that leans on an engine's behaviour.

## Layers

Two layerings, both kept by review (`docs/execution/architecture.md` § 1):

- **import depth** — L1, L2, L3: an L1 module imports nothing above it, L2
  may import L1, and only the two surfaces, `cli` and `web` (L3), may import
  both (`docs/architecture.md` § 3; `docs/process/code-audit.md` § 1c (e));
- **floors** — 1 to 7, the surfaces last (`docs/execution/architecture.md`
  § 2, § 2.1's table; rule A7, with the exceptions it names).

An import pointing up either layering is a finding wherever it sits — at a
module's top or inside a function — apart from A7's named exceptions.

## Rules for building here

- **How you work**: `docs/process/conventions.md` § 1; a design is written
  into its contract and agreed before any code (the plan, *How a release
  closes*, step 1). A new requirement is first fitted to what exists.
- **One way for each job**: `docs/architecture.md` § 2, the task → tool table,
  and `docs/execution/architecture.md` § 3.2, one door per fact. What these
  settle most often:
  - what differs by kind or engine: a row of the kind or engine table
    (`docs/execution/architecture.md` § 3.3), never an `if` on a name;
  - an engine's file: read through the parser module, never opened by its
    user (`docs/model/parse.md` § 4a, § 5.5);
  - **work done because a run moved on, a point ended or a run ended: a
    monitor plugin**, one function and one table entry
    (`docs/execution/monitor-plugins.md`). The monitor, the run script, a
    kind's step and a page are never given such work by hand;
  - a file written: `persist`, whole and then put in place; the summary of a
    run alone is added to, under its lock;
  - a file name: `runfiles`; a refusal: the edge that says it
    (`docs/execution/job-contracts.md` § 6.1).
- **The shape of calls and commands**: `docs/process/conventions.md` § 3; the
  verbs, `docs/execution/job-system.md` § 5.3.
- **Names**: the word index of `docs/README.md`; a word it holds is used for
  nothing else, and a new one is entered in the same edit.
- **Documents**: `docs/README.md`, R1 to R5. A contract states the rule and
  points at the plan for what is not built.
- **User documents**: `docs/ops/getting-started.md`,
  `docs/execution/worked-example.md` and the guides, whenever something a
  person types or sees changes.
- **Decided by the person**: every design change, and every change they will
  see beyond what they agreed; what is removed, listed before the commit; the
  words of a page or message that carry a scientific statement; a push.
- **Left for later**: the plan, under *What runs next* or the release it
  belongs to.

## Code that runs elsewhere

Modules copied beside a job and imported there without molbuilder: the
members of each bundle in `runwrap.BUNDLES` (`runwrap.members`) — the
monitor's, a SIESTA vibration's own steps (`plan`, `record`, `pick`)
and its plugin `spectrum`, and the PySCF script's imports — all gathered by one closure
(`runwrap.bundle_members`) from each module's `TRAVELS_WITH`. Each imports
the other members both ways (`try: from .x import ...` / `except
ImportError: from x import ...`) and declares `TRAVELS_WITH` for what it
imports. Check: build the bundle in scratch and import every member with the
job env's own Python, by its path, `-I` and no molbuilder on the path;
`tests/test_monitor_notify_policy.py::test_each_bundle_loads_on_the_packages_its_row_allows_alone`
does every bundle on its row's packages alone. A point its job plans in a
container holds only what is its own (`runs-of-points.md` § 1.2b, *What a
planned point's folder holds*): it runs the container's one copy of the
programs, and every program a run script starts or checks is named through
`_mb_programs` (`runwrap.PROGRAMS_VAR`, `runwrap._program`; `..` for a planned point, `.` otherwise)
— a program named any other way in a run script is a finding.

## What runs in an env is the env's own

`docs/ops/installation.md` M6 (the user, 2026-11-21: *"make sure that no bare
python or out-of-env python is ever tried. period."*; *"apply the same rule to
ctest, make, mpirun and tleap too"*). Wherever the touched code or text starts
a Python or an env's program, or tells a person to: inside an env, the door
(`envs.builds.dispatch_into_env`: no active env handed to the manager,
`env_python_argv`) names it, a routed tool runs by its path in its env
(`envs.run_tool`), a shell line names `"${CONDA_PREFIX:?}/bin/<program>"`, a
probe names `<prefix>/bin/<program>`, a job's Python is `$_mb_py`, its program
the first on PATH in a folder of `$CONDA_PREFIX` and its MPI
`$CONDA_PREFIX/bin/mpirun`, else it stops (`runwrap._program_launcher_block`);
a build step names the env's tools by `{env_prefix}/bin/...`; molbuilder's
own children are `sys.executable`. A bare `python`/`python3`/`jupyter` or an
env's program left to `PATH`, `shutil.which(...)` for an env's program, a
fallback to the host's, a `#!/usr/bin/env python` line, or a `pip install`
remedy is a finding at every review — activation does not put an env's `bin`
first. A printed molbuilder command is `identity.as_typed`'s, `molbuilder
<verb>`, the command `bootstrap` puts in `~/.local/bin` (`job-system.md` § 5.3,
`installation.md` § 4); a job's line is `identity.run_as("$_mb_py", …)`. A
molbuilder command printed through a Python path, or a job's line through the
`molbuilder` command, is a finding. Check:
`tests/test_envs_enters_the_env_through_the_manager.py`'s M6 rows (decoys
first on `PATH` in a shell with an env active, the real manager) and
`tests/test_launch_door_gate.py`'s job rows. A Jupyter server extension that
starts a program of its own is read, before it enters the notebook recipe,
for how it hands that program its secret: a token rides the environment,
never a command line every account reads (`web/jupyter.md` § 6; the marimo
team's extension did, and was held out in 2.119.0).

## Shared answers to check first

A change to one of these reaches every reader named; each is read whole with
its readers.

### Files, names and the text molbuilder writes

- `runfiles` — every file name, role, field and glob (`family`,
  `transient_families`); `warmfiles` — warm lists and the engines' scratch
  (`scratch_families`, `never_carried`): read by the checkpoint, the
  generated `.gitignore`, the walk's shell lines, downloads and copies.
  The files tables between `<!-- manifest:… -->` markers
  (`execution/project-layout.md` § 5) are written from `runfiles.WRITTEN` by
  `tools/manifest.py`: a row changes in the catalogue, in the code step, never
  by hand in the document
  (`"${CONDA_PREFIX:?}/bin/python" -m tools.manifest --check`).
- `template` / `resolve` — catalogue items, the run card, the grid.
- `identity` — labels, stage tokens, the label cap.
- The generated run scripts and decks (`runwrap`, `script_emit`): a change
  there reaches every job a person prepares.
- The lines molbuilder prints (`jobset.commands`: `command`, `launch_lines`,
  `summarize_line`; typed flags in one shape, `_typed_words`; a declared
  option's one spelling, `option_flag`): read by `jobset status`'s next step,
  every verb's refusal, the summary's asking line and `jobset export`; a line
  offered again keeps the flags as typed, a value only the person knows asked
  for in words after its `#` (`job-system.md` § 5.3). A summary's options are
  declared with their rule (`summarize.SumOption` on `TaskSum.options`): the
  verb's options, its refusals and the next step's asking line read them.
- The shipped examples (`projects.shipped_examples_dir`, `shipped_notebooks`;
  `example_forms.marimo_form_path`, `NOTEBOOK_SUFFIX`): read by
  `write_examples` (`molbuilder examples`, every installation),
  `tools/make_example_runs.py`, and each walk of the package's modules that
  leaves the folder out — the Modules index (`web.doc_indexes`), the
  path-finder survey, `tests/test_docs_tab.py` (`execution/job-contracts.md`
  § 2.5). A notebook's code follows § 2.5's marimo rule; its form is made
  again with `tools/make_example_runs.py --only forms`.

### Runs and their state

- A run of points' index and its words (`runpoints`: the rows, `close`,
  `run_state`; `_run_ending.ENDED_WORDS`, `points_state`) and the run states
  (`parse.dirs.job.RUN_STATES`, `FINAL_STATES`): read on the job, by status,
  the run door, the count, the Raman view's call states
  (`siesta.vibration_phases.side_states`) and the pages' state maps
  (`lib/state-chip.js`, `lib/trajectory/core.js`). A run of points' turns are
  composed each time they are asked, through one door
  (`runpoints.rows_and_queue`, the kind table's `queue` part), never stored.
- A run's state before its result, one answer (`execution/running-a-job.md`
  § 4.2): `continuation.read_run` (a run's state, whichever kind),
  `run_result` / `stage_result` (`RunResult`: the state read first, then the
  file); what a result is fit for, `parse.dirs.job.COMPLETENESS`
  (`completeness_of`, `RunStatus.completeness`), and the one line a state is
  said in, `parse.dirs.job.status_words`, and said beside what a thing holds,
  `job.its_run_words` (the relaxation record's words, the sweep's and the
  Raman stages' rows, the load's `run`); the run of points a file belongs to,
  `runstatus.run_reading`. Read by launch, status, the citation, the run
  door, the vibration readers, `postprocess`, the exports and the pages.
- Where each phase of a vibration run stands, one door
  (`engines/vibration.md` § 4.9): `spectra.results.phases_of(result,
  run_state)` → `Phases` — read by the Spectra load (`phases`, which the page
  draws: its phase dots, status line and *yet* words, composing none of it)
  and by the infrared and Raman sentences (`infrared.no_charges_reason`,
  `raman._way_on_without_a_spectrum`, `raman_view`'s empty grid).
- A run's index, its summary and its lock, and the events that write the last two
  (`docs/execution/monitor-plugins.md`): every view reads the first two, a job alone holds the lock.
- The status rows every surface reads (`jobset.runstatus.StageStatus`, its
  `points` the run's own rows as `continuation.point_rows` makes them):
  `jobset status`, the Results tab's ladder (`every_run`), Task setup's and
  the Jobs tab's; a row of another shape kept in a field of its own. A
  group's next step (`runstatus.GroupStep`, its `modes` and `stage`) is
  drawn by all three pages. A stage's points through
  one door, `continuation.stage_rows` (its newest run, its reading, the
  `to_come` where it took its planners over and planned nothing yet,
  `runpoints.taken_over_unplanned`): read by `runstatus`,
  `postprocess.raman_queue` and the Results tab's weights
  (`spectra.raman_stages.weights_of`).
- A launch again's facts, one answer each, read by launch, `jobset status`,
  prep's preview and Task setup's *Continues from* alike: whether a run left
  nothing to go on from (`continuation.left_nothing`, `ended_with_nothing`),
  its sentence (`continuation.relaunch_said`, worded by
  `commands.relaunch_words`, `left_nothing_said`), and a job an older
  molbuilder prepared (`calculation.Calculation.older_prep`, the one door,
  launch's refusal among its readers) (`job-system.md` § 5.4,
  `job-contracts.md` § 6.1b).
- Whether a job is going, the scheduler asked once for all
  (`joblist.listed_now`, `the_accounts_jobs`, the ten-second `_lately`,
  forgotten after a cancel by `asked_anew`): read by `molbuilder jobs`, the
  run door (`runs.concluded`, `standing_of`), `ready.held_by_sequence` and
  the Jobs tab (`job-system.md` § 6.0a).
- A launch's one entry (`submit.plan_launch`, `send_launch`; what it shows
  and says, `launch_shown`, `launch_footer`, `launch_results`; what it was
  told, `launch_told`) and the acts on a job (`job_acts`): asked by the
  terminal (`jobset launch`, `molbuilder jobs`) and the Jobs tab (its routes;
  the launch through `jobset.entry_process`), so a change is asked at both
  (`job-system.md` § 6.0, § 6.0a).
- A force-constant call's runs (`spectra.siesta_vibration.call_parts`, the
  steps each gives, `CallPart.gives_steps`): read by
  `read_force_constant_run`, the declaration's `continues_at` and `parts_of`,
  and the Results tab's joined steps (`runstatus.point_steps`); it travels in
  the SIESTA vibration's bundle, so a change is checked there too
  (`engines/vibration-siesta-run.md` § 6, *The call's parts*).

### The pages

- The gate on running code (`web.admin.refuse_running_code`, over
  `is_supervised` and `may_run_code`): the JupyterLab tab's controls and
  pass-through and every Jobs route (`ops/access-control.md` § 2.0).
- `lib/one-stop-list.js` — every list's keys and the stop they keep over a
  redraw (`web/ui-contract.md` § 4.1): a change reaches every list on every
  page.
- `resultsFilePicker.headingOf` (`lib/results/file-picker.js`) — a result
  file's heading, its presenter's `resultCategory`: the Results file menu's
  groups and the header's kind (`web/presenters.md` § 2).
- A notice row's `condition: true` — the structure check's rows, the box's
  (`cell.*`) and the geometry's, marked where the answer is composed
  (`_shared.ok_structure_response`, `periodicity_gate.validate_periodicity`)
  — and the one filter and composer an action's line asks
  (`withoutConditions`, `outcome`, `lib/validation-findings.js`): read by the
  Molbuilder tab's lines, MolView's Export line and label write, the
  Results tab's trajectory line (`outcome`, `lib/trajectory/core.js`
  `_withRunNotes`) and the hand-over (`toneOf`) (`science/validation.md` R2a,
  `web/molview.md` § 6.8).
- `lib/drag-edge.js` `dragEdge` — every edge dragged to set a width, by
  mouse and by keys: the projects sidebar's on every tab and the JupyterLab
  page's boundary (`web/runtime.md` § 3), so a change is asked at both (the
  sidebar's keys test, the boundary's drag test).
- The framing headers, set on every answer by the app's one hook
  (`web/web-api.md` § 2): molbuilder's pages framed by its own pages only;
  the JupyterLab page's tab beside Lab rests on them, and the pass-through
  keeps Jupyter's own (`web/jupyter.md` § 2).
- `molbuilder.tabLine` (`lib/app-tabs.js`) and `lib/tabs.css`'s *THE TONES*
  block — the line on every page, its two tones one rule each, a page's own
  control at its end (`control`, the JupyterLab page's switch; `web/tabs.md`
  § 1): a change is asked at the tab line's e2e and the JupyterLab page's.
- `lib/plot-box.js` `draw` — every Results chart but the spectrum's: its box,
  its toolbar, each y-axis title fitted to its panel (`web/results.md`
  § 1.3); the spectrum chart's sealed copy keeps the same rule
  (`web/spectrumchart.md` § 6.2), so a change to one is made to both, and
  asked at each (the Load card's test and the spectrum's).

## Running the project's code in isolation

The settings above give the comparison tool the `molbuilder` conda
environment's python, the package at the repository root, and configuration
and projects folders of its own per side (home and XDG are isolated by the
tool itself).

## Tests

- **What earns a test**: `docs/process/testing.md` § 3b (*A test earns its
  place by the failure it would have caught*, its three kinds and what does
  not earn a place) and § 3a (the end product, never the source); a test's
  input is what molbuilder's own road writes, through its doors (the road's
  helpers in `tests/support/road.py`, a real run's in
  `tests/support/real_runs.py`, a page's measures in `tests/support/pages.py`);
  its expectation comes from the contract. A changed contract re-evaluates
  its tests as a whole before any failing one is touched.
- Always `tools/testrun.py` under the `molbuilder` environment, from the
  repository root — never raw pytest: `run <files or nodes>` for a targeted
  set (by node id; never `-k`, not even after `--`); pytest's own options
  after `--`
  (`run tests/x.py -- --tb=short`); default workers.
- The whole fast suite is `run none2e` (8073 tests, about ten and a half
  minutes at 2.116.1); it is never a default release step — only when a
  targeted set cannot bound the change, said why first. Slow browser and
  engine tests: `docs/process/testing.md` § 7 (by node id, for what the change
  altered; one that starts an engine on the person's word). A batch holds `.test-progress/<batch>.lock`.
- A failing test is read to its cause before the release, old or new; a change
  that adds or edits a test file also runs `tests/test_missing_test_tooling.py`
  (`docs/process/testing.md` § 7). The browser library is imported from
  `support.tooling` alone (§ 4).
- `tests/support/` (the road helpers) is imported only under pytest, never by
  a bare script. A test writes only to its temp folders.
- One test on the old release: `compare_head.py --ref <tag> --unpack-to
  <scratch>/past`; copy into `<scratch>/past` the new test file and what it
  reads that the change added — a case table's row (`tests/data/*.toml`), a
  fixture (`tests/conftest.py`), a helper (`tests/support/`); then from
  `<scratch>/past` run `<python> tools/testrun.py run tests/<file>::<test>`.

## Traps when writing here

Each has already cost time here.

- **Work bolted on where it was first needed.** Before a caller is added for
  something a run needs done, ask which framework has that moment already.
  Check: list every site that writes or composes the same result; more than
  one is the defect.
- **Every item read again to add one.** For each step that runs per point, ask
  what it costs at the last point, and time it on a real run's size.
- **A view that works through outputs.** Check what `status` and the Results
  tab open for a run of a hundred points.
- **A failure explained by something never seen here.** The one way runs have
  ended short is the time limit; a design names the failures observed.
- **A word already taken.** Look it up in the word index before naming
  anything (*task*, *record*, *door*, *floor* are taken).
- **After a rename or a removal**, search the old name in every spelling
  across code, scripts, documents, tests and notebook outputs.
- **Before changing what a shared table, pattern or function returns**, list
  every reader and compare old and new on a real run's files.
- **A module that travels beside a job** imports both ways and stays loadable
  alone; ask `runwrap.members` before adding an import.
- **A broad `except`** lets a refusal or a time-out through as if it were an
  ordinary failure; an array is never tested for truth.
- **A page's poll** leaves what the person set alone when nothing changed, and
  every listener is taken away when its viewer goes.
- **A failing test is judged against the contract**, by reading the code and
  the log, never edited to what the code prints.
- **Tables between `<!-- manifest:… -->` markers** are written by
  `tools/manifest.py`, never by hand.
- `docs/process/code-audit.md` § 3 lists the pages' own.

## Pages

- Node-run page tests (`tests/test_*_js.py`, through `tests/support/node_esm.py`)
  run a page's module against the app's own routes; the browser tests are the
  `_e2e` files. A reviewer runs none of them in the repository (a run holds
  the batch lock and writes `.test-progress/`); a node page test only in an
  `--unpack-to` copy. After a page script changes, the main session runs the
  e2e test that opens its page, after the review — `node --check` misses
  runtime errors.
- MolView and VibrationView are sealed apart: neither is judged by the
  other's code, and a finding across the seal is dropped.
- Widths and layout: as `docs/web/` states for each page.

## Review

- **Every review is holistic, at the system and framework level** *(the
  user, 2026-12-31: "all review are required to be done holistically at the
  system and framework level")*: no reader reads a diff alone. Each reads
  every part the change touches whole, with everything those parts touch,
  and asks of it the whole-system round's questions — each thing at its
  owner and on its layer; one home for each fact; the framework's one way,
  never a second beside it; tables as data, not branches on a name; one
  shape for every call of a kind; code handcrafted or duplicated where the
  framework belongs; obsolete design; documents true to each other and to
  the code — and walks each road a result takes (a first run, a stopped
  run, a continued run, a refinement) from the person's side: what they
  open and see at every moment. Every site that writes or composes the same
  result or answer is listed; more than one writer is a finding. The small
  change's review below is holistic too.
- **A design is read before it is built**: a step that sets up or reshapes an
  owner, a set of states, a file format, an interface or a shared way is read
  once by `design-reviewer`, before its tests are designed. Its findings go to
  the person with what would change.
- **The rounds** (the plan's *How a release closes*, step 3): round 1 and
  round 2 by new readers each — a correctness and a one-home reader for each
  part of the change, a sweep of the whole repository where the rule is
  repository-wide, a notes-and-tests reader, a pages reader where a page
  changed; then two new independent readers of every touched module and
  chapter section, one of them the discipline reader; then a reader of the
  last fixes. Every reader reads its files whole.
- **A small change, a small review** *(the user, 2026-12-27: "review, commit
  then move on", answering "two readers for this release, and the line
  written into the rules?")*: a change of one note or message, a help text
  and the document sections that state them — no new framework, owner,
  file format, page or result file — is read by two readers: one
  correctness reader of the code and its owning sections, one
  notes-and-tests reader of the documents, the help and the test. A
  finding's fix is read by one new reader. The full rounds above are for
  everything else.
- **The layer a person imports to read results** — `molbuilder.postprocess`
  (`docs/model/parse.md` § 3, *One layer a notebook imports*) — is read at
  every review whose change touches a result file, its writer or its reader
  *(the user, 2026-12-08)*: each result file the change touches is read
  correctly through that layer — parsed, organized and reached through it, as
  a person's script or Jupyter notebook uses it — on the files the project's
  runs write.
- The triage question for every finding: does it break molbuilder's own
  workflow? If not, it is dropped.
- **Is it a real case?** Three checks on every finding before it is
  reported *(the user, 2026-12-04, 2026-12-09, 2026-12-11, 2026-12-12)*:
  1. Would a person using molbuilder as its documents describe ever get
     here? A problem that needs a file edited by hand, a value no page or
     command sends, or a chain of unlikely steps (A, then B, then C) is not
     a finding — e.g. a record edited after prep, a run begun on one release
     and continued on another (launch refuses such a run's job at one door,
     `calculation.Calculation.older_prep`, the person's choice of
     2026-12-23; nothing beyond that refusal is a finding).
  2. Is there code that exists only for such a case? Extra checks, branches
     or saved state for it are reported as code to remove, never as a gap to
     fill; where the case can still happen, the fix is a plain refusal and a
     sentence in the documents, never new machinery.
  3. Is it in the parts the change touches, or in what they touch? A
     system- or framework-level defect there is a finding whether or not
     this change's own edit made it (the first rule above).

## Parts

For a whole-system round: the domains of `docs/README.md`'s *Structure*,
`docs/model/` split in two and the root chapters, `process/` and `plans/`
read together as the spine, each with its chapters and its code. A module
sits in the part whose chapter its own docstring names as its contract. Every
test is the notes-and-tests reader's alone. The project's own list each
reviewer asks of its part: `docs/process/code-audit.md` § 1c (what review
carries because a test cannot) and `docs/process/conventions.md`.
`docs/archive/` is history, read by no part.

| part | chapters | code |
|---|---|---|
| **structures** | `docs/model/` but `parse.md` and `datafiles.md` | `sidecars/`; `structure`, `structure_pair`, `cell`, `selection`, `periodicity_gate`, `chemistry`, `residues`, `engine_atom_index`, `atom_index`, `atom_permutation`, `annotations_fdf`, `workingcopy_structure`, `frameset` |
| **reading results** | `docs/model/parse.md`, `docs/model/datafiles.md` | `parse/`; `stepsdata`, `ncdata`, `chartdata`, `frame`, `postprocess`, `task_reader`, `calculation_export` |
| **science** | `docs/science/` | `validation/`; `issues`, `pseudos`, `references`, `electronic_state` |
| **engines and kinds** | `docs/engines/` | `builders/`, `siesta/`, `pyscf/`, `transport/`, `spectra/`, `optimization/`, `trajectory_log/`, `config/`, `data/`; `smiles`, `peptide`, `nucleic`, `pubchem`, `vibration`, `vibration_frames`, `distribution`, `oscillator`, `oscillator_state`, `sampling`, `template`, `template_file`, `kmesh`, `frame_average`, `runtime_info`, `task` |
| **execution** | `docs/execution/` | `jobset/`, `bench/`, `scheduler/`; `runwrap`, `script_emit`, `runpoints`, `runfiles`, `warmfiles`, `runrecord`, `runs`, `report_cards`, `report_fields`, `calcdirs`, `calculation`, `checkpoint`, `monitor`, `monitor_log`, `wrapper_log`, `pipeline_log`, `identity`, `job_request`, `joblist`, `jobs_cli`, `job_acts`, `describe`, `paths`, `persist`, `projects`, `resolve`, `deck_record`, `catalogue_tables`, `engine_table`, `kind_table` |
| **pages** | `docs/web/` | `web/`; `jupyter`, `modify` |
| **installing and serving** | `docs/ops/` | `envs/`, `scripts/install-env.sh`; `serve_daemon`, `auth_setup`, `reload_protocol`, `diagnostics` |
| **the spine** | `docs/README.md`, `docs/toc.json`, `docs/architecture.md`, `docs/design.md`, `docs/workflow.md`, `docs/configuration.md`, `docs/process/`, `docs/plans/`, `docs/img/`, `README.md` | `cli`, `cli_edge`, `__main__`, `__init__`, `constants`, `units`, `placement`, `config_dir`, `runtime_config`; `tools/`, `scripts/` but `install-env.sh`; `tests/`, the notes-and-tests reader's alone; the repository's own files (`pyproject.toml`, `Makefile`, `package-lock.json`, `.pre-commit-config.yaml`, `.gitignore`, `.gitattributes`, `LICENSE`, this profile) |

## Milestones

- **The finish line** (plan, *What runs next*): a whole-system round is due
  before the person calls the finish line reached. It runs in twelve stages,
  one part or half of one each (plan, *The whole-system round, in stages*,
  the person, 2026-12-25); each stage is proposed with its cost and starts
  only on the person's word.

## Not a finding here

- Nothing stops a calculation the person set: a scientific concern is said
  and the run goes as set; an engine's own stop is said as information.
- The run script's two zones are the person's to type in; nothing is checked
  or reported about what they write there.
- Foreign input gets a warning, not a refusal.
- A file an older release wrote is read by declaration, never by hand
  (`execution/job-contracts.md` § 6.1b): a finding about an older file is one
  when the release it names wrote that file — its version, the keys it held,
  its writer stated or not — and checked against what the earlier releases
  themselves did with the key; a shape no release wrote is no finding.
- A calculation is run as a jobset run (`init → prep → launch`), never by a
  hand-written script; a test or review never starts one any other way.

## Off limits

`~/.config/molbuilder`, `~/.local/state/molbuilder`, `projects/`, and the
environments and their install files (changed only with the person's yes). No
server is started; the dev server is the person's.

## Releases

- Version: `molbuilder/__init__.py` `__version__`; changelog:
  `docs/process/changelog.md` (one row per release, newest first); plan:
  `docs/plans/plan.md`.
- Review records: `docs/archive/audits/<date>-<name>.md` (a folder of that
  name where a review keeps several files), each listed in
  `docs/archive/README.md`.
- The steps are the plan's *How a release closes*. Commits are made as those
  steps say, without a stop; a push only after the person's word in the
  conversation, run once they give it (no second prompt); the author and the
  other release mechanics are the person's to state. The profile itself
  is checked against the chapters each release changed, and updated in the
  same change.
