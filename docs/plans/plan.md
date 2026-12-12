# The plan — one file

**Role:** plan — **the only one** *(user, 2026-09-01: "We don't need ten plan
files scattered")*. Every open item lives here, said once, in the order it runs;
a document that finds work records the evidence and sends the item here (R3,
[`README.md`](?doc=README.md)). Finished work is archived, every archived file
listed in [`archive/README.md`](?doc=archive/README.md); the plan as it stood at
2.104.0, with the table of every shipped part, is
[`archive/2026-12-10-plan-consolidation.md`](?doc=archive/2026-12-10-plan-consolidation.md).
**Domain:** all · **Last consolidated:** 2026-12-10.

---

## ▶ Where we are *(2026-12-11)*

**2.107.0.** F0–F12 are closed (2.56.2–2.77.2; F12, *Proven*, walked the three
roads in the browser on real runs). Of the finish plan's five releases
*(the user, 2026-11-19: "a consolidated plan to get things finished, not to
drag things along")*, R1–R3 are done (2.77.13–2.98.4) and R4 is under way (the
side rail, R3f's leftovers and the describe pages, 2.99.1–2.100.2). Between
them, the person's requests: the optical cutoff explained (2.99.4), the Raman
points' order (2.100.0), a kind's own setup (2.101.0), the examples made again
(2.101.1), how a stage continues said one way (2.102.0), the cell's origin kept
and checked (2.103.0), a structure stated relaxed checked against its
evidence, every relaxation record naming its run (2.104.0), and the installer
learning back from femkit — the `molbuilder` command, a machine pointed at its
checkout, envs brought up to their recipes (2.105.0), and the vibration's
second held label, `frozen_for_spectrum`, with the structure module made the
one door to every label (2.106.0) and then to all its data — the deck's records
read through it, the box an engine places the atoms in one copying door, the
wire read by the codec, the pages' reads through the translator (2.107.0). What each release
built is its row in [`process/changelog.md`](?doc=process/changelog.md); how it
was reviewed, its record in `archive/audits/`.

**This machine** (2026-12-10): after 2.105.0, a plain `bootstrap` writes the
`molbuilder` command (`~/.local/bin`) and keeps each env's build record; every
env present, verified and audited by `doctor`, the host env's path file naming
`/home/qqing/molbuilder`.

---

## ▶ What runs next, in order

Each release: its owning chapters first, the design written there for the
person's yes, the code, each new test seen failing on the last release at its
assertion, the review rounds, the fixes, one e2e run, last (*How a release
closes*). The order is the person's (2026-12-05, 2026-12-09, 2026-12-10, 2026-12-11).

### 1. A structure's metadata history, and the record lost on the way — § 4b part 3

*(the person, 2026-12-09: "when a structure is brought to the vibrational
calculation and the "already optimized" is checked, we should detect the
condition of the optimization from the meta data …"; its first part shipped as
2.104.0, `archive/audits/2026-12-10-relaxed-check-review.md`)*

- **The record lost on the way.** The person's AuBDTAu: the relaxed pair `AuBDTAu_fine_optimized` carries the record
  (3×3×1 k-points, `PAO.EnergyShift` 0.005 Ry), and so does its labelled copy of 2026-10-04 (`…_vibonly`, more atoms
  held: the label edit kept it, as `model/structure.md` § 2.2a requires). The pair sent,
  `…_vibonly_updated` (2026-12-05, schema 17, the same coordinates), carries none, so the check fell to the no-record
  line and named no setting: the October pairs are schema 10, which 2.87.0 refuses, and a pair made again from the
  `.xyz` has no record to carry. To read (the person, 2026-12-09: "we should investigate the contract/rule when meta
  data, especially when it is a carried over meta data that indicates history of the structure, should be
  reserved/cleared. and the user should be notified"): what the older-pair refusal's way on says of the record and how
  to get it back; what the Molbuilder's edit mode tells a person when a record is marked outdated, or when a structure
  is saved without one.
- **A historical record of metadata an edit wipes or updates — the person's request, fundamental design** (2026-12-09:
  "we consider reserve a "historical record" when meta data is wiped or updated. we can save some snapshot/record of
  old group of meta data when they are deleted/updated and only remove that when user confirms or only let user handle
  it by hand? they will not enter the fingerprint calculation of the meta data/structure so reserving them should not
  impact the logic of how the files would be used? make sure this is all handled through the unified module/api. this
  part is touch the fundamental design again so i want absolute discipline in how this is designed/implemented and
  should have vigorous review/validation"):
  - **what it is**: when an edit removes or replaces a group of a structure's metadata (a relaxation or calculation
    record, a label, a channel, a box field), the old group is kept as a dated snapshot in the structure's history,
    beside what replaced it; it leaves only when the person confirms, or by their own hand;
  - **what it never does**: enter a fingerprint (`Structure.geometry_fingerprint()`, the sidecar's `structure_hash` —
    read first which fields each covers), a deck, a calculation's reading of the structure, or a check's verdict —
    history informs the person, it decides nothing;
  - **one door**: every edit's metadata change goes through one owner of the structure's metadata (`structure.py`'s
    metadata fields, the codec, MolView's Metadata page and the command line on the same call) — no road that writes
    a structure keeps or drops history on its own;
  - **the contract first, for the person's yes before any code**: `model/structure.md` (§ 2.2a's "an edit is meant to
    OUTDATE the record … a record that is gone cannot carry a mark", which this extends), the sidecar's schema
    (`structure-molstruct.md`), `web/molview.md` § 8.4a — settling there: which changes make a snapshot; how each road
    that copies a structure (`replace`, `copy`, `frame_at`, `concat`, a run's read-back, an export) carries the
    history; how the person sees it, restores from it and clears it; how the person is told when an edit outdates or
    removes a record;
  - **the review**: the full program of *How a release closes* — round 1, round 2 by new readers, the full-text pair,
    a discipline reader, a reader of the last fixes; tests of the outcome on the person's own roads (the AuBDTAu
    labels added, a cell edited, a pair made again), each seen failing on the release before.

### 2. The jobs verbs named where a person looks — the user's request (2026-12-06), its own small release

*(the person, 2026-12-06: "i think we should provide message in the returned jobset status or launch so that the user
knows the jobs verbe for the other operation. i don't think we need another add to jobset which would be duplicated
work")* — no `jobset stop`: stopping stays `molbuilder jobs stop <id>` alone (`execution/job-system.md` § 6.0a). What
is missing is the pointer from the calculation's own verbs:

- `jobset status`: beside a stage whose job is still going, that job's id and the two lines that act on it —
  `molbuilder jobs status` and `molbuilder jobs stop <id>` (today it names `jobs status` only when a run's end cannot be
  read);
- `jobset launch`: every job it leaves going names the same two lines — a run here in the background says *to stop it:
  `jobs stop <id>`* already (`submit.py`); a queue job's line and a walk's to be checked and made the same;
- the contract first: `execution/job-system.md` § 5.3 (the printed commands) and § 6.0a; the lines composed by
  `identity.jobs_as_typed`, the one spelling.
- *(the user, 2026-12-09: later, after 2.102.0; the round-5 reader's note f)* a run of points with a call that
  continues (a SIESTA vibration's relaxation) whose job ended before it left any file to continue from — failed at
  start, cancelled in the queue: `jobset status` prints the plain launch, and launch refuses it naming `--cold`
  (R-L17). The step prints the `--cold` launch where the run would take nothing from its last run, asked by the walk's
  own test.

### 3. R4 — one home per fact, the pages and the tests

In five releases by area, the user's order (2026-12-05): the describe pages
(shipped, 2.99.3, 2.100.1–2.100.2), the Results and Transport result pages,
MolView, the vibration and spectrum viewers, the test harness. Sources: the
findings files in
[`archive/audits/2026-11-18-f12-review/`](?doc=archive/audits/2026-11-18-f12-review/TRIAGE-round1.md)
(`r2-<n>-*.md`), named per item as `<file> <row>`; where each sat in the code at
2.90.0 is the sweep in
[`archive/2026-11-28-plan-consolidation.md`](?doc=archive/2026-11-28-plan-consolidation.md),
read again in the code before the item is worked.

- **The element builders left** (`fix58-review.md` P-3/N-4, R2-2): the Transport tab's two attribute builders
  (`lib/transport/core.js` `_el`, `lib/transport/fit.js` `el`, r2-11 F11; each `setAttribute` alone, so `hidden: ""`
  must become `hidden: true` when they take `dom.node`), the frame-set card's `_el` (`lib/frameset/card.js`, taking its
  document) and the Spectrum page's `node` (`lib/spectra/core.js`), copies of `dom.el` — with the Transport and Results
  pages' release.
- **The stylesheets' token fallbacks** (`fix58-review.md` R2-5, R3-2; F26's rule, `lib/plot-theme.js`: "a token that is
  not there is said, never covered by a second copy of its value"): 86 `var(--token, <value>)` in six sheets, every token
  defined in `lib/tokens.css` — `projects/projects-sidebar.css`, `inspectors/markdown.css` (29), `system-load-monitor.css`,
  `form-schema.css`, `page-shell.css`, `form-components.css`; ten more are a component's own per-instance names with
  their defaults, kept (`--rail-room`, `--workflow-group-accent`, `--card-weight`/`--card-basis`/`--card-min`,
  `--spinner-size`; `ui-contract.md` § 2: "a name a component sets on its own element is not a token"); MolView's sealed
  sheet (`molview/molview.css`, 47) its own. **To settle with the person first**: `ui-contract.md` § 2's embed-safety
  paragraph asks for `var(--token, #fallback)` in "a component that can be dropped into a foreign host (the 3D embed,
  an inspector)" — the markdown inspector's 29 follow it; F26's rule and that paragraph are to be made one.
- **For the Results pages' release** (`fix56-review.md` P-4, P-5): the Run panel's switches say *yes* / *no*
  (`lib/results/run-panel.js`), not the server's *on* / *off*; the source viewer words sizes its own way
  (`lib/inspectors/source.js`, *256 KB of 18620 KB*), not `units.size_words`.
- **The DNA clash-relief test near its limit**: `test_structure_smiles_js.py::test_what_a_panel_asks_the_server[DNA with its clash relief recorded]`
  timed out at 20 s under the full suite's load at 2.98.4 and passed alone.
- **Carried from R3c** (`fix16-review.md`): the path tool's
  (`tools/classify_path_finders.py`) stale `launch` row — `runfiles.LAUNCH_DIR`
  exists — and its `--check` failure on `jobset/submit.py`'s `rglob`.
- **Carried from R3d1b** (`fix18-review.md` round 2 #5, #6, the full-text
  readers' D7/B2): the spectra page compares the route words as literals in
  its run summary; a point's words typed by the
  pages (`lib/state-chip.js`, `lib/trajectory/core.js`, the transport
  inspector's report head) and by the walk script's log lines
  (`jobset/submit._walk_script`); the transport inspector's *not ended*
  (`inspectors/transport.js` ≈204) beside `runpoints.NOT_ENDED`.
- **Round 2's items for the pages, MolView, the viewers and the test harness**,
  open at 2.90.0: `r2-10` 29 of 33 (F1, F23, T2, T4 done in 2.77.4); `r2-11`
  all 30 (F10's crash fixed in 2.77.9, its three mount copies left); `r2-12`
  all 27 (A8 is the user's question below); `r2-13` 28 of 29 (F10 done in
  2.77.14; F6, F9, F14 in part); `r2-14` 22 of 24 (#2 done in 2.77.7, #15 in
  2.77.24; #3 now retiring `tests/_deck.py` and `tests/test_deck_helpers.py`).
  The Results tab's file-menu pick copied in seven test files, its door
  `support.sidebar.result_picked`.
- **Every T row the verdicts send here**: `r2-1` T2–T7; `r2-2` T1–T3, T7;
  `r2-3` F12, F13 (isolation one door since 2.77.24, the bundling still per
  test); `r2-4` T1's helper half, T2–T7 and P19's `_emit` tests; `r2-5` T1 (in
  part), T2, T3, T5–T7; `r2-6` T1–T11 with the `gf_files.estimate_from` test;
  `r2-7` T1, T2; `r2-8` T-2…T-9 and `TestJsonSafe`; `r2-9` T1–T4 (T1 now 104
  `create_app(` calls in 62 files).
- **The status door's unreadable copy note** *(the user, 2026-11-28: "Move it
  to R4, with the pages")*: a `.copied-from` that does not read is said as
  where the run was copied from (`jobset/runstatus.py::_copied`, the points'
  `continuation.point_rows`) — on `jobset status`, the Results ladder and
  Task setup; *copied from* left blank and the words in a field of their own
  beside the row's state, as the transport record says `unreadable`
  (`engines/transport.md` § 2a.12), the three pages showing it.
- The warning that renaming a file to a name starting with a dot leaves the
  sidebar; the scratch-env maker written twice in the tests
  (`test_envs_install.py`'s `scratch_host_env`, the M6 file's
  `real_manager`/`_made_env`) made one suite door (`fix15-review.md`).
- **The user's question**: the selection route onto the structure envelope,
  with MolView's atom filter — one question (`r2-9` #4, `r2-12` A8).
- **The readers' proposed deletions**, each shown to the user before it goes:
  `test_blueprint_label_adoption.py`, `capture_on_fail`, MolView's
  `KIND`/`atomChannels`/`channelKinds`, the spectra page's five lifecycle
  aliases.
- **The trajectory page's `_wireBackcompatAliases`**: the name says *back-compat* where the aliases are on purpose, as the
  spectra page's was renamed `_wireFlatNamesToBuckets` in 2.94.2 (`fix40-review.md`).
- **F9's last items**: three page stand-ins without a named need — the
  checkpoint Cancel's signal, the Task setup save bar's refusal, the export
  door's answers (the first two in `test_checkpoint_sensor_js.py`,
  `test_task_setup_save_bar_js.py`; the third found at the release; the save
  door's page went with T1 in 2.100.2) — and the installer's repair audit.

### 4. Raman in steps — § 4b part 2, after R4 (the person's choice, 2026-12-09)

`engines/vibration.md` § 5.12 (its item 4 shipped as 2.100.0): the rest built by § 5.12's
developer table, `status` naming the next point and its weight with it. Open beside it:

- **The junction's check of the ladder** (no new run; the person's leave given 2026-12-06): the AuBDTAu vibration's
  (`spectrum/siesta-vib-updated`, 3 Ry, 16 ranks, 8.1 h a point) finished modes' ±δQ spectra cut at 5–30 eV against
  3 Ry. Mode 26 (243 cm⁻¹), the first: its Raman strength 0.45 % off at 5 eV, 0.10 % at 10 eV, 0.02 % at 20 eV at
  633 nm (0.30, 0.07, 0.01 % at 785 nm); a cutoff swept ±0.5 eV spreads the change up to 1 % at 5 eV. To read again as
  more modes finish (the script: the session's scratch `order/cutcheck.py`, to be put where it is kept) — it checks the
  steps' cutoffs.
- **CO₂'s active stretch at 10 Ry against 3 Ry** (`2026-12-06-optical-cutoff-review.md` R-2): the chapter's small-cell
  row "CO₂, ∂α/∂Q, 1250 cm⁻¹" is likely the inactive antisymmetric stretch; measure the symmetric stretch's Raman change
  at 10 Ry against 3 Ry through one jobset run of the carried calculation at 10 Ry, its spectra cut at 3 Ry (§ 3.1a;
  the carried run itself is at 20 eV since 2.101.1), the person's yes first, and state it in
  `science/vibrational-optical-response.md` § 3.1a's table.
- **The Raman step's default: half of each mode's zero-point amplitude** *(the person, 2026-12-07: "Change it"; the
  share ½ theirs since 2026-11-29; "i believe we have fully measured this a long time ago" — § 3.2b's 500 Ry CO₂ under
  both rules, the symmetric stretch 45.385 and 45.323 Å⁴/amu, measured again at 20 eV, 2026-12-09)* — its own release after 2.101.0: the catalogue's `raman_step`
  default `zero_point_fraction`, f ½ as now, an imaginary mode keeping the force-constant displacement; the contract
  (`engines/vibration.md` § 5.11 part 9), § 3.2b's *The default is* paragraph and its reason (every mode pushed the
  same share of its own zero-point motion, where the force-constant displacement pushes methanol's torsion a ninth of
  its and CO₂'s stretches a whole one; the gold junction's ring mode 0.0253 Å at ½ against 0.0212 today, 2026-11-29),
  the tests that pin the default, the shipped CO₂ and methanol runs made on it; Figure 3-1's one typed number
  (`scripts/science_figures.py`'s `_CO2_STRETCH_AT_HALF_QZP_A4_AMU`, the half-zero-point strength): once the carried
  CO₂ is made at that step its band is the half step's own, 45.3231 typed against 45.323102… run, and
  `fig_vor_step_errors` draws ℓ ≈ 45 Å with no error — the typed number becomes the force-constant step's, measured
  beside it, and the function takes the carried band as the half step's, rel = (typed − band)/band; and the leftover's
  line and its crossing placed at that mode's own half-step push (`co2[RAMAN_STEPS[1]][k]`), not δ, Figure 3-1's
  caption (0.0212 and 0.0040 Å) with them (the 2.101.1 readers).

### 5. R5 — the documents and the proof

- **One docs pass, no version**: `TRIAGE-round1.md` § I's chapter sentences —
  70 of its 84 left (11 done, 3 refuted: B-U2, I-U7, MB-U3) — most with no
  code; G-U4 and P-U1 (projects) need a code change and D-U3, E-U5, D-U8,
  I-U4 may; H-U6 picks one layer scheme (`architecture.md` and
  `execution/architecture.md` now use two). With them `r2-1` F2's CLI sentence,
  F3 (SIESTA keywords in a shared refusal, only a typed `--from`) and F14,
  `r2-9` #22, `r2-5` #14 (the two readers of a printed bias, each chapter
  naming the other), `r2-7` #15; § 7 step 4 of the document survey — what
  merges, nothing moved until what it says is written where it goes.
- **2.94.2's leftovers in the documents** (`fix40-review.md`): bare commands in `engines/transport.md` (≈1318) and
  `engines/siesta.md` (≈165–167); `engines/vibration.md` § 10's "the selector's four rules", *range* tested by no name; the
  `.gitignore` exception `!molbuilder/data/examples/**` re-including notebook checkpoints.
- **The finish line's proof**: the full batch, and the three roads walked
  again in the browser on real runs.

---

### 6. molbuilder on PyPI — the user's (2026-12-10), its place in the order the person's to give

*(the user, 2026-12-10: "I want to prepare this project for PYPI so help me figure out the correct way to set up this
project, not only for an integrated GitHub project but also helped to develop into a PYPI project")* — two roads to
one program: developers keep the checkout and `bootstrap`; a person `pip install molbuilder` into a conda env, then
`molbuilder envs bootstrap` builds the engine envs. The design first, with the person, before any code:

- **A release workflow**: a tag builds the sdist and the wheel and publishes them (trusted publishing from the
  repository), `[project.urls]` set; `pyproject.toml`'s own note names what is missing today.
- **The package carries what molbuilder reads from the checkout**: the documents the Documents tab serves and the
  citations read (`docs/`, `docs/science/references.bib`), the host env's list (`envs/host-env.txt`, already in the
  package), the JS test packages' pins; what `repo_root()` answers for a pip install.
- **The env commands a pip install prints**: today `bash <checkout>/scripts/install-env.sh …` by its full path
  (`installation.md` § 2) — with no checkout, `molbuilder envs …`; the host env made by the person, not the shim; the
  path file (`molbuilder-source.pth`) not needed; the `molbuilder` command the console script `pyproject.toml`
  already declares (`[project.scripts]`, kept for this, 2.105.0).
- **The dependency lists checked against the recipes** (`pyproject.toml`'s lists, `envs/recipes.py`, `host-env.txt`),
  so the two cannot drift; the `pythonpath=["."]` convention and its guard test (`process/conventions.md`) kept for
  the checkout road.
- **How it came up** (2026-12-10): round 2 of 2.105.0's review found `[project.scripts] molbuilder =
  "molbuilder.cli:main"` serving nobody, molbuilder never being pip-installed; asked whether to remove it, the user
  answered *"I want to prepare this project for PYPI so help me figure out the correct way to set up this project,
  not only for an integrated GitHub project but also helped to develop into a PYPI project if there's a way to do
  that if not, that's we can I could agree to remove it for now"* — there is a way, so the entry stays. What
  `pyproject.toml`'s header already says is missing: `[project.urls]`, a release workflow, whether `tests/` ships
  (`include = ["molbuilder*"]`), the dependency lists under a guard. The engine envs stay conda's (SIESTA, the GPU
  PySCF, AmberTools): pip installs molbuilder and its host packages, `envs bootstrap` the rest.

### 7. Reading by key, a version a note — a larger plan, after the items above (the user, 2026-12-10)

**How it came up.** On the Results tab, an optimization run (`1_4_BDET/optimization/AuBDETAu_optimization`,
on the cluster) showed its output — trajectory and SCF history — but refused its Export: *"The Export could not
be offered: …/job-set.json: job-set schema mismatch: it says 'molbuilder/job-set@1', this molbuilder reads
molbuilder/job-set@2 — it belongs to a calculation described before molbuilder 2.101.0: describe the calculation
again."* The user (2026-12-10): *"is it really so significant that you can't even display what you have? i just
don't get it. on one hand you tried so hard to fucking patch old files, on the other you did not spend any effort
to present a decent result. you should do less of the former but more on the latter."*; *"if prep already prepared
all we need to know, even if the jobset version was old, why do we still need jobset? if something is missing, it
is missing, why should we refuse the whole result?"*; *"i want a logic and objective analysis, not a panic move or
a waste of my time or split-the-hair solution."*

**The analysis (read in the code, 2026-12-10).**

- *What each record is, and who needs it*:

  | record | holds | needed by |
  |---|---|---|
  | the run's own files — output, deck, `run.json`, `calcdir.json`, result files | the result, and what each run is | every reader of results |
  | `task.json`, the description | the kind, the label, the stages | readers (which kind's results these are) and every verb |
  | `<label>.template.toml`, `job-request.json` | the settings; how and where it runs | prep (to write decks), describe |
  | `job-set.json`, the plan | how prep grouped the stages into jobs, each stage's folder and files' names, what is prepared | launch (what to send, in which group), status's *changed since prepared* |

  A reader takes from the plan only where prep put a stage's folder and how its files are named — on disk already
  (each folder's `calcdir.json`, each run's files carrying its label and stage) — and a stage prepared then removed
  from the description, whose folder is on disk too. No result depends on the plan, nor on its version.
- *Why it refuses anyway*: one door, `calculation.open`, reads the description, the template, the job request and
  the plan together and refuses the whole calculation when any one does not read; it has a field for "said instead
  of refused" (`Calculation.unread`), used only by launch and status (`as_prepared`). Every reader through it
  inherits the all-or-nothing: the Export (its offer, the file, a chart's export), the transport pages,
  `postprocess.list_runs`, a frame set's stage state. Readers that read a run's files directly — the file list,
  the output's parse — work, which is why the trajectory showed and the Export did not.
- *The bottom layer*: one strictness. `persist.check_schema` raises `SchemaMismatch` for any other major, another
  schema, or none; a record's unknown key is refused (`persist.RecordRefusals.refuse_unknown_keys`: "an ignored
  key is a record quietly different from the one written"); the edges turn any `FileRefused` into a whole-answer
  refusal (`Error: …`, exit 1; a 400). Nothing at the bottom knows whether its caller shows a result or is about to
  launch a job.
- *Gentleness exists door by door*: `execution/job-contracts.md` § 6.1 — "a door answers more gently only by
  design" — lists them: Task setup opens a folder; the Results tab lists a file and opens a calculation whose
  ladder does not read; the transport report opens each rung *unreadable*; `jobset status` says a stage
  *unreadable*; `molbuilder jobs status` keeps a job's file it cannot read; a frame set is written without the
  record it cannot read; a transmission digest is read again. Each reinvented "say it, don't refuse"; the Export was
  not among them. The default is strict and every reader has to opt out — that is the defect, not one door.
- *Its history*: § 6.1's family table and the user's 2026-11-26/27 rulings ("Everything before 2026-11-04"; "generic
  is the correct way - with only exceptions where we know some versions can be translated as needed") made refusal
  of older versions the generic answer, with `jobset migrate` translating a few — the machinery the user now asks to
  shrink: "do less of the former but more on the latter".

**Two levels of decoding** (the user: *"read/parse is different from prep and run … read/parse can safely just
claim something is not present/missing and display what can be decoded with best effort unless a true error is
detected, while prep and run must make sure everything are consistent, present and correct based on the correct
version"*):

| | **read** — show, parse, export, a script's readers | **act** — describe, prep, launch, probe, migrate |
|---|---|---|
| a record it does not need | not opened | — |
| a record it needs, missing or of another version | said in its place; everything else shown | refused, its family's way on |
| a data file of an older major | what is known to mean the same, read; the rest said; the engine's own output (no molbuilder version) parsed and shown | refused |
| a true error | refused, scoped to its item | refused |
| the answer | partial, with what was not read | all present, current, consistent — or nothing |

**The framework** (the user: *"when an api is looking for a matching key or value, the version is really just a
warning sign: the caller would get a note that if version mismatch is true, but still can know if the retrieval of
the key/value is successful with best effort. it is entirely the caller to decide"*; agreed with the addition below:
*"this framework should be improved to include that and it should be put as a later step as a larger plan"*):

- **Retrieval reports, the caller decides** — mechanism at the bottom, policy at the caller. Per key, not per
  file: one changed field never costs the record, the record never the calculation.
- **Three facts per retrieval, not two**: found or not, and the value; the version that wrote the file; **whether
  this key's meaning is known to be the same in that version**. The addition's reason: a key can keep its name while
  its meaning changes between majors — usually why the major moved — and "found, version differs" then leaves the
  caller unable to decide; a warning on a silently misread value is worse than showing nothing or refusing. Cases
  this project has had: atom indices 0-based then 1-based (`index_1based`); a list in engine order then user order
  (`listed_by`); coordinates in another origin (the engine offset's frame); a share's or a tolerance's definition.
- **A table of the keys whose meaning changed**, each with the version since which it means what the code assumes;
  every other key's version difference is a note. The caller, told "meaning changed in version N", shows with that
  note, skips, or translates where a translation exists.
- **True errors stay errors, scoped to their item**: a file that is not what it says (not JSON, not one object,
  another kind of file), a file that contradicts itself, a request naming something wrong (a path, a value).
- **A missing key is said missing, never filled with the reader's default** — a default standing in for absent data
  is the same class of error as a misread value. **Writing stays strict**: never into a file of another version.
- **Callers' policy**: every reading door shows what it found, the notes beside it — the API's `said`, the export's
  `X-Molbuilder-Said`, a script's `.said`, the page beside the result; every acting door requires the records it acts
  on present and current. § 6.1's per-door exceptions go; most of `jobset migrate`'s reason with them ("describe
  again" stays the honest answer where acting needs a current record).

**Where it lands, as first seen** (to be read again before it is designed): `persist.check_schema` returning a
version note, refusing only what is no file of its kind; the record readers' strict parse (`from_dict`, unknown keys
refused) given a reading form — each field read where present and well typed, else absent with its words, an
unknown key noted; `calculation.open` reading what each caller needs; the NetCDF data files, read variable by
variable already. The contract: `execution/job-contracts.md` § 6.1 (the rule, the versions' words, the family
table), `model/datafiles.md` § 3a and § 5a, `web/results.md` (how a note shows). Considered and set aside: two
openers, a strict and a lenient `calculation.open` (per record, not per key; a second door beside the first).

**To refine with the person before the contract**: how a note shows on each page (beside the value, or a line under
the result); where the table of changed keys lives and how a release adds to it (a key's meaning changed = its row
written in the same release); what a script's reader returns (the value and its notes, or the notes on the result
object); whether an older data file's variables are read by the same table; what is left of `jobset migrate`; the
order of the readers moved (the Results tab's first — the Export of an older calculation the first case).

**First test case**: the Export of a calculation whose `job-set.json`, template and one result file are of older
versions — everything readable shown, each of the three said.

## Open from shipped work — each read again in the code before it is worked

**From 2.107.0** (the structure module the one door to all its data; its review, round 1):

- **The rest of the codebase screened for names that look public and no standard caller needs** (the user,
  2026-12-11: "api and module should not leave backdoor or exposure unnecessary for standard callers"): 2.107.0
  screened the structure module, its records' modules and every page for test hooks; the other modules' public names
  read the same way, by code alone (a comment is no caller; generated script text is) — no caller outside their file,
  or a test's alone — each made its file's own or removed. Candidates round 2's reader found (unverified):
  `script_emit` (`emit_atom_metadata`, `emit_engine_offset`, `decl_line`, `USER_ZONES`, `molbuilder_git_sha`,
  `merge_user_custom`, `validation_report_text`), `transport/compose` (`PROVENANCE_SCHEMA`, `CITATION_KINDS`,
  `record_files`, `RecordedJunction`), `siesta/input` (`BENCH_ITEMS`, `ORBITALS_PER_ATOM_EST`, `orbital_estimate`),
  `pyscf/input` (`PYSCF_STDOUT_ROLE`, `emit_outfile_helper`, `run_settings_block_names`, `emit_bundle_path`),
  `_shared` (`card_of_finding`, `control_for`, `checked_periodicity`). With it, the axis kind `"isolated"` written by
  hand outside `structure.py` — `cell.py`, `kmesh.py`, `electronic_state.py`, `chemistry.py`, `validation/*`,
  `vibration.py`, `spectra/normal_modes.py`, `spectra/results.py`, `web/blueprints/spectra.py` — each asking
  `structure.AXIS_KIND_ISOLATED` (the bundled ones by their two-way import).
- **Tests that lift a page's functions out of its source text** (round 2, notes-tests #6; the user, 2026-12-11: "if a
  test needs a hack, it is the wrong test", and of low-level internal checks, "that's a justified method and we
  should discuss those corner cases"): 64 lifts in 9 files — `test_the_viewers_follow_a_real_run_e2e.py` (23),
  `test_spectra_transition_js.py` (20), `test_trajectory_transition_js.py` (8),
  `test_spectra_no_spectrum_sentence_e2e.py` (5), `test_task_setup_save_bar_js.py`, `test_task_setup_notify_js.py`,
  `test_slab_orthogonal_choice_js.py`, `test_bench_card_reads_the_metrics_python_writes.py`,
  `support/molview_page.py` — each tied to the page's text by its markers. Waits: the person's word, case by case —
  each rewritten to drive the page as a person does, or kept as a named low-level check.
- **Names private to their file that another module imports** (the last fixes' reader): the round made five public —
  `pyscf/input.emit_molwatch_emitter` and `emit_effective_parameters`, `structure.DEFAULT_ISOLATED_VACUUM` and
  `OFFSET_BY_PERSON`, `periodicity_gate.receipt_notice`; the rest of the codebase read the same way (a `_` name
  imported from another file), each made public or moved to its one user.
- **Tests importing a module's own names** (the last fixes' reader): `modify._build_ase_slab` and `_get_fcc_lattice`
  in `test_add_slab.py`, `test_cell.py`, `test_fcc_cell_shapes.py`, `test_modify.py`, `test_seam.py` — each read
  against the test rule above: a low-level check the person keeps by name, or rewritten through `modify`'s doors.
- **`resolved_from` in the trajectory answer has no reader** (the last fixes' reader): `web/blueprints/watch.py`
  sends the folder a file path was resolved from; the page no longer reads it (2.107.0 removed its branch) — removed
  from the answer, or a reader the person wants.
- **`page-busy.js`'s `_canPaint`** (the last fixes' reader): the busy cover falls back to its state alone where the
  document has no `createElement` or `body` — a path that exists for the node harnesses' partial documents; read with
  the lifted-harness item above.
- **Two layouts the transport example's Part III is run on by no test** (the last reader): a frame set at one
  voltage (`04_device/run-0/f000/`, § 2a.11) and a calculation reusing a finished one (a point's `shared/`,
  § 2a.16) — only a real calculation holds either, and the real-junction e2e's runs hold neither. Waits: a road
  that makes one.
- **PySCF's embedded structure record handled by key outside its owner** (one-home-A #2d): `pyscf/input.py` trims the
  codec's payload by `MAP_KEY`, `pyscf/script_input.py` sets its `schema_version` aside when comparing — each asks a
  door of the structure module's instead. Waits: its own small change, no fault today.
- **A host missing Chromium's libraries** (correctness-D, the remaining gap): `doctor` and `bootstrap` print the
  check's first lines where the notebook env's check still fails; the recipe's `system_preconditions` named there would
  tell the person what the machine lacks. Waits: the person's word on it.
- **An interactive `bootstrap` and a post-install download** (correctness-D, observation): without `--yes`, *Proceed?*
  is asked only when packages are missing, so a failing check's steps (Chromium, ~115 MB) run unasked. Waits: the
  person's word — asking means checking before the plan is shown.

**From the installer** (2.105.0, `archive/audits/2026-12-10-installer-review.md`, *later*):

- **The host env's fallback channel in two homes** (round 2, #13): the install script's `-c conda-forge`
  (`scripts/install-env.sh`, `resolve_host_env_channels`) copies `_HOST.channels` (`envs/recipes.py`); one home — a
  `channel` line in `envs/host-env.txt`, read by both, as its packages are (`env-framework.md` § 3.4). Waits: a
  change of that file's format.
- **The compatibility notes for supervisors older molbuilders started** (round 1, #27): `cli._PREDATES_NOTE` and
  `serve status`'s *this supervisor kept no host* — a development version keeps no compatibility; each read again in
  the code, then removed.

**From § 4b part 1** (2.102.0, `archive/audits/2026-12-09-continuation-holistic-review.md`):

- **Later** (round 2, one-home-3 #11, the person's "fix one, plan one"): the transport report's *shares N of M
  energies with … — computes K here* is composed by the page (`inspectors/transport.js`, from the record's `shared`
  counts) beside the reuse's own words in the server; the record carries the sentence, the page shows it. Waits: a
  page and record change, no fault today.
- **Task setup § 7.2's *Restart files carried between runs*** (`web/task-setup.md` § 7.2, `task-setup/viewer.js`):
  its heading in the four words' terms — the words the person's to give.

**From the vibration framework, R3d2d** (closed at 2.95.1; `fix40-review.md`, *Later*):

- **Not verified on a run**: SIESTA's ε₂ summed over spin channels (no spin-polarised run carried); a GPU-held against a
  CPU-held PySCF vibration's frequencies at one geometry (by construction the same CPU Hessian).
- **Named, the person's to change**: the snapshot line's wording; the `largest_move` / `largest_move_ang` name stem;
  `vibration_frames.SeveralResultsRefused`, which a sweep's folder raises before any stage holds a result
  (`fix43-review.md`, round 2).
- **The set check on a large crystal** (`fix42-review.md`, the final readers): reading a result runs the symmetry rule
  again, 2 to 23 ms on a molecule but 2.6 s on a gold(111) slab with 72 free atoms and 4.3 s on a 64-atom silicon cell
  with every atom free, each of the lattice's operations fitted on its own; a finder that finds the point operations
  once and adds the lattice's translations would make it a fraction of that.
- **Small refusals, each read again before it is worked** (`fix43-review.md`, *later*): a hand-built vibration's
  bond indices read by `int()` (`True` taken as atom 1); the export's ask comparing an array to `""` and taking a flag
  by `==` (1.0 sets it); three readings of "the weights given" (`sampling`, `frame_average`, `write_frame_set`);
  `Chain.on`'s conflict said by `:g`; numpy values passing a start's one-form check; an unhashable family or step name
  raising `TypeError`; `finite_number` reading a masked value as its data and a timedelta taken as a count;
  `classical_spread_amu12_ang` and `thermal_spread_amu12_ang` refusing in another door's words.

---

## Waiting on the user

- At their releases: R4's selection-route question; every deletion, listed before its commit.
- **Run reports from the cluster** (2026-12-05): the listener here holds 256
  reports, the cluster's newest from October 29, while the runs reach Slack
  and Discord — the machine that runs the jobs needs this server's listener
  among its channels, with a current key (its This machine tab, or its
  `secrets/notify`); the user to check there.
- Tooling, not molbuilder: the contract-discipline plugin
  (`Qing-LAB/claude-plugins`) made public once proven (the user's yes); its
  reviewer conduct (`reviewer-conduct.md`, and the plugin's own `PLAN.md`)
  still reads *a difference not listed as intended is a finding* — to be
  reworded to *correct against the chapters* *(the user, 2026-11-20: "check
  for correctness not for exact match")*.

## Rules in force

- **Nothing stops a calculation the person set** *(the user, 2026-11-18)*: a
  scientific finding is said and the run goes as set; an engine's own stop is
  said as information and the deck written as asked *(2026-11-02)*. What may
  still be an error is [`science/overview.md`](?doc=science/overview.md) § 4's.
  **Every check advisory, scientific and reasonable** *(the user, 2026-12-04:
  "You're not replacing the user or decide for the user. You are just a …
  tool to reduce the amount of work user needs to set up the engine to run
  it")*: a refusal only where molbuilder cannot write what the engine reads,
  or the person's statements conflict, or a value is stated nowhere; a note
  exists to show, before the run, what may be worth checking — whether to act
  is the person's *("that's entirely user's judgement")* — and a note that
  refuses nothing is left alone (`fix47-review.md`).
- **Every warning in plain words** *(2026-11-18)*: what happens to the
  calculation, then what to do, in the pages' words.
- **A fix is framework-level** *(2026-10-31, again 2026-11-19)*: one door, one
  API, one data shape per fact; a defect seen at several places is fixed in
  the door they share; a needed mechanism is extended where it lives, never
  patched beside it.
- **What runs in an env is its own** *(2026-11-21)*: named by its path, never
  `PATH`'s or the host's ([`ops/installation.md`](?doc=ops/installation.md)
  M6); **every printed command is typable as printed**, from any folder
  ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.3); an env
  command by the checkout's full path, and in a file for another machine or
  a run script as typed in molbuilder's checkout *(2026-11-22: "Launcher by
  full path", "Full path here, words there", "Run script: words
  everywhere")* ([`ops/installation.md`](?doc=ops/installation.md) § 2).
- **The job side and the result's reader change together**, with their
  documents and diagrams *(2026-11-21)*.
- **Off the plan** *(2026-10-18)*: every feature the three roads do not need;
  any check, warning or format the contracts do not state. The AuBDTAu
  workflow is the user's, on Sol.
- **The test suite never reaches the person's machine**
  ([`process/testing.md`](?doc=process/testing.md) § 2b).

## Open beside the finish line — low harm, waiting

- **`test_every_document_draws_e2e.py` loses its browser past about 390 documents** (found 2026-12-09, at 2.101.1;
  2.101.0 fails alike): one page walking every document, the archive's included, ends at `Target crashed` or
  `net::ERR_INSUFFICIENT_RESOURCES` among `archive/old_docs/protocols/`, so every document after it goes unread.
  Later the same day it ended within two minutes: `Page crashed` at document 106 of 425
  (`archive/2026-08-16-siesta-catalogue.md`) on 2.101.1, twice, and a 60 s wait at `execution/project-layout.md` on
  2.101.0. The test gathers each document's faults and says them at the end, so a crash hides the faults of the
  documents it did draw: 2.101.1's nine changed documents were checked by a copy of the test walking them alone.
- **2.101.0's open items** (piece 3, a prepared calculation read from what prep wrote; the review record
  `archive/audits/2026-11-18-f12-review/fix59-prepared-review.md`):
  - `test_transport_decks_e2e.py`, not run since 2.101.0 (`test_transport_on_a_real_junction_e2e.py` ran whole at
    2.103.0, 236 passed — `test_an_upstream_changed_since_its_prep_is_taken_and_said` and
    `test_with_every_group_finished_a_change_to_the_last_is_still_said` among them); the data file's I–V axis and the
    selection's PDOS after a voltage removed since prep have no test without runs;
  - the removed stage's scratch tested on a file the project makes there (round 2, N2 low 3): a SIESTA vibration
    whose optical calls ran keeps `.contrib.EPSIMG` — the test puts a transport file in an optimization's run;
    needs the engine;
  - untested: prep giving an older job the next free number when a job it forms now takes its number (round 1, N's
    untested 7 — needs a three-stage ladder regrouped; no cheap road row);
  - the Results tab, Task setup and `molbuilder jobs` (`runstatus.py`, its calculation's open) still open a prepared
    folder strictly: one whose job request does not read shows the reader's refusal there (only `launch task` and
    `status` open as prepared);
  - a stage renamed in case after prep: `status`'s group step and the continuation's words spell it as the plan does
    (`coarse`), its row as the description does (`COARSE`) — one spelling for both;
  - the way back's `prep task --group N` (`commands.redo_launched`) names the job's number as prep last stamped it:
    after a renumber and another group's prep, the state restored can number the group otherwise, and the line
    prepares another group; the launch note `_state_before` finds holds the number the launch sent (the readers of
    the contract's fixes, D-8; there before 2.101.0, not made worse);
  - `jobset migrate` reaches nothing it translates: every file it rewrites belongs to a calculation described
    before 2.101.0, whose template it refuses first. 2.101.0 retired its template translations and the
    older-template rules; the whole verb goes in a release of its own — every way on that names it rewritten
    (`job-contracts.md` § 6.1's family table, `job-request.md` § 8, the readers' words), its tests and the CLI
    with it *(the user, 2026-12-08: "Template part now")*.
  - `jobset status` on a calculation whose template its reader refuses — one written before 2.101.0 or a later
    one's — says the version under each stage, as *what `coarse` continues from cannot be read: template schema
    mismatch …*, the file unnamed: a version said as a version, once, the file named, as prep now says it
    (`prep.template_read_first`; the notes-and-tests reader of the last fixes, there before 2.101.0; the user's rule,
    2026-12-08: a version mismatch reported as the version);
  - the regrouped note beside a member of a job whose launch R-L5 or R-L7 refuses says *it launches as prepared*
    (`ready.regrouped` does not ask whether the job's launch is refused; the third reading of the last fixes, A-1 —
    there before the round): a job holding a removed stage, its row kept or dropped; and a job prep formed, never
    launched, a member of which was removed, its row dropped by a later prep, then described again (the readers of
    the last fixes, again, A's weak spots); on that road also `launch task --stage`
    of that member points to `launch task --group N`, which R-L5 then refuses with the prep — two steps where one
    would do; *The states*' group diagram has no edge for a prepared job a member of which is described again;
  - the spectrum chart at 720–800 px tall windows: its two y-axis titles touch; a long refusal (*not given: a
    broadening of 0.001 eV …*) runs past a 640 px chart's plot and is clipped by the frame (the pages reader, there
    before the round);
  - the holistic reading's later items (2026-12-08), each there before the release unless said:
    - Task setup's presets menu that failed to load shows its reason as an option of a disabled select cut at
      6.5rem, with no title (P2);
    - after a Preview, a hand edit that does not parse leaves the Prep box as drawn: its write button stays enabled
      and a click is refused with the save-first sentence — enabled and refusing, against `_syncPrepButtons`' own
      rule; no wrong run (P3);
    - `vibration_frames` reads a stage's folder by the description (`naming.stage_home`): a stage removed from it is
      refused, naming a run works (R-7);
    - the vibration-frames notebook's first cell imports `is_imaginary`, `largest_move` and `projected_on_mode` from
      `molbuilder.vibration`, none of them in `postprocess.__all__`, while `reading-results.md` says one import does
      (R-14);
    - `parse.md` § 3 lists the results layer's calls too (47 of the 48, `AtomIndexMap` missing), where
      `reading-results.md` is the one page listing them (R-15);
    - the transport notebook's change test
      (`test_the_transport_examples_checks_hold_for_a_number_a_person_changes`) lives in
      `test_vibration_frames_notebook_e2e.py`, whose name and contract are the vibration example's (N-6 i).
- **The trajectory viewer after a server restart** — the person's yes (2026-12-07, "option 1", after 2.101.0's
  review round): every open viewer says *No file loaded yet.* in red after `serve restart` or the page's Reload,
  until the page is reloaded — `/api/watch/data` takes no path and answers for the file the server process holds
  (`watch.py::_refresh_if_changed`), which a new process does not (seen 2026-12-07: a load at 17:20:17, the restart
  at 17:22:58, on a SIESTA vibration in its force constants). The fix: the poll names the file it shows, and a server
  holding no file opens it and answers as usual. Owners: `web/web-api.md` § 1, `web/trajectory.md` (the poll),
  `web/blueprints/watch.py`, `static/lib/trajectory/core.js`.
- **Old results stay presentable** — the user's request (2026-12-08: "it is ok to have old job to get re-prepped, but
  to leave old result not able to be presented is troublesome or inconvenient … this is not highest priority, but
  should be in the plan"). A calculation an earlier molbuilder wrote may be refused for prep and launch (describe it
  again, prep it again); its results are never left unreadable. For each kind — a structure, a calculation's run
  record, a vibration, a transport calculation, and the rest — a backup road that presents an old result honestly:
  what is known from the files it holds, what is unknown and why (a field an older release did not write, a unit it
  did not say), or a migration that brings its records forward where they can be — in the scripts and parsers (the
  readers, `jobset migrate`) and in the UI (the Results tab, Task setup). Where it stands at 2.101.0: a template
  before `template@3` is refused by Task setup and the transport reuse door; the Results readers still read the
  shipped `template@2` CO₂ run; `jobset migrate` refuses every calculation described before 2.101.0.
- `r2-4` P24(d), the SIESTA layout's two-line pair, and P24(e), its raw
  `systemlabel`/`numberofatoms` keys — the R3 triage left them (low harm).
- The page doors' rest — O-STATE's one save door, O-WORDS, O-KEYS with X-UI
  and X-PLOT — internal tidying no page shows; the test framework's TF3–TF10
  and the page tests on jsdom.
- The axis kinds' literals (`"periodic"`, `"isolated"`) in `structure.py`,
  `cell.py`, `chemistry.bonds_of` and some forty more beside their names, and
  "which axes repeat" derived in seven places beside `Structure.pbc()`
  (`fix44-review.md` round 1, one-home #8) — they agree; R4's one home per fact.
- "The vibration's bond rule" in some fifteen notes, chapters and one printed
  line (`vibration.py`, `spectra/results.py`, `web/blueprints/spectra.py`,
  `engines/vibration.md`, …) since the charge rules ask it too: "the bond rule"
  (`fix44-review.md`, the final readers) — R4.

---

## The finish line *(the user, 2026-10-30)*

molbuilder is finished when (1) every engine and kind fact is asked of its
record, every name and record goes through its owner, one reader and one
writer per format, one home for each vocabulary, default and rule (§ 1am
steps 2–8, F2–F12); (2) the three roads — an optimization, a vibration (SIESTA
and PySCF), a transport calculation — are proven start to finish in the
browser on real runs; (3) the documents are true and findable. New science,
and what only the user's Sol runs can show, come after it.

## How a release closes *(the user, 2026-09-27, 2026-10-31; as practised 2.77.16–2.77.23)*

1. Its owning contracts read end to end and its code whole; the design
   written into the contract first (a design change waits for the user's
   yes); the code; each new test seen failing on the last release at its
   assertion.
2. The fast batch (`tools/testrun.py run none2e` where a targeted set cannot
   bound the change); the package pyflakes-clean.
3. **Review**: round 1 and round 2 by new readers each (correctness, one home
   and the tests, a sweep of the whole repository where the rule is
   repository-wide, the pages where a page changed, the layer a person imports
   to read results — `molbuilder.postprocess` — where a result file, its
   writer or its reader changed); then two new
   independent readers of every touched module and chapter section in full
   text, and a discipline reader; then a reader of the fixes. Every finding
   judged against the chapters — *does it break molbuilder's own workflow?* —
   and re-read in the code before it is fixed; a design change goes to the
   user first.
4. One e2e run, last: the e2e files whose roads the code touches.
5. The deletions listed for the user before the commit; the plan, the
   changelog row and the review record (`fix<N>-review.md`, listed in
   `archive/README.md`) brought current; a secret scan of the staged lines;
   the user's yes; the release tagged `v<version>` and pushed; the dev server
   restarted.

---

## After the finish line

The design notes named here are in
[`archive/2026-11-19-plan-consolidation.md`](?doc=archive/2026-11-19-plan-consolidation.md),
each under its section; each new piece of science comes to the user as a
design with its science first.

- **New science**: § 1ag corrections to a junction's electronic structure (a
  framework before any one correction); § 1ah which modes get Raman (after
  the run, and by symmetry); M10 from a mode to the current; § 5e a person's
  own engine text as an input; § 9.2 ATOM as an optional extra layer; S13
  transport's convergence sweep; K22 per-atom starting spins; LEAD1; the V1
  rows; § 1ac's D-h, B and the measured intensity's factors — the
  finish-line ledger's *After — science* (28 rows,
  [`archive/2026-10-31-finish-line-review.md`](?doc=archive/2026-10-31-finish-line-review.md));
  F0c-R1-S, a fixed-spin optical frame's ε₂ against one Fermi level.
- **The vibration chapters' open designs**, moved out of them at 2.94.0 —
  [`archive/2026-12-01-vibration-designs-moved-out.md`](?doc=archive/2026-12-01-vibration-designs-moved-out.md),
  each item's full text: the electron–vibration coupling (`FC.Save.dHS`) and
  the electronic response along a mode (V1.25, V1.26), the response screen's
  unbuilt half (`rigid_share`, the `electronic` kind, its summary, the
  ranking table) and the projected density of states at displaced
  structures; the measured Raman intensity's laser and temperature factors
  (M4-d); Raman along any direction after the run; a joint state of two
  modes; SIESTA's infrared and Raman against PySCF's on one molecule; a
  mode-by-mode cross-check of intensities against an external code; the δ
  ladder's mesh rung on H₂; mode matching across runs; the reduced Hessian
  with a GPU mean field; the Breit–Wigner reference owed; the spectra page's
  last two classic scripts as ES modules.
- **Designed, not built**: § 5t's and § 5s's run-record pieces (the ledger's
  *Waits — run record*); N11 release 2, the page split; a deck naming the
  description that produced it (a hash in its PROVENANCE block); PDB and
  later `.cif` reading, a plan of its own (U-PDB).
- **Only the user's Sol runs can show** — E13, SCHED-HDR, BENCH-SHELF,
  SCHED-R, § 1ac's proofs 3a and 3b, the PySCF environment's `netcdf4`, the
  gcc 15 pin (the ledger's *After — Sol*, 13 rows), and the monitor's cgroup
  v1 readings (`tests/field/test_the_monitor_reads_its_job.py`), in one pass
  on Sol; and **each rank's cores** (`fix10-review.md`, round 2 #14): under
  `mpirun` with no binding flags — a GPU job under a scheduler, and every CPU
  launch — OpenMPI binds a rank to one core, so a rank's `-c`/`-omp` threads
  may share it; a Sol GPU run's session log says each rank's cores
  (`molbuilder[rank i/n] … cpus=`), and a hybrid CPU build has no such line
  yet. The binding is decided on that evidence (`running-a-job.md` § 3.3).
- **When needed**: a real fully relativistic pseudopotential — take one from
  PseudoDojo's `nc-fr` set into `tests/fixtures/psml/` and read
  `relativity="dirac"` as spin-orbit on it.

**Still the user's words** (no work waits on them): a result written before
2.49.0 keeps its stored Methods sentence beside the free atoms' sentence;
`PLACE_NOTE_UNKNOWN`'s words; `envs/recipes.py`'s comment calling ASE a
monitor reader.

**Do not "fix"** the structure API's confirmed non-findings (re-read
2026-10-08): they are listed in
[`archive/2026-11-19-plan-consolidation.md`](?doc=archive/2026-11-19-plan-consolidation.md),
*Confirmed non-findings*.
