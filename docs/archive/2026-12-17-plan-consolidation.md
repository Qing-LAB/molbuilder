# The plan as it stood at 2.110.2, before the consolidation of 2026-12-17

**Role:** archive · **Domain:** all

*(The person, 2026-12-17: "consolidate the plan, while you wait for the tests to finish, so that we have a better plan and correctly archived working tree".)* The plan below, verbatim, is replaced by `plans/plan.md` of 2026-12-17: every open item it held, and every open item of the archived files it pointed to (the finish-line ledger, `2026-10-31-finish-line-review.md`; the vibration designs moved out, `2026-12-01-vibration-designs-moved-out.md`), was read again against the code at 2.110.2 by six readers. Their verdicts, item by item, are in `audits/2026-12-17-plan-consolidation/` (`V1.md`–`V6.md`, the brief beside them).

---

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

## ▶ Where we are *(2026-12-16)*

**2.110.1.** F0–F12 are closed (2.56.2–2.77.2; F12, *Proven*, walked the three
roads in the browser on real runs). Of the finish plan's five releases
*(the user, 2026-11-19: "a consolidated plan to get things finished, not to
drag things along")*, R1–R4 are done (2.77.13–2.98.4; R4 the side rail, R3f's
leftovers and the describe pages, 2.99.1–2.100.2, and the result pages, the
viewers, MolView and the test harness, 2.110.1), R5 next. Between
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
wire read by the codec, the pages' reads through the translator (2.107.0); and
every file read by key, its version a note, the versions frozen (2.108.0), and
the milestone review of it (2.108.1), and solid ground under it — the
configuration, the reading framework, the run folder and the doors reviewed,
residue cleared, one API for each question (2.108.2); and a structure's record
history — the run records a structure carried into a run kept as it follows
its calculations, the person told when an edit first outdates a record and
which records a pair written for them carries (2.109.0); and the jobs verbs
named where a person looks — the next step names the job holding a run still
going and how to stop it, and a launch again that would take nothing is said
cold (2.109.1); and the Raman step's default half of each mode's zero-point
amplitude, with what a stage was prepared with made what it reads and a note
that a value does nothing asking who stated it (2.109.2); and Raman in steps —
a *Refine Raman* stage taking the first stage's force constants over and
computing its own optical calls at its own cutoff, the Raman read across the
stages, each optical call's HOMO–LUMO gap recorded and the spectra cut lower
(2.110.0); and one home per fact on the pages and in the tests — every page
saying the server's words, a saved 3D view put back through the server's door,
an SCF phase named once, the pseudopotential library made at installation and a
stock conda's channels read as none (2.110.1). What each release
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
closes*). The order is the person's (2026-12-05, 2026-12-09, 2026-12-10, 2026-12-11, 2026-12-14).

### 1. Raman in steps — § 4b part 2, before R4 (the person's choice, 2026-12-14)

*(the person, 2026-12-14: "maybe we should finish the Raman work before the milestone review and disciplined
review?")* — R4's one review then reads its code; the Raman step's default shipped first, its own release (2.109.2).

`engines/vibration.md` § 5.12 built: its item 4 in 2.100.0, the rest in 2.110.0 (the changelog's row; [`archive/audits/2026-12-15-raman-in-steps-review.md`](?doc=archive/audits/2026-12-15-raman-in-steps-review.md)). Open beside it:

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

### 2. R4 — one home per fact, the pages and the tests

Built in 2.110.1 (the changelog's row; [`archive/audits/2026-12-16-one-home-pages-tests-review.md`](?doc=archive/audits/2026-12-16-one-home-pages-tests-review.md)): the Results and Transport result pages, the spectrum and vibration viewers, MolView and the test harness, as one release reviewed once at its end *(the person, 2026-12-14)*. Open beside it:

- **The page tests on the page's own DOM**: 13 `*_js.py` tests still hand a module a `document` of their own, MolView's
  DOM stand-in among them (`process/testing.md` § 4's count) — each onto `run_node(dom=)` or a page the app serves
  (`served_page`), with the tests stretch.
- **The DNA clash-relief test near its limit**: `test_structure_smiles_js.py::test_what_a_panel_asks_the_server[DNA with its clash relief recorded]`
  timed out at 20 s under the full suite's load at 2.98.4 and passed alone.

### 3. R5 — the documents and the proof

- **One docs pass, no version**: `TRIAGE-round1.md` § I's chapter sentences —
  70 of its 84 left (11 done, 3 refuted: B-U2, I-U7, MB-U3) — most with no
  code; G-U4 and P-U1 (projects) need a code change and D-U3, E-U5, D-U8,
  I-U4 may; H-U6 picks one layer scheme (`architecture.md` and
  `execution/architecture.md` now use two; 2.108.2's ground review, B5: the L1
  index omits `runpoints`, `runrecord` and `joblist`). With them `r2-1` F2's CLI sentence,
  F3 (SIESTA keywords in a shared refusal, only a typed `--from`) and F14,
  `r2-9` #22, `r2-5` #14 (the two readers of a printed bias, each chapter
  naming the other), `r2-7` #15; § 7 step 4 of the document survey — what
  merges, nothing moved until what it says is written where it goes.
- **2.94.2's leftovers in the documents** (`fix40-review.md`): bare commands in `engines/transport.md` (≈1318) and
  `engines/siesta.md` (≈165–167); `engines/vibration.md` § 10's "the selector's four rules", *range* tested by no name; the
  `.gitignore` exception `!molbuilder/data/examples/**` re-including notebook checkpoints.
- **The finish line's proof**: the full batch, and the three roads walked
  again in the browser on real runs.
- **One memory figure, one unit** *(the browser walk of 2.110.1, 2026-12-16,
  W-3; the user's "memory reads GiB")*: the same binary figure is spelled
  three ways -- the Run panel and the bench card GiB (`units.size_words`),
  the monitor log's peak line GB (`monitor_log.BASIS_PEAK`), the machine card
  and the scheduler's fit lines GB (`scheduler.quantities`, `scheduler.fit`,
  `system-load-monitor.js`) though Slurm's `G` is binary too. Every figure a
  page or a log shows goes through the one size spelling, GiB; what a person
  types keeps Slurm's dialect (`80GB`, `80G`).
- **The SIESTA GPU env tells a card it cannot build for from one it would not
  help** *(the user, 2026-12-16, a GTX 1080 under WSL: `install
  molbuilder-siesta-gpu` failed deep in ELPA's build, `nvcc fatal :
  Unsupported gpu architecture 'sm_61'`; "the gpu version of siesta can
  detect and warn. we should not try to support old cards when it has no
  benefit"; "we should differentiate support vs useless/unhelpful")*. Two
  facts, two answers, both before ELPA's build:
  1. **Not supported** -- the env's own compiler lists no architecture of the
     card's (`nvcc --list-gpu-arch`, asked once the env is made; no table of
     generations typed into molbuilder): the install stops, naming the card,
     its architecture and that this CUDA builds for neither, and points to the
     CPU build, `molbuilder-siesta`. No older CUDA is offered (CUDA 13 drops
     Maxwell, Pascal and Volta -- a V100's double precision is strong, so the
     sentence states what the compiler says, never that the card is no use).
  2. **Supported but unhelpful** -- a declared table, one data file, of each
     compute capability's double-precision rate against its single precision
     (the data-centre parts 1/2; the GTX 10xx, T4 and RTX 20xx 1/32; the RTX
     30xx/A40, RTX 40xx/L40 and RTX 50xx 1/64): the install goes on, and says
     that SIESTA's GPU solver works in double precision, so a run on this
     card is unlikely to beat the CPU build, and a bench of both tells.
     Advisory: the card is the person's to use.
  A test of each on the road's input: a card the env's real compiler does not
  list, and one it does whose table row is 1/32. `ops/installation.md` and
  `ops/env-framework.md` § 3 say both.

---

### 4. molbuilder on PyPI — the user's (2026-12-10), its place in the order the person's to give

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

## Open from shipped work — each read again in the code before it is worked

**From 2.108.0** (every file read by key; `archive/audits/2026-12-12-reading-by-key-review.md`, *later*):

- **Older data files read as their releases wrote them, untested** (the audit, *tests*): the steps file @1
  (2.74.0–2.101), the optical calls @5 and the vibration data @10–@14 — each read by its family through the one door,
  no test on a file its release wrote. Waits: each release's writer run on a road's result (`compare_head
  --unpack-to`), its file kept in `tests/data/older/`.
- **The 2.91 row reads the step, not the worked-out verdict** (round 1, NT): the vibration result's activity verdicts
  of before version 18 are worked out again by today's rule; the row checks the Raman step. Waits: a reader of the
  result's derived values a test can ask.
- **`.runtime_info.json` states no schema** (the audit, L1): read and written by hand, outside the families. One
  family, its keys declared, or the file named as a cache no reader keeps.
- **Two version numbers nothing reads** (the audit, L2): the trajectory log's `v1`, `parse/types.SCHEMA_VERSION` —
  each removed, or read by its family. With them the stamps nothing reads (2.108.2's ground review, A8/B8; the
  person, 2026-12-13: left for this item): the machine record's `tool` and `site.partition`, the bench result's
  `tool` — dropping a key makes every existing record say "not read", so they go together, with that note decided.
- **The spectra page imports a parser class** (the audit, L3): `web/blueprints/spectra.py` asks the parse layer's
  class where `postprocess` or the result's reader is the door.
- **Readers only tests call** (the audit, L4): `bench.result.BenchResult.from_dict`, `template.with_values_set` —
  each removed with its tests, or a caller named.
- **The machine record's nested keys** (the audit, L5): an unknown key inside a scheduler's block is dropped unsaid
  where the record's top keys are checked (`check_keys`) — each block declared, an unknown key said.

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

- At their releases: every deletion, listed before its commit.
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
- `r2-4` P24(d), the SIESTA layout's two-line pair, and P24(e), its raw
  `systemlabel`/`numberofatoms` keys — the R3 triage left them (low harm).
- The page doors' rest — O-STATE's one save door, O-WORDS, O-KEYS with X-UI
  and X-PLOT — internal tidying no page shows; the test framework's TF3–TF10
  and the page tests on jsdom.
- The axis kinds' literals (`"periodic"`, `"isolated"`) in `structure.py`,
  `cell.py`, `chemistry.bonds_of` and some forty more beside their names, and
  "which axes repeat" derived in seven places beside `Structure.pbc()`
  (`fix44-review.md` round 1, one-home #8) — they agree; one home per fact,
  with the next code release.
- "The vibration's bond rule" in some fifteen notes, chapters and one printed
  line (`vibration.py`, `spectra/results.py`, `web/blueprints/spectra.py`,
  `engines/vibration.md`, …) since the charge rules ask it too: "the bond rule"
  (`fix44-review.md`, the final readers) — with the next code release.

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
