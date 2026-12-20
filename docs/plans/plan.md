# The plan — one file

**Role:** plan — **the only one** *(user, 2026-09-01: "We don't need ten plan
files scattered")*. **Every open item lives here, said once** — never only in an
archived file this plan points to (the person, 2026-12-17, finding an item open
that no picture had shown: *"this is so stupid that you get things slipped
away and give me the wrong picture of what remains to be done"*). A document
that finds work records the evidence and sends the item here (R3,
[`README.md`](?doc=README.md)). Finished work is archived, every archived file
listed in [`archive/README.md`](?doc=archive/README.md).
**Domain:** all · **Last consolidated:** 2026-12-17 — every open item of the
plan before it, and of the archived files it pointed to, read again against
the code at 2.110.2 (389 rows: 102 done, 96 open, 12 obsolete, 63 the same as
another, 116 flagged for the person to drop), then read by a second reader for
anything lost — 20 misses (the water comparison and the GPU checks found
again; ten ledger rows read; six choices said), each settled, then those
corrections read by a third. The 129 rows flagged as droppable were dropped
by the person *(2026-12-17: "Drop them all")*, each with its reason in the
`DROP?` rows of `V1.md`–`V6.md` and `check.md`. The plan as it stood, verbatim,
[`archive/2026-12-17-plan-consolidation.md`](?doc=archive/2026-12-17-plan-consolidation.md),
and each row's verdict with its evidence, the check's included (`check.md`),
[`archive/audits/2026-12-17-plan-consolidation/`](?doc=archive/audits/2026-12-17-plan-consolidation/BRIEF.md).
How molbuilder got here, release by release, is
[`process/changelog.md`](?doc=process/changelog.md).

---

## ▶ Where we are *(2026-12-18)*

**2.114.2** is out. F0–F12 are closed (2.56.2–2.77.2). Of the finish plan's
five releases *(the user, 2026-11-19: "a consolidated plan to get things
finished, not to drag things along")*, R1–R4 are done (2.77.13–2.110.1) and R5
— the documents and the proof — is under way: 2.110.2 shipped the documents pass
(an old review's 70 chapter findings read again, 65 sentences made true), one
spelling of a size (GB, TB, 1024-based), and the GPU SIESTA install checking
the card before it builds, and the Results ladder breaking a long stage name inside its own
cell again; 2.111.0 the Run panel's Load chart — a run's samples over its time, use, memory and
each SCF iteration on one time axis — and, up front, when the job started and its time limit; 2.111.1 that chart in its own card under the Run
panel, and seven of the items before the proof; 2.111.2 seven more — the reading guide's one import,
the layer's table said once, the Breit–Wigner reference, the access-control diagram, the transport
notebook's two untested layouts, a blank name's caption, untrue chapter sentences — and the dropped
markdown editor and the unreachable text pane removed; 2.111.3 the chapters in the pages' two words,
*stage* and *time limit*; 2.111.4 the Raman record (`engines/raman.md`) and the Raman code audited for
leftovers; 2.112.0 the benchmark's own queue and time limit on *What to measure* (`bench_allocation`), the
queue card the production run's; 2.112.1 a note of what the server read that you clear from the
notification bar stays cleared in this browser; 2.112.2 `summarize bench` ending with the benchmark's own next step
while a trial has not ended — the launch that sends a trial its queue refused — and three helps made true; 2.113.0
`molbuilder jobs log`, `jobs forget` and `jobs clean`, and `jobs status` naming a queue job's files; 2.114.0 one job's
messages off or on while it runs (`notify-off`, `molbuilder jobs notify`); 2.114.1 the Run panel's switch for the run
selected; 2.114.2 the CLI's help true to every verb. The Sol validation runs are prepared in
`molbuilder-proof` (the person launches them). What remains before the finish line is below, in
order; everything after it, in its own section.

---

## ▶ What runs next, in order

Each release: its owning chapters first, the design written there for the
person's yes, the code, each new test seen failing on the last release at its
assertion, the review rounds, the fixes, one e2e run, last (*How a release
closes*).

1. **Before the finish line's proof** — the items of the next section, in its order.
2. **The finish line's proof** — the full batch, and the three roads walked
   again in the browser on real runs.

molbuilder on PyPI is a far-future plan, after the finish line *(the person,
2026-12-18: "leave molbuilder on PyPI as far future plan. it's not an priority")*.

---

## Before the finish line's proof — wrong or misleading today on molbuilder's own road (2)

Each read again in the code on 2026-12-17; the source row in brackets. In this order
*(the person, 2026-12-18)*.

- **2.115 — refining selected modes, live: the contract first** *(the person, 2026-12-19: "design at framework and
  api leve goes first and document contract must be clear and confirmed/reviewed before full implementation. this is
  the single source of truth")* — the design is `engines/vibration.md` § 5.12, part 0, and `execution/runs-of-points.md`
  § 1.2, *The kind's pick* and *What a planned point's folder holds*; each build below follows it and restates none of
  it. The person's yes on it, on three reviews' fixes and the fix readers', and on a call's folder holding only what is
  its own (2026-12-19: "consolidate, and check again … update contract, and the implement when all contracts are in
  order"); **its last reading, then the code.** Today's gaps, each release's (part 0.2 lists each release's texts):
  - **2.115.0 — the run, the command line and a script.** *The framework*: the pick script and its step (none today;
    the walk is shell alone, `submit._walk_script`, the kind table's moments `before`, `after`, `finish`); launch's
    first pick on this machine (`submit._points_walk`, `firsts`) and the fallback to name order (`submit.WalkLoop`) go;
    each point's `turn` on the rows, for the stage's newest run (composed in `continuation.points_state`), and the declaration's `queue` part (today `monitor`
    counts the points still to run, and no part names a queue); *left out* (today a point the walk never ran is *not
    run*, and the run *failed*, `runpoints.run_state`), read on the job by `runpoints.rows_of` (today a `left_out`
    entry reads still to run, and `close` stamps it *not run*) and on this machine from the index (today
    `continuation.point_rows` and `runs._as_a_point` read every point from its folder alone), a state word everywhere
    one is checked (today `RunStatus` refuses it, `parse/dirs/job.py` `RUN_STATES`; `_run_ending.ENDED_WORDS` makes it
    *pending*; the pages' `_badgeKind` shows it *running*); the index's top-level `pick_ended` (today `_INDEX_BODY`
    reads it as an unknown key); the run's end at the loop step's end (today only a point's end, `runpoints.said`);
    the dry pick before op. 17 (`_all_done`) and in the next step (today `runstatus._steps` gives a finished group no
    step); a planned point's folder without the programs (today each call gets copies: the planner's through
    `runfiles.beside_the_deck`, which appends the job's finish; a launch opening one again through
    `materialize.bring_files` from prep's `Job.beside_deck`, `submit.py`; op. 17's end alone copying every bundle into
    the last call's folder, `submit.py`; and the run script names `mb_monitor.pyz` in its own folder, `runwrap`). *The kind*: the weights' grammar
    (`selection.read_order` takes a mode 0 and a negative weight today); every mode planned by the `fc` step (today
    *Raman for*'s, `_plan_optical`); the pick over the planned calls; *left out* among the frame states (today
    `results.OPTICAL_STATES` holds five, and `checked_optical` refuses any other); a run whose calls all ended left
    out recorded as none computed; the words of the modes computed (today `modes_the_step_could_not_take`,
    `raman.step_words_of` and `methods.RAMAN_ROUTE_WORDS` read the modes planned as picked); the queue composer and the
    count from the rows' states and places; `postprocess.raman_queue`, `jobset status <stage>`, the next step; prep's
    count; the words of a run that ended with nothing on; the Run panel's line, as served. *Owner:*
    engines/vibration.md § 5.12; execution/runs-of-points.md
  - **2.115.1 — the pages.** Each stage's weights in the modes table, served by the load with no laser (today the merged
    table exists only once a laser is typed, `web/blueprints/spectra.py`, and `RamanStages.to_wire` carries no
    weight); the door that writes them (none today; `raman-order`'s row says molbuilder only reads it); typed weights
    kept through the follow's redraws (today `watchTick` draws the table again every 2 s); sort (today a blank sorts
    last), CSV and filter. And § 3.3's ‡ note: the chapter says both "the ‡ note says each stage was pushed by its
    own step and smoothed by its own width" and "where they are shared, every place on the page names the one value";
    the code (`core.js` `_ramanStagesNote` and the ‡ note) follows the first — one sentence to settle. *Owner:*
    engines/vibration.md § 5.12, part 0; web/results.md; web/spectra.md
  - **2.115.2 — the table as a file** (part 0.1, item 7). Today the vibration's summary is the displacement sweep's
    alone (`spectra/vibration_sum.SUM`, one `TaskSum` per pair), refusing a first stage with refinements in the
    sweep's words (`displacement_sweep.why_no_sweep`), with no `--laser-nm` (`_cli.summarize_cmd`), and an option
    refused per pair, not per calculation (`_cli.py`); its `runfiles` row (kind *record*) and reader
    (`parse/sidecars/`). *Owner:* engines/raman.md § 3d; engines/vibration.md § 5.12; execution/project-layout.md § 5
- **K2695-11** (V5) — at the proof's browser walk, which comes next. The phase words were fixed in 2.110.1. Left: one viewer is named "Trajectory + SCF history" while the picker groups it as "SIESTA optimization"; the step count against the frame count, and the "-0.0000", still to be read. *Owner:* web/results.md; web/trajectory.md

---

## The person's word — a choice only the person can make (17)

- **A shipped example with a refinement stage** (2026-12-18) — no shipped example reads a calculation with a *Refine Raman* stage: the vibration-frames notebook calls `raman_stages` on the one-stage CO₂. Choice: whether to carry one, which costs a refinement run to make. *Owner:* `engines/raman.md` § 3d; `engines/vibration-frames.md` § 6.1
- **CO₂'s active stretch at 10 Ry vs 3 Ry** (V1) — One jobset run of the carried CO₂ at 10 Ry, its spectra cut at 3 Ry, to replace the table row that is likely the inactive 1250 cm⁻¹ stretch. The chapter already says the row is likely the inactive stretch and gives the active one's 0.35 %. Choice: whether to spend the run. *Owner:* `science/vibrational-optical-response.md` § 3.1a
- **tests that lift a page's functions out of its source** (V1) — The choice, test by test: rewrite it to drive the page as a person does, or keep it as a named low-level check. 38 lifts remain in 7 test files plus `support/spectra_page.py` (used by 8 tests). `test_task_setup_save_bar_js.py` and `support/molview_page.py` no longer lift. *Owner:* `process/testing.md`
- **tests importing `modify`'s own names** (V1) — `_build_ase_slab` and `_get_fcc_lattice` are still imported by 5 test files. The same choice as *tests that lift a page's functions* above: keep each as a named low-level check, or rewrite it through `modify`'s public functions. *Owner:* `process/testing.md`
- **a host missing Chromium's libraries** (V1) — When the notebook env's check still fails, `doctor` and `bootstrap` print only its first 8 lines. Choice: whether they should also name the recipe's "This machine has to provide" lines (libnss3, libgbm …), which today only `install`'s summary prints. *Owner:* `ops/installation.md`; `ops/env-framework.md` § 4.4
- **Task setup § 7.2's *Restart files carried between runs*** (V1) — The heading still says "carried", a word outside the four continuation words, which say *copied* of files. Choice: the heading's words. *Owner:* `web/task-setup.md` § 7.2; `execution/job-system.md` *four words*
- **W3a the contract-discipline plugin made public once proven** (V2) — The person's word: whether to make `Qing-LAB/claude-plugins` public now. *Owner:* (tooling, not molbuilder)
- **I1-012 D-h, the polarizability table** (V3) — Raman along any light direction chosen after the run needs the whole table, six optical calls a geometry. Today one direction is fixed before the run. The decision waited on a measured cost, and the cost is now known: ~2 h a call on AuBDTAu (2026-10-28), 8.1 h at 3 Ry on 16 ranks, ~18 min at 5 eV. Choice: build the whole table now that the cost is known, or keep one direction fixed before the run. *Owner:* `science/vibrational-optical-response.md` § 3.2; `engines/vibration.md` § 5.11
- **I1-037 skip the modes symmetry forbids (§ 1ah item 2)** (V3) — No point group or symmetry species is found; a forbidden mode runs its two optical calls. The design itself says it "saves nothing on a junction", and since 2.110.0 a cheap coarse Raman stage shows the near-zero modes on a molecule. Choice: keep it as after-the-finish-line science, or drop it. *Owner:* `engines/vibration.md` § 5.11
- **VA3 the snapshot set's bond-check wording (design report Q4: "in 4 of 512 snapshots")** (V3) — A snapshot set's sentence names its farthest snapshot and says "the snapshots leave the harmonic picture there" even when 1 of 512 does. The share is computed only in the chapter's example. The same item as V1 26a, *the snapshot line's wording*. Choice: whether the sentence says how many snapshots pass the width (*in 4 of 512 snapshots*). *Owner:* `engines/vibration-frames.md` § 3.3; VA § 2b.6
- **I1-003 `envs/recipes.py`'s comment calls ASE a monitor reader** (V4) — The person's word on their recipe file: correct the comment (ASE is there for a job's own file IO; the monitor uses only the standard library), or leave it. *Owner:* ops/installation.md (the recipes)
- **K2698-9** (V5) — The catalogue's `required` key is still read, validated and served, but no item declares it. The citation's asks set `required` through their own path. Choice: delete the `required` key and its reader, or keep it for the next item that needs one. *Owner:* engines/template.md
- **K2690-10** (V5) — When the server cannot answer a selection filter, MolView changes nothing and says nothing (the code says so on purpose). Choice: whether `molview.md` § 6.9 covers a read's failure, so a failed filter is said. *Owner:* web/molview.md § 6.9
- **K2682-7** (V5) — Two meanings of "Unsaved changes" sit on one page: MolView's corner badge (work not yet on its timeline) and the Save readout (the file). The optimization tab and the parser's discard prompt read the badge's flag. Choice: the badge's words, or each page's own note. *Owner:* web/molview.md § 11.2; web/tabs.md § 6
- **K27611-9 L5** (V6) — Pasted XYZ text whose first line is blank is judged XYZ (`format_of_text` skips the blank line) and then refused with *"XYZ holds no frames"*, which is false for a text that holds one. The choice is to read it, skipping the blank line, or to refuse it naming the blank line. *Owner:* model/structure.md § 2.3
- **K2672-16** (V6) — A form's help shows a reference title with the bibliography's TeX markup: *A ``Level-Shifting'' method … Hartree--Fock*. The choice: render the quotes and dashes in the help, or keep the title as the .bib spells it (the 2.67.2 call, not the person's). *Owner:* web/form-schema.md (help references)
- **K2660-18** (V6) — The same figure, the largest force on the free atoms, has two names: `max_force_free_ev_per_ang` on the steps table and `max_force_free_ev_ang` in the relaxation record, both visible in `molbuilder.postprocess`. One name is the person's call, together with the `largest_move` / `largest_move_ang` name stem (V1 26b; `molbuilder/vibration.py` l. 267, 290, 306), which the notebook uses. *Owner:* engines/optimization-postprocessing.md; model/parse.md

---

## Only the person's Sol runs can show (10)

**The validation runs of 2026-12-18** (`molbuilder-proof`, prepared from the browser at 2.112.0, run on Sol): every one
finished. The benchmark's own queue and time limit (2.112.0) on real headers — its trials `-p htc -q debug -t 0-00:15:00`, the
run `-p htc -q public -t 0-01:00:00`; `htc-debug`'s 2-job limit refused the third trial, which stays pending, and `summarize
bench` (2.112.2) named the winner of two and the launch that sends the third. The H-chain junction relaxed with its 20 held
atoms held — trivially: an evenly spaced chain puts no force on its two free atoms. PySCF water (B3LYP/def2-SVP) 1639, 3791,
3886 cm⁻¹, its IR and Raman as expected. SIESTA CO₂ at the medium tier: frequencies sound (622 ×2, 1301, 2381 cm⁻¹), every Raman
strength about zero — the light across the molecule drives none of its 8.4–10 eV transitions (`engines/raman.md` R17). Next:
CO₂'s *Refine Raman* at 20 eV (Raman in steps' first real run), then the H-chain's transport (`--one-job`).


One pass on Sol: the field tier (`tests/field/`, last run 2026-10-17, here — one failed then, `test_ask_the_target.py::test_ask_reads_the_targets_answer_and_submits_nothing`, the `sbatch` path) and the checks below.

- **the junction's check of the ladder** (V1) — Read the AuBDTAu run's (`spectrum/siesta-vib-updated`) modes as they finish, their spectra cut at 5/10/20 eV against 3 Ry. The scratch script `order/cutcheck.py` no longer needs a home: molbuilder now cuts the spectra itself (`postprocess.raman_view(cut_ev=)`, `spectra.raman.cut_estimate`, 2.110.0). *Owner:* `science/vibrational-optical-response.md` § 3.1a; `engines/vibration.md` § 5.12
- **I1-007 BENCH-SHELF (I) — a later trial reports the shelf's memory peak** (V4) — On a bench card, every trial after a shelf's first may show the shelf's running memory peak, labelled *kernel counter*, as its own. The monitor reads the peak of its own cgroup, and all trials of a shelf share that cgroup. First confirm on one 2-trial shelf, then fix. *Owner:* web/bench-summary.md § 3; execution/run-reports.md § 2.1a
- **I1-013 Sol's PySCF env and `netcdf4`** (V4) — Before a PySCF vibration runs on Sol, the person runs `molbuilder envs doctor`, then `envs bootstrap` there. Since 2.105.0 a plain bootstrap brings an existing env up to its recipe. A developer has nothing left to do. *Owner:* ops/installation.md; ops/env-framework.md § 4.4
- **the monitor's cgroup v1 readings** (V4) — Run `tests/field/test_the_monitor_reads_its_job.py` once inside a Sol job (`srun --mem=8G -c 4 …`). It checks that the monitor's limit, cores and kernel peak match the job's request under cgroup v1. *Owner:* execution/run-reports.md § 2.1a
- **each rank's cores** (V4) — Read the `molbuilder[rank i/n] … cpus=` lines in a Sol GPU run's session log. If a rank's threads share one core, decide binding flags for a GPU job under a scheduler and for CPU launches. A hybrid CPU build prints no such line yet. *Owner:* execution/running-a-job.md § 3.3
- **K27611-8** (V6) — The doctor field test (`tests/field/test_the_manager_answers.py`) has never run. *Owner:* process/testing.md § 0 (tier 2)
- **K2679-10** (V6) — The badge's *Queued* is seen only under a scheduler, so it goes with the Sol field pass. *Record unreadable* and *Not run* need a record broken by hand, so they are DROP?. The frame still being computed was done in 2.69.36. *Owner:* web/trajectory.md
- **F0b-M7, K2678-9 one field test** (V5, V6) — `tests/field/test_a_forgotten_job_is_written_down.py` has never run. It is the only test that reaches the reader of a scheduler's stderr (`find_fixed(…, SCHEDULER_STDERR)`), since the basic suite fabricates no scheduler output, by its rule; the basic suite's `test_a_sent_run_the_scheduler_forgot.py` keeps its hand-written launch record until then, by the person's decision (B4-2). *Owner:* execution/running-a-job.md § 4.2; process/testing.md § 0 (tier 2)
- **K2674-8** (V6) — The probe's `_parse_lscpu` and `_parse_scontrol_node` have no test of their own. The field tier reads the record they write, and Slurm's node reader runs only on Sol. The build flags (`CMAKE_IGNORE_PATH`, the Fortran fence) show in the builds done here (envs audited 2026-12-10). `sniff5` is gone. *Owner:* execution/job-contracts.md (the probed record)
- **F2-R-3 what only a GPU node shows** (`check.md`; 2.110.2's *Untested*) — a TBtrans run on GPUs; a PySCF GPU run's script on a GPU node; the GPU SIESTA install's card check on a real card. No test here reaches them: this machine has no NVIDIA GPU. *Owner:* execution/running-a-job.md; ops/installation.md § 6

---

## After the finish line

Each new piece of science comes to the person as a design with its science first. An item's design, where it has one, is in [`archive/2026-11-19-plan-consolidation.md`](?doc=archive/2026-11-19-plan-consolidation.md) (§ 1ag, § 1ah, § 5e, § 9.2), [`archive/2026-10-31-plan-consolidation.md`](?doc=archive/2026-10-31-plan-consolidation.md) (LEAD1, K22, § 1ac, S13) or [`archive/2026-12-01-vibration-designs-moved-out.md`](?doc=archive/2026-12-01-vibration-designs-moved-out.md) (the response screen, the `electronic` kind's keys and decisions D1–D8).

### New science, and the runs that would validate it (26)

- **Raman's claims to investigate** (2026-12-18) — Sixteen claims the chapters make about the Raman numbers (R1–R16), each with what it rests on — the code, an argument, a paper, an estimate, an assumption — some reasonable, some possibly wrong or overstated; none settled (the person: "make sure that the notes says that these need further investigation"). *Owner:* `engines/raman.md` § 4
- **SIESTA's ε₂ summed over spin channels** (V1) — Not yet checked on a spin-polarised SIESTA vibration run; none of the three roads makes one. *Owner:* `engines/vibration.md` (the optical calls)
- **I1-028 the `electronic` kind (§ 5.10 ④), energies along a mode (§ 1ac's B)** (V3) — A calculation kind with one periodic SCF per frame of a frame set: E_F, the free atoms' PDOS, resonances, levels (with sisl) and charges at each frame. Decided D4 and D5 (the person, 2026-09-28: "make it clear the difference between pySCF and siesta…"). Only sisl, D5, is built. *Owner:* `engines/vibration.md` § 5.10; VA § 5.7.7
- **I1-029 M4-d, the measured intensity's factors** (V3) — Apply the laser's (ν̃_L−ν̃)⁴ and the temperature factor to the Raman strength on request, on both engines, with the plain strength kept beside it. The person, 2026-10-26: "add the Stokes shift factor as an option later". *Owner:* VOR § 3.2a; `engines/vibration.md` § 5.11
- **I1-033 a transport point's SCF trouble signs (P4)** (V3) — Six device symptoms are not yet judged or said, once each per point: a set-up fault, charge not conserved, an unphysical coupling, potential runaway, stagnation, near the cap. Today the record's only finding is `asked-not-used`, and dQ is recorded raw. *Owner:* `model/parse.md` § 5d.6
- **I1-034 corrections to a junction's electronic structure (δH: DFT+Σ, rigid shift, tuned hybrid), § 1ag** (V3) — The framework is unbuilt: a correction as a record, one δH written by sisl and read by TBtrans's `TBT.dH`, so only the transmission runs again; corrected and uncorrected T(E) side by side; help on when a correction applies. The design's five steps and its verified facts are § 1ag. *Owner:* `engines/transport.md` § 2a.12 (*Three settings move an energy*)
- **One lead's Fermi level shifted by a stated amount** (the person, 2026-12-17: *"include also #3 in further investigation too"*) — TranSIESTA's `TS.Elec.<name>.delta-Ef` moves one lead's chemical potential, self-consistently in the device; molbuilder does not offer it today (the manual: it makes sense only in special cases; `engines/transport.md` § 2a's *Three settings move an energy*). To be investigated with the correction to the molecule's levels above: what it answers that a δH or `TS.dQ fermi` does not, when it applies, and whether to offer it. *Owner:* `engines/transport.md` § 2a
- **I2-028 mode-by-mode intensity cross-check against an external code** (V3) — The infrared and Raman strengths have not been compared mode by mode with Gaussian, ORCA or Turbomole, so absolute strengths carry that caveat. *Owner:* `engines/vibration.md` § 9; NM § 4a.7
- **§ 1ac's proofs 3a and 3b, water on both engines** (V3 VOR1, RF-S5; V4 I1-010, I1-011; `check.md`) — SIESTA's infrared and Raman against PySCF's on one molecule whose answer is known independently, mode by mode and in rank (the Raman like-for-like rule is VOR § 3.2's). Not Sol-only: water in a box runs here; the person's to schedule. *Owner:* `science/vibrational-optical-response.md` (*Not compared*)
- **I2-029 four held systems through the whole road** (V3) — Not run through the whole road: acetylene with both C held, NH₃ with its three H held, an empty held list reproducing the free path exactly, the water dimer with one molecule held. They exist as rank-rule rows only. *Owner:* `engines/vibration.md` § 9
- **I2-030 mode matching across free sets and across engines (V1.24)** (V3) — Narrowed. Matching two calculations over the same free atoms is built (`Vibration.aligned_to`, "another method, another displacement step"). Still open: matching across different free sets (an enlarged active region; a free molecule's modes onto a junction's). *Owner:* NM § 4b.9; `engines/vibration.md` § 6.11 part 6
- **I2-031 Δρ maps along a mode (V1.26)** (V3) — The density difference between ±Q from SIESTA's grid, two SCFs per mode. Its decision is still owed: D4 has it riding on the `electronic` kind's frames (I1-028). *Owner:* NM § 4b.7, § 4b.9
- **I2-033 the response screen ①, ④, ⑤, ⑥** (V3) — Unbuilt: ①'s whole-body share of each mode (`rigid_share`); ⑤, the summary across a frame set's frames (`<label>.mode-response.json`); ⑥, the ranking table. ④ is I1-028. Built: ①'s element shares and bond stretches (2.90.0), ② and ③. *Owner:* `engines/vibration.md` § 5.10; VA § 5.7.7
- **I2-034 the measured δ + mesh comparison on H₂ (V1.23/V1.38)** (V3) — The sweep already takes a mesh stage beside the δ stages. Still to do: run the H₂ ladder with a mesh stage and say whether the 10–22 cm⁻¹ drift is the grid. *Owner:* NM § 4b.6 C; `engines/vibration.md` § 5.9
- **I2-035 LEAD1, one lead run serving both electrodes** (V3) — Not designed in the chapter and not built. When the right lead block is the left one shifted (translation, never mirror, within 0.001 Å), one lead run serves both: a note at citation and a template choice, off by default. The person, 2026-10-14: "this can be done with a note to the user…", "You, with a note", "Prep refuses, naming it". It saves a lead run, ~15 h on AuBDTAu. Neighbour: `molbuilder modify --help`'s `registry=B:+z` / `registry=A:-z` example is still to be checked as a shifted pair. *Owner:* `engines/transport.md` § 3.1 and its decision table
- **I2-049 e–ph coupling from `FC.Save.dHS`; Born-charge IR on SIESTA (V1.15)** (V3) — Unbuilt: the electron–vibration coupling per mode from SIESTA's dH/dS (the inelastic-tunnelling route), and the Berry-phase Born-charge infrared, which serves an insulating crystal only. The keyword's presence in the shipped SIESTA is to be checked when this is taken up. *Owner:* `engines/vibration.md` § 5.6 (level two); NM § 4b.9
- **I2-082 transport's convergence sweep (S13)** (V3) — Not built: a mode that varies the transverse k, `MeshCutoff` or electrode thickness and reports where T(E_F) stops moving. The same follow-up names a PySCF-NEGF backend. *Owner:* `engines/transport.md` (*Follow-up*, l.6985)
- **I2-142 Raman/IR finite-difference steps untested for convergence; ΔF ≫ σ_F not estimated** (V3) — Narrowed. The force-constant step's convergence is read through a ladder of stages (§ 5.9), and since 2.110.0 a Raman step can be varied in a *Refine Raman* stage and read across stages. No measurement of either is recorded, and the force noise σ_F is still not estimated. *Owner:* NM § 4b.6 C
- **I2-145 displaced points seeded from the equilibrium density** (V3) — PySCF's displaced SCFs (the IR/Raman sweep, the probe's nodes) start from the init guess, not the equilibrium density (`dm0`). SIESTA's are already seeded (the optical calls read fc's `.DM`). A speed-up; no answer changes. *Owner:* `engines/vibration.md` § 4 (PySCF route)
- **I2-171 a person's engine text as an input (§ 5e)** (V3) — Not started. Per engine, an addition is an input the writer places, emitted once, recorded, with an include switch and the collision said. The three questions § 5e leaves open (does the zone survive; what the card shows on a collision, which under today's advisory rule is a note; ordering among additions) are the person's when this is taken up. *Owner:* `engines/template.md` § 9.2
- **I2-210 per-atom starting spins (K22)** (V3) — A person cannot set each atom's starting moment (`DM.InitSpin`, written nowhere). A broken-symmetry or antiparallel state starts from SIESTA's ferromagnetic guess. To be designed with its science, then a polarized junction run end to end. *Owner:* `science/chemistry-correctness.md` § 2a.4; `model/structure-annotations.md` (a value channel)
- **I2-223 ATOM as an optional extra check (§ 9.2)** (V3) — Not started. ATOM would be found under the root as 3DNA is (licence: no bundling), and its `pt` transferability and log-derivative ghost checks would be enabled when present. Its open choices are the person's: a PSML→VPS path or only the formats ATOM reads; `atm` built in an env or not; per prep or on demand. *Owner:* `science/pseudopotentials.md` § 3
- **NM-A V1.22 a warning threshold on the force constants' asymmetry** (V3) — `fc_asymmetry_max_ev_ang2` is recorded and shown in the sweep table, never judged. A note would need a scientific threshold (on an axial block the number says nothing). *Owner:* NM § 4b.6 C, § 4b.9
- **NM-A V1.27 a molecule-projected frontier quantity for a cluster on PySCF** (V3) — The probe's levels on a gold cluster are metal states. A quantity projected on the molecule (PySCF's analogue of a PDOS) is not computed; the nodes and g_ν are built. *Owner:* NM § 4b.5 G, § 4b.9
- **RF-S1 a joint state of two modes (near-degenerate modes; a degenerate pair under circular light)** (V3) — No call exists. It needs a density matrix over both modes' levels. The design record is `archive/2026-11-26-vibration-frames-steps-design.md`; "built when a case needs it". *Owner:* VA § 2c.2, § 2d.4, § 2e.5
- **F0c-R1-S** (V5) — Is a fixed-spin optical frame's ε₂ filled against one Fermi level? Needs a measured check on an H₂O triplet. Close to *SIESTA's ε₂ summed over spin channels* above. *Owner:* science/vibrational-optical-response.md; engines/vibration.md § 5.11

### Features the three roads do not need (14)

- **A3 a deck naming the description that produced it (a hash in its PROVENANCE block)** (V2) — A deck copied out of its folder could be traced to its description. Inside the folder a hand edit is already told (`prep.as_written`). The person kept the idea, not built (2026-11-05, *"i agree to your ... #3"*). *Owner:* execution/job-contracts.md (deck record)
- **A5 a real fully relativistic pseudopotential (PseudoDojo `nc-fr`), `relativity="dirac"` read as spin-orbit** (V2) — No fully relativistic fixture yet. All 11 PSML fixtures are `scalar`; the reader's `dirac` → spin-orbit mapping is untested on a real file. Comes with the first spin-orbit calculation. *Owner:* science/pseudopotentials.md
- **I2-166 the gcc 15 migration against the GPU SIESTA pin** (V4) — When conda-forge moves OpenMPI and libxc to gcc 15, the SIESTA envs (the GPU build too) stop solving and name the `libgfortran5` ceiling. At that point `kpoint_t.F90` is re-measured under gfortran 15 and the gcc pin is moved. That is an env change, so it needs the person's yes. *Owner:* ops/installation.md § 6.1, § 6.3
- **U-PDB — PDB, later `.cif`** (V4) — What more molbuilder reads from a PDB, such as its `CRYST1` cell, and later `.cif`. The user, 2026-11-04: "pdb (and maybe later .cif) file support should be a separate plan - these are not urgent for now". *Owner:* model/parse.md (coords); model/structure.md
- **U-NAMES — names lost on a SIESTA read-back** (V4) — A structure read back from a finished SIESTA relaxation or transport run should keep its atom names, residue names and numbers, chains and title, as a SIESTA vibration's record already does. The user, 2026-11-04: "Later". *Owner:* model/structure.md; model/overview.md § 2.2b
- **I1-121 N11 release 2 — the page split** (V4) — The Transport tab becomes the one editor of a transport calculation's physics, before and after Describe. Task setup shows that physics read-only and keeps the machine, groups, run cards and Prep (the user, 2026-10-23). handover-procedure.md § 6 still states the older rule (2026-10-11): after Describe, Task setup edits it, as for every kind. *Owner:* web/tabs.md § 4; web/task-setup.md § 5.3; web/handover-procedure.md § 6
- **I1-122 each control's run time** (V4) — On the extension panel, each control would say how long the finished runs it would redo took. The reader it lacked now exists (the engine's wall time from the session log, shown on the Run panel), so only the panel's use is missing. It goes with I1-121. *Owner:* web/tabs.md § 4
- **I2-196 a PySCF vibration compared with its relaxation by engine alone** (V4) — A PySCF vibration on a structure PySCF relaxed at another basis or functional should be told so, as a SIESTA one is. That needs a PySCF deck's level of theory read back. The ledger sent this row to K18/I2-209, which was closed as a duplicate of § 1am step 3 although no reader was built, so it lives here. *Owner:* engines/pyscf.md (the `_optimized.xyz` row); model/parse.md § 5b
- **I2-197 a SIESTA run's net charge and spin moment; PySCF's SCF class, ⟨S²⟩, stability** (V4) — ES10: after a run, read back what the engine actually ran (SIESTA's net charge and spin moment; PySCF's SCF class, ⟨S²⟩ and stability outcome) and show it on the Results tab against what was asked. *Owner:* science/chemistry-correctness.md ES10
- **I2-200 the setup rows' engine-echo column** (V4) — A fourth column on the setup rows: the engine's own echo, for example TranSIESTA's `Number of poles = 42`, beside default, asked and used. The owning chapter no longer names this column, so if it is kept it is written there first. *Owner:* model/parse.md § 5d.3
- **I2-202 a SIESTA vibration record's Host/CPU/GPU rows read "—"** (V4) — On the spectrum page, a SIESTA vibration's summary shows "—" for *CPU / threads* and *GPU*. Those rows read PySCF's keys, and a SIESTA result states none of them. *Owner:* web/spectra.md § 8; engines/vibration.md
- **I2-205 the divergence symptoms, the monitor's warning, the runaway rule** (V4) — The six symptoms become findings in the run record and live warnings from the monitor: a set-up fault, charge not conserved, a negative coupling, potential runaway, stagnation, near the cap. *Owner:* model/parse.md § 5d.6; execution/run-reports.md § 5
- **K26910-8** (V5) — A multi-model `.pdb` upload keeps only the first model and says nothing about the rest. It needs a note saying what was not read. *Owner:* model/structure.md § 2.4
- **K2684-11** (V5) — The sidebar's rows are still `option`s that each hold a menu button, which assistive technology reads poorly. *Owner:* web/ui-contract.md § 4.1; web/projects.md

### Inside — code and tests no one sees change (15)

- **page tests on the page's own DOM** (V1) — 13 `*_js.py` tests still give the module a hand-made `document` (MolView's DOM stand-in among them); move each to `run_node(dom=)` or `served_page`; with them go `page-busy.js`'s `_canPaint` and the findings renderer's plain-text branch (K2694-7), which exist only for the hand-made documents, and `test_results_file_picker_js.py`'s server rows built by hand (F4-R2-F9). No effect a person sees; the chapter states the count. *Owner:* `process/testing.md` § 4
- **the spectra page imports a parser class** (V1) — The spectra web route still uses the parse layer's `FcSweepRecordFileParser` (and `_run_ending.version_of`) directly, where postprocess or the result's reader should be the way in. No effect a person sees. *Owner:* `architecture.md` (layers); `web/spectra.md`
- **public-looking names no standard caller needs** (V1) — Of the reader's candidates, about 14 still have no caller outside their own file: `script_emit` `decl_line`, `USER_ZONES`, `molbuilder_git_sha`, `merge_user_custom`, `validation_report_text`; `transport/compose` `PROVENANCE_SCHEMA`, `CITATION_KINDS`, `record_files`; `siesta/input` `BENCH_ITEMS`, `ORBITALS_PER_ATOM_EST`, `orbital_estimate`; `pyscf/input` `PYSCF_STDOUT_ROLE`, `run_settings_block_names`, `emit_bundle_path`; called only by tests, `bench.result.BenchResult.from_dict` and `template.with_values_set` (V1 10; three tests, `test_refine_raman.py` twice and `test_siesta_vibration_deck.py` l. 276, call `with_values_set` with the config class built by hand, F0a-R2d-7); and, with no caller at all, annotations_fdf's `register_fdf_strategy`, `registered_strategies`, `unregistered_channels`, `select(category=)`, `/api/modify/meta`'s `lattice_error`, `Frame`'s list coercion (K2674-9). The rest of the codebase has not been screened. No effect a person sees. *Owner:* `process/conventions.md`
- **the axis kinds typed by hand** (V1 12b, V2 B6) — 11 modules still type `"isolated"` themselves instead of asking `structure.AXIS_KIND_ISOLATED`, `"periodic"` likewise beside `AXIS_KIND_PERIODIC` (some hits are SIESTA's own phase word, `siesta_grammar.PHASE_PERIODIC`, which stay), and *which axes repeat* is derived in seven places. The words agree today. *Owner:* `model/structure.md`; `model/structure-periodicity.md`
- **private names imported by another module** (V1) — About 38 imports still take a `_` name from another file (e.g. `vibration_frames` ← `vibration._largest_of_geometries`, `transport/deck` ← `siesta.input._restart_group_lines`, `transport/wizard` ← `transiesta._find_electrode_regions`). Each should be made public or moved to its one user. No effect a person sees. *Owner:* `process/conventions.md`
- **`resolved_from` in the trajectory answer** (V1) — The server still sends `resolved_from` and no page, test or chapter reads it; remove the one key. No effect a person sees. *Owner:* `web/web-api.md`
- **PySCF's embedded structure record handled by key outside its owner** (V1) — `pyscf/input.py` still trims the codec's payload by `MAP_KEY`, and `pyscf/script_input.py` still sets `schema_version` aside by hand. Each should ask the structure module. No fault today. *Owner:* `model/structure.md`
- **the transport report's *shares N of M energies* sentence** (V1) — The page still builds the sentence from the record's `shared` counts, beside the server's own wording of the reuse. The record should carry the sentence and the page show it. The words are the same today, so no fault. *Owner:* `engines/transport.md` § 2a.16; `web/results.md`
- **the set check on a large crystal** (V1) — Reading a result still runs the symmetry finder again, trying each of the lattice's operations on its own (2.6 s for a 72-free-atom Au(111) slab, 4.3 s for a 64-atom Si cell). Finding the point operations once and adding the translations would make it a fraction of that. None of the roads has such a cell. *Owner:* `engines/vibration.md` § 4.5
- **K2681-5** (V6) — The page side of the served words in Task setup's stage table (its header, picker, cells and hover) still has no page test. Only the route's payload is tested. *Owner:* web/task-setup.md § 5
- **K2682-8** (V5) — Add slab with its lattice box emptied (it sends nothing and says so) still has no page test. "2.67.12" never shipped. *Owner:* web/tabs.md (slab panel); process/testing.md
- **K26914-4** (V5) — `test_web_files`' fixture still puts files and `spectrum/BDT` straight at the projects root, which no door does. Other tests build tree folders by hand. Each should be made through the road's doors. *Owner:* process/testing.md § 3
- **the suite's sandboxes a killed run leaves** (O-TESTS, `check.md`) — each test process makes `/tmp/molbuilder-suite-*` and removes it at exit, which a killed run skips (`tests/conftest.py` l. 84–85); 186 are in /tmp today. *Owner:* `process/testing.md` § 2b
- **imports against the layer rules** (2.110.2's residue, `check.md`) — `runfiles` and `kind_table` (L1, `architecture.md` § 3) import `runpoints`, which is not in the L1 index, inside three functions (`runfiles.py` l. 1962, `kind_table.py` l. 542, 1207); `parse/dirs/setup.py` (floor 1) imports `script_emit` (floor 3) once, l. 136 (`execution/architecture.md` § 2). Each import moves to where its rule puts it, or the index names the module. *Owner:* `architecture.md` § 3; `execution/architecture.md` § 2
- **K2680-7** (V6) — No test checks the catalogue's `engine_default` values against the engine itself, for example against SIESTA's own fdf log (`# default value`). `TS.dQ buffer` is still written in no test deck. *Owner:* engines/template.md § 5

### Far future — molbuilder on PyPI (4)

*(The person, 2026-12-10: "I want to prepare this project for PYPI…"; 2026-12-18: "leave molbuilder on PyPI as far
future plan. it's not an priority".)* Nothing of it is built.

- **P1 PyPI · a release workflow, `[project.urls]`** (V2) — Nothing done. The outline (the old plan's § 4): two roads to one program — the checkout with `bootstrap`, or `pip install molbuilder` into a conda env, then `molbuilder envs bootstrap`; trusted publishing from a tag; the host env made by the person, not the shim; no `molbuilder-source.pth`; the engine envs stay conda's; `pythonpath=["."]` and its guard kept for the checkout road. *Owner:* ops/installation.md, process/conventions.md
- **P2 PyPI · the package carries `docs/`, `references.bib`, and `repo_root()` for a pip install** (V2) — Nothing done beyond what was already there (`envs/*.txt`, `envs/js/*.json` in package-data). With it, whether `tests/` ships (today it does not: `include = ["molbuilder*"]`, `pyproject.toml` l. 36–37). *Owner:* ops/installation.md
- **P3 PyPI · the env commands a pip install prints** (V2) — Nothing done: hints still print `bash <checkout>/scripts/install-env.sh`. *Owner:* ops/installation.md § 2
- **P4 PyPI · the dependency lists checked against the recipes** (V2) — Nothing done: `pyproject.toml`'s lists are still "a second home" with no guard. *Owner:* ops/env-framework.md

---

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
- **Do not "fix"** the structure API's confirmed non-findings (re-read 2026-10-08): listed in
  [`archive/2026-11-19-plan-consolidation.md`](?doc=archive/2026-11-19-plan-consolidation.md),
  *Confirmed non-findings*.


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

