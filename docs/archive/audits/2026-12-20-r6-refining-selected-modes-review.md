# 2.115.0 review record — refining selected modes, live (the run, the command line, a script)

Release 2.115.0 (2026-12-20). The person (2026-12-19): the weights a person gives the modes choose, live, which of a
stage's optical calls run and when — "the weight is assigned to a mode by the user, and if this is an unfinished mode
in the current running, it will participate in the next round of weight-based selection"; and, of a planned call's
folder, "why the program files, if identical, not able to share across calculation folder? isn't it just the data that
is different?". The contract: `execution/runs-of-points.md` § 1.2, *The kind's pick* and *What a planned point's folder
holds*; `engines/vibration.md` § 5.12, part 0.

## The change

1. **The kind's pick** in the run-of-points framework: a kind whose kind-table `steps` name `pick` picks its
   container's planned points; prep writes a pick script beside every run script; the walk runs it in the container
   before each point, runs the point `next-point` names, ends when it names none — no name order, no fallback — then
   the run's end in the container, once. The index's `picked`, `turn`, `left_out` and `pick_ended`; *left out* a run's
   state word everywhere; a launch again's dry pick; the next step *launch it again* on a finished run with something
   to pick; `jobset status <stage>` each call's weight and place.
2. **What a planned point's folder holds**: its own files alone; the programs the container's one copy, named once
   through `_mb_programs`.
3. **The vibration**: every mode's optical calls planned; the stage's `raman-order` weights (0 off, 1 on, above 1
   ahead; a mode with no line by *Raman for*) read before every call; the calls of modes off *left out*; a run with
   none on, route none; Methods names the modes left out; `postprocess.raman_queue`.
4. The documents on the release's texts list; the catalogue helps; the generated manifest; the project profile.

## Review

Round 1 (correctness A and B, one-home A and B, notes and tests, pages) → fixes → round 2 with six new readers → two
new independent readers of every touched module and section whole (correctness, with the `postprocess` reading; the
discipline reader) → a reader of the last fixes; then, at the person's word, a consolidation of the core documents
(an audit, its edits, two readers of them). Every changed fast test seen failing on 2.114.2 at its assertion or a new
door (`tests.md` of round 2); the whole fast suite 8060 passed; every real-SIESTA file passed, each alone.

**Lessons, in the person's words:**
- "you need to check if all tests relevant to this need to be redesigned, don't just patch and make tests passing.
  contracts have changed and therefore tests need to be reevaluated as whole" — the tests were mapped to the new
  contract and redesigned as a whole; two real-run expectations still carried the old shape until the real runs.
- "Quiet, file says why" — a mode off is a choice, never a problem to note: the export names no left-out call.
- A row of another shape mixed into a shape every surface reads (the calls to come in a stage's points) broke the
  Results tab: kept apart, in a field of its own.
- "did you make sure the project-profile.md which the plugin/agent review uses is aligned with contracts/document and
  kept up to date?" — the profile is now checked at every release.

### Round 1 — six readers

| finding | verdict |
|---|---|
| the count after a run ends never named the next call (correctness A and B) | fixed — the count picks by turn alone; `close` clears the turns |
| the run door's *not run* reason for every kind (correctness A, one-home A) | fixed — the index's reason only where the pick failed |
| a left-out row on the ladder with no reason (pages) | fixed — `point_rows` carries the kind's reason |
| a floor-4 declaration importing floor 6 (correctness B, one-home B) | fixed — `materialize.newest_on_label` and the result's reader |
| the optical layout built twice (one-home B) | fixed — `vibration_phases.optical_calls` |
| the next-point file's name in two homes (one-home A) | fixed — `Container.next` removed (the person's decision B) |
| `pick_ended` written by hand (one-home A) | fixed — `runpoints.pick_empty` |
| the queue applied to rows three times; `coming` unnamed (one-home A) | fixed — `with_queue`, `COMING` |
| `_picks_here` / `_nothing_to_pick` repeating `step_alone` / `_all_done` (one-home A) | fixed — `_prepared_script`, `_all_done(nothing=)` |
| `OPTICAL_STATES` a hand copy (one-home B) | fixed — derived from `ENDED_WORDS` |
| `raman_queue` copying `read_raman_order`'s stage rule (one-home B) | fixed — `_stage_folder` |
| a mode with one side left out given two answers (one-home B) | fixed — the person's decision A: it reads *left out*; `modes_computed` the modes no side of which is left out |
| `runstatus`'s `to_pick` list beside the step state (one-home A) | left as is — `stands` is read only for transport |
| while the run goes, an imaginary mode at 0 named as stepped (correctness B) | left as is — the finish corrects it; nothing breaks |
| the *Raman for*, `raman_refine` and `raman_step` helps teaching the old rule (one-home B, notes) | fixed |
| texts naming removed doors or the old rule: vibration.md, runs-of-points § 7, project-layout § 1.6.5, web/results.md, web/trajectory.md, the catalogue rows, the notes (all readers) | fixed |
| the ordered-run e2e expecting an order the contract forbids; "each picked mode" and "—" cells (notes) | fixed |
| a test claiming rule 7 without checking it; a count test's expectation against the document; a stand-in unnamed (notes) | fixed |
| the § 5.12 Tests paragraph describing deleted tests (notes) | fixed — rewritten for the redesigned tests |

### Round 2 — six new readers

37 rows: 35 fixed, 1 accepted, 1 left as is. The ones that changed an answer:

| finding | verdict |
|---|---|
| a Refine Raman stage prepared, not launched: Results tab and Task setup answer 500 (pages, one-home A) | fixed — `StageStatus.to_come` of its own; an e2e opens the ladder on it |
| `jobset export` notes each left-out call like a run that died (correctness B) | accepted — the person's decision: the steps file says *left out -- its mode is off*, no note |
| the page says "the Methods paragraph says why", and Methods did not (pages) | fixed — Methods: *every mode's weight was 0* |
| Methods' left-out list spelled beside `modes_words` (one-home B) | fixed — "Modes 1 and 2 were left out" |
| `Rung.planned_at` a second answer to which point is a container's (one-home A) | fixed — prep asks the declaration's `containers` |
| `raman_queue` crashing on a stage no longer described (correctness B) | fixed — refused by name |
| the leftover walk glob; the failed pick's "see …"; `COMING` spelled as a literal (correctness A, one-home A) | fixed |
| the H2 e2e expecting CO2's sentence; a failed-pick test's expectation an artefact (notes) | fixed |
| rule 6 (the run's end once), the pace, the job-side failed pick, decision A's one-sided case, the path refusals untested (notes) | fixed — tests added |
| the step-to-script mapping written three times in `runwrap` (one-home A) | left as is — an existing pattern |
| texts: the catalogue rows and helps, runs-of-points § 2.3 / § 4.5 / § 6 / rule 8, vibration.md parts 8 and 9, datafiles § 9.3 / 9.4, the notes saying "picked" | fixed |

### The final read — two independent readers

14 rows: 11 fixed, 1 left as is, 2 not a defect. Fixed: run-reports naming every sender of `finish`; § 2.3 and § 5 of
runs-of-points on what this machine reads; about ten lines describing the old walk; two stale `TRAVELS_WITH` entries;
the stage folder built by hand; *Raman for*'s keys in two places; the run door's index read twice; "not launched yet"
decided two ways; the texts list; "today". Left as is: an export of a run with no mode on omits the optical data file
(no optical calculation ran; nothing breaks).

### The last fixes, and the consolidation

A reader of the last fixes: the "not launched yet" fix had made an unreadable launch record fail the whole status —
fixed (asked only of a run that reads pending); two text slips fixed. The core-documents audit (6 redundant, 10
obsolete, 9 inconsistent passages) carried out as copies turned into pointers, design-phase and "as today" text
removed, *left out* added where missing, links corrected; its first reader found the next step's *summarize waits*
lost and the finished 2.115.0 work list kept — both fixed, with six low ones; its second reader confirmed them and two
leftovers, fixed.

### The real runs

`test_siesta_vibration_e2e.py`: 36 passed, 1 failed — the page test compared served numbers for modes left out (its
expectation, fixed, then passed alone) — and 1 error: the project profile edited during the batch tripped the suite's
working-tree guard (mine; the memory now says so). `test_refine_raman_e2e.py`: 5 passed, 1 failed — the new test's
`jobset status` outside its projects root (fixed, then passed alone). `test_spectra_no_spectrum_sentence_e2e.py`:
passed.

The shipped CO2 and methanol example runs and both example notebooks were made again on 2.115.0 (`tools/make_example_runs.py`), every notebook cell run with no error.
