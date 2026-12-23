# 2.116.0 review record — a stopped force-constant call continues

Release 2.116.0 (2026-12-23). The person's run on Sol — a gold junction's force constants, 73 SCFs of about 80
minutes against a 72-hour limit — asked: "i need a mechanism to continue this … there is no reason why we cannot
continue a fc calculation from one of the designed movement"; "we should not bump up version or change file/dir
format … the jobset launch for spectrum with correct parser would be smart enough to understand where things stand";
"all position and the fc calculation for each movement of atoms should show up in the result tab and also for the
next optical calculation"; "make sure this is not conflicting with any other continue or --cold start in other
calculations - we want a consistent system/framework". The design went through four review rounds before its code;
the code through the rounds below. Then, by their yes: "add the guard and continue the review".

## The change

1. **The force-constant call continues** (`engines/vibration.md` § 5.11, part 6): launch writes `FC.First` into the
   new run's copy of the deck — the first free atom the runs before it did not finish whole — hands over the
   reference density, and says how far it got; a call that finished no atom, or holds every atom unrecorded, starts
   over with its reason. `siesta_fc.read_fc` reads a stopped `.FC` to its whole atoms; `siesta_vibration.call_parts`
   names the call's runs and the steps each gives; `read_force_constant_run` joins them.
2. **The whole call shown**: `runstatus.point_steps` joins a call's steps across its runs for the watch route and
   `read_steps`, with the sentence saying where they came from (`web/trajectory.md` § 4); the export keeps each run's
   own.
3. **One definition of a run that left nothing to go on from** (`job-system.md` § 5.4): `continuation.left_nothing`,
   for every kind of run, said in one sentence by launch, `status`, prep and Task setup; R-L17's refusal retired.
4. **The reader**: a run killed as it set a step up has that step in progress
   (`engines/optimization-postprocessing.md` § 3).
5. **The guard** (the person's choice): a job whose plan's `resumes` is false where its kind's list now says true —
   a SIESTA vibration prepared before 2.116.0 — is refused at launch, its group prepared again
   (`job-contracts.md` § 6.1b); one door, `calculation.Calculation.older_prep`.

No file format, schema or version of a file changes.

## Code review, round 1

Eight readers: correctness A/B/C, one-home A/B/C, notes-and-tests, pages.

**Lesson.** A call followed back to another run reads that run's files by
the names its own stage gives them; a change that walks to another stage's
folder must ask the stage's names, never the opened file's.

| # | finding (readers) | verdict |
|---|---|---|
| 1 | *Refine Raman* broken: `call_parts` looks for the opened deck's name in the source stage's folder; `_joined` and `point_steps` the opened output's name (cA1, ohA1, cC1, cC2, pages1, nt1) | **fixed** — each run's deck and output named by its own stage (`RunNames(label, where(f).stage).restaged(...)`, `runrecord.run_output`); `CallPart.output`, `PartRead.output`; `_joined` and `point_steps` read them. `tests/test_refine_raman_e2e.py` failed on the tree before the fix (6 errors, `no CO2_02_refine.fdf in …/01_freq/run-0/fc`); passes on 2.115.4 — a guard |
| 2 | `plan_call`'s `seed_from` "its own warm files, from …/relax" for every fc call started from its relaxation (cA2, nt2) | **fixed** — continued only where `point_source` reads *continued from*. No test: no reader of `seed_from` (no road, no test) |
| 3 | launch's line after sending for a run of points that left nothing: "… starts from the beginning … To start it over, launch it again with --cold" (cB1, ohB2) | **fixed** — `_points_walk` sets `_Member.left_nothing`; `note()` offers no `--cold` there. `test_walk_script` pins it (fails on 2.115.4: refused) |
| 4 | "it 01_coarse/run-0 left nothing …" — "it" before the sentence (cB2, ohB2) | **fixed** — `_Member._says`: the sentence first, then "it" and the walk; the plan line and the ledger by `walk_said`. Same test |
| 5 | `parts_said` ends "; the rest this run's" while the opened run has no step yet (pages note) | **fixed** — said only where the run opened gives a step (web-api row's rule) |
| 6 | Task setup's *Continue from* card for a run of one that left nothing (ohB1) | **left as is** — needs a stage launched `--cold` whose job then fails before writing (cB: not a real case); the one-home part fixed: `_launch_again` asks `continuation.left_nothing` instead of its own `continuation_files` try |
| 7 | "start from the beginning" twice in one `status` block, two meanings (ohB3) | **left as is** — both the documents' words; wording only |
| 8 | `fc_step_count` re-spelled in `_parts_of` and `_joined` (ohA2, ohC3) | **fixed** — both ask `fc_step_count` |
| 9 | `FC.Last` read twice in `read_force_constant_run`; `FC.First`/`FC.Last` spelled in messages (ohA3) | **fixed** — the range from the parts; messages through `FC_FIRST`/`FC_LAST` |
| 10 | `rule.coordinates == "structure"` literal (ohA4) | **fixed** — `vibration_phases.FROM_STRUCTURE`, the table's and the reader's |
| 11 | notes untrue: `left_nothing`, `warm_left`, `relaunch_words`, submit comment, `continuation_files`, runfiles `.fdf` writer note (+ project-layout § 5), siesta_vibration USED-BY and `ForceConstantRun`, vibration_phases USED-BY and `__all__`, `taken_from_folder`, `Frame.in_progress`, `SiestaReader._commit`, core.js two comments, runstatus module docstring (ohB4, ohA5, ohC4, nt4, pages2, cB nit, ohC aside) | **fixed** |
| 12 | documents: architecture.md `point_steps(folder)` (ohC2, nt5); runs-of-points `parts_of` row the reader's rule, not the view (ohC1); trajectory.md and web-api "own reference step no frame" (nt3); web-api *(2.116.0)* tag (ohC5); job-system / runs-of-points naming `relaunch_words` for launch's line (ohB4); vibration.md part 13 missing the new tests (nt8) | **fixed** |
| 13 | test C fails on 2.115.4 by `KeyError: 'parts_said'` (nt7) | **fixed** — `body.get("parts_said")`; run-2 and run-3 now fail at the check on 2.115.4; run-0 and the one-run call expect `None` — guards |
| 14 | Task setup's "the force constants, not done, continues from it" (nt6) | **left as is** — the documented verb (`task-setup.md`), the call its subject |
| 15 | `_PART_PARSES` keyed by mtime (ohC aside) | **left as is** — round 3's design decision |
| 16 | `partsSaid` joined with "  " beside `outcome` (ohC aside) | **left as is** — same text shown |
| 17 | `runstatus.py:687` `where(folder).root` beside `run.place.root` (ohC aside) | **fixed** |
| 18 | SIESTA's `OUT_OF_TIME` at iscf=1 leaves a coordinates-only step read finished (cC) | **not a defect of this change** — predates it, untouched |
| 19 | the reader's in-flight rule on a TranSIESTA point during set-up (ohC) | **not a defect** — § 3's rule; unverified, no such output here |

Tally: 19 in = 12 fixed + 0 accepted + 0 later + 5 left as is + 2 not a defect.
(Findings 1 and 3–4 each counted once across readers.)

**For the person's Sol run (cB, checked fine):** prep the freq group again
on 2.116.0 before launching; until then `status` says run-0 left nothing to
go on from (2.115.4's plan lists no warm files for a stage stated relaxed).

## Code review, round 2

Eight new readers: correctness A/B/C, one-home A/B/C, notes-and-tests, pages.

**Lesson.** A run's job code is its prep's, copied into every run it
launches: a launch that asks a run to do what its prep's code cannot read
must have that stage prepared again first — "prep again" is a rule launch
holds, not advice.

| # | finding (readers) | verdict |
|---|---|---|
| 1 | a vibration stage prepared on 2.115.4 with relaxation on, its fc stopped, launched again on 2.116.0 without a prep: launch continues it (`FC.First` written), the run's 2.115.4 bundle refuses the continued deck at the finish after the compute; a stated-relaxed one starts its fc over, `launch it again` the first step offered (cB1) | **the person's decision** — proposed: `Job.an_older_prep` also where the plan's `resumes` is not what its kind's warm-files table says now; launch refuses, `status` says the prep as the group's step (`job-contracts.md` § 6.1b, *Refused at acting*) |
| 2 | which steps each run of a continued call gives decided twice, `_joined` and `_parts_of` (ohA1, ohC1) | **fixed** — `CallPart.gives_steps`, set once in `call_parts`; `_joined` and `_parts_of` read it |
| 3 | `left_nothing`, `warm_left`, `write_deck_line` named in no document; architecture § 3.2 row credits `relaunch` with the left-nothing answer (ohB3, nt1) | **fixed** — architecture § 2.1 floor 4, § 3.2 row; runs-of-points § 3 op. 4, § 6 rows |
| 4 | runs-of-points § 1.2 "warm_left asked by the walk, the words and the record"; the words ask its two parts (ohB2, nt2) | **fixed** — the document row says so |
| 5 | Task setup's column re-asks the ended-and-left-nothing rule beside `relaunch_said` (ohB1) | **fixed** — `continuation.ended_with_nothing`, one rule; `relaunch_said(nothing=)`; two docstrings qualified |
| 6 | `write_deck_line` matches the keyword its own way (ohB4) | **fixed** — `parse.fdf.fdf_key` |
| 7 | notes say "result" where the steps are meant; `PartRead.output` `None` meanings (ohA3, ohC1, nt5) | **fixed** |
| 8 | reader's `cut_short` clause and `finish()` comment after round 1's widening (ohC2) | **fixed** |
| 9 | `point_steps` signature spelled three ways (ohC3) | **fixed** — `point_steps(output, traj)` everywhere |
| 10 | "the rest this run's" written twice as a marker (ohC4) | **fixed** — its own variable |
| 11 | trajectory § 7 "only the growing file is read again" (ohC5, pages note) | **fixed** — "parsed again" |
| 12 | vibration.md § 8.1 file map lacks `call_parts` (ohA2) | **fixed** |
| 13 | `STARTS_AT` not explicit (ohA4) | **fixed** — `FORCE_CONSTANT_START_KEYWORDS` |
| 14 | `FC_FIRST`'s note names `vibration_points` (ohA5) | **fixed** — names `fc_first_line` |
| 15 | `vibration_deck.py:146` literal `FC.First/FC.Last` (ohA5) | **left as is** — a line this change does not touch |
| 16 | `point_taken_from`'s users lack `call_parts` (ohA6, nt5) | **fixed** |
| 17 | runs-of-points cites `vibration_points.continues_at` (ohA7) | **fixed** — `POINTS.continues_at` |
| 18 | `_points_walk` docstring stale (nt3) | **fixed** |
| 19 | `_continues_at` docstring on optical calls (nt4) | **fixed** |
| 20 | `PhaseRule.relaunch` note (nt5) | **fixed** |
| 21 | `_Member` builds the sentence-then-walk twice; `_member_facts` note (ohB5) | **fixed** — `_left_said` |
| 22 | start-over words name the last run of a chain alone (cA1) | **left as is** — a call whose last run finished every atom and stopped before its record: rare, and the person does the same next |
| 23 | a run of points with no continuing point that finished nothing now says the left-nothing sentence (nt Q3) | **not a defect** — design item 5, every kind alike |

Tally: 23 in = 19 fixed + 0 accepted + 0 later + 2 left as is + 1 not a
defect + 1 the person's decision.

Pages, correctness C and A: no findings; old against new on every output of
the e2e trees the same but the intended (the joined call; item 20; one null
field). Item 20 seen by `read_steps`: a stopped run whose one step was being
set up now "holds no step its run finished" (2.115.4: one step, no energy).

## The guard, and the two independent full readers

**The guard** (the person, 2026-12-23: "yes, add the guard and continue the
review"): round 2's finding 1 — a job whose plan's `resumes` is false where
its kind's list now says true (a SIESTA vibration prepared before 2.116.0)
is refused at launch, its group prepared again. One door,
`calculation.Calculation.older_prep`; `job-contracts.md` § 6.1b and
`vibration.md` § 5.11 part 6 step 2. Test design: one case added to
`test_a_launched_stage_an_older_molbuilder_prepared_waits_for_its_prep`
(`vibration-not-continuing`), failing on 2.115.4 at `"launched again warm"
not in said` (launch there refused by naming `--cold`); `_plan_2_109` built
as 2.109.2 wrote it. Fast suite 8072 passed.

**Lesson.** A guard is said wherever its door's answer decides what a
person is told to do next — every step `status` gives and every column
that names the next launch — not only where launch acts.

| # | finding (readers) | verdict |
|---|---|---|
| 1 | `status`'s *finished, with something to pick* step offers a launch the guard refuses (fC1, fD F3) | **fixed** — asks `calc.older_prep`, the prep its step; job-system.md's row. No test: needs a finished SIESTA vibration; the same door and words as the failed step the test pins |
| 2 | Task setup's *Continues from* says an older-prep run "left nothing to go on from" (fC2) | **fixed** — `continues_said` asks `older_prep` first; task-setup.md § 5; the older-prep test pins the column's sentence |
| 3 | `Job.resumes` note "False for a SIESTA force-constant rung" (fD F1) | **fixed** |
| 4 | `continuation.continues_at` beside the declaration; the walk asks it beside `warm_left` (fD F4) | **left as is** — the continuation floor's one way to ask the declaration where no caller holds it (`warm_left`); a second read of a few small files at launch |
| 5 | `left_nothing` names a bool function and a run folder (fD nit) | **fixed** — `_Member.left_nothing_in`, `relaunch_words(left_nothing_in=)` |
| 6 | job-system.md words row cites `warm_left` for the words (fD nit) | **fixed** — "the two parts of `warm_left`" |
| 7 | `runrecord.run_output` users out of date (fD nit) | **fixed** |
| 8 | the older-prep sentences in two homes (fD nit) | **fixed** — `Job.not_continuing_words` beside `older_prep_words` |
| 9 | `Calculation.older_prep`, `ended_with_nothing`, `warm_files_in` named in no document (fD nit) | **fixed** — architecture § 2.1 |

Tally: 9 in = 8 fixed + 0 accepted + 0 later + 1 left as is + 0 not a defect.

Verified by the correctness reader, running old against new on the e2e
trees: the Sol road (refused before the prep; after it, the call goes on at
the right atom, the stopped atom's movements again); `read_steps` joined as
designed; every csv export hash and every spectrum's modes and result hash
identical; no file format, schema or version change.

## The reader of the last fixes, and of the wording

| # | finding | verdict |
|---|---|---|
| 1 | Task setup's group tab and `prep task` with no group do not offer a launched older-prep group's prep | **left as is** — 2.108.1's rule for a launched older prep: its way on is its next step's (`status`, Task setup's next step and column say the prep); launch's refusal names it |
| 2 | job-system.md's finished-with-pick words, vibration.md's raised-weight sentence, task-setup.md § 5's clause do not cover the older prep | **fixed** |
| 3 | four notes name only the 2.101.0 case (`needs_prep`, `_steps`, `older_prep_words`, prep's kept rows) | **fixed** |
| 4 | task-setup.md § 5: the column's sentence names the prep command, not the group's line | **fixed** — wording |
| 5 | job-system.md's finished-with-pick cell: the clause read as replacing *the next step* | **fixed** — wording |

Tally: 5 in = 4 fixed + 1 left as is.

**All rounds**: 56 findings = 43 fixed + 1 accepted (the guard) + 9 left as is + 3 not a defect.

## Checked

The fast suite 8072 passed; end to end, the 23 files the change reaches, each alone — 675 passed; every new test seen
failing on 2.115.4 at its assertion; old against new on every output of the end-to-end trees: the same but the
intended (the joined call; the step stopped in its setup; one field added to the watch answer, null for a file read
alone); every export file and every spectrum identical.
