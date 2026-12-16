# Review record — Raman in steps (plan § 1, `engines/vibration.md` § 5.12), built in 2.110.0

**Lessons.** *One fact, one description; the others point at it* (the person, 2026-12-16: "all those out-of-date
description sounds like they should be provided by one single api? why are they so scattered if they are about one
fact?") — when a refinement relaunched from its own run came to plan again (D6), five places that each restated *when
the plan script runs* — the Results tab's file row, the header of every generated script, the monitor's help, two
code comments, the operations table — went stale at once, and the last reader found three more. The plan script's
description is now its catalogue row alone (`runfiles.row_of`), which the Results tab, the manifest and the script's
own header read; the rest point at `runs-of-points.md` § 1.2. *A summary is for the person, in the person's words*
(the person, 2026-12-16: "stop giving me jargon in summary, explain clearly") — a findings report in internal names
(doors, decision codes, file:line) is no report.

**The request.** The person, 2026-12-06: "qualitative -> coars quantitative -> accurate quantitative steps to fully
update the result"; "the cutoff as the only parameter (or maybe some others if make sense and correct)"; 2026-12-09:
"accept all eight". 2026-12-14: "discipline your design work on Raman, make sure it is based on existing framework and
jobset design, instead of reinventing wheels unnecessarily"; "make sure parser would be updated to provide api and
support for the extended Raman work". 2026-12-15: "discipline your design/coding, do not reinvent wheels, handcrafting
code that are not unified or based on existing framework".

**The person's decisions, in order.** 2026-12-15: the reading side designed on the doors that exist, the gap read as
each optical call is recorded ("go ahead with (a)"); the HOMO–LUMO gap explained in the vibration document; the
notebook question and the carried runs made again at the release's end ("go ahead, notebook question at the end of
the release"); the full review program ("full program, go ahead"). Round 1: D1 the merged column judged once; D2 the
table served only for a merged run; D3 shading on every view's cells; D4 a contract sentence after a failed plan step
(later replaced by D6); D5 a refinement whose walk has not begun reads *queued*. Round 2: D6 a refinement relaunched
before it planned plans again; D7 one cut on the page — the summary line and Methods state the table's; D8 *Cut
lower* follows the merged column's verdicts. Round 3: `postprocess.raman_stages` takes any path in the calculation;
`read_raman_order` reads the stage a path lies in; the plan script's description one source ("go ahead"). The last
reader: the Methods paragraph names each stage's step and width where they differ; the page's note the same way
("go ahead, remake both, page note same way"); the notebook's cell on the gap and the lower cuts ("go ahead, add the
cell").

**Readers.** Round 1: correctness and one home for each of three parts (the reading side; the stage side; the table
and the page), notes and tests, pages. Round 2: new readers of the same parts. Round 3: the full-text pair (the code;
the documents), a discipline reader, a postprocess reader. A reader of the last fixes.

## Round 1 — findings and verdicts

| finding | verdict |
|---|---|
| the table's merged column took each stage's own verdicts | fixed (D1): judged once by the one rule, its own `cut` and `band`, read by the ‡ note and the lane |
| the table composed for any result with a laser | fixed (D2): only for a merged run, by `calculation.at` |
| shading only on the table | fixed (D3): every view's cells, one rule in `web/spectra.md` § 3, the cap 40 % |
| a failed plan step left the run with nothing to plan | fixed (D4): a contract sentence; replaced in round 2 by D6 |
| a refinement whose walk had not begun read *running* | fixed (D5): *queued*, `runpoints.walk_began` |
| the count named the next call while it ran; *no mode picked* before planning | fixed: `count_words`, `recorded_next` the one reader |
| `point planned`'s failure did not end the run | fixed: the run's end |
| a taken-over point whose own step failed read ran | fixed: failed on both sides, one reader |
| a requeued job could plan twice | fixed: the next-point file counts as the walk begun |
| `jobs[].carried`'s dated row read for every older plan | fixed: only a plan run in phases; `carried` optional |
| the description's notes missed the k-points | fixed: `K_MESH_RECORD_KEYS` |
| a stage below a refinement joined it | fixed: `own_job` asked of the members too |
| the optical file's gap not declared added | fixed: `added` at 2.110.0, said missing |
| a missing `.EIG` not said | fixed: said as an unreadable one |
| `raman_stages` reading beside the doors; names; words composed on the page | fixed: rewritten on `rel_to`, `taken_from`, `run_folder_of`, `computed_in`; words served |
| the kind table's `carries` part clashed with the description's | fixed: `carried` |
| the chart's stylesheet inherited the page's tokens | fixed: its own literals |
| `vibration_frames` said *one stage* | accepted: *first stage* (visible) |
| page: Update dropped the table; the fingerprint; server sentences | fixed |
| ~30 document lines | fixed |
| a failed plan step, a queued refinement, a requeued job untested | left as is: no cheap road, said |

## Round 2 — findings and verdicts

| finding | verdict |
|---|---|
| B-1 (D6) a Refine Raman run stopped before its plan step, or whose plan step failed, launched again: fc taken over, nothing planned, the finish alone — "the run reports no mode, so no optical calculation ran", read finished | fixed (the person's yes): a planner taken over from the stage's own run that took it over too and lists no point it planned plans again (`_plans_again`); runs-of-points § 1.2, § 5.12 item 2 — D4's `--from` sentence gone; test `test_refine_raman.py::test_a_refinement_launched_again_before_it_planned_plans_again` (fails before at "runs its finish alone") |
| C-F1/OH-C-1/P-F1 (D7) the summary line and Methods stated the opened run's cut where the marks follow the table's | fixed (the person's yes): `_ramanRouteLabel` and Methods take the table's cut where served, Methods composed after it; tests: the fast load-door test (Methods states the table's cut), the e2e page test |
| C-F3 (D8) *Cut lower* moved modes by each stage's own verdicts | fixed (the person's yes): `cut_estimate(active=)`, the merged column's verdicts; test `test_raman.py::test_a_stage_in_the_table…`; the e2e's moves |
| A-1/N-1/OH-A-2 `next_optical_call` None for a run's own folder | fixed: `place_of(...).where.run_folder`, `points_index_of`; test in `test_raman_order.py` (fails before at run-0) |
| A-2/N-3 the science chapter's "by hand today" | fixed |
| A-3 part 10 without `cut_ev`/`spectra_cut_ev` | fixed |
| A-4 parse.md § 3 without `EigenvaluesResult` | fixed |
| A-5a/OH-A-3 the `.EIG` warning names the file twice | fixed |
| A-5b `spectra_cut_ev` always null on the load | left as is: no page cuts; a script's |
| B-2/N-5 part 6 said a taken-over fc's step stamps nothing | fixed: its outcome anew, its failure its step_error |
| B-3 an older plan's *carried* note said reading by folder | left as is: round 1's intended note |
| C-F2/OH-C-4 the table composed on every load with a laser; D2 decided in the surface | fixed: `raman_stages_of` (floor 6), asked only where the own view answered; `at` inside the try |
| C-F4/OH-C-8 vibration.md 5065, 5070, 4971; spectra.md § 3.3 export paragraph | fixed |
| C-obs a bad laser said per stage | left as is: explicit enough |
| OH-A-1 the equilibrium frame found twice | fixed: `_reference_frame` |
| OH-A-4 `homo_lumo_gap_ev(fermi_ev)` two shapes, one name | fixed: `fermi_by_channel_ev`, parse.md |
| OH-A-5 notes: optical_data docstring, `RamanError` key, `fermi_levels` | fixed |
| OH-A-6 vibration.md 5069 `read_raman_order`; architecture.md 279 | fixed |
| OH-A-remark the channel pairs in two tables | left as is: older than the release |
| OH-B-1 `sweep_stages` from the description where prep recorded `Job.carried` | fixed: a prepared stage's job, else its resolved config; the developer table's row |
| OH-B-2 the weight rule twice | fixed: `selection.call_weight` |
| OH-B-3 "queued" twice in `points_state` | fixed |
| OH-B-4 the monitor's step-failure words thrice | fixed: `_own_step` |
| OH-B-5 vibration_points "no phase is named" | fixed: the note names the one phase |
| OH-B-6 § 6.1b plan row without its condition | fixed |
| OH-B-7 `_walk_script`'s `started` note | fixed |
| OH-B-8/N-6 history words in § 5.12's developer table and item 2 | fixed |
| OH-C-2 pending/failed rows without their words | fixed: `words` (row_words), the page and fingerprint; test in `test_refine_raman.py` (fails before at the words) |
| OH-C-3 the Raman channel judged in two places | fixed: `judged_raman` |
| OH-C-5 the gap on two keys | fixed: `CutEstimate.to_wire`'s `gap_words` |
| OH-C-6 an energy worded in four places | fixed: `energy_words` |
| OH-C-7 each optical file read twice | fixed: the bytes once |
| OH-C-9 notes: export `said`, `_loaded`, USED-BY | fixed |
| OH-C-10 names | fixed |
| P-F2 the fingerprint without a waiting stage's words | fixed |
| P-F3 the shading cited § 3.3 | fixed: § 3 |
| P-F4 `others`' keys | fixed: docstring and web-api row |
| N-2 two round-1 fixes untested | fixed: `test_a_count_says_what_was_taken_over.py`, the last two (seen failing on 2.109.2 by the reader) |
| N-4 `postprocess.vibration` "one stage" | fixed |
| N-7 the optical file's gap missing untested | fixed: a reading-by-key row |
| N-8 the plan script only "exists" | fixed: the deck test's loop (a guard) |
| N-obs spectra.md § 10 "stage and cutoff" | fixed |

## Round 3 — the full-text pair, a discipline reader, a postprocess reader

| finding | verdict |
|---|---|
| FT1-F1/FT2-T4 the plan script's descriptions omit D6 (runfiles row and manifest, runwrap header x2, monitor x2, runs-of-points op. 11) | fixed at the root: the catalogue row the one description (`runfiles.row_of`), the generated header reads it (finish script too), the monitor and the comments point at runs-of-points § 1.2; manifest made again; vibration.md's tree and developer row point at the rule |
| FT1-F2 "`freq`'s shown here in none" | fixed: "`freq` shows no result yet" (wording; untested, named) |
| FT2-T1 the fast load-door test credited with D7 | fixed: the tests paragraph calls it a guard there, the end-to-end the pin |
| FT2-T2 "plan step" for the record step run alone | fixed: "planning"/"the plan script" in vibration.md, runs-of-points § 1.2, two tests and one test's name |
| FT2-T3 history words (Texts the build makes true, "checked against the code at 2.109.2", *(built)*, spectra.md's two release markers) | fixed: removed; spectra.md's markers the person's decisions with their dates |
| FT2-T5 runs-of-points *ran*, `step_error` writers, the walk starts once; run-reports' policy exporters | fixed |
| FT2-T6 prep's count "never the force constants'" | fixed: counted as a launch `--cold` would run them |
| FT2-T7 test labels (deck test no guard; reading-by-key no-phases row a guard) | fixed |
| FT2-T8 the stretches swapped in a docstring | fixed |
| FT2 cheap tests: export sentence; gap read back; D6 step order | fixed: the first two (load-door test; `test_each_frames_homo_lumo_gap_is_read_back_as_written`, fails on 2.109.2 at the writer, the key unknown); the third left as is: the e2e runs the order |
| P1 an equilibrium not finished said as a file with no gap | fixed: its own sentence; a case of the three-cuts test (fails before at the assertion) |
| P2 `next_optical_call`/`read_raman_order` silent on a path not there; `read_raman_order` only in the folder given | fixed: refused as `calculation.at` refuses; the order read in the stage a path lies in, the calculation's own folder refused (the person's yes); `test_raman_order.py` (fails before at the assertion) |
| P3 `postprocess.raman_stages` only the calculation's folder | fixed: `calculation.at` (the person's yes); the load-door test reads it by the result file (fails before at the refusal) |
| P-note `read_optical_data`'s help without the gap | fixed |
| D-1 `energy_words` in raman | fixed: `units.energy_words`, § 3.2 row; the cut refusal's run cutoff in it, the typed cut echoed as typed |
| D-2 the table's cut spliced into the view; table-over-view six times | fixed: `methods.with_raman_view(…, judged=)`, the column chosen once in the load door (`raman_column`) and once on the page (`_ramanColumn`) |
| D-3 `sweep_stages` and the description check ask SIESTA's `carried_phases` | fixed: the kind table's `carried` part (`part_of`), no engine gate |
| D-4 the taken-over-failed rule twice; private `_same_setting` imported | fixed: `runpoints.taken_over_failed`; `sidecar.same_setting` |
| D-5 docs: floor-6 list, file map, `call_weight` | fixed |
| D-6 a plan script beside every after-step call | left as is: the design as decided |
| heads-up: vibration-postprocessing.md 1024, test_raman.py's carried-gap docstring, the notebook's "one stage" | fixed at the release's end, the carried CO₂ made again: the guide's gap sentence (8.37 eV, a `>>>` line added), the test's docstring, the notebook saved with its new output |

## The reader of the last fixes

| finding | verdict |
|---|---|
| 1 three lines still "a planner carried" (run-reports 99, 535; runs-of-points 308) | fixed: each points at § 1.2 |
| 2 the cuts' note "has not finished" for an equilibrium that ran unconverged | fixed: the state in the cells' words, one helper (`raman._state_said`) the view's rows and the cuts share; the test's case says *not ended* |
| 3 § 5.12's tests paragraph without two tests | fixed |
| 4 `row_of` not in job-contracts' table of calls | fixed |
| outside the fixes: the Methods sentence names the opened run's step and width for a column holding a refinement's | fixed (the person's yes): each merged stage's named where they differ, the stage wire's `broaden_ev`/`run_broaden_ev`; `tests/spectra/test_methods.py::test_the_raman_sentence_names_each_stages_width_where_they_differ` (fails with the naming off, at its assertion). The page's ‡ note still names the opened run's width -- said to the person |
| the changelog draft's "as the guide's example passes" | fixed in the draft; the person told the earlier claim was wrong |

## Each change, its test

`engines/vibration.md` § 5.12's tests paragraph is the map: each test, what it pins and where it fails on 2.109.2, the
guards named. The fixes of rounds 3 and 4, each seen failing on the code before it at its assertion:

| change | test |
|---|---|
| the script doors take any path in the calculation, stage or run; a path not there refused | `tests/test_raman_order.py::test_a_launch_again_writes_the_first_pick_beside_its_index`; `tests/test_refine_raman.py::test_the_first_stages_result_is_served_the_table_saying_the_refinement_not_run_yet` (at the refusal) |
| the equilibrium's call not ended said in the cells' word | `tests/spectra/test_raman.py::test_the_three_cuts_say_how_far_a_strength_moves_only_above_the_gap_and_twice_the_laser[the-equilibrium-not-finished]` |
| the Methods paragraph names each stage's step and width | `tests/spectra/test_methods.py::test_the_raman_sentence_names_each_stages_width_where_they_differ` |
| each stage's width served | the load-door test above (a guard on one stage) |
| each frame's gap read back as written | `tests/spectra/test_raman.py::test_each_frames_homo_lumo_gap_is_read_back_as_written` (fails on 2.109.2 at the writer) |
| one description of the plan script; the one-home moves | no answer changed: the fast batch and the deck test; untested, the header's words |
| the apart sentence while the first stage shows no result | untested, a sentence |

## The end-to-end runs

- `tests/test_refine_raman_e2e.py`, 3 passed (real SIESTA CO₂: a refinement takes the force constants over and runs its
  own optical calls; the table from the finest cutoff, the three cuts; the page's load door).
- `tests/test_siesta_vibration_e2e.py`, 36 passed after three expectations were brought to this release: the status
  line's next call and its weight (two), and the strength column's selector excluding the two new columns (the page
  right, the test's selector older than the columns).
- The e2e files whose roads this release touches — the spectrum results, the Raman step, the Raman lane, the no-spectrum sentence, the run summary's labels, PySCF's Raman outside check, Task setup's vibration and prep, the monitor on a live run, the viewers following a real run, the vibration and its mechanics: 242 passed, 2 skipped (PySCF's infrared module not in this env). The no-spectrum sentence's harness brought to the page: the new `_ramanColumn` among the functions it lifts, and the Node helper (`tests/_node_esm.run_node`) handing its program on standard input, a served payload having outgrown one argument's 128 KiB.
- The carried CO₂ and methanol made again (`tools/make_example_runs.py`): every quoted number unchanged, ε₂ identical,
  the CO₂'s gap recorded (8.37 eV); both notebooks run clean, the frames notebook with its new cell.

## Checked

The fast batch, 8014 passed, after the carried runs were made again. Each new check seen
failing on 2.109.2, or for a fix inside the release on the code before it, at its assertion (round 3: the script doors,
the equilibrium not ended, the Methods paragraph's stages; the gap read back fails on 2.109.2 at the writer, the key
unknown).

## Untested, said

A refinement launched `--from` another run or `--cold`; one stopped part-way, its finished points in the table; a
requeued job not planning twice; a junction's gap; an `.EIG` of two spin channels or several k-points; the two columns
and the notes drawn in a browser for a calculation with refinements (the door's answer tested); a stage listed apart.

## Tally

- Round 1: 21 = 19 fixed + 1 accepted + 1 left as is
- Round 2: 42 = 38 fixed + 4 left as is
- Round 3: 21 = 20 fixed + 1 left as is
- The reader of the last fixes: 6 = 6 fixed
- All: 90 = 83 fixed + 1 accepted + 6 left as is
