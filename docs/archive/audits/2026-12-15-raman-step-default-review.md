# Review record — the Raman step's default, and settings by whose they are (plan § 1, the Raman item's first release), built in 2.109.2

**Lessons.** *Read the code path whole and fix the category at its root; a fix or a test dated to a release is a
symptom patch* (the person, 2026-12-15: "fully review the code for a category of problems or the access of such
information of the same category, and the use of api related to such tasks") — the first readers' F1 (stages marked
changed for a default another kind holds) was first patched by widening an exclusion list and dating a test to
2.109.1; the 2.101.0 optical cutoff had been handled the same way. The root: the prepared-with record held every field
of the engine's configuration, not what the stage reads. Read across the category, the same root showed a second
defect nobody had reported (a device-only setting marking the electrodes changed) and a third family of the same
mistake (*did the person set it?* answered by comparing with today's default). *A default is nobody's statement, and a
cited value is the citation's default* — the gate asks the template's record of whose each value is (`source`); the
first form of that fix counted a cited value as stated and every transport prep warned, where the contract already
said "the cited run defaults it and the person may change it" (`engines/transport.md` § 2a.7). *A layer's rule holds
inside a function too* — the template's reader (floor 1) borrowed a row from `spectra.results` (floor 2, travelling in
the job bundles); each family declares its own rows.

**The request** (the person, 2026-12-07, on the Raman step's default): "Change it" — from the force-constant
displacement to half of each mode's zero-point amplitude (the share ½ theirs since 2026-11-29). 2026-12-14: "discipline
your design work on Raman, make sure it is based on existing framework and jobset design, instead of reinventing wheels
unnecessarily"; "make sure parser would be updated to provide api and support for the extended Raman work" (for Raman
in steps, recorded in the plan).

**The person's decisions, in order.** 2026-12-14: the Raman work before R4 and R5 ("maybe we should finish the Raman
work before the milestone review and disciplined review?", then "yes, go ahead"); the default's design on the doors that
exist ("yes, go ahead"); the carried runs made again ("yes, go ahead"); the first readers' findings ("go ahead").
2026-12-15: after the release-dated patch of F1, the category review ("fully review the code …"); its findings — "go
ahead, A and B now, C (a), D to plan"; the readers of the fixes' findings, a cited value a default and the rest ("go
ahead").

**Readers.** The first pair (correctness on the default, the carried runs, the figures and the notebook;
notes-and-tests on the documents and tests); the category review, mine, at the person's order; a correctness reader
and a notes-and-tests reader of its fixes; a reader of the last fixes.

## The first readers — findings and verdicts

| finding | verdict |
|---|---|
| C-F1 every SIESTA optimization and transport stage prepared before this release would read *changed since prepared: raman_step*, a launched one offered a redo from the start | first a release-dated patch (the exclusion list widened, a test dated to 2.109.1), withdrawn on the person's word; fixed at the root by the category review's A |
| C-F2 a SIESTA vibration described before 2.92.0 (no step in its template) would take the half step, unsaid | fixed (the person's choice, C (a)): the template family's dated row, read as the force-constant step, not chosen, said; `job-contracts.md` § 6.1b's row |
| C-F3/N2 `vibration-frames.md`'s A12 row said each push moves its atom δ | fixed: δQ·max\|L_A\|, half its zero-point move under the run's default |
| N1 four `>>>` outputs printed the old carried run's values (the postprocessing guide's push, `moved` and the Raman data file's step; § 6.8's `read_optical_data` step) | fixed: the remade run's outputs |
| N2 prose on the old carried run: part 10's mixed share; "the first list"; the f = 0.1 paragraph (111-fold, from the force-constant step); `web/spectra.md`'s test line | fixed: 3.7·10⁻⁶; "the second list"; re-derived from the carried run's half step (25-fold, 1.40 decades against the share's 1.43, crossing near f ≈ 0.1 at 0.0020 Å, Figure 3-1's); the 500 Ry CO₂ under the force-constant displacement |
| N3 the science sentence treating the half step as the hypothetical one | fixed: reworded, the run's step and the other |
| C note: the methanol moved up to 4.8×10⁻⁷ cm⁻¹, not ~10⁻⁷ | fixed: the changelog quotes 4.8×10⁻⁷ |

## The category review — what a calculation is set to, and whose each value is

| finding | verdict |
|---|---|
| A the prepared-with record held every configuration field, not what the stage reads: a default moved for another kind marks every prepared stage changed (2.101.0's optical cutoff, this release's step); a setting only the transport device reads marks the electrodes changed too | fixed: `values_of` records the catalogue items the stage reads (`select`, `template.reads`), run settings left to the card; `_as_its_kind_reads` and the dated test removed; `job-system.md` *Changed since prepared*; two tests, failing on 2.109.1 |
| B *did the person set it?* answered by comparing with today's default (`check_inactive`, the DM tolerance note, the PySCF pressure note); the deck test's Raman-off row had been adapted to it | fixed: `template.stated_items`, `ResolvedConfig.stated`, `validate(…, stated=)` required; the deck row back to 2.109.1's, a new test of both sides |
| C = C-F2 | above |
| D a default has two homes, the catalogue and the configuration class, kept equal by a test | later: the plan's R4 (the person's choice) |

## The readers of the fixes — findings and verdicts

| finding | verdict |
|---|---|
| R1/N'3 a cited value counted as stated: every transport prep warned on all five rungs that DM.EnergyTolerance 1e-4 goes unused, a value the cited run itself recorded as not chosen | fixed (the person's yes): only the person's values are stated — *you set this*, or written in by hand; a guard test, seen failing with *cited* counted |
| R3 `template` (floor 1) imported `spectra.results` (floor 2, in the job bundles) for the dated row | fixed: the template's own row in `template.py`; `spectra/results.py` byte-equal to 2.109.1 |
| R4b a pin called nobody's, but a benchmark row's one point is the person's | fixed: `NOBODYS_LAYERS` the catalogue's default and the rung's own answer |
| R2/N'1 `science/validation.md`'s § 1 row and its example (now a TypeError), the gate sentence; `script-preparation.md` step 3.3 | fixed |
| N'2 three documents still stated the old rule (`form-schema.md`, `pyscf.md`, `vibration.md`'s HF functional) | fixed: "a value nobody stated says nothing, whatever it holds" |
| R4a/N'4 two docstrings named "the structure" a source | fixed |
| N'5 the `values_of` comment said another rung's setting sits at its default; a 120-character line | fixed (the line's rewrap finished after the last reader) |
| N' untested: the form's live check, the DM note, the pressure at its default | fixed: three tests, each failing on 2.109.1 at its assertion |
| N' the dated row's boundary on other kinds of template untested | left: an older file's boundary, no road; the row's `when` read |
| R the DM note does not ask whether a rung reads the tolerance (the transmission rung) | left as is: unchanged since 2.109.1, outside this release |

## The reader of the last fixes

| finding | verdict |
|---|---|
| L1 a 122-character line still in `prepared_with.py` | fixed (text only) |
| L2 `validate`'s docstring sketched the call without `stated` | fixed (text only) |
| L3 the brief said six new cases fail on 2.109.1; three do, three are guards | not a code defect: the record and the changelog say which pin and which guard |
| L4 a cited value away from its default now goes quiet too | accepted: the consequence of the approved rule, in the changelog row |

## Each change, its test

| change | test | on 2.109.1 |
|---|---|---|
| the default | `test_catalogue_agreement.py`; the deck's default row; prep's two count-line cases (`prep_protocol.toml`) | fail at their assertions |
| what a stage was prepared with | `test_transport_task.py::test_a_setting_only_the_device_reads_changed_after_prep_changes_the_device_alone`; `test_prep_calculation.py::test_what_a_stage_was_prepared_with_leaves_run_settings_to_its_card` | fail |
| who stated it | `test_siesta_vibration_deck.py::test_a_raman_step_with_raman_off_is_said_where_someone_stated_it` (both); `test_web.py::test_preflight_says_a_typed_value_enters_nothing[the-functional-typed]`; `the_deck.toml`'s DM tolerance and pressure stated at their defaults | fail |
| a cited value a default | `test_transport_task.py::test_a_cited_runs_settings_are_its_defaults_and_say_nothing_at_prep` | guard; fails with *cited* counted |
| nobody's value silent | `[left-blank]`; `the_deck.toml`'s DM tolerance nobody chose | guards |
| the template written before 2.92.0 | `test_reading_by_key.py`'s 2.91.0 SIESTA vibration row | fails |

## The end-to-end run

The e2e files whose roads the code touches, each alone, last, on the final tree: `test_siesta_raman_step_e2e.py`,
`test_siesta_vibration_e2e.py`, `test_the_raman_lane_names_its_laser_e2e.py`,
`test_the_run_summary_names_each_held_label_e2e.py`, `test_vibration_frames_notebook_e2e.py`,
`test_every_document_draws_e2e.py`, `test_task_setup_vibration_e2e.py`, `test_spectra_no_spectrum_sentence_e2e.py`,
`test_vibrationview_e2e.py`, `test_transport_keywords_exist_in_the_binary_e2e.py`,
`test_transport_on_a_real_junction_e2e.py`, `test_siesta_relax_run_e2e.py`, `test_task_setup_prep_e2e.py`,
`test_task_setup_cell_types_e2e.py`, `test_spectrum_form_e2e.py`, `test_build_e2e.py`, `test_vibration_e2e.py` — 426
passed, 2 skipped (PySCF's infrared module is not in this env).

## Checked
The fast batch, 7982 passed on the final tree; every `>>>` block of the touched chapters run (two differ on 2.109.1
alike: `web/spectra.md`'s missing `import json`, `vibration.md` § 5.8's line wrapping); the figures redrawn byte-identical;
the notebook's 78 code cells run clean; the carried CO₂'s frequencies identical to every printed digit.

## Untested, said
A stage prepared by 2.109.1 read now (its other keys fall out by `differences`' rule; shown by the first correctness
reader's run; a test would be dated to a release); the stated layers beyond the template — a stage's override, a run
card, a sweep point, a pin — by the readers' runs.

## Tally
Every finding of every reading has one verdict above — fixed, decided by the person, accepted, later, left with its
reason, or not a code defect.
