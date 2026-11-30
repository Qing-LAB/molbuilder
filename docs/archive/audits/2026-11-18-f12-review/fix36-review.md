# F12 fix 36 (SIESTA's Raman step, 2.92.0) — the review

**Verdict: closed with 2.92.0.** R3d2d's third part ([`plans/plan.md`](?doc=plans/plan.md) § 1): SIESTA's Raman step a
choice — the force-constant displacement or a fraction of each mode's zero-point width — stated in the result; one
activity rule for both channels and both engines, its verdict and cut stated by SIESTA's Raman view; PySCF's
polarizability at its own geometry stored and its Raman activities held to an outside check; result schema 18, data
file `@14`, optical file `@6`, Raman view file `@5`.

The lessons: **a build that writes copies beside the owners leaves the review to find them** *(the user, 2026-11-29:
"why keeping them all while you know exactly where they are? you are just piling … over so that you believe your final
defence line is strong and robust enough?")*: round 1 found ten copies the build had written; the lead fixed them at
their owners at once, and every build brief since asks an owner search before anything new and the builder's own diff
read for copies — round 2 and the full-text stage still found facts stated twice, mostly in the chapters, each moved to
one home with pointers. **Every task an e2e test runs goes through the framework** *(the user: "any e2e test should be
designed to use existing framework to run any task, make sure of that")*: the hand-run record and finish steps became a
real `jobset launch`; the exceptions are named in `testing.md`. **A hurried fix is where the next defect comes from**:
round 2's removal of the chart's copy of the band rule made a never-computed lane say *no real strength* on the
default PySCF run; all three readers of the full-text stage found it, and the fix put *not computed* back at the owner
(`ChannelCut.computed`, `band()` null). **A rule's case is measured, not argued**: the science chapter said a share of
the strongest does not move with the step; on one run the band's strength does not move with it either, so the share
stands as a fixed cut there — the case corrected, the stated gap named as what shows a step's effect.

## The user's decisions

- 2026-11-22 (§ 6.11 § 9 item 4): SIESTA's Raman step a choice; each mode's Raman verdict stated by the view.
- 2026-11-29: the fraction — *"½ (Recommended)"*; PySCF's outside check — *"Keep the polarizability (Recommended)"*;
  the verdict — *"Add a floor"*, then *"Keep it: one simple rule (Recommended)"*: a mode is active when its strength is
  above a ten-thousandth of the strongest real mode's, in a channel that holds a band, the widest gap reported, never
  deciding; the 500 Ry CO₂ module — *"Add it to the batch"*; e2e through the framework — *"any e2e test should be
  designed to use existing framework to run any task"*, *"Keep them as named exceptions (Recommended)"*, the monitor's
  shipped-files probe *"Name it an exception (Recommended)"*; each stage's fixes — *"Yes, apply all"*.
- **Mine, said to the user**: with no real mode's strength computed, no verdict and no line (*no real strength*); the
  chart judging no floor of its own, its lanes the door's band answers; the fraction's warning range kept at 0.1–1 (the
  step-sensitive residues measured ~10⁻¹⁷ of the strongest, ~10⁻¹⁵ at 0.1); `raman_step_q`'s own refusal of a fraction
  at or below 0 kept (beside a job the catalogue is absent; it guards a division by zero on a hand-edited deck); a Raman
  view made from the data file naming the data file as its source (`datafiles.md` § 9.4).

## What was built

SIESTA: the two catalogue items and `SiestaConfig`'s; the fc deck's block v7 (`raman.step_rule`,
`zero_point_fraction`); prep's count line (`siesta/vibration_phases.py`); the record step's δQ per mode by the rule and
the imaginary modes named (`spectra/siesta_vibration.py`); `vibration.py` (`RAMAN_STEPS`, `STEP_BEFORE_THE_CHOICE`,
`raman_step_q`, `raman_step_words`, `modes_the_step_could_not_take`); `spectra/optical_data.py` (`@6`,
`RAMAN_STEP_VARS`, `step_attrs`, `step_of`, `DQ_DEFINITION`, `SETTINGS`). The verdict: `spectra/activity.py` rewritten to
the share (`channel_cut`, `ChannelCut` with `relative`, `holds_a_band`, `band`, `computed`; `channel_cuts`;
`cut_words`, `value_words`, `share_words`, `FOUND_WORDS`; `adaptive_cut`, `channel_activity`, `relative_to_strongest`
retired); `spectra/derived.py` (`activity_classes`, `channel_bands`); `spectra/raman.py` (the view's verdicts, cut, band,
step and pushes; `@5`; `step_words_of`; the three forms); `spectra/infrared.py` (one cut, `band`); `spectra/methods.py`
(both steps' sentences, the view's cut); `spectra/results.py` (schema 18, `translated` 17); `spectra/datafile.py` (`@14`,
`POLARIZABILITY_VARS`); PySCF's polarizability (`pyscf/vibration_emitters.py`, `validation/spectra.py`'s 6N+1);
`postprocess.py` (`raman_view`, `infrared_view` through `vibration_frames.result_file_of`); the load route
(`raman_step_words`, `bands`); `core.js` (the Raman table, note, CSV, summary, lanes); `spectrumchart/index.js` (no
floor of its own). Documents: `engines/vibration.md` § 3.1, § 4.2, § 4.6, § 5.3, § 5.11, § 6, § 6.6, § 8, § 9, § 14;
`science/vibrational-optical-response.md` § 3.2b, § 6, § 7, § 9; `model/datafiles.md` § 1, § 2a, § 3a, § 9.2–§ 9.4;
`execution/job-contracts.md` § 6.1; `execution/job-request.md` § 6; `engines/template.md` § 5.3;
`engines/vibration-postprocessing.md`; `engines/vibration-frames.md` § 1; `model/parse.md`; `web/spectra.md`;
`web/spectrumchart.md`; `web/web-api.md`; `process/testing.md`; `architecture.md`. Tests: `tests/spectra/test_activity.py`
rewritten on the measured runs; `test_pyscf_raman_outside_check_e2e.py` and `test_siesta_raman_step_e2e.py` (new); the
rows across the deck, catalogue, mechanics, methods, blueprint, chart and e2e files.

## Round 1 — eight readers (correctness ×2, one-home ×2, notes and tests, pages, science, API): about 45

All fixed: the exported Raman file's push formula under the zero-point rule; an inactive mode's cell rounded to 0.00;
the "gap too high" words calling a residue a band; the verdict counting an imaginary mode as the reference; the gap able
to change no verdict once the share is the floor — the rule made one, its gap information (the user's decision);
PySCF's cost line; `raman_view`'s one form; the older-file rows written by today's writer; tests that could not fail;
the science chapter's curve estimate against the measured one; **ten copies the build wrote** — `STEP_BEFORE_THE_CHOICE`
twice, two share-word tables, the step's unit conversion, the fraction's gate, the reference mode answered twice, the
classes composed twice, the unit words, δQ's definition, `selection.asked` stating the step again — fixed at their
owners.

## Round 2 — eight new readers (correctness ×2, one-home ×2, notes and tests, pages, science, API): about 32

No wrong number or verdict, no code defect. All fixed: the CSV rounding a view's strengths; a strength and the step each
written two ways (served words now); a verdict *inactive* with nothing to judge by (*no real strength*); the chart's copy
of the band rule (removed — the door answers each lane); the "no band" test, the step's attribute and `rel_floor`
written twice; the status line's own words for an imaginary mode; `STEP_VARS` a third meaning; an older-file test
holding today's step; three cheap tests (PySCF's cost line, the zero-point Methods and note, an export's fraction);
`infrared_view` the three forms; the science chapter's case for the share, the 150 Ry pair stated twice, two 500 Ry
runs unnamed, the grid's term; about nineteen chapter lines. Not a defect: a view made from the data file names it.

## The full-text pair and the discipline reader: 1 medium, 1 low-medium, about 18 low

All fixed: **a never-computed channel's lane saying *no real strength*** (round 2's own fix; found by all three); the
Methods sentence not naming an imaginary mode under the zero-point step; the cut asked twice per view and its floor at
five call sites; `share_floor` a constant field; `present_floor`'s unused default; two silent defaults; `found` served
twice; the chart's no-band branch untested; the verdict rule, the schema-17 reading, δQ's definition, the push table,
the measured CO₂ sentences and the `found` words each stated in more than one chapter; notes. Left as is: the fraction's
own refusal beside the job; the warning range.

## The reader of the last fixes: 8 low, all fixed

The post-processing manual reading `cut["found"]` (a copied script's `KeyError`); four notes; the schema-17 readings
stated three times; the filter's comment; the new door missing from two maps and a default hiding a forgotten
argument; the help's repeat; a test that could not fail for what it named (the door now has its own rows); two test
maps.

## The reader of the last eight: 6 low, all fixed

The eight held, the job's bundle included (the Methods sentence built on the job's own python, a call without the
imaginary modes refused). Fixed: the doors index and § 8.1 missing the new door and the step's readers; a test citing
a section that does not state its rule; the tests list missing the new test; the Raman step's help restating the
force-constant displacement's default; a stale docstring; three notes without the no-real-strength case. Then the
fast suite, 7185 passed, and end to end 159 passed in five files, each alone (the PySCF outside check, the vibration's,
SIESTA's vibration, the 500 Ry step, the results' and pages').

## Topic → test

| change | test | fails on the old code |
|---|---|---|
| the step's rule and words | `test_vibration_mechanics.py::test_each_modes_raman_step_is_its_rules_closed_form` | new rows (no `raman_step_q` in 2.91.0) |
| the picked modes the step could not take | `::test_the_modes_the_step_could_not_take_are_the_imaginary_picked_ones` | a mutant naming none, at its assertion |
| the deck block v7, the count line | `test_siesta_vibration_deck.py`, `tests/data/prep_protocol.toml` | 2.91.0's block and line |
| each frame pushed as stated | `test_siesta_vibration_e2e.py::test_half_a_zero_point_width_pushes_each_frame_as_stated` | a mutant taking the force-constant δQ (0.0213 against 0.0336) |
| the verdict rule | `tests/spectra/test_activity.py` | the 500 Ry and imaginary rows on 2.91.0's rule; *no real strength* on round 1's |
| a never-computed lane | `test_blueprint.py::test_a_channel_no_mode_states_has_no_band_answer` | round 2's tree |
| the Methods sentence | `test_methods.py::test_the_runs_raman_sentence_names_the_step_as_taken` | a mutant dropping the modes |
| the page's table, CSV, summary | `test_siesta_raman_step_e2e.py`, `test_siesta_vibration_e2e.py` page nodes | rounded cells and CSV, the round-1 summary |
| the chart's no-band lane | `test_spectrumchart_handle.py::test_a_lane_whose_values_hold_no_band_draws_none_and_says_why` | a chart ignoring its caller's words |
| PySCF's polarizability and outside check | `test_pyscf_raman_outside_check_e2e.py` | new (no polarizability in 2.91.0) |
| PySCF's cost line | `tests/data/the_deck.toml` | 2.91.0 (6 SCFs) |
| older files read | `test_spectrum_results_e2e.py` older-file rows | `translated` adding the step for 17 only |
| `infrared_view`'s forms | `test_vibration_e2e.py` infrared node | 2.91.0 ("Is a directory") |

Untested: the page with no real strength (no real run makes one — pinned at the rule's rows); a SIESTA run with an
imaginary picked mode under the zero-point step (no fixture makes one — the door's rows pin the list).
