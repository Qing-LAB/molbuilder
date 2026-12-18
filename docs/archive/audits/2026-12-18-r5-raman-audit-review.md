# 2.111.4 review record — Raman: a record of where it stands, and the Raman code audited for leftovers

Release 2.111.4 (2026-12-18). The person, after a status report on Raman: "put this discussion into a Raman-specific
document so we can keep track of it … some of these statements are reasonable but some may not be right or
overstated" and "differentiate" the validation runs from the implementation; then "did you discipline the work on
2.110.0 … any historical residue/obsolete cleanup checked?"; then "go, clean up jargon and enrich with
example/context".

**Lessons.** 2.110.0 had three review rounds and a discipline reader, but no sweep for what the work left obsolete, and
a duplication its round 2 found and left as older than the release never reached the plan — the plan's rule (*every
open item lives here*) was broken by a verdict *left as is* with no plan row. A finding left as is goes to the plan
with its reason, or it is lost. And a status report must mark what was measured and what was estimated: the report
called the cutoffs' times measured, where only one was.

## The record

`docs/engines/raman.md`: Raman in plain words (CO₂ the example), what is built, *Raman in steps* worked through on
the junction's costs, how each reader meets a calculation's stages, sixteen claims marked by their basis and as
needing investigation, the open implementation work, the validation runs set apart, a glossary. Its open items in the
plan, said once: *Raman across stages, outside the page* (the person's word) and *Raman's claims to investigate*.

## The audit — two readers (Python; the page): 13 findings

| # | finding | verdict |
|---|---|---|
| P1 | the finish by hand (`siesta_vibration._finished`) read the force constants without a refinement's own `vibration` block, which only `_force_constants` applied: on a refinement, the result named the first stage and its Raman picks | fixed — one reading, `_run_read`, both ask; an e2e test |
| P2 | the spin channels in two tables (`runfiles.TBT_SPIN_CHANNELS`, `siesta_grammar.CHANNELS_BY_SPIN_COMPONENTS`) and a third spelling in `tbt_channels` — 2.110.0's "channel pairs in two tables" | fixed — derived from `runfiles`, its owner |
| P3 | `vibration_record` wrote `relaxation` and `relaxation_stage` `null` into every deck; nothing read them | fixed — removed, the block's sample and table, the reader's docstring; the shipped example runs made again |
| P4 | a block without `raman` or `masses_amu` raised a bare `KeyError`; two refusals said *re-prep the stage* where § 5.11 says *prepare the stage again* | fixed — refused by name in the force constants' reader (`VIBRATION_RECORD_ASKED`), the chapter's words; a test |
| P5 | § 5.11 part 3 listed the record step's work with the result first; the code writes it last, and the list missed the optical data file | fixed — the list in the code's order |
| G1 | where the merged table is shown, five page places named the opened run's width and step for every stage: the CSV's Raman column names, the § note, the run summary, the bar, the chart Export's `chosen` | fixed (the person's yes to the rule) — the table served with `alike` and `each` from one comparison (`raman_stages.said_alike`, which the Methods paragraph's `_each_stage` shares), the page's one read `_ramanAlike`; the CSV's `raman_from_broaden_ev`; `web/spectra.md` § 3.3's table; an e2e test |
| G2 | parameters no caller passes: `_ramanViewWords`'s `laser`, the `r` of `_ramanOf`, `_ramanStaticOf`, `_ramanStateOf`, `_irOf`, `_chargeMovedOf` | fixed — removed |
| G3 | guards for values the server always sends (`raman_step_words`, `judged.cut`) | fixed — in the summary line rewritten for G1 |
| G4 | the running line worded the SIESTA Raman route itself | fixed — the served `raman_route_words`; PySCF's kept, its route recorded only at its end |
| G5 | the load route asked the optical-route refusal before the view asked it again | fixed — the view's door alone; the refusal names the file first |
| G6 | a comment on the wrong function, outdated | fixed — on `_renderStrengths`, saying it redraws for both views |
| G7 | four column names in the template the script always overwrites | fixed — emptied |
| G8 | chart comments naming "the plan's spectral density" and a "mirror plot" | fixed |

Left out by the page reader, with reasons: the hover's rounding of a small strength (a design question, not a defect
against a rule); two colour values the stylesheet repeats (tying them would build the page's choice into the module).

Tally: 13 = 13 fixed.

## Tests

| change | its test — where it fails on 2.111.3 |
|---|---|
| P1 | `tests/test_refine_raman_e2e.py::test_a_refinement_finished_by_hand_states_what_its_own_finish_states` |
| P4 | `tests/spectra/test_raman.py::test_a_deck_whose_vibration_block_lacks_its_raman_is_refused_by_name` |
| G1 | `tests/test_refine_raman_e2e.py::test_the_page_names_each_stages_width_where_the_stages_differ` (the refinement given its own Optical resolution, 0.054 eV) |
| P2, P3, P5, G2–G8 | no answer changes (P2 the same table, compared; P3 keys nothing read); untested, named |

## Checked

The fast batch, 8021 passed. The e2e files these touch, once: `test_refine_raman_e2e.py` (its refinement given its own
Optical resolution), `test_siesta_vibration_e2e.py`, `test_spectrum_results_e2e.py`,
`test_vibration_frames_notebook_e2e.py` — 164 passed. The shipped example runs and both notebooks made again on
2.111.4 (`tools/make_example_runs.py`): the CO₂'s decks without the two keys.

Seen failing on 2.111.3: P4's test, at its `pytest.raises` — no refusal; the reader goes on to the output. P1's and G1's
two e2e tests were not run on 2.111.3: each needs the real refinement made again on the old code; that they fail there
is read from the code (2.111.3's `_finished` reads the deck's block; its `_ramanCsvWords` takes no table and names the
opened run's width) — said, not seen.

Not run: a reader of these fixes — the person's choice ("Commit now"), the benchmark's queue the more urgent work, 2026-12-18.

