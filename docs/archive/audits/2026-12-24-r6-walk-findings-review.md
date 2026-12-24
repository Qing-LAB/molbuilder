# 2.116.1 review record — the proof walk's five findings, fixed at their roots

Release 2.116.1 (2026-12-24). The finish line's proof walk (2026-12-23, on 2.116.0) found five problems: *No
structure loaded.* left on the Init card after a build; the SMILES build's *No vacuum set …* left after a vacuum was
applied; the ruler left on after the Cell tab, nothing saying so; the stacked Raman and infrared axis titles running
past their panels; `/favicon.ico` answered 404. The person: "i want a framework level clean up and fix of these
detected problems - do not just patch and think this is fixed. if the sympton is due to a framework overlook or a
handcrafted code/design or design that should have been unified by api or config but left loose, you should address
that issue instead of just make one appearance of the problem disappear". Their choices: the op line says what the op
did; a build's findings go at the first change, as *Restored …* does; *Restored …* in one wording. The design went
through four review rounds and a reader of its last fixes before its code; the code through the rounds below.

## The change

1. **Two lines, one job each** (`web/tabs.md` § 2): the header names what the canvas holds, *no structure loaded*
   while it holds no atoms (`NO_STRUCTURE_WORDS`); the Init line says what an action did, composed once
   (`structure-card.js` `landedWords`: *Loaded …*, *Added …*, *Restored …*); the op line what the op did
   (`viewer.js` `_opSaid`).
2. **The structure's conditions are the viewer's** (`web/molview.md` § 6.8; `science/validation.md` R2a;
   `web/web-api.md` § 1): the structure check's rows marked `condition: true` where the answer is composed
   (`_shared.ok_structure_response`, `periodicity_gate.validate_periodicity`); an action's line on the editable
   viewer's structure drops them through one function (`validationFindings.withoutConditions`) — the build panels,
   Load, Save, the editable viewer's Export → Data; a build's findings and *Restored …* retired by the page's one
   watch (`structurePage.retireAtNextChange`); a label write keeps the conditions.
3. **The ruler says it is on, in the viewer** (`web/molview.md` § 11.6): the Cell and Transform tabs turn it on
   through the op strip's one hook, by click or key; the readout heads its lines with *Measuring is on …*;
   `requestPicking` and the page notifications removed.
4. **Axis titles fitted to their panels** (`web/spectrumchart.md` § 6.2; `web/results.md` § 2.5): measured in the
   font drawn, broken at spaces, a parenthesised unit kept whole, the margin widened — in `lib/plot-box.js` and the
   spectrum chart's seal, whose one measured breaker also serves a lane's reason.
5. **The app's icon** (`web/ui-contract.md` § 1): `lib/icon.svg`, declared in the shell's head.

No file format, schema or version of a file changes; the web answers' structure-check rows gain one field.

## Code review, round 1

Eight readers: correctness A/B/C, one-home A/B/C, notes-and-tests, pages.

**Lesson.** A tab that turns something on when reached does it through the strip's one change hook, which a key
reaches too — never a click listener on one of its buttons.

| # | finding (readers) | verdict |
|---|---|---|
| 1 | icon.svg comment holds `--`: not well-formed XML, no browser draws it (cC1) | fixed — comment reworded; parses (minidom) |
| 2 | Cell tab turns the ruler on by a click-only listener, Transform by the strip's change hook: keys to Cell leave it off (ohB1) | fixed — both through the op strip's one hook (`viewer.js` `_rulerForPicks`), the listener removed; test_the_cell_tab_reached_by_key_turns_the_ruler_on_and_the_viewer_says_so (fails on 2.116.0 at "Measuring is on" visible; also fails on the tree with that one fix taken out, at *Measuring is on* visible) |
| 3 | label write lists its record receipt after the kept conditions; § 6.8 receipts first (cB1) | fixed — receipt first |
| 4 | a plot box redrawn while hidden keeps one-line titles when shown at its old size (cC2) | fixed — the watch forgets the size while hidden; UNTESTED: Update never redraws the thermochemistry charts (onViewUpdate), each file open remounts the page, so a hidden redraw comes only from a live run's poll (spectra) or a point picked (transport, whose titles fit one line in its fixed 340 px box); no browser test follows a live vibration -- the axis test's hidden half, which never redrew, removed |
| 5 | SMILES panel tests' expectation from the server's mark: pass on 2.116.0 (nt1) | fixed — literal `[]` (methane, ethanol find nothing of their own); fail on 2.116.0 at the drawn assertion |
| 6 | save test fails on 2.116.0 only at its precondition (nt2) | fixed — line exactly *Saved <stem>.xyz.*, tone none; then the answer's `cell.atoms_outside`; fails on 2.116.0 at the line |
| 7 | label test's water states a vacuum: only the H/heavy row (nt3) | fixed — a water stating neither cell nor vacuum added to the pairs; both halves kept; fails on 2.116.0 |
| 8 | § 13.3 row names a tab walk no test makes (nt4) | fixed — the new keyboard test walks it; the row aligned (key, then another tab) |
| 9 | tombstone molview.md "its [data-error] colour … gone" (ohB4, ohA6, nt5) | fixed |
| 10 | ui.js note "clears the set on any change to the structure" (ohB5, nt6) | fixed — the lifetime rule's words |
| 11 | getNotices row's key list (ohA4, nt7) | not a defect — `getNotices()` hands out exactly `{severity, message, about}` (model.js:884) |
| 12 | web-api "an unusual hydrogen count" (ohA5) | fixed — points at molview § 6.8 |
| 13 | R2a repeats reasons owned elsewhere (ohA7) | fixed — pointers to projects.md, molview § 6.8, handover § 2.1 |
| 14 | ui-contract / demo page "include no shell" (ohC1) | fixed — "do not include that partial" |
| 15 | build.py api_periodicity docstring (cA1); mutation-bar upload comment (cA2) | fixed |
| 16 | landedWords docstring "every page" (ohA3) | fixed — the Init line and the structure card |
| 17 | panel-deps unreachable fallback (ohA1) | fixed — the findings module checked with the other slots; the SMILES harness loads the page's findings publisher (`validation-findings-global.js`) as the page does |
| 18 | "title, else formula" twice in viewer.js (ohA2) | fixed — one reader `_named()` |
| 19 | Export say() lists the severity kinds (ohB3) | fixed — className set whole |
| 20 | say(…, false) leftover (ohB6, cB, pages1); local `outcome` shadows the import (ohB6) | fixed |
| 21 | plot-box `_titles` name, positional pair (ohC2) | fixed — `_layoutKeepingTitles`, `{asked, drawn}` |
| 22 | read-only Export sentence has no closing period (cB obs) | fixed — "." after the path or files |
| 23 | badge height restated in CSS, mount order unstated (ohB2) | left as is — works; restructuring the overlays is more than the case needs; the order noted at `mountControls` |
| 24 | model.js reads `condition === true` itself (ohA cross) | left as is — the model takes no findings dependency; it reads the wire row's field as it reads the others |
| 25 | possible one-frame flash of the one-line title on redraw (ohC aside) | left as is — unverified, one frame |
| 26 | "— 1 atom." where it read "— 1 atoms." (ohA8, cA3) | accepted — visible, for the changelog (said to the person) |
| 27 | Restored on the Molbuilder tab untested (nt gap b) | fixed — test_the_edit_survives_a_page_reload extended; fails on 2.116.0 |
| 28 | receipts and seam unmarked untested (nt gap a) | fixed — test_seam line; fails on 2.116.0 |
| 29 | parenthesised group kept whole untested (nt gap c) | fixed — in the axis test's `_titles_out` |
| 30 | plot-box title fitting untested (nt gap d) | fixed — after the reader of the last fixes (its row 1): the Load card's third lane title ran past its lane on 2.116.0; test_the_run_panel_says_when_the_job_started_and_draws_its_load asks each title fits, failing on 2.116.0 at it; the thermochemistry check, a guard (its pair fits at 1400×700 on 2.116.0, probed), removed |
| 31 | test_the_raman_lane_names_its_laser_e2e reads the lane reason's exact text (nt run) | not a defect — the test is unchanged and passes, its prompt one line at its window |

Tally: 31 in = 25 fixed + 1 accepted + 0 later + 3 left as is + 2 not a defect.

## Code review, round 2

Eight new readers: correctness A/B/C, one-home A/B/C, notes-and-tests, pages. No defect in the code.

**Lesson.** A test that claims a fix is seen failing without it: a step that never reaches the code — Update never
redraws the thermochemistry charts — proves nothing, and a check that passes on the old code guards, never pins.

| # | finding (readers) | verdict |
|---|---|---|
| 1 | cell door docstring lists the answer's order, wrong for a slab (ohA2-1, cA) | fixed — points at web-api.md's /api/structure/periodicity row |
| 2 | build panel's `deps.findings` guard and "or the renderer is missing" unreachable after round 1's slot check (ohA2-2) | fixed — removed |
| 3 | R2a "each with its reason there": hand-over § 2.1 gave none (ohA2-3) | fixed — § 2.1 says why, in the contract's words (the panel shows what the engine hears beside the tab's live check) |
| 4 | the ruler-on fact noted three times in code; ui.js restating the lifetime rule (ohB2-1) | fixed — one note at `_rulerForPicks`, a pointer in periodicity.js (§ 11.6 holds every fact, the 2026-08-31 decision dated), the second viewer.js note cut, ui.js points at § 6.8 |
| 5 | molview.md § 6.9 "cleared by the next one" (nt2-5) | fixed — "last as § 6.8's lifetime rule says" |
| 6 | test_molbuilder_e2e.py header "readout not here" untrue (nt2-7) | fixed |
| 7 | Export → Data line changes in every viewer: period, two-space join, a save that stood in the warn colour (ohB2-2, cB) | accepted — visible, per molview.md § 6.8 (this release's contract); changelog |
| 8 | save test cannot see a line dropping what the server said (nt2-1) | fixed — split: the box's condition left to the viewer; and a pair carrying its run's record (`conftest.recorded_pair`, moved from test_molview_model.py), its line the outcome then each non-condition notice verbatim, its tone; conditions by the documents' ids |
| 9 | thermochemistry half of the axis test claims coverage it lacks (nt2-2) | fixed — after the full readers (fC1: only the hidden-tab half had gone before round 2); the plot-box title fitting asked through the Load card after the reader of the last fixes (its row 1) |
| 10 | build-findings test's expectation from the server's marks (nt2-3) | fixed — by `where`; and the finding still drawn after a tab opens, before the canvas changes |
| 11 | Restored name read off the header (nt2-4) | fixed — from the pair's title (codec) |
| 12 | § 13.3 row vs key test (nt2-6) | fixed — after the Atom tab, the line and no Clear before a pick |
| 13 | bare assertions: header, key test, build test | fixed — messages state the rule |
| 14 | older-pair builder copied in two tests (nt2-8) | fixed — `support.road.pair_of_version`, both use it |
| 15 | editable Export → Data drops conditions untested (nt2) | fixed — test_the_export_line_leaves_the_conditions_to_the_viewer |
| 16 | empty canvas put back not announced untested (nt2) | fixed — test_an_empty_canvas_put_back_says_nothing (a SMILES build, Clear, reload: no sidebar file to seed) |
| 17 | record row 31 wrong (nt2-9) | fixed in the record — the Raman lane test is unchanged and passes, its prompt one line at its window |
| 18 | test design's reason for no title-resend test untrue (nt2) | record — no test owed (cannot fail on 2.116.0) |
| 19 | axis helper omits the too-long-word exception (nt2) | left as is — passes by ~3 px with this env's fixed fonts |
| 20 | plot-box one pass vs seal re-run (pages obs) | not a defect — a y title's lines widen the left margin, not the panel's height |
| 21 | breaker drops an unclosed "(" (ohC, cC, pages) | not a finding — no real title or reason has one |

Tally: 21 in = 16 fixed + 1 accepted + 0 later + 1 left as is + 3 not a defect.

## The two independent full readers

Correctness and discipline, each reading every touched module and document section whole. Old against new across
load, the cell door, translate, put-back, save, upload and a path load: the only difference `condition: true` on the
box's and the geometry's rows.

**Lesson.** A verdict is written after its fix is in the tree, never before.

| # | finding (readers) | verdict |
|---|---|---|
| 1 | the thermochemistry half of the axis test still there, round 2's verdict unapplied (fC1) | fixed — removed with its docstring sentence; the docstring says why the other charts are not asked |
| 2 | cell door docstring points at web-api § 1; the order row is § 5 (fD1, fC2) | fixed |
| 3 | changelog row "an unusual hydrogen count" (fD2) | fixed — "the H/heavy ratio for reference" |
| 4 | callers' own `automargin: true` on y-axes beside the door's default (fD3) | left as is — predates, for tick labels; the door keeps a caller's word by design; bench-summary's comment untouched by this release |
| 5 | `pair_of_version` beside test_reading_by_key's `_pair_of` and its table (fD4) | fixed — one rule, `support.road.as_version_wrote` with `PAIR_KEYS_SINCE`, used by `pair_of_version` and `_pair_of` |

Tally: 5 in = 4 fixed + 0 accepted + 0 later + 1 left as is + 0 not a defect (one finding from both readers).

## The readers of the last fixes

Two readers of the fixes after the full readers, one after the other, the files they touch read whole.

**Lesson.** A rule two chart doors follow is asked at each door a real run draws: the walk saw the spectrum chart's
titles run past their lanes, and the Load card's third title did the same through the other door.

| # | finding | verdict |
|---|---|---|
| 1 | the Load card's third lane title, *seconds per SCF iteration*, ran past its lane on 2.116.0, though a real-run test draws that chart; the axis test's docstring says no other chart's title was longer | fixed — the title measures moved to `support.pages` (`axis_titles_fitted`, `titles_out`); test_the_run_panel_says_when_the_job_started_and_draws_its_load asks each title fits its lane, failing on 2.116.0 at it (154 px of text on a 133 px lane); the docstring points there; round 1's row 30 and round 2's row 9 corrected |
| 2 | round 1's row 31 claims a change to a test never made, and round 2's row 17 says the record was corrected | fixed — row 31 *not a defect*, round 1's tally |
| 3 | round 1's row 2 points *see below* at a passage of the brief | fixed — said in the row |
| 4 | the profile's condition entry leaves out the Results tab's trajectory line and names the hand-over's call wrong | fixed — the trajectory line (`outcome`) added, the hand-over's `toneOf` |
| 5 | the plan's first item says the walk done and also left | fixed — what is left: the person's word on the finish line |

Tally: 5 in = 5 fixed + 0 accepted + 0 later + 0 left as is + 0 not a defect.

The second reader found no defect: every claim of these fixes held against the code and the runs (the Load card test
passes on the tree and fails on 2.116.0 at its title check; the Raman lane test passes unchanged).

| # | finding | verdict |
|---|---|---|
| 1 | the archive index line and this section's opening still say one reader of the last fixes | fixed — two |
| 2 | `web/results.md` § 10's row for the Load card test does not name its title check | fixed — named |
| 3 | round 1's row 29 names the helper by its name then, `_titles_out` | left as is — the row is that round's record; the move is in row 1 above |

Tally: 3 in = 2 fixed + 0 accepted + 0 later + 1 left as is + 0 not a defect. No defect: the rounds stop here.

## Checked

- **The fast suite** (`tools/testrun.py run none2e`): 8071 passed, 1 failed — `test_wheel_ships_the_front_end.py`:
  `lib/icon.svg` was not yet tracked by git, so a wheel built from what git tracks would have left it out and an
  installed copy answered 404 for the icon; the file tracked, that test file 3 passed. 8072 of 8072.
- **End to end**, each file alone, 673 passed: `test_molbuilder_e2e` 57, `test_app_notifications_e2e` 3,
  `test_molview_e2e` 26, `test_build_e2e` 26, `test_spectrum_results_e2e` 105, `test_siesta_optimization_run_e2e` 24,
  `test_results_export_e2e` 5, `test_bench_summary_inspector_e2e` 3, `test_the_viewers_follow_a_real_run_e2e` 43,
  `test_siesta_vibration_e2e` 47, `test_siesta_run_in_the_viewer_e2e` 8, `test_inspector_registry_e2e` 57,
  `test_the_raman_lane_names_its_laser_e2e` 1, `test_pages_no_js_errors` 8, `test_every_document_draws_e2e` 1,
  `test_transport_on_a_real_junction_e2e` 244, `test_layout_fits_e2e` 4, `test_coming_back_to_the_tab_e2e` 4,
  `test_spectrum_form_e2e` 7.
- **On 2.116.0** (`compare_head.py --unpack-to`, the new tests copied in) each new test fails at the assertion that
  states its rule: the build's findings drawn and not said; *Restored …* after a reload; an empty canvas put back
  said; the Export → Data line carrying *No vacuum set …*; the header empty; the Cell tab reached by key with nothing
  saying the ruler is on; a save's line carrying the box's condition, in the warning colour; the Cell page's box and geometry rows unmarked;
  the stacked spectrum titles and the Load card's third title past their lanes. `test_a_save_says_what_it_did`
  passes on 2.116.0: a guard.
- **Old against new** (`compare_head.py`) across load, the cell door, translate, put-back, save, upload and a path
  load: the only difference `condition: true` on the box's and the geometry's rows.
- **All rounds**: 65 in = 52 fixed + 2 accepted + 0 later + 6 left as is + 5 not a defect.
