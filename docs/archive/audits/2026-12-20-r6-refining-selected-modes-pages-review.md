# 2.115.1 review record — refining selected modes, live (the pages)

Release 2.115.1 (2026-12-20). 2.115.0's design carried to the Results tab: each stage's weights, set where the modes
are read. The person (2026-12-19): "design at framework and api leve goes first and document contract must be clear
and confirmed/reviewed before full implementation". The contract: `engines/vibration.md` § 5.12, part 0.2;
`web/spectra.md` § 3.4; `web/ui-contract.md` § 4.1.

## The change

1. **The load** serves `results.raman_weights`: a column for each stage that plans optical calls — the first stage and
   each *Refine Raman* the table merges — its run, whether it is live, its file, and each mode's weight, where that
   comes from, its *Raman for* weight, its state and place (`spectra.raman_stages.weights_of`, asking
   `continuation.stage_rows`, the one door to a stage's points, and `vibration_phases.mode_queue`).
2. **The write**: `POST /api/spectra/weights` → `vibration_phases.write_stage_weights`, the stage's `raman-order`
   rewritten whole.
3. **The page**: a weight column per stage in the modes table — typing, *Write weights* / *Discard*, the follow while
   any column's stage is live, sort, filter and CSV, the ‡ note per stage.
4. **The framework**: `lib/one-stop-list.js`'s `redraw` keeps the keys on a control inside an item carrying an id,
   its cursor kept (the person's decision, "yes, extend one-stop-list for the focus").
5. **A refinement launched and waiting to plan** lists what it will run, where it took its planners over
   (`runpoints.taken_over_unplanned`, asked by `stage_rows` and the launch's walk alike); one launched cold lists none.

## The person's decisions (2026-12-20)

*Write weights* rewrites the file whole, the confirm saying comments are not kept; the ‡ note one step and width where
shared, each stage's own where they differ; typed weights kept over follow redraws, dropped on a file switch or
*Reload*; the page follows any live column, the status line naming it; an older run's result shows each stage's newest
run, its head naming it; the sort largest first; the focus kept by the one list.

## Review

Round 1 (correctness A and B, one-home A and B, notes and tests, pages) → fixes → round 2 with six new readers → two
new independent readers of every touched module and section whole (correctness, with the `postprocess` reading; the
discipline reader) → a reader of the last fixes. Every new or changed fast test seen failing on 2.115.0 (or on the
round's own earlier code, for a round's fix) at its assertion; the whole fast suite 8069 passed; the five real-run
files passed, each alone.

**Lessons, in the person's words:**
- "design at framework and api leve goes first and document contract must be clear and confirmed/reviewed before full
  implementation" — the contract was reviewed and confirmed before any code; the focus kept across a redraw went to
  the shared list, the framework, once the person said yes, not into the page.
- A rule a release adds gets one door the moment a second user asks it: "a planner taken over that planned nothing
  yet" was spelled in launch's walk and in `stage_rows` until the final read; now `runpoints.taken_over_unplanned`.

### Round 1 — six readers

49 findings: 43 fixed, 1 accepted, 4 left as is, 1 not a defect.

| finding | verdict |
|---|---|
| a PySCF vibration's result: the load answered 500 (correctness A) | fixed — `stage_rows` answers a kind that is no run of points its newest run alone, unread |
| a stage removed from the description: the load answered 500 (correctness A) | fixed — `weights_of` finds the stage among `calc.homes()` by folder |
| a stopped shown run's own line dropped while a column's stage is live (correctness B) | fixed — `_runOwnLine`, the follow's words appended |
| a write whose stage is live started no follow (correctness B) | fixed — the write's answer settles where LOADED |
| a refusal invisible, or overwritten by the next redraw (correctness B, one-home B) | fixed — `_barError`, drawn by `_renderBar` |
| `onWeightKeydown` repeating the list's keys (correctness B, one-home B, pages) | fixed — removed |
| a stage with no modes: empty cells, *Write* could empty the file (pages) | fixed — its head says why, no cell, no *Write*; the route refuses a stage with no mode; a test |
| the focus kept scrolled the table; the heads' focus lost (pages) | fixed — `preventScroll`; the heads' focus kept |
| the sort arrow under the buttons (pages) | fixed |
| the mode state order written twice (one-home A) | fixed — one order |
| the writer repeating the file's grammar (one-home A) | fixed — composes, then reads its own text back with `read_order` |
| `weights_of` opening a calculation its caller holds (one-home A) | fixed — handed the reading's `calc` |
| the page spelling "its line", "Raman for", `raman-order` (one-home A and B) | fixed — served |
| no folder announced after a write (one-home B) | fixed — `publishFolderChanged` on the written file's folder |
| `stage_rows` swallowing an unreadable launch record (one-home A) | fixed — the catch removed |
| a typed-weights key format in four places; `_weightRead` beside `_numberOf`; `_ramanNote` beside `_ramanAlike`; the cell's width set twice; an emptied cell exported as *typed* (one-home B) | fixed |
| `facts.raman_for` added to each optical call's index entry (one-home A) | accepted — the changelog says it |
| the contract and `weights_of` disagreeing on an older run's columns (notes) | fixed — the merged stages only where the shown run is its stage's newest |
| T3's expected faint weight; T6's ladder check; T1 stamping by hand; T2 straying from the design; the route's first write untested (notes) | fixed |
| texts: results.md, web-api.md, vibration.md, runs-of-points.md, architecture.md, vibration-postprocessing.md, the notes on `to_come`; a redundant import; no test map (all readers) | fixed |
| the focus kept across a redraw belonging to the shared list (one-home B) | fixed — at the person's word, in `lib/one-stop-list.js` |
| "which stage a path lies in" written a new way; two names (one-home A) | left as is — `raman_queue`'s existing form; the names fit |
| T5's 21 s and its timing (notes) | left as is — passed every run |
| a cold refinement standing apart untested (notes) | not a defect — the test designer listed none |

### Round 2 — six new readers

21 findings: 19 fixed, 1 left as is, 1 not a defect.

| finding | verdict |
|---|---|
| a refinement launched `--cold`, not planned yet, listed the first stage's modes as to come (correctness A) | fixed — only a run that took its planners over lists them; T6 warm and cold, with `raman_queue`'s turns |
| a merged refinement not prepared yet got no column and no reason (correctness A) | fixed — its head says *not prepared yet -- prepare it to see what it will run* |
| the catch around `index_at` in `stage_rows` (correctness A, one-home A) | fixed — the index read only where the run reads |
| *Update* never settled the follow (correctness B) | fixed — settles and redraws the status line, as the write does |
| a click in a weight cell outside its box did nothing (pages) | fixed — the click edits; a stage with no cell leaves it to the row |
| the mode state order half-unified; the writer's mode beside the whole-number door; three compositions spelled twice; one object under two names; a raw font weight (one-home A and B) | fixed — `MODE_STATE_ORDER`; `units.whole_number`; `_weightColumnKey`, `_weightColumnName`, `_followingWords`; `column`; `var(--weight-normal)` |
| the served weight words, the diagrams, the `viewState` row, raman.md, the write check's door lists, `runstatus.__all__`, a history phrase (one-home A and B, notes) | fixed |
| `raman_queue`'s listing untested; the ‡ note's negative digits check (notes) | fixed — T6's queue assertion; the check dropped |
| T2 cannot see a comment dropped (notes) | not a defect — a comment kept loses nothing the run reads |
| the sticky head's height with a stage's reason under it (pages) | left as is — an estimate, unmeasured |

### The final read — two independent readers

Correctness: no defect; only the intended differences, the `postprocess` reading correct, the bundles import. The
discipline reader: 4 low, all fixed — "a planner taken over that planned nothing yet" decided in two places (now
`runpoints.taken_over_unplanned`); a mode's place described against `mode_queue` (the documents now match it);
architecture.md § 3.2's `stage_rows` row; two module headers.

### The last fixes

A reader of the last fixes: the one predicate changes no answer (six states compared on both trees, and with the
predicate forced false the two tests that pin its users fail at their assertions); the bundles import it. One low
finding — two texts still naming `runpoints.planned_by` as the rule's door — fixed as the reader gave it.

### The real runs

Each file alone, once, after the last fixes: `test_refine_raman_e2e.py` 8 passed (the weight being typed keeping
the keys among them); `test_siesta_vibration_e2e.py` 38 passed; `test_spectra_no_spectrum_sentence_e2e.py` 2 passed;
`test_the_viewers_follow_a_real_run_e2e.py` 44 passed; `test_vibration_e2e.py` 14 passed.
