# 2.114.1 review record — the Run panel's switch for a run's messages

Release 2.114.1 (2026-12-19). The person: "result tab can expose the switch too for the current selected run" — 2.114.0's
switch (`notify-off` in a run's folder) on the Results tab's Run panel, for the run selected.

## The change

1. `runs.folder_answer` carries `notify_off` — the switch of the run the folder lies in (`calcdirs.where().run_folder`), a
   point's its run's, `null` outside a run; `/api/results/dir` serves it whole.
2. `POST /api/results/notify` `{path, off}` sets it through the one door (`runrecord.set_notify_off`); its row in the path
   fence's table.
3. The page: the picker's scan and the viewer's ladder pick carry `notify_off` and `run_dir` (the folder the answer was read
   for); the Run panel draws one line under its head — the state's words, *Switch off* / *Switch on* — sends the switch for
   that folder, draws the server's answer (the line alone, focus back on its button), a refusal in the one renderer, `tone
   error`.
4. `results.md` § 3a, `parse.md` § 5.0, `web-api.md`, `run-reports.md` § 3.0a, runs-of-points' readers, the catalogue's
   writer (the manifest regenerated); the changelog row.

## Review — one round of four readers (correctness, one-home, notes and tests, pages), a reader of the fixes, a reader of the last fixes

**Lesson:** the page's state for a run is read for one folder and written for another unless the folder rides with the
state — a run picked off a ladder is shown under its calculation's root; and a page test that builds its own selection event
never sees whether the page's own picker carries the field.

| # | finding | verdict |
|---|---|---|
| 1 (all four) | a run picked off the ladder: the switch sent the root, refused | fixed — `run_dir` carried; the switch sent for it |
| 2 (all four) | a file of the same scan picked after a switch brought back the old state, redrew the Load card | fixed — the guard's added clause removed |
| 3 (correctness) | the route had no row in the path fence's table (the fast suite red) | fixed |
| 4 (one-home, notes) | the catalogue's writer did not name the Run panel | fixed; the manifest regenerated |
| 5 (pages, one-home) | no inset, no wrap, font-size twice; the refusal's colour and drawing the module's own | fixed — the card's inset, `tone error`, `codeWords` |
| 6 (pages) | focus lost after a switch | fixed |
| 7 (all) | comments, docstrings, § 10's map, runs-of-points' readers, the chapter's quote | fixed |
| 8 (three) | the node test's loose words; neither road of 1–2 tested | fixed — then rewritten (F1) |
| 9 (correctness, pages) | a run of points' root before a point has run shows no switch | the person's choice: said in § 3a |
| F1 (fixes reader) | the node test built its own event: the picker's and viewer's fields untested | fixed — the page's own picker and viewer driven, the sidebar stubbed by the folder it names |
| F2, F3 (fixes reader) | "the folder the record was read for"; "Closed, it is one line" | fixed |
| F4 (fixes reader) | a switch closed a fold the person opened (the whole panel redrawn) | fixed — the line alone redrawn |
| L1–L3 (last reader) | test 1 crashed on v2.114.0 before an assertion; test 3 did not check the switch drew; docstring words | fixed |
| L4 (last reader) | the line-only redraw untested | fixed — the Run panel's e2e test opens the fold, switches, the fold stays open, the file set and taken away |

Tally: about 40 findings in (overlaps counted once) = 15 rows: 14 fixed, 1 the person's choice.

## Tests

| change | its test — where it fails |
|---|---|
| the route answers and sets the switch; a point switches its run's; the root refused | `tests/test_results_views.py::test_a_runs_messages_switch_is_read_and_set_through_the_results_routes` — v2.114.0 at its first assertion |
| a bound run's panel switches it; focus; a tab return reads it again; the file taken away outside | `tests/test_run_panel_messages_js.py::test_the_run_panel_switches_the_bound_runs_messages` — v2.114.0 at `before`; round 1 at focus |
| a run picked off its ladder is the run switched | `…::test_a_run_picked_off_its_ladder_is_the_run_switched` — v2.114.0; round 1 at the run's file |
| a same-scan pick keeps the switched state | `…::test_a_file_of_the_same_scan_picked_after_a_switch_keeps_it` — v2.114.0 at `after`; round 1 at `picked == after` |
| the line alone redrawn, a fold left open; on a real run | `tests/test_siesta_stopped_run_e2e.py::test_the_run_panel_says_what_ran_and_why_it_stopped` — the e2e, passing |
| the page loads in a browser | `tests/test_inspector_registry_e2e.py` (56, passing) |
