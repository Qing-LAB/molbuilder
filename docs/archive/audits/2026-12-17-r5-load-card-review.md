# 2.111.1 review record — the Load card, and fixes before the finish line's proof

Release 2.111.1 (2026-12-17). The person's asks: *"move those plot into their own foldable card/panel below run so it
does not have to come all the way down below a long text details and user can open it easily"*; *"continue, then
review"*; and, of the e2e run started before the review, *"do we really need the e2e for this?"* — it runs once, last.

**Lesson, in the person's words:** *"no need to decorate too much on plots. users are not stupid. the axis just need to
be honest."* The look items of the Load chart (the node's memory line setting the scale, the legend's spacing) were
left as they are; B2k's touching axis titles likewise.

## The change

1. The Load chart in its own card under the Run panel (`run-panel.js` `renderLoad`, `headOf`, `renderRun`;
   `results.html`), each fold redrawing only itself; § 3a.
2. The compatibility notes for supervisors an older molbuilder started, removed (`cli.py`, `jupyternb/index.js`,
   `ops/deployment.md`).
3. A lane's long reason on the spectrum chart broken at its words, at draw and at every resize (`spectrumchart/_seal.js`).
4. Prep's write button disabled by an edit after a Preview (`task-setup/viewer.js` `_syncPrepButtons`).
5. The trajectory viewer's poll names its file; a server holding none takes it up (`watch.py` `_watch_file`,
   `lib/trajectory/core.js`); the poll's `path` through the fence whenever given.
6. The folder picker's server sentences through the one renderer (`lib/tree-picker.js`).
7. A failed history list said, its earlier rows taken down and forgotten (`lib/projects/checkpoint.js`).
8. A disabled stage-table cell naming the calculation's own stages; the transport hint's stage count dropped.

Moved to the next release: K2698-8 (the name field's caption on Send, which needs to know the page) and K2695-11 (the
viewer's name, the step count against the frame count, a `-0.0000`, still to be read).

## Review — three readers (correctness, pages, notes and tests): 17 findings, merged

| # | finding (readers) | verdict |
|---|---|---|
| 1 | the spectrum chart's reason broken only at draw; a resize cut it again (all three) | fixed — broken again in `resize()` |
| 2 | the picker's description line drawn as text (pages) | fixed — `codeWords` |
| 3 | after a failed list, List/Graph redrew the earlier folder's rows (pages, correctness) | fixed — the states forgotten |
| 4 | the notebook tab kept the old-supervisor advice (correctness) | fixed — removed |
| 5 | the poll's `path` fenced only while the server held no file; the fence table said it takes no path (notes) | fixed — fenced whenever given; a probe row |
| 6 | *1 samples* (pages, correctness) | fixed |
| 7 | Prep's tooltip kept *Save first* after an unchanged Save (pages) | fixed |
| 8 | the Load chart still called the Run panel's, a *section*, in about twenty places (all three) | fixed |
| 9 | section pointers: `trajectory.md` § 5, `web-api.md`'s `/api/watch/*` row, the upload note's pointer (notes) | fixed |
| 10 | the poll described by its timestamp alone (notes) | fixed — `watch.py`, `trajectory.md` |
| 11 | the tooltip's comment said *never the catalogue's roles* though it falls back to them (notes) | fixed — the comment |
| 12 | the panel test failed on 2.111.0 at a click, not an assertion (notes) | fixed — the card asserted visible first |
| 13 | untested: the two folds independent; the card's sample count (notes, pages) | fixed — two checks in the panel test |
| 14 | untested: the spectrum chart's break (notes) | left — no road input reaches a long reason cheaply |
| 15 | untested: the viewer's poll sending its path in the page (notes) | left — the route's half is tested; the page sends what it shows |
| 16 | the card hiding with the panel at a container (notes) | left — a guard only |
| 17 | `changelog.md` had no 2.111.1 row (correctness, notes) | fixed |

Tally: 17 = 14 fixed + 3 left with their reason.

## The reader of the fixes: 5 findings, 5 fixed

| # | finding | verdict |
|---|---|---|
| 1 | a failed history list could still be shown as an empty list or graph | fixed — the states unknown, no view drawn |
| 2 | two notes lagged the spectrum chart's re-break (`annotationsFor`'s order comment, § 8.4's `resize()` row) | fixed |
| 3 | two mentions of the Run panel's Load chart left (the route's docstring, `monitor_metrics`' comment) | fixed |
| 4 | the changelog's tally | fixed |
| 5 | the bar check spelled the plural by hand | fixed |

## Tests

| change | its test — where it fails on 2.111.0 |
|---|---|
| the Load card, its bar, its own fold | `tests/test_siesta_optimization_run_e2e.py::test_the_run_panel_says_when_the_job_started_and_draws_its_load` — no Load card |
| a ladder pick's Load card | `…::test_a_run_picked_off_its_ladder_draws_its_own_load` — no Load card |
| the poll after a restart | `…::test_a_viewer_polling_a_restarted_server_goes_on_with_its_file` — *No file loaded yet.* |
| Prep's write after an edit | `tests/test_task_setup_prep_e2e.py::test_an_edit_after_a_preview_holds_the_prep_it_previewed` — the write left on |
| four sections | `tests/test_siesta_stopped_run_e2e.py::test_the_run_panel_says_what_ran_and_why_it_stopped` — a changed expectation |
| the poll's fence | `tests/test_the_path_fence.py` (the probe row) |

Untested: items 3, 6, 7 and 8 (no cheap road input).

## Checked

The fast batch, 8021 passed. The e2e files this release's pages touch — `test_siesta_optimization_run_e2e.py`, `test_siesta_stopped_run_e2e.py`, `test_task_setup_prep_e2e.py`, `test_task_setup_one_folder_e2e.py`, `test_the_viewers_follow_a_real_run_e2e.py`, `test_the_raman_lane_names_its_laser_e2e.py`, `test_spectra_no_spectrum_sentence_e2e.py` — 121 passed; after the reader of the fixes, `test_siesta_optimization_run_e2e.py` again.
