# 2.111.2 review record — documents before the finish line's proof, and two dropped viewers removed

Release 2.111.2 (2026-12-17), from `plans/plan.md` *Before the finish line's proof* (the person: "continue").

**Lesson:** a plan item's "what remains is to add both to the test's cases" was taken at its word; the test's own
helpers assumed voltage folders a calculation at one voltage does not have. A test's expectations are read from the
calculation (its run's index, its stated treatment), never from the cases it was first written for.

## The change

1. B2o — `postprocess` re-exports `is_imaginary`, `largest_move`, `projected_on_mode`; the notebook imports them from it.
2. B2p — `parse.md` § 3's copy of the layer's table removed; pointers to the guide and the layer's help.
3. VA1 — the Breit–Wigner reference.
4. F0a-R2e-4 — the access-control diagram: public endpoints, the notebook's loopback exception.
5. Chapter sentences made true; pointers to archived plan sections moved to the plan's items; dropped features' wording removed.
6. The markdown editor and the text pane removed (code to the trash), with the code only they used.
7. The transport notebook's two untested layouts added to its test, its helpers reading each calculation.
8. K2698-8 — the name field states no default; its blank said by the name rule (`blank_words`), caption and box.

Left for the proof's browser walk: K2695-11 (the viewer's name; a *-0.0000*). Next release: K2693-3 (the chapters'
*rung* and *wall*).

## Review — two readers (correctness and pages; notes and tests): 14 findings

| # | finding | verdict |
|---|---|---|
| 1 | the notebook test's *frame set at one voltage* case could not pass: the helpers assumed voltage folders | fixed — points from each run's index (`runs.points_listed`), the treatment from `Task.treatment`, one line a point of the calculation |
| 2 | the name box's own hint empty though the chapter promises it | fixed — the placeholder reads `blank_words`; a page test |
| 3 | code the removal orphaned: the context's `readFile`/`readRange`/`writeFile`, `projects.readFile`/`readRange`, the `.source-*` styles, `--inspector-source-max-h` | fixed — removed (`code-audit.md` § 1d); `projects.writeFile` kept, its other callers |
| 4 | about 25 comments and notes naming the removed viewers | fixed |
| 5 | `presenters.md`'s counts, its helpers paragraph, its diagram, two walk-through lines | fixed |
| 6 | `ui-contract.md` counted four HTML writes | fixed — three |
| 7 | `vibration-frames.md` said the notebook imports from `molbuilder.vibration` | fixed |
| 8 | two pointers to the removed table (`architecture.md`, `parse.md`) | fixed |
| 9 | three chapter lines naming removed features (`web-api.md`, `runtime.md`, `bench-summary.md`) | fixed |
| 10 | the guide's row linked to no section; `vibration.md`'s file map lacked the three names | fixed |
| 11 | `build.py`'s comment named a schema default the field no longer has | fixed |
| 12 | `isResult` now true of every presenter, so `pickResult` answers as `pick` does | left — the registry's documented surface; a presenter that is no result may come back |
| 13 | a test pinned the removed `projects.readRange` | fixed — removed with the function |
| 14 | the reader's scratch copies left in `/tmp/layer-*` | said — the person's to clear |

Tally: 14 = 12 fixed + 1 left + 1 said.

## The deletions validated against 2.111.1 (the person: "make sure the deletion are carefully validated and justified"): 4 findings

**Lesson:** the deletions list gave a reason that was not checked — "loaded by no page" — when the Results page loaded
both viewers; the true reason is that neither could mount. A deletion's reason is read in the last release's code, every
road to the removed thing traced, before it is written.

| # | finding | verdict |
|---|---|---|
| D1 | the list said the two viewers were loaded by no page; `results.html` loaded both at 2.111.1 | fixed — the reason corrected: neither was a result viewer (`isResult: false`), and every road into the viewer (the dropdown, a scan, a ladder pick, back to the root) opens a listed result; the editor was dropped (I2-158), the text pane never reachable — the person's yes to remove it on that reason |
| D2 | an effect not listed: a typed name was listed in the Build form's *Recommended* panel as differing from *siesta* (`diffFromDefaults`), and a reset blanked it | accepted — in the changelog row |
| D3 | `registry.js`'s header still described the three removed file helpers | fixed |
| D4 | the wheel test's fixture listed git's index but copied from disk, so a tracked file trashed and not yet staged broke its setup (3 errors in the fast batch) | fixed — the tracked files on disk; the three pass with the removal unstaged |

Checked as stated: the helpers' and `projects.readFile`/`readRange`'s only callers were the two viewers and the
registry; the `.source-*` styles, the token and the `md-*` classes had no other user (`.modify-source-body` is the
Modify page's own); the XSS audit's entry went with its file; the 48 names of `parse.md` § 3's table are all in
`postprocess.__all__`, the 54 of `__all__` all in the reading guide and its module text with their owners;
`molview.md` § 10.11 (I2-162), the per-trial plot (I2-155) and the notification's `ttl`/`detail`/`success` (I2-157)
were among the features dropped by the person's rule of 2026-10-18, and nothing links to § 10.11; the identity
field's default was read by no other page (the Prep page's records hold columns and run settings, its shared rows a
value or its blank words).

Tally: 4 = 3 fixed + 1 accepted.

## A reader of the fixes (the person chose one, the other step-3 readers skipped: a documents release whose code part is a removal): 7 findings

**Lesson:** a removal's sweep searched the removed files' names, and the prose that named their *roles* — the byte layer
every presenter reads through, the inspector a sidecar opens in — survived it. A removal's sweep reads every sentence
about what the removed thing did, not only its name.

| # | finding | verdict |
|---|---|---|
| F1 | `web/projects.md` § 5 listed `readFile`/`readRange` on `window.molbuilder.projects`; `model/structure.md`'s diagram drew `readFile / writeFile` | fixed |
| F2 | `model/structure.md` and `structure.js` said a `.molstruct.json` shows via the `source` inspector; two `inspector-card.css` comments named it | fixed |
| F3 | `web/bench-summary.md`: "one of the five doors above" over a table of four | fixed |
| F4 | `web/bench-summary.md`'s callout on the per-trial plot's door — the dropped plot's design (I2-155) | fixed — removed |
| F5 | `web/presenters.md`'s Companions line: "the file layer every presenter reads through" | fixed — the structure presenter's door |
| F6 | the notebook test's step-4 comment said "its newest attempt"; its docstring left out frames | fixed |
| F7 | `form-schema.js`'s comment on a blank field's hint missed the name rule | fixed |

Tally: 7 = 7 fixed. Skipped of step 3 (the person's choice): round 2, the full-text pair, the discipline reader.

## Tests

| change | its test — where it fails on 2.111.1 |
|---|---|
| the name field's record | `tests/test_catalogue_form_schema.py::test_the_calculations_name_says_what_a_blank_runs` — no `blank_words` |
| the name's caption and box | `tests/test_form_schema_setvalues_js.py::test_a_blank_name_says_the_folder_names_the_calculation` — *SIESTA's own default: siesta* |
| the two notebook layouts | `tests/test_transport_on_a_real_junction_e2e.py::test_the_example_notebook_reads_the_calculation_a_person_names` (two new cases) — a guard: the notebook was right, its test had not looked |
| a file the removed viewers took opens in none | `tests/data/presenters.toml` rows — `source`, `markdown` on 2.111.1 |

## Checked

The fast batch: 8017 passed, the 3 wheel errors D4 (they pass after it). The e2e files these touch, once:
`test_transport_on_a_real_junction_e2e.py`, `test_inspector_registry_e2e.py`,
`test_vibration_frames_notebook_e2e.py`, `test_pages_no_js_errors.py`, `test_build_e2e.py` — 353 passed.
After them, a comment (`registry.js`'s header) and the wheel fixture changed; the wheel tests rerun, 3 passed. After the fixes reader, comments and chapter lines only (F1–F7): `node --check`, pyflakes.
