# F12 fix 58 (R4's describe pages, part 2, release 2, 2.100.2) — the review

**Verdict: closed with 2.100.2.** `r2-10`'s describe-page findings whose fix is the pages' own small shared parts and
their tests, nothing a person sees on the road: F20 one loader of a vendored file (`lib/vendor-load.js`); F21 one
element builder that takes attributes (`dom.node`), the folder picker on the shared `el`; F22 the browser's own
`CSS.escape`; F25 and T5 the Molbuilder page's dead functions and the forms' unreachable axes fallback; F26 the colour
fallbacks; T3 the save bar's test on the page's own functions; T1 the Molbuilder page's and Save panel's tests on the
real page, viewer and project door (`support.molview_page`), the page's test door `_bind` gone. T1 found the page's
snapshot throwing before the page had its viewer, where the Save panel's note expected null; fixed. The person's
decision (2026-12-06): "The original roadmap: R4 part 2 next".

The lesson: **a builder that sets properties reads `""` as false** — moving Task setup onto `dom.node` turned its two
`disabled: ""` controls live, the Prep button before any Preview; its quick tests passed and its browser tests, which
catch it, were not run before the review. A change of a shared builder is checked on every caller's values, and the
touched page's browser tests run before the readers read (`coding-slips.md`).

## Round 1 — 3 readers (correctness, pages, notes-and-tests)
Correctness (C), pages (P), notes and tests (N). Explained to the person before any fix.

| id | finding | verdict |
|---|---|---|
| P-1 / C-1 | Task setup's Prep button drawn live before any Preview, and the preset menu that failed to load drawn live: `disabled: ""` is a property set to false under `dom.node` | fixed — `disabled: true`; `test_task_setup_prep_e2e.py` failed on it (two tests) and passes |
| C-2 / N-1 / P (outside) | the load monitor's new error names `tokens.css`, but its colours carried literal fallbacks in its own sheet, so the error could not fire for that cause; the changelog said the monitor names the token, which its poll swallows | fixed — the sparkline's three colours point at the palette's tokens with no colour of their own (`ui-contract.md` § 2), the error names both sheets, the changelog says what is true |
| P-3 / N-4 | `runtime.md` § 3's builder row said "the one copy": Transport's two attribute builders and the frame-set card's remain | fixed — the row names Transport's two (r2-11 F11); the other two copies corrected in the reader of the fixes' round (R2-2) |
| N-2 | `form-schema.md` still named the axes fallback | fixed |
| N-3 | `runtime.md` § 3's opening said every building block publishes a global; the loader is an ES module | fixed |
| N-5 | the save bar's test edited the job request with a notify block no card writes, its docstring naming another edit | fixed — the Run card's threads per rank, 1 → 2 |
| N-6 | the restore row no longer saw the note's guard removed | fixed — reload, then reload (the reader measured it failing on that break) |
| N-7 | a history note in the axes guard's docstring | fixed |
| N-8 | the axes guard's PySCF rows served no triple; Transport's k-grid was not reached | fixed — the three SIESTA forms, each asserted to serve a triple |
| N-9 | the changelog row: the failure words, the other chapters, the dead button stated as met | fixed |
| N-10 | three Save-panel rows on states no road reaches (an export answering null, nothing loaded behind a disabled button, no viewer or door) | fixed — retired (`testing.md` § 0, a state the road never reaches); the panel's guards kept |
| N / P (pointers) | `media-export.js`'s pointer to the gone graph loader; `molview.md` § 11.3 cited for the viewers' sealed copies; `checkpoint.js`'s header naming `_ensureGitgraph`; `save.js`'s note on the order | fixed |
| N (untested) | the loader's users with no browser test: Documents' math, the history Graph view | fixed — guards: the every-document test checks each formula drawn in KaTeX's face and none it could not draw (seen failing with the KaTeX stylesheet's path broken); `test_run_history_graph_e2e.py`, a dot per saved state (seen failing on a wrong global, a wrong path, a token not on the page) |
| N (untested) | the markdown inspector's load, with no browser test | left as is — it mounts nowhere: no click opens a `.md` on the Results tab, the inspector kept registered by the person's decision (`presenters.md` § 3, 2026-09-28) |
| N (optional) | the Save click in the panel-first row | left as is — the row fails on 2.100.1 on the page's throw out of `wirePanel`, before its click listener; the click itself is the save rows' |

Tally (counted from the table): 15 rows — fixed 13, left as is 2.

## The reader of the fixes — 1 reader (notes and tests)
Explained to the person before any fix.

| id | finding | verdict |
|---|---|---|
| R2-1 | the every-document test read the formulas before KaTeX drew them in any document without a diagram (measured: 0 of 117 in `science/junction-cell.md`); KaTeX's stylesheet not waited on | fixed — the test waits until every formula holds KaTeX's drawing or its error; the renderer waits on the stylesheet with the script, a failure said (`markdown-render.js`); the test seen failing with the stylesheet's path broken |
| R2-2 | the builder row misnamed the frame-set card's builder, missed the Spectrum page's `node`, and the plan named neither | fixed — the row says each truly; both in the plan's R4 item with Transport's two |
| R2-3 | `save.js`'s corrected note pointed at `panel-deps.js`; the panel wires itself | fixed — "this file's foot" |
| R2-4 | `testing.md` § 4's 54 test files are 52 (the two support modules counted) | fixed |
| R2-5 | the changelog: the placeholder; the load monitor's whole sheet claimed (13 literal colours left beside its tokens); a KaTeX or Mermaid failure said nowhere on Documents; three chapters unnamed | fixed — the sparkline's colours claimed; the failure words where the page says one; the chapters named. The sheets' token fallbacks — later, the plan's R4 item (counted in R3-2) |
| R2-6 | a release note in the Graph test's docstring; `projects.md`'s line citing `runtime.md` for the colours | fixed |
| R2-7 | `MV.mount` in the Save panel test's note | fixed |
| R2 (untested) | the sparkline's colour, no test drawing it | fixed — `test_the_sparkline_draws_in_the_palettes_band_colours`, a guard, seen failing with a band's token renamed |
| R2 (aside) | `save.js` `configure`'s `workspace` and `canvas` options, their only users the old tests | fixed — removed |

Tally (counted from the table): 9 rows — fixed 9 (one part later: the sheets' fallbacks).

## The reader of the second fixes — 1 reader (notes and tests)

| id | finding | verdict |
|---|---|---|
| R3-1 | the sparkline guard counted only fully opaque pixels; the 1.5 px line never reaches them at a steady reading (measured: 100, 50, 2, 0), so on a box kept at full load it failed with the line drawn | fixed — a pixel counts at alpha 100 and above, the fill (about 46) left out |
| R3-2 | the plan's stylesheet bullet: 143 counted MolView's 47 and ten per-instance names; the markdown inspector's fallbacks follow `ui-contract.md` § 2's embed-safety paragraph | fixed — 86 in six sheets, the ten kept by name, the embed-safety paragraph to settle with the person first |
| R3-3 | the load monitor's comment said a missing token is "said"; the poll's catch swallows it | fixed — the comment says the strip stays empty and the page test sees it |
| R3-4 | a test comment called the viewer-first order "the page's own", against two notes | fixed |

Tally (counted from the table): 4 rows — fixed 4.

## Tests
- Failing on 2.100.1 at their checks: `test_structure_save_js.py`'s `panelFirst` (the page's "not bound" throw out of
  the panel's wiring, the defect itself).
- Failing on the change before its fix: `test_task_setup_prep_e2e.py` (two tests, the Prep button live).
- Guards: the rewritten page, save-panel and save-bar tests (every row kept, one retired by T5, three retired as
  unreachable); `test_every_triple_served_carries_its_axes`; the every-document math check,
  `test_run_history_graph_e2e.py` and the sparkline's colour, each seen failing on a break.
