# The order a SIESTA vibration's Raman points run in (2.100.0) — the review

**Verdict: closed with 2.100.0.** The person asked (2026-12-06): "can we have the stage to allow user to adjust which
mode gets calculated first? we already have a filter, can we add some arbitrary weight that we can put into a
refreshable file which the script would read when it tries to find the next mode for calculation? … first largest
weight of unfinished mode gets picked"; and, choosing weights over a pick by number: "it's an arbitrary number user can
change in real time and only the unfinished ones will be compared so no back tracing effect"; and: "make sure such
arbitray order would be correctly understood by the result tab/parser (when used in user script for example), that
finished and unfinished mode are correctly parsed". Built: `engines/vibration.md` § 5.12, item 4 — a stage's
`raman-order`, the record step's pick after every call, launch's first, the walk following `optical/next-point`
(`execution/runs-of-points.md` § 1.2, *the next point*). The rest of § 5.12 (the *Raman only* stage, the table across
stages) is designed, not built.

The lesson: **a rule lives in one language** — the person asked "why awk? could that be error prone", and the pick
moved into the record step's Python, the walk reading one name and deciding nothing.

## Round 1 — 2 readers (correctness, notes-and-tests)
Correctness (C), notes and tests (N). Explained to the person before any fix.

| id | finding | verdict |
|---|---|---|
| C-1 / N-1 | `project-layout.md` § 5's manifest not regenerated: `raman-order`, `next-point` missing, `tools.manifest --check` failing | fixed — regenerated |
| N-2 | the new walk test could hang the batch, the loop a `while` | fixed — a timeout on both bash runs |
| C-2 | `write_next_point` wrote through its own temp name, not the one writer | fixed — `persist.write_bytes`; `persist` in the travel list |
| C-3 | three paths composed beside the run-folder door | fixed — `RunPlace.of(...).stage_dir`, `.point(...)`; launch's `place.point` |
| N-3 | "the run's log says which" — the line is said in the session log of the call after which the file was read | fixed |
| N-4 | the first pick written "in op. 2", which writes nothing; it is written with op. 7's index | fixed — op. 7; § 1.2's walk row "each time" |
| N-5 | the line rule (a mode from 0, a finite weight, a mode twice its last line) stated only in a docstring | fixed — § 5.12 item 4 |
| N-6 | a pick that fails never fails the call — unsaid | fixed — the developer row |
| N-7 | § 5.12's tests paragraph mixed built and designed, the guard unsaid; the test index without the new tests | fixed |
| N-8 / C (leftover) | the module table, the run trees, the who-makes table and `selection.py`'s header without the new names and files | fixed |
| N-9 | the catalogue: `raman-order`'s door a text parser; `next-point` said to appear at launch | fixed — `siesta.vibration_phases.next_point`; at the run |
| N (untested) | launch's first pick on a launch again; a mistyped line said; an edit counting from the next pick | fixed — three tests (the second in the real run) |
| N-10 | the ordered real run declared session-wide; the e2e reading the index raw and every log | fixed — the index through `runpoints.read_index`, the walk's log in `launch/`; the fixture moved to that module, after the reader of the fixes (F-3) |

Tally (counted from the table): 13 rows — fixed 13.

## Tests
- `tests/test_siesta_vibration_e2e.py::test_the_optical_calls_run_in_the_weights_order_and_read_back_the_same` — the
  real CO₂ run (one rank): on 2.99.4 it fails at its order check (`[None, 3, 3, 4, 4]`).
- `tests/test_walk_script.py`, the last two — the first fails on 2.99.4 at its check (name order), the second a guard.
- `tests/test_raman_order.py` — the pick (fails on 2.99.4 at its check, `None`), the edit, launch's first pick; the
  writer's test fails there at its import (a new function).
- `tests/spectra/test_selection.py`, the last three — at their import on 2.99.4 (new functions); the rule pinned at a
  check by the rows above.
- `tests/spectra/test_raman.py`, the last — a guard: the view reads by mode and side since the optical calls began.

## The reader of the fixes — 1 new (notes and tests)
Its findings explained to the person before their fix.

| id | finding | verdict |
|---|---|---|
| F-1 | the launch test's failure message called `plan.writes` unbracketed: a TypeError, not its check | fixed — `writes()`; on 2.99.4 it now fails at its check |
| F-2 | the chapter's "each failing on 2.99.4 at its check": four fail at their import | fixed — said |
| F-3 | the record's reason for keeping the ordered run session-wide false (`process/testing.md`: a run one module reads is that module's) | fixed — the fixture in `test_siesta_vibration_e2e.py`, module-scoped; N-10's row corrected |
| F-4 | the line rule left out `#` comments and blank lines | fixed |
| F-5 | who writes the first `next-point`: launch only on a launch again, the planner's step on a first run | fixed — `runs-of-points.md` § 1.2; the who-makes table's launch row |
| F-6 | § 10's opening sentence did not point at § 5.12's tests | fixed |
| F-7 | the launch test's run not the road's H₂ (one mode, three calls) | fixed — three calls, mode 1 weighed over the equilibrium |
| F-8 | a test note's release number wrong | fixed — dropped |
| F-9 | `vibration_phases`' header without its new job | fixed |

Tally (counted from the table): 9 rows — fixed 9.

