# F12 fix 55 (R3f's leftovers on the pages, 2.99.2) — the review

**Verdict: closed with 2.99.2.** R4's "R3f's leftovers for the pages" (`fix52-review.md` O-4, O-11, N-3) and the Transport
rail's hint at 1024 px: the text save's dead options gone; the Slab panel's lattice references from the server's one list;
the command line's orient defaults from the operation; one "is a folder" sentence; long commands wrap in a rail card. With
them an older fault the pages reader found: the Slab panel's empty box sent 0.

The lesson: **a sentence moved to one home is rewritten for the person who reads it** — the merged folder sentence first
kept the code's names ("the run door", a dotted function) and named `.` as `''`.

## Round 1 — 3 readers (correctness, pages, notes-and-tests)
Correctness (C), pages (P), notes-and-tests (N). Explained to the user before any fix; the user: "Yes, apply them".

| id | finding | verdict |
|---|---|---|
| C-1 | `watch tail .` named the folder `''` | fixed — its resolved name |
| N-1 | the folder sentence named code ("run door", `molbuilder.runs.folder_answer`) | fixed — plain words; the door named in the docstring |
| P-2 | Add slab with the box empty sent 0 (`Number("")`), the server's refusal shown, not the panel's sentence (older than this change) | fixed — the constant's box reads blank as empty; the shared number reader left, since its other boxes would turn blank into 1 |
| N-2 | `junction-cell.md` § 2.2 did not say the list's first is the default | fixed |
| P-1 | `modify.html`'s note: the radios built from `lattice_table` | fixed |
| N-3 | the upload route's note: overwrite "matching the text-write path", for the embed's Blob save | fixed |
| N-4 / C | the new test cited `junction-cell.md` § 3.3 | fixed — § 2.2; moved above the next section's banner |
| N-5 / P-3a | two page tests passed the removed `overwrite` | fixed |
| N-6 | `_load_fcc_lattice`'s note named the experimental column | fixed |
| P-3b | Task setup's own wrap rule repeated the shared rail rule | fixed — removed |
| N (untested) | the command line's folder sentence | fixed — a test, `watch parse` and `watch tail` on `.` |
| C (note) | the new sentence also reaches the notebook's `postprocess.parse` | accepted — the same one sentence, intended |

Tally (counted from the table): 12 rows — fixed 11, accepted 1.

## The reader of the fixes — 1 new (notes and tests)
Its findings explained to the user before their fix.

| id | finding | verdict |
|---|---|---|
| F-1 | the changelog: "the new tests fail on 2.99.1" — the Slab references test is a guard and passes there | fixed |
| F-2 | `parse.md` § 3 did not state the one folder sentence the tests cite | fixed — a `directory_refusal` row |
| F-3 | `junction-cell.md` § 2.2: "the first is the default" under the heading "stated, never defaulted" | fixed — the build's default; a spacing has none |
| F-4 | `data/README.md`: `_load_fcc_lattice` "the experimental-only shim" | fixed |
| F-5 | `runtime-info` on a folder also says the new sentence, unsaid; on `.` it named `''` (older) | fixed — it checks for a folder first; the changelog says it; the folder test runs it |
| F-6 | `tabs.md`'s Slab paragraph: the meta route for the menus only | fixed |
| F-7 | the references test's note named a failure a run cannot see | fixed — the one it catches |
| F-8 | the Slab tests under another section's heading | fixed — their own |
| F-9 | the empty-box test checked the code's words | fixed — the chapter's |
| F-10 | two rows with the id P-3 | fixed — P-3a, P-3b |
| F-11 | the index row's finding count; this section | fixed |
| F (untested) | the build's default and the list's first | fixed — a guard |

Tally (counted from the table): 12 rows — fixed 12.
