# 2.111.3 review record — the chapters in the pages' two words (K2693-3)

Release 2.111.3 (2026-12-18), K2693-3 from `plans/plan.md` *Before the finish line's proof*; the rule the user's of
2026-11-09 (one word, *stage*, for one calculation's step on every page; *time limit* for the limit a job is told).
The design approved by the person ("Go ahead"): prose, diagram labels, trees and the mockup changed; code spans,
measured time, molbuilder's own output, the archive, the changelog, code comments, notebooks and tests kept.

**Lesson:** a word replaced across fifty chapters by a script is replaced in every sense it has. *rung* is also an
oscillator's level and a step of the value ladder; *wall* is also a Voronoi cell's boundary, the run directory's, the
layers', and a cost that dominates. The script's dry run counted the words and flagged doubles and quotes, but sorted
no sense: the senses are read, sentence by sentence, before a replacement runs — or a reader does it after, as here.

## The change

1. A script (`rung(s)` → `stage(s)`, a limit-sense `wall(s)` → `time limit(s)`, *time-limit* as an adjective), skipping
   code spans, link targets, quotations, non-diagram code blocks, *wall time*/*wall-clock*, and the plan's K2693-3 line.
2. By hand: the code blocks' comments and trees, the page mockup (its box kept aligned), the two definitions (the code's
   `Rung`), the kind table's `wall` key named as a key, a 2.60.0 deck header quoted as a deck says today (*the stage's
   role*), twelve *wall time*/*wall clock* that meant the limit.
3. My own check after the script: ten *wall*s that meant the engine's measured time restored to *wall time*.

## Review — two readers of the changed lines (part A, 29 chapters; part B, 32): 16 findings

| # | finding | verdict |
|---|---|---|
| 1 | `vibrational-averaging.md`: an oscillator's *rung* (18) made *stage* | fixed — the chapter's lines restored |
| 2 | `vibrational-optical-response.md`: Voronoi's *wall* (6) made *time limit* | fixed — restored |
| 3 | the run-directory *wall* (`project-layout.md` ×2, `parse.md`) | fixed — restored |
| 4 | the layers' *wall* (`execution/architecture.md`, `README.md`) | fixed — restored |
| 5 | the value ladder's steps (`architecture.md` ×3, `configuration.md`, `generator.md`) made *stage* | fixed — *source*, *kinds of value* |
| 6 | the SCF remedies' list (`pyscf.md` § 7.2): *each stage costs more* | fixed — *each step* |
| 7 | `normal-modes.md`: a dominant cost made *the time limit* | fixed — *the bottleneck* |
| 8 | test rows quoted as they are not spelt (`architecture.md` ×3 rows of `launch_values.toml`; `pyscf.md`'s `the_deck.toml` row) | fixed — quoted as spelt |
| 9 | `job-contracts.md`: `resolve`'s layer words end *the stage*; the code writes *the stage's role* | fixed |
| 10 | `scheduler.md`: *a day of time limit* — measured | fixed — *wall time* |
| 11 | `job-request.md`: *out of time limit* | fixed — *past its time limit* |
| 12 | `transport.md`: *The five stages are ordinary stages* | fixed |
| 13 | `transport.md`: *A stage's runs … as every stage's* | fixed — *A swept stage's* |
| 14 | `task-setup.md` § 5.3's heading: *its five stages* | fixed — *the kind's five* |
| 15 | `stages.md`: *Walltime, memory and partition* left | fixed — *The time limit* |
| 16 | `asu-sol.md`: the example header's *wall time* on `-t` | fixed — *time limit* |

Tally: 16 = 16 fixed. After them, my sweep of every changed word whose sentence holds no calculation or scheduler word:
none other.

## Tests

No code changes but the version; no test is new or changed. The fast batch on the change: 8020 passed. After the fixes,
the 36 non-e2e files that read the touched chapters: 1388 passed. No e2e run: no page, script or style changed.
