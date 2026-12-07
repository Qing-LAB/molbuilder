# F12 fix 57 (R4's describe pages, part 2, release 1, 2.100.1) — the review

**Verdict: closed with 2.100.1.** `r2-10`'s describe-page findings whose fix changes what the server answers, and the
pages that read it, surveyed against 2.100.0 first (all open but F10's read ceiling, done in 2.99.3): F16 a state's
short id; the Slab panel's growth and stacking defaults; F10's rest (the range window, the binary refusal's flag, the
store's window of saves); F12 the channels file's mode in the doctor's sentence; F13 the channels recipe composed once;
F8 Task setup's file names; F7 the stale citations; F17, F18 the structure suffixes and the name rule in words. The
person's decisions (2026-12-06): "The original roadmap: R4 part 2 next"; F12 "The doctor's sentence"; F18 "One served
phrase, keep the early check". Release 2 (F20–F22, F25, F26, T1, T3, T5) follows.

The lesson: **a search for a citation searches every spelling** — `stages.md § 6.9` was re-pointed in 22 places (15 in
the code, 7 in the tests) and `stages.md 6.9`, without the sign, stayed in three (`coding-slips.md`: every spelling).

## Round 1 — 3 readers (correctness, pages, notes-and-tests)
Correctness (C), pages (P), notes and tests (N). Explained to the person before any fix.

| id | finding | verdict |
|---|---|---|
| N-1 / C-2 | `web-api.md`'s channel routes named `mode`, gone; `mode_finding` unsaid | fixed |
| N-2 | three `stages.md 6.9` citations left (no §); notes and the `notify-token --channel` help placing `notify` in `task.json`, a description | fixed — `job-request.md` § 3.5; `job-request.json`, the job request; This machine's template the same |
| N-5 / P-1 / C-1 | `projects.md` § 5's "every sentence … composes": the two Load tooltips, Spectrum's frame-set hint, the Slab and Transport pickers spelled suffixes | fixed — composed from the header's values and the template context; the row lists them |
| N-3 / P (leftover) / C-3 | the preview's comment for the removed `PAGE_BYTES` | fixed — removed |
| N-4 / P (leftover) | the sender's door: `next` "the words", a function now | fixed |
| P-2 | Task setup's note "the page spells none" — its template spells three | fixed — narrowed to the script |
| P (leftover) | `_fs.names.handover` stored, never read | fixed — dropped |
| N-6 / P (leftover) | `NAME_WORDS`' § 4.1 (§ 5); "30 saves" in a comment; the pairing comment without the new values; the growth/stacking pairing unstated at the owner; `workspace.md`'s missing word; the slab test's citation, the slab row silent on unsaid choices | fixed |
| C-4 | `placement.__all__` without `notify_channels_finding` | fixed |
| N (untested) | This machine's warning on the page; the hand-over's `task_name`; the header's two values and the status line's window | fixed — three tests, each failing on 2.100.0 at its check |
| N (untested) | the history row's parent id; Task setup's save line on a hand-over | left as is — guards: the row reads the served `parent_short`, which the route test pins; the save line's sentence is not reached on the hand-over road (the proposal counts as an edit) |
| N (test) | the sidebar's placeholder test failed on 2.100.0 at an import (`NAME_WORDS`) | fixed — the chapter's phrase, literal; the header test the same |

Tally (counted from the table): 12 rows — fixed 11, left as is 1.

## Tests
- Failing on 2.100.0 at their checks: `test_checkpoint_routes.py`'s fork (`parent_short`); `test_web_files.py`'s binary
  read, and the header's values; `test_notify_setup_api.py`'s mode finding, recipe and the state's fields;
  `test_this_machine_e2e.py`'s loose file; `test_task_setup_tab.py`'s hand-over `task_name`; `test_sidebar_e2e.py`'s
  placeholder.
- Guards: `test_slab_route.py`'s unsaid growth; the preview's binary notice; the retract sentence's window; the
  hand-over's next words; `test_transport_describe_request_js.py`'s door (its harness only).

## The reader of the fixes — 1 new (notes and tests)
Its findings explained to the person before their fix.

| id | finding | verdict |
|---|---|---|
| F-1 | N-2 half fixed: `notify-token`'s refusal, Task setup's notify card, two server refusals and many notes still placing the notify settings in a description, `task.json` | fixed — the job request, `job-request.json`, in each |
| F-2 | template sentences still spelling suffixes: the Molbuilder Load card's hint, Transport's three, the overview's source pair, the Results list | fixed — the template context's values |
| F-3 | the record's "15 places": 22 (15 in the code, 7 in the tests) | fixed |
| F-4 | the changelog's suite sentence hid the one failure | fixed — said |
| F-5 | three test notes naming a page failure a route test cannot see | fixed — what each catches |
| F-6 | the project README's own wording of the name rule | fixed — `runfiles.NAME_WORDS` |
| F-7 | `checkpointing.md`'s example cutting ids by hand | fixed — `short`, `parent_short` |
| F (untested) | the issued-key box; Task setup's *Nothing unsaved* line; the structure card's line with nothing picked; the history panel's name label | fixed — four page checks (the name label failing on 2.100.0 at its check, the other three guards) |

Tally (counted from the table): 8 rows — fixed 8.

