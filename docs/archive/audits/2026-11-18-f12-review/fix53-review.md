# F12 fix 53 (the reports clean-up, 2.99.0) — the review

**Verdict: closed with 2.99.0.** The user, 2026-12-05: "Can we have a clean up button to remove old record?" — chosen:
"Older than N days", "Admins only". On the This machine tab an admin removes the reports sent more than a number of
days ago, every person's and the rotated files, after a first click that only counts; anything else cancels it
(`this-machine.md` § 4.2, its developer part written before the code).

The lesson: **a rule a second door needs is asked of its owner, not written again** — the clean-up's own reading of "a
line that does not read" counted one more report than the list showed.

## Round 1 — 3 readers (correctness, pages, notes-and-tests)
Correctness (C), pages (P), notes-and-tests (N). Explained to the user before any fix; the user: "Anything else",
"No reports kept.", "Yes, apply them".

| id | finding | verdict |
|---|---|---|
| P-1 | the arm stood until the days changed, where the page's Remove is cancelled by anything else | fixed — anything else cancels it, both ways (the user's choice) |
| P-2 | a count answered after the days changed armed the old days | fixed — dropped |
| P-3 | "1 days"; "they" for one report | fixed |
| P-4 | "Nothing received yet." after a clean-up that removed every report | fixed — "No reports kept." (the user's choice) |
| P-5 | the developer row did not say what disarms, nor name `ui-contract.md` § 11; § 11's list lacked the clean-up | fixed |
| P-6 | no page check draws the row for an admin | left as is — untested: no page test signs a browser in; checked by hand on the user's tab, the count only |
| C-1 / N-3 | "never lost to the rewrite" held only once the person's writer existed | fixed — the writer always taken, made when absent |
| C-2 / N-2 | the clean-up's own reading of a line that does not read removed a line the list skips | fixed — one rule, `reports.report_of`, asked by both |
| C-3 / N-5 | `admin.py`, `app.py`, the access chapter's glossary and table, `deployment.md`: two consumers where there are four, no row for the clean-up | fixed |
| N-4 | `notify.py` and `notify_setup.py` called the listener's module append-only | fixed — the admin's clean-up named as its one other writer |
| N-6 | `run-reports.md`'s "§ 4.2" pointed into its own chapter | fixed — linked to `this-machine.md` |
| N-1 | nothing tested a person whose every report is old: their own file must be emptied, not deleted | fixed — a test; the reader's mutation (deleting it) fails it |
| N-7 | the new tests' notes said the rule, not the failure they catch | fixed |
| N-8 | no page check that a non-admin sees no row | fixed — the empty-list page test checks it |
| N-9 | the path rule's text without `dry`; two spellings of the days refusal; 0 days untested | fixed — a test of 0 days |
| C (question) | a server with no sign-in has no admin, so no clean-up | left as is — the user's server signs in |

Tally (counted from the table): 16 rows — fixed 14, left as is 2.

## The reader of the fixes — 1 new
Its findings explained to the user before their fix.

| id | finding | verdict |
|---|---|---|
| F-1 | the access chapter: "six questions" over seven rows, the notebook no longer "the fifth gate" | fixed — seven; the clean-up's row after the notebook's |
| F-2 | "anything else cancels it" — opening a report card did not | fixed — any other click or typing on the tab cancels it, as the user chose |
| F-3 | a channel's "Click again to remove" sentence left after the clean-up cancelled its arm | fixed |
| F-4 | the access chapter's diagram and § 5's "both questions" | fixed |
| F-5 | the reports reader's, `units`' and `parse.md`'s notes omit the clean-up | fixed |
| F-6 | `run-reports.md`'s file table names the listener as the reports files' only writer | fixed |

Tally (counted from the table): 6 rows — fixed 6.

## Untested, said
The page's two clicks for an admin (no page test signs in) — checked by hand on the user's tab: the first click counted
252, then 253 for one day, and removed nothing; typing in the filter, and opening a report card, cancelled it.
