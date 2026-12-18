# 2.112.2 review record — `summarize bench` names the next step; three helps made true

Release 2.112.2 (2026-12-18). The person, on Sol, a benchmark's shelf refused by its queue's submit limit and
`summarize bench` ending *"no winner: no finished, timed trial to rank (1 queued, 1 running) -- launch the trials and
summarize again"*: "cli should provide some assistence (unsubmitted, pending, running, finished) when summary looks at
those and provide some cli command that would contineu submission"; and "make sure help of all verbs used in cli now is
also kept up-to-date" — an audit of the 62 commands' help (14 findings), three of them on these verbs.

**Cause.** The benchmark's next step had one composer, `jobset status`'s (`runstatus._sweep_next`), which `summarize`
never asked; the verdict carried a next step of its own, without a command, untrue of trials already launched or failed.

## The change

1. `bench/result.py`: the *no finished, timed trial* verdict is the census only.
2. `runstatus.sweep_next` (renamed, public): the sweep's step, said by `status` and now by `summarize bench`.
3. `summarize`: while a trial has not ended — winner or not (the person's choice) — the output ends with that step;
   decided once at the verb (`ending`), printed last by `summary_text`.
4. Help: `KIND_WORDS_EPILOG` (the words after the kind, one text for `prep`, `launch`, `summarize`); `launch --group` the
   number the group was prepared in; `launch` names a benchmark's trials; `TIME_HELP` and `probe` state a benchmark's
   queue and time limit in `prep --domain`'s order.
5. `job-system.md` § 7, § 7.1; the changelog row.

## Review — one round of three readers (correctness, one-home, notes and tests), then a reader of the fixes

**Lesson:** a help that copies the chapter's grammar drifts from it at the first paraphrase — *(`'#3'`, `03_tight`)*
read as two spellings where the chapter says *the NN of `03_tight`*. A help states the grammar in the chapter's words.

| # | finding | verdict |
|---|---|---|
| Q (correctness) | a winner with a trial still pending (a refused shelf) named no launch | fixed (the person's choice: winner or not) |
| 1 (all three) | the epilog's `03_tight` is refused as a stage | fixed — *the NN of `03_tight`* |
| 2 (all three) | the epilog under the TIME comment block | fixed — moved above it |
| 3 (three) | § 7's verdict sentence untrue of the mismatch verdict | fixed — *with no finished, timed trial* |
| 4 (one-home) | § 7 restated `generator.md` § 4.3a's refused-shelf rule | fixed — a pointer |
| 5 (two) | the changelog credited `probe` with an order it did not state | fixed — `probe` states it |
| 6 (one-home) | one rule's halves in two places | fixed by Q — one condition at the verb |
| 7 (one-home) | § 7.1 said the readers differ only in what they do with the record | fixed — the terminal reads the sweep's status for its step |
| 8 (two) | the test changed the person's words; it asserted an old sentence's absence | fixed — verbatim; the verdict line exact |
| 9 (one-home) | `sweep_next` beside a parameter `sweep_step` | fixed — one name |
| T (notes and tests) | the person's road untested | fixed — a refusing queue's test |
| F1 (fixes reader) | § 7's winner bullet *"ends with that step"* contradicted *winner or not* | fixed — *names that step — and after it … the sweep's own* |
| — | the plan's *"the page's card by the same rule"* | not done, by decision: the card is live per trial and no chapter asks it for a next step |

Tally: 19 findings in (overlaps counted once) = 13 rows: 12 fixed, 1 not done by decision.

## Tests

| change | its test — where it fails on 2.112.1 |
|---|---|
| the verdict is the census; the sweep's step ends a verdict-less summary | `tests/test_prep_bench_fold.py::test_a_verdictless_summarize_prints_no_report` — at its exact verdict line (the old tail) |
| a refused shelf's trials are sent by the line `summarize` names | `…::test_a_refused_shelfs_trials_are_sent_by_the_line_summarize_names` — at `len(submits) == 1` (no launch line) |
| the helps | read against the chapters by the readers; `tests/test_cli.py` a guard (every command a help names exists) |

Untested: a winner with a trial unended (a finished, timed trial needs real runs; read from the code and composed by the
fixes reader on a really prepared sweep).
