# 2.114.0 review record — one job's messages off or on, while it runs

Release 2.114.0 (2026-12-18; written as 2.113.1, made a middle-number move by the person's choice — a new verb). The
person: "is it possible to turn on/off the monitor sending messages to channels feature? … in real time under either cli or
under result tab"; "a touch or something could flip it easily so the monitor script would sense it?"; "Is that for a
selected job? That's what I need, not a global switch". This release: the file, the monitor's check, `jobs notify`; the
Results tab's switch is the next.

**Cause.** A run's channels were fixed when its monitor started — the job request's `notify` block and the machine's
channels file — and nothing a person did while it ran reached the monitor short of stopping it.

## The change

1. `runfiles.NOTIFY_OFF_FILE` (`notify-off`) and its catalogue row (a person's source, beside `notified.json`); the
   manifest regenerated.
2. `runrecord.notify_off_path`, `notify_off`, `set_notify_off`.
3. `monitor._fire(..., where=)`: with the run's `notify-off` there, nothing sent, the off line in the log; both callers pass
   the run's folder and their log; each event still recorded.
4. `jobs notify <id> off|on` (each of the job's runs, `_run_folders` shared with `_scheduler_files`; a run not on disk said
   and passed over; the ledger).
5. `run-reports.md` § 3.0a and the sentences, tables and lists that name channels, the log's lines and the doors;
   `job-system.md` § 5.3, § 6.0a; architecture floor 1, floor 7, § 3.2; runs-of-points' readers; conventions § 3.

## Review — one round of three readers (correctness, one-home, notes and tests; interrupted by the usage limit and resumed), then a reader of the fixes

**Lesson:** a dispatch's new rule is tested through its callers, never the dispatch alone — the direct test passed while the
run-of-points caller, never handed its log, sent the switch's line to the job's output; and a claim about "a monitor started
before" is about where the monitor comes from, which is prep.

| # | finding | verdict |
|---|---|---|
| 1 (all three) | the `notify` verb's off line on stdout, none in the run's monitor log | fixed — the verb passes its log |
| 2 (notes) | "a monitor started before 2.113.1" untrue: prep writes the monitor into each run | fixed — *a run prepared before 2.114.0*; the help's copy dropped |
| 3 (correctness) | `jobs notify` with a run not on disk crashed partway | fixed — said and passed over |
| 4 (one-home) | the job's run folders spelled twice | fixed — `_run_folders` |
| 5 (one-home, notes) | the quoted line not verbatim; § 2.5's row; channel sentences; tables and lists of doors; `__all__` | fixed |
| 6 (one-home) | the row: no `only`, `kind` record | fixed — `source`, `only` |
| 7 (all) | the ledger's wording in four places | fixed |
| 8 (notes) | a new verb is a middle-number move | fixed — 2.114.0, the person's choice |
| T (correctness, notes) | the monitor test called `_fire` directly | fixed — the watch loop's and the verb's own tests |
| F1 (fixes reader) | § 3.0a: a point monitor's off line is in the point's log, not the root's | fixed |
| F2 (fixes reader) | the verb's channel failure moved from the job's output to the run's log — unlisted | fixed — the changelog says it |
| F3 (fixes reader) | the point monitor's road untested | fixed — `test_a_points_monitor_looks_for_the_switch_in_its_runs_folder`; the verb test checks stdout too |
| — (one-home) | a sequence's runs a launch could not add to the address | left as is — a failure path's corner, by the person's triage rule |

Tally: about 25 findings in (overlaps counted once) = 13 rows: 12 fixed, 1 left as is.

## Tests

| change | its test — where it fails on v2.113.0 |
|---|---|
| a run's monitor sends nothing, records, says so | `tests/test_monitor_notify_policy.py::test_a_run_switched_off_sends_nothing_from_its_monitor` — at `heard == []` |
| a run of points' steps alike, in the run's log, not the output | `…::test_a_run_of_points_switched_off_sends_nothing_from_its_steps` — at `heard == []` |
| a point's monitor looks in its run's folder | `…::test_a_points_monitor_looks_for_the_switch_in_its_runs_folder` — at `heard == []` |
| `jobs notify` sets and takes away the file in one job's runs | `tests/test_jobs_forget_clean_log.py::test_notify_switches_one_jobs_messages_off_and_on_in_its_runs` — at its exit code (no verb) |

Untested: a `touch` on a login node seen by a compute node over a shared filesystem (the field tier's).
