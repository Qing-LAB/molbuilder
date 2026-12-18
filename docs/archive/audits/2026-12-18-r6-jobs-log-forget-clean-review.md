# 2.113.0 review record — `molbuilder jobs log`, `jobs forget`, `jobs clean`

Release 2.113.0 (2026-12-18). The person, on Sol: twelve job records an older molbuilder wrote — queue jobs whose cluster
was not recorded, which `jobs status` cannot ask about — kept on the list and their note said on every command: "jobs clean
time_stamp, with time_stamp meaning all finished/error record before that is cleaned up"; "your forget is fine for
individual id too"; and "some times it is hard to explore and find the correct slurm err/log files for each job".

**Cause.** A job's address went only once `status` saw it end; one it could not ask about stayed for ever, and nothing let
the person retire it. A job's scheduler files were named only inside each run's launch record, read by nobody but the run
door's ending.

## The change

1. `parse/dirs/job.py`: `_scheduler_folder` (one reading of where the scheduler writes, used by the ending and by)
   `scheduler_files` — a queue job's `(out, err)`, named by its scheduler kind.
2. `jobs_cli.py`: `log`; `forget`; `clean` (each job shown as `forget` shows it — its members read first — then asked once);
   `status` names each queue job's files; `_found`, `_asked` (confirm's words, every job's ledger) shared with `stop`; a
   sequence of groups' files from its own launch record.
3. `runrecord.stamp(moment)`; `joblist.forget`'s docstring; § 6.0a, § 5.3's verbs row, architecture floor 7, overview,
   project-layout (the manifest regenerated), conventions § 3; the changelog row.

## Review — one round of three readers (correctness, one-home, notes and tests), then a reader of the fixes

**Lesson:** a verb that removes what another verb reads must do that verb's reading first — `status` writes an ended run's
ending in the same look that removes its address, and a `clean` that skipped the look left the run reading *running* for
ever. And a second walk over the same records must refuse what the first walk refuses in words.

| # | finding | verdict |
|---|---|---|
| C1 | `clean` removed an ended job's address without its members' look | fixed — shown as `forget` shows it, the look first |
| C2/O1/N1 | `status` stopped at a `run.json` that does not read | fixed — passed over; its member's line says it |
| C3/O2 | a sequence's job before its first group: no files, a false refusal | fixed (the person's choice) — from the sequence's own launch record |
| O3/C4 | `_asked` rebuilt `confirm`'s words; stop's ledger answer changed; clean asked one ledger | fixed — `confirm(unanswered=)`, every job's ledger, stop's sentence restored |
| O4 | the scheduler's folder worked out twice | fixed — `_scheduler_folder` |
| O5 | the stamp format spelled twice; text comparison | fixed — `stamp_time`, `stamp(moment)` |
| O6/N2 | stale verb lists (§ 5.3, architecture, overview, the ledger's catalogue writer, project-layout) | fixed |
| O7/N5 | docstrings, help, `DATE`/`BEFORE`, local names, a comment | fixed |
| N3 | § 6.0a: a run on another host "never removed" | fixed — removed only on your word |
| N4 | § 6.0a: clean "with how it went" | fixed by C1 |
| N6 | changelog: stop's refusal | moot — restored |
| N7 | a test claimed both files, checked one | fixed |
| T | eight rules untested | fixed — six tests added or widened |
| F1 (fixes reader) | the unreadable-record test's `"200"` could match a temp path | fixed — `queue job 200`, and job 100's member *unreadable* |
| F2 (fixes reader) | a comment: files "named wherever a job is looked at" | fixed |

Tally: about 30 findings in (overlaps counted once) = 15 rows, all fixed.

## Tests — `tests/test_jobs_forget_clean_log.py`

| change | its test — where it fails |
|---|---|
| forget; nobody to ask removes nothing | `test_forget_removes_a_job_status_cannot_ask_about` — v2.112.2: no such verb |
| forget refuses a job going | `test_forget_refuses_a_job_still_going` — v2.112.2: no such verb |
| clean keeps a job going and a later one | `test_clean_removes_every_job_before_the_date_but_one_still_going` — v2.112.2 |
| clean reads local time | `test_clean_reads_the_date_in_this_machines_local_time` — v2.112.2 |
| clean's look; the ledger's `forgotten` | `test_clean_gives_an_ended_run_its_one_look_before_its_address_goes` — v2.112.2; round 1: `running == failed` |
| status past an unreadable record | `test_status_lists_every_job_past_one_whose_run_record_does_not_read` — a guard on v2.112.2; round 1: the error |
| log's files, last lines, `--err`; status names both | `test_log_names_a_queue_jobs_files_and_shows_their_last_lines` — v2.112.2 |
| not written yet; a run here | `test_log_says_a_file_not_written_yet_and_a_run_heres_folder` — v2.112.2 |
| a sequence before its first group | `test_log_names_a_sequences_files_before_its_first_group_starts` — v2.112.2; round 1 |

Untested: a queue job read *going* or *ended* by a real scheduler (the field tier's).
