# 2.112.0 review record — the benchmark's own queue and time limit

Release 2.112.0 (2026-12-18). The person: "very often bench is intended to test mpi, gpu, etc to see best resource for
the computation task and it is intended to be shorter and run on a queue that is typically aimed at this purpose so the
waiting is short but it is different from the main queue for actual calculation. currently when setting up the task, the
bench and the actual prep uses the same queue and the same wall time. we need a revision that allows bench to specify
the test/bench env/time vs production queue." The design chosen ("Bench card gets its own"): `bench_allocation
{time, domain}` beside `allocation`, written by two rows on *What to measure*, each blank the queue card's.

**Cause.** `allocation` (the queue card) was the calculation's ask and the benchmark's; a production run differed only
through a run card's own `time`/`domain` rows, which the page shows only once stated — so in practice one queue and one
time limit served both lanes, inverted from how a person reads the page (the queue card read as the run's).

## The change

1. `job_request.py`: `bench_allocation` read (its keys `LANE_ASKS`, each through `read_lane_ask`, the lane's words), held
   and written; another key said to a reader and refused to an acting verb, naming `allocation`; `bench_lane()`.
2. `prep_inputs.fold_allocation(…, chosen_said=)`: the benchmark's lane laid over the allocation as the run card's is,
   said as `BENCH_CARD`; `template.SAID`'s words for it; `prep.py`'s benchmark path and `bench_inputs` fold it.
3. `placement.launch_refusal`: a benchmark's missing queue or time limit names *What to measure* too.
4. The plan card's benchmark line (`build.py`) shows the benchmark's folded ask.
5. The page: *What to measure*'s two rows (`task_setup.html`, `viewer.js` `renderBenchAsks`, `applyBenchAsksToDoc`,
   `benchAsk`), redrawn when the queue card or the machine changes; the fit asked on the benchmark's queue.
6. The run card rows' help (`LANE_ASK_ROWS`) no longer says the benchmark keeps the calculation's.

## Review — two readers (correctness and pages; notes and tests): 15 findings

**Lesson:** a new lane in an old rule leaves the rule's restatements behind — the ladder's own table, the worked
example, the machine chapter, the source lists and a printed help line each said the old order. A change to a ladder
greps every place that states it, the examples first, since a person copies those.

| # | finding | verdict |
|---|---|---|
| C1 | the two rows reappeared on a calculation whose benchmark is refused (transport, a PySCF kind without one) | fixed — hidden with the refusal |
| C2/N3 | picking the benchmark's queue did not redraw the live fit | fixed — the write returns its promise and the fit is asked again |
| C3 | a machine with no queues left the previous machine's in the benchmark's list | fixed — `setMachine` redraws the rows |
| C4/N1 | `prep --domain`'s and `--time`'s printed help, the ladder's table row and fold sentence (`architecture.md` § 5.2), `scheduler.md` R8 and § 5.1, `generator.md` § 4.1 and *The four acts*, `submission.md`, three code notes: the old order | fixed |
| N2 | the worked example and the Sol chapter put the benchmark's queue in `allocation` and the run's on a run card | fixed — `allocation` the run's, `bench_allocation` `htc` for an hour |
| C5/N6 | the source *the benchmark's own (What to measure)* missing from five lists of sources and two notes | fixed |
| N7 | `bench_allocation` missing from the job request's key lists, its doors table (`bench_lane`), the stages chapter, two Task setup sentences, and "the queue picked" (`job-request.md` § 7, `web-api.md`) | fixed |
| N10 | the chapter and the changelog named `--partition`/`--qos`/`--time`; the header prints `-p`/`-q`/`-t` | fixed |
| N8 | this record's test table misstated two failures on 2.111.4 | fixed below |
| N4 | the benchmark's row pinned the header, not the grid's fit queue | fixed — *1 kept on debug* in its `said` |
| N5 | the plan card's line and the refusal naming *What to measure*, marked untested, each had a cheap test; § 7.1's sentence untrue for the benchmark's line | fixed — a prep-plan route test, a refusal row, a row that a run never reads it; § 7.1 |
| N9 | the binding case written `"64G"`; two test notes predating the benchmark's lane; a stray run of spaces | fixed |
| — | the page test did not check the rows are drawn back from the file | fixed — the folder opened again |

Tally: 15 = 15 fixed (the two readers' overlapping findings counted once each, 13 rows).

## Tests

| change | its test — where it fails on 2.111.4 |
|---|---|
| the record reads and writes `bench_allocation` | `tests/test_job_request_allocation.py::test_the_benchmarks_own_queue_and_time_limit_round_trip` — no such field (`AttributeError` at the rule's first assertion) |
| memory and binding are the calculation's | `…::test_the_benchmarks_memory_and_binding_are_the_calculations` — the key said as unknown (*did you mean 'allocation'?*), without the phrase *the calculation's (`allocation`)*, at its assertion |
| `prep bench` sends the benchmark's own, its grid fit there | `tests/data/launch_values.toml`, *a benchmark's own queue and time limit are its shelves', over the calculation's* — `prep bench` refuses the unknown key, before any header check; with the fold reverted in the tree (the reader's mutation) it fails at its `said` |
| the refusal names *What to measure* | the row *…a benchmark's time limit stated nowhere names the What to measure card* — at its `refused` (the reader ran it on 2.111.4) |
| a run never reads it | the row *…and a stage's run never reads the benchmark's own queue and time limit* — a guard |
| the plan card's line | `tests/test_task_setup_tab.py::test_the_plan_cards_benchmark_line_is_the_benchmarks_own_queue` — on 2.111.4 the route refuses the key (400); with the fold reverted, at its assertion (the reader's mutation) |
| the page's two rows, saved and drawn back | `tests/test_task_setup_prep_e2e.py::test_the_benchmark_states_its_own_queue_and_time_limit` — no row (its wait times out) |

## Checked

Before the round: the fast batch, 8025 passed; the e2e files on the benchmark's and Task setup's roads
(`test_task_setup_prep_e2e.py`, `…records_as_edited…`, `…one_folder…`, `test_pages_no_js_errors.py`,
`test_bench_summary_inspector_e2e.py`, `test_the_road_on_real_runs_e2e.py`), 81 passed. After the fixes: the changed
tests, 160 passed; the fast batch, 8028 passed; the Task setup e2e files and the page check, 60 passed. Every new test seen
failing on 2.111.4 as the table says. No second round: the round's fixes are page lines, sentences and tests, each
checked by the reruns.

