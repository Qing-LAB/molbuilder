# 2.111.0 review record — the Run panel's Load chart, and the job's start and time limit up front

Release 2.111.0 (2026-12-17). The person's asks: *"a summary of the utils.csv when present to show the overall history
of loads of the system such that it helps to visually diagnose if parameters are set in optimial way"*; *"make the
summary text … clear about when the job started, how long it can run (wall time etc)"*; *"well integrated into the
existing UI … do not … handcraft code again and use existing support/rules/schemes"*. The design was shown and approved
(*"go ahead"*) before any code.

**Lessons, in the person's words where they gave them:**
- A design says where each fact comes from; the code took the time limit from another source than the design named, and
  only a reader caught it. Read the approved design back before calling a fact's door.
- A new unit, `h`, is a rule over every name a person writes (`delta_h` would have been refused): a framework table's
  row reaches past the feature it was added for. The data stayed in seconds; the chart draws hours.

## Decisions the person made during the review (2026-12-17)

- **The monitor writes its `[UTIL-BASIS]` line as its samples start too** ("Monitor writes it at start"), so a running
  job's Load chart says what 100 % is and draws its own memory limit.
- **A run here told its card's wall shows that wall** ("The wall it was told"): the limit is `MB_WALL_S`, the wall the run
  script tells its engine.

## Round 1 — six readers (correctness and one home per part, notes and tests, pages): 41 findings

| # | finding (readers) | verdict |
|---|---|---|
| 1 | a run picked off the ladder asked the route by the calculation root (pages, one-home B, correctness B) | fixed — the Load section asks by the record's own `load.samples_file` |
| 2 | the line under the chart showed `util_basis`, where the means came from (one-home B, correctness A/B, notes) | fixed — the monitor's `[UTIL-BASIS]` words, `basis_said` |
| 3 | a running queued job's memory drawn against the node's (correctness A, one-home A) | fixed — the person's decision: the basis line at the monitor's start; the node's memory only for a run here |
| 4 | the time limit read from `MB_WALL_S` against the design's launch record (one-home A, notes, correctness A) | decided by the person: the wall the job was told; notes made true |
| 5 | `load_of` recomposed the record's memory limit, node memory and basis (one-home A/B) | fixed — the route serves samples and iterations; the chart reads the rest from the record |
| 6 | the page re-spelled the monitor's column names (one-home A/B) | fixed — the server names each curve by its chart-table tag from `monitor_log.CSV_*` |
| 7 | a bare `elapsed_s` from the monitor's first sample; two names for one epoch (one-home A, correctness A) | fixed — `monitored_elapsed_s`, derived once in `load_of` |
| 8 | the unit `h` changed every name ending `_h` (one-home A, correctness A) | fixed — reverted; seconds kept |
| 9 | a run stopped by a signal lost its time limit from the closed line (pages, correctness B, notes) | fixed — *its 4h time limit* |
| 10 | the route's refusal drawn raw (pages, one-home B, correctness B) | fixed — through `status.set` |
| 11 | `test_siesta_stopped_run_e2e.py` asserted four sections (one-home B, notes) | fixed — five where a run has samples |
| 12 | stale text: four sections, twelve charts, § 2.5 lists, the closed line's words, the zoom reset, colour by device, the test map, `parse.md` parts table, `run-reports.md`, `running-a-job.md`, `job-contracts.md`, `web-api.md`, `execution/architecture.md` § 3.2, `wrapper_log` notes, the CSS rules' place (all) | fixed |
| 13 | small copies: the route's path-to-folder lines, `timing_of`/`iterations_of`, the timing-file lookup, the record's time keys, the refusal's file name (one-home A) | fixed |
| 14 | the route test compared with the same functions (notes) | fixed — against the run's own `util.csv` and timing file |
| 15 | the chart redraws with each scan (pages) | said — § 3a |

## Round 2 — four new readers (correctness, one home, notes and tests, pages): 20 findings

| # | finding (readers) | verdict |
|---|---|---|
| 1 | the hover box white with faint text (pages) | fixed — the theme's `hoverLabel`, the bench chart's copy removed |
| 2 | the time axis: one tick on a short run, seconds in the hover header, ticks fixed (pages, correctness) | fixed — drawn in hours; the Export's seconds through `data()` |
| 3 | the basis words repeated the sizes in the monitor's spelling (one-home) | fixed — the words less the two sizes |
| 4 | a file picked from the same scan redrew the chart (pages) | fixed — no redraw for the record the panel holds |
| 5 | `monitored_elapsed_s`'s homes unnamed (one-home, correctness, notes) | fixed — P-T3 table and time map |
| 6 | notes not moved: monitor comment, `scheduler.md`, lifecycle diagram, `parse.md` § 5d.2, step 17, `job-contracts.md`, `wrapper_log`, route docstring, the example's epoch, `timing_of`'s wording, § 2.5 palette (all) | fixed |
| 7 | `ENGINE_WALL` beside the time keys (one-home) | fixed — the keys take it |
| 8 | the server's words flattened before the one renderer (one-home, pages) | fixed |
| 9 | two chart-table names sharing one concept's words (one-home) | fixed — distinct long names (a mean against a sample) |
| 10 | no test of the ladder pick; the reader test with one basis line; the walled rows' values; the Export (pages, notes) | fixed — four tests |

## The reader of the last fixes: 2 findings

| # | finding | verdict |
|---|---|---|
| 1 | § 1.2 and `chart-export.js` gave `data()` only to curves Plotly does not hold, not to the Load chart's hours | fixed — one clause in § 1.2's table and text and in the module's header; the ladder test in § 10's map |
| 2 | two of round 2's fixes untested: the time drawn in hours, a same-scan pick keeping the chart | fixed — two checks in the panel test |

## The tally

- Round 1: 41 = 40 fixed + 1 said. Round 2: 20 = 20 fixed. The last fixes: 2 = 2 fixed. All: 63 = 62 fixed + 1 said.

## Tests

| change | its test — where it fails on 2.110.2 |
|---|---|
| the record's job start and time limit | `tests/test_wall_reaches_the_engine_e2e.py::test_the_record_says_when_the_job_started_and_its_time_limit` — `None == 20` |
| the closed line, the Load lanes, the reference line, the basis words, the Export | `tests/test_siesta_optimization_run_e2e.py::test_the_run_panel_says_when_the_job_started_and_draws_its_load` — no *started* |
| the route against the run's files | `…::test_the_runs_load_is_its_samples_and_the_iterations_its_mean_is_taken_over` — 404 |
| a ladder pick's own Load | `…::test_a_run_picked_off_its_ladder_draws_its_own_load` — no Load section |
| a run here's wall, in the line and in Computation | `tests/test_wall_reaches_the_engine_e2e.py::test_the_run_panel_says_the_wall_a_run_here_was_told` — the line without the limit |
| the basis line at the monitor's start | `tests/test_monitor_watches_a_live_run_e2e.py::test_a_run_still_going_states_what_its_percentages_are_a_fraction_of` — no line before the close |
| the reader of two basis lines, the words less the sizes | `tests/parse/test_instruments.py::test_what_the_monitor_writes_its_reader_reads` — no `basis_said` |
| five sections | `tests/test_siesta_stopped_run_e2e.py::test_the_run_panel_says_what_ran_and_why_it_stopped` — a changed expectation |

## Untested

The live closed line's *left of its time limit* (a queued job running here has none; the page's count read in the
browser only); a GPU run's curves (no NVIDIA GPU here; `load_of` read on a two-GPU sample by a reader); a run of points'
point at work's Load (no road run of points opened in the browser for it); the chart's look at 600 px — legend, lane
titles, hover — seen in the browser walk only.

## Checked

The fast batch, 8020 passed. The e2e files this release's roads touch — `test_bench_summary_inspector_e2e.py`, `test_siesta_stopped_run_e2e.py`, `test_monitor_watches_a_live_run_e2e.py`, `test_siesta_relax_run_e2e.py`, `test_the_road_on_real_runs_e2e.py`, `test_wall_reaches_the_engine_e2e.py`, `test_your_own_lines_e2e.py`, `test_vibration_e2e.py`, `test_monitor_start_is_logged_e2e.py`, `test_siesta_optimization_run_e2e.py`, `test_transport_on_a_real_junction_e2e.py` — 367 passed, 2 skipped (the GPU vibration tests: no NVIDIA GPU here).
