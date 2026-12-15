# Review record — the jobs verbs named where a person looks (plan § 1), built in 2.109.1

**Lessons.** *Point at the verb that exists; never add its copy* (the person, 2026-12-06: "i don't think we need
another add to jobset which would be duplicated work") — no `jobset stop`: the calculation's own verbs name
`molbuilder jobs status` and `molbuilder jobs stop N`, and only where `jobs stop` stops it. *A check added to a shared
question changes every asker* — the run-has-ended check, put inside the one question the launch's walk asks too
(`warm_takes_nothing`), changed the walk's refusal and its reads; the fast batch and the reader of the last fixes showed
it. It belongs where the sentence about a future launch is composed (`relaunch_said`), asked last, with the state its
caller already read. *Read the whole page a sentence lands on* — Task setup's *Continues from* column said warm beside
the Prep card's cold sentence on the same page; the full-text reader found it, no part reader did.

**The request** (the person, 2026-12-06): "i think we should provide message in the returned jobset status or launch
so that the user knows the jobs verbe for the other operation. i don't think we need another add to jobset which would
be duplicated work". 2026-12-09 (the round-5 reader's note f, the person's to do after 2.102.0): a run of points whose
job ended before it left any file to continue from — `jobset status` printed the plain launch, which launch refused
naming `--cold` (R-L17).

**The person's decisions, in order** (2026-12-14): the design written into the contract, then the code ("yes, go
ahead"); the full review program; 2.109.1 reviewed alone, R4's four remaining areas one release with one review at its
end ("yes, go ahead"); after the full-text pair, Task setup's *Continues from* says the cold sentence ("go ahead, yes on
the column"); the correction after the reader of the last fixes ("go ahead"); the state handed in and the notes
completed after the correction's reader ("go ahead"); the two notes made exact after the final reader ("go ahead").

**Readers.** Round 1 (three: correctness and one-home on the jobset code, notes-and-tests); round 2 (three new); the
full-text pair; a discipline reader; a reader of the last fixes; a reader of the correction; a reader of the final
fixes.

## Round 1 — findings and verdicts

| finding | verdict |
|---|---|
| C1/NT1 the next step offered `molbuilder jobs stop N` for a run waited on at its terminal, which `jobs stop` refuses | fixed: `joblist.Job.waited_on`, asked by `jobs stop` and the next step; a run waited on gets `jobs status` alone; the contract's running row and § 6.0a say so |
| C-note/OH2/NT4 *A failed group's line* said the cold case for any run of points; the code needs a point that continues | fixed: `runs-of-points.md`'s words, in the paragraph and the R-L17 row |
| OH1/NT6a the R-L17 row did not name the check its decision moved to | fixed: `materialize.continuation_files`, `continuation.warm_takes_nothing` |
| NT2 prep's preview sentence had a cheap road | fixed: a prep test, two rows, failing on 2.109.0 |
| NT3 the cold test compared status's lines, not its words | fixed: it asserts the sentence |
| OH3 the sentence's facts composed in prep and in status | fixed: one composer, `continuation.relaunch_said` |
| OH4 *to stop it:* spelled twice in `submit._go` | fixed: `submit._to_stop_it` |
| OH5/NT5 docstrings missing a caller (`warm_takes_nothing`, `warm_left`, `joblist.holding`) | fixed |
| NT6b the R-L17 test sits in `test_walk_script.py` | left: R-L17's home before this release |
| NT guards (pass on both releases) | left: they pin nothing new; the warm side is pinned on a real run (`test_siesta_stopped_run_e2e.py`) |

## Round 2 — findings and verdicts

| finding | verdict |
|---|---|
| R2OH1 `StageStatus.relaunch_continues` read by nothing since round 1's composer, its note false | fixed: the field, its note and `_job_status`'s column removed |
| R2OH2 `warm_takes_nothing` asked twice in one status answer | fixed: `relaunch_said` returns `(words, cold)` |
| R2NT1 the queue-job case of the running row untested; `Job.waited_on`'s `how == "here"` half unpinned | fixed: a third row, its records by the product's own writers |
| R2OH3/R2NT2/R2C1 doors no document named (`relaunch_said`, `warm_takes_nothing`, `Job.waited_on`, the jobs line's composer) | fixed: `architecture.md` floors 1 and 4 and § 3.2; `job-system.md`'s next-step note and words row |
| R2NT2 docstrings missing a caller (`continuation_files`, `point_done`, `jobs_as_typed`) | fixed |
| R2NT3 the contract's example named job `4182` for a run here; the no-address list missed "its address not written" | fixed: `qlabsrv-312877`; the third way named |
| R2OH4, R2OH5 `held` with two meanings; `jobs_cli._shown` read the raw field | fixed |
| R2C2 `test_siesta_stopped_run_e2e.py` expects the warm sentence on a real stopped run | watched at the e2e run (below) |

## The full-text pair and the discipline reader

| finding | verdict |
|---|---|
| A1 prep of a launched group while its run goes said *its latest run left nothing … `--cold`*, into STAGE-PLAN.md too | fixed: cold is said of a run that has ended (its final form below, after the reader of the last fixes) |
| B1 Task setup's *Continues from* said warm beside the Prep card's cold sentence | the person: "yes on the column" — the column says the cold sentence; `task-setup.md` § 5 |
| A2/B2 `Job.waited_on`'s note said no line offers `jobs stop` for it; `held_why` does, for a sequence's job | fixed: the note says the next step does not; `held_why` older than this release, as it was |
| D2 the person's 2026-12-06 words quoted nowhere in the contract | fixed: § 6.0a's heading note |
| B nits: "asked here once"; `relaunch_words(takes_nothing=)`'s default for nobody; `runs-of-points.md` § 3 and § 6 named no door | fixed |
| D5 `warm_takes_nothing`'s note and § 3.2 named status as asking it directly | fixed: status, prep and the column through `relaunch_said` |
| D1 a `restart: clean` stage's edge untested | fixed: a guard row (*it starts over*), failing with the gate removed |
| D3 the running row's no-job fallback untested | fixed: a guard row (a run sent from another machine) |
| D4 `jobs stop`'s refusal of a run waited on untested | untested, said: its answer unchanged, now asked through `Job.waited_on`, which the status row pins |

## The readers after the last round

| finding | verdict |
|---|---|
| L-F1 the ended check inside `warm_takes_nothing` changed the walk (its refusal for a run still going, its reads) and broke `test_raman_order.py`; the column read a run twice | fixed (the person's yes): `warm_takes_nothing` as the walk asked it in round 2; the check in `relaunch_said`, asked last; the column asks `relaunch` first |
| L-F2 three notes named two users of the sentence | fixed: the column named |
| K-F1 the state still read twice where warm would take nothing so far (every run still going before its first file) | fixed (the person's yes): `relaunch_said(…, state=)`, the column handing in `relaunch`'s reading, status `bad.state` |
| K-F2 notes said half the rule (cold = takes nothing *and* ended) | fixed: the notes and the words row say both; a run still going is said in its kind's words |
| K test: the column's still-going case untested | fixed: a row, failing with the column handing in a wrong state and with the ended check removed |
| N-1 two notes said the column says the whole sentence; it says the cold one alone | fixed (the person's yes) |

## The end-to-end run

The e2e files whose roads the code touches, run last on the final tree: `test_siesta_stopped_run_e2e.py`, `test_a_stage_that_has_run_e2e.py`,
`test_transport_on_a_real_junction_e2e.py`, `test_siesta_optimization_run_e2e.py`, `test_pyscf_relaxation_outcome_e2e.py`,
`test_sequence_of_groups_e2e.py`, `test_siesta_vibration_e2e.py`, `test_the_road_on_real_runs_e2e.py`,
`test_the_viewers_follow_a_real_run_e2e.py`, `test_wall_reaches_the_engine_e2e.py` — 395 passed, 1 skipped (no NVIDIA GPU
here). Round 2's watched test, `test_siesta_stopped_run_e2e.py::test_status_says_what_launching_it_again_does`, passed: the real
run stopped at its SCF cap left its files, and status offers the warm launch again.

## Checked
The fast batch, 7972 passed on the final tree; every new check seen failing on 2.109.0 at its assertion (the running
row's three rows, status's and the walk's cold launch, prep's preview, the column's cold row); the guards each seen
failing under their mutation (the clean-stage gate, the ended check in prep and in the column, the state status and
the column hand in).

## Untested, said
The queue job's stop line (no road submits, by the person's rule); `jobs stop`'s refusal of a run waited on; the walk's
switch to the shared question (the same answer on every road input).

## Tally
Every finding of every round has one verdict above — fixed, decided by the person, left with its reason, watched, or
untested and said.
