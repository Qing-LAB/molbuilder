# Review record — the documents pass, one spelling of a size, and the GPU card check (plan § 3, R5), built in 2.110.2

**Lessons.** *An old item's proposal is not a recommendation* (the person, 2026-12-17: *"If there's a complete
different fucking thing, why are you proposing unify them? That just messed everything up."*) — the docs pass carried
an item asking to "pick one layer scheme"; it was offered as a recommendation before anyone read that the layers
(L1/L2/L3: which file may import which, every module) and the floors (1–7: which job step owns which decision, the
execution code only) answer two different questions. Read, both stay; nothing was changed for it. *A move to one home
moves what is there, no more and no less, on the existing framework* (the person, 2026-12-17: *"do not fucking
handcraft code again and use existing support/rules/schemes as appropriate"*) — the first one-home move stretched two
sealed-viewer rules onto MolView, which keeps neither, and dropped module doors the backend document had held; three
rounds of readers brought each back to what each module keeps. The same rounds found code typed by hand beside a
framework piece: a test copying the shared bench beside `support.real_runs.copy_of`, `" GB"` beside the units table's
page spelling, the CPU build's name beside `recipes.recipe_of_category`.

**The request.** The plan's R5, the last of the finish plan's five releases (the user, 2026-11-19), started 2026-12-17
(*"start R5"*): the docs pass — `TRIAGE-round1.md` § I's chapter sentences, `r2-1` F2, F3, F14, `r2-9` #22, `r2-5`
#14, `r2-7` #15 and 2.94.2's leftovers, § 7 step 4 of the document survey (what merges); one memory figure, one unit
(the browser walk of 2.110.1, W-3); the SIESTA GPU env telling a card it cannot build for from one it would not help
(the user, 2026-12-16). The spelling was the person's: *"Why not all unified to GB and TB or G and T? GiB or TiB is
rarely used"* — GB/TB, 1024-based as Slurm's G. The GPU design and the one-home moves had the person's yes. The
finish line's proof, and the Run panel's load history with the job's start and wall up front (the person, 2026-12-17),
follow as 2.111.0.

## The docs pass — 81 old items read again against today's code

Six read-only readers (`scratchpad/r5/sweep/part1`–`part6`), each item's verdict checked in the code before a
sentence was written:

| verdict | count | items |
|---|---|---|
| already true | 7 | A-U1, A-U2, F14, D-U6, fix40 (`siesta.md`'s commands), G-U1's leftover, TM-U2 |
| sentence made true | 65 | every other STILL item of parts 1–6 |
| decided, no change | 1 | H-U6 — the layer and floor systems answer different questions; both kept (validated: every import scanned against both rules — three L1 imports into `runpoints` and two calls up a floor, left to the person) |
| code fixed | 7 | F2 (`describe`'s reason line), F3 (the `--from` refusal's words), D-U8 (the PySCF GPU exits' way out), G-U4 (`to_dict(view=False)`), J2-U1 (`junction_path`), r2-7 #15 (the registry's dead parameters), fix40 (`.gitignore`) |
| gone | 1 | K-U6 |

A reader's side note on `generator.md` § 2 was read in the code and refuted (the render loop reads a trial's folder off
the element). § 7 step 4: no two chapters share more than 3.6 % of their text word for word, and the Documents tab's
four indexes answer *where is X* — **no merges**; the two repeated rule sets found (the sealed viewers' rules; the
module rows of the two architecture documents) each given one home (the person: *"go ahead, one home for each"*).

## Round 1 — 6 readers by part (code correctness, code one-home, two chapter readers, tests, pages): 28 findings

| finding | verdict |
|---|---|
| D-1, B2-1 the sealed viewers' boundary stretched onto MolView | fixed: § 1.1 keeps what all three keep; the underscore and "names no path" bullets back in the two chapters |
| D-2 `molview.md` § 9.2a "none of a store's own writes" | fixed: a store's reads and only the writes a surface carries |
| B2-2 facts the backend move dropped | fixed: `architecture.md` § 3 gains them (runstatus, `script_emit`'s doors, `config/stages.py`, the core types' doors) |
| B2-3, B2-4, B1-1, B1-5, A-2 (one-home), A-2 (correctness), C-1 old spellings left in chapters | fixed |
| A-1 (one-home) the bench table's own spelling | fixed: `metrics_words`; tested on the real bench |
| A-1, A-3 (one-home), B1-2, C-2, A-6 the GPU check's precedence and naming | fixed: the probe records where its target came from; tested |
| A-4 two serialisations and `to_dict()` in the chapters | fixed |
| A-5 the route building the junction's path | fixed: `RecordedJunction.path` |
| A-7 leftover names and notes | fixed |
| A-3 (correctness) the PySCF exits' "two ways out" | fixed: the sentence |
| B1-3 the by-hand example not replayable | fixed: ranks on each prep, the template's settings said |
| B1-4 the data file's points heading | fixed |
| B1-6, B1-7, B1-8 sentences and comments | fixed |
| C-3 a test docstring | fixed |
| C-4 two spellings untested | fixed: the bench summary test (machine label and memory cells) |

## Round 2 — 6 new readers: 17 findings

| finding | verdict |
|---|---|
| A-1 (correctness), A-2 (one-home), B1-4 the data file's folder-naming notes | fixed |
| A-1 (one-home) the GPU fallback typed by hand | fixed: `probe.cuda_cc_sm`, `CC_NAMED` |
| A-3 (one-home) GB's meaning restated | fixed: dropped where the units table holds it |
| A-4 (one-home) six notes | fixed |
| B2-1 `this-machine.md` § 3 | fixed |
| B2-2 the boundary untrue of the viewers' own tests; MolView's stylesheet | fixed |
| B2-3 "every module's" | fixed: each indexed module's |
| B2-4 MolView's tests lost the project's rule | fixed: § 1.1 names it |
| B1-1, B1-2, B1-3 the installation chapter (V100, "data-centre", "no table") | fixed |
| B1-5 `runwrap`'s preamble notes | fixed |
| B1-6 `parse.md`'s aside | fixed: moved after the averages' sentence |
| C-1 the GPU stop untested for a card the machine reports | fixed: a test with `nvidia-smi` stood in (`support.machines.a_gpu_tool`) |
| C-2 a stopped run's memory words untested | fixed: a test on the real stopped run |

## The last readers — two full-text readers, a discipline reader: 16 findings

| finding | verdict |
|---|---|
| D-1 the bench test's hand copy | fixed: `support.real_runs.copy_of` |
| D-2 `" GB"` typed by hand | fixed: `units.UNIT_ON_A_PAGE` |
| D-3 the fallback warning's Volta | fixed: removed |
| D-4 the GPU naming tests | fixed: one test, two rows; the machine's-card row said a guard |
| D-5 four changes untested and unsaid | said: under *Untested* below |
| D-6 notes restating rules | fixed |
| A-1 `task-setup.md` § 3's run id | fixed: points to `run-identity.md` § 2 |
| A-2 the CPU build's name | fixed: `recipe_of_category` |
| A-3, B-1 the contract docstrings | fixed |
| A-4, B-3 a test docstring | fixed |
| B-2 the `--from` refusal's "the group" | fixed: *carries no warm-restart file* |
| B-4 the viewer chapters restating § 1.1 | fixed: pointers only |
| B-5 the warm-file source said twice | fixed: one home; "untrue" not a defect (`job-contracts.md` § 4.2a: one file per engine, a section per kind) |
| B-6 the size row | fixed |

## The reader of the last fixes: 2 findings

| finding | verdict |
|---|---|
| L-1 the size row naming one door for a run's memory | fixed: `memory_words` and the need's rule named |
| L-2 `spectrumchart.md`'s "those three keys" | fixed |

## The end-to-end run — one failure, a regression 2.110.1 shipped

`tests/test_task_setup_prep_e2e.py::test_a_long_stage_name_reads_whole_on_the_results_ladder` failed (`past: 561`):
2.110.1's walk fix W-4 (`overflow-wrap: break-word` on the ladder's stage cell, so *electrode_L* no longer broke as
*electro / de_L*) came after that release's last end-to-end run, and let a long typed name widen the ladder past the
card, against `web/results.md` § 2.4 (*a name longer than its column broken inside its own cell, so the table stays
within the card*). Fixed in the ladder's own sheet: the cell breaks anywhere again, above a floor of 13 characters
(`min-width: 13ch`), so the project's own names (*electrode_L*, *electrode_R*, *transmission*) never break and a
longer one breaks in its cell.

A pages reader read the fix: 3 findings, all fixed.

| # | finding | verdict |
|---|---|---|
| L-1 | the first floor, 16 characters, pushed an ordinary optimization ladder with a running stage 4–12 px past the card at 1024 px: the running stage's row is semibold, and a `ch` is measured in the cell's own font (178 px with padding, against 132 px for *transmission*) | fixed — 13 characters; measured on the reader's copy of the ladder, every ladder fits at 1024 and 1280 px and the names read whole |
| L-2 | the check added to the long-name test, that the other names read on one line, cannot fail there: the long name keeps the column wide | fixed — the check taken out. A test of it on the real junction's launched ladder at 1024 px passed on 2.110.0's rule too (both runs 20 min, passed), so it was not kept: its details say *ended, exit 0* and leave the name column room. The walk saw the break on a real ladder at a width it did not record; the reader's copy reproduced it only with details naming long paths. The short-name rule is untested |
| L-3 | the sheet's note said the table *never runs past the card*, which the box's own note contradicts at a phone's width | fixed — *its length never widens the table* |

Outside this change, the reader's note, left as it was: at 1024 px a transport ladder with its points listed, and a
SIESTA vibration with its optical calls, already run past the card, their run rows never wrapping, the same in 2.110.0,
2.110.1 and now.

## The tally

- Round 1: 28 = 28 fixed. Round 2: 17 = 17 fixed. The last readers: 16 = 15 fixed + 1 said (D-5). The last fixes: 2 =
  2 fixed. All: 63 = 62 fixed + 1 said; and the end-to-end run's one failure, fixed, its fix read by a pages reader: 3 = 3 fixed.
- Left as is, raised as notes: the walk's log spelling a size `(99G)`, `du`'s own words in a shell step on the node;
  binary units in code comments, nothing a person is shown.

## Tests

| change | the test, and where it fails on the old code |
|---|---|
| `describe`'s reason line (F2) | `tests/test_describe.py`, the row *said as the page says it* — on 2.110.1 at its assertion |
| the `--from` refusal (F3) | `tests/test_launch_door.py::test_from_on_a_pyscf_stage_set_clean_is_refused_in_no_other_engines_words` — on 2.110.1 at its assertion |
| the junction's structure without the view mark (G-U4) | `tests/test_transport_on_a_real_junction_e2e.py::test_the_data_file_holds_every_point_beside_its_frames_definition` — on 2.110.1 at its assertion |
| `junction_path` (J2-U1) | `…::test_the_report_is_handed_its_junction_by_its_whole_path` — on 2.110.1 at its assertion; the page through `…::test_the_report_draws_the_junction_in_the_user_order` |
| the size spelling | `tests/test_web_files.py` (stat words), `tests/test_review_fixes.py` (the upload cap) — on 2.110.1 at their assertions; `tests/data/prep_protocol.toml`'s two rows, `tests/test_envs_builds.py`'s disk lines changed with the rule |
| the bench table and machine label | `tests/test_the_road_on_real_runs_e2e.py::test_a_benchmarks_summary_says_each_trials_memory_as_its_card_does` — on the code before its fix at its assertion (*0.0 GB*) |
| the memory need's words | `…::test_a_stage_s_memory_need_is_what_its_finished_runs_held` (changed with the rule); `tests/test_siesta_stopped_run_e2e.py::test_a_stopped_runs_memory_is_said_as_held_before_it_ended` — on 2.110.1 at its assertion (*0.23G*) |
| the ladder's stage names (2.110.1's W-4 regression) | `tests/test_task_setup_prep_e2e.py::test_a_long_stage_name_reads_whole_on_the_results_ladder` — on 2.110.1 at its assertion (`past: 561`). The short names read whole (W-4): untested — measured on the reader's copy of the ladder at 1024–1920 px, the floor keeping them whole |
| the GPU stop and note | `tests/test_envs_builds.py::test_a_card_this_cuda_cannot_build_for_stops_the_install_naming_the_cpu_build`, `::test_a_card_slow_in_double_precision_is_said_and_built_for` (the A100 row a guard) — on 2.110.1 at their assertions; `::test_the_stop_names_the_target_by_who_set_it` — the named-over-another-card row on the code before its fix at its assertion, the machine's-card row a guard |

## Untested

A GPU end to end (no NVIDIA GPU here; the card checks run on this machine's real CUDA compiler, the card named through
`MOLBUILDER_CUDA_CC` or `nvidia-smi` stood in); the three PySCF GPU exits; the memory need's words for a run still
going and for a run whose record does not read; the preflight's info line naming who set the target; the bench
chart's exported memory columns and its axis words; the parser registry's notes and dead parameters (no answer moves); the ladder's short stage names kept whole
(2.110.1's W-4), the floor measured on the pages reader's copy of the ladder only — the real junction's ladder at
1024 px never squeezes the name column, on the old rule or the new.

## Checked

- The fast batch, 8016 passed, after every fix but the last two sentences (the document tests after them, 33 passed);
  the end-to-end batch, 1002 passed, 1 failed, 7 skipped (no NVIDIA GPU here) — the failure the ladder's regression above, fixed, its test then passing alone.
- pyflakes clean; the job bundles built and every member imported with each job env's own Python (round 1, round 2).
