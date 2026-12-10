# The "already relaxed" check made complete — the review of 2.104.0

**Verdict: shipped as 2.104.0 (2026-12-10) after two rounds, two readers of the fixes and two readers of the last
changes; no finding left open but the ones carried to the plan.** The build is `plans/plan.md` § 4b part 3's first
release, the person's order "smallest first": a structure stated relaxed with no relaxation record warned; a
different level of theory said with what it does and the chapter that holds the numbers; every relaxation and
level-of-theory record naming its run and saying itself in words; a frame set's record its relaxation call's.

The person's decisions, in the order taken (2026-12-10): the design as proposed ("Yes, go ahead"); a record written
inside a job names its run from its calculation, one written by molbuilder with the tree at hand by its place in the
tree — the 2.102.0 rule of `execution/job-system.md` § 5.4 ("By the 2.102.0 rule"); a point taken over named by the
point that computed it ("The run that computed it"), read from its run's own index alone ("From the index alone"); a
frame set's record the relaxation's deck ("The relaxation's deck").

The lessons: **a name is a fact with an owner** — the run a record came from is said by the door that knows the
tree, and a job that does not know it names it the way its calculation does, never a third spelling. And **a fix
that reads another run is a design change** — round 1's first answer to the taken-over case read the origin's
folder, which the run door's rule forbids; the index already held what was needed.

## Round 1 — five readers (correctness A the records, correctness B the check, one home, the pages, notes and tests)

| finding | verdict |
|---|---|
| A sweep's later stage names its copied relaxation after the copying run | **the person's decision**: named by the run that computed it (`runs.Run.record_name`) |
| The other-geometry sentence words the record a second way (raw engine key, no run, "stands on its own") | fixed: the record's own clause, `_ON_YOUR_WORD` said once |
| The effect sentence's range contradicts its exception (−11 % outside −3.9…+1.6 %), and it does not say what was measured | fixed: the measured junction's settings named, the exception said |
| The job spells the run path by hand; "eV/Å" typed by hand; names (`ev_words`, aliases, `relaxation_said` clashing with `Vibration.relaxation_said`) | fixed: `RunRef.at`; the units door; `force_words`, `relaxation_record_words`, `relaxation_record_said`, `calculation_record_said` |
| Documents quoting words the code does not write; stale call shapes, file names, test list; § 2.2 restating numbers and the settings list | fixed |
| MolView cuts a long `said` at 48 characters | accepted: "a long line in full on hover" said |
| The Transport tab's cited-pair line and the electronic state's reason now print the tree path | accepted as a visible change |
| Engine tests still expecting the old words; missing tests (the run door naming the deck, the viewer's line, a taken-over relaxation) | fixed; added |
| The shipped notebook's saved output and the shipped CO₂'s old-form record | done at the release: the examples made again |

## Round 2 — three new readers (correctness, one home, notes and tests)

| finding | verdict |
|---|---|
| A transport point reused from a finished calculation is named after the copy: its `taken_from` is a tree path, which round 1's fix did not read | fixed by the person's decision below: one reader of `taken_from` (`runpoints.taken_from_folder`), asked by `reuse.origin` too |
| The run door now reads another run's folder, against `execution/architecture.md` § 2.1 | **the person's decision**: "From the index alone" — the computing point's place and the file restaged to its stage, no read of the origin |
| A naming failure erases the whole record | fixed: a point whose index does not read is named by its own place |
| A frame set names the force constants' deck as the one it was optimized with | **the person's decision**: "The relaxation's deck" (`vibration_phases.relaxation_call`); the example carries it |
| "Measured" where the science chapter says "an estimate" | fixed |
| The chain recursion is dead (launch writes `taken_from` one hop); helpers beside their owners (engine words, a force with its unit); notes and readers' lists | fixed: `engine_table.engine_words`, `units.force_words` |
| Tests that echo their input or fail on 2.103.0 before their assertion | fixed |

## The readers of the fixes, and of the last changes

- **Round 2's fixes** (one reader, correctness and one home): no code defect; the example must be made again before
  the release (the notebook's cell would fail on the old carry) — done; five untrue sentences — fixed.
- **The last changes** (two readers): the new `relax/` folder untracked — staged; the changelog row claiming every
  check sentence names the run — corrected; a chapter's test list and one digit (89.513) — fixed. Today's deployment
  text: the which-checkout line needs `-I`; `--no-skip-existing` covers the default envs, an opt-in env needs
  `install <name>`; `bootstrap --help` still claimed an ordinary run updates envs — all corrected.

## Tests

Seen failing on 2.103.0 at their assertion: `test_siesta_vibration_deck.py::test_a_structure_stated_relaxed_with_no_record_is_warned_at_prep`,
`test_structure_info_bridge.py::test_the_run_door_names_a_records_deck_by_its_place_in_the_tree`,
`test_vibration_frames.py::test_a_siesta_runs_relaxation_record_is_its_relaxation_calls_deck`. The whole fast suite
(7,772) and the engine and notebook files (`test_siesta_relax_run_e2e.py` 22, `test_siesta_vibration_e2e.py` 35,
`test_pyscf_relaxation_outcome_e2e.py` 9, its GPU case skipped — the machine's driver, `test_siesta_optimization_run_e2e.py`
19, `test_vibration_frames_notebook_e2e.py` 13) passed. Untested, no cheap road: a transport point reused from a
finished calculation named by `Run.record_name` — the suite describes no reusing transport calculation.
