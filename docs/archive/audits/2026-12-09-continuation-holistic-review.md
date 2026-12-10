# How a stage continues, takes over and says so — the holistic review

**Verdict: one round, 39 findings, sorted into six fixes by owner; the person's decisions taken (2026-12-09).**
The person asked: "there should be a holistic review of the whole jobset, continue, take over etc, to check the logic
and implementation in its full content/code/UI design/document such that we are consistent, correct, and not
over-complicate things. many corner cases should not be considered or simply should be denied because we want to work
with rationale users who understands the contract. i don't want loops of review/fix about cases that are simply
obsurd" — and, while it ran: "remember: checkpoint is our friend and tool that could reserve state and remind user how
to get back to original state in case of problems." Their answers on the sorted findings: G1 yes, G3 yes, G5 the
finish alone, and *continued from* for a call resumed from its own last run. The build is `plans/plan.md` § 4b part 1.

The lessons: **one fact, one record** — a run's source and a point's origin were each written two or three ways, by
two copiers, and every display that went wrong read the wrong one of them. And **the checkpoint is the way back** —
code that re-derives what a restore gives (a run folder deleted by hand, a stage removed and described again) goes,
and a plain refusal names the state to restore.

## Round 1 — 5 readers (A the continuation core, B the run of points and the take-over, C the command line's words, D the pages, E the design whole)

None needed a case a rational user does not create; none dropped. Every premise checked in the code by the readers,
the main ones again by the lead (D-W1, D-W2, D-I1, E-W1, E-O1, E-O2, B-W1, C-C1, C-O1, A-I3, A-O2).

| group | findings | what | verdict |
|---|---|---|---|
| **G1** one record per fact | E-W1, E-O1, E-O2, E-O3, E-O5, E-O6, B-I1, B-O1, C-C8, C-D1 | a run's source in `run.json` and in a run-root `.continued-from`; a point taken over in the index's `taken_from`, its own `.continued-from` and `.copied-from`, by two copiers (`submit._take_over`, `reuse.take_into`); so a copied-in device run says it continued from itself, a point taken over after a reuse and a warm launch names two origins, a point taken over reads *Started from*; an unread copy of the gathered inputs at a run's root; the ledger records a take-over two ways and calls calls *copied* | accepted — `run.json` the run's one record; the index's `taken_from` a point taken over's one record, one copier; `.continued-from` a point's start, or a call continued from its own last run (*continued from*, the person's word); the root's copy gone; the ledger one shape |
| **G2** one door for what a stage will start from | D-W1, A-I1, D-O1, D-O2, D-O3, A-O3, A-I3, C-C5, A-O4 | Task setup's *Continue from* answered by another door than the launch's (`_by_default`, not `first_launch_takes`): a stage that has run shows the stage before it as its default where a launch again continues from its own latest run, a run never launched listed, the launch's own refusals not shown; `--from` at a launch again two doors; prep's preview names `.CG` wrongly when the stage above is not prepared; `status <stage>` of a prepared stage that waits drops the way on; an always-true field, a rule twice on the page, stale comments, dead code | accepted — fixes in the contract's words |
| **G3** no machinery for hand-made cases | A-O1, C-O1, A-O2 | the *missing* state (a run folder removed by hand); a stage removed and described again after a prep dropped its row (three transitions, half of R-L5, `group.formed_again`'s loop) | accepted (the person's yes) — removed; a plain refusal naming the state to restore |
| **G4** the words | A-I2, C-D2, E-O4, C-C1, C-C2, C-C3, C-C4, C-C6, D-I1, D-I2, D-I3 | the designed table (`job-system.md` § 5.4) gives a prepared stage's `status` the line that reads no run, and lacks a kind that does not resume; `status <stage>` ignores `run.json` for a run of points; `relaunch_words` says *point* for a call; a gathered input spelled three ways; prep's size line counts a relaxation taken over; `--from`'s help; Task setup lists points as *copied in*; MolView's words must be the server's; the *Continues from* column's records | accepted — the table corrected, then built with § 4b part 1 |
| **G5** a finish alone | B-W1 | every point done, the finish failed: a launch again runs the last point again — with Raman off the force constants, 1 + 6·N SCFs, for a finish of seconds | accepted (the person's yes) — the walk's one step is the finish |
| **G6** small | D-W2, B-I4, B-I2, B-I3, C-C7 | the Results ladder's *read at* the draw time; a warm launch refused for an unreadable index names no way on; the transport chapter's "closest converged voltage" (the rule: the closest before it that ran); a stale docstring | accepted — fixed with the build |

**Checked and sound (all five)**: one done door (`continuation.point_done`); one door for the stage a stage builds on
(`source_stage`); the refusals R-L11, 12, 13, 17, 18 and 37 each plain, on a case a person can reach; every act that
writes saves a state first; no place without a way back.

**Tally**: 39 in = 39 accepted (G1 10, G2 9, G3 3, G4 11, G5 1, G6 5).


## The build (2.102.0) — six review rounds

The lessons, the person's words first: *"we want to work with rationale users who understands the contract"* — a
round's findings on cases no such user makes were dropped, and each round's real findings came from the build's own
seams. **A door's signature change is not done until every caller is read**: round 1 moved `runpoints.taken_from`'s
arguments and missed prep's one caller, so every prep of a launched group crashed (four round-2 readers found it). **A
new script beside the run script inherits the run script's whole duty**: the finish alone entered the environment as
the run script does but did not carry its notification policy, so the person's channel never heard the run's end (both
full-text readers found it alone). **A sentence that says what a launch will do asks the launch's own test**: the
relaxation clause asked only whether the relaxation was done, the walk whether it left files to continue from, so a
job that ended before any file was told its relaxation continues and then refused (round 5).

| round | readers | findings | verdicts |
|---|---|---|---|
| 1 | correctness ×3, one home ×3, notes and tests, pages | 55 | 53 fixed (the person's four decisions among them), 1 left as is, 1 not a defect |
| 2 | new: correctness ×3, one home ×3, notes and tests, pages | 52 | 43 fixed, 2 accepted, 2 later, 3 left as is, 2 not a defect |
| 3 | new: full text ×2, discipline | 19 | 17 fixed, 1 accepted, 1 left as is |
| 4 | new: the last fixes | 2 findings, 3 notes | 5 fixed; the person's decision: the relaxation named |
| 5 | new: the very last fixes | 2 findings, 6 notes | 4 fixed, 2 left as is, 1 not a defect, 1 later |
| 6 | new: the fixes after round 5 | 1 finding, 3 notes | 2 fixed (a docstring left in round 5's words; a chapter's comma), 2 not a defect |

**The person's decisions during the build** (2026-12-09): a new `taken_from` in the steps file and the transport data
file; the *Continues from* column without *changed since prepared*; *copied in from* said of a run and its stage only;
*Structure is already relaxed* quoted as the catalogue writes it (round 1). Task setup § 11's warning of a refused
default is the first launch's, a launch again saying its own refusal; the steps file's `started_from` beside
`continued_from`, within `run-steps@2`; *warm or --cold* dropped from Task setup's hint, the transport report's
*shares N of M energies* sentence to the record later (round 2), and from the CLI's launch question too. A run of points
launched again said by what its walk takes over — *launched again: takes over every call done in its own latest run* —
never *continues from* a run its launch records only where it takes something (round 3).

**Round 2, by finding** — D1 prep's `taken_from` call (4 readers) fixed with a re-prep test; D2 the stage said once;
D3 `relaunch_words` on its floor (`kind_table.run_of_points`); D4 a sweep's later stage's bench takes over nothing;
D5–D6 the run options and the named run's note in the server's words; D7 the documents and docstrings (14); D8 one
home each (the role scan, `runpoints.point_taken_from`, `copied_in_said`, `CONTINUES_FROM`, the dead inputs branch,
`_PROVENANCE`, `took_over_said`, `ladder.inputs_by_upstream`); D9 the tests (the finish-script tests made to fail at
their assertions). Later: the transport report's *shares* sentence (plan § 4b). Left as is: `materialize.take_over`'s
record set (not a copy's rule — its note now says so), the Run panel's *none -- run here*, a node test of
`continued_from_none` (the server's field is pinned). Not a defect: the column's hover; the cell's two server sentences.

**Round 3, by finding** — the finish alone's notification policy (`runwrap.notify_policy_exports`, both scripts); the
take-over line (the person's decision); R-L21's `--cold`; op. 17's row; `status <stage>`'s word and its § 5.4 row;
runwrap's env reasoning in `job_environment`'s docstring; RUN_RECORDS' note; S3 in the run's words; the chapters'
missing doors; `taken_from` by role alone; the transport chapter's ledger line; the vibration chapter's finish-fails way
on and its tree; three test notes without release history; an API-level mark. Left as is: two `CONTINUES_FROM` names in
separate modules.

**Round 4** — the chapters' two findings and notes a, b, c fixed; the person's decision: a vibration's relaxation,
not done, named after the take-over — *…; the relaxation, not done, continues from it*.

**Round 5, by finding** — 1 the relaxation said to continue where the walk takes nothing from it (a job ended
before any file; `restart: clean`): fixed by one test both ask, `continuation.warm_left`; 2 the two road tests
pinned it on that very run: restaged on a relaxation that left its files, and a case with none; d op. 17's gloss;
e the finish script's header. Left as is: a (STAGE-PLAN.md holds the line at prep time; *Preview again* is the
designed answer), b (the walk's own door asked twice). Not a defect: c (only a corrupt index raises). Later (plan
§ 4c): f, `status` printing the plain launch for a run that would take nothing.

**Tests, each seen failing on the code before its fix at its assertion**: the re-prep of a launched group (a
TypeError before the fix); the stage named once; the bench row of a sweep's later stage; the Continue-from card's
refusal per run and its `cold`; the finish script beside each call (its tests spelled to fail at the assertion on
2.101.1); the finish's notification policy; the take-over line of a run of points launched again; the relaxation said only where it left files (the
*job ended before any file* case).

**At the close** (2026-12-10): the shipped examples made again (the CO₂ run 211 s; both notebooks ran; the carried
files differ in hashes, dates and last digits); the fast suite 7,764 passed; 22 e2e files run once, each alone —
20 passed whole, two read what the build changed on purpose: the relaxation gate's tests dropped the statement's
own finding by its old opening words (*You stated…*, the fragility the 2026-11-03 e2e review named; now the one
spelling, *Structure is already relaxed is on/off, so…*), and the transport junction's count lacked *1 taken over*
and its copy-in check read a point taken over by its old `.copied-from` (now the index's `taken_from`, G1) — the
answer the same as 2.101.1's. Their failing tests run again: 22 and 6 passed. The engine e2e read `started_from`,
the Run panel's *Taken over from*, the finish alone and the atom-index refusal of a run of points' own file.
