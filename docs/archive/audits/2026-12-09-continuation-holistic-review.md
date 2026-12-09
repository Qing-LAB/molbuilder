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
