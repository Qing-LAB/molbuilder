# Raman in steps (`engines/vibration.md` § 5.12) — the design's review

**Verdict: the design closed, not built.** The person gave their yes on § 5.12 (2026-12-06; 2026-12-09: "yes
confirmed") and asked for it "clearly refined and reviewed before we lose context details"; the weights were chosen
over a pick by number on 2026-12-06 and not reopened. Two readers read § 5.12 against the code and the contracts it
names; their findings were sorted, each premise checked in the code, and explained to the person, who answered
(2026-12-09): "accept all eight, fix the text defects, also consolidate this with the meta data/vibration related
work, including how UI present this "continued calculation/refined stage" overall". § 5.12 was rewritten the same day;
what remains is `plans/plan.md` § 4b.

The lesson: **a later stage that takes work over is a continuation like every other** — its run, its source and its
own settings are said the one way every continuing stage says them, so the design was folded into one program with the
other carried-over work (a structure's relaxation record, a launch again's finished points). And **a take-over is read
on the person's own calculation**: round 2 found the rule taking nothing over from the person's junction, which was
stated relaxed and so ran no relaxation to carry.

## Round 1 — 2 readers (correctness C1–C10, one home O1–O12)

### The design decisions — the person's, all eight accepted as recommended

| id | findings | question | decided |
|---|---|---|---|
| D1 | C1, C2, C3, O1, O2, O7 | how a later stage takes over, and where its own Raman settings live | it carries `relax` and `fc` (a sweep's later stage carries `relax` alone): prep prepares both decks as any stage's, its `fc` deck's `vibration` block its own *Raman for*, *Raman step*, stage, temperature; launch takes the first stage's `relax` and `fc` calls over, never its optical calls; its own `fc` record step plans its points in its own job; the existing doors extended (`PhaseRule.carried`, `continues_from`, `carried_points`, `ready.first_launch_takes`, `submit._points_walk`); no planning at launch; prep notes a level-of-theory setting that differs (`parse.contract.contract_fields_of`), never stops |
| D2 | C5, O3 | which first-stage run serves | the one rule (`job-system.md` § 5.4): the first stage's newest run, which must have finished |
| D3 | C7, O2 | jobs | each such stage its own group by default (1 2 3) |
| D4 | O8 | which stage's strength leads the table | the finest cutoff, ties by the latest; the others beside |
| D5 | O7 | may it change the light's direction | no — a refinement refines the same quantity; prep notes a different one |
| D6 | C8, O11 | the three-cut estimate near the laser or below a molecule's gap | shown only where the cuts lie above the gap and above twice the laser's energy, else words why; the rule's home the science chapter's § 3.1a |
| D7 | C4, C6, O4, O6 | first stage plus later stages read as a "sweep" | no sweep stage (`sweep_stages`); the calculation one vibration (`vibration(calc)` the first stage's result); the table a reader of its own on floor 6 pairing runs by `taken_from`, read by the Results tab's viewer, the export and `postprocess` |
| D8 | O10 | the label *Raman only* collides with the activity class *Raman-only* | *Refine Raman*, the item `raman_refine` |

### The text defects — all fixed in § 5.12 (2026-12-09)

| id | finding | verdict |
|---|---|---|
| C1 / O2 | the developer table named the copier (`jobset/planned`) as the take-over's owner | fixed — `submit._points_walk`/`_take_over`, `continuation.carried_points`, `ready.first_launch_takes`, `PhaseRule.carried`, `continues_from` |
| C2 / O7 | the Raman step and *Raman for* called optical settings; the pseudopotentials listed as changeable; the electronic temperature missing | fixed — the force-constant deck's; the level-of-theory door's list; the pseudopotentials the calculation's |
| C5 / O3 | "newest finished run … refused when fc not done" | fixed — the one rule's words, pointing to `job-system.md` § 5.4 |
| O5 | `raman_refine` undeclared; `stages.md`'s counts stale | fixed in the developer table — its declaration; the counts to make true with the build |
| O6 | "the Spectrum page" | fixed — the Results tab's spectra viewer |
| O8 | the plan restated § 5.12 and drifted from it | fixed — `plans/plan.md` § 4b points to § 5.12 and lists only what is open |
| O9 | the molecule-tier rule in three places (one added by the lead's own fix) | fixed — item 1 points to § 3.1 |
| O10 | names not the pages' words ("the broadening", "optical k-mesh", "push") | fixed — *Optical resolution*, *Optical k-point grid*, *Raman step* |
| O11 / C9 | owners unnamed: the gap from `.EIG`, what makes a molecule, `status`'s run folder, prep's words, the switch on a first stage; texts the build changes | fixed — named in the developer table, the texts listed |
| O12 | the build status in three places | fixed — one, § 5.12's header |
| C10 | "unfinished" | fixed — "still to run" (`runs-of-points.md`'s word) |
| C6 | `raman_view_of` across stages would change `postprocess.raman_view` and the Raman view file | fixed by D7 — it stays one result's |

**Checked and fine (both readers)**: item 4 (the weights) true to the code; its building blocks exist; `raman_refine`,
`raman-order`, `next-point` one spelling each; the tiers agree across chapters; the junction's numbers agree.

**Tally**: 22 findings in (C1–C10, O1–O12) = 17 met by the eight decisions, accepted and written into § 5.12 + 5
text defects alone (C9, C10, O5, O9, O12), fixed; none later, left as is or not a defect (two of the fixes, O5 and
O9, completed in round 2).

## Round 2 — 1 reader of the rewrite, the plan and this record (9 findings)

The person's answer (2026-12-09): fix all nine, as recommended; the build after R4.

| id | finding | verdict |
|---|---|---|
| R2-1 | a *Refine Raman* stage over a first stage stated relaxed — the person's junction — took nothing over (`continues_from` names no stage where the first runs no carried phase), so it would compute the force constants again, the cost it exists to avoid | fixed — it takes over `fc` always and `relax` where one ran; `continues_from` names the first stage either way; its test listed |
| R2-2 | the plan gave the build two orders (§ 4b "next", the *Next* line "after R4") | fixed — the person's choice: parts 1 and 3 next, part 2 after R4 |
| R2-3 | D6's rule had no home: the science chapter's § 3.1a held none of it | fixed — written there; § 5.12 points |
| R2-4 | owners unnamed: prep's count of the run's size would cost the force constants a stage only takes over; `--from` and `--cold`; a mode with one side done in the table | fixed — a row for `run_size_words`; a clause in item 2; the table's row |
| R2-5 | the walk passes over a call taken over, so who runs a taken-over `fc` call's record step was unnamed; the texts the build makes true left out § 5.9, `sweep_stages`' docstring, § 5.11 part 6, Task setup § 11 | fixed — the walk named; the texts listed, with § 3.1 and *Raman for*'s help |
| R2-6 | item 3's notes wider than D1 and D5 (the relaxation, the displacement); the charge and spin listed as settings a stage could change | fixed — the notes D1's and D5's; the charge and spin beside the pseudopotentials, the calculation's |
| R2-7 | round 1's O5 and O9 marked fixed, not complete: `stages.md`'s count 35/12; the molecule-tier rule still stated in the science chapter's § 3.1a | fixed — 37/13; § 3.1a points to `engines/vibration.md` § 3.1 |
| R2-8 | "unfinished" left in `runs-of-points.md` and *Raman for*'s help | fixed in `runs-of-points.md`; the help, page text, listed for the build |
| R2-9 | the present tense on unbuilt things: § 3.1's pointer, item 2 citing `job-request.md` § 3.3 for 1 2 3 (it says 1 2 2), the archive index, item 1's tier pointer | fixed — each said as the design |

**Checked and fine**: the decisions written as decided (D1 with R2-1); the labels the catalogue's; every owner named
exists and does what its line says; the plan's merge lost no request; round 1's tally.

**Tally**: 9 in = 9 fixed.

## Round 3 — 1 reader of round 2's fixes (7 findings)

The person's answer (2026-12-09): fix all seven, and add the two tests to the build's list.

| id | finding | verdict |
|---|---|---|
| R3-1 | a taken-over `fc` folder holds the first stage's deck, and the record step reads the deck in its folder — a *Refine Raman* stage would plan with the first stage's *Raman for* and *Raman step*, silently | fixed — the record step and the finish read the stage's own prepared `fc` deck; the taken-over folder keeps the deck its force constants were measured with; in the build's tests |
| R3-2 | each refinement its own job needs a rule: `group.may_join` lets a stage that builds on the first stage alone join the group above (1 2 2) | fixed — owner `jobset/group.may_join`: a *Refine Raman* stage joins no group above it; in the build's tests |
| R3-3 | the plan listed the unbuilt stage under "today" | fixed — said designed, not built |
| R3-4 | "unfinished" in `runfiles`' `raman-order` row and its manifest in `project-layout.md` | listed for the build — the manifest is made from `runfiles` (`tools.manifest --check`), so the two change together |
| R3-5 | the science chapter's new paragraph said "the words say why" of an unbuilt table | fixed — the table of § 5.12 item 5 named, not built |
| R3-6 | two owners round 1's O11 calls named were not: what makes a molecule, prep's notes | fixed — `cell.engine_axis_kinds`; `validation/spectra.py` through `contract_fields_of` |
| R3-7 | item 4 glossed "still to run" in other words than its home | fixed — points to `runs-of-points.md` § 1.3 |

Also in the build's tests, the reader's two: `status` naming the next point and its weight; `--from` and `--cold`
on a *Refine Raman* stage.

**Tally**: 7 in = 6 fixed + 1 listed for the build (R3-4).

## Round 4 — 1 reader: round 3's fixes, and the continuation contract (`execution/job-system.md` § 5.4, *How a continuation is said*) (12 findings)

Round 3's fixes read true. The contract writes down the person's decision on a survey of every surface (four words,
one place on each surface; plan § 4b part 1). The person's answers (2026-12-09): fix all; the optical file's
`computed_in` stays the vibration's *taken from*; a reused point is *taken over*, a whole run prep copies in
*copied in from*.

| id | finding | verdict |
|---|---|---|
| B1 | `--cold` said to take nothing; a transport rung launched cold keeps what it gathered | fixed — "takes nothing from a run of its own", § 5.4's words |
| B2 | *started from* given a second meaning by the none sentences ("it started from the structure") | fixed — *continues from no run — the calculation's structure*; *started from* a point's alone |
| B3 | what `prep` and `status` say before the source run exists had no composer named | fixed — `ready.at_launch`, to extend, its words in the four; § 5.0, `STAGE-PLAN.md`'s line and the worked example listed |
| B4 | the optical file's `computed_in` already says where a call was taken over from; the plan said no vibration file does | fixed — the person's choice: `computed_in` the one key; the plan's "today" corrected |
| B5 | reuse not covered; transport's count, chain and reuse, and the records' `source` (`parse.md` § 5b) missing from the texts | fixed — the person's choice: a reused point *taken over*, a run prep copies in *copied in from*; the texts listed |
| B6 | the transport count's example dropped its axes | fixed — `7 of 12 points done, 3 taken over (3 frames × 4 voltages)` |
| B7 | `runpoints` named as composing words it does not; the counts' change unmarked | fixed — "to build", "to extend", with today's words |
| B8 | a sentence on *warm* the person did not decide, against "warm files" | fixed — dropped |
| B9 | "a stage named by `--from`" — it names a run | fixed |
| B10 | MolView's pointer into the wrong part of the plan | fixed — part 1; the records' `source` in `parse.md` § 5b |
| B11 | *copied* "of files alone" against *taken over*'s "copied whole" | fixed — no surface *prints* copied of a call or a point |
| B12 | the spectra viewer's row pointed at the phase dot's paragraph | fixed — the result's `relaxation` block, `engines/vibration.md` § 6.2; the page's text to be written |

Also fixed: § 5.4's opening counted a sweep's relaxation among the *files* a stage takes — a run of points takes
calls over.

**Tally**: 12 in = 12 fixed.

## Round 5 — 1 narrow reader of round 4's fixes (9 findings)

The person's answer (2026-12-09): fix all nine, then commit — the contract is designed, not built, and is read again
against the code at its build.

| id | finding | verdict |
|---|---|---|
| N1 | B1's `--cold` too narrow: "nothing from a run of its own" misses a first launch | fixed — "takes nothing it would continue from"; a transport rung launched again keeps what it gathered |
| N2 | `job-system.md` § 5.3 *The verb that reads* and `checkpointing.md`'s S3 say "it started from the structure", missing from the texts the build makes true | fixed — listed in the plan |
| N3 | a reuse's own composer (`transport/reuse.Takes`) unnamed; `status`'s "copied from the finished calculation" not in the today note | fixed — both named |
| N4 | § 5.4's opening: "a run of points takes calls over" — a transport rung takes files | fixed — a stage of points that continues from another stage |
| N5 | `.continued-from` filed under *continues from* alone; it records a point's start too | fixed — a run's `.continued-from` there, the point's own under *started from*; "builds on" for a run |
| N6 | "what prep wrote" in the run's none sentence names no case — it is a point's | fixed — dropped; `restart: clean` under the calculation's structure |
| N7 | the plan's Decided list kept "`--cold` (takes nothing)" and "a *Continues from* line on the run card" | fixed |
| N8 | `taken_from` is `runs-of-points.md` § 2.3's; *cites* is `vibration-frames.md` § 0's | fixed — both pointers |
| N9 | PySCF's "the structure was stated relaxed" missing from the spellings | fixed — listed (six) |

**Tally**: 9 in = 9 fixed.
