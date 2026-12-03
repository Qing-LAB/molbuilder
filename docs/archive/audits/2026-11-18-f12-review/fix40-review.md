# F12 fix 40 (the vibration area's baseline review, 2.94.2) — the review

**Verdict: closed with 2.94.2.** R3d2d's close ([`plans/plan.md`](?doc=plans/plan.md) § 1, *the baseline review*): the
vibration framework, built over 2.78.0–2.94.1 with too few readers, read whole by the full program — two rounds of 17 new readers
each, two full-text readers, a discipline reader, readers of round 2's fixes and of the last fixes.

The lessons: **a door that resolves something for the person says what it resolved** — the user, on folders: *"You can read that
run, but then also be explicit which one it reads it has to be explicit. I don't like implicit operations"*; round 2 found the
first fix said it on success and dropped it on a refusal. **A builder writes no rule into the person's contract and credits
no decision to the person** — one wrote a list of hand-made test inputs into `testing.md` § 6, another "(the user, …)" on the
lead's call; the discipline reader caught both. **A question to the person carries its own context and no labels** — *"Stop
give me fucking jargon"*, *"Stop fucking jargon. Give details and context"*. **The export does not grow** — *"why the fuck would
export do everything in one fucking command while it is not even clear which run it should take?"*. **A run's mode sign is the
eigensolver's**, so each re-make of the shipped methanol flips a random set of them: the documents are made true to one made run,
and that run is kept.

## The user's decisions (2026-12-02)
- The baseline: *"Full program"*; older files, *"Keep reading them"*.
- Round 1: *"Fix all, one release"* (the PySCF script's statements change, accepted); the page, *"Server decides"*; folders,
  *"You can read that run, but then also be explicit which one it reads"*; the small rules (a whole number is an int; no probe at
  other masses, said; one tolerance in `sampling`), *"Yes"*.
- Round 2: *"Yes, fix all"*; the reference, *"Their 2007 paper"* ([Ghysels2007], only where atoms are held, both engines); the
  export command, unchanged (*"Why the fuck do you keep bloating the export command"*); the sweep, built at the user's
  2026-09-28 *"build the summarize comparison"*.
- The examples: *"update the example use the updated prep/setup"*.
- The last readers: the hand-made test inputs, *"Keep 7 only"*; the page's remembered values, *"Only the refused one"*.
- **Mine, said to the user**: the number rule's home `units` (architecture § 3); the judged-force reader renamed
  `parse.contract.relaxation_judged_force`; the second re-make's example runs kept over the third (the third identical but for
  stamps and a random set of methanol's mode signs).

## Round 1 — 17 readers (correctness and one-home per part P1–P6, pages, two test readers, science, API)
Read whole by part — P1 the mechanics, P2 frame sets and the script door, P3 the record, P4 SIESTA, P5 PySCF, P6 the views,
the export and the page — each by a correctness and a one-home reader, with a pages reader, two test readers, a science reader and
an API reader: about 140 findings and 25 known items confirmed. **The science reader found no defect in any formula, unit, sign or
limit.** Built by six builders on shared doors decided first (S1 the number rule, S2 a file of another family, S3 the judged force,
S4 the outermost move, S5 the result a path names and its words, S6 the Methods paragraph), then a seventh on what crossed parts.

| findings | verdict |
|---|---|
| P5C1 — a PySCF vibration on the GPU with atoms held died at its Hessian (gpu4pyscf refuses a partial Hessian) | fixed — the Hessian's mean field rebuilt once on the CPU without density fitting; **seen on the RTX 3060 Ti**: on 2.94.1 *failed — AssertionError* after the relaxation, now 3 modes |
| P5C2 — a PySCF vibration holding every atom passed prep and crashed after its relaxation | fixed — refused at prep in the one sentence SIESTA's is |
| P5C3, P5C4 — the script's stops read as a clean end; one sentence for every SCF | fixed — `RuntimeError`, each SCF named |
| K1, P6C1, the Folders decision — a stage's, the calculation's or a call's folder told *once its finish has written it* | fixed — read as the run it names, said (`vibration_frames.result_file_of`) |
| P3C1, P5OH1, P3C4, S6 — the Methods paragraph's misplaced sentence, Raman and the projection said twice, an explicit list counted as typed | fixed |
| P4C1, AP3, AP4, S2 — another family's file told to run the vibration again; a file that is no NetCDF a raw error | fixed |
| PG1–PG16, P6OH1–10 — the page's own rules, the SIESTA rug all *partial*, scrolling on polls, the bond numbers sent unread | fixed — "Server decides" |
| P1OH1, AP1, AP8, AP10, S1 — the number rule written about ten ways; 3.0, truth values and numpy | fixed — one door |
| P1–P6's other correctness and one-home findings, the API's, the tests' (TA1–TA9, TB1–TB12) and the known items | fixed, each in the round's tally; *not a defect*: `mean_quanta` of 1e16 (past every door's 1 eV limit); `homo_index`'s 2-D sum (correct, tested) |
| the snapshot line's wording; the `largest_move` stem | left — the person's to name (plan) |
## Round 2 — 17 new readers
Seventeen new readers on round 1's fixes and the area again. **No number moved** (216 older results from nine releases read
identically; the carried runs bit-identical but the intended words).

| findings | verdict |
|---|---|
| R4C1 — every atom held and stated relaxed: SIESTA refused in the deck writer's false words (round 1's fold) | fixed — the gate refuses first, in the one sentence |
| R4C2 — a renamed family's older file (`.optimization.nc` 2.67–2.73) called another kind, its way on lost (S2) | fixed — the reader states its former schema names |
| R6C1, R2C1 — `tools/make_example_runs.py` broken by a missed caller | fixed |
| R6C2, R2C3 — the export command sent a sweep in a circle | fixed by the user's decision — `--bundle` unchanged; the refusal names the Results tab and a script |
| AP2-1, R2C5 — a refusal after a folder's resolution named no run | fixed — the which-run sentence first |
| R6OH2, PG2-1 — a broken file reset the remembered choices | fixed — a refused ask its own kind |
| PG2-2 — refusals named wire keys | fixed — the box's label |
| R5C1 — the SCF's site words compared by the same-calculation check | fixed — held in the deck's words |
| R2OH3, R1OH4 — the number rule in the oscillator module | fixed — `units` (the lead's call, architecture § 3) |
| SC2-1, R3OH7 — [Ghysels2008] credited with molbuilder's count; SIESTA citing it with nothing held | fixed by the user's decision — [Ghysels2007], held only |
| R2C2 — a stage removed from the description: a traceback or a 500 | fixed |
| the rest (about 120: one-home copies, notes, the numbers at the coordinate doors, units, tests to retire or move, changelog lines) | fixed, each in the round's tally |
## The last readers — two full-text readers, a discipline reader, three readers of round 2's fixes, a reader of the last fixes
Two full-text readers (`engines/vibration.md` whole; the other chapters and the notebook), a discipline reader, three readers of
round 2's fixes, a reader of the last fixes and one of the final batch.

| findings | verdict |
|---|---|
| D-1 — a builder wrote a list of hand-made test inputs into `testing.md` § 6 without the user | fixed by the user's decision, *"Keep 7 only"* — the sentence out, every hand-made test this release added dropped but the kept one (their code fixes kept), two moved onto real runs |
| D-2 — a refused remembered value reset every choice (a builder's rule) | fixed by the user's decision, *"Only the refused one"* — per value, the server naming it |
| D-3 — the lead's call credited to the user | fixed |
| D-5 — the example runs re-made while a builder edited travelling code | re-made again last; the third make identical but for stamps and a random set of methanol's mode signs, so the second's files were kept, byte for byte |
| L3-1, the last reader's 1 — a typed temperature taken unchecked, or wiped by a refused load | fixed |
| F2-1, D-10 — the notebook did not show the which-run design or the number rule | fixed |
| F2-2 — a person's frame weights took truth values and text | fixed |
| F1-1 … F1-5, F2-3, F2-4, L1-1 … L1-4, L2-1, L3-2, L3-3, the e2e's load test asserting marks the load serves as shown | fixed |
| D-6 — a unification raised the test count | fixed — the number door's test one row per door; the suite 7595 → 7467 |
| numpy's spelling in some refusals; the sweep refusal's *each holding its own result*; a mode's sign rule | later — the plan |
## Later — in the plan
- **A mode's sign** — the user's to decide (plan, *Waiting on the user*).
- Numpy's spelling in refusals; the sweep refusal at a stage with no run; SIESTA's spin-channel ε₂ and a GPU-held against a
  CPU-held vibration at one geometry, unverified on a run; the snapshot line's wording and the `largest_move` stem.
- Outside the area: `transport/compose.py`'s provenance reader's way on (R3e); the trajectory page's alias wiring name (R4);
  bare commands in `engines/transport.md` and `engines/siesta.md`, `vibration.md` § 10's *range*, the `.gitignore` exception
  re-including notebook checkpoints (R5).
