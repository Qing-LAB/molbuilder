# Consolidating molbuilder's plan — every open item read again against today's code (brief)

molbuilder at `/home/qqing/molbuilder`, at 2.110.2 (in the working tree, uncommitted; the last commit is 2.110.1).
The plan, `docs/plans/plan.md`, says of itself: *every open item lives here, said once*. It does not: many open items
live only in archived files the plan names by a phrase or not at all — the finish-line ledger
(`docs/archive/2026-10-31-finish-line-review.md`), the vibration designs moved out of the chapters
(`docs/archive/2026-12-01-vibration-designs-moved-out.md`), and design notes in
`docs/archive/2026-11-19-plan-consolidation.md`. The person found one (LEAD1, one lead run for both electrodes) only
by asking. The plan is being rebuilt so that it alone is the complete, true picture. Your job: read again, against
today's code and chapters, every item of your slice (below), and give each one verdict.

## Per item

1. Read the item where it is written (its row, and the text it points to).
2. Read the code and the chapter it is about, today — search by name; line numbers in old rows are stale.
3. Give exactly one verdict:
   - **DONE** — today's code does it (or the chapter now says it): the evidence in one line (file:line, a test, or the
     release that did it — `docs/process/changelog.md` and `git log --oneline` help).
   - **OPEN** — still to do: say in ONE plain line what remains (what a person or a developer would see change), the
     owning chapter, and where it belongs: **before the proof** (wrong or misleading today on molbuilder's own road),
     **after the finish line** (new science or a feature the three roads do not need), **Sol** (only the person's Sol
     runs can show), or **the person's word** (a choice only the person can make — say the choice).
   - **OBSOLETE** — the thing it is about no longer exists, or a later design superseded it: why, in one line.
   - **DUPLICATE** — the same as another item (name its id and source); one line.
   - **DROP?** — a case no reasonable person creates on molbuilder's own road, or a tidy-up with no effect anyone sees,
     kept as an item only by inertia: why, in one line. (The person decides; you only flag.)
4. Do not fix anything. Do not invent new items beyond one line under an item you read, where its neighbour in the
   code is plainly the same issue.

## The person's standing rules (they decide verdicts)

- *"we want to work with rationale users who understands the contract. i don't want loops of review/fix about cases
  that are simply obsurd"* — a corner case such a user does not create is DROP?, never work.
- A decision the person made is quoted as theirs and never re-opened; where a row records the person's words, keep
  them in your line.
- Plain words: say what changes for a person, never a code name alone.

## Conduct and output

Read-only: never edit the repository, never run the test suite or the server, never `git checkout`/`git restore`,
never `rm`, never read `projects/`. Small read-only Python is fine. Write ONLY your report:
`/tmp/claude-1000/-home-qqing-molbuilder/595a110f-f77f-4a5f-b026-1892ada3ffa6/scratchpad/r5/consolidate/<slice>.md` —
a one-line tally at the top (`DONE n · OPEN n · OBSOLETE n · DUPLICATE n · DROP? n`), then one table:

| id (or a short name) | source (file, section or line) | verdict | one line: what remains / why | owner chapter | where it belongs | evidence |

Your final message: the tally and the report's path.

## The slices

- **V1** → `V1.md`: `docs/plans/plan.md`, *Open from shipped work* (every bullet, from "From 2.108.0" to the end of
  "From the vibration framework, R3d2d"), and the two open lists under § 1 (Raman in steps) and § 2 (R4).
- **V2** → `V2.md`: `docs/plans/plan.md`, *Open beside the finish line — low harm, waiting* (every bullet and
  sub-bullet), *Waiting on the user*, *After the finish line*'s bullets *Designed, not built*, *When needed*, *Still
  the user's words*, and § 4 (molbuilder on PyPI) — for PyPI only say whether anything of it is done.
- **V3** → `V3.md`: the ledger's **AFTER-SCIENCE** (28 rows, `## AFTER-SCIENCE`) and every item of
  `docs/archive/2026-12-01-vibration-designs-moved-out.md`; for each science row, the design notes the plan says are in
  `docs/archive/2026-11-19-plan-consolidation.md` under its section, where there are any.
- **V4** → `V4.md`: the ledger's **AFTER-SOL** (13), **AFTER-FEATURE** (12), **USER** (10) and **USER-5t** (7), and the
  plan's *After the finish line* bullet *Only the user's Sol runs can show* (its items beyond the ledger's).
- **V5** → `V5.md`: the ledger rows listed in `foundby-part00` beside this brief (86 rows from the ledger's *Found by …*
  sections that carry no closing word; each line gives its ledger line number).
- **V6** → `V6.md`: the same for `foundby-part01` (88 rows).
