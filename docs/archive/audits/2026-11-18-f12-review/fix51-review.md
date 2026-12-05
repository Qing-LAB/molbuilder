# F12 fix 51 (the Cell page's Add, 2.98.3) — the review

**Verdict: closed with 2.98.3.** The person set a hexagonal `b` from two picked atoms and asked "Span + gap" for a
2.936 Å gap; the page added it to the atoms' shadow on `b`'s direction (19.089 Å against |b| = 11.746 Å). First fix:
the span counted in steps of the axis (13.718 Å on theirs). Then the user's design (2026-12-05): *"the span is only
displayed as a reference number ... the gap is only applied to the axis itself ... 'add axis length' and 'set axis
length' have clear meanings"* — Add lengthens the chosen axis by the number typed, its direction kept; the whole
structure's reach is a reference line.

The lesson: **a control that adds to a number the person cannot see is not the person's** — the span was right for a
slab's c and nowhere else, and the person could not tell which number the gap went to.

## The reader — 1 (pages)
Explained to the user before any fix; the user: "Yes, apply and release".

| id | finding | verdict |
|---|---|---|
| P-1 | Add's note advises "add one layer spacing" whatever the axis's length — true only when it is already the reach | fixed — "the axis is the whole structure's reach plus one layer spacing"; the template comment and § 6.1 the same |
| P-2 | a test docstring says Add reads the Length box | fixed — Set alone does |
| P-3 | `spanAlong` names two values `p` | fixed — the cross product is `across` |
| P (asked) | "along b" as steps of b, against the user's "in that direction" | not a defect — the user chose the steps of b ("Yes, that rule") |
| P (seen) | the Add box clips a five-decimal spacing, as the gap box did | not a defect — unchanged from the release before |

Tally (counted from the table): 5 rows — fixed 3, not a defect 2.
