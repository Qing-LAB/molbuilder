# F12 fix 49 (the Molbuilder tab's checkboxes, 2.98.1) — the review

**Verdict: closed with 2.98.1.** The four checkboxes of the source panels (DNA's Minimize and Relieve clashes, RNA's
and the peptide's Minimize) sat after their words, each box where its word ended (the user, 2026-12-04: *"fix the
checkbox for all four panels"*). They, and the Slab panel's Orthogonal cell, are now the app's one checkbox row
(`.choice-row`, `lib/form-components.css`): the box first, lined up under the labels; the Form and Backend menus start
where the Sequence field starts.

The lesson: **a widened page rule is a second owner when the app already has one** — 2.98.0 stretched no box, but put
it after its words; the first fix widened the page's own check row, and the reader found the shared one.

## The first reader — 1 (pages)
Explained to the user before any fix; the user: "The shared row", "Test the alignment, Line up the menus".

| id | finding | verdict |
|---|---|---|
| P-1 | no test measures the boxes lined up on the painted page | fixed — `test_a_checkbox_sits_beside_its_own_text` over the five rows, the box at the labels' x; fails on 2.98.0 at its assertion (label 344, box 436 and 488) |
| P-2 | the page's own `.modify-check-row` beside the shared `.choice-row` | fixed — the user: "The shared row"; the five rows on `.choice-row`, the page's class gone |
| P (seen) | the Form and Backend menus start about 14 px left of the Sequence field | fixed — the user: "Line up the menus"; the label column 5em; `test_a_nucleic_panels_fields_start_at_one_x`, failing on 2.98.0 |

## The last reader — 1 new (pages)
Explained to the user before any fix; the user: "Yes, apply and commit".

| id | finding | verdict |
|---|---|---|
| L-1 | the Slab row, a `div`, shows a pointing hand over space a click does nothing in | fixed — the row is the `<label>`, as every choice row; a click anywhere on it toggles the box |
| L-2 | the shared row's comment names only its earlier users | fixed |
| L (seen) | below 480 px the source panels' existing overflow is 16 px larger | not a defect — the same elements overflowed before; the profile's widths are 480 and up |

Tally (counted from the tables): 6 rows — fixed 5, not a defect 1.
