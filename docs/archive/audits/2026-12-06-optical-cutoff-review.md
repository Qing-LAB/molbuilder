# The optical spectrum cutoff explained (2.99.4) — the review

**Verdict: closed with 2.99.4.** The person asked (2026-12-06) for the theory of the optical spectrum cutoff in the
document — "where the integral comes from and how it is impacted by the coverage of the energy range", with an
example, a diagram, a plot — and for "a better help in the UI and in document to explain what it is, how it translates
to energy, and what it should be compared to optical energy, and how different bases is sensitive to this". Done:
`science/vibrational-optical-response.md` § 3.1a (the old *The cutoff* paragraph moved into it), two figures, the
setting's help, the engines chapter's option line. On the review's finding that a web page cited by the help showed
as a bare title, the person chose "Link web addresses too": the bibliography's reader gives a web page its address,
and the help and the References index link it.

The lessons: **count what the engine computes by the engine's own rule**, and **a cutoff on a line that moves
between the two pushes counts it at one alone** (the last reader's, below). The first — the pairs were first counted as filled below
the Fermi level and empty above it; SIESTA, at the run's 300 K, also takes the states within about 0.6 eV of it on
both sides (`Src/transition_rate.F`), 3.31 million pairs at 3 Ry, not 3.26.

## Round 1 — 2 readers (the physics, notes-and-tests)
The physics (P), notes and tests (N). Explained to the person before any fix; the person: "Yes, apply them", "Link web
addresses too".

| id | finding | verdict |
|---|---|---|
| P-1 / N-8 | the pairs counted with a sharp Fermi level, not SIESTA's 300 K test; the estimated times without the call's fixed part | fixed — recounted by SIESTA's rule (10 eV: 14.6 %, about 1.2 h); a minute added |
| N-1 | the help's new citation, a web page, shown as a bare title: the help linked DOIs alone | fixed — the person's choice: `references.citation_for` gives a web page's `url`; the help and the References index link it; two tests |
| P-2 | the exception to "a lower cutoff = the full spectrum cut there" named the wrong pairs | fixed — the tails, below the cutoff, of the pairs just above it (±20 broadenings, `Src/optical.F`) |
| P-3 / N-9 | § 5.1 tied the 8.1 h to the run whose calls took two hours; "every occupied with every empty" under a cutoff | fixed — the later run named as its own; "up to the cutoff" |
| P-4 | "287 Å³" against the table's whole numbers (288); "the same 290 Å³ is … 0.12 % of the static" | fixed |
| N-2 | the bibliography's note cited § 3.1 | fixed — § 3.1a |
| N-3 | the help: "small molecules" for a periodic hydrogen chain; "8.1 h a point" for one point measured | fixed — "small cells"; "at its equilibrium point" (and the engines line) |
| N-4 | "the cut" in § 3.1a, a word § 9 keeps for the activity line | fixed — "the cutoff" |
| N-5 | a pair's weight per coupling (§ 3.1) and per strength (§ 3.1a), unlinked | fixed — one clause; the help "for the same strength" |
| N-6 / P-5 | the figure's "1/400" only static; the grey band read as what a basis describes | fixed — redrawn |
| N-7 | the figure script: "one of two ways", three now | fixed |
| P (observation) | "read from a finished run": no door cuts the spectrum | fixed — "by hand today, from its `.EPSIMG` files" |
| P (order) | the item's `refs` after `tier`, where the other items open with it | fixed |
| N (untested) | no test that every citation a setting shows can be followed | fixed — a guard |

Tally (counted from the table): 14 rows — fixed 14.

## Tests
- `test_catalogue_refs.py::test_a_web_page_source_carries_its_address` — fails on 2.99.3 at its check (no `url`).
- `test_form_schema_help_refs_js.py::test_a_paper_links_its_doi_and_a_web_page_its_address` — fails on 2.99.3 at its
  check (the web page's row has no link).
- `test_catalogue_refs.py::test_every_citation_a_setting_shows_can_be_followed` — a guard: passes on 2.99.3.
- `test_catalogue_refs.py::test_an_address_alone_is_an_address_and_a_note_is_none` (L-7) — fails on 2.99.3 at its
  check (DLMF's address `None`).
- `test_docs_tab.py::test_an_index_row_says_what_its_owner_says[a-web-page-citation]` (L-7) — fails on 2.99.3 at its
  check (the cell "—").
- The chapter, help and figures: no test (words and drawings); `test_every_document_draws_e2e` draws the new diagram
  and loads the two figures.

## The reader of the fixes — 1 new (correctness)
Its findings explained to the person before their fix.

| id | finding | verdict |
|---|---|---|
| F-1 | the help's words also head `Optical.Energy.Maximum` in a prepared deck, unsaid in the changelog | fixed — said |
| F-2 | the changelog kept "read from a finished run", which round 1 made "by hand" in the chapter | fixed |
| F-3 | the changelog's "recomputed by both" | fixed — the polarizability by the physics reader, the pairs by all three |
| F-4 | the citation guard's note promised a book's publisher; it checks a year | fixed — the note says what it checks, a guard |

Tally (counted from the table): 4 rows — fixed 4.

## The context consolidated (the person, 2026-12-06: "consolidate, update document to enrich these context/estimation with theory behind them")
§ 3.1a gained what the cutoff touches (the Raman strengths alone), the laser's weight ratio (twice its energy too
near), a molecule's gap against a junction's none (CO₂'s carried run: absorbing from 8.4 eV, its Raman change 18 % off
at 10.2 eV, 0.35 % at 20.4 eV), how fast the part left out falls (a power, 3.5 and 9 times per doubling on the
junction), a ladder of cutoffs on the junction (5, 10, 20 eV), and a mode's error read from the run itself (its
strength at half the cutoff: a bound for α where the part left out at least halves per doubling, a size for a
strength); the help two lines. Read by a last reader before the commit.

## The last reader — 1 new (notes and tests)
Its findings explained to the person before their fix.

| id | finding | verdict |
|---|---|---|
| L-1 | the help's "settles from about 20 eV": CO₂'s lines move between the two pushes, and a cutoff between a line's two places counts it at one push alone — 8.4 % off at 28.0 eV, 13.7 % at 30.3 eV | fixed — the help's measured pair and a line on moving lines; the chapter's bullet, the lines' places (27.65 / 28.23, 30.16 / 30.87 eV) |
| L-2 | CO₂'s first line at 8.37 eV, said 8.3 | fixed — 8.4 |
| L-3 | the release notes: three new tests, one a guard; the help's two lines unsaid; "the Raman strengths alone" against the chapter's polarizability too; this record unfinished | fixed |
| L-4 | the optical deck's comment: "every occupied state coupled with every empty one" | fixed — "up to Optical.Energy.Maximum" |
| L-5 | the ladder's times not said estimated; "25 modes" unsourced; "23 % … (below)" names no row | fixed — said; the run's 25 modes; the figure |
| L-6 | the figure data's note on its blanks | fixed |
| L-7 | the References index's link and the address reader's other two branches untested | fixed — two tests, each failing on 2.99.3 at its check |
| L-8 | the page test's note named a door it does not use | fixed |

Tally (counted from the table): 8 rows — fixed 8.

## The reader of the last fixes — 1 new (notes and tests)
Its findings explained to the person before their fix.

| id | finding | verdict |
|---|---|---|
| R-1 | "0.4 % at every cutoff from 19.5 to 27.5 eV": a weaker line (26.32 / 26.24 eV) swings it to −0.8 %; a third line (29.10 / 30.49 eV) in the 30.3 eV value | fixed — every moving line named, the measured values |
| R-2 | the CO₂ row "1250 cm⁻¹" is, in every CO₂ the chapter names, the antisymmetric stretch — Raman-inactive; the new "0.35 % is the size of 0.34 %" compared two modes, and the help's "0.34 % or less" leaned on it | fixed — the clause dropped, the row's mode said; the help gives the active stretch's 0.35 %; the 10 Ry measure of the active stretch to the plan |
| R-3 | the CO₂ numbers without their laser; the help without "along z" | fixed — 633 nm; along z |
| R-4 | the help: the infrared "from the force constants" | fixed — "from the force-constant run" |
| R-5 | the deck comment read as a cap on the empty state's energy | fixed — the pair's gap |
| R-6 | the changelog's "by all three readers" | fixed |
| R-7 | two tests pin the link's words (the host), no chapter states them | fixed — `web/tabs.md`, `engines/template.md` say it |
| R-8 | the help's "compare at nearby cutoffs" without how; this record's tests and lessons; a test file's trailing line | fixed |

Tally (counted from the table): 8 rows — fixed 8.

## A narrow last read — 1 new (notes and tests)
Its findings explained to the person before their fix.

| id | finding | verdict |
|---|---|---|
| N-1 | the CO₂ percentages are the Raman change's, ∂α/∂Q, called the strength's; the strength, its square, is about twice as far off; "a mode's strength is the change of α" | fixed — "Raman change"; the strength the square, per step |
| N-2 | the changelog's 0.35 % read as against 10 Ry | fixed — between 20.4 eV and 3 Ry; its 10 Ry measure to the plan |
| N-3 | the help's and § 6's 0.35 % without its laser | fixed — at 633 nm |
| N-4 | the help's "compare at nearby cutoffs" without how | fixed — by hand, from the data file or the `.EPSIMG` files |
| N-5 | the optical deck comment a fragment, without the two broadenings | fixed |

Tally (counted from the table): 5 rows — fixed 5.
