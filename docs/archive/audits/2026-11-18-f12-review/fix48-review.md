# F12 fix 48 (R3e2d, structure and builders one home each, 2.98.0) — the review

**Verdict: closed with 2.98.0.** A peptide's clash is said after the build, as a DNA or RNA clash is, and the peptide
builder offers Minimize — OpenBabel's UFF through the one door the duplex's clash relief runs (the user, 2026-12-04:
*"Note it, offer Minimize"*). With it, `r2-8`'s structure and builder items, one home each: one bounds check for an
atom index — the map doors, labels and channels, the edit operations and their routes, a selection by click, the
command line — every bad index named at once; the label store's one reader, the held-atoms door through it; one plane
table; one layer rule; one merge for an appended atom or slab; the numbering from one table (`pyscf_numbering`
deleted); the AMBER names from the residue tables; one true-or-false reader at the build door.

The lessons: **a unification reaches every door, and the sentence that states it names only the doors it reached** —
round 1 found the routes and the command line still checking for themselves, and the last reader found the rule
sentence claiming Delete, the range selection and the channels. And **a change to one check's words is a change to
what a person reads everywhere it is asked** — the command line had named every bad index; the one check named the
first; the user: *"Name them all"*.

## Round 1 — 4 readers (correctness, one-home, notes-and-tests, pages)
Four readers: correctness (C), one-home (O), notes-and-tests (N), pages (P). Explained to the user before any fix; the user: "This looks fine to me. Go ahead."

| id | finding | verdict |
|---|---|---|
| O-1 / N-1 / C-4 | C-12 stopped short: the add_atom and orient routes, the command line's two checks kept their own; rotate about a stale selection's centroid a 500, recenter numpy's words; "was a 500" untrue | fixed — the routes pass the index to the op, rotate and recenter check first, the command line asks the one check; a route test (4 rows, each failing on 2.97.0) |
| O-2 / N-8 / C-2 | the Slab panel's planes read 111, 100, 110 | fixed — the one table written 100, 110, 111 |
| N-7 / C-3 / O-9 | the held-atoms setter refused an array or a set; a refused write kept the bad value | fixed — any list of indices, each by the store's one index rule, nothing changed on refusal; a test |
| N-4 | the clash credited to the tyrosine's ring, not its hydroxyl hydrogen | fixed — chapter, docstrings, test |
| O-3 / N-2 / N-6 / C (text) / P-2 | sentences naming the clash check nucleic-only; "Two ways"; the relief's backbone; OpenBabel's uses; the true-or-false refusal | fixed |
| O-4 / N-3 / C-1 | `pyscf_numbering` still named in the overview; the module's "one named FACT function each" | fixed |
| O-5 | `map_from_user_index` unstated | fixed — overview § 2.2a, `__all__` |
| O-6 | `_order_record_type` beside `_atom_permutation()` | fixed — one helper |
| O-7 / N-5 / N-10 / C (text) | stale notes (the old layer rounding, the removed plane message, `fcc{100,110,111}`); test helpers on the old layer rule | fixed |
| O-8 | review-item IDs in eight code comments | fixed — each its owning section |
| N-9 | `test_modify`'s docstring "raises IndexError" | fixed |
| N (wording) | `yes_or_no`'s "every builder" | fixed — "every true-or-false ask the build door passes" |
| N (tests) | the panel stand-in test; no setter test; Minimize's atoms and title untested | fixed — a table row (sent and recorded), the setter test, the Minimize test |
| P-1 | the Minimize box stretched across its row (and DNA's, RNA's, Relieve clashes) | fixed — one style rule, a checkbox in a source row its own size |
| P-3 | the clash note's "where the build offers it" under DNA and RNA too | accepted — a visible change, for the changelog |
| N (browser) | no browser test of the peptide Minimize box | left as is — a new e2e only when the user asks; the panel row and the route tests hold the wire |
| C-23 (from the build) | `_two_lists` and `_column` keep their own list checks | left as is — two record kinds whose callers catch two refusal classes apart |

Tally (counted from the table): 17 rows — fixed 14, accepted 1, left as is 2.

## Round 2 — 3 new readers (correctness, discipline and notes, pages)
Three new readers: correctness (C, no findings), pages (P, no findings), discipline and notes (D). Explained to the user before any fix; the user: "Name them all" (D-4), "Yes, apply them" (the rest).

| id | finding | verdict |
|---|---|---|
| D-1 | a test row and the test file's header: the clash with the tyrosine's ring, the check nucleic-only | fixed — the hydroxyl hydrogen; every DNA, RNA or peptide build; the row's id |
| D-2 | the chapter's "after Minimize 1.36 Å" is the peptide bond, not the former pair | fixed — the clash cleared, the closest contact then the peptide bond |
| D-3 | the clash line's note: the tightest legitimate contact ~1.5 Å | fixed — the peptide bond, 1.33 Å as built, 1.36 Å after UFF |
| D-4 | the command line names only the first bad index (2.97.0 named all) | fixed — the user: "Name them all"; the one check names every index outside in one refusal; tests at the owner and the command line |
| D-5 | "anchor" spelled two ways in one refusal | fixed — "anchor index"; each route row asserts its words; the older add_atom route test reads them |
| D-6 | the route test's "every edit route" (Delete ignores an index) | fixed — "every edit route that reads the atoms it names" |
| D-7 | where the one bounds check is stated narrower than its use | fixed — overview § 2.2a, the module header |
| D-8 | notes untrue: section citations (layer rule, lattice constant, plane table); the meta route's "source of truth"; the AMBER comment's one table; the peptide comment's place; the orient route's comment; `generateText`'s "as a nucleic panel's are" | fixed — each; DNA's clash relief now recorded as it is sent (one rule for a kind's own asks; the user's yes), a panel-table row |
| D-9 | the setter restates the label store's sort-and-dedupe | fixed — one reader, `structure._label_indices`, asked by the validator and the setter |
| D-10 | leftovers: blank lines; two docstrings restating the residue-id rule; `_atom_permutation`'s docstring; the setter test tries no set | fixed |
| P (not raised) | `[TPO]GY` gets the clash note and the general close-atoms note on one pair | not a defect — both advisory, as a DNA mismatch already is |
| C (measured) | "the 1 atoms" for a one-atom structure; typed-alike indices refused by the edit routes; refusal order | not a defect — off the road; the page sends whole-number picks |

Tally (counted from the table): 12 rows — fixed 10, not a defect 2.

One new reader (F). Explained to the user before any fix; the user: "Yes, apply them".

| id | finding | verdict |
|---|---|---|
| F1 | the rule sentence: "every door that takes an atom index" — not Delete (ignores one by design), not the index-range selection (its own range words), not a channel's atoms (checked one at a time, the first bad index named) | fixed — channels through the one check, every bad index named (`structure._atom_indices`, the one-at-a-time `_atom_index` gone); the sentence names the doors that use it, Delete and the range row said; a channel row |
| F2 | the setter test's expectations only in the setter's docstring | fixed — `structure-annotations.md` § 2: any list, read as every label's are, a refused write changing nothing |
| F (leftover) | the Modify routes' header: the planes from `modify`; `checked_indices`'s "every map door" | fixed |
| F (wording) | the anchor refusals now carry the op's name ("add_atom failed: …") | not a defect — rotate and translate already do; the page never sends a stale anchor |
| F (test) | the `--electrode` centre's refusal untested | fixed — `test_an_electrode_centred_on_no_atom_is_refused_naming_each`, failing on 2.97.0 at its words |
| F (test) | the Slab panel's plane order unstated and unpinned (it slipped once in this change) | fixed — `junction-cell.md` § 5 states (100), (110), (111); the stacking table's test reads the meta route (a guard: 2.97.0 had the order right) |
| F (changelog) | DNA's Relieve clashes recorded, but no page reads the record | not a defect — kept off the changelog's visible list |

Tally (counted from the table): 7 rows — fixed 5, not a defect 2.
