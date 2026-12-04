# F12 fix 44 (parse, structure and builders, first part, 2.95.2) — the review

**Verdict: closed with 2.95.2.** R3e's first part: the charge rules on the one bond rule (the user, 2026-12-04: *"One rule: radii ×
1.2"*), a large molecule's bonds by a neighbour search; the axis kinds named; the vacuum floors below validation; the
builders' rows resolved by `runpoints.part`; the composition record's reader in the versions' words.

The lesson: **a rule moved onto another rule's table inherits every element that table reaches** — the bond rule bonds a
metal to its whole first shell, and the partial-charge formula, written for polar covalent bonds, gave a sodium three
electrons; the user's choice named the metal contact for the phosphate rule, and each other reader of the rule had to be
asked the same question.

## Round 1 — 5 readers (correctness ×2, one-home, notes-and-tests, science)

| finding | verdict |
|---|---|
| A metal touching a phosphate oxygen makes it bridging: a blank charge reads 0 where it read −1 (a K or Mg salt from SMILES, DNA with Na⁺), silent though the user's choice said "said, never silent" (one-home, correctness A, science) | fixed: `chemistry.phosphate_oxygens_on_a_metal` and the electronic state's warning, naming the oxygen and the metal, asking the net charge (after a quaternary ammonium's, ES9); accepted: the charge, written for the changelog; a test (red on 2.95.1) |
| The warning fired on a metal on an ester oxygen, where nothing changed (science) | fixed: only an oxygen the metal makes bridging; a row |
| The partial charges gave a metal more than its valence — a bond per contact, 0.5 e each: Na⁺ over benzene 33 D, DNA with three Na⁺ 51 D, methylamine on gold over the warning line (science; correctness A's Na salt and gold cluster) | fixed: a bond to a metal moves no charge — a coordination, not a polar covalent bond; a row (passes on 2.95.1, 33 D on the first build) |
| A structure with a non-finite coordinate stopped by the neighbour search's own error (correctness A) | fixed: the search over the finite rows; a test (passes on 2.95.1, a raw error on the first build) |
| AMBER RNA's dipole 5.4 → 6.7 D, a mismatched 3DNA duplex 8.38 → 8.15 D: the old 1.95 Å cut-off bonded C1′···O2′ (1.94) and an N6···O6 clash (correctness A, notes, science) | accepted: written for the changelog |
| `G[TPO]G[PTR]G` reads −1 and an odd count: the builder's 1.74 Å clash, OpenBabel short a hydrogen; the old cut-off hid it (science) | accepted: written for the changelog; the builder's geometry later: the plan |
| A divalent ion on one phosphate reads 0 and an odd count; a counter-ion just beyond the reach keeps −1 silently (science) | later: the plan, the user's question at R3e2 (said today where it touches) |
| A quaternary ammonium's warning hides the metal one (a PC lipid with Na⁺) (science) | left as is: one charge advisory (ES9); the quaternary's words ask the net charge with a counter-ion |
| The charge's "none of the charged groups molbuilder counts" where a metal makes the phosphates bridging (science) | not a defect: true of the count; the warning beside it says why |
| § 4's bond-rule row: the charge rules' old cut-offs and a `bond_cutoff` that no longer exists; one caller named; S–H and S–S missing from its measured cases (all five) | fixed |
| § 1 called metal coordination invisible to the phosphate rule (notes, science) | fixed: a metal ion's own charge is; § 1 states the oxygen-on-a-metal pairs and the warning |
| siesta.md named the floors' old home; `siesta/input.py`'s "from the gate" (correctness B, one-home, notes) | fixed |
| Four blank lines where the constants were (correctness B) | fixed |
| The Cell page's hover kept its own "≥ 8 Å" (correctness B, one-home) | fixed: the hover points at the box's own notice |
| Notes calling every record that does not read "composed before 2.10.0" — `reuse.py`, `build.py`, transport.md's opening (one-home) | fixed |
| `_adjacency`'s docstring: "every charge rule" (the partial charges walk `bonds_of`), § 1 for the methylene fix; "already in `_adjacency`" never true (one-home, notes) | fixed |
| The user's words paraphrased in four attributions (notes) | fixed: quoted |
| Axis-kind literals beside the names: wizard, compose (correctness B, one-home) | fixed: the two transport lines; the rest later: the plan, R4 |
| `O3P_BRIDGE_A`, a second answer to "are P and O3′ bonded" (one-home) | later: the plan, the user's question at R3e2 |
| The charge-rules test: two cases in one function (notes) | fixed: three rows |
| The memory test on a synthetic grid (notes) | fixed: a 400-residue polyalanine the builder makes, 4001 bonds (1153 MB on 2.95.1) |
| The "another schema" row used a schema no molbuilder writes (notes) | fixed: a task description's `molbuilder/task@2` |
| The partial charges' cross-checks: HF 2.4, methanol 1.5 D (notes, science) | fixed: measured, 2.2 (the cap) and 1.7 |
| The methylene fix guarded only coarsely; the vacuum notice's number untested (notes) | left as is: neither answer changed; `test_build_findings` fails with the fix skipped |
| AMBER RNA's O2′ angle; a Trp's ring tautomer (correctness A, science) | later: the plan |

## Round 2 — 4 new readers (correctness, one-home, notes-and-tests, science)

| finding | verdict |
|---|---|
| The partial charges moved nothing along any metal bond: LiF, NaF, MgO read 0 D and lost a true warning; CrO₂Cl₂, VOCl₃ lost a false one (correctness, science) | the user's, asked: *"Share one bond's worth"* — a metal's bonds together move at most its strongest one's; fixed; two rows (LiF guards round 1's build; the sodium row red on 2.95.1) |
| The metal warning fired where the count did not move — a neutral phosphate's P=O or hydroxyl, a phosphine oxide, a triester — and displaced the peptide's side-chain advisory (one-home, notes, science) | fixed: one home for the rule at a phosphorus (`_phosphorus_charge`, `_non_bridging_oxygens`, which the protonation asks too); named only where a metal lowers that count; rows (the P=O row, the peptide test, guards of round 1's build) |
| On a charge carried from a run the warning gave a cause that did not happen (all four) | fixed: only where the phosphate rule set the charge — the user's choice spoke of that rule's reading; a row |
| The metal warning carried no peptide estimate, where the quaternary's did (one-home, notes, science) | fixed: one sentence asking the net charge, a peptide's estimate with it, both advisories end with (`_the_net_charge_asked`) |
| A repeating cell's count changed silently (science) | fixed: said as a molecule's, its charge the same rule's — "said, never silent"; a row |
| "the metal ions' (a counter-ion)" untrue for a gold atom (science) | fixed: "whatever charge the metal carries (a counter-ion's; none for a neutral metal's atoms)" |
| The singular words for several contacts; pairs not named as pairs (notes) | fixed: "metals touch N phosphate oxygens"; a row |
| The bond factor printed as a literal (one-home) | fixed: `BOND_RADII_FACTOR` |
| chemistry-correctness: "its phosphate counting no charge" (one-home, notes, correctness) | fixed: "counting no charge for that oxygen", where it lowers the count |
| The way on spelled inline beside its constant (one-home) | fixed: `_DESCRIBED_ANEW`, both older records' words |
| `NONMETALS`' note silent on what a metal is (one-home) | fixed |
| § 4: users incomplete (the protonation, the metal reading), the methylene fix called a charge rule, the metal fact in the wrong row, a tombstone, no NaN sentence (one-home, notes, correctness) | fixed |
| The user's words put where they were not said (notes) | fixed: "choosing 'One rule: radii × 1.2' … as the question put it" |
| A "why not" note and the cap's F–Na example (notes, correctness) | fixed: the note gone, H–F the example |
| The Vacuum hover pointing at a notice gone once a vacuum is typed (notes) | fixed: the notice when blank, the calculation's checks when typed |
| The water row's expectation the code's number; the thiol row's "or more"; the banner (notes) | fixed: the unlabelled water's estimate; "more positive"; "The bond rule" |
| Untested: a record naming no schema; a labelled HF's dipole warning (notes) | fixed: rows, red on 2.95.1 |
| `test_geometry`'s HF "~1.8 D heuristic" (notes) | fixed: 2.2 D, the cap |
| A coordinate of 1e155 Å overflows the neighbour search (correctness) | left as is: no structure has one; the search's own words say so |
| The SMILES salt example rests on a geometry the builder flags (science, correctness) | accepted: the changelog names the DNA with counter-ions and the one salt measured |
| 3DNA's `protonate_phosphates=False` still protonated (science, outside the change) | later: the plan |

## The final readers — two full-text readers and a discipline reader

| finding | verdict |
|---|---|
| The metal warning counted oxygens, never metals ("metals touch 2" for one potassium; "the metal carries" for eight sodiums), and named atoms sorted, so a long list lost its metals (all three) | fixed: metals and oxygens counted apart, each oxygen beside its metal; two rows |
| The warning printed "the bond rule" and "the phosphate rule" (discipline) | fixed: the page's words — "within covalent radii x 1.2, so a blank net charge -- worked out from the phosphate groups -- counts that oxygen as bridging" |
| Transition metals, gold among them, read at 2.20 ("carbon-ish", hydrogen's value) where the contract reads each element's Pauling value; it now decides every metal bond (ft-1) | fixed: the CRC Handbook's Pauling table whole; an element with none moves no charge (methylamine on Au₄ 1.46 → 0.39 D, under the warning line) |
| `_the_net_charge_asked` "every charge advisory"; § 1 citing ES9 for the charge advisories ES9 did not state (discipline, ft-2) | fixed: "the quaternary ammonium's and the metal's"; ES9 states the charge's advisories are one fact |
| `_adjacency` asked from another package under a private name (discipline) | fixed: `bonded_neighbours`, named in § 4 |
| § 4's bond-rule row did not parse; the partial charges' formula not in the contract a test cites; LiF "3.8 D" (all three) | fixed: the row's grammar; the formula and cap in the row; "3.7 D at 1.56 Å" |
| `cell.py`'s module note: one engine fact (discipline) | fixed: the floors named |
| The net charge's help: "PDB load … comes to 0", no carried charge, no metal (discipline, ft-1) | fixed: the run's charge first, the phosphate groups, a metal's oxygen counting none, said |
| science § 2a.1b: "it sees nothing else" beside the metal reading (ft-2) | fixed: the metal's oxygen named, pointing at § 2b |
| `bonds_of`'s docstring callers and wrap; a 102-column line (discipline) | fixed |
| Untested: the metal warning's request for the charge; the bonds' order (ft-2) | fixed: a phosphopeptide test (red on 2.95.1: no finding); the order asserted in the memory test (a guard) |
| "The vibration's bond rule" in some fifteen places (discipline) | later: the plan, R4 |
| The pH 7.4 estimate leaves out SEP, TPO, PTR (ft-1, outside the change) | later: the plan, R3e2, a contract change |
| The provenance rows for a file put there by hand (discipline) | left as is: the record's reader asks the shared versions' door, whose words for another schema are the contract (`job-contracts.md` § 6.1); the rows pin that it does |

## The reader of the last fixes

| finding | verdict |
|---|---|
| The Pauling table cited as the CRC Handbook's; it is Allred's 1961 values as Blue Obelisk tabulates them, OpenBabel's own; the elements with none listed untruly; Am–No missing (lf-1) | fixed: the true source named (no value differs from OpenBabel's), Am–No at 1.3, the elements with none listed |
| The help: "per deprotonated phosphate" (a monoester's −2); "and is said" beside a quaternary ammonium; the run's charge "if it came out of one" though an edit drops the record (lf-1) | fixed: "backbone"; "a warning asks for the net charge"; "when it carries that run's record (not edited since)" |
| The cut after twelve atoms could split a pair when one metal touches two oxygens (lf-1) | fixed: cut after six pairs; a test (red against the earlier cut, at oxygen 43 without its sodium) |
| Continuation lines and widths after the rename (lf-1) | fixed |
| The charge's reason counts a dianion as "2 deprotonated phosphate groups" (lf-1, outside the change) | later: the plan |
| science § 2b: "auto-detected only for backbone phosphates" (lf-1, outside the change) | fixed: "only from phosphate groups (one −1 per bare phosphate oxygen beyond its P=O)" |
| Two phosphopeptide tests found their oxygen by the code's own neighbour function, so on 2.95.1 they failed at the import (found sorting the red rows) | fixed: by distance, as the geometry states it; on 2.95.1 one red at its assertion, one a guard |

## The reader of the very last fixes

| finding | verdict |
|---|---|
| The help: the metal's oxygen "is said" — beside a quaternary ammonium, that one's words are; "no deprotonated phosphate comes to 0" though a carried charge is first (lf-2) | fixed: "a warning asks for the net charge"; "Worked out, …"; science § 2b the same |
| The elements with none stop at Lr; Rf–Og have none too (lf-2) | fixed: "and Lr onwards" |
| "naming each oxygen and its metal" while a long list's rest is counted (lf-2) | fixed: § 1 and the docstring |
| The cut untested (lf-2) | fixed: the test above |

The tally, from the tables: round 1, 25 findings (17 fixed, 2 accepted, 3 later, 2 left as is, 1 not a defect); round 2, 21 (17 fixed, 1 the user's — asked and built, 1 accepted, 1 later, 1 left as is); the final readers, 14 (11 fixed, 2 later, 1 left as is); the last fixes, 7 (6 fixed, 1 later); the very last, 4 fixed — 71 in all.
