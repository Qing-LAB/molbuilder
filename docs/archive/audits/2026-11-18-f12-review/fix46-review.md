# F12 fix 46 (R3e2b, the builders' geometry, 2.96.0) — the review

**Verdict: closed with 2.96.0.** The person's Minimize choice for an AMBER build (the user, 2026-12-04: *"why not offer the
option?"*); tryptophan's ring hydrogens; a contact between two residues taken for a bond no more.

The lesson: **fix the cause where the harm is made, not the geometry around it** — the phosphopeptide's charge was wrong
because OpenBabel took a 1.74 Å contact for a bond; turning the group away moved the clash into its own residue, and the
answer was to delete the false bond and give back the hydrogen it displaced, no atom moved.

## Round 1 — 4 readers (correctness, one-home, notes-and-tests, pages)

The correctness reader's review straddled edits: I began the round's fixes before it reported (a slip, owned) — round
2 reads the final tree whole.

| finding | verdict |
|---|---|
| The added-group turn packed TPO's phosphate onto its own methyl (2.64 Å, hydrogens 1.05 Å) or its carbonyl (0.82 Å); the turn could not meet the rule for TPO (one-home, correctness) | fixed: the turn removed — `peptide.py` as 2.95.3's; the cause fixed instead: two residues bond only by their backbone (`chemistry._BACKBONE_LINKS`), a perceived bond between them otherwise deleted, each atom given back the hydrogen it displaced; G[TPO]G[PTR]G 66 → 68, G[TPO]GYG 59 → 63, G[TPO]GFG 60 → 62, [TPO]G[PTR] 52 → 54 — every atom its formula's; a test (4 rows red on 2.95.3) |
| The mid-edit tree re-derived every deleted-bond atom's hydrogens — PTR's CE1 two (correctness) | fixed: only the hydrogen displaced given back; a ring's table atoms alone counted anew |
| The phosphate still 1.74–1.88 Å from a ring two residues on (correctness) | later: the plan — a peptide's Minimize, or another placement, the user's |
| `dispatch` named a backend (`chosen != "amber"`), against § 1's "no rule names one backend's abilities"; the label "Minimize (AMBER)" (pages, one-home) | fixed: each module declares `MINIMIZE` beside `DUPLEX`; `backends.minimizing_backends()`; the refusal and the page's hover read it; the label "Minimize" |
| A duplex with Minimize told "choose the amber backend", which builds none (pages, one-home) | fixed: for a duplex no minimizing backend builds — *"… which offers none -- leave Minimize off."*; a row |
| The refusal in code names, not the menu's words (pages, one-home) | fixed: `BACKENDS` words, "Minimize"; the test's rows |
| tabs.md: no Minimize in the DNA/RNA rows or the sent fields (pages, one-home, notes) | fixed |
| No test drives the checkbox (pages, notes) | fixed: `test_the_minimize_box_reaches_the_request` (the RNA panel wired, its box ticked) |
| M6's and deployment's lists of routed tools; § 4's flowchart and "Adding a backend"; "two controls the CLI doesn't expose" (one-home, notes) | fixed |
| Untrue notes: the Trp numbers (CD1 or CE3, 1.74 or 1.18 Å); the § 3 pointer; the amino acids "by templates"; `_protonate_openbabel`'s "nucleobase's"; `_yes_or_no`'s two asks; the macro's note; the methylene repair after sander unsaid (one-home, notes) | fixed |
| sander's timeout escaping as a bare `TimeoutExpired` (one-home, correctness) | fixed: said as tleap's is |
| The amber backend's detection names tleap alone (one-home) | left as is: sander and cpptraj come in the same AmberTools package |
| The clash note could name the Minimize choice (notes) | fixed: "(the Minimize choice, where the backend offers it)" |
| "A group already clear is placed as its row states" untested (notes) | not a defect now: the turn is gone |

## Round 2 — 4 new readers (correctness, one-home, notes-and-tests, pages)

| finding | verdict |
|---|---|
| Histidine's ring built wrong as tryptophan's was — ND1 and NE2 no hydrogen, CD2 two — while the new notes say every ring is right (notes) | fixed: HIS in `AMINO_ACID_RING_BONDS`, neutral with its hydrogen on NE2 (the tautomer most builders and AMBER take), said in § 2; rows (red on 2.95.3) |
| The given-back hydrogens point into the contact — [TPO]xY's 0.65 Å apart, an O3P hydrogen 0.93–0.97 Å from CE1 (correctness, notes) | later: the plan item, its distances written in, the placement the user's |
| The backbone link with two homes — `_BACKBONE_LINKS` by names beside `backbone_links` (one-home) | fixed: the nucleic links from `backbone_links` by atom, as clash relief takes them; the peptide bond `_PEPTIDE_BOND` alone by name |
| Notes naming one backend's ability; the hover's "in vacuum"; `built` and `DUPLEX` without `MINIMIZE` (one-home, notes, pages) | fixed |
| builders.md § 7 restating chemistry.md's paragraph, garbled; chemistry.md's heading "A nucleobase's" (one-home) | fixed: § 7 points to chemistry.md § 2; "A ring's bond orders are its chemistry" |
| cpptraj's timeout unwrapped (one-home) | fixed |
| The contact test's even-count assertion pinned nothing; "a hydrogen short … a radical", 40 + 28 (notes) | fixed: the claim "two hydrogens short, -1 or -2"; 39 + 29; the parity assertion dropped |
| "tleap output failed …" when sander's output is checked (notes) | fixed: "tleap and sander output" |
| No test sees the page's box or its hover; a minimized DNA untested; the atoms through sander unchecked; the box test runs a whole minimization (notes, pages) | fixed: `test_a_nucleic_panel_offers_minimize_by_the_backends_that_do` (the rendered page); the minimized test over RNA and DNA, the atoms as built; the box test on a backend that refuses it, no minimization |
| The plan lists shipped items as open (one-home, notes) | the plan's own commit after the release |

## The final readers — a full-text reader and a discipline reader

| finding | verdict |
|---|---|
| A regression: an RDKit 3′-phosphate (its own residue, `2PO`) with hydrogens "on" lost its O3′–P bond as a contact — a hydrogen on the P 0.33 Å from the O3′ (full-text) | fixed: `backbone_links` answers a 3′-phosphate cap's link (residue r's P after nucleotide r−1's O3′); a test (3 rows; guards this release's earlier build — 2.95.3 was right) |
| "Two residues bond only by their backbone" spelled in the hydrogen step and again in clash relief, already differing; the ring step's name saying half of what it did (discipline) | fixed: `chemistry._contacts_between_residues`, the one rule both ask; `_ring_bond_orders` sets orders only; 60 nucleic builds (duplexes, mismatches, relief, forms, every AMBER/RDKit terminal with hydrogens on) identical to 2.95.3 |
| Running an AmberTools step written three times, the new copies without tleap's by-hand line; timeouts typed twice (discipline) | fixed: `_amber._step` — tool, arguments, time, the file it must leave; the by-hand line once, the seconds from the exception |
| The His/Trp measurement said untruly — many His builds were the valid Nδ1 tautomer; Trp's second hydrogen on CZ2 too (full-text) | fixed: said as measured; histidine now the Nε2 tautomer wherever it sits |
| The header omitting histidine (both) | fixed |
| The duplex comparison unfinished on the final tree (full-text) | done: 60 builds identical |

## The reader of the last fixes

| finding | verdict |
|---|---|
| `_protonate_openbabel`'s and `backbone_links`' docstrings naming `_ring_bond_orders` for what `_contacts_between_residues` does (lf-1) | fixed |

The tally, from the tables: round 1, 14; round 2, 10; the final readers, 6; the last fixes, 1 — 31 in all.
