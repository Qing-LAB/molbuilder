# F12 fix 45 (R3e2a, the charge's last gaps and the backbone link, 2.95.3) — the review

**Verdict: closed with 2.95.3.** A group-1/2 metal ion on a blank charge warned, never counted (the user, 2026-12-04: *"Warn, don't
count"*); the P–O3′ link's two questions (the user: *"Two questions, two words"*); the phosphorylated residues at −2 in
the pH 7.4 estimate; the charge's words counting groups.

The lesson: **"one finding" must not mean "one fact said"** — the order that keeps the charge's advisories to one finding
silenced a free counter-ion whenever another advisory held the slot, against the user's "name each such atom"; one
finding carries every part the decisions ask it to name.

## Round 1 — 4 readers (correctness, one-home, notes-and-tests, science)

| finding | verdict |
|---|---|
| A free alkali/alkaline-earth ion never named when the quaternary ammonium's or a phosphate's metal advisory held the one finding; the asked sum wrong (DNA with one Na touching and two free; Na + Mg) (science, correctness) | fixed: the one finding built from parts — the quaternary ammonium's or the phosphate's metal, and beside either or alone every alkali/alkaline-earth ion neither named, the ask summing them; rows (mixed, a quaternary ammonium beside a free ion — red on 2.95.2) |
| A neutral sodium atom, a Li₄ cluster told "+1"; the ask's examples never the halide (science) | fixed: "+1 as an ion (none as a neutral atom)"; "(a phosphate, a carboxylate, a halide)" |
| The peptide advisory's "(Asp/Glu protonated, Lys/Arg neutral)" on a phosphopeptide holding none; the advice "state net_charge = -2" on a neutral acid (all four) | fixed: "…, a phosphorylated residue's phosphate with both its protons"; accepted: "protonate the structure to match and state net_charge = N", written for the changelog |
| The self-check's raise sites "failed connectivity check", its docstring "broken", its name (all four) | fixed: `stretched_backbone_link`; "failed its backbone check"; "and beyond a bond (P-O within 2.08 A)" when not linked; tests |
| "bridge"/"bridged" left for what is "linked" — § 4's clash-relief row, the orientation check's local, comment and printed message, clash relief's local, builders.md (one-home, notes, correctness) | fixed: "link" throughout, the printed message "no preceding O3'-P link" |
| `expected_pH7_peptide_charge`'s docstring without SEP/TPO/PTR (all four) | fixed |
| The bond rule's sum written in `bond_reach` and three times in `bonds_of` (one-home) | fixed: `_reach_of_radii`, the one formula both ask |
| `metal_ions` names more than it answers; its note "is_atom's reading" (one-home, notes, correctness) | fixed: `alkali_and_alkaline_earth_atoms`, `resolve_element` named |
| "the one charge each takes in every compound" (science) | fixed: "usual charge as an ion" |
| `phosphate_charges` beside `formal_charge_from_phosphates`; the documents name the latter as the charge step (one-home, notes) | fixed: § 1's charge step names `phosphate_charges`, summed; left as is: `formal_charge_from_phosphates` the public sum, the same value, its other mentions true |
| § 1: "both end with"; the ester/P=O "is not named"; the docstring "carried … hears nothing" (notes) | fixed: § 1's one-finding paragraph; each part's silence said |
| science § 2b "warned of the same way"; `electronic_state`'s example words (one-home) | fixed |
| A repeating cell's free ions silent (science) | left as is: the user's decision — a crystal is not warned; § 1 says "a repeating cell" |
| Untested: a crystal not warned; group 2 at +2; the warnings' order (notes) | fixed: rows "apart, in a repeating cell", "a magnesium apart"; the quaternary-ammonium test |
| Untested: a neutral phosphate's words beside a deprotonated one (notes) | left as is: the words count groups — the dianion test and DNA's word tests pin it |
| `test_dna_double_strand`'s docstring quotes "backbone is broken" (notes) | left as is: the words of a past failure, as history |
| A NaN P–O3′ distance passes the self-check (correctness) | not a defect: no builder writes one |

## Round 2 — 4 new readers (correctness, one-home, notes-and-tests, science)

| finding | verdict |
|---|---|
| The ask invited a sum whose parts overlapped: a phosphopeptide's phosphate named and counted again in the pH 7.4 estimate (−3 where −1); a counter-ion inside the quaternary ammonium's "any other charged group" and again as "the ions' +1"; a repeating cell's sum leaving out free ions (science, correctness) | fixed: no sum offered — each part says what the blank charge leaves out (the phosphate's metal *"… leaves out the phosphates' -1 there"*, the count without the metals against with), and the ask is *"the net charge of the structure as it stands, each charged group counted once"*; tests |
| A quaternary ammonium silenced a metal that lowers the phosphate count — a phosphocholine with Na⁺ asked +2 where its charge is +1 (all four) | fixed: every part that holds is said in the one finding — the user's "said, never silent"; a test (red on 2.95.2) |
| A touching sodium's +1 never said (one-home) | fixed by the same: the part says the phosphates' charge left out; the metal's own charge is the structure's to state, counted once |
| The one finding, standing in for the peptide's advisory, dropped "protonate to match" and the anion's basis; "state net_charge = N" beside a counter-ion would be wrong for the whole (correctness, science) | fixed: `_at_ph_7_4`, one advice for both — alone, *"set the structure's protonation to match and state net_charge = N"* with the basis; beside other parts, *"… the peptide's N counted once with the rest"* |
| "protonate the structure" for an acid whose proton is taken (science) | fixed: "set the structure's protonation to match" |
| An Mg in a Grignard, a porphyrin told "+2 as an ion" (science) | left as is: the user's decision warns every alkali/alkaline-earth atom; the words say "as an ion (none as a neutral atom)" and the ask no longer invites a sum of the listed groups |
| The ions' gate written twice; the group word reversed from the charge; `USUAL_ION_CHARGE` naming more than it holds (one-home) | fixed: `_blank_in_a_molecule`, one gate; `ALKALI_AND_ALKALINE_EARTH`, each element's group word and charge in one table |
| The link's bond pair asked twice (one-home) | fixed: `BackboneLink.bonded_within`, which `linked` and the self-check's words read |
| "summed" in the docstring; "every such atom named" past twelve; the help's "a warning asks" for a crystal; a crystal on PySCF warned though "a repeating cell is not" (all) | fixed: the docstring; "(a long list's rest counted)"; "in a molecule"; "a calculation that repeats the cell is not warned (SIESTA's; PySCF computes a cluster)" |
| "the ions' +1" for one ion (correctness) | fixed by the redesign: no such clause |
| "bridge" in science/overview.md and a test docstring; "connectivity check" in test_backends (one-home, notes, correctness) | fixed |
| "ships" against "makes" (one-home) | fixed: "makes" |
| builders.md § 2 without the self-check's second clause (notes) | fixed |
| Untested: the ions' ask; Na and Mg together; the advisory on a phosphopeptide; thirteen ions (notes) | fixed: every row asserts the ask; rows "a sodium and a magnesium apart", "thirteen apart"; `test_a_phosphopeptide_is_advised_at_ph_7_4` (red on 2.95.2) |
| Periodic DNA with free counter-ions runs at −n silently (science) | left as is: the user's decision, a crystal not warned |
| The built peptide's termini — a neutral NH₂ and an aldehyde C-terminus — so the estimate's "termini cancel" does not hold (science, outside the change) | later: the plan, R3e2b |
| "2.08 A … within 2.08 A" when a link rounds onto the reach (correctness) | not a defect: no builder writes one |

## The final readers — the discipline reader; then the user's word

The discipline reader found the touching sodium's charge dropped by round 2's redesign, the amount a metal leaves out
worked out twice, the group words spelled outside their table. The two full-text readers were stopped when the user
said, 2026-12-04: *"why are we so obsessed with the charge setting by molbuilder itself? a simple note is all we have or
a reported number reminder is fine. you are not the fucking engine that generates data."*

| finding | verdict |
|---|---|
| Every finding of the charge advisories' words — the touching metal's charge, the amount left out computed twice, the group words, the long list's pairs, the pH advice beside the parts (discipline, and rounds 1–2's word findings) | fixed by the user's direction: **one simple note** — the atoms of the groups a blank charge does not count named (a quaternary ammonium, an alkali or alkaline-earth metal, a phosphate oxygen a metal touches), the charge the run takes reported with why, *"State the net charge if it differs."*; the peptide's note the same shape, its estimate reported; the parts, the ask's sums, the "left out" amount, the pH advice, the group-word table removed |
| `BackboneLink.bonded_within` not in § 4 (discipline) | fixed |
| `import pytest` mid-file (discipline) | fixed |

The lesson, the user's: **an advisory is a simple note — the number the run takes and the atoms to look at — never
molbuilder computing the chemistry; when a review finds an advisory's words imperfect, shorten it.**

## The last readers — 2 new readers (correctness, notes-and-tests) on the simplified note

| finding | verdict |
|---|---|
| "charged groups" said of a neutral sodium atom, a Grignard's Mg, an organolithium (correctness) | fixed: "groups a blank net charge does not count" — shortened |
| The help: "a note says so" where a repeating cell hears none; "a warning asks" beside "a note" (correctness, notes) | fixed: "in a molecule a note says so"; "a note" both times |
| § 1: "a calculation that repeats the cell hears only the phosphate part" — the peptide's note fires there too (notes) | fixed |
| The phosphopeptide test on a carbon chain with residue names, not a built peptide (notes) | fixed: built A[SEP]A and K[SEP]K |
| Nothing checks the reported number in the note (notes) | fixed: the "apart" row asserts the whole note, § 1's quoted sentence |
| The plan lists this release's items as open (notes) | the plan's own commit after the release |

The tally, from the tables: round 1, 17; round 2, 21; the final readers (discipline), 3; the last readers, 6 — 47 in all.
