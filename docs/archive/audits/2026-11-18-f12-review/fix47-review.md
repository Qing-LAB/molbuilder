# F12 fix 47 (R3e2c, every check advisory, 2.97.0) — the review

**Verdict: closed with 2.97.0.** What molbuilder refused on its own judgment is said instead, and the run goes as set (the
user, 2026-12-04: *"make sure that the current validation, check-in, etc., they're all advisory"*): a mirrored cell, a
cell shorter than the molecule, atoms a stated origin leaves outside, a charge on a transport calculation, a PySCF
vibration's symmetry with its relaxation on. Still refused: a box with no volume, a periodic direction with no cell.
With them: a title on one line, and safe in a PySCF script's header; elements from ASE's table; the Cell page's fields
read once; a notice the finding's own wire object.

The lessons: **a note's purpose is before the run** — a pointer to what may be worth checking, the decision the
person's (the user: *"that's entirely user's judgement"*); never judge, prune or re-engineer notes that refuse
nothing. And **don't invent situations nobody does** (the user: *"why the fuck do you keep inventing fucking stupid
situations that nobody is going to do"*): a pair edited after its first prep is caught by its fingerprints; nothing is
lost.

The inventory behind the release: 170 findings in `molbuilder/`, 54 of them refusals in 2.96.0, each sorted — the
engine cannot run it, or the person's own statements conflict, or a value is stated nowhere (kept); molbuilder's
judgment (made a note).

## Round 1 — 5 readers (correctness ×2, one-home, notes-and-tests, pages)
Five readers: pages (P), correctness A (A), correctness B (B), one-home (O), notes-and-tests (N). Explained to the user before any fix; the user: "Fix the words" (symmetry), "Yes, apply them" (the rest).

| id | finding | verdict |
|---|---|---|
| P1 / O1 / N-F1 | Cell page help: "refused when an input file is written" | fixed — "warned about here and again when an input file is written, the file written as set" |
| P2 / O3 / A3 | § 7: "the deck would refuse", "the way out of the refusal below"; § 6.2 "(det > 0)"; § 5 Emit row | fixed |
| P3 / O3 | periodicity.js comments: "by what the deck refuses", "swap two lattice vectors", "re-checks the sign" | fixed |
| P4 / O4 | modify.html Jinja note left from `#pv-cell-hand` | fixed — removed |
| P5 / O7 | notice shape written as four keys in web-api.md:650, handover-procedure.md:107, molview.md:1054, the § 8 diagram, build.py:291 | fixed — the one wire object (`stage?`) |
| A1 | a junction cell with c pointing down measured as a collision (−25.9 Å) — classify_seam, transport_room, sidecar's way out | fixed — `cell._c_up`, `abs(c_z)`; test `test_seam.py::…::test_c_pointing_down_is_the_same_boundary` |
| A2 | `cell.atoms_outside`: "an atom outside meets its own periodic image" — false for a stated origin | fixed — clause dropped |
| O8 | the TranSIESTA-stop clause written twice under two conditions | fixed — one helper `cell._transiesta_stops`, said only for a transport axis |
| A4 / O4 / N | stale comments: cell.py right_handed, _tolerances, _name_outside, EngineFrame.stated; periodicity_gate exit comment; chemistry.py ES7 ×2; workingcopy_structure read comment | fixed |
| B1 / N-F4 | transport.md § 2a.13: "the settings gate refuses" | fixed |
| B2 | chemistry.py ES7 docstrings "refused" | fixed |
| B3 / N-F6 | "the Hessian with it" untrue where the Hessian's mean field is rebuilt (atoms held + density fitting, a Hessian moved off the GPU); gpu4pyscf's SCF has no point group | fixed — the user: "Fix the words"; note, help, chapter, comments |
| B4 | architecture.md:553 "the transport citation's refusal" | fixed — "warning" |
| O2 / N-F3 | workflow.md gate ④ still lists the deck refusal | fixed |
| O5 | the Cell door's readers read numbers by `float()`: `--vacuum inf` an infinite box, `True` a 1 Å vacuum | fixed — `_three_numbers` through `units.finite_number`; rows in the one-sentence test |
| O6 | the title's one-line rule outside § 2.2c; no PySCF header row | fixed — moved, rows added |
| O9 | 1.6e-5 Å story twice; `ATOMS_OUTSIDE` leftover; `PERIODIC_NEEDS_A_CELL` beside `resolve_cell`'s sentence; `symbol_for_z` uncited and its own int check; `restored` name | fixed — one each; `structure.PERIODIC_NEEDS_A_CELL`; `model/chemistry.md` § 3 row; `units.whole_number`; `said_first` |
| O10 | axis-kind refusal now "periodic|isolated|transport" | accepted — the owner's order (`AXIS_KINDS`) |
| N-F2 | `molbuilder validate --help`: "a mirrored one is an error" | fixed |
| N-F5 | "every deck's report" untrue for PySCF | fixed — "every deck whose engine computes in the cell" |
| N | test docstrings (delivery contract), the unusable-box test on a mirrored cell | fixed — a flat cell |
| N-T1 | the PySCF title test failed on 2.96.0 at the line break, not the quotes | fixed — line break dropped; now fails on 2.96.0 at `[deck.syntax]` |
| N-T2 | chemistry tests cite § 4; `True`, `2.0` rows no road input | fixed — § 3 row; rows dropped; refusal rows guards |
| N-T3 | C-7 test on an invented id | fixed — `geometry.min_distance`, no-road-carries-a-stage said |
| N-T4 | title save test's docstring misstates 2.96.0 | fixed |
| N-T5 | test name "the deck stands" | fixed — renamed |
| N-Q1–Q3 | untested: a mirrored box measured; the PDB title fold; the command line's fold note | fixed — three tests, each failing on 2.96.0 |
| A (not reached) | a transport frame set: the box's note reads frame 0 only, where `_refuse_outside` read every frame | left as is — the frames share frame 0's offset and a mode's frames move atoms by a fraction of the boundary's room (d/2); said once, on frame 0 |

Tally (counted from the table): 28 rows — fixed 26, accepted 1, left as is 1; duplicates merged by owner.

## Round 2 — 4 new readers (correctness, discipline, notes-and-tests, pages)
Four new readers: correctness (C), discipline (D), notes-and-tests (N), pages (P). Explained to the user before any fix; the user: "Retire it" (the C-7 test), "Yes, apply them" (the rest).

| id | finding | verdict |
|---|---|---|
| P-F1 | atoms a stated origin leaves outside go unsaid where another axis is too short | fixed — `cell.check` names the axes `cell.unfittable` does not cover; test `test_atoms_outside_are_said_beside_an_axis_too_short` |
| C-F1 | the TranSIESTA sentence untrue for buffer atoms and a device at 0 V | fixed — one sentence, TranSIESTA's own rule (`m_ts_options.F90`): a lead atom outside, a device atom under a bias; four chapters |
| P-F2 / N-3 | Cell page help: "again when an input file is written" — not for PySCF | fixed — "for an engine that computes in the cell" |
| P-F3 | Cell page help: "the coordinates shifted into it" | fixed — "moved with it" |
| D-1 | `_notice` and `notices_for_report` docstrings from before C-7 | fixed |
| D-2 | the field readers also refuse text, a flat nine-number cell, "444" | accepted — visible changes, for the changelog; no road sends them |
| N-1 | title rule cited as § 2.3 (structure.py, two tests) | fixed — § 2.2c |
| N-2 | symmetry comments: the old wording; "on the CPU" left out | fixed |
| N-4 | transport-kind test cites § 2a for row 3a | fixed — § 0.4 |
| N-5 | the symmetry test pins words, not the severity | fixed — `info [config.symmetry]` |
| N-6 | the C-7 test's staged finding is no road's | retired — the user: "Retire it"; on the deletions list |
| N-7 | the carried methanol template keeps the old symmetry help | left as is — the record of what that run was made with |
| N-A | the junction check's way out untested with c down | fixed — `test_a_fused_cell_is_said_on_the_rung_and_its_relaxation[c-down]` |
| N-B | the TranSIESTA condition untested | fixed — asserted present on a transport axis, absent on an isolated one |
| N-C | "the deck written as set" not asserted | fixed — the written coordinates are the design plus the stated origin, atom 2 past the face |
| C-F2 | `siesta_xv.py` comment "molbuilder's own table, not ase's" | fixed |
| D (dropped copy) | the junction check spells ±c as `abs(c_z)` beside `cell._c_up` | fixed — `cell.c_up`, public, asked by the junction check |
| P (seen) | an error stays in the message bar through a later successful Apply | later — 2.96.0's own; the plan's R4 |

Tally (counted from the table): 18 rows — fixed 14, accepted 1, retired 1, left as is 1, later 1.

## The last reader — the whole change in full text

No defect in the code; four sentences: the structure chapter's condition for the atoms-outside note, the transport
chapter's TranSIESTA sentence, two comments saying "refuses" where the lead checks warn, the plan's line on the retired
test — fixed, in plain words at the user's ask (*"concise but plain simple and clear"*).

## End to end, each file alone

The PySCF vibration with symmetry and its relaxation in the script (H2, real PySCF): 2 passed. The Molbuilder page in a
browser: 34 passed. The transport junction with atoms outside its cell (real SIESTA): first run failed on the test's
second half — the pair fixed and prepared again in the same folder, refused by the pair's pinned fingerprint; the user:
that half is a situation nobody does, the fingerprint already detects it; the half removed from the test and the
chapter; second run: 1 passed.
