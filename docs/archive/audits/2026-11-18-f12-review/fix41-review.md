# F12 fix 41 (each mode in one direction, 2.94.3) — the review

**Verdict: closed with 2.94.3.** A mode's eigenvector is fixed only up to its sign, and molbuilder kept whichever the
diagonalisation returned: each make of the shipped PySCF methanol turned a random set of its modes over, and every signed number
along them with it. The user, 2026-12-03: *"you can make the rule such that the direction of vibration is more consistent"*. One
rule now states each mode ([`engines/vibration.md`](?doc=engines/vibration.md) § 4.5): of its Cartesian components, atom by atom
in the person's order, x, y, z, the first within 1 % of the largest is positive (`normal_modes.signs_fixed`,
`SIGN_TIE_RTOL`), applied by the one assembly of a result's modes (`results.result_modes`, after SIESTA's held-first rows go
back to the user order) and by the path on a stored block (`normal_modes.modes_of_block`: the check on read, `with_masses`).

The lessons: **molbuilder is a development version — no work on older files, older runs or compatibility.** Round 1 found a
SIESTA run planned by 2.94.2 and continued on 2.94.3 would pair old pushes with new modes; a launch hook was built to re-plan
such runs, round 2 found it judged the wrong copy of the rule, and the user stopped it: *"isn't this a special case/failed case
that should run all over such that one fucking rule gives the number correctly rather than create a fucking shit mixture that is
known to be wrong?"*, *"why the fuck you keep giving me shit about old fucking files"*, *"this is a fucking development version
we have no fucking promise and we have no fucking user of any fucking old rules"*. The hook, its test and every sentence about
results before 2.94.3 were removed. **A rule fixes direction within one calculation, not across calculations** — the science
readers measured ¹³C methanol's C–O stretch stated the other way (overlap −0.98): signed numbers across calculations are compared
after matching modes by overlap, and modes that mix or share a frequency as a set.

## The user's decisions (2026-12-03)
- The rule: *"you can make the rule such that the direction of vibration is more consistent"*.
- Old files and runs across a version: none — *"we have no user of any old rules"*.
- Modes of one frequency: *"mark them as \"degenerated\" with the paired mode … our api should support such combination. the
  mark can be a separate list/table in the data"* — the plan's next release, its design shown first.
- **Mine, said to the user**: the 1 % (measured: methanol's mirrored hydrogens differ by 4·10⁻⁵ of the largest, the 500 Ry
  CO₂'s oxygens by 4·10⁻³, a re-make by 2·10⁻⁸); the tie broken by the person's atom order; `removed_motions.patterns` left out
  of the rule (any basis of their span; nothing a person reads shows one); the second 2.94.3 make shipped (identical to the
  first in every sign).

## Measured
- Two makes of 2.94.3: every mode's sign the same (methanol 12, CO₂ 4); numbers to 2.1·10⁻⁸ (methanol) and bit for bit (CO₂).
- Against 2.94.2's runs: methanol's modes 2, 3, 4, 5, 7, 8, 9, 11, 12 and CO₂'s 2, 4 turned over; nothing else moved.
- Old against new (`compare_head.py`): every frequency and every mode's |components| identical; only signs of modes
  diagonalised again differ.
- 43 of the chapters' 1093 examples moved (35 a sign or a seeded set, 4 signed zeros, 4 last digits); every one checked and
  made true; zeros by symmetry printed unsigned (`+ 0.0`), full-precision numbers rounded, so a re-make moves none; one figure
  redrawn (2b-1, the C–O line now rising).

## Round 1 — 5 readers (correctness, one-home, notes-and-tests, science, API)

| finding | verdict |
|---|---|
| A SIESTA run planned by 2.94.2 and continued on 2.94.3 pairs old pushes with new modes (correctness, science) | first fixed by a launch hook; **removed by the user's decision** (development version) |
| The frame-set reader's sentence named causes that did not fit | fixed: named generally, no version |
| Old results: say it on read (API) | not a finding (the user) |
| Signed zeros flip between makes (API) | fixed: `+ 0.0` |
| Pseudocode order; the guide restating the 1 %; the plan's sign items | fixed |
| The 1 % untested at its size; a test docstring naming the wrong stretch | fixed: tie rows, compared by direction |
| § 4.5's tie reasoning half right; "both routes state one sign" overclaims; direction across calculations; the rule's limits; seeds; Au–S | fixed (§ 4.5 rewritten, part 6, `vibration-frames.md`, `vibrational-optical-response.md`) |
| File map and § 10 | fixed |

## Round 2 — 5 new readers

| finding | verdict |
|---|---|
| The relaunch hook judged the old plan by launch's rule, not the prepared bundle's; a finished run no longer refused (correctness, one-home) | not a defect: the hook removed |
| "both routes state one sign" left in a note, § 10, a docstring | fixed |
| The cross-calculation recipe: the overlap's metric unstated (−0.98 is each mode a unit vector in its own masses' metric); mixing and degenerate modes (API, science) | fixed in words; the door is the plan's next release |
| "Two things" over three bullets; the guide's overclaim; four drifting full-precision examples; § 4.5's order sentence; the 1 % edge | fixed |
| No test that SIESTA's pushes stand along the stated mode | fixed: `_the_optical_record` asserts it, on the CO₂ run and on its relaunch after a stop |

## The final readers — two full-text readers, a discipline reader, a reader of the last fixes

| finding | verdict |
|---|---|
| `signs_fixed` turned a copy for an array stored column-first | fixed: a row-ordered copy |
| The tie rows broke the deciding components by 1.8·10⁻³, not 4·10⁻³ | fixed: rows at ±9·10⁻³ |
| § 4.5's steps list missing the sign; part 6 and the guide restating the recipe without its condition; a guide reference pointing nowhere | fixed: pointers to § 4.5 |
| The notebook said nothing of the rule (the user's standing rule: the notebook in step with the module) | fixed: A4's paragraph and `stated_by_the_rule` on every mode; A9's item 10 and the direction bullet, ¹³C's C–O stretch at overlap −0.98 printed and turned |
| The notebook's model response grew with the C–O length while called a decay | fixed: the stretch's coefficient signed so X falls as the bond lengthens |
| § 10 missing the push check; the contract stating plan status; a paraphrase credited to the user; a duplicate test row; a hand-built water beside `model_springs`; blank lines; "the assembly's rule" | fixed |
| The notebook's anti dihedral printed −180.0° | left: stable on a re-make of this release |
| The examples re-made before the last travelling-code edit | measured: no shipped file holds any trace of the removed code, and the two makes agree; not re-made |
| The notebook's contract table (`vibration-frames.md` § 6.1) missing the direction checks of A4, A9 and B1 (last fixes) | fixed: the three rows name them |
| The notebook's item 10 named the CO₂ at other masses but checked only the stored one; the turned ¹³C change printed, never asserted (last fixes) | fixed: the ¹⁸O CO₂ checked too; the turned change asserted of the result's sign |
| The tie rows at ±10⁻⁵ put the components 4·10⁻⁶ apart, not the methanol's 4·10⁻⁵ (last fixes) | fixed: rows at ±10⁻⁴ — measured, the row fails with the tolerance at 10⁻⁵ or 3·10⁻⁵ and passes at 5·10⁻⁵ |
| § 10 said the push check runs on every optical run; two tests call it (last fixes) | fixed: § 10 names them |
| § 4.5's "near the 1 % edge" (last fixes) | fixed: a change that reorders leading components nearly equal and of opposite sign |

## End to end
- The fast suite, 7476 passed, before the relaunch hook was removed; its removal put the four files it touched back to 2.94.2's
  text, and the targeted sets over them passed.
- Seventeen end-to-end files, each alone, on the tree before the last reader's fixes: all passed (the PySCF and SIESTA
  vibration, results, export, viewers, monitor, Raman step and outside check, the notebook, every document, the transport
  junction). After those fixes, run again: the normal-mode tests (54 passed), the notebook's and every document's end to end
  (2 and 1 passed), every chapter's 1093 examples; the fast suite on the final tree, 7475 passed.

## Topic → test
- The rule on every route: `tests/spectra/test_normal_modes.py::test_each_mode_is_stated_in_one_direction` (fails on 2.94.2 at
  its assertion) and `::test_both_routes_state_one_record_of_the_modes_in_the_user_order` (fails on 2.94.2 at the rule's
  assertion); the 1 % tie: `::test_a_symmetry_broken_in_the_last_digits_turns_no_mode` (a guard: passes on 2.94.2, fails with
  the share at 10⁻³, and at its ±10⁻⁴ rows with the share at 3·10⁻⁵).
- Real engines: `tests/test_vibration_e2e.py` (held water) and `tests/test_siesta_vibration_e2e.py` (every result; every optical
  push along its mode) — guards.
- The notebook: `tests/test_vibration_frames_notebook_e2e.py`.
