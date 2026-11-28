# F12 fix 33 (the bond check, 2.90.0) — the review

**Verdict: closed with 2.90.0.** A mode's frames and the probe's nodes read against the molecule's bonds *(the user,
2026-11-27: "Numbers + a sentence, next release")*: each bond's change split into its first-order part (the mode's own
motion of that bond) and the straight-line stretch (the second-order part a straight move adds, ≈ d²/2r across a bond),
read against that bond's own zero-point width, one sentence where the stretch exceeds the width; said, never refused.

The lessons: **a straight line is not the molecule's motion** — 2.88.0's planned photon on methanol's torsion
stretched O–H 0.97 → 1.11 Å at three frames (1.41 Å at seven) while every check held; the checks tested the toolkit
against the harmonic formulas, never the model against the molecule, and now the frames say it. **A number the
contract calls never below zero is held so at its one source**, not clipped where the words read it — the served
probe field showed −1e-16 where the sentence said nothing. **A neighbour shell taken all at once multiplies the
memory of every pair** — a 600-atom cell's bonds held 640 MB on each load of its result, now tens of MB. **A new
sentence lands in a box sized to its content** — the probe's bond line, printed under the numbers beside the level
diagram, widened that column until the diagram was 2 px wide; the end-to-end run's zoom test failed on it, and the page
measured against 2.89.0's tree showed the cause, not timing.

## The user's decisions

- 2026-11-27: *"Numbers + a sentence, next release"* — the numbers per bond, the sentence where the straight-line
  stretch exceeds the bond's zero-point width (1×); said, never refused.
- 2026-11-28: the bond rule — *"Covalent radii × 1.2"* (ASE's table, Cordero et al. 2008); the test inputs —
  *"Widen the exceptions"* (`process/testing.md` § 0, § 6, § 8: the carried methanol run read by fast tests through the
  doors a person uses; several model molecules whose modes are known on paper); round 1's fixes — *"Yes, apply them"*;
  the fixes reader's and the memory fix — *"Yes, apply all four"*.
- **Mine, said to the user**: bonds by the nearest image along the structure's periodic and transport axes (an
  isolated axis never wrapped; none on PySCF); one bond per pair (two exactly opposite images lose nothing — equal
  widths, stretches agreeing to second order); held–held bonds left out; the r.m.s. stretch at the asked temperature,
  else the record's; the term *straight-line stretch* in place of *rest*, in the user's own words of 2026-11-27.

## What was built

`chemistry` (`bonds_of`, `Bond`, `BOND_RADII_FACTOR`, `covalent_radius`); `cell` (`image_shifts`, `nearest_image`,
taken a block at a time; `measure_fcc` and `validation/geometry`'s image-distance check on them); `vibration`
(`bond_rates`, `bond_stretches_of` — the one per-bond rule, never below zero — `BondStretches`, `Vibration.bonds`,
`bond_images_ang`, `bond_zero_point_widths_ang`, `Mode.bond_change_per_q_per_amu12`, `Mode.bond_stretches(q)`,
`Frames`/`Snapshots`/`Probe` `.bond_stretches` and their `said`, `Probe.outer_straight_line_stretch_ang`);
`spectra/results.py` (the bonds found on the host); `vibration_frames` (the readout's `straight_line_stretch`, the
writer's sentence); `cli.py` (`frameset from-mode`'s line); the load door (`results.bonds`, `modes[].bond_stretches`,
the vibration built once per load); the page (the write dialog's note). Documents: `engines/vibration.md` § 5.10 ①,
§ 6.11; `engines/vibration-frames.md` § 4.1 (new) and § 1, § 3.3, § 4–§ 8; science `vibrational-averaging.md` § 2b.6
(new), § 7; `normal-modes.md` § 4c.5; `web/spectra.md` § 3.1, § 4.2, § 4.3; `web/web-api.md`; `model/chemistry.md` § 4;
`model/structure-periodicity.md` § 2; `process/testing.md` § 0, § 6, § 8; `references.bib` (Wilson1955, Cordero2008
checked against Crossref).

## Round 1 — three readers (code and API 6, science and documents 10, tests 6): 22

All applied, the user's decisions above. **The code**: an in-cell bond read *across the cell's boundary* from a
last-digit residue of the fractional round trip (now whole lattice steps); the load door building the vibration
twice; the frame and node words spelled twice; two docstrings; the charge rules' cutoffs claimed as the one bond rule.
**The science and documents**: a straight-line stretch said as *shortens* where it is never below zero (the exact bound
|s + QΔL| ≥ r + bQ now stated); each frame said to carry the check where the set says it when made; facts in two homes
(the rule's measured cases, the page's yardstick, the wrapping axes); the term *rest*; § 2b.6 with no run example;
Cordero's issue; the history's photon (the plan's, not the shipped notebook's); the image rule's users; three field
lists; one bond per pair unexplained. **The tests**: the sentence's bond by its ratio to its width, the load door at an
asked temperature, the width at 3000 K, the probe's field on the load door, the test lists, the test inputs (the
user's decision).

## The reader of round 1's fixes: 3, and one beside them

Applied, the user's *"Yes, apply all four"*: the straight-line stretch clipped only where the words read it, the
arrays and the served probe field showing −1e-16 (now held at the one per-bond rule); leftover words (*the house's
bond rule*, *rest*, the 2.88.0 history at 1.33 Å); two opposite images' widths said to agree to second order where
they are equal; and, beside the fixes, the bonds of a 600-atom cell holding 640 MB on each load (the image rule now a
block at a time).

## The e2e run

The fast suite, 7121 passed. End to end, eleven files, each alone — 230 passed and one failed,
`test_the_viewers_follow_a_real_run_e2e.py::test_a_followed_runs_news_keeps_the_box_and_the_zoom`: the wheel over the
level diagram zoomed nothing. Alone it failed again; a diagnostic copy printing what lay under the mouse found the
diagram's drag area below the 900-px window and the diagram's frame 2 px wide, and the same copy on 2.89.0's tree found
it at y 565, 275 px wide, zooming. The cause, 2.90.0's: the probe's `said` now carries the bond check's line, and the
energy-levels panel prints it under the numbers in a column sized to its content (`max-content`), so one long sentence
widened the numbers' column across the panel (`web/spectra.md` § 3.1 places the sentences under the numbers; the
stylesheet sets that column by its longest number row). Fixed in the stylesheet — the said lines wrap to the column and
never set it (`contain: inline-size`) — and held by a new test, the diagram at least 22rem wide beside the probe's
sentences (seen failing at 2 px; at 2.89.0 it was 275 px, already below that width). After it: the zoom test passes;
`test_spectrum_results_e2e.py` (104, the new test among them) and
`test_the_viewers_follow_a_real_run_e2e.py` (44) run again whole, each alone, and the fast tests reading the stylesheets
(331): every one passed — 232 end to end in all.

## Topic → test

| topic | test |
|---|---|
| the bond rule: covalent radii × 1.2, its measured cases, a label naming no element refused, a large cell's bonds in tens of MB | `tests/test_chemistry.py` |
| the image rule: nearest image along the stepped axes, whole lattice steps, an in-cell molecule reaching no image | `tests/test_cell.py`, `tests/test_vibration_mechanics.py` |
| a bond's change split (a stretch all first order, a turn's stretch √(r²+d²)−r), the zero-point width at any temperature, the sentence at 300 K and not at 0 K, a snapshot's stretch, the probe's outer nodes, a pure stretch never below zero, a bond across the boundary, the line naming the bond furthest past its width | `tests/test_vibration_mechanics.py` |
| the carried methanol through `postprocess.vibration`, `frameset from-mode` and the load door (the torsion's O–H 0.093 Å at 1.36 widths, the C–O stretch's none; the r.m.s. at an asked temperature) | `tests/test_the_bond_check.py` |
| the readout's and the written set's line | `tests/test_vibration_frames.py` |
| the load door's probed view, the page's write dialog, the probe's sentences beside a readable level diagram | `tests/test_spectrum_results_e2e.py` |
| end to end | `tests/test_spectrum_results_e2e.py`, `test_vibration_e2e.py`, `test_vibration_mechanics_e2e.py`, `test_siesta_vibration_e2e.py`, `test_pyscf_relaxation_outcome_e2e.py`, `test_a_person_reads_a_pyscf_run_e2e.py`, `test_the_viewers_follow_a_real_run_e2e.py`, `test_vibration_frames_notebook_e2e.py`, `test_a_stage_that_has_run_e2e.py`, `test_spectra_no_spectrum_sentence_e2e.py`, `test_task_setup_cell_types_e2e.py` |
