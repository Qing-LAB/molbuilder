# F12 fix 35 (isotopes, 2.91.0) — the review

**Verdict: closed with 2.91.0.** R3d2d's second part ([`plans/plan.md`](?doc=plans/plan.md) § 1): the result stores the
force constants over the free atoms on both engines (schema 17, the data file `@13`), checked on read against its
modes; `v.with_masses({atom index: amu})` gives the modes, frequencies and every per-mode mechanical number at other
masses by the one harmonic path; older results open as before.

The lessons: **the review discipline had slipped** *(the user, 2026-11-28: "in previous milestones, did you follow our
review discipline?" — no)*: 2.85.0–2.90.1 ran one round and a reader of its fixes; this release ran the whole program —
round 1, round 2 by new readers briefed from the plugin's reviewer definitions with a science and an API reader, two
independent full-text readers and a discipline reader, a reader of the last fixes and one of the last four — and the
later stages found what the first could not (a frame set binding "at another frequency" in another process, a
refusal's false words on a run still computing). **A number recomputed is not a number read back**: modes diagonalised
again at other masses differ in their last bits between thread counts or machines, so an exact compare that holds for
a stored frequency claimed a scale no one chose; the one tolerance is the check on read's. **The decided scope, not its
extensions** *(the user: "nobody gives a … to the intensity when different mass is there … none of it would be
accurate anyway")*: strengths at other masses, offered as options, were dropped. **A premise said to the user is
measured first**: the question on older results said their stored modes cannot stand in for the force constants — at a
minimum on PySCF they do to 0.001 cm⁻¹; the decision stands, its reason corrected in the chapters.

## The user's decisions

- 2026-11-22 (§ 6.11 § 9 item 3): the force constants stored on both engines; `with_masses` recomputes the modes and
  every per-mode quantity for other masses.
- 2026-11-28: older results — *"Read them, isotopes refused"* (refused where a free atom's mass changes); strengths at
  other masses — first *"Keep PySCF's two tables"*, then withdrawn: *"nobody gives a … to the intensity when different
  mass is there"* — none; thermochemistry at other masses — *"Leave it out"*; each review stage's fixes — *"Yes, apply
  all"*; the review discipline restored.
- **Mine, said to the user**: SIESTA's Raman at other masses (moot with the strengths dropped); the force constants
  served whole by the load door, said in `web/web-api.md` (about 2 MB of JSON at 100 free atoms, no page reading
  them); the testing chapter's exception for the older files the tests write; the tolerance for a frame set's
  frequency at other masses (the check on read's); the vibration keeping the result's masses
  (`result_masses_amu`, `masses_given_amu` derived from them).

## What was built

`spectra/results.py` (schema 17, `hessian_eh_per_bohr2`, 16 and 15-without-a-probe read with none, `computed_on`, the
check on read); `spectra/derived.py` (`modes_disagreements`, `eigenvalues_agree`); `spectra/normal_modes.py`
(`free_block`, `over_atoms`, `modes_of_block`, `eigenvalues_of`; `rigid_motions` without its unused matrix);
`spectra/result_keys.py` (`FORCE_CONSTANTS_KEY`); `spectra/datafile.py` (`@13`, `FORCE_CONSTANT_VARS`, `@12`/`@11`
read); `ncdata.py` (the `force_free_atom`, `force_xyz` axes); `units.py`, `constants.py` (Eh/bohr²); the SIESTA finish
and the PySCF script writing the block; `vibration.py` (`Vibration.with_masses`, `masses_given_amu`,
`result_masses_amu`, `mass_source`, `engine_axis_kinds`, `engine_cell_ang`, `NO_FORCE_CONSTANTS`, `NO_MODES_YET`);
`vibration_frames.py` (a set at other masses stating them and read back at them, its frequency within the check's
tolerance, its geometries the file's, a disagreement said); `postprocess.py`'s help. Documents: `engines/vibration.md`
§ 4, § 5.5, § 6.1–§ 6.11, § 7, § 8; `engines/vibration-frames.md` § 1, § 5, § 5.1;
`engines/vibration-postprocessing.md` § 1, § 2a; `science/normal-modes.md` § 3.2a (new); `science/vibrational-averaging.md`
§ 2b.1; `model/datafiles.md` § 1–§ 3a, § 9.2; `execution/job-contracts.md` § 6.1; `process/testing.md` § 6, § 8;
`web/web-api.md`, `web/spectra.md`; `architecture.md`.

## Round 1 — four readers (code and API 5, science 3, data files and documents 8, tests 7): 20 and one one-home note

All fixed: a frame set at other masses calling its frequency "the result's"; the check on read building an unused
(3·n_held)² matrix (2 s and 1.3 GB a load at 3000 held atoms); the older files' test rows written by today's writer;
a probed result at 16 untested; the check's sign and turn untested; no periodic vibration read; the refusal row at
1000× the tolerance; three `with_masses` rules untested; an H₂ claim to catch atom order; the chapter's reason for
older results overstated; eleven sentences; the box asked twice.

## Round 2 — seven new readers (correctness ×2 0+1, one-home ×2 4+5, notes and tests 8, science 0, API 1): 25

All fixed: an atom's one spelling (*atom index 3 (H)*) in the file and a refusal; a snapshot set's note; a set's
geometries kept as the file's on another machine, a disagreement said; `masses_given_amu` with its unit; "at other
masses" one rule; the stored block's order by I7's door; the force constants' key, the unit factor, the path on a stored
block and the bonds' axes each in one home; the index check by `oscillator._whole`; a snapshot set at other masses and
"no probe at other masses" tested where they can fail; the list refusal; two test claims; ten wordings.

## The full-text pair and the discipline reader (11 + 9 + 12, merged 19)

All fixed: a set at other masses read in another process bound "at another frequency" (measured, both full-text
readers); a mode's own set saying no "made again" sentence; `with_masses` on a run still computing refused in "written
before 2.91.0" words; a frame set's hand filter dropping an atom silently; the scale rule's second copy; the atom
spelling's second copy; the writer's branches for the older-file test (a note, the lead's call); redundant guards;
names and exports; the test fixtures in one place (an oxygen built as hydrogen); eight wordings.

## The reader of the last fixes: 2 and two notes, then the last four's reader

Fixed, the user's *"Yes"*: the guide saying older results refuse every mass change; `eigenvalues_agree` named in the
chapters; `derived.TRAVELS_WITH` naming `result_keys`; test tidying. The reader of those four: none; it noted two module headers that do not name every import (`vibration_frames.py`'s, `result_keys.py`'s USED-BY) — comments, carried to the baseline review of the vibration area owed when R3d2d closes.

## The e2e run

The fast suite, 7152 passed. End to end, ten files, each alone — every one passed, 239.

## Topic → test

| topic | test |
|---|---|
| isotopologues against the closed forms (H₂/HD/D₂, a held atom, every mass × s, Teller–Redlich on water), the refusals, two calls compound, an atom given its own mass again, a run with no modes yet | `tests/test_vibration_mechanics.py` |
| a set at other masses stating them, read back at them, a snapshot set, its frequency within the tolerance, its geometries the file's whatever its modes turn | `tests/test_vibration_frames.py` |
| a real H₂'s isotopologues from its own block (JSON and data file), a block 1 + 10r off refused | `tests/test_vibration_mechanics_e2e.py` |
| older files read with none (16/`@12`, 15/`@11`, a probed 16), the sign and turn read, no probe at other masses on the real probed water | `tests/test_spectrum_results_e2e.py` |
| ¹⁸O CO₂ at one root, a periodic wire read and taken to other masses | `tests/test_siesta_vibration_e2e.py` |
| the removed motions unchanged by the null space's change | `tests/spectra/test_normal_modes.py` |
| end to end | `tests/test_spectrum_results_e2e.py`, `test_vibration_e2e.py`, `test_vibration_mechanics_e2e.py`, `test_siesta_vibration_e2e.py`, `test_pyscf_relaxation_outcome_e2e.py`, `test_a_person_reads_a_pyscf_run_e2e.py`, `test_vibration_frames_notebook_e2e.py`, `test_results_export_e2e.py`, `test_the_viewers_follow_a_real_run_e2e.py`, `test_a_stage_that_has_run_e2e.py` |
