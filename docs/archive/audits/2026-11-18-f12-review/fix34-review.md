# F12 fix 34 (the vibration's rules each in one home, 2.90.1) — the review

**Verdict: closed with 2.90.1.** R3d2d's first part ([`plans/plan.md`](?doc=plans/plan.md) § 1): the imaginary flag and
the projection of a derivative onto a mode each one rule in `vibration`; the vibration's data files on the shared
writers, read back by their writers' own tables. Inside work: no number a person reads changes, no file changes version.

The lessons: **a deck's rewording is a different calculation to the same-calculation check** — moving two rules out of
the PySCF script into the bundle changed four of its statements, so a PySCF vibration launched under 2.90.0 is refused
if prepared again; none of five readers checked it, the lead found it by comparing the two releases' decks through
`deck_record.same_calculation`. The case is the general rule's — prep refuses and says the way back — never a rescue
*(the user, 2026-11-28: "are you trying to save some fucked up situations again?")*. **A test row symmetric in the axes
it claims to tell apart proves nothing** — the projection's rows (κe, q·I, α′ e⊗e⊗e) passed with the wrong axis summed;
a bond's polarizability written whole, its turn term in the derivative, tells them apart. **A rule needed by a state
no fixture holds is held by no test** — an empty list onto an axis of no points (a molecule held by three atoms, nothing
removed) wrote no data file without it, and every real run passed.

## The user's decisions

- 2026-11-28: the status door's unreadable copy note — not the vibration's, every calculation's status — *"Move it to
  R4, with the pages"*; round 1's findings — *"Yes, apply all 9"*; the PySCF script's rewording — no rescue (above).
- **Mine, said to the user**: the release's parts in order (R3d2d1 inside work first, then isotopes, then SIESTA's Raman
  step, then the documents); the PySCF Raman activities' missing outside check carried to R3d2d3, where a central
  difference of α along the mode on the same water is the independent check.

## What was built

`vibration` (`is_imaginary`, `projected_on_mode`; the probe asking the first); `spectra/vibrational_analysis.py` (the
SIESTA finish asking the flag, `vibration` in its `TRAVELS_WITH`); the PySCF script (`pyscf/vibration_deck.py`,
`pyscf/vibration_emitters.py`: `HAS_IMAG`, `_dmudq`, `_dadq` by the two rules, imported from the bundle);
`spectra/infrared.py` (the free atoms' view by the projection); `ncdata` (`copy_stated` extended: a gap keeps the fill,
an empty list onto no points writes nothing; `unjson_attrs`; `put_at_key`; `read_file` by `unjson_attrs`);
`spectra/datafile.py` (each number carrying its record key, `RECORD_ATTRS` derived, every record copy through
`copy_stated`, the writer one function per group, the reader by the writer's tables); `spectra/optical_data.py`,
`spectra/raman.py` (their record lists, `copy_stated`, `json_attrs`). Documents: `engines/vibration.md` § 4, § 4.1,
§ 4.6, § 6.4, § 6.10.5, § 6.11 § 2, § 6.11 § 7, § 8.1; `model/datafiles.md` § 2, § 3, § 3a, § 9.2; `engines/pyscf.md`
§ 3; `architecture.md`'s `vibration` row.

## Round 1 — three readers (code and API 1, data files and documents 3, tests 5): 9

All applied, the user's *"Yes, apply all 9"*. **The code**: the module header naming SIESTA's Raman among the
projection's users. **The documents**: § 6.4 still the deck's inline formula and sign rule; "an axis's own values are
its writer's" false of two temperature axes; the vibration result's reader decoding by its own literals where the page
said by the writer's list (now the writer's tables). **The tests**: the projection's rows blind to a wrong axis; the
empty-list rule untested; the gap rows by their own variables, not the probe file's; the Raman view file read back by
five numbers of each mode; a comment's number (≈ 23 cm⁻¹, not 980).

## The reader of round 1's fixes: 2

Applied: two sentences of `model/datafiles.md` naming `ncdata.unjson_attrs` and `put_at_key` for readers that take
their records name by name (the optical calls' and the Raman view's, `ncdata.unjson_attr`); a comment above the wrong
constant. Beside them, the lead's: the PySCF script's rewording against the same-calculation check (the lessons).

## The e2e run

The fast suite, 7131 passed (35 of its browser tests run again with the browser's path set, which the first
run's command left out). End to end, nine files, each alone, after the last fixes — every one passed, 221.

## Topic → test

| topic | test |
|---|---|
| the imaginary flag (negative, zero, positive); the projection on a CO stretch along no axis — a dipole, a charge's move, a bond's polarizability written whole | `tests/test_vibration_mechanics.py` |
| a gap in a stated value keeps its variable's fill (the probe's own variables); an empty list onto an axis of no points | `tests/test_data_file_copies_a_record.py` |
| each engine's flag and projection on its real run; the data files given back; the Raman view file read back whole | `tests/test_spectrum_results_e2e.py`, `test_vibration_e2e.py`, `test_vibration_mechanics_e2e.py`, `test_siesta_vibration_e2e.py` |
| end to end | `tests/test_spectrum_results_e2e.py`, `test_vibration_e2e.py`, `test_vibration_mechanics_e2e.py`, `test_siesta_vibration_e2e.py`, `test_pyscf_relaxation_outcome_e2e.py`, `test_a_person_reads_a_pyscf_run_e2e.py`, `test_vibration_frames_notebook_e2e.py`, `test_results_export_e2e.py`, `test_the_viewers_follow_a_real_run_e2e.py` |
