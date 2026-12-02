# F12 fix 39 (one assembly of a vibration's modes, 2.94.1) — the review

**Verdict: closed with 2.94.1.** R3d2d's sixth part ([`plans/plan.md`](?doc=plans/plan.md) § 1, *the record's builders*):
after the force constants, SIESTA's finish and the PySCF script each assembled the result's modes, the removed motions
and the stored force-constant block themselves; both now call one function, and the free atoms are one rule.

The lessons: **a plan item's words are a symptom, not the defect** — "the record's builders are long functions" read as
a length to cut; read in the code, it was one assembly written twice, and the user chose that. **A consolidation moves
text a deck compares** — no number changed, yet the PySCF script's statements did, so a launched 2.94.0 PySCF vibration
is refused when prepared again; a correctness reader found it by asking the same-calculation check itself, and the user
accepted it, said in the changelog as 2.65.9 said it. **A shared rule goes to the owner of its concept, not to its
first caller** — the free atoms first landed in the harmonic-path module, which made the structure's sort import the
vibration analysis; they are an atom-order fact, and belong beside the held-first order, with that module's one bounds
check.

## The user's decisions

- 2026-12-02: *"One assembly for both (Recommended)"*; on the re-prep refusal of a launched 2.94.0 PySCF vibration,
  *"Accept and say it (Recommended)"*; on the free atoms spelled in five places, *"One function now (Recommended)"*;
  each round's fixes, *"Yes, fix all (Recommended)"*.
- **Mine, said to the user**: the free atoms in `atom_permutation` rather than `normal_modes` (no `transport` →
  `spectra` import), refused by its one bounds check; `mode_count` normalising a held list as `rigid_motions` does; the
  relaxation record's own free-atom force (`parse.contract.force_figures`) left as it is — foreign input read, never
  refused — and named in § 4.5.

## What was built

`spectra/results.py`: `result_modes(hessian, masses_amu, positions_ang, held, axis_kind, cell=None, permutation=None) →
ResultModes` (`modes`, `removed_motions`, `hessian_eh_per_bohr2`, `free_atom_idxs`, `eigenvalues`,
`eigenvectors_canonical`), called by `spectra/vibrational_analysis.py` (the SIESTA finish) and by the PySCF script's
Phase 2 (`pyscf/vibration_emitters.py`, `pyscf/vibration_deck.py`, through `mb_pyscf.pyz`); `removed_motions_of`
folded in. `atom_permutation.free_atoms(n_atoms, held)`, asked by `spectra/normal_modes.py` (`rigid_motions`,
`vibrational_modes`, `mode_count`), `result_modes`, `vibrational_analysis`, the PySCF script's frozen mask,
`transport/sort.py`'s held-first order and `siesta/vibration_deck.fc_facts`. Six unused parameters of the script's
writers dropped; the in-function imports of `results.py` moved to its head. `tests/support/model_vibration.model_springs`
and the diatomic of `tests/test_vibration_mechanics.py` built through `result_modes`. Documents:
`engines/vibration.md` § 1.3, § 4.1, § 4.5 (*The free atoms, one function*; *The steps after it, from one assembly both
routes call*), § 5.5, § 5.11 part 3, § 6.4, § 6.5, § 6.11 parts 2 and 6, § 7, § 8.1, § 8.2, § 10; `engines/pyscf.md`
§ 3; `docs/architecture.md`; `model/overview.md` § 2.2; `science/normal-modes.md` § 4b; `process/testing.md`.
Tests: `tests/spectra/test_normal_modes.py::test_both_routes_state_one_record_of_the_modes_in_the_user_order` (the
assembly as the PySCF script calls it, and the SIESTA finish's analysis itself on a held-first copy with its record),
`tests/test_transport_sort.py::test_the_free_atoms_are_every_atom_not_held_ascending`, assertions in
`tests/test_siesta_vibration_deck.py`.

## Round 1 — three readers (correctness, one-home, notes-and-tests)

| finding | verdict |
|---|---|
| a launched 2.94.0 PySCF vibration refused when prepared again (its script's statements changed) | accepted — the user's decision; the changelog says it, with its way back |
| the new test never ran the SIESTA finish itself — its thermochemistry told no removed motion passed every fast test | fixed — the test calls `vibrational_analysis` on a held-first copy |
| "each route stores all four fields" (the PySCF script states its own free list) | fixed |
| a hand-built copy of the steps in `model_springs` and a diatomic test | fixed — through `result_modes` |
| a bare invariant number; restated steps and the 5140.487 conversion; a stale deck header; a loud failure called silent; the docstring's order | fixed |

## Round 2 — three new readers, with two full-text readers and a discipline reader

About twenty distinct findings, none in what the code does (old and new the same on every input). **Fixed**: § 4.5's
Phase 2 sentence; § 8.2's order of the script's steps; sentences naming the old imports; two headers saying both engines
share `vibrational_analysis`; `with_masses` among the imaginary flag's askers; the test claim worded as calling the
assembly the way the script does, the script's own lines pinned by the PySCF end-to-end tests; the science chapter's
diagram; unused parameters; in-function imports; a history comment; a repeated formula; bare invariant numbers. **The
user's choice**: the free atoms one function. **Left as is**: `results.py`'s "L1" (fix18-review #17); the canonical
array beside each mode's row (one array, views — not a defect).

## The reader of the last fixes, and of the final edits

Five findings, fixed: § 4.5's "no caller lists the free atoms itself" narrowed, the relaxation record's
`force_figures` named with its reason; `mode_count` normalising its held list as its siblings do; the import lists'
scope; `docs/architecture.md`'s two rows. **The reader of the final edits** found none; three wording notes left.

## Later — in the plan

- The baseline review of the vibration area, next: with it the user's question on reading older files, and the read
  defaults on keys every readable schema writes (`SpectraResults.from_dict`).
