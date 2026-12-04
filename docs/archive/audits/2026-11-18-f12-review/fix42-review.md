# F12 fix 42 (modes of one frequency, 2.95.0) — the review

**Verdict: closed with 2.95.0.** The user, 2026-12-03: *"mark them as "degenerated" with the paired mode so that when we need special
treatment in either polarized or non-polarized situation we can always do some customized process (our api should support
such combination). the mark can be a separate list/table in the data"*; the design, *"Build it as designed"*. Each result
states its degenerate sets, read from the structure's symmetry (`engines/vibration.md` § 4.5); a person turns a set
(`with_set_turned`) and aligns two calculations (`aligned_to`); PySCF's polarizability change per mode is stored; each
vibration file is read at its writer's version alone.

The lessons: **a set is read from the structure, never from the frequencies** — measured, SIESTA's default mesh splits real
pairs by more than the gap between two different modes. **Every combination of modes is stated once, on the modes as
diagonalised** (`mode_coefficients`) — round 1 found two turns, an alignment and a frame set each stating it otherwise.

## The user's decisions (2026-12-03)
- The marks, in a separate table, and an API supporting combinations: the user's ask above.
- The design, symmetry-based: *"Build it as designed"*.
- Older files: none read — *"we have no user of any old rules"* (the reading of schemas 15–18 removed).
- **Mine, said to the user**: the tolerances (0.01 Å, mixing 0.2), the stored tensor, the sweep's set matching.

## Measured
- Six runs down molbuilder's road (PySCF NH₃, CH₄, CH₃CN; SIESTA C₂H₆ at 300 Ry; the carried methanol and CO₂): every
  set found; PySCF splits ≤ 0.1 cm⁻¹, SIESTA's ethane pairs up to 3.4 cm⁻¹ against 2.06 cm⁻¹ between two single modes;
  mixing across sets ≤ 0.054, the least within a set 0.73 (CH₄'s triple; ethane's merged four 0.315); images within
  2.2·10⁻⁴ Å.
- The example runs made again: every frequency, pattern and sign as 2.94.3's (methanol 5·10⁻⁷ cm⁻¹, CO₂ bit for bit).

## Round 1 — 6 readers (correctness ×2, one-home, notes-and-tests, science, API)

| finding | verdict |
|---|---|
| `atom_index` still imported the removed translation: the atom map of any `.spectra.json` raised ImportError (correctness R, notes) | fixed: the one version rule; tested on the carried CO₂ |
| The symmetry finder on repeating axes: candidates without the nearest image (a slab's adatom found 2 of 8 operations), the lattice condition ± a cell vector (a hexagonal Au(111) cell lost its threefold axis), the linear branch taken for a crystal (correctness R, science) | fixed: atoms by their nearest image, the two nearest the centre and their neighbouring cells' images as candidates, the lattice mapped onto itself by whole numbers — the slab 8 of 8, the crystal 12 of 12, the hexagonal cell 6 of 6 and its pair at every turn; the six runs unchanged |
| `set_turns` overwritten by a second turn, stale after `aligned_to`; `alignment` stale after a turn; `AlignedMode.coefficients` relative to turned modes (API, correctness P) | fixed: one statement, `mode_coefficients`, on the modes as diagonalised, which the vibration keeps; turns compound; an alignment composes; a turn drops the alignment; `set_turns` and `coefficients` removed |
| A frame set from an aligned vibration read back bound to another mode (API, correctness P) | fixed: the set records `info.mode_coefficients`; the reader makes the modes those combinations after the masses; tested turned and aligned |
| A turn erased a set's spread (science, correctness P) | fixed: the sets keep the diagonalisation's mean and spread, at the vibration's scale |
| The sweep reported the overlap with the reference's own mode, not its set's span; within a set split by the mesh each member's change was the pairing's (science, correctness P) | fixed: `overlap_with_set`; a member compared by its set's mean frequency |
| Five spellings of "the result's sets by number", three shapes of one name (one-home, API) | fixed: `DegenerateSet.of_rows`, one shape everywhere |
| `member_mode` declared no fill and no key (one-home) | fixed |
| The unit mass-weighted rows written twice (one-home) | fixed: made inside `aligned_modes` |
| The sweep's matching objective changed for strongly mixed modes of no set (one-home, correctness P) | accepted: § 6.11's rule; the changelog says the sweep matches by the one alignment |
| Old-version names and sentences left in code and in six documents (one-home, notes) | fixed |
| § 4.5's signature named `free` for `held`; the pseudocode missed the sets; the field count (notes, correctness R) | fixed |
| The manuals lacked pseudocode and examples; `alignment` fields unnamed; the reference-has-a-set case; "the export" (API) | fixed: pseudocode, run examples on the carried runs, the case said |
| No door for a set's total of PySCF's Raman (API) | fixed: `postprocess.degenerate_set_totals` |
| Refusal words: one set read as two, one mode, a repeat, a number for a list, truth values taken (API) | fixed, each a test row |
| The coefficient form's completion was QR's signs, not the manual's words (API) | fixed: Gram–Schmidt as written |
| Schur's identity written for absolutely irreducible sets only (science) | fixed: the form for every real-irreducible set; the bound unchanged |
| Ethane's merged set overstated on symmetry; frequencies enter through the noise (science) | fixed: worded; and a force-constant break beyond the noise merges, said |
| NH₃'s pairs "equal to four figures": the stretch pair's infrared is 0.6 % apart (notes) | fixed |
| The notebook's A7 and A9 sentences, its introduction (API, notes) | fixed |
| `vibration-frames.md` § 2's photon on a pair "by hand" (API) | fixed: turned first |
| Tests could not tell the rule from a frequency tolerance; refusal rows missing; the deuterium half asserted little (notes) | fixed: a pair split by 10 cm⁻¹ kept; rows; the span asserted |
| Untested: the reader's set check, the atom map, the sweep on a turned pair, aligned_to's refusals, a set kept by an isotope (notes) | fixed: each a test |
| `rigid_motions` and `_repeating` each say a cell is needed (one-home) | left as is: two callers, each refusal its own reason |
| `FORCE_CONSTANT_VARS`, `POLARIZABILITY_VARS` kept as tables (one-home) | left as is: each its group's one table |
| A linear geometry with a force constant block lacking its symmetry marks a set (correctness R's probe) | not a defect: no calculation gives such a block |

## Round 2 — 6 new readers (correctness ×2, one-home, notes-and-tests, science, API)

| finding | verdict |
|---|---|
| The finder assumed the free atoms' listed centre: a free layer that repeats, or a molecule written across a cell face, lost its operations (CO on Au(111), top layer free: 6 operations at one site, the identity at another) (science, correctness R) | fixed: operations up to a translation, no centre assumed — candidates from an atom of the free atoms' rarest kind and its two nearest neighbours, images among them |
| Each operation was fixed by two atoms and never refitted: a relaxation's 2·10⁻⁵–2·10⁻⁴ Å on a junction lost every operation; CH₃CN at 0.004 Å lost its sets; the lattice check multiplied a fraction by the longest vector (correctness R, science) | fixed: fitted again to every atom's image and the lattice vectors' whole-number images, then judged at 0.01 Å; the lattice by its distance from a whole-number combination — the noisy junction and slabs at every size, CH₃CN to 0.0067 Å, the hexagonal pyramid at 2·10⁻³ Å, all found |
| A frame set from an aligned vibration read back with its sets in the diagonalisation's numbers; a plain set read with a turned or aligned vibration bound the turned mode; `alignment` kept stale through `_rebuilt` (correctness P, one-home, API) | fixed: the vibration keeps its sets as diagonalised (`diagonalised_sets`) and numbers them through `mode_coefficients`; `_rebuilt` drops an alignment; a set recording no combination is read on the modes as diagonalised |
| The sweep's set mean cannot see a change that breaks the symmetry (a doubled mesh split moved the mean ≤ 0.14 cm⁻¹, flagged nothing) (science) | fixed: a set's members compared rank for rank, each with the other stage's member of its rank |
| "Exact" and "still a mode" hold only within a set's spread; the 3 % merge averages distinct modes (science) | fixed: said in the manual |
| The set row's keys had no home; an extra key was read silently; the data file wrote them by hand (one-home) | fixed: `result_keys.DEGENERATE_SET_KEYS`, checked on read; the data file by its variables' keys, an unknown key refused at the write, the builder in the file's own check |
| `_rebuilt` re-wrote the wavenumber conversion; `from_modes` unordered; a vibration aligned to itself marked combined (one-home, API) | fixed: `eigenvalues_of` / `frequencies_cm1`; ascending; coefficients at 0 or ±1 snapped |
| `postprocess.degenerate_set_totals` had no manual and refused nothing by name; arrays refused as a mode list (API) | fixed: rows in `parse.md` and the guide with a run example, refusals by name, A14 uses it; arrays taken |
| The combination record undocumented; the read step filed under other masses (API, notes) | fixed: § 5's table, steps, flowchart and vocabulary |
| Text left from the removed reading; headers not naming the new doors; NH₃'s residue 1.5·10⁻⁵, not a thousandth; indentation (one-home, notes) | fixed |
| Untested: the tensor's components, the sweep's rank comparison, the compositions, unequal sets in the data file, the 3 % merge (notes) | fixed: each a test — the tensor against PySCF's own difference, component by component |
| The sweep record's `overlap` is `AlignedMode.overlap_with_set` by another name (one-home, API) | left as is: the record's key kept; § 5.9 names which overlap it is |
| `member_mode` read with xarray comes back float with NaN padding (API) | not a defect: every integer fill of the data files reads so in xarray; `read_spectra_data` gives integers |
| A held isotope swapped by an operation: `with_masses` keeps the sets where a fresh run might not (one-home) | left as is: no structure on molbuilder's road holds two exchangeable held isotopes |
| `read_frame_set` reads sets written before 2.85.0 (one-home) | later: the frame sets' older reading, outside this release — into the plan |

## The final readers — two full-text readers and a discipline reader, new

Measured and holding, no finding: the finder independent of atom order (30 orders on six runs); an icosahedral C₆₀ of
springs its 16 triples, 12 quadruples and 15 quintuples; spring crystals (Si₈, Si₆₄, a gold(111) slab, top two layers
free) their sets the groups of equal eigenvalues exactly, sets of 32 among them; every § 4.5 number and § 6.11 example
reproduced; turns, alignments, scales and masses composing; every frame set read back bound to its motion.

| finding | verdict |
|---|---|
| The version not moved: the shipped runs said 2.94.3 under schema 19 (discipline) | fixed: 2.95.0, the runs made again after the move |
| Reading a large periodic result spent 15–18 s in the set check (Si₆₄ all free; gold(111) 6×6×4) — a three-operand `einsum` per operation, the neighbour lists a Python loop (full-text 1) | fixed: the mixing one matrix product, a candidate no operation rejected on a few atoms, the neighbour lists whole arrays — 4.3 s and 2.6 s, stated in § 6.6 |
| … and the rest of that cost: every one of a crystal's 1536 operations fitted on its own (full-text 1) | later: a finder by the point operations once and the lattice's translations — into the plan |
| Atoms of one element under two labels (`Au1`, `Au2`, other basis sets) taken as one kind: a 20 % stiffer spring made a "set" spread by 441 cm⁻¹ (full-text 1) | fixed: each atom's species label in the rule, on all four roads (PySCF's script, SIESTA's finish, the reader's check, `with_masses`); a test row |
| A frame set's notes said "as the result counts it" of a turned or aligned mode; the frequency words "the result's" (full-text 2) | fixed: the notes and words say a combination's; § 5.1's third row matched |
| The frame-set test's aligned case had no sets; "turns compound" and the sweep's rank check could not see their bugs (full-text 2) | fixed: the pyramid aligned to its two-deuterium form, its pair (4, 6); two turns the one turn by their product; a split pair turned 1.2 rad compared rank for rank — each red on its bug |
| A sweep row's overlap one member's beside another member's frequency (full-text 2) | fixed: a set's rows carry the set's overlap, the least of its members'; the rows one function, `mode_rows` |
| The turn's equation, λ′ = Σ R² λ, wrong once turns compound (full-text 2) | fixed: on the modes as diagonalised, Σ C′² λ, in the manual and the docstring |
| The sweep's words "not by rank" without the set's exception (full-text 2) | fixed: § 5.9's row, `match_modes`, the page script's header |
| The tensor converted twice in the PySCF script (discipline) | fixed: once, the activity Placzek's invariant of it; `_RAMAN_AU2_TO_A4AMU` gone |
| The set row's keys in two homes (discipline) | fixed: `normal_modes.DEGENERATE_SET_KEYS` beside its builder, as the grid's keys; the reader and the data file ask it |
| A position from a mode number spelled four ways; one name `_sets_of` of two shapes (discipline, full-text 1 and 2) | fixed: `DegenerateSet.positions`, one conversion; the infrared wrapper gone |
| Two fields for one fact, `diagonalised_modes` and `combined_from` (discipline) | fixed: one field, `combination`; part 6 names it and `diagonalised_sets` |
| `sets_disagreements` asked for the held atoms its sibling reads from the file; guards behind a passed key check (discipline) | fixed |
| The set-row check unlabelled and between a comment and its line; a key list between another's comment and its line (discipline, full-text 1) | fixed: *SpectraResults.degenerate_sets, set k*, beside the modes' rows |
| The set axes took their coordinate the way shared axes do (full-text 1) | fixed: declared in the writer, as `fc_step` |
| The contract lagged: the tensor in § 4.6, § 6.4, § 6.5, § 6.11 parts 1 and 3; § 6.7's refusals; the signatures; `with_masses`' steps; the candidate windows; § 10 and part 7's tests; § 6.1's A14 row; headers (all three) | fixed |
| The 0.2 bound's reason for point groups only; a crystal's sets of 32 (full-text 1) | fixed: the bound to 25 members said, the larger sets measured |
| The isotope rows given as the result's own masses (discipline) | fixed: through `with_masses`, as a person gives them |
| The hexagonal-cell test builds and wraps its geometry by hand (discipline) | left as is: molbuilder has no wrap door; the finder takes a geometry, and the cases are the ones it must hold |
| Science § 3.2b repeating § 4.5's numbers, the inversion missing; small leftovers in tests (discipline) | fixed |
| The brief's and this record's "within ≥ 0.87" (full-text 1) | fixed: the measured least, 0.73 and 0.315, above |


## The reader of the last fixes — new

Found nothing wrong in: every caller of the changed signatures; the labels on all four roads, each in its own order;
the finder on the crystal and the slab (its sets the groups of equal eigenvalues, the times § 6.6 states); the 1..N
numbering `_positions` rests on; the tensor's unit; the data file's set table; the shipped runs; the notebook; every
example of § 6.11 part 6 and the guide.

| finding | verdict |
|---|---|
| A mode the turn left its own said "its combination's" because another mode of the vibration is one (`_frequency_words`) | fixed: decided per mode, by its row of coefficients; a test, red on the old rule; § 5.1's and § 5's sentences |
| The rank test could not see the set's one overlap — the other stage's pair an exact turn | fixed: one member mixed with a stretch by a tenth; the set's rows one overlap, below 1; red on each member's own |
| § 4.6 and § 6.4 still said one factor (Bohr/Å)⁶ on the final scalar | fixed: the tensor made Å once, the activity Placzek's invariant of it |
| The PySCF and SIESTA sketches of the assembly without the labels; § 4.5's by position | fixed |
| § 6.5: SIESTA's sets "in the user order" | fixed: the deck's held-first order, which does not change the sets |
| § 8.1 without `DEGENERATE_SET_KEYS` and `mode_rows` | fixed |
| Two labels with the same basis keep apart a pair the physics joins | not a defect: the rule reads the labels the engine is handed; said in § 4.5 — one label for atoms the calculation treats alike |
| A vibration built by hand with force constants and no labels failed `with_masses` with an inner message; two docstrings said only "as the result counts it"; two long lines | fixed: refused by name beside the axes' and the box's, a test; the docstrings; the lines |

## The reader of the very last fixes — new

Each fix true to the code; each of the three tests red on the rule it names (the words on the whole vibration's rule;
the sweep's overlap on each member's own and on shape alone; the labels' refusal on the code before it — there by no
refusal at all, its H₂ having one mode).

| finding | verdict |
|---|---|
| The manual's *It refuses* of `with_masses`, which the guide points to, without the labels | fixed |
| Part 7 and § 10 without the labels' refusal and the words test | fixed |
| The two roads' sketches, and § 6.5's *One record*, without the degenerate sets stored | fixed |
| Four docstrings naming two of the three unscaled frequencies | fixed: the result's, at the vibration's masses, a combination's |
| The refusal said "no species labels" of labels of the wrong count | fixed: "no species label per atom" |

## The tally

Round 1: 26 findings — 22 fixed, 1 accepted (the sweep's matching objective, in the changelog), 2 left as is,
1 not a defect.
Round 2: 15 — 11 fixed, 2 left as is, 1 not a defect, 1 later. The final readers: 22 — 20 fixed, 1 left as is, 1 later.
The readers of the last fixes: 8 — 7 fixed, 1 not a defect; then 5, all fixed.

## Each change and the test that pins it

| change | test | on the code before it |
|---|---|---|
| The sets read from the structure's symmetry, its labels and masses | `tests/spectra/test_normal_modes.py::test_the_degenerate_sets_are_the_structures_symmetrys` (a row each) | the 10 cm⁻¹ row red on any frequency tolerance that keeps two modes apart; the own-label row red without the labels (the 3 % row shows what they make) |
| Operations in a cell, however written, a relaxation's leftover fitted | `::test_a_structure_in_a_cell_has_its_operations_however_written` | red on round 1's finder (the identity alone across a face) |
| A set turned; turns compound | `::test_a_set_turned_is_the_same_set_at_its_frequency`, `::test_a_turn_that_is_no_turn_of_a_set_is_refused` | the product red on a second turn replacing the first |
| Two calculations aligned | `::test_two_calculations_are_aligned_mode_for_mode`, `::test_an_alignment_to_no_like_vibration_is_refused` | a new door: guards |
| A set's total; its refusals | `::test_a_sets_total_is_the_same_in_every_turn`, `::test_totals_given_wrongly_are_refused_by_name`; the notebook's A14 (`tests/test_vibration_frames_notebook_e2e.py`) | a new door: guards |
| Whose unscaled frequency a mode says | `::test_a_modes_unscaled_frequency_is_said_as_whose_it_is` | red on the whole vibration's rule |
| The sets checked on read; the atom map through the one version rule | `::test_a_results_atom_map_and_its_sets_are_read_from_the_file` | the atom map red on the first build (ImportError) |
| The sweep by the one alignment, a set's members rank for rank, the set's one overlap | `::test_the_sweep_matches_a_turned_pair_as_one_set`, `::test_the_sweep_compares_a_sets_members_rank_for_rank`, `tests/test_siesta_vibration_e2e.py::test_a_displacement_sweep_compares_every_stages_force_constants` | 0.825 on 2.94.3; red on shape pairing and on each member's own overlap |
| The data file's set table | `::test_the_data_files_sets_table_holds_sets_of_any_size` | red on padding read back as a mode |
| A frame set of a turned or aligned mode | `tests/test_vibration_frames.py::test_a_set_of_a_turned_or_aligned_mode_reads_back_bound_to_its_motion` | red on the sets in the diagonalisation's numbers (the renumbered case) and on 2.94.3 (bound to the mode of its number) |
| PySCF's stored polarizability change | `tests/test_pyscf_raman_outside_check_e2e.py` | absent on 2.94.3 |
| Other masses: the sets read again, a turn not carried, labels refused by name | the isotope rows above; the compositions test; `tests/test_vibration_mechanics.py::test_a_vibration_with_no_force_constants_gives_no_isotope_but_a_held_ones` | red on the code before (no refusal) |
| One version read | `tests/test_spectrum_results_e2e.py` (the refused versions, a row each) | red on 2.94.3, which read 15–18 |

