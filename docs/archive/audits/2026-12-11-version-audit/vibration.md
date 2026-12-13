# Version audit — the vibration results and the other non-transport results and data files

Read only. Sources: the version constant in each owner module and its `git log -G`/`git show` history, each
commit's message, `docs/process/changelog.md`, the comment history the result module kept on
`SCHEMA_VERSION` (seen at 3f797f16b), and the version table of `docs/engines/vibration.md` § 6.1 as it stood
before 2.95.0 (seen at 3546440cc^). Commits before 2026-10-11 carry no release number: they first shipped in
tag v2.0.0 (2026-10-11), written "pre-2.0" below.

**Who reads these files at all.** Searched for every caller of the result's and data files' readers
(`parse_spectra_json`, `read_vibration_result`, `SpectraResults.from_dict`, `read_spectra_data`,
`read_optical_data`, the sweep's `read_record`, `read_raman_data`, `read_steps_data`, `read_chart_data`,
`BenchResult.from_dict`). Callers: `web/blueprints/spectra.py` (Spectrum page load, Results tab's sweep),
`postprocess.py` (a person's notebook), `spectra/export.py` and `spectra/raman.py` (export, Raman view),
`spectra/displacement_sweep.py` (`jobset summarize task`, which writes `.fc-sweep.json` from each stage's
result), `atom_index.py` (`molbuilder atom-index`), `runfiles.py` (catalogue), and **`vibration_frames.py`
— the one calculation road: a frame set written from a vibration result (modes, frequencies, masses,
structure, held atoms), which a transport calculation then averages over**. No prep, deck, emitter or
launch reads any of these files: a SIESTA vibration's optical record step and finish rebuild the result from
the force-constant call's own output (`siesta_vibration._force_constants`), and a launch again takes over
the engine's `.FC`/`.EPSIMG` (`siesta/warm-files.toml`), never molbuilder's result. I found no "Raman-only
stage" that reads an earlier result.

---

## 1. Vibration result — `<label>.spectra.json` (bare integer, `spectra/results.SCHEMA_VERSION`, now 19)

**Today:** refused whole unless `schema_version` is 19 (`spectra.results.readable_version`; the page's load
answers 422); way on "run the vibration again". Older versions were read (v4–v15 translated, most fields
computed on read) until 2.87.0 (acb57fdb0, 2026-11-27) dropped them; 2.89.0–2.94.x read 15–18 by
`results.translated`; 2.95.0 removed that.

| step | commit, date, release | what changed (keys) | cat | read by a calculation, or by readers only | verdict | keys affected (for "needed") |
|---|---|---|---|---|---|---|
| 1→2 | db899f475, 2026-05-15, pre-2.0 | `modes[].eigenvector_free` dropped, replaced by `eigenvector_canonical` (Σ m\|L\|²=1) and `eigenvector_display` (max\|L\|=1). In v1 the one field held the mass-weighted form on the all-free path and max\|L\|=1 on the held-atom (partial-Hessian) path (commit: "used ambiguously … correctness bug"). Same commit (by its own words "lands inside v2's umbrella"): PySCF's `raman_activity_a4_amu` multiplied by Bohr⁶/Å⁶ — v1 stored it in (a.u. polarizability)²/(Å²·amu), ~50× too small, and on the partial path also from the max\|L\|=1 vectors | E (eigenvector split) + D (`raman_activity_a4_amu`) | eigenvectors: readers then (viewer, Raman projection); today the frame-set writer reads the canonical form. Raman activity: readers only (page, views, export) | needed | `modes[].raman_activity_a4_amu` of a v1 file (wrong unit, and path-dependent). `eigenvector_free` has no name a v2+ reader asks for, so it cannot be misread by name; its value is ambiguous (the v2 reader's copy of it into both new keys was "best-effort", wrong for one of them). IR in v1: I don't know |
| 2→3 | 295ed386c, 2026-05-22, pre-2.0 | `fixed_atom_idxs` → `frozen_atom_idxs` (terminology). The constant went 2→4 in one commit; its message says "bumped to 3 then 4" — whether any v3 file was written I don't know | C | readers only | not needed | — |
| 3→4 | 295ed386c (same) | + `runtime_info` (CPU/thread/GPU facts) | A | readers only | not needed | — |
| 4→5 | 7c5c8e16a, 2026-08-20, pre-2.0 | + optional `phase_relaxation`, `relaxation`, `thermo` (author: "ADDITIVE -- a v4 file … reads whole") | A | readers only | not needed | — |
| 5→6 | 97460e474, 2026-09-23, pre-2.0 | + optional `removed_motions` (author: "ADDITIVE"). **Same commit changed how PySCF computes modes with held atoms**: one harmonic path, whole-body motions projected out of the free block. Before it, "water with its oxygen held … reported six modes, three of them … at 15-24 cm-1, carrying the two loudest infrared bands … and 20 cal/mol/K of entropy that was not there" | A (the key) + E (the computation shipped with it) | `modes`: the frame-set writer (calculation road) and readers; `thermo`: readers only | needed, narrowly | `modes` (count, frequencies, vectors, IR) and `thermo` of a v5-or-older **PySCF result with held atoms** — wrong, not incomplete. Every other v5 file and key: same meaning |
| 6→7 | d3208d920, 2026-10-10, pre-2.0 | + `equilibrium.masses_amu`; each mode's derived values written (activity classes, zero-point amplitude and displacement), checked on read; an older file's computed on read | A | readers only | not needed | — |
| 7→8 | 8282e8ea8, 2026-10-15, 2.10.0 | SIESTA `engine_metadata.fc_range_1based` → `fc_range_engine_1based`; same computation (`siesta_atom_index(run.displaced[…])`, the deck's held-first order, 1-based) before and after; the reader read the old name | C | the displacement sweep (`summarize task`), readers | not needed | — |
| 8→9 | ae4101a57, 2026-10-18, 2.14.0 | + `structure` (`Structure.to_dict` whole); `frozen_atom_idxs`, `equilibrium.elements`, `equilibrium.positions_ang` no longer written (read from v4–v8 into `structure`); `structure_hash` dropped; `relaxation.record` carries the relaxing stage's record | A + C + B | `structure`: the frame-set writer and readers | not needed | — |
| 9→10 | 9ff20f930, 2026-10-23, 2.32.0 | + `atom_index_map` (listed by user index, each atom's engine index); a v4–v9 file's map made on read. The result was already in user order (since 2.10.0 on SIESTA, always on PySCF) | A | readers (`atom-index`, page) | not needed | — |
| 10→11 | cf342e274, 2026-10-24, 2.36.0 | + `partial_charges` (SIESTA fc run's Hirshfeld/Voronoi charges per step, user order) | A | readers only (infrared view) | not needed | — |
| 11→12 | 862cd60db, 2026-10-24, 2.37.0 | + `modes[].dipole_derivative_d_per_ang_amu12` (PySCF) | A | readers only | not needed | — |
| 12→13 | 409c833eb, 2026-10-26, 2.43.0 | + `optical` (the optical calls' citation: data file, sha256, direction, displacement, selection, each frame's state); SIESTA's Raman phase (`phase_raman`, `raman_route` value `optical`, `raman_fd_step_ang`) | A | readers only | not needed | — |
| 13→14 | 14af2cd21, 2026-10-30, 2.56.0 | frame-state words: `OPTICAL_STATES` ("finished", "failed", "pending") → ("finished", "not done", "failed", "not run", "pending"). Before, the finish wrote `failed` for every frame that ended without a finished spectrum ("failed if r["ended"]"); after, `failed` means only "ran and ended with an error" | D (a word's meaning narrowed; no number) | readers only (page; the Raman view gives such a mode no strength either way) | needed, narrowly | the value `failed` in `optical.reference`, `optical.modes[].plus`, `optical.modes[].minus` of a v≤13 file means "ended, not finished" (any of failed / not done / not run). `finished` and `pending` unchanged |
| 14→15 | 3f797f16b, 2026-11-23, 2.79.0 | + per mode `motion_share`, `largest_zero_point_move_ang`, `reduced_mass_amu`, `force_constant_mdyn_per_ang`; + `modes_thermal`; a v4–v14 file's computed on read | A | readers only | not needed | — |
| 15→16 | 1ae543347, 2026-11-27, 2.89.0 | PySCF probe (`modes[].electronic_structure`) now at the Gauss–Hermite nodes of each mode's thermal state, in place of a fixed ±0.02 Å push: `amplitude_ang`, `mo_energies_{eq,minus,plus}_eh`, `scf_energy_{eq,minus,plus}_eh` gone; `state`, `mo_energies_eh`, `scf_energies_eh`, `orbital_match`, `scf_conv_tol`, `scf_conv_tol_grad` and derived keys new; `homo_index_in_window` kept (same `_homo_in_eq` both sides). A v15 file with no probed mode was read as 16 | E (the probe measured another way) | readers only (page, `postprocess`) | not needed | — (an older probe is a different, self-described measurement under names the new reader does not ask for; only `homo_index_in_window` is shared, same meaning) |
| 16→17 | bb1365ff8, 2026-11-29, 2.91.0 | + `hessian_eh_per_bohr2` (force constants over the free atoms); modes checked against it on read | A | readers only (`with_masses`, postprocess) | not needed | — |
| 17→18 | 5e39748e3, 2026-11-30, 2.92.0 | + `optical.step` (`rule`, `zero_point_fraction`), `raman_fd_step_ang` null under the fraction (an older file's is the fc step, the only rule then); + PySCF `equilibrium.polarizability_ang3`; **the activity rule changed**: a mode is active above 10⁻⁴ of the strongest real mode's strength, in place of the widest-gap rule. The 2.92 reader re-derived an older file's classes from its own stored strengths | A + D (activity classes) | readers only (page, CSV, views, export) | needed | `modes[].ir_active`, `modes[].raman_active`, `modes[].activity_class` of a v≤17 file (widest-gap rule); re-derivable from the same file's `ir_intensity_km_mol`, `raman_activity_a4_amu`, `has_imag` |
| 18→19 | 3546440cc, 2026-12-03, 2.95.0 | + `degenerate_sets`; + PySCF `modes[].polarizability_derivative_ang2_per_amu12`; PySCF Raman activity now Placzek's invariant of that tensor (changelog: shipped examples "every frequency, pattern and sign as 2.94.3's"). Same release removed reading 15–18 | A (+ a reading policy) | readers only | not needed | — |

---

## 2. Vibration data — `<label>.spectra.nc`, `molbuilder/spectra-data@N` (`spectra/datafile.py`, now 15)

**Today:** refused whole unless `@15` (`READABLE_DATA_SCHEMAS = (DATA_SCHEMA,)`); way on "run the vibration
again". @1–@10 dropped at 2.87.0; @11–@14 translations removed at 2.95.0. Every version since @1 (befe93389,
2026-10-18, 2.15.0) carries the JSON's version it mirrors (`spectra_schema_version`) and the JSON's sha256.
Read by `read_spectra_data` (postprocess) and by `read_vibration_result`, so by the frame-set writer too.

| step | commit, date, release | what changed (variables) | cat | read by a calculation, or by readers only | verdict | keys affected |
|---|---|---|---|---|---|---|
| @1→@2 | 9ff20f930, 2026-10-23, 2.32.0 | /structure gains the atom index map (engine index beside the user index); `free_atom_index` "counting by the file's map" — same values; "input order" reworded "user order" | A | frame-set writer, readers | not needed | — |
| @2→@3 | 171beb8a7, 2026-10-24, 2.33.2 | every axis a coordinate of its own name: `index_1based`→`mode`, `free_atom_index`→`free_atom`, `mode_index_1based`→`es`, `temperatures_K`→`temperature`; new coordinates `atom`, `xyz`, `cell_vector`, `mo`, `removed`, `window`; `cell_ang` dims (xyz,xyz)→(cell_vector,xyz), rows the lattice vectors both times | C + A | readers | not needed | — |
| @3→@4 | bd8e95173, 2026-10-24, 2.34.0 | `temperature`→`temperature_k` (K both); each group states its own `xyz` | C | readers | not needed | — |
| @4→@5 | cf342e274, 2026-10-24, 2.36.0 | + `/partial_charges` on a new `fc_step` axis | A | readers | not needed | — |
| @5→@6 | 862cd60db, 2026-10-24, 2.37.0 | + `/modes/dipole_derivative_d_per_ang_amu12` | A | readers | not needed | — |
| @6→@7 | 409c833eb, 2026-10-26, 2.43.0 | + root `optical` (the citation, as JSON text) | A | readers | not needed | — |
| @7→@8 | 92e2ff977, 2026-10-27, 2.47.0 | block numbers (`ir_fd_step_ang`, `raman_fd_step_ang`, relaxation forces, thermo numbers, `/equilibrium` `scf_energy_eh`, `/partial_charges` displacement) moved from attributes to scalar variables, same names; file and groups titled, `source` stated; unit spellings (`Angstrom`→`angstrom`, `A^4/amu`→`angstrom^4/amu`); `eigenvector_canonical`'s units attribute `1` → `amu^-1/2` and "mass-weighted" → "Cartesian" — a label corrected, the numbers unchanged | C + A | readers | not needed | — |
| @8→@9 | c5dae8e45, 2026-11-16, 2.72.2 | /structure `axis_kind` over `cell_vector` (was `xyz`), same values (`Structure.axis_kind`); the structure layout moved to `ncdata` | C | readers | not needed | — |
| @9→@10 | 73939d43d, 2026-11-16, 2.72.3 | renamed (changelog list): `scf_energy_eh`→`total_energy_eh` (and the probe's `_eq/_plus/_minus`), `mo_energies_*`→`mo_energy_*`, `eigenvector_canonical`→`eigenvector_canonical_per_amu12`, `ir_intensity_km_mol`→`ir_intensity_km_per_mol`, `raman_activity_a4_amu`→`raman_activity_ang4_per_amu`, `temperature_K`→`temperature_k`, `s_eh_k`→`s_eh_per_k`, `relaxation_max_force*_eh_bohr`→`_eh_per_bohr`, `/partial_charges` `displacement_ang`→`fc_displacement_ang`, `homo_idx`→`homo_index`, `selected_mode_idxs_1based`→`selected_mode_index_1based`, axis `es`→`probed_mode`; each variable records its earlier names (`Var.earlier`) | C | readers | not needed | — |
| @10→@11 | 3f797f16b, 2026-11-23, 2.79.0 | + /modes `motion_share`, `largest_zero_point_move_ang`, `reduced_mass_amu`, `force_constant_mdyn_per_ang`; + `/modes/thermal` | A | readers | not needed | — |
| @11→@12 | 1ae543347, 2026-11-27, 2.89.0 | `/modes/electronic_structure` laid out at the nodes (as JSON 15→16): `amplitude_ang`, `total_energy_{eq,minus,plus}_eh`, `mo_energy_{eq,minus,plus}_eh` gone; `node` axis, `state`, `q_amu12_ang`, `weights`, `total_energy_eh`, `mo_energy_eh`, `orbital_match`, `average_eh`, `shift_eh`, `marks`, `scf_conv_tol_eh`, `scf_conv_tol_grad_eh` new; `homo_index_in_window` kept. @11 with no probed mode was read as @12 | E | readers | not needed | — (no old name reused with a new meaning) |
| @12→@13 | bb1365ff8, 2026-11-29, 2.91.0 | + `/modes/hessian_eh_per_bohr2` (axes `force_free_atom`, `force_xyz`) | A | readers | not needed | — |
| @13→@14 | 5e39748e3, 2026-11-30, 2.92.0 | + `/equilibrium/polarizability_ang3` (`xyz`, `field_xyz`); `raman_fd_step_ang` NaN under the zero-point fraction; root `optical` text gains `step`; `/modes` `ir_active`, `raman_active`, `activity_class` now by the 10⁻⁴-share rule (was widest gap) | A + D | readers | needed | `/modes/ir_active`, `/modes/raman_active`, `/modes/activity_class` of an @≤13 file; re-derivable from the same file's strengths |
| @14→@15 | 3546440cc, 2026-12-03, 2.95.0 | + `/modes/polarizability_derivative_ang2_per_amu12`; + `/modes/degenerate_sets` (`degenerate_set`, `set_member`, `member_mode`, `frequency_cm1`, `spread_cm1`) | A | readers | not needed | — |

**Seen, no bump:** the frame-state words of 2.56.0 (JSON 13→14) reached the data file's root `optical` text
inside `@8`; an `@8` file's `spectra_schema_version` (13 or 14) tells which vocabulary it holds.

---

## 3. Optical data — `<label>.optical.nc`, `molbuilder/optical-data@N` (`spectra/optical_data.py`, now 6)

**Today:** refused whole unless `@6`; way on "run the vibration again". @1–@4 dropped at 2.87.0; the @5
translation removed at 2.95.0. Created at @1 by 409c833eb (2026-10-26, 2.43.0). Read by the Raman view (page
load at a laser, export, `postprocess.raman_view`) and `read_optical_data`: readers only. A SIESTA run
rewrites it at each optical call's record step from the run's index and call folders, not from the file.

| step | commit, date, release | what changed (variables) | cat | read by a calculation, or by readers only | verdict | keys affected |
|---|---|---|---|---|---|---|
| @1→@2 | 92e2ff977, 2026-10-27, 2.47.0 | `/settings` `delta_ang` attribute → variable, same name; `drude_wp2_ha2` units `Ha^2`→`Eh^2` (same unit); unit spellings; titles, `source` | C + A | readers | not needed | — |
| @2→@3 | 77f8f45e1, 2026-10-31, 2.58.0 | `/frames/fermi_level_ev` over (frame) → (frame, spin): each channel's level (Ef_up/Ef_dn under Spin.Fix, else the one Ef); the spin axis the optical deck's channels. The reader read an older single level as every channel's; its comment: older files "were written only where SIESTA printed one Ef" | E (incomplete-free: an older value correct for the runs it was written for) | readers | not needed | — |
| @3→@4 | c5dae8e45, 2026-11-16, 2.72.2 | root `siesta_version` → `engine_version`; `/structure` from the shared layout (`axis_kind` over `cell_vector`) | C | readers | not needed | — |
| @4→@5 | 73939d43d, 2026-11-16, 2.72.3 | `drude_wp2_ha2`→`drude_wp2_eh2`, `scf_iterations`→`scf_cycles` (earlier names recorded) | C | readers | not needed | — |
| @5→@6 | 5e39748e3, 2026-11-30, 2.92.0 | + `/settings/zero_point_fraction`, attribute `step_rule`; `delta_ang` reworded "the force-constant run's step" (same value); `dq_amu12_ang` defined by the step rule — an older file's dQ = δ/max\|L\|, which is the `force_constant_step` rule it was read as | A | readers | not needed | — |

**Seen, no bump:** 2.56.0 (14af2cd21) changed `/frames/state`'s words (`failed` narrowed, `not done` and
`not run` added) while the file stayed `@2`; `@2` files of 2.47.0–2.55.x use the old three words, of
2.56.0–2.57.x the five. Nothing in the file says which. (The same narrowing is "needed" for the JSON, § 1.)

---

## 4. Displacement sweep — `<label>.fc-sweep.json`, `molbuilder/fc-displacement-sweep@N` (`spectra/displacement_sweep.py`, `parse/sidecars/fc_sweep.py`, now 2)

**Today:** refused whole unless `@2` (`read_record(schema=SWEEP_SCHEMA)`); way on `jobset summarize task`,
which writes it again from each stage's result. Created at @1 by 51590fa6f (2026-09-28, pre-2.0). Read by the
Results tab (web `spectra` blueprint): readers only.

| step | commit, date, release | what changed (keys) | cat | read by a calculation, or by readers only | verdict | keys affected |
|---|---|---|---|---|---|---|
| @1→@2 | e70508117, 2026-10-14, 2.10.0 | each stage row's `fc_range_1based` → `fc_range_engine_1based`; the value is the same computation on both sides (SIESTA's 1-based numbering in the deck's held-first order) | C | readers | not needed | — |

**Seen, no bump:** 2.95.0 (3546440cc) changed how `modes[]` are matched and what `overlap` means for a
degenerate set (matched as a set, turned onto the reference, overlap with the set's span; members compared
rank for rank within the set) while the record stayed `@2`. An `@2` record written before 2.95.0 holds, for a
degenerate pair, the one-to-one overlap (the changelog's example: 0.78 where 2.95.0 gives the whole). That is
a same-name change of meaning with no version to mark it.

---

## 5. Raman view — `<label>.raman.nc`, `molbuilder/raman-view@N` (`spectra/raman.py`, now 6)

**Today:** refused whole unless `@6` (`READABLE_RAMAN_SCHEMAS = (RAMAN_SCHEMA,)`); way on "export the view
again". Created at @1 by 63fe81a19 (2026-10-26, 2.44.0). Written only by an export; read by `read_raman_data`:
readers only.

| step | commit, date, release | what changed (variables) | cat | read by a calculation, or by readers only | verdict | keys affected |
|---|---|---|---|---|---|---|
| @1→@2 | 92e2ff977, 2026-10-27, 2.47.0 | the view's numbers (`laser_nm`, `photon_energy_ev`, `broaden_ev`, `run_broaden_ev`, `delta_ang`, `cell_volume_a3`, `band_floor_a4_amu`, frame 0's `alpha_*`) from root attributes to variables, same names; title, `source`; unit spellings | C + A | readers | not needed | — |
| @2→@3 | c5dae8e45, 2026-11-16, 2.72.2 | `siesta_version` → `engine_version`; `source` names both what it was derived from and the SIESTA that computed it | C | readers | not needed | — |
| @3→@4 | 73939d43d, 2026-11-16, 2.72.3 | suffixes `_a3`→`_ang3`, `_a4_amu`→`_ang4_per_amu`, `_a2_per_amu12`→`_ang2_per_amu12` | C | readers | not needed | — |
| @4→@5 | 5e39748e3, 2026-11-30, 2.92.0 | + `/verdict` (cut, strongest, widest gap, above/below the gap, band); + `/modes` `raman_active`, `largest_move_ang`; the Raman step stated; `band_floor_a4_amu` same value, its definition adds "every mode with a strength inactive" | A | readers | not needed | — |
| @5→@6 | 7d92f30e3, 2026-11-30, 2.93.0 | + `/verdict/share` (the share the verdict was cut at; an @5 view was cut at the default) | A | readers | not needed | — |

**Seen, no bump:** 2.56.0 changed the mode state word the view writes (`failed` if any frame failed →
the first of `failed`, `not run`, `not done`) while the view was `@2`.

---

## 6. Runs and their steps — `<label>.optimization.nc` / `<label>.steps.nc`, `molbuilder/run-steps@N` (`stepsdata.py`, now 2), formerly `molbuilder/optimization-data@1–3`

**Today:** refused whole unless `run-steps@2`; a file under the former name (`stepsdata.FORMER_SCHEMA_NAMES`,
`optimization-data@1`–`@3`, 2.67–2.73) is told it is an older version of this family, never translated; way
on "its export writes it again". Created as `optimization-data@1` by 983d2e60f (2026-11-05, 2.67.0). Written
only by an export; read by `read_steps_data`: readers only.

| step | commit, date, release | what changed (variables) | cat | read by a calculation, or by readers only | verdict | keys affected |
|---|---|---|---|---|---|---|
| optimization-data @1→@2 | c5dae8e45, 2026-11-16, 2.72.2 | `axis_kind` over (run, cell_vector), was (run, xyz), same values; `source` stated as `derived_from`; shared coordinates | C | readers | not needed | — |
| optimization-data @2→@3 | 73939d43d, 2026-11-16, 2.72.3 | `energy_ev`→`total_energy_ev`, `final_energy_ev`→`final_total_energy_ev`, `rung_of_run`→`stage_of_run`; `scf_converged` kind `raw`→`state` | C | readers | not needed | — |
| optimization-data@3 → run-steps@1 | 2a997812f, 2026-11-17, 2.74.0 | schema renamed; the same variables, same definitions, regrouped into `/runs` and `/steps`; + `/runs/scf_criteria`, + `/steps/scf` (each step's SCF history); a vibration's export now writes it too (`.steps.nc`) | C + A + F (name) | readers | not needed | — |
| run-steps @1→@2 | ef23b52a6, 2026-12-10, 2.102.0 | + `/runs/started_from`, `/runs/taken_from`. **`/runs/continued_from` narrowed**: at @1 every row, points included, held the folder's `.continued-from` record as read — for a point that is where it started (since 2.56.0 "every point's start is its .continued-from"); at @2 a point's start goes to `started_from` and `continued_from` keeps only a relaunch that continues | A + D | readers | needed, narrowly | `/runs/continued_from` on rows that are points of a run of points (e.g. a SIESTA vibration's optical calls) in an @1 file: it may name the point's start, not a continuation. Rows that are runs: unchanged |

---

## 7. A chart's drawn data — `<label>.<chart>.nc`, `molbuilder/chart-data@1` (`chartdata.py`)

**Today:** reads `@1` alone (`read_file(schemas=(DATA_SCHEMA,))`); never bumped since ef96fae78 (2026-11-17,
2.75.0). Written by a chart's own Export, read by `read_chart_data`: readers only. **No step.**

## 8. Benchmark result — `bench-result.json`, `molbuilder/bench-result@1` (`bench/result.py`)

**Today:** reads `@1` alone, and every key checked (`check_keys`: a key it does not read refuses the file).
Never bumped since 710a8782d (2026-06-27, pre-2.0). Nothing in molbuilder reads it back but tests; a person
reads it ("a recommendation, not a decision"). **No step.** Seen: the top-level `recommend` key was removed
under `@1` (d0a836042, 2026-08-24) and trial fields added (`effective`, `mismatch`, `point`, `machine`), so an
`@1` file written before 2026-08-24 is refused today for holding `recommend`, though its version matches.

---

## Summary

| family | steps | needed |
|---|---|---|
| `.spectra.json` (int) | 18 (1→2 … 18→19; 2→3 and 3→4 in one commit) | 4 |
| `spectra-data` | 14 | 1 |
| `optical-data` | 5 | 0 |
| `fc-displacement-sweep` | 1 | 0 |
| `raman-view` | 5 | 0 |
| `run-steps` (incl. `optimization-data@1–3`) | 4 | 1 |
| `chart-data` | 0 | 0 |
| `bench-result` | 0 | 0 |

The needed ones:

- **spectra.json 1→2** (db899f475, pre-2.0): `modes[].raman_activity_a4_amu` of a v1 file is in another unit (~50× small, path-dependent). (`eigenvector_free` ambiguous but under a name no later reader asks for.)
- **spectra.json 5→6** (97460e474, pre-2.0), narrowly: `modes` and `thermo` of a v≤5 PySCF result with held atoms are wrong (spurious modes); the bump itself only added `removed_motions`.
- **spectra.json 13→14** (14af2cd21, 2.56.0), narrowly: the value `failed` in `optical.reference` / `optical.modes[].plus|minus` means "ended without a finished spectrum" in a v≤13 file.
- **spectra.json 17→18** (5e39748e3, 2.92.0): `modes[].ir_active`, `raman_active`, `activity_class` by the older widest-gap rule; re-derivable from the file's own strengths.
- **spectra-data @13→@14** (5e39748e3, 2.92.0): `/modes/ir_active`, `raman_active`, `activity_class`, same as above.
- **run-steps @1→@2** (ef23b52a6, 2.102.0), narrowly: `/runs/continued_from` on point rows may name the point's start.

Every other step (41 of 47) added, removed, renamed, moved or relabelled keys without changing what an older
file's remaining keys mean. Same-name meaning changes shipped **without** a bump: frame-state words in
`optical-data@2`, `raman-view@2` and the `optical` text of `spectra-data@8` (2.56.0); the sweep's
degenerate-set `overlap` under `fc-displacement-sweep@2` (2.95.0); `bench-result@1` dropped `recommend`
(2026-08-24). No reader in this group is read by prep, a deck or a launch; the one calculation road that reads
a vibration result is the frame set written from it (`vibration_frames`), which reads `modes`, frequencies,
masses and `structure`.
