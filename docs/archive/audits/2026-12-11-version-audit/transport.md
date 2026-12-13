# Transport result and data files — which version bumps were needed

Part: `docs/execution/job-contracts.md` § 6.1 "Results" — `molbuilder/transport-result@19`
(`<label>.transport.json`), `molbuilder/transport-data@15` (`<label>.transport.nc`),
`molbuilder/tbt-digest@5` (`<label>.TBT.digest.nc`). Read only; every fact below cites a commit.
Categories A–F and the verdict rule are the brief's.

---

## 1. `molbuilder/transport-result@N` — `<label>.transport.json`

**An older file today:** refused whole. `parse/sidecars/transport.py` `_load` →
`_helpers.read_record` → `persist.check_schema` against `TRANSPORT_RESULT_SCHEMA = "molbuilder/transport-result@19"`,
no `former`, no translation; the way on is `WRITTEN_AGAIN` ("`jobset summarize task` writes it again").
The constant lives in `parse/sidecars/transport.py`, not in `transport/record.py` (which writes it).

**Who reads this file (today, from the code):**
- Nothing in a calculation. Prep, decks, launch, `describe --reuses` (a calculation extended from a
  cited/finished one, `transport/reuse.py`) and `jobset summarize` never read `<label>.transport.json`:
  `reuse.finished_window` reads the finished point's deck, `reuse._shared_files` copies the finished
  point's `.TBT.nc`, digests and TBtrans text files — not the record. `summarize task`
  (`transport/sum.py`) composes the record anew (`record.collect_record`) and overwrites the file
  (`write_record` reads nothing back).
- The Transport report on the Results tab does **not** read this file: `/api/transport/record`
  composes the record on read from the folder, "never the copy `summarize task` wrote"
  (`web/blueprints/transport.py` `api_transport_record`; `runs.py` `_container_product`;
  `task_reader.py`; inspector `transport.js` matches `transport-task` only — "`<label>.transport.json`
  is that command's copy and opens as a file, not as this report"). The export (`transport/export.py`)
  and the data file (`transport/datafile.py`) also take `collect_record`'s answer, not the file.
- What reads the file itself: only the parse registry (`TransportRecordFileParser`) — the Results
  tab's file list opening it as a file, `molbuilder.parse(path)` in a notebook. Reading doors only.
- History: until `6c9745207` (@3, 2026-10-07) the Results tab's transport view read the written copy
  ("the Results tab showed the copy `summarize run` wrote, frozen"); from @3 on it composes on read.
  At no version did a calculation read the record.

**Can an older record always be written again from the runs?** `jobset summarize task` →
`collect_record(calc)` composes every key from the runs' own files (outputs, decks, `.TBT.nc` /
AVTRANS files, digests — re-read when not kept, `transport/tbtnc.read_points` — and each run's
`.gathered-from` / `.continued-from` / points index), plus the calculation's own records: `task.json`,
`job-set.json` (the status door), the composed junction and `slot-provenance.json`, the cited frame
set. So an older record's content is always re-derivable **as long as the runs' files are kept and
those calculation records read in this molbuilder** (each has its own version and way on, § 6.1).
Nothing in the record is a fact held only there. Its version therefore costs one `summarize task`;
no reader computes from it.

| step | commit, date, release | what changed (keys) | cat | read by a calculation, or by readers only | verdict | keys affected (for "needed") |
|---|---|---|---|---|---|---|
| @1→@2 | `3c88f992d`, 2026-10-03, pre-2.x (package 1.1.0) | `points[].current_a` and `iv.current_a`: were TBtrans's printed figure (one spin channel); now the junction's total — 2× the printed figure non-polarized, `null` polarized. Added `current_a_printed`, `spin`, `current_means`. Commit: "an @1 record's `current_a` is the printed figure, so it is refused by its version" | D (+A) | readers only (then: `summarize`'s table and the Results tab's view of the written copy) | **needed** | `points[].current_a`, `iv.current_a` (an @1 value is half the total for a non-polarized run) |
| @2→@3 | `6c9745207`, 2026-10-07, pre-2.x | `stages[].state`: was the record's own parse of the newest `.out` (`ran`, `no_output`, `unreadable`, `not_run`, with `run_state`, `why`); now the status door's word with `detail` (`unreadable` a key). A point without its transmission: was all in `pending`; now `pending` (not launched / queued / running) or the new `failed` list. Commit: a device killed at walltime read "ran · running"; "a failed point read 'pending'" | E (status vocabulary) + B (`run_state`, `why` on stages) + A (`failed`, `detail`) | readers only | **needed, narrow** — an @2 value is wrong for a failed run | `pending[]` (an @2 list holds points that ended without a transmission); `stages[].state` (`ran` was said of a run killed at walltime). Both are a snapshot of run states, recomposed from the runs at every read of the report |
| @3→@4 | `7b8aa9042`, 2026-10-10, pre-2.x | Frame sets: every point / pending / failed entry gains `frame`, `tokens`, `point` (words); a point its frame's `customized` rows; `iv.frame` column; `average` block; `stages[].facts_at_frame`, `facts_at`. Points keyed by (frame, voltage). For one structure `frame` is `null`, other keys as before | A | readers only | not needed | — |
| @4→@5 | `ad67bdf9f`, 2026-10-10, pre-2.x | `average`: `mode`, `order`, `nodes_sigma`, `curvature` (and its slope) removed; the definition's structure rows stated beside it; weights read checked (`frameset.read`) | B + A | readers only | not needed | — |
| @5→@6 | `e70508117`, 2026-10-14, 2.10.0 | `provenance.atom_permutation` removed (the permutation file retired; the junction's sidecar carries the order). No index-bearing key of the record changed order (the PDOS selection's user order is the route's answer, not the record) | B | readers only | not needed | — |
| @6→@7 | `fbf5316bc`, 2026-10-15, 2.10.0 | `order_unstated` added (a sentence, or `null`) | A | readers only | not needed | — |
| @7→@8 | `cd7deb943`, 2026-10-16, 2.10.0 | `points[].loop_elapsed_s` added; a not-finished point's `progress` was a sentence, now `{said, estimated_at}`; the rung's `progress` gains `after`, `measured` | A + C (`progress` sentence moved into `progress.said`) | readers only | not needed | — |
| @8→@9 | `e4e338f89`, 2026-10-22, 2.30.0 | `points[].current_from` (`tbtrans` / `joined`), `shared` {from, held, computed}, `copied_from` on stages and points; a joined point's `current_a` is the record's own Landauer sum and its `current_a_printed` `null`. No existing key changed for a point that shares nothing | A | readers only (a reusing calculation reads the finished one's decks and files, not its record) | not needed | — |
| @9→@10 | `489f8e171`, 2026-10-22, 2.31.0 | `points[].digest` added (each data file's kept reading: state, size, claim). `points[].dos` now from the kept readings instead of sisl over the `.TBT.nc` — commit's reason: speed (four minutes, 231,000 small reads); same quantity, k-averaged with TBtrans's weights. I don't know whether the numbers differ in their last digits | A (+F for `dos`) | readers only | not needed | — |
| @10→@11 | `bd8e95173`, 2026-10-24, 2.34.0 | `leads` (the leads' E_F agreement and tolerance verdict) removed; `stages[].by_point[].negf.d_change_from_0v_e` added | B + A | readers only | not needed | — |
| @11→@12 | `c1849977f`, 2026-10-25, 2.41.0 | `fermi_frames.vha_ev`: was the device NEGF phase's `vha_ev` (the last NEGF cycle's ts-Vha); now the periodic start's ts-Vha, followed along `.continued-from` — so `fermi_frames.device_ef_in_seed_frame_ev` and `device_minus_seed_ev` change with it (the code now says the NEGF value is "a value, not the shift between the two zeros"). Added `fermi_frames.vha_from`, `stages[device].periodic`, `low_bias_approximation`, `low_bias_said`. `iv.computed` value `linear-response` → `low-bias-approximation` (same meaning). `stages[].negf.vha_ev` unchanged in meaning | D (+A, +C) | readers only ("nothing here enters T(E), G or the I-V") | **needed** | `fermi_frames.vha_ev`, `fermi_frames.device_ef_in_seed_frame_ev`, `fermi_frames.device_minus_seed_ev`, `fermi_frames.note` |
| @12→@13 | `19a9e4d00`, 2026-10-27, 2.46.0 | `frame_set` citation block added (pair, sha256, rows with meanings, `info.vibration`, masses); `average` rows gain `means`; more `warnings` | A | readers only | not needed | — |
| @13→@14 | `c67f23c8c`, 2026-10-27, 2.46.1 | `frame_set` is `null` for one structure; an @13 one-structure record held a block naming the cited run (rows empty, no vibration). No number changed | E (presence now means "a frame set"; an older block is recognisable by its empty rows, not wrong numbers) | readers only | not needed | — |
| @14→@15 | `deb79859f`, 2026-10-30, 2.55.1 | `order_way` added — the commit: "The transport record moves to @15 for its one new key"; the code's note: "a reader takes it where present". `stages[].detail` words plainer (e.g. `job_completed` → `ended, exit 0`) | A (+F words) | readers only | not needed | — |
| @15→@16 | `14af2cd21`, 2026-10-30, 2.56.0 | `not_run` list added; `failed` narrowed: a point its ended walk never started (or the scheduler stopped before it began) was `failed`, now `not_run` — "failed … now means only that a point ran and ended with an error" | D (status list, same name, narrower meaning) + A | readers only | **needed, narrow** | `failed[]` (an @15 list may hold points that never ran). A status snapshot, recomposed from the runs at every read |
| @16→@17 | `90df5b276`, 2026-11-16, 2.72.0 | `engine_version` on failed / not-ended points added; `points[].dos.per_orbital[].digest` path now relative to the calculation's folder (was the path as read); `engine_version` stored as read, not `str(...)` | A + C | readers only | not needed | — |
| @17→@18 | `95e8e484f`, 2026-11-17, 2.76.1 | Removed: `points[].current_a_printed`, `iv.current_a_printed`, the I-V's note keys; added `points[].printed_a` (by channel), `per_orbital_unread`, `polarized`, rung `taken`, `unreadable` on chain entries. `iv.notes`: a dict keyed by row → a list of `{frame, bias_v, note}`. Meaning: `negf.d_change_from_0v_e` now only against a 0 V point finished and converged ("0.051 e was shown against an unconverged one"); each point's device facts (`stages[device].by_point[]`) now from the device run *that point* gathered — was the one run the transmission's newest run gathered, for every point. Joined and low-bias per-spin currents: same numbers (refactor: `/2.0` → `channel_current`) | B + A + C (`iv.notes`) + E | readers only | **needed, narrow** — an @17 value is wrong in two cases | `stages[device].by_point[].negf.d_change_from_0v_e` where the 0 V point was unconverged or not finished; `stages[device].by_point[]` science where points gathered different device runs |
| @18→@19 | `f2b229799`, 2026-11-24, 2.81.0 | `average`: named `rows` removed, `assumptions` now transport's own five (the harmonic assumption no longer stated); `frame_set`: the pair cited, its files' sha256 and its rows as written (`info.vibration`, masses, meanings gone). Changelog: the frames' average and weights "the same numbers" against 2.80.0 (`compare_head.py`) | B + F (words) | readers only | not needed | — |

**Meaning changes made with no bump (seen while reading, not searched for exhaustively):**
`cf26ac249` (2026-10-08, inside @3) — a polarized point's `transmission` became (T↑+T↓)/2 with both
channels in `channels`; its `current_a` the two channels' sum (was `null`); the low-bias I-V computed
from T(E, 0) for every listed voltage (`iv.computed`); the device facts beside T(E) from the run the
transmission gathered, "never the newest device run". `490f2a44b` (2.71.0, inside @16) added
`points[].dos.device_atoms` (user order from the start). An @3 record written before and after
`cf26ac249` carries the same schema string.

---

## 2. `molbuilder/transport-data@N` — `<label>.transport.nc`

**An older file today:** refused whole. `transport/datafile.py` `read_data_file` →
`ncdata.read_file(schemas=(DATA_SCHEMA,))`, way on "`jobset summarize task` writes it again". It has
only ever read its own version: the check was there at @1 (`ad67bdf9f`), and the name translation
`ncdata.named_now` / `Var.earlier` (2.72.3–2.87.0) was never applied to this reader.

**Who reads it:** only reading doors — `postprocess.read_transport_data`, `postprocess.pdos`
(`tbtnc.pdos_from_files`), `postprocess.frame_rows`, `postprocess.reaveraged`
(`frame_average.averaged_at`), `molbuilder atom-index`, a person's notebook (xarray/netCDF4/sisl,
variable by variable, `model/datafiles.md` § 3a, § 5a). No calculation, page or export reads it: the
Results page and the export compose from the runs (`collect_record(partial=True)`; the export through
`data_file_bytes`).

**Written again from the runs?** Yes. `jobset summarize task` writes it from the same composition as
the record (`collect_record`), re-reading the digests. The same two limits as the record apply: the run
folders and outputs must still be there, and the calculation's own records must read.

| step | commit, date, release | what changed (keys) | cat | read by a calculation, or by readers only | verdict | keys affected (for "needed") |
|---|---|---|---|---|---|---|
| @1→@2 | `e70508117`, 2026-10-14, 2.10.0 | Atom axis: was the composed junction's engine order ("counted from 0 in the composed junction -- the sorted copy every deck is written in"); now user order, the junction restored through its order record. The `atom` definition changed; the variable names stayed | D | readers only | **needed** | every atom-axis variable: `atom`, `element`, `mass_amu`, `positions_ang`. An @1 file does not say its order (`atoms_listed_by` only arrived at @4) |
| @2→@3 | `e4e338f89`, 2026-10-22, 2.30.0 | `current_from` added (`tbtrans` / `joined`); `current_a` gained the joined case, which no older file holds | A | readers only | not needed | — |
| @3→@4 | `9ff20f930`, 2026-10-23, 2.32.0 | Added many variables: `iv_current_by_spin_a`, `dos_total_by_spin`, `point_why`, `point_progress`, `dos_why`, `tbt_k_points`, `tbt_k_method`, `loop_elapsed_s`, `copied_from`, `shared_*`, `dos_per_orbital_reading`, `device_detail`, `device_scf_*`, `rung_*`; attrs `treatment_note`, `current_means`, `provenance_chain`, the description/template/job-request texts, `atoms_listed_by`, `atom_index_base`, the engine-index column. `current_a_printed` (one channel's printed figure; a polarized point's was the first channel's) became `current_by_spin_a[spin]`. `eigenchannel_transmission` gained a `spin` dimension under the same name: a non-polarized file's values are unchanged, and no older polarized file held one | A + C; E for `eigenchannel_transmission` (layout given by the file's named dimensions) | readers only | not needed (no older value is wrong; a reader that indexes by position must check the dimensions) | — |
| @4→@5 | `bd8e95173`, 2026-10-24, 2.34.0 | `device_d_change_from_0v` added; attrs `leads_ef_differ_ev`, `leads_ef_agree`, `leads_ef_tolerance_ev` removed | A + B | readers only | not needed | — |
| @5→@6 | `c1849977f`, 2026-10-25, 2.41.0 | Root record attr `fermi_frames`: `vha_ev` was the last NEGF cycle's ts-Vha, now the periodic start's ts-Vha (followed along `.continued-from`); `device_ef_in_seed_frame_ev` and `device_minus_seed_ev` are computed from it. `vha_from` and attr `low_bias_approximation` added. `iv_computed` value `linear-response` → `low-bias-approximation` (C). `device_vha_ev`: definition text corrected, value unchanged (F) | D (+A, C, F) | readers only | **needed** | `fermi_frames.vha_ev`, `.device_ef_in_seed_frame_ev`, `.device_minus_seed_ev` (the same change as transport-result@12) |
| @6→@7 | `92e2ff977`, 2026-10-27, 2.47.0 | Attributes became variables under the same names (`iv_kt_ev`, `weight_sum`, `weight_tolerance`, and the frame-set structure rows that have a unit); attr pair `iv_window_ev` → `iv_window_lowest_ev` / `iv_window_highest_ev`; `title`, `molbuilder_version`, `source` added | C + A | readers only | not needed | — |
| @7→@8 | `7059e7dad`, 2026-10-29, 2.51.0 | `mean_quanta` added; `max_displacement_ang` kind given → measured, new long name, same quantity | A + F | readers only | not needed | — |
| @8→@9 | `490f2a44b`, 2026-11-16, 2.71.0 | Split into groups `/structure`, `/stages/<s>`, `/points/<f>/<v>` (+ `/device`), `/summary`. Values sliced from the same arrays; the `rung_` / `point_` / `device_` prefix dropped inside a group. Added `cell_vector`, `cell_ang`, `cell_axis_kind`, `atom_region`, `labels`, `dos_atom`, per-group `engine_version` | C + A | readers only | not needed | — |
| @9→@10 | `90df5b276`, 2026-11-16, 2.72.0 | The stage's / device's `energy_ev` (which clashed with the axis name) → `last_energy_ev`; added the `orbital` axis, `orbital_atom`, `orbital_n/l/m/zeta/type`, `dos_per_orbital_files`, `orbitals_why`, and `iv_computed` / `iv_notes` on `/summary` | C + A | readers only | not needed | — |
| @10→@11 | `c5dae8e45`, 2026-11-16, 2.72.2 | `/structure` moved to the shared layout: `positions_ang` → `position_ang`, `cell_axis_kind` → `axis_kind`, per-atom `labels` → the `structure_json` attr; `held` added; the root `source` → `engine` / `engine_version` / `computed_in` | C + A | readers only | not needed | — |
| @11→@12 | `73939d43d`, 2026-11-16, 2.72.3 | Renames under one naming rule, same meanings: `ef_ev` → `fermi_level_ev`, `dq` → `dq_e`, `dos_total` / `dos_total_by_spin` / `dos_region` / `lead_spectral_dos` / `lead_bulk_dos` → `…_per_ev`, `tbt_k_points` → `tbt_kpoints`, `tbt_k_method` → `tbt_kpoint_method`, the charges → `…_e`, `last_energy_ev` → `total_energy_ev` (same source key), `rung_fermi_ev` → `fermi_level_ev`, attr `frames` → `n_frames`, `energies_relative_to_ef` → `…_fermi_level`; the `spin` label `non-polarized` → `unpolarized` | C | readers only | not needed | — |
| @12→@13 | `95e8e484f`, 2026-11-17, 2.76.1 | `device_d_change_from_0v_e` only against a 0 V point that finished and converged ("0.051 e was shown against an unconverged one"); a device that runs once states 0 at 0 V. Each point's `/device` facts now from the device run that point gathered (was: the run the transmission's first point gathered). The never-written `rung` coordinate removed (B); `dq_e`, `shared_held`, `iv_kt_ev`, `bias_v` definitions reworded (F) | E (+B, F) | readers only | **needed, narrow** — an @12 value is wrong in two cases | `points/*/device/d_change_from_0v_e` and `summary/device_d_change_from_0v_e` where the 0 V point was unfinished or unconverged; `points/*/device/*` only where one transmission run's points gathered from several device runs (the same change as transport-result@18) |
| @13→@14 | `f2b229799`, 2026-11-24, 2.81.0 | Frame-set row variables and attrs other than `weight` removed (`temperature_k`, `mean_quanta`, `max_displacement_ang`, `sigma…`, `q_amu12_ang`, `displacement_ang`, `node_sigma`, `frame_rows`, `sampling_rule`, `mass_source`, `vibration_*`, `structure_rows`); the rows stay in `structure_json`. `/structure`'s `mass_amu` written as the fill value | B | readers only | not needed | — |
| @14→@15 | `ef23b52a6`, 2026-12-10, 2.102.0 | `taken_from` added; `copied_from` reworded, same meaning | A | readers only | not needed | — |

**Content changed with no bump:** `e701a60e8` (Q17-f1) added SCF, convergence and state variables
inside @1; `f9a21cec3` (2.47.1) moved count-valued structure rows from attributes to variables inside
@7, and changed `done`'s fill to 0; `2a997812f` (2.74.0) added SCF columns inside @12.

---

## 3. `molbuilder/tbt-digest@N` — `<label>.TBT.digest.nc`

**An older file today:** not refused, not read. `parse/engines/tbtrans_nc.py` `_digest_at` →
`ncdata.checked(schemas=(DIGEST_SCHEMA,))` returns `None` for another schema. The digest is then out
of date: it is read again from the `.TBT.nc` beside it and written anew. It is a cache, keyed by the
data file's size and mtime. From `9ff20f930` to `bd8e95173`, `jobset migrate` translated @1 → @2
(`digest_with_map`); that translation was then removed.

**Who reads it:** the record's composition (`summarize task`, the Results page, export, the PDOS) and
`postprocess.pdos` (`kept_at`). No engine run reads it. A transport calculation that reuses a finished
one copies the digest's bytes, with its `.TBT.nc`, into a point's `shared/` at prep
(`transport/reuse.py` `_shared_files`) without reading them. An older digest copied there is later
out of date and is read again from the copied `.TBT.nc`. Its version costs a re-read (minutes). The
one exception is an exported zip with no `.TBT.nc`: there `pdos` refuses an older digest.

| step | commit, date, release | what changed (keys) | cat | read by a calculation, or by readers only | verdict | keys affected (for "needed") |
|---|---|---|---|---|---|---|
| @1→@2 | `9ff20f930`, 2026-10-23, 2.32.0 | Atom index map added (`atoms_listed_by`, `atom_index_base`, engine / user index columns, `atom_index` marks); the `atom_order` attr removed. Indices are engine indices, 0-based, throughout | A + B | readers only (a cache) | not needed | — |
| @2→@3 | `bd8e95173`, 2026-10-24, 2.34.0 | Axis and name renames: `energy` → `energy_ev`, `column` / `column_orbital` → `device_orbital`, `column_atom` → `device_orbital_atom`, `axis` → `xyz` / `reciprocal_vector`, `electrode` → `lead`, `electrode_mu` / `_kT` → `lead_mu` / `lead_kT`; coordinates added (`atom`, `atom_bound`, `xyz`, `cell_vector`, `reciprocal_vector`, `kpoint`, `eigenchannel`) | C + A | readers only | not needed | — |
| @3→@4 | `92e2ff977`, 2026-10-27, 2.47.0 | Unit spellings only (`Angstrom` → `angstrom`, `""` / `reduced` → `1`; `kpt` still fractions of b1..b3); attr `device_eta_ev` → variable `device_eta`; `written_by` → `molbuilder_version`; `source` added | F + C + A | readers only | not needed | — |
| @4→@5 | `73939d43d`, 2026-11-16, 2.72.3 | Renames: `firsto` → `first_orbital`, `DOS` → `orbital_dos_per_ev`, `position` / `cell` → `…_ang`, `kpt` → `kpoint_reduced`, `wkpt` → `kpoint_weight`, `lead_mu` / `lead_kT` → `lead_mu_ev` / `lead_kt_ev`, `device_eta` → `device_eta_ev`, `dos_total` → `dos_total_per_ev`; the per-lead `<key>_dos_<lead>` → one `<key>_dos_per_ev` over (lead, energy_ev); `data_file_*` attrs lowercased. The k-averaging is the same at @1 and today | C | readers only | not needed | — |

---

## Summary

None of the three families is read by a calculation: prep, decks, engine runs, later stages and a
reusing calculation never read the record or the data file. The digest is only copied (bytes) into a
reusing point's `shared/`, and re-read from its `.TBT.nc` when out of date. Both the record and the
data file are rewritten whole by `jobset summarize task` from the runs' own files. That needs the runs
to be kept and the calculation's own records (`task.json`, `job-set.json`, the composed junction,
`slot-provenance.json`) to read. Every "needed" bump below is a correction (a definition or a
writer's fix), and rewriting from the runs gives the corrected values.

- **transport-result** — 18 steps, 5 needed (3 of them narrow).
  - @1→@2 (`3c88f992d`): `points[].current_a`, `iv.current_a` — was TBtrans's one-channel printed figure, now the junction's total (×2 non-polarized).
  - @2→@3 (`6c9745207`), narrow: `pending[]` (held points that ended without a transmission), `stages[].state` (`ran` said of a run killed at walltime). Status snapshot.
  - @11→@12 (`c1849977f`): `fermi_frames.vha_ev`, `.device_ef_in_seed_frame_ev`, `.device_minus_seed_ev` — the last NEGF cycle's ts-Vha replaced by the periodic start's.
  - @15→@16 (`14af2cd21`), narrow: `failed[]` (held never-run points). Status snapshot.
  - @17→@18 (`95e8e484f`), narrow: `stages[device].by_point[].negf.d_change_from_0v_e` (against an unconverged or unfinished 0 V point); `stages[device].by_point[]` facts where points gathered different device runs.
- **transport-data** — 14 steps, 3 needed.
  - @1→@2 (`e70508117`): the atom axis went from engine order to user order — `atom`, `element`, `mass_amu`, `positions_ang`.
  - @5→@6 (`c1849977f`): `fermi_frames` `vha_ev`, `device_ef_in_seed_frame_ev`, `device_minus_seed_ev` (as record @12).
  - @12→@13 (`95e8e484f`), narrow: `d_change_from_0v_e` (point and summary) where the 0 V point was unconverged or unfinished; `points/*/device/*` where one transmission run's points gathered from several device runs.
- **tbt-digest** — 4 steps, 0 needed (a cache, re-read from the `.TBT.nc`; older ones are never refused, only re-read).
