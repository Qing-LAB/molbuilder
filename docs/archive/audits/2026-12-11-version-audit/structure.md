# Version audit: the structure files

Read only. Sources: `git log -G 'SCHEMA_VERSION *= *[0-9]+'` on `molbuilder/sidecars/molstruct.py` (and, before
2026-06-20, `molbuilder/parsers/molstruct_json.py`), each commit's message and diff, `docs/model/structure-molstruct.md`
§ 1–2, `docs/process/changelog.md`, `docs/execution/job-contracts.md` § 6.1. Release names come from the changelog
rows and tags. Every step from v3 to v10 falls between 1.1.0 (2026-05-11) and 2.0.0 (2026-10-11), which have no release
number.

---

## 1. The structure pair's sidecar, `.molstruct.json`: bare integer `SCHEMA_VERSION`, now 17

**How its reader treats an older file today:** the whole file is refused. `parse.sidecars.molstruct.load_record`
reads `READABLE_VERSIONS = {17}` only, so any other version raises `MolstructVersionError` ("a pair saved before
2026-11-04 … make the pair again"). The `.xyz` can be opened alone, with no labels, cell or rows. Nothing translates
the file.

**Older versions were readable until 2.87.0.** From v8 to v17, each bump added its predecessor to the readable set,
judging the change additive at the time: v8 read {7,8}, v9 read {7,8,9}, and so on up to v17, which read {7…17}. Only
two bumps refused older files when they were made: v3 refused v1/v2, and v7 refused v3–v6. On 2026-11-27, 2.87.0
(`acb57fdb0`) narrowed the set from {7…17} to {17}. No key changed then; the narrowing was the user's decision ("Drop
all as asked", 2026-11-26).

### 1a. Who reads each key today (v17)

| key | read by a calculation? |
|---|---|
| `regions` (every label; `frozen_atoms`, `frozen_for_spectrum`, `L-/R-electrode` among them) | **calculation**: held atoms become `Geometry.Constraints`, and the electrodes become TranSIESTA's blocks and the sort |
| `cell`, `axis_kind`, `vacuum` | **calculation**: the deck's box (`resolve_cell`, per-side vacuum on isolated axes) |
| `engine_offset` | **calculation**: where the box sits (`cell.to_engine`); a stated origin is kept in every calculation |
| `offset_by` | today it is only reported. I found no reader outside `structure.py` and `periodicity_gate.py`. At 2.6.0 prep read it (`cell.entering`); that rule was later replaced by "every stated origin is kept" (`structure-periodicity.md` § 6.0) |
| `atom_order` | **calculation**: the composed junction's order record (TranSIESTA's order, and the record and data mapped back to the user's order) |
| `atom_index_map` | checked against `atom_order` on read. It is the statement readers read; it is not an input of its own to a calculation |
| `species_labels` | **calculation**: the labels become `struct.elements`, and from them the deck's species and `<label>.psml` |
| `customized` | **calculation** for each frame's `weight` only (transport citation and record, `frame_average`; `frameset.weights_of`). Every other row is for readers only ("carried as written, never checked, never computed from") |
| `info` | **calculation** for `info.calculation` only: the transport composition takes a cited pair's settings from it and refuses a citation without it (`compose._classify_pair`); the vibration frame set reads it too. `info.sampling` is read by `read_frame_set` (postprocess, a reader). Other `info` keys are for readers only |
| `annotations` | readers only today. A channel's `fdf` strategy would emit deck lines (`annotations_fdf`, `siesta/input.py`), but no strategy is registered (`register_fdf_strategy` has no caller) |
| `atom_names`, `residue_ids`, `residue_names`, `chain_ids` | readers only (builders, validation, PDB and viewer; no deck writer) |
| `n_atoms_total`, `n_frames_total` | a guard at every apply, a calculation's prep included (refused on mismatch) |
| `geometry_hash` | a guard: prep, describe, the CLI and a citation refuse a changed pair; the browser opens it and says so |
| `created_by`, `created_at` | readers only |

### 1b. The bumps

| step | commit, date, release | what changed (keys) | cat | read by a calculation, or by readers only | verdict | keys affected (for "needed") |
|---|---|---|---|---|---|---|
| v1→v2 | not in the repository. The sidecar's first commit, `295ed386c` (2026-05-22), is already v3 | I don't know | I don't know | — | I don't know | — |
| v2→v3 | `295ed386c`, 2026-05-22, after 1.1.0 | `fixed_atoms` renamed `frozen_atoms` ("terminology consistency"; the commit says "sidecar schema bumped 2 -> 3"). v3's documented shape: `frozen_atoms` 0-based, sorted, unique. I don't know v2's index base, because no v2 file or code is in git. v1/v2 refused, no backward read | C | calculation (held atoms become `Geometry.Constraints`) | not needed, as far as the source shows (same meaning by the commit's words) | — |
| v3→v4 | `c4fae62e3`, 2026-07-01 | `annotations` added (extensible per-atom channels). Reader then read (3,4) | A | readers only (no fdf strategy registered) | not needed | — |
| v4→v5 | `6cc7eaf96`, 2026-07-15 | `kgrid` dropped: a SiestaConfig sampling knob, not geometry. "a `kgrid` key in an older v3/v4 file loads fine -- it's ignored". Reader then read (3,4,5) | B | the old `kgrid` was the geometry's; since then the k-grid comes from SiestaConfig/TransportConfig, so the key feeds no calculation | not needed | — |
| v5→v6 | `6b5ef6f62`, 2026-07-16 | `cell_origin` added: the box's corner, written only with an explicit cell. "additive"; reader then read 3–6 | A | calculation (render_fdf shifted atoms by `-cell_origin`) | not needed | — |
| v6→v7 | `11c4b66b8` (6→7), then `c779b90f5` (7→6, "No schema bumps"), then `c4887a932` (6→7), all 2026-07-31 | The top-level `frozen_atoms` key **moved into `regions`** as an ordinary label, same name and same atoms. `11c4b66b8` translated old files ("apply_metadata_dict folds an old top-level key into the label store"). `c779b90f5` removed that translation and dropped the bump, so old files lost their frozen atoms silently: "50 frozen electrode atoms before … 0 after … render_fdf emits no Geometry.Constraints". `c4887a932` bumped to 7 and made the gate strict, refusing v3–v6 "per user decision: no back-compat". Note: a file written between `c779b90f5` and `c4887a932` says 6 but has the v7 shape | C (moved, same meaning; translated in `11c4b66b8`) | calculation (`Geometry.Constraints`) | not needed. The loss came from a reader that stopped looking under the old name, not from a change of meaning | — |
| v7→v8 | `c579d1e00`, 2026-08-20 | Optional identity columns added: `atom_names`, `residue_ids`, `residue_names`, `chain_ids`, `title`, written only when real. "absent identity IS the v7 meaning". Reader then read {7,8} | A | readers only | not needed | — |
| v8→v9 | `ea06e8c39`, 2026-08-29 | Optional `info` block added (a free store; "an empty store leaves the file shaped like a v8 one"). Reader then read {7,8,9} | A | `info.calculation` is read by the transport composition (a calculation); other keys are for readers | not needed | — |
| v9→v10 | `6c7050588`, 2026-09-25 | `cell_origin` **retired** ("read and ignored, by decision (D2)"). Optional `engine_offset` added: a person's origin P stored as `-P`; null means the rule places the atoms. In v9, render_fdf shifted atoms by `-cell_origin`, so a person's typed corner P gives the same deck under `engine_offset = -P`. Corners the electrode builder set (`all_pos.min`) are not carried over: v10 "states no corner" for the builder, so the rule places the box instead. The commit's own words: "a missing `engine_offset` means the rule, which is what those files meant for every structure whose corner nobody typed". Reader then read 7–10 | E (one fact under a new name, the sign flipped; a builder's corner now computed by the rule) | calculation (where the box is placed) | not needed. The old key keeps its own name, so nothing is misread; an older file is only incomplete (its corner is not honoured). `structure-molstruct.md` § 3 says the offset "moves no atom against another or against its periodic images". I did not establish whether a builder-cornered junction's result differs | — |
| v10→v11 | `c93da2238`, 2026-10-09, 2.0.0 | Optional `customized` (rows, and one row set per frame) and the envelope's `n_frames_total` added. "additive: a 7-10 file holds nothing indexed by frame". Reader then read 7–11 | A | calculation (frame `weight`); other rows readers only | not needed | — |
| v11→v12 | `6dcf93967`, 2026-10-11, 2.6.0 | Optional `offset_by` added (`person` or `engine`). "a v7-v11 file's is read as the person's and written so … so the file is placed exactly as before". Reader then read 7–12 | A | prep at 2.6.0; today only reported | not needed | — |
| v12→v13 | `badc91789`, 2026-10-14, 2.9.6 | `geometry_hash` (sha256 of the atom lines, the cell and the axis kinds, never the comment line) **replaces** `structure_hash` (sha256 of the file's bytes), which is retired. "a 7-12 file has no geometry hash, and its pair opens unchecked". Reader then read 7–13 | B + A (a new key with its own definition; the old key's meaning unchanged) | a guard before a calculation (prep refuses a changed pair) | not needed | — |
| v13→v14 | `f9fef13c5`, 2026-10-14, 2.10.0 | Optional `atom_order` added: the order record, null for the user's order. "v7-v13 read as yours … which every pair a 7-13 writer made for a person is in". **One exception, the composed transport junction** (`junction.molstruct.json`): before v14 it was written **in TranSIESTA's sorted order** with no order key, its permutation in the sibling `atom-permutation.json` (`compose.write_compose_record` at `f9fef13c5^`). That file was retired the same day (`e70508117`) and nothing reads it today | A for every pair written for a person. **E for the composed junction**: the fact moved from a sibling file into the sidecar, and read alone a v≤13 junction's atoms in engine order would be taken as the user's order | calculation (the junction's order: decks, the transport record and data mapped to the user's order) | person's pairs: not needed. **The composed junction: needed** (labels stay right within the pair, but mapping its indices to the user's order would be wrong) | the junction's atom order: the meaning of an absent `atom_order` (and of the `atom_index_map` made from it) in an engine-written v≤13 pair |
| v14→v15 | `9ff20f930`, 2026-10-23, 2.32.0 | `atom_index_map` added and written into every pair: `atoms_listed_by`, `atom_index_base` 0, the index columns. "a 7-14 file states none, and its map is made from its `atom_order` -- a 7-13 file read as listed by user index, warned". Reader then read 7–15 | A (made from `atom_order`) | readers, plus the check against `atom_order` | not needed | — |
| v15→v16 | `63bb973d3`, 2026-10-31, 2.57.0 | Optional `species_labels` added (e.g. `Au1`, which the geometry file writes as `Au`). "a 7-15 file states none, and its geometry file's symbols are its labels". Reader then read 7–16 | A | calculation (species, pseudopotentials) | not needed | — |
| v16→v17 | `3e227e9e5`, 2026-11-04, 2.65.8 | `selection_rules` retired ("which nothing filled and nothing read"). "a 7-16 file reads whole". Reader then read 7–17 | B | nothing | not needed | — |
| (no bump) | `acb57fdb0`, 2026-11-27, 2.87.0 | No key changed. `READABLE_VERSIONS` went from {7…17} to {17} (the user, 2026-11-26) | F | — | not needed (not a bump; the refusal that blocks old pairs today) | — |

### 1c. Key changes made **without** a bump (each found while tracing the keys above)

| when, commit | at version | change | cat | does an older file mislead? |
|---|---|---|---|---|
| 2026-06-27 `4c9ee506b` | v3 | `cell`, `pbc` added ("additive-optional, schema v3 -- … no version bump") | A | no |
| 2026-07-04 `5acbf6869` | v4 | `axis_kind`, `vacuum`, `kgrid` added ("Additive @ schema v4") | A | no |
| 2026-07-15 `9de06e7d4` | v4 | **`vacuum` changed meaning**: before, the box was `bbox + vacuum` (a total pad); after, `bbox + 2*vacuum` (`vacuum` is now the per-side gap). Before this commit no deck read `vacuum` (render_fdf used `SiestaConfig.cell_padding`); only the web viewer's `resolve_cell` did. The v5 bump (`6cc7eaf96`) followed hours later, so v5+ files are all per-side; v4 files are mixed | **D**, no bump | **Yes**: a v4 file written 2026-07-04…07-15 (before `9de06e7d4`) would get twice its padding if read today. Key: `vacuum` |
| 2026-08-03 `76756b13e` | v7 | `vacuum` became optional: null means nobody chose one (3 Å per side); `[0,0,0]` means a deliberate zero. Before, the default `[0,0,0]` was always written. The legacy reading of `[0,0,0]` as unset was removed the same day | not D | No for the calculation: an older `[0,0,0]` gives the same `bbox + 0` box it gave when written. Only the "nobody chose" intent is lost |
| 2026-09-22 `43e88c9ac`, `62cc76d03` | v9 | `pbc` retired (now an accessor derived from `axis_kind`) | B | no |
| 2026-09-23 `2eecd57a8` | v9 | `title` retired from the identity columns (the geometry file's comment line owns it) | B | no (readers only) |
| 2026-11-26 (frameset rule) | v17 | each frame's `weight` became required, summing to 1 | stricter check (F) | no; a set without weights is refused by what it records, wherever it is averaged or cited |

---

## 2. `slot-provenance.json`: `molbuilder/slot-provenance@1` → `@2` (`transport/compose.py`, `PROVENANCE_SCHEMA`)

**How its reader treats an older file today:** the whole file is refused. `@1` is "composed before 2.10.0". The way on
(§ 6.1) is a new transport calculation of the same junction. A composed junction of another version is composed again
at the next prep while none of its stages has been launched.

| step | commit, date, release | what changed (keys) | cat | read by a calculation, or by readers only | verdict | keys affected (for "needed") |
|---|---|---|---|---|---|---|
| @1→@2 | `e70508117`, 2026-10-14, 2.10.0 | **None of the provenance file's own keys changed**: `kind`, `swap_electrodes`, `slot`, `citation`, `files` and the spread `said` (`evidence`, `relaxation`) are the same in `e70508117^` and `e70508117`. What changed is the set of files that make up the composition: `atom-permutation.json` is no longer written (`record_files` drops it), and the junction's order record now lives in the junction's sidecar (`atom_order`). The new code: "A RECORD COMPOSED BEFORE 2.10.0 states no order for its junction's atoms, though they are TranSIESTA's (I9): known by its own schema". So the bump marks the E of § 1b's v13→v14 row for the composed junction, not a change in this file | F for its own keys; E for the composition it describes (the order moved from `atom-permutation.json` into `junction.molstruct.json`) | its keys `citation`, `swap_electrodes`, `kind` and `files`: **calculation** (prep's `load_compose_record` decides from them whether to reuse the composed junction). `evidence` and `relaxation`: readers | the file's own keys: not needed. As the marker of the junction's order: **needed**. For an `@1` record, the junction's atoms are in TranSIESTA's order with the order stated only in `atom-permutation.json`, which nothing reads today. The same fact also shows in the junction sidecar's own version (≤13 states no order) | not a key of this file: the composed junction's atom order (as in § 1b, v13→v14) |

---

## 3. A vibration's frame set read back by `vibration_frames.read_frame_set`: no version, refused by what it records

**How its reader treats an older file today:** a snapshot set (rows of the snapshot kind, with `info.sampling`) whose
`info.sampling` has no `background` is refused by name ("written by molbuilder 2.82-2.84, which records its motion the
old way … draw the snapshots again", `vibration_frames.py` ~l. 1951). The user chose this on 2026-11-26. A mode's own
set from the same era (2.81–2.84) is **read** without its state, said once.

| step | commit, date, release | what changed (keys) | cat | read by a calculation, or by readers only | verdict | keys affected (for "needed") |
|---|---|---|---|---|---|---|
| 2.82–2.84 snapshot set → 2.85.0 | `ba25266af`, 2026-11-26, 2.85.0 | **Only `info.sampling`, the record of how the frames were drawn, changed shape.** Old (`_sampling_of` at `ba25266af^`): top-level `temperature_k`, `temperature_from`, `classical`; `states[k]` = a `State`'s fields (`kind` thermal/level/classical, `zero_point_amplitude_amu12_ang`, `thermal_quanta`, `quanta`, `classical_spread_amu12_ang`) plus `temperature_k`, `temperature_from`, `frequency_cm1`. New: `background` = {`chain` or `distribution` record, `temperature_k`, `temperature_from`, `classical`}; `states[k]` = a chain's or distribution's `to_record()` plus `frequency_cm1`. Unchanged: `modes`, `frequency_scale`, `set_apart`, `mode_selection`, `left_out`, `notes`, `antithetic`, `q_amu12_ang`. The frames' geometries and each frame's `weight` (the pair's `.xyz` and `customized`) are unchanged. The 27 frame-row names in the vocabulary are the same before and after; I did not check each row's meaning | **E**: the motion's record was reshaped, the background split out as a chain or distribution, and `states[k]` kept its name with a different shape. **Not D.** No key of the frames or weights changed meaning | **readers only**: `read_frame_set` is called only by `postprocess`. A calculation over the frames (transport citation and record, `frame_average`) reads the frames and their weights, which the transport composition takes through `StructureCodec.load` and `frameset.weights_of`, not through `read_frame_set` ("A calculation over the frames needs the frames and nothing else", `frameset.py`) | not needed. An older set's frames and weights mean what they meant. Its old `info.sampling` would not rebind into today's motion, so it is incomplete, not wrong. I did not establish whether an exact translation of `State` into a chain or distribution record exists | — |

---

## Summary

- **`.molstruct.json`**: 17 steps (v1→v17). v1→v2 cannot be determined (not in git). Of the other 15, **1 is needed, and
  only for one kind of pair**:
  - v13→v14 (`f9fef13c5`, 2026-10-14, 2.10.0): a composed transport junction (`junction.molstruct.json`) at v≤13 is in
    TranSIESTA's order with no `atom_order`, its permutation in the retired `atom-permutation.json`. Read alone, it would
    be taken as the user's order. The affected key is the junction's atom order: an absent `atom_order` and the
    `atom_index_map` made from it. Every pair saved for a person is unaffected.
  - Not needed: v2→v3 (rename), v6→v7 (a move, translated in `11c4b66b8`), v9→v10 (`cell_origin`→`engine_offset`:
    another name, older file incomplete, not wrong), and every addition or retirement (v4, v5, v6, v8, v9, v11, v12, v13,
    v15, v16, v17). From v8 to v17, each bump kept its older versions readable when it was made. 2.87.0 (no bump) is what
    refuses them today.
  - **One real D happened without a bump**: `vacuum` changed from a total pad to a per-side gap on 2026-07-15
    (`9de06e7d4`) inside v4. A v4 file written 2026-07-04…07-15 would be read with twice its padding.
- **`slot-provenance.json`**: 1 step (@1→@2). None of the file's own keys changed. The bump marks the same junction-order
  fact as molstruct v13→v14, and is needed only as that marker.
- **Vibration frame set (`read_frame_set`)**: 1 change (2.82–2.84 → 2.85.0). It is **not a D**: an E in `info.sampling`,
  a record only readers use. The frames and weights a calculation reads are unchanged, so this refusal is not needed.
