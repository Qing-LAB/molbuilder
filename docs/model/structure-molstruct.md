# The `.molstruct.json` file — a structure's saved metadata

**Role:** contract
**Domain:** model
**Sub-document of:** [`model/structure.md`](?doc=model/structure.md) (its master). **Companions:**
[`model/structure-annotations.md`](?doc=model/structure-annotations.md) + [`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) (the metadata this file
carries), [`engines/overview.md`](?doc=engines/overview.md) § 3 (the
**boundary-condition contract** — how the labels this file stores in `regions`,
the two held labels among them, are delivered to an engine's input script; see
§ 6).

When a structure is saved, its geometry goes in the `.xyz` and everything the
`.xyz` has no room for — the labels (the held labels among them), the cell,
per-atom annotations — goes in a companion JSON file next to it: `<stem>.molstruct.json`.
This doc is the contract for that file: its layout, how it is versioned, how it
is read and written, and how it stays paired with its `.xyz`.

> **One file, one authority.** The `.molstruct.json` schema lives in exactly one
> place — the server module `sidecars/molstruct.py`. The browser **never**
> authors it (a browser-written sidecar had no `schema_version` and the load
> door rejected it — the save→reload breaker). The metadata *fields* it carries
> are named only by `Structure`'s codec (see [`model/structure.md`](?doc=model/structure.md) § 2.2); this file
> just adds a header of bookkeeping keys (§ 1).

---

## 1. Layout — the header (envelope) + metadata

A `.molstruct.json` is a JSON object: a small **header** of bookkeeping keys
(`sidecars.molstruct.ENVELOPE_KEYS` — the code calls it the *envelope*), plus
the structure's **metadata fields** spread in alongside them.

```json
{
  "schema_version": <SCHEMA_VERSION>,
  "n_atoms_total": 2,
  "n_frames_total": 2,
  "geometry_hash": "3b7e…(sha256 hex)",
  "created_by": "molbuilder",
  "created_at": "2026-07-26T12:00:00Z",
  "written_by": "2.108.0",

  "regions": {"L-electrode": [0], "frozen_atoms": [1]},
  "cell": [[10,0,0],[0,10,0],[0,0,10]],
  "engine_offset": null,
  "offset_by": null,
  "axis_kind": ["periodic", "periodic", "isolated"],
  "vacuum": [0.0, 0.0, 12.0],
  "annotations": {"charge": {"kind": "value", "data": {"0": 0.1}}},
  "customized": {"rows":   [{"name": "temperature", "value": 300, "unit": "K"}],
                 "frames": [[], [{"name": "mode", "value": 31, "unit": "1"}]]},
  "atom_order": null,
  "atom_index_map": {"atoms_listed_by": "user_index", "atom_index_base": 0,
                     "user_atom_index": [0, 1],
                     "atom_index_why": "given to no engine: its engine order is each calculation's, stated by that calculation's files"},

  "atom_names": ["CA", "SG"],
  "residue_ids": [14, 14],
  "residue_names": ["CYS", "CYS"],
  "chain_ids": ["B", "B"]
}
```

`<SCHEMA_VERSION>` is the integer `sidecars.molstruct.SCHEMA_VERSION`, the
version this molbuilder writes; a pair of every version is read (§ 2).

The identity block (schema 8, 2026-08-20) is **optional and real-only**: a
column appears only when it says something the server would not have
synthesized itself (names ≠ elements, residues ≠ `MOL`, chains ≠ `A`,
resids ≠ 1 — `Structure.identity_to_dict` owns that judgment, beside the
synthesis it mirrors). `title` is not among them: it is the geometry file's
own comment line, and the sidecar does not carry it ([`model/structure.md`](?doc=model/structure.md)
§ 2.2c).  An xyz-born pair carries none
of them: its sidecar holds the header and the metadata fields, and no
identity column.

**The species labels** *(v16, 2026-10-31)* ride beside them on the same
terms: `species_labels`, each atom's species label, written only when one is
not the name the geometry file writes for its atom — `Au1`, which the file
writes `Au` ([`model/chemistry.md`](?doc=model/chemistry.md) § 3;
`Structure.identity_to_dict` judges it). Read, each label's name must be the
symbol the geometry file holds for its atom, or the pair is refused naming the
atom; a sidecar that states none leaves the file's symbols as the labels.

| Header key | Meaning |
|---|---|
| `schema_version` | the on-disk schema (§ 2) — the reader checks it first |
| `n_atoms_total` | atom count the metadata was computed against; a mismatch on load is refused, never mis-applied |
| `n_frames_total` | *(v11)* frame count of the paired document — what `customized.frames` is indexed against; a mismatch on load is refused like the atom count's (§ 3) |
| `geometry_hash` | *(v13)* sha256 of the paired geometry's atom lines and the cell they sit in (hex) — the integrity pin (§ 3) |
| `created_by` / `created_at` | provenance stamp (`created_at` is ISO-8601 UTC, `…Z`) |
| `written_by` | the molbuilder release that wrote the pair ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b); a pair written before 2.108.0 states none |
| `atom_index_map` | *(v15)* which index the atoms are listed by and each atom's indices ([`model/atom-index.md`](?doc=model/atom-index.md) § 5) — written by the codec from the door that writes the pair, never a `Structure` field and never edited; read, it is checked against `atom_order` |

**Three kinds of information, one contract** *(user, 2026-08-20; the third
2026-10-09)*: a fact is **per-atom** — it rides the atom list, one entry per
atom, and survives atom edits because every edit layer carries it with its atom
(`regions` membership, the identity columns, each channel's atom-indexed
half) — or it is **system** — stored separately, whole (`cell`,
`engine_offset` and `offset_by`, `axis_kind`, `vacuum`, each channel's kind/color/fdf, the
structure's `customized` rows) — or it is **per-frame** — one entry per frame,
indexed like the frames, exactly `n_frames_total` of them (`customized.frames`;
[`model/structure.md`](?doc=model/structure.md) § 2.2e).  Everything in this file is one of the three, and
every layer (the codec, the wire, the viewer's two translation doors) folds and
unfolds along exactly those lines.

The **metadata fields** (`regions`, `cell`, `engine_offset`, `offset_by`,
`axis_kind`, `vacuum`, `annotations`, `customized`, `atom_order`) are exactly the set
a file states of what `Structure`'s codec owns (`FILE_FIELDS`: `_METADATA_FIELDS`
but the view's `order_unstated`, which a pair states only as its
`atom_index_map`, [`model/structure.md`](?doc=model/structure.md) § 2.2) — they are **spread in, not
re-listed**, by the writer and the reader alike
(`_structure_fields_via_dataclass` round-trips them through a scratch `Structure`
of `n_atoms_total` atoms and `n_frames_total` frames, so the sidecar can never
carry a field the codec doesn't know, nor a frame row set for a frame the
document does not hold, and no field silently drops to its default on
reload).

**`atom_order`** *(v14, 2026-10-14 —
[`model/atom-index.md`](?doc=model/atom-index.md) § 4)* is `null`
for a structure in the user order, and for one in an engine's order
its **order record**, written whole:

```text
"atom_order": {"key": "held-first",                  one of the keys atom_permutation names
               "sorted_to_original": [2, 0, 1],      each a bijection of 0 … n−1,
               "original_to_sorted": [1, 2, 0]}      the two inverse
```

**`atom_index_map`** *(v15, 2026-10-23 — [`model/atom-index.md`](?doc=model/atom-index.md)
§ 5)* says it of the pair in the words every file molbuilder writes uses,
written by the codec from the door that writes the pair (F2) — never made
from `atom_order` alone, never edited: a pair the user saves, given to no
engine, states no engine index, and why —

```text
"atom_index_map": {"atoms_listed_by": "user_index", "atom_index_base": 0,
                   "user_atom_index": [0, 1, 2],
                   "atom_index_why": "given to no engine: its engine order is each calculation's, stated by that calculation's files"}
```

— and a calculation's composed junction, listed by engine index —

```text
"atom_index_map": {"atoms_listed_by": "engine_index", "atom_index_base": 0,
                   "user_atom_index": [2, 0, 1],
                   "engine_atom_index": [0, 1, 2]}
```

Read, it is kept with the pair as the file states it and **checked against
`atom_order`** through the map's own makers — listed by engine index with
the record's columns, or, with no record, listed by user index, by engine
index with both columns the identity (an engine record whose sort moved
nothing), or `not_stated` — or the pair is refused by name.
`atom_order` is the record the structure carries; the map is what every
reader of a file reads. A pair saved from a view of a run whose order
nothing states (I9 — its deck written before 2026-10-14) states
`"atoms_listed_by": "not_stated"`, its `atom_index_why` saying so — read as
listed by user index, with a warning (F4).

It is **system** information (stored whole, never per atom), and it holds
only for the atom list as it stands — so an edit that adds or removes atoms
refuses a remapped structure ([`model/atom-index.md`](?doc=model/atom-index.md) § 4.4). It is a metadata
field like the others, spread in and read through the scratch structure, which
refuses an order record that is not two inverse bijections over
`n_atoms_total` atoms, or names no key. **Present means remapped** (I2): a
sidecar carries one only for an engine's own record — the transport
composer's junction, written through the codec's one door for it — since the
codec refuses to write a remapped structure for a person (I1).

**`customized`** ([`model/structure.md`](?doc=model/structure.md) § 2.2d) is `null` when it holds no row
at all — as every other metadata field states its unset value — and otherwise
written whole: `rows`, and `frames` with exactly `n_frames_total` entries, an
empty list for a frame with no rows. Their meanings live in
[`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) and [`model/structure-annotations.md`](?doc=model/structure-annotations.md); the codec authority
is [`model/structure.md`](?doc=model/structure.md) § 2.2.

**`info`** (v9, [`model/structure.md`](?doc=model/structure.md) § 2.2a) is the open store beside the
fields, written whole. The run records a structure carried into a run are one key
inside it, `record_history` — no field of the file, and **no version**: a
key inside the open store is read by every release that reads `info`
*(the user, 2026-12-11: "why do we need to pump up version when this is just
a new meta key that is record but not realted to calculation?")*; like the
rest of `info`, it is outside `geometry_hash` (§ 3).

> **`vacuum` has three states, and all three are honoured.** `null` means
> *nobody chose one* — which is what earns an isolated axis the default 3 Å gap
> — while `[0, 0, 0]` means *no gap, deliberately*, and is used verbatim
> ([`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) § 6.1).
>
> A reader that read a deliberate zero as unset would lose the ability to
> express one, so each is read as written.

---

## 2. Schema versioning — every version read, key by key

**The current schema is `sidecars.molstruct.SCHEMA_VERSION`, and a pair of any
version is read, key by key**, by the rule every persisted file follows
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b) *(the user,
2026-12-11: "i am just tired of keep version incompatibility while nothing
really impacts calculation. this is the basic idea of having meta data
separated")*. Of its seventeen versions, one changed what a kept key means —
a composed transport junction before v14, its atoms in TranSIESTA's order with
nothing in the pair stating it, its row the composition record's — and
before v5 `vacuum` may be the whole padding rather than the gap on each side
(rows of [`execution/job-contracts.md`](?doc=execution/job-contracts.md)
§ 6.1b's table); every
other difference between versions is a key added, removed or renamed. So a
pair's sidecar is read:

- **a metadata field present**, as it is; **one absent** leaves its field
  unset — *metadata is never required* (below);
- **a header key added since** — `n_frames_total` (v11), `geometry_hash`
  (v13), `atom_index_map` (v15) — needed in every pair from its version on:
  one that lacks it does not read (`sidecars.molstruct.FAMILY`, its
  `added`). In an older pair, `n_frames_total` is said missing; the other
  two are read by their rows, each said: a pair with no `geometry_hash`,
  pinned then by its file's bytes, is read as unpinned — its geometry not
  checked (§ 3); one with no atom index map has it worked out by the one
  rule — listed by engine index from its order record, else by user index
  ([`model/atom-index.md`](?doc=model/atom-index.md) § 5.2, F4);
- **a former name**, as its key: `fixed_atoms` (v ≤ 2) and the top-level
  `frozen_atoms` (v ≤ 6) as the `frozen_atoms` label in `regions`;
- **a key a release retired** — `cell_origin`, `kgrid`, `title`,
  `structure_hash`, `selection_rules`, and `pbc` where the pair states its
  axis kinds — said with why and the value it held, not read:
  *x.molstruct.json: cell_origin is not read: an origin stated by a person
  is the engine offset since version 10 -- it held …*; the pair saved again
  is written without it;
- **a key no pair carries** — a later molbuilder's, a misspelling, neither a
  metadata field nor a header key — said by name where the payload is still
  whole (`load_record`, by `persist.check_keys` over
  `sidecars.molstruct.carried_keys()`), never downstream of a normaliser that
  would already have dropped it, and not read; the rest of the pair is read,
  and an acting verb refuses it
  ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b). The
  person is told, and nothing else is lost;
- **its version**, when not the current, one note beside the read: *x.molstruct.json:
  written as version 10; this molbuilder writes version 17*.

Every door reads a pair this way — the browser's load, `molbuilder describe`,
prep reading a calculation's copy of its structure, a transport citation, the
parse registry. How each key whose meaning changed is read — a `pbc` written
before the axis kinds, a `vacuum` before v5 holding a padding (refused for
acting, with the way on), a junction composed before v14 (refused at prep
through its composition record, the way on a new transport calculation of the
same junction, [`engines/transport.md`](?doc=engines/transport.md) § 1.1) — is
its row in [`execution/job-contracts.md`](?doc=execution/job-contracts.md)
§ 6.1b's table; a v3–v6 pair's empty `frozen_atoms` is no label.

**What every door refuses** is what is no
sidecar of a pair: text that is not one JSON object, a version that is not a
whole number or none (no molbuilder wrote it — *it names no schema_version*),
a header key added since missing from a pair of that version or later, a
count its geometry does not have (§ 3's pairing guard), a payload that
contradicts itself (an order record that is not two inverse bijections).

The in-script `ATOM-METADATA` block, wherever it arrives from — a run
directory, the transport composite, `/api/build/load` — is not read by key:
it is read as written, nothing retired translated, by its one reader,
`deck_record.extract_atom_metadata`, and applied by
`Structure.apply_atom_metadata`, which refuses a block whose `n_atoms_total`
disagrees with the structure (`MolstructPairingError`;
[`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 3.4).

### Metadata is never required; only what is PRESENT can be wrong

The line, stated by the user 2026-09-05, and the reason the reader has exactly
one guard:

- **Structure has requirements.** The atom count must match, and the
  coordinates must be in a form we read. Break either and the labels land on
  the wrong atoms, so those refuse.
- **Metadata has none.** No file owes us any particular markings. A structure
  with no labels, no held set, no annotations is an ordinary structure, not
  a damaged one — so their absence is never a finding, and nothing warns about
  it. There is nothing to compare against: *metadata is metadata.*

What IS worth saying is the opposite case — a key that is present and that we
did not read, reported as copied-through or unused, so the person knows we saw
it and did nothing with it. That is a statement about something in the file,
not about something missing from it.

So: a run whose markings this build does not read opens with whatever it
does read, the rest said. It is not a degraded run; it is a run with less
metadata, which is a thing a run is allowed to be.

### Version history

Kept as a record of what each number meant. **Every version is read** (above);
a file of an older one is read key by key, never upgraded in place — saved again,
it is written current.

| Version | What it was |
|---|---|
| v1 / v2 | an older `fixed_atoms` key |
| v3 | `regions` + a top-level `frozen_atoms`, no annotations |
| v4 | adds the extensible annotation channels ([`model/structure-annotations.md`](?doc=model/structure-annotations.md)) |
| v5 | drops `kgrid` — a `SiestaConfig` sampling knob, not geometry |
| v6 | `cell_origin` persisted |
| v7 | the reserved `frozen_atoms` label moves **into** `regions` with every other label, and the top-level key is no longer written. One store, interpreted where it means something |
| v8 | the optional **identity columns** (`atom_names`, `residue_ids`, `residue_names`, `chain_ids` — `title` was a fifth until 2026-09-23 and is now a retired key, said and not read, § 2), written only when real, applied **full-replace** on read (an absent column resets to the synthesized default, same as the metadata block) — so a PDB-born residue identity stops being erased by a save, and an xyz-born sidecar does not grow a byte |
| v9 | *(2026-08-29)* the optional **`info` block**: a free key→value store of what the caller knows about these atoms that is not the atoms. Applied **full-replace** like every other block, so a stale store cannot survive a pair that no longer carries one |
| v10 | *(2026-09-25)* — `cell_origin` **retired** (never written; said and not read, § 2) and the optional stated **`engine_offset`** added (`null` = the rule) |
| v11 | *(2026-10-09)* — the optional **`customized`** block (the structure's rows and each frame's) and the header's **`n_frames_total`** |
| v12 | *(2026-10-11)* — the optional **`offset_by`**: whose the stated `engine_offset` is, `person` or `engine` |
| v13 | *(2026-10-14)* — **`geometry_hash`**, the pin over the atom lines and the cell (§ 3), in place of `structure_hash`, which is retired |
| v14 | *(2026-10-14)* — the optional **`atom_order`**, the order record of a structure in an engine's order (§ 1; [`model/atom-index.md`](?doc=model/atom-index.md) § 4) |
| v15 | *(2026-10-23)* — **`atom_index_map`**, which index the atoms are listed by and each atom's indices (§ 1; [`model/atom-index.md`](?doc=model/atom-index.md) § 5), written into every pair |
| v16 | *(2026-10-31)* — the optional **`species_labels`**, each atom's species label where one is not the name the geometry file holds (§ 1; [`model/chemistry.md`](?doc=model/chemistry.md) § 3) |
| **v17** | **current** *(2026-11-04)* — **`selection_rules` retired**: never written, said where an older pair holds it (above). 2.87.0 to 2.107.0 read this version alone; every version is read again since the versions were frozen (§ 2) |

### Changing the schema

**The version is frozen** ([`execution/job-contracts.md`](?doc=execution/job-contracts.md)
§ 6.1b, *the versions are frozen*): it moves only when a key keeps its name and
changes what it means, with no other way in the file to say which meaning a pair
holds — and that release adds the key's row to § 6.1b's table. A key added, a key
retired, a key renamed (its former name read as above) never moves it.

---

## 3. `geometry_hash` — the integrity pin

*(v13.)* The pin leaves the comment line out, so a title a person edits
([`model/structure.md`](?doc=model/structure.md) § 2.2c) never breaks it; `structure_hash`, a hash of the
file's bytes, is a retired key, said and not read (§ 2).

The sidecar's labels are indexed by atom, and its cell is the box these atoms
sit in. Applied to a geometry that changed after it was written, they land on
atoms they were not set for — a calculation described with one structure and
prepared from an edited one runs the edited atoms under the old labels and
cell, and nothing says so. `geometry_hash` pins the sidecar to the geometry it
was written with.

**What it covers.** The sha256 (hex) of these lines, in order, each ending in
a newline:

| line | holds |
|---|---|
| `frame` | before each frame's atoms, in the document's order |
| one per atom | the atom line's fields as written, one space between — the numbers' own text, so no number is parsed or rounded |
| `cell` and the cell | the sidecar's cell, its three rows as the sidecar states them (`cell none` when it states none) |
| `axis_kind` and the kinds | the sidecar's axis kinds (`axis_kind none` when it states none) |

The geometry pinned is always a `.xyz`: a `.pdb` is read, never written,
and holds no sidecar ([`model/structure.md`](?doc=model/structure.md) § 2.4).

**What it leaves out, and why.** The comment line — the title, the geometry
file's own and a person's to edit ([`model/structure.md`](?doc=model/structure.md) § 2.2c). The engine
offset and whose it is — where the box is placed around the atoms, which moves
no atom against another or against its periodic images. The labels, channels,
identity columns, `customized` rows, `info` and timestamps — what the sidecar
says *about* the atoms, never the atoms: recording more about the same atoms is
not a different structure.

**Who makes it.** Every writer of a pair, over the document it writes:
`StructureCodec.pair` — a project save, an export, the CLI's writers, a
calculation's `.source` pair — and `write_moved`, a run's saved geometry
([`model/structure.md`](?doc=model/structure.md) § 2.4). Nothing else computes one to store.

**Who checks it.** The one read door, `StructureCodec.load`, computes it over
the file it read with the sidecar's cell and axis kinds and compares. A pair
written before v13 states none: it opens unchecked, and the read says so —
*P/structure/x.molstruct.json: geometry_hash: before version 13, it was pinned by its
file's bytes, not its geometry -- read as unpinned: its geometry is not
checked against it*. When they differ:

- **refused** — `GeometryChangedError`, naming the file and the way out — by
  every door that builds something from the structure: prep reading a
  calculation's structure, `molbuilder describe`, the CLI, a deck's file reader, a
  transport citation of a pair;
- **said** — the file opens, the load saying its labels and cell were saved for
  other coordinates — by the browser's load route, the one door of the
  Molbuilder and Results tabs, because reading does not judge
  ([`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) § 8.2) and the way out is there: the Molbuilder
  tab shows the structure with the sidecar's labels and cell, and saving it
  writes the pair anew, its hash made over what is saved.

**The count guard is the other half, and it stays apart.** On apply
(`apply_to_structure`) the sidecar's `n_atoms_total` must equal the
structure's atom count, and its `n_frames_total` (v11) the frame count, or the
apply is **refused** everywhere (`MolstructPairingError`, never partially
applied): labels are indexed by atom and `customized.frames` by frame, so a
near-miss puts a fact on the wrong one — there is nothing to open.

**What it is not.** It is not the identity of a structure across
calculations, and there is no second hash over the labels and identity
columns: a cited pair — a frame-set citation among them — is pinned by its two
files' sha256, as a cited run's files are, and refused when either changed
afterwards; a calculation's structure edited between its stages is refused at
prep ([`engines/stages.md`](?doc=engines/stages.md) § 6.3).

---

## 4. The codec (server, one home)

All read/write of `.molstruct.json` goes through `sidecars/molstruct.py`, its
bytes read by its reader in `parse/` (`parse.sidecars.molstruct.load_record`,
through the one record reader, `persist.object_of`, and asking the same one
builder):

```mermaid
flowchart LR
    ST["Structure<br/>(in-memory)"]
    MD["metadata dict<br/>(structure.md §2.2)"]
    JSON[".molstruct.json<br/>on disk"]
    ST -- "metadata_to_dict()" --> MD
    MD -- "to_dict(+header) → dumps() → StructureCodec.write" --> JSON
    JSON -- "load() → parse/ load_record()" --> MD2["the payload"]
    MD2 -- "apply_to_structure()" --> ST
```

| Function | Role |
|---|---|
| `sidecar_path_for(xyz)` | derive `<stem>.molstruct.json` from a geometry path, by the one rule a pair's names are spelled by (`runfiles.sidecar_of`) |
| `to_dict(fields, n_atoms_total, n_frames_total, geometry_hash, …)` | THE ONE BUILDER of a sidecar's payload — the header + the validated metadata fields spread in, for a payload written and one read alike |
| `atom_metadata_record(struct, *, created_by, created_at)` | a deck's ATOM-METADATA record, of the sidecar's shape: its header, its metadata fields but the box ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 3.4) |
| `dumps(payload)` | the one serialisation — written with its geometry, both or neither, by `StructureCodec.write` |
| `load(path)` — its bytes read by `parse.sidecars.molstruct.load_record(data)` | read by key, every version (§ 2) → the payload, through the one builder |
| `renewed(sidecar, …)` | a payload renewed for its moved geometry; a sidecar's `created_at` the moment it is written, by the clock every record of a run is stamped with (`runrecord.stamp`) |
| `apply_to_structure(struct, dict)` | apply the metadata onto a `Structure` (via `apply_metadata_dict`); guards `n_atoms_total` and `n_frames_total` |
| `MolstructJsonError` / `MolstructPairingError` / `GeometryChangedError` — named once in `structure_pair` (L1, standard library, travelling with the codec and the structure), raised by the codec and, for a deck's block, by the structure | the payload is no sidecar (§ 2: not one JSON object, a version that is none or no whole number, a payload that contradicts itself) / the payload is for a **different structure** (its atom or frame count) / the payload is for **these atoms at other coordinates** (§ 3's geometry hash). Separate types because each gets its own answer: none may forgive a wrong *pairing*, and the browser's load door opens a *changed geometry*, saying so, so it can be saved anew. A pair of another version is no error: it is read (§ 2) |

Callers do not touch the field list — `Structure`'s two metadata methods are the
sole namers ([`model/structure.md`](?doc=model/structure.md) § 2.2). The higher-level paired-file door
`StructureCodec` ([`model/structure.md`](?doc=model/structure.md) § 2.4) wraps this codec together with the
`.xyz` read/write for atomic pair I/O.

---

## 5. Pairing — the sidecar follows its structure

The `.xyz` and its `.molstruct.json` are a unit; a file operation on one must
carry the other, or the labels are orphaned (renaming `water.xyz` →
`bridge.xyz` once left `water.molstruct.json` matching no structure, silently
losing the user's labels).

`POST /api/files/{rename,move,copy}` (`web/blueprints/files.py`, via
the pairing module's `molstruct.paired_sidecar`) move or copy
both files in lockstep:

| Concern | Behaviour |
|---|---|
| Detection | source must be a `.xyz` (`molstruct.is_paired`: a `.pdb` is read, never written, and holds no sidecar — [`model/structure.md`](?doc=model/structure.md) § 2.4); pair the `<stem>.molstruct.json` if it exists (a bare `.molstruct.json` rename, or a `.pdb`'s, is single-file) |
| Atomicity | rename/move use `os.replace` on both legs; a failed sidecar leg **rolls back** the geometry leg. Copy uses `shutil.copy2`; a failed sidecar leg unlinks the half-copy |
| No-overwrite | the destination sidecar slot must be empty, else the whole op refuses with **409 before touching either file** |
| Directories | `move`/`copy` refuse directory sources; directories have no sidecar |

Engine generators load the sidecar through `apply_to_structure`, not these
file-ops endpoints, so the sidecar-as-source-of-truth contract is unaffected by
a rename.

### 5.1 One sidecar, many frames *(user, 2026-09-24)*

A coordinate document may hold **several frames** — a structure holding a
frame set is written as one XYZ document, a block per frame ([`model/structure.md`](?doc=model/structure.md)
§ 2.2e, § 2.4), and `from_xyz` reads every frame of one back. **The pair stays one
sidecar**: the per-atom facts (the labels — the held labels among them — and
the identity columns), the
periodicity, the `info` store and the structure's `customized` rows apply to
**every** frame, because a frame is the same atoms, in the same order, moved.
A frame carries its coordinates and its own `customized` rows
(`customized.frames[f]`) and nothing else; a frame that restated a label or a
cell would be a second source for it.

Which frame a read answers — frame 0, one frame, or the whole set — is
[`model/structure.md`](?doc=model/structure.md) § 2.3, *Which frame*.

This is what makes a multi-frame pair a legal input everywhere a structure is
one, and a **frame set** where a door is frame-aware:
[`engines/transport.md`](?doc=engines/transport.md) § 2a.9 defines a
transport calculation over a frame set as exactly this pair — frame 0 the
set's reference, frames 1…N the displacements, cited as that chapter's § 3.1
pair. The cell and the axis kinds are the sidecar's alone — the
document's comment line is never metadata ([`model/structure.md`](?doc=model/structure.md) § 2.3) — which is
one more reason the frames do not travel without it.

**What is particular to one frame** — its displacement, its weight in an
average — is the structure's `customized` section, one set of rows a frame
(the mode the whole set samples is among the structure's own rows) ([`model/structure.md`](?doc=model/structure.md) § 2.2d), never `info`. The rows are written by what makes
the frame set — the motion toolkit, a person's script, through
`Structure.set_customized(…, frame=i)` — and never in the browser, which
shows a frame set's rows read-only at the displayed frame. On the Molbuilder
tab, which holds one frame, a person may add, change or remove a row of the
structure or of that frame, saved with the pair ([`web/molview.md`](?doc=web/molview.md) § 8.4a).

---

## 6. What this file's metadata drives (pointer)

Storing the labels is one thing; *delivering* them correctly to
an engine's input script is the **boundary-condition contract**, which lives
with the engines: [`engines/overview.md`](?doc=engines/overview.md) § 3. Its
three stages: the labels are set where the structure is (the viewer writes
them into this file's one `regions` store); every deck delivers the held set
verbatim (the atoms its calculation holds → SIESTA's `Geometry.Constraints`,
PySCF's geomeTRIC `$freeze`; TranSIESTA's electrode labels → its electrode
blocks); and **labels are the user's** — molbuilder reads the labels it owns
(the two held labels, `frozen_atoms` and `frozen_for_spectrum`; a transport
calculation's partition) and no other, which ride along untouched and are
named by no preflight
([`science/validation.md`](?doc=science/validation.md) § 5).

**This file's payload, and a deck's ATOM-METADATA block of its shape, are built
and read through the structure module** ([`model/structure.md`](?doc=model/structure.md) § 0.1): built by `to_dict` and
`atom_metadata_record`; their atom count read by `structure.atom_count_in`,
which this codec's own check asks too.

**The labels are read through the structure module, never off this file's
dict**: a structure's `Structure.held_atoms(for_spectrum=…)`, and for code that
holds this file's payload — or a deck's ATOM-METADATA record, the same block —
rather than the structure, `structure.held_atoms_in(payload, for_spectrum=…)`,
the same read by the same rule
([`model/structure-annotations.md`](?doc=model/structure-annotations.md) § 2). No
reader outside the module looks into a payload's `regions` for a name.

**Sidecar consumers** (which code reads a `.molstruct.json`): its one read
door, `molstruct.load`, asked by the codec's read, `StructureCodec.load` —
through which prep (`rung.structure_for`), `molbuilder describe`, the CLI, the
load route and the parse registry's pair reader take a structure — and by
`atom_index.atom_index_map` (a pair's atom index map); the registry's
`molstruct-json` parser reads one alone. A deck's generator is handed the
structure prep read; the selection route reads no file; a progress log states
its held atoms in its own header.
