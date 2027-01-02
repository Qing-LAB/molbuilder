# The atom-index convention — how atoms are counted and ordered

**Role:** contract
**Domain:** model
**Module:** `molbuilder/engine_atom_index.py` (an index to an engine's number
and back) · `molbuilder/atom_permutation.py` (the order record, the atom index
map, the one bounds check) · `molbuilder/transport/sort.py` (the sorted copy) ·
`molbuilder/atom_index.py` (the one reader of a file's map, `molbuilder
atom-index`) · `lib/molview/_atom.js` (the display's number).
**Companions:** [`model/overview.md`](?doc=model/overview.md) (the model's
map) · [`model/structure.md`](?doc=model/structure.md) (the `Structure`
object; § 2.2e, the frame set) ·
[`model/structure-molstruct.md`](?doc=model/structure-molstruct.md) (the
sidecar that carries a pair's order record and map) ·
[`model/datafiles.md`](?doc=model/datafiles.md) (the data files' one writer,
which states the map) · [`execution/job-contracts.md`](?doc=execution/job-contracts.md)
§ 6.1b (a file written before a rule, read by key) ·
[`engines/transport.md`](?doc=engines/transport.md) and
[`engines/vibration.md`](?doc=engines/vibration.md) (the two kinds that run
a sorted copy).

**Owns:** how an atom and a frame are counted — an **index** from 0 in the
code, the files, the command line and every message (a frame in a message
excepted, its number from 1); a **number** from 1 on the UI's display; an
engine's input as its engine counts (§ 1); an
atom's identity and the only places its count is translated (§ 2); the sorted
copy an engine runs under one recorded permutation (§ 3); the remapped state —
the words, the invariants **I1–I9** and the one API across the user order and
an engine's (§ 4); and the atom index map every file that holds atoms states
of itself — its fields, the rules **F1–F7**, how it is made, written and read,
and what each file states (§ 5).

---

## 1. The index convention — the code's index everywhere, a number on the UI's display

Atoms and frames carry **two counts with a single explicit conversion
boundary**, the UI's display — a deliberate design, because arrays/JSON are
0-based by nature while scientists count atoms 1-based (SIESTA `.fdf`, PDB
serials, counting `.xyz` lines). Mixing them silently is the classic off-by-one
hazard, so each count has its own word: an **index** counts from 0, a
**number** from 1.

*(User, 2026-10-10: "anything CLI means direct programming, so we don't
reinterpret the meaning. only UI display would do so"; "we will give
notification to user to agree that indices start from 0 and could be
different from atom list in the UI".)*

| Layer | Count | Where |
|---|---|---|
| **Internal / machine** | **index, from 0** | Python `Structure` (`regions`/positions, frames), the `.molstruct.json` sidecar + the `.fdf`/`.py` ATOM-METADATA block, `/api/selection/*` rules (a typed range states where its numbers start, § 2), the JS selection store `atom.index`, all wiring |
| **The command line, the files, every message molbuilder writes** | **index, from 0 — said as one** | what a person types at the CLI (`molbuilder modify --delete 0,3`), which the command says counts from 0 and asks to be agreed before it acts (`jobset.ask.confirm`, `--yes`); every refusal, warning and printed line — *atom index 3 (Au)*, through `structure.atom_words`, the word *index* in each; a typed range quoted as typed (§ 2); a folder named for a frame (`f001` is the frame of index 1) — the code's own index, never reinterpreted. A frame in a message is the one exception: its number, from 1 (*Frames*, below) |
| **The UI's own display** | **number, from 1** | the atom list's `#` column, the viewer's atom labels, measurement chips, the "by atom number" filter, the frame bar's `1 / F`, a frame picker, the Customized heading's *Frame 2 of 3* |
| **Engine input, and a format's own numbers** | **engine-specific** | SIESTA `.fdf` (1-based — `elec-pos end` counting back from the last atom, −1), geomeTRIC `$freeze` (1-based), PySCF `mol.atom` (0-based), a PDB file's atom serials (1-based) |

**Frames — an index in code and files, a number wherever a person reads**
*(the user, 2026-10-10: "unify the frame index, we have one api on the
molview for frame and that should be the starting point and standard";
2026-11-05, of what a message says: "From 1 in messages")*. The API indexes
frames from 0, as MolView's does (`frame_at(0)`, `frame=0`,
`setCurrentFrame(0)`, a record's `frame`), and so do the files, **a folder
name included**: a transport point's frame level is `f001` for the frame of
index 1 ([`engines/transport.md`](?doc=engines/transport.md) § 2a.11,
`paths.frame_token`; a vibration's optical calls' too). What a person reads
counts from 1:

- **every message**, on the page and in the terminal alike — *frame 2 of 3*,
  through `structure.frame_words`, the one spelling of a frame in a message,
  which the travelling module `vibration` asks too (`structure` travels
  beside it);
- **the UI's own display** — the frame bar's `1 / F`, the Molbuilder tab's
  frame picker, the Customized heading's *Frame 2 of 3* — through MolView's
  `toDisplay` / `fromDisplay` ([`web/molview.md`](?doc=web/molview.md)
  § 11.5). Nothing else writes a `+ 1`; those two doors are the only ones.

A script's own index, refused, is said as the index it typed: *frame index 5
is outside*. What a frame set is, and the doors that make and read one:
[`model/structure.md`](?doc=model/structure.md) § 2.2e.

**Map or convert — two different changes, two words** *(the user,
2026-10-23: "use 'map' when we really mean 'order' of index, and use
'convert' when we mean starting index")*. An atom index can change in two
ways, and every function that changes one says which by its first word:

| word | what changes | what stays | functions |
|---|---|---|---|
| **map** | **which list** the atom is counted in — the user order (the structure the user built or cited) or the engine order (the sorted copy an engine runs, § 3) | where counting starts: both lists count from 0 | `map_to_user_index`, `map_to_engine_index`, `map_rows_to_user_order` — the atom index map's and the order record's (§ 5); `Structure.map_to_user_index`, `map_from_user_index` |
| **convert** | **where counting starts** — from 0, as the code and the files count, or as one engine's own input counts (SIESTA, geomeTRIC from 1) | the list | `convert_to_engine_numbering(i, engine)`, `convert_from_engine_numbering(n, engine)`, and per engine `siesta_numbering`, `siesta_numbering_from_end`, `geometric_numbering`, `pdb_numbering` (§ 2); in the browser, `toDisplay` / `fromDisplay` for the number from 1 a view shows |

They chain, never blend. The atom a person picked as the first S of the
molecule — user index 0 — written into a transport deck's `elec-pos` is first
**mapped** (its engine index in the sorted junction, say 36), then
**converted** (SIESTA's number, 37):
`siesta_numbering(atoms.map_to_engine_index([0])[0])`. A function that did
both in one step would hide which happened; none does.

## 2. Identity, carriage, and the only three translation points

**DEFINED** — the canonical identity is the **0-based index into `Structure`**
(`elements[i]` / `positions[i]`), fixed by the atom order in the source file
when parsed. Nothing invents an index; that order *is* the identity.

**CARRIED** — it travels 0-based and untranslated through the JS selection
store, `/api/selection/*` (a typed range is the one value sent as typed, with
where its numbers start: the table below), the
`.molstruct.json` sidecar, the ATOM-METADATA
block, and all metadata (`regions`/`annotations`). These indices
are valid only against the structure they were computed on — **pinned by
`geometry_hash`** ([`model/structure-molstruct.md`](?doc=model/structure-molstruct.md) § 3); a mismatch must refuse, not mis-apply.

**TRANSLATED** — atom numbers are translated only at three boundaries, each
with one API (table below): the display; the UI's input (in the browser, or on
the server for a typed range); and the engine, both ways — into its input and
back from its output. They are **NORMALISED** — reordered, not renumbered —
only in the sorted copy of § 3.

```mermaid
flowchart LR
    INT["internal<br/>0-based index into Structure"]
    DISP["display<br/>1-based (list, labels, filters)"]
    ENG["engine (in and out)<br/>SIESTA/geomeTRIC 1-based · PySCF 0-based"]
    INT -- "toDisplay(i) = i+1" --> DISP
    DISP -- "fromDisplay(i) = i−1" --> INT
    INT -- "convert_to_engine_numbering(i, engine)" --> ENG
    ENG -- "convert_from_engine_numbering(n, engine)" --> INT
```

The engine edge is **two-way**: `convert_to_engine_numbering` writes the atom number into
the input file, and `convert_from_engine_numbering` reads it back when engine *output*
references an atom by number (the return leg of the round-trip). When output is
order-preserved — SIESTA/PySCF emit coordinate and force blocks in `Structure`
order — the internal index is simply the row position and no number
translation is needed.

| Boundary | Direction | The single API |
|---|---|---|
| internal → display | 0 → 1-based | `toDisplay` (`lib/molview/_atom.js`) — the browser's, an atom's index and a frame's (§ 1, *Frames*); Python never converts: a message names the index itself |
| UI input → internal | 1 → 0-based | `fromDisplay` (same module); a range typed on the filter panel goes to the server as typed, its numbering stated (`first`), read by the one reader of such lists, `selection.parse_index_list`, every digit form read as one (`NFKC`), and made indices where `selection.ByIndexRange` is evaluated ([`web/molview.md`](?doc=web/molview.md) § 9.5), so a refusal quotes what was typed; the CLI takes the index as typed, said and agreed |
| internal → engine input | 0-based → engine convention | `engine_atom_index.py` — `convert_to_engine_numbering(i, engine)` (dispatch), or the FACT functions `siesta_numbering`/`geometric_numbering`/`pdb_numbering` (1-based), PySCF's 0-based list by the dispatch alone, and `siesta_numbering_from_end(i, n_atoms)` (SIESTA's count back from the last atom, −1, which `elec-pos end` takes; written, never read back) |
| engine output → internal | engine convention → 0-based | `engine_atom_index.py` — `convert_from_engine_numbering(n, engine)` (the inverse; return leg of the round-trip) |

`engine_atom_index.py` is the **sole** place a 0-based identity becomes an
engine atom number and back — **no other code applies a bare `i + 1` or
`n − 1`** (both directions route here; bound by `tests/test_engine_atom_index.py`,
including the round-trip identity `convert_from_engine_numbering(convert_to_engine_numbering(i, e), e) == i`).
It exposes the per-engine FACT functions **and** the engine-parametrized
`convert_to_engine_numbering` / `convert_from_engine_numbering` dispatch — **the engine always named, no default** (the user, 2026-10-23: a default of SIESTA made the dispatch read as SIESTA's own), backed by one base-offset
registry so a new engine defines both directions in a single line. The JS
`_atom.js` (`toDisplay`/`fromDisplay`) is the single
web-UI implementation — the one place a number is made from an index (a
typed range is not converted there: the table above). Python makes one, for a frame:
`structure.atom_words` is the one spelling of an atom in a message, the index as
it is, and `structure.frame_words` the one spelling of a frame, its number from 1.

**The load-bearing invariant.** Engine coordinate blocks emit atoms in internal
`Structure` order for every kind that does not sort, so engine atom
`siesta_numbering(i)` is the coordinate line for internal atom `i`. A kind
that must reorder — transport, for TranSIESTA's contiguous electrode ranges;
the SIESTA force-constant run, for a contiguous free range — emits the
**sorted copy** of § 3, and the same invariant holds on that copy, under its
recorded permutation. The display's number and an
input file's are both counted from 1, so `toDisplay(i)` is the number a deck
gives the same atom **where the deck lists the atoms as the view holds
them** — a calculation that sorts nothing, or a view of a sorted run's own
file. An editor and the transport report hold the user order (I8), so for a
sorted calculation the deck's number for the atom a view shows as *#1* is its
engine index + 1 — said in the view ([`web/results.md`](?doc=web/results.md) § 2.5) and answered by
`molbuilder atom-index` (§ 5, F5). Each engine's base and the round trip
are bound by `tests/test_engine_atom_index.py`.

## 3. Normalised — a sorted COPY under one recorded permutation *(user, 2026-09-23)*

Some engines need atoms in an order the source file does not have. TranSIESTA
identifies each electrode by a **contiguous** atom range; SIESTA's
force-constant run nudges atoms *A through B* and cannot take a scattered free
set. The identity does not bend to them. **The program sorts a COPY at prep,
records the permutation in both directions beside it, and maps every number
that comes back through the inverse before a person sees it.** From the
outside, atoms go in and come out in the user order; the sorted order is an
engine fact, like the 1-based numbering, and it never leaks.

The rules of the sorted copy:

- **One home per sort key.** The sort is a pure function,
  `(Structure) -> SortResult`, with one implementation per key over ONE
  machinery: `transport/sort.py` — `sort_by(struct, key)`, the keys named in
  `atom_permutation`:
  - `transport` — the categorical order;
  - `held-first` — held atoms first, free atoms last, each group in the user
    order among themselves; the free atoms by the record's module's one rule,
    `atom_permutation.free_atoms`, which the vibration's harmonic path asks
    too.

  Each key is mapped in `SORT_KEYS` to an order handed to the shared
  `apply_order`, which does the remap, the bijection check and the record:
  the sorted copy carries its order record, `atom_order` (§ 4; none when the
  sort moved nothing). A new need is a new key there, never a second machine.
- **Every index-carrying field moves with its atom** — `regions` (the two held
  labels among them), `annotations`, the identity columns, every per-atom
  array — through one map, checked to be a bijection before the copy is
  returned.
- **Recorded, both directions.** The sorted copy's own order record,
  `atom_order` (§ 4): `original_to_sorted`, `sorted_to_original` and the
  **`key`** that made the copy, of the type `atom_permutation.Permutation`
  (the record's own module — stdlib and numpy, so it travels). It is stated by
  what the copy is written into, and nowhere else: a deck's ATOM-METADATA
  block, which the run door reads (`runs.declared`) and the SIESTA vibration's
  run's result writer reads wherever it runs (`structure.order_record_in`, I5;
  [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8), and the
  transport composer's junction in its sidecar (I7). No file of its own.
- **Inverted at every return.** A per-atom result read from a sorted run — a
  force, a Mulliken charge, a projected DOS, an eigenchannel weight, a mode's
  eigenvector — passes through the record before it reaches any surface, and
  does so through `Permutation.map_rows_to_user_order` / `map_to_user_index`,
  never by hand. The SIESTA vibration's run's result writer is such a reader
  (`spectra/vibrational_analysis.py`, its modes through the one assembly
  `spectra/results.py::result_modes`, from the record's own module
  `atom_permutation`, which travels with the job's bundle): the free atoms'
  rows come out of `.FC` in the sorted order and are written in the user
  order. A transport calculation's data file states its atoms in the user
  order, the composed junction restored (`Structure.restored`), each atom's
  engine index beside it (§ 5); a selection's PDOS is asked in the user order
  and crossed by the junction's record.
- **The sorted copy is an engine artifact.** It lives in the calculation's
  record (the `junction.xyz` there is the *sorted* junction, its order record
  in its sidecar — the codec's one door for an engine's record, § 4) and in
  the decks. A surface that opens it shows it in the engine's order, marked by
  the order record it carries, or puts it back in the user order — the
  transport report draws its junction so, its selections named in the user
  order — never unmarked.
- **The person's interfaces speak the user order.** A displacement script for
  a calculation over a frame set receives frame 0, the set's reference, in the
  user order and writes the frames in the user order, as one multi-frame pair
  with that structure as frame 0
  ([`engines/transport.md`](?doc=engines/transport.md) § 2a.9;
  [`model/structure-molstruct.md`](?doc=model/structure-molstruct.md) § 5.1).
  Prep sorts the whole set once, every frame with it — every frame shares the
  set's labels — so one order record serves **every frame of the set**.
- **One copy, one permutation** — never composed: `sort_by` refuses a
  structure already in an engine's order, so an engine order is made only from
  the user order and there is one order record between them (§ 4, I4). Two
  records for one copy is how a return leg inverts the wrong one.

This reorder differs in kind from the three translations of § 2: those
are a base offset with no state; this is a per-structure reorder with a record.
`engine_atom_index.py` therefore does not hold it, and must not — its invariant
is that its two directions cannot disagree because they share one base.

## 4. The remapped state — the invariants, and the one API across them *(decided with the user 2026-10-14)*

> *"there is a mapping contract, all things will return to original index
> from input, no mapping is exposed at the output"*; *"as long as .xyz and
> .json always travel along with mapping explicit, there is no extra step
> needed"*; *"modify/molbuilder always save a fresh, consistent index without
> remapping state"*; *"state the invariable, and the api that translates
> different mapping state etc so all users are using that"* (the user,
> 2026-10-14).

### 4.1 Words, and the two sides

The project's other words are indexed in [`README.md`](?doc=README.md)
(*Words this repository uses in a specific way*), science terms in
[`science/overview.md`](?doc=science/overview.md) § 8; the words below are
this chapter's own.

**Words.** *An atom's index* is its count from 0, as everywhere in this
document (§ 1). **The order record** is what maps one order of a structure's
atoms onto another: the key that made it and both directions — the
structure's field **`atom_order`**, of the type `atom_permutation.Permutation`.
A structure is **remapped** when its atoms are in an engine's order, and
then it carries its order record; **the user order** is the order of the
structure the user built or cited. An atom's **user index** is its index in
the user order — an editor and the transport report number it *user index +
1* (§ 1, § 5 F5); its
**engine index**, its index in the order its engine ran: its deck's, the
order of the engine's own files. The two are equal unless a sorted copy was
made (§ 3) *(the words, the user, 2026-10-23: "make it explicit, like
user index or engine index")*.

**Two sides.** *The user side* is in the user order: every pair molbuilder writes for
you, a calculation's structure, a frame set, the editors (the Molbuilder tab,
`molbuilder modify`), and every result molbuilder computes for you — a
vibration's spectrum and the structure in it, a transport record's per-atom
content and its data file. *The engine side* is in the order an engine needs:
a deck, the engine's own files in a run (`.out`, `.XV`, `.DM`, `.FC`, SIESTA's
`<label>.xyz`), the files molbuilder writes in a run's own order (a
transmission point's digest, the trajectory log prep seeds, `runtime-info`'s
answer, a PySCF run's `_initial` and `_optimized` pairs — each says so,
§ 5), and an engine record — the transport calculation's composed
junction. **A structure derived from the user's** — an electrode cell built from
the junction — is a new structure with its own identity: not a reordering of
the user's atoms, so it carries no order record. **An engine's fact stated as the
engine's** — the force-constant range `FC.First … FC.Last` in a result's
`engine_metadata`, in the engine's numbering — is not an atom's identity, and
is named as the engine's wherever it is written.

```mermaid
flowchart LR
    subgraph USER["the user side — the user order, atom_order null (I1)"]
        U["every pair molbuilder writes for you · a calculation's structure<br/>a frame set · the editors · every result molbuilder computes for you"]
    end
    subgraph ENGINE["the engine side — an engine's order, its order record stated (I2)"]
        E["a deck — its ATOM-METADATA block holds the run's record (I5)<br/>the engine's own files in a run · the files molbuilder writes in a run's own order<br/>the transport calculation's composed junction"]
    end
    U -- "sort_by(structure, key) — the only way in, from the user order alone (I3, I4)" --> E
    E -- "a structure: Structure.restored() · the codec's read in_user_order · RunView.in_user_order" --> U
    E -- "a result's per-atom rows and atom indices: the order record's map_rows_to_user_order · map_to_user_index" --> U
```

### 4.2 The invariants — I1 to I9

| # | invariant |
|---|---|
| **I1** | **The user side is never remapped.** Everything listed above as the user side is in the user order, its `atom_order` null. The codec guarantees it for pairs: it refuses to write a remapped structure, except through its one door for an engine record (below). |
| **I2** | **Remapped ⇔ the order record is present.** A structure in an engine's order carries its `atom_order`, and nothing else states the state. The identity order is never recorded: a deck whose sort moved nothing states none. |
| **I3** | **Each translation happens in one place.** Into an engine's order: `sort_by` only. Back to the user order: `Structure.restored()` for a structure, and the order record's own methods for a computed result's per-atom rows and atom indices. Nothing maps an atom index by hand. |
| **I4** | **An engine order is made only from the user order.** `sort_by` refuses a remapped structure, so between an engine and the user there is one order record, never two composed. |
| **I5** | **A run's order record is its deck's.** The deck's ATOM-METADATA block states it, and the run door reads it there and nowhere else (`runs.declared`); the run's result writer reads it there too, wherever it runs (`structure.order_record_in`). One deck, one order record — every frame of a frame set, sorted by one key from the user order, carries the same one. |
| **I6** | **A restart file is in its reader's order, by construction.** A restart file holds the state of the run's own atoms (`.XV`, `.DM`, `.CG`, `.TSDE`, `.chk`), continued from the run before or gathered from another (a seed's density into the device); every deck of one calculation is written from its one structure, which its description pins (its fingerprint — a structure edited after it was described is refused at prep, [`engines/stages.md`](?doc=engines/stages.md) § 6.3), so the decks that write and read it list the atoms in one order. Nothing compares them *(user, 2026-10-14: a person who edits a calculation's structure between its stages breaks the agreement, and is refused, never accommodated)*. A file that describes another structure — a lead's `.TSHS`, its electrode cell — is that structure's own. |
| **I7** | **The pair travels whole.** A structure's order record lives in its `.json` beside its `.xyz`, read and written only by the codec, with its atoms. |
| **I8** | **An editor holds only the user order.** The load route answers a file as it is — a remapped pair, or an engine's own structure file in a reordered run, with its order record attached; an editor's open asks the route to restore (`restore: true`), and the answer says it did (`structure.restored`, info, naming the order in its words — *held atoms first*). The Molbuilder tab's load and append and `molbuilder modify` ask it — `modify`'s agreement says the atom indices count in the user order; a viewer does not — the Results tab shows the engine's order, marked — but the transport report, whose drawing its PDOS selections are named on in the user order, asks it too. |
| **I9** | **A deck written before this rule** — its ATOM-METADATA block stating no `atom_order`, for a kind that reorders (a SIESTA vibration's stage, a transport stage other than the electrode stages) — states no order record though it may be remapped. Known by what the deck states, never by the molbuilder that wrote it *(the user, 2026-10-15: "feature/format detection")*. Refused by a door that builds from its run, said by a door that shows it — below the table. |

**I9, door by door.** A block written since states `atom_order` for every
structure, null in the user order, and a deck with no block wrote no label,
so its sort had nothing to move (`runs.declared`). The run door says it, one
sentence (`runs.Declared.order_unstated`):

- **a door that builds from its run refuses it by name** (*… states no order
  record … prepare its group again — once launched, go back to the state saved
  before its group's first launch*) — `xv2xyz`, `molbuilder describe`,
  `molbuilder modify` and an editor's open (the load route's `restore: true`),
  since a calculation's structure and an editor hold only the user order (I1,
  I8); prep and the transport citation too, by `runs.steps_of` and the codec's
  read;
- **a door that shows it says so** — the Results tab's loads
  (`structure.order_unstated`, warn) and the bare file readers;
- **Save, Download and the hand-over from a viewer holding such a run write
  it as the engine listed it**, the viewer having said so: what the browser
  sends cannot tell, and the release says so *(user, 2026-10-14: "Write it,
  warned")*.

A transport calculation's composed junction states its order record, its
sidecar read by key at any version
([`model/structure-molstruct.md`](?doc=model/structure-molstruct.md) § 2); a
junction composed before 2.10.0:
[`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b.
**The gather takes a file an engine wrote, never a structure**: it asks
whether a run computed the same engine input
([`engines/transport.md`](?doc=engines/transport.md) § 6.1), not the order its
deck states, so a run whose deck states none is still taken.

### 4.3 The API — the only way across

| # | call | it crosses |
|---|---|---|
| 1 | `sort_by(structure, key) → SortResult` (`transport/sort.py`) | the user order → an engine's |
| 2 | `Structure.restored() → Structure` · `Structure.in_user_order(what)` · the codec's read `StructureCodec.load(…, in_user_order=True)` · `runs.RunView.in_user_order` | an engine's → the user order |
| 3 | the order record's `atom_order.map_to_user_index(atom indices)` · `atom_order.map_rows_to_user_order(rows, atom indices)` · `atom_order.map_to_engine_index(atom indices)`; the structure's `Structure.map_to_user_index(atom indices)` · `Structure.map_from_user_index(atom indices)`; for a run that may have recorded none, `atom_permutation.map_rows_to_user_order(record, rows, atom indices, n)` · `map_to_user_index(record, atom indices, n)` · `map_from_user_index(record, atom indices, n)` | a computed result's per-atom rows and atom indices, either way |
| 4 | `runs.view_of(run).structure(...)` · `.onto(struct)` | a run's own files → an engine-side structure |
| 5 | `runs.steps_of(run, output) → RunSteps` | a run's geometry → the user order |
| 6 | `StructureCodec.write` · `files` · `source_files` | a structure → a pair |
| 7 | `metadata_to_dict` / `apply_metadata_dict`, split once | serialisation |

Each call's rule, and its callers — nobody else calls it:

1. **`sort_by`** makes the sorted copy alone; what a junction says of itself
   is `sort.junction_notes`. Called by prep (a SIESTA vibration's decks) and
   the transport composer, each by the key its decks are written by — **the
   pair's record**, its `atom_order` (`kind_table.atom_order(calculation,
   engine, stage)`, none on a deck of a structure of its own), which the run
   door asks too, to know which runs' decks may be remapped (I9). Its
   `.structure` carries `atom_order` (none for the identity); it refuses a
   remapped input (I4). What a structure in an order carries is
   `Permutation.recorded` — the record, or none for the identity (I2). The
   keys are named once, in `atom_permutation` (it travels beside a job, so the
   run's result writer can check a key).
2. **Back to the user order.** `restored()` moves every per-atom field and
   every frame's atoms through `atom_order` and clears the field; `info` and
   the `customized` rows are untouched (the relaxation record's fingerprint
   sorts its lines, so it survives); a structure in the user order comes back
   unchanged. `in_user_order(what)` is that restore with the sentence a door
   says of it (*… held atoms first …*). Every door that crosses back asks one
   of the four: a file read by an editor or a builder through the codec's
   read, which restores, says so to a door that tells a person
   (`structure.restored`, in `said_out`) and refuses a run whose order nothing
   states; a run's own file through its view's `in_user_order`, which refuses
   that run too (`Declared.require_order`, I9) — `runs.steps_of`, the codec,
   `xv2xyz --from-run`; a structure the browser sent, through
   `web/blueprints/_shared.for_writing` (the save, the export, the hand-over).
   The callers: the load route asked by an editor, the save and export routes,
   the hand-over and `molbuilder describe`, `xv2xyz --from-run`,
   `modify.append_structure` (it restores the addition first, and says so),
   prep and the transport citation building from a run, the transport data
   file (its atom axis), the transport report's drawing (its load asks
   `restore: true`).
3. **The maps** — the record's own method, or the user order where it is
   none, never an identity record built by hand — translate between a
   structure's own index and the user index, either way; the engine's index is
   the atom index map's (§ 5), which knows whether a structure was given to an
   engine (F2). The callers: a SIESTA vibration's run's result writer
   (eigenvectors, positions, masses — through `map_rows_to_user_order`,
   wherever it runs; its equilibrium
   structure built in the deck's order and `restored()` there, the run door not
   travelling — [`engines/vibration.md`](?doc=engines/vibration.md) § 6.10,
   *The structure, whole*); the transport report's PDOS selections, named in
   the user order (in through `Structure.map_from_user_index`, the record's
   `map_to_engine_index`; back through `map_to_user_index` —
   `transport.record.selection_pdos`); and a structure that may be remapped,
   which names its atoms in the user order through `map_to_user_index` — the
   record's own, or the indices as they stand in the user order — asked by a
   refusal naming atoms and by the leads' *unmoved* gate, which compares the
   sorted junction with its start held in the user order.
   `Structure.atoms_named` gives the words every message names atoms in
   (`atom_words`, with each element), so a deck's sorted copy names the atom
   the person knows.
4. **`runs.view_of`** is the only builder of a structure from engine files —
   `structure` from a parse's arrays, `onto` for a structure the codec read
   from an engine's own file — and attaches the run's `atom_order` from its
   deck. Its callers then cross with `restored()`, or show it marked.
5. **`runs.steps_of`** is the one read of a door that **builds** from a run:
   `output` parsed by the registry, its first and last geometry steps through
   `view_of` (its labels, its box, its `info` — the deck's `calculation`, the
   record history it starts with, the output's `relaxation`), each
   `restored()`, with the lattice. It refuses an output with no geometry
   (`RunStepsError`) and a run whose order nothing states (`OrderUnstated`,
   I9). Asked by the force-constant prep (`relax`'s coordinates and cell) and
   the transport citation (the relaxed junction and where it started).
6. **The codec's writes** are every writer of a pair; they **refuse a
   remapped structure**, naming `restored()` — **except
   `write(…, engine_record=True)`**, the one door for an engine's record,
   called by the transport composer alone.
7. **The metadata split.** The sidecar carries every metadata field; a deck
   carries the box in its ENGINE-OFFSET block and every other metadata field,
   `atom_order` among them, in its ATOM-METADATA block — the split, the one
   predicate and the one reader are
   [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 3.4's.
   The browser folds the keys it shows or edits into shapes of its own, one
   list naming them, and carries every other metadata key as one object it
   does not open ([`model/structure.md`](?doc=model/structure.md) § 2.2).

### 4.4 Refused by name, and forbidden in the code

**Refused by name**: a bare `xv2xyz` of an `.XV` a reordered run of ours holds
— it names `--from-run`; an edit that adds or removes atoms, and `take`, on a
remapped structure — they name `restored()`, one sentence, as a frame set's
refusal is ([`model/structure.md`](?doc=model/structure.md) § 2.2e);
`Structure.concat` of a remapped input (`append_structure` restores the
addition first, and says so). So an order record never outlives the atoms it
describes. An editor never meets one: it opens a remapped file restored (I8).

**Forbidden in molbuilder's code, and checked in review**: `take` called with
an order put together by hand; an order record's lists read by hand — or an
order record built by hand, the identity standing for none; a parser class
imported to build a run's structure. **An atom
index outside the structure is refused by name, never wrapped**, by the one
bounds check (`atom_permutation.checked_indices`), every index outside named
at once: the map doors, a label's and a channel's atoms, the edit operations
that read the atoms they name and their routes, a selection by click, and the
command line's indices. `-1` is no atom. A deletion ignores an index that
names no atom, so a selection gone stale deletes nothing it should not; a
selection by index range says its own range. A
person's script uses the same API — the atom index map (§ 5), from
`molbuilder.postprocess`.

## 5. Every file says which index its atoms are listed by — the atom index map *(decided with the user 2026-10-23)*

> *"we need to be able to differentiate or actually detect it explicitly"*;
> *"we always include a mapping metadata … you can blindly apply that and
> guarantee you have the correct outcome"*; *"starting from 1 is really for
> convenience in the view window … start from 0 is natural for Python. So
> that could be explicit"*; *"the input data to feed into the read or write
> always have this information with it"*; *"make it explicit, like user index
> or engine index"*; *"an API that shows how they relate … translate to user
> index and translate to engine index"*; *"this has to be part of the module
> … that the user would be able to import and use as a unified layer for
> post-processing"* (the user, 2026-10-23).

§ 4 says where each order lives and which API crosses between them. This
section makes **every file say it of itself**, so a file read alone — in a
notebook, by sisl or xarray, a year later — is never read in the wrong order.

### 5.1 The fields

**The fields** — one set, in every file molbuilder writes that holds atoms
(positions, a per-atom row — a mass, an eigenvector, a DOS column, a charge
— an atom index or a list of them):

| field | value | read it as |
|---|---|---|
| `atoms_listed_by` | `user_index` · `engine_index` · `not_stated` | *this file's atoms are listed by …*: row i of its atom axis is the atom of that index i |
| `atom_index_base` | `0` | every atom index in the file counts from 0 |
| `user_atom_index` | one per atom of the file | that atom's user index |
| `engine_atom_index` | one per atom of the file | that atom's engine index |
| `atom_index_why` | one sentence, **where a column is not written** | why that column is not known — *a structure of its own (the electrode cell)*, *no run of ours holds this file*, or F4's warning — so the reader says it (F1) |

For example, a transmission point's digest: `atoms_listed_by` `engine_index`,
`atom_index_base` `0`, `user_atom_index` `[12, 13, …]`, `engine_atom_index`
`[0, 1, …]` — its atom 0 is user atom 12, which the user's structure numbers
13. **The atom axis** is the file's full list of atoms; a subset — the free
atoms, the device's atoms, the atom each orbital is on — is a variable whose
values are atom indices, counting by the file's map. In a file of groups the
map sits on the group that holds the atom axis (a vibration result's
`/structure`), and every index-valued variable of the file counts by it.

### 5.2 The rule — F1 to F7

| # | rule |
|---|---|
| **F1** | **Every file molbuilder writes that holds atoms states the fields inside itself — each column wherever it is known, the identity included.** The column the file is listed by is 0, 1, 2 …, and where the engine ran the user order the two columns are equal: **each is written all the same**, so the reading has no exception — *atom i of this file is user atom `user_atom_index[i]` and engine atom `engine_atom_index[i]`*. A column not known is **not written, and the reader says why** — the file states the reason as `atom_index_why`, never guessed. *(§ 4's I2 — the identity order is never recorded — is the order record a structure carries; the fields a file states are written whole.)* |
| **F2** | **Which columns are known is the writer's door's fact, never the order record's.** A structure carries no record both when it was never given to an engine and when its sort moved nothing, so the record cannot tell them apart; the door that writes the file can: |

| written by | listed by | columns |
|---|---|---|
| a door that saves **the user's structure** — Save, a hand-over, a frame set, `molbuilder modify`, `xv2xyz --from-run` | user index | `user_atom_index` alone: one structure may be given to several calculations, each sorting it its own way (a relaxation runs it as listed, a transport calculation by TranSIESTA's blocks, a vibration held atoms first), so its engine order is each calculation's, stated by that calculation's files |
| **a run's own files** molbuilder writes — its deck, the digest, the trajectory log prep seeds, a PySCF run's `_initial` and `_optimized` pairs, `runtime-info`'s answer | engine index | both, from the run's deck's order record (I5); equal where the deck is in the user order |
| **a calculation's composed junction** — the codec's one door for an engine's record | engine index | both, from its order record; equal where the sort moved nothing |
| **a result for the user** — `<label>.transport.nc` and its CSV, the vibration result's two files | user index | both — the engine's from the record the calculation ran on (the composed junction's; the stages' deck's) |
| **a run of a structure of its own** — an electrode cell, built from the junction, not a reordering of the user's atoms (§ 4) | engine index | `engine_atom_index` alone, said *a structure of its own (the electrode cell)* |

| # | rule |
|---|---|
| **F3** | **A file that states nothing is answered by what knows it — never by a blanket guess.** *Which index a file molbuilder writes is listed by* is a column of its catalogue row (`runfiles.WRITTEN`), so a file written before this rule is read by its row: one listed by engine index (a digest, a seeded trajectory log) from its run's map. A vibration result and its data file state their map; a result written before it — before 2.32.0 — is read as listed by user index, its engine index its stages' deck's (the result's own map where no run of ours answers, said so), and only its data file before 2.72.3 is below that file's version floor ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b). **An engine's own file** (`.out`, `.XV`, `.MD.nc`, `.FC`, `.ORB_INDX`, `.TBT.nc` …) is answered by its run's deck (I5) — a deck written before the order was recorded refused by name (I9). **A point's `shared/` folder** is the point's it is read with: the finished point it shares with ran the same structure ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 8), listed by the same engine order; a polarized point's two data files and their digests (`.TBT_UP`, `.TBT_DN`) each by the same run. **A file no run of ours holds** — a TBtrans data file brought from elsewhere, `runtime-info` on such a file — has no deck: `engine_index`, no user column, said so. |
| **F4** | **A structure file that states nothing is read as listed by user index — warned where it may not be.** Every pair saved from sidecar version 15 (2026-10-23) states its map, from which its fields are made, no warning unless its map states `not_stated` (below); one saved before states none, and is read from its order record where it states one (`atom_order`: listed by engine index, the record's order), else as listed by user index — every pair saved for a person was — said ([`model/structure-molstruct.md`](?doc=model/structure-molstruct.md) § 2). A plain `.xyz` no run of ours holds and no sidecar describes is the user's own file — its order is the user order by definition — no warning. **And nothing molbuilder writes from now on claims what it does not know**: a structure loaded from a run whose deck states no order (I9) is marked so by the load route — `order_unstated`, **a field of the view** (`structure._VIEW_FIELDS`, the split named once): it rides to the browser among the metadata the browser carries back unopened, and **a file states it only as its map** — the sidecar and the deck never carry it as a field — so a pair saved, downloaded or handed over from it states `atoms_listed_by` `not_stated`, its `atom_index_why` saying so, read as listed by user index with a warning — a read notice of its own, `structure.order_not_stated`, which informs and refuses nothing (*… states its atom order is not known — … If that is the order you built it in, saving it again on the Molbuilder tab records it; a calculation described from it is then described again from the saved pair.*). A read of such a pair for a person sets the mark false — the pair is read as listed by user index, warned, and saved again it records the user index. **A copy molbuilder makes of a pair for a calculation**, with no save of the person's in between — the source pair `molbuilder describe` reads and the description's one writer copies (`describe.write_description`) — reads it marked (`StructureCodec.load(…, a_copy=True)`), so the copy states `not_stated` as its source does. Prep takes it as the user order of the calculation it is described for, the warning said. |
| **F5** | **Counting is stated, never assumed.** `atom_index_base` is `0` in every file molbuilder writes in its own formats (§ 1: an index counts from 0 — Python, sisl and xarray use it as it stands). **A deck and an engine's input file count as their engine does** — a `.fdf`'s constraints, `FC.First`/`FC.Last` and `elec-pos`, geomeTRIC's constraints file — through § 2's one door, and molbuilder names an engine's numbering where it states one (`fc_range_engine_1based`; the force-constant facts' `numbering`; a run's `runtime_info.transiesta.atom_numbers` beside TranSIESTA's echoed electrode ranges, kept as it printed them). A number from 1 is the UI display's alone, and it is index + 1 **of the structure the view holds**: an editor and the transport report hold the user order, a viewer of a sorted run's own file the engine order, said by its order line (I8). |
| **F6** | **The statement travels with the data** — the writers take it with the atoms and never compose it; one reader answers it (below). |
| **F7** | **A reader holding two statements compares them.** The DOS by region and a selection's PDOS check the digest's map against the composed junction's order record — the identity where it carries none — and refuse by name when they differ: a file against its own calculation's record, never a guess. |

### 5.3 The atom index map — made, written, read

**The atom index map** — `AtomIndexMap` (`atom_permutation`, the order
record's own module, so it travels beside a job): the fields above, for the
atoms a file's data is over. **It is made only from where the atoms came
from**, by the door that knows which columns are known (F2):

| made by | for |
|---|---|
| `AtomIndexMap.of_user_structure(n_atoms)` | the user's structure — the user column alone |
| `AtomIndexMap.of_engine_record(record, n_atoms)` | a run's files and a calculation's composed junction — both columns, from the order record (the identity where it is none); `.as_listed_by_user()` the same atoms listed by user index, for a result written for the user |
| `AtomIndexMap.of_own_structure(n_atoms, said)` | the engine column alone, `said` why there is no user column: a run of a structure of its own (an electrode cell), a file no run of ours holds, and a run's file written where its run states no order (I9) or no atom count |
| `AtomIndexMap.assumed_user(n_atoms, said)` | a structure file that states no order (F4) — listed `not_stated`, read as by user index, `said` the warning |
| `AtomIndexMap.from_dict(block, n_atoms=…)` — a NetCDF group's through `ncdata.read_atom_index_map` | what a file molbuilder wrote states, **checked as it is read**: each column a permutation of `0 … n−1` over the file's atom count, the column it is listed by the identity, `atom_index_base` `0` |

**Writing takes the map with the data** (F6):

- **NetCDF** — `ncdata.write_group`, every data file's one writer: an atom
  axis is given **as its map, not a count** (`dims={"atom": atoms, …}`);
  the writer states the fields from it — `atoms_listed_by` and
  `atom_index_base` as the group's attributes, `user_atom_index` and
  `engine_atom_index` as variables on that axis, each where it is known —
  and **refuses** an atom axis given as a bare number, and a map whose atom
  count is not the axis's. A variable whose *values* are atom indices
  (`free_atom`, a digest's `device_orbital_atom` and `device_atom`) is marked
  in the variable record (`Var(…, atom_index=True)`): its values count by the
  file's map, and the reader translates them with it.
- **JSON** — a record that holds atoms (a vibration result, `runtime-info`'s
  and `watch parse`'s answers) carries the map's own block,
  `AtomIndexMap.to_dict()` → the fields under `atom_index_map` (the key
  named once, `atom_permutation.MAP_KEY`), and reads it back through
  `AtomIndexMap.from_dict`; a structure's sidecar carries it as an envelope
  key, written by the codec from the door that writes it, read back with the
  pair and checked against its `atom_order` ([`model/structure-molstruct.md`](?doc=model/structure-molstruct.md) § 1).
- **A text log** (the trajectory log a run writes) — the block as its header
  line (`# atom_index_map: {…}`), from the map, read back through the same
  reader — the format's one reader of the line
  (`molwatch_grammar.parse_atom_index_map_line`), in the log's one read
  (`molwatch_reader.read_log`, [`model/parse.md`](?doc=model/parse.md) § 4a),
  which the trajectory read and the atom index door both read it through: a
  stated map that does not read is refused, never taken as a log that states
  none — and geomeTRIC's trajectory beside such a log reads as itself alone
  ([`model/parse.md`](?doc=model/parse.md) § 5a, rule 2).
- **A deck** states it in the engine's own input: **every deck writes its
  ATOM-METADATA block** — its atom count (`n_atoms_total`) and its order
  record, `null` in the user order (I5) — the source every map of its run is
  made from; it carries no `atom_index_map` of its own *(the user,
  2026-10-23: "every deck writes its block" — a PySCF deck of a structure
  with no labels had stated no atom count, and its run's files no map)*.
- **CSV** — a data file's tables state it where a table reader looks: the
  two columns in the atom axis's own table (`atom.csv`), `atoms_listed_by`
  and `atom_index_base` in `README.txt`. `atom_index_map` answers the data
  file, not its tables.

**Reading gives the map back with the data**, and **mapping is the map's**
— *map* for which list the atoms are in, *convert* only for where counting
starts (§ 2; the user, 2026-10-23) — each on the order record's own
methods (I3), and **every one refuses an index that is not one of the
file's atoms**, by name — never wrapped, never passed through
(`atom_permutation.checked_indices`):

| call | translates |
|---|---|
| `atoms.map_to_engine_index(user_indices)` | user indices → engine indices — to ask sisl about `.TBT.nc`; refused where the engine column is not known, naming the run's map |
| `atoms.map_to_user_index(engine_indices)` | engine indices → user indices — to name what an engine's file says; refused where the user column is not known (a structure of its own, a file from elsewhere) |
| `atoms.map_rows_to_user_order(rows, axis=)` | per-atom rows **listed as this map lists its atoms**, reordered along their atom axis: the first unless said, and said for more than two dimensions (`axis=1` for `(step, atom, xyz)`), an axis that does not hold the map's atoms refused; the answer comes back with the map it is now listed by. The map to use is the map of the file the rows came from: a map listed by user index leaves its rows as they are |
| `atoms.table()` | every atom: its user index and its engine index, each counted from 0 — the correspondence whole; the number a view shows is the browser's (§ 2), never made here *(the user, 2026-10-23: "drop the column")* |

### 5.4 Reading a run's own file, and the one reader of any file's map

**A reading of a run's own file says whose order it hands back** *(the user,
2026-11-05: "assure the correct index etc conventions will not cause user to get
the wrong data")*. A file an engine wrote lists its atoms by engine index, and
that stays what it is: row 0 of a transport run's `.XV` is engine atom 0, your
atom 13. Two doors of the post-processing layer
([`model/parse.md`](?doc=model/parse.md) § 3) keep a person from taking one for
the other:

| door | answers |
|---|---|
| `postprocess.parse(path)` | the file as it stands, in **its own order**, the map on the answer: `result.atom_index_map`, on a reading of a structure or of a run's steps; each `Structure` on it carries the order record of the pair or run that holds the file, so its `map_to_user_index` and `restored` answer for your atoms |
| `postprocess.read_steps(path)` | the steps a run finished — geometry, forces, energy, held atoms — **in the user order**, by the one crossing (§ 4, I3); the first and last geometry as `Structure`s with the run's labels and box. A run that has finished none, a file it does not write its steps into, a result that holds none, are refused by name |

`read_xv(path)` is the file alone, in the engine's order, its docstring saying
so. The registry's own `parse` (`molbuilder.parse`) stays below the run door and
knows no run: it states a map only where a file states one of itself (a progress
log's header), or where the atom index hands one to a parser that keeps its
reading (`atom_index.parsed`) — the TBtrans reader, whose kept reading is
the digest (`<label>.TBT.digest.nc`, [`model/parse.md`](?doc=model/parse.md) § 5e).

**One reader for a person's script and molbuilder alike —
`atom_index_map(path)`**, on the run door's floor, since it reads a run's
deck: a file molbuilder wrote (its own fields, F3 for an older one), a
structure pair (its sidecar, F4), a deck (its own ATOM-METADATA block — in a
run, beside it in a stage folder, or the cited deck at a transport
calculation's root, a relaxation's deck, whose order a relaxation's sort
rule judges), an engine's file or a run folder (its run's deck — **the
file's own run**). **A file that describes another structure** — a
lead's `.TSHS` or `.TSDE` gathered into a device or transmission run — is
that structure's own (I6): refused by name, naming the electrode run that
answers it; an electrode stage's own files are its run's, answered by its
deck. **A file of a run of points' own folder**, its run rather than a
point — which holds its records alone, every input each point's own — is
refused naming the points. **A folder that is no run** — a calculation, a stage, a run
of points' root — is refused by name, naming the run folders it holds, their maps
differing (the electrode stages and the device); a point's `shared/` is the
point's. Each answer carries `stated_by`, the file
that states it — the sidecar for a pair, the deck for a run — and `said`,
one sentence a page or a line says — F4's warning, why a column is not
known, and for **an engine's input** (a deck, geomeTRIC's constraints file)
that its own text counts its atoms as its engine does, from 1 (F5). **A notebook imports it from one
place with every reader of a file** — the post-processing layer
([`model/parse.md`](?doc=model/parse.md) § 3, *One layer*); a notebook's kernel
imports the molbuilder its server runs ([`web/jupyter.md`](?doc=web/jupyter.md)
§ 7). **And to see it**: `molbuilder atom-index <file or run folder>` prints
`atoms.table()`, where it came from said first, and that its indices count
from 0 while a view numbers an atom index + 1; `--to-engine 0,5` or
`--to-user 0,5` prints those indices translated. Nothing is written.

### 5.5 The files, and what each states

**The files, and what each states** — the catalogue's column (F3), as F2
gives it:

| file | listed by | columns |
|---|---|---|
| a pair the user saves, a frame set, a structure handed over, `modify`'s and `xv2xyz --from-run`'s pairs | user index | user |
| a calculation's composed `junction.xyz` + its sidecar | engine index | both — and the `.xyz`'s comment line says it in words after the title (*atoms listed by engine index (TranSIESTA's order); each atom's user index is in junction.molstruct.json*), for a tool that reads the `.xyz` alone; read back, the title is the line without it (`workingcopy_structure._engine_record_comment`), so a structure restored from the junction never carries it into a file in the user order |
| a deck, the cited deck copied to a transport calculation's root (`junction.cited.fdf`) | engine index | both, from its ATOM-METADATA block's order record (I5) — the engine column alone for an electrode stage's; its own text counts as its engine does (F5) |
| a PySCF run's `_initial` and `_optimized` pairs | engine index | both, equal (PySCF sorts nothing), stated by each pair's sidecar — the catalogue's `_initial.xyz`, `_initial.molstruct.json` and `_optimized.molstruct.json` rows (`_optimized.xyz` is the restart file its sidecar is written beside) |
| `<label>.transport.nc` and its CSV export | user index | both — so a script asks sisl with `engine_atom_index` straight from this file |
| `<label>.spectra.json` · `<label>.spectra.nc` | user index | both — the stages' deck's order (held atoms first for SIESTA's; PySCF's, the user order) |
| `<label>.TBT.digest.nc`, `.TBT_UP` / `.TBT_DN` (`.{tbt}.digest.nc`) | engine index | both, from its run's deck — a `shared/` one, the point's it is read with; one no run of ours holds, engine alone (F3) |
| the trajectory log a run writes · `runtime-info`'s and `watch parse`'s answers | engine index | both, from its run's deck — engine alone for a file no run of ours holds |
| an electrode stage's files | engine index | engine alone — a structure of its own |
| a lead's `.TSHS` / `.TSDE` gathered into a device or transmission run | — | the electrode cell's own (I6): refused, naming the electrode run that answers it |
| an engine's own file — a run's `.XV` through `read_xv` among them, which says so | engine index | its run's deck (F3) |
| geomeTRIC's constraints file | engine index | its run's deck — an engine's input, its own text counting from 1 as geomeTRIC counts (F5), said |

### 5.6 A folder written before this rule

**A folder written before this rule** is read file by file — each by F3
and F4, and by key ([`execution/job-contracts.md`](?doc=execution/job-contracts.md)
§ 6.1b) — save a deck that states no atom record at all, whose atom count is
refused by name rather than read off an engine's keywords; a transport data
file written before 2.10.0, its atoms in the engine's order and the file not
saying so, is below the data files' version floor and composed again by `summarize
task` and the export. **An older digest is out of date** and read again from
its `.TBT.nc`, on the person's word or by `summarize task`
([`model/parse.md`](?doc=model/parse.md) § 5e).
