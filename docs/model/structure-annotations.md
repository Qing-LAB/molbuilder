# Atom annotations — the per-atom channel model + region labels

**Role:** contract
**Domain:** model
**Sub-document of:** [`structure.md`](?doc=model/structure.md) (its master — `annotations`,
`regions` is the `Structure` field; the reserved labels `frozen_atoms` and
`frozen_for_spectrum` are labels in it, their meaning one rule, `held_atoms`). **Companions:**
`structure-molstruct.md` (the `.molstruct.json` envelope these persist in),
`engines/siesta.md` + `engines/transport.md` (the engine input the channels
are *translated* into — see § 4; the transport electrode-partition physics +
references live in `engines/transport.md`).

Per-atom metadata (which atoms are a region, which are frozen, per-atom charge/
spin/…) is carried by **one extensible annotations layer** on top of the
`Structure` columns. This doc is the contract for that model — the channel
kinds, how they persist, how they become engine input, the region-label
vocabulary, and the JS mirror.

---

## 1. The problem it solves

Without one model, every new per-atom concept means touching four places
separately — `Structure`, the sidecar, the JS store, and the fdf emitter — each
with a hard-coded field. The annotations layer makes all four speak **one
extensible model**, so richer per-atom information flows to every consumer
(fdf, future setup scripts) without schema churn, and the selector can filter
on *any* of it.

---

## 2. The channel model

`Structure` keeps its typed columns (`elements`, `positions`, `atom_names`,
`residue_ids`, `residue_names`, `chain_ids`). On top sits a set of named
**channels**, each a per-atom metadata stream. Three **kinds** cover current
and foreseeable needs:

| Kind | Shape | Meaning | Examples |
|---|---|---|---|
| `tag` | name → set of atom indices (an atom may be in many) | named region membership | `L-electrode`, `device`, `bridge` |
| `flag` | name → boolean per atom (a subset) | a yes/no property | *(none — a label already expresses "this atom is X"; kept for a case a `tag` cannot serve)* |
| `value` | name → scalar per atom (sparse map idx→value) | a per-atom number/enum | `charge`, `spin`, `basis_override`, `constraint` |

Each channel carries light presentation + emit hints:
`{ kind, data, color?, fdf?: <emit-strategy id> }` (`fdf` drives engine
translation, § 4).

**Built-ins:** every label is a `tag` channel, channel name = the label.
`Structure.regions` IS the label store, and the **reserved** labels are in it
with everything else — `frozen_atoms` is a label, not a kind of its own.

**A reserved label is an ordinary label** (`web/molview.md` § 6.6: a reserved
meaning costs a name, and nothing else). It is read and written through the label
store's doors like every label (§ 3), its name spelled once, in its constant —
`structure.FROZEN_LABEL` — so no caller spells it, and **what it means is one
rule, the atoms a calculation holds**: `Structure.held_atoms(for_spectrum=…)`,
`frozen_atoms`' atoms, and with `for_spectrum` — a vibration's, its kind's
`holds_for_spectrum` in the kind table — `frozen_for_spectrum`'s too, ascending,
an atom in both counted once. Every door that holds atoms asks it, handing it the
kind's fact: both engines' decks, the progress log seeded before the run, the run
script's banner, the checks before the run, the finish, the result, the data
files.

**A second reserved label, held by the vibration alone: `frozen_for_spectrum`**
*(the user, 2026-12-09: "if we have vibration to honor both frozen_atoms and a
special label for any additional constrain of fixed atoms, all the information
is reserved throughout the process")*. It marks the atoms a vibration holds
**beyond** `frozen_atoms` — the electrode's top layers left out of a partial
Hessian ([`engines/vibration.md`](?doc=engines/vibration.md) § 2.3a) — so one
structure, labelled once, serves the relaxation, the vibration and the
transport. **Every other calculation holds `frozen_atoms` alone** — a relaxation
holds its set; a transport calculation, relaxing nothing, asks its leads held
by it ([`engines/overview.md`](?doc=engines/overview.md) § 3); neither sees
`frozen_for_spectrum`. Its name is spelled once
(`structure.FROZEN_FOR_SPECTRUM_LABEL`), in the structure model with
`frozen_atoms`' — not in the kind table — because the vibration's finish reads
it beside the job, where the table is not.

> One store means one validator, one remap on every atom-count change, one key
> in the saved file, and one answer on every route.

```mermaid
classDiagram
    class Structure {
        elements / positions / atom_names / ...
        regions : dict[str, list[int]]   ← THE label store (tag channels)
        label(name) / labels()  ← the store's reads, copies
        set_label(name, indices)  ← the store's one writer
        held_atoms(for_spectrum)  ← the reserved labels' meaning: the atoms held
        annotations : dict[str, AtomChannel]
        channels() dict[str, AtomChannel]
        get_channel(name) AtomChannel
        set_channel(name, AtomChannel)
        atom_annotations(i) dict
    }
    class AtomChannel {
        kind : "tag" | "flag" | "value"
        data
        color?  fdf?
    }
    Structure "1" o-- "many" AtomChannel : channels()
```

### 2.1 Index stability — channels remap on structure edits (load-bearing)

Channels are **keyed by atom index**, so any structure mutation (add/delete
atom) MUST remap every channel or metadata silently corrupts. A deletion and a
reorder carry the remap in one place, `Structure._of_atoms` (`Structure.without`,
`Structure.take`): the labels in ONE pass over the label store against the
surviving atoms — reserved labels remap by the same rule because they are in
it — and the extensible channels via `remap_annotations` — drop indices that
vanished, translate the rest; a label or a channel left with no atom goes;
`value` channels remap their key set.
This is a correctness requirement, not an add-on.

---

## 3. Backend surface (Python)

**The channel API** (`structure.py`, shipped):

```python
struct.annotations                       # {name: AtomChannel} — extensible extras
struct.channels() -> {name: AtomChannel} # unified: every label (tag) + extras
struct.get_channel(name) -> AtomChannel | None
struct.atom_annotations(i) -> dict       # everything on atom i (for the UI / filter)
struct.set_channel(name, AtomChannel(...))  # set an EXTENSIBLE channel; a name a
                                            # label already has -> rejected
struct.label(name)                          # THE read of a label: its atoms,
                                            # ascending, a copy; [] when none
struct.labels()                             # every label with its atoms, a copy
struct.set_label(name, indices)             # THE one writer of a label, in place:
                                            # read by the store's label reader;
                                            # empty removes it
struct.relabelled({old: new, ...})          # a copy, labels renamed at once
struct.labels_apart_from(taken)             # the merge's rule: (copy, renames)
struct.labels_only(names)                   # a copy carrying only those labels
struct.held_atoms(for_spectrum=...)         # the reserved labels' meaning: the
                                            # atoms a calculation holds,
                                            # ascending (read only)
struct.held_labels_words()                  # each held label's share in words:
                                            # "1 frozen_atoms, 2 frozen_for_spectrum"
Structure(..., regions={...})               # a whole store handed in at
                                            # construction, read by the one reader
labels_in(record)                           # a metadata dict's labels -- a
held_atoms_in(record, for_spectrum=...)     # sidecar payload, a deck's record
```

**The label store's doors are the only way to a label.** Outside the structure
module a label is read with `label`/`labels`, handed in whole at construction
(`Structure(..., regions=…)`, every list read by the store's one label reader,
as `replace(regions=…)` is), written with `set_label` (its one
writer: any list of indices, read as every label's are, a refused write changing
nothing, an empty one removing the label so "carries no label" and "carries an
empty label" cannot both exist), renamed with `relabelled` (a swap is two),
kept apart for a merge with `labels_apart_from` (a name the other structure
carries numbered after its `#` mark, the held labels kept as spelled), and cut
to a calculation's own with `labels_only`; a metadata dict — a sidecar's
payload, a deck's ATOM-METADATA record — is read with `labels_in` and
`held_atoms_in`, never opened. No label, reserved or not, has a door of its
own. Every write inside the module leaves each label sorted and deduplicated,
so every read is; every read hands back a copy, so no reader edits the store
through what it read or holds a list the store later changes
(`structure.md`, *the one-object rule*). A test of the module itself may write
its store directly, which is what it tests.

Labels live in `.regions` and are *surfaced* as `tag` channels by `channels()`;
extensible channels live in `.annotations`. There is no third place. Module helpers: `AtomChannel`, `annotations_to_json` /
`annotations_from_json` (the JSON codec used by `metadata_to_dict` /
`apply_metadata_dict` — see `structure.md § 2.2`), `copy_annotations`,
`remap_annotations`.

---

## 4. Two concerns: persist the data vs. translate it into engine input

These are **different and must not be conflated**.

```mermaid
flowchart TB
    CH["annotation channels<br/>(the data model)"]
    subgraph PERSIST["§4a PERSIST — engine-agnostic, round-trippable"]
        SC[".molstruct.json sidecar<br/>(sidecars/molstruct.SCHEMA_VERSION)"]
        BLK[".fdf / .py ATOM-METADATA block<br/>(script_emit)"]
    end
    subgraph TRANSLATE["§4b TRANSLATE — one-way, engine-required input"]
        CON["frozen → SIESTA %block Geometry.Constraints"]
        TS["region tags → transport blocks (TS.Elec, …)"]
    end
    CH --> SC
    CH --> BLK
    CH --> CON
    CH --> TS
```

### 4a. Persistence (data — engine-agnostic, round-trips)

The channels persist **identically wherever a structure is saved**:

- **`.molstruct.json` sidecar.** `annotations` rides alongside `regions`/`cell`/…
  The annotations field was **added at schema v4**; the current schema is
  `sidecars/molstruct.SCHEMA_VERSION`, and the versions read are
  `sidecars/molstruct.READABLE_VERSIONS` — cite the constants, never re-spell
  them.
  v7 moved the reserved `frozen_atoms` label into `regions` and stopped writing
  a top-level key for it — one store means one key; the reader accepts
  `READABLE_VERSIONS` alone (saved from 2026-11-04), and
  `apply_metadata_dict` raises on a top-level `frozen_atoms`
  because it is not a metadata field. Envelope + version details
  are in `structure-molstruct.md`.
- **The `.fdf` / `.py` ATOM-METADATA reserved comment block.** The *same* data
  embedded in the generated script's comment area — the script's
  engine-agnostic copy of the data model (a PySCF script carries the identical
  block). `script_emit.emit_atom_metadata` writes it;
  `Structure.apply_atom_metadata` reads it back.

This is **data**, not engine setup — it records what the user labelled, nothing
about how a simulation runs.

**Results-tab recovery bridge.** The trajectory inspector loads *coordinates*
from a run's output logs (geometry only — the labels aren't there, they're in
the input script's block). So `/api/watch/load` asks the run the opened file
belongs to what ITS OWN deck declared (`runs.declared(run).atom_metadata_for(n_atoms)`
— never the first deck a search of the folder meets), guards the block against
the trajectory's atom count (mismatch → `None`, never breaks the load), and
applies it to the structure it answers with — frame 0's envelope, the one
carrier of the run's labels — through the block's one reader
(`Structure.apply_atom_metadata`).
**Trusted fragment ≠ sidecar file:** the block omits the sidecar envelope's
`geometry_hash`, so it is applied by that reader and never through
`parse.sidecars.molstruct.load_record`, the validator for untrusted standalone files, which
would reject the envelope-less block.

**The block states the deck's order record, and the block is the serialiser's**
*([`model/overview.md`](?doc=model/overview.md) § 2.2a)*. A deck written from a reordered copy states its `atom_order` in
this block (I5) — the run's one order record, read by the run door through
`runs.declared` and nowhere else. **The block carries every metadata field
but the box** — the labels, the channels, the customized rows, the order
record — and the deck's ENGINE-OFFSET block states where the atoms were
placed (the resolved cell, which holds the vacuum; the offset applied; the
axis kinds; whether the origin was stated), so no fact is stated twice in one
deck; the split is named once (`structure.BOX_FIELDS` / `ATOM_METADATA_FIELDS`),
and the writer takes the structure (`emit_atom_metadata(struct)`), spreading
its serialiser's fields. **One predicate decides the block has something to
say** (`structure.atom_metadata_has_something`), and one reader takes it —
the block's reader and the order record's dict reader — for
`Structure.apply_atom_metadata`, `Declared.atom_metadata_for` and the finish alike
— `atom_metadata_for` asks that predicate, so a deck stating only customized
rows is read. A deck is
one frame: read onto the several frames an engine wrote from it, its named
values are the structure's rows and the first frame's. The bridge above then
**marks** what it builds: the Results tab shows a reordered run's structure in
the engine's order with its order record, and a save from it is restored
(I1).

### 4b. Engine translation (one-way: data model → engine input)

The engine's physics *requires* certain metadata as input blocks. This reads
the data model and translates the relevant parts — one-way, not how the data is
stored.

| Metadatum | Engine block | Why the engine needs it |
|---|---|---|
| `frozen_atoms` | SIESTA `%block Geometry.Constraints` | tells the relaxer which atoms not to move (electrode atoms fixed so the lead coupling is right) |
| `frozen_atoms` and `frozen_for_spectrum` together (`held_atoms(for_spectrum=True)`) | a vibration's decks: SIESTA's held-first order, `FC.First … FC.Last` over the free tail and `Geometry.Constraints` in every call; PySCF's freeze file and the Hessian's frozen mask | the vibration holds the union through its whole run — its own relaxation included ([`engines/vibration.md`](?doc=engines/vibration.md) § 2.3) |
| region tags | transport/electrode blocks (`TS.Elec`, …) | defines the device/lead partition the NEGF solver requires — see `engines/transport.md` |

So the same `frozen_atoms` label plays two roles: *persisted* as data (§ 4a)
**and** *translated* into `Geometry.Constraints` (§ 4b) — one source, two
outputs. The translation is the point of use § 6.6 of `web/molview.md` describes,
and it asks what the labels mean rather than reading them by name — the atoms
held, `struct.held_atoms(for_spectrum=…)`, handed the kind's
`holds_for_spectrum` (a vibration's true).

**Extension point (additive):** a channel may carry `fdf = "<strategy-id>"`; a
registered strategy `(channel, struct) → engine lines` is invoked during
assembly (e.g. a future `initspin` value channel → `%block DM.InitSpin`). A
channel with **no** strategy is not translated — it still persists (§ 4a), it
just isn't a simulation parameter. No emitter rewrite, no risk to the proven
`frozen_atoms`/region built-ins. **A strategy is registered in the process that
renders the deck** (`annotations_fdf.register_fdf_strategy`), so it belongs in
molbuilder's own code: none is registered today, so no deck holds such a line,
and a registration in a notebook reaches no `jobset prep`.

---

## 5. Region-label vocabulary (which tags mean electrodes)

Region labels are `tag` channels; a subset of the vocabulary drives the
transport emitter. Users assign labels in the Molbuilder tab (the data model only requires a
non-empty string — `Structure._validate_regions`).

> **The convention, in one line:** the two transport **leads** are the regions
> named exactly `L-electrode` and `R-electrode`. Their one home is the kind
> table (the transport calculation's lead roles); `transport.sort.ELECTRODE_LABELS`
> is read from it, and every reader asks that — the emitter,
> the lead extraction, the checks; the browser does not decide electrode-ness at
> all, it carries the labels and the server reads them. *(User, 2026-10-02:
> "these are just two matching names".)* A transport run is two-terminal, so
> any other label — `tip-electrode` included — is not a lead.
>
> The browser holds no list of lead names, so there is no second
> implementation to agree.

The canonical labels the Molbuilder tab ships and the emitter interprets:

| Label | Role (data-model meaning) |
|---|---|
| `L-electrode` | left semi-infinite lead — the **bulk** slice SIESTA replicates as a lead |
| `R-electrode` | right lead (mirror of L for the canonical 2-terminal case) |
| `bridge` | scattering region — the molecule + any lead-side atoms that break periodicity; not an emitted block, but **assigned, never implied**: the transport sort refuses an atom that carries no partition label, or two (`transport/sort.py`) |
| `buffer` *(optional)* | atoms excluded from the NEGF region (`TS.Atoms.Buffer`) — padding at the outer ends of the device, beyond the electrode blocks |
| `interface` *(optional)* | a sub-label flagging contact atoms still inside `bridge` (for projected-DOS / charge-transfer); does **not** change the partition |

**The emitter behaviour** — how `transiesta.py::_find_electrode_regions`
finds the two leads, orders them lower first by `sort.electrode_orientation`
(their z centroids), assigns chempot `Left`/`Right` +
`semi-inf-direction`, emits `%block TS.Elec.<stem>`, the atom-ordering
contiguity requirement, the bias-direction convention, and the NEGF literature
references (Brandbyge PRB 65 165401, Stokbro) — belongs with
the transport engine and lives in
[`engines/transport.md`](?doc=engines/transport.md) (the engines wave closed
this split; the legacy source is archived at
`archive/old_docs/protocols/region-labels.md`).

### 5.1 The `#` suffix — a label molbuilder wrote itself

**The rule:** a region label ending in `#` was written by molbuilder, not by a
person. It is a convention, deliberately not enforced: a hand-typed `mylabel#`
is legal and harmless, because the one thing the marker protects against is a
label being read as an electrode, and a `#` label never is one of the two
lead names. Enforcing it would
buy nothing and cost either a silent refusal at the assign box or a
client-side message channel MolView does not have — its notices surface is
what the SERVER said about the structure (§ 6.8), not a place for the browser
to answer itself back.

One thing writes them today: `/api/build/molecule` signs a generated structure
with the text that produced it — `CCO#`, `AG#`, `ATCG#` — as one region over
every atom. So *select the thing I just built* is a click on a name the user
already recognises, and the provenance persists in the `.molstruct.json` beside
the geometry instead of in a status line the next load erases.

**Why a marker, and only here.** Region labels are one namespace, shared by a
person's own labels and by the ones molbuilder reads — `L-electrode` and
`R-electrode` among them, the semi-infinite leads (§ 5). The name generator takes
whatever a person types, and the label it writes is that text with `#` after
it, so whatever was typed, the label is never a lead name; and a
machine-written label stays told apart from a hand-written one, which is the
thing a shared namespace otherwise loses.

**It marks provenance, not reservation.** `frozen_atoms` is reserved — something
downstream acts on it — and deliberately does **not** take the suffix; nor does
`frozen_for_spectrum`, reserved for the same reason. Nothing
reads either name as a pattern: each is spelled once (`FROZEN_LABEL`,
`FROZEN_FOR_SPECTRUM_LABEL`), matched whole, and a person assigns it on
purpose in the Molbuilder tab. The suffix is for
the one place a free-text input names a region, and it stays there.
*(User decision, 2026-09-07: "just for the electrodes … frozen_atoms is so
clear we don't want to touch that.")*

Measured to survive both persistence paths: the `.molstruct.json` pair, and the
deck's ATOM-METADATA block — whose lines are already `#`-prefixed comments and
whose readers strip a prefix rather than splitting on the character.

---

## 6. Frontend surface (JS) — the channel model + always-on filter

The JS mirrors § 2: everything filterable is a **channel**. A pure
channel-model layer sits below the store and the panel, all three inside
MolView (`web/molview.md` § 9.5).

| Layer | Module | Owns |
|---|---|---|
| **L1** low-level presentation API | `lib/molview/_atom.js` | `toDisplay` / `fromDisplay` / `shiftExpression` / `expressionToCode` (the index base), and `KIND` / `atomChannels` / `channelKinds` (the channel taxonomy and its order: element, residue, then the labels by name) — pure, no DOM/store/HTTP |
| **L2** store | `lib/molview/stores.js` | the selection's filter rows; `buildRule` / `rowToRule` (row → server rule) |
| **L3** UI | `lib/molview/ui.js` (the Selection page's filter rows) | renders a row per filter — a kind menu and its value |
| server | `/api/selection/eval` | evaluates a rule over the atoms the viewer sends |

L1 returns **values/model**, never finished presentation (no `"#5"` string,
no widget); L2/L3 compose its primitives and must not re-derive them — every
atom number on screen goes through `toDisplay` (`ui.js`, `render-engine.js`),
and no caller writes the `+1` itself.

```js
atomChannels(element, facts) -> { element:{kind:"category",value:"C"},
                                  residue:{kind:"category",value:"ALA"},
                                  "L-electrode":{kind:"tag"},
                                  frozen_atoms:{kind:"tag"} }
channelKinds(elements, annotations) -> [{name,kind}]   // every filterable channel present
```

**Filter contract:** a filter row is a kind and a value — `by_element` and
`by_residue` match on equality, `by_label` on membership, `by_index` on an
index range — and a reserved label is an ordinary one, so the UI special-cases
nothing. Translation to server rules is `rowToRule` (`stores.js`):
`by_element` → `by_element`, `by_index` → `by_index_range` (with the
1-based→0-based shift), `by_residue` → `by_residue_name`, and `by_label` →
`by_region`. *(Not built in the browser: a `value` channel (`charge`, …) and
its range predicate — `KIND` holds `category` and `tag` — and the kind menu
read from `channelKinds` instead of a literal list in `ui.js`.)*

---

## 7. Status

**`mass_amu`, a vibration's maker's channel** *(2026-10-10; 2026-10-18)* —
each atom's mass, the one the modes' coordinates are weighted by, written by
a vibration's frame-set maker, the motion toolkit
([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 5;
[`model/structure.md`](?doc=model/structure.md) § 2.2f). Like every value
channel it is the writer's: carried and remapped with the structure, never
read for a meaning — no calculation reads a mass off a structure: the
transport data file carries it in the junction's structure as cited,
`structure_json`, its own `mass_amu` variable NaN.

**Open work:** **`value`-channel filtering and
display** — the server must resolve a `by_value` rule, and MolView must show a
value channel. The channels already reach the browser on the load door
(`/api/build/load`, inside the structure's own dict, `structure_answer`) and travel in MolView's model and back. MolView holds the atoms, so a value
channel travels with them. The first producer is a mode's frame set (`mass_amu`, above); no feature writes
per-atom charge or spin yet. The **generic `fdf`-strategy
registry** for translating *new* channels into engine blocks is the additive
extension point above; only the two built-ins are wired today.
