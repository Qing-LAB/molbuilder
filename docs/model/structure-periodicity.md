# Periodicity — cell, origin, axis kinds, and vacuum

**Role:** contract
**Domain:** model
**Sub-document of:** [`model/structure.md`](?doc=model/structure.md) (its master — these are
`Structure` fields). **Companions:** [`model/structure-molstruct.md`](?doc=model/structure-molstruct.md) (how they persist
in `.molstruct.json`), [`engines/siesta.md`](?doc=engines/siesta.md) (the **k-point grid**, a DFT sampling
parameter on `SiestaConfig` — **not** a periodicity field; see
the note below).

Periodicity describes **how the box around a structure behaves per axis** —
the lattice `cell`, where the atoms sit in it (`engine_offset`, § 6.0), whether each axis is
crystalline / isolated / a transport lead (`axis_kind`), and the isolation
padding (`vacuum`). These are fields on the `Structure` dataclass; this doc is
the source of truth for how the cell is **resolved, gated, persisted, and
edited**. The MolView viewer, the SIESTA emitter, and the transport flow all
**read** it; none of them re-derive it.

> **The k-point grid is NOT here.** The Monkhorst–Pack **k-point
> grid** is a DFT *sampling* knob on `SiestaConfig` (`config/siesta.py`), not a
> structure property. `Structure` has no `kgrid` field (`structure.py`:
> *"a reciprocal-space SAMPLING knob, a CALCULATION parameter that lives on
> SiestaConfig, not the geometry"*); a pair that still holds `kgrid` has it
> said in a note and not read ([`model/structure-molstruct.md`](?doc=model/structure-molstruct.md) § 2). Its documentation lives in
> [`engines/siesta.md`](?doc=engines/siesta.md) § 6.1. What periodicity *does* own is **each axis's
> kind**, which decides that axis's role in a stage's k-point grid — sampled,
> Γ, open or a lead's own — but the sampling *count* is a calculation
> parameter.

**The rule of the whole doc:** periodicity is computed/captured **once, at the
source that knows it** (construction or import), stored in the dataset, and
read at every stage — never re-derived downstream, never hand-fed as a side
file.

---

## 1. The fields

| Field | Shape | Meaning | Default |
|---|---|---|---|
| `cell` | 3×3 (rows = lattice vectors, Å) or `null` | the lattice / box vectors | derived (§ 4) |
| `engine_offset` | 3 floats (Å) or `null` | the offset the structure **states** (§ 6.0): an origin the person assigned at P, stored as `−P`, on a typed `cell` only; or an engine's own output, `[0, 0, 0]`. The box is drawn at `−engine_offset` of the coordinates beside it, and the engine gets those coordinates plus it | `null` = **the rule places the atoms**, centred in the cell (§ 6.0) |
| `offset_by` | `person`, `engine` or `null` | whose the stated offset is (§ 6.0): the person's assigned origin, or an engine's own frame — each kept in every calculation (*Every stated origin is kept*) | `null` beside a `null` offset; a later frame of a set (`Structure.frame_at`) states frame 0's offset as the rule placed it, as `engine` (*A frame set gets one offset*, below) |
| **`axis_kind`** | 3 × enum `{periodic, isolated, transport}` | **how axis *i* is treated — the authoritative periodicity field** (§ 2) | `(periodic,periodic,periodic)` if a cell is present, else all-`isolated` |
| `pbc` | — | not a field: the boolean view is the accessor `Structure.pbc()`, computed from `axis_kind` on demand (§ 2.0a) | — |
| `vacuum` | 3 floats (Å) **or `null`** | isolation padding, **per side** — meaningful only on an `isolated` axis. `null` means *nobody chose one*, which is what earns that axis the default gap (§ 6.1); `[0,0,0]` means *no gap, deliberately*, and is used verbatim | `null` (unset) |

`cell`, `engine_offset`, `offset_by`, `axis_kind` and `vacuum` all live on `Structure`
(`structure.py`) and serialize through the one metadata codec
(`metadata_to_dict`/`apply_metadata_dict`, see [`model/structure.md`](?doc=model/structure.md) § 2.2).

> **`cell_origin` is a retired key** (sidecar v10): no writer emits it, and a
> pair that holds one has it said and not read ([`model/structure-molstruct.md`](?doc=model/structure-molstruct.md) § 2).
> Placement is `engine_offset`'s (§ 6.0).

---

## 2. The three axis kinds — the whole model in one table

Every consumer branches on this one field.

| kind | cell vector on axis *i* | `vacuum[i]` | k-sampleable? | tileable (display) | `pbc()[i]` (ASE only) | fdf |
|---|---|---|---|---|---|---|
| **periodic** | commensurate lattice (construction / import) | 0 | **yes** (a `SiestaConfig` knob) | yes | `True` | k-sampled |
| **isolated** | `bbox[i] + 2·vacuum[i]` (§ 3) | **the only kind it applies to** — unset ⇒ 3 Å default, else exactly what you set | Γ — above 1 is warned, never refused | no | `False` | Γ box |
| **transport** (semi-infinite) | with no cell stated, **the atoms' span**, no vacuum — so the device meets its own image (§ 4); a transport calculation needs the cell stated: `c` = span + one interlayer spacing, set on the Modify card's Cell tab (the box's editor, § 7; [`science/junction-cell.md`](?doc=science/junction-cell.md) § 6.1) | **0** | on a transport calculation, one point on the seed, the device and the transmission and a lead's own count on a lead; in any other calculation sampled like `periodic` | no | `True` | Γ + electrode self-energy |

> **Two physics points the enum encodes** (that a boolean `pbc` could not):
> - **A `transport` axis is a periodic box that is Γ-sampled where the leads
>   stand in for it.** SIESTA emits a `LatticeVectors` row for it (so its ASE
>   `pbc` is `True`), yet on a transport calculation's open stages it is never
>   tiled or k-sampled — the semi-infinite leads replace its periodic images.
>   A boolean cannot hold "periodic box **but** Γ-only, electrode-matched";
>   `axis_kind = transport` says it exactly. *(Relaxing a junction is an
>   ordinary periodic run, and samples it like a periodic axis.)*
> - **Only a `periodic` axis is tileable.** `isolated` derives `pbc = False`.
>   Each axis's kind decides its role in a stage's k-point grid
>   ([`engines/siesta.md`](?doc=engines/siesta.md) § 6.1, `kmesh.py`) — the
>   count itself is a calculation parameter (see the k-point grid note at the top).

**Which axis an image belongs to decides whether it is a defect.** The kind
answers one question that recurs all over the stack: *is what sits in the
neighbouring cell intended, or an artefact of the box?*

| kind | images across this axis are… | so a check must… |
|---|---|---|
| **periodic** | the crystal itself — bulk gold has 2.88 Å contacts across the boundary *by construction* | ignore this direction |
| **transport** | the device continuing into its leads — it tiles seamlessly by design | ignore this direction |
| **isolated** | copies of the molecule that only exist because the box is finite | measure this direction |

The consumers that follow from that one rule:

* **Containment** (§ 6.0, *The checks*, check 1) is required along
  non-periodic axes only — requiring it everywhere would make real crystals
  and junction files unopenable.
* **The atom-to-nearest-image distance check** (`cell.image_distance`,
  `validation/geometry.py`) steps only along **isolated** axes: walking all 26
  neighbour translations would report a crystal's own nearest neighbours as
  image overlap. For a slab (periodic in-plane, isolated out-of-plane) it
  measures precisely the vacuum gap, and it names the direction it measured. A fully periodic cell has no vacuum direction, so
  the check is *not applicable* there — which is different from a check that
  could not run, and stays quiet rather than reporting itself.
* **A vibration's bonds** (`chemistry.bonds_of`,
  [`engines/vibration.md`](?doc=engines/vibration.md) § 5.10 ①) reach
  across the boundary along every **periodic** and **transport** axis the
  calculation computes on (§ 2.1: the engine's kinds, so none for a
  molecule in free space) — the neighbouring cell holds the bonded
  neighbour — and never along an **isolated** one, by the nearest image.
  This is the one home of which axes a bond may cross; the bond rule's
  pages point here.
* **The cell-volume check** (`cell.volume`, `validation/geometry.py`) compares
  the box's volume with the atoms' bounding volume — a question about all three
  axes at once, so it is asked only of a box that is vacuum on all three: asked
  of a crystal or a junction, a bulk lead's full cell reads as suspiciously
  tight. A slab's or a wire's vacuum
  is measured per axis, by the image-distance check above and
  `cell.vacuum_thin`.

**The one image rule**, shared by the image-distance check, a vibration's
bonds and `cell.measure_fcc`, is two calls:

* **The shell** — `cell.image_shifts(cell, axes)`: the lattice translations
  of the neighbour shell along the axes that may be stepped, the identity
  included. The image-distance check steps them without the identity;
  `measure_fcc` takes all 27.
* **The nearest image** — `cell.nearest_image(vectors, cell, axes)`: a
  separation's fractional parts along those axes wrapped, then the shortest
  over the shell; exact on a skewed cell.

It works a block of separations at a time, so the shell never multiplies the
memory a large structure's pairs take: a vibration's bonds are found each time
its result is opened, a 600-atom cell's in tens of MB, never the hundreds the
whole shell at once would hold. Which axes a caller steps is the table
above's answer.

### 2.0a One periodicity field, and a boolean accessor *(user, 2026-09-22)*

**`axis_kind` is the only periodicity state a `Structure` holds.** It holds
no boolean beside it: the mapping is onto, not one-to-one — `periodic` and
`transport` both give `True` — so a boolean cannot hold the distinction every
consumer branches on, and a second field would be a duplicate to keep in step.

**The boolean survives as `Structure.pbc()`** — a method, not a property, so
the parens say it is computed and a stale reader fails on subscript rather
than silently taking a truthy bound method. It exists for the one format
outside this project that requires booleans and has nothing richer:

  * ASE — `Atoms(pbc=…)` (`to_ase`), with the box and the atoms placed in it as the engine places them (`cell.engine_offset`).

**Nothing inside molbuilder calls it.** Code that needs to know how an axis
is treated asks `axis_kind`, which says which of the three it is. Reading the
boolean instead would label a `transport` axis `periodic`.

**On disk:** a sidecar carries `axis_kind` and no `pbc`, a retired key. A
pair that still holds one is read by
[`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b's
`pbc` row: said and not read beside stated axis kinds; where it states none,
read as its axis kinds, one to one, as molbuilder read it from 2026-07-04 to
2026-09-22.

### 2.1 What the engine computes with — the structure's kinds, or a cluster's

The axis kinds are the STRUCTURE's; the axes a calculation is computed on are
the ENGINE's to say. An engine that computes in a cell — SIESTA, TranSIESTA —
takes the structure's kinds. An engine that builds the atoms as one molecule in
free space — PySCF's `gto.M`, its record in the engine table saying `computes_in = "free space"` ([`execution/architecture.md`](?doc=execution/architecture.md) § 3.3) — computes a cluster:
isolated on all three axes whatever the structure's, and no cell. **One door
answers it, `cell.engine_axis_kinds(engine, struct)`, and every question about
the calculation that two engines would answer differently asks it** rather than
the structure's own field (an engine's own readers — SIESTA's k-point grid and
its vacuum advice — read the structure's kinds, which are the axes SIESTA
computes on):

| the question | asked by |
|---|---|
| is the system finite — does the electron count's parity bind, may a moment float ([`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md) § 2a) | the electronic state |
| is it a molecule — every axis it is computed on isolated: `cell.computes_a_molecule(engine, struct)`, this door's answer in one word | the electronic state's *finite*, a vibration result's modes computed with no box (`spectra.results.computed_on`), and the Raman's lower cuts, read against a molecule's HOMO–LUMO gap ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 4, item 6) |
| which whole-body motions a vibration removes, so how many modes it reports ([`engines/vibration.md`](?doc=engines/vibration.md) R7) | the deck, the Methods count and the settings check's note — one count: on PySCF, the vibration deck's view (`axis_kind`) |
| does a polar molecule sit in a box of vacuum whose images shift its energy | SIESTA's dipole advisory — the electronic state's *finite*, the row above, never the k-point count: a crystal or a junction sampled at Γ alone carries its images by design |
| does the box's advice apply — its vacuum, its images, its faces (§ 6.1a, table B) | the settings gate, for an engine that computes in a cell (`cell.box_findings_for`) |

**The structure keeps its own kinds and its own box.** A periodic structure
handed to PySCF is computed as a cluster and noted so
(`cell.periodic_in_gas_phase`), never changed. **The placement rule places
every engine's atoms in the structure's box** (§ 6.0) — the same coordinates
on every engine — **so a box nothing can be placed in is refused on every
engine and every road**: table B's two refusals, a box with no volume and a
periodic axis with no lattice, which the request seam gives whatever the
engine (§ 8.2), the settings gate and the hand-off (`to_engine`) alike, so the
browser and the CLI cannot disagree. Everything else about the box — a
mirrored cell, atoms outside it, its vacuum, its images, its faces — is advice
about a calculation in it, said and never refused *(the user, 2026-12-04:
"make sure that the current validation, check-in, etc., they're all
advisory")*, and a free-space engine hears none of it.

---

## 3. `bbox` is min/max only — never a lattice

`bbox[i] = max_i(positions) − min_i(positions)` — the extent of the atoms. It
carries **no crystal information** and is **categorically not a lattice**:

- **Wrong size.** For a slab with in-plane spacing `d` and `m` repeats, the
  true period is `m·d`, but the atoms' bbox is `(m−1)·d`-ish — short by ~one
  spacing, non-commensurate; tiling it overlaps/gaps atoms at the seam. (`d` is
  the *surface* spacing, not the cubic constant `a`: for fcc, `d = a/√2` — Au
  `a≈4.08 Å` but in-plane `d≈2.88 Å`; using `a` is a √2 error.)
- **Wrong shape (worse).** bbox is axis-aligned → orthorhombic only. A
  hexagonal lattice (fcc(111)'s 120° in-plane cell) or any monoclinic/triclinic
  cell has non-orthogonal vectors an axis-aligned box cannot represent at all.
  Only construction (ASE gives fcc(111) its 120° cell) or import fills `cell`.

So **`bbox + 2·vacuum` is the derivation for `isolated` axes only** (vacuum on
*each* side of the atoms). `periodic` axes use the commensurate lattice
(construction/import — never detected from raw coordinates, which is
ill-posed). A `transport` axis with no cell stated is the bare `bbox`, no
vacuum: the device length is matched to the structure, because padding a
transport axis would insert vacuum into the lead. That extent collides with
its own image, so a transport
calculation needs the cell stated: the person sets `c` = span **plus one
interlayer spacing** on the Modify card's Cell tab
([`science/junction-cell.md`](?doc=science/junction-cell.md) § 6.1).

---

## 4. `resolve_cell` — branch on `axis_kind`

The one resolver (`Structure.resolve_cell()`) computes the
effective cell. **An explicit cell always wins** — the customization escape
hatch (§ 8), and the path every transport calculation takes (table A, § 6.1a).

```
resolve_cell(structure) -> 3x3 | None
  1. EXPLICIT cell present -> use it verbatim
        (user-edited 3x3 override, imported .XV/.fdf/CIF, or captured
         from a builder -- all land in structure.cell)
  2. else, per axis i by axis_kind[i]:
        periodic  -> commensurate lattice vector (construction/import;
                     ERROR if unknown -- we do NOT bbox a periodic axis)
        isolated  -> bbox[i] + 2*vacuum[i]      (vacuum >= 0, each side)
        transport -> bbox[i], no vacuum (the bare span meets its own
                     image: a transport calculation states the cell,
                     branch 1 -- c = span + one interlayer spacing)
```

> **Scope of the per-axis form.** Branch 2 assumes the cell is
> **block-orthogonal** — a periodic sub-block (e.g. a hexagonal in-plane pair)
> orthogonal to the non-periodic axis. That covers slabs and junctions. A
> fully general triclinic cell mixed with a non-periodic direction is not
> separable per-axis; it must arrive **explicit** (branch 1).

### 4.1 The default state — resolve through the API, never read raw

Every parameter has an explicit default (a fresh/generated structure starts in
it). A consumer must translate the default **through the resolver**, not read
the raw stored field and treat a missing value as "no box." This is what makes
the box render and the fdf work on a blank molecule.

| Parameter | Default | Resolver (default → concrete) | Explicit override |
|---|---|---|---|
| `cell` | `struct.cell is None` | `resolve_cell()` (§ 4) | `commitPeriodicityOp("cell", 3×3)` / import / capture → `struct.cell` wins verbatim |
| `vacuum` | `null` (unset) | `effective_vacuum()` — **3 Å per side on each `isolated` axis** (§ 6.1); 0 on periodic / transport, where vacuum does not apply | `commitPeriodicityOp("vacuum", [x,y,z])` — used verbatim, however small. `null` clears it back to the default |
| `axis_kind` | `isolated` on every axis (a fresh molecule is a vacuum box) | the one periodicity field; `pbc()` derives the booleans for ASE only | `commitPeriodicityOp("axis_kind", [...])` |
| `block` | — (not a field: it sets all four) | — | `commitPeriodicityOp("block", {cell, box_corner, axis_kind, vacuum})` — the whole cell, checked once |

**One door, five ops**: `commitPeriodicityOp(op, payload)`, with `op` one of
`vacuum · axis_kind · cell · box_corner · block` (`periodicity_gate.OPS`, and
the route validates against that same tuple). One door means the check cannot be bypassed by
picking a different setter. **For `cell` and `box_corner` the payload is
required even when it is `null`** — a dropped key must not be
indistinguishable from an explicit "clear this".

**`block` sets the whole cell and checks once,** because the
field-at-a-time ops cannot express a change to two of them. The cell is one
fact that travels together ([`web/molview.md`](?doc=web/molview.md) § 6.2); sending two requests
is not atomic, and the second can be refused after the first has landed —
leaving a box nobody asked for. Worse, two of the transitions are unreachable
in *either* order: an axis cannot become `periodic` until an explicit `cell` is
stored, and that cell cannot be cleared while an axis is `periodic`. So
"become a periodic crystal" and "go back to a derived box" would be journeys
through a state the gate refuses.

`block` takes all four keys, builds the result, and runs the one checker on
*that* — so the intermediate states never exist and the same rules are enforced
on what the user actually described. It rejects an unknown key rather than
ignoring it: a partial block would bring back the half-change it exists to prevent. It is what the Modify
card's Cell tab (on the Molbuilder tab) sends, from its **Derived / Explicit** switch (2026-09-07) —
`cell: null` **is** the derived regime, so the switch is a reading of the
structure and not a fifth field to keep in step with it.

**Load-bearing rule:** the cell the renderer uses is the **resolved** cell,
obtained only through the accessor `molview.data.getUnitCellInfo().cell` —
never a hand-read of `getStructure().periodicity.cell` (a consumer that
short-circuits on `cell == null` is the "box has no effect on a new molecule"
bug). The raw `periodicity.cell` stays the explicit cell (`null` = default);
the accessor surfaces `periodicity.resolved_cell`.

**One resolver, no duplication:** `resolved_cell` is computed in exactly one
place — `struct.resolve_cell()` on the **server** (the same function the
fdf/save use) — and the client accessor only surfaces it (no re-implemented
bbox math on the client). `resolved_cell` is DERIVED: never saved (the save
writes the raw `cell`), never committed to `struct.cell` (which would
masquerade as a user-chosen lattice and defeat the override hatch).

---

## 5. Backend surface (Python)

| Concern | Home | Behavior |
|---|---|---|
| The fields + invariants | `structure.py` `__post_init__` | validate `cell`/`engine_offset`/`axis_kind`/`vacuum` (`pbc` is not a field, so there is nothing to reconcile — § 2.0a) |
| `resolve_cell()` | `structure.py` | § 4 — explicit wins, else per-axis |
| `engine_offset()` / `to_engine()` | `cell.py` | § 6.0 — where the atoms sit: the offset the structure states, else the rule's centring; the coordinates every engine gets |
| **Capture at construction** | `modify.py` — `add_slab`, through `_finish_slab` | sets `Structure.cell` (in-plane lattice + the z length below) **and** `axis_kind=(periodic,periodic,transport)` (`_finish_slab`) |
| **The captured z length** | `modify.py` (inside `_finish_slab`) | **the atoms' z extent, verbatim**: `c` is measured and set on the Modify card's Cell tab — span plus one layer spacing — never invented by the builder ([`science/junction-cell.md`](?doc=science/junction-cell.md) § 6) |
| Emit | `siesta/input.py::spec_for` (and every other deck's spec), rendered by `script_emit.render_deck` | emits `LatticeVectors` from the resolved cell and the coordinates `cell.to_engine` places — the design plus `engine_offset`; `script_emit.render_deck` refuses a computed frame the rule did not place (§ 6.0, check 3) and writes the deck's ENGINE-OFFSET block ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 3.1) |
| Transport | `transport/compose.py` | the citation's cell — a cited run's, its last geometry step's as the run door reads it (`runs.view_of`), a cited pair's, its sidecar's ([`engines/transport.md`](?doc=engines/transport.md) § 3.1); a citation whose cell is missing or unusable is refused at the citation door, naming the cited file |

Every emitter asks `cell.to_engine`; the electrode builder states no origin.

The electrode builder is *told* which lattice constant to use — `fcc_lattice.json`
carries `a_experimental` / `a_pbe`, and a value measured off the user's own
relaxed bulk run can be typed in beside them — and the captured cell is built
from it.

It does **not record** which one it used, and deliberately does not *(user,
2026-09-21)*: a second slab can be built at a different reference, and enforcing agreement between them is not
this tool's business. A bad contact shows up in the calculation as a bad
contact. The author chooses; molbuilder builds what it is told.

(Recording alone would also buy nothing: a structure has one `info`, so a
second build overwrites the first, and knowing *which atoms* came from which
build would take per-region provenance — a large mechanism producing a label
no one is allowed to act on.)

---

## 6.0 The engine offset — ONE placement rule, for every engine *(user, 2026-09-25)*

### 6.0a The rule and its invariant

> **The rule.** Every engine receives the design coordinates plus
> **`engine_offset`**, with the cell's corner at `(0,0,0)`. `engine_offset` is
> the rigid translation that **centres the atoms' span — as authored, never
> re-wrapped — inside the cell along each lattice vector**, measured in
> fractional coordinates. It is **computed** from the resolved cell and the
> position of every atom, and from nothing else — **unless the person assigns
> the box's origin**, and then it is that origin's negative, stored with the
> structure (*A stated offset*, below). Nothing else chooses it.

> **The invariant is coordinates + offset** *(user, 2026-09-25)*. A file's
> coordinates plus its offset ARE the coordinates the engine gets — *"the only
> invariable is that the cell origin and the coordinate are consistently set
> together"*. **At the hand-off the cell origin is `(0,0,0)` and the atoms are
> where the rule placed them** — the correction applied — and the deck renderer
> refuses coordinates the rule did not place (`cell.require_placed`, check 3);
> an atom the placement still leaves outside the cell along a non-periodic
> axis — under a stated origin, or in a cell shorter than the atoms — is said,
> and the deck written as set (check 1): *"the
> siesta receives a cell origin at 0,0,0 always as it expects with all
> coordinates corrected. that's it. nothing about forcing how a structure file
> should always has about its origin."* Nothing else is claimed of a file:
> whatever reframes its coordinates restates its origin with them (*The
> origin is a label on the coordinates beside it*, below).

*(User: "always adjust it before sending to siesta or other engines that the
coordinates of all atoms are centered inside the cell … the original xyz would
not need to be changed by their coordinate — because they contain the design
intention"; "in this way, we don't have to have special logic to treat
isolated, periodic, transport axis_info differently"; "engine neutral too, so
that this can be translated between different engines, explicitly".)*

### 6.0b Why one rule, why centring, why fractional — the worked junction

**Why one rule.** A corner each reader derives by its own per-axis rule gives
one structure two boxes — the deck's and the viewer's — and a flush face the
engine refuses. With the offset computed by one rule and recorded where it was
applied, no reader derives anything, and placement does not depend on the axis
kind. The kinds keep their other jobs — how big a box nobody typed is (§ 4),
and what the physics treats as periodic, isolated or transport.

**Why centring — robustness, not an engine's requirement** *(user, 2026-09-25:
"it is more for robustness, not really a requirement by the engines")*. What
the engines require is CONTAINMENT: every atom inside the cell. TranSIESTA says
so in its own words — *"Device atomic coordinates are not inside unit-cell.
This is a requirement for bias calculations as the Poisson equation cannot be
correctly handled due to inconsistencies with the grid and atomic coordinates"*,
and *"Electrode: L lies outside the unit-cell"* (both TranSIESTA's stops,
`m_ts_options.F90`), which stopped the 2026-09-25 device before its SCF. Where inside the atoms sit is not physics: along a
periodic axis a rigid shift changes nothing but SIESTA's meV-level egg-box
ripple, and a junction's physics is its cell length `c` — span plus one
layer spacing, so the two electrodes' outer layers meet across the boundary as
bulk does ([`science/junction-cell.md`](?doc=science/junction-cell.md) § 6.1) — not how that one gap is split
between the two faces. Centring is chosen because it puts every atom as far
from every face as the cell allows, so no rounding error can carry one out: the
2026-09-25 refusal was a flush electrode, zero margin, pushed 1.6e-5 Å outside by
a corner stored to three decimals. And it is the placement TranSIESTA's own
recipe gives: with the electrode stop it prints a shift to set as
`%block AtomicCoordinatesOrigin` — the offset to the origin plus half the
electrode's inter-layer distance (`m_ts_options.F90`) — which on that device
was `0 0 1.1773`, half the 2.3545 Å it prints as *"Electrode inter-layer
distance (semi-inf)"* (`ts_electrode.F90`).

| | |
|---|---|
| **design coordinates** | the `.xyz`: the author's intent. No engine step rewrites them |
| **engine coordinates** | design + `engine_offset`, the cell at `(0,0,0)` — what SIESTA, TranSIESTA and PySCF are all handed |
| **where a viewer draws the box** | at `−engine_offset` **of the coordinates on screen**: for design coordinates, the structure's offset negated — the computed one, or the origin the person assigned; for engine coordinates, `(0,0,0)`. The viewer draws the coordinates it is given and moves no atom *(user, 2026-09-25: "the 3d viewer should just follow what coordinate is in the structure, and draw the cell box with the offset in mind (start from -offset). i don't believe the 3d viewer should do the job of translation")* |
| **coordinates that came from an engine** | `engine_offset = 0`, **stated by the engine** and recorded as the engine's (`offset_by`): they are the engine's own frame, drawn verbatim (§ 6.1 clause 5) — the one rule, `Structure.in_engine_box(cell, axis_kind)` ([`model/structure.md`](?doc=model/structure.md) § 0.1), and kept in every calculation and at every step, as an origin the person assigned is (*Every stated origin is kept*, below): a ladder's next stage, a vibration's force-constant call after its `relax` call, a new calculation made from them, each continues the geometry in the frame it was computed in ([`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 3) |
| **a structure saved from an engine's output** | carries the engine's coordinates **with the engine's origin**, `(0,0,0)`, set together and recorded as the engine's — so the saved pair draws its box where the engine had it, and a new calculation made from it keeps that frame (below). *Automatic* on the Modify card's Cell tab centres the pair itself |

**Why fractional, and why never re-wrapped** — both measured on the junction
that surfaced this, a gold–BDT slab:

* **Fractional.** Its in-plane cell is hexagonal (`b = (4.326, 7.492, 0)`), so
  the slab's Cartesian x-extent is **10.093 Å against |a| = 8.651 Å**. A
  Cartesian bounding box cannot say what "centred" means on a skewed axis; the
  fractional span along each lattice vector can, for any cell.
* **Never re-wrapped.** The tempting rule for a periodic axis — put the cell
  edge in the widest gap — cuts this junction: its Au–S contact gaps
  (**2.399 Å**) are wider than the seam (**2.355 Å**), so the edge would land
  between the gold and the sulfur. Translating the atoms as authored keeps the
  device whole.

* **Held atoms move with the rest** *(user, 2026-09-25)*. Holding an atom is
  a constraint on the CALCULATION: the engine holds it where it sits in the
  unit cell while the others move (the deck names it by index). It says
  nothing about where a structure sits while it is built, so the offset places
  a held atom exactly as it places every other.

On that junction the rule gives `engine_offset = [6.3684, 3.746, 18.5325]` Å.
The engine then sees z = 1.1775 … 35.8875 in `c = 37.065`, with equal fractional
margins on every axis (a 0.0555 / 0.0555, b 0.0555 / 0.0555, c 0.0318 / 0.0318)
— the z half-gap TranSIESTA's own recipe gives (1.1773) — and the offset
recomputed on those engine coordinates is `[0, 0, 0]`.

### 6.0c A stated offset — the person's origin, an engine's own

**A stated offset — an origin the person assigns, and an engine's own.** The
rule is the default, not a cage. A structure may STATE its offset instead, and
two things state one; the structure records which, as `offset_by` — `person`
or `engine` — beside the offset ([`model/structure-molstruct.md`](?doc=model/structure-molstruct.md) § 2, v12).

* **An origin the person assigns** *(user, 2026-09-25: "we should add one that
  can allow user to explicitly assign the origin of the cell box as the user
  desire (for further modificaiton convenience etc). this could be handled by
  just write the -origin to the frame_offset such that the next treatment of
  the file will force the 0,0,0 to be the user specified position")*.
  Assigning origin `P` stores `engine_offset = −P` with the structure. The
  Modify card's Cell tab sets it — three numbers, or one picked atom — and *Automatic*
  clears it; on a typed cell only, because a box sized from the vacuum has a
  per-side gap (§ 4) that an off-centre box would make false, and when the box
  returns to a derived one (§ 6.2: the single-field `vacuum` / `axis_kind`
  ops, or the Cell tab's switch to *Derived*)
  the assignment goes with the typed cell. It is the person's, so edits keep
  it: an atom it then leaves outside the box along a non-periodic lattice
  vector, or past a face along a periodic one, is named on the Cell page
  (MolView's display of the box, § 7) and
  in the report of every deck whose engine computes in the cell (§ 2.1), the
  sentence saying the cell's origin is fixed and every calculation keeps it
  (*Every stated origin is kept*), and the edit and the deck stand (check 1). On the Modify card's Cell tab the same
  sentence stands in the box's check, with *Centre the atoms* (§ 7)
  *(the user, 2026-12-09: "i set a manual origin when i selected the corner
  atom … i did not see the warning and i thought the run would correct it")*.
* **Coordinates that came from an engine** state `0`: their origin is the
  engine's, `(0,0,0)`, set together with them — the table above. Every door
  that makes a structure from an engine's output states it: the next stage of
  an optimization ladder, a vibration's force-constant call from its `relax`
  call's output (the run's plan step), every save of
  a run's output, and
  every read of an engine's own structure file — SIESTA's `<label>.xyz` and
  `<label>.XV`, written with no sidecar, take their run's frame from what that
  run declared, `declared(run)` ([`execution/architecture.md`](?doc=execution/architecture.md) § 3.2): the codec
  (`StructureCodec.load`), the Results tab's trajectory door and `xv2xyz
  --from-run`, which also takes the run's labels and held atoms from it — its
  own deck's records, never a sidecar looked for beside the file.

**Every stated origin is kept: decided at the save, warned at each step,
never changed for you** *(the user, 2026-12-10: "i'd rather having this to be
warned/discussed/decided at the moment of the structure being saved, and when
it conflicts/impacts calculation in any steps this should be provided as a
warning at that step instead of being changed without any user
interference")*. A structure that states its offset — a fixed origin,
whoever fixed it — keeps it in every calculation it enters and at
every step of a chain: prep reads the calculation's structure as it was
written (`rung.structure_for`), a transport junction is composed from its
citation as cited, and no door re-centres an atom. What the origin leaves
outside the box or past a face is said:

* **at the save, where the origin is decided** — in the outcome of every door
  that writes a structure for a person (the Molbuilder save, the export, a
  run's result handed to a new calculation: `_shared.for_writing`); in the
  Cell tab's box check, with *Centre the atoms* (§ 7), where the person
  centres it or keeps it; and in the Molbuilder save's reminder before it
  writes ([`web/tabs.md`](?doc=web/tabs.md) § 6);
* **at each step it then reaches** — the same finding in that step's report:
  every deck whose engine computes in the cell, and prep's notes (check 1).
  An atom outside along a transport axis is where TranSIESTA stops, said
  before the run is paid for.

Why: nothing between the save and the run moves an atom, so each step
computes the coordinates the person saw — a run's output keeps the frame its
geometry was computed in, and a relaxed geometry stays on the grid it was
found on (*Why centring*, above).

The engine gets the coordinates plus the stated offset, the cell at
`(0,0,0)`, and the deck's ENGINE-OFFSET block says the offset was stated. An operation that
reframes the coordinates restates the offset with them. **Moving atoms only
moves atoms** *(user, 2026-09-25: "leave the cell alone, moving atoms only
moves atoms")*: a translation, rotation or orientation — of some atoms or all —
changes coordinates and nothing else, so the cell's vectors and a stated
offset stay where they were, and an atom the move leaves outside the box is
named on the Cell page and at the deck. A builder that types a new cell drops
a stated offset, and one that joins structures takes it from the one whose
cell it keeps (§ 2.2b) — except that an append which first centres the
incoming structure drops that structure's stated offset: the
centring reframed its coordinates, so the box centres on the joined atoms, and
the append says so.

The stated offset is the person's choice with no deriving behind it: when it
is absent, the rule answers.

**The origin is a label on the coordinates beside it** *(user, 2026-09-21)*:
an operation that reframes the coordinates restates the offset in the same
breath — a cell is a shape and survives a change of frame; an origin is a
position and does not.

### 6.0d The name — `engine_offset` and `applied_offset`

**The name.** `engine_offset` — *how far these coordinates are from the ones the
engine gets*, so `0` reads as *these are engine coordinates* — a
*displacement of the atoms*, where a corner names a position of the box.
**Two quantities, two names**, so the invariant can
be written without ambiguity: `engine_offset(struct)` is a structure's OWN
offset — computed by the rule, or stated; nonzero for design coordinates,
zero at the hand-off — and
`applied_offset` is the correction a frame or a deck's ENGINE-OFFSET block states was added.
`design + applied_offset == deck coordinates`, and `engine_offset` of those is
zero. One name for both would invite a reader to add a deck's recorded
correction to coordinates that already include it.

### 6.0e The operations

**The operations — one module, and nothing else translates.**
`molbuilder/cell.py` is *"the ONE place a box is worked out, and the ONE place
it is judged"*, and the one place atoms are placed: every emitter takes
`to_engine`.

| operation | answers | its only callers |
|---|---|---|
| `engine_offset(struct)` | the rule: the offset the structure states when it states one, else the centring | `to_engine`, `resolve`, `Structure.to_wire`, `Structure.frame_at` (a later frame of a set states frame 0's, below), `Structure.to_ase` (the atoms where the engine puts them in the box ASE is given); `to_pyscf` states no box and takes none |
| `to_engine(struct) → EngineFrame` | the cell, the engine coordinates, the offset, and whether it was stated; a box the atoms cannot be placed in — a singular lattice, a periodic axis with no lattice — refused with the one checker's finding | every emitter — the SIESTA deck (its box too: the deck works out no box of its own), the TranSIESTA stages, the PySCF script, the molwatch log's step 0, the validators' subject |
| every door that builds a structure from an engine's output | states `engine_offset = 0` on it, set together with the coordinates and recorded as the engine's (`offset_by = engine`), by the one rule `Structure.in_engine_box(cell, axis_kind)` | the `.XV` reader, a run's view (`runs.RunView.onto`, the box its deck recorded read by `runs.Declared.engine_box`: the transport citation, the Results door, `xv2xyz`), PySCF's own pairs, the vibration `freq` stage and the SIESTA vibration's run's result writer, the SIESTA validators' subject |
| `Structure.to_wire` | `box_corner = −engine_offset`, the one place a viewer's corner is worked out | every payload that tells a viewer where to draw |
| `require_placed(frame)` | refuses coordinates that were not placed: a computed frame whose atoms are not centred | the deck renderer, before it writes a line |
| the periodicity door's `box_corner` op | assigns the box's origin on a typed cell (`offset_by = person`), or clears it back to the rule | the Modify card's Cell tab |
| `resolve(struct) → ResolvedCell` | the box and its judgement; per lattice vector, the room at each face (`clearances`) and the length the atoms leave empty (`empty_span`, the two together, never below 0) — the one measurement of the room along a vector | the periodicity gate, the validators, the transport citation and the Raman data file (`has_volume`); `empty_span`: the k-point grid's hint (`kmesh.check`) and the transport deck's boundary comment |

### 6.0f The deck's ENGINE-OFFSET block

**The block — engine-neutral, beside the coordinates it labels.** Every deck
molbuilder writes (SIESTA `.fdf`, PySCF `.py`) carries an ENGINE-OFFSET
block (`molbuilder engine-offset`; its place among a deck's reserved blocks:
[`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 3.1): the cell, the correction applied (`applied_offset`),
whether it was stated or computed, and the axis kinds, in neutral terms, to 8
decimals (PySCF writes its coordinates to 8, SIESTA and the transport stages to
10: the block is inside every tolerance either way). It is what a reader
of a run asks, so the Results tab reads the axis kinds from the run's own deck
(`runs.declared`). **The Results tab shows those axis kinds** — the
structure's, as the deck was written — rather than the engine's own treatment
*(user, 2026-09-25: "we should show the axis_info as in structure. siesta is
always periodic, true, but the isolate axis get our additional gate of vacuum
surrounding them and that shows in the cell box too")*. It is a **sibling** of the ATOM-METADATA block
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 3.4), not a
key inside it: that block is the sidecar's shape — the structure's atoms,
labels and order record — and this one a fact about the emission; every deck
writes both. One writer and one reader, beside
that block's.

### 6.0g The checks

1. **The atoms fit — every case is said; the box and the deck stand** *(the
   user, 2026-11-02; 2026-12-04: "they're all advisory")*. The placement rule
   itself stays blind to the axis kind; only this check reads it.

   | case | finding | what it means |
   |---|---|---|
   | the atoms' fractional span is `≥ 1` along a NON-periodic lattice vector — no offset can put them inside | `cell.unfittable`, naming the axis | along that axis the molecule meets its own periodic image, which SIESTA computes as set; along a transport axis TranSIESTA's own stop is said before the run (check 2) |
   | the span is longer than the cell along a PERIODIC vector | `cell.beyond_periodic_face` | legal: the atoms beyond the cell are images the engine wraps — a molecular crystal written with whole molecules — and requiring containment there would make real crystals unopenable; the warning says the engine will wrap it |
   | a stated origin leaves an atom outside the box along a non-periodic vector | `cell.atoms_outside` | with a stated origin the question is where the atoms are, not their span |
   | a stated origin puts an atom past a face along a periodic vector the atoms would fit along | `cell.origin_past_periodic_face` | the rule centres a span that fits, so only an origin puts an atom there, in whatever frame the coordinates are |

   Each is said on the Cell page and in the report of every deck whose engine
   computes in the cell (§ 2.1) — the two stated-origin cases in the box check
   of the Modify card's Cell tab too (§ 7) — and the edit and the deck stand
   (*A stated offset*). Since the correction is applied everywhere, an atom
   left beyond a periodic face is **warned, never refused** *(user,
   2026-09-25: "we should now give warning/error when atoms are outside
   boundary for all cases, now that the correction of origin is applied
   universally at the output of the engine")*.

   Outside is measured as a distance, 1e-6 Å past a face, never a fraction:
   TranSIESTA stopped on an atom 1.6e-5 Å outside, and a fractional 1e-6 is
   3.7e-5 Å on a 37 Å cell.
2. **A transport stage's room along its transport axis** — atoms OUTSIDE the
   cell are TranSIESTA's own stop, above: it stops on a lead atom outside,
   and on a device atom under a bias, while a buffer atom may lie anywhere
   (`m_ts_options.F90`); said before the run (check 1), the deck written as
   set. The room the cell leaves at the transport boundary — one layer
   spacing of the lead — is warned of above 1.5 spacings (vacuum) and below
   1/1.5 of a spacing (a collision), never stopped: transport invariant I12
   ([`engines/transport.md`](?doc=engines/transport.md) § 5, measured as
   § 6.1c there says).

3. **Placed at the hand-off** — the deck renderer (`script_emit.render_deck`)
   runs `cell.require_placed` on the frame every spec carries, and a spec that
   carries none is refused rather than logged. It refuses a computed frame
   whose atoms are not centred — every emitter places through `cell.to_engine`,
   so that can only fire on one that did not: molbuilder's own placement, never
   a state the person set. What the placement leaves outside a face goes into
   the deck's report (check 1). The tests hold every engine to it through prep *(user,
   2026-09-25: "test should validate the invariables, and then gate that the
   output of the script generator for all engines to correctly also have the
   origin to be 0,0,0 and all atoms are within cell boundary after that
   correction/check")*.

### 6.0h A frame set gets one offset

**A frame set gets one offset** *(`Structure.frame_at`,
[`model/structure.md`](?doc=model/structure.md) § 2.2e)*. The cell is a fact the frames share, and a
transport frame set promises identical electrode atoms besides
([`engines/transport.md`](?doc=engines/transport.md) § 2a.9). The offset is computed from frame 0 and
applied to every frame — frames 1…N state frame 0's offset, and where the
rule computed it the frame taken out says whose it is, `offset_by: "engine"`,
as a run's box does — so
no electrode atom moves between frames in the engine's coordinates either. A set that states
no cell shares no box: each frame's is derived from its own atoms (§ 4), while
it still takes frame 0's offset.

---

## 6.1 The frame contract — one gate, a state table, no silent frames

Six clauses, agreed with the project owner; every periodicity change conforms
to these or is a bug:

1. **The truth is the pair — and only the pair.** The `.xyz` (coordinates in
   the world frame) + `.molstruct.json` (`axis_kind`, `vacuum`, and *only
   user-explicit* `cell` / `engine_offset`) are the single source of truth.
   `resolved_cell` / `box_corner` / wire fields / UI displays /
   engine inputs are **computed views** and are never written back into the
   truth. (A resolved cell materialised into `cell` with the origin dropped
   is the violation this clause forbids.)
2. **One gate — one implementation, not one location.** One checker,
   `cell.check` (through `cell.resolve_and_check`), and one raising gate over
   it, `validate_periodicity`. The structure-returning exit
   (`ok_structure_response`) reports the checker's findings, with the
   geometry's, as `molbuilder validate` says them
   (`validation.structure_findings`), and the cell door
   (`apply_edit`) refuses on its errors; the doors that write or emit — the
   save, the export and the hand-over (`_shared.for_writing`),
   the emit path (`periodicity_checked_for_emit`) — run the gate (at the
   hand-over to Task setup it is *the cell gate*,
   [`web/handover-procedure.md`](?doc=web/handover-procedure.md) § 2.1). The codec's
   read runs neither (§ 8.2). § 8.1 lists them.
   The UI edits truth and renders views; emitters translate. **Nothing
   corrects state** — not even the gate (clause 1).
3. **The world frame belongs to the structure.** Atoms are authored relative
   to the world origin (composition convenience); the **cell is constructed
   around the structure**, never the structure moved into the cell.
4. **The state table.**
   **Containment is required only along NON-PERIODIC axes** — along a
   periodic axis, atoms outside `[0, cell)` are legitimate periodic images
   (the engine wraps them), so the gate never constrains that direction:

   | Stored state | Gate action |
   |---|---|
   | no `cell` | derived (§ 4); **vacuum authoritative**; nothing stored to judge |
   | explicit `cell` | the rule centres the atoms (§ 6.0); nothing stored; vacuum **reference-only**; `cell.unfittable` if they cannot fit |
   | explicit `cell` + an assigned origin | the person's, kept verbatim; vacuum reference-only; atoms it leaves outside or past a face are warned (§ 6.0, check 1), never moved |

   **No stated offset means the rule places the box** (§ 6.0): the placement
   lives in one place, `cell.engine_offset`, and the gate **validates and
   reports**; it writes nothing, so a save and a reload never change what was
   shown. `tests/test_periodicity_gate.py::TestTheStateTable::
   test_a_typed_cell_with_no_assigned_origin_stores_nothing_and_wraps_the_atoms`
   pins it.

   **Errors vs notices.** `ValueError` (HTTP 400 at the door) is raised only
   for a state that cannot be represented, or a value just typed on one of
   table B's two error rows; everything else is a notice — the gate reports,
   the user decides (§ 8.2, *The two verdicts*).

5. **Engine frames are one-way with provenance.** Emission places the
   truth in the engine's frame (§ 6.0: the cell at `(0,0,0)`, the atoms moved
   by `engine_offset`) through one door, and each deck's ENGINE-OFFSET block
   states the offset applied. There is **no automatic inverse**: run artifacts
   (trajectories, forces, restarts) stay in the engine frame, and the
   Results-tab viewer displays that frame verbatim, stating the engine's origin
   (offset 0) — a second, read-only truth (the record of what the engine
   computed), fed by the parser, never by the pair. A structure made from them
   carries that stated 0 back into the authoring workflow, and *Automatic* on
   the Modify card's Cell tab returns it to the rule.
6. **UI reads views, edits truth** — the § 7 split, plus: a gate notice is shown as
   [`science/validation.md`](?doc=science/validation.md) R2a and
   [`web/molview.md`](?doc=web/molview.md) § 6.8 say.

**The default vacuum gap** (clause 4's state table, its *no `cell`* row).
Vacuum has **three** states, not two, and the third is what makes the rule
sayable: `None` means *"I never chose
one"*, distinct from a chosen zero.

* **A vacuum is set** → it is used **verbatim**, on every axis, however
  small. You dictate what you want; a thin gap is *warned about*
  (`cell.vacuum_thin`) and **never overridden**.
* **Nothing is set** → every **isolated** axis gets **3 Å per side**, so a flat or
  linear molecule cannot make a zero-volume cell SIESTA would refuse to run. It is a
  default **gap**, not a minimum box length: 3 Å of empty space is 3 Å
  whether the molecule is 2 Å across or 200 Å, so a large molecule gets it
  too — a minimum length would raise a typed value and leave a large molecule
  with no gap.

Three properties make it safe:

* It is a **resolved value**, never written back (clause 1):
  `Structure.effective_vacuum()` supplies it, `struct.vacuum` keeps exactly
  what the user typed — or `None` — and the wire carries both (`vacuum` +
  `resolved_vacuum`).
* It is **never silent**: `validate_periodicity` emits an `info` notice on
  **every hand-over** naming the axes, the gap, and the resulting image
  distance.
* The rule centres the atoms in the box this sizes (§ 6.0), so the axis
  grows symmetrically and the molecule stays centred.

It is a **starting** gap, not a claim of physical adequacy — see the
thresholds in § 6.1a. Vacuum is meaningless on a periodic axis (the lattice
sets the length) and on a transport axis (its length is the device's — the
cell stated for it, or the atoms' span), so neither gets a default.

## 6.1a The decision matrices — how the box is made, and what is said about it

Two questions, two tables. Everything the Modify card's Cell tab sets or says is one or the other.

**A. What sets the box, per axis.** Read left to right; the first row that
matches wins. `extent` is the structure's bounding-box length along that axis.

| Explicit `cell`? | Axis kind | `vacuum` set? | Box length | Regime |
|---|---|---|---|---|
| **yes** | any | *ignored* | **the row you typed** | **manual** |
| no | `isolated` | yes (`v`) | `extent + 2v` | derived |
| no | `isolated` | **no** | `extent + 2 × 3 Å` | derived |
| no | `transport` | *never applies* | `extent` — the device meets its own image; a transport *calculation* refuses a structure that states no cell ([`engines/transport.md`](?doc=engines/transport.md) § 2a.9, I14) | derived |
| no | `periodic` | *never applies* | **refused** the moment the box is resolved — a periodic axis needs a real lattice, never a bounding box | — |

The one line to carry away: **an explicit cell demotes vacuum to
reference-only.** The single-field `vacuum` and `axis_kind` ops therefore
*reset to derived* — they clear the cell you typed, and their receipt says so
(§ 6.2). The Cell tab sends neither: its switch to *Derived* is that choice,
made on screen before the one Apply.

Two traps worth stating outright:

* **The periodic refusal is not at construction.** A `Structure` with a
  `periodic` axis and no `cell` builds fine; it raises when anything resolves
  the box. Every seam resolves the box, so it is never emitted — but a test that
  only constructs one will not see it.
* **An explicit `cell` with no stated `axis_kind` defaults to `periodic` on all
  three axes** — the imported-crystal reading. That silently changes two rules
  at once: vacuum stops applying (§ 2), and *containment stops being required*,
  because an atom outside a periodic box is a legitimate image. A molecule in a
  hand-typed box that should be checked for containment needs its axes marked
  `isolated`.

**Where the box sits, under any cell**, is § 6.0's: the atoms centred by the
rule, unless the structure states an offset — an origin the person assigned,
kept verbatim and warned about if it leaves atoms outside or past a face
(§ 6.0, check 1), or an engine's own 0.

**B. What is checked, and who hears it.** The verdict depends on **who is
asking** (§ 8.2, *The two verdicts*).

**Every row has a `where`, and it is the stable id.** Nothing keys on the
wording — notices carry the id on the wire exactly as `Issue` does, so a
reworded message never breaks a consumer and a *deleted* check always does.

**Notices are part of the contract, not decoration.** Every notice is the
wire row [`web/web-api.md`](?doc=web/web-api.md) § 1 defines, the gate's own
verdicts marked as conditions ([`web/molview.md`](?doc=web/molview.md) § 6.8).
`where` is the id because the conditions come from `cell.check` and a finding
must be identifiable without reading its prose; `about` is the subject, which
decides where it is shown. A notice carries no key marking a correction: the
gate corrects nothing. Callers surface notices; they never parse the message
text.

The first nine come from the one checker, `cell.check` (`molbuilder/cell.py`),
and reach **both** surfaces. The last four come from the validators: two from
the geometry's (`validation/geometry.py`), and two engine-specific, living with
the engine that knows them (`validation/siesta.py`, `validation/pyscf.py`).

| What is true | `where` | Load / modify | Generate |
|---|---|---|---|
| No vacuum set; the default gap is sizing the box | `cell.vacuum_defaulted` | `info` | `info` |
| A vacuum you set is inert, because you typed a cell | `cell.vacuum_ignored` | `info` | `info` |
| Atoms outside the box along a non-periodic axis, under a fixed origin, whoever fixed it (§ 6.0 — the rule's own placement cannot leave one; that is `cell.unfittable`). The message names them, per axis, and says the origin is fixed and every calculation keeps it | `cell.atoms_outside` | `warn` | `warn` |
| Atoms past a face along a PERIODIC axis they would fit along — images the engine wraps, put there by a stated origin (§ 6.0, check 1: the rule centres a span that fits). The message names them, per axis, says the origin is fixed and every calculation keeps it, and its way on *Automatic*, the structure's centre aligned with the cell's | `cell.origin_past_periodic_face` | `warn` | `warn` |
| Structure longer than the cell along a PERIODIC axis — atoms past a face for any origin, images the engine wraps: a crystal written with whole molecules (§ 6.0, check 1) | `cell.beyond_periodic_face` | `warn` | `warn` |
| Box has **no volume** (`det ≈ 0`) | `cell.no_volume` | `warn` | **error — no script** |
| Structure longer than the cell along a non-periodic axis — no corner can fit it, and the molecule meets its own image there (§ 6.0, check 1) | `cell.unfittable` | `warn` | `warn` |
| Left-handed cell (`det < 0`) — SIESTA takes the volume's absolute value (`volcel.f`) and runs it | `cell.left_handed` | `warn` | `warn` |
| A `periodic` axis with no lattice | `cell.unresolvable` | `warn` | **error — no script** |
| Vacuum below the advisory threshold (below) | `cell.vacuum_thin` | `warn` | `warn` |
| Measured image distance under 6 Å | `cell.image_distance` | `warn` | `warn` |
| Cell volume under 3 × the atoms' bounding volume, on a box vacuum on all three axes (§ 2) | `cell.volume` | `warn` | `warn` |
| A repeating axis into a **gas-phase** PySCF script | `cell.periodic_in_gas_phase` | `warn` | `warn` |

**The advice rows are asked of an engine that computes in a cell** (§ 2.1,
`cell.box_findings_for`). PySCF computes a cluster
in free space and its box only places the atoms (§ 6.0), so of the `warn` and
`info` rows it hears one, `cell.periodic_in_gas_phase`. The **two error rows
are every engine's**: a box nothing can be placed in, refused on every road
(§ 2.1, § 8.2).

**A box with no volume is refused in one sentence, the checker's** — at every
edit (once, on its result, an edit that clears a stated cell saying so first)
and at every deck (by `to_engine` where the atoms cannot be placed at all, else
by the settings gate before a line is written), and a load reports it — naming
the flat side and the way out that side takes: a stated cell's row is given a
length; a box sized from the atoms is flat along an isolated axis only where
the vacuum set there is about 0, so a vacuum is set there; along a transport
axis vacuum does not apply (table A), so the way out is a cell stated for that
direction or another kind. A transport calculation's citation asks the same
verdict and refuses in its own words, which name the cited pair or run
([`engines/transport.md`](?doc=engines/transport.md) § 6.2, *What each hop does to the BOX*).

**One severity, two verdicts.** The rows above carry *one* severity, and the
door decides what it costs: `report()` raises on `error`, so a generating door
refuses; a loading or modifying door reports the same finding as a warning so
the structure still opens and can be fixed. Nothing is softened — it is the
same finding answered to a different question.

**A value you have just typed** on one of the two error rows is refused
outright (HTTP 400), because the field's whole subject is that value and a good
one entered next is accepted; a *file* holding the same state opens and reports
`cell.no_volume`, since a load that refused would leave it unfixable. A 400 is
kept for that, and for a state that cannot be represented at all (§ 8.2, *The
two verdicts*).

**The two thin-gap checks, in one currency.** They look like duplicates and are
not — they measure a *setting* and a *result*, and the bridge is one line of
arithmetic:

> **Vacuum is per side. The gap between periodic images is twice it.**

`cell.image_distance` measures the real thing directly: the closest approach
between any atom and any atom in a neighbouring cell. Along `z` in an orthogonal
box that is `(top − max z) + (min z − bottom)` — the empty space below the
molecule plus the empty space above it, which is what an atom actually crosses
to meet its image. In a *derived* box the molecule is centred, so this comes out
at exactly `2 × vacuum`; in a *manual* box, or one with a hand-set origin, it
does not, and only the measurement is trustworthy.

| Check | Asks about | Warns below | Same thing in the other currency |
|---|---|---|---|
| `cell.vacuum_thin` | the vacuum you **set** (or defaulted to) | 8 Å per side, 25 Å charged ([`engines/siesta.md`](?doc=engines/siesta.md) § 4) | an image gap of 16 Å / 50 Å |
| `cell.image_distance` | the gap **achieved**, measured from the atoms | 6 Å image gap | 3 Å per side |

So they are **nested, not contradictory**: `vacuum_thin` is the *advice*
(converged isolated-molecule work wants a generous gap), `image_distance` is the
*alarm* (below this, images are demonstrably interacting). A 4 Å-per-side box
trips the advice and not the alarm — correctly. The **3 Å default trips only the
advice**, which is the honest reading of a starting value: well-formed, not yet
converged.

`cell.vacuum_thin` is skipped entirely in the **manual** regime. Vacuum is
reference-only there, so reporting it would be a number that never reaches the
calculation — a molecule in a hand-typed 30 Å box would be told its vacuum is
thin. On a typed box `cell.image_distance` is the check that means anything.

## 6.2 The unified periodicity door — the regime model

**Python owns every metadata change; the JS only calls.** One endpoint —
`POST /api/structure/periodicity`, body `{structure, op, payload}` — serves every
button of the Modify card's Cell tab; one module (`molbuilder/periodicity_gate.py`) owns
`apply_edit(struct, op, payload) → (struct′, notices)`, which refuses an edit
whose result the one checker, `cell.check`, calls an error, and writes the box
through the structure's derive door, `Structure.replace` — one write per edit,
checked by the one validator; never a field by hand, never the validator called
from outside the module ([`model/structure.md`](?doc=model/structure.md) § 0.1). Uniform response:
the structure in the one shape every door answers with ([`web/web-api.md`](?doc=web/web-api.md) § 1)
— its box in its `metadata`, the box resolved beside it (`resolved_box`), its
`info` — and `notices[]`; the client reads it through the one translator a
load's answer goes through and renders the views; it never computes. `molbuilder describe --vacuum` is the `vacuum` op through the
same door: it prints the receipt and refuses where the Cell tab refuses.

**Two regimes, explicit transitions.** In the **derived** regime,
`{structure size, vacuum, axis_kind} ⇒ {cell, origin}` are computed views.
An explicit cell enters the **manual** regime: vacuum demotes to
reference-only, and the atoms are centred in it unless the person assigns the
box's origin (§ 6.0). Editing an **upstream** parameter never
silently contradicts downstream state — it resets it, loudly:

| op | Contract behaviour |
|---|---|
| `vacuum` | **Resets to derived** (explicit cell + assigned origin cleared; the boundary moves, and the receipt says so — the Cell tab reaches this only through its *Derived* switch and the `block` op). Refused while an axis is periodic (a bbox is not a lattice — make the axis isolated first or edit the cell). |
| `axis_kind` | Same reset-to-derived when the new kinds are non-periodic. Switching **to** periodic keeps an existing explicit cell (respected) or is refused when there is none. |
| `cell` | Explicit: **keeps an assigned origin** (containment-warned); with none, the rule centres the atoms and nothing is stored. `null` = back to derived, and an assigned origin goes with the cell (refused on a periodic axis). |
| `box_corner` | Assigns the box's origin at the corner typed or picked — stored as `engine_offset = −corner` — **on a typed cell only**. Kept as typed; an atom it leaves outside or past a face is warned (§ 6.0, check 1). `null` = **Automatic**: the offset is cleared and the rule centres the atoms again. |

Coordinate rewrites are not a periodicity edit: emission places the atoms
where the engine gets them and records the offset (§ 6.0), so nothing on the
Cell tab moves atoms.

**Frame ownership by tab.** Only the Molbuilder tab edits the pair. Every
viewer draws the coordinates of the structure it shows — the design
coordinates on a calculation page, the engine's on the Results tab — with the
box at `−engine_offset`; none computes an engine-shifted copy.

## 7. Frontend surface (JS / user) — display vs edit

> **The Cell tab's origin is § 6.0's** *(decided 2026-09-25)*: the Modify
> card's origin group sets the offset the structure STATES — three numbers, or
> one picked atom, on a typed cell only — and blank, or *Automatic*, is the
> rule. MolView's Cell page shows where the box is drawn, the server's
> `box_corner`; nothing in the browser works a corner out.

Two coupled views of one `(cell, engine_offset, axis_kind, vacuum)`, with a
strict split between showing and writing.

> **The one-onChange update contract.** The canvas store's
> `onChange` is the SINGLE channel through which every downstream view
> updates — automatically, with no consumer-triggered redraws:
>
> - **Pull consumers** (DOM widgets: the Cell page, the panel) re-read the
>   store's accessors on every notify.
> - **Push consumers** (the render pipeline) are driven *from inside the
>   channel*: the data model's one subscription diffs the engine-facing
>   `{lattice, origin}` and hands changes to the geometry tier
>   (the render engine's `scene.cellBox` → the embed's `setCell`) — a box move with atoms,
>   animation, and selection untouched; full structure loads ride the
>   existing `setData` push.
> - **Private snapshots are caches, and this channel is their ONLY
>   invalidator.** The render engine's `scene.cellBox` holds a copy for
>   rendering; any new derived view MUST either re-read the store on notify
>   or be updated by the channel. A snapshot added without wiring its
>   invalidation is the stale-box bug: the Cell page shows one box while the
>   3D box draws a copy nothing refreshed.

**Display (read-only) — the MolView "Cell" page.** The MolView panel has three
switchable pages, Selection, Cell and Metadata ([`web/molview.md`](?doc=web/molview.md) § 8.1). The Cell page is **display-only**: it
shows the regime (a typed cell, or a box derived from the atoms), vacuum, the
unit cell as a 3×3 matrix (non-orthogonal-ready), where the box is drawn — the
server's `box_corner` — and `axis_kind` per axis. Each field pairs what the
structure itself says (`getUnitCell`, `getUnitCellOrigin`, `getAxisKind`,
`getVacuum`: null where it says nothing) with the box as it will be used
(`getUnitCellInfo`), so the page tags a value "(default)" exactly when the raw
read is null -- the origin excepted, whose row says *(Automatic)* or *(fixed)*
([`web/molview.md`](?doc=web/molview.md), the Cell page's rows). **MolView never writes**; it mirrors the in-memory data, and the
findings the gate returns are drawn under its Cell rows ([`web/molview.md`](?doc=web/molview.md) § 6.8).

**Edit (write) — the Modify card's Cell tab** (`modify/periodicity.js`). Editing
lives in Modify, not MolView. A switch at the top chooses the regime —
*Derived from the atoms* or *An explicit cell I set* — and the panel shows only
the fields that regime uses: the vacuum under a derived box, the unit cell and
the origin under a typed one. **A box derived from the atoms is refused on a
periodic axis**: Apply with *Derived from the atoms* while an axis is periodic
is refused in one sentence, *a periodic axis needs an explicit cell — a derived
bounding box is not a lattice* (`periodicity_gate._apply_block`,
`PERIODIC_NEEDS_A_CELL`), and the note under *An explicit cell I set* says a
periodic axis needs that regime. A transport axis under a derived box is sized
from the atoms' span (§ 6.1a, table A). Editing STAGES; nothing reaches the structure
until **one Apply** sends the whole cell as the gate's `block` op (§ 4.1)
through `molview.data.commitPeriodicityOp` — one POST to the unified door
(§ 6.2), whose returned truth the client adopts verbatim (Python owns the
change; the JS calls and renders). A refusal — the gate's own sentence, or the
page's own for a half-typed origin (below) — is said in the message bar, and an
Apply that lands takes it down, as a save that lands lowers the save warning
([`web/notifications.md`](?doc=web/notifications.md) § 3). The origin group sets the offset the structure
states (§ 6.0): three numbers or one atom, and blank is *Automatic*, the
structure's centre aligned with the cell's centre, the group's heading saying
*(Automatic)* — a fixed origin is said by the box's check below, headed *Cell
origin fixed*; a half-typed origin is refused before it is sent. **While the
structure states an origin** — fixed, whoever fixed it — **the box's check
stands in the panel**, headed *Cell origin fixed*, on either kind of box:
beside the origin boxes under a typed cell, and alone under a box sized from
the vacuum, which states an origin only as it came with its coordinates (a
PySCF result's, the engine's `0`; a later frame of a frame set's) and has no
origin boxes. It says *All atoms are inside the cell*, or the box's
own findings that atoms lie outside it or past a face (the structure's
`outside`, `cell.outside_said`: the server's sentences, drawn by the one
findings renderer, never reworded), with **Centre the atoms** — the
calibration: one click sets the origin to *Automatic* and applies, the panel's
one commit. Under *Automatic* the rule centres the atoms and
nothing is drawn there. *Automatic* changes no lattice vector, only where the
atoms sit in the cell, on any cell — it works in fractions of the lattice
vectors (§ 6.0) — and the box redrawn around the atoms is the check a person
sees. Nothing waits on it: Apply goes as set, and the save reminds before it
writes ([`web/tabs.md`](?doc=web/tabs.md) § 6) *(the user, 2026-12-09: "the
notification also show up in that cell operation panel/tab/card"; 2026-12-10:
"after the correction/calibration, the user should have a chance to visually
validate and also checking of all atoms to be within the cell boundary should
be provided")*. Every value shown
or re-sent is rounded once, at the 6th decimal — half the hand-off's 1e-6 Å
tolerance, so a re-sent box never moves an atom past a face.
**Only the Molbuilder tab has this editor**: the other tabs mount MolView
read-only and carry no periodicity controls.

**Two gestures take a value off the structure instead of out of the keyboard**
*(user, 2026-08-30: "allow the 3dmol to select two atoms that defines the
selected axis ... the same for the cell origin")*. They are **stagers, not a
second door**: each writes into the same inputs a user could have typed, and
Apply remains the only thing that commits. No new route and no new op — two
atoms are a row of `cell`, one atom is the origin, and the arithmetic is vector
subtraction on coordinates the browser already holds.

| Gesture | Needs | Writes into |
|---|---|---|
| **Use picked atoms** beside the axis chooser | the first **two** atoms picked with the ruler | that row of the 3×3, as `second − first` |
| **Set** beside *Length* | a row with a direction | the same row, rescaled to the stated length — the spacing between periodic images, set without touching the direction |
| **Add** beside the axis chooser | a length in Å | that row, lengthened by it, its direction kept — the result said before it is pressed |
| **Use picked atom** beside the origin boxes | the first atom picked with the ruler | the three origin boxes, as that atom's position |

Under them a line says how far the whole structure reaches along the chosen
axis — a reference number nothing applies; how it is measured is
[`science/junction-cell.md`](?doc=science/junction-cell.md) § 6.1, step 2.

**The order of the two atoms is the answer, not a detail.** The axis runs from
the atom picked *first* to the atom picked *second*, so picking the same pair the
other way round **negates that axis** — which is the way out of a mirrored
cell, which `cell.left_handed`'s note names (below), and the reason the pick order is read rather than the sorted selection.

**They read the ruler's picks, in order** *(user, 2026-08-31: "having
selection and this function overlapping seems functionally wrong")*. The
ruler's track is ordered by construction, where a selection is a set, so the
order that decides an axis's sign is there to read; the ruler holds up to three
picks and the gestures take what they need from the front. Reaching the Cell
tab turns measuring on ([`web/molview.md`](?doc=web/molview.md) § 11.6), so a click there picks. The
buttons say so, *Use picked atoms* and *Use picked atom*. Picking three atom
pairs makes a mirrored cell about half the time; the cell is applied as
picked, and the one checker's `cell.left_handed` note, under the Cell rows,
says it with its way out — the tab judges nothing of the box itself.

---

## 8. Persistence + the data-flow loop

`cell`, `engine_offset` with its `offset_by`, `axis_kind`, and `vacuum`
persist in the `.molstruct.json` sidecar (`pbc` is not written at all — § 2.0a; the file's header and versions are in
[`model/structure-molstruct.md`](?doc=model/structure-molstruct.md) § 1–2). Periodicity flows one way, read at each stage:

```mermaid
flowchart TB
    DS[".xyz + .molstruct.json<br/>(cell / engine_offset / axis_kind / vacuum)"]
    GATE{{"cell.check (ok_structure_response)<br/>CHECKS, never corrects"}}
    MV["MolView: cell wireframe + box at the server's box_corner"]
    FDF["fdf generator: LatticeVectors (from resolved cell),<br/>atoms placed by cell.to_engine (+ ENGINE-OFFSET block)"]
    TR["transport: reads the cited Structure.cell + axis_kind"]
    OUT[".fdf → run → SIESTA .out/.XV (cell)"]
    PARSE["parse/ → StructureResult.cell → back into a dataset"]
    DS --> GATE
    GATE -->|"structure unchanged"| MV
    GATE -->|"notices: the finding + about"| MV
    DS --> FDF
    DS --> TR
    FDF --> OUT --> PARSE --> DS
```

### 8.1 Where the gate runs, and in what order

Every structure MolView draws has already passed the gate; **MolView itself
checks nothing.** The checks are server-side only:

| # | Seam | Trigger | What happens to its answer |
|---|---|---|---|
| 1 | `StructureCodec.load` | reading the pair from disk | **nothing — reading does not judge** (§ 8.2): raising would make a file with an unusable box unopenable and so unfixable. The structure it produces is checked at seam 2, on the way out, where the answer can carry the verdict |
| 2 | `_shared.ok_structure_response` | **every structure the server sends the browser**: `/api/build/load`, `/api/build/molecule`, and the seven `/api/modify/*` ops | notices ride out with the structure |
| 3 | `/api/structure/periodicity` — what arrived | an edit from the Modify card's Cell tab arrives | **not checked** — this is the page a bad box is repaired on, and refusing what arrived would leave it unfixable |
| 4 | `apply_edit` — the result | once, at the edit's exit, whatever the op | an error **refuses** the edit (400), in the checker's sentence — after *this edit would clear the cell the structure states* where it would |
| 5 | `/api/structure/periodicity` — the answer | the edit has been applied | the box's conditions **returned** through seam 2 — these describe the box the user now has |
| 6 | `_shared.for_writing` — the save (`build._write_structure`), the export, the hand-over | a structure written for a person | an error refuses (400); notices returned |
| 7 | `_shared.periodicity_checked_for_emit` | a tab emits a job | the checked structure is what the emitter uses; its notices are dropped, and nothing on that path carries them ([`web/molview.md`](?doc=web/molview.md) § 6.8) |

**Seam 2 is why "always checked" is not a rule anyone has to remember.** It is
the single return path of every structure-returning route, so the check is in the
code's shape rather than in each author's care: an op that says nothing has been
checked and had nothing to say.

**The 3 → 4 → 5 order is the whole reason a corrected box reports as corrected.**
The check that reaches the user runs on the *result*, after the edit — not on the
request that asked for it. Reporting what arrived instead would tell a user who
has just fixed their box that it is still broken.

**Every edit follows one procedure, and the check is on its result.** An edit
is checked like a load: whatever the op — an atom moved outside the box, the
atom holding a clearance deleted, the structure translated — its answer
carries what is now true of the box. MolView sends and adopts; the server does
everything between:

```
gather   the master copy + the current frame's coordinates + the selection   (MolView)
rebuild  the server reconstructs the Structure from the body
apply    the op transforms it                         -> receipts
settle   explicit cell -> kept verbatim
         derived  cell -> recomputed from the new positions, at read time
check    validate the RESULT                          -> conditions
answer   one envelope: the new structure + both sets
adopt    one settle: master copy, history, selection, notices — together   (MolView)
```

- **`settle` needs no code.** `resolve_cell` (§ 4) rebuilds a derived cell on
  every read, so it follows the atoms by construction; an explicit cell is
  returned untouched — which is precisely the case where atoms can end up
  outside it, and precisely what `check` reports (`ok_structure_response`'s
  docstring says so).
- **The check is in the return path, not in the ops** (seam 2): an op cannot
  answer without passing it. Pinned by `TestEveryOpIsChecked`
  (`tests/test_periodicity_gate.py`): each op is handed a structure already
  outside its typed box and must say so, and the op list is read from the app's
  own route table, so an op added later fails the test until it is covered.
- **The data and its verdict land in one settle** on the browser's side — why,
  [`web/molview.md`](?doc=web/molview.md) § 6.8.

**A cell edit's conditions describe the box it made**, because a surface that
sometimes shows a false warning is a surface people learn to ignore. The
periodicity door does not check what arrived (seam 3); it applies the edit and
answers through the same return path (`api_periodicity`,
`web/blueprints/build.py`):

```
new_struct, receipts = apply_edit(struct, op, payload)   # what the edit DID; a box nothing can be done with is refused here
seam = box_seam_notices(new_struct)                      # what the boundary does to the crystal
ok_structure_response(new_struct, before=struct, extra={"notices": receipts}, found=seam)
    # receipts (a first outdated record's among them), then cell.check on the
    # result, then the seam, then the geometry's advice
```

**Receipts first, then conditions** — what you did, then what holds (the row
order, [`web/web-api.md`](?doc=web/web-api.md) § 4's `/api/structure/periodicity`
row). `apply_edit` does not report containment itself: that is a condition,
answered once, by the check — saying it in both places would put the same fact
in one answer twice, in two wordings. Pinned by
`test_a_fixed_box_is_not_still_reported_as_broken` and
`test_a_condition_is_reported_once_not_twice` (`tests/test_periodicity_gate.py`).

### 8.2 One way in, and two verdicts — the contract (decided 2026-08-03)

**Every structure enters the same way, whatever door it knocks on.** Three things
can carry a box — the `.molstruct.json` sidecar on disk, the deck's
ATOM-METADATA block ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 3.4) recovered from a run's
input script, and the metadata inside a structure envelope (the wire dict,
[`model/structure.md`](?doc=model/structure.md) § 2.1) — and which one
carried it never decides whether the box is checked.

**The sequence, in this order, with no step optional:**

| # | Step | Rule |
|---|---|---|
| 1 | **Get the geometry** | from exactly ONE source: a file path, raw text, or a structure envelope. A request carrying two is a caller mistake and is refused — never silently resolved by precedence |
| 2 | **Apply the facts that travelled with it** | at most ONE metadata document — a sidecar *or* a deck's ATOM-METADATA block, never both. Applying is whole-replace, so a second document does not merge with the first, it erases it |
| 3 | **Check once, at the end, on the structure** | never on the field the box arrived in. This is what makes the route irrelevant: whichever of the three carried it, the same check sees the same assembled structure |
| 4 | **Answer** | refuse or report — see below |

Step 3 is the load-bearing one. A check attached to a *field* only guards the
callers who use that field; a check attached to the *structure*, immediately
before the door answers, cannot be walked around. It is the same property that
makes seam 2 work for the seven edit ops.

#### The two verdicts, and what decides which

**What the request is FOR decides what a bad box costs**, not which door it came
through and not who stated it:

| The request is… | A bad box | Why |
|---|---|---|
| **generating something you would run** — a SIESTA `.fdf`, a PySCF script, a transport or spectra job, an exported document | **refused**, HTTP 400, with the reason | these parameters have to be right. There is nothing to gain from emitting a calculation whose box is impossible; it would only fail later, further from the cause |
| **loading or modifying a structure** — opening a file, restoring a tab, any of the seven edit ops | **reported**, with the structure, as a warning | the user needs to see the problem to fix it. A load that refused would leave a structure with a bad box unopenable, and so unfixable — you could not get it on screen to correct it. Fix it on the Modify card's Cell tab, and it is checked again |

The one sub-case worth naming: **the Modify card's Cell tab itself refuses the
value you type**, on table B's two error rows (`cell.no_volume`,
`cell.unresolvable`). It is a modifying door, but its whole subject is that
value, so the refusal is immediate feedback on what was just typed rather than
a block on getting work done — and a good value entered right after is
accepted. You are never stuck. So a `0` vacuum on a flat axis is rejected at
the keystroke, while a *file* holding that state opens and reports
`cell.no_volume`.

**At the periodicity door, then, `ValueError` (HTTP 400) is raised only** for
that typed value and for a state that cannot be represented at all: a box with
no volume (§ 6.1a), a periodic axis with no explicit cell, a malformed
payload. Everything else — a mirrored cell, a cell shorter than the atoms,
atoms an origin the person assigned leaves outside the box — is a notice: the
gate reports, the user decides.

In code the split is two seams, and neither applies anything — the box rides
in with the structure, in the envelope or the pair:

- `ok_structure_response` (seam 2) — the loading and modifying doors: it
  reports what `cell.check` finds, through `validation.structure_findings`,
  on the way out.
- `periodicity_checked_for_emit(struct)` — checks only. Every emitting door
  uses it; the refusal becomes the door's 400 through one app-level handler.

#### Reading does not judge (and why that is safe)

**A file whose sidecar holds an unusable box opens**: the Modify card's Cell tab is the one
place a box can be corrected, and it cannot be reached without the structure
on screen.

**Nothing is left unguarded by it**, and this was measured rather than
assumed. What must never happen is a *calculation* built on an impossible box,
and that is refused at every door that would act on one:

| Door | What it does with a box with no volume |
|---|---|
| `StructureCodec.load` — opening a file | opens it; says nothing (the answer reports, at seam 2) |
| `script_emit.render_deck` — every deck, SIESTA's and PySCF's | **refuses** — `validate()` calls it an `error`, and `render_deck` runs `report(validate(…))` before a line of the deck exists |
| `/api/build/preflight` · the hand-over to Task setup · transport · export | **refuses** — 400, at the request seam |

So the CLI is protected too, by the validator rather than by the reader: a
box with no volume is an error-severity finding, and `report()` raises on any
error. That is the project's ordinary rule — *block only what is physically
impossible* — doing exactly the job it exists for.

#### The report has to arrive

A reported problem the user never sees is the same as no check at all, so the
sentence the server wrote is carried to the screen **unchanged**: these messages
carry numbers — determinants, per-axis clearances — that only the server
computed, and rewording would put a second author on a sentence one of them can
write. MolView draws it in the viewer's own panel, marked as a warning
([`web/molview.md`](?doc=web/molview.md) § 6.8: a cell notice goes under the Cell rows, everything else
above the atom list).

**Loading a structure:**

```mermaid
sequenceDiagram
    participant U as user
    participant C as StructureCodec
    participant D as the load door
    participant G as cell.check (through ok_structure_response)
    participant M as MolView
    U->>C: open a .xyz
    C->>C: read coordinates
    C->>C: apply the .molstruct.json sidecar<br/>(regions, frozen_atoms, cell, engine_offset, axes, vacuum)
    Note over C: reading does not judge (seam 1, § 8.2)
    C-->>D: the structure
    D->>G: check what is about to be sent (seam 2)
    G-->>D: the same structure, plus notices
    D-->>M: structure + notices, in one answer
    M->>M: draw, and show the notices (web/molview.md § 6.8)
```

**Editing the cell:**

```mermaid
sequenceDiagram
    participant M as MolView
    participant D as the periodicity door
    participant E as apply_edit
    participant G as cell.check
    participant R as ok_structure_response
    M->>D: the whole structure + op + payload
    D->>E: apply the op — what ARRIVED is not checked
    E->>G: check the RESULT, once
    G-->>E: an error refuses the edit (400), in its sentence
    E-->>D: new structure + RECEIPTS (what the edit did)
    D->>R: answer with it (seam 2)
    R-->>D: + CONDITIONS (what is now true)
    D-->>M: post-edit cell block + receipts + conditions
    M->>M: adopt the block, show the notices on the Cell page
```

**The metadata is checked by the same pass, not a separate one.** The sidecar's
`regions` — every label, `frozen_atoms` among them — and its periodicity fields
are applied to the structure *before* the gate sees it (step 3 above), so the
gate always checks an assembled structure rather than a half-built one. A
sidecar whose labels name atoms that do not exist is refused earlier, by the
sidecar reader ([`model/structure-molstruct.md`](?doc=model/structure-molstruct.md)); the gate's subject is the box.

**When does it take effect? It does not.** The gate changes nothing — clause 1 —
so "takes effect" is the wrong question for it. What takes effect is what the
user did. The gate only says whether the result is sound, and that answer
reaches the user as a notice or not at all.

Downstream read points (host-side via `parse/`): a `.xyz` reads its
`.molstruct.json` sidecar; a SIESTA `.out`/`.XV` gets its cell from
`parse/` → `StructureResult.cell`; a `.fdf` from `parse/` (its `LatticeVectors`
block). The MolView module never parses — the host supplies the resolved cell.
