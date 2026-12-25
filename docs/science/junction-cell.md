# The junction cell along z — why the box needs one more layer spacing

**Role:** contract
**Domain:** science
**Companions:** [`model/structure-periodicity.md`](?doc=model/structure-periodicity.md)
(the `cell` / `axis_kind` fields this decides a value for — § 4 `resolve_cell`,
§ 5 capture-at-construction); [`engines/transport.md`](?doc=engines/transport.md)
(the TranSIESTA invariants that read this geometry, its § 5: I8, one k-point
along z on the device; I9, the leads' many k-points along z, a lead being a
periodic bulk run; I10, the lead's geometry the device's electrode layers;
I12, no vacuum where the crystal continues); the Modify card's **Cell tab**,
on the Molbuilder tab, is where $c$ is set (§ 6).

When you flank a molecule with two metal slabs, something has to decide how long
the box is along z. Get it wrong by one layer spacing and the crystal either
collides with itself or grows a contact no metal has. This document is the rule,
the numbers behind it, and what each choice costs.

**The rule in one line:** for a boundary that continues the crystal, the box
along z is **$z_{\mathrm{span}} + d$** — the atoms' extent plus **one interlayer spacing of
the electrode crystal** — never the extent alone.

**Who applies it.** It is the number a person sets on the Modify card's Cell
tab after measuring $d$ with the ruler (§ 6); no builder adds it behind them.
§ 1–§ 5 say what the right value is and why (§ 2a–§ 2c: which metals, the cell
shapes, measuring $a$ from your own run); § 6 says how you set it.

---

## 1. Why the extent alone is wrong

A periodic box repeats. If $c = z_{\max} - z_{\min}$, then the bottom atom's image in
the next cell sits at $z_{\min} + c = z_{\max}$, the top atom's height — **exactly on
top of it**, at zero distance, where the two layers are stacked alike, and SIESTA
stops with an error, rightly; on a 3n-layer (111) slab it lands $a/\sqrt 6 \approx 1.66$ Å
beside it instead, still far closer than any bond.

This is not a new class of mistake. [`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) § 3 already states
it for the *in-plane* axes:

> **Wrong size.** For a slab with in-plane spacing $d$ and $m$ repeats, the true
> period is $m \cdot d$, but the atoms' bbox is $(m-1) \cdot d$-ish — short by ~one spacing,
> non-commensurate; tiling it overlaps/gaps atoms at the seam.

The same sentence applies verbatim to z. An atoms' extent is a **bbox**, and
§ 3's headline is that a bbox is "categorically not a lattice". The fix is the
one the same doc implies: add back the spacing the bbox dropped.

---

## 2. The spacing, per surface

$d$ depends on which plane faces the molecule. For an fcc metal with cubic
lattice constant $a$:

| plane | interlayer spacing $d$ | Au, $a = 4.0782\ \text{Å}$ (exp. [Wyckoff1963]) | Au, $a = 4.157\ \text{Å}$ (PBE [Zhang2018]) |
|---|---|---|---|
| (100) | $a / 2$ | 2.0391 Å | 2.0785 Å |
| (110) | $a / (2\sqrt{2})$ | 1.4419 Å | 1.4697 Å |
| (111) | $a / \sqrt{3}$ | 2.3545 Å | 2.4000 Å |

These are not asserted — they were checked against the slabs ASE actually
builds, and agree to six decimals. Note that ASE's surface builders return
`cell[2][2] = 0` for a slab (`pbc = [True, True, False]`), so **there is no
z-period to copy from ASE**; it has to be computed.

### 2.1 The three rows are one rule

They look like a table of special cases and they are not. The spacing is the
cubic $a / \sqrt{h^2 + k^2 + l^2}$ evaluated at the **first *allowed* reflection**
along that direction — because a centred lattice has planes between the ones
the Miller indices name, and the real repeat is the closer one.

**fcc allows $h, k, l$ all of the same parity.** So:

| plane | parity | first allowed | $d$ |
|---|---|---|---|
| (111) | all odd → allowed as written | (111) | $a / \sqrt{3}$ |
| (100) | mixed → forbidden | (200) | $a / 2$ |
| (110) | mixed → forbidden | (220) | $a / (2\sqrt{2})$ |

That is why (100) is $a/2$ and not $a$, and (110) is $a/(2\sqrt{2})$ and not
$a/\sqrt{2}$. **bcc allows $h + k + l$ even**, which is why its close-packed plane
is (110) where fcc's is (111) — the same rule, a different centring.

**Where it lives.** `cell.interplanar_spacing(system, plane, a)` and
`cell.nearest_neighbour_distance(system, a)`, beside `bulk_z_period` and
`detect_layers` which *measure* the same quantity off atoms. Putting the
prediction next to the measurement is what makes them comparable, and
`test_cell.py` asserts predicted == measured on a real ASE slab for all three
surfaces — a check neither half had while the arithmetic lived in two places.

A crystal system with no rule here **refuses** rather than answering with the
cubic formula: hexagonal needs $c/a$ and Miller–Bravais indices, and a
plausible wrong number is worse than no number.

**It is the backend's, and only the backend's.** The slab panel asks
`GET /api/modify/spacings` and carries no spacing of its own, so it cannot
show a table short of a row.

### 2.2 Which `a`: the references, the build's default, and a spacing that names its own *(user, 2026-09-22)*

$a$ comes from `molbuilder/data/fcc_lattice.json` — `a_experimental` and
`a_pbe` per metal, plus whatever the person types. Which columns are the
references, and the word each is shown by, is one list
(`modify.LATTICE_REFERENCES`): the spacings route reads it, the lattice notes
name it, and the Slab panel's choices are it, answered by `GET
/api/modify/meta` as `lattice_references`. **The first is the build's
default** — what `add_slab` builds with when no constant is stated (the command
line's `--electrode` without `--lattice-constant`), and the reference the panel
starts on — so the list's order is a choice, not a listing; a spacing has no
default (below). The table's PBE column is cross-checked against
[Csonka2009] for Cu, Pd and Ag. A constant measured in someone's own setup belongs to **one
run**, and is read from there, never kept in the table (§ 2c).

**Every door that returns a spacing requires the reference explicitly** — the
word `experimental`, the word `pbe`, or a number. There is no default. The two
references differ by ~2% for gold, which is enough to strain a junction, so a
silently-chosen one produces an answer that cannot be checked without reading
the source. The gap must use **the same $a$ the slab was built with**, which
is why the derivation reads the built slab rather than a table. A transport
calculation's lead must use the same $a$ as the device too: a 1–2 %
lead/device lattice mismatch is exactly what invariant I10 exists to prevent
([`engines/transport.md`](?doc=engines/transport.md) § 5), so for a PBE run
that means `a_pbe`, not the room-temperature experimental value.

**The table is read whole or refused, never half-read.** The package's
`fcc_lattice.json` is the one table (`molbuilder.data_dir`;
[`execution/architecture.md`](?doc=execution/architecture.md) A10: a path
resolves against the one place its spelling names, never by searching); one
that does not read — a syntax error, a missing `metals` key, not v3 — is
refused by its path. A lattice constant of your own comes from your relaxed
bulk run (§ 2c).

---

## 2a. FCC only, and which metals

The builder makes **face-centred cubic** slabs and nothing else: `Ag`, `Au`,
`Cu`, `Ni`, `Pd`, `Pt`. The list is closed, so the UI dropdown and the Python
API cannot drift apart, and an element outside it is refused by name rather
than built wrong.

**Why the restriction is real and not a gap to fill in passing.** Everything
this document says about a seam is fcc arithmetic: the stacking period (§ 3.1)
is 3 on (111) and 2 on (100)/(110) *because* of the ABC stacking; the registry
step is $a/\sqrt{6}$ on fcc(111); the spacings in § 2 are $a/\sqrt{3}$, $a/2$,
$a/(2\sqrt{2})$. A bcc or hcp metal has a different period, different registries and
a different set of low-index surfaces, so it is not a table entry — it is a
second set of rules with its own seam conditions.

**What a bcc/hcp electrode would need**, if it is ever wanted: its own spacing
and period rows in § 2 and § 3.1, its own registry step for the seam classifier
(`cell.classify_seam`), and — for hcp — a $c/a$ ratio, which fcc does not have.
Until those exist the honest answer is a refusal that says so.

## 2b. The cell shape is not a free switch

The slab builders take an `orthogonal` flag, but on two of the three surfaces
there is nothing to choose. Measured against ASE, not assumed:

| plane | `orthogonal = False` | `orthogonal = True` |
|---|---|---|
| (100) | **not available** — ASE raises `NotImplementedError` | always |
| (110) | **not available** — ASE raises `NotImplementedError` | always |
| (111) | always | only when `n` is even |

So the flag is a real choice on (111) alone, and even there it constrains
`(m, n)`. So the panel offers it only where the table has two shapes: a free
checkbox, starting unchecked, would ask (100) for the one setting it cannot
build.

**The table lives in `modify.FCC_ORTHOGONAL_CHOICES`** and is served to the
browser by `/api/modify/meta`, the same anti-drift route `STACKING_PERIOD`
takes — the panel must not carry its own copy. `n`'s evenness is *not* in the
table: it depends on the size, so it stays where it already is, passed through
to ASE and surfaced verbatim (§ 5).

`tests/test_fcc_cell_shapes.py` builds every combination in the table and
asserts ASE agrees, so the copy cannot drift from the library it describes.

## 2c. Measuring `a` from your own relaxed bulk

The spacings above are computed from a lattice constant, and the table's $a$
is a literature value at the level of theory it was measured at. **Yours may
differ**, and a slab built on someone else's $a$ inherits a strain the
calculation never asked for.

On the Slab tab, **From a bulk run…** beside the lattice constant `a` asks
`POST /api/modify/lattice-from-run`
([`web/web-api.md`](?doc=web/web-api.md) § 4), which reads $a$ back out of
**your own relaxed bulk result** — a relaxation run of ours (its folder, or
any file in it: its last geometry step, in the box the run had) or a
structure pair's `.xyz` — holding one periodic cell, and reports it alongside
what it saw: the nearest-neighbour distance, the coordination number, and the
second-shell ratio, so an answer that does not look fcc can be recognised as
such.

> **The division of labour is the user's** *(2026-09-01)*: *"the user needs to
> make sure this setup is correct, and the backend just extracts the lattice
> from that result."* **You** guarantee the pseudopotential, the basis and the
> mesh cutoff — the things that decide whether the number means anything.
> This **measures what the file says and reports what looks odd, without
> refusing on your behalf.** A backend that second-guessed the setup would be
> claiming to know a convergence you ran and it did not.

**What it saw reaches you as findings**: one row per note under the lattice
box, each at its own severity, drawn by the one renderer
([`science/validation.md`](?doc=science/validation.md) § 4.1 R2a), while the
status line states only the measured value. The notes describe the value in
the box, so the next measurement replaces them, and a value typed or picked
from the table clears them.

---

## 3. Filling the gap is necessary, not sufficient

Padding $c$ by $d$ fixes the *distance*. It does not fix the *registry* — which
atom sits over which. Two independent conditions have to hold before the seam is
a real crystal interface.

### 3.1 The stacking period — a layer-count condition

Close-packed layers repeat with a period that depends on the surface:

| plane | stacking | period | layers per side must be a multiple of |
|---|---|---|---|
| (111) | ABCABC | 3 | **3** |
| (100) | ABAB | 2 | **2** |
| (110) | ABAB | 2 | **2** |

Measured across the seam of a translated slab, with $c = z_{\mathrm{span}} + d$:

| plane | layers/side | nearest metal across the boundary | verdict |
|---|---|---|---|
| (111) | 3, 6 | $a/\sqrt{2}$ | continues the crystal |
| (111) | 4 | $d$ | eclipsed |
| (100) | 4, 6 | $a/\sqrt{2}$ | continues the crystal |
| (100) | 3 | $d$ | eclipsed |
| (110) | 4, 6 | $a/\sqrt{2}$ | continues the crystal |
| (110) | 3 | $d$ | eclipsed |

$a/\sqrt{2}$ is the bulk nearest-neighbour distance; $d$ is the interlayer spacing
from § 2. "Eclipsed" means one atom sitting directly above another —
$\Delta xy = (0, 0)$ — separated only by $d$, which on every surface here is far
shorter than any real metal bond. The relationship is what matters and it is
scale-free: it holds for any fcc metal at any $a$.

A caution about how to test this: **a distance check alone does not prove fcc**.
At (111) with 2 or 5 layers the across-seam distance is *also* 2.8837 Å, so a
distance test passes — but the lateral step is reversed. Comparing the step the
crystal takes inside the slab with the one it takes across the seam (allowing
for the triangular lattice's three equivalent directions):

Writing the in-slab step as **$s$** (magnitude $a/\sqrt{6}$ on (111)):

| (111), layers per slab | seam step | |
|---|---|---|
| 2 | $-s$ | **twin** — reversed |
| 3 | $s$ rotated 120° | fcc continues |
| 4 | $(0, 0)$ | eclipsed |
| 5 | $-s$ | **twin** — reversed |
| 6 | $s$ rotated 120° | fcc continues |

On a triangular lattice the three 120°-separated directions are the same step,
so the rotated form counts as a continuation while the reversed one does not.
A twin is a real defect carrying the *right* bond length — which is exactly why
a distance check misses it. **Only a multiple of 3 gives true fcc continuation
on (111).**

### 3.2 The `-z` slab must be *translated*, not flipped

This is the condition that is easy to miss, because every obvious symmetry
operation fails it, and fails it identically.

`add_slab(grow="-z", sequence="ABC")` places a slab by **mirroring**
($z \to -z$). A mirror maps the slab's outermost layer to the *other* slab's
outermost layer — the same layer index — so both faces meeting at the cell
boundary carry the **same in-plane registry** and are eclipsed. Nothing
mirrors by accident: each `add_slab` build is placed at its own stated
`start_z`, so a junction gets this eclipsed seam only when its `-z` build is
asked for this way. `--electrode` walks `ACB` on the `-z` side
(`_WALK_ALONG_GROWTH`).

> `sequence` alone does **not** change the registry at the seam. The control
> that does is `add_slab`'s **`start_registry`**: giving the two sides
> different registries (`+z = 1`, `−z = 0`) continues the crystal on both
> surfaces, the across-seam distance the bulk $a/\sqrt{2}$. The web slab card
> exposes both controls and returns the seam verdict at build time.
>
> `--electrode` takes an optional `registry=` beside `contact=`, per flag
> because the two sides must differ:
> `Au:111:3x3x3@contact=2.4:registry=B:+z=3`. It accepts `A`/`B`/`C` or an
> index; omitted, it is `0`.
>
> **The CLI returns no seam verdict, by decision** *(user, 2026-09-22: "people
> working with CLI would know what they're doing… leave that out")*:
> `_seam_notices` has one caller, the web slab route. Nothing is enforced
> either way — the verdict is a report, and the box is the author's to set.

**`sequence` is read along the growth direction**, so "the crystal carries on"
is the *forward* walk growing `+z` and the *backward* walk growing `−z` — which
is why `--electrode` maps the side to the walk rather than passing a constant
(`_WALK_ALONG_GROWTH` in `cli.py`).

Choosing a different symmetry does not help, and the reason is structural rather
than incidental: **each close-packed layer is itself a centrosymmetric 2-D
lattice**, so any point-group operation maps that layer's atom set onto itself.
Measured, at (111) with 3, 4 and 6 layers per side:

| operation for the `-z` slab | seam step | nearest across boundary | verdict |
|---|---|---|---|
| mirror $z \to -z$ | $(0, 0)$ | $d$ | eclipsed |
| C₂ about x, $(x, -y, -z)$ | $(0, 0)$ | $d$ | eclipsed |
| inversion $(-x, -y, -z)$ | $(0, 0)$ | $d$ | eclipsed |
| **translation, no flip** | one lattice step | $a/\sqrt{2}$ | continues (when § 3.1 holds) |

Only a lateral translation changes the registry. $c$ cannot: it sets how far
apart the two faces are, never which sits over which.

**The trade this creates.** With a mirror, the molecule sees layer 0 on both
sides — the two contacts are equivalent, which is the point of a symmetric
junction. With a translation, the molecule sees layer 0 on one side and layer
$N-1$ on the other, so the two anchor sites differ by one registry step. A lateral
shift can restore contact symmetry, but it moves the seam by the same step.
With rigid slabs you cannot have both, so this is a real choice, not an
oversight to be fixed.

---

### 3.3 The arithmetic of the two placements is not symmetric

§ 3.2 established that only a lateral translation changes the registry. There is
one more difference between them, and it is easy to get wrong because the two
operations do not take the same reference point.

The cell from top to bottom, under each placement of the lower slab:

| in the cell, top to bottom | **mirror** — the layer order flips | **translate** — the layer order kept |
|---|---|---|
| the cell's top | layer $N-1$ | layer $N-1$ |
| … | … | … |
| $+\text{gap}/2$, the upper face | layer 0 | layer 0 |
| the molecule | | |
| $-\text{gap}/2$, the lower face | layer 0 | layer $N-1$ |
| … | … | … |
| the cell's bottom | layer $N-1$ | layer 0 |
| **the seam** — the bottom layer meets the top one's image | layer $N-1$ meets itself: the same registry, **eclipsed** | layer 0 meets layer $N-1$: one step, the crystal **continues** |

A **mirror** reflects about the contact plane, so the layer that was nearest the
molecule is nearest again and the face lands where it should by construction.

A **translation** keeps the layer order, so the face meeting the molecule is the
slab's far end — and the shift must therefore be referenced to that end, not to
the end the mirror uses. Referencing the wrong one displaces the slab by its own
full thickness, which puts it on the far side of the molecule rather than beside
it. The slab's thickness enters the arithmetic; a mirror's does not.

Both correct forms give an identical gap and an identical slab. Only the
registry at the seam differs — which is the whole point of the choice.

---

## 4. What a bad seam actually costs

It depends entirely on whether the z axis is genuinely periodic in the run.

**A plain SIESTA run — periodic in z.** The seam is physically present. A zero
gap is a hard error; an eclipsed gap is a head-on metal contact at 1.4–2.4 Å
(the interlayer spacing) where the lattice wants an *offset* neighbour at
$a/\sqrt{2}$ — 2.88 Å on the experimental $a$, 2.94 Å on the PBE one. So the
boundary layers carry spurious repulsion and
a perturbed density. Holding those layers still stops forces from propagating into
the molecule, so a **relaxation stays sound**, but the total energy is
contaminated — which matters if energies are compared across structures whose
boundary registry differs.

**A TranSIESTA run — z is open.** Three invariants from [`engines/transport.md`](?doc=engines/transport.md)
§ 5 change the picture:

- **I8** — the device runs at `kz = 1`. There is no Bloch periodicity along
  transport; the semi-infinite leads enter only as self-energies Σ built from a
  *separate pristine bulk-lead run*. What lies across the device cell boundary
  is **replaced** by Σ, so the seam is not part of the transport physics.
- **I12** — z-vacuum $\approx 0$ at the leads: "a gap = severed lead, not a junction".
  $c = z_{\mathrm{span}} + d$ satisfies this; the padding is one layer spacing $d$, not
  vacuum.
- **I10** — the electrode block must map atom-for-atom onto the bulk lead.

So the seam matters most for the **bulk electrode cell**, which by **I9** (the
lead is a periodic bulk run along z, sampled with many k-points there) *is* a
periodic run along z — and that cell is already derived correctly (§ 5).

### 4.1 And the tab says which of these you have

Every slab edit — and every box committed on the Modify card's Cell tab
(§ 6.1) — is answered with a seam verdict, carried back in the response's
notices and shown as a panel notice. It is not a distance check: § 3.1's
point is that a twin has the correct bond length, so only the **registry**
separates a continuation from a twin. The question with an answer is *which
layer of this slab does the imaged bottom layer land on*, and in a crystal of
period $p$ that is decidable without any lattice arithmetic. The verdicts are
asked in this order — collision, vacuum, continues, eclipsed, twin — and the
first that holds is the verdict, so in a period-2 stack, (100) or (110), layer
$N-2$ is the continuation, never a twin (`cell.classify_seam`):

| the image lands on | verdict | what you are told |
|---|---|---|
| — (too little room: under `SEAM_COLLISION_ANG`, 0.5 Å, across the boundary) | `collision` | the boundary leaves too little room — the box is not padded, and no engine can use it |
| — (an open face: more room than `SEAM_VACUUM_FACTOR`, 1.5, times the layer spacing) | `vacuum` | **not a warning.** An open face is what a slab calculation wants |
| layer $N - p$ | `continues` | the crystal carries on — the spacing and the nearest-atom gap, as numbers |
| the top layer | `eclipsed` | stacking repeats instead of advancing — § 4's head-on contact; asked after the row above, so a stack of period one (a chain, every layer on one site, whose layer $N - 1$ IS the top one) continues |
| layer $N - 2$ | `twin` | right bond length, reversed stacking — the case a distance check passes |
| none of this slab's layers | `unknown` | the image matches none of this slab's own layers (said too of a structure of fewer than two atoms or one layer, where there is no seam to judge) |

One more verdict is a *warning about the slab rather than the seam*: a boundary
that continues but with a repeat shorter than `STACKING_PERIOD` says for that
plane (`too_thin`) — two layers of (111) are A,B, which is fcc and hcp alike,
so such a slab does not determine its own stacking. It says *add layers*.

**The period is measured, never passed in.** The plane never has to be stated,
and a strained or unusual slab is judged on what it is.

> **Why this is checked at the edit and not later.** Measured on a real
> `Au-BDT-Au` junction, the seam is bit-identical before and after relaxation —
> 2.4008 Å, step (0.000, 0.000) both times — because the layers that form it
> are exactly the ones `Geometry.Constraints` pins. **No later check can catch
> it, because nothing later changes it.**

---

## 5. Where this lives in the code

**One home, and one question.** The derivation is `cell.bulk_z_period(layer_z)`,
returning `(z_period, d_interlayer, n_layers)` with $z_{\mathrm{period}} = z_{\mathrm{span}} + d$.
$d$ is **the** spacing, read off the first pair of layers. Whether every
adjacent pair shares it, to within `UNIFORM_SPACING_TOL_ANG` (1e-3 Å), is
`cell.uneven_layers`'s to say: a block whose layers disagree by more than that
is said as a warning, naming the spacings, and the lead is built on the first —
never a stop *(the user, 2026-11-18)*. `bulk_z_period` raises only on a single
layer, where there is no spacing to measure at all.

**There is no statistic here, and that is the point** *(user ruling,
2026-09-20)*. A lead is bulk, held still: [`engines/transport.md`](?doc=engines/transport.md) § 2a.9 —
*"the lead atoms are frozen bulk by construction"* — and its § 2a.9 rule
(*What makes a set citable*) that no electrode atom moved, within the citation
door's tolerance for an unmoved atom (`wizard.FROZEN_TOL_ANG`). Its layers therefore sit where the builder put
them, one spacing apart, and the honest operation is to check that and read the
value off. Reading it off the *built* slab is also what makes it the LEAD's
number rather than a recipe's: whatever the device was actually built with is
what the self-energy has to tile.

> **No median, no mean.** A relaxed layer **inside** an electrode region means
> the region was mislabelled or never held; absorbing it would hand back a
> plausible spacing, a plausible period and a deck built on a lead that is not
> bulk. The condition to warn of cannot also be the condition to smooth over —
> and on a short lead a median *is* the mean: `[0, 2.35, 5.35]` would give
> $d = 2.675$, a seam 0.33 Å too wide.
>
> The tolerance is 1e-3 Å, and it exists only for the file round trip. A held
> lead built by `add_slab` has its spacing exactly — the layer z-values are
> copies of one number. The lead then reaches here through one door, a `.xyz` +
> `.molstruct.json` pair, and `to_xyz` writes six decimals: per-atom rounding
> ≤ 5e-7 Å, and a spread is a difference of differences of layer means, so
> ≤ 4× that = **2e-6 Å**. The threshold sits ~500× above that and ~50× below
> the smallest thing worth saying, a surface layer relaxed by ~0.05 Å.
>
> The bound comes from the WRITER's format, not from any file on disk — a
> number read off found data is a guess about what data will exist.
>
> This is not `FROZEN_TOL_ANG`: that is a budget per atom; this is on a
> difference of differences of means, so a per-atom error $e$ shows up as $4e$
> here. Equal by coincidence of scale, not by derivation.

**The one caller** is `transport.wizard.extract_electrode_model`, where this
began — the electrode wizard has always used it to derive the bulk lead's
z-period, with a note telling the user to confirm the layer count is a whole
stacking period. It sits in `cell` (L1) so the rule has a home below the
engine. `modify.add_slab` is not a caller: it sets $c = z_{\mathrm{extent}}$
verbatim (§ 6), so nothing there needs a spacing.

**And the checks around it.** `extract_electrode_model` is the one place a
labelled block is judged as a lead, asking in order: every
atom **declared held** (said naming the atoms and telling you to hold
them); **unmoved**, when the caller supplies the geometry the relaxation started
from; then **evenly spaced** (`cell.uneven_layers`, above). Each answer that is
not a bulk lead is a warning, never a stop *(the user, 2026-11-18)*, kept on the
lead (`ElectrodeModel.said`) and in the composition's record.

> **The layer-COUNT question is MEASURED AND REPORTED, never refused** — the
> same line the electrode ORIENTATION is drawn on (`blueprints/transport.py`:
> *"THE CONVENTION IS CHECKED AND REPORTED, NEVER ENFORCED"*, user ruling
> 2026-08-29). A lead tiles, so its top layer meets its own bottom layer one
> cell up, and § 3.1's condition decides whether that seam continues the
> crystal. Measured on real fcc(111) Au leads, all of which pass the three
> checks above:
>
> | layers | seam | nearest metal across it |
> |---|---|---|
> | 3 | `continues` | 2.94 Å — bulk $a/\sqrt{2}$ |
> | **4** | **`eclipsed`** | **2.40 Å — head-on Au–Au** |
> | **5** | **`twin`** | 2.94 Å, stacking reversed |
> | 6 | `continues` | 2.94 Å |
>
> So a 4-layer lead is not bulk, and it composes. One rule,
> `wizard.seam_finding`, runs `cell.classify_seam` on every lead and words the
> verdict — with the layer count named as the cause — as a finding:
> information where the seam continues, a warning where it does not, or where a
> block of fewer than three layers cannot say. `extract_electrode_model` keeps
> it in `ElectrodeModel.notes`, which `/api/transport/describe_attempt`
> prefixes with the block name and draws on the card at its weight; the lead
> stage's settings gate asks the same rule at every prep, which prints it and
> writes it into the lead deck's `.validation.txt`. *(One rule, on the user's
> ruling — "one unified check and gate/extraction process" — so a junction
> handed in as a finished `.xyz` + `.molstruct.json` pair is asked whether its
> leads are held exactly as a cited relaxation is. The person owns the
> science; what they are owed is the measurement.)*

**The monolayer case.** A one-layer slab has no spacing to *measure*. The
builder sets $c = z_{\mathrm{extent}}$ verbatim (§ 6), so nothing needs the spacing
at build time; whoever needs the number can ask the same ASE builder for a
two-layer slab at the same `(m, n)` and `orthogonal` and read $d$ off that — at
the caller's own lateral size, since a probe at `(1, 1, 2)` would trip ASE's
"second number must be even" constraint on orthogonal fcc(111).

For a slab built through § 6's route the case does not arise as a *builder*
problem: nobody is padding, so nothing needs a spacing it cannot measure. It
becomes a question for the person instead — a monolayer's repeat distance is
the crystal's $d$ from § 2, which they can read off the table rather than off
their own structure.

| Concern | Home |
|---|---|
| the rule $z_{\mathrm{period}} = z_{\mathrm{span}} + d$, $d$ the first spacing | `cell.bulk_z_period` |
| **the warning when the spacings differ** | `cell.uneven_layers` |
| grouping atoms into layers | `cell.detect_layers` |
| the surfaces made, and layers per stacking period, by surface | `cell.STACKING_PERIOD` |
| **what the boundary does to the crystal** | **`cell.classify_seam`** (§ 4.1) — the measurement; the wording is `blueprints/modify.py`, the same split `_lattice_notes` uses |
| applying it to the bulk lead | `transport.wizard.extract_electrode_model` |
| **setting it on a built slab** | **you**, on the Modify card's Cell tab (§ 6) |

Its surfaces, in its order — (100), (110), (111) — are the ones the slab
builder makes and the Slab panel lists.

`STACKING_PERIOD` is a table rather than a verdict function on purpose: the
panel's note re-renders as the user types a layer count, so `/api/modify/meta`
ships the crystallography once and the arithmetic happens client-side. A
surface absent from the table means *not known*, and the note then says nothing
rather than asserting a verdict.

---

## 6. The `c` axis is measured and set, never invented

*(The user's decision, 2026-08-31: the builder never pads $c$; the person sets
it.)*

**The builder sets what it knows and nothing else.**

| | who sets it | why |
|---|---|---|
| $a$, $b$ | the **builder** | they are the crystal's own in-plane vectors, straight from the slab ASE built. Re-deriving them by hand would be a second formula waiting to disagree with the atoms. |
| $c$ | **you** | it is a decision about the calculation — how much vacuum, or which repeat distance makes the boundary continue — and nothing in the geometry answers it. |

A freshly built slab therefore gets $c = z_{\mathrm{extent}}$, the atoms' span verbatim.
That is not a usable cell: the top layer sits on its own periodic image, and
`classify_seam` says so — **`collision`**. That is the point. The missing step
is visible in the tab you are already in, and stays visible until you take it.

### 6.1 How you set it, and what the tab owes you

The principle is *measure, calculate, set* — so the tab's job is to make the
two measurements cheap, not to make the decision. (The Cell tab's every
control, and how it differs from the viewer's display-only Cell page:
[`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) § 7.)

1. **The layer spacing** — pick two atoms in adjacent layers with the ruler.
   The readout's signed $\Delta = (\Delta x, \Delta y, \Delta z)$ gives it directly.
2. **The span, for reference** — the Cell tab shows how far the structure
   reaches along the chosen axis, a reference number nothing applies. *For
   developers:* every atom is counted, as how far apart they are in steps of
   that lattice vector, the other two held — their fractional span along it
   times its length, the server's own measure of the room along a vector
   (`cell.resolve`). For an axis at right angles to the
   other two, as a slab's $c$, it is the atoms' extent along it; on a skewed
   axis, such as a hexagonal $b$, it is not the extent along the axis's
   direction, which atoms spread along $a$ stretch. Until the cell has volume
   it is measured along the axis's own direction (along $z$ for a $c$ with
   none yet). Shown rather than left to arithmetic, because it is a fact about
   the atoms; nothing applies it *(the user, 2026-12-05: "the span is only
   displayed as a reference number")*.
3. **Add** — the chosen axis lengthened by the number typed, its direction
   kept, the result said before it is pressed; **Set** makes it exactly as
   long as typed. A freshly built slab's $c$ is the atoms' span (§ 6), so
   adding one layer spacing gives $c = \text{span} + \text{spacing}$. For a
   boundary meant to continue the crystal, the axis is the whole structure's
   reach plus the layer spacing from step 1 — on an axis already as long as
   the reach, as a fresh slab's $c$, that is the spacing added. For a slab with a free surface, it is however much
   vacuum the calculation needs.

**Nothing checks that you typed the spacing rather than something else**, and
nothing should: a slab calculation wants vacuum there, and only you know which
you are running. What the program owes you is a verdict on what you set, and
`classify_seam` gives one on every build and on every box the Cell tab
commits — `collision` if $c$ is too small, `vacuum` if it is much larger than
a layer, `continues` if the crystal joins (§ 3, § 4.1). That closes the loop
without anyone guessing. The verdict a committed box gets is the slab
build's, the same ids and words (`blueprints/modify.box_seam_notices`), measured on each fcc metal the
builder makes that the structure holds, with the box's own collision said once;
the plane is not known there, so the too-thin note (§ 4.1) is the build's alone.

### 6.2 Why the builder does not choose $d$

A builder-chosen $d$ would be computed out of sight, the one value that decides
whether the junction is a crystal never shown. Measuring it with the ruler and
typing it costs one gesture, puts the number on screen, and makes $c$ a thing
you decided; the ruler is not a formula, it is the distance between two atoms
you chose.

**What overwrites what.** Building a slab *establishes* the in-plane lattice, so $a$
and $b$ are overwritten by a build — the slab is what defines them. A $c$ you
commit through the Cell tab is an explicit cell and stands (`resolve_cell`
branch 1, [`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) § 4) until the next build replaces the
in-plane pair. The Cell tab is the one way $c$ is set.

---
