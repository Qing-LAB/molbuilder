# MolView — the 3D structure viewer

**Role:** contract
**Domain:** web
**Companions:** [`overview.md`](?doc=web/overview.md) (the web start-here map);
[`workspace.md`](?doc=web/workspace.md) (where a saved session's bytes are kept);
[`projects.md`](?doc=web/projects.md) (the file browser that hands structures to
MolView); [`web-api.md`](?doc=web/web-api.md) (the server routes MolView calls);
[`model/structure.md`](?doc=model/structure.md) +
[`model/structure-annotations.md`](?doc=model/structure-annotations.md) (the
structure and the labels MolView carries);
[`model/structure-molstruct.md`](?doc=model/structure-molstruct.md) (the
`.molstruct.json` sidecar it reads and writes). How a user *builds* a structure —
the Molbuilder tab's source bar and its save dialog — belongs to
[`tabs.md`](?doc=web/tabs.md), not here.

MolView is the one 3D molecular viewer used everywhere in the browser. The
Molbuilder tab (its editing card headed *Modify*, the name used below) edits a
structure in it; the Structure optimization, Spectrum calculation, Transport
calculation and Results tabs show one in it without letting you edit. Within Results, the view that opens depends on the
file you picked — a trajectory file opens a view that plays the optimization and
draws its energy and force plots alongside. Every one of them embeds the same
component with the same controls.

**This document is the design of that component** — what it is for, what it
refuses to do, what it holds, how it is layered, what each API is for, how the
pieces fit together, and how its tests are derived. It is not a tour of the
current code.

> **Words used in this document.** A few terms come up constantly. Each is
> defined here in plain terms and used consistently below.
>
> - **A viewer** — one mounted MolView: one 3D window, its panel, its controls,
>   and everything it holds. Two viewers on a page are two of these.
> - **The handle** — the object you get back when you make a viewer. Think of it
>   as the viewer itself; it is the only thing a tab holds.
> - **The model** — the part of a viewer that holds the structure and answers
>   questions about it. Everything that changes the structure goes through it.
> - **The master copy** and **the drawing copy** — the structure exists in two
>   forms, on purpose: the master copy is the real one (every atom, every frame),
>   the drawing copy is what the 3D library was handed to paint. § 6.3.
> - **A frame** — one set of atom positions. A trajectory is many frames of the
>   same molecule; a plain structure is one frame.
> - **Isolate** — the "show selected atoms only" switch.
> - **The renderEngine** — the part that decides what to redraw and works out
>   what each frame should look like. *Not* a calculation engine: SIESTA and
>   PySCF are engines in a completely different sense, and this document never
>   means that one.
> - **The sealed layer** — the one place in this module allowed to talk to
>   3Dmol.js, the third-party library that does the actual drawing. Nothing above
>   it knows that library exists.
> - **The panel** — the strip beside the 3D window: where you select atoms, tag
>   them, and see the unit cell. It belongs to the viewer, not to the tab.
> - **The sidecar** — the small companion file that travels beside a structure
>   file and carries what coordinates cannot: the labels, the cell, what the user
>   said about the atoms. Written as `.molstruct.json`.
> - **A label** — a name a user attaches to a set of atoms: `L-electrode`,
>   `frozen_atoms`, or anything they type (§ 6.6). The atom **numbers** that the
>   `#` switch draws in the 3D window are a different thing entirely; this
>   document always calls those **atom-number labels**, never just "labels".
>   (The switch on screen is named "Show atom labels", which is where the
>   collision comes from.)
>
> Atoms: an **index from 0 in code, a number from 1 on screen**, translated in
> exactly one place (§ 11.5).

---

## 1. The goal

**One 3D molecular viewer, learned once, used everywhere.**

Every place in the app that shows a molecule embeds the same component with the
same controls. A user who learns to select, isolate, measure and scrub in the
Molbuilder tab can do all of it in the Results tab without learning anything new. A
developer who needs a viewer does not build one.

### 1.1 What that looks like in use

This is the behaviour the rest of the document exists to protect. The controls
are the same wherever a viewer appears — with one split: the ones that change the
structure (tagging, editing the cell, the edit operations, saving a state) appear
only in an editable view, because a control that would do nothing should not be
offered (§ 9.4).

**Moving around.** Drag to rotate, scroll to zoom, right-drag (or shift-drag) to
pan. `⟲` re-fits the camera on what is drawn (§ 9.6). The View menu offers **Perspective**
(natural depth, the default) or **Orthographic** — pick orthographic when you are
eyeballing bond lengths, because it removes the foreshortening that makes distant
atoms look closer together.

**Appearance.** The View menu holds style (stick, ball & stick, sphere, line), a
radius slider from 0.2 to 2.5 that scales stick thickness / sphere size / line
width, and a background colour with preset swatches plus a picker. One preset is
transparent — choose it before exporting a picture to drop onto a slide.

**An atom with no perceivable bonds never vanishes** (user, 2026-08-29). Stick
draws bonds and nothing else, so without a marker a dissociated frame or an
oddly-spaced structure renders a *blank window with every layer healthy* — the
failure `demo.js` records, an empty window "while both of the seal's
self-checks report healthy". Under the stick style, atoms the drawing library assigns zero bonds draw as
small **amber marker spheres** instead: visible, and visibly not an element
colour, so the screen says "these atoms are here but nothing bonds them"
rather than saying nothing. The marker is the sealed layer's own drawing
constant (`BONDLESS_MARKER`); `line` already marks lone atoms
with the library's native crosses, and sphere / ball & stick draw every atom
by construction.

The View menu and the Export menu are not the same kind of thing, and § 11.4 is
why: View changes how the drawing paints what it already has, so it can live in
the 3D window's own controls; Export decides what leaves the viewer and what it
is read from, so it is MolView's.

**The toolbar switches.** Seven icon buttons sit down the left edge, always
outside the canvas, never on top of the molecule:

| Button | What it does |
|---|---|
| `⟲` Reset view | re-fit the camera on what is drawn |
| `✚` Show axes | draw the x/y/z axis widget |
| `#` Show atom labels | label every atom with its number |
| `➤` Show force vectors | draw the per-atom force arrows |
| `▦` Show unit cell | draw the periodic cell box |
| `◉` Show selected only | **isolate** — hide every unselected atom |
| `∡` Measure | pick two or three atoms and read the distance or angle (§ 11.6) |

**Isolate is a preference, and it stays where you put it.** With nothing
selected there is nothing to hide, so the whole structure is drawn — the
switch stays set and starts hiding the rest the moment you pick something.

> *(User, 2026-09-07: "if no selection then display the whole structure")*
> One answer says whether isolate is in effect —
> `render-engine.js::isolateInEffect(switches, selection)` — read by the
> drawn-index map, by `processFrame` and by the click gate, so the drawing and
> the click gate cannot disagree; nothing in the viewer un-sets the switch, so
> the button never un-presses itself.

**Selecting.** Click an atom and a soft amber sphere appears over it. The atom
keeps its own element colour and the geometry is not rebuilt, so selecting is
instant even on a large system and the highlight follows the atom as a
trajectory plays. Click again to deselect; selections accumulate. While
isolate is hiding atoms, clicking in the window does not select: every drawn
atom is a selected one, so clicking it would make it vanish under the cursor —
pick from the panel's atom list, or turn isolate off. With nothing selected
isolate hides nothing and a click selects as usual; a Measure click works
either way (§ 11.6).

The panel beside the viewer is the other way to select. The **Atom list** picks
by hand; **Filter** selects everything matching a rule — by element (`Au,C`),
by atom number (`1-4, 6, 10-11`), by residue (`ALA,DA`), or by label
(`L-electrode`). Add several rows and combine them: **Match all** (an atom must
satisfy every row), **Match any** (any one row is enough), or **Match none** —
every atom that satisfies *no* row, which is how you take the rest of a structure
once you can describe the part you do not want. "Match none" is the complement of
"Match any", not of "Match all": with rows `Au` and `S` it gives you everything
that is neither, where the other reading would give you almost the whole
structure. **When a filter matches nothing the panel says so** — an empty result
and never having pressed Apply look identical otherwise, and `◉` needs a
selection, so it goes on showing the whole structure. Switching
between the Atom list and Filter does not disturb what you already have
selected. The panel shows a live count of the current selection. **The count
sits with Clear / Invert / All**, below both editors, because it is a fact about
the selection rather than about the list you happen to be looking at — one truth,
two editors (§ 9.5). Inside the atom list it would vanish on the Filter page,
which is where you most want to know how many a rule just picked.

**Measuring.** Turn on `∡` Measure and click up to three atoms — picking does
not change the selection, and while it is on the readout's first line says so
(§ 11.6):

- each picked atom → its coordinates, `Au #3 — (0.000, 0.000, 0.000) Å`
- two atoms → also the distance, `|H #5 – O #1| = 0.957 Å`, the signed Δ from
  the first to the second, and for a known pair its reference length
- three atoms → also the angle, with the **second-picked** atom as the vertex,
  `∠H #5 – O #1 – H #6 = 104.5°`

**Tagging atoms.** In an editable view the panel tags the selected atoms with a
label — one a calculation reads (a transport calculation's `L-electrode`,
`R-electrode`, `bridge`, `buffer`), MolView's own `interface`, the held labels
`frozen_atoms` and `frozen_for_spectrum`, or a name you type. They show as chips you can remove, each spelled as it is stored — case
kept, never set in capitals. These are not decoration: they are
written into the structure's sidecar file and into the generated input script, so
the calculation and the results view both see what was set here.

Some of those names are **reserved** — they are ordinary labels, but something
downstream knows what they mean. Tagging atoms `frozen_atoms` is how you say
"hold these still", and the calculation is generated with those atoms
constrained; `frozen_for_spectrum` says it of a vibration alone. You do not tick a separate box; the label is the mechanism (§ 6.6).

**Playing a trajectory.** When a structure has more than one frame, a playback
bar appears under the viewer: `‹` / `›` step, `▶`/`⏸` play-pause, a **loop**
checkbox, a speed box in milliseconds per frame (20–3000, default 150), and a slider with an
`i / N` counter. One frame shows no bar. As it plays, the force arrows animate
with the frames — the largest force is drawn gold, the rest shade dim-red to
orange-red by relative size, so converging forces visibly shrink.

**Keeping a point to come back to.** In an editable view the current state — the
structure as it stands, with the atoms you have picked out — can be stepped back
to later, even after a reload. It is undo that survives closing the page.

**Every edit lays down a point of its own.** An operation that changes the
structure records one when it lands, so Retract always steps back exactly one
edit and there is never work that only *some* of is recoverable (user,
2026-09-07: *"all operation should automatically call state save timeline api,
such that the user always can retract back"*). Saving by hand is still there for
a point you want to mark that no edit produced — a selection you want to come
back to — and the badge still says when there is work not on the sequence yet.
The button belongs to the page rather than to the viewer — in the Molbuilder tab it
sits with the editing (§ 11.2). This is not a file and nothing appears in your
project (§ 11.3).

> A point per edit is what keeps Retract's guarantee true when it is wanted:
> with points laid only by hand, Retract could reach no further back than the
> last time somebody pressed the button.

**Getting things out.** The Export menu offers two things, each with a *Save*
(into the project) and a *Download* row:

- **Data** — the structure itself: coordinates plus the metadata that goes with
  them as `.json`.
- **Image** — a picture of the molecule exactly as it is drawn, transparent if
  you chose that background.

**Each asks which frames**, as a range, and opens on the one you are looking at —
so exporting what is on screen is the default and costs nothing extra. Widen it
and the format follows: one frame of Data is an `.xyz` of one block, a range an
`.xyz` of a block per frame; one frame of Image is a `.png`, a range is a `.webm` or `.gif`
rendered frame by frame with the view you have set. A structure with one frame
never asks, there being nothing to choose.

Two things are worth knowing about that menu, both in § 11.3: **Data** comes
from the structure while **Image** comes from what is on screen — and *Save*
versus *Download* is only a choice of destination, since MolView never writes a
file itself: Data hands the structure to the file door, which has the server
write the pair, and Image hands it the picture MolView rendered. Why it is two items and a range rather
than four items is § 11.3's; who the menu belongs to is § 11.4.

**The unit cell.** When a structure is periodic, the panel shows its cell too, and
in an editable view it can be changed there. A cell edit goes through one door and
only one (§ 9.3), so everything drawn from it — the box, the axes — cannot end up
describing a different cell from the one the structure has.

---

## 2. What MolView is not

Three jobs a viewer could plausibly grow into, and does not. Each boundary is
here for a reason, and each has been crossed at some point by something that
seemed convenient at the time.

A boundary earns a row here only if a viewer would plausibly drift across it.
Jobs that simply belong to other modules are not listed — naming them would keep
them present in a document they have no business being in.

| Not | Whose job it is | Why the boundary is there |
|---|---|---|
| a structure **parser** | the server | one parser, one set of chemistry rules. A parser in the browser would be a second, weaker opinion about what a file means, and the two would disagree on the awkward cases |
| a **file manager** | the projects module | MolView produces and consumes bytes. Where those bytes live on disk is not a viewing concern, and MolView holds no file route |
| a place to **keep** a saved session | the workspace module | MolView decides *when* to save and *how far* to step back; the workspace only knows *where the bytes go* (§ 11.2) |

---

## 3. The overall shape

One picture, then the rest of the document fills it in.

```mermaid
flowchart TB
    subgraph outside["Outside MolView"]
      TAB["a tab<br/>its own UI, its own run file, its own plots"]
      SRV["the server<br/>parses structures, performs geometry edits"]
      WS["the workspace<br/>stores the session bytes"]
    end
    subgraph viewer["One viewer — everything below belongs to one owner"]
      H["the handle<br/>make it, drive it, tear it down"]
      UI["MolView's own UI<br/>the panel, the frame bar,<br/>the Export menu"]
      M["the model<br/>holds the MASTER COPY,<br/>the selection, the displayed frame"]
      RE["the renderEngine<br/>decides what to redraw,<br/>works out what each frame looks like"]
      SEAL["the sealed layer<br/>holds the DRAWING COPY,<br/>the only code that talks to 3Dmol"]
    end
    TAB -->|"holds"| H
    H --> M
    UI -->|"reads and writes, like any other caller"| M
    M -->|"load / edit a structure"| SRV
    SRV -->|"the structure it made"| M
    M -->|"save / restore session bytes"| WS
    M -->|"here is what to draw"| RE
    RE -->|"here is this frame, painted"| SEAL
```

Four things to read off it:

**Data flows down.** The model hands the renderEngine what to draw; the
renderEngine hands the sealed layer a finished frame. Nothing lower ever answers
a question about what the structure *is*. If you want to know where an atom is,
you ask the model — never the drawing. (Three narrow things travel back up, and
none is an answer about what the structure is: the renderEngine asking the
drawing whether its own last instruction landed, which goes no further
(§ 10.10); the camera's pose, which the view context keeps beside the truth
(§ 11.2b); and a picture of the window, which Export → Image saves (§ 11.3).)

**A tab owns none of it.** A tab has a handle. It does not have the structure,
the renderer, the camera, or a way to reach 3Dmol. What it does own is its own
business: its plots, its parsed run file, its own layout.

**MolView brings its own controls.** The panel, the frame bar and the Export menu
are the viewer's, not the tab's — which is why the same controls appear in every
tab (§ 1.1) and why a tab that wants a viewer builds no UI (§ 11.4). They are
callers of the model like anything else; none of them reaches further down.

**Everything inside the box belongs to one owner.** Mount twice and you get two
of these, sharing nothing — two structures, two selections, two displayed
frames, two cameras. § 5.6.

---

## 4. MolView is a self-contained module

This is worth stating on its own, because everything else depends on it.

**MolView is one ES module, sealed at every edge.** It is imported by name, it
reaches nothing else in the app by name, and nothing in the app can reach inside
it. Two of its files a page names by path, each a page's own business: its
stylesheet, `molview.css`, which every page that mounts a viewer links, and its
demo, `demo.js`, which the demo page loads.

**One entry point, and nothing else is importable.**

```js
import { mount, formula, toDisplay, fromDisplay, geometryOf } from "/static/lib/molview/index.js";
```

That is the whole surface. `mount` makes a viewer; `formula` turns a list of
elements into a Hill formula and needs no viewer; `geometryOf(structure)` is the
translator's read of a structure as the server states it — its elements and its
frame-0 positions, `null` for none — for a page outside MolView that draws
atoms without a viewer of its own (the Results tab's vibration view; [`model/structure.md`](?doc=model/structure.md) § 0.1),
so no page names a field of the server's structure; `toDisplay` / `fromDisplay`
are the browser's one translation between an index and the number a person
reads (§ 11.5), for a page outside MolView that shows or asks one — the Modify
tab's frame picker and its anchor text (`model/overview.md` § 2: *"one place a
number is made from an index"*). Every other file in the module
is internal — the model, the stores, the renderEngine, the panel, the sealed
layer. A consumer that imports any of them directly has broken the module, not
found a shortcut.

**Nothing it needs comes from a global.** A viewer needs three things at mount:
an element to live in, a workspace to save through, and the door its questions
to the server go through — a load, an edit, a cell, a filter: `server`, `{ask}`,
the app's one reader of an answer ([`ui-contract.md`](?doc=web/ui-contract.md)
§ 12). All three are handed in. Every structure comes in through the
server, so a mount without the server door is refused, as one without an owner
is. The app's doors for a viewer — `files` (§ 11.3) and `server` — are one
bundle, `molviewDoors` in `lib/projects/molview-doors.js`, which every page that
mounts a viewer hands it whole. It does not look up the tab it is inside, does
not read app configuration, and does not consult any other module by name.

**Nothing leaks out.** No 3Dmol object, no store and no DOM node appears on the
handle: `data` carries surfaces over the three stores, and every other door of
the model passes through it (§ 9.2a). Within this module the name `3Dmol` occurs
in exactly one file — the sealed layer — which is also the only place that fails
with a clear error if the library is missing. Swapping the drawing library
touches that one file and reaches no consumer of MolView.

**It contains its own state.** The structure, the selection, the switches, the
displayed frame and the session history all live inside the viewer. It keeps
nothing in a global, and nothing outside it keeps a copy of anything it holds.
The one thing the module keeps beyond a viewer is the sealed layer's shelf of
**cleared drawing surfaces** (§ 9.9a) — a resource of the page, holding no
model, shape or label any viewer drew; the camera, ground and projection a
surface was left at are given again when it is next taken.

**The test of all of this:** delete every other web module and MolView still
loads, mounts, draws, selects, measures and exports. The only things it would
miss are the server routes it calls and the workspace it saves through — and
both of those are reached through doors handed in at mount, not by importing
anything.

**This is true of the code today.** The module publishes nothing to
`window.molbuilder` — no shared model, no node-test entry point, no readiness
signal. A consumer written against those globals reads `undefined`, and the
answer is to take the handle `mount` returned, which is the only way in (§ 5.6).

---

## 5. The ideas everything else follows from

Six of them. They are the reason every rule below exists, and a design choice
that breaks one is wrong no matter how convenient it is.

### 5.1 What you see is what you get out

The structure on screen and the structure that goes to a calculation are the same
structure, at the same frame. Scroll to frame 40, export it, and frame 40 is what
the file holds (§ 11.3).

"Which frame am I looking at" and "which frame am I working on" must not be able
to have different answers — which is why there is exactly one number saying which
frame is displayed, held in one place and read by everyone (§ 6.4).

### 5.2 One place holds each fact

Every fact — the atoms, the cell, the selection, which frame — has one home. Two
copies of a fact are two things that must be kept in step, and every mechanism
for keeping them in step is a place they can fall out of step.

Where two forms genuinely must coexist — the real structure and the cut-down
thing the graphics library draws (§ 6.3) — one of them is unambiguously the real
one, the other cannot be reached as an answer to anything, and a single number
joins them.

### 5.3 The graphics library is invisible

Nothing above the sealed layer knows the viewer is 3Dmol — not a tab, not a
panel, not the renderEngine. This makes "the same viewer everywhere" a property
of the code rather than a convention people have to remember.

### 5.4 A host needs to know nothing

Hand MolView somewhere to live and a workspace, and get back a viewer. No
knowledge of rendering, of how structures are parsed, or of how sessions persist.
The handle is deliberately small (§ 9.2) so that embedding a viewer is never a
project.

### 5.5 The user's intent is data, and it travels

What a user does in the viewer is not decoration, and each kind of intent has its
own way of surviving the trip out:

- **the labels they attach** go into the structure's sidecar and into the
  generated input script, so the calculation and the results view both see them
  (§ 6.6);
- **the atoms they picked out** decide what an edit acts on, and come back with a
  restored session (§ 11.2);
- **the frame they stopped on** is the frame an export writes (§ 5.1, § 11.3).

Three different journeys, and they are worth keeping apart — collapsing them into
"the user's state gets saved" is how a document comes to promise that the frame
you were looking at is stored somewhere, which it is not (§ 11.2). The viewer is
where scientific intent gets expressed, so none of it may be silently lost between
here and the calculation.

### 5.6 A viewer is owned

**Every mounted viewer is its own MolView, and it belongs to its owner.** Two
viewers on one page are two structures, two selections, two displayed frames,
two cameras — not one set of facts they fight over. The `owner` given at mount is
what makes that true, and it names *everything* the viewer holds.

This is what makes § 5.2 mean anything: "one place holds each fact" is only a
real rule once *which viewer's* fact you mean is unambiguous. A single structure
shared behind two viewers is not one home for a fact — it is one home for two
facts that happen to collide.

It follows that **the handle is the way in**. A tab holds a handle, a handle *is*
a particular viewer, and there is no global to look one up in — so a tab cannot
reach the wrong viewer by accident.

---

## 6. The data a viewer holds

A viewer holds **one structure**. If it came from a trajectory, it holds **many
frames** of that same structure and **one number** saying which frame you mean.
It holds **what is selected**, **which switches are on**, and **how the molecule
is being drawn**. Everything else you see — the drawn atoms, the arrows, the
highlight — is worked out fresh on each redraw and never stored.

Everything in this section belongs to one owner (§ 5.6). Two viewers hold two of
all of it.

### 6.1 The five things it holds

**The structure — the same for every frame.** Per atom: its element, the labels
it carries, and its residue name. Plus, for the structure as a whole, an optional
unit cell, its `info` records (§ 8.4a) and its `customized` rows — named values
about the whole structure ([`model/structure.md`](?doc=model/structure.md)
§ 2.2d).

A residue name is always there. A format that carries residues — a PDB — supplies
real ones; a format that does not gives every atom the placeholder `MOL`, which is
the structure model's own default and not something MolView invents or fills in
(see [`model/structure.md`](?doc=model/structure.md)). The viewer stores whichever
it is handed and reads nothing into either.
A frame never carries any of these; they are fixed when the structure loads and
are identical for frame 0 and frame 400. That is exactly what makes a trajectory
*one molecule moving* instead of a sequence of different molecules.

**The coordinates — one set per frame.** `frames[f][a]` is atom `a`'s position in
frame `f`. Per-atom forces, when a calculation produced them, sit in a matching
list of the same shape, and so do the frame's own `customized` rows
(`rowsPerFrame[f]` — what that frame is: its displacement, its weight;
`model/structure.md` § 2.2e). **A frame carries its coordinates, its forces and
its rows, and nothing else**, and every one of those lists has one entry per
frame: the one place frames arrive in the model moves them together (§ 9.3). A
structure that is not a trajectory is simply a list of **one** frame.

**Which frame, and how many there are.** One number saying which frame is meant,
and the range it is allowed to be in. They are held together because neither is
usable alone (§ 6.4).

**What is selected, what is measured, and which switches are on.** The selected
atom numbers — a set, with no order — the filter settings, the ruler's own track
(up to three atoms in the order they were clicked, which is what an angle needs,
§ 11.6), and the on/off switches: isolate, atom-number labels, force arrows,
unit cell, axes, and the arrow scale.

**How it is drawn.** Style, radius, background colour, and perspective or
orthographic. These are held like anything else a user set, and they are listed
last because they are the one group the frame calculation never reads — they go
straight to the drawing (§ 9.6). The camera is not held here or anywhere else
above the drawing itself (§ 9.6).

### 6.2 The shapes

*([`model/overview.md`](?doc=model/overview.md) § 2.2a.)* The structure carries its `atom_order` — null in the person's
order, the order record of an engine's order otherwise — with the rest of its
metadata. **The per-atom halves stay folded onto the atoms** (the labels, each
channel's values — what lets an edit move a label with its atom), and the
keys this module edits keep the shapes below (the box keys in `periodicity`,
the named values in `customized` and `rowsPerFrame`); **every other metadata
key rides whole in `otherMetadata`**, carried and never opened. One list names
the shaped keys (`model-jobs.js`'s `shapedMetadataKeys`, the box keys among
them the ones the answer names, `box_fields`): the inbound translator reads it
to set every other key aside as `otherMetadata`, the outbound one writes
`otherMetadata` back whole beside the keys it unfolds, and `getStructure` lists no field of its own — so a key the
server adds reaches every road with no edit here. One list, so a key no
translator names is carried rather than dropped on every save. An editor's
model never holds a remapped structure — the Molbuilder tab asks the load to
restore, and says so; a viewer's may, and shows its order (§ 6.8).

```mermaid
classDiagram
    class Structure {
      +string[] elements
      +AtomFacts[] annotations
      +Periodicity periodicity
      +string title
      +ChannelDefs channelDefs
      +Map info
      +Row[] customized
      +Map otherMetadata
      +string orderSaid
      +string[] boxKeys
      +Label[] labelsOffered
      +ContactDistance[] contactDistances
    }
    class AtomFacts {
      +string[] labels
      +string residue
      +string name
      +int resid
      +string chain
      +Map channels
    }
    class Coordinates {
      +Frame[] frames
      +FrameForces[] forcesPerFrame
      +Row[][] rowsPerFrame
    }
    class DisplayedFrame {
      +int index
      +int count
    }
    class Selection {
      +int[] selection
      +Filter[] filters
    }
    class Switches {
      +bool isolate
      +bool showIndex
      +bool showForces
      +bool showCell
      +bool showAxis
      +number forceScale
    }
    class ProcessedFrame {
      +Vec3[] positions
      +int[] sourceIndex
      +string[] elements
      +Label[] labels
      +int[] selection
      +int?[] measured
      +Arrow[] arrows
    }
    class Scene {
      +CellBox cellBox
      +Axes axes
      +Axes cellAxes
    }
    class ViewSettings {
      +string style
      +number radius
      +string background
      +bool orthographic
    }
    Structure *-- AtomFacts : one per atom
    Structure --> ProcessedFrame : identity, every frame
    Coordinates --> ProcessedFrame : the frame at the index
    DisplayedFrame --> ProcessedFrame : picks which frame
    Selection --> ProcessedFrame : what to highlight
    Switches --> ProcessedFrame : what to draw at all
    Structure --> Scene : the cell, if there is one
    note for ProcessedFrame "worked out per redraw, never stored"
    note for Scene "the same every frame unless the cell changes"
    note for ViewSettings "held, but handed straight to the drawing — the frame calculation never reads it (§ 9.6)"
```

**The structure and its coordinates:**

| Field | Shape | What it is |
|---|---|---|
| `elements` | `string[]` | element per atom. **Shared by every frame.** |
| `annotations` | per atom: the labels it carries, its identity — residue name, atom name, residue id, chain, real ones from a format that has them or the server's synthesized placeholders from one that does not (§ 6.1) — and its per-atom channel values (the sidecar's `annotations` block, atom-indexed half) | **Shared by every frame.** These are facts about the molecule, not switches — the panel reads them, writes them and filters on them (§ 9.5); the drawing does not use them. Writing one is a change to the structure, gated like any other (§ 9.4). Some label names are **reserved** and mean something downstream (§ 6.6) |
| `periodicity` | the a/b/c vectors, the offset the structure states (if any) and the corner the box is drawn at, how each axis is treated — repeating, isolated, or a transport lead — how much empty space an isolated axis should have, and beside each of those the **resolved** answer the server worked out. Every structure has one — an isolated molecule's states each axis isolated | **One fact that travels together**, which is why there is one door to change it (§ 9.3). **Carried under the server's field names** — `cell`, `engine_offset` with its `offset_by`, `axis_kind`, `vacuum`, the same names the sidecar on disk uses, because both are the codec's — composed by the inbound translator from the box keys of the structure's `metadata` (`boxKeys`, below) and, beside them, the answer's `resolved_box` (`resolved_cell`, `box_corner`, `resolved_vacuum`, `outside`), the one shape every answer carries, the cell door's included (`web-api.md` § 1). MolView holds the block, offers it, edits it through that one door, and interprets none of it. Those names and the rules for resolving them belong to [`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) |
| `title` + `channelDefs` | the structure's title, and per channel its `kind`/`color`/`fdf` — the channel-LEVEL half of the sidecar's `annotations` block | **Carried verbatim** *(2026-08-20)*: the viewer edits neither, so neither is per-atom — the atom-indexed half of each channel rides on the atoms (above), and the two doors (§ 11.1's adoption, the one outbound read) fold and unfold between this split and the wire's shape. Whether an identity value is a placeholder is the **server's** judgment; this module carries what it is given |
| `info` | the records that describe the structure without being it (§ 8.4a) | **Shared by every frame**, carried verbatim; never hashed, never gated for the host's writes |
| `customized` | `Row[]` — `{name, value, unit?, note?}`, the structure's named values (`model/structure.md` § 2.2d) | **Shared by every frame.** Part of the structure: written only through `data.customized` (§ 9.3), gated like any edit (§ 9.4) |
| `otherMetadata` | every other key of the structure's metadata, as the server stated it — today `atom_order`, the order record (`model/overview.md` § 2.2a) | **Shared by every frame**, carried whole and never opened: in from the envelope's `metadata`, back out into it |
| `orderSaid` | the order the atoms are in, in the server's words — *in the engine's order (held atoms first)* — or `null` in the user order | **Worked out by the server** from the order record, like the resolved box (`atom_order_said` on the answer); shown, never sent back (§ 6.8) |
| `boxKeys` | `string[]` — the keys of the structure's metadata that make its box, as the answer names them (`box_fields`, `Structure.to_wire`) | **Served beside the structure**: the inbound translator composes `periodicity` from them and the outbound writes the box back under them, so MolView names none of them; never sent back |
| `labelsOffered` | `{name, description, held}[]` — the labels a calculation kind reads, each with what it is for, then the held labels, each with what it does and `held`, `[]` when the answer carried none | **Served beside the structure** (the answer's `labels`: the kind table's, then the structure model's held labels): the palette offers them (*The viewer does hold the SPELLINGS*); a state put back offers what the load door answers for it today (§ 11.2), and with nothing loaded the palette offers MolView's own `interface`; never sent back |
| `contactDistances` | `{metal, anchor, d}[]` — the measured metal-to-anchor contact distances, `d` in Å, `[]` when the answer carried none | **Served beside the structure** (the answer's `contact_distances`, the package's `data/contact_distance.json`): what a two-atom measurement is read against (§ 11.6); never sent back |
| `frames` | `Vec3[][]` | `frames[f]` = the coordinates of frame `f`. At least one. **Coordinates only** — no elements, no labels |
| `forcesPerFrame` | `Vec3[][]` or `null` | `forcesPerFrame[f]` = the forces of frame `f` |
| `rowsPerFrame` | `Row[][]` or `null` | `rowsPerFrame[f]` = frame `f`'s own `customized` rows; `null` when no frame has one, otherwise exactly one entry per frame. Folded in from the envelope's `metadata.customized.frames` and out again only by the two translators (§ 11.1), as the annotations are |

> **A carried block keeps its own names.** MolView renames nothing it does not
> interpret. A second name for a fact you do not own is how a reader comes to
> read a key the block never had — and since a missing key reads as "this
> structure is not periodic", an ordinary answer, nothing would fail while the
> cell, the box, the lattice axes and an export's cell all went missing.
>
> The one place the drawing's own words appear is the box handed down to it,
> which calls the vectors a lattice — a translation into the drawing's vocabulary
> at the layer that already does that for `style` → `rep` (§ 9.8).

Atom **count**, `elements` and `annotations` are fixed when the structure loads
and are identical for every frame. That *is* the same-atoms rule of § 10.8.

A filter row matches on these facts — an element, a label, a residue — and the
server evaluates its rule against the structure the viewer sends whole
(§ 9.5), so a fact the structure carries is one a rule can match on with no
case of its own here.

**The switches.** Only `selection` and `isolate` change which atoms are drawn at
all; every other switch adds or removes something drawn alongside them. That is
why turning atom-number labels or the cell on never rebuilds the geometry (§ 10.5).

### 6.3 Two copies, and which one answers what

The coordinates exist in **exactly two** forms, and only two.

**The master copy — the real structure.** Every atom, every frame, in the
original order. This is what gets measured, exported, saved, and handed to a
calculation. It is kept clean — never overwritten with a cut-down list — so every redraw
starts from it rather than from whatever is currently on screen. That is what
lets the whole structure come back the moment isolate is turned off.

**The drawing copy — what the graphics library was handed.** Under isolate the
unselected atoms are gone from it entirely and the survivors are renumbered. The
movie itself is coordinates; what is drawn beside the atoms sits over it as
free-standing shapes (§ 10.6). It can answer exactly one question: what is
currently painted on screen.

**There is no third copy, and adding one is a design error.** A tab may hold its
own parsed run file — but that file carries *different* facts (energies, forces
per step, SCF history), not another copy of the coordinates. It feeds MolView; it
is not one of MolView's two.

Each question routes to the copy that can answer it, and the displayed frame
number is what routes them:

| The question | Answered from | How |
|---|---|---|
| Which frame is displayed — and which one an export writes? | the displayed frame number | `currentFrame()` |
| Where is **every** atom at that frame — to measure it, to export it | **the master copy** | `getFrameAllAtoms(i)` |
| What is on screen right now? | **the drawing copy** | nothing outside the renderEngine asks it, and nothing ever asks it for coordinates. It is output, not a source — the one exception is the renderEngine checking its own work (§ 10.10) |
| What was the energy / SCF history at that step? | not MolView's data at all — the tab's own run file | the tab reads its own file, at the same frame number |

### 6.4 The displayed frame and the range it lives in

**They are one fact, kept in one place.** A frame number without the range it is
valid in cannot be used for anything — you cannot draw a slider, clamp a seek, or
follow the end of a growing run without both. So they sit together, are updated
together, and are read through one API. Splitting them is how a slider comes to
offer a frame that nothing can draw.

**Nothing anywhere keeps its own copy of either.** Not the renderEngine, not the
sealed layer, not a tab, not the frame bar. There is nothing to gain: it is one
integer, read a handful of times per redraw, so a private copy saves no
measurable work. What a copy *does* buy is a second thing to keep in step — and
this number answers two questions that must never disagree (what is on screen,
what gets saved). A copy is precisely how they would come to disagree.

**Both answer to the master copy, in this order:**

```mermaid
flowchart LR
    T["the master copy<br/>is updated first, and fully"] --> R["the range<br/>is recomputed from it"]
    R --> I["the frame number<br/>is checked against the range"]
    I --> N["everyone is told once,<br/>and sees a matching pair"]
```

1. **The master copy is updated first, and completely.** A load, an append, an
   edit, a restore — it reaches its final state before anything else moves.
2. **The range is recomputed from it.** Not from the drawing copy, and not from
   what the caller said it was adding. The master copy is the only thing entitled
   to say how many frames exist.
3. **The frame number is checked against that range** and moved if it no longer
   fits.
4. **Only then is anyone told**, and what they see is a matching pair.

No one ever observes a half-updated state. There is no moment when the range
belongs to the new structure and the frame number still belongs to the old one,
because nobody is notified until both have settled. This is what makes "what you
see is what you get out" survive a structure changing underneath a user.

**Three kinds of access, and no fourth:**

| | Who uses it, and why |
|---|---|
| **read** — `currentFrame()`, `frameCount()` | anyone who needs to know which frame is meant and how many there are: the frame bar, the measurement readout, an export, a tab |
| **write** — `setCurrentFrame(i)` | anyone who moves it: the frame bar, playback, a tab following the end of a growing run, a session being restored. A number outside the range is resolved against the range, never taken on trust |
| **subscribe** — `onFrameChange(fn)` | anyone who must react: the slider and its counter, the measurement readout, the renderEngine |

**Every UI reads and sets the displayed frame through exactly this API** — the
frame bar under the viewer, a tab's own scrubber, playback, a restored session. There is no privileged writer and no back channel. A UI that
tracked the frame itself would be a second answer to a question that must have
one, and it would be the stale one the moment anything else moved it.

The write is the only way it moves, and it tells **every** subscriber regardless
of what did the moving. A subscriber never has to know which; nothing anywhere
needs its own "did it change?" check.

**It is deliberately not one of the switches.** Playback moves it many times a
second, and pushing that through the switch store would re-render the selection
panel that often and steal focus from a filter box mid-play. A switch is
something a user sets; this is something a movie drives.

### 6.5 Worked out fresh on every redraw, never stored

One frame, after the switches have been applied, becomes a **processed frame** —
and that is the only *per-frame* thing that ever goes down. (The cell geometry,
the axes and the busy-state cover also travel down; none of those is per frame —
§ 10.3.)

| Field | Shape | What it is |
|---|---|---|
| `positions` | `Vec3[]` | the atoms **actually drawn** — cut down to the selection when isolate is on |
| `sourceIndex` | `int[]` | `sourceIndex[m]` = the **original** number of drawn atom `m`. This map from drawn back to original is why labels still show the right number under isolate |
| `elements` | `string[]` | element per **drawn** atom |
| `labels` | `{position, text}[]` or `null` | the atom-number labels — *not* the labels a user attaches — when that switch is on. `text` is the **1-based original** number (§ 11.5) |
| `selection` | `int[]` or `null` | which drawn atoms to highlight. `null` means *draw no highlight* — which happens both when nothing is selected and under isolate, where every drawn atom is selected and a highlight would say nothing |
| `measured` | `(int \| null)[]` or `null` | which drawn atoms the ruler holds, in pick order (§ 11.6); a pick that is not drawn keeps its place as `null`, so the chain's gaps go down with it and the drawing never joins two picks across one. `null` when the ruler is off or no pick is drawn — but **not** under isolate, and that is the one place it parts from `selection` above: the measured atoms are a handful *within* the drawn set, so which ones they are is still worth saying |
| `arrows` | `{start, end}[]` or `null` | force vectors for **this** frame, where `end = start + force × scale` |

The cell box and the axes are **not** in here. They are the same for every frame
unless the cell itself changes, so they are worked out once as scene-level data
and are not recomputed per frame.

**`selection` and `measured` here are content, not styling.** They say *which*
atoms. What each looks like is a fixed constant owned by the sealed layer — a
translucent amber sphere (`#ffd54a`, r0.7) on each selected atom; for the ruler,
cool-blue arrows (the card's `--molviewer-scene-measure-color`, `#5ad2ff`, read
as the cell's colour is) from the first pick to the second and the second to
the third, or a translucent cool-blue sphere (r0.55) when one atom is picked or a
pick is not drawn — re-placed each frame so both follow moving atoms. Keeping
the appearance out of the per-frame data is what keeps every frame's data
identically shaped, and it means a marked atom keeps its own element colour with
the marks simply sitting over it. **Two lists, two constants**: the difference
between the two marks is which list and which constant the layer was handed.

**Under isolate, a click in the 3D window does not select.** Isolate draws only
the selected atoms, so clicking one to toggle it would make it vanish under the
cursor; the panel curates the selection instead and always speaks in original
numbers. The ruler's clicks still land: the window turns the drawn index back
into the real atom through the renderEngine's map, and the ruler's marks go on
being drawn, renumbered through `sourceIndex` like every other overlay.
Measurement's *readout* is a separate thing from drawing: it reads its
coordinates from the **master copy** at the current frame, so it stays correct
and frame-aware whatever the drawing is doing. Selecting by click returns when
isolate is off, or when nothing is selected and isolate hides nothing.

### 6.6 Reserved labels — one mechanism, interpreted at the end

A label is just a name attached to a set of atoms. **Some names are reserved**:
they are stored, filtered and displayed exactly like any other label, and the
only difference is that something downstream knows what they mean.

Today's set is the two held labels, `frozen_atoms` and `frozen_for_spectrum`,
and the labels the transport kind reads —
`L-electrode`, `R-electrode`, `bridge`, `buffer`. They are named here as
examples, not as a list this document keeps: **what each one MEANS lives with the labels
themselves** — a calculation kind's in the kind table, each beside the sentence
its chip shows a user
([`model/structure-annotations.md`](?doc=model/structure-annotations.md) § 5),
and the held labels in the structure model (§ 2 there), each beside the
sentence that says what it does. That is deliberate, so that adding a reserved
MEANING touches that table or that model and nothing else in the viewer — a
label that holds atoms wears a warning's tone of its own (below).

The viewer offers them, and its own `interface`, as **spellings** (below). The two are
different things and they are allowed to be in different places: a spelling costs
nothing to know, a meaning is what § 6.6 keeps out of here.

**MolView does not interpret any of them.** It stores them, offers them in the
label list, filters by them, and writes them out. What `frozen_atoms` *means* —
that those atoms are held still, which becomes a constraints block in a SIESTA
input or a freeze list for a geometry optimiser — is decided by the code that
generates the input, not here. The viewer's job ends at "these atoms carry this
name".

**The viewer does hold the SPELLINGS, and only the spellings.** Seven names are
offered before anyone has used them. **Six come with the structure**: the
labels a calculation kind reads — a transport calculation's two leads,
`L-electrode` and `R-electrode`, and its `bridge` and `buffer` — each with the
sentence its chip shows on hover, read from the kind table
([`execution/architecture.md`](?doc=execution/architecture.md) § 3.3;
*Decided* 6, 2.65.0), and the two held labels, `frozen_atoms` and
`frozen_for_spectrum`, each with what it does and marked `held`, read from the
structure model (`structure._HELD_LABELS`) — all in the structure answer's
`labels`, beside every structure the server hands MolView, so a rename happens
there, once. **One is MolView's own**, `interface` — `PREDEFINED_LABELS` in
`model-jobs.js` — offered after the kind's and before the held ones. **Each
entry carries the sentence its chip shows on hover** — a served label the
sentence its record gives, MolView's own the sentence MolView keeps — **and the
colour it wears by its place in the list** (`offeredLabels`).

> The kind's labels come with the structure, never as a mount option: every
> page MolView is on gets them through the one answer every structure crosses.
> A list each page hands in would be one list copied onto every page, and a
> page that forgot it would draw every chip the same neutral colour.

That is not the module acquiring a meaning. A predefined name is a **spelling**:
it exists so that the seven names nearly every device structure needs are picked
rather than typed, because a retyped name is how `L-electrode` and `L-Electrode`
become two regions that look like one. MolView still assigns none of them,
interprets none of them, and treats a user's own name identically.

**What the colours say, and what they do not.** Five of the seven —
`L-electrode`, `R-electrode`, `bridge`, `buffer`, `interface` — each wear a
different tone, numbered by its place in the list, for one reason: so they can
be told apart on a crowded atom list. That is a
reading aid, not a meaning. **The two held labels are the exception and look
it**: a calculation acts on them, so each wears a warning's tone here — and each
its own, since they hold different calculations' atoms: `frozen_atoms` every
calculation's, `frozen_for_spectrum` a vibration's alone
([`model/structure-annotations.md`](?doc=model/structure-annotations.md) § 2) —
and a user is told what each does before tagging atoms with it by accident.
*"This changes your run"* and *"this is a name I picked"* must not look the
same, nor *"held in every run"* and *"held in the spectrum only"*. A name the user
invented reads as an ordinary label, which is what it is.

**Where a label can be chosen, the choice is the same list.** The offered
names first — the kind's labels in its table's order, then MolView's own, then
the held labels (`offeredLabels`); then whatever the loaded structure carries that is not
already among them; and a name appears once however many
sources name it. Two controls ask this question — the Assign chooser and the
filter's `by label` row — and both read the one list, redrawn when it changes
(a structure's arrival brings the kind's labels), because reading it twice is
how they come to disagree about what exists. **A default is nobody's choice**:
until a person picks a name, the Assign chooser shows the first one offered and
follows the list as it changes; a name picked is kept.

**`by label` chooses; the other rules type.** A label that is not defined matches
no atom, so a free-text box on that rule can only ever produce an empty selection
and a user wondering why. `by element`, `by atom number` and `by residue` stay
typed: a symbol, a range and a residue name are written, not picked. A row still
carrying a name that has since gone keeps showing it rather than silently
becoming the first option — the rule is still what the row says it is.

**A row's value belongs to its kind.** Change a row from `by atom number` to
`by label` and what was typed does not come with it: `3-7` is a range of atoms,
not a label, and a rule that kept it would be saying something it cannot mean.
The row comes back empty — a chooser that has not been filled in says *choose a
label* rather than picking the first one on the user's behalf, exactly as an
empty text box says nothing on the other three rules, and a rule with no value
is skipped. This went wrong the obvious way: the typed `3-7` was carried across,
and since the chooser must show whatever the row holds, it appeared **in the
list of labels** as though somebody had defined one.

**Typing a reserved name is allowed, and the viewer says so.** A user can type
any label they like, including a reserved one. Nothing refuses it — refusing
would be inventing a rule, and a reserved name is *just a label*, which is the
entire point. What happens instead is that the moment what they typed matches a
reserved name, the viewer tells them: **this name is reserved, and here is what
it does.**

That turns the one real hazard into an informed choice. Somebody labelling a
group `frozen_atoms` as a note to themselves would otherwise have those atoms
silently constrained in the next calculation; now they are told before it
happens, and can pick another name or go ahead deliberately.

**Knowing a name is reserved is not interpreting it.** MolView reads that list —
the names and the one-line description each carries — so it can name the conflict
and explain it. It never
*acts* on the meaning: no code here holds an atom still, and tagging atoms
`frozen_atoms` changes what is stored and nothing about what is drawn. Carrying a
description to show a user and implementing a behaviour are different things, and
only the first is a viewer's business.

**Why it is worth being strict about this.** A reserved meaning costs a **name**
— nothing else. The alternative, which this design rejects, is to give each
special meaning its own storage or its own door: its own field on the structure,
its own read, its own kind of thing to filter by, its own key in the saved file,
its own control in the panel, and a translation between the name the user sees
and the name the field has. That is six places to keep in step for something a
label already expresses.

**A reserved label is read and written as every label is.** It has no door of
its own: the viewer reads it through the same read as any label (`getRegions()`),
and the structure model the same (`model/structure-annotations.md` § 3, the label
store's doors). Its name is spelled once — the structure model's constant in
`structure.py`, served to the viewer with its sentence — and what it means,
the atoms a calculation holds, is one rule at the structure model's end
(`Structure.held_atoms`), never re-derived in the viewer.

So adding a reserved meaning later is a name and its rule — and, for a label
that holds atoms, its sentence beside it and a tone in the offered list
(above). It changes neither what a viewer holds nor how an atom is drawn.

> **Both ends hold this.** `frozen_atoms` is a label in the one label store at
> the structure model's end too
> ([`model/structure-annotations.md`](?doc=model/structure-annotations.md) § 2,
> and § 4a there for the saved file), so the server sends the fact once and
> every route gives the same answer about the same structure.

### 6.7 What a viewer does not hold

| Not held | Whose it is | Why |
|---|---|---|
| parsed structure text | the **server** | MolView never parses. It posts bytes and adopts the structure that comes back (§ 11.1) |
| files on disk | the **projects** module | `exportFile(range)` returns the structure **as data, not bytes** (§ 11.7); MolView owns no file route **and writes no file-handling code of its own** — see below |
| the saved session bytes | the **workspace** module | MolView decides when and how far; the workspace knows where (§ 11.2) |

---


**It does not hold which file this came from.** MolView tracks **contents** — the
atoms, their labels, the cell, the frames. Which file they were read out of is a
fact about a *file operation*, and the tab performed it: the tab clicked the
sidebar, the tab asked for the load, the tab is what says "loaded wire.xyz". So
the tab remembers it: a path handed to MolView's load goes on to the server, and
the viewer keeps nothing of it but the name an export is called by.

That is not tidiness. A viewer holding a path is a second answer to a question the
tab already owns, and the two come apart the moment they disagree — a molecule
built from SMILES has no file at all, and a tab that reads a viewer's empty answer
as "there is nothing here" throws away the molecule somebody just built.

**The one exception is a name, not a file:** what an export should be *called*.
Open `runs/mine.xyz` and an Export → Data writes `mine.xyz`, because a file you
get back should say what it came from (§ 11.4). That is a stem — no folder, no
extension — and it is never a path, never compared against one, and answers no
question about where anything lives.

**"Loaded wire.xyz" and "Saved to runs/out.xyz" are the tab's to say**, for the
same reason: the tab did the operation, so the tab reports it.

### 6.7a Empty is a state, and it is drawn *(user, 2026-09-02)*

**A structure with no atoms is a real thing to hold, not a failure to hold
one.** It is where you start before loading anything, and where you land when
you delete the last atom.

> **No atoms is not *nothing to do*.** The drawing is rebuilt to empty like any
> other structure, so the atom list and the 3D window cannot disagree about a
> structure with no atoms *(reported 2026-09-02: "the list of atom is empty but
> the 3dmol view stayed the same")*.

**What an empty window looks like:**

| | |
|---|---|
| the drawing | no models, no shapes, no labels — and **the axis triad, turned on for you** |
| the triad | the world's x/y/z, at `render-engine.js`'s fixed `CARTESIAN_AXIS_LENGTH` from the world origin. It needs no atoms and no lattice, unlike the cell's a/b/c triad, which is why it is the one that can be drawn with nothing loaded |
| the camera | framed on the triad, so empty looks the same every time rather than inheriting wherever you had zoomed |

**Two doors reach it, and they are not the same door.**

| | delete every atom | `Clear` |
|---|---|---|
| what it is | an **ordinary edit** that happens to leave zero atoms | the **start-empty operation** |
| atoms | gone | gone |
| metadata (`info`) | **kept** | gone |
| the cell | **kept** | gone |
| `unit` | `HOLDING` — a structure is held, and it has no atoms | `EMPTY` — nothing is loaded, and there is no atom identity |

> *(User, 2026-09-02: "clear is just the init status or clear operation, but
> atom deletion would just update list properly.")* Deleting atoms keeps the
> metadata and the cell, because an ordinary edit must not be quietly
> destructive — a second thing the button does that its label does not say;
> that undo could restore it does not make it right.

**The `unit` row is why they cannot be one door.** In `HOLDING`, `addFrames`
accepts frames for the structure being held; in `EMPTY` it refuses by name
(*"nothing loaded — there is no atom identity to append to"*, § 10.8). A
`Clear` that left the viewer `HOLDING` would leave it accepting frames for a
structure that is not there.

**The triad goes up either way**, because the condition is *a structure with
no atoms put in*, not *which door put it*.

> **Raising the switch is not the same as drawing the arrows.** The pipeline's
> empty rebuild must HAND the triad down, not leave the drawing to redraw
> arrows it is already holding — a page reopened onto an empty canvas has
> handed none down, so there is nothing to redraw and the window comes back
> blank with *Show axes* reading ON. The camera then has a bounding box to
> fit, which is what makes "framed on the triad" a fit rather than a guessed
> distance.

**The host asks for the state, never builds it.** A tab that wrote
`{elements: [], positions: [], periodicity: null}` would know the shape of the
thing this module exists to conceal (§ 5.4, § 9.2a) — and would own the
cell-or-no-cell decision, so the next tab to add a Clear button would answer it
differently. `data.clear()` is the whole of what a host says.

**The triad is turned ON, and never forced back off.** Showing it is how you
tell an empty viewer from a broken one — the thing a blank card cannot tell
you. It is turned on and then left alone: a person who hides it afterwards
stays hidden, because a viewer that re-asserted the switch would be overriding
a choice, and remembering "what it was before" would be hidden state nobody
asked for.

**It settles where the fact lives — in `settle()`, the one place every change
to the structure passes through — as the window *arrives* empty**: a structure
with no atoms put in — a load, an edit, a state put back, `clear()`. A change
made in place — a label, a cell, frames arriving — re-asserts nothing, so a
person who hid the triad keeps it hidden. A rule that depends on a fact sits beside
that fact, not in whichever control happened to change it. The fact here is
a structure put in, and `settle` is where every one lands.

> **Why not at the doors.** Besides the edit path and `clear()`, there is a
> third way to arrive empty: reopening a page whose saved state is the empty
> canvas, which restores through `settle` without touching either door. A rule
> at the doors would leave that page a grey rectangle indistinguishable from a
> broken viewer; one rule at one place covers all three, and the next way of
> arriving empty for free.

#### `Clear` is where the sequence starts again

`Clear` does not only empty the window. It re-anchors the timeline
(§ 11.2) — position and high-water mark back to **#0**, the timeline badge
down, and **the empty canvas written as point 0 and as the draft**, so a
reload finds the empty canvas rather than the structure that was discarded.
*(User, 2026-09-02: "timeline state should be #0, persistent data should be
cleared" … "when `clear()` is called, that becomes the persistent state and
start of state".)*

**That is why it is asked for first.** Every state saved before it stops being
reachable from here, and an operation with that reach announces itself: the
host puts the app's own confirmation in front of it — never `window.confirm`,
which blocks the page — and calls `data.clear()` only on a yes. This is a
**host** responsibility, not the viewer's: `data.clear()` is a door, and a
door that interrogated its caller could not be driven by a test or by any
other host.

**And the page's own note goes with it.** *Which file is on the canvas* is the
page's state, not the viewer's (§ 6.7) — so a host that clears calls
`structurePage.markLoadedFrom(null)` in the same breath. Left standing, the
page would go on believing the file it had just discarded is still open.

### 6.8 Notices — what the server warns about, and how long it stays true

*([`model/overview.md`](?doc=model/overview.md) § 2.2a: the engine's order is
**not** a notice. How long a notice lasts is *The lifetime rule*
below; a viewer holding a remapped structure shows its order from the
structure's own `atom_order`, read at every settle, so the mark lasts exactly
as long as the state — one line above the tabs, `.molviewer-order`, in the
words the server sends beside the structure (`orderSaid`, § 6.2). The Molbuilder tab's open of a remapped file says once,
as a notice of that load — `structure.restored`, info, naming the order in its words — that it
restored it: true of the load, and the editor then holds the user order.)*

Some answers come back with **notices** — the wire row
[`web-api.md`](?doc=web/web-api.md) § 1 defines — in plain language,
about the structure the answer describes. They are not errors — an error fails
the request. A notice is the server saying "this worked, and here is something
you should know about the result".

**And MolView does not DRAW one either** *(2026-09-11)*. A notice is a finding
under a different word, so the row is `lib/validation-findings.js`'s —
`science/validation.md` § 4.1 R2a — reached by a named `import` from `ui.js`.
MolView's `drawNotices` only hands the list to that renderer, so a severity is
drawn one way everywhere — an error never in the tone of a remark.

> **Depending on it does not weaken § 4.** That
> rule says nothing outside is importable but the entry point, and that a mount
> needs only what it is handed — a host, a workspace door and the server door —
> a *public surface* and an *injection* rule, not a vow to reimplement every
> shared concern. Depending downward on a presentation module is reuse; what § 4
> forbids is taking it off a global, and
> `test_mounting_needs_only_what_it_is_handed` (`tests/test_molview_mount.py`)
> proves mounting still publishes nothing. Each dependency is a decision, read at
> review: today four — `lib/validation-findings.js`; `lib/dialog.js`, the
> export's question being a dialog of the one component (`web/ui-contract.md`
> § 11); `lib/media-export.js`, which encodes a range of pictures as a movie;
> and `lib/codemirror-load.js`, the app's code view the Metadata pane's JSON
> opens in.
> MolView's sheet sets the row's type scale
> for this panel's density and owns nothing about the severity.

Every one but one is worded by the server — the conditions by the structure
check (the box's by `cell.check`, the geometry's advice by
`validate_geometry`), the receipts by `periodicity_gate` and the structure module (`Structure.outdated_since`),
and what a read says about the file by the load
door: a lone `.xyz` read as atoms and coordinates, its comment line quoted
(`structure.lone_file`, `model/structure.md` § 2.3), a receipt of the read — MolView rewords
none, because the numbers in them (determinants, per-axis clearances)
were computed there and a second author would be writing a sentence only one of
them can. They reach it through three doors:

| Door | What it validates | When |
|---|---|---|
| `/api/build/load` | the structure as read from disk | every load |
| `/api/structure/periodicity` | the structure the edit produced — a box nothing can be done with is refused by the edit itself — and what the boundary does to an fcc metal's crystal, the slab build's seam verdict (`science/junction-cell.md` § 6.1) | every cell edit |
| `/api/modify/*` | the structure the op produced | every edit, all seven ops |

The third door is not many doors. Every op's `/api/modify/*` route returns
through one helper, `ok_structure_response`, and the check lives **in that return path**
— so an op cannot answer without having been checked. "Always validated" is a
property of the shape of the code, not of each author remembering.

(The ops are delete, add_atom, orient, rotate, translate, slab and append.
`meta`, `spacings` and `lattice-from-run` are `/api/modify/*` routes and not
ops: the first two are GETs — the dropdown enums, and one surface's layer
spacing and bond length — the third reads a number out of a finished run, and
none carries a structure in both directions. The ops are counted from this
table, never written into prose beside it.)

(`/api/structure/export` returns them too, but MolView does not call it — bytes
leave through the `files` door, § 6.7.)

The one MolView writes is the label write's: a label write makes no request,
so it says in the browser that it first outdated the run's record (§ 8.4a).

**Two kinds, and the difference decides everything about their lifetime.**

| Kind | Example | What it describes |
|---|---|---|
| **A condition** | *"Some atoms are outside the box -- … Room to spare at each end, in Å — a negative number means atoms stick out that side: …"* | a fact about the structure **right now**. Stays true until the cell or the atoms change |
| **A receipt** | *"explicit cell cleared; the box is derived again"* | what the edit just **did**. True about that moment, meaningless afterwards |

The conditions are the structure check's — the box's, `cell.check`'s (the full
set is `model/structure-periodicity.md` § 6.1a, table B), and the geometry's
advice (`validate_geometry`: two atoms too close, the H/heavy ratio for
reference) — and
the server marks each one as it composes the answer, `condition: true`
([`web-api.md`](?doc=web/web-api.md) § 1): by where the row came from, never by
its id, since a receipt may carry a `cell.` id too (`cell.edit`). The receipts are the
periodicity gate's, one per edit on the Modify card's Cell tab plus the regime-change line. That line reads like a condition and is not one: it says
what the edit did to the box, which is the definition of a receipt. One more
receipt is the structure module's: the one every edit's exit adds when it
first outdates a run's record (`Structure.outdated_since`, § 8.4a).

Every condition `cell.check` states is answered by the check every structure
leaving for the browser runs (`ok_structure_response`, through
`validation.box_and_geometry`), so they arrive on load, after any modify op, and on
the way out of every structure-returning route alike — a derived box reports
like any other, and a flat molecule is told about its gap on load, before
Generate.

#### The lifetime rule

> **A notice lives until the thing it describes changes.** An answer that carries
> notices replaces the set. **Every change that moves the box or the atoms
> clears it** — an edit, a load, a Retract, a Results poll; a label write
> replaces the receipts and keeps the conditions (below); an edit to the
> metadata or to a named value (§ 8.4a), which moves neither, leaves the set
> as it is.

Receipts clear because the next action makes them stale by definition. Conditions
clear because MolView **cannot know whether they still hold**: a condition is a
relationship between the box and the atoms, and deciding it takes the cell logic,
which lives on the server and only there. So MolView never re-derives a
condition — it drops the old one and shows what the next answer says. Every door
that can move the box or the atoms now reports, so the next answer always has
one.

**A label write keeps the conditions** *(the person, 2026-12-23)*. It moves
neither the box nor the atoms, and neither half of the structure check reads a
label — so what was true of the structure before it is true after it. It makes
no request, so no answer could say them again: the label write's settle keeps
the rows marked `condition: true` and replaces only the rest, with its own
receipt when it first outdates a run's record (§ 8.4a).

**An action's line leaves the conditions to the viewer** *(the person,
2026-12-23)*. In an editable viewer — the Molbuilder tab's, one frame, every
change answered — what this viewer holds are the conditions of the structure
it holds, kept true by the lifetime rule. So a host's own line about an action
on that structure — the lines [`tabs.md`](?doc=web/tabs.md) § 2 names — says
what the action did and leaves the conditions here; drawn a second time, they would outlive the edit that ended
them. The viewer's own Export → Data line says *saved* and the file's path,
or *downloaded* and the files' names, then the notices the answer carried —
in the editable viewer none of the conditions (`withoutConditions`); in a
read-only viewer — the Results tab's frames, a describe tab's structure card
— all of them, because nothing in a read-only viewer can end them, and what
it shows may be another frame than the one checked, or none (a run's poll
clears the set). Either way the line is composed by the
findings module's one composer (`outcome`,
[`science/validation.md`](?doc=science/validation.md) R2a), taken by name
from the module this viewer already depends on (above), and wears the tone of
the most severe as `tone <kind>` ([`ui-contract.md`](?doc=web/ui-contract.md)
§ 5), a failed save or export `tone error`, the class set by the viewer on
its own line (it takes no global, § 4) and its look `page-shell.css`'s — so
this viewer's sheet owns nothing about the severity.

Notices are never stored, never saved, and never survive a reload. They describe
one exchange.

#### Where they are shown

**A notice goes where its subject is** — where a user can act on it, not where it
happened to come from. So every notice says what it is about, in an `about`
field, and that field decides the place:

| A notice about… | is shown | because |
|---|---|---|
| **the cell** (`about: "cell"`) | on the **Cell page**, under the rows it names | it names an axis and a clearance, and those numbers *are* those four rows |
| **anything else** (no `about`, or another subject) | one line at the **top of the panel**, above the tabs, visible on every page | it is about the structure as a whole, so it has no row to sit under |

**And a page you are not looking at still has to reach you.** Loading happens
from the Selection page, so a cell warning arriving with a file would otherwise
land on a page nobody is on. The **Cell tab carries a dot** while its page holds
notices you have not opened; the words stay where they are useful, and the dot
goes when you open the page — and stays gone for what you read there: the same
notices coming back are not news, and any other set raises it again. A dot rather than a count — how *many* things are
wrong is not a question a tab can usefully answer, and the sentences are one
click away.

> **Routed by subject, never by where a notice came from** — a load, a cell
> edit. Routing by origin would put the same sentence about the same box above
> the atom list when it arrived with a file and under the Cell rows when it
> arrived from an edit. `getNotices()` returns one flat list, and each notice
> carries its own subject. One decision, one mechanism.

The general line takes **everything that is not a cell notice**, rather than a
list of subjects it accepts. A list has to be extended whenever a notice gains a
new subject, and the failure when someone forgets is silent: the server checks,
the answer carries the verdict, and the display drops it.

Not a corner overlay: both corners are the badge and the measurement readout, and
a corner is for state that persists, not for something that just happened. Not
the app-wide bar either — that is for messages that matter *after you navigate
away*, and a warning about the cell you are editing matters exactly where you
are.

#### Every answer is checked on its result

**An edit is checked like a load.** Move an atom outside the box, delete the
atom holding a clearance, translate the structure — the op's answer carries what
is now true of the box, so a condition is reported by the edit that caused it,
not when the user next opens the Cell page. Every op follows one procedure:

```
gather   the master copy + the current frame's coordinates + the selection
rebuild  the server reconstructs the Structure from the body
apply    the op transforms it                         -> receipts
settle   explicit cell -> kept verbatim
         derived  cell -> recomputed from the new positions, at read time
check    validate the RESULT                          -> conditions
answer   one envelope: the new structure + both sets
adopt    one settle: master copy, history, selection, notices — together
```

`settle` needs no code: `resolve_cell` rebuilds a derived cell on every read, so
it follows the atoms by construction, and an explicit cell is returned untouched
— which is precisely the case where atoms can end up outside it, and precisely
what `check` reports.

Two properties make it hold rather than depend on care:

* **The check is in the return path, not in the ops.** `ok_structure_response`
  is the only way out, so an op that says nothing has been checked and had
  nothing to say — a different thing from not being checked.
* **The data and its verdict land in one `settle`.** Set afterwards, the panel
  would draw the new structure beside the previous answer's notice (§ 6.4).

Pinned by `TestEveryOpIsChecked` — the op list is read from the app's own route
table, so an op added later fails the test until it is covered.

**A cell edit's conditions describe the box it made**, because a surface that
sometimes shows a false warning is a surface people learn to ignore. The door
does not check what arrived — it applies the edit and answers through the same
return path, so the conditions are worked out on the **result**:

```
new_struct, receipts = apply_edit(struct, op, payload)   # what the edit DID; a box nothing can be done with is refused here
seam = box_seam_notices(new_struct)                      # what the boundary does to the crystal
ok_structure_response(new_struct, before=struct, extra={"notices": receipts}, found=seam)
    # receipts (a first outdated record's among them), then cell.check on the
    # result, then the seam, then the geometry's advice
```

**Receipts first, then conditions** — what you did, then what holds.
`apply_edit` does not report containment itself: that is a condition, answered
once, by the check. Saying it in both places would put the same fact in one
answer twice, in two wordings.

Pinned by `test_a_fixed_box_is_not_still_reported_as_broken` and
`test_a_condition_is_reported_once_not_twice`.

### 6.9 When a change does not happen

A door that changes the structure does one of three things, and never anything
else:

| | When | What the caller gets |
|---|---|---|
| **it worked** | the change happened | the thing — the structure, the cell block |
| **it was refused** | the server said no, or the request never completed | **it throws**, carrying the reason |
| **there was nothing to do** | the viewer is read-only · an op was asked for that the controls already rule out · **an edit, a cell commit or a Retract is already in flight** (§ 9.4, § 11.1) · **a load landed while the edit was on its way** (§ 9.4) · the **cell** door with nothing loaded — there is no box to change | **`null`**, and nothing else — none of these needs explaining |

**"Nothing is loaded" is not one of these for an EDIT.** An empty structure **is** a structure: `Structure(elements=[])` is
legal, round-trips, and `add_slab` builds onto it. So an edit door with nothing
loaded sends the request like any other, and the ops that need atoms answer the
honest thing — with none there is nothing to delete, rotate or translate, so
they return the empty structure unchanged.

Answering `null` there would cost the feature it blocks: `slab` places from
absolute coordinates and needs no atoms at all, so **the first thing could not
be built on an empty canvas** and the button would do nothing with no message.
The cell door answers `null` with nothing loaded for a reason that holds: a cell
is a property *of* a structure, and with none there is no box to change.

**`null` is not a failure.** It is the answer to a question that was never really
asked: there is no structure to edit, or the viewer does not edit, or the atoms
picked are not what the operation takes. In every one of those the interface has
already said so — a read-only viewer does not draw the control at all (§ 9.4),
and a control that needs two atoms is not clickable with three. Announcing them
afterwards would be telling somebody about a button they cannot see. And while
another change is on its way (§ 9.4's second reason), it is about to change the
thing this one was aimed at: there is nothing to say.

**A refusal is different, and it belongs to whoever asked.** The server decided
something and said why. MolView is not the one who asked, does not own the button
that was pressed, and in general does not own the part of the screen the person
was looking at when they pressed it — the cell numbers are typed in the tab's own
form, not in the card. **So MolView hands the reason to the caller and shows
nothing.** The caller has the button; the caller has the place to say it.

Where MolView *is* the caller — its own controls, its own menus — it catches its
own refusals and shows them in its own card, by the same rule and for the same
reason.

**The words are the server's, unchanged.** It is the side that decided, and its
sentence carries the numbers — the clearance, the axis, what to do instead.
When there is none to quote — the request never arrived, or something
answered without saying why — the sentence is the reader's, the one handed in
at mount (§ 4; [`ui-contract.md`](?doc=web/ui-contract.md) § 12), never
MolView's own.

**A read that fails is said where it was asked, too** *(the person,
2026-12-24)*. The filter is the read MolView asks of the server
(`/api/selection/eval`, § 9.5): it changes nothing, but a filter that failed
and one that matched nothing would otherwise leave the panel alike — nothing
selected. So `resolveFilter` throws the reason as an edit door does, and
the filter panel, MolView's own control, says it on its line — in the
server's words, else the reader's — where *No atoms matched this filter*
stands for a rule that ran; the selection stays as it was. The reason is the
filter's verdict, kept as *No atoms matched* is and for as long — until a
row, the combinator or the selection changes — never among § 6.8's notices.

**Nothing is stored, so there is no lifetime to get wrong.** A refusal is thrown,
caught and shown; it is never kept anywhere — the filter's alone kept as its
verdict, above. That is what keeps it away from the
notices of § 6.8, which are a different thing — those describe a change that
*happened*, and last as § 6.8's lifetime rule says. A failed change clears nothing:
nothing moved, so every condition that held a moment before still holds. Had the
reason been kept beside them, a refusal would have wiped warnings that were still
true, on the strength of an edit that never took place.

**The one thing this puts on callers: catch it.** A door that throws is only as
good as the handler around it, and a handler that forgets is silent again — which
is the bug this exists to end. It is stated here as an obligation rather than
designed away, because the alternative is every caller writing a check even where
nothing can go wrong, and a result object that can be used as though it worked.

#### Saving a state is the exception, and for a reason

All of the above is about the doors that ask **the server** a question and wait
for the answer. **`save(step)` does not wait**, and cannot be made to.

**It is also not one write.** § 11.3 names the two: the **draft**, rewritten
after every write that lands — a point laid by an edit or by Save state, an
edit that lays none, a Retract — and the **saved point**, added by every edit
and by Save state. Both are
files on the server and neither is waited for — a slow disk must never freeze an
edit — so `save` has already returned by the time either one's fate is known.
Making it throw would mean awaiting a write that exists precisely so nothing
awaits it.

So it answers, and never throws:

| | Means |
|---|---|
| **`true`** | the write was sent and the position moved |
| **`false`** | the write is **held** behind a change still in flight and goes out after it (§ 11.2's machine), or the viewer is read-only and keeps no history — not a failure, and nothing to say about it |

**A failure turns up afterwards, not here.** The workspace is non-blocking but
*error-explicit*: a write that does not arrive reaches its own error channel, and
the app-wide notification bar shows it, in the one sentence
[`notifications.md`](?doc=web/notifications.md) § 3 gives — and the badge
goes up for the point it was (§ 11.2).

**And the app-wide bar is the right place for it**, which is worth saying because
§ 6.8 keeps notices *out* of it. The rule there is that the bar is for what
matters after you navigate away. A warning about the cell you are editing does
not. Work that was never written down does: leaving the page is exactly when it
is lost.

**The badge answers a narrower question than either write.** It says *there is
work here that is not on the sequence yet* — so it stands when a save did not
land, and it says nothing about the draft, which is not a point on the sequence
(§ 11.3). It is not a general "something went wrong" light, and reading it as one
is how a failed draft write comes to look handled.

> **The reason reaches the caller whole.** `postJson` throws the one reader's
> sentence — the server's own, *"Fix it by swapping any two of the three rows,
> or by flipping the sign of one"* — and the periodicity door catches nothing
> (`model-jobs.js`), so a refusal never reads as having nothing to do. The
> selection filter's read (`/api/selection/eval`) throws the same way, and its
> panel says the reason (above).


## 7. The layers

Seven levels, read from outside in: a tab at the top, the drawing library at the
bottom. Each level owns one thing and offers one surface. **The "never" column is what stops a fact quietly acquiring a second
home** — it is the enforceable half of § 5.2.

| | The level | What it offers, and who calls it | Never |
|---|---|---|---|
| **1** | **the tab** | *No API — it is the caller.* Owns its own UI, its own run file, its own plots. Holds a handle and reaches its viewer only through it | keeps its own copy of the displayed frame, the range, or anything else the viewer holds; reaches past the handle; consults its own file to answer a question about the viewer |
| **2** | **the handle** | Making, driving and tearing down a viewer (§ 9.2). A handle *is* a viewer: one owner, one structure, one of everything. Called by a tab | holds structure data of its own, or answers a question the model already answers (§ 9.2) |
| **3** | **the model** | The data API (§ 9.3), one per owner. Called through the handle, and by every level inside the same viewer. **Holds the master copy**, the selection, the displayed frame and its range. This is where the rules are enforced and where read-only is applied, so nothing may go around it | touches the drawing library; exists as one shared instance behind several viewers |
| **4** | **the stores** | Change-and-subscribe. Assembled by the model and reached only through it (§ 9.3), so a change asked for through a store meets the same rules as one asked for anywhere else (§ 9.4). They exist so state has a home that knows nothing about drawing | draw anything; hold the displayed frame — that is not a switch (§ 6.4); be kept by anything outside the viewer once it has been reached |
| **5** | **the renderEngine** | Commands only — "draw this", "add these frames", "the forces changed", "throw it away". **Called by the model**, and by the handle for the drawing settings and its actions on the window — Reset, look along an axis, capture (§ 9.2, § 9.6) — and by the view context for the camera's pose (§ 11.2b). It is *handed* the master copy, the selection and the switches, works out what each frame looks like, and passes the result down. It holds nothing of its own | keep its own copy of the displayed frame; answer a question about what the data is; run a change notification of its own |
| **6** | **the drawing commands** | Small, decision-free operations that translate a processed frame into calls the library understands, plus two questions the renderEngine asks *about the drawing* to check its own work (§ 10.10). **Called only by the renderEngine.** It owns exactly one fact: the multi-frame format the library expects | decide how much work a change needs; hold state; answer anything upward about the data — the window's pose and its picture are carried up as they are, never worked out |
| **7** | **the sealed layer** | The only code that names 3Dmol. **Called by level 6**; the handle builds it, takes the window's click from it (`onPick`, § 11.6) and disposes it. **Holds the drawing copy** — the movie, the camera, the styles, the picking, the highlight spheres | keep its own frame number, or be a source of truth about coordinates. It draws the frame it is handed and offers no way to read coordinates or frames back out |

### 7.1 Where the two copies sit

The model (level 3) holds the **master copy** — that is what a save, an export, a
measurement and a server request all read. The renderEngine (level 5) is *handed*
it, works it through the switches, and produces the **drawing copy**, which lives
in the sealed layer (level 7) and exists only to be looked at.

Data goes down. Nothing comes back up as an answer about the data. Three things
cross upward, each as it is: the renderEngine's *question about its own work*
(§ 10.10), which never reaches a user; the camera's pose, which the view context
keeps (§ 11.2b); and the window's picture, which Export → Image saves (§ 11.3).

### 7.2 The shape of each surface tells you its job

The handle is nouns and lifecycle, because a tab wants *a viewer*. The model is
reads and writes with rules attached, because it is the only place truth changes.
The renderEngine is commands only, because a renderer is told what to do and not
consulted. Level 6 is operations with no decisions in them, because deciding is
level 5's job.

When a surface starts growing the wrong kind of thing — a read appearing on the
renderEngine, a decision appearing at level 6 — that is the signal a
responsibility has leaked, and it is visible before anything breaks.

### 7.3 Inside the model: one file, and helpers it hands work to

The model is not one big file. **One central file holds the structure, and hands
each real job to a small helper that does only that job.**

**When the central file builds a helper, it hands over exactly the functions that
helper is allowed to call.** The helper never reaches out on its own. The history
helper is the clearest case: it has to save and restore the structure, but it
does not need to know the file format — it is simply handed a "record the state"
function and a "put a state back" function. That keeps each helper small,
testable on its own with stand-in functions, and replaceable without disturbing
anything else.

```mermaid
flowchart TB
    DM["the central file<br/>holds the master copy"]
    subgraph subs["Helpers — internal; the entry exports one translator read"]
      IN["load a structure in"]
      SE["write the structure out"]
      ST["undo / redo history"]
      OP["the geometry edits"]
      SS["what is selected + the switches"]
    end
    DM -->|"hands it: record the state, put a state back"| ST
    DM -->|"hands it: read the atoms, apply the server's result"| OP
    DM -->|"hands it: read everything needed to write out"| SE
    DM -->|"hands it: where to put a loaded structure"| IN
    DM -->|"builds it"| SS
```

| Helper | Its job | What it is handed |
|---|---|---|
| load | put a loaded structure into the model | where to put it; how to announce a change; a way to record the first state; the server's reader (§ 4) |
| write out | read the structure out for an export — as data, never as text (§ 11.7) | the structure as data at a range of frames, the name it came in under, the frame count and the displayed frame |
| history | undo / redo (§ 11.2) | "record the current state" + "put a state back"; where the bytes go |
| edits | the geometry operations (§ 11.1) | read the atoms; apply the structure the server sends back; the server's reader (§ 4) |
| cell edit | the one cell door (§ 9.3) | the structure as data; apply the block, its notices and the edit's record; the server's reader (§ 4) |
| selection | what is selected + the switches (§ 9.5) | the server's filter question, and the label door back through the model's gate (§ 9.4) |

No helper holds the cell, deliberately. It is a field of the structure
(§ 6.2), so it lives with the structure and is edited through the one cell door
(§ 9.3). A helper holding "the cell" beside the structure that already has one
would be a second home for it, which is the thing § 5.2 exists to prevent.

Two more groups sit beside the model and are built the same sealed way: the
**renderEngine**, which turns the master copy into what you see, and the
**selection panel**, which is the panel you click in, the click-to-select wiring,
and the distance/angle maths. The panel reads what is selected; it never talks to
the 3D window directly.

---

## 8. Making and tearing down a viewer

```js
import { mount, formula } from "/static/lib/molview/index.js";

const viewer = await mount(hostEl, workspace, {
  owner: "results-structure",
  mode: "readonly",
  server: { ask },
  files,
});
if (!viewer.ok) {
  console.error("viewer failed to mount:", viewer.error);
  return;                    // dispose() is safe to call anyway
}
// … use it …
viewer.dispose();            // tears down in reverse order of assembly
```

**Dispose leaves the page as the mount found it** — every listener the viewer's
controls put on the document or the window taken off, every element it drew
removed — **but for its drawing surface, which goes back on the sealed layer's
shelf, its models, shapes and labels removed, for the next mount** (§ 9.9a). So opening and closing viewers on
a page, any number of times, leaves on it what one open and close left.

`mount` assembles a complete viewer in one call — the 3D window, the panel beside
it, the switches, and MolView's own menu surface (§ 11.4). The frame bar is the
one piece that is not decided at mount: a viewer mounts before it has a structure,
and the bar appears once a structure with more than one frame is loaded into it.

The **workspace** is handed in when the viewer is created; MolView never goes
looking for one. What it expects is the set of calls
[`workspace.md`](?doc=web/workspace.md) § 5 lists — `persist`, `readState`,
`pruneStatesAbove`, `persistDraft`, `readDraft`, each naming its tag —
and a test page standing in for it has to
provide those same calls. That is § 4's "nothing it needs comes from a global",
and it is why swapping in a stand-in is a test's business rather than a change
here.

**`owner` is also the name the work is saved under.** The viewer's identity and
its storage slot are the same fact, so it is passed down rather than worked out
again — which is what makes two viewers on one page save separately without
either of them arranging it.

> The workspace is specified by its calls, because a door that names no call,
> no argument and no answer gets filled with a guess: a stand-in implements the
> guess, every test passes, and nothing saves.

**Anywhere a structure leaves MolView, it leaves through a door handed in the
same way.** The session history writes through the workspace; an export goes
through a **files** door. MolView hands over the **structure** and names the
destination — it produces no bytes and reaches no file. Turning a structure into
a coordinate document and its sidecar is the server's one generator, which the
door asks; that is what makes "a project save and a download are the same bytes"
a consequence rather than a promise (§ 11.7).

**`owner` names the viewer, and therefore everything in it.** It is not a prefix
on a settings key; it is the identity of an instance. The structure, the
selection, the switches, the displayed frame and its range, the session history,
the renderEngine and its sealed layer all belong to that owner. Two
mounts with different owners share nothing (§ 5.6). A viewer with no owner has no
identity, which is why one is always given.

**`server`** — `{ask}`, the app's one reader of an answer (`ui-contract.md`
§ 12) — is the door every question MolView asks goes through, and it is
required: every structure arrives through a load the server answers, so a viewer
without it is refused at the mount, as one with no owner is. **`files`** is the
door an export leaves through.

**`mode: "readonly"`** freezes the master copy and changes nothing else — § 9.4.

**Mount answers as every sealed viewer's does** ([`overview.md`](?doc=web/overview.md)
§ 1.1). A viewer that cannot fit — a host narrower than the card's minimum width — renders a blank
card with the error written in it, rather than a half-built viewer.

### 8.1 What the card is made of

One card holds two things side by side: the **3D window**, and the **panel** you
select in. Between them sits the **fold handle**.

Down the window's left edge, **outside it**, the **rail** — the seven toolbar
switches of § 1.1. It is beside the window and not on top of it, which is why the
card's own width includes it rather than the drawing losing space to it (§ 8.2).

Along the window's top edge, MolView's own **chrome row**: the **View** and
**Export** menus (§ 11.4), and the **frame bar** beside them once a structure has
more than one frame. Over the window's remaining corners, the **overlays** —
the timeline badge and the measurement readout, and, hung just under the
chrome row at the window's right while the cell is shown, the **cell-origin
chip** (§ 10.3).

**The busy cover is not one of those**, and grouping it with them is a mistake
worth avoiding: the badge and the readout sit in a corner and *report*, while the
cover spans the whole window and **takes the interaction away** while a rebuild
runs (§ 10.9). One informs, the other prevents.

That is the whole of what MolView draws. A host hands over an empty element and
gets all of it; there is no per-host stylesheet and no arrangement to opt into.

**The panel has three pages**, switched by a tab bar at its top: **Selection** —
the mode toggle, the filter rows or the atom list, and the label controls;
**Cell**, a read-only readout of the resolved periodicity; and **Metadata**
(§ 8.4a). Switching pages never resizes the card.

### 8.2 How it sizes, and the one number a host must respect

**The 3D window is a square** while the panel shows, and never grows to fill
the card; folded side by side, it takes the panel's width (§ 8.3). Whatever
width is left over goes to the panel. That is the whole layout rule, and every
number below is derived from it rather than chosen.

| | |
|---|---|
| the window | a **1:1 square**, bounded below by a minimum and above by a maximum edge |
| the panel | **the leftover width**, with a minimum of its own |
| **the panel's height** | **its content's, with the square's edge as its minimum — the same value the window uses** *(2026-10-08: never a pinned height)* |

That last row is the one worth reading twice. The panel is not measured and it is
not told a height by script: it is given *the same* extent the square is as its
minimum, so the two bottom-align whenever the panel's content fits **with no
JavaScript and no fixed number anywhere**, and the panel grows past the square
only when its pinned sections (header, mode toggle, notices, the assign block)
need the room; every page is a zero-basis fill with a floor, so the one scroll
region inside it takes the leftover height and switching pages never resizes
the card. A layout that computed the panel's height from the window's would be
a second place the same fact lives, and it would be wrong for one frame after
every resize.

**The card's minimum width is the wider of the two pieces, not their sum.** Below
the sum, the card does not break — it **stacks**, window above panel, and both
are still usable. So the floor a host has to respect is the *stacked* minimum,
and only a host narrower than that is the broken embed § 8 describes, the one
that gets a blank card with the error written in it -- naming the floor and the
width it was given, *"This viewer needs at least 368px of width; it was given
292px."*

Getting that backwards — treating the side-by-side sum as the floor — makes
MolView refuse to mount in hosts where it would have worked perfectly well by
stacking.

**Everything resolves against the card, not the viewport.** The card measures
itself, so the same module dropped into a wide tab, a narrow inspector or a test
page lays itself out correctly with no per-host CSS. One consequence is a rule:
the *only* viewport-relative measure in the card's layout is the square's
maximum edge, which exists to stop the window swallowing a tall screen; the View
and Export popovers, fixed to the viewport so the window cannot clip them
(§ 11.4), are bounded by the viewport too.

### 8.3 The fold

The panel folds away, and what "away" means depends on which layout is showing:
**width** collapses to nothing when the two sit side by side, **height** does when
they are stacked. Side by side, the window takes the width the panel gave up and
becomes a wide rectangle of the same height; stacked, the window does not move
and the height goes back to the page.

**The handle's arrow points where the panel will go**, not at where it is. Side by
side with the panel on the right: unfolded it points left, *"collapse this away"*;
folded it points right, *"bring it back out"*. Stacked, the same rule reads up and
down.

**The arrow rotates; the handle does not.** Rotating the handle itself would swap
its width and height, which in the stacked layout turns a small grip into a tall
rail lying across the window. Only the glyph turns.

### 8.4 The panel reads one state, and it reads it whole

The panel is a **reader of the selection store** (§ 9.5), and the shape of that
relationship is as much a part of the design as the store's contents.

**One state, handed over whole.** The panel does not assemble what it draws from
a dozen separate reads; it is given a single settled snapshot — which atoms are
selected (a set, § 9.5), which editor is showing, the filter rows, how they
combine and what the last apply found, and every switch. It is handed one on subscribing, so the first paint
needs no separate fetch, and another after every change.

That is not a style preference. **A fact the store keeps but does not hand over
does not exist**: a reader cannot see it, falls back to a guess, and the feature
looks implemented while it is dead end to end. One snapshot with everything in
it makes that failure impossible rather than merely unlikely.

**The filter is edited a row at a time.** A user adds a row, types in it, changes
its kind, removes it, and chooses how the rows combine — each of those is its own
small change, because that is what the controls are. A surface that only accepted
the whole set of rows at once would make the panel rebuild and re-send state it
was in the middle of editing.

**The rules the rows become are the server's, not MolView's** (§ 9.5, § 11.1).
The panel names its rows in the same vocabulary the server evaluates, so there is
no translation table in between to drift — with the single exception of atom
numbering, which crosses at exactly one point (§ 11.5).

### 8.4a The Metadata pane — read through, and edited where the structure is saved *(user, 2026-08-29; 2026-10-03)*

The panel's third page, beside Selection and Cell.  It renders the
structure's **`info` store** — metadata that is not part of the
structure and not in its hash (`model/structure.md` § 2.2a), a JSON
dict of key → value — with an honest empty state when nothing is
recorded.

**Which keys exist is the host tabs' business**, through the host's
doors (`viewer.data.info` — § 9.3): a run's file opened on the Results tab
arrives carrying the finished run's electronic contract
(`info.calculation`), what the run did to the geometry it left
(`info.relaxation`) and the run records its structure carried in
(`info.record_history`, below), the server's one read of it
([`model/parse.md` § 5b.1](?doc=model/parse.md)) — each naming the run it
came from, in its `source` and in its own words, `said`, which the tree shows
as it shows every field: the page composes no sentence of its own; a future
tab records whatever describes its structure.

**Read through, not scrolled past** *(user, 2026-10-03: "we need a good
way to go through them")*.  A run's recorded contract and relaxation fill
343 lines as raw JSON — the 150 held atoms, twice — so the page shows the
store as a tree:

- **each entry is a section that folds**, its line saying what it holds —
  its first few values, and how many more;
- inside, **one row per field**; a nested block is a section of its own;
  **a list longer than a line folds to its count** (*150 items*) and opens
  as one wrapped line, never one item to a line; a long string — a
  fingerprint — is cut short, its whole text a hover away;
- above the entries, pinned while they scroll: **a filter** that keeps the
  fields whose name or value matches, *expand all* / *collapse all*, and
  **the store as raw JSON**.

The page scrolls as a whole when it is taller than the panel — the Cell
page's rule — so a long store is never cut off.

**Edited where the structure is saved** *(user, 2026-10-03: "we need to
allow user to edit it too"; "a: yes, b: yes")*.  On a viewer that saves
its structure — the Molbuilder tab — a person changes a
field's value in its row, adds an entry, removes one, or edits an entry —
or the whole store — as JSON, applied only when it parses (the whole store
must be a JSON object); otherwise the error is shown and nothing changes.
**A read-only viewer — the Results tab — reads only**: its store is what
the opened file carries — a run's, read from the run's files; a saved
structure's, from its sidecar — read again at every load, so an edit there
would vanish on the next one; the page says where to edit instead.

**A person's edit is an edit; a host's write is not.**  The person's
doors — `data.info.edit(key, value)` and `data.info.drop(key)` — are
**gated**: refused on a read-only viewer, and recorded on the history like
any other edit — each lays a point of its own (§ 11.2), so Retract takes it
back; the whole store applied as JSON is one edit, and lays one point.  The host's doors — `set`, `remove` — stay ungated and silent: a
page describing what it loaded has changed nothing the person made.

**An edited record says so.**  A block that names its `source` — a run's
recorded contract (`calculation`) and relaxation (`relaxation`), both
written from the run's own files — is no longer what that source said
once a person changes it, so the edit stamps it `edited_by_hand` with the
time, beside the two flags an edit to the structure sets (below); and
every reader that weighs it as evidence says its values are the person's
word, not the run's — the relaxation check does
(`validation/sidecar.py::check_relaxation_record`,
[`engines/vibration.md`](?doc=engines/vibration.md) § 2.2).  Nothing
refuses it: the person may state what they know; the reader says whose
statement it is.  A hand edit is the person's, and keeps no copy of what it
was (`model/structure.md` § 2.2a, *A hand edit makes none*).

**The record history — the run records a structure carried into a run**
*(the user, 2026-12-09, 2026-12-14; `model/structure.md`
§ 2.2a)*.  A structure opened from a run holds, in `info.record_history`, the
run records the structure it started from carried — each *left when it
entered* that run.  The page shows it as a section of its own, below the
entries and above Customized — never as an entry of the tree: one line per
record, oldest first — why it left, when, and the run it came from (its
`source`), the whole line its hover — each opening to the record as it was,
read only; a line whose own words hold the filter shows its record whole.
On a viewer that saves its structure each line has **Clear**, naming its
record, asked first, in place: it takes the line out through the person's
doors (`data.info.edit` / `drop`), an edit like any other — the history is
the person's file to clean.  A read-only viewer reads only.  The key's name
and its entries' fields are the server's, held once in the translator
(`RECORD_HISTORY`, `recordHistoryOf`, `historyCleared` in `model-jobs.js`),
as the shaped metadata keys are (§ 6.2); the raw JSON shows the store as it
is, the history in it.

**A Customized section — the structure's named values, and the displayed
frame's** *(W39, user 2026-09-27; `archive/2026-10-09-plan-consolidation.md` § 5z.8 F, 2026-10-09)*.  Below the
`info` entries the page shows the structure's `customized` rows
([`model/structure.md`](?doc=model/structure.md) § 2.2d) — one row each, name,
value, unit as written and note: no unit shown for a row whose name carries
it (`temperature_k`: its `unit` is blank, the name says it) nor for a count's
`1` — and, on a structure of several frames, **the displayed
frame's rows** under its number (*frame 2 of 7*), following the frame bar: a
frame change redraws that section alone, through `onFrameChange` (§ 6.4).
Unlike `info`, a row IS the structure — it says what the structure is for a
task — so its doors, `data.customized.set` / `remove` (§ 9.3), are the person's
and gated like every edit (§ 9.4): on a viewer that saves its structure — the
Molbuilder tab, which holds one frame — a person adds, changes or removes a row,
of the structure or of its frame, and the edit is recorded on the history; on
every other viewer the section reads only. A frame set's rows are written by
what made the set — the motion toolkit, a person's script through
`Structure.set_customized(…, frame=i)` — never in the browser.

**`info` is not core data.**  § 9.4's one question — *does this change
the structure the calculation ran on?* — answers no: `info` describes
the structure, it is not the structure.  So the host's `info` doors are
**ungated on a read-only viewer** (that is precisely what lets the
read-only Results viewer attach the contract before an export), they
never raise the timeline badge, and the store never enters
`geometry_hash` (`model/structure-molstruct.md` § 3).  It rides
`installMolecule` in and `exportFile` out, so what the pane shows is
exactly what the `.xyz + .molstruct.json` pair will carry — and the
**Export menu says so** (user, 2026-08-29): when the store is
non-empty, a line under the Data section names the recorded keys
("Includes metadata: …"), so nobody has to open the pane to learn
their export carries more than geometry.  The Metadata tab wears the
panel's presence dot in the accent tone for the same reason —
recorded, not warned.

**A HOST THAT RE-LOADS MUST RE-SUPPLY THE STORE** (user, 2026-08-30).
`installMolecule` REPLACES the structure, and the store is a field of
the structure — so a load with no `info` in it does not merge, it
empties.  A host that loads ONCE may attach the store afterwards
through `data.info.set`; a host that REBUILDS — the Results trajectory
rebuilds on its first load and on a poll that is not a provable
continuation of the frames it holds (the atom count or the cell changed,
the frames shrank, the last frame it holds rewritten, an append that did
not land), never on a poll that only appends frames or brings nothing
new — hands the store to every `installMolecule` call (it rides the
server's frame-0 envelope), or it lasts until the next rebuild.  The
load parameter is also the only way the store is on the atoms *before*
anything can read them (§ 6.4) and the only way the history anchor is
recorded WITH it (§ 11.2) — the same argument the frames won on.

**WHICH SIDE FINDS IT.**  Never the viewer: it has no idea what
describes the run on screen, and never looks.  The tab a viewer sits in
does — and for a run directory that is ONE server-side composer,
`parse.dirs.run_info.run_info`, so the doors that ask cannot
come to disagree.  **A new metadata category is a new KEY in the block
there**, listed among the run's records in `structure.RUN_INFO_KEYS` so a
deck leaves it behind and the record history keeps it; the run door's view
adds the record history beside them (`structure.info_entering`,
`model/structure.md` § 2.2a).  That is the whole reason `info` is a free
dict rather than a field per category: the labels and the box BECOME
the structure, while `info` only describes it.

**The store arrives in the CANONICAL envelope.**  It is a field of a
`Structure`, so it comes back inside `payload.structure`, exactly like
`title` — never as a flat top-level key.  A reader that looks for a flat
`payload.info` finds nothing, and every structure arrives with an empty
store at HTTP 200: a saved pair loses its recorded contract the moment it
is re-opened, a modify op wipes a Results tab's contract (`applyOp`
installs the server's answer the same way a load does), and with the store
gone the `structure_modified` flag below has nothing left to mark.

**An edit outdates a recorded contract** (user, 2026-08-29).  When the
store carries `info.calculation` and an edit lands, the flag is recorded
beside the contract, inside the edit's own change — before its point is
laid, so the point and the draft carry it; a read-only viewer or a failed edit
never flags.  Neither
flag is ever cleared by the viewer (Retract is how an edit is un-done)
and both ride the pair like everything in the store.  **The edit that first
sets a flag says so** *(the user, 2026-12-09: "the user should be
notified")*: its answer carries the notice `structure.record_outdated`
(info), naming the record and its run — the one answer every edit leaves
through asks the structure the edit made whether it marks a record the
structure it was given did not (`Structure.outdated_since`; § 6.8: it lasts
as *The lifetime rule* says, so it is said once).  A label write, which makes no
request, says it in the browser, where `labels_modified` is decided.

**WHO DECIDES IT, IN ONE LANGUAGE** *(2026-09-21)*.  The edit itself
decides, and every geometry and cell edit runs in **Python**:
`Structure.mark_contract_outdated()` is called at each edit exit in
`modify.py` and inside `periodicity_gate.apply_edit` -- there, only when the
box the edit leaves differs from the one it was given (cell, origin, axis
kinds, vacuum): an Apply that changed nothing keeps the run's record, its
charge and spin among it (2.77.5; F12's review, G-D1) -- and the answer
carries the marked `info` back inside the answer's `structure`, the one
shape every door answers with (`/api/modify/<name>` and
`/api/structure/periodicity` alike).  The browser **adopts** that answer and never
re-decides it; `structureFromServer` and `applyCell` are where it lands.
The one exception is `writeLabel`, the only edit that makes no request
at all — it rewrites `annotations` in place, so `labels_modified` is
decided in the browser because there is nowhere else it could be.  Two
languages setting one flag is how they came to disagree about what an
edit had actually done.

**TWO FLAGS, because they invalidate different things** *(user,
2026-09-07)*.  The settings a later calculation inherits are
`mesh_cutoff`, `kgrid` and its offset `kgrid_displacement`,
`xc_functional`, `electronic_temperature`, and the charge and spin the
run carried — and **a label write cannot invalidate any of them**: labels
are names for atoms, and no setting is a function of a name.  One flag
for geometry, cell and label edits alike would cry wolf on renaming a
region, which is a routine thing to do to a junction.  So:

| flag | set by | what it invalidates |
|---|---|---|
| `calculation.structure_modified` | a geometry op, a cell op | **the inherited settings.** Mesh cutoff is a grid density over the CELL and the transverse k-mesh samples the reciprocal cell, so both were converged for a geometry that is no longer there |
| `calculation.labels_modified` | a label write | **the region assignment.** Not the settings — but on a junction the electrode/device partition IS labels, so which atoms were the left electrode, the device, the frozen set may now differ from what was relaxed |

Neither flag says the pair is wrong; both say a later reader must not
assume.  A reader that wants "was this touched at all" asks for both —
it must not ask for `structure_modified` alone and call that its
answer, which is the mistake the one-flag shape invited.

### 8.5 The controls, and what each one reads

Every control MolView draws is a **caller of the model** — the same doors a tab
would use, meeting the same rules and the same read-only gate. None of them holds
a fact of its own, and none reaches the drawing directly.

| The control | Reads | Writes |
|---|---|---|
| **the frame bar** — slider, ‹ ▶ ›, loop, speed | the displayed frame and the count, from the model (§ 6.4); whether it plays, loop and speed, from the handle | the displayed frame, through the one write everyone uses; play, pause, loop and speed, through the handle (§ 9.2) |
| **the rail** — atom numbers, forces, cell, axes, isolate, **measure**, Reset (§ 1.1) | each switch's lit state **from the store that owns it** — five from `selection`, measure from `measurement` (§ 11.6) | the five switches to `selection`, measure to `measurement`; **Reset** writes nothing — it re-fits the camera through the handle, the one thing on this card that is neither data nor a switch (§ 9.6) |
| **the View menu** — style, radius, background, projection | `view` | all four to `view` |
| **the panel** | one snapshot of `selection` (§ 8.4) | the selection, the filter rows and labels; on the Metadata page the `info` store and the named values (§ 8.4a); a row click while measuring goes to `measurement` through `pickAtom` (§ 11.6) |
| **the measurement readout** | whether the ruler is on — its *Measuring is on* line, shown while it is, picks or none (§ 11.6) — and which atoms are picked **and in what order**, from `measurement` (§ 11.6) — **not** from `selection`; their coordinates from the **master copy** at the current frame | the track's **Clear**, to `measurement`, and nothing else |
| **the Export menu** | what to export, over which frames, and where it goes (§ 11.4); the frame range's default from the model (§ 6.4) | nothing in the viewer |

> **Speed is the handle's**, in milliseconds per frame; the box sets it and shows
> what was taken — typing 5000 settles the box to 3000. One home, because a box
> and a timer that each held a speed would show one and play at another. Held by
> `test_the_speed_box_sets_playback_and_shows_what_playback_took`.

> **Isolate has one control, on the rail** (`◉`). A second control for one
> switch is what § 5.2 forbids.


**The frame bar is the clearest case of "one control, two owners."** The frame
number is the model's (§ 6.4) and playback is the handle's (§ 9.2), so the bar
reads each from where it lives rather than from whichever object is nearest. A
bar that read the frame from the handle would be reading a mirror — and § 9.2
retires exactly those forwarded reads.

**The rail and the View menu hold two different kinds of thing, and § 9.6's
question is what sorts them.** *Does working out what a frame contains require
reading this?* Atom-number labels, force arrows, the cell, the axes and isolate:
yes, so they are switches and they live in `selection`. Style, radius, background
and projection: no, so they go straight to the drawing and live in `view`.

That is why they are two controls and not one menu with two halves. A switch
changes **what is in the picture** and a user reaches for it while looking at the
molecule — so it is one press on the rail, always visible. A drawing setting
changes **how the same picture is painted**, is set once and left, and can afford
to be a menu away.

Neither is a second home for anything: both write into the store that owns the
fact, exactly as the panel does (§ 11.4 — where a control sits and where a fact
lives are different questions).

**The measurement readout never touches the drawing.** It takes atom numbers from
the ruler's own track (`measurement`, § 11.6) — not from the panel's selection —
and coordinates from the master copy, which is exactly why
it stays correct while a trajectory plays and under isolate, where the drawn
numbering no longer matches the real one (§ 11.6).

**Reset is the handle's**, and it is the one control here that writes to neither
store. § 9.6 keeps the camera out of every layer above the drawing, so there is
no setting for Reset to change and nothing to read back: it is an **action on the
window**, like playback, and it sits where playback sits. Any other owner would
have had to hold something about the camera in order to offer it.

---

## 9. The APIs, and who each one serves

Eight surfaces, outermost first — each with who calls it and what it is for —
plus one rule (§ 9.4) that cuts across all of them.

### 9.1 The module entry point

`mount`, `formula`, `toDisplay`, `fromDisplay` and `geometryOf` (§ 4). Nothing
else in the module is importable, and this is the only import a consumer ever
writes.

### 9.2 The handle — for a tab that wants a viewer

**What it must be able to do, and what it refuses:**

| A tab must be able to | Refused, deliberately |
|---|---|
| find out whether it got a viewer, and tear it down | reaching the 3Dmol object, or the DOM inside the card |
| reach everything this viewer holds — the structure, the selection, the frames, the drawing settings | reaching *another* viewer's; or reaching any of it except through the model, which is where the rules and the read-only gate live |
| run the movie — play, pause, ask whether it is playing, hear it start and stop (`onPlaybackChange(fn)`, `fn(playing)`) | owning the timer. Playback lives in the mount layer and moves the frame through the same write everyone else uses (§ 6.4) |
| hear that something changed | polling for it |
| change what the viewer shows — the data, a switch, a drawing setting (§ 10.1) | hand in a finished appearance. There is no "set the arrows", "set the atom-number labels", "show a busy state", "add a toggle". Arrows, labels and the highlight are **worked out from the data** by the renderEngine, never given to it |

**The handle contains the model; it does not mirror it.** This is what being
owned forces: a mirrored read on the handle is a *second surface over the same
fact*, and one of the two is the one somebody forgets to update. So the handle
carries lifecycle, playback, and one
route to the model; the model carries the data API with the selection and view
stores beneath it.

Adding a read to the handle that the model already answers is the specific move
this rule forbids.

In the examples below that one route is written `viewer.data` — the handle is the
viewer, and `viewer.data` is that viewer's model. There is no other way to it,
and no other viewer's model is reachable from it.

The handle carries sixteen names, and not one of them mirrors the model: `ok`
and `error`, `dispose`, `data`, `play` / `pause` / `isPlaying` /
`onPlaybackChange` / `setLoop` / `getLoop` / `setSpeed` / `getSpeed`,
`onChange`, and the window's actions `resetView`, `lookAlong` and `capture`.

**A frame the movie passes through is not one being looked at.** Playback
moves the frame through the one write (§ 6.4), so everything following the
frame redraws at each — drawing is local. What asks the SERVER about the frame
shown waits for the frame playback stops on: the view context writes nothing
while the movie plays and writes once when it stops (§ 11.2b), and a tab's
per-frame question — the transport report's PDOS of a selection
([`results.md`](?doc=web/results.md) § 2.5) — is asked once, there. Playback
is announced once per start and once per stop (`onPlaybackChange`), never on a
restart at a new speed.

**Playback's settings are set and read; playback itself is just done.** `play`
takes **no arguments** — speed is `setSpeed(ms)` / `getSpeed()`, beside `setLoop`
/ `getLoop`, because they are the same kind of thing. The unit is **milliseconds
per frame** the whole way down: the box sets ms, the handle holds ms, the timer
is given ms. Nothing converts.

**The clamp belongs to the handle, not the box**, so § 1.1's 20–3000 ms holds
for every caller and not only for the one with an `<input min max>` in front of
it; nonsense leaves the speed alone instead of stopping the timer.

> A rate in frames per second would publish the timer's own parameter through
> the handle — a caller could run playback at a speed the frame bar never
> shows — and a guard against a zero rate would cap the slow end; milliseconds
> per frame, clamped at the handle, has neither failure.

### 9.2a What leaves through the handle *(user, 2026-08-31)*

*"Why would you expose all internal when there is no need for outside user to
have them?"*

`mount` returns `data`, and it is not the model: its `selection`, `view` and
`measurement` are surfaces over the stores, not the stores, so a tab reaches a store's reads
and only the writes a surface carries.

The module's own pieces — the panel, the view context, the render engine — are
still handed the model itself, because **they are the module**. A tab is not,
and it gets surfaces instead, under the rule the code states:

> **Reads are open, and the only writes that leave are the ones a consumer was
> found to need.**

Each surface reads through its store's snapshot (`getState`) and `subscribe`,
and carries the writes a consumer uses. The selection's is `get`, `getState`,
`subscribe` and one write, `setSwitch` (a tab's arrow scale); picking,
filtering, labelling and the rest of the selection's writes are the panel's,
and stay inside, as do `selection.switches()` (the switches are in the
snapshot); `view.reset`; `measurement.get` and `measurement.toggle`. The two
`toggle`s have a ROUTER: a pick is written by
`pickAtom`, which decides whether a click means measuring or selecting (§ 11.6)
— so a consumer calling `toggle` beside it writes straight past the rule.
Anything wanting to toggle an atom calls `pickAtom`.

`measurement` additionally has no `adopt`: the picks do not persist (§ 11.6), so
there is nothing to adopt them from.

Everything else on the model — `applyOp`, `installMolecule`, the frame doors,
the history, the getters — passes through unchanged. The surface narrows three
properties; it does not re-list the model, so a door added to the model is
reachable without anyone remembering to add it here.

### 9.3 The model — the one place the structure lives

*(2026-10-14: `getStructure` answers in this module's words, as § 9.3a says,
and the metadata keys it does not open ride in it as `otherMetadata`, the one
object the translators carry — no field list of its own; `model/overview.md`
§ 2.2a; [`archive/2026-10-18-5ab-remapped-state.md`](?doc=archive/2026-10-18-5ab-remapped-state.md), R1.)*

Every read of data returns a **copy**, so changing what you were given can never
change the viewer. The two entries that are not data — `selection` and `view` —
are doors rather than values: reaching one is how you *ask* for a change, and
every change asked for through one meets the same rules as a change asked for
here (§ 9.4). Nothing outside holds on to a door after it has used it.

The surface is organised by **what a caller needs**, not by how the internals
happen to be split. **One need, one main way in.** Where several names serve one
need, exactly one is the main one and the rest are narrower cuts of it; a cut may
disappear, but it must never grow into a rival.

The last column is the read-only rule (§ 9.4), read straight off this table
rather than maintained separately.

| The need | The main way in | Narrower cuts of it | Changes the master copy |
|---|---|---|:--:|
| Get the whole structure | `getStructure` — the master copy entire: the elements, the per-atom facts, the cell block, **every frame** and its forces (§ 6.3) | `getAtoms`, `getElements`, `getCoordinates`; `getRegions` — the atoms grouped by the label they carry, the reserved ones among them (§ 6.6) | — |
| Get the cell | `getUnitCellInfo` — the cell as it will actually be used, with the defaults filled in for whatever the structure left unsaid, so it always has an answer. Those filled-in values are **the server's own**: it sends them beside the raw ones, and this reads them rather than working anything out (§ 6.2 — MolView interprets none of it) | `getUnitCell` (the raw 3×3 or `null`), `getUnitCellOrigin`, `getAxisKind`, `getVacuum` — **what the structure actually says**, `null` where it says nothing | — |
| Get one frame's coordinates | `getFrameAllAtoms(i)` — **every** atom, original order, before isolate cuts anything down | | — |
| Know / move / follow the displayed frame | `currentFrame()` · `frameCount()` · `setCurrentFrame(i)` · `onFrameChange(fn)` (§ 6.4) | | — |
| **Build a request from the structure** — anything the server must check, generate from, or write | `exportFile(range)` — the structure **in the server's words**, over a range of frames, plus the name it came in under (§ 11.7). The range defaults to **the frame on screen**. This is what a request body carries; a tab never assembles one (§ 9.3a) | | — |
| Hear that the structure changed | `subscribe(fn)` — the structure only; the frame has its own channel | | — |
| Reach the selection / the drawing settings | `selection` (§ 9.5) · `view` (§ 9.6) | | — |
| Put a structure in | `installMolecule(input)` | | **yes** |
| Start empty | `clear()` (§ 6.7a) | | **yes** |
| Edit the geometry | `applyOp(name)` (§ 11.1) | | **yes** |
| Edit the cell | `commitPeriodicityOp` — the one way the cell changes | | **yes** |
| Load or extend the frames | `reloadFrames` · `addFrame` · `addFrames` · `setForces` | | — *(delivery, not a change — § 9.4)* |
| Write a named value about the structure, or about its frame | `data.customized.set` · `data.customized.remove` (§ 8.4a) | `data.customized.list` — the read; `data.customized.made` — the row as the server makes it, which changes nothing | **yes** |
| Tag the selected atoms | the label door on `selection` (§ 9.5) — the atoms it applies to are the selection, but what it writes is the structure | | **yes** |
| Save a point, and move through the sequence | `save(step)` · `load(step)` (§ 11.2) | `undo`, which is exactly `load(-1)`. `load(0)` is not a move — it puts back the point you were on | **yes** |
| Know where you are in the history | `state_index` · `uncommitted` · `retract_to` | | — |
| Make several changes land as one | `beginChange` · `endChange` — the bracket of § 11.2: writes asked for inside are held, and one lands at the end carrying the settled state | | — |
| Ask which kind of viewer this is | `mode` — so MolView can hide the controls the gate would swallow (§ 9.4). Configuration, not data: the gate is still what makes the guarantee true | | — |

Eighteen needs. That count is the honest measure of the surface; everything else
is a narrower cut, and a cut earns its place only by being what a caller actually
asks for.

**A cut has to be a cut, not a rival.** Each one returns exactly what the main
way in holds for that field, which is only checkable because the main way in
holds it: `getStructure` carries the coordinates, so `getCoordinates` can be
compared with it and a request needs one read. (`getRegions` earns its place by name: "which atoms are the
electrodes" is a real question, and it is a *cut of the labels* — not a second
place where groups of atoms are stored, § 6.6.)

Two rows are worth naming. **Tagging** looks like a selection action and is a
structure change, so it is listed here where the gate can see it. **Reading the
history position** is a row of its own, apart from the writes that move it: a row
has to be one kind of thing, or the question "does this change the master copy?"
has no single answer.

#### The surface, with its parameters

The table above is the *needs*. This is the same surface written out as calls, so
a caller does not have to infer an argument. **With nothing loaded every data
read answers `null`** — "there is nothing here", which is a different answer from
"a structure with no atoms" — and those below that do not are marked.

| Call | Parameters | Answers |
|---|---|---|
| `getStructure()` | — | the master copy whole, every frame, in this module's words — its fields § 6.2's |
| `getAtoms()` | — | `[{index, element, labels, residue}]` |
| `getElements()` · `getCoordinates()` | — | the elements; `{frames, forcesPerFrame}` |
| `getRegions()` | — | `{label: [atom…]}` |
| `getLabelsOffered()` | — | the labels the structure arrived with, as the server served them: the kind's, then the held ones marked `held`, `[{name, description, held?}]` (§ 6.6; *The viewer does hold the SPELLINGS*) — **`[]` with nothing loaded**, not `null`: a list the choosers read |
| `getContactDistances()` | — | the measured metal-to-anchor contact distances the structure arrived with, `[{metal, anchor, d}]`, as the server served them (§ 11.6) — `[]` with nothing loaded |
| `getNotices()` | — | what the server said about the answer now showing — after a label write, the conditions it kept and its own receipt (§ 6.8) — `[{severity, message, about}]`, or `null` |
| `getFrameAllAtoms(i)` | `i` — frame index, 0-based | every atom of that frame, original order |
| `getUnitCellInfo()` | — | the cell **as it will be used** — `{cell, box_corner, axis_kind, vacuum, outside}`, each `null` where there is nothing; `box_corner` is the server's, where the box is drawn (`structure-periodicity.md` § 6.0), never worked out here; `outside`, the box's own findings that atoms lie outside the cell or past a face, `[]` when every atom is inside — the server's, for this structure as it stands (`web-api.md` § 1). **Never `null` itself** |
| `getUnitCell()` · `getUnitCellOrigin()` · `getAxisKind()` · `getVacuum()` | — | what the structure itself states, `null` where it states nothing — `getUnitCellOrigin()` is the STATED origin — the person's, or an engine's — `null` for *Automatic* |
| `currentFrame()` · `frameCount()` | — | **`0` with nothing loaded**, not `null` — they are counts |
| `setCurrentFrame(i)` | `i` — resolved against the range, never taken on trust | — |
| `onFrameChange(fn)` · `subscribe(fn)` | `fn` | an unsubscribe function |
| `exportFile(range)` | `range` — `{from, to}`, inclusive, 0-based, clamped to what exists. Omitted means the displayed frame alone | `{name, structure}` — ONE envelope, the range's frames and their rows inside it: `positions` and the frame's rows as the structure's frame 0 for one frame, `frames` and `metadata.customized.frames` for several (`model/structure.md` § 2.2e). `null` if the geometry and the per-atom facts disagree |
| `mode` | — | **`"editable"` or `"readonly"`**, never `null` |
| `state_index` · `uncommitted` · `retract_to` | — | the position; whether there is work not on the sequence yet; the point `load(-1)` would put back — `load`'s own target, a point the server refused stepped past (§ 11.2) — or `null` when there is none |
| `installMolecule(input)` | `{path}` **or** `{structure}` **or** `{text, filename}`; `frame?` — one frame of a file of several, 0-based; without it the whole file arrives, which a read-only viewer takes and an editable one refuses when it holds several frames (§ 9.4, *"pick a frame"*); plus `frames?` + `forces?` for a run's own trajectory (§ 9.3a, § 11.7's one exception) and `enforce?` (§ 9.4); `restore?` — with `{path}`, the file read in the user order (`model/overview.md` § 2.2a) | the structure · `null` if there was nothing to do · **throws** if it was refused (§ 6.9) |
| `clear()` | — | `true` — back to EMPTY, the cell and the metadata gone with the structure (§ 6.7a) · `false` when read-only |
| `applyOp(name, args)` | `name` — a row of § 11.1's table, and the route segment. `args` — that operation's own arguments, flat | the structure · `null` if there was nothing to do · **throws** if it was refused (§ 6.9) |
| `commitPeriodicityOp(op, payload)` | `op` — `vacuum` · `axis_kind` · `cell` · `box_corner` (the origin the person assigns; `null` is *Automatic*) · `block`. `payload` — that op's value; `null` clears | the cell block · `null` if there was nothing to do · **throws** if it was refused (§ 6.9) |
| `reloadFrames(frames, opts)` | `opts` — `{forces?, enforce?}` | — |
| `addFrame(frame, opts)` · `addFrames(frames, opts)` | `opts` — `{forces?}` | — |
| `setForces(perFrame)` | one entry per frame; `null` clears | — |
| `save(step)` | `1` — a new point, dropping everything above. `0` — rewrite this one | did it land |
| `load(step)` | `-1` back · `+1` forward · `0` **restore, not a move** | the point, or `null` |
| `undo()` | — | exactly `load(-1)` |
| `beginChange()` · `endChange()` | — | the bracket (§ 11.2) |
| `selection.writeLabel(name, verb, atoms?)` | `verb` — `replace` · `add` · `remove`. `atoms` defaults to the selection | did it apply |
| `data.customized.list(frame?)` | `frame` — omitted, the structure's rows; an index, that frame's (0-based) | a copy of the rows, `[]` when there are none |
| `data.customized.made(name, value, opts?)` | `opts` — `{unit?, note?, frame?}`; asks `/api/structure/row` (§ 11.1) with the structure on screen | a promise of the row as the server writes it into that structure — every rule of a named value asked there (`model/structure.md` § 2.2d) · **rejects** with the rule's refusal in its words; changes nothing, so it runs on a read-only viewer too |
| `data.customized.set(name, value, opts?)` · `data.customized.remove(name, opts?)` | `value` — a number, text or true/false; `opts` — `{unit?, note?, frame?}`. `set` lays the row `made` answered, every rule of a named value asked there; a frame outside the range is refused naming the count | `true` when it applied (or there was nothing to change) · `false` read-only, nothing loaded, or (`remove`) no such row · **throws** for a frame outside the range |

> **`getStructure` lists no field of its own**: it returns every field the
> structure carries, so a field is never dropped on a read. A cut documented as
> the whole is worse than a cut, because the caller does not know to go
> elsewhere.


#### The cell, the axes and the vacuum — what is given and what is derived

Three of the four cell values can be shown to a user **without ever having been
set by one**, and telling those apart is the whole job of the Cell page. This is
the rule, verified against the server's resolver
([`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) § 3).

| Row | Shown | Counts as a **default** when |
|---|---|---|
| **Lattice** | the box as it will be used | there is no explicit `cell` |
| **Origin** | the corner the box is drawn from (the server's `box_corner`), tagged *(Automatic)* or *(fixed)* — the row's own words in place of *(default)* | the structure states no offset — *Automatic*, the structure's centre aligned with the cell's centre; one it states is *(fixed)* (§ 10.3) |
| **Axes** | `periodic` · `isolated` · `transport`, per axis | unset **or** every axis is `isolated` |
| **Vacuum** | the per-side gap, per axis | the structure states none (`null`) |

**Axes are value-based on purpose; vacuum is not.** A fresh molecule loads with
every axis `isolated` — that *is* the default, whether or not somebody chose it,
and the tag reports that **the value being displayed is the default one**. A
vacuum has three states — a number, zero, and never chosen — and only the last
is the default: a zero somebody typed means *"no gap"*, a choice, so it is not
tagged.

**Where a derived box comes from.** With no explicit `cell`, the server resolves
one per axis kind — and the kinds are not interchangeable:

- **`isolated`** → `bbox + 2 × vacuum`. Vacuum is the gap on **each face**, so
  the molecule sits centred with that clearance on both sides. Widening the
  vacuum widens the box.
- **`transport`** → `bbox`, and **vacuum is ignored** — the device length is
  matched to the structure, because padding a transport axis would insert vacuum
  into the lead.
- **`periodic`** → **an error, never a bounding box.** A repeating axis needs a
  commensurate lattice that came from construction or import; deriving one from
  where the atoms happen to sit would invent a periodicity the crystal does not
  have.

That third rule is why **`axis_kind` is the one field MolView will not default**.
`getAxisKind()` returns what the structure says and `null` when it says nothing,
because periodic / isolated / transport is a *scientific choice*: guessing
`periodic` would silently generate a wrong boundary for a transport cell. Vacuum
left unset is `null`, and the box takes the default gap; the axis kinds do not
default at all.

> The four rules are written here, not only in the code: without them a Cell
> page cannot show the cell vectors, or tell a box a person fixed from one
> resolved out of their vacuum.

**`getFrameAllAtoms(i)` is named for exactly what it promises:** every atom of
frame `i`, in the original numbering, before isolate cuts anything down.
That is what its callers want — measurement resolves the ruler's picked atoms against it,
and export writes the frame from it. Naming the promise means no call site has to
restate it, and there is no rival: reading coordinates back out of the drawing
would give the isolated subset under its own renumbering, which is a different
thing and one MolView does not offer.

**The `info` doors** (§ 8.4a): the host's ``data.info.set(key, value)`` /
``data.info.remove(key)`` / ``data.info.get()`` (a read-copy), and the
person's ``data.info.edit(key, value)`` / ``data.info.drop(key)``.  Values
are JSON only; the store rides the structure through every install and
export — a structure installed without one has none (§ 8.4a: a host that
re-loads re-supplies it), `clear()` takes it with the structure, and otherwise
it is removed only by an explicit `remove` or `drop`
(`model/structure.md` § 2.2a).  The host's are ungated in
read-only mode and badge-silent in editable mode — `info` describes the
structure rather than being it, which is § 9.4's one question answered.
The person's are gated and recorded on the history, and stamp
`edited_by_hand` on a block that names its `source` — the Metadata page
is their caller.

**The `customized` doors** (§ 8.4a; `model/structure.md` § 2.2d): `data.customized.list(frame?)`,
`made(name, value, {unit, note, frame})`, `set(name, value, {unit, note, frame})`,
`remove(name, {frame})` — `frame` omitted, the structure's rows; an index,
that frame's. `set` and `remove` are the model's only writers of either list,
both of them gated (a row is the structure, not a note about it) and recorded
on the history; `set` lays the row as it is handed — the row `made` answered —
and checks nothing of it. **Every rule of a named value is the server's,
asked where a person makes a row** — its form, its unit (a name that carries
its unit leaves `unit` blank, any other number states one, a text none), a
name the structure's or a frame's, never both: `made` sends the structure on
screen and the named value to `/api/structure/row` (§ 11.1), which writes it
through the structure's one door (`Structure.set_customized`), and answers the
row as the server writes it — or throws the rule's refusal in its words
([`model/structure.md`](?doc=model/structure.md) § 2.2d); it changes
nothing. The Info page's *Apply* asks `made`, says a refusal (*Not applied
-- …*), and `set`s what it answers; its unit field says the rule in its own
words (*1 for a count; blank if the name ends in it*). The save, the
download and the hand-over carry a structure's rows as they are — a record
an earlier molbuilder wrote leaves every viewer as it came. **The frame rows move with the
frames**: the one place frames arrive in the model — a load, an append, a
reload, a restore — moves `frames`, `forcesPerFrame` and `rowsPerFrame` in the
same step, so no list is ever a frame longer than another.

### 9.3a Handing the structure to the server

Everything the server is ever asked about a structure — check this, generate an
input from it, write it to a file — needs the same four things: the coordinates,
the labels, which atoms are held still, and the cell. **All four are part of the
structure**, so one read holds them all.

**Two doors, and they answer two different questions.**

| You want… | Ask | You get |
|---|---|---|
| to **look at** the structure — how many atoms, what is labelled, is there a cell, how many frames | `getStructure()` | the master copy whole, **in this module's words** — its fields § 6.2's — *every* frame |
| to **send** the structure to the server | `exportFile(range)` | the same facts **in the server's words**, for **one frame** (the one on screen, unless a range says otherwise), plus the name it came in under |

**A tab never converts between them.** The renaming is a translation, and this
module has exactly one place for translations — the place that turns the
server's names into this module's names when a structure comes in (§ 11.1).
Outbound is the same job facing the other way and lives there too. A tab that
did it itself would be a second translator, and the two would drift.

#### What that looks like — one worked case

A user opens a 40-frame optimisation, scrubs to **frame 12**, tags four atoms
`frozen_atoms`, sets a 10 Å cubic cell on the Cell page, and presses **Save**.

```
the tab does exactly this:

    const out = viewer.data.exportFile();        // ONE read
    POST /api/structure/save  { path, structure: out.structure }
```

and `out.structure` is:

```
{ elements:  ["Au", "Au", "S", …],          ← the atoms
  positions: [[x,y,z], …],                  ← FRAME 12 ONLY, not all forty
  metadata: {
    regions:     { frozen_atoms: [3,4,5,6],   ← the labels, grouped by name
                   L-electrode:  [0,1] },
    cell:          [[10,0,0],[0,10,0],[0,0,10]],
    engine_offset: null,
    offset_by:     null,
    axis_kind:   null,
    vacuum:      null } }
```

Three things happened in that one call, and each is a translation a tab must not
be doing:

1. **Forty frames became one.** A request is about the structure the user is
   looking at. `getStructure()` would have handed over all forty and left the
   tab to pick — and picking is where "the request judged a structure that was
   not the one on screen" comes from.
2. **Per-atom facts became per-label lists.** The viewer holds annotations atom
   by atom; the server's `regions` is the inverse map. Same information, other
   direction.
3. **The cell block was renamed.** `periodicity` is this module's word;
   `metadata.cell` / `engine_offset` / `offset_by` / `axis_kind` / `vacuum` are
   the server's, flat and unnested.

**The nesting is not decoration.** The receiver refuses a key the envelope does
not define, so a body that nests the cell anywhere else —
`metadata: {periodicity: …}` — is rejected on every request.

#### The property this protects

**The facts that leave together were read together.** It is not something a
special door provides — it is what one read means. A request that reads the
labels and the cell fresh while its coordinates come from an earlier copy
carries current labels with stale positions, and the server judges a structure
that is not the one on screen.

And a second read is no better for being fresh. A body that carries the envelope
*and* `frozen_atoms` *and* `regions` *and* `periodicity` beside it has read the
same facts four times at four moments — every one of them current, none of them
together.

**With nothing loaded, a read returns nothing** rather than an empty structure.
"There is nothing here" and "here is a structure with no atoms" are different
answers, and a caller has to be able to tell them apart — `exportFile` answers
`null`, and so does `getStructure`.

**There is no door that only reshapes what the other two hold**: it would be a
second shape, not a second need. `exportFile` is not that:
it is the one way the structure leaves this module, whether the destination is a
calculation door, a validator, or a file (§ 11.7 — it returns data, never bytes,
because a coordinate document is a format the server owns).

**The two structure primitives.**

- **`installMolecule(input)`** — the only way a structure gets in. It sends a
  project path (the server reads the file and pairs its sidecar), the text of a
  file, or a structure put back, and, on the structure that comes back, replaces the whole model at once and resets the session history. Everything
  upstream converges here — whatever built or fetched the text, it arrives this
  way. One entrance means one place the rules are checked and one place the
  history is anchored.

  **A trajectory arrives with it, not after it.** A frame set the server opens
  arrives **inside the envelope** — `frames` in place of `positions`, each
  frame's rows in `metadata.customized.frames` (`model/structure.md` § 2.2e) —
  when the install named no `frame`; and the frames of a run come from the
  tab's own parsed run file (§ 6.3), handed over by the caller, whose frames
  replace any the envelope had (§ 11.7's one exception). Either way they land
  *in the same call*, and every one of them in a single settle. Each is checked
  against the atoms being installed, exactly as an append is (§ 10.8). **An
  editable viewer takes one frame** (§ 9.4): a file of several reaches it only
  as the frame its tab asked the person for.

  Loading the frames in a second call breaks three rules at once, and the third
  loses data: the one entrance is no longer one, because the frames came through
  another door; a subscriber sees a one-frame structure that never existed
  (§ 6.4); and point 0 is anchored on that one frame, so **a Retract to the
  anchor throws the trajectory away** (§ 11.2).

  **And so does everything else that came with the structure**, for the same
  reason: its region labels and frozen tags (recovered from the input script),
  the cell it ran in, the axis kinds its deck recorded, and the engine's origin
  stated `0`. The Results door composes all of it ON THE SERVER into the
  envelope it answers with (`web-api.md`, `/api/watch/load`), and the tab
  installs that envelope with the frames in this one call — so no structure
  ever exists, even briefly, without the facts that came with it, and nothing
  reaches the model through a second door.
- **`exportFile(range)`** — its exact inverse. Returns **the structure as
  data** — ONE envelope, the frames in the range and their rows inside it, with
  the name it came in under — and stops there (§ 11.7). The range defaults to **the frame currently displayed** (§ 6.4),
  which is what makes § 5.1 true at the point a user acts; asking for more is how
  a trajectory leaves. It writes no text and assembles no sidecar, because a
  coordinate document is a format the server owns — a plain `.xyz`, a block per
  frame in the range (§ 11.3). It **refuses** to produce anything when the geometry and the per-atom
  labels disagree about how many atoms there are, returning nothing rather than
  handing on a corrupt structure. It is not a disk write and not the session
  save.

The cell changes only through `commitPeriodicityOp`, and nothing on the
object goes around the gate.

**The encapsulation rule.** Consumers go through these. They never parse
structure text, and never reach past this surface into a store or into the
drawing. That is what lets the model stay the single source of truth.

### 9.4 Read-only — one rule, not a list of disabled buttons

**A read-only viewer freezes the core data. Nothing else changes.**

The **core data** is the structure and the metadata that travels with it: the
atoms and their identity, the labels they carry, the cell. That is the thing a
calculation ran on, and freezing it is the whole of what read-only promises.

That is the rule, and it is one sentence on purpose: a list of disabled controls
has to be maintained by hand, and drifts. There is no list. There is one question asked of
every entry in § 9.3's table: *does this **change** the core data?* If yes, it is
a **no-op** in a read-only viewer — it returns without effect and without
throwing. If no, it behaves exactly as it does anywhere else.

**One write is allowed into an empty viewer.** A viewer with nothing in it has no
core data to freeze, so the first `installMolecule` is how a host says which
structure this viewer shows, whatever its mode. That keeps § 9.3's "the only way
a structure gets in" true — there is no second door — while letting a viewer
mount before it has a structure (§ 8).

**A replacement is refused by default and can be enforced.** In a read-only
viewer a later install does nothing, so a structure cannot be swapped out from
under somebody studying it by a stray call. A host that means it says so —
`installMolecule({…, enforce: true})` — because deciding *which* structure a
viewer shows is the host's business, and the host is the one that asked for
read-only. What read-only protects is the core data from being **edited**; a
deliberate swap is not an edit of it, and `applyOp`, the cell door and the label
door stay shut either way.

That is also why no state is a dead end: whatever a viewer ends up holding —
including a structure with no atoms, which is a perfectly ordinary thing to
load — the next install can always be enforced. The viewer does not judge what it
was handed; it carries what it is given (§ 6.2).

**Delivering coordinates is not changing the core data.** `reloadFrames`,
`addFrame`, `addFrames` and `setForces` carry the frames of the structure already
installed: a running job's own output, poll after poll. They are **not** gated,
and § 10.8 is what makes that a fact rather than a reading — those doors cannot
alter the atom count, the elements, the labels or the cell, only add positions
for atoms whose identity was fixed at load. There is nothing there for the gate
to protect.

**An editable viewer is never handed a frame set** *(user, 2026-10-09: "When
we deal with multi-frame files, we refuse edits … the edit or modify tab would
only load a single frame. If it's pointed to a multi-frame, it will warn you or
ask you, which frame do you want to load?")*. A frame set — a file's frames,
arriving in the envelope each with its rows — is a data set made by scripts and
never edited (`model/structure.md` § 2.2e). So one rule stands at the one
entrance: **an editable viewer's `installMolecule` refuses a frame set** with
*"a frame set is not edited — pick a frame"*, and nothing is installed. No
editing door ever meets one, so none of them needs a rule of its own. A
read-only viewer takes a frame set whole. A run's own frames are not a frame set
(§ 11.7): they are delivered through the frame doors, the same in both modes, as
above. The tab that wants one frame of a file asks the person which (the
Molbuilder tab's Load, `tabs.md` § 2): it reads the file through
`/api/build/load`, which says how many frames it holds, asks for the chosen
one with `frame`, and installs the one-frame envelope that answered, put back
(`{structure}`, § 11.7).

> Asking instead "does this touch the master copy?" reads the same table and
> gives the wrong answer, because appending a frame literally does. Gated on that
> reading, a read-only viewer could neither follow a running optimization
> (§ 12.2) nor scrub a finished one (§ 12.3), because the only frame it could
> ever hold would be the one it was seeded with. The question is whether something **changes** the structure the
> calculation ran on — and its own output does not.

**One mutation in flight is the gate's second reason** (§ 11.1). While an
edit, a cell commit or a Retract is on its way to the server, every door the
table below answers with a no-op — but for the install, `reloadFrames` and
`save` — answers the same: what is on its way replaces the structure whole, so a change landing in
between would be overwritten. Saving is not one of them — it records and
changes nothing. A load is the one door that still lands, the more
authoritative statement (§ 10.9), and an edit's answer that arrives after it is
not adopted: the edit's door answers `null`.

#### Every door, in a read-only viewer

The one question of § 9.4 asked of each, with what it answers when the gate
swallows it. **Nothing here throws** — that is the rule, not a courtesy, because
a viewer that threw would make every caller wrap its writes.

| Door | Rewrites what is held? | Read-only | Answers |
|---|:--:|---|---|
| `installMolecule` — into an **EMPTY** viewer | — | **runs** | the structure |
| `installMolecule` — over a structure already held | yes | **no-op**, unless `{enforce: true}` | `null` |
| `applyOp(name, args)` | yes | **no-op** | `null` |
| `commitPeriodicityOp(op, payload)` | yes | **no-op** | `null` |
| `selection.writeLabel(name, verb, atoms?)` | yes | **no-op** | `false` |
| `data.customized.set` · `data.customized.remove` | yes | **no-op** | `false` |
| `data.customized.made` | no — it asks, and changes nothing | **runs** | the row |
| `data.info.edit` · `data.info.drop` | yes | **no-op** | `false` |
| `data.info.set` · `data.info.remove` | no — they describe the structure (§ 8.4a) | **runs** | `true` / `false` |
| `clear()` | yes | **no-op** | `false` |
| `reloadFrames(frames, opts)` | **yes** — replaces every coordinate, can shorten the run | **no-op**, unless `{enforce: true}` | `undefined` |
| `addFrame` · `addFrames` · `setForces` | no — extend only | **runs** | `undefined` |
| `save(step)` | records | **no-op** | `false` |
| `load(step)` · `undo()` | restores | **no-op** | `null` |
| `setCurrentFrame(i)` · every read · `selection` · `view` | no | **runs** | as always |

**The gate comes before the guards, and that is visible.** § 10.8's atom-count
check is inside the door; the gate is in front of it. So a `reloadFrames` whose
frames do not fit **throws in an editable viewer and returns quietly in a
read-only one** — the door never opened, so there was nothing to check. The
append doors are never gated, so their count check speaks in both modes.

| Called with frames that do not fit | editable | read-only |
|---|---|---|
| `addFrames` | throws | throws |
| `reloadFrames` | throws | silent no-op — the gate answered first |

**`mode` says which kind of viewer this is**, and it is how MolView hides the
controls the gate would swallow (§ 9.4's courtesy half). It is configuration, not
data: the gate is still the thing that makes the guarantee true.

Looking at the picture is what a read-only viewer is *for*. Somebody studying a
finished calculation can still select atoms, isolate them, measure them, scrub
the trajectory, turn on force arrows, spin the camera, and export — the structure
itself or a picture of it — none of which changes what the calculation ran on.
And they can watch one that is still running, because the frames it produces
arrive through doors the gate does not stand in front of. What they cannot do is
**change** the structure the calculation ran on.

Three consequences that are easy to get backwards:

- **Isolate is not an edit.** It hides atoms from the drawing; the master copy
  still has all of them, which is why the whole structure comes back when isolate
  goes off. A read-only viewer isolates freely.
- **Export is a read.** Getting bytes out of a viewer you cannot edit is the
  point of a read-only viewer, and it changes nothing.
- **Tagging is an edit.** A label becomes part of what an atom *is* and travels
  to the calculation (§ 5.5), so writing one is frozen along with the rest. It is
  the one truth change reached through the selection door, which is precisely why
  it is listed in § 9.3's table where the question can be asked of it.

**A read-only viewer has no history.** `save` is the one entry where the question
needs a moment's thought: saving does not itself change the master copy, it
records it. But a history exists to get back to a state you left, and in a
read-only viewer nothing can leave one — there is nothing to record and nowhere to
go back to. So `save`, `load` and `undo` are no-ops here too, and the
timeline badge (§ 11.2) never appears.

**A control that would do nothing should not be offered.** The rule above is what
the *API* does; a button that silently does nothing is a bad answer for a *user*.
So a read-only viewer does not show the controls the gate would swallow. MolView
hides the ones it draws — the label box and a label chip's ×, and the Metadata
page's edit controls (§ 8.4a), where it says where to edit instead. The ones a host placed itself, the edit
operations and Save state and Retract among them (§ 11.2), the host leaves out,
and it knows to because it is the one that asked for a read-only viewer.

The two are not in tension: the gate is what makes the guarantee true even if a
control is ever shown by mistake, and hiding the control is what makes the viewer
honest. The gate is the contract; the hiding is courtesy, and it may never be the
only thing standing between a read-only viewer and a changed structure.

### 9.5 `selection` — what is picked out, and what is drawn beside it

What is selected, and which of the things that go *into* a frame are switched on,
all in one place. The panel, the highlight and the count are all **readers** of
it; none of them keeps its own answer.

**The measurement readout is not one of them, and that is deliberate** (§ 11.6).
This selection is **what an edit acts on** — every op resolves its group through
it — so a measurement sharing it would mean picking a third atom to read an angle
silently changed what the next Delete removes, and clearing the measurement
changed it back. The ruler keeps its own list, in its own store, and **nothing in
this snapshot names it**.

**THIS SELECTION IS A SET, AND IT CARRIES NO ORDER** *(user, 2026-08-31)*. It is
how a person manages **groups and labels** — which atoms are the bridge, which
are frozen, which the next op acts on — and a set is the honest shape for that:
"these forty atoms" has no first and no second. Anything that needs a **specific
order** or a **count limit** is a different kind of thing and belongs to the pick
track (§ 11.6), which has both by construction.

**The selection carries no click order beside it.** An order is the pick
track's (§ 11.6): the angle vertex is a *measurement*, and the Modify card's Cell tab's axis
gesture, which needs `second − first`, reads the pick track. A click-order
shadow kept in lock-step on a set could never be shown correct either: `toggle`
appends without sorting, so a click-built `selection` is *already* in click
order, and every operation that sorts would hand over an empty trail — no
reachable state makes the two disagree, and a reader consulting the wrong one
would pass the whole suite. `test_molview_stores_history.py` pins its absence
from the snapshot.

- **The switches live here** — every one of them off by default, and the arrow
  scale at its default — not in the renderEngine and not in the panel.
- **The selection is the truth; the atom list and the filter are two editors of
  it.** Switching between them does not touch what is selected. The **atom list**
  edits by hand, entirely in the browser. Filter mode composes a query that the
  user explicitly applies, and applying it **replaces** the selection.

  **They are named for what they are, not for the gesture that reaches them.**
  *Atom list* is what the user is looking at; a name like *Click* names an input
  device and stops being true once the list learns a second gesture. (The
  store's key stays `click`.)

- **Picking in the list: one, a run, or a box.** All three are the same edit made
  at different scales, and none of them is a new kind of truth.

  | Gesture | What it does |
  |---|---|
  | click a row | toggles that atom |
  | **shift**-click a row | selects every row **from the last row you clicked to this one**, inclusive — and adds them, so an existing selection is extended rather than replaced |
  | drag a box over the rows | adds every row the box touches |

  **A run needs somewhere to count from, and that is the last row you clicked,
  or the last row a box touched** —
  not the lowest-numbered atom selected, and not the end of the pick trail. It is
  a fact about the pointer, not about the structure, so it lives in the panel with
  the other interaction state and never enters the store. Shift-clicking with no
  previous click has nothing to count from and is an ordinary click.

  **A run adds; it does not replace.** Selecting atoms 1–10 and then 40–50 is the
  common case — a run that cleared first would make the second gesture undo the
  first, and there is already a control for starting over (*Clear*).

  Both go through the store's existing bulk `add`, so isolate, the drawing and
  the count follow exactly as for a single click. Neither carries an order: a
  box has none, and the selection is a set. While the ruler is on, neither does
  anything (§ 11.6).

- **Filtering is a question asked of the server, not a scan done here.** The
  panel builds a small rule and sends it; the server evaluates it against the
  structure and answers with the atoms. MolView holds no matching logic — which
  is the same boundary as § 2's: one place decides what a structure means.

- **Four kinds of rule, and they compose.** Each row of the filter is one of:

  | Row | Matches | What the user types |
  |---|---|---|
  | by element | atoms of those elements | `Au,C` |
  | by atom number | atoms at those positions | `1-4, 6, 10-11` |
  | by residue | atoms in residues of those names | `ALA,DA` |
  | by label | atoms carrying that label — reserved names included (§ 6.6) | picked from the names offered for this structure — the calculation kind's, then MolView's own, then the held labels — followed by the labels its atoms carry |

  Several rows combine under one **Match all** (and), **Match any** (or) or
  **Match none** (NOT(a or b)). One row is the rule by itself, negated under
  *Match none*; no rows means no filter at all.

- **A half-typed row constrains nothing — it does not match nothing.** An empty
  row is dropped before the rule is built, so a row the user has not finished
  filling in cannot silently empty the result under *and*. "You have not told me
  anything to intersect with yet" is the correct reading of a blank row, and
  treating it as "match nothing" would make the panel feel broken mid-typing.

- **By atom number is the one row that crosses the numbering boundary.** An atom's
  index is not something it *has* — it is *where it sits* — so it is the one rule
  matched against positions rather than names. The user types 1-based, matching
  what is on screen, and the rule is sent as typed, its numbering stated
  (`by_index_range`'s `first`, 1); the server's one reader of a number list
  reads it (`selection.parse_index_list`, which reads the vibration's 1-based
  mode list too), and the numbers are made indices where the rule is evaluated,
  so a refusal quotes what was typed — *range
  2-5 out of [1, 3)* on two atoms *(the person, 2026-12-24)*. Every other row
  compares names to names and never touches a number.

- **The four kinds are always offered; what a by-label row offers is read from
  the structure.** The label names in the by-label list are the names offered
  for this structure — the calculation kind's, then MolView's own, then the
  held labels — followed by
  the labels its atoms carry. That reading decides *what to offer*;
  the four rules above decide *how to match*. Keeping those apart is why a new
  label needs no panel change, and why filtering for frozen atoms needs no case
  of its own (§ 6.6).

**What this store lets you do:** turn isolate on or off, set a switch, apply a
filter, adopt a restored session's selection, the click operations (toggle, add,
remove, all, invert, clear), and build the filter rows themselves (which mode,
which rows, how they combine).

**All of that stays live in a read-only viewer** — selecting and isolating change
the drawing, not the structure (§ 9.4).

**Writing a label is the one thing reached from here that is not like the
others.** It is a change to the structure: the label becomes part of what the atom
is, goes into the sidecar, and reaches the calculation (§ 5.5, § 6.6). So it
behaves like every other truth change and not like its neighbours — applying a
label **replaces that label's previous set of atoms**, and in a read-only viewer it
does nothing at all. It is reached from here only because the atoms it applies to
are the selection; that is a matter of convenience, and it does not make it a
drawing concern. This is why it appears in § 9.3's table: a change the gate cannot
see is a change the gate does not stop.

**One selection per owner, and that is the whole of how viewers stay out of each
other's way.** A read-only inspector's selection cannot disturb an editable tab's,
because they are not the same selection — not because something copies one aside.
When every viewer owns its state, "don't let them collide" stops being a
mechanism and becomes a fact.

### 9.6 `view` — how the molecule is drawn, and where the camera is not

Draw style, radius, background colour, projection — and the camera.

**The first four are settings the user chose.** They are written here by whatever
control the user touched, wherever that control happens to sit (§ 11.4), and
MolView holds them like any other input. Nothing has to be read back to know
which style is active: the answer is whatever was last set.

**Nothing above the 3D window keeps the camera** — no store, no model field,
no handle read. The window itself has one — a view of a 3D scene must have a
point of view, and § 9.9 lists it among the things the sealed layer holds.
What no layer above it does is *track* it: it is the one thing a user changes
without telling MolView (a drag rotates it directly in the window), and no
saved **state** ever carries it. On load — a structure installed, a page
reopened, a saved state put back (a Retract, which opens fitted with the
drawing at its defaults, § 11.2) — and on Reset, the camera is **fitted to
what is drawn**:
turned to look along whichever of the structure's own x, y and z its drawn
atoms span least, then zoomed to show every atom. Looked at down its longest
extent a molecule hides behind itself — H2 or CO2 lying along z, looked at
along z, is one dot — and down its thinnest it shows the most of itself; a
flat molecule is seen face on. A tie keeps z, the window's own view, then x.
The turn is only ever to one of the structure's own axes, so *along z* on
screen is z in the file. A fit sets the turn as well as the zoom, so Reset
undoes a drag too. An empty window is framed the same way on the axis triad,
looking along z (§ 6.7a). **An operation on the structure keeps the camera
where it is** — an atom added, deleted or moved: the structure open is still
the one the user turned to look at, and the angle they chose is theirs. A
viewer can be
told to **look along an axis** (the handle's `lookAlong`): from then on every
fit — the load's, Reset's — looks along it.
A transport report says `x`, because looked at down its own axis a junction
is a square with the molecule hidden inside it (`engines/transport.md`
§ 2a.12). The pose the lane puts back on a matching reopen (below) still
wins, as it does over any fit.

**It is, however, recorded — in the view context, not in any state**
*(user-decided 2026-08-19)*. § 11.2b's lane keeps *how you were looking*
beside the truth without ever entering it: on a camera gesture's end the pose
is **read once from the sealed layer** and written to the lane, and on
reopening it is put back — **only when the structure matches the one the pose
belonged to**, because after the structure changes an old camera can leave the
molecule off-screen, so a mismatch falls back to the fit. Reset still re-fits,
and what a saved state holds is the structure and the selection (§ 11.2).

The price is exactly two passthrough commands (§ 9.7): *report the pose* and *point the camera
here*. Nothing above the window holds a copy — the lane stores what was
read at one instant, and the window remains the only place a camera lives.

**Why these are not the switches of § 9.5**, when both are things a user turns
on. The test is: *does working out what a frame contains require reading it?*

| | **What a frame is made of** — `selection` | **How that frame is painted** — `view` |
|---|---|---|
| Examples | what is selected, isolate, atom-number labels, force arrows and their scale, the cell box, the axes | draw style, radius, background, perspective vs orthographic |
| What they change | **what is in a frame** — which atoms, and what is drawn beside them | **how the same frame is painted** |
| Who reads them | the renderEngine, when working out a processed frame (§ 6.5) | nobody in that calculation — they go straight to the sealed layer |
| If one changed and nothing was recomputed | the picture would be *wrong* | the picture would be *correct, painted differently* |

That line is checkable, not a convention to remember: a switch the frame
calculation has to read belongs to `selection`; a setting the sealed layer applies
without that calculation ever seeing it belongs here. The camera is in neither
column, because it is in neither place.

### 9.7 The renderEngine — commands only

"Here is the data", "here is where to read it from", "a switch changed", "draw it
this way", "here is the cell", "add these frames", "the forces changed", "show
this frame", "draw", "point the camera at it again", "look along this axis",
"throw it away". Every one of them is an instruction. None of them is a question **about the data** — the
renderEngine is told what to draw and is never consulted about what the data
is. The two exceptions are askings of the *window*, not the data, and both are
bounded: *report the camera pose* (§ 9.6's lane reads it at a gesture's end)
and *hand over the image* (§ 11.3's picture — "the drawing library already has
the image, so it is asked for it"). Neither answer feeds a derivation; each is
carried out of the viewer verbatim.

Three of those are worth naming, because each is the seam a rule elsewhere needs:
*a switch changed* is what makes § 10.5's cost decision reachable at all; *draw
it this way* is § 10.1's one interaction that derives nothing; and *point the
camera at it again* is § 9.6's Reset, an action on the window rather than on any
fact.

Inside, it is split in two: a **maths half** that works out what to draw with no
drawing library anywhere near it, and an **I/O half** that is the only code
allowed to issue drawing commands. That split is why the interesting part — how
much work a change needs, and what each frame turns into — can be exercised with
no browser at all (§ 13.2).

### 9.8 The drawing commands — small operations with no decisions in them

Load frames, swap to a frame, append frames, apply the overlays, set this frame's
arrows, set the cell geometry, show or hide the "Updating view…" cover, batch a
group of changes so the screen updates once, apply the drawing settings (the
style and the projection of § 9.6, which reach the drawing without the frame
calculation ever seeing them), fit the camera or look along an axis and fit,
report a clicked atom upward, tear
it all down — and **produce a picture of what is currently drawn**, since only the
bottom can do that (§ 11.4). Each one translates finished data into something the
layer below can act on. None of them decides anything — which operation to use is
the renderEngine's call, made one level up.

Reporting a click is the one that looks like it faces the wrong way and does not:
it carries **input arriving from the user**, not an answer about the drawing. The
layer holds no notion of what is selected and says only "this atom was clicked";
what that means is decided in `selection`, several levels up (§ 9.5).

Plus **two questions, asked only by the renderEngine, only about the drawing
itself**: *is there a movie loaded at all?* and *how many frames does it have?*
Both exist for one purpose — so the renderEngine can check whether its own last
instruction actually landed (§ 10.10). Neither is reachable from outside, and
neither answer ever reaches a user. Beside them, the two things of the window
§ 9.7 names are carried up verbatim: the camera's pose and the picture.

### 9.9 The sealed layer — the only code that knows about 3Dmol

Beneath the commands sits the one piece of code that names the drawing library.
It **holds the drawing copy** — the movie, the camera, the styles, the picking,
the highlight spheres — and it draws the frame it is handed. (The camera is here
because a window must have a point of view; § 9.6 is why nothing above it keeps
one.)

**It answers exactly two questions, and they are both about itself.** *Is there a
movie loaded at all?* and *how many frames does it have?* Both are asked only by
the layer immediately above, both exist so that layer can find out whether its
own last instruction landed (§ 10.10), and neither answer ever reaches a user.
Beside them it carries two things of the window out verbatim, each asked for by
name (§ 9.7): the camera's pose, which § 9.6's lane stores, and the picture
(§ 11.3).

**Everything else, it refuses.** There is no way to read coordinates out, no way
to ask which frame is showing, and nothing but the pose report says where the
camera is pointing.

The line between the two is worth being exact about, because it is easy to read
as a loophole and it is not one. *"Did what I told you to do land?"* is a check.
*"What is the structure?"* is a question about the truth, and the truth is not
here. Everything the sealed layer holds is either **derived** — the drawing copy,
worked out from the master copy every redraw — or **given to it**. Asking a
derived thing for the truth is asking the wrong copy, and it will be the wrong
one the moment the two have drifted (§ 6.4). Asking for something it was given is
pointless, because whoever gave it still knows.

Which is why the camera is the awkward case: it is neither derived nor given —
the user put it there by dragging — so it is the one fact only this layer knows.
§ 9.6 keeps it nowhere above, and reads it out only as the pose its lane stores,
put back only on the structure it belongs to.

### 9.9a The drawing surfaces — kept by the sealed layer, lent to a mount *(2026-10-15)*

**A surface is one drawing-library window**: the library's viewer, living for
good in an element the sealed layer owns. The sealed layer keeps the page's
surfaces on a **shelf**. A mount **takes** one — a cleared one off the shelf, or a
new one when none is free — and puts its element in the 3D window; `dispose`
**returns** it: every model, shape and label removed, its element taken out of
the window, and the surface put back on the shelf. The
library never learns its window moved: its element is the only container it was
ever given, and it follows that element's size as it follows any window's.
Nothing else measures it: a size given by hand at the take would be read while
the card is still being laid out, and the window would keep it.

**A surface taken is a new one.** Its ground and its projection are the
mount's own drawing settings, given to every window at mount (§ 9.6). Its
camera is set by its first draw, as every fit sets it — turned from the view
a new window opens with, and framed — or put back from the lane's pose
(§ 9.6). Nothing of the last owner survives: its drawing
copy was cleared when the surface came back, and § 5.6 holds — two viewers
open at once hold two surfaces, never one.

**Why a surface is kept and not remade.** The drawing library has no teardown.
A window it makes attaches listeners to the page — on the document's body and
on the window — and an observer on its container, keeps a GL context, and
offers no way to take any of it back. Made per mount, every file opened in a
viewer would leave a window, its listeners and its GL context alive for the
page's life, and every resize of the browser window would call each; giving
contexts back by hand (`WEBGL_lose_context`) frees the contexts and leaves the
windows.
Kept on the shelf, the page holds as many surfaces — and their listeners and
contexts — as viewers were ever open on it at once, by construction rather than
by undoing what the library did.

**The shelf is the sealed layer's own**, as the library is: nothing above it
knows surfaces exist (§ 5.3), and a mount asks for none — it gets its window as
it always has. What a surface on it still has of the last viewer — the camera
it was left at, its ground and its projection — nothing reads, and the take
gives each again.

This is the layer that makes § 5.3 true. Everything above it — the commands, the
renderEngine, the model, the panel, the tab — could be read end to end without
learning which library draws the molecule.

---

## 10. How a frame gets drawn — the render pipeline

This is the heart of the module: how the master copy plus a handful of switches
becomes what 3Dmol paints. It is one path. There is no second one.

### 10.1 The governing principle

**Every interaction is the same three steps:**

1. change the **data**, and/or
2. change a **switch**, then
3. ask for **one render**.

That is all any button, toggle, panel or streamed update ever does — with one
exception, named at the end of this section. **There is no
hand-crafted render anywhere.** No control builds its own view, pokes the drawing
library directly, or produces a picture on the side. Given the current data and
the current switches, one piece of code produces the finished frames and hands
them over.

This is why the module can promise "the same viewer everywhere". A second render
path would be a second answer to "what does this structure look like", and the
two would diverge the first time somebody fixed a bug in one of them.

**One interaction is deliberately not one of these: changing a drawing setting.**
Style, radius, background and projection never reach the frame calculation
(§ 9.6) — the sealed layer applies them to the movie it already holds. No frame
is re-derived, which is why they appear in none of § 10.5's four costs: those are
the costs of *working out frames*, not of painting them.

That is not the same as free. Repainting in a new style makes the library rebuild
its own geometry — the very cost § 10.7 measured — which is exactly why a
*selection* is never allowed to trigger one. A user changing style is asking for
that work; a user clicking an atom is not.

### 10.2 What goes in, and what comes out

The whole pipeline is a **function of two inputs**: the **data** (the master copy)
and **what the user has set** — the selection and the switches (§ 6.1). Both are
plain values — no drawing-library objects, no DOM anywhere in it.

**Everything is treated as multi-frame.** There is no single-structure path. One
frame is a set of length one, and it runs through exactly the same steps as four
hundred. The only thing that changes is that the frame bar does not appear.

**The output is fully-ready data.** What reaches 3Dmol is finished — every frame
already cut down to the atoms that are drawn. The pipeline does not micro-manage
the library frame by frame; it hands over the complete set and 3Dmol then uses
its own GPU acceleration to display and animate it. (Atom-number labels and the
highlight are the exception, and § 10.6 explains why: they are free-standing
objects, re-placed per frame rather than carried inside it.)

That division of labour is the whole performance story: **we do the derivation
once, up front; the library does the fast part, repeatedly.**

### 10.3 The per-frame steps, in order

For **each** frame, two steps, and the order matters:

```mermaid
flowchart TD
    subgraph PF["for every frame f"]
      C0["start: the master copy's frames[f]<br/>+ the shared identity (elements, labels)"]
      SEL["STEP 1 — keep only what is shown<br/>isolate ON and something selected?<br/>keep only those atoms, renumber them,<br/>and record where each came from"]
      OV["STEP 2 — add the overlays<br/>keyed to the atoms that survived step 1"]
      OUT["the finished frame f"]
      C0 --> SEL --> OV --> OUT
    end
    OUT --> LOAD["load ALL finished frames into 3Dmol at once (§ 10.4)"]
```

**Step 1 — keep only what is shown.** If isolate is on *and* something is
selected, the frame keeps only the selected atoms and drops the rest. Otherwise it
keeps everything.

(This step is deliberately *not* called filtering. "Filter" already means
something else in this viewer — the panel's Filter mode, which is a question asked
of the server about which atoms to select (§ 9.5). One word for two mechanisms is
how a reader comes to believe the server is consulted on every redraw.)

Dropping atoms renumbers them, so this step also records **where each drawn atom
came from** — the map back to its original number. Everything downstream depends
on that map existing; it is what lets a label still show `#47` for an atom that is
now third in the list.

**Step 2 — add the overlays**, keyed to whatever survived step 1:

| Overlay | Produced when | From what | Note |
|---|---|---|---|
| **atom-number labels** | that switch is on | one label per drawn atom | the text is the atom's **original** number, recovered through the map from step 1, and converted to 1-based by the one shared translation (§ 11.5). Never its position in the cut-down list |
| **the selection highlight** | something is selected **and isolate is off** | the list of drawn atoms to highlight | under isolate this is deliberately empty: the drawn set already *is* the selection, so highlighting all of it would say nothing. The pipeline emits only *which* atoms — never what the highlight looks like |
| **the measurement marks** | the ruler is on and a pick is drawn (§ 11.6) | the ruler's picks in order, as drawn atoms, a pick not drawn kept as a gap | the one overlay that **survives isolate**, and for the mirror of the highlight's reason: the measured atoms are a handful *within* the drawn set, so which ones they are is exactly what is still worth saying. Same content-only rule — *which* atoms, never what a mark looks like |
| **force arrows** | the forces switch is on and the data carried forces | frame `f`'s forces, times the scale | frame `f`'s arrows come from frame `f`'s forces. Getting this wrong shows converged forces on an unconverged frame |

The result, for every frame, is the finished data of § 6.5.

**Two things are deliberately not in that table, because they are not per-frame.**
The **unit cell box** and the **axes** are scene-level: they are worked out once
from the cell and the origin, and are the same for every frame unless the cell
itself changes (§ 6.5). Recomputing them per frame would be work that produces an
identical answer four hundred times.

> **There are two triads, and they are on screen together.** The **world triad**
> — x/y/z at the world origin — is the frame every coordinate in the file is
> written in. The **cell triad** — a/b/c from the corner the box is anchored at —
> is the way the box repeats. On a skewed or rotated cell those are not the same
> directions, and the angle between them is exactly what a user is looking at.
>
> So each rides its own switch, and each switch means one thing: the world triad
> is what **Show axes** shows; the cell's own directions belong to the cell and
> come and go with **Show unit cell**, beside the box they describe. They also
> carry **different colours** — x/y/z red/green/blue, a/b/c amber/violet/teal —
> because two triads in one palette are one triad as far as a reader is
> concerned, and a structure whose cell failed to load then looks exactly like
> one that never had a cell.
>
> Drawing only one, chosen by whether a cell exists, would make the world frame
> vanish the moment a cell appears, leaving nothing to compare the cell against
> and a single letter at each tip as the only sign of which you were looking at.

**Measurement is deliberately not in this list.** The position / distance / angle
readout is the result of a user *interacting* with the view, not part of
producing a frame. It lives on its own (§ 11.6), takes its atoms from the ruler's
own track, not the panel's selection, and reads coordinates from the master copy
— which is exactly why it
stays correct under isolate, where the drawn numbering has changed.

> **The cell's geometry and the cell's visibility travel separately.**
>
> The box's vectors and its anchor corner are **structure** data. The render
> engine works them out from the cell the structure holds, at load and again when
> the cell is edited, **whether the cell is shown or hidden**, so the anchor is
> always current.
>
> The visibility switch decides only whether the drawing command (§ 9.8) is
> handed that box or nothing. It never changes the box.
>
> Keeping those two apart is what makes a cell edit an overlay refresh rather than
> a rebuild (§ 10.5): the atoms did not move, so only the box and the axes need
> re-applying.
>
> The reason it is stated as a rule: if geometry is gated behind the visibility
> switch, it only ever arrives while the cell is already shown — so turning the
> cell **on after a hidden load** draws the box from the world origin instead of
> the structure's corner. A test of this must assert **where the wireframe is
> drawn**, not what the cell data says. The cell data is right the whole time;
> that is exactly why checking it proves nothing.
>
> **No corner, no box.** The box is drawn at the server's
> `box_corner` and nowhere else. A block that arrives without one — an empty
> structure, a box the server could not resolve — draws no box and no a/b/c
> triad, rather than one anchored at a corner the browser made up; the world
> triad, which needs no cell, still draws.
>
> **The origin is said** *(the user, 2026-12-10: "can we have molview module
> respect this and make sure the display of cell frame is correct and
> "automatic" or fixed origin can be somehow made clear")*. An overlay hung
> just under the chrome row, at the window's right, says which origin the box
> has — it takes no room in the row, so a narrow window wraps nothing for it
> *(the user, 2026-12-10: "can we have the "cell origin" notion put as a
> overlay in the view window?")*: **Cell origin:
> Automatic**, the structure's centre aligned with the cell's centre; or
> **Cell origin: fixed**, the structure states an origin
> (`getUnitCellOrigin()` not `null`) and its centre may not align with the
> cell's centre. It comes and goes with **Show unit cell** while a structure
> is loaded, in every viewer, read-only ones too: a calculation tab shows the
> input a run will take, and the Results tab a run's output, which keeps the
> engine's origin and so reads fixed *(the user, 2026-12-10: "Every
> viewer")*. It paints in the chrome row's layer, so the rebuild cover dims it
> with the row. The words alone say it: nothing is drawn at the
> corner, because a mark there reads as an atom *(the user, 2026-12-10:
> "the origin seems to show up as a ball, which could mix up with atoms in a
> structure")*. MolView decides nothing here: the corner is the server's
> `box_corner`, and the state is whether the structure states an offset
> ([`model/structure-periodicity.md`](?doc=model/structure-periodicity.md)
> § 6.0).

### 10.4 Load once; playing is a frame swap, not a redraw

Every finished frame is handed to 3Dmol **up front**, in one multi-frame load.

Then, when the user steps or plays, nothing is re-derived and nothing is
re-processed. The pipeline asks the library to **switch to a frame it already
holds** — one call. Playback is a native swap at the library's own speed, not a
render.

This is the single largest performance decision in the module, and it is why
scrubbing a 400-frame optimization is smooth: the per-frame work was paid once,
at load.

### 10.5 How much work a change costs

A render is **not** always a rebuild. Given what changed since the last one, the
pipeline does the least work that still produces the correct result — still one
place and one decision, not a second path.

**The cost is chosen by *what changed*, never by how big the system is.** There
is no atom-count threshold and no magic number anywhere in this decision.

```mermaid
flowchart TD
    Q0["something changed —<br/>what was it?"]
    Q1{"did the set of drawn atoms change?<br/>isolate toggled · selection changed<br/>while isolating · a new structure"}
    Q2{"did new frames arrive?"}
    Q3{"did only the displayed<br/>frame move?"}
    RB["REBUILD<br/>re-process every frame and<br/>reload the movie — cover shown"]
    AP["APPEND<br/>process the new frames only,<br/>extend the movie"]
    SW["FRAME SWAP<br/>show a frame the library<br/>already holds"]
    OV["OVERLAY REFRESH<br/>re-derive and re-apply the<br/>overlays; coordinates untouched"]
    Q0 --> Q1
    Q1 -->|yes| RB
    Q1 -->|no| Q2
    Q2 -->|yes| AP
    Q2 -->|no| Q3
    Q3 -->|yes| SW
    Q3 -->|no| OV
```

Those four questions, in that order, are the whole decision. **"How many atoms are
there?" is not one of them**, and a change that adds it has changed the design.

The table below is exhaustive of the changes that reach this pipeline — which is
not the same as every change a user can make. A drawing setting reaches the
sealed layer directly and derives nothing (§ 10.1), so it has no row here.

| What changed | What it costs | What actually happens | "Updating view…" cover |
|---|---|---|---|
| the displayed frame only — scrubbing or playing | **frame swap** | ask the library to show a frame it already has (§ 10.4) | no |
| an overlay switch, with the same atoms drawn — the highlight while *not* isolating, atom-number labels, forces or their scale, the cell, the axes, **the ruler turned on or off, or a pick made**, **or a cell edit** | **overlay refresh** | re-derive and re-apply just the overlays. The coordinates are not rebuilt | no |
| new frames arrived from a running job | **append** | process only the new frames and extend the movie. The displayed frame does not move | no |
| **the set of drawn atoms changed** — isolate toggled, or the selection changed *while* isolating — or a new structure: a load, a geometry edit, a state put back, or the frames reloaded | **rebuild** | re-process every frame and reload the movie | **yes** |

Two entries are worth reading twice, because both are easy to get wrong:

- **A cell edit is an overlay refresh, not a rebuild.** The atoms did not move;
  only the box and the axes changed.
- **A streamed append extends the movie.** It is not a reload. Only isolate,
  selection-while-isolating, and a new structure — a load, an edit, a state put
  back, a frames reload — rebuild; an edit keeps the camera (§ 9.6).

### 10.6 Why the costs split exactly there — how overlays ride the movie

The movie the library holds contains **coordinates only**. Overlays attach to it
in two different ways, and that difference is what decides which change costs
what.

**Everything drawn beside the atoms is a free-standing object, and they divide by
what decides their content.**

**Atom-number labels and the highlight are keyed to ATOMS.** Which atom a label
belongs to does not change when the frame does — only where that atom is. So the
drawing re-places them itself on every swap, from the atoms it has just moved to,
and nothing above needs to re-send them.

**Force arrows are keyed to the FRAME.** An arrow's length and direction come
from *that frame's* forces, which the drawing does not hold and cannot work out —
so the pipeline sends the shown frame's arrows with each swap. One frame's worth
of shapes, derived from one frame's forces.

That difference is why the drawing can re-place four of the five kinds on its own
and not the fifth: the first four are *positions of things it already knows
about*, and the fifth is *new content*. It is also why changing the forces switch
or the arrow scale costs an overlay refresh and not a rebuild — the coordinates
are untouched either way.

Both are a handful of shapes, and critically neither **restyles the molecule's
geometry**.

A rebuild is the only cost that reparses coordinates: it rebuilds the movie, and
also re-bakes the arrows and re-applies the shown frame's atom-number labels and highlight.
It is the only one that raises the cover.

> If those shapes are not re-placed on a swap, they stay where frame 0 put them
> and visibly drift off the atoms as a trajectory plays. That is the failure this
> mechanism exists to prevent, and it is what a test of it must actually check —
> that the shapes move with the frames, not merely that they exist.
>
> The arrows are the half a test is most likely to miss, because they are correct
> for a different reason than the labels: the drawing keeps the labels honest by
> itself, while the arrows stay honest only for as long as the pipeline keeps
> sending them. An optimisation that skipped re-sending "unchanged" overlays on a
> swap would freeze the arrows on the previous frame and leave the labels
> perfect.

### 10.7 Why the highlight is a shape and not a restyle

This is a performance decision with a measured basis, and it explains a
constraint that runs through the whole design: **the highlight says *which* atoms,
never *what it looks like*.**

Selecting an atom has to do three things: show the atom clearly, be cheap on a
click, and keep up with a playing trajectory. Three mechanisms were measured:

| Mechanism | One click costs | During playback | Verdict |
|---|---|---|---|
| a translucent **sphere shape** over the atom, re-placed each frame | ~2–8 ms, and **flat** — independent of atom count | re-place a few shapes per frame | **this is what ships** |
| a **second model** drawn over the first | ~35 ms | rides the frame swap | hides the atom underneath; the fix for that resets on every frame swap, so it needs per-frame patching anyway |
| **dimming everything else** and popping the selected atoms | ~24–109 ms | rides the frame swap | washes out the scene — and see the hard fact below |

Two facts decided it:

1. **The drawing library has no partial model update.** Restyling *one* atom
   rebuilds the entire model's geometry. Measured: styling 1 atom costs the same
   as styling all of them — tens to hundreds of milliseconds on a 2000-atom
   model. So *any* highlight living in the atom styles pays a cost proportional
   to the whole structure on every single click.
2. **The library renders shapes translucently, but rebuilds their material every
   frame.** So a shape highlight needs re-placing each frame — cheap, a few
   objects — but it renders correctly with the atom's own colour showing through,
   with no tricks.

A shape touches nothing in the model. So a click is a few objects added or
removed, a frame swap re-places a few objects, and the molecule's geometry is
**never** rebuilt because of a selection. That is what "pay only for what
changed" means in practice.

Its one weak spot, stated honestly: a very large selection — hundreds of atoms —
on a *playing* trajectory re-places many shapes per frame and will drop the frame
rate. That is rare, and the answer if it ever bites a real workflow is to handle
that case then, not to make every click more expensive now.

### 10.8 The two ways data changes

These are different and must not be confused.

**A full load replaces everything.** It establishes the atoms' identity — count,
elements, order — from frame 0, resets to frame 0, and rebuilds every frame from
scratch. The structure that arrives has already been validated upstream; the
pipeline does not read files and does not re-check what the parser guaranteed.

**An append adds frames to what is already there.** A running job produces steps
one or a few at a time, and they extend the existing data rather than reloading
it. The rules:

1. **Something must already be loaded.** Appending with nothing loaded is a hard
   error — there is no atom identity to append to.
2. **Each new frame is checked against that identity before anything reaches the
   drawing.** Same atom count. Elements are not re-sent — a streamed frame
   carries coordinates only, because identity was fixed at load.
3. **A mismatch is a hard error.** Never padded, never truncated, never guessed
   into fitting.
4. **New frames go through the same two steps** as every other frame (§ 10.3),
   and their forces are taken from the correct new frame.
5. **The displayed frame does not move.** A user watching frame 12 keeps watching
   frame 12 while the run grows past it.

### 10.9 What happens during a rebuild

A rebuild takes long enough to be visible, so it shows the "Updating view…" cover
and locks the viewer while it works. That leaves a window in which other things
arrive anyway — a user click, or a timer-driven poll delivering new frames that no
amount of disabled buttons could stop. **Nothing that lands in that window is
silently dropped.**

**The cover is an operation guard, not a message.** That is the part worth
saying plainly, because "cover" sounds like decoration. What it is *for* is
this: while the core data is being replaced, the user must not be able to pick
an atom or move the camera. A rebuild regenerates everything handed to the
drawing library, so a click landing part-way through resolves against atom
numbers that are about to mean something else, and a camera drag fights a scene
being rebuilt underneath it. The message is the courtesy; the block is the job.

It does three things, in that order of importance:

| It | How |
|---|---|
| **blocks** the operations | it lies over the whole 3D window at `pointer-events: auto`, above everything with a button in it, so hit-testing stops at it. Verified on a real page: at the canvas centre, `elementFromPoint` returns the canvas before, the cover while it is up, and the canvas again after |
| **outlives** the work | a frozen page does not discard the clicks made during the freeze — it **queues** them and delivers them the instant it is free. Dropping the cover as the work ends would let that backlog flush onto the canvas against the new data: the very operations the guard exists to stop, arriving late. It is held a beat longer so the queue drains into it |
| **says** what is happening | the message *"Updating view…"*, and `aria-live="polite"` so it is announced rather than only seen. This is the courtesy, not the purpose |

Disabling the controls would not have been enough, and that is why it is a cover
rather than a set of `disabled` attributes. A poll does not press a button, and
neither does a drag already under way on the canvas — there is nothing to
disable. One element over the window catches every kind of arrival, including
the kinds that were never controls.

> **The work gets its own turn, and the cover outlives it.** In one turn of the
> event loop the cover would never be drawn, and the clicks and drags the freeze
> had queued would flush onto the rebuilt canvas; so the work waits for
> `setTimeout` (not `requestAnimationFrame`, which does not fire in a background
> tab, where the rebuild would hang), and the cover is held briefly after it so
> the queued input drains into it rather than past it. A test asserts *where the
> turn boundary falls* — after the cover is raised and before the work begins —
> because one asserting only that `setBusy` is called passes while nothing is
> blocked.

This is the same shape as the write race of § 11.2 — something is in flight, and
work keeps arriving — so it is worth stating the same way, as states and what
happens to an arrival in each.

```mermaid
flowchart LR
    IDLE(["IDLE<br/>the drawing matches the data"])
    REB(["REBUILDING<br/>the cover is up"])
    IDLE -->|"a change that needs a rebuild (§ 10.5)"| REB
    REB -->|"a seek, new forces, a cell edit or a camera action arrive:<br/>held, not applied"| REB
    REB -->|"a switch changes or new frames arrive:<br/>nothing is held"| REB
    REB -->|"a full load arrives:<br/>drop everything held, rebuild from it"| REB
    REB -->|"finished: replay what was held,<br/>in arrival order"| IDLE
```

| What arrives during a rebuild | What happens to it | Why |
|---|---|---|
| a **switch** change | nothing is held. The rebuild reads the switches *when it runs*, not when it was scheduled | the latest value is the one it should use, so there is nothing to replay |
| a **seek** — a new displayed frame | held; only the last one survives | only the frame you end on matters |
| **new forces** | held; only the last set survives | the same: only the last is the current answer |
| a **cell edit** | held, and replayed as an overlay refresh (§ 10.5) | the scene is worked out again from the new cell — the scene is held for the cell it was worked out from (`render-engine.js` `sceneNow`); the box and the axes are re-applied on the drawn structure (`cellChanged`) |
| a **camera action** — Reset, *look along this axis*, *point the camera here* | held; only the last survives, and it lands **after** the rebuild's own fit | a load's rebuild runs in a later turn than the load, so a camera action issued right after a load would land on the drawing being replaced and be undone by the load's fit (§ 9.6); replayed afterwards it lands on the drawn structure. Only the pose you end on matters |
| **appended frames** | nothing is held | the rebuild reads the frames when it runs, so every frame that arrived is drawn by it — none lost, none drawn twice |
| a **full load** | everything held is dropped, and the load supersedes the rebuild under way | it replaces the atom set, so anything held refers to atoms or frames that no longer exist. A full load is never itself refused: it is the more authoritative statement about what the structure is |

When the rebuild finishes, what was held is replayed **in arrival order**, and the
viewer is idle again.

Otherwise: one update at a time. Nothing races a half-built movie.

### 10.10 Keeping the offered frames drawable

**The range comes from the master copy; the drawing is made to match it.** The
master copy says how many frames exist (§ 6.4), the frame bar offers exactly that
many, and the pipeline's job is to make the drawing able to show every one.

This is what the two questions of § 9.8 are for. After acting, the pipeline can
ask the drawing whether a movie exists and how many frames it has, and compare
that with the master copy. **A check is only worth making against something that
could disagree** — asking the copy you just grew how big it is confirms nothing,
because it agrees with itself by construction. The only informative question is
whether the *drawing* ended up with as many frames as the *structure* has.

Two rules follow, both on append:

- **Appending where no movie has been drawn becomes a rebuild.** A movie exists
  once a rebuild has drawn one — a single frame is a one-frame movie (§ 10.2) —
  and appending to a movie that does not exist does nothing at all. This is the
  case the "is there a movie?" question exists to catch.
- **A drawing found short of the master copy is rebuilt from it.**

So `frameCount()` is the master copy's length and **the only count anyone is ever
offered**. The drawing's own count is not reachable from outside the pipeline and
exists only to catch a redraw that silently failed. A mismatch is never shown to
anybody; it triggers a rebuild.

---

## 11. The other connections

### 11.1 Geometry edits go to the server

MolView never changes coordinates itself. An edit is **data describing what to
do**: `applyOp(name)` posts to the matching server route and applies the
structure that comes back, all at once. One small table declares each operation's
shape, rather than each one being hand-coded:

| Operation | The selection is | Where it lands | With nothing selected | Needs exactly | Effect on atom count |
|---|---|---|---|:--:|---|
| `translate` | the thing being moved | `indices` | act on all atoms | — | unchanged |
| `rotate` | the thing being rotated | `indices` | act on all atoms | — | unchanged |
| `orient` | a reference the move is defined against | `anchors` | refuse | 2 | unchanged |
| `add_atom` | a reference the new atom attaches to | `anchor_index` (one number) | measure from the world origin | 1 | grows |
| `delete` | the atoms to remove | `indices` | refuse | — | shrinks |
| `slab` | **not read at all** | — | *(nothing to fall back from)* | — | grows |
| `append` | **not read at all** | — | *(nothing to fall back from)* | — | grows |

Those columns drive one generic piece of code. **"Where it lands" is the body key
the resolved selection is written to** — without it the table says how many atoms
an operation needs and not where to put them, which is not enough to build a
request. It is **omitted entirely when nothing is selected**, so the server
applies its own centring rather than being handed an empty list.

**An absent key is an answer, not a missing argument.** For `add_atom` the
absence *is* "measure from the world origin": with no atoms on the canvas there
is no index that could be sent, so an operation whose whole job is to grow a
structure could not start one. The origin is the reference `slab` already places
against, so the two agree about where the world begins.

**The body is flat.** The structure travels under `structure`; the selection
travels under the key above; the operation's own arguments — `dx`, `element`,
`angle` — sit beside them at the top level, because that is where the route reads
them. Nesting them under a `params` object sends them where nothing looks.

**"Needs exactly" is about a selection that exists.** The count is checked
**before** the request goes out — `orient` with one atom selected never reaches
the network. It says nothing about **zero**: that case belongs to "With nothing
selected" alone. Letting the count answer it too made every operation with a
count refuse at zero whatever its own column said, which is how `add_atom` came
to be unable to place the first atom on an empty canvas.

**Two operations send no selection, and the table says which.** `append` places the incoming fragment on the world
origin — a load is an edit (2026-09-07), and there is nothing a picked atom
could mean to it. `slab` places its slab from
**absolute coordinates** — a starting z, a growth direction and an (x, y)
measured from the world origin — so there is nothing for a selection to mean;
it is the one edit whose panel a user can drive with atoms picked and get the
same answer either way (`archive/2026-09-01-modify-redesign-plan.md` § 3). The shared
mechanism is one flag: *the selection is not sent*.

**One mutation in flight.** A second edit started while one is still running is
**not started** rather than interleaved — nor does any other change the gate
guards land meanwhile; a load and the frame doors still do (§ 9.4). Two responses applying over each other
produce a structure neither edit asked for, and a history state the user never
saw. It answers `null` and says nothing — there is nothing to explain, because
the edit already running is about to change the thing the second one was aimed
at (§ 6.9). *Not* "refused": under § 6.9 that word means the server said no, and
this one never left the browser.

**If the edit does not come back, nothing happened.** A request the server refuses
— or one that never arrives — leaves the structure exactly as it was: nothing is
half-applied, no history state is recorded, and the caller is told. That is the
other half of "all at once". It is what lets a failed edit be a state the viewer
can sit in without being wrong, and it is why the model, not the caller, decides
when a structure has changed.

```js
await viewer.data.applyOp("delete");                 // delete the selected atoms
await viewer.data.applyOp("slab");                   // append one fcc slab, placed absolutely
// in a read-only viewer both do nothing — they would change the master copy (§ 9.4)
```

The operation name **is** the server route segment. The delete operation is
`delete`, not `deleteAtoms`; the add operation is `add_atom`. Use these names
exactly.

**The five routes MolView calls** are: load a structure, perform one geometry
edit, resolve a cell, resolve a filter, and make a named value's row. The fourth
is § 9.5's — "filtering is a question asked of the server, not a scan done
here"; the fifth is § 9.3's — every rule of a named value is the server's,
asked where a person makes a row (`model/structure.md` § 2.2d). The list names every route
the module calls, so a sixth cannot appear unnoticed. On the way in, the server's payload is normalised into
the shapes of § 6.2 — the server's names become this module's names, in one
place, so nothing downstream has to know both.

**What is on the other side of each.** The routes are the server's, and so is
their behaviour — what a body must contain, what comes back, and which status a
refusal carries. That is [`web-api.md`](?doc=web/web-api.md)'s, and the five
MolView calls are listed there with their bodies and answers:

| MolView's call | Route | Sends | Answers |
|---|---|---|---|
| `installMolecule` | `/api/build/load` | `{path}`, `{structure}`, or `{text, filename}` | the structure payload this module normalises (§ 6.2), with the notices the check on the way out produced (§ 6.8) |
| `applyOp(name, args)` | `/api/modify/<name>` | the envelope + the op's arguments + the selection under § 11.1's key | the structure, with the same notices beside it — both routes leave through the one helper that validates what it sends |
| `commitPeriodicityOp(op, payload)` | `/api/structure/periodicity` | the envelope + `op`, `payload` | the structure in the one shape a load answers with, and its notices — read by the same translator, which takes the cell block and `info` from it |
| the filter (§ 9.5) | `/api/selection/eval` | the envelope + `rule` — the structure at the frame on screen, the same read an edit sends | `{selected_indices}` |
| `customized.made(name, value, {unit, note, frame})` (§ 9.3) | `/api/structure/row` | `{structure, name, value, unit, note, frame}` — the structure on screen (`readData`, the frame the row is for as its frame 0) and the named value | `{row}`, the row as the structure's one door writes it — every rule of a named value asked — or the rule's refusal |

The **export** door is not in that list because MolView does not call it: it
hands the structure to the `files` door, and turning it into bytes is that door's
business (§ 6.7, § 11.7).

> The **field-level** JSON of those payloads — the structure envelope, a named
> value's row, the error envelope — belongs to [`web-api.md`](?doc=web/web-api.md). This
> document names the routes and the direction data flows; copying the schemas
> into two documents is how two documents come to disagree.

### 11.2 Session history, and what the workspace owns

**This is undo, made to survive.** A saved state is a point you can get back to
after a modification; the saved states form an ordered **sequence**, and moving
back along it is exactly what undo means. The difference from an in-memory undo
is that the sequence is **persistent** — it outlives the page, so "get me back to
before I deleted those atoms" still works after a reload.

`save`, `load` and `undo` are that history, and the mechanism is internal to
MolView.

It owns the position in the sequence (0 is the state the structure opened at), a
flag saying whether there is work not on the sequence yet, and the save/restore chain itself.
Both `save` and `load` take a **step**, and the step is what tells them apart:

| The call | What it does | The user calls it |
|---|---|---|
| `save(1)` | write a new point one step on, and **drop every point above it** | **Save state** |
| `save(0)` | re-write the current point where it is, without moving, and drop every point above it, as `save(1)` does | — |
| `load(-1)` | step back one point; `undo` is exactly this | **Retract** |
| `load(+1)` | step forward again, into a point a Retract moved away from | — |
| `load(0)` | **not a move**: put back the point you were on. On a **fresh viewer** it adopts the sequence already in storage and puts back the *draft* — how a reopened page returns to where it was (§ 11.2a) | — |

`load(0)` is the one worth reading twice. Zero is not "move by nothing"; it is a
different verb. The three things this surface does are *step back*, *step forward*,
and *restore where I was* — and the third is what a session restore needs.

(None of this is the Export menu's *Image*, which is a picture — § 11.3.)

**Every edit lays down a point of its own** (§ 1.1, the user, 2026-09-07). An
edit — a delete, a rotate, a new slab, a label written, a cell committed —
records a point when it lands (`save(1)`), so Retract steps back exactly one
edit. Which operations lay one is declared, not decided per call: an operation
says so in its own entry (`checkpoint` in `OPERATIONS`), and one that declares
none leaves its work on top of the current point, on no point yet, the badge
saying so.
**Save state** is still there for a point no edit produced — a selection you
want to come back to.

The first point is **point 0**, laid down when a structure is opened — the
state you started from, so that a Retract from the first edit has somewhere to
land.

Three consequences follow, and they are the whole user-facing shape of this:

- **Undo returns to the point before the last edit.** Three edits are three
  points, and three Retracts undo them one at a time. **A Retract spends work
  not on the sequence first:** with work no point holds sitting on the current point (an
  operation that declares no point), the first Retract discards that
  work and leaves you *on* the point; only the next one steps to the point before
  it. The first press undoes what you just did, not what you had already kept.
- **Stepping forward lasts until the next point is laid.** After a Retract you
  can step forward again into the points you moved away from. The next edit or
  save ends that: a new point is written and everything above it is dropped. The moment a user commits to a
  different path, the abandoned one stops existing — which is the same rule as
  *opening a new structure prunes the old sequence* below, one scale smaller.
- **The badge is what makes that honest.** The flag for work no point holds
  is not bookkeeping: it shows as a small badge in the corner of the 3D window,
  *Not on the timeline yet*, so "there is work here that is not on the
  sequence yet" is visible without opening a menu. Its words are the
  timeline's, never *Unsaved*, which the Molbuilder tab's readout keeps for
  the file ([`tabs.md`](?doc=web/tabs.md) § 6) *(the person, 2026-12-24)*.
  Without it, work no point holds would be lost silently by the next Retract.

**State is the truth. What you are looking at is not state.**

That one line decides everything about what a saved state holds, and it is worth
stating before the list, because otherwise every entry looks like a judgement
call and none of them are.

| | |
|---|---|
| **Saved — it is the truth** | the whole structure: every atom, every frame, **and the metadata that goes with it** — the unit cell, the labels. And the selection: which atoms the user picked out, because that is intent they expressed, not a way of looking (§ 5.5) |
| **Not saved — it is a view of the truth** | where the camera is pointing, which frame is on screen, which switches are on, and how the molecule is being drawn — the style, the radius, the background (§ 9.6) |

Restore a saved state and you get **what you were working on**, not what you
were looking at: the molecule with every frame it had and the atoms you had
picked out, at the first frame, fitted, with the drawing back at its defaults;
the switches are left as they are. How you were looking comes back only on a
reopened page, from the view context (§ 11.2b), which no state reads.

**The mechanism does not know or care what is in it.** It is handed a way to make
a state and a way to put one back, and it never looks inside. So **nothing about
saving constrains what may be saved**: a trajectory needs no new mechanism to
become restorable, and neither does anything added to the truth later. Only the
thing that writes the state has to include it.

Which is why this section lists no exclusions of its own. Nothing is left out by
the saving machinery. Things are left out because they are not the truth, and
that is one rule rather than a list to maintain.

**A saved state is a crossing like any other** (`web-api.md` § 1, *The rule*).
The structure in it is kept as it leaves for every door — the one envelope an
edit sends, every frame, its rows and metadata (`readData`, § 9.3) — and it comes
back as a structure opened does: the load door answers it whole (`/api/build/load`,
a structure put back), and the viewer installs that answer. So no state holds
the viewer's own working copy: what a structure holds is read by the server's
one reader when the state is put back — a state written by an earlier release
by that reader's rules — and what the server owns about a structure (the labels
it offers, its contact table, its box's fields) is its answer of today, never a
copy kept from the day the state was written. The state's version stamp is
the history's own (§ 11.2a): what the history and the model write around the
envelope. Putting a state back is one round trip to the server, as every edit
is; a state the server cannot be reached for, or will not read, is *nothing to
put back*. The empty viewer (`clear()`'s point) holds no structure and goes
back without one.

**This is true of the code today.** A saved state carries the structure with
every frame it had and the selection, and nothing about looking: there is no
page-hide flush, and neither the camera nor the switches nor the displayed
frame is written into any **state**. *(They are recorded — in the view
context, § 11.2b, a separate lane that no state, draft or export ever
reads.)*

**No POINT is laid down on a timer.** The sequence grows from exactly three
things: opening a structure (which lays down point 0; `clear()` lays the empty
one), an edit that lays its point (§ 1.1, § 11.2), and an explicit save. A load
along the sequence rewrites the draft and lays no point.

**That rule is about the sequence, and only about it.** The draft — the other
file, § 11.3 — is rewritten by *every* change, because that is what it is for: an
edit changes what would be lost if the tab reloaded. Nobody asks for it and
nobody should have to.

**The two together are the whole promise.** Persistence means *you do not lose
work you did* — automatic, and about the accident: the draft. The timeline means
*you can go back* — a point per edit (§ 1.1), and Save state for a moment no edit
marks. Neither stands in for the other: without the draft, work no point holds
is lost on a reload; without the points, there is nothing to step back *to*.

**When a write may go out is a state machine, and it has three states.** Every
rule below is a transition of it; there is no fourth state and no other reason a
write is delayed.

```mermaid
flowchart LR
    SETTLED(["SETTLED<br/>the structure is consistent"])
    CHANGING(["CHANGING<br/>a multi-step change is under way"])
    WRITING(["WRITING<br/>a write is on its way to storage"])
    SETTLED -->|"a multi-step change starts"| CHANGING
    CHANGING -->|"a write is asked for:<br/>remembered, not sent"| CHANGING
    CHANGING -->|"the change finishes:<br/>send what was remembered"| WRITING
    CHANGING -->|"the change finishes,<br/>nothing was remembered"| SETTLED
    SETTLED -->|"a write is asked for"| WRITING
    WRITING -->|"handed to storage:<br/>the position moves"| SETTLED
    WRITING -->|"storage would not take it:<br/>the position does not move"| SETTLED
    WRITING -->|"another write is asked for:<br/>it waits its turn"| WRITING
```

| In this state | A write asked for now | Why |
|---|---|---|
| **SETTLED** | goes out immediately | the structure is consistent, so there is nothing to wait for |
| **CHANGING** | is remembered and sent when the change finishes. At most one is remembered; if a **saved state** is among them, that is the one sent, and a routine write arriving after it does not replace it | the structure is halfway between two files, and what is halfway is wrong — see below |
| **WRITING** | waits until the one already on its way has been handed to storage | two writes going out at once is how the position comes to describe a state that was never sent |

**A read waits for a write that has not finished.** The three states above decide
when a *write* may go out, and they decide nothing about a read — so without this
rule a read walks straight past them.

Three words, used exactly:

- a **write** is putting a state into storage: `save`, and the point laid down
  when a structure is opened;
- a **read** is taking one back out: `load` in all three of its forms, `undo`
  among them;
- **finished** means the server has answered the write — stored it, or
  refused it. The workspace sends each write at once and keeps one tag's
  writes in order (`workspace.md` § 9.2); a read waits for the answers to
  every point already handed over, so it knows which the server refused.

**Why waiting is not just about the bytes.** A save that lands moves the position
and lowers the badge, and a read looks at both to work out *which* point it is
being asked for. So a read answered early gets two things wrong at once: it picks
its point from a position the user has already left, and then fetches bytes that
had not been written yet.

**Where it shows.** "Put me back where I am" — `load(0)`, which is what a
reopened page uses — asked while a save is still on its way. Which point that
*is* changes the instant the save lands, so answering early hands back the point
before it: you ask to be put where you are and are given where you were.

> A Retract does **not** show it, and the difference is worth knowing before
> anyone writes a test: `load(-1)` from an edit not on the sequence spends that edit and
> lands on the current point, and after the save it steps back one from a
> position one higher. Both routes arrive at the same point, so a test built on
> that case passes whether the rule is honoured or not; the rule is pinned with
> `load(0)` instead, by
> `test_a_read_cannot_answer_from_before_a_write_that_is_under_way`
> (`tests/test_molview_stores_history.py`).

**A point counts once it is handed to storage**: the position moves and the
badge goes down then, so every edit stays its own point however fast they
come. That is the whole of what `save` answers: `true` when the point was
handed over, `false` when the write is *held* and still to go out. It never
throws, because the write is not awaited: the structure in memory is the
truth, and a slow or unreachable disk must not stall an edit.

**When the server refuses a point, the state is warned and a Retract steps
past it** *(the user, 2026-11-16: "warn about the state, roll back goes to the
last correctly saved state or none if none exists")*: the badge goes up — the
state on screen is not on the server — and the notification bar gives the
server's reason; a Retract goes back to the last point the server stored,
past every one it refused, and to none when it stored none. Saving again
writes the state on screen as a new point.

**Which is why the reason travels a different road from the server's.** A refused
edit throws, carrying the server's sentence, because MolView asked and waited
(§ 6.9). A failed write has no such moment — by the time it is known, `save` is
long finished. So the store reports its own failures on its own channel, and the
app-wide notification bar shows them; the badge is the standing half of the same
answer and needs no second voice.

Two rules sit on top of the machine:

- **Opening a new structure clears it.** Anything remembered, and anything still
  on its way, belongs to the structure that was just replaced. It is dropped
  rather than applied — applying it would put an old state over a freshly opened
  structure. This is the same rule as § 10.9's, one subsystem over: the more
  authoritative statement about what the structure is beats whatever is in flight.
- **A save is never asked for during CHANGING.** It moves your position on the
  sequence, and the write has to land together with the move. Anything that wants
  both waits until the change has finished.

**Why CHANGING exists at all.** A host that changes the structure in several
calls — new positions first, then the labels for those atoms — holds a
structure halfway between two between the calls: the **new positions with the
previous labels**, a structure that never existed. It brackets the change with
`beginChange()` / `endChange()`, so no write lands that halfway structure.
Opening a structure is one answer from the server, atoms and labels together,
and needs no bracket.

**The example.** A viewer is showing `wire.xyz`, whose first twenty atoms are
labelled `L-electrode`. A host changes it to `slab.xyz` in two calls, positions
first. Both files have sixty atoms.

A write landing in that gap saves the slab's positions carrying the wire's
labels: twenty slab atoms marked as an electrode. The atom count matches, so
nothing complains — and the next calculation generated from that file puts an
electrode where the user never put one. That is the whole reason writes are held
rather than sent.

The mechanism is blind to the file format: the model hands it a way to record a
state and a way to put one back, and nothing else.

### 11.2b The view context — how you were looking, kept beside the truth

*(User-decided 2026-08-19: "similar/same view/state as much as possible" on
returning to a tab — and explicitly "not a change of data, just UI
persistency".)*

**One more slot per viewer, and it is not a state.** Under the tag
**`<owner>:ui`** (workspace.md § 4's multi-saver rule — two tags, two slots)
a viewer keeps what § 11.2 deliberately keeps out of the truth:

| Field | What it is |
|---|---|
| `view` | style, radius, background, projection — § 9.6's four settings |
| `switches` | isolate, atom numbers, forces + scale, cell, axes — § 9.5's switches |
| `camera` | the pose, read from the sealed layer at a gesture's end (§ 9.6) |
| `frame` | the displayed frame |
| `measuring` | whether the ruler is on — a standing preference, applied like a switch |
| `selection` | the picked atoms — **read back only by a viewer with no truth lane** (read-only); where a draft exists it owns the selection, and two lanes restoring one fact is § 5.2's drift |
| `match` | the structure this context belonged to: its atoms' elements in order, its atom and frame counts, and the order it is listed in (the server's words for an engine's order, none for the user order) — so a selection is never put back onto another structure that merely has as many atoms, the same molecule listed in an engine's order among them (`model/overview.md` § 2.1: an index holds only against the structure it was made on) |

**Writing it is never an edit.** The lane's writer is MolView's own, debounced,
triggered by view/switch/frame changes, the ruler and the selection changing,
and by the end of a camera gesture — a
frame the movie passes through excepted: while it plays nothing is written, and
its stop writes the frame it stopped on (§ 9.2) — and
it does not touch the timeline, does not rewrite the draft, and does not raise
the badge. That is the whole of the user's rule: *looking is not changing.*
A saved state, the draft, and both exports read nothing from it.

**Restoring is guarded by `match`.** On the first structure a viewer holds
(installed or adopted, either mode), the context is read back: the view
settings and switches apply unconditionally — they are the user's standing
preferences; the camera, the frame and (where it applies) the selection apply
**only when the structure is the one they belonged to**, because a stale pose
can leave a molecule off-screen and a stale frame number has no meaning in a
different trajectory. On a mismatch the camera keeps the fit the load gave it.
The restore runs after the truth lane's (a draft's
`view.reset()` must not stomp what the context is about to put back — order,
stated so a test can pin it).

**A read-only viewer writes and reads this lane.** § 9.4 gates the history —
a read-only viewer still has a user looking at it, and this lane is exactly
where that user's selection survives a reload (§ 11.2a).

### 11.2a Loading and saving, start to restart

The two machines above — the viewer's own state and the write machine — meet at
one place: what happens when a structure is put in. This is that meeting, in both
modes, so starting and restarting are not left to be inferred.

**The viewer is in one of two states**: an install, or a reopened page's
`load(0)` adopting a draft, takes it from EMPTY to HOLDING, and `clear()`
(§ 6.7a) returns it to EMPTY:

```mermaid
stateDiagram-v2
    [*] --> EMPTY: mount
    EMPTY --> HOLDING: installMolecule — allowed in ANY mode
    HOLDING --> HOLDING: installMolecule (editable) · installMolecule({enforce}) (read-only)
    HOLDING --> HOLDING: a casual install in read-only — refused, nothing moves
    HOLDING --> EMPTY: clear()
```

| In this state | A load | Frames / forces | An edit | A save |
|---|---|---|---|---|
| **EMPTY** | takes the structure, in either mode | frames: hard error — there is no atom identity yet (§ 10.8); `setForces` makes no check of its own | nothing to edit | nothing to record |
| **HOLDING**, editable | replaces it, and re-anchors the sequence | **delivered** | applied | records a point |
| **HOLDING**, read-only | refused unless `enforce` | **delivered** | no-op | no-op |

**Frames arrive the same way in both modes — the line is rewrite versus
append.** `addFrame`, `addFrames` and `setForces` only EXTEND: after them frame 0
is still exactly what the run produced, and § 10.8 forbids an arriving frame from
carrying different atoms. Nothing already held is altered, so an editable viewer
follows a running job exactly as a read-only one does; this is not a read-only
concession and not an editable privilege.

`reloadFrames` is the exception and belongs with the edits. It **replaces** every
coordinate and can shrink the trajectory, so after it frame 0 need not be what the
calculation produced at all — which is the same kind of act as `applyOp`, not the
same kind as an append. A read-only viewer refuses it unless the caller says it
means to, with the same `enforce` that a replacement of the structure takes.

**Arriving frames do not raise the timeline badge**, in either mode. The badge
means "there is work here that is not on the sequence yet" (§ 11.2), and a run's
own output is not the user's work — it is reproducible from the run, and a poll
arriving every few seconds would otherwise flicker the badge continuously. Only
an edit raises it.

**The calls involved, and what each does in each mode.** A no-op returns the
value in the last column — it never throws, so no caller has to wrap it (§ 9.4).

| Call | What it does | Editable | Read-only |
|---|---|---|---|
| `mount(host, workspace, opts)` | builds the viewer, in **EMPTY**. `opts.mode: "readonly"` is what makes it one; `workspace` is the door the states go through | — | — |
| `installMolecule(input)` | the **only** way a structure gets in. One settle, every frame (§ 9.3), then the sequence is anchored | always | from EMPTY: **yes**. From HOLDING: **no-op → `null`**, unless `input.enforce` |
| `reloadFrames(frames, {forces, enforce})` | **replace** every coordinate — it can shrink the trajectory, so after it frame 0 need not be what the run produced | yes | no-op unless `enforce` — this one rewrites (§ 11.2a) |
| `addFrame(frame, {forces})` | extend by one | yes | **yes** |
| `addFrames(frames, {forces})` | extend by several | yes | **yes** |
| `setForces(perFrame)` | swap the forces, coordinates untouched | yes | **yes** |
| `applyOp(name, args)` | a geometry edit (§ 11.1) | yes | no-op → `null` |
| `commitPeriodicityOp(op, payload)` | the one cell door (§ 6.2) | yes | no-op → `null` |
| `selection.writeLabel(name, verb, atoms?)` | tag atoms (§ 9.5) | yes | no-op → `false` |
| `save(1)` | write a new point one on, dropping everything above | → landed? | no-op → `false` |
| `save(0)` | re-write the point you are on, without moving, and drop every point above it, as `save(1)` does | → landed? | no-op → `false` |
| `load(-1)` · `undo()` | step back — spends work not on the sequence first (§ 11.2) | → the point, or `null` | no-op → `null` |
| `load(+1)` | step forward into a point a Retract left | → the point, or `null` | no-op → `null` |
| `load(0)` | **not a move** — put back the point you are on; from EMPTY, adopt the stored sequence and put back the draft (§ 11.2a) | → the point, or `null` | no-op → `null` |
| `state_index` | where you are on the sequence | reads it | always `0` |
| `uncommitted` | is there work not on the sequence yet | reads it | always `false` |
| `retract_to` | where `load(-1)` would go | reads it | always `null` |
| `beginChange()` · `endChange()` | the bracket: writes asked for inside land once, at the end, carrying the settled state | holds them | nothing to hold |

**The workspace is the bottom of this stack, and it knows about the session** —
this tab's identity, and where things are kept. **Where is not MolView's to
choose:** the persistency directory is fixed by the workspace's own contract
([`workspace.md`](?doc=web/workspace.md)), decided there, and nothing above it
picks a location.

What is left to MolView is **when** to write and **what goes in** the bytes. The
`owner` given at mount travels with it, so two viewers on one page never write
over each other (§ 5.6). The workspace cannot read what it stores and holds no
opinion about the content.

**Three things lay down a point:** anchoring a structure (an install or
`clear()`), an edit (§ 1.1), and an explicit `save`. **The draft is rewritten by every change**, which is the other half of
§ 11.2's promise and not an exception to it.

**Starting, in an editable viewer.** `mount` → EMPTY → `installMolecule(input)`
→ the whole structure lands in one settle (§ 6.4) → **point 0 is laid down**, the
point the structure opened at. From there: each edit lays down its own point
(§ 1.1) and rewrites the draft, so nothing is lost to a reload — an operation
that declares no point raises the badge instead — `save(1)` writes a point and
drops everything above it, `load(-1)` steps back,
`load(0)` puts back the point you are on.

**Starting, in a read-only viewer.** `mount` → EMPTY → `installMolecule(input)`
→ HOLDING, and **no point 0 is laid down at all**: a read-only viewer has no
history (§ 9.4), so no state or draft is ever written, the badge never
appears, and `save` / `load` / `undo` are no-ops. *(The view context —
§ 11.2b — is the one thing it does write: how you were looking is not a
state, and a read-only viewer is exactly where the selection has no other
way to survive a reload.)* Its frames keep arriving, so it follows a
running job and scrubs a finished one. That is the whole of its lifecycle: one
load, then delivery, for as long as it lives.

**A load lays down a fresh point 0, and that is right.** Opening a molecule is
opening a molecule: the state you started from is the state *this* molecule was
opened at, and the sequence above it belonged to whatever was there before.
§ 11.2 says so directly — "opening a new structure prunes the old sequence".
Point 0 being overwritten is not a loss; it is the floor moving to where the work
is now standing.

So the two ways back are both within an open structure, and both work:
`load(0)` puts back the point you are on, and `load(-1)` steps to the one before.

**Coming back to a session, without re-opening the file.** § 11.2 says the
sequence is persistent — *it outlives the page* — and calls `load(0)` "how a
reopened page returns to where it was". A reopened page builds a **fresh viewer**,
and a fresh viewer has no sequence, so `load(0)` has to be able to **adopt one
that already exists**. That is the one way into HOLDING other than installing.

```
session 1: install, edit, edit again
session 2: fresh viewer, load(0)  ->  the second edit is on screen,
                                      and Retract goes to point 1
                                      exactly as it would have
```

**What comes back is the draft, not the point** — and that is the whole of
§ 11.2's first promise. "Persistence means *you do not lose work you did*". The
numbered point is the last one laid; the draft is what was actually on screen.
Coming back to the point would silently throw away any work no point holds yet,
which is precisely the loss persistence exists to prevent.

**So three things travel with the draft**, because a reopened page cannot work
them out and nothing else knows them:

| | Why it cannot be inferred |
|---|---|
| the **position** on the sequence | a fresh viewer starts at 0; without this, Retract from a session that was on point 3 steps to −1 and answers nothing |
| the **highest** point that exists | `load(+1)` has nowhere to go, and a save would drop a tail it never knew about |
| whether there was **work not on the sequence** | the badge says there is work no point holds (§ 11.2); coming back with it down would say the work was on the sequence when it is not |

They ride in the draft's own envelope. MolView already decides "what goes in the
bytes" — the workspace holds no opinion about content — so this needs nothing new
from underneath and no second file.

**Adopting is not anchoring.** `anchor()` lays down a *fresh* point 0 and prunes
what was above it, which is right when a molecule is opened and wrong when a page
is reopened: the sequence being adopted is the one that was already there.
Adoption puts the work back and takes the position with it; it writes nothing.

**A reopened page and the tab you left are then the same thing** — same
structure, same selection, same place on the sequence, same badge. Which is what
"it outlives the page" has to mean if it means anything.

**Two ways it can find nothing, and they are not the same.** No draft at all is a
first visit — `load(0)` answers `null` and the viewer stays EMPTY, ready for an
install. A draft this code cannot read (a version it does not know) is also
`null`: bytes from a layout this build does not understand are not something to
guess at (§ 11.2's version stamp, the history's own — the wrapper and the state's
two fields; the structure inside is the server's reader's to read, § 11.2).

**A read-only viewer adopts nothing.** It has no history at all (§ 9.4), so there
is nothing to come back to, and `load` stays a no-op in every form.

**MolView owns the whole mechanism and the policy** — what a save records, what
to prune **above** the current point, how far a step moves, and the rule that a
point is laid by opening a structure, by an edit and by an explicit save, and by
nothing else. The **workspace** module owns what
sits
underneath: where the bytes actually go, reached through an accessor handed in at
mount, and **how many of them there are**.

That last one is the boundary worth being exact about, because both sides trim a
sequence and they trim opposite ends. MolView drops the **future**: a save on top
of a retracted point makes the abandoned branch meaningless, so `pruneStatesAbove`
clears it. The workspace drops the **past**: a session's history is bounded at the
**last 30 saves**, so it cannot grow without limit
([`workspace.md`](?doc=web/workspace.md) § 9.1).

So MolView decides *where you are* in the sequence and *what a step means*; it
does not decide *how long the sequence may be*. Retract therefore reaches back 30
saves and no further, and at that floor `load` answers `null` — which the host
must report as *there is nothing further back*, not as a move that happened. Work
not on the timeline is outside it ([`workspace.md`](?doc=web/workspace.md) § 9.1).

**Save state and Retract are calls, not controls.** MolView offers the doors and
draws no button for them. That is deliberate, and it is the opposite of the Export
menu (§ 11.4) for a reason worth stating plainly: an export carries a **decision**
— which copy it is read from, which frame, which files — and a decision made in
the wrong place is exactly how the sidecar came to be dropped. Saving a state
carries no decision. What a save *means* is fixed here, identically for every
caller; the only thing that varies is *when* it is worth offering one, and a host
knows that better than a viewer does. So the host places the control where its own
workflow puts it — today the Molbuilder tab, beside the editing it belongs next to.

A host that mounted a read-only viewer knows not to offer it, because it is the
one that passed the flag. The gate (§ 9.4) is what makes the guarantee true even
if it does.

**No hand-rolled file handling, anywhere.** MolView does not build a download
link, does not make an object URL, does not touch a filesystem API, and does not
call a file endpoint. Every one of those is somebody else's job, reached through
a door handed in at mount (§ 8) — the workspace for session state, the projects
module for files.

The rule is worth stating flatly because the alternative looks so reasonable in
the moment: offering a download is four lines of DOM, and writing them is much
quicker than threading a door through. Written here, it would make a viewer that
knows how to put a file on a user's disk: a second place that knowledge lives,
drifting from the one the projects module already has, and outside every rule that applies to the real one (where files may go, what names
are legal, what happens on a collision).

**The door is also what keeps the export concealed.** MolView names a
destination and hands over bytes; it learns nothing about how files are stored,
and nothing outside learns how MolView exports. A viewer that called the projects
module directly would couple the two in both directions — MolView would know the
file module's surface, and the file module's shape would show through MolView's
menu. The door is the seal, not a formality.

**One byte-producing path, one destination argument.** Save-to-project and
download differ *only* in where the bytes end up (§ 11.3), so they are not two
mechanisms — they are one call that names a destination. A viewer that grew a
separate download path would have two places to keep in step for something one
already expressed.

### 11.3 Four different things that all look like saving

Four kinds of thing, not variants of each other. Sorted by what somebody wants
when they do it:

1. **come back to this later** — a **saved point**, one step on the sequence;
2. **do not lose this if the tab closes** — the **draft**, which nobody asks for
   and which happens on its own;
3. **take the structure away** — an **export of the truth**, to compute on;
4. **take a picture away** — an **export of the view**, to look at.

The first two are easy to run together and must not be. They are both files in
the same place — under the project directory, on the server — but they answer
different questions and one must never land on the other. **A saved point is
somewhere you chose to be able to return to. The draft is just where you are.**
Every change rewrites the draft and never rewrites a point already laid; an edit
that lays its point, and a save, add one and leave the earlier ones alone.

> Writing an edit onto the point you last saved would be the quiet version of
> losing work: Retract would take you back to something that had been rewritten
> since you chose it. So they are two file names, and only that keeps them apart.

The last two are exports, and they split for a different reason: 3 is the truth
and 4 is a view of it, which is the line § 11.2 draws.

**What an export of the truth carries** *(2026-08-20)*: everything the
structure says — elements, the frame range's coordinates, labels (as
`regions`), the identity columns (atom names, residue ids/names, chains —
the title is the geometry file's own comment line, `model/structure.md`
§ 2.2c), the per-atom channels, the periodicity block, the `customized` rows —
the structure's and each exported frame's (`model/structure.md` § 2.2d) — and
the `info` records (§ 8.4a). There is no
narrower "export subset": the envelope is built by the ONE outbound read
(§ 9.3's `structureForServer`), whose fields mirror the ONE adoption
(§ 11.1), so a pair that enters the viewer leaves with all of it — edits
included, because the per-atom halves ride each atom and the server remaps
them with the geometry. The pair persists all of it too: the
`.molstruct.json` carries the identity columns when they are real, so
nothing an export says stops at the file boundary
([`model/structure-molstruct.md`](?doc=model/structure-molstruct.md) § 1).

```mermaid
flowchart LR
    T["THE TRUTH<br/>the master copy"]
    V["WHAT IS DRAWN<br/>the drawing copy"]
    S["Save state<br/>a numbered point on the server<br/>undoable · never leaves as a file"]
    R["The draft<br/>one file, replaced on every edit<br/>nobody asks for it"]
    D["Export → Data<br/>a frame range<br/>.xyz + .json"]
    P["Export → Image<br/>a frame range<br/>.png / .webm / .gif"]
    T --> S
    T --> R
    T --> D
    V --> P
```

| | Produces | Reads from | Which frames | Undoable |
|---|---|---|---|:--:|
| **Save state** (and Retract) | one point in an ordered, numbered sequence of files kept on the server, the browser tab's own ([`workspace.md`](?doc=web/workspace.md) § 4) — undo that survives a reload of the tab | **the truth** — the structure with its cell and labels, and the selection (§ 11.2) | all of them | **yes** — going back is the whole point of it |
| **The draft** | one file beside those points, replaced each time rather than added to — what makes a reloaded tab find the work you never saved | the same bytes a point is made of | all of them | no — it is not a place on the sequence, it is *where you were* |
| **Export → Data** | the structure as data — a coordinate document and the metadata beside it (§ 11.7). One frame writes an `.xyz`; a range writes one `.xyz`, a block per frame. The `.json` is written once either way | **the truth** — the master copy | **the range asked for**, defaulting to the displayed frame | no |
| **Export → Image** | a picture of the molecule as it is drawn. One frame is a `.png`; a range is a `.webm` or `.gif`, rendered frame by frame with the view as it is set | **the drawing** | **the range asked for**, defaulting to the displayed frame | no |

**When each is written.** An edit changes what would be lost if the tab
reloaded, so **an edit rewrites the draft**. And **an edit lays down its own point** (§ 1.1,
§ 11.2), so Retract always steps back one edit; an operation that declares no
point leaves its work in the draft alone, the badge saying so.

**Neither write is waited for.** Both are sent to the server without waiting, so
a slow disk never freezes an edit — which means neither one's outcome can come
back from the call that made it. A failure turns up afterwards, on the
workspace's own error channel, and the notification bar shows it.

> One place your work is kept: the files (workspace.md § 2). No copy is kept in
> the browser's own storage, because every reopen reads the server and a
> browser copy would cost a write on every edit and buy nothing.

**The exports are a 2×2 — and only one of its axes is a menu.**

| | the displayed frame | every frame |
|---|---|---|
| **the truth** | plain `.xyz` + `.json` | plain `.xyz`, a block per frame, + `.json` |
| **a view of it** | `.png` | `.webm` / `.gif` |

Drawing it shows that both rows have two cells: **a user who wants the whole
optimization as data — not as a movie of it — needs the top row's second cell as
much as the bottom row's.**

But the fix is not a fourth menu item, because **the two axes are not the same
kind of question.**

- *Truth or view* changes **what the thing is**. A structure and a picture are
  not the same object, are read from different copies (§ 6.3), and are wanted at
  different moments. That is a choice, so it is a menu.
- *Which frames* changes **how much of it**. That is a quantity, and a menu can
  only ever offer a quantity two values — this one, or all of them.

So the menu offers **two** things, and each asks **which frames** as a range:

| The menu item | Reads from | Asks | Produces |
|---|---|---|---|
| **Data** | the master copy | a frame range | a plain `.xyz` + `.json` — a block per frame, as many as the range |
| **Image** | the drawing | a frame range, a **resolution** (1×/2×/4× of the window), and — for a range — **webm or gif** | one frame → `.png`; more → the chosen `.webm` / `.gif` |

**A picture is drawn at the size asked** *(the user, 2026-11-15: "Render
at the size asked")*: the drawing library keeps its canvas at its own pixel
count -- the screen's ratio, doubled below 2 -- and its picture call takes
no size, so a size the canvas does not hold is drawn at that size for the
picture and put back, in one step the page never shows (the sealed layer's
`capture`).

*(The resolution and the movie-format choice are the user's additions,
2026-08-19.  A movie plays at the viewer's own playback speed — the rate you
set the frame bar to is the rate the file plays at, one fact with one home
rather than a second slider in a dialog.)*

**A range is strictly more than the grid could say.** Frames 40–120 of a
400-frame optimization is an ordinary thing to want — the converged tail without
the noisy start — and four menu items can express it only by exporting all 400
and throwing most away. The grid's four cells are the two corners of this range
at each menu item; they are what the range *degenerates to*, not what it can do.

**The format follows from the count, and is not a third question.** One frame is
an `.xyz` of one block or a `.png`; more than one is an `.xyz` of as many blocks or a movie. Nobody is asked,
because there is nothing to decide: the count already determined it.

**The range defaults to the displayed frame**, which is what keeps § 5.1 true at
the point a user acts — "scroll to frame 40, export it, and frame 40 is what the
file holds". The dialog opens on the frame you are looking at, so accepting it
unchanged is the common case and costs one keystroke; widening it is what the
dialog is *for*. A dialog that opened on the whole range would quietly make the
easy action the wrong one.

**A one-frame structure is never asked for a range.** With nothing to choose
between, the range is the whole of it: Data exports at once, and Image asks only
its resolution.

**The cell is in the `.json`, never in the comment line** *(user,
2026-10-09: "The metadata have always to come from the accompanied JSON file,
which has a known origin")*. A range is plain XYZ, a block per frame, each
comment line the title alone; the comment line is never metadata, in either
direction (`model/structure.md` § 2.3). The **metadata `.json` is written
once**, not per frame: the labels and the cell block are § 6.2's shared
identity, the same for frame 0 and frame 400, and writing them four hundred
times would be four hundred chances to disagree.

Every export goes either into the project or to a download. That choice is a
separate axis from all of the above, and it is the subject of the second half of
this section.

**Save state is not a file.** It is how you get back to where you were after a
modification. Nothing appears in the project, nothing is named, and it is the
only one you can step backwards through — an export produces something and is
finished.

**Of the two Export menu items, only Data is about the truth.** Image is a
render and nothing else. (A saved state is the truth too — it is just not an
export, which is the distinction the numbered list above makes.) That division is
the one worth remembering, because the rest follows from it, and it is the reason
these two are a menu at all while the frame range is not.

**Data has to be the truth.** You export a structure to run a calculation on it.
Taken from the drawing it would be missing every atom isolate had hidden, with
the survivors renumbered (§ 6.3). It comes from the master copy at the displayed
frame — § 5.1, at the user's end of it — and it is **two files, not one**: the
coordinates, and the metadata that has to travel with them (§ 5.5). One without
the other is a structure that has lost what the user said about it.

**What the second file carries** is everything about the structure that a
coordinate file cannot hold: the labels each atom carries, reserved names included
(§ 6.6); the unit cell, the corner it is anchored at, how each axis is treated and
how much empty space an isolated one gets; and the extensible annotation channels.
That is the sidecar, and its field-by-field shape belongs to
[`model/structure-molstruct.md`](?doc=model/structure-molstruct.md), not here.
The identity columns — atom names, residue ids and names, chain ids — are among
them when they are real (not the placeholders the server would make up), which
is how they survive a save as plain XYZ, a format that cannot hold them.

**MolView produces those fields; it does not produce the file** (§ 11.7). The
envelope that makes a `.molstruct.json` loadable — the schema version, the hash
pinning it to its geometry — is stamped by the codec that writes the bytes.
What it does **not** carry is anything about looking — no camera, no switches, no
displayed frame — nor the selection, which is working state rather than a fact
about the molecule. That is § 11.2's line drawn a second time, at the file. (A
saved state and an export are written by different code: the history's
record-the-state function, which takes the selection too, and the write-out
helper, which is handed the structure's read and nothing about the selection.)

**It opens on the displayed frame**, and that is the point of the default
rather than a limit on the export. Scrubbing a trajectory is how a user *chooses*
a geometry: look through the optimization, stop on the one worth taking forward,
export that. The frame bar and this export are one workflow, not two features
that happen to meet — and § 5.1 is the promise holding it together, that the
frame you stopped on is the frame you get. Widening the range is the other
workflow, and it is the same one act: keep the part of the run that converged.

**A picture has to be the view.** A `.png` is for a slide, so what you want is
exactly what was on screen — the camera angle, the style, the transparent
background you picked, the atoms you isolated to make the point. From the truth
it would be useless. MolView does not draw it either: the drawing library already
has the image, so it is asked for it.

**A movie is the same thing, every frame in the range.** Each is rendered with
the **current** view settings — so the isolate, the labels, the arrows and the
camera in the file are the ones on screen when it was made. Spanning frames does
not make it any less a render, which is the whole reason it is Image's range and
not a third menu item.

Notice those are two independent axes, and that neither predicts the other —
which is why both have to be asked. What sorts them is that only one of the two
changes *what the thing is*: a structure and a picture are different objects, and
a frame range is an amount of either.

**Save-to-project and Download produce the same file — and mean different
things.** MolView writes neither: it produces the bytes and stops there, the
project is the projects module's job (§ 2) and a download is the browser's. It
holds no file route at all.

> **Same file, to one exception worth naming.** The coordinate document is
> byte-identical; the sidecar is identical in **content**, and differs in its
> `created_at` stamp, which records when each file was written and is provenance
> rather than a fact about the molecule. Two separate requests happen at two
> instants, so they cannot share one.

But where those bytes land decides what happens next.

**A download leaves the application.** It is for the user — a file on their
machine, for a paper, a colleague, another tool. Nothing here will read it
again. **When the export is a pair, it leaves as one archive**
(`<stem>.zip`, store-mode, both files inside): a second programmatic
download is what browsers silently swallow, and the `.json` would be the half
lost. One artifact cannot lose its half.

**The project is the scientific record.** A structure saved there — the `.xyz`
and its `.json` together — is what the rest of the app builds on: it is the
source a calculation's input script is generated from, and what analysis later
refers back to. That is the handoff out of the viewer and into the workflow.

Which retro-justifies two things that would otherwise look like details. The Data
export **must** be the truth, because a script generated from a cut-down drawing
would compute the wrong system. And it **must** be both files, because the
metadata is where the user's intent lives (§ 5.5) — a `.xyz` saved without its
`.json` is a structure whose labels have been quietly dropped on the way to the
calculation that needed them: which atoms were to be held still, which were the
electrodes, gone without a word.

**A saved state is not a record.** It is private working history — how you get
back to where you were (§ 11.2). Nothing reads it but this viewer, nothing is
generated from it, and it never appears in the project. The project is what you
*meant to keep*; a saved state is where you happened to be.

Which leaves one question: who decides any of this. That is § 11.4.

### 11.4 Who owns the Export menu

**It is MolView's own, and every export enters through it.** MolView decides what
an export produces and what it is read from — nothing below it makes that call.

It lives in **MolView's own menu surface**, part of the card MolView assembles
(§ 8), separate from the 3D window's own controls rather than being the same menu
with different wiring behind it.

Having a place of its own is the part that matters. A menu is where something is
*decided*, and the sealed layer decides nothing (§ 7), so a MolView-level
decision needs a surface at MolView's level; put in the window's own controls,
the layer that draws would decide what a structure export means. A surface at the right level means the next such control has an
obvious home instead of landing one layer too low again.

**Which menu a control belongs to has a test:** *what does it decide?*

| The control decides… | It belongs to |
|---|---|
| what leaves the viewer, in what form, read from which copy, and where it goes | **MolView's menu** — export, and anything later that touches the structure or the truth |
| how the same molecule is painted — style, radius, background, projection, reset | it may sit in the **3D window's own controls**, because it decides nothing on anyone's behalf |
| nothing at all — it only triggers an operation this document has already fixed the meaning of | **the host**, which knows where and when offering it fits its workflow. Save state and Retract are that case (§ 11.2): MolView offers the calls and draws no button |

**Where a control sits and where a fact lives are different questions.** A style
control may live in the window's own menu; the setting it changes still has one
home, `view` (§ 9.6), and the control writes into it exactly the way the panel
writes into the selection — as a caller of the model (§ 3). What is not allowed is
the drawing keeping its own copy of the style so that two places both believe they
know which one is active (§ 5.2). A control's home is a UI choice; a fact's home
never is.

The 3D window has no export menu of its own: the sealed layer draws no menu at
all.

For a picture and an animation the actual rendering has to happen at the bottom,
because only the sealed layer can draw. So MolView **delegates the rendering
down** and keeps everything else: the menu, the choice, the destination. Asking
the layer that can draw to draw is a command like any other (§ 9.8). Letting it
decide what an export *is* would not be.

An export that needs the model's truth is built at MolView's level: built at
the bottom, it serialises only the coordinates it has, and a structure saved
that way reaches script generation with its labels silently gone. The menu
hands the whole structure to the `files` door, the projects module's
`projects.molviewFiles`, one implementation handed to every mount, so the pair
is written by the one generator and cannot come apart.

> **Image, not snapshot.** The menu item is **Image**, which says what it
> produces; this document calls a point in history a **saved state** throughout,
> so no word here means both.

**An export out of a trajectory names the frames it came from.** The stem
carries their indices — `wire_frame49` for one, `wire_frame39-119` for a range,
a file being named by the code's index as every file is (`model/overview.md`
§ 2), while the dialog asks in the numbers the frame bar shows — so the file
says what is in it without anyone having to remember. A structure with one
frame gets no suffix, and neither does a range that covers the whole run: in both
cases there is nothing to disambiguate it from.

For Data, MolView supplies that stem and stops there: the extension — `.xyz`,
and the `.molstruct.json` beside it — is the server's, for the reason § 11.7
gives: the format was decided by the frame count, so the extension is not a
second decision to make here. For Image, the extension is the format the dialog
chose, added by MolView.

### 11.5 One atom-numbering translation, in one place

An atom's **index counts from 0 in code**, its **number from 1 on screen**, and
MolView never writes a bare `+1` of its own anywhere.

One shared piece of code owns the translation in both directions — `toDisplay`,
the number a user reads, and `fromDisplay`, a typed number back to its index (a
frame number, below). A typed 1-based input like `1-4, 6` in the "by atom
number" filter row is not translated here: it goes to the server as typed, its numbering stated —
`first`, the number the first atom reads as, from this same code (§ 9.5).

**Every** surface that shows an atom number goes through it: the
measurement readout, the atom-list column, the atom-number labels in the 3D
window (§ 10.3 step 2). That is why they cannot drift apart,
and why the first atom reads as `#1` everywhere even though the code sees `0`.

**A frame number crosses the same way** (`model/structure.md` § 2.2e): the
frame bar's `1 / F`, the export dialog's range, the Customized heading's
*Frame 1 of 3* and the Molbuilder tab's frame picker go through the same two
functions — exported for that page (§ 4) — while an export's file name keeps
the index (§ 11.4).

This is the browser end of a rule that spans the whole application: the server
translates only a number list sent with its numbering stated, read by the one
reader of such lists (§ 9.5) — its messages name the index, said as one
(`structure.atom_words`) — and the number a user reads here is index + 1 of
the structure this view holds: the deck's own number for the same atom where
the deck lists the atoms as the view does, and not where the calculation
sorted them (an editor and the transport report hold the user order; a
sorted deck's number is the engine index + 1 — `model/overview.md` § 2.2b,
F5). Its single home is
[`model/overview.md`](?doc=model/overview.md) § 2, and MolView defers to it
rather than restating it.

### 11.6 Measurement is its own layer, not part of drawing

The readout in the 3D window (§ 1.1) is not produced by the render pipeline and is
not an overlay. It is the result of a user *interacting* with the view, and it
lives on its own.

**It has its own track, and that is the point.** `measurement` is a third store
beside `selection` and `view`, holding **at most three atoms in the order they
were clicked**, and whether the ruler is on. It is not a field on `selection` and
**does not appear in `selection`'s snapshot** — because that snapshot is what an
edit acts on (§ 9.5), and one list holding both would mean picking a third atom
to read an angle changed what the next Delete removes.

*(User, 2026-08-30: "make sure your code does not make the measurement selection
conflict/overlap with atom selection data in the molview that is used elsewhere"
— and, separately, "measurement selection is not part of the structure meta data
but rather molview internal status".)*

**Three, and the fourth pick drops the oldest.** Three atoms is every measurement
there is — a position, a distance, an angle — and a fourth pick means *now measure
from here*, which is measuring a chain. Refusing it would make the user clear and
re-pick two atoms they had already chosen.

**Where a click goes is decided in one place.** A click enters a viewer at three
points — the 3D window, an atom row, that row's checkbox — and each asks the model
the same question through `pickAtom`: measuring, or selecting? Written out at each
entry it would be three copies of one rule, and the fourth click path added later
is the one that forgets to ask. The **bulk** list gestures — shift-range and the
drag box — do nothing while measuring: "these forty atoms" is not a measurement,
and writing them into the selection is what the user's rule forbids.

**Under isolate the ruler still picks; the selection does not** *(user,
2026-08-31)*. A drawn index is not the real one under isolate (§ 6.5), and a
measurement built from it would be the wrong atoms quoted to three decimal
places. But the answer to a numbering problem is the map, not a closed door: `sourceIndex` is
exactly that map and § 6.5 already keeps it, which is how a label still reads
#47 for an atom now drawn third. **The window translates the drawn index through
it before asking `pickAtom` anything**, so the track receives real indices and
`pickAtom`'s contract — *it takes an original index* — is unchanged. The
translation lives at that entry because that is the only place a drawn index
exists; the atom rows already carry real ones.

What stays shut is **selecting** by window click while isolating, and for its own
reason rather than a numbering one: isolate draws only the selected atoms, so
clicking one to toggle it would make it vanish under the cursor. The rows curate
that instead. Measuring has no such circularity — the picks change nothing — and
§ 6.5's `measured` list is already exempted from isolate on the way *out*, so
this makes the two directions agree.

**The Modify card's Cell tab turns it on, and the viewer says so** *(user,
2026-08-31; the person, 2026-12-23)*. Opening that tab turns the ruler on
(`measurement.setActive(true)`) — the axis gesture needs ordered picks and
this is where they come from — rather than failing quietly against a ruler the
person left off; turning it off again is theirs to do. A mode that turns
itself on without saying so is the thing § 11.2b's lane exists to prevent, and
**saying so is the viewer's, read off the ruler's own state**: while the ruler
is on, the measurement readout (§ 8.5) — a corner is for state that persists
(§ 6.8) — heads its lines with *Measuring is on: clicks pick atoms for the
ruler, not the selection. ∡ turns it off.*, shown before any atom is picked,
on every page and in every tab that shows this viewer, and gone when the ruler
is off. The ruler's state outlives the tab that turned it on — it is kept with
the viewer, across a tab change and a reload — so a sentence a page posted
once would be gone while the ruler stays on, and a click on an atom row would
pick for it with nothing saying why the box did not tick. The line breaks at
its spaces within the readout, each measurement line below it stays one line,
and while the timeline badge (§ 11.2) shows, the readout stands above the
badge's row rather than beside it, so neither covers the other at any width;
the readout's Clear shows only while there are picks to clear. No page posts a
sentence of its own about it.

**It is the ordered-pick track, and the ruler is its first reader — not its
owner** *(user, 2026-08-31: "this feels cleaner")*. Order and a small count limit
are what it promises; measuring is one use of that promise. The **Modify card's
Cell tab's axis gesture is the second**: two picks are a row of the cell matrix, one is the
origin (§ 4 of `archive/2026-09-01-modify-redesign-plan.md`), and both need exactly what this
store has and `selection` refuses to give — a first and a second.

**Orient is the third, and an op declares which track it reads** *(user, 2026-08-31: "why don't we also unify the transform,
orientation, all of this to use the same measurement API rather than relying on
the selection itself")*. The operations table (`OPERATIONS`, § 11.1) has a
column for it, `ordered`, and it is this whole split expressed as data: a row that sets it resolves its group from
this track, a row that does not resolves it from `selection`.

It is a column rather than a rule each op remembers, because `selection` is a
set — `add()` sorts, and *All*, *Invert* and a filter make a set with no pick
order — so an op that took its first atom from it would orient the same two
atoms in **opposite directions** depending on how they were picked, silently:
at `tilt ≠ 0` a wrong structure, at `tilt = 0` a 180° flip.

Set operations leave the column unset, and that is not an oversight: order is
meaningless to a delete or to a whole-structure rotation, and reading an
ordered track would cap them at three atoms.

**`add_atom` is a set op too, and the arity is why.** It needs exactly one
anchor, and a set of one has no ambiguous first — there is no order to get
wrong. It also shares the Atom tab with Delete, which is a set gesture: turning
the ruler on there would take Delete's clicks away to serve an op that had no
order problem. Unifying it would have cost a working gesture and bought
nothing.

The Transform tab turns the ruler on when reached, exactly as the Modify
card's Cell tab does — the same act, through the one door MolView offers for it
(`measurement.setActive(true)`), and the viewer's readout says so for both,
because two panels doing one thing from two copies is how they come to say
different things about one mode.

The fit is closer than borrowing. At two atoms this track **already shows the
signed `Δ = (Δx, Δy, Δz)`, second minus first** — which *is* the axis vector, so
the person sees the row they are about to commit before committing it, rather
than picking blind and reading the sign off the result. The count limit is the
gesture's own rule for free: an axis takes two atoms and an origin one, and a
fourth pick meaning *now measure from here* is the same thing an axis wants.

**Reading it is still looking, not changing** (§ 11.2b). The picks stage a value;
the commit is a separate, deliberate press on the Modify card's Cell tab, landing on the one
cell door, `commitPeriodicityOp` (§ 9.3). Nothing about turning the ruler on edits anything, which is the
property that let this track be shared at all.

**What it reads.** Its atoms come from `measurement`, in **pick order** — which is
why the vertex of a three-atom angle is the atom picked second, not the middle one
by number. Its coordinates come from the **master copy at the current frame**
(§ 6.3), never from the drawing.

**What it shows.** Every picked atom's coordinates, at every count — the position
is what a reader checks the derived number against. At two atoms, the distance
**and** the signed `Δ = (Δx, Δy, Δz)`, second minus first, so it reads as *to get
from the first atom to the second, go this far along each axis*. At three, the
angle.

**And, at two atoms of a known pair, what that bond usually is** *(user,
2026-09-03)*:

```
Au #12 — (0.000, 0.000, 0.000) Å
S #40 — (0.000, 0.000, 2.412) Å
|Au #12 – S #40| = 2.412 Å
Δ = (0.000, 0.000, 2.412) Å
Au–S reference: 2.40 Å
```

**A reference, not a default and not a verdict.** Junctions are no longer built
from bond distances — metal is added by hand and a slab is placed by its z
offset — so the measured table (`data/contact_distance.json`: a metal, its
anchor atom and their measured distance in Å, each row with its literature
source in the file's `_sources`) has one job left: answering *what is this bond usually* at the moment
you are looking at one.

Three rules follow, and each is the opposite of a plausible alternative:

- **The number alone** — no deviation, no *"you are 0.3 Å off"*. A geometry may
  be set deliberately, and a measurement is not the place to argue with it.
- **At any distance.** Showing it only near the reference would make silence
  mean two things — *not a known pair* and *far off* — and the second is the
  one worth seeing.
- **The pair reads in the TABLE's order**, metal–anchor, whichever atom you
  clicked first. One reference, one name.

The anchor element is half the key: Pt–N is 2.05 Å and Pt–S is 2.30, so a table
keyed by the metal alone answers the wrong bond. The server reads the table
once and sends it beside every structure (the answer's `contact_distances`,
`{metal, anchor, d}`; § 6.2's `contactDistances`), so the readout holds no
number of its own.

**And the marks carry the ORDER** *(user, 2026-08-30: "the measurement
selection need some indicator at the atom?"; 2026-08-31: "using arrows to show
what is the item that is selected and the direction of that selection ... then
the orientation, the order, and everything is already shown in the drawing")*.
The chip names the atoms; the marks say which ones they are **on the molecule**,
which is the difference between picking and picking blind.

| picks | drawn |
|---|---|
| 1 | a mark on that atom — there is no direction yet to show |
| 2 | one arrow, **first → second** |
| 3 | two arrows, first → second and second → third |

**Why arrows and not a glow.** A glow said *which* atoms and nothing else, so an
ordered pick and an unordered one looked identical — and that is not a cosmetic
complaint: it is why `orient` reading a **sorted set** as though it were a click
order went unnoticed for as long as it did (§ 11.1's `ordered` column). An arrow
per step says which was first, so the picture stops needing the caption. At
three picks the second arrow's tail is the angle's vertex, which is the same
thing the readout says in words.

**Its own shapes, not the arrow overlay.** The marks are keyed to atoms, so the
drawing re-places them at every frame swap (§ 10.6); the force arrows are a
frame's own, sent with each swap. Two kinds of overlay, two buckets.

**A pick that is not on screen costs the arrows, not their correctness.** Under
isolate a picked atom may not be drawn, and joining the two that *are* drawn
would assert a step the user never made — so a broken chain falls back to
marking what is visible. It says less rather than something untrue.

Content only, as § 10.3's table has it: the pipeline emits *which* atoms in what
order, and the sealed layer owns what a mark looks like.

> The sealed layer owns how both marks look: the caller hands it only which
> atoms (§ 6.5). The selection glow (`SELECTION_GLOW`) and the ruler's marks and
> arrows (`MEASURE_MARK`, `MEASURE_ARROW`) are drawn from two lists and their own
> constants this layer owns.

**When it repaints.** On a change to the track, a frame change, or a change to
the structure — it subscribes to all three (§ 6.4).

That is what makes it correct in the two places a drawing-derived readout would be
wrong: while a trajectory plays, because it re-reads the current frame; and under
isolate, because the drawn numbering no longer matches the real one and it never
looked at the drawn numbering (§ 6.5). Under isolate the 3D window still feeds
the ruler: the drawn index is translated to the real one before `pickAtom` is
asked (above), so the measurement is of the atoms clicked.

**Clear sits on the chip.** The selection panel has a Clear three inches away that
empties something else; two buttons with one word meaning two things, in one card,
is the confusion this whole layer exists to avoid. This one names what it clears by
sitting on it, and appears only while there is something to clear. It is also why
the chip is the one overlay that may be clicked at all.

**It is kept where looking is kept.** The ruler's on/off persists in the
`<owner>:ui` lane (§ 11.2b) and nowhere else: never a state, never the draft,
never the badge, never an export, never a request body, and never the structure
or its sidecar — so it does not travel with a saved file. **The picks do not
persist at all** *(user, 2026-08-31)*: they name atoms in the molecule that is
in the window, so a restore has nothing to restore them onto: an **atom count**
cannot tell two different three-atom molecules apart, and a readout restored
onto the wrong one would quote a bond length for atoms nobody picked.

**What a consumer may reach, and what it may not** *(user, 2026-08-31: "the
internal selection states should not be accessible from outside the module …
this is the only way to guarantee that you're not misusing any of those
states")*. The model hands out a **surface**, not the store. It carries five
things:

| door | why it is open |
|---|---|
| `getState()` | the settled snapshot — the picks and whether the ruler is on, handed over whole (§ 8.4) |
| `subscribe(fn)` | a reader repaints when the track changes |
| `setActive(on)` | turning measuring on or off is a thing a **person** does — and a tab whose gesture needs ordered picks does it for them, `setActive(true)`, which the readout then says (§ 11.6) |
| `clear()` | so is emptying it — that is the chip's Clear |
| `positions()` | where the picked atoms are at the displayed frame, in pick order, `null` if any pick names no atom — the Modify card's Cell tab reads it |

**`toggle` is not on it.** Writing a pick goes through `pickAtom` and nowhere
else, because that is the one place that decides whether a click means
measuring or selecting, and the one place a drawn index has already been
translated to a real one. A second writer is how the routing rule comes to have
an exception.

**`adopt` does not exist.** The picks do not persist, so there is nothing to
adopt them from, and a door left standing is an invitation to write that
restore.

**And one read, not two spellings of it.** The store's `get()` serves only the
model's own `readPicks`; the surface offers the snapshot, `getState()`, so no
two callers ask one question two ways.

**WHEN IT CLEARS — every situation, and nothing outside this list**
*(user, 2026-08-31: "define all situations that measurement selection will be
cleared"; and the same day, "this should be a system-wide handling framework of
how and when to clear it up")*.

Two causes, and they are different kinds of thing:

**1. The molecule or its data changed.** The picks name atoms in the structure
that was in the window, so they do not survive it changing. The rule lives in
`settle`, which the model already calls *"every change to the structure — so it
is settled HERE, once"* — beside the notices rule, settled there for the same
reason — and **no door decides it for itself**:

| what happened | door |
|---|---|
| any edit — delete, translate, rotate, orient, add atom, slab | `applyOp` |
| a cell commit | `commitPeriodicityOp` |
| a structure loaded or replaced | `installMolecule` |
| Retract, or restoring a saved state | `restoreState` |
| writing a label | `writeLabel` |
| the viewer emptied | `clear()` |

One rule in `settle` means a door added later clears them without having to
remember to.

**2. The user ended it.** Turning the **ruler off** clears them — the toggle is
the session, so leaving it ends the session — and so does the chip's **Clear**,
which empties the track *without* leaving the mode.

**Off means nothing is being measured — one state, not two.** With picks kept
under Off, the Modify card's Cell tab's pick buttons, which read the COUNT, would stay
enabled and stage a cell row from picks nothing on screen shows.

**WHAT DOES NOT CLEAR THEM, each for its own reason:**

| | why it must not |
|---|---|
| frames arriving from a running job (`reloadFrames`, `addFrame`, `addFrames`, `setForces`) | § 12.4 is measuring **while a trajectory plays**: the picks are indices, the readout re-reads the current frame, and the value follows the movie. These doors **prove** the atoms are unchanged — `requireSameAtoms` and `requireMatch` run before they land — which is what makes the exemption a fact rather than a judgement call, not a door somebody decided to trust: they pass `keepsAtoms` |
| moving the displayed frame — scrubbing, playing | same reason: the value follows, the picks do not move |
| isolate on or off | the picks are ORIGINAL indices and the marks survive isolate by design (§ 6.5) |
| the selection changing — All, Invert, a filter, a label tick | a different track entirely (§ 9.5) |

**Everything else takes the default, a label write included** — a label is
data, and the rule is not worth an exception it does not need.

**And they never come back.** The picks are not persisted, so a reload or a
restored session starts empty rather than re-adopting them.

> The readout never takes its atoms from `selection`: a selection can arrive
> with **no pick order at all** — from *All*, *Invert*, a filter, a restored
> session — and guessing the vertex from geometry would pass a guess off as the
> user's own choice.

### 11.7 The structure on the wire — one path in, one path out

**A structure enters and leaves MolView through one path, and the SERVER WRITES
EVERY FILE.** That is the rule this section exists for; everything below is what it
means in practice.

MolView holds a structure. It does not hold a *file*, and it does not make one. A
coordinate document and its metadata sidecar are formats the server owns — one
writer, one field set, one place where "what a saved structure looks like" is
decided. The viewer's job is to hand over what it has and to say where the result
should go.

| | what crosses | who makes the file |
|---|---|---|
| **in** | a path, a text with its file name, or a structure envelope a tab or a saved state is putting back (§ 11.2) | the server reads or rebuilds it, and answers with a structure |
| **out** | what the viewer holds — the atoms, their positions, and the facts about them | the server, from that |

**Why this is a rule and not a preference.** A second writer in the browser is a
second answer to "what does this structure look like on disk", and the two drift
the moment either changes: a title line here, a decimal place there, a metadata
field only the newer one knows about. Which bytes a user gets then depends on
*which half of the application wrote them*.

Everything that sends the structure somewhere — an export, a cell edit, a
geometry edit, the filter, a named value at Apply, a saved state — sends the same
thing, and it is the row above.

**A geometry edit sends the whole structure and gets the whole structure back.**
There is no partial send. Moving part of a structure is an argument — the atoms
to move, under the key § 11.1's table gives — not a different shape of request:
the route moves those atoms and leaves the box where it is, because they moved
relative to the atoms that stayed.

> A partial move is never a smaller document of its own: that would be a second
> coordinate writer in the browser and a request describing a structure the user
> does not have. The route takes the atoms to move under § 11.1's key.

**There is no exception, not even for a frame the server has never seen.** A
run's trajectory scrubbed away from the loaded geometry holds coordinates that
came from the tab's own run file, and it still leaves as an envelope:
`exportFile(range)` returns the structure as data and stops, and the bytes come
from the server's one generator, which is why a project save and a download
cannot differ. A viewer that writes a coordinate document has broken the rule,
and nothing in the module does.

**Every door takes the atoms as numbers, so the rule holds by construction.** A
viewer that holds coordinates as numbers hands them over as numbers: load, the
geometry edits, the cell edit and the export all take the same envelope, and
`Structure.to_xyz` is the only place in the system that writes an `.xyz`. There
is no round trip through text and no second writer to keep in step by hand.

The cell door takes the same envelope as every other, because a door whose shape
only one side can speak is a door that is shut.

**A frame set crosses inside the envelope, both ways** *(`archive/2026-10-09-plan-consolidation.md` § 5z.8 F)*. In:
`installMolecule` handed a path or a text and no `frame` asks the server for
the whole file (`frames`) — the envelope with `frames` in place of `positions`
and each frame's rows in `metadata.customized.frames` (`model/structure.md`
§ 2.1, § 2.2d), which a read-only viewer takes and an editable one refuses
when it holds several (§ 9.4) — and one that names a `frame` asks for that
frame alone. (The route itself, asked neither, answers frame 0 —
[`web-api.md`](?doc=web/web-api.md); the viewer always asks one or the other.)
A structure put back (`{structure}`) is answered whole, as `exportFile`'s
inverse, with no frame choice. Out: `exportFile(range)` hands over one
envelope, the range's frames and their rows inside it. There is no `frames`
list beside an envelope in either direction, because a list beside it is a
second carrier the translators would have to pair by hand. **One thing
arrives outside the envelope**: a run's own trajectory — its frames are parsed
by the tab from the run's file (§ 6.3), carry forces and no rows, are handed
to `installMolecule` / `reloadFrames` / `addFrames` by that tab, and replace
any frame axis the envelope had.

> The envelope's field-level JSON lives with the other wire shapes in
> [`web-api.md`](?doc=web/web-api.md) § 1, not here. This document says *that* a
> structure crosses whole and who may write a file; that one says what the JSON
> looks like.

**One blob, and every outbound use is that same one read.** The envelope — the
atoms at the frames asked for and every fact about them — is produced in **one
place**, from **one read** of the structure (`readData`), and handed to whichever
door is being asked; the server makes the pair from it.
That is § 9.3's "the facts that leave together were read together" turned into a
mechanism instead of a promise: three call sites each assembling their own
payload is exactly how one of them comes to carry current labels with stale
positions.

**The coordinates in it are the displayed frame** (§ 5.1, § 11.3). **It refuses**
rather than producing a pair whose metadata does not fit its geometry — if the
atom count and the per-atom facts disagree, nothing is produced at all (§ 9.3).

**MolView writes the metadata FIELDS. It does not write the sidecar FILE.**

Those are different things that share a name, and the difference is the whole of
this rule. The **fields** are what the viewer knows: which atoms carry which
label — the reserved ones among them, in the same list — and the cell block. The **file** adds an envelope that only
the writer can supply — the schema version the reader checks first, the content
hash that pins the sidecar to the geometry it belongs to, and the provenance
stamp. Those are the codec's, written when the bytes are written.

> This is not a preference: a pair whose envelope lacks the schema version is
> refused by the load door on the next open, and every label in it is dropped on
> reload — so the envelope is never written in the browser.

So an export names a **destination** and hands over the blob; what a valid
`.molstruct.json` looks like belongs to
[`model/structure-molstruct.md`](?doc=model/structure-molstruct.md), and putting
the bytes on disk in that shape is the server's job.

**What comes back is the files, named.** The export door does not answer with a
document and a payload for the caller to assemble — it answers with the parts as
they would exist on disk, each one a **name and its text**. Nothing is left for
the caller to work out, and that is the point of the shape.

| Who decides | What |
|---|---|
| **MolView** | the **stem** — what this export *is*: the structure's name, and the frames it came from (§ 11.4) |
| **the server** | the **file names** — the extension the format implies, and what the sidecar beside it is called |

Those look like one decision and are two. A stem is the export's *identity*, and
only the viewer knows it: which structure, which frames, chosen at which moment.
The rest of the name — the geometry extension, and what the sidecar beside it is
called — is the **pairing rule**, which is the codec's and has exactly one home
(`model/structure.md` § 2.4). A caller that builds either is keeping a second
copy of a rule it does not own.

**The geometry is `.xyz`, whether it holds one frame or four hundred** — plain
XYZ, a block per frame, which every tool that reads XYZ reads, and its name
never becomes a second question.

> Nothing dispatches on the extension, and a range is a `.xyz` the load door
> reads back, so a trajectory saved into a project opens again. A naming rule
> kept in two places gets argued about, and the argument hides a round trip that
> does not close.

**What a load brings back.** The server answers with the structure in its one
shape — the atoms and their facts, the cell block, the per-atom identity columns
a coordinate file cannot hold (atom names, residue ids, chain ids) and the
annotation channels — and beside it what the server says of it: the one answer
every structure-returning route gives (`web-api.md` § 1, *The structure
answer*).

> MolView carries the identity columns and the annotation channels verbatim,
> never read and never interpreted (`model-jobs.js`), because a structure that
> goes to the server and comes back is rebuilt from what was sent: anything not
> carried would be **gone from the file afterwards** — atom names flattened to
> elements, chains dropped, channels cleared.

---

## 12. Worked examples

### 12.1 Delete two atoms, then undo

A user selects two atoms in the panel and clicks Delete.

1. The tab calls the delete operation on its viewer's model — `viewer.data`, the
   one route the handle offers (§ 9.2).
2. The model passes it to the **edits helper**, which sends the whole structure,
   with the selected atoms' indices, to the server and applies the smaller structure that comes back — all at once. If
   the server refuses, nothing is applied and the structure is untouched (§ 11.1).
3. The structure changed, so the delete lays down a point of its own (§ 1.1),
   and the draft is rewritten with it.
4. The user clicks **Retract**: the model asks the **history helper** to step
   back, and it reads the point before from the workspace and puts it back
   through the restore function the model handed it. The delete is undone. A second press would step to the point before that.

Every step crosses exactly one helper, and each helper only ever calls the
functions the model gave it. That is why the module stays sealed: the outside
sees the handle, and never any of this.

### 12.2 A trajectory that is still growing

The Results tab is watching a geometry optimization that is still running. It
polls, gets more frames, and hands them to the viewer:

```js
viewer.data.addFrames(newFrames, { forces });
```

What happens, in order (§ 6.4): the master copy grows; the range is recomputed
from it; the displayed frame is checked against the new range; everyone is told
once. If the user was watching the newest frame, the tab moves the displayed
frame to the new end through the ordinary write, and the slider and counter
follow because they are subscribers, not trackers.

The renderEngine first asks whether there is a movie to append to. The
interesting case is the very first poll: a run caught at one geometry has no
movie yet, so appending would silently do nothing; the question catches it and
the drawing is rebuilt instead, fitted (§ 10.10). After an append it checks that
the drawing holds as many frames as the master copy, and rebuilds once if it is
short.

Note what the tab does **not** do: it does not track the frame count, it does not
decide whether a rebuild is needed, and it never asks the drawing anything.

### 12.3 A read-only viewer in the Results tab

Mounted with `mode: "readonly"` (§ 9.4). The user turns the ruler on and picks
two atoms for a bond length, selects them and turns on isolate to see them alone, turns on force arrows, scrubs to the
last frame, spins the camera, and exports the structure as data — every one of
which works normally.

They then try an edit. Nothing happens: no error, no exception, no change. The
structure that the calculation ran on is exactly as it was.

### 12.4 Measuring an angle while a trajectory plays

Three atoms are picked with the ruler on, in order; the one picked second is the
vertex.

On every frame change the measurement readout recomputes: it takes the three
picks from the measurement track, asks the model for **all** atoms at the current
frame, and computes the angle from the master copy — never from the drawing. So
the angle stays correct while the movie plays, and it stays correct under
isolate, where the drawn numbering no longer matches the real one.

### 12.5 Take one frame out of an optimization and keep it

A user is looking at a finished optimization. They scrub to frame 40, decide that
is the geometry worth taking forward, and choose **Export → Data → Save to
project** — with isolate switched on, because they had been looking at one region.

1. The menu is MolView's (§ 11.4), so MolView decides what this means: **the
   truth, over the frames asked for**. The range opens on frame 40 — the one they
   stopped on — and they accept it, so this is a one-frame export.
2. It asks the model for frame 40's coordinates — *every* atom, in the original
   numbering, whatever isolate is doing to the picture (§ 6.3).
3. One frame, so the pair is an `.xyz` and its `.json` — the sidecar carrying the
   labels, the cell and the residues (§ 11.3). Had they widened the range to
   40–120 instead, the same act would have produced an `.xyz` holding a block per
   frame and **one** `.json`: the file holds as many frames as the range, and
   nothing else about the export changes.
4. It hands the structure — frame 40 of it — and a stem to the projects module's
   files door, which asks the server to write the pair. MolView writes no file
   itself (§ 2).

Later, an input script is generated from that pair, and the atoms tagged
`frozen_atoms` come out held still — because the label reached the file and the file
reached the generator (§ 6.6). Had step 3 produced only the `.xyz`, everything
would have looked right and the calculation would have been a different one.

Notice what isolate did to the file: nothing. Isolate is a property of the
drawing, and an export of the truth never reads the drawing.

### 12.6 Two viewers on one page

A tab shows a structure in an editable viewer and the same run's optimization in a
read-only one beside it.

```js
const left  = await mount(hostA, workspace, { owner: "modify-structure",
                                              server: { ask } });
const right = await mount(hostB, workspace, { owner: "results-trajectory",
                                              mode: "readonly",
                                              server: { ask } });
```

They share nothing. Selecting atoms in `right` leaves `left`'s selection exactly
as it was (§ 9.5). Scrubbing `right` to frame 40 does not move `left`, which has
one frame and no frame bar at all. An edit in `left` changes `left`'s structure,
and `right` never hears of it. There is no registry to look a viewer up in, so
`left` cannot reach `right` even by mistake — the only way to a viewer is the
handle you were handed (§ 5.6).

---

## 13. How the tests are designed

**How the tests are designed is the sealed viewers' rule**
([`overview.md`](?doc=web/overview.md) § 1.1), applied below.

### 13.1 What that rules out

- **Reading the implementation to build the assertion** (§ 1.1 of the overview
  says why).
- **Lists of names copied out of the code.** A pinned list of method names is a
  transcription, not a contract. The contract is *what a surface must be able to
  do and must refuse to do* — the "never" column of § 7, not a spelling.
- **Stand-ins that copy how the code happens to work.** A stand-in obeys the
  rules of the level it stands for (the overview's § 1.1). A stand-in for the
  sealed layer that claims a two-frame movie loaded while also
  reporting that no movie exists describes something this design forbids — and a
  suite built on it will confirm behaviour that cannot happen while missing
  behaviour that does.
- **A stand-in for what is real and reachable** *(the user, 2026-11-14:
  "otherwise you are maintaining two sets of facts and tests are not actively
  reviewed so it will desync easily")*. The server is the app's own routes,
  answering in node (`support.node_esm.served`, `process/testing.md` § 3b, § 4): a
  stand-in server that answered every route alike passed an operation the
  route refuses. A stand-in stays only where a named need asks for one
  (`testing.md` § 3b) — in these tests, what node cannot run: the drawing
  library (it needs WebGL) and a page's DOM; a test that needs the real one of
  those runs in a browser.

### 13.2 Three levels of test

| Level | Runs | Derived from | Shows |
|---|---|---|---|
| **Behaviour, no browser** | node | § 6, § 10.3, § 11.2 | the model's rules, and the per-frame calculation — values in, values out |
| **Boundary behaviour** | node, the app's own routes answering; a stand-in only for the drawing library or a DOM, obeying this document | § 7, § 10.5–10.10 | how much work a change takes, and that each level refuses what its "never" column forbids |
| **End to end** | a real page | § 1.1 | what a user does: select, isolate, measure, scrub, play, export |

### 13.3 What each rule obliges a test to show

This table is the test plan ([`overview.md`](?doc=web/overview.md) § 1.1).

| The rule | A test must show |
|---|---|
| § 4 — the module is self-contained | nothing outside is importable but the entry point; the module mounts given only a host element, something that satisfies the workspace door, and the server door — and refuses a mount without the server door |
| § 5.6 — a viewer is owned | two mounts hold two structures, two selections, two displayed frames, two points of view; changing one leaves the other untouched, and neither is reachable from the other's handle |
| § 6.1 — one frame is not a special case | no read, edit, export or save path treats a single frame differently from four hundred |
| § 6.3 — each question goes to the copy that can answer it | measurement, export and a server request all read the master copy; nothing outside the renderEngine reads the drawing, and nothing reads coordinates out of it at all |
| § 6.4 — nothing keeps its own copy | exactly one place answers "which frame"; one write reaches **every** subscriber, whatever moved it |
| § 6.4 — master copy, then range, then frame, then notify | after a load that shortens a trajectory, no subscriber ever sees a range from the new structure beside a frame number from the old one; an out-of-range write is resolved against the range, not accepted |
| § 6.5 — the drawn-to-original map holds | under isolate, atom-number labels carry original numbers and measurement resolves panel numbers against the master copy |
| § 6.5 — the highlight is content, not styling | per-frame data carries no colour, radius or opacity |
| § 6.8 — the dot is for what has not been read | opening the Cell page clears it; leaving the page does not raise it for the same notices; a new set does |
| § 8.4a — a label write's flag rides its point | the point a label write lays carries `labels_modified`, so a Retract back to it gives the flag with the label |
| § 9.5 — a run from the tick box | a shift-click on a row's tick box selects the run from the last row clicked, as a shift-click on the row does |
| § 11.2 — a count-changing edit's point holds the cleared selection | a Retract back to it marks no atom nobody picked |
| § 11.2 — a load beats a read on its way | a Retract whose point is still being read when a structure is opened puts nothing back over it |
| § 6.7a — the triad goes up as the window arrives empty | an edit that leaves no atoms raises it; a change in place — a label written onto no atoms — leaves a triad the person hid hidden |
| § 1.1 — the gold is the largest force's | forces drawn beside a triad longer than any of them are drawn as they are without it |
| § 11.6 — a broken chain is marked, never joined | under isolate, three picks with the middle one not drawn draw no arrow — the visible picks are marked |
| § 6.6 — MolView interprets no reserved label | tagging atoms `frozen_atoms` changes what is stored and nothing about what is drawn; no code here acts on the name |
| § 6.6 — a reserved name is announced, never refused | typing a reserved label applies it like any other label **and** tells the user it is reserved and what it does |
| § 6.6 — a reserved label is stored, filtered and drawn like any other | it arrives in the same list, groups through the same walk, filters through the same rule and leaves in the same field; no atom carries the fact twice, and no boundary renames or moves it |
| § 6.8 — a notice reaches the user | a load, a cell edit, or any of the seven modify ops that answers with notices shows them: a cell notice under the Cell-page row it is about, everything else at the top of the panel |
| § 6.8 — every op is checked | each `/api/modify/*` route validates the structure it returns, because the check is in the shared return path; the op list is read from the app's route table so a new op is covered on arrival |
| § 6.8 — a notice lives until what it describes changes | an edit that moves the box or the atoms clears the set, and an answer carrying notices replaces it; nothing is stored, saved, or survives a reload |
| § 6.8 — a label write keeps the conditions | a water pair that states no cell, as a PySCF result does, loaded, a label written onto one atom: the viewer's notices are still the ones the load gave — *No vacuum set …* and the H/heavy ratio |
| § 6.8 — an action's line leaves the conditions to the viewer | on the Molbuilder tab, a SMILES build of two benzenes: the build panel draws only the overlap the build found, never *No vacuum set …*; a vacuum applied, the panel draws nothing. A Load's and an add's line say only what was loaded or added; a Save's line holds none of the conditions |
| § 11.6 — the viewer says the ruler is on | the Modify card's Cell tab reached by key, then another tab opened: the readout says *Measuring is on …* with no atom picked and no Clear, and a click on an atom row picks for the ruler, not the selection; ∡ off, the line is gone |
| § 6.9 — a refused change throws, carrying the server's own sentence | the caller of a door the server refused receives the *text the server sent*, not a status code and not `null`; asserting it means asserting that text |
| § 6.9 — `null` and a refusal are different answers | the cell door with nothing loaded, a read-only viewer and a wrongly-sized selection all answer `null` and say nothing; only a refusal throws — so a caller cannot mistake one for the other |
| § 6.9 — a failed change leaves the notices alone | after a refused edit every condition that held before it still stands, because nothing is stored and nothing was cleared |
| § 6.9 — a filter the server refuses says why | the filter panel's line says the server's reason, quoting the atom numbers as typed, the selection stays as it was, and the line goes when the row changes |
| § 11.3 — the draft and a saved point are separate files | a change rewrites the draft and never a point already laid, so Retract returns you to a point exactly as it was laid; and the badge answers only whether work is on the sequence |
| § 6.7 — a viewer holds no file path | nothing a viewer answers, saves or restores names a file it was read from; a structure built with no file behaves exactly like one read from disk, and the only name kept is what an export gets called |
| § 11.2 — a read waits for a write that has not finished | "put me back where I am", asked while a save is on its way, answers about the point that save creates and returns its bytes — not the point before it; and a write that failed ends the wait too, rather than leaving the read hanging |
| § 6.6 — the predefined names are offered, not typed | the kind's four, then MolView's own `interface`, then the two held labels — the kind's and the held ones coming with the structure the server hands over — appear in the label chooser and in a `by label` row before any atom carries them, in that order, once each however many sources name them, and a user's own name is offered beside them |
| § 9.5 — `by label` chooses from what is defined | the value control is a chooser for that rule and a text box for the other three, and re-kinding a row swaps it |
| § 6.6 — what the colours say | every offered name a kind reads, and MolView's own `interface`, wears a tone by its place in the list; each held label a warning's tone of its own, `frozen_atoms`' apart from `frozen_for_spectrum`'s; a name the user invented the ordinary label's |
| § 6.6 / § 9.3 — a reserved label is read as every label is | it arrives in the label store, reads through `getRegions()` like any label, and a read of it cannot be used to write |
| § 11.1 — an edit reaches the route it names | the operation's arguments arrive where the route reads them, and the selection lands under the key its row gives; a request the route cannot act on is refused, not answered `ok` |
| § 11.1, § 9.4 — one mutation in flight | a second edit started while one is running is not started — it answers `null` — and only one request leaves; no change the gate guards lands meanwhile, a save still does, and an edit's answer arriving after a load is not adopted |
| § 11.7 — one path out, whole structure | every edit sends the whole structure and adopts the whole structure returned; moving part of it is an argument, never a smaller request |
| § 11.7 — the browser writes no coordinate document | the module contains no coordinate or sidecar writer at all; what leaves the export door is the structure, and the bytes are the server's |
| § 6.7 — no file route | the module reaches no file endpoint |
| § 8 — mount always resolves | a mount that cannot fit still returns `ok === false` **and** a working `dispose`; nothing rejects, nothing returns nothing |
| § 8, § 9.9a — dispose leaves the page as the mount found it, but for the shelf | opening and closing a viewer many times leaves on the page — listeners on the window, the document or an element still on it; drawing surfaces; GL contexts — what opening and closing it once left |
| § 9.9a — a surface taken is a new one | a viewer mounted after another was set to another ground, the other projection and a moved camera shows its own settings and a fitted camera, and holds nothing the other drew |
| § 8.2 — the panel is not measured, it is given the same extent as its minimum | the panel's minimum height and the window's square edge come from one value; no script reads one to set the other; the panel's bottom is at or below the window's, equal when its content fits |
| § 8.2 — the floor is the stacked minimum, not the row sum | a host narrower than the side-by-side sum still mounts, and stacks; only one narrower than the wider single piece gets the blank card and the error |
| § 8.3 — the arrow turns, the handle does not | folding rotates the glyph only, so the handle's box keeps its shape in both layouts |
| § 8.4 — the panel is handed one settled state, whole | every fact the panel draws arrives in one snapshot; a fact the store keeps but omits from it is the failure this guards |
| § 8.4 — a filter row is edited one at a time | adding, retyping, re-kinding and removing a row are each their own change; nothing requires re-sending the whole set |
| § 8.5 — a control reads a fact from where it lives | the frame bar takes the frame and the count from the model and playback from the handle; no control reads a forwarded mirror of either |
| § 8.5 — a switch and a drawing setting cost different things | turning on atom numbers re-derives frames; changing the style does not — the rail writes the first, the View menu the second, and § 9.6's question is what sorts them |
| § 9.2 — the handle refuses appearance | there is no way through the handle to push arrows, labels, a busy state or a toggle — arrows come from the forces in the data or are not drawn at all |
| § 9.3 — a read cannot be used to write | changing what a read returned leaves the viewer untouched |
| § 9.3 — one need, one main way in | a narrower cut returns exactly what the main way in holds for that field — the two cannot disagree |
| § 9.3 — the facts a request carries are read together | after an edit, a request built from the viewer carries that edit in **every** part of what it sends — no piece can be older than another, because it all came from one read of the structure; with nothing loaded that read returns nothing rather than an empty structure |
| § 9.3 — one read holds everything a request needs | asked of the read itself, not of the body that leaves: `getStructure()` alone carries the coordinates, the labels, the atoms held still and the cell, so no caller can be made to take a second read — the shape of the read is the guarantee, not the caller's discipline |
| § 9.3 — a trajectory arrives whole, in one install | every frame lands in one settle: no subscriber sees a one-frame structure on the way, and point 0 holds the whole trajectory, so a Retract to the anchor does not throw it away |
| § 10.8 — the append doors refuse what they cannot honour | appending with nothing loaded, and a frame whose atom count differs from the structure's, are each a hard error at the door; nothing is applied, and a batch is checked before any of it lands |
| § 9.3 — a structure that cannot be written out is not written out | when the geometry and the per-atom labels disagree about how many atoms there are, the export door returns nothing rather than a corrupt structure |
| § 9.4 — read-only freezes the core data and nothing else | every change to the structure or its metadata is a no-op **and does not throw**, while select, isolate, scrub, camera and export all work normally |
| § 9.4 — one write into an empty viewer, and delivery stays open | a read-only viewer takes its structure once, then refuses a second; and it still receives that structure's frames and forces, so it can follow a running optimization and scrub a finished one |
| § 9.4 — a replacement is refused by default, never impossible | a read-only viewer ignores a casual second install and takes an enforced one, so no state it can reach is a dead end — while `applyOp`, the cell door and the label door stay shut either way |
| § 9.4 — a read-only viewer has no history | `save`, `load` and `undo` do nothing, and the timeline badge never appears |
| § 9.5 — the selection survives an editor switch | moving between click and filter mode leaves the selection exactly as it was |
| § 9.5 — a half-typed row constrains nothing | a blank row combined under *and* leaves the other rows' result intact rather than emptying it |
| § 9.5 — by atom number crosses the numbering boundary once | a typed range like `1-4, 6` selects the atoms a user would count off on screen, at any structure size, without drifting by one — sent as typed, its numbering stated, read by the server's one reader and made indices where the rule is evaluated, not at each row |
| § 9.5 — a label is a change to the truth | applying a label replaces that label's previous set of atoms, and in a read-only viewer it does nothing at all |
| § 9.5 — one selection per owner | a read-only viewer's selection changes leave an editable viewer's selection untouched |
| § 9.6 — the camera is not kept or saved | nothing above the drawing holds where the camera is pointing — the pose report reads it at a gesture's end, for the lane — and a reload without a matching pose fits it to the structure rather than restoring an angle |
| § 9.6 — the fit looks along the axis the structure spans least | a chain lying along z draws as large as the same chain lying along x, and a flat square in the x–z plane as large as the same square in the x–y plane — each seen side on or face on, never end on as one dot or edge on as a line |
| § 9.6 — the camera is fitted on load and on Reset, and at no other moment | isolating rebuilds the drawing and leaves the camera exactly where the user put it, and so does an operation on the structure, while an install, a reopened page and a Retract fit it; since nothing above the drawing keeps the angle, a fit that should not have happened cannot be undone |
| § 9.7 — the renderEngine answers nothing | it offers no read of the data and no read of the displayed frame |
| § 9.8 — the drawing commands answer nothing upward | they offer the renderEngine its two self-check questions and the window's two reports, the pose and the picture, and nothing else — no coordinates, no frame read-back |
| § 9.9 — the sealed layer faces downward only | the only questions it answers are the two self-checks of § 10.10, and the only things of the window it carries out are the pose report and the picture; coordinates and the shown frame cannot be read out of it, and moving the camera changes no answer but those two |
| § 10.1 — one render place | no control produces a picture on the side; every interaction is a data or switch write followed by one render |
| § 10.1 — a drawing setting derives nothing | changing style, radius, background or projection re-derives no frame and reloads no movie; the picture changes and the frames do not |
| § 10.3 — the two steps, in that order | the isolate cut runs before the overlays, and the overlays are keyed to the atoms that survived it |
| § 10.3 — a label carries the original number | under isolate, a drawn atom's label shows where it came from, not its position in the cut-down list |
| § 10.3 — frame *f*'s arrows come from frame *f* | arrows on a played trajectory match their own frame's forces |
| § 6.2 — the cell is one fact with one door | every path that changes the cell goes through that door; nothing writes a part of it — the vectors, the anchor, how an axis is treated — on its own |
| § 10.3 — cell geometry and cell visibility travel separately | turning the cell on **after** a hidden load draws the box at the structure's corner, and a cell edit while the cell is hidden still updates the anchor. The assertion is where the wireframe is drawn, not what the cell data says |
| § 10.3 — the origin is said | with the cell shown, the chip reads *Cell origin: Automatic* for a structure stating no offset and *Cell origin: fixed* for one that states one, follows an edit that sets or clears it, and goes with **Show unit cell**, in a read-only viewer too |
| § 10.3 — the chip takes no room in the chrome row | in a narrow window whose row wraps, the chip hangs below the row's bottom edge, at the window's right, inside its edge, and showing it leaves the row's height unchanged |
| § 10.3 — the cell box and the axes are worked out once | they are not recomputed per frame, and playing a trajectory does not re-derive them |
| § 10.4 — playing does not re-process | stepping or playing issues no per-frame derivation; the frames were finished at load |
| § 10.5 — the cost matches what changed | flipping a switch does not reload coordinates; an isolate does; the choice never consults the atom count |
| § 10.6 — shapes move with the frames | after a swap, labels and the highlight sit on the atoms' new positions, not where frame 0 left them |
| § 10.7 — a selection never restyles the model | a click adds or removes shapes and issues no model restyle, and its cost does not grow with atom count |
| § 10.8 — same atoms, every frame | a frame with a different atom count is a hard error, never coerced |
| § 10.9 — nothing is lost during a rebuild | frames that arrive mid-rebuild all appear afterwards, once each; a seek and a force update keep only the last; a camera action lands after the rebuild's fit; a full load cancels what was queued and supersedes the rebuild |
| § 10.10 — the offered frames are drawable | appending to a structure with no movie rebuilds instead of extending nothing; a short drawing heals |
| § 10.10 — only the master copy's count is offered | the count a consumer reads never comes from the drawing |
| § 11.1 — the count requirement is checked first | `orient` with one atom and `delete` with none answer `null` locally, with no request sent |
| § 11.1 — an empty selection means what the table says | with nothing selected, `translate` acts on every atom, `orient` refuses, `delete` refuses and `slab` acts anyway — each read from the table rather than hand-coded per operation |
| § 11.1 — a failed edit changes nothing | when the server refuses, the structure is exactly as it was and no history state is recorded |
| § 11.2 — a saved state is a crossing like any other | a state put back comes back as the load door answers it today — the structure it held, its labels and box, with what the server owns about it (the labels it offers, its notices) as the server says them now, never as the state was written |
| § 11.2 — state is the truth, not the view of it | restoring brings back the structure and the selection; it does not bring back the camera, the displayed frame or the switches — and the saving mechanism itself excludes nothing |
| § 11.2 — a new structure invalidates the old one's pending writes | a save still in flight when a new structure is opened does not apply its state over the new one |
| § 11.2 — there is no automatic write | no point is laid on a timer: the sequence grows only by anchoring a structure (an install or `clear()`), an edit and Save state, and each moves the history position once its write is handed to storage |
| § 11.2 — a bracketed change writes once, at the end | a write requested mid-bracket does not land until the bracket closes, and what lands is the settled state; if a saved state was among the held writes, it is the one written |
| § 1.1, § 11.2 — every edit lays its own point | after three edits, three Retracts step back one edit each; an operation that declares no point raises the badge, and the next Retract discards its work |
| § 11.2 — the history is offered as calls, not as a control | a mounted viewer draws no save-state or retract button of its own, and the calls work all the same when a host wires its own |
| § 11.2 — a Retract spends work not on the sequence first | from a point with work no point holds on top, one Retract lands **on** that point with the work discarded; a second lands on the point before it |
| § 11.2 — Save state drops what was above it | after retracting past two points and saving, stepping forward is no longer possible — the abandoned points are gone |
| § 11.2 — `load(0)` puts back the point you are on | it restores the current point rather than the anchor, and does not move the position; on a fresh viewer it adopts the stored sequence and puts back the draft, with its position, highest point and badge (§ 11.2a) |
| § 11.3 — only the data export is the truth, at the frames the user chose | exporting data yields **the asked-for range's** coordinates and its metadata, from the master copy — scrub to frame 40, accept the default range, and frame 40 is what the file holds, whatever isolate is doing; an image is a render and carries whatever the view was set to |
| § 11.3 — the range decides the format, and nobody is asked twice | one frame of Data is a plain `.xyz` and a range is the same plain format with a block per frame; one frame of Image is a `.png` and a range is a movie — the file has exactly as many frames as the range, and the format is never a separate question |
| § 11.3 — the range opens on the displayed frame | accepting the dialog unchanged exports what is on screen (§ 5.1), and a one-frame structure is never asked for a range — Image still asks its resolution |
| § 11.3 — a structure saved to the project keeps its metadata | the `.json` goes with the `.xyz`, so every label — `frozen_atoms` among them — survives into whatever is generated from it |
| § 11.7 — one blob, one read | an export and a cell edit send the same envelope, assembled in one place; a request built after an edit carries that edit in every part of what it sends |
| § 11.7 — the fields are MolView's, the envelope is not | what leaves the viewer carries the labels (reserved ones included) and the cell — and does **not** carry a schema version, a content hash or a provenance stamp, because a browser-written envelope is refused by the reader that checks it first |
| § 11.7 — a structure that survives a round trip | after an edit, the file on disk still holds what the file before it held: nothing the viewer does not model may be dropped by passing through it |
| § 11.3 — save-to-project and download differ only in destination | both produce the same coordinate document byte for byte and the same sidecar content, differing only in the sidecar's `created_at` stamp, and neither has MolView writing a file |
| § 11.4 — every export enters at MolView | no export decides anything below the model; a picture is rendered by the sealed layer on request, but what to export and where it goes is decided above |
| § 6.7 — no hand-rolled file handling | the module builds no download link, makes no object URL, names no filesystem API and calls no file endpoint; bytes leave through a door handed in at mount |
| § 11.5 — one translation, one place | every surface agrees with the shared translation; none computes its own `+1` |
| § 11.6 — measurement reads the truth, in pick order | the vertex of an angle is the atom picked second, not the middle one by number; the readout stays correct while a trajectory plays and under isolate, because it reads the master copy at the current frame |

### 13.4 What makes this testable at all

The per-frame calculation and the selection store both run with no browser,
because neither touches the drawing library. There is an in-repo demo page that
exercises a multi-frame structure end to end.

**The browser tests reach the module the same way a host does** — they `import`
it and drive the handle. There is no readiness signal and no test seam published
anywhere, because a seam a test can reach is a seam anything can reach, and § 4
says nothing leaks out. A test that needed one would be testing something the
contract does not offer.

---

## 14. Every section, and what it is for

The check that keeps this document honest: every section **that states a rule**
exists because one of § 5's ideas needs it. A rule-stating section serving none of
them is either describing an accident of the implementation or documenting
something that belongs elsewhere. Three sections state no rules and are marked
`—`: § 5 is the source the others are checked against, § 12 only walks through
what they already said, and § 15 is a map for reading the code.

| Section | Serves | Because |
|---|---|---|
| § 1 the goal, § 1.1 what it looks like in use | 5.1, 5.5 | one set of controls, learned once; measuring and tagging are how intent gets expressed |
| § 2 what MolView is not | **all six** | the ideas say what MolView owns; this says what it must refuse, which is the harder half |
| § 3 the overall shape | 5.4 | one picture of what a host does *not* own |
| § 4 a self-contained module | **5.3, 5.4** | sealed at every edge is what makes the other five enforceable rather than aspirational |
| § 5 the ideas | — | the source everything else is checked against |
| § 6 the data | **5.1, 5.2** | the whole of what-you-see-is-what-you-get-out, and one-home-per-fact |
| § 6.6 reserved labels | **5.2, 5.5** | a special meaning costs a name and a translator, not a second mechanism — and it is the user's intent travelling to the calculation |
| § 6.9 when a change does not happen | **5.4, 5.6** | the reason goes back to whoever asked, because the asker owns the button and the place to say it; keeping nothing is what stops a refusal from erasing warnings that are still true |
| § 7 the layers | **5.2, 5.3** | the "never" column is how one-home-per-fact and an invisible library get enforced instead of remembered |
| § 8 making a viewer | **5.4, 5.6** | embedding is one call, and `owner` is what makes it a viewer of its own |
| § 8.1–8.3 the card, its sizing, its fold | **5.4** | a host hands over an empty element and gets a working viewer — so what it must respect is one number, and everything else derives from the square |
| § 8.4 the panel reads one state | **5.2** | a fact the store keeps but does not hand over does not exist, and one snapshot is what makes that impossible rather than unlikely |
| § 8.5 the controls and what each reads | **5.1, 5.2** | every control is a caller of the model, so one set of controls behaves the same everywhere and none of them keeps a second answer |
| § 9 the APIs | 5.2, 5.4 | each surface named with who it serves, so nothing grows a second way to the same fact |
| § 9.4 read-only | 5.1, 5.2 | one rule instead of a list of disabled buttons that drifts |
| § 9.6 the camera is not held | **5.2** | the one fact MolView cannot own without owning something that goes stale — so it owns none of it |
| § 9.9a the drawing surfaces | **5.3, 5.6** | the library cannot be torn down, so its windows are kept where it is hidden and lent, cleared, one to each open viewer |
| § 10 the render pipeline | **5.1, 5.2, 5.3** | the one path from the master copy to the picture: what each switch produces, in what order, at what cost |
| § 11 the other connections | 5.2, 5.5 | the server, the workspace, the four things that look like saving, and the one atom-numbering translation |
| § 11.3–11.4 saving, and who decides it | **5.1, 5.2, 5.5** | four things wear the same word, and two of them are written by one call — separating those is what stops a sentence about the undo history being believed about the reopen, and separating the exports is what makes "the truth" and "a view of it" mean something at the point a user acts |
| § 11.7 the structure on the wire | **5.2, 5.5** | one blob assembled once is how the facts that leave together stay together — and the line between the fields a viewer knows and the envelope only a writer can supply is what keeps a saved file loadable |
| § 12 worked examples | — | the concepts above, in the order they actually happen |
| § 13 the tests | all six | a test derived from the source cannot defend an idea |
| § 15 the file map | — | for when you open the code |

Two parts of this document earn their place by what they **exclude**: § 2 refuses
three jobs by name, and § 11.1 keeps field-level JSON out. Boundaries are
load-bearing — most of what has gone wrong in this module was a fact quietly
acquiring a second home.

---

## 15. The file map

For reading the code. The helpers of § 7.3 are not repeated here; everything
below lives under `lib/molview/`.

| File / directory | Owns |
|---|---|
| `index.js` | the entry point — `mount`, `formula`, `toDisplay`, `fromDisplay`, `geometryOf` (§ 4) |
| `mount.js` | assembling the card, the handle, the playback timer (§ 8, § 9.2) |
| `model.js` | the model — the master copy and the data API (§ 6, § 9.3) |
| `model-jobs.js` | the model's helpers (§ 7.3) — load in, write out, the geometry edits, the cell edit — and the one place the server's names become this module's (§ 11.1) |
| `stores.js` | `selection`, `view` and `measurement` (§ 9.5, § 9.6, § 11.6) |
| `history.js` | the saved-state sequence and the write machine (§ 11.2) |
| `ui-context.js` | the view context — one workspace slot per viewer, `<owner>:ui`: how you were looking, kept beside the truth (§ 11.2b) |
| `render-engine.js` | the renderEngine and the drawing commands beneath it — what to redraw, the per-frame maths (§ 9.7–9.8) |
| `ui.js` | every control MolView draws: the rail, the frame bar, the View and Export menus, the selection panel, the measurement readout, the badge (§ 8.5) |
| `_atom.js` | the one atom-numbering translation (§ 11.5), and the Hill formula |
| `molview.css` | the carried stylesheet — the card, its sizing and its fold (§ 8.1–8.3) |
| `demo.js` | the in-repo multi-frame demo page (§ 13.4) |

**Deliberately not listed:** the sealed layer. No consumer names its file and
neither does this document (§ 4).

---

> **What is described here is what ships.** Being owned (§ 5.6) and its
> consequences — one model per viewer, the handle as the way in rather than a
> mirror of the model (§ 9.2), read-only as a rule about the master copy (§ 9.4)
> — are all in the code, and so is the direction of the frame reads: the model
> holds the displayed frame and answers `frameCount()` from the master copy's own
> length. It does not ask the renderEngine anything, which is what lets § 6.4's
> ordering rule stand on something.
