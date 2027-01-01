# Tabs — how the pages compose the modules

**Role:** contract
**Domain:** web
**Companions:** [`web/molview.md`](?doc=web/molview.md) — the 3D viewer every
build/edit tab mounts; [`web/projects.md`](?doc=web/projects.md) — the sidebar file
browser + the load/save doors; [`web/form-schema.md`](?doc=web/form-schema.md) — the
engine-option forms; [`web/spectra.md`](?doc=web/spectra.md) and
[`web/results.md`](?doc=web/results.md) — the two tabs with their own docs;
[`execution/job-system.md`](?doc=execution/job-system.md) § 6.0 and § 6.0a — the
launch and the jobs list the Jobs tab (§ 4a) is a surface of;
[`web/web-api.md`](?doc=web/web-api.md) — every route named below.

The reusable modules each have their own doc. **This doc is about the *pages*** —
the handful of tabs a user actually clicks between — and how each one is a thin
controller that *wires the modules together*. A tab owns almost no logic of its
own: it mounts MolView, drops in a schema-built form, subscribes to the projects
sidebar, and routes button clicks to the server. The interesting, reusable parts
live in the module docs; here we map **which tab wires which modules, and the
three protocols that cut across all of them**: the in-gate a structure enters
the canvas by (§ 2, *Creating a structure — the in-gate*), the out-gate it is
saved through (§ 6), and the data-coherence rule the server enforces (§ 7).
A person using the pages finds each tab's account in its section (the list is
§ 1); a developer finds, beside it, the module and the door that own it.

## 1. The tab roster and the shared shell

There are **ten tabs**, and their order is defined in exactly one place — the
`TABS` list in `tabs.py`. In canonical order:

| Tab | Path | What it's for | Own doc |
|---|---|---|---|
| **Molbuilder** | `/molbuilder` | build / edit / assemble a structure | this doc § 2 |
| **Structure optimization** | `/structure-optimization` | collect a SIESTA/PySCF relaxation's parameters and Send them to Task setup (the deck itself is written by `prep`, on the machine that runs it) | this doc § 3 |
| **Spectrum calculation** | `/spectrum-calculation` | describe a vibrational-spectrum calculation (the vibration kind) and Send it to Task setup; a finished `.spectra.json` is read on the Results tab | [`web/spectra.md`](?doc=web/spectra.md) |
| **Transport calculation** | `/transport-calculation` | describe a transport calculation: cite a finished junction run, set the bias, and write the finished `task.json` and `job-request.json` directly (no hand-over) | this doc § 4 |
| **Task setup** | `/task-setup` | read a calculation folder's description — its stages, and the machine settings you chose or measured — and edit `task.json` and `job-request.json`, an editor tab each | [`web/task-setup.md`](?doc=web/task-setup.md) |
| **Jobs** | `/jobs` | the jobs on the machine the server runs on — every job molbuilder launched from it, and your other jobs on its scheduler — each stopped, its messages switched, its log read, forgotten or cancelled; and a calculation folder's ready group, or a failed stage, launched here or to its queue, the plan shown before it is sent | this doc § 4a |
| **Results** | `/results` | open a finished calculation | [`web/results.md`](?doc=web/results.md) |
| **This machine** | `/this-machine` | the box you are signed in to, not a calculation: its notification channels and its run-report listener. **The only surface where a secret is typed** | [`web/this-machine.md`](?doc=web/this-machine.md) |
| **Documents** | `/documents` | read the in-app docs (this page!) | this doc § 5 |
| **JupyterLab** | `/jupyternb` | a JupyterLab framed in the tab, running on its own env's python — the one tab that runs *your* code rather than an engine's. **Optional**: the env is opt-in and nothing starts the server but you | [`web/jupyter.md`](?doc=web/jupyter.md) |

> **Task setup is a shared surface** that starts from a calculation folder
> rather than from a form, so every describing tab above feeds one
> implementation instead of each growing its own stage table. Its design is
> [`web/task-setup.md`](?doc=web/task-setup.md).
>
> **It reads AND writes.** It follows the projects sidebar's selected folder,
> resolves a hand-over (`task.1st.json`) or an existing description, offers
> the stage table, the machine card and the benchmark panel as views of the
> editor buffers, and **Save writes `task.json` and `job-request.json` through its own door**
> (`POST /api/task-setup/save`) — the same reader and the same checks the CLI
> uses (the description's preflight), so a description that fails its own checks is refused with the
> findings, not repaired. Pinned by `tests/test_task_setup_tab.py`.
>
> **Why it is not called "prep".** `prep` is the CLI verb that resolves the
> machine and renders the deck — *exactly what this tab does not do* — so a user
> standing in a tab called "Job Prep" would reasonably expect it to prep. *Job*
> is taken twice over besides: a `Job` is a member of a `JobSet`, and it is the
> scheduler's word. **Task** is the file the tab edits (`task.json`,
> `molbuilder/task@2`, beside its job request), chosen for the same reason: it describes one task, and
> the stage list is *how* that task is broken up.

**Molbuilder is the landing tab** — a bare `/` redirects to whatever is first in
`TABS`. The tab nav bar itself is injected into every page from that one list (a
Flask context processor hands `tab_line`, the line's places drawn from `TABS`,
to every template, and the shared `_app_header.html` renders them), so adding,
moving or regrouping a tab is an edit to `TABS`, never a template hunt — and
to the line as the paragraph below states it, and to the line test's own copy
of it (§ 9).

**The tab line is grouped, in one line, in two stages** *(the person,
2026-12-28: "we should make the tab organized by these categories so that we
don't keep expanding this line"; "one line is fine"; "why don't we group
Science, Task etc as first stage selection drop down tab, then reveal the
second stage tab accordingly so visually we have to color stages with > showing
their belonging and sequence of selection"; "like the way how myzsh shows a
github or directory with xxx>xxx> with color segments"; "with this i think it
is ok to put results inside information")*. Its groups: **Science**
(Molbuilder, Structure optimization, Spectrum calculation, Transport
calculation) · **Tasks** (Task setup, Jobs) · **Information** (Results, This
machine, Documents). **JupyterLab** is set apart, a link at the line's right
end (the person: "we can leave the jupyter lab button out"), in the groups'
bronze, so it stands out (the person, 2026-12-29: "jupyter notebook button
can share that color to so it stands out"). Before it, at the line's end, a
page may put one control of its own, drawn as a word on the bar
(`molbuilder.tabLine.control`, `lib/app-tabs.js`): JupyterLab's page puts
its layout switch there ([`web/jupyter.md`](?doc=web/jupyter.md) § 4.4). Each tab names
its group in `TABS` (`group`), a group's tabs written together, and the line
is drawn from them (`tabs.TAB_LINE`); a tab of no group is set apart. The line reads as a prompt's chain of
coloured segments, each an arrow over the next, no gap between them:

- **the first stage**, the page's group, in the group's warm bronze — its
  head opens the menu of groups;
- **the second stage**, after its arrow, the group's tabs on a grey ribbon, a
  fine etched chevron between two of them, the page open in the selection's
  blue: *Science ▶ Molbuilder · Structure optimization · Spectrum
  calculation · Transport calculation*. On JupyterLab's page the line shows
  the first group, none of its tabs lit — or, with a tab beside Lab, that
  tab's group and that tab lit, a tab chosen on the line opening beside Lab
  — `lib/app-tabs.js`'s `molbuilder.tabLine`
  ([`web/jupyter.md`](?doc=web/jupyter.md) § 4.4).

**Two tones, one meaning each** *(the person, 2026-12-29: "the color tone of
sciences etc should be different from the subitems. currently both are blue
and this looks confusing")*: a place of the line's first rank — a group, the
head and the page's group in the menu, and the tab set apart, JupyterLab —
wears the group's bronze (`--tabs-group-*`), the far side of the
colour wheel from the blue, the two told apart by normal and colour-blind
sight alike, and no severity's hue; the page open — on the
ribbon, in the menu, JupyterLab's entry — the selection's blue
(`--tabs-chosen-bg`, a blue of the projects sidebar's palette), JupyterLab
on its own page too, so on the line blue says one thing: what is chosen.
A page's own control at the line's end (`molbuilder.tabLine.control`) is a
control, not a place, in neither tone.

In the menu each group opens its tabs beside it, a cascade — the group pointed
at, focused or clicked, one at a time — the page's group in the group's tone
and the page in the selection's blue; a
tab chosen there is a link to its page, and nothing on the line changes until
a page is chosen. The menu is closed by anything outside it — a click
elsewhere, a click into a frame, the keys moving out of it, the page left —
and by Escape, which gives the keys back to its head when they were in it
(`lib/app-tabs.js`). Its look is `lib/tabs.css`, its values the tab line's
tokens (`--tabs-*`, `lib/tokens.css`). A new tab joins a group, so the line
stops growing.

Every build/edit tab also mounts the **projects sidebar**
([`web/projects.md`](?doc=web/projects.md)) down the left — the file browser you pick
a structure from. The exceptions are Documents and This machine, which need no
files of yours — the second because it is about the machine rather than about
anything you are working on — and JupyterLab, which mounts the sidebar hidden
(`data-sidebars-hidden`): Lab's own file browser is the one shown, and the
sidebar, unseen, keeps the folder Lab opens at
([`web/jupyter.md`](?doc=web/jupyter.md) § 4.3).

**Each route spells out its tab's visible label** — `/structure-optimization`,
not `/optimize`. The URL is then self-describing in browser history and a shared
link carries its own intent. It is also a maintenance discipline: renaming a tab
without renaming its route quietly recreates the "*Build* — what does that do?"
problem the long names were introduced to solve.

### Why the tabs don't hand each other data

Two rules shape everything below:

1. **Molbuilder is the only interactive workspace.** It holds a live in-memory
   canvas. Every other tab reads from disk.
2. **The task tabs are file-driven.** Structure optimization and Spectrum
   take their input structure from a file you picked in the sidebar;
   Transport takes its ONE input from the citation its picker names (the
   viewer follows the cited calculation's structure). That tab shows the
   sidebar and subscribes to **neither** of its channels — the single click
   and the double click ([`web/projects.md`](?doc=web/projects.md) § 2) —
   deliberately: the citation is the tab's one structure door, and a sidebar
   commit would be a second source for one fact (user, 2026-08-29). It is
   kept by review ([`process/code-audit.md`](?doc=process/code-audit.md)
   § 1c). None of them reads Molbuilder's in-memory canvas.

So the way to move a structure between tabs is to **save it** — there is no
in-memory "send to" hand-off (`modify.html`: *"all cross-tab transfer now goes
THROUGH a saved project file"*). One extra click, deliberately.

That click buys four things. If a task tab generated its script from "whatever
is in the Molbuilder tab right now", then:

- the script would depend on hidden state you can't see in the project
  directory;
- re-running the same task tab *after* an edit would silently produce a
  different script;
- two people working from the same project would get different scripts;
- exporting or re-importing the project directory would lose information.

Reading from disk removes all four at once: **the same project directory always
produces the same script**, no matter which tab you came from. That is the whole
reason the save step exists, and why no "send to tab" button will be added.

## 2. Molbuilder — build, edit, assemble

This is the workbench. Its page is a **"Init structure" source bar** across the
top, a **fused MolView card** in the middle, and the **Modify card** below,
its tabs Atom, Transform, Slab and Cell. The controller code is deliberately thin glue:

- **The 3D viewer is mounted by `selection-bootstrap.js`**, not by the tab's main
  `viewer.js`. One call — `mount(host, workspace, {owner: "modify", …})`,
  editable because it names no `mode` — and the **MolView module builds the
  entire fused card itself**:
  the viewer, the selection panel, the view toggles, the cell panel. The tab
  hand-builds no viewer chrome. `selection-bootstrap.js` does only page glue:
  mount the module, turn a sidebar file-pick into a *candidate* (you still click
  "Load" to commit — a stray click can't swap your structure mid-edit), and
  respect a restored canvas so a reload doesn't clobber it.
- **`modify/viewer.js` wires the Modify card's tabs** — Atom (add/delete),
  Transform (translate/center/rotate/orient), plus the state timeline
  (*Save state* / *Retract*). Its line says where the timeline stands in the
  timeline's words, never *Unsaved*, which the Save readout keeps for the
  file (§ 6) *(the person, 2026-12-24)*: *● not on the timeline — Retract →
  #3* while there is work no point holds, *✓ saved #3 — Retract → #2* at a
  point — the point named the viewer's own answer, `retract_to`, the one
  Retract goes to ([`web/molview.md`](?doc=web/molview.md) § 11.2: a point the
  server refused stepped past); and Retract over such work asks first, in the
  same words, its yes *Retract* — *Discard edits not on the timeline?
  Retract discards the edits not on the timeline and returns to point #3.*
  Crucially, applying an op does **not** hand-roll a fetch:
  it calls `molview.data.applyOp(op)` and lets the module talk to the server
  (`/api/modify/<op>`).
  Each op of `molbuilder/modify.py` returns a new `Structure` and leaves the one
  it was given as it was, so a script can keep the original.
- **`modify/slab-panel.js` is the Modify card's Slab tab** — one fcc slab, placed from
  absolute coordinates rather than relative to a picked group, which is the
  whole point of the redesign. It asks the
  server itself rather than through `applyOp`: `GET /api/modify/meta`, for the
  element and plane menus, the lattice references
  ([`science/junction-cell.md`](?doc=science/junction-cell.md) § 2.2) and the
  growth and stacking choices (`modify.SLAB_GROWS`, `SLAB_SEQUENCES`), so the
  supported metals (the lattice table's, `modify.fcc_elements`), the references and the slab's choices have
  one home rather than a copy in the page; `/api/modify/spacings` for the picked
  plane's spacings under the typed constant; and `/api/modify/lattice-from-run`
  for a constant measured from a finished run. **The lattice constant is the number in its
  box** *(the user, 2026-09-07: "the box is never blank: the panel shows the
  number it will build with")*: picking a reference fills it, typing makes it
  *Custom*, and **Add slab with the box empty sends nothing** and says what
  to do — type the constant or pick a reference — rather than building with a
  number the panel does not show.
- **`modify/periodicity.js`** is the Modify card's Cell tab — vacuum, per-axis periodicity,
  the unit cell, the cell origin — and commits through
  `molview.data.commitPeriodicityOp`, the cell's one door (`POST /api/structure/periodicity`; the server re-resolves the effective cell).

**Two lines head the workbench, and each has one job** *(the person,
2026-12-23)* — the header says what the canvas holds, the status line what an
action did, as every action line on the workbench does (the Modify card's op
line among them):

| line | says | examples | until |
|---|---|---|---|
| the *Structure & selection* header | the canvas's title and formula, read off the live structure at every change the viewer announces | *no structure loaded* while the canvas holds no atoms | it follows the canvas |
| the *Init structure* card's status line | what a Load, an add or a structure put back did, naming the frame when the file holds several; a failure in its words | *Loaded water.xyz — 3 atoms.* · *Added water.xyz — 3 atoms.* · *Loaded traj.xyz (frame 3 of 10) — 30 atoms.* · *Restored water — 3 atoms.* (its title, or its formula when it has none, as the header names it) | the viewer's first announced change after it, a *Save state* and a metadata edit among them. It starts empty, and an empty canvas put back, as a Clear leaves it, is not announced: the line stays empty |
| the Modify card's op line (`#edit-status`) | what the op did — the atoms it removed or added | *Deleted 1 atom.* · *Added a slab: 36 atoms.* · *Translated by (1, 0, 0) Å.* · *Cleared; the timeline starts again at #0.* | — |

**No action line states the canvas** — not even its count after an add —
because a sentence written once goes on stating it after the canvas has
changed, and a later build or load does not rewrite it *(the person,
2026-12-23: "Say what the op did")*. The canvas's count is the viewer's (*N of
M selected*).

*For developers:* the header's *no structure loaded* is the words the other
tabs' structure card says, kept once where that card is
(`lib/structure-card.js`, `NO_STRUCTURE_WORDS`, § 3); the card's template holds
no copy, and the card paints them when it is attached. The status line's three
sentences are composed once beside the card's pick wording
(`structure-card.js`, `landedWords`), which the card's own load and restore
lines say too (the person, 2026-12-23).

### Creating a structure — the in-gate

The "Init structure" bar is how a molecule reaches the canvas. Every source in
that bar, no matter how different, funnels through **one gate**:
`structurePage.loadIntoCanvas(structure, source, how)`, handed the server's
envelope ([`web/web-api.md`](?doc=web/web-api.md) § 1), never a document the browser wrote.

**With nothing open, the incoming structure IS the canvas**:
`molview.data.installMolecule`, the timeline anchored at its point 0.

**With a structure open, it is ADDED** — `applyOp("append")`, an edit like any
other, a point on the timeline — so a session is assembled piece by piece
*(user, 2026-09-07: "the load from project or other generators should by
default ADD their results into the molview structure instead of clear the
existing one")*. The merge's rules are [`model/structure.md`](?doc=model/structure.md) § 2.2b: the
incoming atoms centred on the origin, a label the canvas already has numbered
(the two held labels, `frozen_atoms` and `frozen_for_spectrum`, excepted), the canvas's cell, axis kinds and `info` kept — and
each decision returned as a receipt. A generator's result is added without a
question.

**The gate answers one envelope, and never throws**: `{ok: true, added}`,
`added` the atoms it put on the canvas as the viewer counts them — the count
a panel's `n_atoms` and the Load's status line say — so no panel names a field of the
server's structure ([`model/structure.md`](?doc=model/structure.md) § 0.1); `{ok: false,
cancelled: true}` when an add is not started — another edit is running
([`web/molview.md`](?doc=web/molview.md) § 11.1) — nothing put on the canvas and no
error said; or `{ok: false, error}`, a refusal's or a lost connection's words,
which the panel or the Load that asked says
([`web/ui-contract.md`](?doc=web/ui-contract.md) § 12).

**A project file asks first** *(user, 2026-10-09: "add one guard to the load
button: ask user 'do you want to add the structure to the existing view or
clear the current view?' default is add")*. The Load button, and a double-click
on a structure file in the Projects sidebar, which is the same action, ask —
when a structure is open — *Do you want to add the structure to the existing
view or clear the current view?* **Add** is the default: its button has the
focus, and Enter or Escape takes it. **Clear** replaces the view with the file
— the gate's `how.replace`, `installMolecule` over what was there, the timeline
starting again — and the question says so when the view holds unsaved changes:
an edit since the structure was last written or loaded, or a structure no file
was ever written from — the page's own note (§ 6), never the viewer's
timeline, whose points each edit lays down.
A file's pair is a whole structure — its labels, its cell, its recorded
calculation — and adding it to another keeps the other's record, so the
question is where the person chooses which they meant. With nothing open the
file is installed and nothing is asked.

**A file of several frames asks which one first** *(user, 2026-10-09: "the
edit or modify tab would only load a single frame. If it's pointed to a
multi-frame, it will warn you or ask you, which frame do you want to load?")*.
The tab holds one frame ([`web/molview.md`](?doc=web/molview.md) § 9.4): a frame set is a data set made by
scripts and never edited ([`model/structure.md`](?doc=model/structure.md) § 2.2e). So when the load's
answer says the file holds `F > 1` frames (`n_frames`, [`web/web-api.md`](?doc=web/web-api.md) § 1,
*The load, branch by branch*), the tab
asks *This file holds F frames — which one do you want to load?* (1 … F,
frame 1 offered) and loads that one (`frame`); Cancel loads nothing. The frame
arrives as a one-frame structure — the shared facts, `info`, the structure's
`customized` rows, and that frame's rows as its own, as written
([`model/structure.md`](?doc=model/structure.md) § 2.2e) — and the add-or-clear question above follows
as for any file. So every edit here acts
on one frame (user, 2026-10-10: *"when we constrain what is loaded, calling
modify would always work on a single frame"*); a file of several frames is
never edited, and is viewed in the Results tab's MolView.

The sources, and what each produces (all POST `/api/build/molecule` with
`{kind, input}` unless noted):

| Source | `kind` | Backend | Notes |
|---|---|---|---|
| **SMILES** | `smiles` | RDKit first, **OpenBabel fallback** | the fallback rescues big/awkward molecules RDKit chokes on; the response says which backend won |
| **By name** | `name` | PubChem → SMILES → (same fallback) | type "aspirin", get a structure |
| **Project file** | — (`/api/build/load`, `{path}`) | the server reads the `.xyz` and its `.molstruct.json` sidecar, or a `.pdb` alone — read, never written (`StructureCodec`) | asks which frame when the file holds several, and add-or-clear when a structure is open (above) |
| **DNA** | `dna` | the builders' registry, its menus rendered by the server ([`engines/builders.md`](?doc=engines/builders.md) § 1, § 4) | a single strand or a duplex, in the forms DNA is built in; optional Minimize (a backend's own force field) and clash relief |
| **RNA** | `rna` | the builders' registry, as DNA's | a single strand, in the one form RNA is built in; optional Minimize |
| **Peptide** | `peptide` | PeptideBuilder | extended chain from a sequence; its C-terminus as the kit writes it, which the findings say; optional Minimize (OpenBabel's UFF) |

**One chain for the five generators** *(2026-10-13)*. Every panel takes the
same steps:

1. **The panel checks only a blank field.** It says an empty field and names
   its request; it checks none of the builders' rules (a letter, a strand's
   notation, a form, a backend): the text goes as typed, its outer spaces
   trimmed, and the builder's refusal is the one said. The DNA and RNA panels'
   Form and Backend menus are the build door's own, rendered by the server
   ([`engines/builders.md`](?doc=engines/builders.md) § 1).
2. **Each panel file is its own `generate` and nothing else**, in the one panel
   skeleton (`modify/structure/panel-deps.js`, `panel`: the page's ids by the
   kind, the wiring, the Enter key, the status line): SMILES, name and peptide,
   whose input is one line of text, through the slot's `generateText` (blank
   refused, the text trimmed, a kind's own asks — the peptide's Minimize — sent
   and recorded beside it); DNA and RNA through the one nucleic-acid panel
   (`generateNucleic`: the menus' form and backend, the Minimize choice and
   DNA's Relieve clashes, sent and recorded with the text).
3. **The panels' shared slot (`generate`)** resolves its dependencies at each
   call; a page not loaded is said as the panel's error.
4. **The POST and the load into the canvas run under the page's fence**, with
   a Cancel that aborts the request ([`web/ui-contract.md`](?doc=web/ui-contract.md) § 10 — a build is
   real server work, and a tab or folder taken meanwhile would lose or misplace
   the result).
5. **The answer goes through the page's load gate**
   (`structurePage.loadIntoCanvas`, with the record of what made it).
6. **One answer for every panel:**
   - `{ok: true, n_atoms, backend_used}` — `backend_used` the backend that
     built it, when the server names it. What the build found is drawn under
     the panel's status through the one renderer
     ([`science/validation.md`](?doc=science/validation.md) § 4.1 R5): a
     peptide's aldehyde end, a steric clash, a SMILES's or a name's molecules
     overlapping, a form or terminal the backend does not build. The findings
     describe the structure as built, so they are retired as *Restored …* is,
     and at the next build *(the person, 2026-12-23)* — the build's findings
     and *Restored …* retired by one watch of the viewer's change, never each
     its own. What the structure check says of the structure — a defaulted
     cell's vacuum, two atoms too close — is the viewer's, not the panel's
     (below).
   - `{ok: false, cancelled: true}` when the gate declines or the fence's
     Cancel is pressed — nothing was put on the canvas, and no error is said.
   - `{ok: false, error}` otherwise.

**An action's line says what the action did; the structure's conditions are
the viewer's** *(the person, 2026-12-23)*. Every answer that carries a
structure carries the structure check's *conditions* — the box's and the
geometry's — and this tab's viewer, an editable one, draws them where their
subject is, for as long as their lifetime rule says
([`web/molview.md`](?doc=web/molview.md) § 6.8). So every line on this page that reports an
action on that structure — the five build panels, the Load's line, the
Save's (§ 6), and the viewer's own Export → Data line
([`web/molview.md`](?doc=web/molview.md) § 6.8) — says what the action itself
found or did, and none of the conditions: the server marks each one
(`condition: true`, [`web/web-api.md`](?doc=web/web-api.md) § 1), and the line
takes the rest of the answer through one function
(`validationFindings.withoutConditions`), never by matching words. A condition written into an action's line would go on saying
itself after the edit that ended it — the build's *No vacuum set …* under the
SMILES panel once a vacuum is applied — and a structure added to an open one
answers with its own box's conditions, which are not the canvas's; the
canvas's come with the add's own answer, to the viewer. The Modify card's box
check and the Save's reminder are not such lines: they read the viewer's own
box live (`getUnitCellInfo().outside`) and redraw at every change.

The tabs that show one file at a time open a file through
`projects.parser.openMolecule` (its users: [`web/projects.md`](?doc=web/projects.md)
§ 3), which replaces what the viewer holds without asking — a read-only viewer has no
work to lose ([`web/ui-contract.md`](?doc=web/ui-contract.md) § 11, *One
confirm*); the Molbuilder tab does not, because it adds.

## 3. Structure optimization — describe a relaxation and send it to Task setup

`/structure-optimization` is **three cards**: inspect a structure, read the
charge and spin it will carry, describe the calculation and Send it. It mounts:

- a **read-only MolView** (`mode: "readonly", owner: "structure-opt"`) — you look,
  you don't edit;
- two **schema-built forms** (one SIESTA, one PySCF), rendered by form-schema from
  `GET /api/build/schema/siesta?calculation=optimization` and `.../pyscf?calculation=optimization`;
- the **chemistry card** ("Charge and spin", `lib/chemistry.js`) and each form's
  **chip** (`lib/detection-chip.js`): the charge and spin each form's calculation
  will carry, each value with its reason — when they are asked and why they
  fill nothing in is [`science/validation.md`](?doc=science/validation.md) § 4,
  *The forms*; the science,
  [`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md)
  § 2a, § 2.5.

The flow: **inspect** → **Charge and spin** (`POST /api/structure/analyze` with the
structure the viewer holds and both forms' four state items, on every load,
restore and edit) → **Send to Task setup** (`POST /api/task-setup/handover`,
into the folder selected in the sidebar). No route renders a deck for a
browser: a deck is rendered by `prep`. The live preflight
(`/api/build/preflight`) checks the forms as you edit.

**The inspect card is the one the Spectrum tab shares**
(`lib/structure-card.js`, `templates/_structure_card.html`): the read-only
viewer, the Load button and its readout, the sidebar's pick and double-click,
the atoms and formula, and one sentence for a load (*Loaded water.xyz — 3
atoms.*) and for a structure put back (*Restored water.xyz — 3 atoms.*). A file
counts as loaded only once it has, so a load that failed can be asked again;
arriving, the tab's own draft comes back first, and only an empty canvas is
seeded from the sidebar's pick. What goes on the canvas goes on one at a time,
the newest asked winning: a load asked while another is under way waits for it,
and one a newer load overtook before its turn is skipped -- so a slow first
file never replaces a second one picked after it, and the structure the tab
sends is the one its readout names.

**A reload keeps the structure and what the forms hold**: the structure the
viewer shows as the tab's own draft in the workspace (`structure-opt:panel`,
[`web/workspace.md`](?doc=web/workspace.md) § 2, saved when the tab loads one —
a frame set whole, the frame on screen the viewer's own view context
([`web/molview.md`](?doc=web/molview.md) § 11.2b)), and
both engines' forms in this browser tab, each tab its own
(`formSchema.keepInTab` over `pagePrefs`, [`web/runtime.md`](?doc=web/runtime.md) § 3;
the user, 2026-11-11), saved as the page is left and put back after the forms
draw (a field that will not read keeps what it was last saved with).

**It follows the sidebar's folder** *(the user, 2026-11-09)*: the line beside
Send says where a Send writes — the folder selected in the sidebar, or that
one is to be picked first — and the live check asks of that same folder, so
SIESTA's pseudopotentials are checked against the files there first, the
verdict the Send gives ([`web/handover-procedure.md`](?doc=web/handover-procedure.md) § 2.2), before the click. The
sidebar moving, both follow, and **the last Send's answer under the button
goes**: it spoke of the folder left — *Wrote … into* it, or its refusal, *too
high in the tree* — and kept, it reads as the new folder's *(found on the Sol cluster,
[`execution/asu-sol.md`](?doc=execution/asu-sol.md), 2026-12-24)*; the findings panel shows the live check of the new folder. One
read of the folder serves the Send, the line and the check
(`taskHandover.where`), and one follower moves the line, the check and the
Send's answer (`taskHandover.followWhere`); the Spectrum tab does the same
([`web/spectra.md`](?doc=web/spectra.md) § 5).

What the tab writes today is the DESCRIPTION, via Send to Task setup: the
parameter template, the structure pair and the hand-over — written by the
server, every file or none, the pair through the codec
([`web/handover-procedure.md`](?doc=web/handover-procedure.md) § 2).  Everything a run
needs beyond that — the deck, the pseudopotentials beside it, the run script
(`.run.sh`) — is written by `prep` on the machine that runs it.

## 4. Transport — describing a transport calculation

The tab writes a transport calculation's description itself — `task.json`,
its job request and its template, into the folder the sidebar selects (no hand-over to Task setup:
the five stages are fixed by design). What it is,
rule by rule, lives in [`engines/transport-tab.md`](?doc=engines/transport-tab.md);
this section is the map of the page as built.

**Five cards, driven by ONE fact — the citation** (an extension draws them
as its five parts, below):

1. **The junction** — the shared tree-picker cites either kind of
   [`engines/transport.md`](?doc=engines/transport.md) § 3.1: **a finished
   optimization's run of molbuilder's own** — its folder, read as the Results tab
   reads a run — or **a structure pair** — its `.xyz`, a frame set's included,
   whose frames the card's frame-set table states ([`engines/transport-tab.md`](?doc=engines/transport-tab.md) § 2), and whose
   pseudopotential directory the shared panel then asks — and **a
   transport calculation's folder**, to extend it (*An extension*, below).
   Anything else
   answers *not citable* with the condition named, and the citation held
   stays held. The describe door answers one
   summary line (how the run ended, what its record states) and **findings** through the one renderer
   ([`science/validation.md`](?doc=science/validation.md) § 4.1): each lead's
   period as information and seam at its weight (a warning where it does not
   continue the crystal), an inverted
   labelling (`L-electrode` the high-z block) as a warning — never a refusal,
   the junction cites and runs — with a *Swap L-electrode and R-electrode*
   button offering the rename as **this calculation's own** (`swap_electrodes`
   in the description; the cited junction is never written — [`engines/transport.md`](?doc=engines/transport.md) § 4), made
   about one citation: citing another junction starts without it; the
   junction enters the calculation in the frame it was cited in, its stated
   origin kept — a cited run's, the engine's; a cited pair's, the one its
   file states ([`engines/transport.md`](?doc=engines/transport.md) § 4). A read-only
   **MolView** follows the citation, re-opened on every cite and reload as
   this calculation composes it.
2. **Shared by every stage** — the template's one electronic description, the
   citation's answers with their source named — a run's deck, or the record
   of the optimization a pair carries — editable here for all five stages at
   once ([`engines/transport-tab.md`](?doc=engines/transport-tab.md) § 3, § 5).
3. **Charge and spin** — the chemistry card for the transport kind: the cited
   junction's state for what the shared panel says; it changes nothing.
4. **The physics, stage by stage** — first the **bias list** (0.0 first; a
   start/stop/step builder fills it) and, for several voltages, the
   **treatment**: the low-bias approximation or a self-consistent sweep
   ([`engines/transport.md`](?doc=engines/transport.md) § 2a.10); then the **engine strip** — one tab per engine molbuilder
   knows, the panel the calculation is described on, an engine that runs no
   transport drawn disabled with its reason ([`engines/transport-tab.md`](?doc=engines/transport-tab.md) § 9: TranSIESTA live,
   PySCF disabled); in it, one **tab per stage**, each holding that stage's own
   settings as its override bag ([`engines/transport-tab.md`](?doc=engines/transport-tab.md) § 4), its cards folded where the stage
   does not own the group, the stage-fixed items echoed read-only. The
   transmission's tab offers no SCF setting (tbtrans runs none, [`engines/transport.md`](?doc=engines/transport.md) § 6.1b). For a
   calculation that reuses a finished one, the transmission's tab offers, above
   its fields, its window **fitted to the finished grid** — the range asked
   and how many times finer, the fitted ends and count the server answers
   (`/api/transport/fit`), and *use these*, which writes them into the tab's
   window fields (`lib/transport/fit.js`, the one builder Task setup draws
   too; [`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 8, *A wider window, fitted to the finished grid*).
5. **Describe** — one button, enabled once a junction is cited and the
   shared panel and the stages' tabs are drawn for it (until then they hold
   the last citation's values). `POST /api/transport/describe` writes the
   template, `task.json` and `job-request.json` into the selected folder, or refuses: a refusal
   lands beside the control it names (the bias list, its treatment, a stage's
   field on its own tab, brought into view), and the status line says it too.
   The page does not navigate. Describe is one act — a folder already
   described, or inside another calculation, is refused, and a described
   calculation is changed on Task setup
   ([`engines/transport-tab.md`](?doc=engines/transport-tab.md) § 4, *Describe
   is one act*; [`execution/project-layout.md`](?doc=execution/project-layout.md)
   § 7, invariant 2a). Task setup then opens it as an ordinary description, its editor from then on, and
   echoes the junction — a frame set's card included — the bias list, the
   treatment and the rename.

**An extension** — a transport calculation's folder cited to reuse it — draws
the page as five parts, each card headed as its part: what you are extending
(with its way out, a new calculation from the same junction), the junction,
what you can change, *Fixed by &lt;name&gt;* (folded: the shared panel, the
charge-and-spin card and the fixed stages' tabs are not drawn, and nothing of
them is sent), and the plan, then Describe. The layout is
[`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 11, *On the
page*; what may change and what is refused, § 4 there, *Extending it*; the
window fitted to the finished grid, § 8 there. The describe door's field for it
is `extend`.

**A reload keeps the citation and what the forms hold**, through the
workspace's one door, each under the tab's own tag
([`web/workspace.md`](?doc=web/workspace.md) § 4): the citation
(`transport:panel`) — and, extending a finished calculation, the frame set
cited in its junction's place (`frame_set`) — and what the shared panel and each stage's tab hold
(`transport:form` — one note, saved on every edit while a junction is cited
and put back after each surface draws, for the junction it was typed for --
or the finished calculation reused, its folder: the last one edited). The bias list, its
treatment and the electrode rename are not kept: a reload starts them over —
an extension's at the finished calculation's voltages and treatment.

**Beside the five cards, a rail** — the shared two-column page
(`form-components.css` `.page-cols` / `.page-aside`, as Task setup's) with
four cards about the whole calculation, in plain words with an example each
([`engines/transport-tab.md`](?doc=engines/transport-tab.md) § 11): the five
stages in order (from the schema route's stage list), the three k-point grids
and where each is set, whose SCF settings are whose, and what comes after
Describe.

The deliverable is read on the Results tab: a transport root opens its
`task.json`, which the transport report presents composed on read
([`web/results.md`](?doc=web/results.md) § 0.1, § 2.5).

The tab's four live routes are `/describe`, `/describe_attempt` (which also
describes a citation with the electrode rename, `&swap_electrodes=1`),
`/schema` and `/fit` ([`web/web-api.md`](?doc=web/web-api.md) § 4).

## 4a. Jobs — the jobs on this machine, and a calculation launched

*(the person, 2026-12-26: "i'd like to see if we can have a job tab that can
show running/scheduled jobs on the machine hosting the molbuilder server and
let user to run direct or submit job when a job dir is selected"; "i think we
can allow the tab to manage/cancel the job"; 2026-12-27: "yes, allow
cancelling any of my queue jobs")*

**The terminal or this tab launches**
([`execution/job-system.md`](?doc=execution/job-system.md) § 6.0, *From the
Jobs tab*). The tab is one more surface of the verbs a terminal types —
`molbuilder jobset launch` and `molbuilder jobs` — and asks their own
entries, so a click and a typed line do the same act and write the same lines
in the calculation's ledger. It keeps no rule of its own: each one below is
stated where it links.

**Two cards and the sidebar.** *The jobs on this machine* lists the jobs.
*Launch* shows the calculation folder picked in the projects sidebar,
followed as Task setup follows it ([`web/projects.md`](?doc=web/projects.md)
§ 2).

### The list

- **molbuilder's jobs**: every job molbuilder launched from this machine, as
  `molbuilder jobs status` lists it and read the same way — its id, how it
  went, when, its calculation, each member and its state in the status
  door's words, and a queue job's output and error files
  ([`execution/job-system.md`](?doc=execution/job-system.md) § 6.0a).
- **Your other queue jobs**: every job the account has on this machine's
  scheduler that molbuilder did not launch, each in the scheduler's own line
  under its header ([`execution/scheduler.md`](?doc=execution/scheduler.md)
  § 6a, *The account's own jobs*).
- **Read when the tab opens, when the person clicks Refresh, and at once
  after each act** — Stop, Forget, Cancel, Messages, Send — **and never on a
  timer** *(the person, 2026-12-28: "can we add "refresh button" so that we
  don't need automatic refresh to overload the server?")*. **After each
  read, Refresh rests for 30 seconds** — disabled, the seconds left on it —
  then is offered again *(the person, 2026-12-28: "and we limit the refresh
  button to be 30 sec timeout so user won't be able to click it too
  often?")*; a read after an act is made at once whatever the rest, and
  starts it again. The 30 seconds are one constant in the page. A job that
  has ended is shown once, then gone, as `jobs status` shows it. How often
  the scheduler is asked is
  [`execution/job-system.md`](?doc=execution/job-system.md) § 6.0a's. A
  read, Refresh's too, takes no page busy fence: it is neither heavy nor
  risky ([`web/ui-contract.md`](?doc=web/ui-contract.md) § 10, *Who claims
  it*).
- **A read draws again only what changed**: each row the list still holds is
  kept, its words and buttons updated in place, so the keys, a selection and
  a row scrolled sideways stay where they were
  ([`web/ui-contract.md`](?doc=web/ui-contract.md) § 4.1). A refusal, and
  each answer of the server's, is drawn in its words and its tone
  ([`web/ui-contract.md`](?doc=web/ui-contract.md) § 5, § 12.1); the lines
  the terminal prints — a job's, a plan's, a launch's — as it prints them.

### What each job offers

A job's buttons are drawn from its `acts`, each act's entry's own answer
whether it takes the job
([`execution/job-system.md`](?doc=execution/job-system.md) § 6.0a); the
*offered on* column describes that answer in words. **Cancel** is drawn on
each job of the account's list. **Stop**, **Forget** and **Cancel** take two
clicks; **Messages** and **Log**, one:

| act | offered on | the first click shows | the second click | as typed |
|---|---|---|---|---|
| **Stop** | what `jobs stop` takes: a run left in the background on this host, a queue job | what it will stop: the calculation, its members, the pid or the job id | stops it | `molbuilder jobs stop <id>` |
| **Messages off** · **on** | a job whose runs are on disk: *Messages off* while any of them sends its messages, else *Messages on* | — one click: sets the switch of each of its runs, and says each run it set | — | `molbuilder jobs notify <id> off\|on` |
| **Forget** | a job molbuilder cannot ask about | the job, as Stop shows it | removes its address | `molbuilder jobs forget <id>` |
| **Cancel** | a queue job molbuilder did not launch | the line it will run: the scheduler's cancel, from where this machine's record says it is | runs it, and says what the scheduler answered | — |

- **Stop, Forget and Cancel are done on a second click, in the page** — a
  control that arms on its first click and acts on its second
  ([`web/ui-contract.md`](?doc=web/ui-contract.md) § 11, which says what
  disarms it), never the browser's `confirm()`. A read redraws a row's words and keeps an armed act armed
  while its job is listed. What the second click writes in the calculation's
  ledger is [`execution/job-system.md`](?doc=execution/job-system.md) § 6.0a's.
- **What an act says is said in its job's row**, beside the control that
  asked ([`web/ui-contract.md`](?doc=web/ui-contract.md) § 12): what a first
  click shows, then what the act said or its refusal — kept through the
  reads, until another act answers; what a first click showed goes when the
  act is disarmed. An act that takes its row away — a Forget, a Cancel the
  queue no longer lists — is answered by the row's going.
- **Messages** switches on one click, as the Results tab's switch does
  ([`web/results.md`](?doc=web/results.md) § 3a), and draws what the server
  answers. **Log** shows on one click: a queue job's two files, each path and
  its last lines, as `jobs log` shows them; a run here's folder, named
  (`molbuilder jobs log <id>`).
- **A run waited on at a terminal is stopped there**, with Ctrl-C: its row
  says so and offers no Stop, as `jobs stop` says. A job molbuilder sees going
  is offered no Forget.
- **Cancel writes no ledger**, and the row says so beside the button
  ([`execution/scheduler.md`](?doc=execution/scheduler.md) § 6a). A job
  molbuilder launched is offered Stop, never Cancel.

### Launch — a calculation folder picked

- **The folder's groups, and what is next**: the tab reads
  `GET /api/results/dir` for the folder picked and draws each row of its
  `ladder`'s `steps` — each group's next step, as `jobset status` ends with
  it ([`execution/job-system.md`](?doc=execution/job-system.md), *The next
  step*). A folder that is no calculation's root offers nothing
  to launch, and says so.
- **A group *ready to launch* offers *Run here* and *Submit*, and so does a
  *failed* stage whose line launches it again** — *launch task --stage S*,
  the terminal's default relaunch *(the person, 2026-12-27: "Yes, offer
  it")*. The buttons are drawn from the row's `modes`, and the launch is
  named by its `stage` — the failed stage its line launches again — else by
  its group ([`execution/job-system.md`](?doc=execution/job-system.md), *The
  next step*). Every other row shows its words and its lines, to type at a
  terminal: `--cold` and the launch's other options stay there.
- **A calculation set to another machine offers neither**, its rows' `modes`
  empty: it is launched on its machine
  ([`execution/preparing-for-another-machine.md`](?doc=execution/preparing-for-another-machine.md)
  § 1a). Its rows show their lines, which say where each runs —
  `# runs directly on sol` — and the page composes no sentence of its own.
- **The click shows the plan whole** — what the terminal shows before it
  asks: each submission's command, every value of its header, the queue, and
  what each member takes and from which run — with a **Send** button.
  Nothing is written yet.
- **Send sends the plan as shown, one job a click, and is the answer to the
  terminal's question**; a plan the folder no longer makes is refused, to be
  shown again. A run sent from here goes to the background, always, and
  outlives the server. Each of these is
  [`execution/job-system.md`](?doc=execution/job-system.md) § 6.0's, *From the Jobs tab*.
- **After Send** the folder the launch wrote is announced, so a page
  showing it reads it again ([`web/projects.md`](?doc=web/projects.md) § 2),
  and this one reads it again; the keys land on the launch button of the row
  that was sent, where it still offers one, else on the launch's answer; and
  the list is read once the fence is down. The plan's show and Send each hold the page busy fence while
  they run, the wait counted on it
  ([`web/ui-contract.md`](?doc=web/ui-contract.md) § 10).

### Who may use it

**Every route of the tab asks the gate that guards running code on this
machine**, the notebook's ([`ops/access-control.md`](?doc=ops/access-control.md)
§ 2.0). Refused, the tab shows the refusal's words in place of the list and
the launch.

### What it does not do

- It prepares nothing: Task setup's Prep and `jobset prep` do
  ([`web/task-setup.md`](?doc=web/task-setup.md) § 11).
- It launches a group *ready to launch*, as prep recorded it, or a failed
  stage again, and nothing else: the rest stays the terminal's
  ([`execution/job-system.md`](?doc=execution/job-system.md) § 6.0, *From the Jobs tab*).
- It waits on no run, and removes no old addresses: `molbuilder jobs clean`
  stays the terminal's.

The tab's routes are [`web/web-api.md`](?doc=web/web-api.md) § 4, *Jobs*; its
tests, § 9.

## 5. Documents — the in-app reader (this page)

### 5.1 The sidebar — a tree, not a list

The left rail shows the document tree as **collapsible folders**. Each folder
is a domain (Model, Engines, Web, …) or a parent document with sub-documents.
Click `▾` to collapse a folder, `▸` to expand it. Click a leaf to open the
doc in the right pane.

The tree is NOT a flat alphabetical dump. The order — spine first, then
domain by domain, then archive last — is deliberate, and parent-child
nesting (e.g. [`model/structure.md`](?doc=model/structure.md) with [`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) under it) shows
which documents belong together.

```mermaid
flowchart LR
  sidebar["Sidebar tree"] --> spine["Spine"]
  sidebar --> model["Model"]
  model --> overview["model/overview.md"]
  model --> struct["model/structure.md"]
  struct --> period["model/structure-periodicity.md"]
  struct --> annot["model/structure-annotations.md"]
  struct --> mols["model/structure-molstruct.md"]
  model --> chem["model/chemistry.md"]
  model --> parse["model/parse.md"]
```

### 5.2 `toc.json` — the table of contents

The tree shape lives in `docs/toc.json`. It is a single human-readable JSON
file that lists every domain folder and every document in display order. The
server writes into it the documents it finds and the archive's list (§ 5.3);
its groups —
their labels, their order, which start folded — come from the file alone, so a
new group is written there by hand (§ 5.3):

```json
{
  "tree": [
    {
      "label": "Spine",
      "children": [
        { "path": "README.md" },
        { "path": "design.md" },
        …
      ]
    },
    {
      "label": "Model",
      "children": [
        { "path": "model/overview.md" },
        { "path": "model/structure.md", "children": [
          { "path": "model/structure-periodicity.md" },
          …
        ]},
        …
      ]
    },
    …
    {
      "label": "Archive",
      "collapsed": true,
      "children": []
    }
  ]
}
```

Each entry is either a **document** (has `path` — `docs/`-relative) or a
**folder** (has `label` + `children`). A folder with `"collapsed": true`
starts hidden. The Archive folder's children are the server's: each load
scans the `archive/` directory, puts what it finds under the folder, and writes
that list back into `toc.json` with the rest (§ 5.3), so what is typed there is
replaced.

The root project `README.md` (`../README.md`) gets its own entry at the very
top of the tree, above the spine.

### 5.3 The tree stays in sync — auto-discovery

When the Documents tab loads, the server reads `toc.json` and then checks
every domain directory for `.md` files that are **not** listed in the TOC.
New files are added to the tree automatically, and written back to
`toc.json` so the file stays in sync.

A new file named `model/structure-symmetry.md` would be discovered and
nested under [`model/structure.md`](?doc=model/structure.md) — because the name starts with
`structure-`, the same prefix as its parent. This is the same filename
convention R5 describes: sub-documents share the master's filename as a
prefix.

The server writes back to `toc.json` atomically (temp file + rename), so a
crash during refresh never leaves a half-written TOC.

**`GET /api/docs/toc` is the one door that regenerates the file.** No other
code writes it, and nothing depends on what it lists: a test pins what the door does,
on a copy of the tree (`tests/test_docs_tab.py`), and a page a test serves has a
documents tree of its own (`tests/support/live_server.py`), so a new document in a
domain folder needs no step before a test run. A new folder is listed only once
`toc.json` has a group for it, and a document at the top of `docs/` only once
the spine lists it: those are the file's hand edits, and the only ones.

> **When you write a new document:** drop the `.md` file in the right
> directory (e.g. `docs/model/`), open or refresh the Documents tab, and
> it appears.  If the name follows the `parent-` prefix convention, it
> nests under its parent.  A document in an existing domain folder needs no
> edit of `toc.json`; a new folder, or a document at the top of `docs/`,
> needs its group or its spine line written there by hand (§ 5.3).

### 5.4 Portable links and the root README

Docs stored under `docs/` use internal links in the form
`?doc=<path-relative-to-docs>`. The root `README.md` intentionally uses normal
GitHub-relative links such as `docs/ops/installation.md`, because those links
must work when the README is viewed directly in the repository.

The Documents tab supports both forms. After rendering Markdown, it rewrites
the root README's relative `docs/<path>.md` links to
`?doc=<path-relative-to-docs>` and its `LICENSE` link to `?doc=../LICENSE`,
then opens the result in the reader. External links are left external. This
mirrors the existing image rewrite: source Markdown stays portable, while the
rendered in-app view receives the API route it needs.

The root README and repository `LICENSE` are the only intentional path
exceptions outside `docs/`, and the four indexes (§ 5.6) the only documents
that are no file. The sidebar obtains the README from `/api/docs/toc` as
`../README.md`; `/api/docs/read` accepts that value and `../LICENSE` exactly.
All other paths containing `..` are rejected, and every regular document must
resolve to a real Markdown file inside `docs/`. Opening a doc
writes `?doc=...` back into the URL; loading a URL with `?doc=...` opens that
doc and expands every folder along the path so you can see where it lives in
the tree.

### 5.5 The reading surface starts dark

The app is dark, so the reader starts dark too — a document opening white
inside a dark app would glare. The bar's ◑/◐ button offers a
light reading surface (some people print from this pane), and that choice is a
reading preference kept in this browser after it closes (`pagePrefs`,
[`web/runtime.md`](?doc=web/runtime.md) § 3): a page opened later in the same
browser starts on the surface last chosen.

### 5.6 The indexes — built from the code each time they are read

*(The user, 2026-09-07: "an index that summarizes key design aspects, such
as api, module, data structure etc. … a reference list that gives the
foundation of all the constants … and paper citations summarized in one
place"; 2026-11-17: "Live from the code".)*

Four documents the server composes each time one is read
(`molbuilder/web/doc_indexes.py`) — never a file on disk, so none can drift
from what it lists. They sit in the sidebar's
**Indexes** folder, added by the server to the tree it answers (never
written into `toc.json`), and read through `/api/docs/read` as
`index/routes.md`, `index/modules.md`, `index/files.md` and
`index/references.md` like any document. Each is one table, **one row per
thing**, and a row says where its fact lives — the chapters that name it —
with at most the one line its owner already wrote; it never restates the
detail.

| index | one row per | from | the row says |
|---|---|---|---|
| **Routes** | route the running server answers, its methods merged | the server's own route table, and its page scripts | its methods, the first sentence of each handler's docstring (by its methods, where several answer), the chapters that name it, the page scripts that write its path — a route no chapter names says so |
| **Modules** | module of the package | the package's files, but its shipped examples (`projects.shipped_examples_dir`, [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.5) | its layer by [`architecture.md`](?doc=architecture.md) § 3's rule, read there (L1 its index, L3 its sentence *L3 is …*, L2 every other; unknown, and said, where either is not found), its own line (its header's `ROLE`, else its docstring's first sentence), the chapters that name it |
| **Files** | file molbuilder writes into a calculation folder, and each engine file it names | the run-file catalogue's rows, in the one rendering [`execution/project-layout.md`](?doc=execution/project-layout.md) § 5 shows too (`molbuilder/catalogue_tables.py`) | that rendering's cells — the file, what it is, who writes it or what the restart list says of it, the one function its readers ask — and the chapters that name it |
| **References** | physical constant, and bibliography entry | `constants.py`, each constant with the first paragraph of the comment above it — what it is, where its value comes from, why this value; `science/references.bib` through its one reader (`references`) | the constant's value and that paragraph; the entry's title, the line that finds it (first author, journal, volume, year) and DOI — or, for a web page, its address, its host the link's words — and the chapters that cite it — the package's own files alone (its code, its data and their notes), or neither, said so — and each key a chapter cites that the bibliography lacks |

**The References index shows the bibliography's TeX marks as the typeset text
they stand for** — an accent on its letter (`{\"o}` ö, `{\l}` ł), `--` and
`---` as – and —, ``` `` '' ``` as “ ”, a math subscript as one (`$_{20}$`
₂₀), `\S` as § — through the one reader (`references._clean`), which a form's
help reads too ([`engines/template.md`](?doc=engines/template.md) § 5, the
`refs` field); every entry of the bibliography is read, none left *(the person,
2026-12-24)*.

**"The chapters that name it"** are the live documents — not `archive/`, not
`plans/`, not the changelog, records of what was that name everything. A
chapter names a thing when it writes it this way:

| thing | named when a chapter writes | never named by |
|---|---|---|
| a route | its path, its variable part written as a variable (`<id>`, `{id}`, `…`, `...`; a value is an example, not a name); a `{a,b}` list is read as each of its names | a lone `/`, which is prose — so the root page `/` is named by no chapter |
| a module | in backticks: its path — a file (`transport/record.py`) or a package's folder (`jobset/`) — its dotted name (`transport.record`, `molbuilder.parse`), or its name with one of its own names after it (`runs.concluded`) | a top-level module's bare word, which a field or a variable may share; a bare `.py` or `__init__.py` |
| a file | its name, alone or inside a folder's path, its fields written as fields (`<base>.fdf`); one written field stands for any, so `<label>.log` names both `<base>.log` and `<group>.log` | a filled-in name (`H2.fdf`) |
| a constant | its name | — |
| a citation | its key in brackets or after `references.bib:` | — |

A page script *writes* a route's path when its text holds it — a variable also
as `${id}`, its last one left off as a script builds it (`"/api/x/" + id`); a
path it assembles from pieces it does not write. A cited key the bibliography
lacks is found by its author-and-year shape (`Papior2019`).

## 6. Save flow — the out-gate

**One door out, and the page does not own it.** Saving a structure is
`projects.molviewFiles.save("project", stem, viewer.exportFile())` — the same
door MolView's own Export → Data row goes through
([`web/projects.md`](?doc=web/projects.md) § 5). A tab that saves supplies two
things and no more: **what** (the viewer's export) and **a suggested stem**.

**What you see.**

1. You click **Save to project**. **If the cell's origin is not *Automatic*,
   or some atoms lie outside the cell**, the panel first reminds you, beside
   the button: *The cell's origin is fixed: the structure's centre may not
   align with the cell's centre* — whoever fixed it (the user, 2026-12-10:
   "it is irrelevant who set it. it is about the fact: automatic or
   explicitly set") — and the box's own findings
   naming the atoms outside (`getUnitCellInfo().outside`, drawn by the one
   findings renderer). An open reminder follows the structure: an edit
   redraws it, and once nothing is left to remind it closes and Save writes.
   **Go back** writes nothing and opens the Modify card's Cell tab — where, under a fixed
   origin, *Centre the atoms* is, and under *Automatic* with atoms outside (a
   crystal longer than its cell), where the cell is lengthened; **Save as it
   is** goes on
   ([`model/structure-periodicity.md`](?doc=model/structure-periodicity.md)
   § 6.0, *Every stated origin is kept*, and § 7) *(the user, 2026-12-10: "it
   should remind user for both (a) cell origin is not set to automatic, and
   (b) there are atoms falling outside the boundary")*.
2. The door asks **where** — a folder, then a name. Cancel at either step and
   nothing is written. A name already taken is asked about, naming the files
   a yes replaces.
3. On success the panel's line says what the save did after *Saved
   water.xyz.* — a title folded onto one line, a structure put back in the
   user order, and, where the pair carries a run's record or a record
   history, the records it carries, which of them are marked outdated, and
   how many earlier records its record history holds *(the user, 2026-12-09:
   "the user should be notified")* — and none of the box's conditions, which
   the viewer already holds for the structure saved (§ 2, *An action's line
   says what the action did*), in the tone of the most severe
   ([`science/validation.md`](?doc=science/validation.md) R4).

**For developers.** The door asks where (`projects.chooseSavePath`), sends the
envelope, and the server writes the pair; an existing file is asked about and
a yes sends again — [`web/projects.md`](?doc=web/projects.md) § 3, *Saving*,
and why the browser never writes the sidecar, § 3 there, *Why the server
writes the sidecar*. Two things are the page's:

- The model **serialises itself** — `molview.data.exportFile()` — so what is
  saved is exactly what is on screen (*viewer is truth*). The tab does **not**
  scan the structure for regions or held atoms (the `frozen_atoms` and
  `frozen_for_spectrum` labels); the model already knows them,
  and a browser-side scan is the second source § 7 forbids.
- On success the periodicity gate's `notices` come back verbatim, with one
  more where the pair carries a run's record or a record history
  (`Structure.records_said`, info;
  [`model/structure.md`](?doc=model/structure.md) § 2.2a); the panel's line
  is composed by the one composer every save and load line asks
  (`validationFindings.outcome`), the conditions left out.

**What the tab keeps is the panel, not the pipeline**: the readout beside the
button — *"Target: `<name>.xyz`"*, the name a save writes — the file last
saved or, before any save, the one loaded, a `.pdb`'s as its `.xyz` —
*"Unsaved — Target: …"* once you edit again, and *"Not saved yet"* for a
structure that has never been written, one frame taken from a file of several
among them —
the
button's enabled state, and recording where the bytes went — the page's own
note, because the viewer tracks contents and not files
([`web/molview.md`](?doc=web/molview.md) § 6.7). **Whether the view still holds
what was written is that note's too**: the page keeps the
structure it last wrote — the payload the save sent, through Save to project
or the viewer's own Export → Data → Save to project, which the page's door
records alike (`savingThrough`, one door out) — or the one a file load
installed, and at every change the viewer announces it compares what the
view holds with that. A change that changed nothing (a timeline *Save
state*) is no edit; a Retract back to the written state reads saved again;
an edit that lands while a save's dialog is open is not in the file, and
stays *Unsaved*. A structure a generator built, or one appended to another,
is held by no file. The readout's *Unsaved* and the Load question's sentence
(§ 2) read it, never the viewer's timeline flag (its badge,
[`web/molview.md`](?doc=web/molview.md) § 11.2), which every edit clears by
laying down its own point and a timeline save raises with nothing changed.
The note is kept with the page's other facts across a reload (`modify:panel`),
and read back it repaints its readers; no note at all reads as edited.

**The only precondition is that there is something to save.** There is no
"pick a directory first": the directory is part of the question the dialog
asks. A greyed-out Save whose reason is a selection somewhere else on the page
is a control that cannot explain itself.

## 7. Data coherence — one rule, enforced server-side

The invariant that keeps a tab's form and its structure from ever disagreeing:

> **What is in the viewer at Send or save time *is* the input.** The held-atom
> and region labels travel in the request body and are applied to the structure
> verbatim — and **every label index must be a valid atom of the current
> structure**, or the server rejects it.

This is enforced where it can't be bypassed — on the server:

- The labels ride **inside the structure envelope**, not beside it, so there is
  one place they can arrive and no second place to drop them. `struct_from_body`
  rebuilds the `Structure` from that one object, and the model validates each
  index itself (`Structure._validate_regions`: `0 ≤ idx < n_atoms`, else a
  visible refusal). Every emitting door goes through it.
- `struct_from_body` honours a per-atom metadata array **only if its length
  equals the atom count** — a malformed array can't corrupt the structure; the
  default is kept ([`web/web-api.md`](?doc=web/web-api.md) § 1, *The request
  envelope*).
- On any atom-count change (an add or delete), the client **clears the selection**
  — so no stale index can point at an atom that no longer exists.

There's a **chemistry** half too: one class (`electronic_state`) is the one source
of truth for the charge and spin
([`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md)
§ 2a), every tab that describes a calculation shows its answer through the same
chemistry card and chip ([`science/validation.md`](?doc=science/validation.md)
§ 4, *The forms*), and a validator finding attaches to the workflow card it
belongs to ([`web/ui-contract.md`](?doc=web/ui-contract.md) § 5.1). (The *visual* coherence rules — palette, role
vocabulary — live in [`web/ui-contract.md`](?doc=web/ui-contract.md), not here.)

## 8. Where the tab controllers stand — ESM status

The design goal is concealed, independently reusable ES modules. The **modules**
are largely there; the **tab controllers that consume them** are half-migrated:

| Controller | ESM today |
|---|---|
| `modify/viewer.js`, `modify/periodicity.js`, `modify/slab-panel.js` | **yes** — each exports `init(viewer)` and has no tag of its own: `modify/selection-bootstrap.js` imports them and starts them with the viewer it mounts (`modify.html`) |
| `modify/selection-bootstrap.js`, `structure-optimization/viewer.js`, `lib/transport/core.js` | **hybrid** — top-level `import`s (MolView's `mount`; Structure optimization's through `lib/structure-card.js`'s `attachStructureCard`), loaded as `type="module"`, but a classic IIFE body that reads the other modules' `window.molbuilder.*` globals (the workspace, the status line, the structure page) |
| `jobs/page.js` | **yes** — an ES module: it imports the page busy fence and the one reader (`lib/page-busy.js`, `lib/server.js`), and takes the sidebar's api when `runtime.whenReady("projects")` resolves |
| `modify/structure/*.js` (the generators), `documents/page.js` | **no** — classic global scripts; `modify/structure/page.js` publishes `window.molbuilder.structurePage` |

So the controllers of the Modify card's tabs are ES modules; the page
controllers that show MolView (`selection-bootstrap`, the Transport controller,
and Structure optimization through the structure card) have one foot in ESM —
they `import` the viewer or the card — while their own
bodies are still IIFEs reading globals; the structure-generation set plus the
Documents controller are fully classic. Finishing these off is not planned.

## 9. Test map

- `test_tab_routes.py` — every canonical tab path renders, and the tab line
  as § 1 states it on each page, written in the test's own copy of § 1: the page's group on the head; the menu of
  groups, each holding its tabs, the page's group and the page lit; the
  ribbon of the group's tabs, the page lit and current; JupyterLab set apart
  (a ribbon drawn hidden is not read: JupyterLab's page draws every group's, the first group's shown).
- `test_tab_line_js.py` — the line's menu under node: a group pointed at or
  focused opens its tabs beside it, one at a time; anything outside closes
  the menu (a click a control keeps to itself, the keys moving out, a click
  into a frame, the page left), its group's tabs shut with it; Escape gives
  the keys back to its head.
- `test_tab_line_e2e.py` — the two tones of § 1, in the browser: the head and
  the page open, the menu's group and its page, each pair hues apart;
  JupyterLab set apart in the group's tone.
- `test_notebook_through_one_port_e2e.py` — on JupyterLab's page with a tab
  beside Lab: a tab chosen on the ribbon or in the menu opens on the left and
  the line names what the left frame shows, Back included; given the whole
  width, or with Lab stopped, a tab chosen leaves the page; the layout's
  switch on the line while Lab is framed, and gone from it otherwise
  ([`web/jupyter.md`](?doc=web/jupyter.md) § 4.4).
- `test_docs_tab.py` — the Documents tab: the tree (`/api/docs/toc`) holds
  every `docs/*.md` once, `read` returns text + title, and the path-safety
  gate rejects traversal / non-`.md` / outside-`docs`; the Indexes folder
  holds the four indexes, and each holds a row for every route, module,
  catalogue file, constant and bibliography entry (§ 5.6).
- `test_transport_record.py`, `test_transport_cell.py`,
  `test_transport_wizard.py` — the transport surface.
- `test_structure_save_endpoint.py` — the server end of § 6: the route, the
  pair it writes, and the `409 needsOverwrite` contract.
- `test_molview_files_door_js.py` — the door § 6 goes through.
- `test_structure_save_js.py` — the panel: that it delegates, and that it
  records the path the server answered.
- `test_smiles_fallback.py`, `test_structure_smiles_js.py` — the SMILES
  generator + the OpenBabel fallback.
- `test_modify.py` — the Modify ops.
- `test_molbuilder_e2e.py` — the Molbuilder tab end to end.
- `test_jobs_tab.py` — the Jobs tab's routes (§ 4a): a Send sends the plan
  it showed — one call of the record's submit, its line the one shown, the
  question and its *yes* in the ledger, nothing sent or written by the plan
  itself — and refuses one the folder no longer makes (R-L22); a run sent
  from the tab answers while it runs, leading a session of its own; a
  Cancel runs nothing on its first call and the record's cancel for that
  job on its second, and the read after it asks the scheduler anew.
- `test_jobs_tab_js.py` — the page, under node, every request answered by
  the app: *Run here* and *Submit* drawn only where a row carries its
  `modes`, a failed stage's click launching that stage again — none for a
  calculation prepared for another machine; the list read on opening, on
  Refresh and after an act, never on a timer, Refresh resting 30 seconds
  after each read and an act's read made at once whatever the rest; Stop
  done on its second click, on the job it was armed on, and on nothing
  after another click.
- `test_jupyter_contract.py` — every route of the tab refused by the gate on
  running code, as the notebook's are: 404 with no supervisor, 403 for a
  caller who may not run code here.
- `test_prep_from_the_browser.py` — the launch's plan, as the page's prep,
  runs the code on disk, not the server's.
- The field tier, where a scheduler answers: a job the account's own list
  holds says its state and why, as one asked alone does
  (`field/test_the_queue_says_why.py`); one the list does not hold is asked
  alone, never read as ended (`field/test_a_forgotten_job_is_written_down.py`).
- `test_tab_routes.py`'s typed-command test reads the tabs from `TABS`, and
  `test_the_path_fence.py` the routes from its table
  ([`web/web-api.md`](?doc=web/web-api.md) § 2.1): each takes the Jobs tab
  and its routes from them.
