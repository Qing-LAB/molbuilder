# Projects sidebar — browsing, picking, and opening your files

**Role:** contract
**Domain:** web
**Companions:** [`molview.md`](?doc=web/molview.md) — the open/save doors install
into and read from `molview.data`; [`workspace.md`](?doc=web/workspace.md) — a
different thing (auto-saving in-progress edits, not files). `web-api.md` — the
`/api/files/*`, `/api/build/load`, `/api/structure/save`, and `/api/checkpoint/*`
routes this module calls (web wave);
[`execution/checkpointing.md`](?doc=execution/checkpointing.md) `§ 5` and the
Modify-Save doc own the checkpoint panel and the structure Save panel this doc
only points at.

The **projects sidebar** is the file browser pinned to the left of every tab. It
lists your project tree, remembers **where you are working and what you have
picked**, lets you create/rename/move/delete files and folders, and is the **one
door** every other module uses to open a structure or save one. It is passive:
it *publishes* what you picked and *tabs listen* — the sidebar never decides
which tab wants which file.

It is a plain ES module (all eleven of its files) — nothing here is waiting on a
conversion.

## 1. The one door, and the pieces behind it

Everything a tab uses is on **`window.molbuilder.projects`**. Tabs call that and
subscribe to it; they never reach into the sidebar's HTML. (A tab waits for it
with `runtime.whenReady("projects")` instead of polling.)

Behind that one door are eleven small files, each with one concern:

| File | What it does |
|---|---|
| `projects-sidebar.js` | the entry point — imports the others and mounts `window.molbuilder.projects` |
| `state.js` | remembers your pick + the file operations; the part tabs subscribe to |
| `api.js` | the thin wrappers around the `/api/files/*` and `/api/projects/*` server calls |
| `list.js` | the tree on screen — breadcrumb, the rows, the `⋯` menu |
| `dialogs.js` | the pop-up dialogs (name a file, pick a folder, confirm a delete, pick a frame of a file holding several) |
| `mutation-bar.js` | the header buttons — New project, New folder, Upload, Download |
| `preview.js` | the file preview/edit pop-up (any file to view; any but a structure file or its sidecar to edit) |
| `checkpoint.js` | the run-history panel (git snapshots of a run folder) |
| `parser.js` | the **one** door that understands molecules — open and save |
| `molview-doors.js` | the doors every MolView mount hands in, as one bundle (`molviewDoors`): the `files` door — export to project or download — and the server's reader |
| `downloads.js` | a file handed to the person as a browser download — bytes a page holds, or an export a server route composed |

There are really **two layers**: a **content-blind file layer** (read/write raw
bytes, list folders, rename — it doesn't care what's in a file) that every tab
can use, and **one content-aware door** (`projects.parser`) that knows a
molecule is an `.xyz` paired with a `.molstruct.json`. Only that one door
understands file *contents*; everything else just moves bytes — and so the
byte layer writes no structure file (§ 4.1).

## 2. Where you are and what you picked — the selection

The sidebar remembers your place in **two slots**, kept in this browser tab
(`state.js`, through `pagePrefs` — [`runtime.md`](?doc=web/runtime.md) § 3):

- **`current_dir`** — the folder you are looking at (always inside your projects
  folder).
- **`current_file`** — the file you have selected, or empty while you are just
  browsing. Picking a new folder clears it.

That is the whole selection — one folder, one file. There is no multi-select.

**And the place is remembered PER TAB** *(user, 2026-08-19: "switching back
and forth should not be trouble")*: each slot is keyed by the page, so the
Results tab keeps its run folder while Modify keeps its structure folder,
and switching between them returns each to its own place. A tab you have
never visited starts at the **most recent place anywhere** — every write
also refreshes a shared most-recent slot, and that is the fallback. One reader owns the keying
(`projects.getCurrentDir()` / the module's own slot helpers); nothing reads
the raw storage keys directly, because a second reader is how the keying
would silently fork.

**The one rule to remember: a single click is a *preview*, a double click is
*use it*.**

- **Single-click a file** → it becomes the current selection (a candidate). The
  row highlights and the sidebar announces the change through **`onChange`**.
- **Double-click a file** → you are committing to it. The sidebar announces that
  through **`onCommit`**.
- **Single-click a folder** → the sidebar opens it and lists what's inside.

So a tab that "loads the selected structure when you double-click" listens to
`onCommit`; a tab that just wants to *reflect* the current pick (light up a Load
button) listens to `onChange`.

**How a tab reads and follows the selection:**

- Read it right now, no network: `projects.getCurrentDir()` /
  `projects.getCurrentFile()`.
- Follow changes: `projects.onChange(cb)`. It calls back on every change **and
  once immediately when you subscribe**, so your tab can set itself up from the
  current state. (Registering the same callback twice is an error, on purpose.)
- Follow commits: `projects.onCommit(cb)`. It fires **only** on a real
  double-click — *not* on subscribe, because a commit is a one-off event, not a
  state to mirror.
- Follow **the folder's contents changing underneath you**:
  `projects.onFolderChanged(cb)`, payload `{dir, by}`. Like `onCommit` it does
  not fire on subscribe. Compare `dir` against the folder your tab is showing
  and re-read only your own; `by` names the writer when it named itself, so a
  page skips the announcement of its own write, which it has read already.

  **Why this is a channel of its own** *(2026-08-24)*. The other two answer
  *"which folder/file is picked"* — but a checkpoint **restore** rewrites a
  folder while the selection sits still, and can swap `task.json` for
  `task.1st.json` under an open tab. Neither existing channel fires: the
  selection never moved, and nothing was committed — so without it a tab goes
  on showing stages and a bench the folder no longer has.

  Anything that rearranges a folder behind an open tab **publishes**:
  `projects.publishFolderChanged(dir, by)`. The writer does not know which tabs
  are open or what they cache, so it announces rather than reaching in. **The file doors publish themselves**: every
  write, upload, folder made, rename, move, copy and delete through
  `projects.*` announces, once it has succeeded, each folder whose contents it
  changed — and the path it took away — so no caller announces or re-lists by
  hand, and a caller that would skip its own announcement names itself
  (`opts.by`). A page whose own server door writes into a folder — a
  structure saved, a calculation described, a description saved, a state
  restored, a frame set saved, a transmission digest read, the Raman across
  the stages written — announces that
  folder itself, the one call. Whoever shows a folder follows it: **the sidebar
  re-lists the folder it shows** when that folder is announced — a file door
  never moves the sidebar; its caller may (*New project* and *New folder* open
  what they made), and a copy says where it went — the run history reads it
  again, and Task setup reads its folder
  again, or, holding edits not saved, keeps them and says the folder changed
  ([`task-setup.md`](?doc=web/task-setup.md) § 2.1).

**Making and organizing files.** The sidebar drives the create/rename/move/copy/
upload/delete operations against the server (`/api/files/*` and
`/api/projects/create`). Folder names are checked by depth, made or renamed
(`projects.validate_folder_name`): a **new project** — the one way a folder is
made at the root — lays down `projects/<name>/` with a README and its topic
folders — the
storage topics `structure` and `pseudopotential`, one for each calculation
kind (`optimization`, `spectrum`, `transport`, from the kind table), and
`user`, the free-form escape hatch ([`job-contracts.md`](?doc=execution/job-contracts.md)
§ 2.5) — and a new folder at that top topic level must take one of those
names; any other folder, made or renamed, takes a `[A-Za-z0-9_-]` token. The server marks which folders of a project are topics (a listing
entry's `topic`) and which folders at the root are projects (its `project`);
deleting a project or a topic folder needs a type-the-name confirmation, and a
topic folder is not renamed from here. The tree's own folders at the root —
its pseudopotential library and its notebooks, which installation makes
([`job-contracts.md`](?doc=execution/job-contracts.md) § 2.5) — are no
project, and the sidebar offers them no menu.

## 3. Opening and saving a molecule — the one door

Loading a structure into a viewer and saving one back both go through the
server. Opening hands it only a **path** (the server reads the bytes); saving
hands over the structure as data, and the **server** writes the `.xyz` +
`.molstruct.json` pair — the browser never authors the sidecar itself. The
doors here work in terms of file *paths* and never throw — they always return
`{ ok, … }`.

**Opening — two callers, one route.** Both post to **`/api/build/load`**, where
the **server** reads the `.xyz` *and* its paired `.molstruct.json` and answers
with the whole enriched molecule — atoms, cell, the region/frozen labels, the
`customized` rows and the `info` records — in one go:

- **`projects.parser.openMolecule(viewer, path, { confirmDiscard?, restore? })`** — for a
  viewer that shows a file whole (the Spectrum tab's Inspect-structure card,
  read-only; the transport report's junction, which passes `restore: true` to
  draw it in the user order, `model/overview.md` § 2.2a). It hands the path to `viewer.data.installMolecule({ path,
  restore, enforce: true })`, which asks for the whole file — a frame set with every
  frame (`molview.md` § 9.4) — and MolView installs it, the 3D viewer painting
  it with its labels and cell. If the model already has unsaved edits it can
  pause and ask first (pass a `confirmDiscard` function) and returns `{
  ok:false, cancelled:true }` if you decline. **A load that did not land is
  said in one sentence, `projects.parser.notLoaded(path, why)`** — the file by
  its name, then why — by every loader of a structure file the person picks:
  the Molbuilder tab's Load, the Structure optimization and Spectrum tabs'
  card, the Results tab's structure view; where the 3-D viewer did not start,
  why is `projects.parser.NO_VIEWER`.
- **The Molbuilder tab's Load** — its button, or a double-click in the tree
  (`tabs.md` § 2). That tab holds one frame: the route answers frame 0 and says
  how many frames the file holds; a file of several asks **which frame**
  (`dialogs.chooseFrame`, counted from 1; Cancel loads nothing) and reads that
  one with `frame`. Then, when a structure is open, it asks whether to **add**
  the file to it or **clear** the view (Add focused), and installs what the
  route answered.

If the `.molstruct.json` is missing, the file is read as atoms and coordinates
— no cell, no labels — and the answer says so, quoting the comment line it did
not read as metadata (`structure.lone_file`, `model/structure.md` § 2.3).

**Saving — `projects.molviewFiles.save("project", stem, payload)`**, which
asks where itself:

0. It asks **where**: a folder, then a name (`chooseSavePath`, its `ext`
   the export's: `.xyz`, a picture's own). Cancel either and nothing is
   written. The name is asked without its extension, which the question
   adds — the rule below.
1. The caller has already asked MolView for the structure
   (`molview.data.exportFile()` → `{name, structure}`: one envelope, the
   range's frames and their rows inside it — data, not bytes).
2. It posts the envelope to **`/api/structure/save`**; the **server** rebuilds
   the structure and writes the `.xyz` + `.molstruct.json` pair — the server owns
   the pairing *and* the sidecar's format (it stamps the schema version and a
   real content hash).
3. On success the folder written into is announced (§ 2) — the sidebar, showing
   it, re-lists it — the gate's `notices` ride the result, and the calling page
   records where the bytes went.

Why the server writes the sidecar: a browser-written sidecar had no schema
stamp, so the *load* door rejected it — a save-then-reload trap. Letting the
server own the write closes that. If the file already exists — or its
sidecar does, alone, its geometry gone: the person's labels, asked about as
the file is (§ 4.1, a structure and its sidecar are one) — the
server answers `409 {needsOverwrite: true, replaces}` — the one answer every
write door gives (`web-api.md` § 1), `replaces` the files a yes replaces, by
the pairing rule; the door itself asks — the one confirm,
`dialogs.confirmOverwrite`, naming those files — and on a yes posts again with
`{ overwrite: true }`, on a no answers `cancelled`. The tab never sees the 409.
The upload door asks the same question the same way (§ 5).

```mermaid
flowchart TB
    U["you click a file in the tree"] --> SB["projects sidebar:<br/>lists the tree, remembers your pick"]
    SB -->|"reads the folder — GET /api/files/list"| DISK["server: projects/ on disk"]
    SB -->|"publishes your pick"| TAB["a tab that subscribed"]
    TAB -->|"on double-click: open it"| DOOR["the tab's load door<br/>(openMolecule, or the Molbuilder tab's Load)"]
    DOOR -->|"POST /api/build/load with the path"| SRV["server reads the .xyz plus its .molstruct.json"]
    SRV --> MV["molview.data — holds the molecule"]
    MV --> VIEW["the 3D viewer shows it, labels and cell included"]
```

### A worked example — click a `.xyz`, watch it open

1. You **single-click** `water.xyz`. The sidebar records it as the current
   selection and fires `onChange`; the row highlights and the tab's Load button
   lights up.
2. You **double-click** `water.xyz`. The sidebar fires `onCommit`.
3. The Molbuilder tab's commit handler — the same one its Load button calls —
   posts the path to `/api/build/load`; the server reads `water.xyz` +
   `water.molstruct.json` and answers with the enriched molecule and its frame
   count (one).
4. A structure is already open, so the tab asks whether to add `water.xyz` to
   it or clear the view; you take Add.
5. MolView installs it and the 3D viewer shows the molecule with its labels and
   cell. (Had the `.molstruct.json` been absent, the atoms would still show —
   no cell, no labels — and the status line would say so, quoting the file's
   comment line.)

### The tab-author pattern, in code

```js
const projects = await window.molbuilder.runtime.whenReady("projects");

// reflect the candidate — enable a Load button when a structure is picked:
projects.onChange((sel) => {
  loadBtn.disabled = !(sel.file && projects.isStructureFile(sel.file));
});

// act on the double-click:
projects.onCommit(async (sel) => {
  const r = await projects.parser.openMolecule(viewer, sel.file, { confirmDiscard: askDiscard });
  if (!r.ok && !r.cancelled) showError(r.error);
});
```

## 4. What the sidebar shows on screen

The sidebar's HTML is rendered by the server and addressed by id; tabs never
touch it. The parts:

- **Breadcrumb** — the folder path as clickable chips (home chip has a ⌂; the
  last chip is the current folder). Click a chip to jump there.
- **The tree** — one row per item, folders and files marked differently and
  each file showing a human-readable size; a link reads as what it points to,
  and one that points nowhere as an item with no size. Single-click a file
  to preview, double-click to commit, single-click a folder to open it. The
  selected file's row is highlighted.
- **The filter box** — type to hide non-matching files (folders always stay);
  a leading dot matches by extension (`.xyz`). It only hides rows, and the
  filter sticks as you browse.
- **The header buttons** — New project (always available), New folder, Upload and
  Download (available once you are inside a project). The first three open a
  dialog; **Download** takes the folder you are currently browsing — its name
  is in the tooltip — to another machine as `<folder>.zip`, and **asks
  first, with its size** *(user, 2026-10-20, after a download of a 200 GB
  calculation began unasked: "is there a way to add a UI warning for this
  operation")*. The door is two calls. `POST /api/files/zip_prepare` reads
  names and sizes only — nothing is read, compressed or written — and the
  page puts what it found in the one confirm (`warningModal.confirm`,
  [`ui-contract.md`](?doc=web/ui-contract.md) § 11): the archive's name, its
  file count and its size in the one spelling of a size (*49.2 GB*); what is left out and how much (below); the
  links that cannot travel, counted — a symlink whose target sits outside the
  projects tree, never dropped in silence; and the line that copies the same
  folder without a zip, `rsync -a` with the same exclusions from this
  machine's account and address — for a large folder, the better tool.
  Cancel sends nothing. **Download** opens `GET
  /api/files/download_zip?token=`, which streams the archive as it reads the
  files: each file stored, not compressed — a calculation's large files are
  binary and barely compress, and compressing costs the server minutes per
  gigabyte — so the archive's size is exact before a byte is sent and goes out
  as its length (`Content-Length`): the browser shows progress and how long,
  and a cut connection reads as a failed download, never a short zip taken for
  whole. The server writes no file of it: a cancel in the browser ends the
  server's reading at its next write. A file that is shorter when it is read
  than when it was measured ends the response the same way. While the first
  call runs the button says *Reading sizes…* and refuses further clicks.
  The archive is the folder **as it stands now — the pure execution directory**:
  left out are the workspace store (`.molbuilder_workspace`), a checkpoint
  folder's history (`.git`, `.binsnapshots`), and what no copy of a run
  folder carries, by the one answer the checkpoint asks
  (`warmfiles.never_carried`, [`checkpointing.md`](?doc=execution/checkpointing.md)
  S1): an engine's scratch a run still holds — a device run's `tsgf/` pair,
  an optical call's `.contrib.EPSIMG`
  (`jobset scratch` lists and empties them, [`job-system.md`](?doc=execution/job-system.md)
  § 5.3) — and molbuilder's temporary files, there only while a write or a
  reading runs (a TBtrans data file's reading's claim, the one writer's
  temp), each said by its kind with its files and bytes;
  every other run file, engine restart files (`.DM`, `.TSDE`, `.XV`)
  included, rides along. *(Not via
  `git archive`: a checkpoint deliberately keeps large files out of git — they
  live in `.binsnapshots` — so a git export would silently drop the heaviest
  outputs the far machine needs.)*
- **The per-row `⋯` menu** — View, Download, Rename, Move, Copy, Delete, with
  only the items that apply shown (a project or topic folder shows just its
  type-to-confirm Delete). No menu appears when nothing applies. It stands
  where its row is, and closes on a click outside it, on Escape, or on a
  scroll that moves its row — the sidebar's list, or anything around it —
  never on another pane's: the tab's content scrolling leaves the row and its
  menu where they are — a scroll elsewhere that closed it would leave a
  person's click meeting nothing.
- **Dialogs** — the modal pop-ups for naming a file, choosing a destination
  folder, picking an upload, and confirming a delete, all the app's one dialog
  component ([`ui-contract.md`](?doc=web/ui-contract.md) § 11). Only one is
  ever open; opening another closes the first. A delete is the one confirm
  (`warningModal.confirm`); a project or topic folder's delete asks for its
  name to be typed. What an action says afterwards — *Rename failed: …*, a
  refusal at the projects root — is a notification, never the browser's own
  alert.
- **The preview pop-up** — a view/edit window for **any** file. Two things
  open it: the row's **View** item, and a **double-click on the Results tab**,
  whose "use this file" action is to show the file rather than mount it
  (`results.md` § 2.1). It uses a code editor loaded on demand. Files up to **1 MB** are
  editable; larger files open **view-only** (and very large files are paged in
  as you scroll). Editing and Save use the file's on-disk timestamp so a
  concurrent change on disk is caught ("file changed on disk; reload") instead
  of being silently overwritten. This is *raw file* editing — not the structure
  Save panel (§ 3) — so a structure file and its sidecar open **view-only**,
  the read answer's `read_only` sentence beside them (§ 4.1, 2.69.10).
- **The run-history view** — for a **calculation folder**, a small round
  **status button appears beside the filter box**, colored by the folder's
  checkpoint state (gray = no history, green = saved, amber = unsaved
  changes, red = error). *Calculation folder* is not a depth: it is a folder
  that holds a `task.json` (`project-layout.md` invariant 2) or already holds
  a history, and `/api/checkpoint/state` answers both — `is_calculation` and
  `initialized` — in the one request that fills the panel. It is not a count
  of path segments: a project organised one folder deeper keeps the button,
  and loose `.xyz` files at some depth are offered no repository. Clicking it
  **swaps the file list for the checkpoint view** — status line, the
  checkpoint list, a **commit-graph viewer**, and Checkpoint-now / Tag /
  Restore — in the same space, and clicking again returns the files; the
  choice survives a reload. While the checkpoint view is showing, the filter
  input is disabled — it filters files, and a control acting on a hidden
  list would act invisibly. Outside a calculation folder the button does not
  exist. It refreshes only when asked (no polling; entering a folder reads
  the state once, which is both what decides whether the button appears and
  what makes its color honest). Its behavior is owned by
  [`execution/checkpointing.md`](?doc=execution/checkpointing.md) — `§ 5` the
  workflow, § 11 the invariants; this doc owns where it sits.
- **Layout** — a drag handle resizes the sidebar (double-click resets), a toggle
  collapses it on desktop, and on a narrow screen it becomes a drawer. The
  width is kept in this browser after it closes, the collapse and the filter
  for the session (`pagePrefs`, [`runtime.md`](?doc=web/runtime.md) § 3). While
  an operation is in flight the page's busy fence covers the whole window, the
  sidebar with it (`lib/page-busy.js`, [`ui-contract.md`](?doc=web/ui-contract.md) § 10).

### 4.1 Four rules the file operations follow, and why

**A structure file is written by the structure door, never as bytes**:
this layer's write refuses a `.xyz`, a `.pdb` or a
`.molstruct.json`, naming that door; its upload reads a structure file as an
import and writes it as a pair through the save's path — a `.pdb` as
`<stem>.xyz`, for a `.pdb` is read, never written; a sidecar is
never uploaded alone; a `.pdb` holds no sidecar, so a rename, a move, a copy
or a delete takes it alone; the preview shows such a file and edits it nowhere
([`model/structure.md`](?doc=model/structure.md) § 2.4). Saving is § 3's door;
editing is the Molbuilder tab's.

**A file is placed only where a file may be.** The projects root holds
projects, so no file is written, uploaded, moved or copied into it
(`files._below_root`). Every name a door would write — the upload, the write,
the structure save, the frame-set write, the weights write and the table's
write (`<label>.raman-stages.json`), an auto-renamed
name included —
passes one check, `files._writable`: its folder below the root and there (a
missing one is 404, the one must-exist answer, `files._existing`), its name an
upload's when the door creates the file — letters, digits, `.`, `_` and `-`,
starting with a letter or a digit; a file already there is written under its
own name — and it neither a folder nor a symlink. The fence resolves every path
it is given, a link included, and refuses one that leads out of the tree; a
name it never saw — an upload's, joined to its folder — could still be a link,
the person's, which the write's temp-and-replace would replace unseen. An
auto-renamed name is one nothing holds, a link included. **A rename, a move
and a delete act on the entry picked**: its folder fenced, its own name kept
(`projects.contain_entry`), so a link is renamed, moved or deleted as the link,
never what it points to; **a copy copies what it is given**, as `cp` does — what
a link inside the tree points to, under the link's name, a file of its own. A rename, a move or a copy keeps any name without a separator *(the
user, 2026-11-09)* — a structure's `.xyz` keeps `.xyz`, another extension
refused naming the `.xyz` to give it *(the user, 2026-11-10;
`StructureCodec.refused_name`)* — and refuses a destination anything holds — a file, a
folder, a link, a dangling one included, which a copy would follow — 409.

**A structure and its sidecar move as one.** Rename, move, copy and delete check for the
paired `.molstruct.json` and take both — rename, move and copy through one pair
operation (`files._pair_to`). If the second half fails, the first is
rolled back, so you end up where you started rather than with `bridge.xyz`
beside `water.molstruct.json` — a pairing the next load cannot find, which
loses your labels silently. If the rollback *also* fails (same directory, same
filesystem — rare), the refusal says exactly which file is where, because a
half-renamed pair is the one state a person must be told about rather than left
to discover. A destination whose sidecar already exists is refused up front
rather than overwritten. The pairing rule itself is
[`model/structure.md`](?doc=model/structure.md) § 2.4's; this is what the file
operations owe it.

**The newest navigation wins.** Opening a folder aborts the listing still in
flight, so a slow earlier response cannot paint over the folder you are looking
at now. On a local disk you would never see it; on a remote or networked
filesystem a directory read can take seconds, and without this, clicking
through three folders quickly leaves you looking at whichever listing happened
to come back last.

## 5. The full public surface (reference)

Everything below is on `window.molbuilder.projects`. The read/subscribe calls
are instant (no network); the file calls each make one server request and return
a uniform `{ ok, … }` result — they never throw.

**The files layer's result** *(the user, 2026-11-09: the layer keeps its
results)*: every file call answers `{ok: true, …the route's fields}` — `text`,
`entries`, `path` — or `{ok: false, error, …the refusal's fields}`
(`actual_mtime`, `needsOverwrite`, `replaces`), with `aborted` for a request
cancelled — `writeFile` keeps of a refusal only `error`, `actual_mtime` and
`aborted`, and `readCurrentFile` only `error`; `upload`, asked and told no, answers `{ok: false, cancelled: true}`.
The server's answer is read in one place, `projects/api.js` — the only place
the files routes are asked from — and the calls below add what is theirs: a
written file's `relPath`, and `readCurrentFile`'s `{ok, path, text}` (`null`
with nothing selected). The rule beside it is [`ui-contract.md`](?doc=web/ui-contract.md)
§ 12's: a module answers in its own documented shape.

**Where you are + following it**

| Call | What it does |
|---|---|
| `getCurrentDir()` / `getCurrentFile()` | the current folder / selected file, right now |
| `getProjectsRoot()` / `atRoot()` | your projects folder; whether you're at its top |
| `isStructureFile(path)` · `isPairedFile(path)` | whether `path` names a structure file molbuilder reads (`molstruct.GEOMETRY_SUFFIXES`), and whether it names the one a sidecar pairs with and molbuilder writes (`runfiles.PAIRED_SUFFIX`, `.xyz`; `pairedSuffix()` names it) — the server's pairing rule, which the page header states for every page (the app's template context). The one test a page asks: no page tests a suffix list of its own |
| `structureSuffixes()` · `sidecarSuffix()` · `nameWords()` | the suffixes a structure is read under (`[".xyz", ".pdb"]`), a sidecar's (`runfiles.SIDECAR_SUFFIX`), and the name rule in words (`runfiles.NAME_WORDS`, *letters, digits, _ and -*), from the same page header — every sentence that names a suffix or the name rule composes it from them: the structure card's, the sidebar's rename hint, the new-item placeholders, the history panel's name field, the Spectrum tab's frame-set hint, the Slab and Transport pickers' hints — and the two Load buttons' tooltips take the same values from the template context |
| `onChange(cb)` | selection changed — fires once on subscribe too |
| `onCommit(cb)` | a file was committed (double-clicked) — does not fire on subscribe |
| `publishCommit(dir, path)` | commit a file from code (also moves the selection). **`path` is the file's FULL path**, not its name — subscribers use it as one |
| `setShared(dir, file)` | move the selection without re-listing |
| `showPreview(path?)` | open the preview pop-up on `path`, or on the current pick when it is omitted. A tab binding this to `onCommit` **passes `sel.file`**: `setShared` publishes its payload even when the browser refuses to keep it, so the pick can be empty while the payload is right |
| `handOffSelection(route, dir, file)` | write ANOTHER tab's per-tab slots (§ 2), so "Open in Molbuilder"-style links land the target where they point |
| `navigateTo(path)` / `refresh()` | list a folder + move there / re-list the current folder |
| `whenProjectsRoot()` | the projects root's answer, once the sidebar's start has one: `{ok: true, root}`, or `{ok: false, error}` in the words the sidebar's list shows (asked after, answered at once) |

**Whoever needs the root before it is known waits for it.** The root is
known once the sidebar's start has asked the server (`GET /api/files/roots`,
once per page); until then `getProjectsRoot()` is empty. `whenProjectsRoot()`
is the one way to wait: a folder picker (`lib/tree-picker.js`, and through it
the Move/Copy destination and `chooseSavePath`'s *where*) asked in that moment
opens when the root lands — the root its tree, never an answer: no file is
placed in it (§ 4.1) and nothing is cited from it, so its row cannot be chosen; when the start cannot resolve it, the picker opens
and says why in its tree, and the notebook tab opens at the projects root
([`jupyter.md`](?doc=web/jupyter.md) § 4.0, state 3). Every page that asks
carries the sidebar, so the wait always ends.

**Taking a state — `projects.checkpoint`**

A **sub-namespace on the one door**, the way `projects.parser` is: the run-history
panel drives these from the sidebar, and a tab that must take a state before it
writes calls the same three, never posting the route itself or reaching into
the panel's DOM.

| Call | What it does |
|---|---|
| `checkpoint.status(dir)` | `{ok, initialized, clean, ...}` — does this folder have a history, and does it differ from where it stands? Read-only. *(Served by `GET /api/checkpoint/state`.)* |
| `checkpoint.init(dir, {engine})` | start a history here. Refuses with a reason a caller can show (a nested repository, a folder that declares nothing, a folder inside a calculation's folder — `checkpointing.md` **L1**) |
| `checkpoint.saveState(dir, note)` | save the folder's current state. **A note is required** — `checkpointing.md` **L3**: the note is yours, required and never generated, so nothing writes one on your behalf. Returns `{ok, changed}`; **`changed: false` is honest, not a failure** — nothing differed from the state the folder already stands at |

**What it deliberately does not expose:** restore and tag. Restoring rewinds a
folder and tagging writes in the namespace you are meant to be naming things in
yourself (`checkpointing.md` **L4**) — both are decisions a person takes at the
panel, looking at the history, not side effects of another tab's save.

**The rule these serve:** *the checkpoint is offered and never taken silently*
([`checkpointing.md § 9`](?doc=execution/checkpointing.md)). A caller asks; it
does not decide for the user.

**Reading and writing file bytes** (content-blind — any tab)

| Call | What it does |
|---|---|
| `readCurrentFile(opts)` | read the selected file |
| `listDir(path)` | list a folder for a consumer (e.g. the Results file picker) |
| `zipPrepare(dir)` | what the folder's archive would hold, its size and what it leaves out — `POST /api/files/zip_prepare`, nothing built (§ 4) |
| `writeFile(path, text\|Blob)` | write a file; the folder announced. A string → `POST /api/files/write` with `expected_mtime`, its one conflict rule (an existing file written with none answers the one 409); a Blob → the upload, `autoRename` picking `<stem>-2<ext>` for a name already there |

**Organizing files** (each announces, on success, the folders it changed — and
one it took away — § 2; the sidebar showing one re-lists it)

| Call | Server route |
|---|---|
| `createProject(name)` | `POST /api/projects/create` (lays down the topic tree) |
| `mkdir(parent, name)` | `POST /api/files/mkdir` |
| `deleteEntry(path, recursive)` | `DELETE /api/files/delete` |
| `rename(path, newName)` / `move(path, dest)` / `copy(path, dest)` | rename / move / copy |
| `upload(dir, file)` | `POST /api/files/upload` — a structure file written as a pair (§ 4.1). A name already in the folder answers `409 {needsOverwrite, replaces}`, and **the door itself asks**, as the save door does (§ 3; `dialogs.confirmOverwrite`, one question naming what a yes replaces), posting again with `overwrite` on a yes and answering `cancelled` on a no — the caller never sees the 409. The sidebar's Upload button **says where the file landed** — its path as the server wrote it, a `.pdb` imported as its `.xyz` — and what the server said of it, the gate's `notices` verbatim — all of them, the box's conditions among them, since no viewer holds an uploaded structure ([`science/validation.md`](?doc=science/validation.md) R2a) — in one notification in the tone of the most severe notice, composed by the one composer (`validationFindings.outcome`) |

**One operation at a time** is the page's busy fence, not this door's:
`pageBusy.claim(reason, cancelers)` / `release()` / `run(…)` / `say(words)` /
`isClaimed()` / `reason()` (`lib/page-busy.js`,
[`ui-contract.md`](?doc=web/ui-contract.md) § 10);
`setShared` and `navigateTo` refuse while it is claimed.

**The molecule door** — `projects.parser.openMolecule(viewer, path, {confirmDiscard})`
(§ 3). **There is no `parser.saveMolecule`** — saving is the files door below.

**The MolView files door** — `projects.molviewFiles` *(2026-08-19)*: the one
implementation of the `files` option every MolView mount hands in
(`molview.md` § 11.4) — handed with the server's reader as one bundle,
`molviewDoors`, which every page that mounts a viewer passes whole
(`molview.md` § 4). `save(destination, stem, {structure})` turns
the viewer's truth into the `.xyz` + `.molstruct.json` pair — `"download"`
through `POST /api/structure/export`, delivered as **one `<stem>.zip`**
holding the pair (a second programmatic download is what browsers
silently swallow), `"project"` through
`chooseSavePath` and `POST /api/structure/save` (the overwrite flow
included). Both `save` shapes carry the periodicity gate's verdicts in the
result — `notices`, verbatim from the server *(2026-08-20: one gate, two
doors — `/api/structure/save` runs the same `checked_periodicity` as
export, refuses the same 400, and says the same warnings; the door drops
none of it)*. `saveBinary(destination, filename, blob)` is
the picture half — a download, or an upload into a dialog-chosen folder —
and the `path` it reports is built from **the server's answer**, because
`auto_rename` may have written `<stem>-2<ext>` and confirming the name we
merely asked for would name a file that does not exist.
MolView holds no file route; this door is where its exports become files.

**A file handed to the person — `projects.download(filename, blob)`**
*(2026-10-22)*: the one browser download of bytes a page holds — the four
lines of DOM that make one, in this module because where files may go is its
knowledge. `molviewFiles` hands its exports over through it, the spectra
viewer its modes' CSV, and each chart's own Export its picture
([`results.md`](?doc=web/results.md) § 1.2).

**An export a server composes — `projects.downloadExport(url, body,
{ownSaid})`** *(2026-10-26)*: a route answering the file itself — asked with
GET, or POSTed `body` where one is given (a chart's drawn data, `POST
/api/export/chart`, [`results.md`](?doc=web/results.md) § 1.2) — named in its
Content-Disposition, handed to the person under that name through
`projects.download` — resolves `{ok: true, said}`, `said` what the server
says beside the file, the notes of its `X-Molbuilder-Said` joined by `; `
where the caller shows them itself (`ownSaid`, the Export bar), else `""`,
the notes shown in the page's notifications
([`model/datafiles.md`](?doc=model/datafiles.md) § 5a;
[`ui-contract.md`](?doc=web/ui-contract.md) § 12); or `{ok: false, error,
said}` with the route's own refusal, the HTTP status where it said none, or
why the request failed. A file the route did not name is refused, never
named by the page. **The one Export bar — `projects.exportBar(path,
{asks})`** asks it, drawn from the calculation's offer for `path` (`GET
/api/export/offer`, [`model/datafiles.md`](?doc=model/datafiles.md) § 5a):
*Export every result as it stands:* — a button for each form, in the words
it is served with, and beside its form's a button for each flag its kind
declares (a transport calculation's *NetCDF with DOS per orbital*); the
server's sentences beside them — what the export holds without — or its
refusal, every button disabled while one runs; and *How to read these in
Python*, the kind's document. `asks()` — the values the page shows that the
export takes (`ctx.exportAsks`, [`presenters.md`](?doc=web/presenters.md)
§ 2) — is read as a button is pressed, only the offer's numbers sent; `at()` — the selection on screen,
handed over by a controller that keeps one bar across its calculation's
selections — is read so too, `path` where none is handed. Resolves the bar; a line saying why
where the offer did not read — never taken for none; or `null` where the
path lies in no calculation or its calculation exports nothing. The bar
names its calculation (`data-calculation`, the offer's), so a page keeps one
bar across the selections in it.

**The unified save-where question — `projects.chooseSavePath(opts)`**
*(2026-08-19, user)*: the move-to dialog composed with the name dialog, from
the project root, on any tab — `{title?, nameTitle?, initial?, hint?, ext?}`
→ `"<dir>/<name>"` or `null` on cancel; its *where* is the folder picker, so
asked before the page knows the root it waits for it (above). **The
extension is added, never asked**: with `ext` the name is asked without it,
the dialog says *The extension is added for you.*, and it is added once — a
name typed with it, in any case, is taken as typed: `x.xyz` is saved as `x.xyz`, never `x.xyz.xyz`. One rule
in the question, so every door that asks it names a file the same way: the
MolView exports, and the spectrum viewer's *Write frame set…*
([`spectra.md`](?doc=web/spectra.md) § 4.3) *(the user, 2026-10-27: "make the
name box take the name only")*. **One door for every flow that deposits
artifacts under the root**: the MolView exports ride it today. The
transport calculation does not ask it: its citation composes at `prep`, and
its describe door writes on the server
([`engines/transport.md`](?doc=engines/transport.md) § 3.8.2a).

*(Whole-file **download** is not a method here — it is a direct browser download
from the row's `⋯` menu.)*

## 6. What is shipped, and what is planned

Everything described above is shipped. A few things named in the old design
reference are **not built yet** — don't rely on them: a cross-tab "storage"
listener that would sync two open tabs, a durable (across-reload) lock, upload/
download progress UX, per-operation timeouts, and the proposed list niceties
(per-file modified-time column, a sort control, and opening a `.md` straight
into the Documents tab). These are tracked as known gaps.

## 7. Test map

- `test_sidebar_e2e.py` — in the browser: each tab back to its own folder and file
  (§ 2), a project deleted only once its name is typed, the create bar's
  project, folder and upload, and a row's `⋯` menu closed by a scroll that
  moves its row and by no other (§ 4).
- `test_projects_public_surface_js.py` — what the public calls do, fed the real
  files routes: a change that landed announces the folders it changed, a
  refused one announces nothing, a commit names the whole path and moves the
  selection, a pick refused while the page is busy is neither kept nor told,
  each page keeps its own pick and a hand-off lands in the target page's,
  a read and a write answer the uniform result, a subscription taken twice is
  refused by name, and the root asked for before the start has answered is
  answered once it does, and asked after, at once — with the words the start
  gives when it cannot resolve it (§ 5). That the sidebar gives its words and
  the picker shows them is not tested: the server fails the root only on an
  error a test cannot make without breaking the page.
- `test_molbuilder_e2e.py` — a folder picker clicked open while the root is
  still on its way opens once it lands (§ 5; the slab panel's *From a bulk
  run…*).
- `test_projects_render_sidebar_js.py` — the sidebar render + wiring.
- `test_run_history_graph_e2e.py` — in the browser: a calculation with two saved
  states, the history panel opened from the sidebar and switched to Graph, draws
  one dot per state, named by its short id, with no page error (§ 4) — the
  vendored graph library loaded by the one loader
  ([`runtime.md`](?doc=web/runtime.md) § 3), its colours the palette's
  ([`ui-contract.md`](?doc=web/ui-contract.md) § 2). A guard.
- `test_projects_api_envelope_js.py` — the uniform `{ ok, … }` result shape.
- `test_web_files.py` — the `/api/files/*` server routes.
- The parser doors are covered by the structure load/save tests
  (`/api/build/load` + `/api/structure/save`).
