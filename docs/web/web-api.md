# Web API — the server routes the browser calls

**Role:** contract
**Domain:** web
**Companions:** the module docs own their own routes' consumer-side detail —
[`web/molview.md`](?doc=web/molview.md) (`/api/build/load`, `/api/modify/*`),
[`web/projects.md`](?doc=web/projects.md) (`/api/files/*`),
[`web/workspace.md`](?doc=web/workspace.md) (`/api/workspace-storage/*`),
[`web/form-schema.md`](?doc=web/form-schema.md) (`/api/build/schema/*`). This doc is
the **shared contract** those routes obey and the one **complete catalogue**.

The molbuilder web app is a single server process that serves the tab pages and
a set of `/api/*` JSON routes the browser modules call. This doc has three
jobs: the **conventions** every route obeys (§ 1), what may run inside a
request (§ 1a), the **security posture** they are served under (§ 2) and the
**path fence** every route taking a path passes (§ 2.1); the **complete route
catalogue** (§ 3–4, each route under the chapter that owns it); and the **full
request / response shapes** for the routes that have no module-doc home, and
for the long answers the catalogue's rows point to (§ 5; the spectrum load § 5a, Task
setup's routes § 5b, the trajectory load § 5c, the transport describe routes § 5d).
It closes with a
worked round-trip (§ 6). It is written for a developer of the pages or the
server; what a person sees of each answer is the owning chapter's.

## 1. The response envelope

Every JSON route returns a top-level `ok`:

- **Success** — `{ "ok": true, …payload }`, HTTP 200.
- **Failure** — `{ "ok": false, "error": "<a human message>" }`, a non-200
  status — or 200 for an advisory, a valid question answered no (§ 1,
  *Status codes*).

There is exactly one error builder and one structure-success builder, both in
`blueprints/_shared.py`:

- `err(msg, code=400, **fields)` → `{ "ok": false, "error": msg, …fields }` at
  the given status — every failure answer a route gives is built by it. An
  exception no route catches and no handler names (an I/O error mid-read, a
  bug) leaves as Flask's own HTML 500, which the page's reader says it could not
  read ([`web/ui-contract.md`](?doc=web/ui-contract.md) § 12). The sentence is the
  refusal; `fields` are what a page acts on beside it — `findings` (rows
  beside the fields that caused them), `issues`, `notes`, `needsOverwrite`
  and `replaces` (the overwrite question,
  [`web/projects.md`](?doc=web/projects.md) § 3), `actual_mtime` (an edit another
  writer overtook), `kind`, `login_url`, a channel probe's `reached` and
  `status`, a file's `size` past the cap.
- `ok_structure_response(struct, extra)` → the success envelope for any route
  that returns a molecule (`/api/build/load`, `/api/build/molecule`, all
  `/api/modify/*`). **It validates what it is about to send** — being the only
  way out, it is the one place that can be done once, and what the check finds
  — the structure's own findings, `validation.structure_findings`, as
  `molbuilder validate` says them — arrives in `notices`
  ([`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) § 8.1 seam 2).

**Every answer may carry what the server read, in `X-Molbuilder-Said`** — a
JSON list of sentences (`json.dumps`), set by the app for every route
(`web/app.py`) wherever a reader said a note while answering: a file of
another version, a key not read, a value read in today's meaning
([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b,
*For developers*). A note names its file by its path from the projects tree
down (`P/optimization/H2/job-set.json: …`, § 6.1b there, *Whose file a note
is*). The one reader of an answer, `lib/server.js`,
puts the list on the answer as `said` and shows the notes in the page's
notifications — when, and which, is [`web/ui-contract.md`](?doc=web/ui-contract.md)
§ 12's.

**The structure answer — one shape, the structure sent once** *(the
user, 2026-11-10: "one shape, sent once")*. Every answer that carries a
molecule — the load, the builds, every edit and the cell door — is built by
`structure_answer()`:

```json
{ "ok": true,
  "structure": { "…the structure's own dict, to_dict (model/structure.md § 2.1):
                  title, elements, positions — or frames for a frame set — the
                  identity columns, metadata (labels, box, channels, customized,
                  order record) and info…" },
  "resolved_box": { "resolved_cell": [[…]], "box_corner": […],
                    "resolved_vacuum": […], "outside": [ { "severity": "warn",
                    "message": "…", "where": "cell.atoms_outside" } ] },
  "atom_order_said": null,
  "box_fields": [ "cell", "engine_offset", "offset_by", "axis_kind", "vacuum" ],
  "labels": [ { "name": "L-electrode", "description": "…what it is for…" },
              { "name": "frozen_atoms", "description": "…what it does…", "held": true } ],
  "contact_distances": [ { "metal": "Au", "anchor": "S", "d": 2.4 } ],
  "notices": [ { "severity": "info|warn", "message": "…", "where": "cell.vacuum_defaulted",
                 "about": "cell", "condition": true } ],
  "…": "a fact of the call no structure holds: n_frames (the load), backend_used (a build)" }
```

`structure` is the one copy; beside it is only what the server works out
about it that the dict cannot carry (`Structure.to_wire`): the box as it will
be used, `resolved_box` — with `outside`, the box's own findings that atoms
lie outside the cell or past a face, `[]` when every atom is inside
(`cell.outside_said`): a standing fact of this structure, where a notice is
one exchange's and lasts as [`web/molview.md`](?doc=web/molview.md) § 6.8's lifetime rule says — the
order the atoms are in, in words, `atom_order_said`, and the keys of its
metadata that make its box, `box_fields` (`_BOX_FIELDS`), which MolView composes
the box from and writes it back under. Nothing about the structure is said twice: no per-atom
rows, box block, channels or identity columns beside it, and no file text, PDB
copy or format name — a copy beside the structure is a second source of it.
MolView reads the structure in one place (`lib/molview/model-jobs.js`,
[`web/molview.md`](?doc=web/molview.md) § 6.2). `notices` carry what the server
says of it (below).

`labels` are the labels a calculation kind reads on a structure's atoms, each
with what it is for, read from the kind table (`kind_table.labels`,
[`execution/architecture.md`](?doc=execution/architecture.md) § 3.3), then the
held labels, each with what it does and `held: true`, read from the structure
model (`structure._HELD_LABELS`) — the label palette MolView offers beside its
own `interface` ([`web/molview.md`](?doc=web/molview.md) § 6.6), served with every structure so no
page spells them. `contact_distances` are the measured metal-to-anchor contact
distances, `{metal, anchor, d}` with `d` in Å, read once from the package's
table (`modify.contact_distances`, `data/contact_distance.json`) — the
reference a two-atom measurement in MolView is read against
([`web/molview.md`](?doc=web/molview.md) § 11.6).

`notices` and `issues` are different channels and do not overlap. A
**notice** is what the server says of the structure in this answer: a
*condition* — the box's (`cell.check`) or the geometry's advice — marked
`condition: true`, or a *receipt* — what an edit, a merge (`append.merge`) or a
read (`structure.lone_file`) did; absent when there is nothing to say; shown
while editing, never blocking
([`science/overview.md`](?doc=science/overview.md) § 3); both kinds and how
long each lasts are [`web/molview.md`](?doc=web/molview.md) § 6.8. An **issue**
is a settings check's finding about a calculation you are about to run — what
the settings check answers and the parameter tab's findings panel lists — with
a `where` naming the field to fix; a structure answer carries none.

**A notice says what it is about** (`about`): `about: "cell"` is drawn beside
the cell rows, anything else above the viewer's tabs — the rule is
[`web/molview.md`](?doc=web/molview.md) § 6.8, *Where they are shown*.

**Whether a bad box REFUSES or merely reports depends on what the request is
for**, and that rule lives in one place:
[`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) § 8.2. Short version: a door that emits
something you would run refuses (400); a door that loads or modifies reports and
carries on, so the user can see the problem and fix it.

The inverse, rebuilding a `Structure` from a request body, is
`struct_from_body()`; metadata arrays are honored only when their length
matches the atom count.

### The request envelope — one shape at every door that carries a structure

**Every door that takes a structure now takes the envelope**, and the browser
writes no coordinate document to reach any of them ([`web/molview.md`](?doc=web/molview.md) § 11.7). One
door takes something else besides, `/api/build/load`: a path or a file's text
to read — and, on its one other branch, a structure a tab or a saved state puts
back, in the envelope (its row below).

| door | how the structure is sent |
|---|---|
| `/api/modify/*` | `{structure: <envelope>, …the op's own arguments, and the selection under its own key}` |
| `/api/structure/periodicity` | `{structure: <envelope>, op, payload}` |
| `/api/structure/save` | `{structure: <envelope>, path, overwrite}` — a frame set's frames and rows inside the envelope ([`model/structure.md`](?doc=model/structure.md) § 2.2e) *(2026-10-14 — [`model/atom-index.md`](?doc=model/atom-index.md) § 4.2, I1: a remapped structure — one a viewer held in an engine's order — is restored through `Structure.restored()` before it is written, and the answer says so, `structure.restored`, info, naming the order in its words; the codec refuses to write a remapped one for a person, so none can be)* |
| `/api/structure/export` | `{structure: <envelope>, name?}` — the same *(2026-10-14: restored before it is written, and said, as the save is — I1)* |
| `/api/build/preflight` · `/api/task-setup/handover` | `{structure: <envelope>, engine, params, calculation}`, and `dest` — the folder a hand-over is written into, whose pseudopotentials count, which the live check asks of too ([`web/handover-procedure.md`](?doc=web/handover-procedure.md) § 2.2). No path to a structure travels: the envelope is the structure checked and written ([`science/validation.md`](?doc=science/validation.md) § 4.1, F2) |
| `/api/build/load` | `{path}`, `{text, filename}` or `{structure}` — three branches, the first two **not the envelope**; each branch, the frame it answers and what it says: *The load, branch by branch*, below the table |
| `/api/structure/row` | `{structure: <envelope>, name, value, unit?, note?, frame?}` — the structure on screen and the named value Apply makes, written there through `Structure.set_customized` ([`web/molview.md`](?doc=web/molview.md) § 9.3) |
| a state a viewer saves — a point or the draft ([`web/molview.md`](?doc=web/molview.md) § 11.2) | the envelope, as an edit sends it, kept by the workspace as bytes it reads none of ([`web/workspace.md`](?doc=web/workspace.md) § 5), and put back through `/api/build/load`'s `{structure}` branch, answered whole — so a saved state is read by the structure's one reader, and what the server owns about a structure comes back as it answers today |
| `/api/selection/eval` | `{structure: <envelope>, rule}` — the structure the viewer holds, at the frame on screen, as every edit sends it ([`web/molview.md`](?doc=web/molview.md) § 9.5), so a rule is evaluated against every column the structure carries — its labels, residue names, atom names and chains — with no record of the filter's own |

**The load, branch by branch** — `/api/build/load`:

- **`{path}` and `{text, filename}` are not the envelope** — nothing is being sent back, something is being *parsed*, and the text carries atoms only: no labels, no cell, no `info` rides beside it, because nothing sends them. A `path` load reads all three off disk.
- **What it says of the file.** A lone file — no `.molstruct.json` beside it — is atoms and coordinates, and the answer says so (`structure.lone_file`, `info`, about `structure`, quoting the comment line it did not read as metadata; [`model/structure.md`](?doc=model/structure.md) § 2.3); an XYZ text is one too: the same notice, in the same sentence, named by its `filename`. A pair whose atoms or cell changed after its sidecar was written opens, and the answer says so (`structure.geometry_changed`, `warn`, naming the file; [`model/structure-molstruct.md`](?doc=model/structure-molstruct.md) § 3) — saving it from the Molbuilder tab writes the pair anew.
- **Which frame** ([`model/structure.md`](?doc=model/structure.md) § 2.3): `frame: i` answers that frame alone; `frames: true` the whole set, inside the envelope (`frames` in place of `positions`, each frame's rows in `metadata.customized.frames`); neither, frame 0 — as `StructureCodec.load`. Every answer carries `n_frames`, the count the file holds, so a tab can ask which frame ([`web/tabs.md`](?doc=web/tabs.md) § 2) and a viewer can ask for the set ([`web/molview.md`](?doc=web/molview.md) § 9.4).
- **`{structure: <envelope>}` puts a structure back**: a tab putting back the structure it was showing before the page was left, which is not a parse — `exportFile`'s exact inverse, through the one entrance so the same checks run, and answered whole (a frame set with every frame; no frame is chosen). The envelope is answered as given.
- **The atom order** ([`model/atom-index.md`](?doc=model/atom-index.md) § 4.2, I8 and I9). The route answers a file **as it is** — a remapped pair, or an engine's own structure file in a reordered run, with its order record attached, so a viewer shows the engine's order marked. **`restore: true`** — asked by an editor's open (the Molbuilder tab's load and append) and by the transport report's drawing — answers it restored through `Structure.restored()`, with a `structure.restored` notice (info) naming the order in its words. Every answer states the order its structure is in, `atom_order_said` — *in the engine's order (held atoms first)*, or `null` in the user order — which a viewer marks itself with ([`web/molview.md`](?doc=web/molview.md) § 6.2). The `{text, filename}` branch reads a lone file, which carries no order record. An engine's own file of a run whose deck predates the record is answered with `structure.order_unstated`, warn, and refused with `restore: true`, the editor holding only the user order (I9).

> The `{text, filename}` branch of `/api/build/load` serves the component
> demo's sample XYZ alone; every tab sends a path or `{structure}`, so the
> sidecar beside a file is never skipped.

> `struct_from_body` refuses a body with no `structure` key, by name; there is
> no second shape. A key beside it is the call's own argument, never a second
> copy of the structure.

> **The rule.** **A structure crosses in one envelope, in both directions, at every
> door — and the server is the only thing that turns it into a file.** The browser
> sends what it holds; it never sends a document it wrote. A state a viewer saves
> is a crossing too: it is kept as the envelope and comes back through the load
> door, never as the browser's own copy.

**The envelope is the structure's own canonical dict** — `Structure.to_dict()`,
whose inverse is `Structure.from_dict()`:

```json
{
  "structure": {
    "title": "",
    "elements":  ["C", "O"],
    "positions": [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]],
    "atom_names": [], "residue_ids": [], "residue_names": [], "chain_ids": [],
    "metadata": { "regions": {"L-electrode": [0], "frozen_atoms": [1]},
                  "cell": null, "engine_offset": null, "offset_by": null,
                  "axis_kind": ["isolated","isolated","isolated"],
                  "vacuum": [0.0, 0.0, 0.0], "annotations": {} }
  },
  "…": "the call's own arguments — indices, anchors, op, path, …"
}
```

**That it is not a new shape is the whole point.** `to_dict` is the ONE
serialiser the persistence, sidecar and CLI layers already round-trip through,
and its own rule is that **nobody outside the class assembles or picks apart a
structure dict** — every hand-rolled repack is where a field goes missing, and
a field has already gone missing that way once. A wire shape invented beside it would need a web-
layer edit every time the structure gains a field, and would silently omit it
until someone noticed.

So a field added to the structure appears on the wire for free, and the
serialiser is the same one the file on disk goes through.

| part | what it is |
|---|---|
| `elements` + `positions` | the atoms as **numbers**, never text |
| the identity columns | per-atom facts a coordinate file cannot hold — full-length or `[]` |
| `metadata` | the block the codec owns: regions (the held labels among them), the box fields, annotation channels, the named values (`customized`) and the order record |

No structure answer carries a document: the export door answers named files
(`files: [{name, text}]`). A caller sends the envelope (`elements`,
`positions`, `metadata`) back, never a document, so nothing needs the text
until somebody asks for a file. Putting it on every response would pay a full serialisation and a content hash
per load and per edit to carry something no request will ever contain.

A request that does contain a `document` is a request from something that wrote a
file it should not have; the reader ignores it.

A **metadata column is sent only when every atom has one**, otherwise `[]` —
never a list with holes. The server takes `[]` as "absent" and applies its own
default; a list containing `null` poisons comparisons like `max(residue_ids)`,
which is a bug this project has already shipped once.

**Responses** are the same envelope plus what the server works out about it
and whatever the call has to say — the structure answer above.

**Each door, its request and its answer.**

| door | request | response |
|---|---|---|
| `load` | `{path}` **or** `{text, filename}` — the component demo's sample — **or** `{structure}`, a structure put back; `frame` / `frames` say which frame a path or a text answers with (§ 1's `/api/build/load` row) | the envelope, `n_frames`, and `notices` (a lone file's `structure.lone_file`, a changed geometry's `structure.geometry_changed`) |
| `modify/<op>` | the envelope + the op's arguments | the envelope |
| `periodicity/<op>` | the envelope + `op`, `payload` | the envelope |
| `save` | the envelope + `path`, `overwrite` — a frame set's frames and rows inside the envelope | `{ok, path, notices}` |
| `export` | the envelope + `name?` (the stem) — the range's frames and rows inside the envelope | `{ok, files: [{name, text}], frames, notices}` — `frames` the count the files hold; the same generator the save uses, **named** |
| `selection/eval` | the envelope + `rule` | `{selected_indices, count, n_atoms_total}` |

**The export door answers named files**, `files: [{name, text}]` — each the
file as it would exist on disk, under the name it would exist as. The caller
sends the stem — `wire_frame40-120`, no extension — and the server completes the
names from the format `StructureCodec.pair` decided; the geometry comes back
under `.xyz`, plain XYZ, a block per frame. Why:
[`web/molview.md`](?doc=web/molview.md) § 11.7; the pairing rule,
[`model/structure.md`](?doc=model/structure.md) § 2.4.

### What the envelope must be able to carry

A protocol is judged by what it can express without being amended. These are the
cases the current designs need, and the answer for each is part of the contract:

| Case | How the envelope carries it |
|---|---|
| **a new kind of per-atom fact** | added to the **structure**, in the one place its codec lives (`to_dict` + the two metadata methods) — and it is then on the wire, in the sidecar and through every edit, with no door touched. What the envelope does *not* do is carry a field the structure does not model: `apply_metadata_dict` checks against the structure's metadata fields ([`model/structure.md`](?doc=model/structure.md) § 2.2) and **REFUSES** an unrecognised key, naming it: a fact worth surviving a round trip is a fact worth the structure knowing about. |
| **part of a structure** — a partial translate or rotate | **not a different shape**: the whole structure is sent and answered; the atoms to move are the op's own argument, under the key [`web/molview.md`](?doc=web/molview.md) § 11.1 names. `source_index` is a key the reader tolerates and reads nothing from (`Structure.from_wire`, `_WIRE_ONLY_KEYS`) |
| **one frame, or many** | ONE KEY OR THE OTHER, as `Structure.to_dict` writes it ([`model/structure.md`](?doc=model/structure.md) § 2.1, § 2.2e): `positions` for one frame, `frames` for a frame set, each frame's rows in `metadata.customized.frames`, never a `frames` list beside it. Which frame a load answers is the `/api/build/load` row above; what an export carries is [`web/molview.md`](?doc=web/molview.md) § 11.7. A run's own trajectory is the one thing that arrives outside the envelope: the tab parses its frames from the run's file (`/api/watch/*`) |
| **where a structure lives** | **not in the envelope.** A path is an argument to the call — `save` takes one, `load` takes one — because the envelope describes a *structure*, never a location. A structure that carries its own path is one that can be saved to the wrong place by being copied |
| **what the server wants to say** | `notices` beside `ok` — `{severity, message, where, stage?, about, condition?}` rows (the finding's own wire object, `Issue.to_json`, its subject and its kind) the door produces about the structure it is answering with: a box that no longer contains its atoms, a vacuum a typed cell has made inert (the full set is [`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) § 6.1a, table B). `where` is the stable finding id; `about` is the subject that decides where it is shown; `condition: true` marks a condition of the structure — a row the structure check gave, as [`web/molview.md`](?doc=web/molview.md) § 6.8 defines it — set where the answer is composed, and on no other row. Nothing is corrected, so a notice never reports a repair. They belong to the *call*, not to the structure, so they never ride inside it |

### A file is versioned; the wire is not

The two are not the same problem.

**A `.molstruct.json` sidecar is a FILE.** It outlives the program that wrote
it, which is why it is versioned and read key by key: a key it does not know is
said and not read when the file is read, and refused to an acting verb — never
dropped unsaid, which is how the held atoms once vanished from a real run
([`model/structure-molstruct.md`](?doc=model/structure-molstruct.md) § 2;
[`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b).

**The wire is not a file.** Client and server ship together, so the envelope
is deliberately unversioned. An unrecognised key in the envelope is refused, a
400 that names it (`Structure.from_wire`; `/api/spectra/frameset` refuses one
in its body likewise): our own client disagreeing with our own server *in the
same build* is a defect, shown at once rather than a fact dropped. A version
number on the wire would give a false sense that mismatches are handled: the
one case where client and server differ, a browser tab loaded before a deploy,
runs the old page and is reloaded.

**The envelope reader names what it knows.** `document` and `source_index`
(the caller's own bookkeeping) are both among the keys it knows
(`Structure.from_wire`: the dict's own, `_DICT_KEYS`, and the wire's,
`_WIRE_ONLY_KEYS`), so they pass, and the structure reads neither.

> Two sources for one structure cannot be ranked: *the envelope stated
> nothing* and *the envelope stated something different* are one input to any
> precedence rule, so a structure crosses once.

### The client mirror

The browser reads every answer through one reader, `ask` in `lib/server.js`:
a refusal, an error page, no answer at all, a cancel and a person signed out
each come back as `{ ok: false, error }` with what it was —
[`web/ui-contract.md`](?doc=web/ui-contract.md) § 12 is its table. So both ends of
every call speak the one envelope.

### Status codes

**Four buckets, and `ok:false` is not the same as an HTTP error.**

| what happened | HTTP | `ok` |
|---|---|---|
| **it worked** | 2xx (200 in practice) | `true` |
| **advisory** — the request was well-formed and the *validator* refused it | **200** | `false` |
| **protocol** — the body was bad, the path escaped, the file was not there | 4xx | `false` |
| **server fault** — an I/O error, an engine that fell over, a bug | 5xx | `false` |

The advisory row is the one worth stating out loud. A deck that fails
validation is a **successful answer to a valid question** — the caller asked
*"is this all right?"* and got a complete reply saying no, with the findings
in it. Returning 4xx there tells the browser's transport layer that the
*request* was wrong, and a client that retries on 4xx, or a proxy that
swallows the body, then loses the very list the user needed to read.

**A failure states its status; a success does not have to.** Flask answers
**200 when a view returns a bare body**, which is the right answer for
`ok:true` — so those returns are written plainly. An
`ok:false` return never relies on that default: forgetting `, 500` would ship
an HTTP 200 carrying a server fault, silently, and read as correct. Nothing
in the value distinguishes a deliberate advisory 200 from a forgotten one;
the only difference is whether the author wrote it, so the author always
writes it.

**What the blueprints hold.** A return that states its status gives it as a
literal, or passes it as a value — `err(msg, code)`'s default of 400, or a
path error's own `status`. The advisory bucket is **four sites**: the notify channel probe,
twice — *"could not reach it"* is news about somewhere else, and a 5xx there
would claim this server broke — the Build route's missing tool or
PubChem out of reach (`POST /api/build/molecule`), the person's install or
somewhere else, not this server's fault, and the checkpoint routes' one helper, `_advisory`, for the refusals a
person resolves (§ 5). The other literal `200`s are no advisory: the probe's
success, and a transport citation that cannot be cited, which answers
`ok: true` with the refusal as its `summary`
(`GET /api/transport/describe_attempt`).

| Status | Meaning |
|---|---|
| 400 | bad body / validation / parse failure (the default of `err()`) — **including a path escaping the allowed roots**: the picker roots are an addressable-space boundary, not a permission model, so a path outside them is a malformed request rather than a forbidden one |
| 403 | forbidden — the caller is known and may not do this (an admin gate; the gate on running code here, the notebook's and the Jobs tab's; a sign-in declined); and a file route the filesystem refused, *permission denied* |
| 404 | no such file / directory / route — one answer for every route that needs a path to be there (`files._existing`): a path not there is 404, *path does not exist*; one of the wrong kind 400, *path is not a directory* / *is not a regular file*; the docs reader answers a page not there 400, *not a docs .md file* |
| 409 | conflict — among them a rename/move/copy/mkdir whose destination exists, a link there included; a write or a structure save whose file exists — one answer, `{needsOverwrite: true, replaces, error}`, `replaces` the files a yes replaces — a structure save's pair, by the pairing rule; a write's, its one file; the structure save door asks about it and sends again with `overwrite` ([`web/projects.md`](?doc=web/projects.md) § 3), a write's caller says it; an upload whose name is already in the folder — refused, `{error}`, no yes offered ([`web/projects.md`](?doc=web/projects.md) § 4.1); a checkpoint route that needs a history, asked of a folder without one (§ 5); and a transport describe whose folder already holds a calculation, or lies inside or holds one (`describe.refuse_described`) — the hand-over answers that refusal 400 |
| 413 | payload too large — over the 50 MB global upload cap, named in the answer (`units.size_words`); and `/api/files/read` of a file past its `max_bytes`, the file's `size` beside |
| 500 | internal / I/O fault, a reader's crash |
| 502 | the notebook passed through to Jupyter, when no notebook answers on this machine (§ 5) |

**Some refusals are answered once, by the app, for every route**
(`web/app.py`'s error handlers) — a route that forgets inherits the right
answer instead of an HTML 500:

| raised anywhere a route reaches | answered |
|---|---|
| **a file molbuilder keeps that its reader cannot read** — another schema, one below its version floor, what an acting verb needs and the file does not hold ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b), or a content: a description, a plan, a composition record, a data file, a run's deck whose molbuilder block does not read, a checkpoint archive or a state's record of one that does not verify — each reader's refusal of a file carrying one mark, `persist.FileRefused` ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1) | **400**, `{ok: false, error}`, the reader's words: what it found, what this molbuilder reads, the way on |
| a cell the periodicity gate refuses (`PeriodicityRefused`) | 400, the gate's sentence |
| a path outside the file picker's fence, or a file route's refusal (`files._PickerError`) | its own status, its words |
| an upload past the cap | 413, the cap named |

**A route with a catch-all of its own** lets a file it cannot read leave as that
400, never a 500 and never a Python class name before the words, re-raising
it before its own answers: the bench summary (`GET /api/bench/summary`) and
the checkpoint routes (§ 5). Task setup's prep (`POST /api/task-setup/prep`)
has none: its process's answer is read back by `entry_process.run_entry_apart`,
which raises the file's refusal for this edge to answer
([`web/task-setup.md`](?doc=web/task-setup.md) § 11.2).
The This machine tab's reports (`GET /api/notify/reports`) and a channel's
Test (`POST /api/notify/channels/<name>/test`) keep no catch around the
report cards' layout they read: the person's `report-cards.json` that does
not read leaves them as that 400, with its way on
([`configuration.md`](?doc=configuration.md) § 3.1). A door that reads opens
a calculation whose template, job request or plan does not read, that record
left out and its words said; a door that needs it refuses with those words
and the way on ([`execution/job-contracts.md`](?doc=execution/job-contracts.md)
§ 6.1b, *Reading*).

### The non-JSON routes

Most routes speak the envelope, but a few do not — call these out so nothing
assumes `{ ok, … }`: the **tab pages** (`/`, `/molbuilder`, …) and the
component demo **`/molview-demo`**, the HTML **`/partials/*`** fragments,
**`/api/files/download`** (a raw byte stream) and **`/api/files/download_zip`**
(a zip stream), **`/api/export`** and **`/api/export/chart`** (each one
attachment), **`/api/docs/img/…`** (a document's picture), **`/jupyter/…`**
(JupyterLab's own answers, passed through), and **`/vendor/plotly.min.js`**.

## 1a. What may run inside a request — the three-second rule

**Anything that can take more than three seconds runs as a job, and the page
shows progress** *(user ruling, 2026-09-03)*. A request thread is a seat in a
waiting room: while it is occupied the person who opened it is looking at a
spinner, and — for some work — so is everybody else.

**Two different costs, and they are not the same problem.** Measured on this
tree, 2026-09-03:

| work | time | what it costs |
|---|---|---|
| an RDKit embed (a C₆₀ alkane from SMILES) | **4.5 s** | one thread. RDKit releases the GIL, so other requests run at 99% of full speed |
| a SIESTA `.out` parse, 25 MB | **4.7 s** | **every other request drops to ~8% speed** for the whole time — it is pure Python and holds the GIL |
| the same parse, 51 MB | 9.6 s | the same, for twice as long |

**Nobody has ever hit this** *(user, 2026-09-03)*, and the numbers are here so
that stays the answer rather than being re-derived: this is a small-lab server,
concurrent heavy requests are not a thing it sees. The rule is what to do IF
the case arises — not a defect waiting for a fix.

**The rule that follows has two halves:**

1. **Over three seconds → not in a request.** Whatever it costs others, it has
   already cost the person waiting. It runs as a job and the page shows
   progress rather than a spinner that cannot say how far along it is.
   **Decided otherwise, for one reason:** an entry a page asks to act runs in
   a process of its own and stays in the request, a few seconds a click —
   Task setup's Preview and Prep, 3–5 s a click, the seconds counted on the
   cover *(the user, 2026-12-05)*, and the Jobs tab's plan and Send *(the
   person, 2026-12-28: "separate process like prep")*. The way, and why, are
   [`web/task-setup.md`](?doc=web/task-setup.md) § 11.2's.
2. **Pure-Python heavy work is off the request thread even under three
   seconds**, because the cost is not its own: it holds the GIL, so it is
   *everyone's* three seconds. The remedy is a **subprocess**, not a thread —
   a thread would hold the same lock. This is the shape the GPU readings
   already take: every driver read is a timed subprocess behind a cache, after
   a frozen child holding `/dev/nvidia*` froze the page widget
   ([`web/results.md`](?doc=web/results.md) § 6.3).

**A timeout is a failure of the inquiry, never of the system** — the same rule
the GPU reads follow. A job that overruns says so and the page stays usable.

---

## 2. Security posture

Set on every response by an `after_request` hook (`app.py`), each header with
`setdefault`, so a route's own header wins:

- **Content-Security-Policy** — `default-src 'self'; script-src 'self';
  style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self';
  font-src 'self'; object-src 'none'; frame-ancestors 'self'; base-uri 'self';
  form-action 'self'`. There is **no `script-src 'unsafe-inline'`** — no inline JavaScript
  anywhere (a hard rule the whole frontend obeys, held by a test,
  `tests/test_security_headers.py`). Inline `style=` is allowed
  (3Dmol and some inspectors need it); `img-src data:` is for Plotly, and
  `blob:` for the image Plotly makes in the page's memory to draw a chart's
  PNG ([`web/results.md`](?doc=web/results.md) § 1.2) — an image the page itself made, nothing from
  elsewhere *(the user, 2026-11-17: "Allow it")*; `font-src 'self'` is for
  KaTeX's math fonts, which ship in the vendor folder
  ([`ops/installation.md`](?doc=ops/installation.md) § 3).
- `X-Content-Type-Options: nosniff`, `X-Frame-Options: SAMEORIGIN`,
  `Referrer-Policy: same-origin`, and — over HTTPS only —
  `Strict-Transport-Security`.
- **A page may be framed by molbuilder's own pages, and by no other**
  (`frame-ancestors 'self'`, `SAMEORIGIN`): the JupyterLab page frames a tab
  beside Lab ([`web/jupyter.md`](?doc=web/jupyter.md) § 4.4).
- **The one exception is the notebook passed through at `/jupyter/…`**: its
  answers keep the policy the pass-through gives them, which `setdefault`
  leaves in place ([`web/jupyter.md`](?doc=web/jupyter.md) § 2).
- **CSRF** — there is no token layer. The defense is `SameSite=Lax` session
  cookies on auth-enabled deployments: a third-party page cannot ride the
  session on a state-changing request. The CSP's `connect-src 'self'` and
  `form-action 'self'` limit where molbuilder's own pages may send; neither is
  the defense. No CORS headers are sent (same-origin only). The
  single-user localhost default runs auth-free.
- **Rate limiting is on by default** — a per-IP limiter ahead of every route
  (`rate_limit.enabled: false` switches it off). What it trips on, what a
  blocked address is answered and who is never counted:
  [`ops/access-control.md`](?doc=ops/access-control.md) § 4; its settings and
  its two admin routes: [`ops/deployment.md`](?doc=ops/deployment.md) § 4.
- The global upload cap is **50 MB** (`MAX_CONTENT_LENGTH`); over it the
  answer is a JSON `413` naming the cap, not Flask's HTML default (§ 1,
  *Status codes*).

### 2.1 A path from the browser is fenced at the ROUTE — the rule

**Every route that takes a filesystem path from the browser resolves it
through `projects.contain` (in the web layer: `files._resolve_within_roots`,
which adds the one root it serves and an HTTP-shaped refusal) BEFORE it
calls anything else.** There is one fence and this is it — the same primitive
the `jobset` CLI's `--bundle` uses, so "may this be read" has one answer.

**And the modules it calls stay generic, deliberately.** A parser parses
whatever file it is handed; `molbuilder/checkpoint.py` inspects whatever
directory it is given, exactly as `git status` does — it reads files there to
work out whether it is a directory it can work with at all. That is the right
shape for a module, and it is why the check cannot live inside one: a module
fencing its own inputs would be a second fence with its own idea of the roots,
and the CLI (which legitimately runs outside them) would have to argue with
it. **The boundary is where the untrusted path arrives, and that is the
route.**

Two consequences:

- A generic module that does a bare `open()` is **not** the bug — the route
  that handed it an unchecked path is. `/api/spectra/load` passed
  `body["path"]` straight into `parse_spectra_json`, and the parser was doing
  precisely its job.
- The rate limiter's attack-string screen reads the **URL**. A path that
  arrives in a JSON body is not screened by it, so the fence is the only thing
  standing there.

**An exception is legitimate, but it is named here with its reason — never
decided per blueprint.**

**Where each route reaches it.** One primitive, `projects.contain`, reached
through these entry points:

| entry point | who uses it |
|---|---|
| `files._resolve_within_roots` (the fence held to the one root the layer serves, `projects.projects_root`) | `files`, `results`, `watch`, `bench`, `spectra`, `modify`, `build` (Task setup's routes and the structure's load and save), `transport`'s record, digest and PDOS, the one export route, the Jobs tab's launch (`dest`) |
| `files._entry_within_roots` — `projects.contain_entry`, the entry's folder through `projects.contain`, its own name kept | the Files mutations that act on the entry picked: rename, move and delete (a link acted on as the link), and the name a copy keeps (§ 4) |
| `checkpoint._resolve_path` | `checkpoint` — resolves, then requires a directory |
| `projects.at` — a tree address through `projects.contain` | `transport`'s describe, its citation and its schema (`transport.compose.resolve_citation`, the route's `_fence`) |
| `pseudos.resolve_psml_lib` | a template's `psml_lib`, wherever it is read — the live preflight and hand-over, and every prep: a path inside the projects tree, either spelling ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.5a) |

And the parameter is not always called `path`: `dest`, `dest_dir`, `dir`,
`parent`, `target_dir`, `junction`, `from` and `params.psml_lib` all carry one
somewhere. **The one exception, named with its reason**: the documentation's
own routes (`/api/docs/read`, `/api/docs/img/…`) fence against `docs/`, the
tree they serve, through `projects.contain` with that root — they read
molbuilder's documents, never the projects tree.

**A refusal says why, in the fence's words**: a path outside the tree *is
outside* it (the web layer: *"… is outside every configured root"*), and a
`..` — refused in any spelling, before anything resolves it — *may not
contain '..'*; the documentation's routes say *escapes docs/* or *invalid
path*. Words of their own are what tell a fence's refusal from a refusal made
after the file was read.

**Checked by asking every route** (`tests/test_the_path_fence.py`, its cases
`tests/data/path_fence.toml`): the table is the app's route map, so a route
added without its row fails by name, and each place a path enters is given one
outside the projects tree — every spelling that could climb out, for a route
that takes a tree-relative name — refused in the fence's words, a file beside
the tree untouched. **A path
parameter added to a route that already has its row is review's**: the table
names the places a path enters each route, and a new one is caught where the
route changes.

## 3. Which routes are listed

Every rule in Flask's URL map except Flask's own
`static`, on an app built with no sign-in configured and no notify keys —
so neither the sign-in routes nor the notify listener's `POST /api/<segment>`,
which registers only on a machine whose key file names a route. The rate
limiter's two admin routes register whether it is on or off, and are listed. The route fence's table (`tests/data/path_fence.toml`) holds every API
route the app serves, and its test names the one a change leaves out or leaves
behind, so a route added or removed changes its row in § 4 or § 5 and the
table's together.

## 4. The route catalogue

Every route, grouped by the chapter that owns it; a row states the request and the
answer. § 5 holds the routes no chapter owns, and § 5a–§ 5d the few answers too
long for a row.

**Run reports** — owned by [`execution/run-reports.md`](?doc=execution/run-reports.md):
the machine's channels and its listener (§ 3.1 there, surfaced by
[`web/this-machine.md`](?doc=web/this-machine.md)), and the report fields a
calculation can carry (§ 4.1a there, offered by the Task-setup card).
**Signed-in only** — all but the last row, the listener itself: the public
*receiving* end (§ 4 there), a separate blueprint on purpose, and not counted
in § 3.

**Every channel route answers with the whole state** — `path`, `channels`,
`problem`, and `mode_finding` (the channels file's mode in the doctor's
sentence, `placement.notify_channels_finding`, or empty) — not just what it changed:
the page repaints from whatever the response carries, and a narrower reply
leaves it reading fields that are not there. A response is the state, or it is
a trap for the next painter.

| Method · Path | Purpose |
|---|---|
| GET `/api/notify/channels` | The channels on this machine: name, kind, whether a key is stored, how the last test went, whether the monitor sends to it (`usable`) and, where it skips it, why (`skipped`, the monitor reader's words); `problem`, what is wrong with the file itself. **Never a key, and every address masked** ([`web/this-machine.md`](?doc=web/this-machine.md) § 2). One of the two routes the Task-setup tab calls |
| GET `/api/notify/report-fields` | `{"ok": true, "fields": [{"name", "offered_as"}]}` — the fields a report of this calculation can carry, in the declaration's order, with the words the card offers each by; `?engine=&calculation=` narrow it, and either absent narrows nothing. From the one declaration (`report_fields`) a job request's `notify` is checked against at save. The other route the Task-setup tab calls ([`web/task-setup.md`](?doc=web/task-setup.md) § 9b) |
| PUT `/api/notify/channels/<name>` | Add or update one, `0600`, at `<config dir>/secrets/notify` — the path from the monitor's own function, so the two cannot disagree. An address the monitor would not send to is refused, `400`, by the monitor's own rule (`monitor.address_refusal`), naming the fault and never the address ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 3). **Merges** across channels and within one, so a blank key box means *unchanged*; it clears only the previous single-destination shape's top-level `url`/`key`/`headers` ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 3.1) |
| DELETE `/api/notify/channels/<name>` | Remove one. **Absent is off**, and off is a state you can reach without a shell |
| POST `/api/notify/channels/<name>/test` | Send one report to that channel through the monitor's own request builder and say what happened — the only check that exercises the file, the URL, the segment, the signature, egress and TLS together. A failure says what failed (`monitor.delivery_failure`), never the address — an advisory, 200: not reached (`reached: false`), or reached and refused (`reached: true`, the channel's `status`, its sentence the server's: a 404 names every way a listener refuses); the answer carries the channels as they now stand; a stored channel the monitor skips is `400`, naming its fault; one not stored is `404`; the report cards' layout that does not read is `400`, in its words with its way on (§ 1) |
| GET `/api/notify/listener` | Whether **this server** receives reports: the route segment, who holds a key, and whether the route is `live` or only `configured` (a restart pending). Never a key |
| GET `/api/notify/reports` | **Every report this server's listener keeps** — each person's file in `<state dir>/reports/` and the older ones rotated beside it (`notify.reports_files`), newest first across them all, read through the reports reader (`parse/instruments/reports.py`): `{ok, total, skipped, can_clean, reports: [{run, job, host, user, sent_at, event, text, <fields>, card: {title, text, color, fields}}]}` — `user` the name whose key sent it, `card` the chat card's picture (`monitor.card`), so the tab draws what Slack and Discord got; `skipped` the lines that did not read; `can_clean` whether this session may clean up (an admin). Nothing is narrowed by person: the tab's filter is the one narrowing ([`web/this-machine.md`](?doc=web/this-machine.md) § 4.1). Every report by default; `?since=<epoch>` and `?limit=N` bound it for a caller that asks; no file yet answers `total: 0`. The person's `report-cards.json` that does not read is `400`, in its words with its way on (§ 1; [`configuration.md`](?doc=configuration.md) § 3.1) |
| POST `/api/notify/reports/clean` | **Remove the reports older than `days`** (an admin only; else 403) — `{days, dry?}`: `days` a whole number, 0 or more (else 400); a report's time is its `sent_at`, else `received_at`. `dry: true` answers `{ok, count}` and writes nothing; without it, `{ok, removed}`. Every person's file and the rotated ones; a line that does not read is kept ([`web/this-machine.md`](?doc=web/this-machine.md) § 4.2) |
| POST `/api/notify/listener/keys/<user>` | Issue or rotate one, through the same door as `notify-token` — the route is read from the key file. **Returns the key once**, the only time it is ever readable, with `recipe`: the channels file's text for this listener, composed by the one function `notify-token` prints with (`auth_setup.notify_recipe`), which the tab shows to save on the machine that runs the jobs |
| POST `/api/<segment>` | **The listener** — public; registered only when `notify_keys` names a route and holds keys. A report signed by a user's key, within 15 minutes of this server's clock, is appended as one line and answered `{"ok": true}`; anything else is a plain `404` ([`execution/run-reports.md`](?doc=execution/run-reports.md) § 4.1) |

**Structure + edits** — return the canonical structure envelope (§ 1);
owned by [`web/molview.md`](?doc=web/molview.md):

| Method · Path | Purpose |
|---|---|
| POST `/api/build/load` | Load a structure — a project path, a pasted text, or a structure put back; frame 0 unless `frame` or `frames` says otherwise, `n_frames` in every answer (§ 1) |
| POST `/api/build/molecule` | Build a molecule from a backend: the structure, `backend_used` (the backend that built it — `auto` resolved once, before the build), and the build's findings as `notices` (`validation.builders.check_built`, [`science/validation.md`](?doc=science/validation.md) § 4.1 R5), beside what the structure check says. Every field beside `kind` and `input` is passed to the build door as sent. What was asked that cannot be built (`chemistry.BuildRefused`) — an empty input, a field the kind does not take, a true-or-false field sent as anything else among it — is `400` in the builder's words; anything else a builder raises is `500`. A tool this install lacks — a nucleic-acid backend (`BACKENDS`), a package a builder imports (`chemistry.TOOLS`, the env framework's command that installs it said), the hydrogen engines — or PubChem out of reach is **advice, not a fault**: `200` with `{ok: false, reason: "backend_unavailable", backend, error}`, `backend` naming what is missing (a backend's name, a tool's of `chemistry.TOOLS`, `hydrogens`, or `pubchem`), else `auto`, when no nucleic-acid backend is installed for it (`chemistry.BackendUnavailable.missing`; [`engines/builders.md`](?doc=engines/builders.md) § 1) |
| GET `/api/modify/meta` | Element/tool metadata for the Modify UI — among it `lattice_table` (each metal's reference constants), `lattice_references` (`[[column, word], …]`, `modify.LATTICE_REFERENCES`, the first the default), `slab_grows` and `slab_sequences` (`modify.SLAB_GROWS`, `SLAB_SEQUENCES`, the first of each `add_slab`'s default) — the Slab panel's choices |
| POST `/api/modify/{delete,add_atom,orient,rotate,translate,slab}` | The six structure edits |
| POST `/api/modify/append` | `{structure, addition}` → the two structures as one, with `addition` **centred on the world origin** and appended. **This is what a generate does, and a load the person answers *Add***: they add to what is open rather than replacing it (user, 2026-09-07), so a session is assembled piece by piece. A load asks first when a structure is open, and *Clear* replaces the view with the file without this route ([`web/tabs.md`](?doc=web/tabs.md) § 2, *Creating a structure*). TWO envelopes in one body, read by the same reader (§ 1). A label the open structure already carries is **numbered** on the way in (`benzene#` → `benzene#2`) so two fragments stay separately selectable; the two held labels, `frozen_atoms` and `frozen_for_spectrum`, keep their spelling, because something downstream acts on those exact names. The **open structure's cell is kept**, and a dropped one is said in `notices` |
| POST `/api/modify/slab` | `{structure, element, plane, m, n, layers, start_registry, sequence, grow, start_z, orthogonal, dx, dy, lattice_constant?}` → the structure with one fcc slab appended; `sequence` or `grow` unsaid is `add_slab`'s own default, the first the meta route lists. **Placed absolutely** — `dx`, `dy` and `start_z` are from the world origin — so it reads **no selection** at all. `start_registry` picks which stacking registry the layer at `start_z` sits on (A/B/C, taken mod the surface's period); `sequence` (`"ABC"` / `"ACB"`) says which way the registry cycle is walked, **read along the growth direction**; `grow` says which side of `start_z` the slab occupies |
| GET `/api/modify/spacings` | `?element&plane&reference` → `{ok, element, plane, system, reference, a, d_interlayer, nearest_neighbour}`. **The layer spacing and bond length of one surface**, derived from the lattice constant by `cell.interplanar_spacing` — one rule (the first *allowed* reflection for the lattice's centring), not a table of surfaces ([`science/junction-cell.md`](?doc=science/junction-cell.md) § 2.1). The browser computes none of these: one rule serves every surface the builder makes. `reference` is **required** — `experimental`, `pbe`, or a number in Å; there is no default, because the two differ by about 2 % for gold ([`science/junction-cell.md`](?doc=science/junction-cell.md) § 2.2) and a silent choice cannot be checked without reading the source (user, 2026-09-22). Refuses a surface this builder does not make, and an element the table does not carry |
| POST `/api/modify/lattice-from-run` | `{path, element?}` → `{ok, a, d_nn, coordination, second_shell_ratio, n_atoms, element, source, notes}`. **A lattice constant read back out of the user's own relaxed bulk result**. It measures the **atoms**, not the cell: a relaxed result's box may be conventional cubic, primitive rhombohedral, or the user's own m×n×N lead cell — three relations to `a`, and the file does not say which — so `a = √2·d_nn` under minimum image, which assumes nothing. The path is fenced at the route (§ 2.1); **a run of ours is read through the run door** — its last geometry step in the box the run had (`runs.openable`, `runs.steps_of`, as the transport citation reads a run) — and a structure pair through `StructureCodec`; a run's file picked by name (an `.XV`) is not read: a run is its directory. **Refusals**: a file with no cell; more than one element with none named; an element named that the file does not hold; more than 1000 atoms of the element (`_MAX_ATOMS`: the measurement is exact and grows as the square of the count); and what the measurement itself refuses (`cell.measure_fcc`) — no atom of the element to measure (one is enough: its own periodic images are its neighbours), a cell with no volume ([`science/junction-cell.md`](?doc=science/junction-cell.md) § 2c). Everything else is a `note` — coordination away from 12, a second shell away from √2·d, and the offset from each literature reference — because the setup is the user's to own |
| POST `/api/selection/eval` | Evaluate a selection expression |
| POST `/api/structure/periodicity` | `{structure, op, payload}` → the structure answer (§ 1) and its `notices`. The Modify card's Cell tab's edits, through the unified periodicity door, owned by [`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) § 6.2: **four** ops — `vacuum` · `axis_kind` · `cell` · `box_corner` (the origin the person assigns, on a typed cell; `null` is *Automatic*) — plus `block`, the whole cell at once, through the frame-contract gate. The answer is the structure in the one shape `/api/build/load` answers with — the box the edit set in its `metadata`, the box resolved beside it (`resolved_box`), its `info` with the mark the edit set — read by the one translator, which takes the cell block from it through the path a load already takes, and `notices` carries § 1's rows — first what the edit did (RECEIPTS, `where: "cell.edit"`, and `structure.record_outdated` where the edit first outdates a run's record), then the box's conditions, the seam's verdict where a slab's crystal meets the boundary (`slab.seam_*`, not a condition), then the geometry's advice; only the box's and the geometry's rows carry `condition: true` |
| POST `/api/structure/export` | The pair a save would write, **named and returned** instead of written |
| POST `/api/structure/row` | `{structure, name, value, unit?, note?, frame?}` → `{ok, row}`: **a named value as its row is made** — MolView's Metadata page asks at *Apply* ([`web/molview.md`](?doc=web/molview.md) § 9.3), the one place a person makes a row in the browser, sending the structure on screen (§ 1's envelope) and the row, the structure's own (`frame` null) or that frame's. The server writes it through the structure's one door (`Structure.set_customized`), so every rule of a named value is asked here — its form, its unit said in one place, a name the structure's or the frames', never both — and answers the row in its one form, or the rule's refusal in its words (400) ([`model/structure.md`](?doc=model/structure.md) § 2.2d). Nothing is written to disk; the save, the export and the hand-over carry a structure's rows as they are |

**Files + projects** — owned by [`web/projects.md`](?doc=web/projects.md):

| Method · Path | Purpose |
|---|---|
| GET `/api/files/{roots,list,stat,read,read_range}` | Browse + read — a `list` entry is `{name, kind, size, size_words, mtime, topic, project}`, `size_words` the size in the one spelling of a file's size (`units.size_words`, *17.4 KB*), which the sidebar and the preview draw, `topic` true for a project's topic folder ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.5), which the sidebar offers only its type-the-name delete, `project` true for a project, as `projects.list_projects` lists them — never the tree's own folders, its pseudopotential library and its notebooks (§ 2.5) — which the sidebar offers its type-the-name delete, the tree's own folders no menu; a `read` of a structure file or a sidecar carries `read_only`, the sentence why this layer does not write it ([`model/structure.md`](?doc=model/structure.md) § 2.4), and the preview edits neither; a `stat` also carries `read_max_bytes` and `read_max_words`, the largest single `read` this server gives (16 MB, `files._MAX_READ_BYTES`), which the preview reads a file whole up to and in pages past — each page the `read_range` window the server keeps (`files._DEFAULT_RANGE_BYTES`, 256 KB), the page naming none; a `read_range` answer carries `size_words`, the file's size in that spelling, and `window_bytes`, the window it read with — what the sidebar's preview pages and takes a file's tail by; a `read` refused because the file is not text carries `binary: true`, which the preview's notice reads, never the refusal's words |
| GET `/api/files/download` | Raw byte download (non-JSON) |
| POST `/api/files/zip_prepare` · GET `/api/files/download_zip` | Take a folder to another machine without ssh ([`web/projects.md`](?doc=web/projects.md) § 4.0). The POST reads names and sizes, builds nothing, and answers `{token, name, files, bytes, size_words, skipped, excluded, left_out, rsync}`: `bytes` the archive's exact size and `size_words` it as a person reads it (`units.size_words`); `left_out` each thing left out with its files, bytes and `size_words` — the three storage subtrees (`.molbuilder_workspace`, `.git`, `.binsnapshots`) and what no copy of a run folder carries (`warmfiles.never_carried`: an engine's scratch and molbuilder's temporary files, [`web/projects.md`](?doc=web/projects.md) § 4); `rsync` the line that copies the folder with the same exclusions. The GET streams that archive by **token** (single-use, non-JSON; one nobody came back for is forgotten by the first prepare an hour after it was made) as it reads the files — each stored, ZIP64, `Content-Length` exact — and writes no file; a file shorter than when it was measured ends the response. Engine restart files ride along |
| POST `/api/files/{mkdir,upload,write,rename,move,copy}` · DELETE `/api/files/delete` | Mutations. **Molbuilder writes a structure file only through the structure door, never as bytes** ([`model/structure.md`](?doc=model/structure.md) § 2.4): `write` refuses a geometry file or a sidecar, 400, naming that door; `upload` is a file uploader *(the person, 2026-12-24)*: the file written as it came, under its own name, any kind (`{ok, path, size, mtime}`) — a structure is read where it is read — and never over a file there (409, above); rename, move, copy and delete take a structure's pair as one; rename, move and delete act on the entry picked, a link as the link, and a copy on what a link points to; the names each takes ([`web/projects.md`](?doc=web/projects.md) § 4.1) |
| POST `/api/projects/create` | Create a project (the topic tree) |
| POST `/api/structure/save` | Save a structure + its sidecar to a path — where a file may be written, the files layer's one write-path check (`files._writable`: below the projects root, its folder there, an upload's name, not a folder, not a symlink) |

**Task setup** — owned by [`web/task-setup.md`](?doc=web/task-setup.md); the hand-over door by [`web/handover-procedure.md`](?doc=web/handover-procedure.md):

| Method · Path | Purpose |
|---|---|
| POST `/api/task-setup/handover` | **Render and write** the parameter tab's work into `dest`, required (400 without it) — the structure pair through the codec (`StructureCodec.source_files`), `<label>.template.toml` and `task.1st.json` — every file or none (`describe.publish`), and answer what it wrote (`written`), the description's file name a save writes (`task_name`, so the page's next words spell none) and the door's `notices` ([`web/handover-procedure.md`](?doc=web/handover-procedure.md) § 2). The body states `engine` and `calculation`, and the hand-over records the kind, every kind ([`web/handover-procedure.md`](?doc=web/handover-procedure.md) § 6). **The folder's rules are this door's** (2026-10-18, as the transport describe door's are), and every describe door's: `dest` is refused where [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 2.5 places no calculation (`describe.refuse_place`), and where it already holds a description or would put one calculation inside another (`describe.refuse_described`, [`execution/project-layout.md`](?doc=execution/project-layout.md) § 7, invariant 2a); the answer's `handover_here` says a hand-over already there is being replaced, whole ([`web/handover-procedure.md`](?doc=web/handover-procedure.md) § 2, Step 1) *(2026-10-14: a remapped structure handed over — one a viewer held in an engine's order — is restored before its source pair is written, and said, `structure.restored`, info, naming the order in its words — [`model/atom-index.md`](?doc=model/atom-index.md) § 4.2, I1)* The hand-over it renders carries the proposed ladder (`proposed_stages`), each stage's group beside it (`proposed_groups`, `group.fresh_groups` -- the job request's), and what it varies (`proposed_varies`, `jobset.ladder.fresh_varies`), from which the folder answer proposes the description and its job request (`proposed`, below). |
| POST `/api/task-setup/save` | **Save the description and its job request** — each read by its reader, the folder's state saved first, never over a file changed on disk since the page read it. Request, answer and refusals in full: § 5b.1. |
| POST `/api/task-setup/value` | **The setting door, for a page** ([`engines/template.md`](?doc=engines/template.md) § 5.4). Body `{engine, calculation, item, text, home, stage?}` — what was typed into a cell or a card row (`null`: the row's *unset*), the item it is for, its home (`template`, `override`, `run_card`, `bench`), and the stage by its name. Answers `{ok, value, refusal}`: the value in the item's spelling, or the one refusal, a sentence — its type, its choices as the kind offers them, its limits, whether the home may hold it, `null` only where unset is an answer; a blank text answers `{ok, value: null, blank: true}`, *nothing typed*. An item the engine does not hold is refused, 400. The page keeps no reader and no check of its own; a run card's `time` or `domain` row is read by the job request's reader, as the allocation's are |
| POST `/api/task-setup/prep` | **Run `prep task` for the groups picked** (`prep bench` for a stage), the one entry the terminal runs; `plan: true` is its preview. Request, answer and refusals in full: § 5b.2. |
| GET `/api/task-setup/sweepable` | The run settings of one engine and kind (`engine`, `calculation`) — the catalogue's `execution` items: what the Measure card may sweep and the run card may state, **picked from the catalogue** rather than from a list in the browser ([`engines/template.md`](?doc=engines/template.md) § 6.2, [`execution/job-request.md`](?doc=execution/job-request.md) § 3.2); each item a row on every run card from the start, with its `stages`, the stages that read it ([`web/task-setup.md`](?doc=web/task-setup.md) § 6.2b), and its `homes`, where a value of it may live (`template.home_of`): the Measure card offers those whose homes hold `bench`. Also `lane_asks` — the run's own two asks (`time`, `domain`) with their words, from `job_request.LANE_ASK_ROWS`; the page keeps no table (2026-10-18). |
| GET `/api/task-setup/columns` | `?engine=&calculation=`: which settings may become a column of the stage table — everything the description is allowed to hold as a stage's value, with the run settings left out: the catalogue's `execution` items, the machine's answers among them, are each stage's run card in the job request ([`engines/stages.md`](?doc=engines/stages.md) § 6.2; [`execution/job-request.md`](?doc=execution/job-request.md) § 2, § 3.2) — each the shared item record ([`web/form-schema.md`](?doc=web/form-schema.md) § 1.1), and beside them the kind's `cards` (`{card, title}`, in the order a parameter form draws them), which the column picker groups them under ([`web/task-setup.md`](?doc=web/task-setup.md) § 5). Separate from `sweepable`, which answers what a benchmark may MEASURE and a run card may state. A kind or an engine the tables do not hold, or a kind asked on an engine it does not run on, is a 400 in the table's own sentence — here and at `/api/task-setup/value` ([`execution/architecture.md`](?doc=execution/architecture.md) § 3.3); so is an unknown kind on `/api/build/schema/<engine>` |
| GET `/api/task-setup/folder` | **What is this folder?** — Task setup's one per-directory answer ([`web/task-setup.md`](?doc=web/task-setup.md) § 2.1). Every part of it: § 5b.3. |
| POST `/api/task-setup/commands` | **What a person types for a group, or a stage** — `groups`, one: its prep (the machine: `target`, `(this machine)` taken for this one) and its launch (what a group of one continues from: `from`, `cold`); `groups`, several picked for one prep: that prep's line alone, each group launched as its own job; or `stages`, one: a benchmark's lines, or a member's launch again alone: `{dest, kind, groups | stages, …}` → `{ok, lines}`, composed by the terminal's own composer (`jobset/commands.stage_lines`), so a line the tab shows is one the terminal prints and takes ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.3) — a prep naming every group it forms (`GroupAnswer.prep_with`), and for a group no verb takes — its launched members changed, or a sequence still going holds it — its next step as `status` prints it (`runstatus.GroupStep`: its words, then the lines that move it); a launch line per mode where this machine's `molbuilder.json` sets no `launch.mode`, no `--target` once the calculation is set to its machine, and no prep line for one group the ready door says needs none (`ready.GroupAnswer.needs_prep`: a member not prepared in the one job its members make, or — never launched — a value changed since its prep, [`execution/job-system.md`](?doc=execution/job-system.md), *Changed since prepared*; `prep task` offers the groups that need one and are preparable) — unless `prep: true` asks for a Prep's lines, as the Prep box does: a group prepared — a launched one too, for its job request ([`execution/job-request.md`](?doc=execution/job-request.md) § 5) — is prepared again by the page's Prep ([`web/task-setup.md`](?doc=web/task-setup.md) § 11). Writes nothing; 400 without `dest`, `kind` (`task`/`bench`) and `groups` or `stages` ([`web/task-setup.md`](?doc=web/task-setup.md) § 11) |
| POST `/api/task-setup/bench-grid` | The bench grid these axes would produce on this target, cell by cell, each with its fit (`fit`, one `{queue, holds, line}` per queue it is fit on: the one picked on the page, else each of the target's; on a machine with no queues, what the target's probed node does not hold) — the report `jobset/prep_inputs.bench_inputs` already computes, served as data. Body `{dest, target?, bench, domain?}`; `bench` is the axis map **as it is being edited**, and `domain` the benchmark's queue on the page — *What to measure*'s, else the queue card's (`""` for none), in place of the job request's, so the card's list tracks typing and picking rather than the last save. `rows`, each setting's class — *chosen* / *machine* / *measured* — from prep's own split of the lane (`prep_inputs._declared_execution_pins`; [`web/task-setup.md`](?doc=web/task-setup.md) § 6.2b). 400 for a description that cannot be resolved, or a grid not stated yet, carrying the reader's own words and each row's class (`rows`). **The browser never enumerates the grid** — a second enumerator is the drifting decider [`execution/generator.md`](?doc=execution/generator.md) § 4.3a was rebuilt to remove |
| POST `/api/task-setup/prep-plan` | **The records as edited, judged** ([`web/task-setup.md`](?doc=web/task-setup.md) § 2.3) — and what a `prep` would write, stage by stage. Request and answer in full: § 5b.4. |
| GET `/api/task-setup/machines` | Which machines a calculation could be prepared FOR — the records `jobset probe --write --name NAME` wrote, plus this machine, each with what it measured. `choice_required` is computed by the same rule the CLI refuses on, so the tab and the terminal cannot disagree about what is ambiguous ([`execution/preparing-for-another-machine.md`](?doc=execution/preparing-for-another-machine.md) § 4) |
| GET `/api/task-setup/presets` | The tiers the calculation is offered (`coarse` / `medium` / `tight`, each `{tier, name, values}`), so a row can be filled from [`engines/tuning.md`](?doc=engines/tuning.md) § 4 instead of typed. `?engine=&calculation=`: the one door's answer (`jobset.ladder.tiers_of`, [`execution/architecture.md`](?doc=execution/architecture.md) § 3.3) — a kind's own where its pair has them (a SIESTA vibration's optical cutoff), none for a pair with a ladder of its own and no tiers of its own (a PySCF vibration, a transport calculation: an empty list, and their rows draw no menu), else the engine's; a tier holding a value its kind may not hold as a column is refused by the door, never filtered ([`web/task-setup.md`](?doc=web/task-setup.md) § 9) |

**Session timeline** — owned by [`web/workspace.md`](?doc=web/workspace.md):
POST `/api/workspace-storage/{write,read,prune}`.

**Config forms** — owned by [`web/form-schema.md`](?doc=web/form-schema.md):

| Method · Path | Purpose |
|---|---|
| GET `/api/build/schema/<engine>?calculation=<kind>` | An engine's settings form, narrowed to the kind. `&surface=own` leaves out the settings every engine of the kind shares, which `/api/build/schema/common?calculation=<kind>` gives once — their electronic state apart, `&surface=state` on `common`; the Spectrum calculation tab draws the three ([`web/form-schema.md`](?doc=web/form-schema.md) § 1.3); any other surface on `common` is refused, 400. The transport tab's form is `GET /api/transport/schema`, in the next table. |

**Results + trajectory + spectra + transport** — the Results, Spectrum
calculation and Transport calculation tabs:

| Method · Path | Purpose |
|---|---|
| POST `/api/watch/load` · GET `/api/watch/data` | Register + poll a trajectory: frame 0's structure, the run's state, the panel's words, the box composed on the server. Request, answer and refusals in full: § 5c. |
| GET `/partials/{trajectory-inspector,spectra-inspector}` | HTML fragments. |
| GET `/api/results/dir` | **What is in this run directory, and which file should open?** — the run door's answer for the one folder, `folder_answer` ([`execution/architecture.md`](?doc=execution/architecture.md) § 3.2), served **whole** — the route lists none of its fields: each, with its reader, is [`model/parse.md`](?doc=model/parse.md) § 5.0, and what a file's `about` says is [`web/results.md`](?doc=web/results.md) § 3b — and beside it what floor 6's `views_of` answers for the folder: `ladder` at a calculation's root, each stage's every run under it ([`web/results.md`](?doc=web/results.md) § 2.4); `points` at a run of points' root and at each of its points' folders ([`web/results.md`](?doc=web/results.md) § 3a); `point` at a folder of a stage with points (`point_of`, [`web/results.md`](?doc=web/results.md) § 2); `stage` at a stage's folder, its newest run's result or why none ([`web/results.md`](?doc=web/results.md) § 0.1; its fields, [`execution/architecture.md`](?doc=execution/architecture.md) § 3.2); each `null` where it does not apply. The route decides no view. **Every path the page opens or sends back is whole** — the absolute path the server resolves a request's path to — and a name the page only shows stays a name ([`web/results.md`](?doc=web/results.md) § 0.3). The route's own field is `run_dir`, the folder answered as the server resolves it — the picker's spelling of the folder bound. The browser cannot import Python, so it decides none of this from filenames. |
| POST `/api/results/notify` | **A run's messages off or on** — the JSON body `{path, off}`: the folder the Run panel shows and the switch's new state; sets or takes away `notify-off` in that folder's run folder through the one door (`runrecord.set_notify_off`, [`execution/run-reports.md`](?doc=execution/run-reports.md) § 3.0a) and answers `{ok, notify_off, run_folder}`, the state as written; a folder in no run is refused (400), its words said ([`web/results.md`](?doc=web/results.md) § 3a). |
| POST `/api/results/rebuild` | **A stage's result made again from its run's files** — the JSON body `{path}`, the stage's folder: what `jobset consolidate --stage` does, through its one entry (`materialize.consolidate`, [`execution/job-system.md`](?doc=execution/job-system.md) § 5.3), for the ladder's *Rebuild* ([`web/results.md`](?doc=web/results.md) § 2.4). Answers `{ok, stage, state, line, unread, kept}`: the stage's state, its line after or why it has none (`runstatus.stage_line`), `unread`, each file of the run that did not read, said, and `kept` — `null`, or, where a job still going keeps the run and nothing was done, the words naming it and the command line that rebuilds all the same. It launches nothing. A folder of no stage, or a write that failed, is refused (400), its words said. |
| POST `/api/spectra/weights` | **A stage's weights, written** — the JSON body `{path, stage, weights}`: the result the page shows, a stage it shows a weight column for, and the column as shown `{"<mode>": weight or null}`; writes that stage's `raman-order` whole through the one writer (`siesta.vibration_phases.write_stage_weights`: a line per mode with a weight, by mode number; a mode with `null` no line) and answers `{ok, stage, written, column}` — the file written, by its absolute path, whose folder the page announces ([`web/projects.md`](?doc=web/projects.md) § 2), and the stage's column read back, the shape of one of `raman_weights.stages`; refused (400), its words said: a stage the result shows no column for — one that lists no mode yet among them — a mode outside the column's modes, a weight not a finite number from 0 ([`web/spectra.md`](?doc=web/spectra.md) § 3.4). |
| POST `/api/spectra/raman-stages` | **The Raman across the stages, written** — the JSON body `{path, raman, relative_threshold}`: the result the page shows, fenced inside the tree, and the bar's applied laser and width (`{excitation_nm, broaden_ev?}`, read by `spectra.raman.read_ask`) and share (`spectra.activity.read_share`); composes the table for that result from the runs as they stand now (`spectra.raman_stages.raman_stages_of`, the calculation opened once) and writes it to `<label>.raman-stages.json` in the calculation's folder through the one writer the command line and a script share (`spectra.raman_stages.write_raman_stages`), and answers `{ok, written}` — the file, by its absolute path, whose folder the page announces ([`web/projects.md`](?doc=web/projects.md) § 2); refused (400), its words said: a key it does not take, a laser, width or share its reader refuses, a path in no calculation, a result the table does not merge — *CO2.spectra.json is read alone -- no table across the stages to write* ([`web/spectra.md`](?doc=web/spectra.md) § 3.3; [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3.1, item 7). |
| GET `/api/results/load` | **How a run's load went over its time** — the Load card's chart ([`web/results.md`](?doc=web/results.md) § 3a), asked as the card opens by the run record's own samples file (`load.samples_file`, a whole path; a run's folder answers alike): the run door's `load_of` ([`execution/architecture.md`](?doc=execution/architecture.md) § 3.2), served whole — `monitored_elapsed_s`, each sample's seconds since the run's monitor wrote its first ([`model/parse.md`](?doc=model/parse.md) § 2a, P-T1); `curves` [{`tag`, `label`, `gpu`, `values`}], each column of the run's `util.csv` by its row of the chart table's `run-load`, in the server's words, `gpu` the device's index or `null` for the job's own, a blank cell `null`; `iterations` [{`monitored_elapsed_s`, `phase`, `seconds`}], each SCF iteration of the run's timing file by the one rule ([`model/parse.md`](?doc=model/parse.md) § 5c), on the same clock. What the curves are read against — the memory limit, the node's memory, what each percentage is a fraction of, the phases' words — is the record's, which the page already holds. A folder that is no run, or a run with no `util.csv`, is refused in words (404). |
| GET `/api/bench/summary` | One benchmark **sweep**, composed: every trial's knobs / coordinate / measurement, where each run is now, and the verdict. Takes the sweep's `job-set.json`; the CALCULATION it belongs to is derived from it, because the file's own directory is not the calculation's folder. Safe to poll — it never writes the record, and the report is `jobset summarize`'s to print ([`web/bench-summary.md`](?doc=web/bench-summary.md)) |
| POST `/api/spectra/load` | Read the `<label>.spectra.json` the Results tab's dropdown picked into typed results, with the views the page asks for. Request, answer and refusals in full: § 5a. |
| GET `/api/spectra/sweep` | A SIESTA vibration's displacement sweep — the `<label>.fc-sweep.json` `?path=` names, fenced inside the tree — read through its reader, the registry's `fc-sweep-json` (`parse/sidecars/fc_sweep.py`), for the Results tab's sweep page ([`web/results.md`](?doc=web/results.md) § 0.2): `{ok, record}`, each row of a stage without a result (`pending`, `failed`) served with its `words`, the record's printed table's (`spectra.displacement_sweep.row_words`), and each of `stages[]` whose run is not *complete* with `its_run_words`, its `state` and `detail` said beside it in the one wording (`job.its_run_words`), each of which the page shows. A record of any version is read by key, its version said (§ 1); one that does not read is its reader's refusal at the edge, 400 in its words with its way on; a file that is no sweep's record, 400; a path outside the tree, 400; nothing there, 404 |
| POST `/api/spectra/frameset` | Write a vibration mode as one multi-frame pair, its state asked every time, through the motion toolkit's doors' set, `vibration_frames.frameset_from_result` — the result read in its run and the one writer ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4, § 5, § 6; [`web/spectra.md`](?doc=web/spectra.md) § 4.3): `{path, mode, nodes, out}` and the state's choice — `temperature_k` (the thermal state's), `quanta`, `mean_quanta`, asked every time, never assumed, made a chain (`vibration_frames.doors_chain`) — the result the page shows, read in its run, through the run's folder, the set naming its run ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1) — the mode's number and the frame count — one of the load's `results.constants.frameset_nodes` (`vibration.OFFERED_NODES`), the doors' default when unsaid — each as sent, a number that is no whole one (1.7, 3.0, a truth value) refused by its door, never cut to one — and the pair's `.xyz`, each path fenced inside the tree, the `.xyz` where a file may be written (`files._writable`, [`web/projects.md`](?doc=web/projects.md) § 4.1) — answered `{ok, path, written, frames: [{q_sigma, max_atom_displacement_ang, weight}], lines, holds, straight_line_stretch, said}` — `path` the pair's address in the tree, `written` its full path (the folder the page announces), `lines` each frame, `holds` the state's quanta and spread and `straight_line_stretch` the bond check's numbers in the words the command line prints (`vibration_frames.ModeFrames`, the one wording; `null` for a vibration with no bond), `said` the writer's notes, the bond check's sentence among them where a straight-line stretch exceeds its bond's zero-point width ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4.1) — or the toolkit's refusal in its words (400), the frame count, the state and the pair's name before the run is read: a key the door does not take, naming the one it is close to (`persist.unknown_keys` — a misspelled state never left out), no state named, two at once, a value the doors refuse (`vibration_frames.doors_chain`, the dialog's box named by its label, as the load route names it), a pair already at `out`, refused, never written over; then a path that is no result file in its run, in that door's words |
| GET `/api/transport/record` | A transport calculation's record, **composed on read**: `?path=` the calculation's folder (tree-relative) or any file under it — its `task.json`, the report's handle ([`web/results.md`](?doc=web/results.md) § 0.1) → `{ok, record, frame_set, export_doc, junction_path}`, the record as `transport.record.collect_record` composes it now, `export_doc` the document that says how to read the kind's export (`kind_table`'s), `junction_path` the composed junction's whole path, which the report draws (`null` where the record names none) — and, for a frame set, the frame-set card's data ([`web/results.md`](?doc=web/results.md) § 2.5): `frame_set` the composed junction's frames and rows as the calculation ran them (`frame_average.answer`; null for one structure, before the first prep composes the junction — the report opens from `molbuilder describe` on — and while it does not read), its `said` the cited pair's files checked against the sha256 the record pinned — every stage's `state` and `detail` the one status door's (`runstatus.jobset_status`, what `jobset status` and the ladder say), each bias point with its transmission in `points`, the rest `pending` (not launched, queued, running), `not_run` (its ended walk never started it) or `failed` (ended without it), each in its run's words; a composed junction that does not read is said in `junction_unread`, never the record refused. A ladder in progress has a report. It reads TBtrans's k-averaged text files, each point's kept digest and, where a digest is not kept, a data file's energy list alone — never a data file's tables ([`model/parse.md`](?doc=model/parse.md) § 5e); each finished point's `digest` says what is kept. Read-only; the file on disk stays `summarize task`'s deliverable. A calculation whose copy of its machine's record does not read opens all the same, each stage *unreadable* in that record's words (`runstatus.unreadable_status`; [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1). 400 outside the projects tree or for a calculation that is not transport; 404 for no such file |
| GET `/api/transport/pdos` | The PDOS of the atoms a person selected, at one point — a frame and a voltage ([`web/results.md`](?doc=web/results.md) § 2.5): `?path=` the calculation's folder or any file under it (the report sends its `task.json`), `point=` the bias in volts, `frame=` the frame's index (required for a frame set, refused by name without one; absent for one structure), `atoms=` 0-based indices, comma-separated, `orbitals=` `all` (default) or one orbital type (`transport/tbtnc.py` `ORBITAL_TYPES`, read from `.ORB_INDX`) → `{ok, energy_ev, pdos, atoms, outside_device, orbitals}`, computed on request from the point's digest (`transport.record.selection_pdos`) — refused by name while it is not kept (`tbtnc.NOT_READ`). `atoms=` and the answer's `atoms` and `outside_device` are atom indices **in the user order**, as the report draws the junction — mapped into the junction's order through its order record and back (`Structure.map_from_user_index`, `map_to_user_index`; [`model/atom-index.md`](?doc=model/atom-index.md) § 4.3). Read-only; 400 names what does not read |
| GET `/api/transport/digest` | What is kept of each transmission point's data-file reading ([`model/parse.md`](?doc=model/parse.md) § 5e; [`web/results.md`](?doc=web/results.md) § 2.5): `?path=` the calculation's folder or any file under it → `{ok, points: [{point, words, folder, readings: [{file, state, size, size_words, claim, said}]}]}` — per finished point, each data file's reading (`file` from the calculation's folder), its own and those in its `shared/`: `state` `kept`, `missing`, `out of date` or `being read`, `claim` the reading under way (host, process, since, k-point of n) and `said` the line the page shows. Nothing is read; the page asks it every 2 s while a reading runs. 400 as the record's |
| POST `/api/transport/digest` | Read, on the person's word, each finished point's data files whose reading is not kept — one at a time, each claimed so no other reading repeats it, a reading on this host left to run and a gone one's claim removed (`transport.tbtnc.read_points`): body `{path, fresh, take_over}` — `fresh` every one, kept or not (*Read again*); `take_over` removes the claim of a reading on another host (*Take over*) → the GET's answer once every file is read or found being read, plus `outcomes: [{file, state, said}]` — `kept`, `being read` or `failed` — and `digest_folders`, each folder a kept digest lies in, whole, which the page announces ([`web/projects.md`](?doc=web/projects.md) § 2). Writes only the digests and their claims beside the data files. 400 as the record's |
| GET `/api/export` | A calculation's results as they stand, for the person to keep — `?path=` its folder or a file or folder below it (the result a viewer shows), `format=` `netcdf` or `csv`, and what its kind's export asks, each by its row's name; one attachment, its data file or its files as one zip, what it holds without — and, where the path names no run, which run it read — said as every answer's notes are, in its `X-Molbuilder-Said` (§ 1); 400 for what is refused, 404 for a path not there. The asks, how this route names each in what it says and refuses, and its refusals are [`model/datafiles.md`](?doc=model/datafiles.md) § 5a's |
| POST `/api/export/chart` | What one chart draws, for the person to keep ([`web/results.md`](?doc=web/results.md) § 1.2; [`model/datafiles.md`](?doc=model/datafiles.md) § 5b): `?format=` `netcdf` or `csv`; the JSON record `{path, chart, chosen, curves, marks}` — the selection the chart was drawn from, the chart's name in the chart table, what the person had chosen, each curve `{tag, name, hidden, x, y}` and each threshold `{tag, value}` — one attachment, `<label>.<chart>.nc` or its tables, composed on request, nothing written into the calculation. 400 names what is refused. |
| GET `/api/export/offer` | What a calculation's export takes — `?path=` its folder or a file or folder below it: `offer` — `{calculation, label, forms, asks, doc}`, the forms each with its words (`ncdata.EXPORT_FORMATS`), its kind's asks' rows (`name`, `type`, `words`; a number's `box`, the words its box on the page shows; a flag's `form` and `button`) and its post-processing document, which the page's one Export bar is drawn from and `calculation`, the calculation's folder — or `null` for a path in no calculation or one whose kind exports nothing; refused for a path outside the projects tree, 404 for a path not there, 400 for a description that does not read (its way on said), 500 for a kind whose export does not resolve ([`model/datafiles.md`](?doc=model/datafiles.md) § 5a) |
| GET `/api/transport/describe_attempt` | Classify a picked path as a citation — a finished optimization's run, a structure pair, or a transport calculation's folder to extend — and describe what it would compose. In full: § 5d.1. |
| POST `/api/transport/describe` | The transport calculation's one door from the tab: write the template, `task.json` and `job-request.json`, or refuse. In full: § 5d.2. |
| GET `/api/transport/schema` | The transport tab's TWO surfaces, from the catalogue narrowed to transport ([`engines/transport-tab.md`](?doc=engines/transport-tab.md) § 3), per engine: `?engine=` is required, and an engine that runs no transport — unknown, or known with no backend — is refused saying why ([`engines/transport-tab.md`](?doc=engines/transport-tab.md) § 9); the answer echoes `engine`. `?surface=shared` is the panel that edits the template (every `shared` item outside `setup`, save what the citation asks of the person, drawn required — a pair's pseudopotential directory, `citation_defaults.asked_of_the_person`; with `&junction=` its values are the citation's answers and `source` names where they came from); `?surface=rung` is the per-stage form — what a stage's overrides may hold (`template.why_not_in`: no run setting, no `shared` item, none the stage fixes) — carrying `rungs` (name, one-based index, one-line note) for the tab strip, and `&rung=<name>` narrows it to one stage's tab: the items that stage owns plus the ones any stage may set, each field carrying its `stages`, and what the stage fixes echoed `locked` ([`engines/transport-tab.md`](?doc=engines/transport-tab.md) § 4). Every schema carries `cards` (its cards in drawing order, each with its title and line, `template.cards`); one stage's tab also the stage as its `card_prefix` and `stage_words` ([`web/form-schema.md`](?doc=web/form-schema.md) § 1.3). The bias is not here — it is card 4's own input. With `&reuses=` — a transport calculation's folder, fenced — both surfaces are drawn from that calculation's template, `source` `{kind: "reuses", name}`, and one stage's tab answers `held`, that stage's own overrides there, which the tab starts from ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 11). With `reuses`, the shared surface and the tabs of the stages an extension keeps answer every field `locked` — `{value, why, of, chosen, blank}` (`transport.reuse.Extension.locked`): the value the finished calculation ran with (the stage's own, else its template's stated value, else the default it runs), *the value &lt;name&gt; ran with*, the finished calculation's name, whether a person chose it (the stage's own, or a template value whose source is the person's), and whether nobody gave it a value (a default, or a cited value the person emptied) — the values a new calculation from the junction starts from, a blank one kept blank — drawn, never a control, never collected |
| GET `/api/transport/fit` | The transmission window fitted to a finished calculation's grid ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 8, *A wider window, fitted to the finished grid*): `?reuses=` the finished calculation's folder (fenced), `lo=`, `hi=` the range asked in eV, `finer=` an odd whole number (default 1) → `{ok, words, values}` — `values` the fitted window keyed by the catalogue's window items (`transmission_emin_ev`, `transmission_emax_ev`, `transmission_n_points`; `transport.window.WINDOW_ITEMS`), what *use these* writes into the stage `extend.window` names (`transport.window.fitted` over `transport.reuse.finished_window`); a range or factor that cannot be fitted, or a calculation holding no transmission point done, refused in its words. Read-only; what the Transport tab's and Task setup's *use these* write |
| *(the rename)* | `L-electrode` ↔ `R-electrode` is this calculation's own choice *(user, 2026-10-04)* ([`engines/transport.md`](?doc=engines/transport.md) § 4): `describe_attempt` offers it as `fix: "swap_electrodes"` when the composed labels run the reverse of the usual convention (`L` = low z), describes the citation **with** it on `&swap_electrodes=1` (answering `swap_electrodes` so the tab can withdraw it), and `describe` writes it into the description — the junction slot's `swap_electrodes: true`; compose applies it to the calculation's copy. No route writes the cited run. Consults **no geometry**: whether they *should* be the other way round is the author's call, so the tab warns and this performs. |

**JupyterLab** — owned by [`web/jupyter.md`](?doc=web/jupyter.md):

| Method · Path | Purpose |
|---|---|
| GET `/api/jupyter/status` | The JupyterLab tab's whole state — env installed, process up, answering, and the open notebooks' paths **only when the caller may control it** ([`web/jupyter.md`](?doc=web/jupyter.md) § 5.1) |
| POST `/api/jupyter/start` · POST `/api/jupyter/stop` | **404** with no supervisor to ask (a button that cannot work is worse than an absent one), **403** for a caller who may not run code on this machine, **202** when the signal is delivered, **409** when the supervisor refuses it ([`web/jupyter.md`](?doc=web/jupyter.md) § 5.2) |
| `/jupyter/…` | The notebook itself, passed through to Jupyter on `127.0.0.1` — every method, and the kernel's WebSocket joined — behind the same 404 and 403, **502** when no notebook answers ([`web/jupyter.md`](?doc=web/jupyter.md) § 2, § 6) |

**Jobs** — owned by [`web/tabs.md`](?doc=web/tabs.md) § 4a; the list and the
acts are [`execution/job-system.md`](?doc=execution/job-system.md) § 6.0a's, the
launch § 6.0's there, the account's own jobs
[`execution/scheduler.md`](?doc=execution/scheduler.md) § 6a's. **Every route asks
the gate on running code here**, the notebook's, `admin.refuse_running_code`
([`ops/access-control.md`](?doc=ops/access-control.md) § 2.0): **404** with no
`serve start` supervisor to ask, **403** for a caller who may not run code on
this machine and for a request from another page (its `Origin`). Each act
answers with the lines its verb prints (`said`) and refuses as its verb does,
400 in its words; a job not on file is 404.

| Method · Path | Purpose |
|---|---|
| GET `/api/jobs` | **The jobs on this machine** — `{ok, jobs, said, queue}`. `jobs`: the one entry `molbuilder jobs status` prints, served ([`execution/job-system.md`](?doc=execution/job-system.md) § 6.0a) — every job molbuilder launched from this machine, each job's address as its file holds it ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1), `going` and `said` (`joblist.is_going`), each member's state in the status door's words and its messages' switch (`notify_off`), a queue job's two files, `ended` for a job this read found ended — shown once, its address removed — and `acts`, each act's entry's answer whether it takes the job (`stop`, `notify`, `log`, `forget`), a job this read found ended taken by none; a file that does not read, its path and its words. `said`: what `jobs status` says when no job is on file, which the page shows, else `null`. `queue`: the account's other jobs on this machine's scheduler, `{header, jobs: [{id, line}], said}` — the scheduler's own lines, `said` in its words when the list does not read — or `null` on a machine whose record names no queue. It writes what that entry writes, and nothing else: an ended job's ending into its runs, and its address removed, once, there |
| GET `/api/jobs/<id>/log` | **A job's files** — `molbuilder jobs log <id>`: `?lines=N` (the verb's own when unsaid), `which=` `out` or `err` (both unsaid) → `{ok, said, files: [{path, written, lines}], lines}`, each file's path and its last lines, one not written yet said so; for a run here, `said` names its run's folder; `lines` the whole as the verb prints it, which the page shows. Writes nothing |
| POST `/api/jobs/<id>/stop` | **Stop a job** — `molbuilder jobs stop <id>`: `{dry?}`. `dry: true` → `{ok, shown}`, what it will stop (the calculation, its members, the pid or the job id), nothing done or written; without, it stops it — the question, its *yes* and `stopped` written in the calculation's ledger — → `{ok, said}`, the verb's line. Refused as the verb is: a run waited on at a terminal, a run on another host, a file that does not read (its path named) |
| POST `/api/jobs/<id>/notify` | **A job's messages off or on** — `molbuilder jobs notify <id> off\|on`: `{off}` — it sets each run's `notify-off` through the one door (`runrecord.set_notify_off`), `off` or `on` written in the ledger, → `{ok, said}`, each run it set |
| POST `/api/jobs/<id>/forget` | **Forget a job** — `molbuilder jobs forget <id>`: `{dry?}`. `dry: true` → `{ok, shown}`, as stop shows it; without, its address removed — the question, its *yes* and `forgotten` written in the ledger — → `{ok, said}`. A job molbuilder sees going is refused, naming its Stop |
| POST `/api/jobs/queue/<job_id>/cancel` | **Cancel a queue job molbuilder did not launch** ([`execution/scheduler.md`](?doc=execution/scheduler.md) § 6a, *The account's own jobs*): `{dry?}`. `dry: true` → `{ok, shown}`, lines as Stop's are: the line it will run — the kind's cancel, from where this machine's record says it is; without, it runs it → `{ok, said}`, the line run, or the scheduler's refusal in its words (400). Nothing is written in a ledger: the job has no calculation. A job one of molbuilder's addresses holds is refused, naming its Stop |
| POST `/api/jobs/launch` | **Launch one group, or one failed stage again, through the one entry** ([`execution/job-system.md`](?doc=execution/job-system.md) § 6.0, *From the Jobs tab*): `{dest, group \| stage, mode, plan?, plan_id?}` — `dest` the calculation's folder (fenced, § 2.1), `group` a group *ready to launch* (`launch task --group N`) or `stage` a *failed* one whose next step launches it again (`launch task --stage S`), the `stage` of its row in the ladder's `steps` ([`execution/job-system.md`](?doc=execution/job-system.md), *The next step*) — `mode` `direct` or `submit`. `plan: true` → `{ok, shown, plan_id}`: the plan as the terminal shows it before it asks, and its name; nothing written, the ledger included. Without `plan`, `plan_id` names the plan shown — none is refused, 400, before the entry — and the plan made now is sent if it is that plan, Send the question's *yes* → `{ok, said, job, folder}`: the launch's lines as the terminal prints them, the job's id, and the calculation's folder, which the page announces ([`web/projects.md`](?doc=web/projects.md) § 2). A plan made now that is not the one shown is refused (R-L22); every other refusal is the entry's, 400, in its words with its way on. Both run the entry in a process of its own, as Task setup's prep does ([`web/task-setup.md`](?doc=web/task-setup.md) § 11.2) |

**No module-doc home — documented in full in § 5:** the app-level routes
(`/api/health`, `/api/backends`, the tab pages), the build check routes
(`/api/build/preflight`, `/api/structure/analyze`), `/api/checkpoint/*`,
`/api/system/load`, `/api/docs/*`, `/api/admin/rate_limit/*`, and the optional
auth routes.

## 5. Full reference — the un-owned routes

**App-level** — `GET /` (redirect to the landing tab); `GET /molbuilder`,
`/structure-optimization`, `/spectrum-calculation`, `/transport-calculation`,
`/task-setup`, `/jobs`, `/results`, `/this-machine`, `/documents`, `/jupyternb` (tab
pages); `/molview-demo` (the MolView component's demo page);
`GET /api/health` → `{ ok, version }`;
`GET /api/backends` → `{ ok, available, auto_name }`;
`GET /vendor/plotly.min.js` (the Plotly bundle, 404 if absent).

**Build checks** — the live settings check and the charge-and-spin card, each
taking the structure envelope and returning `{ ok, … }`:

| Method · Path | Body → response |
|---|---|
| POST `/api/build/preflight` | `{ structure, params, engine, calculation, dest? }` → the pre-run validation report (pseudos + config gates), the kind's own science composed in; `dest`, the sidebar's folder a Send would write into, is what SIESTA's pseudopotentials are checked against, the files there first, as the hand-over checks them ([`web/handover-procedure.md`](?doc=web/handover-procedure.md) § 2.2) |
| POST `/api/structure/analyze` | **In:** the envelope `{structure}` the page would hand over — the one its viewer holds, the live preflight and the hand-over send — with `kind` (`optimization` · `vibration` · `transport`, stated by every tab; a request with none is refused) and `forms`, `{<engine>: {net_charge, spin_treatment, unpaired_electrons, method}}` as each form says them. **Out:** the facts — `n_atoms`, `metals`, `metal_hints` — `engine_words`, each engine's name as the card heads its state (the engine table's `words`), and `state.<engine>`, the `ElectronicState` the one class resolves for that form's own items ([`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md) § 2a): each item `{value, source, why, said}`, with `n_electrons`, `finite` and `recommended` — a method the form leaves blank (as the config door reads a blank, `stated_params`) is the catalogue's, its source `default`, said *not chosen* (`template.SOURCE_WORDS`), never `stated` ([`web/form-schema.md`](?doc=web/form-schema.md) § 1.1). With no `forms`, every engine the kind has a part on in the kind table is answered with every item blank; a form for an engine that does not run the kind is a 400 naming who does. The chemistry card (`lib/chemistry.js`) and each form's chip (`lib/detection-chip.js`) read `state.<engine>`. |

**Checkpoint** — the run-history panel's six routes
(`blueprints/checkpoint.py`). What the panel does with them is
[`execution/checkpointing.md`](?doc=execution/checkpointing.md) § 5; the
rules they keep are that chapter's § 11.
Each goes through `checkpoint.Repo`, the class the CLI goes through.

Every route takes the folder as `path` and fences it at the route (§ 2.1,
`checkpoint._resolve_path`): missing from the body or outside every allowed
root → **400**; a folder not there → **404**, and a path that is not a folder
→ **400**, the one must-exist answer (`files._existing`). The four that need a history answer **409** for a folder
without one, in the module's words (`checkpoint.NotACheckpointFolder`, the
command line's too): the folder, and the command that gives it a history. A refusal lands
in its bucket by class (§ 1): what a person resolves is an **advisory** — 200,
`ok: false`, the message as `error` and as one error-severity issue in `issues`
and `errors_only`, its `where` naming what to answer; a name or tag that names
no state is **404**; an archive or a state's record of one that does not
verify is a file its reader cannot read, the edge's **400** in its words
(§ 1); every other refusal — git missing, a copy corrupt as it is made — and
any crash is **500**.

A **state** crosses as `{id, short, note, parent, parent_short, at, archive,
calculation, tags}` — the contract's vocabulary ([`execution/checkpointing.md`](?doc=execution/checkpointing.md) § 5),
`archive` the state's `Manifest-SHA256`; `short` and `parent_short` the two
ids shortened by the one rule (`checkpoint.short_id`) — the panel never cuts
an id itself.

| Method · Path | Request → answer |
|---|---|
| GET `/api/checkpoint/state` | `?path=`, and `deep=1` (also `true`, `yes`, `on`) to compare content rather than size and timestamp → `{ok, path, is_calculation, initialized, standing_at, clean, changed, added, deleted, unsaved, ignore_edited, checked}`: whether the folder is a calculation's root (`calcdirs.where`), whether it has a history, the state it stands at (or `null`), the restore check's three lists — changed, added, deleted ([`execution/checkpointing.md`](?doc=execution/checkpointing.md) § 11, A5) — and their union, whether `.gitignore`'s generated block differs from what this molbuilder generates, and `checked` — `"content"` or `"size+timestamp"`. A folder with no history is an answer (`initialized: false`), not a refusal. The panel's read on directory-enter and on Refresh; never polled |
| GET `/api/checkpoint/list` | `?path=`, `limit=` (a whole number, not negative; else 400) → `{ok, path, standing_at, states, tags}` — the states newest first, the tags as `{name, state, note}` |
| POST `/api/checkpoint/init` | `{path, engine?, note?, calculation?}` — `note` defaults to `set up`; `engine` is recorded as the folder's engine when the folder records none, on a folder this makes a checkpoint folder or one that already is ([`execution/checkpointing.md`](?doc=execution/checkpointing.md) § 4) → `{ok, path, already: false, calculation, state}`, the first state; on a folder that already has a history, `{ok, path, already: true, calculation, standing_at}`, after naming it with `calculation` if it had no name ([`execution/checkpointing.md`](?doc=execution/checkpointing.md) § 11, L3: every state carries a note, and names its calculation). Advisories: several independent calculations in the folder (`where: "path"`), a name needing repair (`where: "calculation"`) |
| POST `/api/checkpoint/save` | `{path, note}` → `{ok, path, changed, state}`; `changed: false` and `state: null` when nothing changed. Advisories: no note, never defaulted ([`execution/checkpointing.md`](?doc=execution/checkpointing.md) § 11, L3; `where: "note"`), a name needing repair (`where: "calculation"`) |
| POST `/api/checkpoint/tag` | `{path, name, note, at?}` — `at` defaults to where the folder stands → `{ok, tag: {name, state, note}}`. `at` naming no state → 404; git missing → 500; the person's own input refused — no name, no note, a name already in use — is an advisory (`where: "tag"`) |
| POST `/api/checkpoint/restore` | `{path, state, force?}` — no `state` → 400; else → `{ok, path, state}`, the state restored. Unsaved work without `force` is an advisory naming every file (`where: "unsaved"`); a state or tag that does not resolve → 404; a target whose archive does not verify → 400, in its words (§ 1) |

**System** — `GET /api/system/load` → `{ ok, data: { cpu_pct, ram_pct, gpus, gpu_error, … } }`,
the 1 Hz load strip's source. An empty `gpus` list has two causes, so the
snapshot also carries `gpu_error`: `null` when this host has no `nvidia-smi` to
ask, and the reason as a string when `nvidia-smi` is there and could not answer
([`web/results.md`](?doc=web/results.md) § 6.3).

**Docs** — `GET /api/docs/read` (one markdown doc; also serves the
whitelisted root `../README.md` / `../LICENSE`, and composes the four indexes,
`index/routes.md`, `index/modules.md`, `index/files.md` and
`index/references.md`, from the code each time — [`web/tabs.md`](?doc=web/tabs.md)
§ 5.6), `GET /api/docs/toc` (the sidebar tree from `docs/toc.json`, with the
server's own Indexes folder before the archive; auto-discovers new domain docs
and best-effort persists the repaired tree — read-only installs are served
from memory), and `GET /api/docs/img/<path>` (images only, contained to
`docs/img/`) — what the Documents tab reads.

**Admin** (admin-gated) — `GET /api/admin/rate_limit/status` (the blocked-IP
list) and `POST /api/admin/rate_limit/clear` (unblock an IP, or
`{ "all": true }` to wipe).

**Admin — server reload** *(2026-08-03)*. `GET /api/admin/reload/available` is
**always registered** and answers a signed-in caller `200 {available: bool}`
(with sign-in configured, a caller with no session gets the sign-in gate's
`401` first, as at every route the gate guards): "no" is not a
refusal, it is the honest state of a server started without a supervisor or of a
session that is not an admin's, and a page that got a `403` here could not tell
"you may not" from "the server is broken". `POST /api/admin/reload` restarts the
process; it is **registered only when a supervisor is running** — without one it
does not exist, `404`, so a misconfiguration reads as "the button is missing",
never as "anyone can restart the server" — and it answers a caller who is not
an admin `403`. Who counts as an admin comes from the top-level `admin.emails`
list, and **absent or empty means anyone who can sign in**; see
[`ops/access-control.md`](?doc=ops/access-control.md) § 5 (who is an admin) and § 6 (the reload route).

**Auth** (only when an `auth` config is present) — `GET /login`,
`/login/<provider>`, `/oauth-callback/<provider>`, `/cas-callback/<provider>`,
`/logout`. Deployment concern; see [`ops/access-control.md`](?doc=ops/access-control.md)
(the sign-in flow) and [`ops/deployment.md`](?doc=ops/deployment.md).


## 5a. The spectrum load, in full — `POST /api/spectra/load`

The § 4 row points here. The request is `{path}` and, optionally, the asks below;
the answer is `{ok, results, run, phases}` — `results` the result served whole, the
page's constants and each view asked, `run` how the run the file belongs to is
doing, `phases` where each phase stands (`api_spectra_load`). Every refusal is a typed error with a `kind`
(*What it refuses*, after the answer).

| ask | what it asks | where its answer is |
|---|---|---|
| `path` | the `.spectra.json` to read, fenced inside the tree | the whole result |
| `temperature_k` | the temperature each mode's thermal spread is served at | each mode's `thermal_spread_amu12_ang`; `results.temperature_k` |
| `frameset_state` | the *Write frame set…* dialog's state, `{temperature_k?, quanta?, mean_quanta?}` | each mode's `frameset`; `results.frameset_state` |
| `infrared` | `{direction?, partition?}` | `results.infrared` and the infrared fields beside it |
| `relative_threshold` | the share of the strongest real mode's strength a mode is called active above | each mode's `ir_active`, `raman_active`, `activity_class`; `results.relative_threshold` |
| `raman` | `{excitation_nm, broaden_ev?}`, for a SIESTA result on the optical route | `results.raman`; `results.raman_stages` |

**The answer, part by part:**

- Read the `<label>.spectra.json` the Results tab's dropdown picked — `{path}`, the one road a result reaches the page by ([`web/spectra.md`](?doc=web/spectra.md) § 7), fenced inside the tree — into typed results, served whole: the force constants among them (`hessian_eh_per_bohr2`, [`engines/vibration.md`](?doc=engines/vibration.md) § 6.2 — some 25 characters a number, about 2 MB of JSON at 100 free atoms), which no page reads, a route serving its door's answer whole;
- with `temperature_k`, each mode served its `thermal_spread_amu12_ang` at it, `results.temperature_k` the temperature said back ([`web/spectra.md`](?doc=web/spectra.md) § 4.1);
- each mode's `frameset` — the motion toolkit's readout (`vibration_frames.readout`) on the result's own modes: `{state, mean_quanta, spread_amu12_ang, spread_over_zero_point, outermost_move_ang: {"3": …, "5": …, "7": …}, outermost_words: {"3": …, "5": …, "7": …}, straight_line_stretch: {"3": …, "5": …, "7": …}, holds, beyond_harmonic}`, `holds` its quanta and spread in the words the command line prints (`vibration_frames.readout`, the one wording), the state in its chain's words (the mode's state's, `vibration.ModeDistribution.words`), its mean number of quanta, its spread, that spread against its zero-point one and the outermost frames' largest atom move for each frame count the doors offer, `outermost_words` that move in the frames' own sentence for each count (`vibration.Frames.outermost_words`, which the dialog's note shows as served), `straight_line_stretch` the bond check's line for each frame count — the largest straight-line stretch against its bond's zero-point width, the sentence where it exceeds it ([`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 4.1; each `null` for a vibration with no bond a mode can move), `beyond_harmonic` the words where the state's quanta put more than 1 eV into the mode (`vibration_frames.HARMONIC_LIMIT_EV`), else `null`;
- `null` for an imaginary mode — at `frameset_state` when asked — the *Write frame set…* dialog's state, `{temperature_k?, quanta?, mean_quanta?}` — else at the thermal state at the record's temperature, `results.frameset_state` the state said back, none where neither is stated or the result holds no geometry yet ([`web/spectra.md`](?doc=web/spectra.md) § 4.3);
- a temperature that is not a number of kelvin, 0 or more, is a 400, `kind` `ask`, the animation's box named by its label (`oscillator.checked_temperature_k`; *the Temperature … K box*, `blueprints.spectra.TEMPERATURE_BOX`), and so is a `frameset_state` naming no state, a key it does not take (naming the one it is close to), two states at once, or a value the doors refuse (`vibration_frames.read_state_ask`, made a chain by `doors_chain`), the dialog's box named by its label (*the Quanta n box*, `blueprints.spectra.FRAMESET_BOXES`) —
- with `infrared: {direction?, partition?}` (`x`/`y`/`z` or three numbers, z when unsaid; `hirshfeld`/`voronoi`, Hirshfeld when unsaid; read by `spectra.infrared.read_ask`) — the same defaults when no `infrared` is sent — answered where it applies ([`web/spectra.md`](?doc=web/spectra.md) § 3.2): `results.infrared_source` says where the result's infrared comes from — `charges` (SIESTA, the free atoms') or `dipole` (PySCF, the whole system's stored dipole change) — and `results.infrared_orientation` `held` or `free` (`orientation_of`);
- `results.infrared` the view, from the one door `spectra.infrared.infrared_view_of` — a charges result's with every load, a held dipole result's along the direction, a free one's never (its column the file's) — per mode `intensity_km_mol` and beside it its words (`intensity_km_mol_words`, `activity.words_beside`, as the page shows it), `relative`, `ir_active` (its mark at the share asked, `null` with no real mode's strength to judge by), `dmu_dq_e_per_amu12` and `charge_moved_e_per_amu12_ang` (null for a dipole view), the view's `cut`, in the Raman view's `cut`'s shape (below), its numbers in km/mol — its `source`, `orientation`, `direction` (null for a free molecule) and `direction_words`, the direction as every page names it (`spectra.infrared.direction_words`: an axis by its name, a vector by its normalised components to three decimals, `""` for a free molecule), `partition` and `partition_words`, SIESTA's table's word for it (`""` for a dipole view), `atoms_label` (*the free atoms*, or *the whole system* for a dipole view) and `atoms`, those atoms by user index;
- for a result that carries no infrared, `results.infrared_absent`, why, from the result's own facts and its run's state — *not computed yet* only where its phase is underway or still to come, as `phases` answers it (`no_charges_reason`);
- `results.infrared_asked`, whether the run asked for its infrared, read once from the result's own facts (`spectra.infrared.asked`, [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 8) — the page's columns, CSV, sentence and summary read it;
- `results.ir_route_words` and `results.raman_route_words`, how the result's strengths were obtained, each route in the run summary's words (`spectra.methods.IR_ROUTE_WORDS`, `raman_route_words`, the route wording's one home; [`web/spectra.md`](?doc=web/spectra.md) § 9b.3);
- `results.raman_optical`, whether its Raman is SIESTA's optical calls' (`spectra.raman.has_optical_route`), and `results.raman_none_computed`, whether a Raman asked computed none (`spectra.raman.none_computed`) — what the page's switches read, never the route's word;
- a view the result cannot give — a partition it does not state, no stored vector — is `results.infrared_said`, the refusal in its words, and the result still loads;
- a malformed `infrared` — not that shape, another key, a value of another kind, a direction or a partition the door does not know, a direction that is not three numbers by the one reading of a number (`units.finite_number`) — is a 400, `kind` `ask`;
- with `relative_threshold`, the share of the strongest real mode's strength a mode is called active above (read by `spectra.activity.read_share`, its rule [`engines/vibration.md`](?doc=engines/vibration.md) § 6.6's; a share it refuses a 400, `kind` `ask`, its box named by its label, *the Active above … of the strongest box*), each mode's `ir_active` and `raman_active` — the marks the page shows: a view's where one is shown (the infrared view's; the Raman view's, `null` for a mode it was not computed on — the table across the stages' where it is served), else the mode's own at it (`derived.activity_classes`) — and its `activity_class`, the class the two make (`activity.marks_and_class`; the rug's colour, [`web/spectra.md`](?doc=web/spectra.md) § 2) — the file's own, at the default, untouched — and beside each mode's `ir_intensity_km_mol` and `raman_activity_a4_amu` its words (`<key>_words`, `activity.words_beside`, `null` for a number not computed), and the infrared and Raman views' marks with it, `results.relative_threshold` the share said back ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.6);
- each probed mode served its `probe` — the PySCF probe's record and its views, `vibration.Probe.to_wire` ([`web/spectra.md`](?doc=web/spectra.md) § 3.1), none for a mode not probed — the bonds no page reads not served (a script's `v.bonds`, `m.bond_stretches`) — and, for a result holding a geometry, each mode's `motion_share_by_element`, the mode's own sums of its free atoms' shares (`vibration.Mode.motion_shares`), and its `swing`, what the line under the mode box says of its size ([`web/spectra.md`](?doc=web/spectra.md) § 4.2): `{largest_move_per_q, largest_move_per_display, nearest_neighbour_ang, nearest_word}` — how far the atom that moves most goes per unit of each pairing's amplitude (`vibration.largest_move` on the canonical and the display rows), and that atom's (`vibration.most_moving_atom`) nearest neighbour's distance — along each axis the result's engine repeats, by its nearest image (`cell.nearest_image`), the atom's own copies among them — and its word, *bond* within `blueprints.spectra.BOND_LIKE_ANG`, else *nearest contact* (`null` both for one atom in no repeating box);
- `results.frozen_atom_idxs`, the held atoms as the reader read them;
- `results.held_said`, each held label's share of them in words (`Structure.held_labels_words` on the result's structure — *1 frozen_atoms, 1 frozen_for_spectrum*), `null` before the file states its structure or where it holds none, shown by the run summary beside its *Free / frozen* counts ([`engines/vibration.md`](?doc=engines/vibration.md) § 2.3a) —
- with `raman: {excitation_nm, broaden_ev?}` (a SIESTA result whose `raman_route` is `optical`; the width the run's own when unsaid; read by `spectra.raman.read_ask`), `results.raman` the view from `spectra.raman.raman_view` — the laser, the width asked and the run's, each as shown (`broaden_words`, `run_broaden_words`, by `raman.width_words`), `ê`, `δ`, the equilibrium `α` at the laser and static, per mode `strength_laser_a4_amu`, `strength_static_a4_amu`, each beside its words as the page shows it (`strength_laser_a4_amu_words`, `strength_static_a4_amu_words`, `activity.value_words`, as `broaden_words` is the width's), `dalpha_dq_*`, `relative`, `state` and `why`, `direction_words` (the infrared's one wording, which the page names the direction by, its chart export's record too) and `direction_name` (the axis's name or `""`, a script's), the Raman step ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2) — the view's `step` (`{rule, zero_point_fraction}`) and `step_words`, its one wording — per mode `largest_move_ang` and `raman_active` (`null` with a side not done, and with no real mode's strength to judge by), `cut` — its keys [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2's, `relative_threshold` the one asked, `words` the sentence the page shows as served, `cut_a4_amu` `null` with no real strength — and `band`, `{holds_a_band, found}`, `found` the rule's word, `null` while no strength is computed: what the chart's Raman lane draws by (`activity.ChannelCut.band`) — a view the result cannot give (its refusals, [`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 2) `results.raman_said`, the result still loading, a malformed ask a 400, `kind` `ask`, the laser and the width named by their boxes' labels (*the Laser wavelength (nm) box*, *the Electronic broadening (eV) box*);
- a view shown adds its sentence to `results.methods_text` and its citation to `results.bibliography_keys` ([`web/spectra.md`](?doc=web/spectra.md) § 3.3);
- for a result whose Raman is SIESTA's optical route, `results.raman_step_words`, the step its calls were pushed by in its one wording (`spectra.raman.step_words_of`), a view shown or not — the run summary's;
- for the first stage's shown run of a SIESTA vibration with *Refine Raman* stages, or a refinement's run whose force constants are that run's, beside the view, where that view is given, `results.raman_stages`, the Raman across the stages at the laser asked (`spectra.raman_stages.raman_stages_of`, its `to_wire()`): `excitation_nm`, `first`, `stages` — each `{stage, run, force_constants_from, merged, apart, cutoff_ev, cutoff_words, said, step_words, broaden_ev, run_broaden_ev, broaden_words, run_broaden_words, cuts, state, detail, its_run_words}` — the last three where its run is not *complete*, [`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2, `its_run_words` the two said beside the stage in the one wording (`job.its_run_words`), which the page draws — `cuts` `{cuts_ev, cuts_words, moves, moves_words, gap_ev, gap_words, why}` — `modes`, each the view's row of the stage with the finest cutoff that computed it, with its `stage`, `cutoff_ev` and `others`, each `{stage, cutoff_ev, strength_laser_a4_amu, strength_laser_a4_amu_words, state, why}`, the merged column's `relative` and `raman_active` judged once, and the column's `cut` and `band` — the cut `results.methods_text` states — `pending` and `failed`, each `{stage, state, detail, words}`, `attempt` where it has a run, `words` the sweep's (`displacement_sweep.row_words`);
- a table that cannot be composed, `results.raman_stages_said`, the result still loading ([`web/spectra.md`](?doc=web/spectra.md) § 3.3);
- `results.infrared.band` and `results.bands` — `{ir, raman}`, each `{holds_a_band, found}` on the file's own values, or `null` for a channel no mode states (`derived.channel_bands`) — what each chart lane draws by, the view's where one is shown (the Raman lane's the table's, where served);
- `results.constants` carries `engine_words`, the engine table's names, which the run summary's *Engine* line says the result's engine by ([`web/spectra.md`](?doc=web/spectra.md) § 6), `default_relative_threshold`, the share the marks are taken at when none is asked (`activity.DEFAULT_ACTIVITY_SHARE`, the share's box's greyed text, [`web/spectra.md`](?doc=web/spectra.md) § 2.1), `frameset_nodes`, the frame counts the doors offer (`vibration.OFFERED_NODES`), `frameset_boxes`, the *Write frame set…* dialog's boxes by their labels, keyed by the argument each value is sent as (`blueprints.spectra.FRAMESET_BOXES`, which the dialog draws and the routes' refusals name each box by, [`web/spectra.md`](?doc=web/spectra.md) § 4.3), and `weight_from_line` and `weight_from_raman_for`, the words a mode's weight comes from (`spectra.selection`, which the weight cells and the CSV say, [`web/spectra.md`](?doc=web/spectra.md) § 3.4), beside the unit conversions (the deck computes; the tab only loads) —
- with `run: {state, detail, completeness, its_run_words, live, engine_elapsed_s}` for the run the result belongs to (`runstatus.run_answer`) — `completeness` what its result is fit for (`job.completeness_of`, [`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2), `its_run_words` its state said beside the file in the one wording, its joiner with it (`job.its_run_words`: *; its run: running* for a run still going, *; its run: failed -- ⟨its detail⟩* for one that is not), which the run summary's Raman line draws where `completeness` is not `complete` — read before the file's last read when the run is no longer live; a result in no run is refused (below), so the load's `run` is never `null`: the viewer follows while it is live, or while a stage it shows a weight column for is (`raman_weights.stages[].live`; [`web/results.md`](?doc=web/results.md) § 4.1).
- with `phases: {each: {<phase>: {standing, said, yet}}, underway, whole}` — where each of the five phases stands (`relaxation`, `frequencies`, `raman`, `ir`, `es`, in the order a run takes them), from the result and its run's state by the one door (`spectra.results.phases_of(results, run_state).to_wire()`, [`engines/vibration.md`](?doc=engines/vibration.md) § 4.9): `standing` one of `held`, `underway`, `to come`, `not held`; `said` the phase as the page draws it — `running` where it is underway, else its flag where held (`complete`, `not requested`), else `empty`; `yet` whether it is underway or still to come, what a sentence says *yet* of; `underway` the phases underway, in order — none where the run is not `running`; `whole` whether every phase is held. The page draws it — its phase dots, status line and *yet* words — and works none of it out ([`web/spectra.md`](?doc=web/spectra.md) § 3.1, § 7);
- On a SIESTA vibration, with or without a laser, `results.raman_weights`: `{stages: [{stage, file, run, live, modes, said}]}` — each stage the shown result shows a weight column for ([`web/spectra.md`](?doc=web/spectra.md) § 3.4), its `raman-order` below the calculation (`01_freq/raman-order`), which the confirm names, its newest run's folder name (`run-1`; `null` for a stage not launched), whether that run is live (`false` for a stage not launched), and each mode `{index_1based, weight, weight_from, raman_for, state, place}`: the weight its run reads (its line's, else *Raman for*'s), where it comes from (*its line*, *Raman for*), the weight *Raman for* gives it, what happened to it in that run, and its place (`next`, `2`, …, `off`; `null` for a mode with no call to come — done, its last call running, or failed while its run goes); a stage that gives no modes `modes: []` and `said` why — composed by `spectra.raman_stages.weights_of` ([`engines/vibration-raman.md`](?doc=engines/vibration-raman.md) § 3).
- Absent for a result whose stage plans no optical call (a PySCF vibration's; Compute Raman off); weights that cannot be composed are said in `results.raman_weights_said`, the result still loading.

**What it refuses** — the asks are read first, before the file (`api_spectra_load`);
then the file, each of its reader's refusals mapped to one `kind` (`_err_load`):

| refused | status, `kind` |
|---|---|
| an ask: the temperature, a view's ask, the share, the dialog's state — each box named by its label ([`web/spectra.md`](?doc=web/spectra.md) § 2.1) | 400, `ask` — and `ask` the key the refused value was sent as: `temperature_k`, `relative_threshold`; inside a view's ask the one its reader refused, named on the reader's refusal (`spectra.raman.RamanError`, `spectra.infrared.InfraredError`: their `key`) — `excitation_nm`, `broaden_ev`, `direction`, `partition` — or `raman`, `infrared` for an ask refused whole (not an object, another key); `frameset_state` for the dialog's state, refused on its own or for one of the result's modes |
| no `path` | 400 — the result is the file the Results tab's dropdown picked; a path outside the tree is the fence's refusal (§ 2.1) |
| a file not there (yet) — the run has not written it, or the path is wrong | 404, `not_found` |
| a file that is not one JSON object in UTF-8, or holds `NaN` / `Infinity` | 400, `malformed` |
| a field of the file that does not read, or modes that do not read — a mode the frame-set readout refuses where no dialog state was asked among them | 400, `field` |
| a result older than its version floor — its version 9 ([`engines/vibration.md`](?doc=engines/vibration.md) § 6.1) — or stating no version | 400, `parse_error`, in its reader's words with its way on |
| any result file but one at its run's root (`vibration_frames.result_in_its_run`, [`engines/vibration-frames.md`](?doc=engines/vibration-frames.md) § 1) | 400, `parse_error`, its way on: the run's folder, or the file read as a record |

A result of another version, from the floor up, is read by key, its version
said in `X-Molbuilder-Said` ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b).
`ask` is the one kind the page puts a remembered value back on, and it puts back
that one value alone ([`web/spectra.md`](?doc=web/spectra.md) § 7).

## 5b. Task setup's routes in full

The § 4 rows of the four longest Task setup routes point here; the page that asks
each is [`web/task-setup.md`](?doc=web/task-setup.md).

### 5b.1 `POST /api/task-setup/save`

Request, answer and refusals:

- Body `{dest, text, request_text, read_as}` -- the two buffers as edited, and `read_as: {task, request}`, the SHA-256 of each file's bytes as the page read them (`null` for one that was not there).
- **A file changed on disk since is never written over**: one whose bytes differ from `read_as` is refused, `409`, nothing saved or written, naming the file; a body with no `read_as` is refused, `400` ([`web/task-setup.md`](?doc=web/task-setup.md) § 8).  Validate a description through `task.from_text` and its job request through `job_request.from_text` ([`execution/job-request.md`](?doc=execution/job-request.md) § 7), save the folder's state (`checkpoint.save_before`, the function prep calls: [`execution/checkpointing.md`](?doc=execution/checkpointing.md) § 9) and write both, `task.json` and `job-request.json`; the answer's `saved` names the state and its note, and a state that cannot be saved refuses the write (409).
- A **content-aware door**, for the same reason `/api/structure/save` is one: a browser-authored schema-stamped file the loader would reject is the save-then-reload trap.
- It reports a hand-over rather than deleting it — moving bytes is the file layer's job.
- **Refused with 400**: a body with no folder, no description or no job request; a record its reader refuses — among them a shape other than the one layout's, `hierarchical` ([`engines/stages.md`](?doc=engines/stages.md) § 6.7), by name; a description or job request that fails its own preflight, with its `findings`.
- **Refused with 409**, nothing saved or written: a folder describing another calculation (another run id); a calculation its readers refuse, in their words — the folder answer's `refused`, a template its door or its reader refuses among them, the file named — and, Save being the acting verb `describe`, a template a later molbuilder wrote, or one holding a retired item at a value that decided the run, each with its way on ([`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b); a launch record that does not read, in its reader's words; and a state that cannot be saved.
- **Nothing that has run refuses a Save** ([`web/task-setup.md`](?doc=web/task-setup.md) § 8): the answer's `ran` says, a sentence each, what the description means for each stage that has run — changed in what it computes, its run card alone, taken out, or its group's members changed — against what its prep recorded (`ready.changed_after_run`), `[]` when nothing that ran differs.
- **500**: a record that could not be written.
- **Nothing to save**: records that are the folder's own, each read by its reader, answer `{ok, unchanged: true, saved: null, wrote: [], said}` — no state saved, nothing written ([`web/task-setup.md`](?doc=web/task-setup.md) § 8)

### 5b.2 `POST /api/task-setup/prep`

Request, answer and refusals:

- **Run `prep task` for the groups picked** — `groups`, a list of the job request's group numbers, each group one job (`stages` for `prep bench`, one stage) — the ONE entry the terminal runs (`jobset/prep.py::prep_task`, [`execution/job-system.md`](?doc=execution/job-system.md) § 5.0), for the machine named in `target` (a record name, or `this` for the machine the server is on; none for a calculation already set to its machine, whose own copy of the record answers — the tab sends none then).
- A field that is not a string, or `groups` that is not a list of numbers (`stages`, of names, for a bench), is refused, 400.
- **The answer is `{ok, above, answers, plan_id}`**: `above` what the whole prep says once above its stages — `findings` every stage said alike, and `lines`, as the terminal prints them (`prep.prep_said`) — `plan_id` the plan the pick makes together, and `answers` each picked stage's answer, in order: `stage`, `lines` (this stage's own lines, as the terminal prints them; a preview's said as what it would do), `findings` (the description's preflight's notes, each `Issue.to_json`) and `deck_findings` (what each deck's checks said, one of each) that `above` does not say, `dirs` (the folders this prep's jobs run in) and `machine` (the machine it is prepared for, in the tab's word: the one named, else the one the calculation's copy of its record names).
- What comes next is the card's own list ([`web/task-setup.md`](?doc=web/task-setup.md) § 11).
- The save is the entry's own and asks nothing (§ 5.0, checkpoint 5).
- A group prepared and never launched is prepared again, whole; a launched one is prepared again for its job request, each deck the same calculation as its runs ran, and refused otherwise, naming its way on ([`execution/job-request.md`](?doc=execution/job-request.md) § 5; [`execution/job-system.md`](?doc=execution/job-system.md), *How the checkpoint supports you*).
- **A prep cut short by a write that failed** — a full disk, a folder it may not write — **is a 500**, its `error` the sentence prep says (the file, and the state saved before it as the way back), how far it got in the ledger ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.0, checkpoint 6).
- **A refusal is a 400 carrying what the entry had found**: `error`, `findings` and `notes` — a refused prep wrote nothing ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.0, agreement 3) — a prep of the calculation still running among them ([`execution/job-system.md`](?doc=execution/job-system.md), *Every refusal, and its way on*, R-P24: one prep of a calculation at a time).
- **The prep runs in a process of its own** ([`web/task-setup.md`](?doc=web/task-setup.md) § 11.2): one that ends without an answer is a 500, *the prep ended without an answer* — a launch's, *the launch ended without an answer* — with the last line it wrote.
- A bench that does not state its grid is refused naming what to state, as on the command line.
- What a stage continues from is its first launch's, where `--from` / `--cold` are said ([`execution/job-system.md`](?doc=execution/job-system.md), *The task*, *What a stage takes, and when*). `plan: true` is the entry's **preview** ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.0): the same answer, stopped before the save, with `preview: true`, `plan_id` (the plan, named — `Plan.identity`) and `writes` (every file it would leave, from the calculation) — `launch` (`header`, the `.sbatch`'s `#SBATCH` lines, and `run_script`, the run script's stated counts — [`execution/architecture.md`](?doc=execution/architecture.md) A13, each `{name, value}`: the catalogue item and the value the script carries, which the page names by its label) on every run's answer, and `group` on each member of a group of several (`null` for a group of one; on a Prep's answer too): the group's one job — `number`, `members` in order, `launch` (`{header}`: that header's `#SBATCH` lines, which its first launch sends rather than a member's own) and `writes` (the files the group adds) — or the refusal prep would give, a 400, with nothing saved, written or recorded;
  - so nothing is prepared unseen, the rule the launch door keeps ([`execution/submission.md`](?doc=execution/submission.md) S4).
- **A Prep names the preview's plan** (`plan_id`) and is refused when the plan it makes now differs — the folder, the machine's record or a library file it takes, or molbuilder itself, changed between; a Prep naming none is refused, 400, before the entry (nothing is prepared unseen; [`execution/job-system.md`](?doc=execution/job-system.md) § 5.0, R-P14).
- The description, the groups — numbers the description holds — and the machine are the entry's to resolve and refuse, as at the terminal.
- **Prep here, launch on the Jobs tab**: prep writes files and can be run again, while a launch spends a queue slot, one job at a time, so Task setup's door prepares and launches nothing; the launch's door from a page is the Jobs tab's (`POST /api/jobs/launch`, § 4), beside the terminal ([`execution/job-system.md`](?doc=execution/job-system.md) § 6.0).
- Refusals come back as the reader's own words with 400 — a browser that repaired one would be the second, drifting decider.
- Why a browser may trigger this at all when [`execution/project-layout.md`](?doc=execution/project-layout.md) § 2.2 says the deck cannot be finished in the browser: that section constrains whose FACTS the deck is rendered from, and a named record supplies the machine half.
- Each answer carries `unchanged` — a stage of a group already as this prep plans it, the sentence it is said with, nothing written for it ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.0, checkpoint 2a); a pick whose every group has nothing to write answers no `plan_id` and saves no state

### 5b.3 `GET /api/task-setup/folder`

Every part of the answer:

- **What is this folder?** — Task setup's one per-directory answer, so the page is a function of the folder rather than of twelve calls landing in whatever order they land ([`web/task-setup.md`](?doc=web/task-setup.md) § 2.1).
- Carries the description or the hand-over (and so the `mode`) — the hand-over as its reader read it, `{error}` in its words for one that does not read, is of another schema, lacks a key its proposal is built from, names a kind on an engine the kind table does not hold, or proposes a description or job request their readers refuse — which the page refuses the folder with ([`web/task-setup.md`](?doc=web/task-setup.md) § 9a);
  - `refused` — the words a calculation's readers refuse it with (a template its door or its reader refuses — two templates, one that is no TOML or of another schema — the file named), or null, which the page refuses the folder with and Save answers `409` with ([`web/task-setup.md`](?doc=web/task-setup.md) § 8) — a record of another version is read by key, what it holds without said in the answer's `X-Molbuilder-Said` (§ 1);
  - the description's job request, `request` -- as its reader read it (`job_request.of`), `{error}` in its words, or null when the folder holds none;
  - `proposed` — what a Save would write that the folder does not hold yet, each record's text as its writer writes it (`persist.json_text`), which the page shows and saves, assembling none ([`web/handover-procedure.md`](?doc=web/handover-procedure.md) § 5): a hand-over's description and job request, `{task, request}`, the hand-over completed and read by the description's and the job request's readers;
  - a description's job request when it has none, `{task: null, request}` — the one a description written before 2.27.0 held, read where it was (`job_request.before_its_own`, [`execution/job-request.md`](?doc=execution/job-request.md) § 8), else its stages numbered by the one rule a new calculation is (`group.default_groups`, § 7);
  - else null;
  - the records' names (`task_name`, `request_name`, `handover_name`), so the page spells none;
  - the template's values, the provenance block, the runs launched, the folder's file names, `structure_pair` — the geometry the description names and its sidecar by the pairing rule (`sidecars.molstruct.sidecar_path_for`), or null, so the page names neither — `continue_from` — for each stage that continues from another by default, the launch's own answer (`continuation.continue_from_choices`, [`web/task-setup.md`](?doc=web/task-setup.md) § 11): `from_stage`, the stage it continues from;
  - `by_default`, its default in words — before its first launch that stage's newest run, once it has run its own latest run (`continuation.relaunch`) or no run;
  - `default`, that default with its `line` (what the run says it converged, in the status column's words), or `refused`, why its launch would refuse it, whole;
  - `runs`, each launched run of the stage it continues from with what it was (`what`) and what a launch naming it would take, its `line`, or why that launch would refuse it, `refused`, whole (`ready.first_launch_takes` with `from_attempt`);
  - and `cold`, the calculation's structure (`--cold`), `{said, line}` in the one composer's words (`runrecord.no_run_said`) — `groups` — `{groups}`: each group's `number`, `members`, `state` (`not prepared`, `prepared` — never launched — or `launched`), `said` — where it stands in the group answer's words (`ready.GroupAnswer.said`), which the page shows —, `preparable` and `why` (what it waits for) — whether a group needs a prep is `ladder.offer`'s, the one answer `prep task` offers by;
  - and `fixed` — the stages the description's kind fixes, `{stages}` (its part in the kind table), or null: a transport description's five stages, so the page offers no stage-table control the reader refuses ([`web/task-setup.md`](?doc=web/task-setup.md) § 5.3) — `bench_refusal` — why this calculation takes no bench, or null: the prep entry's own answer (`prep_inputs.bench_refusal`) for a description, or a hand-over by the engine and kind it carries, so the page offers the Measure step exactly where `prep bench` would take it — `read_as` — `{task, request}`, the SHA-256 of each record's bytes as this answer read them, `null` for one not there, which Save sends back ([`web/task-setup.md`](?doc=web/task-setup.md) § 8) — `set_to` — the machine the calculation is set to, its first prep's, from its copy of the record (this machine as `(this machine)`, the tab's word), or null before it ([`configuration.md`](?doc=configuration.md) M-3), so the tab shows it fixed — `prepared` — `{bench: {stage: why}}`, each stage prepared as a benchmark with the prep entry's own sentence (`prep.prepared_already`), which the tab shows in place of a Prep it would refuse ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.0);
  - a task's stages are `ladder`'s — and `ladder` — `{stages: [{stage, group, state, detail, why, scratch, copied}], offer}`, each stage's answer (`scratch` the one line about the scratch folder its run keeps, as `status` says it, [`engines/transport.md`](?doc=engines/transport.md) § 2a.11; `copied` each of its runs that is a copy of a finished calculation's, for a calculation that reuses one — `{dir, copied_from, said}`, the run's folder, what its `.copied-from` names, and *copied in from* it in the one composer's words (`runrecord.copied_in_said`), as the root's every run reads them, `runstatus.every_run` — a run, never a point of one; a run whose `.copied-from` does not read, `copied_from` null and `said` the reader's words (`start_unread`); none for a run made here) (`described`, `prepared` with *ready to launch* and what its launch takes, or *waits for* with what for, `launched`) and the groups `prep task` offers pre-selected (`jobset/ready.py`; *The task*), which the tab's one Prep lists to pick from.
- **It names its own subject** in `dir`, and a consumer that has moved on discards it — `calcdir.json`'s rule ([`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.4a) applied to the wire, and the half that clearing state cannot cover.
- Among its parts are the template's values (`template`, parsed by `read_template` — the reader `prep` opens the file with — and what an empty stage cell shows, [`web/task-setup.md`](?doc=web/task-setup.md) § 5.1), the provenance block (`provenance`, the `config_provenance` block `prep` prints) and the runs launched (`attempts`, `{stages: {stage: {attempts}}}` — how many runs of each stage were launched: a run is one launch, and the `run-<n>/` prep opens for the launch to come is not counted, [`execution/project-layout.md`](?doc=execution/project-layout.md) § 1.6.1; a stage whose newest launch record does not read is left out) and the runs of points' jobs (`walks`, `{stage: words}` — each stage that runs as a run of points, its one job in prep's own words, `prep.walk_words`, which its run card shows as its wall, [`web/task-setup.md`](?doc=web/task-setup.md) § 6.2b; a stage whose points do not read is left out); one part failing carries its own `error` rather than failing the answer.
- **Every folder that holds a description or a hand-over** carries `kind` — its kind's entry, `{cites, carries, leads}`: the slot it cites, the fields its description carries beyond every kind's, and its leads' labels (`build._folder_kind`, the kind table's), which *What came over* draws its rows by ([`web/task-setup.md`](?doc=web/task-setup.md) § 3).
- A transport calculation's folder also carries `treatment` — how its bias list is treated, `Task.treatment`'s word (`single-bias` · `low-bias-approximation` · `self-consistent`) — and `treatment_note`, that treatment in the record's one wording of it (`transport/record.py` `TREATMENT_NOTE`), which *What came over* shows — and `frame_set` — the junction's frames, `{n_frames, definition, said}` as the describe door answers them (`frame_average.answer`): the frames the calculation composed and ran once its first prep has (`compose.cited_frames` given its folder, as `/api/transport/record`'s), the cited pair as it is now before it; `said` the cited pair no longer as that prep pinned it; or `{why}` when the citation, or once composed the junction, does not read — which *What came over* shows ([`web/task-setup.md`](?doc=web/task-setup.md) § 3).
- Also `steps` — each group's next step as `jobset status` prints it under *each group, and what is next* (`runstatus.GroupStep.to_dict`: `group`, `stages`, `state`, `words`, `lines`, `next`, `modes`, `stage` — *The next step*'s, [`execution/job-system.md`](?doc=execution/job-system.md)), which the task's Prep card shows whatever the page last did ([`web/task-setup.md`](?doc=web/task-setup.md) § 11); and `extension` — for a transport calculation that reuses a finished one, the one door's wire form `{reuses, name, fixed, says}` (`transport.reuse.Extension.to_wire`) and `window`, the stage a fit is written into: the stages it keeps, and `says` — each control's whole sentence, drawn as it is: `bias`, `treatment`, `window`, `shared`, each stage, and `fixed`, the short form a kept row is marked with (§ 3) — `{error}` when the finished calculation does not read, null otherwise.
- Save of such a calculation that changes a kept stage's values or its rename writes it, as any description's, and says what it means for a group copied in, a stage that has run (`ran`, [`web/task-setup.md`](?doc=web/task-setup.md) § 3, § 8); a Save of another label or another junction is another calculation, refused by its id, 409 — and *nothing to save* is decided by each record read by its reader against the file's own

### 5b.4 `POST /api/task-setup/prep-plan`

Request and answer:

- **The records as edited, judged** ([`web/task-setup.md`](?doc=web/task-setup.md) § 2.3) — and what a `prep` would write, stage by stage (§ 7.1).
- Body `{text, request_text, dest?, need?}` — the description's and its job request's texts as they are being edited, the editor's, as Save sends them, each read by the reader Save reads it with (`task.from_text`, `job_request.from_text`; a text that does not parse is refused in its words), and the folder: a stage that has files there keeps its number, so the names are read where prep reads them; nothing here writes but what the status door records of a run's ending as it reads it.
- Records its readers refuse are answered `400` in the reader's words, with `names` — `{name: refusal}`, each stage name the rule refuses (`task.Stage`), keyed by the name so the page draws it under the cell that holds it.
- Records that read are answered with what Save would say of them in this folder (`build._save_judgement`, the save route's own checks): `refusal` — the first thing Save would refuse beyond the description's preflight's errors, in its words, or null;
  - `findings` — the description's preflight's, each with its severity (an error among them is what Save refuses first), as Save's refusal and answer carry them;
  - `ran` — what the records mean for what has run, a sentence each, as Save's answer carries it (`ready.changed_after_run`);
  - and `groups` — each stage's row as the records stand: `stage`, `group`, `launched` (the saved folder's), `why_same` — the one sentence why it may not join the group above (`group.why_not_join`), or null — null too where the records mid-edit do not resolve, which the description's preflight's findings say — and `ran`: for a stage that has run, what a group given it means (`ready.ran_in_group`), for the row below one, what joining its group means (`ready.joins_ran_group`), else null — said, never a closed choice, which the page shows and composes none of;
  - and `continues` — what the stage continues from, a sentence each (`continuation.continues_said`, [`web/task-setup.md`](?doc=web/task-setup.md) § 5), `[]` where the records mid-edit do not resolve or a launch record does not read (its row says so in its reader's words).
- Each `stages` row carries `launch` — what prep refuses of its run card's launch values, in prep's words (`placement.launch_refusal`, the run's processes), or null, a value the card's door refuses being the description's preflight's finding.
- A hand-over's records are judged the same way, once the page has drawn its proposal.
- Names come from `naming.stage_home`, the allocation from `prep_inputs.fold_allocation`, the fold prep uses — the row's `ask` is each stage's effective queue, time limit and memory — **the producers, never the page**, because a list composed in the browser would be free to disagree with the thing it describes.
- With `warm`, which restart-file list the calculation follows — `{path, own, copy_to}`, the one door's answer (`warmfiles.warm_list`, [`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 4.2a) — for the card's last group ([`web/task-setup.md`](?doc=web/task-setup.md) § 7.2).
- With `need` true in the body — the page sends it in a request of its own once the plan has painted, when the folder or a card's ranks changed — each stage's `need`, `{stage, line, gb, ranks, run}`: the memory door's answer at the ranks its card states as edited, the measurement alone while it states none (`jobset.memory.need`, [`execution/job-request.md`](?doc=execution/job-request.md) § 3.1a), read in the calculation the route opens from `dest` — and `largest_need`, the stages' largest, shown under the allocation's memory

## 5c. The trajectory load, in full — `POST /api/watch/load` · `GET /api/watch/data`

The § 4 row points here; the viewer that asks is [`web/trajectory.md`](?doc=web/trajectory.md).

- Register + poll a trajectory.
- **The poll names its file** (`path`, whole, through the fence): a server holding none — restarted under an open viewer — takes it up as the load would (`watch._watch_file`, one step for both), its refusal the load's.
- **`format` names the ENGINE that ran (`siesta` / `pyscf`); `label` names the PARSER that read the file.** Two facts.
- They coincide for an engine-native file — a SIESTA `.out` is read by the parser called `siesta` — and diverge for the canonical `.molwatch.log`, which is read by the parser called `molwatch` whatever wrote it, so a `format` taken from the parser would name every molbuilder-generated run `"molwatch"` and send the viewer's engine-specific SCF banner to its neutral branch.
- The engine is the run directory's declaration — never the file's name or its parser — read by the rule [`execution/running-a-job.md`](?doc=execution/running-a-job.md) § 4.2 owns.
- The route asks the run door (`runs.engine_at`: a folder of a calculation, its description's engine; a folder read on its own, `parse.contract.engine_of`) about the same directory `_load_view` reads, so both facts a response carries about the run come from one place. `source_format` is the fallback, reached for an upload, which has no directory to ask, and where the run door answers `unknown` — a run directory that declares nothing (a hand-made run).
- What the parser found is then the honest answer, including the neutral `"molwatch"` of a log with no header.
- It is not an engine field in general (`siesta-mdnc`, `pyscf-geom`, `siesta-xv` all live in it), and reading it as one is exactly the substitution this row forbids.
- The load response carries frame 0's envelope, `structure` — the structure once (§ 1), with what the run says about it: the labels its deck declared (the input script's ATOM-METADATA block), its box, and `info` (what the run says ABOUT itself; today the electronic contract its own deck records, as `info.calculation`) — from **one view, asked about the file the load opened** (`runs.view_of`, its run's own deck), so this route's builders answer the same thing; an upload, which has no run directory, carries its own frames and the lattice its file states, nothing of a run.
- Omission means KEEP on this route ([`web/trajectory.md`](?doc=web/trajectory.md) § 5.1): `/api/watch/data` deliberately leaves the envelope out so a poll re-sends the frames without re-sending it.
- The box is composed ON THE SERVER: the cell from the run's output (or, when the output carries none — a PySCF log — the cell the deck placed the atoms in, from its ENGINE-OFFSET record); the axis kinds from that record (a run made before it states none); and `engine_offset` stated `0`, since these are the engine's coordinates ([`model/structure-periodicity.md`](?doc=model/structure-periodicity.md) § 6.0).
- A run's export therefore reloads as a typed cell with a stated origin of 0.
- **A run in its engine's order** *(2026-10-14, [`model/atom-index.md`](?doc=model/atom-index.md) § 4)*: frame 0's envelope carries the deck's order record with its labels, as the deck states them; a field the deck states that cannot be read — an order record that is not one — is refused, the load answering 400 with its sentence; a run whose deck was prepared before 2.10.0, for a kind that reorders, is answered with a `notices` row saying its order is not recorded (`structure.order_unstated`, warn; I9) — the trajectory tab's status line says it.
- The structure arrives in the server's envelope.
- **How the run is doing rides with the file**: the load, and a poll answering *unchanged*, carry `run: {state, detail, completeness, its_run_words, live, engine_elapsed_s}` — the one door's answer for the run the file belongs to (`runstatus.run_answer`), asked before the file's last read when the run is no longer live — and `null` for an upload or a file of no run of ours (a folder no calculation claims, [`model/parse.md`](?doc=model/parse.md) § 5); a poll bringing new content leaves it out, which keeps it ([`web/results.md`](?doc=web/results.md) § 4.1).
- **A folder handed to the load** opens the file the run door picks (`runs.openable`); one whose result is no trajectory — a transmission run's, its calculation's report; a spectrum's — is refused (400), naming that file and the Results tab, which shows it ([`web/trajectory.md`](?doc=web/trajectory.md) § 7) Also `targets` — `{source, force_tol_ev_ang, said: [[label, text], …]}`, the run's convergence targets as the page draws them (`trajectory_log.keys.targets_of`, `targets_said`), or null; the same field rides `/api/watch/data` and an upload's answer (2026-10-18).
- **An upload is read as the file it is**: it is kept under its own name, a unique prefix before it, so the reader that is for it by its name ([`model/parse.md`](?doc=model/parse.md) § 4) reads it — geomeTRIC's `_geom_optim.xyz` with its steps' energies; what its run's logs would add beside it, an upload does not have.
- **The panel's words ride with the file**: each answer carries the engine's own words, `viewer_words` (its SCF heading, the word its steps are counted by, what the panel says before the first energy — the engine table's; null for a run no engine declares), and its `data` whether the file's own ending did not reach its end, `stopped` (`_run_ending.FAILED_STATES`), and the run's memory cap in the one spelling of a size, `memory_cap_words` (`units.size_words`) ([`web/trajectory.md`](?doc=web/trajectory.md) § 4, § 7).
- **A force-constant call continued over runs is answered whole**: its frames are the steps its force constants are read from in the runs before the one opened, then every movement of the run opened — its own reference step a frame only while it is in flight, the call's next step ([`web/trajectory.md`](?doc=web/trajectory.md) § 4) — each run's output read by its own parser and joined by floor 6's view over the run door (`runstatus.point_steps`), numbered as the call's; and the answer carries `parts_said`, the status line's sentence saying which runs the steps came from, composed once by the view and shown as sent (*steps 0–48 from 01_freq/run-0/fc; the rest this run's* — "this run's" only where the last steps are the run opened's; opened in run-2, *steps 0–48 from 01_freq/run-0/fc, 49–72 from 01_freq/run-1/fc*); `null` for a file read in its own run alone, a call one run gave whole included.
- Everything else the answer carries — the file, `run`, `stopped` — is the opened run's ([`web/trajectory.md`](?doc=web/trajectory.md) § 4; [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md) § 6).

## 5d. The transport describe routes, in full

The § 4 rows point here; the tab that asks is [`web/tabs.md`](?doc=web/tabs.md) § 4, its
rules [`engines/transport-tab.md`](?doc=engines/transport-tab.md).

### 5d.1 `GET /api/transport/describe_attempt`

Request, answer and refusals:

- Classify a picked path against [`engines/transport.md`](?doc=engines/transport.md) § 3.1's condition — the folder of a finished optimization's run, or a structure pair's `.xyz`: `?path=` (tree-relative, `&swap_electrodes=1` to describe with the rename, `&engine=` — the engine strip's active tab, named by the page and never defaulted: a junction is composed in its pair's atom order (`kind_table.atom_order`), and a citation that composes is refused, 400, without one, or on an engine that runs no transport, in `kind_table.kind("transport").why_not_on`'s sentence) → `citation` (null with the refusal as `summary`), `concluded`, a one-line `summary` (how a run ended, or a pair's frames and the deck its record names; then what its record states, and what it does not), `findings` — what the composition measured, in the one finding vocabulary ([`science/validation.md`](?doc=science/validation.md) § 4.1: each lead's period `info` and seam at its weight — `warn` where it does not continue the crystal — the electrode orientation `warn`, a composition refusal `error`), the labeled `structure` envelope the viewer installs — answered **whether or not the citation composes**, so a refusal is read beside the junction it is about — `fix`, a word the tab acts on (today `"swap_electrodes"`), `swap_electrodes`, the rename this answer was composed with, `frame_set` — `{n_frames, definition, said}`, the frames' rows as the set stores them (`frame_average.answer`: `definition` `{structure: [{name, value, unit}], columns: [{name, unit}], frames, weights, weight_sum, warnings}` — `weights` where they meet their rule, `warnings` how they break it where they do, [`model/structure.md`](?doc=model/structure.md) § 2.2f), `definition` null for a cited run or frames stating no rows, none of its rows interpreted;
  - `said` transport's words of the citation — a cited pair no longer as a calculation's record pinned it (the blueprints' one helper, `_shared.cited_pair_said`), empty where nothing was pinned ([`engines/transport-tab.md`](?doc=engines/transport-tab.md) § 2).
- **A transport calculation's folder**, picked to reuse it ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 11), answers `citation` — its junction's — `reuses` — the folder, tree-relative — its meta line as `summary` (its junction, treatment, voltages, the window its transmission computed and where each group stands), its voltages in the one spelling of a voltage as `bias_words` (`units.volts_words`), its recorded junction in the user order as `structure`, its frames as `frame_set` — the recorded junction's frames, its `said` the pair's files checked against the sha256 the calculation pinned — its `bias` and `low_bias_approximation`, `window` — the window its transmission computed, in the summary's words (`-3…3 eV at 601 points`) — `fix` null; a folder that holds a description of another kind answers `citation: null` with the refusal as `summary`.
- A transport calculation's folder answers `extend` too — the one door's wire form (`transport.reuse.Extension.to_wire`: `reuses`, `name`, `fixed` — the stages it keeps — `says`, each control's sentence by key, and `window`, the stage a fit is written into, `transport.window.window_rung`; [`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 4, *Extending it*). `&reuses=<folder>` beside a picked path asks whether it is a frame set of that calculation's junction (`transport.reuse.frame_set_of`; [`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 5, *A frame set of the same junction*): described with that calculation's rename, one that composes answers as any citation does, its `summary` opening *its first frame is the junction &lt;name&gt; ran*, `fix` null; one whose frame 0 is another junction, one that does not compose, or a folder that is not a transport calculation's, answers `citation: null` with the refusal as `summary`, no `structure`

### 5d.2 `POST /api/transport/describe`

Request, answer and refusals:

- The transport calculation's ONE door from the tab: `engine` — the engine strip's active tab, required, and refused unless it runs a transport calculation (`kind_table.kind("transport").why_not_on`, [`engines/transport-tab.md`](?doc=engines/transport-tab.md) § 9) — junction citation + `bias` + `low_bias_approximation` (true / false, for several voltages — the codec refuses a list without it, and one with a single voltage; its refusals come back as `findings` with `where: task.bias` / `task.bias.low_bias_approximation`, beside the control) + `swap_electrodes` + per-stage bags (`stages: {rung: {item: value}}`) + the shared panel's values + `dest`, the folder → writes the template, `task.json` and the job request into `dest`, every file or none (`describe.write_description`), and answers what it wrote (`written`) — through the kind's one describe (`transport.describe`), which `molbuilder describe` takes too (same codec + refusals; a new calculation with no `name` is refused by name, 400 — the tab sends the folder's, and a plan's run id is its name too; a bag naming an item the stage does not own, a shared or role-fixed item, or an unknown stage is refused by name; so is a `dest` above a calculation's place — the projects root, a project, a bare topic, in the words of every describe door's one depth rule (`describe.refuse_place`), which Build's door asks too — and one that already holds a `task.json`, lies inside a calculation's folder — the cited run's among them — or holds one (`describe.refuse_described`, [`execution/project-layout.md`](?doc=execution/project-layout.md) § 7, invariant 2a), as `molbuilder describe` refuses them — every file written or none, [`engines/transport-tab.md`](?doc=engines/transport-tab.md) § 4);
  - with `reuses` — a transport calculation's folder, tree-relative, fenced — it writes what `molbuilder describe --reuses` writes (`transport.reuse.write_reusing`): that calculation's description with `reuses`, its label and rename, its junction's citation — the finished calculation's or a frame set of it — as the bias, its treatment and the stages' bags change it;
  - its template as it is — the shared panel is locked, so no value of it changes (below);
  - its job request — its junction and its pseudopotentials taken by its first prep, not written here ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 3, *Describing it*) — refused, too, a `dest` inside it ([`engines/transport-reuse.md`](?doc=engines/transport-reuse.md) § 3), and an `engine` other than the finished calculation's, by name, 400, and a `swap_electrodes` other than the finished calculation's, as its limits say — an extension's `bias`, `junction` or `swap_electrodes` left out keeps the finished calculation's, as `--reuses` does, a new calculation's `bias` left out is the single bias `[0.0]`, and an empty list is refused;
  - no navigation.
- With `reuses`: the stages an extension keeps hold the finished calculation's own values where the page sent none;
  - a bag that changes one, or any shared value sent — the panel collects none, its fields locked — is refused by name, 400, nothing written (`Extension.refusal`, measured against the finished calculation);
  - `junction` names the finished calculation's junction or a frame set of it, written in its place, its run id derived again (`transport.reuse.citing`), another refused by name, 400, nothing written (`write_reusing`);
  - and the answer carries `manifest` — what the new calculation will copy and what it runs, in the manifest's words (`transport.reuse.decide`), null for a new calculation;
  - a finished voltage may be dropped, and `plan: true` writes nothing the person sees: the description's checks — no `dest`, so none of a folder's — then the description written into a hidden folder of its own under the projects root (`.molbuilder-plan-*`, removed when the answer is made; a server killed meanwhile leaves it) and the answer its plan — `manifest`, `notices` — or the refusal;
  - the tree refusing that folder answers 500, JSON


## 6. How it fits together — and one round-trip

```mermaid
flowchart LR
    B["Browser modules<br/>molview · projects · workspace · forms · results"]
    B -->|"every request"| RL["rate limiter, in"]
    RL --> API["the /api/* routes<br/>grouped by domain"]
    API --> SEC["security headers, out"]
    API --> SUB["server subsystems<br/>Structure authority · engines · file layer · the stores"]
```

A concrete round-trip — loading a structure by project path:

```
POST /api/build/load      Content-Type: application/json
{ "path": "MyProject/optimization/final.xyz" }
```

The server resolves the path *inside* the allowed roots, reads the `.xyz` and
its paired `.molstruct.json` through `StructureCodec.load` (the one authority),
and returns the canonical envelope:

```json
{ "ok": true, "structure": { … }, "resolved_box": { … },
  "atom_order_said": null, "box_fields": [ … ], "labels": [ … ],
  "contact_distances": [ … ], "n_frames": 1 }
```

Failures come back in the envelope: a path escaping the roots → **400**
(the status table above gives the reasoning: the picker roots are the
addressable space, so a path outside them is a bad request, not a
forbidden one). A
missing file → 404 *path does not exist: '<path>'* (the one must-exist
answer, `files._existing`), a parse/sidecar fault → 400. (The
same route also takes `{text, filename?}` and `{structure}`, § 1.)
