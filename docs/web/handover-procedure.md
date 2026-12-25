# The hand-over procedure — how a parameter tab reaches a description

**Role:** contract
**Domain:** web

**Companions — where the two disagree those win:**
[`web/tabs.md`](?doc=web/tabs.md) § 1 — the rule that tabs do not hand each
other data in memory, and the four costs that rule buys;
[`web/projects.md`](?doc=web/projects.md) §§ 1, 3 — the content-blind file layer
and the content-aware doors;
[`engines/stages.md`](?doc=engines/stages.md) § 6.5a — the hand-over file;
[`web/task-setup.md`](?doc=web/task-setup.md) — the tab that finishes it;
[`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1 — the
artifact registry.

**This is the general procedure, named once so every generating tab uses the
same one** (user, 2026-08-16). Structure optimization is the worked case.
**Spectrum sends too** (§ 6).
**Transport describes on its own tab** and has no hand-over (§ 6). Which a kind
does is its entry's — a `handover` names the tab that hands it over — and the
shared sender (`lib/task-handover.js`) compares no kind: the calling tab hands it
the door it writes through and the fields its kind's description carries.

---

## 1. The problem it solves

A parameter tab collects the physics and **produces no artifact**. Something has
to carry that work to a description on disk, and the obvious answer — hand the
next tab the form values in memory — is the one [`web/tabs.md`](?doc=web/tabs.md) § 1 forbids, with four
costs stated: a result depending on hidden state, a re-run silently differing,
two people getting different answers, and export losing information.

**So the hand-over goes through disk.** The receiving tab reads a folder like
every other reader, and nothing it shows depends on the sending tab still being
open.

---

## 2. The three steps

```mermaid
flowchart LR
  P["<b>a parameter tab</b><br/>collects the physics"]
  R{{"<b>render and write</b><br/>server: config → files"}}
  W[("<b>the folder</b><br/>&lt;label&gt;.source.xyz + .molstruct.json<br/>&lt;label&gt;.template.toml<br/>task.1st.json")]
  T["<b>Task setup</b><br/>asks what only it can ask"]
  D[("task.json")]
  P -->|"Send to Task setup"| R
  R -->|"writes every file or none,<br/>the pair through the codec"| W
  R -->|"what it wrote"| P
  W -->|"opens on the same folder"| T
  T -->|"save: task.from_text validates"| D
  T -.->|"projects.deleteEntry, after"| W
```

**Before step 1 — what the door needs.** A description is *of* a structure,
so a Send with none loaded sends nothing and says *"Load a structure first — a
description is of something."* — the hand-over door's own words, which the
library asks of every door it is handed (`needs`) before anything is sent.

**Step 1 — render and write, on the server.** The server turns the collected
values into the files and **writes them into the folder**, every file or none
(`describe.publish`, the transaction `molbuilder describe` and the transport
describe door write through), and answers what it wrote (`written`). Two of
them can only be made here:
rendering `<label>.template.toml` means narrowing the catalogue to one engine
and filling in the answers (`template_with_values`); and the structure's own
pair comes from `StructureCodec`, because
[`web/molview.md`](?doc=web/molview.md) § 11.7 says **the server writes every
file** — a browser-authored pair drifts from the server's, and one shipped
without the sidecar's `schema_version`, after which the load door refused it
and every label in it was dropped silently
([`web/projects.md`](?doc=web/projects.md) § 3, *Why the server writes the sidecar*).

**A hand-over already there is replaced whole**: its template and the
structure pair its record names are removed once the new files are in place,
so a second sent under a new name leaves the folder one hand-over's.

**The stem is the caller's, the suffixes are the codec's.** The calculation's
label names the pair; which extension follows from the format, and what the
sidecar beside it is called, is the pairing rule's — one home
([`model/structure.md`](?doc=model/structure.md) § 2.4). A caller building either keeps a second copy of a
rule it does not own.

**Step 2 — the folder announced.** The tab names the folder the user selected
— `dest`, read once: the whole Send holds the page fence
([`web/ui-contract.md`](?doc=web/ui-contract.md) § 10), so no click can move the
selection while it runs — and the server writes into it inside the projects
roots (`_resolve_within_roots`), as every door does; the tab announces the
folder written ([`web/projects.md`](?doc=web/projects.md) § 2), as a writing door's does. One act on the
server, so the fence offers no Cancel.

**Step 3 — finish, in Task setup.** It reads the folder, asks for what the
parameter tab could not know, and on save writes `task.json` and
`job-request.json` — then removes the hand-over.

### 2.1 The cell gate — the rule this procedure owns *([`workflow.md`](?doc=workflow.md) § 9, gate ②)*

**Step 1's render runs the cell gate on the exported envelope, and its
verdicts split two ways** (where the gate runs: [`model/structure-periodicity.md`](?doc=model/structure-periodicity.md)
§ 8.1, seam 6; its two verdicts, § 8.2):

- **A refusal** — a box the calculation cannot use: a cell with no volume, a
  periodic axis with no lattice. The door answers 400 and nothing is written.
- **A notice** — a box the gate accepted but wants read: an axis it could not
  tell was periodic, vacuum thinner than it expects (the row
  [`web/web-api.md`](?doc=web/web-api.md) § 1 defines). A notice **never holds
  back the write**: the files are the person's own parameters and refusing to
  save them helps nobody; the page does not navigate, so the notice is read
  where the person is.
- **How the sender shows them.** The sender (`lib/task-handover.js`) hands
  every notice to the tab's findings panel — the box's conditions among them,
  since the panel shows what the engine hears beside the tab's live check —
  through the one renderer, `lib/validation-findings.js`
  ([`science/validation.md`](?doc=science/validation.md) § 4.1 R2, R2a: a
  notice is a finding). They sit beside the findings the tab's live check
  already shows, which are still true of the form it sent: a Send adds its
  notices and clears nothing, a finding both carry is shown once, and a refusal
  replaces what the live check said of the same field, the Send's verdict being
  the newer. The page stays where it is.
- **The status line counts** how many came back and lists none: a second
  renderer of findings would drift.

The Transport tab's describe hands back its description check's findings the
same way. *(A tab does not decide for its user — [`design.md`](?doc=design.md), *Stance*.)*

### 2.2 The pseudopotentials — covered before a SIESTA calculation is written

**Step 1's render also asks the engine's describe findings of the folder the
hand-over writes into** — its seam's `describe_findings`
([`execution/script-preparation.md`](?doc=execution/script-preparation.md) § 4), SIESTA's
the pseudopotential check by the rule `prep` opens the files by
(`pseudos.psml_sources`: the folder's own files first, then `psml_lib`) —
**and refuses until every species is covered** — a species is a label and its
element (`chemistry.species_order`), so a labelled `H1` asks for `H1.psml`. The
check is `validation.siesta.pseudopotential_findings`: pseudopotentials already
beside the calculation count, as at `prep`. A SIESTA run cannot start without
them *(user, 2026-09-30: "it seems user easily misses this in the first setup
and only finds out after the script is generated")*. The sender passes the
folder (`dest`); the refusal's findings land beside the field through the tab's
findings panel, and the page is brought to the first of them. `molbuilder describe` asks the same before it writes
([`execution/job-system.md`](?doc=execution/job-system.md) § 5.1). PySCF reads no
pseudopotentials, and transport describes on its own tab with the citation's
own — a cited run's files come with it; a cited pair's come from the directory
`molbuilder describe --psml-lib` names, prep's door
([`science/pseudopotentials.md`](?doc=science/pseudopotentials.md) § 1). What each
file check tests: [`science/pseudopotentials.md`](?doc=science/pseudopotentials.md)
§ 2, C1 and C1a.

**On the Structure optimization and Spectrum tabs' SIESTA form the directory is
not drawn as required**: the `.psml` files already in the calculation's folder
answer it too, so leaving it blank is no fault in itself.

**The tabs' live check asks of the same folder** — the sidebar's, the one a
Send would write into — so a species no file covers is said before the click,
in the Send's severity *(the user, 2026-11-09; [`web/tabs.md`](?doc=web/tabs.md)
§ 3)*. With no folder named, the live check warns while the directory is unset.
It names the tree's `pseudopotential` folder when that folder covers every
species of the structure — a suggestion, never filled in — and once the
directory is set it checks each species' file and its XC family.

---

## 3. The hand-over file

`task.1st.json`, schema **`molbuilder/task-handover@1`**. Its three rules —
its own schema, the extension last, it says what it is — and why it is a file
apart from `task.json` are [`engines/stages.md`](?doc=engines/stages.md) § 6.5a's.

**It names the structure, it does not summarise it.** `structure.source` is a
**folder-relative** name — the `.xyz` beside it — plus `formula` and `atoms` as
conveniences, and `fingerprint`, the description's pin. Those four are `task.json`'s own `_STRUCTURE_KEYS`, so the
hand-over and the description say the same thing in the same words.

> **The sender consults no sidebar for this.** The structure is in the
> request body, and the names come from what was written —
> [`web/molview.md`](?doc=web/molview.md) § 9.3a: *the facts that leave together
> were read together*. The sidebar's selected file is a second fact read at a
> second moment, and in a real folder it can be the calculation's own
> `.template.toml`.

**The sidecar is not named here.** It is found from the `.xyz` by the pairing
rule, which has one home ([`model/structure.md`](?doc=model/structure.md) § 2.4). Naming it would be a
second copy of a rule this document does not own.

**It resolves in one direction** — removed when the description is saved, the
description winning over a leftover ([`engines/stages.md`](?doc=engines/stages.md)
§ 6.5a).

---

## 4. Who may write what

The split is [`web/projects.md`](?doc=web/projects.md) § 1's (the two layers), not this document's invention:

| | who | why |
|---|---|---|
| the structure's pair, the template, the hand-over | **the server**, the hand-over door, every file or none (`describe.publish`) — the pair through the codec; a transport calculation's template is its describe door's, with its `task.json` (row 3) | molbuilder writes a structure file only through the codec ([`model/structure.md`](?doc=model/structure.md) § 2.4), and the three are one act. |
| removing the hand-over | **the browser**, via `deleteEntry` | raw bytes, the content-blind layer — and **only after** the save succeeded: the reverse order loses the parameters if the save fails |
| `task.json` and `job-request.json` | **the server**, via `/api/task-setup/save` (`task.from_text`, `job_request.from_text`) — or, for a transport calculation, `/api/transport/describe`, which writes the whole description and its job request in one act (§ 6) | a **content-aware door**, for the reason [`web/projects.md`](?doc=web/projects.md) § 3 gives about the sidecar (*Why the server writes the sidecar*): *"a browser-written sidecar had no schema stamp, so the load door rejected it and every label it held was dropped — a save-then-reload trap"*. A description is validated through `task.from_text`, the same door `prep` uses, so the browser cannot become a second drifting writer |

---

## 5. What the receiving tab must do

**Three states** ([`web/task-setup.md`](?doc=web/task-setup.md) § 2.2):

| the folder holds | it means |
|---|---|
| a `task.json` | an existing calculation — load and edit it |
| no `task.json`, a `task.1st.json` | **a hand-over** — say what is still needed, and show it |
| neither | nothing described yet |

**Ask only what the sender could not know.** For a ladder that is the
stages.

**Show what will be written, not what arrived.** Once the hand-over is opened,
the editor shows the **proposed `task.json`**, not the hand-over file
([`web/task-setup.md`](?doc=web/task-setup.md) § 9a). A
person checking a description before a week of compute should be reading the
thing that lands. **The proposal is the server's**: the folder answer carries
`proposed` — the description and the job request a Save would write: the
hand-over completed with what Task setup adds (the schema, the one layout,
the ladder it proposes and what that varies) and read by the description's
one reader (`task.from_text`), and its job request, each stage in the group
the hand-over proposes, read by the job request's — each in the one JSON
spelling (`persist.json_text`), byte for byte what Save then writes. The
page shows and saves that text and assembles no record; a hand-over
proposing what those readers refuse is refused as it opens, in their words.
A description whose job request is gone is proposed one the same way, its
stages numbered by the one rule a new calculation's are.

**Refuse rather than repair.** A description that does not parse, names a field
the schema does not know, or carries no stage is refused in the reader's own
words.

---

## 6. Extending it — the Spectrum case; Transport describes on its own tab

**Nothing in §§ 1–5 is specific to a relaxation.** The sender is *whatever tab
collected parameters*; the hand-over carries the engine, the structure and the
name; the receiver asks for what is missing.

Spectrum is on this procedure by three facts:

1. **Its parameters are in the catalogue** — items carrying
   `calculations = ["vibration"]`
   ([`engines/template.md`](?doc=engines/template.md) § 6.3: the key is
   `engines`' exact sibling; absent = every kind).
2. **Its form is drawn from the catalogue** in parts — the shared electronic
   state, the other shared settings, each engine's own
   ([`web/form-schema.md`](?doc=web/form-schema.md) § 1.3).
3. **The decision was made** — a vibration calculation IS a description with
   a ladder of one stage, `freq` on both engines
   ([`engines/vibration.md`](?doc=engines/vibration.md) § 2.2; [`engines/vibration-siesta-run.md`](?doc=engines/vibration-siesta-run.md)), the
   relaxation inside it unless the template's own `already_relaxed` box states
   the structure relaxed — SIESTA's `relax` phase, PySCF's Phase 0.
   **The hand-over carries that ladder, numbered** (`proposed_stages`, each
   entry as `task.json` states a stage), made by the server's one rule —
   `jobset.ladder.fresh_stages`, which `molbuilder describe` asks too, each
   stage's group beside it by the one numbering rule
   (`proposed_groups`, `jobset.group.fresh_groups`) — and Task setup shows it as what will be
   written, deriving nothing.
   **And what those stages vary** (`proposed_varies`, `jobset.ladder.fresh_varies`):
   the proposed stages' overrides and the keys of the tiers the calculation is
   offered ([`engines/stages.md`](?doc=engines/stages.md) § 1.3). The proposal
   (§ 5) states it as its `varies`, and the page seeds no columns of its own, so
   the same hand-over makes the same description by either door (2026-10-18).

**The Spectrum tab's Send is the same endpoint** ([`web/spectra.md`](?doc=web/spectra.md) § 5). The body states
`calculation` and the hand-over file records it, every kind; a request that
states no engine or no calculation is refused by name, never given one. The
sender is `lib/task-handover.js`, shared by the tabs: the guards and the
notice handling are this procedure's contract, and two copies of a contract
drift.

**Transport does not use this procedure** *(resolved 2026-08-29)*. A hand-over exists because Task setup
owns questions the sending tab leaves open (stages, what varies).
A transport calculation leaves NONE open: its stages are fixed by the kind (its part in the kind table, [`execution/architecture.md`](?doc=execution/architecture.md) § 3.3: all five, the seed among them), the
electronic contract — its spin included — is
defaulted into the template from the cited run at `molbuilder describe`, where the shared
panel edits it for every stage, and the knobs ride the stages' override bags.
So the Transport tab describes DIRECTLY — `POST /api/transport/describe`
writes the complete description, the template, `task.json` and `job-request.json`, through the
server in one act (`describe.write_description`, as `molbuilder describe`), into a
folder that holds none — and **nothing is
awaiting**. There is no transport hand-over schema: with no open questions there is no hand-over payload to
carry. **Once written, Task setup is its editor, as every kind's** *(user,
2026-10-11)*: each stage's own values in its Stages card — the stages
fixed, every one, [`web/task-setup.md`](?doc=web/task-setup.md) § 5.3 —
and the run's settings; what came over is what
the calculation is: its citation names it — a different junction is a new
description in a new folder — and its electrode rename and its bias are corrected
in `task.json` itself, in Task setup's editor.

---

## 7. How it is verified

**The bar is a round trip, not a shape check.** A check that reads what was
written proves the hand-over carried something; only opening it proves *what*.

Each check, and the test that holds it:

| what it asks | how it fails | held by |
|---|---|---|
| **open what `structure.source` names** and count its atoms | the reference points at nothing, or at a different structure | `tests/test_task_setup_tab.py`, the whole chain (below) |
| **the cell survived** — read the geometry back through `StructureCodec` and compare the lattice | a periodic calculation silently becomes a molecule in a box it never had | the same |
| **the labels survived** — regions and held atoms (the `frozen_atoms` and `frozen_for_spectrum` labels), through the same read | region labels are how a device knows its electrodes; losing them is silent | the hand-over's pair is written by the server's one codec, whose round trip holds it — `tests/test_junction_sidecar_roundtrip.py` |
| **the sidecar carries its `schema_version`** | the load door refuses the pair on the next open and drops every label — this has happened, in this codebase | the same |
| the hand-over door **writes every file or none** into the folder it names, the pair through the codec, and answers what it wrote | a folder half written, or a structure file written past the codec ([`model/structure.md`](?doc=model/structure.md) § 2.4) | `test_the_handover_door_writes_every_file` |
| the plain file layer writes no structure file | a second writer of a structure, the pair torn | `tests/test_web_files.py`, the structure door's tests |
| the hand-over declares its own schema, lacks `shape`/`stages`, and says what it is | it could be read as a description | `tests/test_task_setup_tab.py`, the hand-over's tests |
| save writes `task.json` and `job-request.json`, reports the hand-over rather than deleting it, and refuses bad JSON, a missing stage list, and a destination outside the roots | the browser becomes a second, drifting writer | `tests/test_task_setup_tab.py`, the save's tests |

**And the whole chain runs, in a test and not in somebody's memory of driving
it** — `test_the_whole_chain_from_structure_to_rendered_deck`. Hand-over →
description → `prep` → the rendered deck, comparing the deck's own `%block
LatticeVectors` and its atom rows against the structure that started the chain.

That is the check the rows above cannot add up to: **every link can hold while the
thing being carried is lost between them.** Removing the cell from what the
hand-over writes leaves every step returning `ok` and puts a *bounding box*
— `[[8.885,0,0],[0,6,0],[0,0,10.755]]` — in the deck where the hexagonal
lattice belongs, which is a different calculation that never announces itself.

**A tab is on this procedure when those hold for it.**
