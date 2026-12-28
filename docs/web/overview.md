# The web front end — the map

**Role:** overview
**Domain:** web
**Companions:** this is the map; every module named below has its own doc, linked
in the registry (§ 4). New here? Read this, then the one module you need.

The molbuilder front end is **ten tabs sharing one app shell**, and behind them a
small set of **reusable modules** that do the real work. A tab is deliberately
thin: it lays out some cards, then *mounts* the modules — the 3D viewer, the file
browser, the option forms, the result viewers — and wires their events to the
server. The interesting, reused machinery lives in the modules, not the pages.
This doc is the map from above: the design doctrine those modules follow, a map
of who-mounts-what, and a registry of every module with its doc and whether it
is an ES module yet (§ 6). It is written for a developer of the pages; a person
using them starts at [`web/tabs.md`](?doc=web/tabs.md) § 1, the tab list.

## 1. The design doctrine — concealed, reusable modules

The front end is built to one rule: **every system-wide capability — UI, data
model, or API client — is an independent ES module** (a JavaScript module file:
what it does not `export` cannot be reached from outside it; ESM for short) that is

- **physically separated** — it lives in its own folder under
  `static/lib/<name>/`, not scattered through a tab's code;
- **concealed** — you use it through *one small door* (an exported `mount()`, or a
  single `window.molbuilder.<name>` object). Its guts — the 3Dmol context, the DOM
  it builds, its internal state — are sealed behind that door; you never reach in;
- **uniformly reusable** — the same door works on *any* tab. Mount it read-only to
  inspect, mount it editable to build; the module doesn't know or care which tab
  it's on.

**MolView is the exemplar.** One module builds the entire 3D card — viewer,
selection panel, view toggles, cell editor — and it is mounted **read-only** on
Structure optimization, Spectrum calculation, Transport calculation and Results,
and **editable** on Molbuilder. Five tabs, one module, zero copy-paste. The projects sidebar and the
form builder are reused the same way. When a module *isn't* fully converted yet
(some are still classic global scripts), its own doc carries a **current → target
ESM note**, and § 6 below is the scorecard.

Why the discipline pays off: a bug fixed in `lib/spectra/core.js` fixes both the
Spectrum calculation tab *and* the Results-tab spectrum viewer, because they are two
mounts of one module — not two copies.

**The rule that keeps it true: a missing capability is a task against the module,
never a workaround in the tab.** When a tab needs something the module doesn't
expose, you do *not* implement it tab-side and you do *not* reach around the
module — no raw-3Dmol access, no bespoke overlay, no "temporary" tab-side copy of
the module's state. You file the work against the module, naming the exact API,
handle method, or data field it must add; the tab consumes it once the module
ships it. Every shortcut becomes permanent, and one tab reaching past the door
is how a reusable module quietly turns back into five copies.

### 1.1 What every sealed viewer keeps

Three modules are sealed viewers — MolView ([`web/molview.md`](?doc=web/molview.md)),
the mode animator ([`web/vibrationview.md`](?doc=web/vibrationview.md)) and the
spectrum chart ([`web/spectrumchart.md`](?doc=web/spectrumchart.md)) — each wrapping
one drawing library behind its own seal. Each chapter says what is its own: its
doors, the library its sealed layer names, its levels of test and the rules each
test shows. These rules they keep alike:

- **The boundary.** The module's `index.js` exports its doors, and no script
  of the app outside the module imports any other file of it (a test at a
  level its chapter names may). **Review guards the
  boundary**: a test that read the source for it would measure spelling, not
  behaviour ([`process/code-audit.md`](?doc=process/code-audit.md) § 1c,
  [`process/testing.md`](?doc=process/testing.md) § 3a). How each module marks
  its other files, and what a page may still name of it (MolView's stylesheet,
  its demo), is its chapter's.
- **`mount` is asynchronous and always resolves.** The handle it returns is
  live: the surface is built, and every door works from the first call. There is
  no readiness callback and no readiness flag — a viewer that is not ready yet is
  a state a caller can get wrong, so it is not offered. **Failure is a handle, never a rejection and never
  `null`:** `{ ok: false, error: "…", dispose() {} }`, so a caller branches on
  `ok` and calls `dispose()` unconditionally; a live handle carries `ok: true`.
  Teardown never has to ask whether setup worked. `dispose()` may be called
  twice, and it leaves the page as the mount found it, so opening and closing a
  viewer any number of times leaves on the page what one open and close left;
  what it hands back to the sealed layer is the chapter's.
- **A drawing surface is kept and lent, never remade** — for the two viewers
  that draw with 3Dmol, MolView and the mode animator (the spectrum chart draws
  with Plotly). A **drawing surface** is one 3Dmol window, living in an element
  the sealed layer owns. 3Dmol has no teardown: a window it makes attaches
  listeners to the page (on the document's body and on the browser window) and
  an observer to its container, holds one of the browser's graphics (WebGL)
  contexts, and offers no way to give any of it back. So the sealed layer keeps
  the surfaces it has made: a mount takes a cleared one, or a new one when every
  one is in use, and `dispose` gives it back with everything drawn removed. The
  page holds as many surfaces as viewers were ever open on it at once; two
  viewers open at once never share one; nothing above the seal knows surfaces
  exist. Each chapter keeps its own mechanism and numbers:
  [`web/molview.md`](?doc=web/molview.md) § 9.9a,
  [`web/vibrationview.md`](?doc=web/vibrationview.md) § 9.3a.
- **How its tests are designed** — the project's testing rule
  ([`README.md`](?doc=README.md), *The doc rule*;
  [`process/testing.md`](?doc=process/testing.md) § 3a), applied: every
  test is derived from the chapter, never from the source: a test that reads the implementation to build its assertion
  can only confirm that the code still says what it said — it passes for a
  surface that has drifted from the chapter and fails for a rename that changed
  nothing. A stand-in takes the place of a level, so it obeys **that level's
  rules from the chapter**; a stand-in that answers what the level refuses to
  answer describes something the design forbids. The chapter's table of what
  each rule obliges a test to show is the test plan: **a rule with no row is a
  rule nothing guards.**

## 2. The layers

```mermaid
flowchart TD
  subgraph TABS["The tab pages — thin consumers, the list is web/tabs.md § 1"]
    T["Molbuilder · Structure-opt · Spectrum · Transport<br/>Task setup · Jobs · Results · This machine · Documents · JupyterLab"]
  end
  subgraph MODS["Reusable front-end modules"]
    MV["MolView · VibrationView — the sibling 3D viewers"]
    PROJ["Projects sidebar — browse / open / save files"]
    FS["form-schema — engine-option forms"]
    WS["workspace — session persistence + Retract"]
    PRES["presenters — Results file-viewer registry"]
    ENG["trajectory · spectra — the result engines"]
    RT["runtime registry + shared primitives"]
  end
  subgraph SHELL["Cross-cutting"]
    API["web-api — the /api/* routes + the ok/error envelope"]
    CSS["ui-contract — tokens, layers, responsive"]
  end
  T -->|"mount the module"| MV & PROJ & FS & PRES & ENG
  MV & PROJ & FS & WS & ENG -->|"fetch, ok/error reply"| API
  RT -.->|"register / whenReady sequences everything"| MODS
  CSS -.->|"one palette, one owner per element"| TABS
```

The reading is: **tabs consume modules; modules call the server through one
envelope; the runtime registry sequences module load; the CSS contract keeps every
tab looking like one app.**

## 3. Two universal patterns

Two conventions recur in every module, so learn them once:

- **The `{ok, …}` envelope.** Every server call returns `{ok: true, …}` or
  `{ok: false, error}`, and every answer is read by the one reader, `ask` in
  `lib/server.js` ([`web/ui-contract.md`](?doc=web/ui-contract.md) § 12). A
  molecule an answer is about crosses the wire in the one shape `_shared.structure_answer` builds, the structure sent once; a run's frame 0 (`/api/watch/load`) and a cited junction (`/api/transport/describe_attempt`) come as the structure's own dict alone, which the page puts back through `/api/build/load` to show. Details
  in [`web/web-api.md`](?doc=web/web-api.md).
- **The runtime registry.** Classic `<script>`s and `type="module"` scripts load
  in an unpredictable order, so a module never *grabs* another module — it
  `register(name, api)`s itself and `whenReady(name)`s for the ones it needs. This
  is the one pattern that makes the concealed-module design survive real
  page-load timing. Details in [`web/runtime.md`](?doc=web/runtime.md).

## 4. The module registry

Every reusable piece, its one-line job, its doc, and whether it has reached the
"independent ES module" target. (ESM status verified by inspecting each module's
entry file for `import`/`export`.)

| Module | What it does | Doc | ESM |
|---|---|---|---|
| **MolView** | the embeddable 3D structure viewer + its data model | [`web/molview.md`](?doc=web/molview.md) | ✅ full |
| **VibrationView** | the concealed normal-mode animator (a *sibling* of MolView, mounted by the spectra viewer) | [`web/vibrationview.md`](?doc=web/vibrationview.md) | ✅ full³ |
| **SpectrumChart** | the vibrational-spectrum chart that turns a click into a mode (a sibling of VibrationView, drawn by the spectra viewer) | [`web/spectrumchart.md`](?doc=web/spectrumchart.md) | ✅ full |
| **workspace** | session persistence — the numbered points Retract walks back through and a draft, kept as files on the server; the timeline over them is MolView's | [`web/workspace.md`](?doc=web/workspace.md) | ✅ full |
| **projects** | the sidebar file browser + the load/save doors | [`web/projects.md`](?doc=web/projects.md) | ✅ full |
| **trajectory** | the optimization-run movie + convergence plots | [`web/trajectory.md`](?doc=web/trajectory.md) | ⬤ hybrid¹ |
| **transport** | the transport calculation's describe surface (cite → describe) | the rules: [`engines/transport-tab.md`](?doc=engines/transport-tab.md); the page as built: [`web/tabs.md`](?doc=web/tabs.md) § 4 | ⬤ hybrid¹ |
| **presenters** | the Results-tab file-viewer registry | [`web/presenters.md`](?doc=web/presenters.md) | ○ classic² |
| **spectra** | the vibration spectrum chart (infrared and Raman) + mode table engine | [`web/spectra.md`](?doc=web/spectra.md) | ○ classic² |
| **bench-summary** | a benchmark sweep on one page: the comparison charts and a card per trial (the presenter for `job-set.json`) | [`web/bench-summary.md`](?doc=web/bench-summary.md) | ○ classic² |
| **results** | the Results-tab dispatch shell + file picker | [`web/results.md`](?doc=web/results.md) | ○ classic² |
| **form-schema** | builds engine-option forms from the catalogue | [`web/form-schema.md`](?doc=web/form-schema.md) | ○ classic² |
| **notify** | the app-wide notification bar (any tab, any caller) | [`web/notifications.md`](?doc=web/notifications.md) | ○ classic² |
| **path helpers** | the browser's one path door: a path's name, its folder, a name joined to a folder, where it lies under a folder | [`web/runtime.md`](?doc=web/runtime.md) § 3 | ✅ full (mirrored on `window.molbuilder.path`) |
| **runtime + primitives** | the load-order registry + the genuinely-shared helpers (markdownRender, the CodeMirror code-viewer, constants; the one confirm, warningModal, an ES module mirrored on its global) | [`web/runtime.md`](?doc=web/runtime.md) | ○ classic² |

¹ **hybrid** = the module already `import`s its dependencies as an ES module, but
its own body is still a classic IIFE — it either publishes a `window.molbuilder.*`
global (trajectory) or self-mounts on page load (transport), rather than being a
clean `export`.
² **classic** = a plain global-registered script, not yet an ES module.
³ **MolView and VibrationView are sibling modules, not one** — each a full ES
module, fully independent; VibrationView carries its own sealed layer (see
[`web/vibrationview.md`](?doc=web/vibrationview.md) § 4).

Two cross-cutting contracts round out the domain (not mountable modules, but the
rules every tab obeys): [`web/web-api.md`](?doc=web/web-api.md) (the server routes) and
[`web/ui-contract.md`](?doc=web/ui-contract.md) (the CSS/layout conventions). And the
[`web/tabs.md`](?doc=web/tabs.md) consumer doc shows how the ten pages wire it all
together.

## 5. The seam contract — the doors deliberately differ

Every module hides behind one small door, but the doors were **built at different
times and speak different error models on purpose**. There is no single "how a
molbuilder door reports failure" rule — so when you move from calling one module to
another, read the target module's doc rather than assuming the last one's habits. The
contrast, at a glance (each door's full contract is in its own doc):

| Door | On failure | "Nothing there" | Cancellation |
|---|---|---|---|
| **`mount()`** — [`web/molview.md`](?doc=web/molview.md), [`web/vibrationview.md`](?doc=web/vibrationview.md), [`web/spectrumchart.md`](?doc=web/spectrumchart.md) | a handle, never a rejection or `null` — the sealed viewers' mount answer, § 1.1 | — | — |
| **`molview.data`** | **`Promise.reject(Error)`** from the doors that change the structure through the server — `installMolecule` / `applyOp` / `commitPeriodicityOp` — carrying **the server's own sentence**, never a status code ([`web/molview.md`](?doc=web/molview.md) § 6.9). `null` from those same doors means only *there was nothing to do* — a read-only viewer, an op the controls rule out, an edit, cell commit or Retract already in flight, a load that landed while an edit was on its way, and the cell door with nothing loaded (an edit door with nothing loaded still asks the server) — and is never a failure. `save` never throws: `true` when its point was handed to storage, `false` when held or read-only ([`web/molview.md`](?doc=web/molview.md) § 11.2); **validate-and-throw** on bad frame ops | reads return `null` / empty defaults | — |
| **`workspace`** — [`web/workspace.md`](?doc=web/workspace.md) | **never rejects** — `readState` and `readDraft` resolve `null` on *any* failure (a miss, a network drop, and malformed data are indistinguishable **to the caller, by design**: it treats every miss as "re-anchor"), and the failure itself is said on `onPersistError`; `persist` and `persistDraft` send at once and answer a promise of the server's answer (`true` stored, `false` refused), which nothing need await | `null` | — |
| **`projects`** (files) — [`web/projects.md`](?doc=web/projects.md) | a uniform `{ ok:false, error }` envelope — **never throws** | `null` = a deliberate third state ("no file selected") | **yes** — every file op threads `opts.signal`; an abort answers `aborted: true` ([`web/ui-contract.md`](?doc=web/ui-contract.md) § 12) |

Three conventions cut across the table:

- **A cancel is a mark, never a sentence.** A question to the server that was
  cancelled answers `aborted: true` (the reader's, [`web/ui-contract.md`](?doc=web/ui-contract.md)
  § 12) and the caller says nothing; a dialog the person cancelled answers
  `{ cancelled: true }`. Neither is string-matched.
- **Two lifecycle philosophies, on purpose.** `mount()` returns a **disposable**
  component (`dispose()` unwinds attachments → embed → card DOM, LIFO); `workspace` and
  `projects` are **page-lifetime singletons** whose only lifecycle surface is each
  subscription's unsubscribe function.
- **Every subscribe-like door returns an unsubscribe function** — the *one* universal
  convention across all the doors.

## 6. ESM status — how far the doctrine is realized

The **data + viewer modules are ES modules** (MolView, VibrationView, workspace,
projects, the path helpers). The **Results-side stack and some shared plumbing**
are not:

- **Hybrid** (one foot in ESM — they `import` their deps as a module, but their
  own body is still a classic IIFE — a script that runs once as it loads):
  `trajectory`, the three converted presenters (`inspectors/structure`,
  `inspectors/spectra`, `inspectors/transport`), and the page controllers that
  mount MolView ([`web/tabs.md`](?doc=web/tabs.md) § 8).
- **Still classic** (global scripts): the `spectra` engine, the `presenters`
  registry (+ its other viewers), the `results` shell, `form-schema`, the runtime
  registry itself, the shared primitives
  ([`web/runtime.md`](?doc=web/runtime.md) § 4) and `detection-chip`, the
  chemistry card's ([`web/runtime.md`](?doc=web/runtime.md) § 3).

The runtime registry (§ 3) is what lets fully-ESM and classic modules coexist on
the same page without a load-order race.

**Why an ES module.** An ES module makes the concealment *real*: a
top-level `const` or helper is invisible outside the file unless it's `export`ed, so
"don't reach inside" stops being a rule to remember and becomes enforced by the
language — the seal the doctrine (§ 1) asks for, for free.

**How the conversion stays safe — never big-bang.** The instant a module becomes
pure-ES it leaves `window` and runs *deferred* (after the classic scripts), which would
break every classic consumer still calling `window.molbuilder.<name>.*`. So a module is
converted **together with its consumers**, one at a time, with a thin transitional
`window.molbuilder.<name>` **shim** (its public API re-exposed on the global) kept until
the *last* classic consumer migrates — then the shim is deleted. `path-utils` is the live
example: an ES module the page header loads, keeping `window.molbuilder.path` for the
classic scripts that read it when called. The Node tests come along for free — a converted module publishes the *same*
global **and** exposes exports, so a test reading through `window.molbuilder.X` passes
before and after conversion ([`process/testing.md`](?doc=process/testing.md) § 4).

## 7. Where to start reading

| If you want to… | Start with |
|---|---|
| understand a whole tab's behaviour | [`web/tabs.md`](?doc=web/tabs.md) |
| read the documents in the app, or add one | [`web/tabs.md`](?doc=web/tabs.md) § 5 |
| write a calculation's stages, what to measure and what it runs with | [`web/task-setup.md`](?doc=web/task-setup.md) |
| see, stop or cancel the jobs on this machine, or launch a prepared group, or a failed stage again | [`web/tabs.md`](?doc=web/tabs.md) § 4a |
| read a calculation's results on the page | [`web/results.md`](?doc=web/results.md) |
| show the person a message | [`web/notifications.md`](?doc=web/notifications.md) |
| embed or drive the 3D viewer | [`web/molview.md`](?doc=web/molview.md) |
| browse / open / save project files | [`web/projects.md`](?doc=web/projects.md) |
| add or change an engine-option form | [`web/form-schema.md`](?doc=web/form-schema.md) |
| send a parameter tab's work on to Task setup | [`web/handover-procedure.md`](?doc=web/handover-procedure.md) |
| add a new result-file viewer | [`web/presenters.md`](?doc=web/presenters.md) |
| call or add a server route | [`web/web-api.md`](?doc=web/web-api.md) |
| run a notebook through molbuilder's own address | [`web/jupyter.md`](?doc=web/jupyter.md) |
| keep a new page on-style | [`web/ui-contract.md`](?doc=web/ui-contract.md) |
| make modules load in the right order | [`web/runtime.md`](?doc=web/runtime.md) |
| persist a tab's in-progress work | [`web/workspace.md`](?doc=web/workspace.md) |
| set this machine's notification channels and report listener | [`web/this-machine.md`](?doc=web/this-machine.md) |
