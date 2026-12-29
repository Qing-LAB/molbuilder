# Runtime registry and the shared building blocks

**Role:** contract
**Domain:** web
**Companions:** the modules that register with the runtime registry and are
found through it — [`web/projects.md`](?doc=web/projects.md),
[`web/workspace.md`](?doc=web/workspace.md),
[`web/notifications.md`](?doc=web/notifications.md), the one reader `server`, the
one confirm, and the Molbuilder tab's structure panels (`structure.*`).
MolView is reached through its `mount` import
([`web/molview.md`](?doc=web/molview.md)), and the presenters through
`window.molbuilder.inspectors` ([`web/presenters.md`](?doc=web/presenters.md)).
[`web/form-schema.md`](?doc=web/form-schema.md) — the engine-config form builder (its own doc).

This doc covers the **runtime registry** — the small piece that lets the web
modules find each other reliably — and a **catalogue of the shared building
blocks** every tab reuses (the notification bar, the one confirm, the markdown renderer,
and so on).

## 1. The problem the registry solves

A molbuilder page loads a mix of two kinds of script. Classic `<script>` tags
run in order, *during* the page parse. A `<script type="module">` waits until
*after* all the classic scripts and the parse are done. So a classic
Structure-optimization script that runs early and reaches for `window.molbuilder.projects` can get
**`undefined`** — because the projects module (loaded as a module) hasn't run
yet. You could poll until it appears, but that just papers over the race.

The **runtime registry** fixes the structure instead: **modules announce
themselves, and consumers ask for them** — and the answer arrives whenever the
module is ready, no matter the load order.

## 2. Ask, don't grab

- A module that is ready **announces itself**:
  `window.molbuilder.runtime.register("projects", projectsApi)`.
- Anything that needs it **asks**, and gets a promise:
  `window.molbuilder.runtime.whenReady("projects").then(api => …)`.

The promise resolves whether you asked *before* or *after* the module
registered — which is the whole point. No polling, no guessing script order.

```mermaid
sequenceDiagram
    participant C as Structure-optimization script — runs first
    participant R as Runtime registry
    participant P as Projects module — loads late
    C->>R: whenReady("projects")
    Note over R: not registered yet, so C gets a pending promise
    P->>R: register("projects", the projects API)
    R-->>C: resolves the promise with the projects API
    Note over C: now the script can safely use projects
```

### The five calls

| Call | What it does |
|---|---|
| `register(name, api)` | Announce a ready module. Throws if the name is empty or the api is null; a second `register` of the same name **warns and replaces** (it doesn't crash the page). It then resolves every waiter for that name. |
| `whenReady(name)` → promise | Ask for a module; resolves now if it's already registered, or later when it registers. On a bad name it **rejects** (returns a rejected promise) rather than throwing, so a caller always gets a promise. |
| `get(name)` | A synchronous peek — the api or `undefined`. For devtools and tests, not the load-order-safe path. |
| `listRegistered()` | The names registered so far (a sorted snapshot). |
| `listPending()` | Names something is *waiting* on but nothing has registered — the quick way to diagnose "a consumer hung forever". |

One consumer throwing in its `.then` doesn't affect the others (each runs in its
own microtask); still, attach your own `.catch()`.

### The rules that bite

- **`register` last** in your module — publish only a *finished* api, never a
  half-built one.
- **Consume with `whenReady`**, not `get` or polling.
- **One name, one owner.**
- The registry file (`lib/molbuilder-runtime.js`) must load **before any other
  molbuilder script** — every app page loads it first, through the shell's head
  (`templates/_page_head.html`, [`web/ui-contract.md`](?doc=web/ui-contract.md)
  § 1).

### In practice

```js
// PRODUCER — lib/projects/projects-sidebar.js (registers last, once the api is built)
window.molbuilder.runtime.register("projects", projects);

// CONSUMER — a classic Structure-optimization script, which may run before the projects module registered
window.molbuilder.runtime.whenReady("projects").then((proj) => {
  // safe: proj is the fully-built projects API, whatever the load order
});

// DEVTOOLS
molbuilder.runtime.listRegistered();  // e.g. ["notify","projects","server","structure.warningModal","workspace"]
molbuilder.runtime.listPending();     // names still hung, if any
```

*(The registry doesn't pin a fixed list of module names — ask `listRegistered()`
for the live set. `"projects"` is by far the most-awaited.)*

## 3. The shared building blocks

These small helpers live in `lib/*.js` and are reused across tabs. Each publishes
a `window.molbuilder.*` global (a couple also register with the runtime) — the
vendored-file loader and the drag edge excepted, ES modules a page imports
(§ 4).

| Building block | Reach it as | What it is |
|---|---|---|
| Notification bar | `molbuilder.notify` | The app-wide message framework — dismissible messages (dedup by id, × / Esc / Clear-all), any tab. A **first-class module with its own doc**: [`web/notifications.md`](?doc=web/notifications.md). |
| The one confirm | `molbuilder.warningModal` | Every yes/no question the app asks, its shape a contract ([`web/ui-contract.md`](?doc=web/ui-contract.md) § 11, *One confirm*), loaded by the page header on every page. `confirm({title, body, confirmLabel})` asks each in its caller's words and returns a yes/no promise; the sidebar's `projects/dialogs.js` `confirmDestructive` delegates to it. |
| Markdown renderer | `molbuilder.markdownRender` | The **one** place markdown becomes safe HTML (marked → DOMPurify; then lazy KaTeX for `$...$` and `$$...$$` math, set aside before the markdown pass and never read inside code, and lazy mermaid). The Documents tab goes through it. |
| Path helpers | `import { … } from "lib/path-utils.js"`, or `molbuilder.path` from a classic script, read when called | **The browser's one path door**: what a page works out of a path, by one rule each — `basename` (its name), `dirname` (its folder), `stem` and `suffix` (its name without its extension, and the extension — Python's `Path.stem` / `Path.suffix`), `join(folder, name)` (one separator, however the folder ends), `relative(path, root)` (where it lies under a folder: `""` for the folder itself, the parts below it, `null` outside) and `isInside(path, root)`. Inside is the folder or below it, never a name that merely starts the same: `/a/projects2` is not inside `/a/projects`. Path strings only — no file system, no DOM, no server. An ES module the page header loads, mirrored on the global for a classic script (the pattern of `lib/server.js`). Which files are structures is the server's pairing rule, asked of the projects door (`projects.isStructureFile`, [`web/projects.md`](?doc=web/projects.md) § 5), never a suffix test of a page's own. MolView keeps its own: it is sealed ([`web/molview.md`](?doc=web/molview.md)). |
| A command as typed | `molbuilder.typed(...words)` (`lib/molbuilder-runtime.js`) | **The one spelling of a molbuilder command a page shows** ([`execution/job-system.md`](?doc=execution/job-system.md) § 5.3): the program as the server spells it — the `molbuilder-typed` meta the page head carries ([`web/ui-contract.md`](?doc=web/ui-contract.md) § 1) — then the words, `typed("serve", "stop")`. No page spells `molbuilder <verb>` itself; a page whose head carries no such meta throws, named, rather than show a line no shell takes. A template writes the same program as `{{ molbuilder_typed }}`. |
| Element builders | `molbuilder.dom` (`lib/dom.js`, a classic script the page header loads on every page) | **The shared copy of each way a page builds an element**: `el(tag, cls, text)` — a class and text, the text always as text, never markup (the record viewers, the Run panel, the Export bar, the chemistry card, the folder picker, the Spectrum page, the frame-set card); `node(tag, attrs, ...children)` — attributes too, a key the element has as a property set as one (`disabled`, `value`), `class` and `for` as attributes, any other as an attribute, a null value left unset, a handler or markup key (`on…`, `innerHTML`, `outerHTML`, `srcdoc`) refused, a string child as text (the forms, `form-schema.js`, Task setup, the Jobs tab, the Transport tab and its fit row, the Spectrum page); `codeWords(text)` — the server's words drawn, a command in backticks as code ([`web/ui-contract.md`](?doc=web/ui-contract.md) § 12.1), with `wordsText` (the text it draws, for a component that takes text) and `wordsEl` (`el`, its text so drawn). The modal component (`lib/dialog.js`) keeps its own `_node`: MolView imports it, and the MolView demo page loads no header. |
| A vendored library, loaded when first needed | `import { loadScript, loadStylesheet } from "lib/vendor-load.js"` (a classic script reaches it with `import()`) | **The one loader of a file under `static/vendor/`**: `loadScript(src, {global})` and `loadStylesheet(href)` — each file once per page, a second ask waiting on the first; scripts in the order asked; a failure said with the file's name; with `global`, a library already there not fetched again, and one that loads without defining it said by name, the vendor file stale or wrong. Asked by the CodeMirror loader (`codemirror-load.js`), the markdown renderer (marked, DOMPurify, KaTeX, mermaid) and the run history's graph (`projects/checkpoint.js`, gitgraph). MolView's export and the viewers' sealed copies are their own ([`web/molview.md`](?doc=web/molview.md), [`web/vibrationview.md`](?doc=web/vibrationview.md), [`web/spectrumchart.md`](?doc=web/spectrumchart.md)). |
| An edge dragged to resize | `import { dragEdge } from "lib/drag-edge.js"` | **The one way a person drags an edge to set a width**: `dragEdge(edge, {start, move, end, reset})` — the primary button pressed on the edge asks `start()` for the width it begins at, each move hands `move(width)` that width plus the distance dragged, letting go calls `end()`, a double-click `reset()`; the edge takes the keys too ([`web/ui-contract.md`](?doc=web/ui-contract.md) § 4.1); while it drags, the page's frames pass the pointer to the page, the text stays unselected, and the edge is lit, as it is while it holds the keys (`.drag-edge`, `lib/page-shell.css`, its tokens `--drag-edge-*`). What the width is, its bounds and where it is kept are the caller's. Asked by the projects sidebar's edge ([`web/projects.md`](?doc=web/projects.md) § 4, *Layout*) and the JupyterLab page's boundary ([`web/jupyter.md`](?doc=web/jupyter.md) § 4.4). |
| Shared constants | `molbuilder.constants` | The single source of truth for the Results tab's event names (`EVENT_FILE_SELECTED`, `EVENT_INSPECTOR_READY`, `EVENT_SCOPE_CHANGED`) and for `POLL_MS`, how often a live view looks again — the trajectory viewer's ([`web/trajectory.md`](?doc=web/trajectory.md) § 5) and the bench card's ([`web/bench-summary.md`](?doc=web/bench-summary.md) § 2, rule B4: the page polls and says when it last looked) — a frozen object. The sidebar's selection is `projects/state.js`'s, read through its own door ([`web/projects.md`](?doc=web/projects.md) § 2) and kept through `pagePrefs`. |
| What a page keeps in this browser | `molbuilder.pagePrefs` (`lib/page-prefs.js`, a classic script the page header loads before any page's own) | `read(name, {lasting})` / `write(name, value, {lasting})` — every key `molbuilder.` and its name; a value lasts this browser tab's session, the browser tab's own (a tab the browser duplicates starts with a copy), and `{lasting: true}` keeps it in this browser after it closes; `null` drops it; storage the browser refuses reads as nothing kept, and `write` answers false. **Everything a page keeps in the browser goes through it**: the browser tab's id the workspace names its files with, its layout *(the user, 2026-11-10)* — the sidebar's place ([`web/projects.md`](?doc=web/projects.md) § 2), width, collapse and filter — the checkpoint panel's view and open state, the load monitor's collapse, the documents' reading theme, the reports last seen, the notes of what the server read that the person cleared ([`web/notifications.md`](?doc=web/notifications.md) § 3), the JupyterLab page's layout, its boundary and the tab beside Lab ([`web/jupyter.md`](?doc=web/jupyter.md) § 4.4), the Structure-optimization and Spectrum tabs' forms (`formSchema.keepInTab`), each browser tab its own *(the user, 2026-11-11; the Spectrum tab's, 2026-11-14)*. |

**Where a page's state is kept.** **On the server**, in the workspace's files
under the projects folder, each browser tab its own set *(the user,
2026-11-11)* ([`web/workspace.md`](?doc=web/workspace.md) § 4): a
viewer's molecule, the points Retract steps back through and how you were looking at it
([`web/molview.md`](?doc=web/molview.md) § 11.2, § 11.2b), the spectrum's knobs
([`web/spectra.md`](?doc=web/spectra.md) § 7), and the transport form and panel,
the Molbuilder tab's panel and the Structure-optimization and Spectrum panels
([`web/tabs.md`](?doc=web/tabs.md) § 3, § 4, § 6;
[`web/spectra.md`](?doc=web/spectra.md) § 5). **Everything else a page keeps is
kept in this browser**, through `pagePrefs` and nowhere else *(the user,
2026-11-11: unified API, no hand-written copies)* — the list is `pagePrefs`'
row above.

**These share the `lib/` folder but are *not* runtime primitives**; their
substance lives with their real subject:

- **`detection-chip.js`** — *not a neutral UI widget.* It shows each form's own
  electronic state in one line on its Profile card — the answer the server's
  electronic-state class gave for what that form says — and advises nothing.
  Its home is the chemistry card's domain
  ([`science/chemistry-correctness.md`](?doc=science/chemistry-correctness.md) § 2.5).
- **`system-load-monitor.js`** — a self-mounting CPU/RAM/GPU sparkline strip on
  the **Results tab only**, not a shared block; documented in
  [`web/results.md`](?doc=web/results.md) § 6.
- **`form-schema.js`** — a whole subsystem, its own doc **[`web/form-schema.md`](?doc=web/form-schema.md)**.

## 4. Current → target: ES modules

Most of this page — the runtime registry and the building blocks — is still a
**classic `window.molbuilder.*` script**. The one confirm
(`warning-modal.js`), the path helpers (`path-utils.js`), the vendored-file
loader (`vendor-load.js`), the CodeMirror loader (`codemirror-load.js`,
imported by every editor) and the drag edge (`drag-edge.js`) are ES modules, the first two each mirrored on its
global for the classic scripts that still call it.

Converting the registry and these primitives to ES modules is not an item of
[`plans/plan.md`](?doc=plans/plan.md); if it is done, it is grouped **by kind**, not lumped into one
"runtime" bag (a `path.basename` caller shouldn't drag in a notification bar):

- **`notify`** → its own ESM framework ([`web/notifications.md`](?doc=web/notifications.md)).
- **`markdownRender`** → ESM.
- the **registry itself**, the `results` module, and the pure helper
  `constants`, which stays a small standalone
  ESM (not folded into the registry), as `path-utils` is. The
  registry's own load-order role shrinks once everything is a module.

As each one is converted, its "current → target" note here is dropped.
