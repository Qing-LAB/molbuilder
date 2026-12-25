# Notifications — the app-wide message framework

**Role:** contract
**Domain:** web
**Companions:** [`web/runtime.md`](?doc=web/runtime.md) — the registry it registers
with, and the other shared building blocks; [`web/workspace.md`](?doc=web/workspace.md)
— the one source built into the module (a failed save or read); [`web/overview.md`](?doc=web/overview.md)
— the module registry.

`notify` (`lib/app-notifications.js`, `window.molbuilder.notify`) is the **one
consistent surface for system-level messages** that matter regardless of which
tab you're on — a stack of notifications you clear individually. It is built as a
**general framework** any part of the app can call. What an action says once
it has run — a refusal, a failure, an archive that came out incomplete — is a
notification or the page's own status line, never the browser's own `alert()`
([`web/ui-contract.md`](?doc=web/ui-contract.md) § 11); § 3 is the one source
built into the module itself.

## 1. The API — any caller, any level

```js
const h = notify.show({ level: "error", message: "…", id: "save-failed" });
// … later, programmatically:
h.dismiss();
```

| Call | What it does |
|---|---|
| `show({ level, message, id?, detail?, action?, onClear? })` → `{ dismiss }` | Push (or update) a message; returns a handle to dismiss it. `action: {label, href, newTab?}` puts one link in the row — *Sign in*, from the one reader of an answer ([`web/ui-contract.md`](?doc=web/ui-contract.md) § 12), opening a new tab. `onClear()` is called once the row is cleared — its ×, Esc, *Clear all*, or a caller's `clear` — so a caller can remember it (§ 3, the notes of what the server read). |
| `clear(id)` | Remove one message. |
| `clearAll()` | Remove all. |

- **Levels** are `error`, `warn`, `info` (an unknown level falls back to `info`).
- **Dedup by id.** A repeated `id` **updates** its existing row (new message + a
  `×N` counter) instead of stacking — so a burst of the same failure is one row,
  not fifty.
- It **registers with the runtime** (`register("notify", …)`), so a consumer can
  `whenReady("notify")` regardless of load order.
- **Nothing dismisses itself on a timer**: a row stays until it is cleared — its
  ×, Esc, *Clear all*, a caller's `clear` — or, for the failed-save row, until a
  save succeeds (§ 3).

The failed-save row is *not* baked into the API — it is just one caller (§ 3)
layered on top of this general surface. The one reader of a server's answer
(`lib/server.js`) is another: beside *Sign in*, each note of what the server
read, an `info` row (§ 3).

## 2. Where it shows — one host, always present

Messages render into a single host, `#app-notifications`. The important design
point: **the host, its stylesheet, and the script all live together in the shared
`_app_header.html`**, which every tab page includes. So the module and its host
*travel together* — a page can never call `show()` into a missing host, and
messages are never silently dropped.

The host is a `role="region"` live region, `hidden` until there's something to
show. Within it:

- **newest on top**; each row has a **×** dismiss button; a **Clear all (N)**
  button appears once there are 2 or more, above the rows.
- **A height it stops at** (`--notifications-max-h`, 30 % of the window):
  past it the rows scroll within the bar, *Clear all* held in view above
  them — the page body never scrolls, so a bar that grew without one would
  squeeze the content pane to nothing ([`web/ui-contract.md`](?doc=web/ui-contract.md)
  § 3.1).
- **Accessibility:** an `error` row is `role="alert"` (assertive — announced at
  once); `warn`/`info` are `role="status"` with `aria-live="polite"`. Escape
  dismisses the focused row.

## 3. The one built-in source — a failed save or read

The workspace persistence layer, when a save to disk fails, dispatches a
`molbuilder:persist-error` DOM event (`lib/workspace/dispatcher.js`). `notify`
listens for it and shows a single, stable-id error row —
*"Couldn't save state to disk (the reason). Your edits are kept in this page, the badge saying Not on the timeline yet; Retract goes back to the last state that was saved, and a reload of this tab brings back only what was."* A burst of failures updates
that one row rather than stacking. **A save that succeeds lowers it**: the
dispatcher signals `molbuilder:persist-ok` after a write lands, and the row is
cleared — only that row, the others stay — so a warning never outlives the
recovery it warned about.

A **read** that fails — what a page saved, asked for back when it opens or on a
Retract — comes on the same event and is a row of its own: *"What this page
saved earlier could not be read back (the server's reason), so it was not put
back."* A save that lands later does not lower it: it does not put back what
the read could not.

**The other source of rows every page has — what the server read.** Not built
into the module, but on every page: the one reader of a server's answer shows
each note an answer carries in `X-Molbuilder-Said` — a file of another
version, a key not read, a value read in today's meaning — as an `info` row,
each note once a page, so a poll that reads the same older file says it once
([`web/ui-contract.md`](?doc=web/ui-contract.md) § 12;
[`execution/job-contracts.md`](?doc=execution/job-contracts.md) § 6.1b).
**A note you clear stays cleared** *(the user, 2026-12-18)*: one you clear —
its ×, Esc or *Clear all* — the bar shows in this browser never again, on any
page, though the server still says it on every answer that reads the file;
one you have not cleared comes back on each page you open, until you do (how a
caller that shows the notes itself is handed them, a cleared one among them:
[`web/ui-contract.md`](?doc=web/ui-contract.md) § 12). The notes cleared are kept in this browser after it closes, by
their words (`pagePrefs`, lasting — [`web/runtime.md`](?doc=web/runtime.md) § 3):
a note about another file, or another key, is a note of its own.

## 4. Where the module stands

`notify` is a **classic `window.molbuilder.*` script**
([`web/overview.md`](?doc=web/overview.md) § 6).

## 5. Test map

- `test_app_notifications_e2e.py` — the notification bar end to end (show, dedup,
  dismiss, clear-all, the persist-error source).
- `test_reading_by_key.py::test_a_note_the_person_cleared_is_not_shown_again_in_this_browser`
  — § 3's notes of what the server read: cleared with *Clear all*, not shown
  again after the browser closes; not cleared, back on each page; the Export
  bar's line handed none an earlier answer gave.
