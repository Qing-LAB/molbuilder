/* projects/state.js -- shared selection state + the Inquire API.
 *
 * Owns:
 *   * the selection's slots (current_dir / current_file), kept in this tab
 *     through `lib/page-prefs.js`
 *   * the public ``window.molbuilder.projects.*`` API
 *   * the writeFile primitive
 *   * the subscriber pattern (onChange) for selection mutations
 *   * the refresh handler registration (list.js plugs in here)
 *
 * Does NOT own:
 *   * any DOM manipulation
 *   * directory listing (that's list.js -- which subscribes via
 *     setRefreshHandler + responds when state asks for a re-list)
 *
 * Spec: docs/web/projects.md.
 */

import { basename, dirname, relative } from "../path-utils.js";
import {
  apiCopy,
  apiCreateProject,
  apiDelete,
  apiList,
  apiMkdir,
  apiMove,
  apiRead,
  apiReadRange,
  apiRename,
  apiUpload,
  apiWrite,
  apiZipPrepare,
} from "./api.js";
import { pageBusy } from "../page-busy.js";
import { confirmOverwrite } from "./dialogs.js";

/* The selection's two names in what this tab keeps (`lib/page-prefs.js`,
 * `runtime.md` § 3), which keys them `molbuilder.<name>`. */
export const SS_DIR  = "current_dir";
export const SS_FILE = "current_file";
function _prefs() { return window.molbuilder.pagePrefs; }

/* ── The per-tab keying (docs/web/projects.md § 2, 2026-08-19) ─────────
 *
 * Each TAB keeps its own place: the slot actually read and written is
 * `<base>.<page>`, keyed by the route, so Results stays in its run folder
 * while Modify stays in structure/.  The bare key doubles as the shared
 * "most recent place anywhere" -- written on every set, read only when a
 * page has no slot of its own yet (a first visit starts where you last
 * were).
 *
 * ONE reader and ONE writer, exported for the module's own files -- a
 * second site touching the raw keys is how the keying would silently
 * fork (the same rule as workspace tags: isolation holds only if the
 * identity has one home). */
function _pageKey() {
  try {
    return _routeKey(
        (typeof location !== "undefined" && location.pathname) || "/");
  } catch (_) { return "root"; }
}

function _routeKey(route) {
  return String(route || "/").replace(/[^A-Za-z0-9-]+/g, "_")
      .replace(/^_+|_+$/g, "") || "root";
}

/**
 * Hand the selection to ANOTHER tab (docs/web/projects.md § 5): write the
 * TARGET page's own slots, so its per-tab memory shows `dir`/`file` when
 * it next opens.  The cross-tab "Open in Molbuilder" link is the caller;
 * writing the raw keys alone would not do, because a page's own slot
 * shadows the shared fallback.
 */
export function handOffSelection(route, dir, file) {
  const key = _routeKey(route);
  const kept = _prefs();
  const all = [kept.write(SS_DIR + "." + key, dir || ""),
               kept.write(SS_FILE + "." + key, file || ""),
               // The shared most-recent follows, as with any deliberate move.
               kept.write(SS_DIR, dir || ""),
               kept.write(SS_FILE, file || "")];
  return all.every(Boolean)
    ? { ok: true }
    : { ok: false, error: "this browser refused to keep the selection" };
}

export function readSelectionSlot(base) {
  const own = _prefs().read(base + "." + _pageKey());
  if (own !== null) return own;
  return _prefs().read(base) || "";
}

/* True when both the page's own slot and the shared most-recent were kept. */
function _writeSelectionSlot(base, value) {
  const own = _prefs().write(base + "." + _pageKey(), value);
  return _prefs().write(base, value) && own;     // the shared most-recent
}

// Module-private state.
let projectsRoot = null;
const selectionSubscribers = new Set();
// Commit subscribers — the universal "the user double-clicked
// (or otherwise committed) this file" signal.  Per
// docs/web/tabs.md sidebar selection alone is a
// preview/candidate, NOT a tab-level action; ``publishCommit``
// fires only when the sidebar (or another deliberate publisher)
// says "this is the file the user actually wants to use."  The
// Molbuilder tab subscribes to drive _commitFile; future form
// tabs gate their auto-rebuild on this event.
const commitSubscribers = new Set();

/* "The files under this folder changed UNDERNEATH you" -- a fourth kind of
 * event.  `onChange` says the SELECTION moved and
 * `onCommit` says the user chose a file; neither fires when the same folder
 * suddenly holds different bytes, which is exactly what a checkpoint restore
 * does: it can swap `task.json` for `task.1st.json` while a tab is showing
 * the first one.  Reported 2026-08-24 -- Task setup kept displaying stages
 * and a bench that the folder no longer had. */
const folderSubscribers = new Set();
// list.js registers itself here at init time; state's refresh() invokes
// it to ask the list module to re-list the current directory.  Single
// handler (not a set) because there's exactly one list view per page.
// The file doors never call it: they announce (`_changed`).
let refreshHandler = null;

// ``navigateTo`` below refuses while the page-wide busy fence
// (``lib/page-busy.js``, ui-contract.md § 10) is claimed (§ 8.5
// defense-in-depth for programmatic callers).

// ----- shared subscriber helpers --------------------------------- //
//
// Two contracts driven by docs/web/projects.md:
//
//   * Registration is idempotent intent.  Re-registering the same
//     callback (by reference) is a programming error and THROWS.
//     Catches forgotten-unsubscribe / double-init bugs at the call
//     site instead of letting them silently no-op.
//   * Publish snapshots subscribers BEFORE iterating.  Subscribers
//     added during a publish loop fire only on subsequent events --
//     they already received the current state via fire-once-
//     immediately on their own subscribe call.  This guarantees
//     every subscriber fires exactly once per state change.
//
// Errors thrown by individual subscriber callbacks are caught and
// swallowed (per-subscriber error isolation) so one bad subscriber
// can't poison the publish loop for the rest.

function _registerSubscriber(set, cb, label) {
  if (set.has(cb)) {
    throw new Error(
      label + ": this callback is already registered.  Call the "
      + "returned unsub() before re-subscribing."
    );
  }
  set.add(cb);
}

function _publishToSet(set, payload) {
  // Snapshot first so new subscribers added inside a callback are
  // NOT visited (they got the current state via fire-once-immediately
  // on their own subscribe call).
  const snapshot = Array.from(set);
  for (const cb of snapshot) {
    // Skip subscribers that were removed during the loop (e.g. a
    // subscriber that calls its own unsub() inside its callback).
    if (!set.has(cb)) continue;
    try { cb(payload); } catch (_) { /* per-subscriber isolation */ }
  }
}

// ----- internal: publish loops ----------------------------------- //

function publishSelectionChange(payload) {
  // Caller may supply the payload explicitly when what the tab keeps
  // can't be relied on (e.g. setShared in a private window, where the
  // browser refused to keep it).  When omitted, read live from it.
  if (!payload) {
    payload = {
      dir:  readSelectionSlot(SS_DIR),
      file: readSelectionSlot(SS_FILE),
    };
  }
  _publishToSet(selectionSubscribers, payload);
}

/** Announce that ``dir``'s CONTENTS changed on disk.
 *
 * Not a selection change: the selection is exactly where it was, which is
 * why `publishSelectionChange` is the wrong door -- a subscriber that
 * re-reads on selection would not fire, and one that repainted on every
 * selection publish would repaint constantly for no reason.
 *
 * Payload is ``{dir, by}``.  A subscriber compares ``dir`` against the
 * folder it is showing and re-reads only its own; ``by`` names the writer
 * when it named itself, so a page skips its own write's announcement.
 */
function publishFolderChanged(dir, by) {
  _publishToSet(folderSubscribers, { dir: folderKey(dir), by: by || null });
}

/** A folder as an announcement names it: its absolute path, no trailing
 *  slash -- the one spelling every subscriber compares. */
export function folderKey(dir) {
  return String(dir || "").replace(/\/+$/, "");
}

/* THE FOLDERS A FILE DOOR CHANGED, ANNOUNCED (`web/projects.md` § 2): every
 * door below that writes, makes, renames, moves, copies or deletes calls
 * this once it has succeeded, with each folder whose contents it changed --
 * and a folder it took away -- so no caller announces or re-lists by hand.
 * ``by`` is the caller's name when it asked to be named (``opts.by``). */
function _changed(by, ...dirs) {
  const seen = new Set();
  for (const d of dirs) {
    const dir = folderKey(d);
    if (dir && !seen.has(dir)) {
      seen.add(dir);
      publishFolderChanged(dir, by);
    }
  }
}

/** The folder ``path`` sits in; a top-level entry's is the projects root. */
function _parentOf(path) {
  return dirname(path) || projectsRoot;
}

// Universal "the user committed this file" publish.  Called by
// the sidebar on dblclick; tabs subscribe via projects.onCommit
// to run their "use this file" action (Load into the Molbuilder
// workspace, rebuild a form's structure section, etc.).
//
// Single-click on a file still goes through ``setShared`` ->
// ``publishSelectionChange`` (preview/candidate); commit is a
// distinct event that requires deliberate user intent.  See
// docs/web/tabs.md.
//
// Also updates the global pick (``setShared``) so cross-tab
// handoff through what the tab keeps works without the publisher
// having to call both.  This mirrors the real-user flow: a
// dblclick fires setShared on the first click, then publishCommit
// from the dblclick; programmatic callers shouldn't have to know
// that detail.  setShared's own onChange fans out for
// preview/candidate-tracking subscribers; publishCommit's
// commitSubscribers fan out for tab-level "use this file"
// subscribers.
// THE SECOND ARGUMENT IS A FULL PATH, not a bare name.  `list.js` publishes
// `publishCommit(currentPath, fullPath)`, and every subscriber uses it as a
// path -- `structure-optimization` takes its name back out of it
// (`path-utils.basename`).
export function publishCommit(dir, path) {
  const file = path;
  // Update the kept selection + onChange subscribers FIRST so a
  // subscriber that gates on getCurrentFile() inside its
  // onCommit handler sees the new pick already in place.
  //
  // Skip setShared when the current pick already matches.  A
  // real-user dblclick goes through list.js as TWO click events +
  // one dblclick, and each click already called setShared; a third
  // onChange fan-out here would re-run every selection subscriber
  // for nothing.
  const dirSafe  = dir  || "";
  const fileSafe = file || "";
  const currentDir  = readSelectionSlot(SS_DIR);
  const currentFile = readSelectionSlot(SS_FILE);
  if (currentDir !== dirSafe || currentFile !== fileSafe) {
    setShared(dirSafe, fileSafe);
  }
  _publishToSet(commitSubscribers, {
    dir:  dirSafe,
    file: fileSafe,
  });
}

// ----- exposed to other modules ---------------------------------- //

export function setShared(dir, file) {
  // Defense-in-depth busy guard.  The cover already blocks clicks
  // while the fence is claimed; this rejects programmatic mutations
  // too so a tab-level navigator (e.g. the /results file-picker
  // dropdown in ``lib/results/file-picker.js``) can't slip a
  // directory change past an active operation.
  // Returns {ok, error?} so callers can branch (most callers don't
  // check the return value).  See docs/web/projects.md
  if (pageBusy.isClaimed()) {
    return {
      ok:    false,
      error: "page is busy: " + (pageBusy.reason() || "operation in progress"),
    };
  }
  // The browser may refuse to keep it (a full quota, a private window).
  // Per design § 11.4, and as every file call never throws (`projects.md`
  // § 5), the new state is published regardless so subscribers still
  // update; the cursor just won't survive a reload.
  const payload = { dir: dir || "", file: file || "" };
  const keptDir = _writeSelectionSlot(SS_DIR, payload.dir);
  if (!(_writeSelectionSlot(SS_FILE, payload.file) && keptDir)) {
    // Logged loud-but-non-fatal so a developer notices in DevTools.
    // No user-facing error -- the page keeps working.
    console.warn("molbuilder.projects.setShared: this browser refused to "
                 + "keep the selection; it won't survive a reload");
  }
  publishSelectionChange(payload);
  return { ok: true };
}

/* THE PROJECTS ROOT'S ANSWER, settled once (docs/web/projects.md § 5):
 * `{ok: true, root}` when the sidebar's start resolves the root, `{ok:
 * false, error}` when it cannot -- `error` in the words the sidebar's list
 * shows.  Whoever needs the root before the start has answered -- a folder
 * picker, the notebook tab -- waits on it; asked after, it is answered at
 * once. */
let _answerRoot = null;
const _rootAnswer = new Promise((resolve) => { _answerRoot = resolve; });

export function setProjectsRoot(root) {
  projectsRoot = root;
  // A promise settles once: the first root the start resolves answers.
  if (projectsRoot) _answerRoot({ ok: true, root: projectsRoot });
}
/** The sidebar's start could not resolve the root: ``error`` says why. */
export function projectsRootUnavailable(error) {
  _answerRoot({ ok: false, error: String(error) });
}
/** The root's answer, once the sidebar's start has one. */
export function whenProjectsRoot()    { return _rootAnswer; }
export function getProjectsRoot()     { return projectsRoot; }

/* THE SERVER'S PAIRING RULE, as the page header states it: the suffixes of
 * a structure file molbuilder reads (`molstruct.GEOMETRY_SUFFIXES`), the
 * one it writes, which a sidecar pairs with (`runfiles.PAIRED_SUFFIX`), the
 * sidecar's own (`runfiles.SIDECAR_SUFFIX`) -- and the name rule in words
 * (`runfiles.NAME_WORDS`): the app's template context puts them there for
 * every page
 * (`app._inject_tabs`), so a page has them from its first moment.  Read at
 * the first question, kept. */
let pairingRule = null;

function _pairing() {
  if (pairingRule === null) {
    const said = (document.querySelector(".app-header") || {}).dataset || {};
    pairingRule = {
      read: (said.structureSuffixes || "").toLowerCase().split(" ")
        .filter(Boolean),
      paired: (said.pairedSuffix || "").toLowerCase(),
      sidecar: (said.sidecarSuffix || "").toLowerCase(),
      nameWords: said.nameWords || "",
    };
  }
  return pairingRule;
}

/** Whether ``path`` names a structure file molbuilder reads, by the
 *  server's pairing rule. */
export function isStructureFile(path) {
  const name = String(path || "").toLowerCase();
  return _pairing().read.some((s) => name.endsWith(s));
}

/** Whether ``path`` names the geometry a sidecar pairs with -- the one
 *  molbuilder writes; a `.pdb` is read, never written, and holds none. */
export function isPairedFile(path) {
  const paired = _pairing().paired;
  return !!paired && String(path || "").toLowerCase().endsWith(paired);
}

/** The suffix a structure is written under, ``.xyz``. */
export function pairedSuffix() { return _pairing().paired; }

/** The suffixes of the structures molbuilder reads, ``[".xyz", ".pdb"]``. */
export function structureSuffixes() { return _pairing().read.slice(); }

/** The suffix of a structure's sidecar, ``.molstruct.json``. */
export function sidecarSuffix() { return _pairing().sidecar; }

/** The name rule in words, as every hint says it (`runfiles.NAME_WORDS`). */
export function nameWords() { return _pairing().nameWords; }

export function setRefreshHandler(handler) { refreshHandler = handler; }

// ----- Public Inquire API (mounted on window.molbuilder.projects) //

export function relativeToProjects(path) {
  if (!path || !projectsRoot) return path || "";
  const rel = relative(path, projectsRoot);
  if (rel === null) return path;
  return rel || "/";
}

/** True when ``dir`` is the projects/ root itself (or unset).
 *  Used by callers that need to gate "no operation at depth 0"
 *  behaviour: ``+ New subdir`` visibility, ``+ Upload`` visibility,
 *  a Save that has no folder to write into, etc.  Centralised here so every
 *  caller agrees on what "at the root" means (handles trailing-
 *  slash edge cases). */
export function atProjectsRoot(dir) {
  if (!dir) return true;
  if (!projectsRoot) return true;
  return relative(dir, projectsRoot) === "";
}

async function readCurrentFile(opts) {
  // Per design § C3 ReadResult:
  //   * null  — no file is currently selected (cursor's file slot empty)
  //   * {ok:true, path, text}   — read succeeded
  //   * {ok:false, error}       — read failed
  // The null case is INTENTIONALLY distinct from a failure so callers
  // can render "no file selected" vs "read failed" differently.
  const path = readSelectionSlot(SS_FILE);
  if (!path) return null;
  const j = await apiRead(path, opts);
  if (!j.ok) return { ok: false, error: j.error || "read failed" };
  return { ok: true, path: j.path, text: j.text };
}

async function refresh(opts) {
  // Returns {ok:true} | {ok:false, error} -- the files layer's result,
  // never a throw (`projects.md` § 5).
  const dir = readSelectionSlot(SS_DIR) || projectsRoot;
  if (!dir) {
    return { ok: false, error: "no current directory to refresh" };
  }
  if (!refreshHandler) {
    // initList() registers itself as the refresh handler.  If we
    // got here without one, the sidebar's init order is broken --
    // log loud-but-non-fatal so a developer notices.
    console.warn(
      "molbuilder.projects.refresh(): no refresh handler registered.  "
      + "list.js should call setRefreshHandler(openDir) at init time."
    );
    return { ok: false, error: "no refresh handler registered" };
  }
  try {
    await refreshHandler(dir);
    return { ok: true };
  } catch (e) {
    return {
      ok:    false,
      error: "refresh failed: " + (e && e.message ? e.message : String(e)),
    };
  }
}

/**
 * Low-level primitive: write text (or a Blob) to a specific path.
 *
 * For a string ``text`` argument the path is sent to
 * /api/files/write as JSON with ``opts.expected_mtime``, the write's one
 * conflict rule (an existing file written with none answers the one
 * "already here" 409); the backend validates (inside an allowed root,
 * depth >= 1, parent exists, etc.).
 *
 * For a Blob argument (viewer animation / image export
 * save-to-project) the call is routed to /api/files/upload as a
 * multipart POST: ``opts.autoRename`` picks ``<stem>-2<ext>`` for a name
 * already there, else ``overwrite=true``.  Same envelope shape on
 * return.
 *
 * Returns:
 *   * ``{ok: true, path, relPath, size, mtime}`` on success, the
 *     folder written into announced (`_changed`).
 *   * ``{ok: false, error}`` on any backend failure (409 conflict,
 *     400 bad path, 403 perm denied, etc.).  Callers display
 *     ``error`` verbatim to the user; backend messages already
 *     say what to do.
 */
export async function writeFile(path, text, opts) {
  // Binary path.  Blob | File only — TypedArray /
  // ArrayBuffer fall through to the text path and the server
  // 400's with "text must be a string" (callers needing raw
  // bytes should wrap in ``new Blob([typedArray])`` first).
  // We split path into parent dir + filename so the upload
  // endpoint (which takes target_dir + filename) gets the right
  // pieces without a second roundtrip.
  const isBlob = (typeof Blob !== "undefined" && text instanceof Blob)
              || (typeof File !== "undefined" && text instanceof File);
  if (isBlob) {
    const dir = dirname(path);
    if (!dir) {
      return { ok: false,
               error: "writeFile: path must be absolute, got " + path };
    }
    const filename = basename(path);
    // opts.autoRename (camelCase from the embed) maps to the
    // server's auto_rename form field.  When set, overwrite is
    // intentionally omitted so the server falls through to the
    // suffix-picker path rather than clobbering; otherwise the
    // default is overwrite=true.
    const useAutoRename = opts && opts.autoRename;
    const w = await apiUpload(dir, text, {
      filename:    filename,
      overwrite:   useAutoRename ? false : true,
      auto_rename: !!useAutoRename,
      signal:      opts && opts.signal,
    });
    if (!w.ok) {
      const err = { ok: false, error: w.error };
      if (w.aborted) err.aborted = true;
      return err;
    }
    _changed(opts && opts.by, dir);
    return {
      ok:      true,
      path:    w.path,
      relPath: relativeToProjects(w.path),
      size:    w.size,
      mtime:   w.mtime,
    };
  }
  const w = await apiWrite(path, text, opts);
  if (!w.ok) {
    // Preserve `actual_mtime` on a 409 edit-conflict so tabs can
    // distinguish edit-conflict from other failures per design § 6.2.
    // Also preserve `aborted` if a Cancel cancelled the write.
    const err = { ok: false, error: w.error };
    if (w.actual_mtime != null) err.actual_mtime = w.actual_mtime;
    if (w.aborted) err.aborted = true;
    return err;
  }
  _changed(opts && opts.by, _parentOf(w.path || path));
  return {
    ok:       true,
    path:     w.path,
    relPath:  relativeToProjects(w.path),
    size:     w.size,
    mtime:    w.mtime,
  };
}

// ---- Public mutator wrappers ------------------------------------ //
//
// Thin pass-throughs over api.js that ALSO announce the folders they
// changed on success (`_changed`, web/projects.md § 2), on the public
// ``window.molbuilder.projects.*`` surface so tab-level code (the
// /results file-picker dropdown at ``lib/results/file-picker.js``)
// can call them without reaching into ``projects/api.js`` directly.
//
// NONE of these refuse while the page busy fence is claimed: an
// operation holding the fence calls them as its own steps, and
// guarding them would deadlock it.  The cover keeps user clicks
// from reaching them meanwhile.
//
// Each wrapper:
//   1. Calls the underlying api function.
//   2. On success, announces each folder whose contents it changed --
//      and a folder it took away -- in ``opts.by``'s name when given;
//      whoever shows one of them follows it (the sidebar re-lists it).
//   3. Returns the api response verbatim so the caller sees the
//      same {ok, ...} envelope shape.

/** Read a file's contents (returns ``{ok, text, mtime, ...}`` or
 *  ``{ok:false, error}``).  Companion to ``readCurrentFile()``
 *  which is the no-argument form keyed on the sidebar's current
 *  selection.  ``opts.signal`` honoured (per docs/web/
 *  projects.md). */
/** List a directory's entries for a CONSUMER (e.g. the Results file-picker) that needs to
 *  enumerate a dir independently of the sidebar's own view -- so no tab hand-rolls an
 *  ``/api/files/list`` fetch.  Format-blind; returns the ``/api/files/list`` envelope
 *  (``{ok, entries, ...}`` | ``{ok:false, error}``).  ``opts.signal`` aborts a slow scan. */
export async function listDir(path, opts) {
  return await apiList(path, opts);
}

export async function readFile(path, opts) {
  return await apiRead(path, opts);
}

/** Read a byte window from ``path``.  ``offset`` defaults to 0;
 *  negative values read from EOF (``offset = -N`` -> last N bytes,
 *  clamped to file size).  ``maxBytes`` left out, the server's own
 *  window, which its answer names (``window_bytes``); given, up to the
 *  server's ceiling.  Returns ``{ok, path, offset, length, file_size,
 *  size_words, window_bytes, mtime, text, eof}`` on success or
 *  ``{ok:false, error}`` on failure -- same envelope shape as every
 *  other projects.* read (`web-api.md`, `/api/files/read_range`).
 *
 *  Used by the paginated source inspector so large logs page in
 *  chunks instead of crashing the 16 MB single-shot read.
 *  ``opts.signal`` honoured. */
async function readRange(path, offset, maxBytes, opts) {
  return await apiReadRange(path, offset, maxBytes, opts);
}

/** Create a new project directory at the projects root, announced.
 *  ``opts.signal`` honoured. */
async function createProject(name, opts) {
  const r = await apiCreateProject(name, opts);
  if (r && r.ok) _changed(opts && opts.by, projectsRoot);
  return r;
}

/** Make a subdirectory under ``parent``, ``parent`` announced.
 *  ``opts.signal`` honoured. */
async function mkdir(parent, name, opts) {
  const r = await apiMkdir(parent, name, opts);
  if (r && r.ok) _changed(opts && opts.by, parent);
  return r;
}

/** Delete a file or directory.  ``recursive`` (default false)
 *  must be explicit for directory deletes.  The containing folder and
 *  the path gone are announced.  ``opts.signal`` honoured. */
async function deleteEntry(path, recursive, opts) {
  const r = await apiDelete(path, recursive, opts);
  if (r && r.ok) _changed(opts && opts.by, _parentOf(path), path);
  return r;
}

/** Rename a file or directory in place.  ``new_name`` is the new
 *  basename (no path separators; no ``..``).  The parent folder and the
 *  old path are announced.  ``opts.signal`` honoured.
 *
 *  Per design § C5.  Atomic-no-overwrite: backend returns 409 if
 *  ``new_name`` already exists in the parent. */
async function rename(path, newName, opts) {
  const r = await apiRename(path, newName, opts);
  if (r && r.ok) _changed(opts && opts.by, _parentOf(path), path);
  return r;
}

/** Move ``path`` (a file; not a directory in v1) into ``destDir``.
 *  Sidecar-aware: on a paired file (`isPairedFile`), the .molstruct.json
 *  moves atomically.  Optional ``opts.newName`` renames during the
 *  move.  The source's folder, the destination and the old path are
 *  announced.  ``opts.signal`` honoured. */
async function move(path, destDir, opts) {
  const r = await apiMove(path, destDir, opts);
  if (r && r.ok) _changed(opts && opts.by, _parentOf(path), destDir, path);
  return r;
}

/** Copy ``path`` to ``destDir``.  Sidecar-aware on a paired file.  Optional
 *  ``opts.newName`` renames the copy; required when destDir is the
 *  source's parent.  ``destDir`` announced.  ``opts.signal`` honoured. */
async function copy(path, destDir, opts) {
  const r = await apiCopy(path, destDir, opts);
  if (r && r.ok) _changed(opts && opts.by, destDir);
  return r;
}

/** Upload a file into ``targetDir``.  ``opts.signal`` honoured.
 *  ``targetDir`` announced.  Adds ``relPath`` to the success envelope
 *  (the backend answers ``path``: ``{ok, path, size, mtime}``, or for a
 *  structure file, written as a pair, ``{ok, path, notices}`` --
 *  `model/structure.md` § 2.4).  A name already in the folder is asked
 *  about here, and the caller never sees the 409 (`projects.md` § 3). */
async function upload(targetDir, file, opts) {
  let r = await apiUpload(targetDir, file, opts);
  /* A NAME ALREADY HERE: THE DOOR ITSELF ASKS, as the save door does
   * (`projects.md` § 3), naming what a yes replaces -- the server's
   * `replaces` -- and the caller never sees the 409. */
  if (r && r.needsOverwrite) {
    if (!(await confirmOverwrite(r.replaces))) {
      return { ok: false, cancelled: true };
    }
    r = await apiUpload(targetDir, file,
                        Object.assign({}, opts, { overwrite: true }));
  }
  if (r && r.ok) {
    if (r.path && !r.relPath) {
      r.relPath = relativeToProjects(r.path);
    }
    _changed(opts && opts.by, targetDir);
  }
  return r;
}

/** Programmatic navigation -- the public-API form of openDir.
 *
 *  Per docs/web/projects.md § C7: takes an absolute
 *  path + optional opts, lists the directory, updates the cursor
 *  + sidebar DOM, and returns:
 *     ``{ok: true, path, entries}``   on success
 *     ``{ok: false, error}``          on failure
 *
 *  The actual implementation lives in list.js as ``openDir``;
 *  navigateTo is wired by ``setNavigateToImpl`` at sidebar init
 *  time.  Until that wiring fires (pre-init or in a tab that
 *  doesn't load the sidebar), navigateTo returns the documented
 *  error envelope rather than throwing.
 *
 *  Busy guard (§ 8.5 defense-in-depth): navigateTo early-returns
 *  ``{ok: false, error: "page is busy: <reason>"}`` while the page
 *  busy fence is claimed -- the impl (openDir) is NEVER called in
 *  that case.  openDir itself is intentionally NOT guarded because
 *  it doubles as the refresh handler -- the sidebar re-listing a folder
 *  an operation holding the fence announced; the guard lives at the
 *  public-surface layer here so external callers respect the contract
 *  without deadlocking that re-list.
 */
let _navigateToImpl = null;
async function navigateTo(absPath, opts) {
  // Defense-in-depth busy guard per § 8.5.  openDir (the underlying
  // impl) is intentionally NOT guarded because it doubles as the
  // refresh handler, re-listing an announced folder mid-operation.  The
  // public-surface wrapper enforces the contract here: external
  // callers go through navigateTo and get the refusal; internal
  // callers go through openDir directly and bypass it intentionally.
  if (pageBusy.isClaimed()) {
    return {
      ok:    false,
      error: "page is busy: " + (pageBusy.reason() || "operation in progress"),
    };
  }
  if (typeof _navigateToImpl !== "function") {
    return {
      ok:    false,
      error: "navigateTo unavailable: sidebar not initialised",
    };
  }
  return _navigateToImpl(absPath, opts);
}
/** Wire navigateTo's impl from list.js (the openDir export).
 *  Called once at sidebar init.  Idempotent. */
export function setNavigateToImpl(fn) { _navigateToImpl = fn; }

/** What a sidebar action says once it has run -- a refusal, a failure, an
 *  archive that came out incomplete (`ui-contract.md` § 11): a row of the
 *  notification bar.  Its words are its id, so the same words twice are one
 *  row, counted, and different ones each keep their own. */
export function tell(level, message) {
  window.molbuilder.notify.show({ level, message, id: "projects: " + message });
}

export const projects = {
  getCurrentDir:       () => readSelectionSlot(SS_DIR),
  getCurrentFile:      () => readSelectionSlot(SS_FILE),
  // The resolved projects/ root path (GET /api/files/roots, its one root)
  // -- read by a page that names a folder relative to it (the JupyterLab
  // tab's selected folder).  Returns "" until the sidebar's bootstrap has
  // resolved /api/files/roots.
  getProjectsRoot:     () => getProjectsRoot() || "",
  // True when ``current_dir`` is unset or equals the projects/ root.
  // Consumers (the Save buttons) use this to gate "is there a folder to
  // write into?" -- a raw ``!!dir`` truthy-check would enable Save at the
  // projects root, where nothing may be written.
  atRoot:              () => atProjectsRoot(
                          readSelectionSlot(SS_DIR)),
  onChange: (cb) => {
    _registerSubscriber(selectionSubscribers, cb, "onChange");
    // Fire once immediately so subscribers can initialise from the
    // current state without a separate getCurrent* call.
    try {
      cb({
        dir:  readSelectionSlot(SS_DIR),
        file: readSelectionSlot(SS_FILE),
      });
    } catch (_) { /* swallow */ }
    return () => selectionSubscribers.delete(cb);
  },
  // Commit-event subscription.  Fires when the user double-clicks
  // a file in the sidebar (or another publisher calls
  // publishCommit explicitly).  Does NOT fire-on-subscribe — a
  // commit is a discrete event, not a state to mirror; subscribers
  // would over-react to the initial fire if it ran on every
  // mount.  Returns an unsubscribe function.
  onCommit: (cb) => {
    _registerSubscriber(commitSubscribers, cb, "onCommit");
    return () => commitSubscribers.delete(cb);
  },
  /* Subscribe to "this folder's files changed on disk".  Like onCommit and
   * unlike onChange, it does NOT fire on subscribe: there is no state to
   * mirror, only an event that has or has not happened.  Returns an
   * unsubscribe function. */
  onFolderChanged: (cb) => {
    _registerSubscriber(folderSubscribers, cb, "onFolderChanged");
    return () => folderSubscribers.delete(cb);
  },
  /* Publish one.  The checkpoint panel calls this after a restore; any
   * writer that rearranges a folder behind an open tab should too. */
  publishFolderChanged,
  folderKey,
  // Publish a commit event directly.  Sidebar list.js calls this
  // from its dblclick handler; programmatic callers (e.g. the
  // file-picker dropdown on /results, future test harnesses) can
  // also drive commits without synthesising a DOM event.  Mirrors
  // setShared's pattern: the mutator + the subscription live in
  // the same namespace.
  publishCommit,
  handOffSelection,
  readCurrentFile,
  relativeToProjects,
  refresh,
  writeFile,
  // ---- Public mutator + navigation surface ---------------------- //
  // External callers (the /results tab-level file-picker dropdown at
  // ``lib/results/file-picker.js``) use these WITHOUT reaching into
  // ./api.js directly.  Each mutator announces the folders it changed on
  // success (`_changed`); whoever shows one follows it.
  readFile,
  readRange,
  listDir,
  createProject,
  mkdir,
  deleteEntry,
  rename,
  move,
  copy,
  upload,
  // What a folder's archive would hold, before any byte is sent.
  zipPrepare: apiZipPrepare,
  setShared,
  navigateTo,
  // The projects root's answer, once the sidebar's start has one (§ 5).
  whenProjectsRoot,
  // Whether a path names a structure file, and the one a sidecar pairs
  // with, by the server's pairing rule -- and that one's suffix.
  isStructureFile,
  isPairedFile,
  pairedSuffix, structureSuffixes, sidecarSuffix, nameWords,
};
