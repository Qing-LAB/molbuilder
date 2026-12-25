/* molbuilder Modify tab -- op controls + state-timeline, NO structure data of its own.
 *
 * The MolView module owns the
 * viewer, the render loop, the selection panel, AND the structure itself.
 * This file is handed that viewer and holds ONLY:
 *
 *   * the edit-op controls -- Atom (Delete, Add atom), Transform (Translate, Center,
 *     Rotate, Orient).  Each POSTs op-PARAMS via
 *     ``molview.data.applyOp(op, args)``; the MODULE builds the structure body from its own
 *     data and applies the response atomically.  This file
 *     never sends or holds structure geometry/metadata.
 *   * the state timeline -- "Save state" (``data.save(1)``) / "Retract" (``data.load(-1)``)
 *     and the reload-restore (``data.load(0)``).
 *   * op-tab enablement + anchor readouts, read LIVE off the unified API
 *     (``_elements`` -> getElements).  There is NO local
 *     ``state.*`` structure mirror -- the ``state`` object below is just the in-flight lock.
 *
 * The viewer, click-select, halos, measurement, toggles, and persistence are all the
 * module's (mounted by modify/selection-bootstrap.js into the empty #molview-host).
 *
 * Spec: docs/web/tabs.md; docs/web/molview.md.
 */
import { formula as mvFormula, toDisplay as displayNumber }
    from "/static/lib/molview/index.js";
import { NO_STRUCTURE_WORDS, landedWords } from "/static/lib/structure-card.js";

/**
 * Start the Modify tab's op controls against a viewer.
 *
 * @param viewer  the handle `mount` returned — this page's viewer. It is passed
 *                in by modify/selection-bootstrap.js, which mounts it. Nothing
 *                here looks a viewer up: the only way to one is the handle you
 *                were handed (molview.md § 5.6), and there is nowhere to look.
 */
/* THE ONE OP WRAPPER, LENT TO THE SIBLING PANELS.
 *
 * `postOp` below owns four things no panel should own twice: the in-flight
 * lock, the edit-status line, the selection refresh and the state-timeline
 * refresh.  The Slab panel needs all four.
 *
 * It is created inside `init` because it closes over this page's state, so the
 * door is published here once init has run.  One Modify page per document, so
 * one door.  (ui-contract.md § 1: a thing used by more than one caller has
 * exactly one owner.) */
let _postOp = null;

export function runOp(path, extraBody, words) {
    return _postOp
        ? _postOp(path, extraBody, words)
        : Promise.resolve(null);
}

export function init(viewer) {
    "use strict";

    const $ = (id) => document.getElementById(id);

    // Transient UI state ONLY -- the in-flight op lock.  There is NO local structure
    // mirror: every geometry/metadata read goes LIVE through the unified molview.data API
    // (getStructure / getElements / getCoordinates), so the Modify tab holds zero copies of
    // the structure and can never drift from the single source.  The op-REQUEST body is
    // built inside the module (`applyOp`), not here.
    const state = {
        inFlight: false,       // true while an /api/modify/* fetch is open
    };

    // The reload-restore, so `init` can hand it to the owner (see the bottom of
    // this file).  Set once, at the end of the wiring block.
    let _restored = null;

    // ----- Unified data model + persistence accessors ---------------- //
    //
    // Every structure read, every edit, every selection op and every
    // state-timeline call goes through the viewer this page mounted
    // (molview.md § 9.3).  Reload-restore is `load(0)`, which reads the state
    // this viewer's own tag was saved under.
    function _data() {
        return (viewer && viewer.ok) ? viewer.data : null;
    }

    // ----- Selection helpers ----------------------------------------- //
    //
    // The selection store is the canonical source of truth.  These
    // helpers read live so ops always see the current selection
    // without keeping a local mirror.  ``selectedIndices()`` returns
    // a sorted-ascending number[].

    // Selection reads/writes go through the unified model's selection
    // sub-namespace (``molview.data.selection``) -- never a direct
    // store reach.  Read-live so ops see the current selection without
    // a local mirror.
    function _selStore() {
        const d = _data();
        return (d && d.selection) ? d.selection : null;
    }
    /* WHICH ATOMS ARE SELECTED — AS A SET, AND NOT IN ANY ORDER.
     *
     * The store SORTS (`add()` does), and *All* / *Invert* / a filter build
     * one with no pick order at all.  Ordered gestures
     * read the ruler's track instead — `pickedInOrder()` below.
     *
     * `get()` is the selection door's read and hands back its
     * own copy (molview.md § 9.5). */
    function selectedIndices() {
        const s = _selStore();
        return s ? s.get() : [];
    }
    /* THE ORDERED TRACK, for the gestures whose answer is WHICH WAS FIRST
     * (molview.md § 11.6).  `model-jobs.js`'s `ordered` column already sends
     * these ops the picks; this is the same read, so the readout above a
     * button names the atoms the server will actually be given. */
    function pickedInOrder() {
        const d = _data();
        return (d && d.measurement) ? d.measurement.getState().picks : [];
    }

    // Structure reads through the unified API -- the SINGLE source (no state.* mirror).
    // A cheap accessor: getElements maps the store atoms without a full clone.
    function _elements() {
        const d = _data();
        return (d && typeof d.getElements === "function" && d.getElements()) || [];
    }
    function _nAtoms() { return _elements().length; }

    // The 3Dmol viewer, the render loop, the view chrome, the atom list and
    // click-to-select are the MODULE's (molview.mount, from
    // selection-bootstrap.js): this file has no viewer handle and no raw-3Dmol reach.

    // Edit-panel button enablement + per-op anchor readouts.
    //
    // Called from two places:
    //   1. The selection store's subscriber (re-runs on every store
    //      mutation) so buttons follow the live selection.
    //   2. ``postOp()`` start/end to flip enablement during in-flight
    //      requests (otherwise a double-click could submit twice).
    //
    // Selection is read live from the store.
    function refreshSelectionUI() {
        const sel    = selectedIndices();
        // The ordered ops read the ruler, so their readouts and their
        // enablement must read the same thing the server will be sent.
        const picks  = pickedInOrder();
        const locked = state.inFlight;
        const els    = _elements();   // LIVE elements from molview.data (no state.* mirror)

        // Delete: any selection + no op in flight.
        const deleteBtn = $("delete-apply");
        if (deleteBtn) deleteBtn.disabled = locked || sel.length === 0;

        // Add atom: one anchor, or none -- and none means the world origin
        // (molview.md § 11.1, `emptySelection: "origin"`).  Only an ambiguous
        // selection of two or more disables it, because that is the one case
        // with no answer: which of them would the offset be measured from?
        const addBtn = $("add-apply");
        const anchorReadout = $("add-anchor-readout");
        if (addBtn && anchorReadout) {
            if (sel.length === 1) {
                const a = sel[0];
                addBtn.disabled = locked;
                anchorReadout.textContent =
                    `Anchor: #${displayNumber(a)} ${els[a]}`;
            } else if (sel.length === 0) {
                // NAMED, not blank.  "(none)" read as "this cannot run yet";
                // the offset does have a reference here, and saying which one
                // is what makes the enabled button make sense.
                addBtn.disabled = locked;
                anchorReadout.textContent = "Anchor: origin (0, 0, 0)";
            } else {
                addBtn.disabled = true;
                anchorReadout.textContent =
                    "Anchor: pick one atom, or none for the origin";
            }
        }

        // Orient: exactly two anchors + no op in flight.
        const orientBtn = $("orient-apply");
        const orientReadout = $("orient-anchor-readout");
        if (orientBtn && orientReadout) {
            if (picks.length === 2) {
                const [a, b] = picks;
                orientBtn.disabled = locked;
                orientReadout.textContent =
                    `Anchors: #${displayNumber(a)} ${els[a]} → ` +
                    `#${displayNumber(b)} ${els[b]}`;
            } else {
                orientBtn.disabled = true;
                orientReadout.textContent =
                    picks.length === 0
                        ? "Anchors: pick two atoms with the ruler"
                        : picks.length === 1
                            ? "Anchors: pick one more atom"
                            : "Anchors: pick exactly two atoms";
            }
        }

        // Rotate / Center / Translate: no selection requirement;
        // just need a loaded structure.
        const rotateBtn = $("rotate-apply");
        if (rotateBtn) rotateBtn.disabled = locked || _nAtoms() === 0;
        const centerBtn = $("center-apply");
        if (centerBtn) centerBtn.disabled = locked || _nAtoms() === 0;
        const translateBtn = $("translate-apply");
        if (translateBtn) translateBtn.disabled = locked || _nAtoms() === 0;
    }

    /** The shared `.status` writer (lib/status.js), for the page's line. */
    function setStatus(msg, kind = null) {
        window.molbuilder.status.set("status", msg, kind);
    }

    /* THE HEADER NAMES WHAT THE CANVAS HOLDS (tabs.md § 2), read off the live
     * structure at every change the viewer announces: its title and formula,
     * the formula alone when it has no title -- and, while the canvas holds
     * no atoms, the words the other tabs' structure card says
     * (`NO_STRUCTURE_WORDS`, kept where that card is). */
    function _headerWords() {
        if (!_elements().length) return NO_STRUCTURE_WORDS;
        const { title, formula } = _named();
        return title ? `${title} (${formula})` : formula;
    }
    /* WHAT THE STRUCTURE IS CALLED, read once for the header and the
     * *Restored …* line: its title, "" when it has none, and its Hill
     * formula -- MolView's, through its one door. */
    function _named() {
        const d = _data();
        const s = d ? d.getStructure() : null;
        return { title: (s && s.title) || "", formula: mvFormula(_elements()) };
    }
    function _refreshTitleReadout() {
        const el = $("title-readout");
        if (el) el.textContent = _headerWords();
    }

    // ----- State timeline: Save state / Retract ---------------------- //
    //
    // Undo is the model's
    // push-only state timeline: the user takes
    // an explicit checkpoint with "Save state" (``save(1)``), and
    // "Retract" (``load(-1)``) rolls the WHOLE model back to the
    // previous checkpoint.  ``state_index`` (0 = the loaded anchor),
    // ``uncommitted`` (in-memory changes since the last checkpoint) and
    // ``retract_to`` (the point Retract goes to) are LIVE reads off
    // ``molview.data``.

    // THE ONE SENTENCE saying what Retract discards, read by the status
    // line's hover and the Retract question alike (tabs.md § 2: the
    // question asks in the same words).
    function discardSaid(to) {
        return "Retract discards the edits not on the timeline and returns "
            + `to point #${to}.`;
    }

    // Enable/disable the timeline controls off the model's LIVE reads.
    // Retract is meaningful when it has somewhere to go: the model's own
    // ``retract_to`` (molview.md § 11.2), the point ``load(-1)`` would put
    // back -- the one the edits not on the timeline followed, else the
    // point before, a point the server refused stepped past -- or null.
    // Save state whenever a structure is loaded.  Named refreshUndoButton for
    // continuity with the render-hook callers.
    function refreshUndoButton() {
        const d = _data();
        const idx = (d && typeof d.state_index === "number") ? d.state_index : 0;
        const dirty = !!(d && d.uncommitted);
        const to = (d && typeof d.retract_to === "number") ? d.retract_to : null;
        const retractBtn = $("undo-op");
        if (retractBtn) retractBtn.disabled = state.inFlight || to === null;
        const saveBtn = $("save-state");
        if (saveBtn) saveBtn.disabled = state.inFlight || _nAtoms() === 0;

        // Dirty/target indicator next to Retract: tell the user whether the
        // model holds work no point holds and WHICH state Retract will
        // restore, the model's ``retract_to`` -- in the timeline's words,
        // never *Unsaved*, which the Save readout keeps for the file
        // (tabs.md § 2):
        //   * dirty  -> Retract discards the edits not on the timeline and
        //              returns to #to;
        //   * clean, somewhere to go -> Retract steps back (#idx -> #to);
        //   * nowhere to go -> nothing to retract to.
        const statusEl = $("timeline-status");
        if (statusEl) {
            /* AN EMPTY CANVAS STILL HAS A TIMELINE, and it stands at #0.
             *
             * `Clear` ANCHORS a fresh point 0 on the empty canvas
             * (molview.md § 6.7a), so after clearing there is a sequence and
             * the user is standing at its start (user, 2026-09-02: "time line
             * retract/save should be cleared to #0").
             *
             * So the empty case falls through to the branches below, which
             * read the model: #0, clean, nothing to retract -- which is
             * exactly what Retract does there, in both the cleared case and
             * on a page where nothing has ever been loaded. */
            if (dirty) {
                statusEl.textContent = to === null
                    ? "● not on the timeline"
                    : `● not on the timeline — Retract → #${to}`;
                window.molbuilder.status.tone(statusEl, "warn");
                statusEl.title = to === null
                    ? "Edits not on the timeline, and no stored point "
                      + "before them to retract to."
                    : discardSaid(to);
            } else if (to !== null) {
                statusEl.textContent = `✓ saved #${idx} — Retract → #${to}`;
                window.molbuilder.status.tone(statusEl, null);
                statusEl.title =
                    `At saved checkpoint #${idx}. Retract steps back to #${to}.`;
            } else {
                statusEl.textContent = `✓ saved #${idx}`;
                window.molbuilder.status.tone(statusEl, null);
                statusEl.title =
                    `At saved checkpoint #${idx}. Nothing to retract to.`;
            }
        }
    }

    // "Save state": commit an undoable checkpoint (``save(1)``).
    // The model persists the current snapshot and advances the index.
    async function saveState() {
        const d = _data();
        if (!d || typeof d.save !== "function") return;
        if (_nAtoms() === 0) {
            setEditStatus("Load a structure first.", "error");
            return;
        }
        try {
            await d.save(1);
            setEditStatus(
                `Saved state #${d.state_index}.`, "ok");
        } catch (e) {
            setEditStatus(
                `Save state failed: ${(e && e.message) || String(e)}`,
                "error");
        }
        refreshUndoButton();
    }

    // "Retract": roll back to the previous checkpoint (``load(-1)``).
    // Gate on ``uncommitted`` -- work no point holds is discarded, so it
    // asks first, in the timeline's words (tabs.md § 2), through the one
    // confirm.
    async function retractState() {
        const d = _data();
        if (!d || typeof d.load !== "function") return;
        if (d.uncommitted && typeof d.retract_to === "number") {
            const modal = window.molbuilder && window.molbuilder.warningModal;
            if (modal && typeof modal.confirm === "function") {
                const proceed = await modal.confirm({
                    title: "Discard edits not on the timeline?",
                    body: discardSaid(d.retract_to),
                    confirmLabel: "Retract",
                });
                if (!proceed) return;
            }
        }
        try {
            /* READ THE ANSWER.  `load` returns the index it moved to, or null
             * when it did not move (molview.md § 11.2).
             *
             * `at === null`, not `!at`: index 0 is a real state and a falsy
             * number, so a truthiness test would call the oldest retraction in
             * the sequence a failure. */
            const at = await d.load(-1);
            if (at === null || at === undefined) {
                /* ONE sentence, because the module cannot honestly say more.
                 * `load` returns null for a target out of range, for a point
                 * whose file is gone (a sequence is bounded by the store's
                 * window of saves, workspace.md § 9.1), and for a server that did not
                 * answer -- `readState` conflates the last two on purpose
                 * (workspace.md § 5).  A distinction the code cannot make is
                 * not one to print. */
                // HOW MANY SAVES A TAB KEEPS, the store's own window, which
                // the page's render hands the status line (workspace.md
                // § 9.1) -- never a number of the page's.
                const kept = (document.getElementById("edit-status") || {})
                    .dataset || {};
                setEditStatus(
                    "Nothing changed — that earlier state could not be "
                    + "brought back."
                    + (kept.stateWindow
                       ? ` A tab keeps its last ${kept.stateWindow} saves.`
                       : ""),
                    "warn");
            } else {
                setEditStatus(`Retracted to state #${at}.`, "ok");
            }
        } catch (e) {
            setEditStatus(
                `Retract failed: ${(e && e.message) || String(e)}`,
                "error");
        }
        refreshUndoButton();
    }

    /** The edit band's line, through the same writer: `warn` is an action
     *  understood that correctly did nothing -- Retract at the oldest kept
     *  state has nowhere further back to go (workspace.md § 9.1). */
    function setEditStatus(msg, kind = null) {
        window.molbuilder.status.set("edit-status", msg, kind);
    }

    /* NO ADVISORY REGION HERE. What the server says of the structure an op
     * made -- its box's conditions and the geometry's advice, every
     * `/api/modify/*` answer composed by `ok_structure_response` -- is shown
     * BY MOLVIEW, in its own panel (molview.md § 6.8): a cell notice under the
     * Cell rows it is about, everything else on one line above the tabs. This
     * tab drawing them too would put one fact in two places. */

    /* WHAT AN OPERATION DID (tabs.md § 2): the atoms it removed or added,
     * from what the canvas held before and holds now -- *Deleted 1 atom.*,
     * *Added a slab: 36 atoms.*, *Translated by (1, 0, 0) Å.* -- never the
     * canvas's count after it, which a later build or load would leave this
     * line still stating; the count is the viewer's (*N of M selected*). */
    function _opSaid(done, before, now) {
        const change = before === null ? 0 : now - before;
        const atoms = (n) => `${n} atom${n === 1 ? "" : "s"}`;
        if (change < 0) return `${done} ${atoms(-change)}.`;
        if (change > 0) return `${done}: ${atoms(change)}.`;
        return `${done}.`;
    }

    /* ``words``: what the edit is doing as it runs and what it did --
     * ``{doing: "Deleting", done: "Deleted"}`` -- each said at its moment. */
    async function postOp(path, extraBody, words) {
        // Modifier-button wrapper around ``molview.data.applyOp``.  Owns the
        // UI-level concerns the module deliberately stays out of: the
        // in-flight lock (prevents a double-click double-fire), the
        // edit-status text, and the selection-UI refresh.  The module
        // (`applyOp`) owns the HTTP fetch + atomic state
        // replacement; this wrapper composes them with the button's
        // user-facing affordances.
        if (state.inFlight) return null;
        state.inFlight = true;
        refreshSelectionUI();
        setEditStatus(`${words.doing}…`);
        const op = path.replace(/^\/api\/modify\//, "");
        let r = null;
        const held = _data();
        const before = (held && typeof held.getElements === "function")
            ? (held.getElements() || []).length : null;
        try {
            try {
                const d = _data();
                if (!d || typeof d.applyOp !== "function") {
                    setEditStatus(`${words.doing} failed: the viewer is not `
                        + `ready.`, "error");
                    return null;
                }
                r = await d.applyOp(op, extraBody);
            } catch (e) {
                setEditStatus(
                    `${words.doing} failed: ${(e && e.message) || String(e)}`,
                    "error",
                );
                return null;
            }
            if (!r) {
                /* NOTHING TO DO -- not a failure (molview.md § 6.9): another
                 * change was on its way, or a load landed meanwhile, and the
                 * viewer says nothing about it, so the status goes quiet. */
                setEditStatus("");
                return null;
            }
            /* THE COUNT IS READ OFF THE STRUCTURE THE DOOR HANDED BACK.
             * `applyOp` answers the structure itself (§ 6.9) — elements and
             * their metadata — not a report about it; what the operation did
             * is that against what it held before. */
            setEditStatus(_opSaid(words.done, before, (r.elements || []).length),
                          "ok");
            return r;
        } finally {
            state.inFlight = false;
            refreshSelectionUI();
            // The op cleared the in-flight lock + (usually) changed the model, so the
            // state-timeline buttons must re-evaluate: an op leaves the model `uncommitted`
            // and keeps Save state enabled; the in-flight disable is now lifted.
            refreshUndoButton();
        }
    }

    _postOp = postOp;   // publish the door for the sibling panels

    /* START EMPTY.  Not a server op -- there is nothing to send and nothing
     * to compute, so it does not go through `postOp`: it asks the module for
     * an empty viewer and the module decides what empty MEANS (molview.md
     * § 6.7a).  This tab never builds a structure of its own (§ 5.4), which
     * is also why "and it takes the cell" is not spelled out here. */
    async function applyClear() {
        const d = _data();
        if (!d || typeof d.clear !== "function") {
            setEditStatus("Clear failed: data model unavailable.", "error");
            return;
        }
        /* ASKED FOR, NEVER ASSUMED.  This does not only empty the canvas: it
         * re-anchors the timeline at #0 and persists the empty canvas as the
         * state it starts from, so every saved state before it stops being
         * reachable from here.  That is not something to discover afterwards
         * (user, 2026-09-02: "clear() need to be confirmed by the user
         * because of this clear of all saved state").
         *
         * Through the app's own modal, never `window.confirm`: a native
         * dialog blocks the page's event loop, and this app's other
         * destructive steps all go through this one door. */
        const modal = window.molbuilder && window.molbuilder.warningModal;
        if (modal && typeof modal.confirm === "function") {
            const go = await modal.confirm({
                title: "Clear structure?",
                body: "This removes the structure, its metadata and its "
                    + "cell, and restarts the timeline at #0 — the saved "
                    + "states before it will no longer be reachable here.",
                confirmLabel: "Clear structure",
            });
            if (!go) return;
        }
        // This tab's viewer saves its structure, so "no" here is nothing to
        // do -- a change is on its way (molview.md § 9.4) -- not a refusal.
        if (d.clear() === false) return;
        /* THE PAGE'S OWN NOTE GOES TOO.  Which file is on the canvas is the
         * PAGE's state, not the viewer's (molview.md § 6.7), and it is
         * persisted. */
        const page = window.molbuilder && window.molbuilder.structurePage;
        if (page && typeof page.markLoadedFrom === "function") {
            page.markLoadedFrom(null);
        }
        setEditStatus("Cleared; the timeline starts again at #0.", "ok");
        refreshSelectionUI();
        refreshUndoButton();
    }

    async function applyDelete() {
        // The module resolves the acting group from the live selection and
        // rejects an empty one (delete's empty-policy = "reject"); the Delete
        // button is disabled at zero selection anyway.  We pass op-params only
        // -- NOT the group -- so the module owns resolution + enforcement.
        await postOp("/api/modify/delete", {},
                     { doing: "Deleting", done: "Deleted" });
    }

    // ----- Transform subtab: rigid translate ops ------------------ //
    // Both ops route through the shared /api/modify/translate
    // endpoint; only the body changes (recenter:true vs explicit
    // dx/dy/dz).  After the structure shifts, the module's render
    // reacts to the molview.data change and re-fits the camera.
    async function applyCenter() {
        if (_nAtoms() === 0) {
            setEditStatus("Load a structure first.", "error");
            return;
        }
        await postOp(
            "/api/modify/translate",
            { recenter: true },
            { doing: "Centering at the origin", done: "Centered at the origin" },
        );
    }

    async function applyTranslate() {
        if (_nAtoms() === 0) {
            setEditStatus("Load a structure first.", "error");
            return;
        }
        const dx = Number($("translate-dx").value) || 0;
        const dy = Number($("translate-dy").value) || 0;
        const dz = Number($("translate-dz").value) || 0;
        if (dx === 0 && dy === 0 && dz === 0) {
            setEditStatus(
                "Nothing to translate (Δx, Δy, Δz are all 0).",
                "error",
            );
            return;
        }
        await postOp(
            "/api/modify/translate",
            { dx, dy, dz },
            { doing: `Translating by (${dx}, ${dy}, ${dz}) Å`,
              done: `Translated by (${dx}, ${dy}, ${dz}) Å` },
        );
    }

    function readAddOffset() {
        return [
            Number($("add-dx").value),
            Number($("add-dy").value),
            Number($("add-dz").value),
        ];
    }

    function refreshAddDistance() {
        const [dx, dy, dz] = readAddOffset();
        $("add-dx-val").textContent = dx.toFixed(2);
        $("add-dy-val").textContent = dy.toFixed(2);
        $("add-dz-val").textContent = dz.toFixed(2);
        const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
        $("add-distance").textContent = `${d.toFixed(2)} Å`;
    }

    async function applyAddAtom() {
        // The module resolves the single anchor from the SELECTION and
        // enforces arity 1 (`add_atom` needs exactly one, and a set of one has
        // no ambiguous first, so it is not an `ordered` row); the Add
        // button is disabled unless exactly one atom is picked.  We pass the
        // op-params only (element + placement offset) -- NOT the anchor index.
        const element = ($("add-element").value || "H").trim();
        if (!element) {
            setEditStatus("Element required.", "error");
            return;
        }
        const offset = readAddOffset();
        await postOp(
            "/api/modify/add_atom",
            { element, offset },
            { doing: `Adding ${element}`, done: `Added ${element}` },
        );
    }

    // ----- M4: orient + rotate ------------------------------------- //

    function getCheckedRadio(name) {
        const r = document.querySelector(
            `input[name="${name}"]:checked`,
        );
        return r ? r.value : null;
    }

    function refreshOrientAngleReadout() {
        const v = Number($("orient-angle").value);
        $("orient-angle-val").textContent = `${v}°`;
    }

    function refreshRotateAngleReadout() {
        const v = Number($("rotate-angle").value);
        $("rotate-angle-val").textContent = `${v}°`;
    }

    async function applyOrient() {
        // The module resolves the two anchors from THE RULER'S TRACK and
        // enforces arity 2 (`orient` declares `ordered: true` and
        // `needsExactly: 2` in the op table); the button is disabled unless
        // exactly two atoms are picked.  Anchor order is the CLICK order, so
        // first -> second sets the tilt direction in orient_along_axis.
        // We pass the op-params only -- NOT the anchors.
        const axis  = getCheckedRadio("orient-axis");
        const angle = Number($("orient-angle").value);
        const center = $("orient-center").value;
        await postOp(
            "/api/modify/orient",
            { axis, angle, center },
            angle === 0
                ? { doing: `Orienting along ${axis}`, done: `Oriented along ${axis}` }
                : { doing: `Orienting (${axis}, tilt ${angle}°)`,
                    done: `Oriented (${axis}, tilt ${angle}°)` },
        );
    }

    async function applyRotate() {
        const axis   = getCheckedRadio("rotate-axis");
        const angle  = Number($("rotate-angle").value);
        const center = $("rotate-center").value;
        if (angle === 0) {
            setEditStatus("Angle = 0; nothing to rotate.", "error");
            return;
        }
        await postOp(
            "/api/modify/rotate",
            { axis, angle, center },
            { doing: `Rotating ${angle}° around ${axis} (${center} pivot)`,
              done: `Rotated ${angle}° around ${axis} (${center} pivot)` },
        );
    }

    // --------------------------------------------------------------- //
    //  Wire DOM events.                                                //
    // --------------------------------------------------------------- //
    // Run now rather than on DOMContentLoaded: the page mounted its viewer before
    // calling this, and the document is long since parsed by then. Waiting for an
    // event that has already fired is how a controller comes to sit there doing
    // nothing.
    (() => {
        // Subscribe to the selection store so the per-op buttons
        // re-evaluate enablement + anchor readouts on every
        // selection change.  Initial fire happens immediately,
        // giving us a clean disabled state before any structure
        // loads.
        const _store = _selStore();
        if (_store) {
            _store.subscribe(() => refreshSelectionUI());
        }
        /* ...and the ordered track, for the same reason: Orient is enabled
         * by the PICKS, so a click that changes them has to
         * reach these buttons. */
        const _d0 = _data();
        if (_d0 && _d0.measurement && _d0.measurement.subscribe) {
            _d0.measurement.subscribe(() => refreshSelectionUI());
        }
        // Composite model subscriber — the "Save to project" button's enable
        // rule depends on isDirty() + a saved target, and the Save-state /
        // Retract controls depend on the LIVE state_index / uncommitted /
        // retract_to timeline reads; none of those fire through the selection store alone.
        // ``molview.data.subscribe`` fires on EVERY model change (canvas data +
        // selection + timeline), so both button groups stay in lockstep with
        // Save / Load /
        // modifier ops / checkpoints.  This is also the render-reaction
        // hook the module contract asks consumers to use once mutations
        // go through molview.data.
        const _d = _data();
        if (_d && typeof _d.subscribe === "function") {
            _d.subscribe(() => {
                refreshSelectionUI();
                refreshUndoButton();
                _refreshTitleReadout();
            });
        }
        _refreshTitleReadout();   // initial paint (in case a structure is already loaded)
        // State timeline: "Retract" (undo) -> load(-1),
        // "Save state" -> save(1).  #undo-op is the Retract button.
        /* THE TRANSFORM AND CELL TABS NEED ORDERED PICKS, so each turns the
         * ruler on when reached (molview.md § 11.6) -- by click or key, through
         * the op strip's one change hook below, never at module load.  The
         * viewer's own readout says the ruler is on, for as long as it is --
         * this page posts nothing about it. */
        function _rulerForPicks() {
            const d = _data();
            if (d && d.measurement) d.measurement.setActive(true);
        }

        const undoBtn = $("undo-op");
        if (undoBtn) undoBtn.addEventListener("click", retractState);
        const saveStateBtn = $("save-state");
        if (saveStateBtn) saveStateBtn.addEventListener("click", saveState);

        // Transform subtab: center-at-origin + translate-by-offset.
        const centerBtn = $("center-apply");
        if (centerBtn) centerBtn.addEventListener("click", applyCenter);
        const translateBtn = $("translate-apply");
        if (translateBtn) translateBtn.addEventListener("click", applyTranslate);

        // Delete + add-atom op buttons.
        const delBtn = $("delete-apply");
        if (delBtn) delBtn.addEventListener("click", applyDelete);
        // Whole-model, and so NOT an Atom-tab op: the button lives in the card
        // header beside Save (user, 2026-09-07).  Wired here anyway because
        // `applyClear` is this file's, and the wiring is by id -- where the
        // button sits in the template is the template's business.
        const clearBtn = $("clear-apply");
        if (clearBtn) clearBtn.addEventListener("click", applyClear);
        const addBtn = $("add-apply");
        if (addBtn) addBtn.addEventListener("click", applyAddAtom);
        // Live distance readout: every slider input refreshes the
        // |offset| display without hitting the server.
        ["add-dx", "add-dy", "add-dz"].forEach((id) => {
            const sl = $(id);
            if (sl) sl.addEventListener("input", refreshAddDistance);
        });
        refreshAddDistance();

        // Orient + rotate op buttons + live angle readouts.
        const orientBtn = $("orient-apply");
        if (orientBtn) orientBtn.addEventListener("click", applyOrient);
        const rotateBtn = $("rotate-apply");
        if (rotateBtn) rotateBtn.addEventListener("click", applyRotate);
        const orientAngle = $("orient-angle");
        if (orientAngle) {
            orientAngle.addEventListener("input", refreshOrientAngleReadout);
            refreshOrientAngleReadout();
        }
        const rotateAngle = $("rotate-angle");
        if (rotateAngle) {
            rotateAngle.addEventListener("input", refreshRotateAngleReadout);
            refreshRotateAngleReadout();
        }

        // (Non-blocking persist failures surface in the app-wide notification bar
        // -- lib/app-notifications.js listens for molbuilder:persist-error, so the
        // Modify tab wires nothing here; see docs/web/notifications.md.)

        // THE TWO STRIPS, through the one tab strip (`lib/tab-strip.js`,
        // ui-contract.md § 4.1): the operations, and the init sources.
        const strips = window.molbuilder.tabStrip;
        const opStrip = document.querySelector(".modify-op-tabs");
        if (opStrip) {
            strips.mount(opStrip, { onChange: (name, meta) => {
                if ((name === "transform" || name === "cell") && meta.byUser) {
                    _rulerForPicks();
                }
            } });
        }
        const initStrip = document.querySelector(".modify-init-tabs");
        if (initStrip) strips.mount(initStrip, {});

        // Restore here (after every event handler is wired so the
        // restored UI behaves identically to a freshly-loaded one).
        /* KEPT SO THE OWNER CAN WAIT FOR IT. Whether this page arrived with work
         * already in it decides whether the sidebar's highlighted file may be
         * seeded onto the canvas, and that question has no answer until the
         * restore has finished. `init` hands the promise back. */
        _restored = restoreModifyState();
    })();

    // State persistence across tab navigation is owned by the workspace
    // module -- server-side state files, one per step (workspace.md § 2).  This
    // module's role is restore-only: `load(0)` adopts the stored sequence
    // and puts back the draft, so the WHOLE model (canvas + selection-store
    // atoms + render) rehydrates coherently.


    async function restoreModifyState() {
        // Reload-restore is the mount-restore primitive:
        // ``load(0)`` reloads the current committed state and applies it
        // to the WHOLE model WITHOUT
        // re-anchoring the timeline (unlike
        // ``installMolecule``, the NEW-molecule door).  The data model
        // reads the persisted snapshot itself, so this module does not
        // touch the persistence layer.  It restores
        // structure + selection + view + dirty + timeline position into molview.data; the
        // module's render + this file's molview.data subscription (refreshSelectionUI /
        // refreshUndoButton / _refreshTitleReadout) update the UI as a side effect.
        const d = _data();
        if (!d || typeof d.load !== "function") return;
        // Nothing to declare first: the viewer was mounted before this file was
        // started, and every workspace call names its tag (workspace.md § 4), so
        // there is no shared setting for two files to get out of order.
        /* A FAILED RESTORE IS SAID OUT LOUD AND STOPS HERE.
         *
         * The owner waits for this before wiring the sidebar, so letting it
         * reject would take the Load button and the file gate down with it —
         * a corrupt state file would cost the whole page. Catching it is not
         * hiding it: the sentence goes on the status line, and the page comes
         * up empty rather than not at all. */
        let at;
        try {
            at = await d.load(0);
        } catch (e) {
            setStatus(
                `Could not restore your last structure: `
                + `${(e && e.message) || String(e)}`,
                "error");
            return;
        }
        refreshUndoButton();
        _refreshTitleReadout();
        /* SAY NOTHING WHEN NOTHING CAME BACK -- `load(0)` answers the point it
         * put back, or null when this tag has no saved point at all (§ 11.2)
         * -- NOR WHEN AN EMPTY CANVAS DID, as a Clear leaves it: the line stays
         * empty, as it starts (tabs.md § 2). */
        if (at === null || at === undefined || _nAtoms() === 0) return;
        /* WHAT CAME BACK, in the one wording of a structure that landed
         * (`landedWords`), named as the header names it.  A restore announces
         * what came back, so the next change the viewer announces makes it
         * history -- retired by the page's one watch, which runs once, so
         * what this line says after that change is not cleared by it. */
        const { title, formula } = _named();
        setStatus(landedWords("Restored", title || formula, _nAtoms()), "ok");
        const page = window.molbuilder && window.molbuilder.structurePage;
        if (page && typeof page.retireAtNextChange === "function") {
            page.retireAtNextChange(() => setStatus("", null));
        }
    }

    window.molbuilder = window.molbuilder || {};

    /* HAND THE RESTORE BACK. Everything above is wired synchronously; the one
     * thing still in flight when `init` returns is `load(0)`. The owner awaits
     * this before deciding whether the sidebar's file may be seeded, because
     * "is there already work on this canvas?" is not answerable until it lands. */
    return _restored;
}
