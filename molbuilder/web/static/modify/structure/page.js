/* Molbuilder-tab page orchestrator.
 *
 * Owns the "load a structure into the canvas" gate: every Sources
 * panel (Load from project, SMILES, name, DNA, RNA, peptide) calls
 * in here.  With nothing open the structure is installed; with one
 * open it is appended -- or, when the caller says the person chose to
 * clear the view, installed over it (``loadIntoCanvas``; tabs.md § 2).
 *
 * Public surface (mounted on ``window.molbuilder.structurePage``):
 *
 *   loadIntoCanvas(structure, source, how?)
 *     -> Promise<{ok: true, added} | {ok: false, cancelled: true}
 *                | {ok: false, error}>   -- never rejects
 *
 *     ``structure``: ``{structure: <envelope>}`` -- the loss-free
 *                    ``Structure`` dict that every structure-returning
 *                    endpoint already answers with. Never a document:
 *                    the browser does not write coordinates.
 *     ``source``:    ``{kind, file?, frame?, generator_input?}`` --
 *                    ``frame``, one frame taken from a file of several,
 *                    which the page's note then names no file for
 *                    (tabs.md § 6)
 *     ``how``:       ``{replace: true}`` installs over an open structure:
 *                    the person's answer to the Load button's question
 *                    (tabs.md § 2); absent, an open structure is added to.
 *
 *     Returns the gate's one envelope (above): ``{ok: true, added}`` when
 *     the canvas was updated -- ``added`` the atoms it put there, counted by
 *     the viewer (`model/structure.md` § 0.1: no page names a field of the
 *     server's structure) -- ``{ok: false, cancelled: true}`` when an add was
 *     not started, ``{ok: false, error}`` otherwise.
 *
 *   markSavedTo(path, structure)
 *     -> void.  Records where the structure was saved TO, and WHAT was
 *     written (``structure``, the payload the door sent) -- the page's
 *     own note (tabs.md § 6): what the view holds is compared with what
 *     was last written or loaded, never the viewer's timeline flag.
 *     Called by the Save-to-project handler and by the door this page
 *     hands the viewer (``savingThrough``).
 *
 *   savingThrough(files) -> files
 *     The file door the page hands its viewer, wrapped: a structure the
 *     viewer's own Export menu writes to the project is recorded as
 *     written, as Save to project's is (tabs.md § 6, one door out).
 *
 *   getCanvasSnapshot()
 *     -> {isEmpty, isDirty, structure, lastSaveTo, loadedFrom}, read
 *     from the viewer's model and the page's own note; null before the
 *     page has its viewer.
 *
 *   retireAtNextChange(retire)
 *     -> void.  ``retire`` runs once, at the next change the viewer
 *     announces -- a *Save state* and a metadata edit among them: the one
 *     watch for a line that describes the structure as an action left it,
 *     the Init card's *Restored …* and a build panel's findings
 *     (tabs.md § 2), so no line keeps a watch of its own.
 *
 * Used by:
 *   - The Sources panels (Load, Generate, ...).
 *   - The Save-to-project handler.
 *
 * Design ref: docs/web/tabs.md § 2 (Creating a structure — the in-gate).
 */
(function (root) {
    "use strict";

    // The orchestrator works against the viewer this page mounted, through the
    // surface molview.md § 9.3 lists: installMolecule, getStructure,
    // exportFile, subscribe.
    /* THE VIEWER THIS PAGE MOUNTED, handed over by modify/selection-bootstrap.js
     * once it has one (`useViewer` below). This is a classic script — it loads
     * before that file and cannot import — so being TOLD is the only way it can
     * have a viewer at all. */
    var _viewer    = null;

    // molview.data + warningModal are LOOKED UP at call time (web/molview.md § 5.2 + § 9.2 -- a
    // cached reference is a second surface over the same fact): read the
    // LIVE model through the door, never import/auto-bind it (the molview module is deferred, so it
    // is not published when this classic script loads).
    function _model()  { return (_viewer && _viewer.ok) ? _viewer.data : null; }
    function _mod() { return (root.molbuilder && root.molbuilder.warningModal) || null; }

    /* THE ATOMS THE CANVAS HOLDS, as its viewer counts them. */
    function _atomCount() {
        return (_model().getElements() || []).length;
    }

    /**
     * ADD `structure` INTO THE CANVAS, or install it when the canvas is empty
     * -- or over what is open, when ``how.replace`` says the person chose to
     * clear the view.
     *
     * ITS ANSWER, ONE ENVELOPE FOR EVERY CALLER (tabs.md § 2):
     * ``{ok: true, added}``, ``added`` the atoms it put on the canvas as the
     * viewer counts them; ``{ok: false, cancelled: true}`` when an add is not
     * started -- another edit runs (molview.md § 11.1, one mutation in
     * flight) -- nothing put on the canvas; ``{ok: false, error}``, a
     * refusal's or a lost connection's words.  It never rejects.
     *
     * @returns {Promise<{ok: bool, added?: number, cancelled?: bool,
     *                    error?: string}>}
     */
    function loadIntoCanvas(structure, source, how) {
        if (!_model() || !_mod()) {
            return Promise.resolve({ ok: false,
                error: window.molbuilder.projects.parser.NO_VIEWER });
        }
        /* The ONE atomic whole-model load door (web/molview.md § 9.3): it
         * replaces the whole model (canvas + atoms + render) and anchors the
         * undo timeline at index 0.
         *
         * IT IS HANDED THE ENVELOPE, not a document a browser wrote. A
         * generator has already built a Structure server-side, and
         * `/api/build/molecule` returns it whole under `structure`, loss-free,
         * where XYZ has no slots for the identity columns (residue and atom
         * names) -- web-api.md § 1, "the browser sends what it holds; it
         * never sends a document it wrote". */
        var filename = (source && source.file) || null;

        /* ── ADDING, NOT REPLACING (user, 2026-09-07) ─────────────────────
         *
         * "the load from project or other generators should by default ADD
         * their results into the molview structure instead of clear the
         * existing one ... such that we can keep adding content into the same
         * editing session".
         *
         * So this door has two behaviours and ONE question decides which:
         * is there a structure open?  With none, the incoming one IS the
         * canvas -- `installMolecule`, which anchors the timeline at point 0,
         * because there is nothing behind it to come back to.  With one open,
         * the incoming one is an EDIT of it -- `applyOp("append")`, which
         * places it on the world origin, merges the labels and lays down a
         * timeline point like any other edit.
         *
         * REPLACING is the person's choice, never this door's: "Clear
         * structure", then load -- or, for a project file, the Load button's
         * question answered "clear the current view" (user, 2026-10-09),
         * handed here as ``how.replace``.  This door asks nothing.
         */
        function _append() {
            return _model().applyOp("append", {
                addition: structure.structure,
            }).then(function (applied) {
                if (!applied) return { ok: false, cancelled: true };
                /* THE PAGE'S NOTE IS CLEARED, not kept.  It answers "which
                 * file is on the canvas" (§ 6.7), and after an append the
                 * canvas is no longer any one file -- so Save to project asks
                 * where to write instead of silently offering to overwrite the
                 * first thing that was loaded. */
                markLoadedFrom(null);
                return { ok: true, added: _atomCount() - before };
            });
        }

        function _apply() {
            return _model().installMolecule({
                structure: structure.structure,
                filename:  filename,
            }).then(function () {
                /* AND THE PAGE RECORDS WHAT IT JUST DID. This is the one gate
                 * every generator comes through, and it already knows whether
                 * a file is behind the structure: a
                 * SMILES/DNA/RNA/peptide/name build passes no `file`, so the
                 * note becomes null and the loader readout stops claiming a file
                 * that never existed. */
                // ONE FRAME OF A FILE OF SEVERAL IS NO FILE'S: the viewer
                // keeps where it came from, the page's note names no file.
                markLoadedFrom((source && source.frame) ? null : filename);
                return { ok: true, added: _atomCount() };
            });
        }
        /* NOTHING OPEN IS A DIFFERENT ANSWER FROM AN EMPTY STRUCTURE, and the
         * model says which (molview.md § 9.3): a read answers nothing when
         * there is nothing.  Appending into a viewer that holds no structure
         * has nothing to append TO -- and it would leave the timeline with no
         * point 0 to retract to -- so the first thing in is installed. */
        // THE ATOMS THE CANVAS HELD, so the answer says how many it added.
        var before = _atomCount();
        var done = (_model().getStructure() === null
                    || (how && how.replace === true)) ? _apply() : _append();
        return done.catch(function (e) {
            return { ok: false, error: (e && e.message) ? e.message
                                                        : String(e) };
        });
    }

    /* WHERE A STRUCTURE WAS SAVED TO, AND WHETHER THE VIEW STILL HOLDS WHAT WAS
     * WRITTEN, are facts about file operations the page performed, so the page
     * keeps them (molview.md § 6.7; tabs.md § 6); the viewer never knew them,
     * and its timeline flag answers another question (§ 11.2). */
    var _lastSavedTo = null;
    var _loadedFrom  = null;
    /* EDITED SINCE WRITTEN -- the third fact of the page's note (tabs.md § 6,
     * 2.68.2): what the view holds against what was last written or loaded
     * (``_writtenAs``, the structure as JSON; ``null`` when no file holds it).
     * The viewer's timeline flag cannot answer it: every edit lays down its
     * own point and clears it, and a timeline save announces with nothing
     * changed. */
    var _edited      = false;
    var _writtenAs   = null;
    /* The note is followed only once it is read back: the viewer's own
     * restore announces its structure first, and that is no edit. */
    var _noteReady   = false;
    var _canvasUnsub = null;

    /* ── The page's own facts, kept under the page's own tag ────────────────
     *
     * workspace.md § 4: a page can have more than one thing worth keeping, and
     * "the Modify tab has a viewer holding a molecule AND its own panel state".
     * The tag it names for that is `modify:panel`. The viewer saves under
     * `modify`; these are two tags, so they are two slots and neither can reach
     * the other.
     *
     * § 6 says the rest: say the tag on every call, decide what goes in the
     * bytes and be able to read them back, and decide when to save. So this
     * writes at the moments the page CHANGES one of these — a load, a generate,
     * a save — and never on a timer.
     *
     * ONE WRITER FOR ONE SLOT. Every fact lives here and all are written by
     * this one function, because two writers on a single state file is how
     * one of them silently drops the other's field.
     */
    var PANEL_TAG = "modify:panel";

    function _ws() {
        return (root.molbuilder && root.molbuilder.workspace) || null;
    }

    /* THE NOTE HAS ITS OWN READERS, so it needs its own channel.
     *
     * The viewer's `subscribe` announces a structure change from INSIDE
     * `installMolecule`, before the promise that call returns has resolved -- so
     * a readout listening there re-renders while this note still holds the
     * PREVIOUS load's filename, and nothing tells it to look again afterwards.
     *
     * This is the page's own state with the page's own readers, so the channel
     * is the page's too -- not something asked of the viewer, which has no
     * business knowing a file was involved (molview.md § 6.7). */
    var _panelListeners = [];

    function _rememberPanel() {
        var ws = _ws();
        if (ws && typeof ws.persistDraft === "function") {
            // THE PAGE'S DRAFT (workspace.md § 2), under its own tag.
            ws.persistDraft(PANEL_TAG,
                            { v: 1, loadedFrom: _loadedFrom,
                              lastSavedTo: _lastSavedTo, edited: _edited });
        }
        _tellPanelReaders();
    }

    /* THE NOTE'S READERS ARE TOLD whenever it changes -- written here, or read
     * back after a reload: a readout painted before the note came back would
     * otherwise go on saying "Not saved yet" over a structure saved before
     * the reload (tabs.md § 6). */
    function _tellPanelReaders() {
        _panelListeners.slice().forEach(function (fn) {
            try { fn({ loadedFrom: _loadedFrom, lastSavedTo: _lastSavedTo,
                       edited: _edited }); }
            catch (_) { /* one bad reader cannot muzzle the rest */ }
        });
    }

    function onPanelChange(cb) {
        if (typeof cb !== "function") return function () {};
        _panelListeners.push(cb);
        return function () {
            var at = _panelListeners.indexOf(cb);
            if (at >= 0) _panelListeners.splice(at, 1);
        };
    }

    /* Read the page's own note back. Version-stamped like every other state file:
     * these outlive the code that wrote them, and bytes from a layout this build
     * has never seen are not something to guess at. */
    async function restorePanelNote() {
        var ws = _ws();
        if (!ws || typeof ws.readDraft !== "function") {
            _noteReady = true;          // nothing to read back: follow from here
            _writtenAs = _edited ? null : _heldNow();
            return null;
        }
        var saved;
        try {
            saved = await ws.readDraft(PANEL_TAG);
        } catch (_) {
            _noteReady = true;
            return null;
        }
        _noteReady = true;
        if (!saved || saved.v !== 1) {
            // NO NOTE: a structure on the view is held by no file we know of.
            _edited = !!(_model() && _model().getStructure() !== null);
            _writtenAs = null;
            _tellPanelReaders();
            return null;
        }
        _loadedFrom  = saved.loadedFrom  || null;
        _lastSavedTo = saved.lastSavedTo || null;
        // A note written before 2.68.2 holds no such fact: edited unless it
        // names a file the structure came from or went to.
        _edited      = (saved.edited !== undefined) ? !!saved.edited
                       : !(_loadedFrom || _lastSavedTo);
        // ...and not edited, what the view holds IS what was written.
        _writtenAs   = _edited ? null : _heldNow();
        _tellPanelReaders();
        return { loadedFrom: _loadedFrom, lastSavedTo: _lastSavedTo,
                 edited: _edited };
    }

    /* WHAT THE VIEW HOLDS, as one comparable text: the structure as the
     * viewer exports it -- the same object a save writes (`save.js`, the
     * viewer's Export menu). */
    function _asText(structure) {
        return structure ? JSON.stringify(structure) : null;
    }
    function _heldNow() {
        var m = _model();
        var file = (m && typeof m.exportFile === "function") ? m.exportFile() : null;
        return _asText(file && file.structure);
    }

    /* THE LINES THAT DESCRIBE THE STRUCTURE AS AN ACTION LEFT IT -- the Init
     * card's *Restored …*, a build panel's findings -- go at the next change
     * the viewer announces (tabs.md § 2), each handed in by its line
     * (`retireAtNextChange`) and run once, here, the one watch. */
    var _retiring = [];

    function retireAtNextChange(retire) {
        if (typeof retire === "function") _retiring.push(retire);
    }

    function _retireLines() {
        var due = _retiring;
        _retiring = [];
        due.forEach(function (retire) {
            try { retire(); }
            catch (_) { /* one bad line cannot keep the rest on screen */ }
        });
    }

    /* THE PAGE FOLLOWS THE CANVAS for its own note: at every change the viewer
     * announces, what it holds is compared with what was last written or
     * loaded (tabs.md § 6) -- an announcement that changed nothing (a timeline
     * save) is no edit, and a Retract back to the written state reads saved. */
    function _onCanvasChanged() {
        _retireLines();
        if (!_noteReady) return;
        var now = (_writtenAs === null) || (_heldNow() !== _writtenAs);
        if (now === _edited) return;
        _edited = now;
        _rememberPanel();
    }

    function _followCanvas() {
        if (typeof _canvasUnsub === "function") { _canvasUnsub(); }
        _canvasUnsub = null;
        var m = _model();
        if (m && typeof m.subscribe === "function") {
            _canvasUnsub = m.subscribe(_onCanvasChanged);
        }
    }

    function markSavedTo(path, structure) {
        _lastSavedTo = path || null;
        /* WHAT WAS WRITTEN is the payload the door sent, not what the view
         * holds now: an edit that landed while the save's dialog was open is
         * not in the file, and stays unsaved. */
        _writtenAs = (structure !== undefined) ? _asText(structure) : _heldNow();
        _edited = (_writtenAs === null) || (_heldNow() !== _writtenAs);
        _rememberPanel();
    }

    /* THE DOOR THE PAGE HANDS ITS VIEWER (tabs.md § 6, one door out): the
     * viewer's own Export -> Data -> Save to project writes through it, and a
     * structure written to the project is recorded as Save to project's is.
     * An image, or a download, records nothing. */
    function savingThrough(files) {
        if (!files || typeof files.save !== "function") return files;
        return Object.assign({}, files, {
            save: function (destination, stem, payload) {
                return Promise.resolve(files.save(destination, stem, payload))
                    .then(function (out) {
                        if (out && out.ok && destination === "project"
                                && payload && payload.structure) {
                            markSavedTo(out.path, payload.structure);
                        }
                        return out;
                    });
            },
        });
    }

    /* Which file is on the canvas -- or null when what is on it came from a
     * generator and has no file behind it at all. The page knows because the
     * page performed the load; it never asks the viewer, which tracks contents
     * and not files (molview.md § 6.7). */
    function markLoadedFrom(path) {
        _loadedFrom = path || null;
        /* A LOAD ALSO RETIRES THE SAVE TARGET.
         *
         * `_lastSavedTo` means "where the thing on the canvas was written",
         * and after a load the thing on the canvas is something else, so the
         * Save readout would name the PREVIOUS structure's file.
         * Cleared here because this is the one gate every generator and
         * the sidebar's own load come through. */
        _lastSavedTo = null;
        /* ...AND WHAT IT HOLDS IS WRITTEN, or not: a file loaded is what the
         * file holds; a generator's build, or an append, is held by no file. */
        _writtenAs = path ? _heldNow() : null;
        _edited = !path;
        _rememberPanel();
    }

    function getLoadedFrom() { return _loadedFrom; }

    function getCanvasSnapshot() {
        // NOTHING YET, before the page has its viewer: the save panel may be
        // wired first (its DOMContentLoaded against the bootstrap's
        // `await mount`), and reads its readout from this (`save.js`).
        if (!_model()) return null;
        var structure = _model().getStructure();
        return {
            isEmpty:      structure === null,
            // EDITED SINCE WRITTEN, the page's own note (tabs.md § 6).
            isDirty:      _edited,
            structure:    structure,
            // The page's own note, not the viewer's: the viewer tracks contents,
            // not files (molview.md § 6.7).
            lastSaveTo:   _lastSavedTo,
            loadedFrom:   _loadedFrom,
        };
    }

    var api = {
        // The page hands over the viewer it mounted (`selection-bootstrap.js`).
        useViewer:                  function (viewer) {
            _viewer = viewer || null;
            _followCanvas();
        },
        loadIntoCanvas:             loadIntoCanvas,
        savingThrough:              savingThrough,
        markSavedTo:                markSavedTo,
        markLoadedFrom:             markLoadedFrom,
        getLoadedFrom:              getLoadedFrom,
        restorePanelNote:           restorePanelNote,
        onPanelChange:              onPanelChange,
        getCanvasSnapshot:          getCanvasSnapshot,
        retireAtNextChange:         retireAtNextChange,
    };

    if (typeof module !== "undefined" && module.exports) {
        module.exports = api;
    } else {
        root.molbuilder = root.molbuilder || {};
        root.molbuilder.structurePage = api;
        if (root.molbuilder.runtime
            && typeof root.molbuilder.runtime.register === "function") {
            root.molbuilder.runtime.register(
                "structure.page", api);
        }
    }
})(typeof window !== "undefined" ? window : globalThis);
