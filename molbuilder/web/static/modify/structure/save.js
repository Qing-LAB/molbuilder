/* Save panel — the Molbuilder tab's "Save to project" button.
 *
 * Contract: docs/web/tabs.md § 6 (the out-gate).
 *
 * THIS FILE DOES NOT SAVE.  It is a panel over one call:
 *
 *     projects.molviewFiles.save("project", stem, viewer.exportFile())
 *
 * -- the same door MolView's own Export -> Data row goes through
 * (`projects.md` § 5).  The door asks WHERE (a folder, then a name, via
 * `chooseSavePath`), posts `/api/structure/save`, runs the overwrite
 * confirmation, and refreshes the sidebar.  What is left here is the part
 * that is genuinely this page's:
 *
 *   * the readout beside the button -- "Target: <name>.xyz", and
 *     "Unsaved" once you edit again;
 *   * the reminder before a write whose origin is not Automatic, or whose
 *     atoms lie outside the cell (`tabs.md` § 6) -- Go back, or Save as it
 *     is;
 *   * the button's enabled state;
 *   * recording where the bytes went (`structurePage.markSavedTo`) --
 *     the PAGE's note, because the viewer tracks contents and not files
 *     (`molview.md` § 6.7).
 *
 * Surface (``window.molbuilder.structureSave``):
 *
 *   save()        -> Promise<{ok, path?, error?, cancelled?}>
 *   targetPath()  -> string | null   (where the LAST save went)
 *   useViewer(v)  -- the page hands over the viewer it mounted
 *   configure(o)  -- test seam: {projects, structurePage}
 *   wirePanel(o?) -- idempotent DOM wiring
 */

(function (root) {
    "use strict";

    var _projects      = null;
    var _structurePage = null;
    var _handle        = null;      // the viewer this page mounted
    var _model         = null;      // its data model

    /* The page hands over the viewer it mounted.
     *
     * `viewer.ok` IS CHECKED: a mount that failed still returns a handle, and
     * its `data` is not a model.  Accepting it would put the panel in a state
     * where `getStructure` is not a function and every refresh throws.
     *
     * AND IT (RE)ATTACHES THE SUBSCRIPTION.  `wirePanel` runs from
     * DOMContentLoaded (this file's foot); the viewer is handed over after
     * an `await mount(...)` in `selection-bootstrap.js`'s own
     * DOMContentLoaded.  The page does not order the two, so the arrival of
     * a viewer is treated as the moment to (re)subscribe, not the wiring. */
    function useViewer(viewer) {
        _handle = (viewer && viewer.ok) ? viewer : null;
        _model  = _handle ? _handle.data : null;
        _attach();
    }

    function configure(opts) {
        opts = opts || {};
        if (opts.projects)      _projects      = opts.projects;
        if (opts.structurePage) _structurePage = opts.structurePage;
    }

    /* The projects sidebar mounts as a deferred ESM module, so it is not on
     * `window.molbuilder` when this IIFE runs.  Re-resolve whatever is still
     * null at call time; a test's explicit fakes are left alone. */
    function _lazyResolve() {
        if (typeof root === "undefined" || !root.molbuilder) return;
        if (!_projects && root.molbuilder.projects) {
            _projects = root.molbuilder.projects;
        }
        if (!_structurePage && root.molbuilder.structurePage) {
            _structurePage = root.molbuilder.structurePage;
        }
    }

    /* A file's name, through THE ONE PATH DOOR (`lib/path-utils.js`), which
     * the page header loads; read when called. */
    function _basename(p) {
        return root.molbuilder.path.basename(p);
    }

    /* Where this page last saved, or null.
     *
     * THE PAGE'S OWN NOTE.  The viewer tracks contents, not files
     * (`molview.md` § 6.7) -- it never knew where anything came from or went
     * to.  `structurePage` keeps it because `structurePage` is what performed
     * the save.  It is NOT a destination. */
    function targetPath() {
        var snap = _snapshot();
        return (snap && snap.lastSaveTo) || null;
    }

    /* THE NAME A SAVE WRITES BY DEFAULT, without its extension: the file
     * this page last saved, else the one it loaded -- the page's own note
     * (`getCanvasSnapshot`) -- the readout's *Target* and the dialog's
     * suggestion alike.  A save writes `<name>.xyz` with its sidecar,
     * whatever was loaded -- a `.pdb` is read, never written, and holds no
     * sidecar (`model/structure.md` § 2.4).  Only a SUGGESTION in the
     * dialog, where the name is decided. */
    function _stem() {
        var snap = _snapshot();
        return root.molbuilder.path.stem(
            (snap && (snap.lastSaveTo || snap.loadedFrom)) || "");
    }

    /* THE PAGE'S OWN NOTE, read through its one door, or null before the
     * page is bound. */
    function _snapshot() {
        _lazyResolve();
        return (_structurePage && _structurePage.getCanvasSnapshot)
            ? _structurePage.getCanvasSnapshot() : null;
    }

    function save() {
        _lazyResolve();
        if (!_model || typeof _model.exportFile !== "function") {
            return Promise.resolve(
                { ok: false, error: "Save: no viewer on this page yet." });
        }
        // Nothing loaded reads as nothing (`molview.md` § 9.3).
        if (_model.getStructure() === null) {
            return Promise.resolve(
                { ok: false, error: "No structure to save." });
        }
        var doors = _projects && _projects.molviewFiles;
        if (!doors || typeof doors.save !== "function") {
            return Promise.resolve(
                { ok: false, error: "Save: the project save door is not "
                                  + "available on this page." });
        }
        // THE MODEL SERIALISES ITSELF (`tabs.md` § 6 step 2): what is saved is
        // what is on screen, and this file scans nothing.  `exportFile()`
        // yields {name, structure} -- one envelope, its frames inside it --
        // and the door reads the structure.
        var payload = _model.exportFile();
        if (!payload) {
            return Promise.resolve(
                { ok: false,
                  error: "Save: the structure could not be written out." });
        }
        return Promise.resolve(doors.save("project", _stem(), payload))
            .then(function (res) {
                /* TELL THE PAGE WHERE THE BYTES WENT -- the door's answer:
                 * the path chosen, its extension added once
                 * (`molview-doors.js`); an existing file is replaced only
                 * after the person says so, never renamed. */
                if (res && res.ok && _structurePage
                        && typeof _structurePage.markSavedTo === "function") {
                    _structurePage.markSavedTo(res.path, payload.structure);
                }
                return res;
            });
    }

    /* ---------- the panel ---------- */

    var _wired = false;
    var _unsub = null;
    var _noteUnsub = null;
    var _inFlight = false;
    var _refresh = null;      // set by wirePanel; the panel's own repaint

    /* Paint once and follow the model.  Called from both ends of the race in
     * `useViewer`'s note -- whichever of (panel wired, viewer arrived) happens
     * second is the one that makes this do anything. */
    function _attach() {
        if (typeof _refresh !== "function") return;
        _refresh();
        if (typeof _unsub === "function") { _unsub(); _unsub = null; }
        if (_model && typeof _model.subscribe === "function") {
            // THE MODEL'S subscribe (`molview.md` § 8.4): another paint after
            // every change.
            _unsub = _model.subscribe(_refresh);
        }
        /* ...AND THE PAGE'S NOTE, on its own channel (`page.js`
         * `onPanelChange`): whether the structure was edited since it was
         * written is the page's fact, marked by the page's own listener, so
         * the readout repaints when the NOTE changes, whichever listener the
         * viewer called first (tabs.md § 6). */
        _lazyResolve();
        if (typeof _noteUnsub === "function") { _noteUnsub(); _noteUnsub = null; }
        if (_structurePage && typeof _structurePage.onPanelChange === "function") {
            _noteUnsub = _structurePage.onPanelChange(_refresh);
        }
    }

    function wirePanel(opts) {
        opts = opts || {};
        var doc = opts.doc || root.document;
        if (!doc || _wired) return;
        _wired = true;

        var button  = doc.getElementById("save-to-source-btn");
        var readout = doc.getElementById("save-readout");
        var status  = doc.getElementById("save-status");
        if (!button) return;

        function refreshState() {
            _lazyResolve();
            var hasContent = !!(_model
                                && _model.getStructure
                                && _model.getStructure() !== null);
            /* CONTENT IS THE ONLY PRECONDITION: the destination is part of
             * the question the dialog asks. */
            button.disabled = _inFlight || !hasContent;

            if (!readout) return;
            var stem  = _stem();
            // EDITED SINCE WRITTEN: the page's own note (tabs.md § 6), never
            // the viewer's timeline flag, which every edit clears.
            var snap  = _snapshot();
            var dirty = !!(snap && snap.isDirty);
            if (stem) {
                // ...THE NAME A SAVE WRITES, under the pairing rule's suffix
                // (the projects door's, the server's rule).
                readout.textContent = (dirty ? "Unsaved — " : "")
                    + "Target: " + stem
                    + root.molbuilder.projects.pairedSuffix();
            } else if (hasContent) {
                readout.textContent = "Not saved yet";
            } else {
                readout.textContent = "";
            }
            /* AN OPEN REMINDER FOLLOWS THE STRUCTURE: centred from the Cell
             * tab, with the reminder still open, it closes, and the next Save
             * writes. */
            if (reminder && !reminder.hidden && !remind()) reminder.hidden = true;
        }

        /* The app's one severity surface (`lib/status.js`); its `error` IS
         * red. */
        function setStatus(msg, kind) {
            root.molbuilder.status.set(status, msg, kind || null);
        }

        _refresh = refreshState;
        _attach();

        function doSave() {
            _inFlight = true;
            button.disabled = true;
            setStatus("Saving…");
            save().then(function (r) {
                _inFlight = false;
                if (r && r.ok) {
                    /* WHAT THE SERVER SAID OF IT, beside the outcome
                     * (`tabs.md` § 6 step 4): the gate's notices, verbatim,
                     * in the tone of the most severe -- the one composer
                     * (`validationFindings.outcome`). */
                    var said = root.molbuilder.validationFindings.outcome(
                        "Saved " + _basename(r.path) + ".", r.notices, null);
                    setStatus(said.text, said.tone);
                } else if (r && r.cancelled) {
                    setStatus("");
                } else {
                    setStatus((r && r.error) || "Save failed.", "error");
                }
                refreshState();
            }, function (err) {
                /* `save` returns an envelope and does not reject -- but a
                 * collaborator missing at click time can throw inside the
                 * chain, and a hung "Saving…" tells the user nothing. */
                _inFlight = false;
                setStatus("Save failed: "
                          + ((err && err.message) || String(err)), "error");
                refreshState();
            });
        }

        /* THE REMINDER BEFORE THE WRITE (`tabs.md` § 6; the user,
         * 2026-12-10: "it should remind user for both (a) cell origin is not
         * set to automatic, and (b) there are atoms falling outside the
         * boundary"): what the structure states -- its origin -- and what
         * the server judged of it -- the box's findings that atoms lie
         * outside (`getUnitCellInfo().outside`), drawn by the one renderer.
         * Nothing is written until the person answers; Go back opens the
         * Cell tab, where *Centre the atoms* is. */
        var reminder = doc.getElementById("save-reminder");
        function remind() {
            if (!reminder || !_model) return false;
            var origin = _model.getUnitCellOrigin();
            var info = _model.getUnitCellInfo();
            var outside = (info && info.outside) || [];
            if (origin === null && !outside.length) return false;
            doc.getElementById("save-reminder-origin").hidden = origin === null;
            root.molbuilder.validationFindings.render(
                outside, { panel: doc.getElementById("save-reminder-notes") });
            reminder.hidden = false;
            setStatus("");
            return true;
        }
        if (reminder) {
            doc.getElementById("save-reminder-back").addEventListener(
                "click", function () {
                    reminder.hidden = true;
                    var cellTab = doc.getElementById("optab-btn-cell");
                    if (cellTab) cellTab.click();
                });
            doc.getElementById("save-reminder-save").addEventListener(
                "click", function () {
                    reminder.hidden = true;
                    doSave();
                });
        }

        button.addEventListener("click", function () {
            if (reminder && !reminder.hidden) return;
            if (!remind()) doSave();
        });
    }

    var api = {
        configure:  configure,
        useViewer:  useViewer,
        save:       save,
        targetPath: targetPath,
        wirePanel:  wirePanel,
    };

    if (typeof module !== "undefined" && module.exports) {
        module.exports = api;
    } else {
        root.molbuilder = root.molbuilder || {};
        root.molbuilder.structureSave = api;
        configure({
            projects:      root.molbuilder.projects,
            structurePage: root.molbuilder.structurePage,
        });
        if (root.document) {
            if (root.document.readyState === "loading") {
                root.document.addEventListener(
                    "DOMContentLoaded", function () { wirePanel(); });
            } else {
                wirePanel();
            }
        }
        if (root.molbuilder.runtime
            && typeof root.molbuilder.runtime.register === "function") {
            root.molbuilder.runtime.register("structure.save", api);
        }
    }
})(typeof window !== "undefined" ? window : globalThis);
