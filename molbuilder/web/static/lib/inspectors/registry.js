/* molbuilder Inspector Registry -- the architectural seam between
 * a sidebar selection and the right file-type-specific UI.
 *
 * Why this exists
 * ===============
 * Each inspector is a self-contained module that
 * declares its own match rule, displayName, and how it mounts itself
 * inside a host element.  The template carries ONE host; the JS
 * dispatch is a short "pick inspector for this file; mount it; on
 * next file dispose + mount the next one".  Adding a new file type
 * is one new module + one register call.
 *
 * Inspector contract (the only interface anyone needs to know):
 *
 *   const inspector = {
 *     name:        "trajectory",          // unique registry key
 *     displayName: "Trajectory viewer",   // the presenter's own name
 *                                         //   (presenters.md § 2).
 *     match:       (filepath) => boolean, // dispatch predicate
 *     mount:       (host, file, ctx) => handle,
 *     isResult:    true,                  // optional, default false.
 *                                         //   When true, this inspector's
 *                                         //   matched files appear in the
 *                                         //   /results tab-level file
 *                                         //   picker dropdown (see
 *                                         //   ``lib/results/file-picker.js``).
 *     resultCategory: (file, meta) => string, // optional, used iff isResult.
 *                                         //   The file's heading: the
 *                                         //   picker's ``<optgroup>`` and
 *                                         //   the header's name for it
 *                                         //   open (``headingOf``,
 *                                         //   presenters.md § 2).  An
 *                                         //   inspector that matches more
 *                                         //   than one workflow's outputs
 *                                         //   (e.g. ``trajectory`` claims
 *                                         //   both ``.out`` for SIESTA AND
 *                                         //   ``.molwatch.log`` for PySCF)
 *                                         //   discriminates per-file here.
 *                                         //   Defaults to ``displayName``
 *                                         //   when omitted.
 *     absorbs: (master, other) => boolean,// optional, used iff isResult.
 *                                         //   "``master`` subsumes ``other``":
 *                                         //   both are result-class files in
 *                                         //   the SAME directory, and ``other``
 *                                         //   is a working part of the run
 *                                         //   ``master`` reports -- the input
 *                                         //   echoed back, the warm-restart
 *                                         //   seed, the optimizer's per-stage
 *                                         //   streams.  The picker then lists
 *                                         //   the master alone (results.md
 *                                         //   § 2.3), because a run is one
 *                                         //   result and not a pile of files.
 *                                         //   Only applied when the master is
 *                                         //   itself in the listing, so a
 *                                         //   deleted or never-written master
 *                                         //   leaves its satellites reachable.
 *                                         //   Engine naming lives here, with
 *                                         //   the presenter that knows it.
 *     coverWhileLoading: true,            // optional, default false.  A
 *                                         //   presenter whose first paint
 *                                         //   comes late -- it fetches and
 *                                         //   mounts a 3D viewer -- says so,
 *                                         //   and the Results controller
 *                                         //   covers the panel until it
 *                                         //   announces its load ended
 *                                         //   (results.md § 3).
 *   };
 *
 * Handle contract (returned by mount; required cleanup point):
 *
 *   handle = { dispose: () => void };  // required: drop timers,
 *                                      //   subscribers, observers,
 *                                      //   clear host innerHTML
 *
 * Mount context (third arg to ``mount(host, file, ctx)``):
 *
 *   ctx = {
 *     showError(message): void,                        // render error inside host
 *     exportAsks(fn): void,                            // what it shows its calculation's Export takes
 *   };
 *
 * The framework is high-level DISPATCH; it does NOT implement file reading: a
 * presenter reads its file through its own door (its route, or the structure
 * door) and never hand-rolls an /api/files/* fetch.  We pass ctx EXPLICITLY
 * into mount() so a non-default dispatcher (e.g. a custom error renderer) can
 * swap it without patching the registry.
 *
 * Inspectors share the host element exclusively while mounted.  The
 * registry's mount() calls the inspector's mount() and returns its
 * handle directly; the DISPATCHER calls ``handle.dispose()`` BEFORE
 * mounting the next inspector.  Inspectors clean their own DOM in
 * dispose() (e.g., ``host.innerHTML = ""``).
 *
 * Ordering: ``pick()`` evaluates match rules in registration order
 * and returns the first match.  Inspectors with more specific
 * predicates (compound extensions like ``.molwatch.log``) MUST
 * register before more general ones (``.log``) to win the dispatch.
 *
 * Used via ``window.molbuilder.inspectors.{register, pick, mount,
 * list, createDefaultContext}``.
 */
(function (root) {
    "use strict";

    const _inspectors = [];

    /**
     * Register an inspector.  Idempotent: re-registering the same
     * ``name`` replaces the previous entry (lets a placeholder be
     * swapped for a real implementation when it lands).
     */
    function register(inspector) {
        _validateInspector(inspector);
        const ix = _inspectors.findIndex(i => i.name === inspector.name);
        if (ix >= 0) _inspectors[ix] = inspector;
        else         _inspectors.push(inspector);
    }

    /**
     * Pick the first registered inspector whose match() returns true
     * for ``file``.  Returns the inspector or ``null`` if no match.
     * Does not mount.
     *
     * ``meta`` is THE SERVER'S ANSWER about this file, from
     * ``/api/results/dir``: ``{role, parser, engine}`` -- the catalogue's
     * role, the registry's verdict, and the engine that ran in the
     * DIRECTORY.  An inspector that has one should prefer it to reading the
     * filename: the role is the catalogue's vocabulary rather than a
     * suffix spelled here, and the engine is a fact about the run that no
     * filename carries (`plans/plan.md` N9).  Omitted outside the Results
     * tab, where each inspector falls back to its own suffix test.
     *
     * A throwing ``match()`` is a programming error in the inspector.
     * We log + skip rather than abort the entire dispatch (one
     * broken inspector shouldn't break the whole /results page) but
     * the console.warn surfaces the bug so it's noticed in dev.
     */
    function pick(file, meta) {
        if (!file) return null;
        for (const i of _inspectors) {
            try {
                if (i.match(file, meta)) return i;
            } catch (e) {
                console.warn(
                    "[inspectors] match() threw for " + i.name + ":", e
                );
            }
        }
        return null;
    }

    /**
     * Like ``pick()``, but returns ONLY when the matched inspector has
     * ``isResult: true``.  Used by the /results tab-level file picker
     * to enumerate the directory's known result files.
     *
     * Same ordering semantics as ``pick()`` (first-match-wins in
     * registration order); ``isResult`` is checked AFTER ``match`` so
     * a more specific result-inspector still claims the file before a
     * less-specific non-result inspector.
     */
    function pickResult(file, meta) {
        const inspector = pick(file, meta);
        if (!inspector) return null;
        return inspector.isResult ? inspector : null;
    }

    /**
     * Mount the matching inspector inside ``host`` for ``file``,
     * passing ``ctx``.  Returns the inspector's handle, or ``null``
     * if no inspector matched (caller renders a fallback).
     *
     * ``ctx`` is required.  Use ``createDefaultContext(host, onExportAsks)`` for
     * the standard one or build your own.  Explicit is better than
     * "registry magically materialises a default" because it makes
     * customisation (caching, telemetry, custom error UI) a one-
     * line change in the dispatcher.
     */
    function mount(host, file, ctx, meta) {
        if (!ctx) {
            throw new TypeError(
                "inspectors.mount(host, file, ctx) requires ctx; "
                + "use createDefaultContext(host, onExportAsks) for the standard one"
            );
        }
        /* `meta` IS PASSED ON, because this pick must be the dispatcher's
         * pick: the caller already asked `pick(file, meta)` to name the
         * kind in the header and to decide whether to raise the loading
         * cover. */
        const inspector = pick(file, meta);
        if (!inspector) return null;
        try {
            return inspector.mount(host, file, ctx);
        } catch (e) {
            // An inspector that throws on mount is a bug.  We
            // surface the error in the UI (intentional graceful
            // degradation -- one broken inspector shouldn't take
            // down /results) AND log to console for the developer.
            console.error(
                "[inspectors] " + inspector.name + ".mount threw:", e
            );
            ctx.showError(
                inspector.name + " inspector failed to mount: "
                + (e && e.message ? e.message : String(e))
            );
            return { dispose: () => { host.innerHTML = ""; } };
        }
    }

    /**
     * Build the standard mount context.  Dispatchers use this when
     * they don't need to override anything.  The returned object
     * captures ``host`` so callers don't have to pass it twice.
     */
    function createDefaultContext(host, onExportAsks) {
        // The framework is high-level DISPATCH; it owns no file reader: a
        // presenter is handed its file's path and asks its own route.
        return {
            /* WHAT THE PRESENTER SHOWS THAT ITS CALCULATION'S EXPORT TAKES
             * (presenters.md § 2): ``fn()`` its kind's number asks' values
             * as they are on screen, handed to the page's one Export bar
             * (results.md § 1.1) -- a page with no bar takes none. */
            exportAsks(fn) {
                if (typeof onExportAsks === "function") onExportAsks(fn);
            },
            showError(message) {
                host.innerHTML = "";
                const div = document.createElement("div");
                div.className = "inspector-error tone error";
                div.appendChild(root.molbuilder.dom.codeWords(message));
                host.appendChild(div);
                // The load has ended, in this error: say so through the
                // inspectors' one door, as a render does, so neither the
                // tab's cover nor the picker's "Parsing…" waits out its
                // timer over it (2026-09-28).  The context serves whichever
                // presenter the panel holds, so it names none.
                root.molbuilder.inspectorLifecycle.announceReady(
                    null, { error: String(message || "") });
            },
        };
    }

    /** The registered inspectors -- the Results tab's picker asks whether
     *  any is there (`results/viewer.js`). */
    function list() {
        return _inspectors.map(i => ({
            name:        i.name,
            displayName: i.displayName,
            isResult:    !!i.isResult,
        }));
    }

    // ---- internals -------------------------------------------------- //

    function _validateInspector(inspector) {
        if (!inspector || typeof inspector !== "object") {
            throw new TypeError("inspector must be an object");
        }
        for (const key of ["name", "displayName"]) {
            if (typeof inspector[key] !== "string" || !inspector[key]) {
                throw new TypeError(
                    "inspector." + key + " must be a non-empty string"
                );
            }
        }
        for (const key of ["match", "mount"]) {
            if (typeof inspector[key] !== "function") {
                throw new TypeError(
                    "inspector." + key + " must be a function"
                );
            }
        }
    }

    // ---- export ---------------------------------------------------- //

    root.molbuilder = root.molbuilder || {};
    root.molbuilder.inspectors = root.molbuilder.inspectors || {};
    root.molbuilder.inspectors.register             = register;
    root.molbuilder.inspectors.pick                 = pick;
    root.molbuilder.inspectors.pickResult           = pickResult;
    root.molbuilder.inspectors.mount                = mount;
    root.molbuilder.inspectors.list                 = list;
    root.molbuilder.inspectors.createDefaultContext = createDefaultContext;
})(typeof window !== "undefined" ? window : this);
