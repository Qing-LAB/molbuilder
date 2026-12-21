/* Shared scaffolding for the "partial-fetch + core.mount" inspector
 * adapters (lib/inspectors/trajectory.js and lib/inspectors/spectra.js):
 * the error-card renderer, the AbortController + fetch + innerHandle
 * dance and the cleanup-walk dispose shape.
 *
 * Future inspectors that follow the same pattern (a server-rendered
 * Jinja partial + a separately-loaded ``core.mount(host, {file, exportAsks})``
 * module) can call ``makePartialInspector(...)`` and get the same
 * scaffold for free.
 *
 * Public API on ``window.molbuilder.inspectors._partialInspectorFactory``:
 *
 *   ``makePartialInspector(opts)`` -> inspector object that the
 *      registry's ``register(inspector)`` accepts.  Opts:
 *
 *        name          string  registry key (e.g. "trajectory")
 *        displayName   string  the presenter's own name
 *                              (presenters.md § 2)
 *        coreApiKey    string  ``window.molbuilder[coreApiKey]``
 *                              MUST expose ``mount(host, {file,
 *                              exportAsks})`` -- ``exportAsks`` the
 *                              context's (presenters.md § 2)
 *        partialUrl    string  GET endpoint that returns the partial
 *                              HTML
 *        match         function(file) -> bool
 *        resultCategory function(file, meta) -> string  (optional; the
 *                              file's heading, presenters.md § 2)
 *        provide       object (optional)  extra values merged into the
 *                              opts the core's mount() receives.
 *
 *   ``provide`` is how a MODULE reaches a core that cannot import one.  A core
 *   loaded as a classic script has no way to `import`, and a module that
 *   published itself to a global so the core could find it would be unsealed --
 *   which is exactly the defect that left VibrationView unmountable.  So the
 *   wrapper, which CAN import, hands the capability in: the core is given what
 *   it needs rather than sent looking for it.
 *
 * The underscore prefix on ``_partialInspectorFactory`` marks this
 * as an internal helper to the inspectors module; production
 * consumers (the .registers below) live in the per-engine wrappers.
 */
(function (root) {
    "use strict";

    /* THE ONE PATH DOOR (`lib/path-utils.js`), which the page header
     * loads; read when called. */
    const _basename = (p) => root.molbuilder.path.basename(p);

    /**
     * Render an error card into ``host``.  Used when the fetch
     * fails OR the per-engine core module didn't self-register
     * (broken deployment, CDN issue, script-order regression).
     * XSS-safe: createElement + textContent only.
     */
    function _renderError(host, name, displayName, file, reason) {
        host.innerHTML = "";
        const card = document.createElement("section");
        card.className = "card inspector-card error-card";
        const title = document.createElement("h2");
        title.className = "inspector-card-title";
        title.textContent = displayName + " inspector failed to mount";
        card.appendChild(title);
        const fileLine = document.createElement("p");
        fileLine.className = "inspector-card-note";
        fileLine.appendChild(document.createTextNode("File: "));
        const strong = document.createElement("strong");
        strong.textContent = _basename(file);
        fileLine.appendChild(strong);
        card.appendChild(fileLine);
        const reasonLine = document.createElement("p");
        reasonLine.className = "inspector-card-note";
        reasonLine.appendChild(document.createTextNode("Reason: "));
        const code = document.createElement("code");
        code.textContent = reason;
        reasonLine.appendChild(code);
        card.appendChild(reasonLine);
        host.appendChild(card);
        /* A mount that ends in an error card has ENDED: said through the
         * inspectors' one door, the way a rendered viewer says it, so the
         * tab's loading cover and the picker's "Parsing…" line do not sit
         * over the card for their safety timers. */
        root.molbuilder.inspectorLifecycle.announceReady(
            name, { error: String(reason || "") });
    }

    function makePartialInspector(opts) {
        const name          = opts.name;
        const displayName   = opts.displayName;
        const coreApiKey    = opts.coreApiKey;
        const provide       = opts.provide || {};
        const partialUrl    = opts.partialUrl;

        /* A RESULT: what it shows is a run's, listed in the Result file
         * menu (`presenters.md` § 1).  ITS FIRST PAINT COMES LATE -- a
         * partial fetched, then a core that loads the file and mounts a 3D
         * viewer -- so the controller covers the panel until the core
         * announces its load ended (`results.md` § 3). */
        const inspector = {
            name:              name,
            displayName:       displayName,
            isResult:          true,
            coverWhileLoading: true,
            match:             opts.match,
        };
        if (typeof opts.resultCategory === "function") {
            inspector.resultCategory = opts.resultCategory;
        }
        if (typeof opts.absorbs === "function") {
            inspector.absorbs = opts.absorbs;
        }

        inspector.mount = function (host, file, ctx) {
            const cleanups = [];

            // Per-engine core must self-register on
            // ``root.molbuilder[coreApiKey]`` before this script
            // runs (see results.html script order).  Missing →
            // visible error card, not a half-mounted UI.
            const api = (root.molbuilder || {})[coreApiKey];
            if (!api || typeof api.mount !== "function") {
                _renderError(host, name, displayName, file,
                    "A part of this page did not load, so this file "
                    + "cannot be shown \u2014 reload the page.");
                return { dispose() { host.innerHTML = ""; } };
            }

            // Async fetch + mount.  Return the handle synchronously
            // so the registry can dispose() if the user picks
            // another file before the fetch resolves.
            let innerHandle = null;
            let aborted     = false;
            const abortCtl  = new AbortController();
            cleanups.push(() => abortCtl.abort());

            // THE ONE READER (ui-contract.md § 12), as text: a partial
            // answered by the sign-in page is read as signed out, and its
            // HTML is never mounted.
            root.molbuilder.server.ask(partialUrl, {
                signal: abortCtl.signal, as: "text",
            })
                .then((answer) => {
                    if (aborted || answer.aborted) return;
                    if (!answer.ok) {
                        _renderError(host, name, displayName, file,
                            partialUrl + ": " + answer.error);
                        return;
                    }
                    const partialHtml = answer.body;
                    // Trust boundary: partialHtml is a same-origin
                    // Jinja-autoescaped render of a static template
                    // with no user input; same content the per-tab
                    // pages (e.g. /spectra) include via Jinja.
                    host.innerHTML = partialHtml;
                    // WHAT THE VIEWER SHOWS THAT ITS CALCULATION'S
                    // EXPORT TAKES, handed on to the page
                    // (`ctx.exportAsks`, presenters.md § 2).
                    innerHandle = api.mount(host, Object.assign(
                        { file: file,
                          exportAsks: (fn) => ctx.exportAsks(fn) },
                        provide));
                    cleanups.push(() => {
                        try { innerHandle.dispose(); }
                        catch (_) { /* already torn down */ }
                    });
                })
                .catch((err) => {
                    _renderError(host, name, displayName, file,
                        (err && err.message) || String(err));
                });

            return {
                dispose() {
                    aborted = true;
                    // Reverse-walk so the inner handle (last in)
                    // tears down before the AbortController (first
                    // in).
                    for (let i = cleanups.length - 1; i >= 0; i -= 1) {
                        try { cleanups[i](); }
                        catch (_) { /* swallow per-cleanup */ }
                    }
                    host.innerHTML = "";
                },
            };
        };

        return inspector;
    }

    root.molbuilder = root.molbuilder || {};
    root.molbuilder.inspectors = root.molbuilder.inspectors || {};
    root.molbuilder.inspectors._partialInspectorFactory = {
        makePartialInspector: makePartialInspector,
    };
})(typeof window !== "undefined" ? window : this);
