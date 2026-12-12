/* Spectra-results inspector -- registry-side adapter that wires
 * the shared partial-inspector factory to ``lib/spectra/core.js``.
 *
 * A NATIVE ES MODULE, and that is what makes the mode viewer work on /results.
 * The spectra core is a classic script and cannot `import`; VibrationView is a
 * sealed module that publishes nothing to a global for it to find (deliberately
 * -- reaching for a global is how the previous viewer ended up unmountable).
 * This file can do both, so it imports `mount` and hands it to the core through
 * the factory's ``provide``: the core is GIVEN the capability rather than sent
 * looking for one.
 *
 * Match rule: ``*.spectra.json`` (vibrational-spectrum results emitted
 * by molbuilder's spectra wrapper).
 *
 * Auto-load: the spectra core's mount() honors ``opts.file`` by
 * calling loadByPath(opts.file), so picking a .spectra.json in the
 * /results dropdown -- the one route to a file -- lands directly on
 * the rendered modes + chart, and a run still going is followed with
 * no extra click (web/spectra.md § 7).
 *
 * Mount flow + error-card rendering live in
 * lib/inspectors/_partial_inspector_factory.js.
 */
import { mount as mountVibrationView } from "/static/lib/vibrationview/index.js";
import { geometryOf } from "/static/lib/molview/index.js";

(function (root) {
    "use strict";

    const factory = (root.molbuilder
                     && root.molbuilder.inspectors
                     && root.molbuilder.inspectors._partialInspectorFactory);
    if (!factory) {
        if (root.console) root.console.error(
            "[lib/inspectors/spectra.js] "
          + "_partial_inspector_factory.js did not load first; "
          + "spectra inspector NOT registered."
        );
        return;
    }

    const inspector = factory.makePartialInspector({
        name:           "spectra",
        displayName:    "Spectra results",
        coreApiKey:     "spectraInspector",
        partialUrl:     "/partials/spectra-inspector",
        // THE SERVER'S PARSE ANSWER (`runs.file_row`: `parser`), never a
        // suffix spelled here (R-RO1).
        match:          (file, meta) =>
            !!(meta && meta.parser === "spectra-json"),
        resultCategory: (_file) => "Vibrational spectrum",
        // What the core cannot reach for itself: the mode viewer, and the
        // translator's read of the result's structure it is handed
        // (`model/structure.md` § 0.1).
        provide:        { mountVibrationView: mountVibrationView,
                          geometryOf: geometryOf },
    });

    root.molbuilder.inspectors.spectraInspector = inspector;
    if (root.molbuilder.inspectors.register) {
        root.molbuilder.inspectors.register(inspector);
    }
})(typeof window !== "undefined" ? window : this);
