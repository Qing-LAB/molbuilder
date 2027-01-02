/* Spectra inspector core -- VibrationView mode viewer + Plotly chart + form.
 *
 * THE shared spectra-inspector implementation.  Two consumers:
 *
 *   * /spectrum-calculation -- the Spectrum tab, the describe half (via
 *                  spectra/viewer.js, which contains only the
 *                  DOMContentLoaded bootstrap that calls into this
 *                  module).
 *   * /results  -- the Results tab, the viewing half (via
 *                  lib/inspectors/spectra.js, which mounts this
 *                  module's exported ``mount(host, opts)`` into the
 *                  registry-supplied ``#inspector-host``).
 *
 * Both consumers call ``window.molbuilder.spectraInspector.mount()``,
 * so a bug fix here lands in both consumers automatically -- no
 * fork.  Same lift pattern as ``lib/trajectory/core.js`` (see
 * docs/web/results.md).
 *
 * The routes each half asks (web/spectra.md § 1, § 6):
 *
 *   the describe half, the vibration's catalogue form drawn in its parts
 *   by the shared ``molbuilder.formSchema`` helpers (web/form-schema.md
 *   § 1.3):
 *   GET  /api/build/schema/common?calculation=vibration&surface=state,
 *        /api/build/schema/common?calculation=vibration and
 *        /api/build/schema/<engine>?calculation=vibration&surface=own
 *                                       -- the form's parts
 *   POST /api/build/preflight           -- the checks as you edit
 *   POST /api/structure/analyze         -- the charge and spin worked out
 *                                          (the page's chemistry card)
 *   POST /api/task-setup/handover       -- Send to Task setup
 *
 *   the viewing half:
 *   POST /api/spectra/load              -- the result, its views, its run
 *   POST /api/spectra/frameset          -- Write frame set...
 *   POST /api/spectra/weights           -- Write weights (a stage's
 *                                          weight column)
 *   POST /api/spectra/raman-stages      -- Write the table (the Raman
 *                                          across the stages, as a file)
 *   POST /api/export/chart              -- each chart's own Export
 *                                          (lib/chart-export.js)
 *
 * --- DOM scoping convention ----------------------------------------
 * The inspector body lives inside ``mountInspector(rootEl)``, so DOM
 * queries via ``$(id)`` are scoped to rootEl.  On /spectrum-calculation
 * rootEl is the document (full-page mount); on /results rootEl is the
 * inspector-partial container injected into ``#inspector-host``.
 *
 * No build step: ES2017+ JavaScript, no bundler.
 */
(function (root) {
    "use strict";

    /**
     * Mount the spectra inspector inside ``rootEl``.
     *
     * Parameters:
     *   rootEl -- DOM element (or document) that contains the
     *             spectra ids the inspector wires up.
     *   opts   -- what the mounting page hands in:
     *             ``file``               a results JSON to open (the
     *                                    Results tab's pick);
     *             ``mountVibrationView`` the page's door to the mode
     *                                    viewer;
     *             ``geometryOf``         MolView's read of a structure as
     *                                    the server states it, the atoms the
     *                                    mode viewer is handed;
     *             ``onFormsReady``       called when the forms are
     *                                    rendered (the chemistry card
     *                                    asks again).
     *
     * Returns a handle ``{ dispose() }`` so the registry can tear
     * down timers + Plotly listeners between inspector swaps.
     * /spectrum-calculation's bootstrap holds the handle for completeness
     * but never disposes (the tab lives for the lifetime of the page).
     */

    function mountInspector(rootEl, opts) {
    rootEl = rootEl || document;
    opts = opts || {};

    const $ = (id) => rootEl.querySelector("#" + id);
    // THE PAGES' ELEMENT BUILDERS AND THE SERVER'S WORDS DRAWN, one copy each
    // (`lib/dom.js`; `ui-contract.md` § 12.1).
    const dom = root.molbuilder.dom;

    // ----- DOM refs (resolved once at startup) -----------------
    const els = {
        spectrumChart:  null,
        // The spectrum's whole section, its heading, its controls and the
        // sentence saying why a result with no strength draws mode
        // positions instead (web/spectra.md § 2, § 9b.3); the table the
        // route marks.
        spectrumSection: null,
        spectrumHeading: null,
        spectrumControls: null,
        spectrumAbsent: null,
        modesTable:     null,
        formContainer:  null,   // wraps both panels: the generate-side gate + the edit-listener scope
        // THE FORM'S PARTS (web/spectra.md § 5): the settings both engines
        // share, drawn once -- the charge and spin in the chemistry card,
        // the rest under The calculation -- and each engine's own.
        form:           { state: null, common: null, pyscf: null,
                          siesta: null },
        engineStrip:    null,
        engineNote:     null,
        sendBtn:        null,
        sendStatus:     null,
        preflightPanel: null,
        resultsSummary: null,
        resultsMeta:    null,
        methodsBlock:   null,
        methodsText:    null,
        methodsCopy:    null,
        methodsNote:    null,
        displayFloor:   null,
        displayFloorOut: null,
        modesTbody:     null,
        // The table's controls and the Electronic structure tab
        // (web/spectra.md § 3, § 3.1):
        modesFilter:    null,
        modesCsvBtn:    null,
        modesFilterCount: null,
        modesTheadRow:  null,
        esPanel:        null,
        esModeIdx:      null,
        esModeFreq:     null,
        esBarDiagram:   null,
        esSummary:      null,
        // The run's progress: one status line and the phase dots.  The
        // dropdown is the one route to a file, and a running result is
        // followed by itself (web/spectra.md § 7).
        watchStatus:    null,
        phaseIndicator: null,
        // Spectrum chart Lorentzian-broadening control.
        broadeningFwhm: null,
        // VibrationView mode-animation viewer (vibrationview.md;
        // web/spectra.md § 4).
        modeViewerWrap: null,
        modeViewer:     null,
        viewerStatus:   null,
        animAmplitude:  null,
        animAmplitudeVal: null,
        animSpeed:      null,
        animSpeedVal:   null,
        animToggle:     null,
    };

    // Last successful render payload + interactive state.
    // Bucketed state shape per docs/web/results.md § 4.2, mirroring the
    // trajectory inspector's shape for cross-inspector consistency.  Five disjoint
    // buckets + a state-machine field; aliases keep the render code's
    // flat ``state.X`` names reading the buckets; transition() is the
    // entry-point for fileState writes and the machine's moves -- the
    // writes made beside it are the ones results.md § 4.2 names.
    //
    // The describe half's state (the schemas, the engine strip) is
    // OUTSIDE the five buckets: it is the form's, not a result's, and
    // sits at the top level of `state`.
    //
    // viewState and uiPrefs are written by event handlers (mode pick,
    // filter input, broadening slider, etc.).
    const state = {
        // The describe half's state -- no result's, so in no bucket.
        schemas:        { state: null, common: null, pyscf: null,
                          siesta: null },   // the catalogue's parts for the vibration
        engine:         null,                             // the strip's choice once mounted: the description's engine
        engineChosenByUser: false,                         // a click beats the structure's default
        strip:              null,                          // the shared strip's handle (lib/tab-strip.js)
        lastJobName:    null,

        // The machine (results.md § 4.2): IDLE / LOADING / LOADED /
        // WATCHING / ERROR.
        machine: "IDLE",

        fileState: {
            // The file on screen, written by transition('LOADING') from
            // the path loadByPath was handed -- the file the panel was
            // mounted on, or a restore asking with its knobs.
            path:    null,
            // results: SpectraResults dict from /api/spectra/load.
            // Replaced atomically inside transition('APPLY').
            results: null,
            // HOW THE RUN THIS FILE BELONGS TO IS DOING, and WHERE EACH
            // PHASE STANDS by it -- the load's `run` and `phases`, as
            // web-api.md § 5a gives them.  The viewer follows while
            // `run.live`; the page draws `phases` and works none out.
            run: null,
            phases: null,
        },

        viewState: {
            // 1-based index of the active mode, or null.  Survives
            // watchTick re-renders when the pick remains valid.
            selectedMode: null,
            // THE WEIGHTS TYPED AND NOT WRITTEN, by stage and mode (the cell's
            // text): kept over the follow's redraws, dropped with the file
            // (web/spectra.md § 3.4; results.md § 4).
            weightsTyped: {},
        },

        // uiPrefs: the knobs a person sets and expects to find again.
        // PERSISTED through the workspace, tag `results:spectra:ui`
        // (`workspace.md` § 4) -- see the lane below.  Trajectory leaves its
        // own bucket empty on purpose (§ 13) and is unaffected.
        uiPrefs: {
            modeFilter:     "",
            sortColumn:     "index_1based",
            sortDir:        "asc",
            // THE NUMBERS' STARTING VALUES ARE THE MARKUP'S, each control's
            // own (`_spectra_inspector.html`), read in at `init`: declared
            // here by their type alone, a number.
            broadeningFWHM: NaN,
            animAmplitude:  NaN,
            animSpeed:      NaN,
            // WHICH pairing of eigenvector and amplitude (§ 12.2), and the
            // temperature the thermal one needs.  Preferences like the two above
            // them, so they belong in the bucket the others live in, which
            // persists.
            animAmplitudeMode: "display",   // or "zero-point" / "thermal"
            animTemperature:   NaN,         // K
            // THE CHOICES THE BAR APPLIED (web/spectra.md § 2.1) -- what
            // every load asks; a change in the bar is not one until Update.
            // The infrared's (§ 3.2): the light's direction (an axis, or
            // "vector") and the partition -- each the option the server's
            // partial renders selected, read in at `init` (the view's own
            // defaults, `spectra.infrared`).
            irDirection:       "",
            // its three numbers, when a vector -- the boxes' as the partial
            // renders them, the view's default direction's, read in at `init`
            irVector:          "",
            irPartition:       "",
            // The Raman's (§ 3.3): the laser's wavelength in nm -- none
            // until the person applies one -- and the electronic broadening
            // in eV, the run's own while empty.  Text, as the boxes hold it.
            ramanLaserNm:      "",
            ramanBroadenEv:    "",
            // The share of the strongest real mode's strength a mode is
            // called active above (§ 2.1) -- the door's default while empty.
            // Text, as the box holds it.
            activityShare:     "",
        },

        lifecycle: {
            watchTimer:    null,
            watchInFlight: false,
            watchAbort:    null,
            loadAbort:     null,
            // Update's ask of the views (`onViewUpdate`), in flight.
            viewsAbort:    null,
            // The animation's temperature: its pause before it asks
            // (`onTemperatureChange`), and its ask in flight
            // (`_refreshThermal`).  A load lets both run on -- the
            // temperature typed is still the person's, and one typed while
            // the load is on its way is asked once its answer is drawn
            // (`_askTypedTemperature`); dispose stops both, so nothing
            // writes a knob once the panel has gone.
            thermalTimer:  null,
            thermalAbort:  null,
            // Consecutive transient-error counter.  After
            // WATCH_MAX_ERRORS in a row, transition to ERROR.
            watchErrors:   0,
            // A WEIGHTS WRITE'S ANSWER, by stage -- the column read back and
            // when it landed -- laid over a follow's answer that left
            // before it (results.md § 4.2).
            weightsWritten: {},
            // File-identity guard (results.md § 4.2): every fetch
            // resolution checks its own requested path against the file
            // on screen before applying, so a late response from a prior
            // file never writes into the current file's view.
        },

        derived: {
            // Empty -- spectra has no per-iter rolling-window
            // derived state.  Kept present-but-empty so the
            // five-bucket contract shape holds; tests can pin it.
        },

        // The VibrationView handle (vibrationview.md) -- the concealed normal-mode viewer.
        // Kept while the panel is up (spectra.md § 4), released by dispose() on unmount.
        // Lives at the top level of `state` (not in any bucket) because it's a
        // wrapper-managed external resource.
        vib:            null,
        vibMounting:    false,   // one build per mount, not one per mode click
        vibStructure:   null,    // which structure the viewer holds (§ 5.1)
        vibShown:       null,    // which mode it was last shown
        vibUnavailable: false,   // a build that failed: not tried again until a load
        animPaused:     false,   // the USER's intent, not the viewer's state
        exporting:      null,    // the AbortController of a running export
    };

    /* ── How you were looking, kept where everything else is kept ──────────
     *
     * Contract: `spectra.md` § 7 (what a reload restores), `workspace.md` § 4
     *           (the tag) and § 5 (its calls), `molview.md` § 11.2b
     *           (the lane this copies -- "looking is not changing").
     * Owns:     one workspace slot, the draft of the tag `results:spectra:ui`,
     *           holding the view knobs in `state.uiPrefs`.
     *
     * NOT the browser.  How you look at a spectrum is kept in the workspace,
     * as a viewer's look is, through its one way to save and load
     * (`workspace.md` § 4); a second store in the Results tab would be a
     * second home for tab state.  `lib/molview/ui-context.js` already keeps a
     * viewer's camera, frame and switches in exactly this shape, so this is
     * that lane for the knobs MolView does not own.
     */
    var PREFS_TAG       = "results:spectra:ui";
    var PREFS_VERSION   = 1;
    var PREFS_DELAY_MS  = 400;      // the same coalescing ui-context uses
    var PREFS_DEFAULTS  = null;     // snapshotted from the bucket, below

    var _prefsArmed    = false;     // writes off until the restore has run
    var _prefsApplying = false;     // and off while the restore applies
    var _prefsTimer    = null;

    function _ws() {
        var w = root.molbuilder && root.molbuilder.workspace;
        if (!w || typeof w.persistDraft !== "function"
               || typeof w.readDraft !== "function") return null;
        return w;
    }

    function _prefsFlush() {
        _prefsTimer = null;
        if (!_prefsArmed || _prefsApplying) return;
        var w = _ws();
        if (!w) return;
        // THE TAG'S DRAFT (workspace.md § 2), sent without waiting: true
        // means sent, not saved.  A failure arrives later on onPersistError,
        // and a lost preference is not worth interrupting anyone over -- the
        // knobs still work for this session.
        try { w.persistDraft(PREFS_TAG,
                             { v: PREFS_VERSION, prefs: state.uiPrefs }); }
        catch (_) {}
    }

    function _prefsSchedule() {
        if (!_prefsArmed || _prefsApplying) return;
        if (_prefsTimer !== null) clearTimeout(_prefsTimer);
        _prefsTimer = setTimeout(_prefsFlush, PREFS_DELAY_MS);
    }

    /* EACH KNOB'S CONTROL, in one table: the control, the knob it holds
     * (`null` for the light's vector, three boxes for one knob, put in
     * beside the table), the event a person's change fires, the handler it
     * runs, and whether that handler is the knob's applier -- writing the
     * control's readout and redrawing what the knob drives (the chart's
     * width, the table's filter and with it its order, whose header buttons
     * hold no value to put back; the animation's size and speed).  The others are asked of
     * the door by a load instead: the temperature, the bar's choices, which
     * wait on Update (web/spectra.md § 2.1).  The pairing last: it redraws
     * the mode box at the size its pairing chooses. */
    const PREF_CONTROLS = [
        ["modesFilter",       "modeFilter",        "input",  onFilterInput,         true],
        ["broadeningFwhm",    "broadeningFWHM",    "input",  onBroadeningChange,    true],
        ["animAmplitude",     "animAmplitude",     "input",  onAnimAmplitudeChange, true],
        ["animSpeed",         "animSpeed",         "input",  onAnimSpeedChange,     true],
        ["animTemperature",   "animTemperature",   "input",  onTemperatureChange,   false],
        ["irDirection",       "irDirection",       "input",  onBarInput,            false],
        ["irVecX",            null,                "input",  onBarInput,            false],
        ["irVecY",            null,                "input",  onBarInput,            false],
        ["irVecZ",            null,                "input",  onBarInput,            false],
        ["irPartition",       "irPartition",       "input",  onBarInput,            false],
        ["ramanLaser",        "ramanLaserNm",      "input",  onBarInput,            false],
        ["ramanBroaden",      "ramanBroadenEv",    "input",  onBarInput,            false],
        ["activityShare",     "activityShare",     "input",  onBarInput,            false],
        ["animAmplitudeMode", "animAmplitudeMode", "change", onAmplitudeModeChange, true],
    ];

    /* Each knob the page shows, applied through its control's own handler,
     * in the table's order -- at the first paint, and again when a restore
     * puts the remembered values in; ``knobs``, when given, the ones put
     * back (`_prefsToControls`). */
    function _applyPrefControls(knobs) {
        PREF_CONTROLS.forEach(function ([ctl, knob, , onChange, applies]) {
            if (applies && els[ctl] && (!knobs || knobs.includes(knob)))
                onChange();
        });
    }

    /* The controls must SHOW what was restored, and the page must DO it
     * (web/spectra.md § 7).
     *
     * Every handler reads its value out of the DOM (`onBroadeningChange` does
     * `parseFloat(els.broadeningFwhm.value)`), so state alone is not enough:
     * the box would still read 20 while the spectrum was broadened by the
     * restored 42, and the first touch of any control would push the stale
     * default back into state AND persist it.  And a value put in a control
     * fires nothing, so each is then applied through its handler -- else the
     * slider sits at 2.0x under a readout saying 1.0x, and the chart waits
     * at the old width for a redraw nobody asked for.
     *
     * ``knobs``, when given, are the values put back -- a refused one's
     * (`_askedRefused`) -- and only their controls are written: every other
     * box keeps what it holds, a temperature typed while the load was on its
     * way (§ 4.1) or a bar change not yet applied (§ 2.1) among them. */
    function _prefsToControls(knobs) {
        var u = state.uiPrefs;
        const written = knob => !knobs || knobs.includes(knob);
        PREF_CONTROLS.forEach(function ([ctl, knob]) {
            const el = els[ctl], v = knob && u[knob];
            if (el && written(knob) && v !== undefined && v !== null)
                el.value = String(v);
        });
        // THE VECTOR'S THREE TEXTS AS APPLIED, put back where three are.
        const vec = _vectorOf(u.irVector);
        if (written("irVector") && vec.length === 3)
            [els.irVecX, els.irVecY, els.irVecZ].forEach(
                (el, i) => { if (el) el.value = vec[i]; });
        // THE BAR'S LINE SAID AGAIN: what a box written shows is applied;
        // a change still waiting on Update, the line names.
        _barError = null;
        _renderBar(state.fileState.results);
        _applyPrefControls(knobs);
    }

    /* Read the slot back and apply what is usable.
     *
     * A STORED VALUE IS NOT TRUSTED.  A slot outlives a rename and the file is
     * editable, so a knob is taken only when the key is one the bucket
     * declares AND its type matches the default's: a `broadeningFWHM` of
     * "abc" would otherwise reach the broadening maths and the viewer would
     * fail on a value nobody typed.  `v` guards the shape as a whole, the way
     * ui-context's VERSION does.
     */
    async function _prefsRestore() {
        var w = _ws();
        if (!w) { _prefsArmed = true; return; }
        var saved = null;
        try { saved = await w.readDraft(PREFS_TAG); }
        catch (_) { /* readDraft already answers null for any failure */ }
        if (!saved || saved.v !== PREFS_VERSION
                || !saved.prefs || typeof saved.prefs !== "object") {
            _prefsArmed = true;
            return;
        }
        _prefsApplying = true;
        try {
            var got = saved.prefs, k;
            for (k in PREFS_DEFAULTS) {
                if (!Object.prototype.hasOwnProperty.call(PREFS_DEFAULTS, k)) continue;
                if (!Object.prototype.hasOwnProperty.call(got, k)) continue;
                if (typeof got[k] !== typeof PREFS_DEFAULTS[k]) continue;
                if (typeof got[k] === "number" && !isFinite(got[k])) continue;
                if (!_prefAdmissible(k, got[k])) continue;
                state.uiPrefs[k] = got[k];      // the bucket, not the alias
            }
            // Still inside the applying window: applying the values runs
            // their controls' handlers, which assign to the same knobs, and
            // `_prefsApplying` is what stops that echoing into a write.
            _prefsToControls();
        } finally {
            _prefsApplying = false;
            _prefsArmed = true;
        }
        // THE FILE IS ASKED AGAIN WITH THE SAVED KNOBS.  The read above is
        // async, so the file's load -- in flight or done -- asked the door
        // with the defaults: the temperatures its spreads and frame sets are
        // at, and the infrared it carries (web/spectra.md § 3.2, § 4.1).  A
        // load of the same file is the one door that answers both; it
        // supersedes one still in flight -- and is asked only when the
        // restored knobs ask something other than what was asked.
        if (state.fileState.path
                && JSON.stringify(_askOf()) !== _lastAsk) {
            loadByPath(state.fileState.path);
        }
    }

    /* A STORED VALUE IS RESTORED ONLY WHERE ITS CONTROL CAN HOLD IT (§ 7:
     * a stored value is not trusted): a select's value among its options --
     * the select has no other to show.  What a value means is the server's
     * to judge: a remembered value it refuses is said, and that value's
     * default asked instead (`_askedRefused`). */
    function _prefAdmissible(k, v) {
        const row = PREF_CONTROLS.find(([, knob]) => knob === k);
        const sel = row && els[row[0]];
        if (sel && sel.tagName === "SELECT")
            return [...sel.options].some(o => o.value === v);
        return true;
    }

    /* A NUMBER AS A BOX HOLDS IT, for the ask: nothing for an empty box,
     * else the number typed -- the server reads it and refuses what it is
     * not (web/spectra.md § 2.1); the page judges no value. */
    function _numberOf(text) {
        const s = String(text == null ? "" : text).trim();
        return s === "" ? null : Number(s);
    }

    /* THE LIGHT'S VECTOR, "x y z" as remembered, as the three texts its
     * boxes held when Update applied it -- put back as typed, so a box that
     * held "1.0" reads "1.0" again and the bar does not call itself
     * changed (web/spectra.md § 2.1, § 7); the ask reads each as the
     * browser reads a number (`_infraredAsk`), the server judging it. */
    function _vectorOf(text) {
        return String(text == null ? "" : text).trim().split(/[\s,]+/);
    }

    // The flat names the render and event code reads and writes --
    // ``state.results``, ``state.selectedMode`` and every knob -- route
    // through to their bucket (results.md § 4.2), so one value has one
    // home.  The lifecycle is written in its bucket by name.  See
    // trajectory/core.js for the same pattern.
    (function _wireFlatNamesToBuckets() {
        // The shared inspector helper (lib/inspectors/lifecycle.js).
        function alias(key, bucket) {
            root.molbuilder.inspectorLifecycle.alias(state, key, bucket);
        }
        alias("results",        "fileState");
        alias("selectedMode",   "viewState");
        // The uiPrefs knobs alias AND schedule a save: the alias setter is
        // the one door every write in the body already passes through, so the
        // lane needs nothing from the ~3000 lines that assign the flat names.
        function prefAlias(key) {
            Object.defineProperty(state, key, {
                get: function ()  { return state.uiPrefs[key]; },
                set: function (v) { state.uiPrefs[key] = v; _prefsSchedule(); },
                enumerable: true,
                configurable: true,
            });
        }
        Object.keys(state.uiPrefs).forEach(prefAlias);
    })();


    // Transition orchestrator (results.md § 4.2).  Single entry-point
    // for state-machine transitions; mirrors trajectory's
    // transition() implementation.
    //
    // Targets:
    //   'LOADING'  -> { path }: empty fileState, reset viewState and the
    //                 drawings it holds (the mode box's structure, the
    //                 level diagram), abort in-flight controllers, clear
    //                 timer,
    //   'LOADED'   -> {}:       stop watchTimer.  Used when the run the
    //                 file belongs to, and the newest run of each stage
    //                 it shows a weight column for, are no longer live,
    //                 and when
    //                 following stops -- a tick's error, or
    //                 WATCH_MAX_ERRORS consecutive network failures
    //                 (stopWatch).
    //   'WATCHING' -> {}:       start watchTimer.  Used after a load, a
    //                 tick or a weights write when the run -- or a weight
    //                 column's stage's newest run -- is still progressing.
    //   'ERROR'    -> {}:       stop watchTimer.  Used by loadByPath
    //                 alone, when a load fails (network, missing file,
    //                 wrong schema) -- there is nothing on screen to
    //                 keep.
    //   'IDLE'     -> {}:       full reset on dispose -- the animation
    //                 temperature's pause and ask among it.
    //   'APPLY'    -> {path, results?, run?, phases?}: atomic fileState write,
    //                 the one fileState writer; it starts the poll's
    //                 count of passing failures again.
    function transition(target, payload) {
        payload = payload || {};
        /* LET THE REQUESTS GO -- the load and the poll on the wire aborted,
         * the poll's in-flight mark cleared and its timer stopped: what
         * LOADING and IDLE do as they begin (results.md § 4.2), and LOADED
         * and ERROR do too, once the load has answered.
         *
         * A request that has already SETTLED but not yet continued is caught
         * by its own `signal.aborted` and by nothing else: LOADED and ERROR
         * keep `fileState.path`, so a path check alone lets a poll through,
         * its continuation repainting the body and `_settlePostLoad`
         * starting the very poll timer just stopped (`watchTick`'s note). */
        function _letGo() {
            if (state.lifecycle.loadAbort) {
                try { state.lifecycle.loadAbort.abort(); } catch (_) {}
                state.lifecycle.loadAbort = null;
            }
            if (state.lifecycle.watchAbort) {
                try { state.lifecycle.watchAbort.abort(); } catch (_) {}
                state.lifecycle.watchAbort = null;
            }
            state.lifecycle.watchInFlight = false;
            if (state.lifecycle.watchTimer) {
                clearInterval(state.lifecycle.watchTimer);
                state.lifecycle.watchTimer = null;
            }
        }
        if (target === "LOADING") {
            _abortViews();
            _letGo();
            // Empty fileState.  New path lands via the LOADING
            // payload; results reload comes through transition('APPLY')
            // when the fetch resolves.
            state.fileState.path    = payload.path || null;
            state.fileState.results = null;
            state.fileState.run     = null;
            state.fileState.phases  = null;
            // Reset viewState per matrix.  selectedMode = null
            // forces _pickDefaultMode on the next renderResults.
            state.viewState.selectedMode = null;
            state.viewState.weightsTyped = {};
            state.lifecycle.weightsWritten = {};
            // THE PER-FILE VIEW'S DRAWINGS GO WITH IT (results.md § 4: a
            // load is the file afresh): the mode box takes its structure
            // again at the next mode shown, its camera refitted (a box that
            // could not be built is tried again), and the level diagram
            // opens on its whole picture.  A poll keeps both.
            state.vibStructure = null;
            state.vibUnavailable = false;
            if (els.esBarDiagram && root.molbuilder.plotBox) {
                root.molbuilder.plotBox.release(els.esBarDiagram);
            }
            // Clear transient lifecycle counters.
            state.lifecycle.watchErrors = 0;
            state.machine = "LOADING";
            return;
        }
        if (target === "IDLE") {
            _abortViews();
            // THE ANIMATION TEMPERATURE'S PAUSE AND ASK, which a load lets
            // run on: put away with the panel.
            clearTimeout(state.lifecycle.thermalTimer);
            state.lifecycle.thermalTimer = null;
            if (state.lifecycle.thermalAbort) {
                try { state.lifecycle.thermalAbort.abort(); } catch (_) {}
                state.lifecycle.thermalAbort = null;
            }
            _letGo();
            state.fileState.path    = null;
            state.fileState.results = null;
            state.viewState.selectedMode = null;
            state.viewState.weightsTyped = {};
            state.lifecycle.weightsWritten = {};
            state.lifecycle.watchErrors = 0;
            state.machine = "IDLE";
            return;
        }
        if (target === "LOADED") {
            // The run is no longer live (the server's `run`,
            // `_settlePostLoad`), or following stopped: the poll stops, and
            // the tick already on the wire with it.  Safe on the
            // normal-completion path as well: `watchTick` builds a fresh
            // AbortController every tick, and the tick that calls
            // `_settlePostLoad` is already past its own `signal.aborted`
            // guard when this runs.
            _letGo();
            state.machine = "LOADED";
            return;
        }
        if (target === "WATCHING") {
            // Run is still progressing.  Start watchTimer
            // (idempotent: only sets a new interval if one isn't
            // already running).
            if (!state.lifecycle.watchTimer) {
                state.lifecycle.watchTimer =
                    setInterval(watchTick, WATCH_INTERVAL_MS);
            }
            state.machine = "WATCHING";
            return;
        }
        if (target === "ERROR") {
            // A load that failed: nothing on screen to keep, and nothing
            // left to follow.  Its one caller, `loadByPath`, passed through
            // LOADING first, so nothing is in flight; the requests are let
            // go here all the same, so a poll that settled before cannot
            // repaint the body under the error.
            _letGo();
            state.machine = "ERROR";
            return;
        }
        if (target === "APPLY") {
            /* THE ONE WRITE: a name and the data that belongs to it,
             * together, or neither (`results.md` § 4: fileState is
             * "replaced atomically").
             *
             * A payload MUST say which file it is for.  A late answer
             * for a file we have moved off is dropped HERE, once, because
             * its own name no longer matches the one on screen.  That is
             * the guard: not a counter, the data's own identity. */
            if (payload.path === undefined) {
                throw new Error(
                    "APPLY without a path: results must be written with "
                    + "the file they came from, never onto the current one");
            }
            if (payload.path !== state.fileState.path) {
                return;          // an answer for a file we are not showing
            }
            state.fileState.path    = payload.path;
            // Each field is written when the payload carries it: the results
            // by `renderResults`, how the run is doing and where each phase
            // stands by the load and the tick that fetched them.
            // NEW RESULTS DO NOT STOP AN UPDATE: its answer is the views at
            // the choices it commits, laid on the results then on screen
            // (`onViewUpdate`).
            if (payload.results !== undefined)
                state.fileState.results = payload.results;
            if (payload.run !== undefined)
                state.fileState.run = payload.run;
            if (payload.phases !== undefined)
                state.fileState.phases = payload.phases;
            // AN ANSWER LAID ends a run of passing failures: the poll's
            // count starts again (`watchTick`).
            state.lifecycle.watchErrors = 0;
            return;
        }
        // Unknown target: silent no-op.
    }

    // _settlePostLoad: after fileState has been populated by
    // transition('APPLY'), route to the state THE RUN calls for -- the one
    // door's answer the server sends with the file (`run`,
    // web/results.md § 4.1), and each weight column's stage's (`live`,
    // web/spectra.md § 3.4), for its callers, loadByPath, watchTick, a
    // weights write and Update: either live -> transition('WATCHING')
    // (FOLLOWED,
    // web/spectra.md § 7), else -> transition('LOADED') (finished, failed
    // or never launched: nothing more will arrive) -- the load's `run`,
    // never null (web-api.md § 5a).  Where each phase stands is the load's
    // `phases`, drawn as the dots; the follow is the runs'.
    function _settlePostLoad() {
        transition(state.fileState.run.live || _weightsLive().length
                   ? "WATCHING" : "LOADED");
    }

    // Poll interval for the live-watch loop.  2 s is the sweet spot:
    // long enough that the engine's atomic-replace writes don't get
    // caught mid-flight (they're sub-millisecond anyway) and short
    // enough that the UI feels live.  Not exposed as a user knob.
    const WATCH_INTERVAL_MS = 2000;

    // After this many consecutive transient errors (network down,
    // file mid-replace, etc.) the watcher gives up rather than
    // hammering the API forever.
    const WATCH_MAX_ERRORS = 5;

    /* WHAT THIS PAGE CONVERTS AND SAYS BY IS SERVED, not copied:
     * `/api/spectra/load` sends it with every result
     * (`web/blueprints/spectra.py::_page_constants`) -- the physical
     * constants from their one home (`molbuilder.constants`), the share
     * the marks are taken at when none is asked
     * (`spectra.activity.DEFAULT_ACTIVITY_SHARE`), the frame counts the
     * doors offer (`vibration.OFFERED_NODES`), the frame-set dialog's box
     * labels (`blueprints.spectra.FRAMESET_BOXES`), each engine's name
     * (the engine table) and the words a mode's weight comes from
     * (`spectra.selection`) --
     * and `renderResults` takes it in before any panel draws
     * (`architecture.md` § 3; user: one source per fact). */
    const K = {};

    // ----- Listener bookkeeping ---------------------------------
    //
    // Every element-level addEventListener inside mountInspector goes
    // through _on(), which registers the teardown at the same moment as the
    // registration; dispose() hands the whole scope back in one call.
    //
    // On /results the host's innerHTML is cleared by the inspector
    // adapter after our dispose() returns, which on its own would
    // garbage-collect the listeners along with their nodes; doing the
    // explicit removal here means the dispose() contract holds even
    // when (a) a future caller forgets to clear the host, (b) a
    // listener was attached to an element OUTSIDE the host (e.g., a
    // future ``window.addEventListener`` for keyboard shortcuts), or
    // (c) the inspector grows a "remount in place" path that re-runs
    // init() and would otherwise leak the previous round of
    // listeners.  Mirrors lib/trajectory/core.js's dispose contract.
    //
    // THE SCOPE IS THE ONLY REGISTRY.
    var _listeners = root.molbuilder.inspectorLifecycle.listeners();
    function _on(target, event, handler, opts) {
        _listeners.on(target, event, handler, opts);
    }

    // ----- Status helper ----------------------------------------
    /* Through the ONE status writer (`lib/status.js`, loaded on both pages
     * that mount this module): the severity vocabulary is its, and a line
     * rewritten with the same words -- the follow's progress line, every
     * 2 s -- is left alone rather than re-announced to a screen reader.
     * A missing slot stays silent here: /spectrum-calculation has no
     * Results panel, and its absence is not a bug. */
    function setStatus(el, msg, kind) {
        if (!el) return;
        window.molbuilder.status.set(el, msg || "", kind || null);
    }

    /* A notice that REPLACES what a host holds.  The message is set
     * as text: it is an exception's or a server's words, and words are never
     * markup (ui-contract.md § 7). */
    function showNotice(host, msg, kind) {
        if (!host) return;
        const p = dom.el("p", "status");
        setStatus(p, msg, kind);
        host.replaceChildren(p);
    }

    // ----- Form schema load + render ----------------------------
    //
    // The form is the CATALOGUE's vibration schema and depends on no
    // picked structure (frozen atoms are structure-side facts riding
    // the hand-over -- § 8 of web/spectra.md).

    // Monotonic counter for in-flight schema fetches.  The fetches
    // could race -- a
    // later request can finish AFTER an earlier one, and without
    // this guard the older response would overwrite the newer in
    // state.schema + the rendered form.  We snapshot the counter
    // before await and discard our continuation if a newer
    // request has been issued since.
    let _schemaFetchSeq = 0;

    async function initSchemaForm() {
        const fs = (window.molbuilder || {}).formSchema;
        if (!fs) {
            for (const host of Object.values(els.form)) {
                showNotice(host, "form-schema.js not loaded; check that "
                           + "lib/form-schema.js appears before this script "
                           + "in the template.", "error");
            }
            return;
        }
        _wireEngineStrip();
        await _reloadVibrationSchemas(fs);
        // No structure-commit subscription: the schemas do not depend on
        // the picked structure (frozen atoms are structure-side facts that
        // ride the hand-over, web/spectra.md § 8), so a sidebar pick never
        // wipes typed parameters.  What a pick DOES decide is the default
        // engine -- structureLoaded(), which the page calls.
    }

    async function _reloadVibrationSchemas(fs) {
        // THE VIBRATION'S FORM IN ITS PARTS (form-schema.md § 1.3): the
        // settings every engine of the kind shares, drawn once -- the
        // charge and spin in the chemistry card, the rest above the strip
        // -- and each engine's own in its tab, all from the CATALOGUE,
        // through the door and the renderer the Structure-optimization tab
        // uses, so a parameter is defined once and drawn the same
        // everywhere.  Every part stays mounted; the strip shows one
        // engine's.
        const mySeq = ++_schemaFetchSeq;
        try {
            const [st, common, pyscf, siesta] = await Promise.all([
                fs.fetchSchema("common", { calculation: "vibration",
                                           surface: "state" }),
                fs.fetchSchema("common", { calculation: "vibration" }),
                fs.fetchSchema("pyscf",  { calculation: "vibration",
                                           surface: "own" }),
                fs.fetchSchema("siesta", { calculation: "vibration",
                                           surface: "own" }),
            ]);
            // Race guard: a rapid remount can issue a newer fetch during
            // our await; the older response must not overwrite the newer.
            if (mySeq !== _schemaFetchSeq) return;
            const got = { state: st, common: common, pyscf: pyscf,
                          siesta: siesta };
            for (const part of Object.keys(got)) {
                state.schemas[part] = got[part];
                const host = els.form[part];
                if (!host) continue;
                host.innerHTML = "";
                // EACH PART IS DRAWN WITH THE OTHERS of the form it belongs
                // to: a setting of an engine's own waits on *Compute Raman*
                // in the shared part (`active_when`).
                const alongside = ["state", "common"]
                    .filter((p) => p !== part)
                    .map((p) => ({ host: els.form[p], schema: got[p] }));
                fs.renderForm(host, got[part], { alongside: alongside });
            }
            // The forms exist now: whoever shows what they will carry (the
            // page's chemistry card) asks again.
            if (opts && typeof opts.onFormsReady === "function") {
                opts.onFormsReady();
            }
        } catch (exc) {
            if (mySeq !== _schemaFetchSeq) return;
            for (const host of Object.values(els.form)) {
                showNotice(host, "Could not load form schema: " + String(exc),
                           "error");
            }
        }
    }

    // ----- The engine strip -------------------------------------
    //
    // WHICH ENGINE is the description's `engine` (task.json), chosen here
    // the way the Structure-optimization tab chooses it -- a strip over two
    // mounted forms -- and carried by the hand-over.  It is not a parameter
    // of the deck (engines/vibration.md § 3.1).
    // THE STRIP'S ENGINES, as the server drew them from the tables
    // (`kind_table.engine_tabs`): each tab's name and where it computes.
    function _engineTabs() {
        return els.engineStrip
            ? Array.from(els.engineStrip.querySelectorAll("[data-tab]"))
            : [];
    }

    function _activeEngine() {
        return state.engine;
    }

    function setEngine(name, opts) {
        const engine = name;
        const o = opts || {};
        // The strip owns the buttons and the panels (lib/tab-strip.js); its
        // onChange records the choice here.  The note and the checks are
        // this tab's.
        if (state.strip) state.strip.select(engine, o);
        else { state.engine = engine; if (o.byUser) state.engineChosenByUser = true; }
        if (els.engineNote) {
            els.engineNote.textContent = o.reason || "";
            els.engineNote.hidden = !o.reason;
        }
        refreshPreflightDebounced();
    }

    function _wireEngineStrip() {
        const mb = window.molbuilder || {};
        if (!els.engineStrip || !mb.tabStrip) return;
        state.strip = mb.tabStrip.mount(els.engineStrip, {
            listeners: _listeners,
            onChange: (name, meta) => {
                state.engine = name;
                if (meta && meta.byUser) {
                    // A click beats the structure's default, and retires the
                    // note that explained the default.
                    state.engineChosenByUser = true;
                    if (els.engineNote) {
                        els.engineNote.textContent = "";
                        els.engineNote.hidden = true;
                    }
                    refreshPreflightDebounced();
                }
            },
        });
        // THE DEFAULT IS THE SERVER'S, the tab the markup arrives with
        // selected (`blueprints/spectra.py`: the engine that computes in free
        // space) -- read off the strip, never a second copy here.
        state.engine = state.strip.active();
    }

    /* THE STRUCTURE DECIDES THE DEFAULT.  A structure that repeats or
     * continues along an axis is for the engine that computes in the cell;
     * one computing in free space computes it as an isolated cluster and
     * the cell is not respected -- a note, not a refusal
     * (`engines/vibration.md` § 3.3) -- so a periodic load switches the
     * strip to the engine whose record says it computes in the cell (its
     * tab's `data-free-space`, the record's answer) and says why, unless the person already
     * chose.  The page calls this after every successful load. */
    function structureLoaded() {
        // THE MODEL'S OWN DOOR for the axis kinds (molview.md § 9.3) -- never
        // the wire envelope, whose metadata is nested where no caller should
        // know.
        const d = _viewer && _viewer.data;
        const ak = (d && typeof d.getAxisKind === "function") ? d.getAxisKind() : null;
        const periodic = Array.isArray(ak) && ak.some((k) => k && k !== "isolated");
        const tabs = _engineTabs();
        const inCell = tabs.find((b) => b.dataset.freeSpace === "no");
        if (periodic && inCell && !state.engineChosenByUser
                && _activeEngine() !== inCell.dataset.tab) {
            const free = tabs.filter((b) => b.dataset.freeSpace === "yes")
                             .map((b) => b.textContent.trim()).join(" or ");
            setEngine(inCell.dataset.tab, {
                reason: "This structure repeats or continues along an axis: "
                      + inCell.textContent.trim() + " computes in the cell, "
                      + "the engine for a periodic system."
                      + (free ? "  " + free + " would compute it as an "
                              + "isolated cluster, the cell not respected."
                              : "")
                      + "  Switch back if you meant a cluster.",
            });
            return;
        }
        // An isolated load after a periodic one: the previous reason is not
        // this structure's.
        if (!periodic && els.engineNote && !els.engineNote.hidden) {
            els.engineNote.textContent = "";
            els.engineNote.hidden = true;
        }
        refreshPreflightDebounced();
    }

    /* AN ENGINE'S FORM, AS THE PARTS IT IS DRAWN IN (form-schema.md § 1.3):
     * the settings every engine shares -- the charge and spin, then the
     * rest -- then the engine's own, each {host, schema}.  Everything that
     * reads the form asks here: what it sends, its findings, the chemistry
     * card. */
    function _formParts(engine) {
        return ["state", "common", engine]
            .map((part) => ({ host: els.form[part],
                              schema: state.schemas[part] }))
            .filter((p) => p.host && p.schema);
    }

    /* THE FORMS THE CHEMISTRY CARD ANSWERS FOR (`lib/chemistry.js`): each
     * engine's form as its parts, so the card asks for the charge and spin
     * of exactly what each engine's form says.  The page asks; it never
     * reaches into the containers (overview.md § 1). */
    function stateForms() {
        const out = {};
        for (const engine of ["pyscf", "siesta"]) {
            const parts = _formParts(engine);
            if (parts.length) out[engine] = parts;
        }
        return out;
    }

    /* THE FORMS THE PAGE KEEPS IN ITS BROWSER TAB (`formSchema.keepInTab`):
     * each part as it is drawn -- the charge and spin, the shared settings,
     * each engine's own -- by its name. */
    function keptForms() {
        return ["state", "common", "pyscf", "siesta"].map((part) => ({
            name: part, host: els.form[part], schema: state.schemas[part] }));
    }

    // ----- Helpers: gather form values + xyz -------------------
    /* WHAT AN ENGINE'S FORM HOLDS: its parts read with `collectForm` and
     * joined by name, so the description holds the values it always held
     * (form-schema.md § 1.3).  A value that will not read as its type is
     * refused, naming its field. */
    function collectParams(engine) {
        const fs = (window.molbuilder || {}).formSchema;
        const e = engine || _activeEngine();
        if (!fs) return {};
        const out = {};
        for (const p of _formParts(e)) {
            Object.assign(out, fs.collectForm(p.host, p.schema));
        }
        return out;
    }

    /* THE VIEWER THIS PAGE MOUNTED, handed to us by the page that mounted it
     * (spectra/viewer.js). We do not look one up: there is nothing to look up in,
     * and a viewer belongs to whoever mounted it (molview.md § 5.6). */
    let _viewer = null;
    function useViewer(handle) { _viewer = (handle && handle.ok) ? handle : null; }

    /* THE STRUCTURE THIS TAB WOULD HAND OVER, as the envelope the server's
     * doors read -- ONE READ OF THE VIEWER (molview.md § 9.3): `exportFile()`
     * is the viewer's own producer, and it carries atoms, positions at the
     * displayed frame, labels, regions (frozen atoms), the cell and its axis
     * kinds, and the record of the run it came from.  The preflight, the
     * hand-over and the chemistry card all read it here, so the three cannot
     * be about different structures.  Null with nothing loaded. */
    function structureForRequest() {
        const out = _viewer ? _viewer.data.exportFile() : null;
        return (out && out.structure) ? out.structure : null;
    }

    // ----- Live preflight: gate ① for the vibration kind ---------
    //
    // The SAME verdict prep's settings gate gives later, surfaced
    // while the person is still at the form (Build's pattern,
    // structure-optimization/viewer.js::refreshPreflight): debounced
    // POST /api/build/preflight with calculation="vibration"; the
    // shared findings renderer places each finding on its card and
    // the rest on the summary panel below the form.  No structure
    // loaded -> no call: warnings that haven't been earned yet don't
    // show.
    function _debouncePreflight(fn, wait) {
        let t = null;
        return function () {
            if (t) clearTimeout(t);
            t = setTimeout(fn, wait);
        };
    }

    // The newest check asked: an answer to an older one -- an edit since,
    // or the other engine before a switch -- is not drawn, since the
    // shared part shows whichever engine's findings land last.
    let _preflightSeq = 0;

    async function refreshPreflight() {
        const _structure = structureForRequest();
        if (!_structure) return;
        const engine = _activeEngine();
        let params;
        try { params = collectParams(engine); }
        catch (_) { return; }   // the field's own caption says why
        const mySeq = ++_preflightSeq;
        // THE ONE READER (ui-contract.md § 12).
        const a = await root.molbuilder.server.ask("/api/build/preflight", {
            method: "POST",
            body: {
                structure:   _structure,
                engine:      engine,
                calculation: "vibration",
                params:      params,
                // THE FOLDER A SEND WOULD WRITE INTO (tabs.md § 3).
                dest:        root.molbuilder.taskHandover.where(
                                 root.molbuilder.projects).into || undefined,
            },
        });
        if (mySeq !== _preflightSeq) return;
        /* Drawn when the answer carries findings, a refusal's too: the
         * bad-params refusal says its reason as one.  Any other failure
         * leaves the panel as it was; the settings gate at prep is the
         * canonical refusal anyway. */
        const issues = a.body && a.body.issues;
        if (Array.isArray(issues)) {
            live[engine] = issues;
            showFindings(engine, issues);
        }
    }
    const refreshPreflightDebounced = _debouncePreflight(refreshPreflight, 250);

    // What the live preflight said last, per engine -- the findings a Send
    // adds its own to (`handover-procedure.md` § 2.1).
    const live = { siesta: [], pyscf: [] };

    /* ONE PLACE this tab shows an engine's findings -- the live
     * preflight's and the hand-over's (the cell gate's notices) --
     * through the one renderer (lib/validation-findings.js); `reveal`
     * brings a Send's first error into view. */
    function showFindings(engine, issues, reveal) {
        const vf = (window.molbuilder || {}).validationFindings;
        if (!vf) return;
        /* fieldIds lands each finding beside its own control -- the same
         * map the optimization tab passes, from every part the engine's
         * form is drawn in; without it a finding falls to card-then-
         * residual.  emptyText keeps the panel's no-findings copy alive:
         * the template's static row is destroyed by the first render. */
        const parts = _formParts(engine);
        const ids = window.molbuilder.formSchema.fieldIds(
            parts.map((p) => p.schema));
        // Both engines' own parts stay mounted (one is shown), so the OTHER
        // engine's field rows are cleared before this engine's are drawn.
        for (const e of ["pyscf", "siesta"]) {
            if (e !== engine && els.form[e] && typeof vf.clear === "function") {
                vf.clear({ formScope: els.form[e] });
            }
        }
        vf.render(issues, { panel: els.preflightPanel,
                            formScope: parts.map((p) => p.host),
                            fieldIds: ids,
                            reveal: !!reveal,
                            emptyText: "No findings yet — checks "
                                + "run live as you edit." });
    }

    // ----- Send to Task setup (the hand-over) -------------------
    //
    // This tab
    // DESCRIBES a vibration calculation and hands the description to
    // Task setup -- it renders no deck.  Guards, the call and the
    // notice handling live in lib/task-handover.js, ONE door shared
    // with /structure-optimization; this tab contributes only what it
    // alone knows: its structure door, the engine, the kind, its form.
    async function sendToTaskSetup() {
        const mb = window.molbuilder || {};
        const say = (kind, msg) => setStatus(els.sendStatus, msg, kind);
        if (!mb.taskHandover) {
            say("error", "lib/task-handover.js is not loaded.");
            return;
        }
        /* The structure through the tab's one read of the viewer
         * (`structureForRequest`).  Frozen atoms REACH THE CALCULATION THIS
         * WAY: they ride the structure's own files, not a form field
         * (web/spectra.md § 8). */
        const _structure = structureForRequest();
        /* The engine is THE STRIP'S CHOICE -- the description's engine, the
         * same fact the Structure-optimization tab sends from its own strip
         * -- and the params are that engine's form. */
        const engine = _activeEngine();
        // A VALUE THAT WILL NOT READ AS ITS TYPE is refused here, naming its
        // field -- beside which its caption already says why.
        let params;
        try { params = collectParams(engine); }
        catch (e) {
            say("error", e.message);
            return;
        }
        await mb.taskHandover.send({
            projects:    mb.projects,
            say:         say,
            // The hand-over's findings in this engine's panel, beside the
            // live preflight's, which are still true of the form it sends.
            standing:     live[engine],
            // ...and a refusal's first error brought into view.
            showFindings: (issues) => showFindings(engine, issues, true),
            door:        mb.taskHandover.HANDOVER,
            fields:      { structure: _structure, params: params },
            // WHICH FRAME IS SENT, of a structure with several: the one on
            // screen (`exportFile()`).
            frame:       (_viewer && _viewer.data.frameCount() > 1)
                ? "frame " + (_viewer.data.currentFrame() + 1) + " of "
                  + _viewer.data.frameCount() + ", the one on screen" : null,
            engine:      engine,
            calculation: "vibration",
        });
    }

    // ----- Load by server-side path ----------------------------
    //
    // /api/spectra/load with {path: "<server-side path>"} so the server
    // reads the file directly -- no re-upload after every phase write.
    /** THE one route to `/api/spectra/load` (`results.md` § 4):
     *  `loadByPath` and `watchTick` both come through here.
     *
     *  One door, and the answer comes back WITH the name it was asked for,
     *  so no caller is in a position to write it under another.
     */
    // NOTE: the returned `path` is the REQUESTED one, echoed straight back
    // from the argument.  `/api/spectra/load` does not send a path, and it
    // must not be made to: the route resolves through
    // `_resolve_within_roots` (~ and $VARS expanded, symlinks followed), so
    // a server-echoed path would not equal the string the caller holds and
    // APPLY would drop every payload.  One string feeds both sides.
    async function fetchResults(path, signal, ask, besides) {
        // WHAT THIS LOAD ASKS, remembered as it leaves -- what a restore of
        // the knobs compares against (`_prefsRestore`): the applied
        // choices, or those Update asks with (`onViewUpdate`).  ``besides``
        // rides with this load alone, never remembered: the frame-set
        // dialog's state (web/spectra.md § 4.3).
        ask = ask || _askOf();
        const sent = JSON.stringify(ask);
        _lastAsk = sent;
        // THE ONE READER (ui-contract.md § 12): `answer` is its answer, whole.
        const answer = await root.molbuilder.server.ask("/api/spectra/load", {
            method: "POST",
            // THE TEMPERATURE RIDES WITH THE ASK: each mode comes back with
            // its thermal spread at it (web/spectra.md § 4.1).
            // AND THE BAR'S CHOICES (web/spectra.md § 2.1): a result that
            // cannot answer says why in `infrared_said` or `raman_said` and
            // loads all the same.
            body:   Object.assign({ path: path }, ask, besides || {}),
            signal: signal,
        });
        return { path: path, answer: answer, asked: sent };
    }

    /* WHAT EVERY LOAD ASKS beside the file: the temperature, the infrared,
     * the Raman at a laser and the share the verdicts are taken at
     * (web/spectra.md § 2.1, § 3.2, § 3.3, § 4.1) -- at
     * the choices the bar applied, or at ``choices``, the bar's own, which
     * Update asks with. */
    let _lastAsk = null;
    function _askOf(choices) {
        const c = choices || state.uiPrefs;
        return Object.assign({ temperature_k: state.animTemperature },
                             _infraredAsk(c), _ramanAsk(c), _shareAsk(c));
    }

    /** Load the file ``path`` names -- the file the panel was mounted on,
     *  or a restore asking with its knobs -- and FOLLOW it while
     *  its run, or a weight column's stage's newest run, is live
     *  (web/spectra.md § 3.4, § 7): `_settlePostLoad` starts the poll when
     *  the server says one is queued or running, and `watchTick` stops it
     *  when none is. */
    async function loadByPath(path) {
        path = String(path || "").trim();
        if (!path) return;
        setStatus(els.watchStatus, "Loading " + path + "…", "muted");
        // A file switch or a load -> transition('LOADING') (results.md
        // § 4): aborts loadAbort + watchAbort, clears watchInFlight,
        // stops the watchTimer if running, empties fileState (sets
        // path), and resets viewState -- the same reset for a new file
        // and for this one again, no partial resets.
        transition("LOADING", { path: path });
        state.lifecycle.loadAbort = new AbortController();
        const signal = state.lifecycle.loadAbort.signal;
        const { answer: a, asked } = await fetchResults(path, signal);
        // A cancelled ask: a newer loadByPath() superseded us, or dispose()
        // ran.  Silent -- the newer action owns the status banner now.
        if (a.aborted) return;
        // The file-identity guard (results.md § 4.2), asked of the
        // ANSWER'S OWN IDENTITY.
        // Two questions:
        //   * is this still the file on screen?  A newer LOADING moved
        //     `fileState.path`, and dispose set it to null;
        //   * was this request superseded?  `signal.aborted` says so, and
        //     it is the only thing that can tell two loads of the SAME
        //     file apart, which a path comparison cannot.
        if (signal.aborted) return;
        if (path !== state.fileState.path) return;
        // A REMEMBERED VALUE THE SERVER REFUSES is said, and the file asked
        // again with that value at its default (web/spectra.md § 7).
        if (!a.ok && _askedRefused(a)) return;
        // ...THE VALUES PUT BACK SO END WITH THIS ANSWER: the bar's line
        // keeps naming each, and a later load's refusal starts afresh.
        _putBack = [];
        if (!a.ok) {
            // THE SERVER'S REFUSAL, in its own words (ui-contract.md § 12.1)
            // -- a file gone since the folder was listed among them.
            const msg = a.error;
            setStatus(els.watchStatus, msg, "error");
            transition("ERROR");
            // NOTHING OF THE LAST DRAWING STAYS UNDER THE ERROR: the results
            // it was drawn from are gone with the load (results.md § 4).
            renderResults(null, path);
            renderModeViewer();
            _announceReady({ error: msg });
            return;
        }
        const body = a.body;
        // How the run is doing and where each phase stands, from the
        // answer, before anything is drawn.
        transition("APPLY", { path: path, run: body.run,
                              phases: body.phases });
        renderResults(body.results, path);
        updatePhaseIndicator(body.results);
        // WATCHING while the run is live, else LOADED: a run still going is
        // followed from here (web/spectra.md § 7).
        _settlePostLoad();
        _showRunStatus(body.results);
        _announceReady({});
        _askAgainIfChanged(asked);
        _askTypedTemperature();
    }

    /* THE ONE REMEMBERED CHOICE EACH VALUE A LOAD ASKS IS, by the key the
     * load sends it as (`_askOf`) and the server names a refusal of it by
     * (`ask`): what that refusal puts back (`_askedRefused`).  The light's
     * direction is its select and, for a vector, its three numbers.  The
     * frame-set dialog's state is no remembered choice: it rides with the
     * dialog's own ask alone. */
    const ASK_CHOICES = new Map([
        ["temperature_k",  ["animTemperature"]],
        ["direction",      ["irDirection", "irVector"]],
        ["partition",      ["irPartition"]],
        ["laser_nm",       ["ramanLaserNm"]],
        ["broaden_ev",     ["ramanBroadenEv"]],
        ["activity_share", ["activityShare"]],
    ]);
    /* What the bar's line says of each remembered value put back since the
     * last answer a load laid, in order: two refused in turn, each named. */
    let _putBack = [];

    /* A LOAD REFUSED FOR ONE VALUE IT ASKED (`kind` `ask`, never a file's
     * own fault, `field`), the server naming which (`ask`), WHERE THAT
     * VALUE IS NOT THE DEFAULT -- a remembered choice the server will not
     * read: it alone goes back to the page's default, its own controls
     * with it, every other choice and box kept, the bar's line says it in
     * the server's words -- and each put back before it since the last
     * answer laid -- and the file is asked again (web/spectra.md § 7).
     * ``true`` when it did so. */
    function _askedRefused(a) {
        const body = a.body || {};
        if (body.kind !== "ask" || !PREFS_DEFAULTS) return false;
        const knobs = ASK_CHOICES.get(body.ask) || [];
        if (knobs.every(k => state.uiPrefs[k] === PREFS_DEFAULTS[k]))
            return false;
        knobs.forEach(k => { state[k] = PREFS_DEFAULTS[k]; });
        _putBack.push("a remembered choice was refused: " + a.error
                      + " — it is back at its default");
        _prefsToControls(knobs);
        _barError = _putBack.join(" · ");
        loadByPath(state.fileState.path);
        return true;
    }

    /* AN ANSWER TO AN OLDER ASK -- a load or a tick that left before Update
     * applied a change, or before the temperature changed -- is drawn, then
     * the file is asked again with the choices as they now are, the way a
     * tick asks it (web/spectra.md § 2.1, § 7). */
    function _askAgainIfChanged(asked) {
        if (asked !== JSON.stringify(_askOf())) watchTick();
    }

    /* A TEMPERATURE TYPED WHILE A LOAD WAS ON ITS WAY -- the box holding
     * another than the one the page has -- asked of the server now the
     * file is on screen, through the box's own handler as if typed now: the
     * temperature is the page's only once the server took it, never
     * before (web/spectra.md § 4.1). */
    function _askTypedTemperature() {
        if (!els.animTemperature) return;
        const t = _numberOf(els.animTemperature.value);
        if (t !== null && t !== state.animTemperature) onTemperatureChange();
    }

    /* THE LOAD HAS ENDED -- drawn, or refused with its reason on the status
     * line (the shared inspector door, lib/inspectors/lifecycle.js). */
    function _announceReady(detail) {
        window.molbuilder.inspectorLifecycle.announceReady("spectra", detail);
    }

    /** The status line for a result: finished, or where the run is now --
     *  and "following" only while the poll actually runs, read off the
     *  machine the settle just moved, never re-derived beside it.  By ROLE,
     *  like the rest of the viewer: it names the phases underway the load
     *  serves (`phases`), never a switch only one engine has. */
    function _showRunStatus(results) {
        const run = state.fileState.run;
        if (state.machine === "WATCHING" && run.live) {
            // THE RUN'S OWN COUNT beside it (`runs-of-points.md` § 1.4):
            // the server's words, never counted here.
            setStatus(els.watchStatus, _watchProgressLine(results)
                      + (run.detail ? " — " + run.detail : "")
                      + _followingWords(""), "muted");
            return;
        }
        const [line, kind] = _runOwnLine(results);
        if (state.machine === "WATCHING") {
            // FOLLOWING ANOTHER STAGE'S RUN -- a weight column's
            // (web/spectra.md § 3.4): the shown run's own line kept, the
            // run followed named after it.
            setStatus(els.watchStatus, line.replace(/\.$/, "")
                      + _followingWords(_weightsLive()
                          .map(_weightColumnName).join(", ")),
                      kind);
        } else {
            setStatus(els.watchStatus, line, kind);
        }
    }
    /* " — following <what>, every 2 s.": the follow said, ``what`` the
     * runs followed beside the shown one, blank for the shown run alone. */
    function _followingWords(what) {
        return " — following" + (what ? " " + what : "") + ", every "
            + (WATCH_INTERVAL_MS / 1000) + " s.";
    }
    /* THE SHOWN RUN'S OWN LINE once it is not live: ``[words, kind]`` --
     * the run and where each phase stands as the page holds them
     * (`state.fileState`). */
    function _runOwnLine(results) {
        const run = state.fileState.run;
        if (run.state === "unreadable") {
            // A record that does not read, in its reader's words.
            return ["Run record unreadable — " + run.detail, "error"];
        }
        if (run.state === "failed") {
            // THE RUN STOPPED, in its own words: no phase is underway
            // (engines/vibration.md § 4.9).
            return ["Run stopped — " + run.detail + ".", "error"];
        }
        if (state.fileState.phases.whole) {
            const n = (results.modes || []).length;
            return ["Run complete ✓ — " + n + " mode" + (n === 1 ? "" : "s")
                    + ".", "ok"];
        }
        const line = _watchProgressLine(results);
        return [line ? line + "." : "", "muted"];
    }

    // ----- Live-watch poller (web/spectra.md § 7) ---------------
    //
    // Polls /api/spectra/load { path: <...> } every WATCH_INTERVAL_MS
    // while the run the file belongs to, or a weight column's stage's
    // newest run, is live -- started by `_settlePostLoad` when the
    // server's `run` or a column's `live` says so.  The engine
    // writes <job>.spectra.json atomically at each phase boundary, so each
    // poll gets a parsed SpectraResults and re-renders the UI with
    // whatever phases are populated so far.
    //
    // Stops by itself when none is live any longer (the server's `run`,
    // web/results.md § 4.1; each column's `live`), when the file goes
    // away, or after
    // WATCH_MAX_ERRORS consecutive transient failures -- and with the
    // inspector, when another file is picked or it is disposed.
    function stopWatch(reason) {
        // Stop following -> LOADED (the file is no longer
        // being polled but the loaded snapshot remains visible, and
        // fileState.path is kept so the status names what it was).
        transition("LOADED");
        if (reason) setStatus(els.watchStatus, reason, "muted");
    }

    async function watchTick() {
        if (!state.fileState.path) return;
        // In-flight guard: skip overlap ticks entirely; dispose()
        // aborts via watchAbort.
        if (state.lifecycle.watchInFlight) return;
        state.lifecycle.watchAbort = new AbortController();
        const signal = state.lifecycle.watchAbort.signal;
        state.lifecycle.watchInFlight = true;
        // THE FILE THIS TICK IS FOR, read once and carried.  Reading
        // `state.fileState.path` again after the await would be reading
        // the file the user has since moved to, which is how an answer
        // ends up painted under the wrong name -- and it is what every
        // guard below compares against.
        const myPath = state.fileState.path;
        // A FOLLOW, or a coming back to a file not followed: what a failure
        // stops is said as what it is.
        const following = state.machine === "WATCHING";
        const leftAt = performance.now();
        let a, asked;
        try {
            ({ answer: a, asked } = await fetchResults(myPath, signal));
        } finally {
            state.lifecycle.watchInFlight = false;
        }
        if (a.aborted) return;
        /* NO ANSWER READ -- the server out of reach, or an answer that is not
         * JSON (ui-contract.md § 12: such a failure carries no body): a
         * passing trouble, asked again at the next tick, up to a limit. */
        if (!a.ok && a.body === undefined) {
            if (myPath !== state.fileState.path) return;
            if (!following) {
                setStatus(els.watchStatus, a.error, "error");
                return;
            }
            state.lifecycle.watchErrors++;
            setStatus(els.watchStatus,
                      a.error + " (" + state.lifecycle.watchErrors + "/"
                      + WATCH_MAX_ERRORS + ")", "error");
            if (state.lifecycle.watchErrors >= WATCH_MAX_ERRORS) {
                stopWatch("Stopped after " + WATCH_MAX_ERRORS
                          + " consecutive failures: " + a.error);
            }
            return;
        }
        // TWO guards at resolution, the same pair `loadByPath` uses.
        //
        // `watchInFlight` guards CONCURRENCY -- it stops a second tick
        // starting while one is out.  It cannot say anything about a tick
        // that has already SETTLED:
        //
        //   watching A -> tick resolves, continuation queued
        //   -> a restore's re-ask reloads A (the same file)
        //      -> transition('LOADING') aborts us, stops the timer,
        //         empties results
        //   -> our continuation runs.  myPath === fileState.path, both
        //      "A", so a path check alone lets it through: it repaints
        //      the pre-reload body and _settlePostLoad restarts the
        //      poll timer the reload had just stopped.
        //
        // `signal.aborted` is what closes that, because the transition
        // aborted this request.  The path answers the OTHER question -- a
        // different file, or dispose, which sets it to null.  Both are
        // needed.
        if (signal.aborted) return;
        if (myPath !== state.fileState.path) return;
        if (!a.ok) {
            // The engine replaces the file atomically, so a poll never
            // finds it half-written or briefly missing: an error here --
            // the file gone included -- ends the follow, and says why.
            const words = a.error;
            if (following) stopWatch("Stopped following: " + words);
            else setStatus(els.watchStatus, words, "error");
            return;
        }
        const body = a.body;
        _keepWrittenWeights(body.results, leftAt);
        // How the run is doing and where each phase stands, then whatever
        // phases are populated so far -- the count of passing failures
        // started again by the write; the drawing compared with the run it
        // was made beside.
        const runBefore = state.fileState.run;
        transition("APPLY", { path: myPath, run: body.run,
                              phases: body.phases });
        renderResults(body.results, myPath, runBefore);
        updatePhaseIndicator(body.results);
        // The same settle as a load: the run no longer live -> LOADED (the
        // timer stops), else WATCHING (keeps polling).
        _settlePostLoad();
        _showRunStatus(body.results);
        _askAgainIfChanged(asked);
    }

    /* WHERE THE RUN IS RIGHT NOW, one line: the phases underway as the
     * load serves them (`phases.underway`, engines/vibration.md § 4.9); a
     * live run with none underway, its state -- *Waiting in the queue*,
     * *Still running*; a run not live, no line.  Relaxation runs FIRST: frequencies of an unrelaxed structure
     * would be wrong, so it gates the rest.  The run and the phases as the
     * page holds them (`state.fileState`). */
    function _watchProgressLine(results) {
        const open = state.fileState.phases.underway;
        if (open.includes("relaxation")) {
            const rx = results.relaxation || {};
            const n = (rx.n_steps != null)
                ? " (step " + rx.n_steps + ")" : "";
            return "Relaxing the geometry" + n;
        }
        if (open.includes("frequencies"))
            return "Computing vibrational frequencies (Hessian)";
        // SIESTA's route in the load door's words (`raman_route_words`),
        // recorded once its calls were planned; PySCF records its route
        // only at its end.
        if (open.includes("raman"))
            return _ramanOptical(results)
                ? "Computing Raman (" + results.raman_route_words + ")"
                : "Computing Raman activities (polarizability derivatives)";
        if (open.includes("ir"))
            return "Computing infrared intensities (dipole derivatives)";
        if (open.includes("es")) {
            const haveES = (results.modes || [])
                .filter(m => m.electronic_structure).length;
            const planned = (results.selected_mode_idxs_1based || []).length;
            const planTxt = planned ? (" (" + haveES + " of " + planned + " modes done)")
                                    : "";
            return "Computing per-mode orbital energies (displaced SCFs)" + planTxt;
        }
        const run = state.fileState.run;
        return !run.live ? ""
            : run.state === "queued" ? "Waiting in the queue"
            : "Still running";
    }

    /* THE FIVE DOTS (web/spectra.md § 3.1): each its phase as the load
     * serves it said (`_phase`). */
    function updatePhaseIndicator(results) {
        if (!els.phaseIndicator) return;
        els.phaseIndicator.hidden = false;
        const dots = els.phaseIndicator.querySelectorAll(".spectra-phase-dot");
        dots.forEach(dot => {
            const ph = dot.dataset.phase;   // relaxation|frequencies|raman|ir|es
            // A PHASE THE RUN DID NOT ASK FOR shows no dot (web/spectra.md
            // § 3), by its own record on either engine: `not requested` --
            // a strength switched off, the probe at skip or on SIESTA.
            const has = (ph === "raman" || ph === "ir" || ph === "es")
                ? _asked(results, ph) : true;
            const wrap = dot.closest(".spectra-phase");
            if (wrap) wrap.hidden = !has;
            const v = _phase(ph).said;
            // the state is a phrase (`not requested`); the class is one token
            dot.className = "spectra-phase-dot spectra-phase-" + String(v).replace(/\s+/g, "-");
            dot.title = ph + ": " + v;
        });
    }

    /** Render an answer, TOGETHER WITH THE FILE IT CAME FROM.
     *
     *  `path` is not decoration and is not optional: it is the difference
     *  between "these are the results" and "these are the results FOR THIS
     *  FILE".  Every write below carries it, so a late answer cannot be
     *  painted under a name it does not belong to (`results.md` § 4).
     */
    // Copy the Methods paragraph to the clipboard.  The clipboard API
    // is unavailable on an insecure origin and can be refused by policy,
    // so the failure path selects the text instead of leaving the user
    // with a button that silently does nothing.
    /* The floor is a VIEW control: it redraws and touches nothing else,
     * which is why it can be dragged live.  The number is echoed beside
     * the slider because a bare range input tells the user where the
     * handle is, never what it means. */
    function onDisplayFloor() {
        const pct = Number(els.displayFloor && els.displayFloor.value);
        if (!Number.isFinite(pct)) return;
        if (els.displayFloorOut) {
            els.displayFloorOut.textContent =
                (Math.round(pct * 10) / 10) + "%";
        }
        _withChart((h) => h.setDisplayFloor(pct));
    }

    function copyMethodsText() {
        const text = (els.methodsText && els.methodsText.textContent) || "";
        if (!text) return;
        // A NOTE ABOUT A CLICK, read and gone: it stays long enough to read.
        const NOTE_SHOWN_MS = 4000;
        const note = (msg, kind) => {
            if (!els.methodsNote) return;
            window.molbuilder.status.set(els.methodsNote, msg, kind);
            window.setTimeout(() => {
                if (els.methodsNote) {
                    window.molbuilder.status.set(els.methodsNote, "", null);
                }
            }, NOTE_SHOWN_MS);
        };
        if (navigator.clipboard && window.isSecureContext) {
            navigator.clipboard.writeText(text)
                .then(() => note("copied", "ok"))
                .catch(() => { selectMethodsText(); note("select and copy", "warn"); });
        } else {
            selectMethodsText();
            note("select and copy (clipboard needs a secure origin)", "warn");
        }
    }

    function selectMethodsText() {
        if (!els.methodsText || !window.getSelection) return;
        const range = document.createRange();
        range.selectNodeContents(els.methodsText);
        const sel = window.getSelection();
        sel.removeAllRanges();
        sel.addRange(range);
    }

    /* WHAT THIS FILE'S ROUTE CAN COMPUTE, read BY ROLE (web/spectra.md
     * § 9b.3; engines/vibration.md § 3.1): a channel the route has a switch
     * for sits in the file's own `config`, and a route with no switch for it
     * -- SIESTA for the strengths and the per-mode probe -- computed nothing
     * there and never could.  Asked of the file, never of the engine's name,
     * so the next engine is answered by its own file. */
    function _routeHas(r, item) {
        return !!(r && r.config && (item in r.config));
    }

    /* THE CHART'S MODULE, imported once per mount: its `mount` and its one
     * rule of which picture a list of modes makes (`strengthsKnown`,
     * spectrumchart.md § 6.2). */
    let _chartModule = null;
    function _chartModuleOf() {
        if (!_chartModule) {
            _chartModule = import("/static/lib/spectrumchart/index.js");
        }
        return _chartModule;
    }

    /* A MODE'S INFRARED, ONE ACCESSOR (web/spectra.md § 3.2): the infrared
     * the load door derived from a SIESTA result's free atoms' charges at
     * the direction and partition the bar applied, where it answered one;
     * otherwise the strength the file states (PySCF's).  The page computes
     * neither. */
    function _irModeOf(m, r) {
        const view = r && r.infrared;
        if (!view || !Array.isArray(view.modes)) return null;
        return view.modes.find(x => x.index_1based === m.index_1based) || null;
    }
    function _irOf(m) {
        const r = state.results;
        const v = _irModeOf(m, r);
        if (v) return v.intensity_km_mol;
        return (r && r.infrared) ? null : m.ir_intensity_km_mol;
    }
    function _chargeMovedOf(m) {
        const v = _irModeOf(m, state.results);
        return v ? v.charge_moved_e_per_amu12_ang : null;
    }
    /* A MODE'S INFRARED MARK, as the load door serves it with the mode
     * (`ir_active`, web/spectra.md § 2.1, § 3): the mark shown -- the
     * infrared view's where one is shown, else the mode's own at the share
     * applied, the server's choice of the two, which the rug's class is
     * made of too; true, false, or null where none was given.  The page
     * chooses and judges nothing. */
    function _irActiveOf(m) {
        return typeof m.ir_active === "boolean" ? m.ir_active : null;
    }
    /* A RESULT'S RAMAN IS SIESTA'S OPTICAL CALLS' -- the strength derived at
     * a laser the person names -- by the load door's answer
     * (`raman_optical`, `spectra.raman.has_optical_route`; engines/
     * vibration-siesta-run.md § 8), never the route's word. */
    function _ramanOptical(r) {
        return !!(r && r.raman_optical);
    }
    /* A PHASE AS ITS OWN RECORD STATES IT, the same on both engines
     * (engines/vibration-siesta-run.md § 8) -- whether Raman or the probe was
     * asked, and each phase's dot (web/spectra.md § 3): `not requested` is a
     * run that never asked -- Compute Raman off, PySCF's probe at skip.
     * Whether the INFRARED was asked -- for its column, CSV, sentence and
     * summary -- is the door's one reading (`_irAsked`); its dot shows its
     * phase's record. */
    function _asked(r, phase) {
        const v = r && r["phase_" + phase];
        return !!v && v !== "not requested";
    }
    function _ramanAsked(r) { return _asked(r, "raman"); }
    /* THE PROBE ASKED: its route has one (`_routeHas`) and its phase is not
     * `not requested` -- its columns, and the CSV's, only then
     * (web/spectra.md § 3, § 9b.3). */
    function _probeAsked(r) {
        return _routeHas(r, "es_mode_selection") && _asked(r, "es");
    }
    /* WHETHER THE RUN ASKED FOR ITS INFRARED -- the load door's one reading
     * of the result's own facts (`infrared_asked`,
     * engines/vibration-siesta-run.md § 8): the column, the CSV, the sentence
     * and the summary read it, never `phase_ir`. */
    function _irAsked(r) { return !!(r && r.infrared_asked); }
    /* WHERE A PHASE STANDS, as the load serves it beside the run
     * (`phases.each`, web-api.md § 5a) and the page holds it
     * (`state.fileState.phases`, read where the run is, `_runStands`):
     * `{standing, said, yet}` from the one door
     * (`spectra.results.phases_of`, engines/vibration.md § 4.9), which
     * every reader of the phase underway draws -- the dots, the status
     * line, the summary, the sentence under the mode positions, the
     * infrared line, the probe -- and none works out. */
    function _phase(phase) {
        return state.fileState.phases.each[phase];
    }
    /* HOW THE SHOWN RUN STANDS, where its result is not complete -- the
     * run's state said beside the file, its joiner with it, as the load
     * serves it (`run.completeness`, `run.its_run_words`, web-api.md § 5a)
     * and the page holds it (`state.fileState.run`, read where the phases
     * are, `_phase`); "" for a result complete. */
    function _runStands() {
        const run = state.fileState.run;
        return run.completeness === "complete" ? "" : run.its_run_words;
    }
    /* RAMAN ASKED AND NONE COMPUTED: the phase ended with no route -- a
     * SIESTA run with no mode on, every optical call left out (engines/
     * vibration-raman.md § 3); the Methods paragraph says why.  The load
     * door's answer (`raman_none_computed`, `spectra.raman.none_computed`). */
    function _ramanNoneComputed(r) {
        return !!(r && r.raman_none_computed);
    }
    /* THE RAMAN COLUMN SHOWN, chosen once (web/spectra.md § 3.3): the
     * calculation read across its stages where the load door served it --
     * each mode's row from the stage with the finest cutoff that computed
     * it, in the one-result view's own shape (engines/vibration-raman.md § 4,
     * item 5) -- else the opened run's view; null with neither.  Its modes,
     * its cut and its band are what the cells, the ‡ note, the run summary and
     * the lane read, as the load door's marks and Methods read it. */
    function _ramanColumn(r) {
        return (r && (r.raman_stages || r.raman)) || null;
    }
    /* THE COLUMN'S STEP OR WIDTH, ONE READ (web/spectra.md § 3.3): ``key``
     * -- `step_words`, `broaden_ev`, `broaden_words`, `run_broaden_words` --
     * as the table across the stages serves it where it is shown (`alike`):
     * one value where its stages share it, null where they differ, each
     * stage's then said by name; else the opened run's view's. */
    function _ramanAlike(r, key) {
        if (r && r.raman_stages) return r.raman_stages.alike[key];
        return r && r.raman ? r.raman[key] : null;
    }
    /* A MODE'S RAMAN, ONE ACCESSOR (web/spectra.md § 3.3): the strength at
     * the laser the load door derived from a SIESTA result's optical calls,
     * where it answered one; otherwise the activity the file states
     * (PySCF's).  The page computes neither -- `_irOf`'s pattern. */
    function _ramanModeOf(m, r) {
        const view = _ramanColumn(r);
        if (!view || !Array.isArray(view.modes)) return null;
        return view.modes.find(x => x.index_1based === m.index_1based) || null;
    }
    /* A MODE ACROSS THE STAGES: where its strength is from -- the stage and
     * its cutoff -- and how far it moves with that stage's spectra cut
     * lower, as the load door served them (spectra.raman_stages); null
     * without the table. */
    function _ramanStageOf(m) {
        const table = state.results && state.results.raman_stages;
        if (!table) return null;
        const row = _ramanModeOf(m, state.results);
        if (!row) return null;
        const stageOf = (name) => (table.stages || [])
            .find(s => s.stage === name) || null;
        const stage = stageOf(row.stage);
        const cuts = stage && stage.cuts;
        const key = String(m.index_1based);
        const move = cuts && cuts.moves ? cuts.moves[key] : null;
        // EACH NUMBER IN THE SERVER'S WORDS: the cell's, the hover's.
        return { row, stage, move: move == null ? null : move,
                 moveWords: cuts && cuts.moves_words
                     ? cuts.moves_words[key] || null : null,
                 from: row.stage && stage
                     ? row.stage + " · " + stage.cutoff_words : null,
                 others: (row.others || []).map(o => {
                     const at = stageOf(o.stage);
                     return o.stage + (at && at.cutoff_words
                         ? " at " + at.cutoff_words : "") + ": "
                         + (o.strength_laser_a4_amu_words
                            || o.why || o.state);
                 }),
                 why: cuts && cuts.why ? cuts.why : "" };
    }
    function _ramanOf(m) {
        const r = state.results;
        const v = _ramanModeOf(m, r);
        if (v) return v.strength_laser_a4_amu;
        return (r && r.raman) ? null : m.raman_activity_a4_amu;
    }
    function _ramanStaticOf(m) {
        const v = _ramanModeOf(m, state.results);
        return v ? v.strength_static_a4_amu : null;
    }
    /* A MODE'S RAMAN MARK, as the load door serves it with the mode
     * (`raman_active`, web/spectra.md § 2.1, § 3, § 3.3): the mark shown --
     * the Raman view's where one is shown, null for a mode it judged none
     * (a side not done) or was not computed on, else the mode's own at the
     * share applied (PySCF's; a SIESTA mode's none); true, false, or null.
     * The page chooses and judges nothing. */
    function _ramanActiveOf(m) {
        return typeof m.raman_active === "boolean" ? m.raman_active : null;
    }
    /* A RAMAN NUMBER AS A CELL SHOWS IT -- the cells' and the filter's one
     * reading: a view's strength, at the laser or static, or a PySCF
     * activity, in the words the load door serves beside it (`<key>_words`,
     * the one wording, spectra.activity.words_beside), so a mode its mark
     * calls inactive reads its own number, never rounded away to 0.00
     * (web/spectra.md § 3).  null for no number. */
    function _ramanShown(m, laser = true) {
        const v = _ramanModeOf(m, state.results);
        if (v) return v[laser ? "strength_laser_a4_amu_words"
                              : "strength_static_a4_amu_words"];
        return laser && _ramanOf(m) != null
            ? m.raman_activity_a4_amu_words : null;
    }
    /* AN INFRARED NUMBER AS A CELL SHOWS IT -- the cells' and the filter's
     * one reading, as the Raman's: the view's strength where one is shown,
     * else the file's, in the words the load door serves beside it.  null
     * for no number. */
    function _irShown(m) {
        if (_irOf(m) == null) return null;
        const v = _irModeOf(m, state.results);
        return v ? v.intensity_km_mol_words : m.ir_intensity_km_mol_words;
    }
    /* A MODE'S RAMAN NOT GIVEN: the view's state for it -- a side not
     * ended, failed, not run, not done or left out -- with its reason, or
     * null where the view gave a number or holds no such mode
     * (engines/vibration-raman.md § 2). */
    function _ramanStateOf(m) {
        const v = _ramanModeOf(m, state.results);
        return v && v.state !== "finished" ? v : null;
    }
    /* WHAT A RAMAN VIEW IS, in words (web/spectra.md § 3.3): the light's
     * direction, the laser, the width. */
    function _ramanViewWords(view) {
        return "light along " + view.direction_words
             + ", " + view.laser_nm + " nm, " + view.broaden_words + " eV";
    }
    /* The same, in a CSV column's name -- the width where every stage the
     * column is read from shares it, none where they differ: each row's is
     * then its own, `raman_from_broaden_ev` (web/spectra.md § 3.3). */
    function _ramanCsvWords(view, laser = true, r = state.results) {
        const width = _ramanAlike(r, "broaden_words");
        return ["along", _directionCsv(view)]
            .concat(laser ? [view.laser_nm + "nm"] : [])
            .concat(width != null ? [width + "eV"] : []).join("_");
    }
    /* AN INFRARED VIEW IN A CSV COLUMN'S NAME (web/spectra.md § 3.2): how
     * the light meets it, and the partition where it is the charges'. */
    function _irCsvWords(view) {
        return (view.orientation === "free" ? "averaged"
                : "along_" + _directionCsv(view))
            + (view.partition ? "_" + view.partition : "");
    }
    /* THE LINE ASKING FOR THE LASER, said on the bar's line and in the
     * chart's Raman lane (web/spectra.md § 2.1, § 3.3). */
    const RAMAN_PROMPT =
        "type the laser's wavelength \u2014 the strength depends on it";
    /* WHAT A SIESTA RAMAN SHOWING NO VIEW SAYS, in one wording for the
     * bar's line and the chart's lane: the door's reason where it
     * refused the ask, else the laser asked for; null where a view is
     * shown, or the Raman is not the optical calls'. */
    function _ramanWait(r) {
        if (!_ramanOptical(r) || r.raman) return null;
        return r.raman_said
            ? { words: "not given: " + r.raman_said, kind: "warn" }
            : { words: RAMAN_PROMPT, kind: "muted" };
    }
    /* WHAT EVERY LOAD ASKS OF THE RAMAN (web/spectra.md § 3.3), from the
     * choices ``c``: once a laser is among them, it and the width -- the
     * run's own while no width is; nothing before, since no number is shown
     * until a laser is applied.  Each as typed: the server reads it. */
    function _ramanAsk(c) {
        const nm = _numberOf(c.ramanLaserNm);
        if (nm === null) return {};
        const ask = { laser_nm: nm };
        const w = _numberOf(c.ramanBroadenEv);
        if (w !== null) ask.broaden_ev = w;
        return { raman: ask };
    }
    /* THE SHARE EVERY LOAD ASKS THE VERDICTS AT (web/spectra.md § 2.1),
     * from the choices ``c``: the one typed, or nothing -- the door's
     * default. */
    function _shareAsk(c) {
        const v = _numberOf(c.activityShare);
        return v === null ? {} : { activity_share: v };
    }
    /* WHETHER A MARK IS DRAWN the share decides (web/spectra.md § 2.1): a
     * channel the file states a strength in (`bands`, PySCF's), an
     * infrared view, or SIESTA's optical calls -- the share's box shows
     * there alone. */
    function _servesVerdicts(r) {
        const bands = (r && r.bands) || {};
        return _ramanOptical(r) || !!(r && r.infrared)
            || !!(bands.ir || bands.raman);
    }
    /* WHAT EVERY LOAD ASKS OF THE INFRARED (web/spectra.md § 3.2): the
     * light's direction -- a held engine's dipole change is read along it
     * -- and the partition of the free atoms' charges; the door answers
     * what applies to the result. */
    function _infraredAsk(c) {
        return { infrared: {
            direction: c.irDirection === "vector"
                ? _vectorOf(c.irVector).map(Number) : c.irDirection,
            partition: c.irPartition } };
    }

    /* The one sentence under the mode positions, saying why there are no
     * heights -- which of the four cases it is (web/spectra.md § 2): the
     * route computes no strengths; the run asked for none; they are still
     * being computed -- a phase underway or still to come (`_phase`); the
     * run asked and recorded none. */
    function _noSpectrumSentence(r) {
        const ir = _irAsked(r), raman = _ramanAsked(r);
        // THE RUN ASKED FOR NONE -- its own record, on either engine.
        if (!ir && !raman) {
            return "Each line marks where a mode is -- infrared and Raman "
                 + "intensities were not requested in this run, so there are "
                 + "no heights.  Click a line to pick its mode.";
        }
        // A STRENGTH WAITS FOR YOU: a SIESTA result's, derived when the
        // page asks -- its infrared from the free atoms' charges
        // (web/spectra.md § 3.2), its Raman from the optical calls at the
        // laser you apply (§ 3.3).
        // ...and a result asked for one that carries none, its phase
        // ended: why is the door's, in the bar's place.
        if (_irFromCharges(r) || _ramanOptical(r) || _ramanNoneComputed(r)
            || (ir && r.infrared_absent && !_phase("ir").yet)) {
            const irWords = !ir ? "no infrared was requested in this run"
                : r.infrared_said
                    ? "the infrared asked of the run's charges could not "
                      + "be given (why: in the bar above the chart)"
                : r.infrared_absent
                    ? "the result carries no infrared (why: above the chart)"
                    : "no real mode has an infrared strength";
            // THE BAR'S LINE'S WORDS (`_ramanWait`); a view
            // shown with no number is a run whose modes on have not both
            // sides done -- *yet* only while its Raman is underway or still
            // to come (`_phase`, engines/vibration.md § 4.9).  None
            // computed: no mode was on -- its
            // weights, or a Raman for that kept none
            // (engines/vibration-raman.md § 3).  A Raman the run computes
            // itself (PySCF's sweep) that it does not hold: case 4's words,
            // its log says why (web/spectra.md § 2).
            const ramanWords = !raman ? "no Raman was requested in this run"
                : _ramanNoneComputed(r)
                    ? "no mode was on, so no optical calculation ran (the "
                      + "Methods paragraph says why)"
                : !_ramanOptical(r)
                    ? "the run recorded no Raman (its log says why)"
                : _ramanWait(r)
                    ? _ramanWait(r).words + " (in the bar above the chart)"
                    : "no mode on has both of its sides done"
                      + (_phase("raman").yet ? " yet" : "");
            return "Each line marks where a mode is -- "
                 + irWords + "; " + ramanWords
                 + ".  Click a line to pick its mode.";
        }
        if (["frequencies", "raman", "ir"].some(ph => _phase(ph).yet)) {
            return "The intensities are still being computed; until the "
                 + "first ones land each line marks where a mode is.";
        }
        return "Each line marks where a mode is -- the run asked for "
             + "intensities and recorded none, so there are no heights; its "
             + "log says why.";
    }

    /* The direction's words in a CSV column's name (web/spectra.md § 3.2):
     * the words the view serves (`direction_words`) with every run of
     * characters a column name does not carry -- a space, a comma, a
     * bracket -- one "_": (0.707, 0.707, 0) as 0.707_0.707_0, z as z. */
    function _directionCsv(view) {
        return view.direction_words.replace(/[^0-9A-Za-z.+-]+/g, "_")
            .replace(/^_+|_+$/g, "");
    }
    /* WHAT AN INFRARED VIEW IS, in the run summary's words (web/spectra.md
     * § 3.2): the atoms, the direction, the partition -- the direction and
     * the partition in the words the server serves with the view
     * (`direction_words`, `partition_words`; `spectra.infrared`), one way
     * everywhere: the notes, the summary, the CSV and the Methods. */
    function _irViewWords(view) {
        const how = view.orientation === "free"
            ? "averaged over orientations"
            : "along " + view.direction_words;
        // A stored dipole change is the whole system's, of no partition.
        return _irAtomsWords(view) + ", " + how
             + (view.source === "dipole" ? ""
                : ", " + view.partition_words);
    }
    /* The atoms a view is of, by name -- the free atoms with their count. */
    function _irAtomsWords(view) {
        return view.source === "dipole" ? view.atoms_label
             : view.atoms_label + " (" + view.atoms.length + ")";
    }
    /* THE TABLE'S NOTES (web/spectra.md § 3): a marked column's note --
     * the mark, the column's name, then what the number is, how it was
     * computed and the view it was computed for, in the view's words.
     * Built from nodes, a link among them. */
    function _setNote(el, mark, name, parts) {
        if (!el) return;
        if (!parts) {
            el.replaceChildren();
            el.hidden = true;
            return;
        }
        const head = dom.el("strong", null, name);
        el.replaceChildren(mark + " ", head, ...parts.map(
            p => (typeof p === "string" ? document.createTextNode(p) : p)));
        el.hidden = false;
    }
    /* THE NOTES IN PLAIN WORDS (web/spectra.md § 3.2, § 3.3): what the
     * number is, then how it was made, then what zero means. */
    function _irNote(view) {
        const free = view.orientation === "free";
        const light = free
            ? "infrared light, averaged over all directions, as for a freely "
              + "tumbling molecule"
            : "infrared light polarized along " + view.direction_words;
        const axis = free ? "" : " along " + view.direction_words;
        const unseen = free ? "Zero means light does not see this vibration."
            : "Zero means light along " + view.direction_words
              + " does not see this vibration.";
        // A STORED DIPOLE CHANGE is every atom's, the held ones' included
        // -- a view of one is a held result's (web/spectra.md § 3.2).
        if (view.source === "dipole")
            return [" — how strongly this vibration absorbs " + light
                    + ". It is the square of how much the whole system's "
                    + "dipole" + axis + " changes as the vibration moves it, "
                    + "held atoms included, as PySCF computes it. " + unseen];
        // THE FREE ATOMS ARE THE SYSTEM; the held ones, where there are
        // any, are not counted.
        return [" — how strongly this vibration absorbs " + light + ". It is "
                + "the square of how much the free atoms' ("
                + view.atoms.length + ") dipole" + axis + " changes as the "
                + "vibration moves them, the dipole built from each free "
                + "atom's " + view.partition_words + " charge. "
                + (free ? "" : "Held atoms are not counted. ") + unseen];
    }
    function _chargeNote(view) {
        return [" — how much electric charge the free atoms gain or lose as "
                + "this vibration moves them, per unit of vibration ("
                + view.partition_words + " charges). Positive: "
                + "they lose electrons. Negative: they gain electrons."];
    }
    function _ramanNote(r) {
        // THE STEP, THE WIDTH AND THE CUT ARE THE DOOR'S WORDS, shown as
        // served (web/spectra.md § 3.3) -- the cut the column shown was
        // judged by, each stage's step and width in its own note where the
        // table is served.
        const view = r.raman;
        // THE ONE VALUE WHERE EVERY MERGED STAGE SHARES IT, else each
        // stage's own (web/spectra.md § 3.3's table; the person, 2026-12-20).
        const step = _ramanAlike(r, "step_words");
        const width = _ramanAlike(r, "broaden_words");
        const judged = _ramanColumn(r);
        const cut = judged.cut && judged.cut.words ? judged.cut.words : "";
        // ...THE TAIL ONLY WHERE A CUT WAS DRAWN: with no real strength
        // to judge by there is none, and no mode reads inactive.
        const drawn = judged.cut && judged.cut.cut_a4_amu != null;
        return [" — how strongly this vibration scatters laser light of "
                + view.laser_nm + " nm polarized along " + view.direction_words
                + ". It is the square of how much the structure's "
                + "polarizability along " + view.direction_words + " changes as "
                + "the vibration moves it, from SIESTA's optical calculation "
                + "with the atoms pushed slightly each way — "
                + (step != null ? "by " + step
                   : "each stage by its own step (Raman from, below)")
                + " — the absorption spectrum smoothed by "
                + (width != null ? width + " eV"
                   : "each stage's own width (below)") + "."
                + (cut ? " " + cut.charAt(0).toUpperCase() + cut.slice(1)
                   + (drawn ? " — a mode below the cut reads inactive "
                      + "beside its number." : ".") : "")];
    }
    /* THE RAMAN ACROSS THE STAGES, in words (web/spectra.md § 3.3;
     * engines/vibration-raman.md § 4, item 5): each stage's run -- and its
     * run's state where not complete -- what it computed to, its step and
     * its width -- a refinement's force constants
     * and where they came from, a stage listed apart and why -- a molecule's
     * HOMO-LUMO gap, and what the cuts lower say of each stage, or why they
     * say nothing.  The server's words and numbers, its sentences drawn as the
     * server's (`dom.codeWords`); the page composes the sentence. */
    function _ramanStagesNote(stages) {
        const said = (text) => dom.codeWords(text);
        const parts = [" — each mode's strength at " + stages.laser_nm
            + " nm from the stage with the finest cutoff that computed it, "
            + "the others on hover; the move is an estimate of what that "
            + "stage's cutoff still leaves out, never a bound."];
        for (const s of stages.stages || []) {
            // ITS RUN'S STATE where that run is not complete -- still going,
            // or failed, holding its result -- in the words the server
            // serves by the one wording, its joiner with it
            // (`job.its_run_words`, web/spectra.md § 3.3).
            parts.push(" " + s.stage + " (" + s.run);
            if (s.its_run_words) parts.push(said(s.its_run_words));
            parts.push(""
                + (s.cutoff_words ? ", spectra to " + s.cutoff_words : "")
                + (s.step_words ? ", pushed by " + s.step_words : "")
                + (s.broaden_words ? ", smoothed by " + s.broaden_words
                   + " eV" : "")
                + (s.force_constants_from && s.merged
                   ? ", its force constants from " + s.force_constants_from
                   : "")
                + ")");
            if (s.apart) parts.push(" — ", said(s.apart));
            if (s.said) parts.push(" — ", said(s.said));
            if (s.cuts && s.cuts.gap_words)
                parts.push("; HOMO–LUMO gap " + s.cuts.gap_words);
            if (s.cuts && s.cuts.why) {
                parts.push("; its cuts at " + s.cuts.cuts_words
                           + " say nothing: ", said(s.cuts.why));
            } else if (s.cuts) {
                parts.push("; cut lower at " + s.cuts.cuts_words
                           + ", the largest move each mode makes");
            }
            parts.push(".");
        }
        const waiting = (stages.pending || []).concat(stages.failed || []);
        if (waiting.length) parts.push(" Not shown yet:");
        // EACH IN THE SWEEP'S WORDS, its state said once, as the server
        // serves them (`displacement_sweep.row_words`).
        waiting.forEach((p, k) => parts.push(
            (k ? "; " : " ") + p.stage + ": ", said(p.words)));
        if (waiting.length) parts.push(".");
        // THE TABLE AS A FILE (engines/vibration-raman.md § 3.1, item 7):
        // written at the bar's applied laser, width and share; the line beside
        // the button names the file until the note is drawn again.
        const write = dom.el("button", "raman-stages-write",
                             "Write the table");
        write.type = "button";
        parts.push(" ", write, dom.el("span", "raman-stages-written", ""));
        return parts;
    }
    function _ramanStaticNote(r) {
        const link = dom.node("a", {
            href: "/documents?doc=science/vibrational-optical-response.md",
            target: "_blank", rel: "noopener" }, "the method");
        const width = _ramanAlike(r, "broaden_words");
        return [" — the same, in the limit of zero light frequency, so it "
                + "does not depend on the laser (absorption spectrum smoothed "
                + (width != null ? "by " + width + " eV"
                   : "by each stage's own width, below") + "). When this "
                + "limit is meaningful: ", link, "."];
    }
    /* The notes' block shows while one of its notes does. */
    function _renderNotes() {
        if (!els.modesNotes) return;
        els.modesNotes.hidden = ![...els.modesNotes.children]
            .some(note => !note.hidden);
    }

    /* WHETHER A RESULT'S INFRARED IS ITS CHARGES' -- the free atoms',
     * derived with every load (web/spectra.md § 3.2) -- is the load door's
     * answer (`infrared_source`, `infrared.source_of`), never worked out
     * here. */
    function _irFromCharges(r) {
        return !!(r && r.infrared_source === "charges");
    }
    /* A FREE MOLECULE -- the result holds no atom -- meets the light
     * tumbling: no direction is asked (the door's `infrared_orientation`). */
    function _irFree(results) {
        return !!(results && results.infrared_orientation === "free");
    }

    /* The run summary's infrared line -- module scope, so a change of the
     * infrared view rewrites it without rebuilding the page.  Its route in
     * the load door's words (`ir_route_words`, `spectra.methods`); where
     * its phase stands, as the load serves it (`_phase`). */
    function _irRouteLabel(r) {
        // A SIESTA RESULT'S INFRARED is its free atoms' charges'
        // (web/spectra.md § 3.2, § 9b.3).
        if (_irFromCharges(r) && r.infrared)
            return r.ir_route_words + " — " + _irViewWords(r.infrared);
        if (_irFromCharges(r) && r.infrared_said)
            return r.ir_route_words + " — not given: " + r.infrared_said;
        // A RUN THAT DID NOT ASK -- the door's one reading, either engine.
        if (!_irAsked(r)) return "not requested";
        // A RESULT CARRYING NONE though asked: why is the door's, said once
        // in the bar's place (`infrared_absent`).
        if (r.infrared_absent) {
            return _phase("ir").yet ? "being computed"
                : "none in this result (why: above the chart)";
        }
        // A HELD MOLECULE'S COLUMN is its stored dipole change along the
        // light (web/spectra.md § 3.2): the summary says which view it is.
        const shown = (r.infrared && r.infrared.source === "dipole")
            ? "; shown " + _irViewWords(r.infrared) + ", atoms held" : "";
        return r.ir_route_words + shown;
    }

    /* The run summary's Raman line by ROUTE, like the infrared line --
     * module scope, so a change of the Raman view rewrites it without
     * rebuilding the page; its route in the load door's words
     * (`raman_route_words`).  A phase flag says a step finished, not whether
     * it computed anything; where its phase stands and how the run stands
     * are the load's, as the page holds them (`_phase`, `_runStands`,
     * web/spectra.md § 3.3). */
    function _ramanRouteLabel(r) {
        // SIESTA'S OPTICAL CALLS (web/spectra.md § 3.3): the route, the
        // step, and the view at the laser and width asked with the cut the
        // column shown was judged by, as the ‡ note's -- or why none.
        if (_ramanOptical(r)) {
            const v = r.raman;
            const judged = _ramanColumn(r);
            // THE STEP, in its one wording as the load door serves it, a
            // view shown or not (`raman_step_words`) -- the table's where
            // its stages share one, each stage's own where they differ.
            const step = r.raman_stages ? _ramanAlike(r, "step_words")
                                        : r.raman_step_words;
            const head = r.raman_route_words
                + (step != null ? ", pushed by " + step
                   : ", each stage pushed by its own step");
            const width = _ramanAlike(r, "broaden_words");
            // HOW THE RUN STANDS where it is not complete -- its state as
            // the load serves it, never the result's phase word.
            if (v) return head + "; at " + v.laser_nm + " nm, "
                + (width != null
                   ? "broadened to " + width + " eV (the run's "
                     + _ramanAlike(r, "run_broaden_words") + " eV)"
                   : "each stage broadened to its own width")
                + (judged.cut.words ? "; " + judged.cut.words : "")
                + _runStands();
            return head + " \u2014 " + _ramanWait(r).words + _runStands();
        }
        // A RUN THAT DID NOT ASK, by its own record, on either engine.
        if (!_ramanAsked(r)) return "not requested";
        // A SWEEP NOT HELD YET has no route: the phase as the page says it
        // -- underway while its run runs.
        const raman = _phase("raman");
        return raman.standing === "held" ? r.raman_route_words : raman.said;
    }
    /* THE INFRARED'S COLUMNS (web/spectra.md § 3.2): titled short, the
     * view in their notes under the table; and, for a result that carries
     * no infrared, the door's reason in the bar's place. */
    function _renderInfraredColumns(results) {
        const charges = !!(results && results.infrared_source === "charges");
        if (els.irExplain) els.irExplain.hidden = !charges;
        // WHY A RESULT CARRIES NO INFRARED is the door's sentence
        // (`spectra.infrared.infrared_absent`), shown where it says one.
        const absent = (results && results.infrared_absent) || "";
        if (els.irAbsent) {
            els.irAbsent.replaceChildren(dom.codeWords(absent));
            els.irAbsent.hidden = !absent;
        }
        // A COLUMN NAMED SHORT, ITS VIEW IN ITS NOTE (web/spectra.md § 3).
        const view = results && results.infrared;
        const moved = !!(view && view.source === "charges");
        _nameColumn(els.irColHead, view ? "IR* (km/mol)" : "IR (km/mol)");
        _nameColumn(els.chargeColHead, moved
            ? "Charge moved† (e/(amu½·Å))" : "Charge moved (e/(amu½·Å))");
        _setNote(els.noteIr, "*", "IR", view ? _irNote(view) : null);
        _setNote(els.noteCharge, "†", "Charge moved",
                 moved ? _chargeNote(view) : null);
        _renderNotes();
    }

    /* A COLUMN'S NAME is its sort button's words (ui-contract.md § 4.1):
     * written on the button, so the header keeps its keyboard path. */
    function _nameColumn(th, words) {
        if (th) th.querySelector(".modes-sort").textContent = words;
    }

    /* THE RAMAN'S COLUMNS (web/spectra.md § 3.3): the static strength
     * beside the laser's where a view answered one, each titled by what it
     * is, the view in its note. */
    function _renderRamanColumns(results) {
        const optical = _ramanOptical(results);
        const view = results && results.raman;
        const stages = results && results.raman_stages;
        if (els.modesTable) {
            els.modesTable.classList.toggle("route-no-raman-static", !view);
            // THE STAGES' COLUMNS where the load door served the Raman
            // across them (web/spectra.md § 3.3).
            els.modesTable.classList.toggle("route-no-raman-stages",
                                            !stages);
        }
        // THE QUANTITY NAMED AS WHAT IT IS: SIESTA's strength at a laser,
        // PySCF's tumbling-molecule activity -- never one name for both.
        _nameColumn(els.ramanColHead, view
            ? "Raman strength‡ (Å⁴/amu)"
            : optical ? "Raman strength (Å⁴/amu)" : "Raman activity (Å⁴/amu)");
        _nameColumn(els.ramanStaticColHead, view
            ? "Raman strength, static§ (Å⁴/amu)"
            : "Raman strength, static (Å⁴/amu)");
        _setNote(els.noteRaman, "‡", "Raman strength",
                 view ? _ramanNote(results) : null);
        _setNote(els.noteRamanStatic, "§", "Raman strength, static",
                 view ? _ramanStaticNote(results) : null);
        _setNote(els.noteRamanStages, "", "Raman from",
                 stages ? _ramanStagesNote(stages) : null);
        _renderNotes();
    }

    /* THE BAR ABOVE THE CHART (web/spectra.md § 2.1): each choice shown
     * where the result has it -- the light's direction where the infrared
     * has one to ask (a held result's charges or stored dipole change), the
     * partition where it is the charges', the laser and the width where the
     * Raman is SIESTA's optical calls, the share where the door serves a
     * verdict -- Update enabled while the bar
     * differs from the choices applied, and one line saying what waits and
     * what the door said. */
    let _barError = null;
    function _renderBar(results) {
        const source = results && results.infrared_source;
        const charges = source === "charges";
        const free = _irFree(results);
        const direction = (charges || source === "dipole") && !free;
        const optical = !!results && _ramanOptical(results);
        const verdicts = !!results && _servesVerdicts(results);
        // ...SHOWN TOO WHILE ITS LINE HAS WORDS TO SAY: a refused write, or
        // weights that could not be composed (web/spectra.md § 3.4).
        if (els.viewBar) els.viewBar.hidden = !(direction || charges || optical
                                                || verdicts || _barError
                                                || (results && results
                                                    .raman_weights_said));
        if (els.irDirectionRow) els.irDirectionRow.hidden = !direction;
        if (els.irVector) els.irVector.hidden = !direction
            || !els.irDirection || els.irDirection.value !== "vector";
        if (els.irPartitionRow) els.irPartitionRow.hidden = !charges;
        if (els.ramanControls) els.ramanControls.hidden = !optical;
        if (els.activityShareRow) els.activityShareRow.hidden = !verdicts;
        // THE DOOR'S DEFAULT, served with the page's constants, in the empty
        // box's place -- never a number of the page's.
        if (els.activityShare) els.activityShare.placeholder =
            K.default_activity_share != null
                ? String(K.default_activity_share) : "";
        const changed = _barChanged();
        if (els.viewUpdate) els.viewUpdate.disabled = !changed;
        if (!els.viewStatus) return;
        // A REFUSED OR FAILED UPDATE is said first, the rest of the line
        // after it -- the bar still reads *changed* (web/spectra.md § 2.1).
        const parts = _barError ? [_barError] : [];
        let kind = _barError ? "warn" : "muted";
        if (changed) parts.push("changed — Update to show it");
        if (results && results.infrared_said) {
            parts.push("Infrared not given: " + results.infrared_said);
            kind = "warn";
        }
        if (optical) {
            const wait = _ramanWait(results);
            const own = _ramanAlike(results, "run_broaden_words");
            parts.push("Raman: " + (wait ? wait.words
                : own != null ? "the run's own broadening: " + own + " eV"
                : "each stage's own broadening, below"));
            if (wait && wait.kind === "warn") kind = "warn";
        }
        if (results && results.raman_stages_said) {
            parts.push("Raman across the stages not given: "
                       + results.raman_stages_said);
            kind = "warn";
        }
        if (results && results.raman_weights_said) {
            parts.push("Weights not given: " + results.raman_weights_said);
            kind = "warn";
        }
        setStatus(els.viewStatus, parts.join(" · "), kind);
    }

    /* THE BAR'S CHOICES AS TYPED, in the applied choices' shape -- what
     * Update sends, the server judging each (web/spectra.md § 2.1) -- or
     * ``error`` where a box holds what the browser could not read as a
     * number at all (its `badInput`: the box reads "" though it was not
     * left empty), which no ask could carry. */
    function _barChoices() {
        const value = (el, dflt) => (el ? el.value.trim() : dflt);
        const unread = el => !!(el && el.validity && el.validity.badInput);
        // The bar's knobs, read off their controls in the one table; the
        // vector's three boxes are read below.
        const c = { irVector: state.irVector };
        PREF_CONTROLS.forEach(function ([ctl, knob, , onChange]) {
            if (onChange === onBarInput && knob) c[knob] = value(els[ctl], state[knob]);
        });
        const boxes = [els.irVecX, els.irVecY, els.irVecZ, els.ramanLaser,
                       els.ramanBroaden, els.activityShare];
        if (boxes.some(unread))
            return { error: "a box holds what the browser cannot read as a "
                            + "number" };
        if (c.irDirection === "vector") {
            c.irVector = [els.irVecX, els.irVecY, els.irVecZ]
                .map(el => (el ? el.value.trim() : "")).join(" ");
        }
        return c;
    }

    /* THE BAR DIFFERS FROM THE CHOICES APPLIED -- a box it cannot read
     * included, so Update says why. */
    function _barChanged() {
        const c = _barChoices();
        if (c.error) return true;
        return Object.keys(c).some(k => c[k] !== state.uiPrefs[k]
            && !(k === "irVector" && c.irDirection !== "vector"));
    }

    function onBarInput() {
        _barError = null;
        _renderBar(state.fileState.results);
    }

    /* UPDATE (web/spectra.md § 2.1): the load door asked with the bar's
     * choices under the page busy fence, its Cancel aborting the ask.  The
     * choices are committed when the answer lands, and what it says of the
     * infrared and the Raman replaces what the page holds -- the file has
     * not changed, so the chart, the table, the notes, the summary and the
     * Methods paragraph are drawn again and nothing else.  A watch tick
     * that brought new results meanwhile asked with the choices then
     * applied; the next one asks with these. */
    async function onViewUpdate() {
        const choices = _barChoices();
        if (choices.error) {
            _barError = choices.error;
            _renderBar(state.fileState.results);
            return;
        }
        const path = state.fileState.path;
        if (!path || !state.fileState.results) return;
        _barError = null;
        _abortViews();
        const asked = new AbortController();
        state.lifecycle.viewsAbort = asked;
        const ask = async () => {
            const a = (await fetchResults(path, asked.signal,
                                          _askOf(choices))).answer;
            const held = state.fileState.results;
            if (a.aborted || asked.signal.aborted
                || path !== state.fileState.path || !held) return;
            // A REFUSAL OF THE ASK, in the server's words (web/spectra.md
            // § 2.1): the bar still reads *changed*.
            if (!a.ok) {
                _barError = a.error;
                _renderBar(held);
                return;
            }
            const body = a.body;
            Object.keys(choices).forEach(k => { state[k] = choices[k]; });
            /* THE VIEWS THE ANSWER CARRIES, laid on the results on screen --
             * the file has not changed (results.md § 4.2 names these
             * writes beside `transition`). */
            held.infrared = body.results.infrared || null;
            held.infrared_said = body.results.infrared_said || null;
            held.raman = body.results.raman || null;
            held.raman_said = body.results.raman_said || null;
            held.raman_stages = body.results.raman_stages || null;
            held.raman_stages_said = body.results.raman_stages_said || null;
            held.raman_weights = body.results.raman_weights || null;
            held.raman_weights_said = body.results.raman_weights_said || null;
            // EACH MODE'S MARKS AND CLASS AS SHOWN, the door's -- the rug's
            // colours -- and the share said back (web/spectra.md § 2.1).
            held.activity_share = body.results.activity_share;
            const served = new Map((body.results.modes || [])
                .map(m => [m.index_1based, m]));
            (held.modes || []).forEach((m) => {
                const got = served.get(m.index_1based);
                if (!got) return;
                m.ir_active = got.ir_active;
                m.raman_active = got.raman_active;
                m.activity_class = got.activity_class;
            });
            held.methods_text = body.results.methods_text || held.methods_text;
            _renderInfraredColumns(held);
            _renderRamanColumns(held);
            _renderBar(held);
            _renderStrengths(held);
            _renderMethods(held);
            // A COLUMN'S STAGE LIVE STARTS THE FOLLOW (§ 3.4, *The
            // follow*).
            if (state.machine === "LOADED") _settlePostLoad();
            _showRunStatus(held);
        };
        try {
            await root.molbuilder.pageBusy.run("Updating the spectrum…",
                                               [() => asked.abort()], ask);
        } finally {
            if (state.lifecycle.viewsAbort === asked)
                state.lifecycle.viewsAbort = null;
        }
    }

    function _abortViews() {
        if (state.lifecycle.viewsAbort) {
            try { state.lifecycle.viewsAbort.abort(); } catch (_) {}
            state.lifecycle.viewsAbort = null;
        }
    }

    /* THE METHODS PARAGRAPH, as the door composed it -- the infrared view's
     * sentence in it where one is shown (web/spectra.md § 9b.3). */
    function _renderMethods(results) {
        if (!els.methodsBlock) return;
        const md = (results.methods_text || "").trim();
        els.methodsBlock.hidden = !md;
        if (md && els.methodsText) els.methodsText.textContent = md;
    }

    /* THE SPECTRUM'S HEADING, ITS CONTROLS AND THE SENTENCE IN THEIR PLACE
     * (web/spectra.md § 2): a spectrum where a strength was computed, the
     * mode positions where none was, and one sentence saying which case --
     * the picture named by the chart's own rule on the modes this viewer
     * hands it (`strengthsKnown`, spectrumchart.md § 6.2), so the heading
     * and the controls always name the picture the chart draws. */
    function _renderHeading(results) {
        _chartModuleOf().then(({ strengthsKnown }) => {
            // A NEWER ANSWER DRAWS ITS OWN HEADING.
            if (results !== state.results) return;
            _headingFor(results, strengthsKnown(
                _chartModes(results.modes),
                CHART_CHANNELS.map((c) => c.key)));
        // A CHART MODULE THAT DID NOT LOAD is said once, in the chart's own
        // box (`renderSpectrumChart`); the heading has no picture to name.
        }).catch(() => {});
    }
    function _headingFor(results, drawn) {
        if (els.spectrumHeading) {
            els.spectrumHeading.textContent = drawn ? "Spectrum" : "Mode positions";
        }
        if (els.spectrumControls) els.spectrumControls.hidden = !drawn;
        if (els.spectrumAbsent) {
            els.spectrumAbsent.hidden = drawn;
            // THE SENTENCE CARRIES THE SERVER'S WORDS (the bar's), drawn as
            // the server's (ui-contract.md § 12.1).
            els.spectrumAbsent.replaceChildren(
                dom.codeWords(drawn ? "" : _noSpectrumSentence(results)));
        }
    }

    /* WHAT A CHANGE OF THE INFRARED OR THE RAMAN VIEW REDRAWS: the heading
     * and its sentence, the chart, the table and the summary's two lines --
     * the same lines `renderResults` draws them with. */
    function _renderStrengths(results) {
        _renderHeading(results);
        if ((results.modes || []).length) renderSpectrumChart(results.modes);
        renderModesTable();
        // THE SUMMARY'S INFRARED AND RAMAN LINES say what the views now are.
        if (els.resultsMeta) {
            for (const [key, , words] of VIEW_LINES) {
                const dd = els.resultsMeta.querySelector(
                    'dd[data-view="' + key + '"]');
                if (dd) dd.replaceChildren(dom.codeWords(words(results)));
            }
        }
    }
    /* THE RUN SUMMARY'S LINES A VIEW CHANGES -- each keyed, so a change of
     * view rewrites its line, never found by its label; the Raman's with
     * the run's state the load served beside the file. */
    const VIEW_LINES = [
        ["ir",    "IR intensities", r => _irRouteLabel(r)],
        ["raman", "Raman", r => _ramanRouteLabel(r)]];

    /* THE RESULTS DRAWN, beside how the run the file belongs to is doing
     * and where each phase stands (`state.fileState.run`, `.phases`, the
     * load's answer, web/spectra.md § 7), which the summary's lines and the
     * sentence under the mode positions read too -- ``runBefore`` the run
     * the drawing on screen was made beside, a poll's (`watchTick`). */
    function renderResults(results, path, runBefore) {
        if (results && results.constants) Object.assign(K, results.constants);
        if (!results) {
            els.resultsSummary.hidden = true;
            // fileState writes go through transition('APPLY');
            // selectedMode is viewState, written directly.
            transition("APPLY", { path: path, results: null });
            state.selectedMode = null;
            return;
        }
        // Live-watch same-content guard.
        // ``watchTick`` polls /api/spectra/load every WATCH_INTERVAL_MS
        // and most ticks return identical results (Hessian phase still
        // running, ES phase still cooking), and redrawing the chart, the
        // table and the figures for an answer that changed nothing would be
        // work with nothing to show.  Fingerprint on the fields that drive what's
        // rendered: atom count, mode count + per-mode ES presence,
        // phase markers, and currently-selected mode.  Same fingerprint
        // = nothing to redraw, bail.
        const prev = state.results;
        const newFp = _resultsFingerprint(results, state.selectedMode,
                                          state.fileState.run);
        const prevFp = prev ? _resultsFingerprint(prev, state.selectedMode,
                                                  runBefore) : null;
        if (prevFp !== null && prevFp === newFp) {
            // Keep state.results pointing at the freshest object so any
            // downstream reads see the latest references (runtime_info
            // etc. can update even when the fingerprint is stable).
            transition("APPLY", { path: path, results: results });
            return;
        }
        transition("APPLY", { path: path, results: results });
        els.resultsSummary.hidden = false;

        // Top-of-summary meta dictionary.  ``runtime_info`` carries the
        // actual CPU/GPU resources the run consumed -- so a user who saw
        // load=40 on a 20-core host can confirm here "yes, the script used
        // 20 PySCF threads with BLAS=1, no oversubscription."  Missing
        // keys render as "—": a SIESTA result states none.
        const rt   = results.runtime_info || {};
        const cpu  = (rt.n_threads_pyscf != null)
            ? `${rt.n_threads_pyscf} PySCF (BLAS=${rt.n_threads_blas ?? "?"}, `
              + `physical=${rt.physical_cores ?? "?"}, logical=${rt.logical_cores ?? "?"})`
            : "—";
        const gpu  = (rt.gpu_used === true)
            ? `ON — ${rt.gpu_name || "?"}`
              + (rt.gpu_compute_capability ? ` (CC ${rt.gpu_compute_capability})` : "")
              + (rt.cuda_version            ? ` · CUDA ${rt.cuda_version}` : "")
            : (rt.gpu_requested === true
                ? `OFF — ${rt.gpu_name || "GPU requested but fell back to CPU"}`
                : (rt.gpu_used === false ? "OFF" : "—"));
        // PRESENT WHAT THE RUN ACTUALLY DID, never what the config asked
        // for.  The two dmu/dR routes cost wildly different amounts --
        // analytic rides on the Hessian's own CPHF solve, the sweep
        // spends 6N extra SCFs -- so a reader comparing two runs needs
        // to see which one they got.
        /* What the harmonic analysis took out before diagonalising, and
         * over which atoms the Hessian ran, said beside the result and not
         * only in the file (web/spectra.md § 8). */
        function _removedMotionsLabel(r) {
            const rm = r.removed_motions || {};
            if (rm.count == null) return "not recorded";
            const nFree = (r.free_atom_idxs || []).length;
            const modes = (r.modes || []).length;
            return rm.count + " (" + (3 * nFree) + " coordinates of the free atoms \u2192 "
                 + modes + (modes === 1 ? " vibration)" : " vibrations)");
        }
        function _hessianScopeLabel(r) {
            if (!r.hessian_scope) return "not recorded";
            const n = r.n_atoms_in_hessian, N = r.n_atoms_total;
            return r.hessian_scope === "free"
                ? "the free atoms only (" + n + " of " + N + ")"
                : "every atom (" + N + ")";
        }
        /* The per-mode orbital energies by the same rule as the two
         * strengths: a route with no switch for the probe computed nothing
         * there, and names nothing it could not have asked for. */
        function _esRouteLabel(r) {
            if (!_routeHas(r, "es_mode_selection")) {
                return "not computed on this route (its electronic response "
                     + "along a mode, the projected DOS)";
            }
            if (r.config.es_mode_selection === "skip") return "not requested";
            return _phase("es").said;
        }
        const meta = [
            // THE ENGINE AS THE ENGINE TABLE NAMES IT (served with the
            // page's constants); a result of an engine the table does not
            // hold says the file's own word.
            ["Engine",            ((K.engine_words || {})[results.engine]
                                   || results.engine)
                                  + " " + (results.engine_version || "?")],
            ["Atoms (total)",     results.n_atoms_total],
            // THE HELD ATOMS AS THE READER READ THEM, served with the load
            // (`frozen_atom_idxs`, engines/vibration.md § 6.10), and each
            // held label's share, in the server's words (`held_said`, § 2.3a).
            ["Free / frozen",     (results.free_atom_idxs || []).length
                                    + " / "
                                    + (results.frozen_atom_idxs || []).length
                                    + (results.held_said
                                       ? " (" + results.held_said + ")" : "")],
            // ABSENT IS NOT ZERO (engines/vibration.md § 6.5): a SIESTA
            // file carries no reference energy, and Number(null) is 0.
            ["Equilibrium E (Eh)", (results.equilibrium
                                    && results.equilibrium.scf_energy_eh != null)
                                    ? Number(results.equilibrium.scf_energy_eh).toFixed(8)
                                    : "\u2014"],
            ["Hessian over",       _hessianScopeLabel(results)],
            ["Whole-body motions removed", _removedMotionsLabel(results)],
            ["CPU / threads",      cpu],
            ["GPU",                gpu],
            ["Relaxation",                _relaxSummary(results)],
            ["Frequencies (Hessian)", _phase("frequencies").said],
            ...VIEW_LINES.map(([key, label, words]) =>
                [label, words(results), key]),
            ["Per-mode orbital energies",  _esRouteLabel(results)],
        ];
        // The Methods paragraph is composed during the run and grows as
        // phases complete, so it is rendered from whatever is present
        // rather than gated on the run being finished.  Empty means the
        // composer has not written anything yet -- show nothing, never
        // an empty box that reads like a missing result.
        _renderMethods(results);

        // Built, not written: the values are the results file's own strings
        // (engine, version, host) and the server's sentences -- the held
        // labels' shares, the relaxation's record, a view not given --
        // drawn as the server's (ui-contract.md § 12.1).
        els.resultsMeta.replaceChildren(...meta.flatMap(([k, v, view]) => {
            const dd = dom.wordsEl("dd", null, String(v));
            if (view) dd.dataset.view = view;
            return [dom.el("dt", null, String(k)), dd];
        }));

        // Table columns follow the file's ROUTE, never its data
        // (web/spectra.md § 9b.3): a column the route can compute stays
        // up with its cells empty until they land, so a run whose
        // per-mode orbitals are still cooking does not lose and regain
        // its headers; a column the route has no switch for
        // -- SIESTA's -- is not shown at all (the class toggles below).
        const anyES = (results.modes || []).some(m => !!m.electronic_structure);

        // Auto-select a mode (`_pickDefaultMode`): of the probed modes,
        // the one with the strongest Raman number, so the Electronic
        // structure tab comes up populated; with none probed, the real
        // mode with the strongest Raman number, else the first real
        // mode, else the first.
        //
        // The user's existing selection is preserved if it is still
        // valid: a live-watch tick must not reset a pick to the
        // auto-default.  Only auto-pick when the prior selection is
        // null OR no longer exists in the current modes list.
        let autoPicked = false;
        if (results.modes && results.modes.length) {
            const prior = state.selectedMode;
            const priorStillValid = (prior != null) && results.modes.some(
                m => m.index_1based === prior);
            if (!priorStillValid) {
                state.selectedMode = _pickDefaultMode(results.modes, anyES);
                autoPicked = true;
            }
        } else {
            state.selectedMode = null;
        }

        // A SPECTRUM WHERE A STRENGTH WAS COMPUTED, THE MODE POSITIONS WHERE
        // NONE WAS -- one line at each mode, picked like a stick, with no
        // width or floor control since there is no height for either to act
        // on -- and the columns only for what the route computes
        // (web/spectra.md § 2, § 9b.3; spectrumchart.md § 6.2).
        const haveModes = (results.modes || []).length > 0;
        if (els.spectrumSection) els.spectrumSection.hidden = !haveModes;
        _renderHeading(results);
        _renderInfraredColumns(results);
        _renderRamanColumns(results);
        _renderBar(results);
        if (els.modesTable) {
            // A COLUMN FOR EACH STRENGTH THE RUN ASKED FOR (web/spectra.md
            // § 9b.3), on either engine -- not one asked and none computed.
            els.modesTable.classList.toggle("route-no-raman",
                !_ramanAsked(results) || _ramanNoneComputed(results));
            els.modesTable.classList.toggle("route-no-ir",
                                            !_irAsked(results));
            els.modesTable.classList.toggle("route-no-charge",
                                            !_irFromCharges(results));
            // THE PROBE'S COLUMNS WHERE ITS ROUTE HAS ONE AND THE RUN ASKED
            // IT (§ 9b.3): not on SIESTA, not at Mode selection `skip`.
            els.modesTable.classList.toggle("route-no-es",
                                            !_probeAsked(results));
        }
        if (haveModes) renderSpectrumChart(results.modes || []);
        renderModesTable(autoPicked);
        renderESPanel();
        renderThermoPanel(results);
        renderModeViewer();
    }

    function _relaxSummary(results) {
        // The relaxation phase (engines/vibration.md § 4.3, § 5.5): what
        // the deck or the read-back recorded, in one line.
        const rx = results.relaxation || {};
        // THE JUDGED FORCE FIRST, whichever route measured it (vibration.md
        // § 4.3 for PySCF, § 5.5 for SIESTA), on every path that carries
        // it.  The key says its unit.
        let force = "";
        if (rx.max_force_eh_bohr != null) {
            force = " \u2014 max |F| on the free atoms "
                  + Number(rx.max_force_eh_bohr).toExponential(1) + " Eh/Bohr"
                  + (rx.converged === true ? " (within the criterion)"
                     : rx.converged === false ? " \u26a0 above the criterion"
                     : "");
        }
        if (!rx.enabled) {
            // Nothing ran: the person's assertion (either route), or the
            // force-constant route that relaxes nothing and says so in its
            // warning.
            if (rx.already_relaxed) {
                return "Structure is already relaxed"
                     + (rx.warning ? " \u2014 " + rx.warning : "") + force;
            }
            return (rx.warning ? "none \u2014 " + rx.warning
                               : _phase("relaxation").said) + force;
        }
        let out = _phase("relaxation").said;
        // THE RECORD'S OWN WORDS where the result carries its `relax`
        // call's record (SIESTA): the run it ran in named, so a relaxation
        // taken over names the run it came from (web/spectra.md, the run
        // summary; model/parse.md § 5b.1) -- else its steps.
        const said = rx.record && rx.record.said;
        if (said) {
            out += " \u2014 " + said;
        } else if (rx.n_steps != null) {
            out += " \u2014 " + rx.n_steps
                + (rx.n_steps === 1 ? " step" : " steps");
        }
        out += force;
        // A WARNING ONLY WHERE DUE: a relaxation within its criterion has
        // its force said once, above.
        if (rx.warning && rx.converged !== true) out += " \u26a0 " + rx.warning;
        return out;
    }

    function _resultsFingerprint(results, selectedMode, run) {
        // Compact key over the fields renderResults branches on -- how the
        // run stands among them, as said beside the file
        // (``run.its_run_words``: a run going its state, one ended its
        // detail too): the phase underway and the Raman line are its.  Any
        // change here means "user-visible viewer state needs to update".
        // Stable string makes equality cheap — bail without rerendering
        // when the live-watch poll returned an unchanged snapshot.
        //
        // Includes per-mode Raman + IR activity values and frequencies:
        // activities populate mid-phase (same mode count, phase still
        // "running", no ES flip), and the bar heights ARE what the user
        // is watching.
        //
        // ``_actSum`` is a folded checksum (sum of activity values
        // truncated to 3 decimals).  Sum is order-stable because we
        // walk modes[] in index order, and 3-decimal precision keeps
        // the string short while catching real activity changes.
        const modes = results.modes || [];
        const esBits = modes.map(m => m.electronic_structure ? "1" : "0").join("");
        function _actSum(field) {
            let s = 0;
            for (const m of modes) {
                const v = m[field];
                if (v != null && Number.isFinite(v)) s += v;
            }
            return s.toFixed(3);
        }
        function _freqSum() {
            let s = 0;
            for (const m of modes) {
                const v = m.frequency_cm1;
                if (v != null && Number.isFinite(v)) s += v;
            }
            return s.toFixed(2);
        }
        return [
            results.n_atoms_total,
            modes.length,
            esBits,
            _freqSum(),
            _actSum("raman_activity_a4_amu"),
            // WHAT WAS ASKED OF THE OPTICAL CALLS, and the door's answer
            // (web/spectra.md § 3.3).
            results.raman
                ? _ramanViewWords(results.raman) + "/" + results.raman.modes
                    .map(m => m.state + ":" + m.strength_laser_a4_amu
                         + ":" + m.strength_static_a4_amu)
                    .join(",")
                : "",
            results.raman_said || "",
            // ...AND THE TABLE ACROSS THE STAGES, where served: a stage
            // finished or failed is another row and another note, and a
            // waiting stage's words -- its count -- another note.
            results.raman_stages
                ? results.raman_stages.modes.map(m => m.stage + ":"
                      + m.state + ":" + m.strength_laser_a4_amu).join(",")
                  + "/" + results.raman_stages.stages.map(s => s.stage + ":"
                      + s.run + ":" + (s.its_run_words || "")).join(",")
                  + "/" + (results.raman_stages.pending || [])
                      .concat(results.raman_stages.failed || [])
                      .map(p => p.stage + ":" + p.state + ":" + p.words)
                      .join(",")
                : "",
            results.raman_stages_said || "",
            // ...AND EACH STAGE'S WEIGHTS, STATES AND PLACES (web/spectra.md
            // § 3.4): a call that ran is another state, a weight written
            // another place.
            _weightStages(results).map(c => c.stage + ":" + c.run + ":"
                + c.live + ":" + (c.modes || []).map(w => w.index_1based
                    + ":" + w.weight + ":" + w.weight_from + ":" + w.state
                    + ":" + w.place).join(",")).join(";"),
            results.raman_weights_said || "",
            // THE SHARE THE VERDICTS WERE TAKEN AT (web/spectra.md § 2.1):
            // another share is another rug and other verdicts.
            String(results.activity_share),
            _actSum("ir_intensity_km_mol"),
            // WHAT WAS ASKED OF THE CHARGES, and the door's answer
            // (web/spectra.md § 3.2): another view is another picture.
            results.infrared
                ? [results.infrared.atoms_label, results.infrared.direction,
                   results.infrared.partition].join("/") : "",
            results.infrared_said || "",
            results.phase_frequencies || "",
            results.phase_raman || "",
            results.phase_ir || "",
            results.ir_route || "",
            results.raman_route || "",
            results.phase_es || "",
            results.phase_relaxation || "",
            run ? run.its_run_words : "",
            String((results.relaxation
                    && results.relaxation.n_steps) || ""),
            (((results.thermo || {}).grid || {}).temperatures_K
                ? "thermo" : ""),
            // The temperature its spreads are at: a poll asked at another is
            // news for the box's size.
            results.temperature_k == null ? "" : String(results.temperature_k),
            selectedMode == null ? "-" : String(selectedMode),
        ].join("|");
    }

    function _pickDefaultMode(modes, preferES) {
        if (preferES) {
            // First mode with ES populated, sorted by Raman activity
            // descending if available.
            const withES = modes.filter(m => !!m.electronic_structure);
            if (withES.length) {
                withES.sort((a, b) => (_ramanOf(b) || 0) - (_ramanOf(a) || 0));
                return withES[0].index_1based;
            }
        }
        // Fallback: brightest real mode by Raman, else first real,
        // else first mode.
        const real = modes.filter(m => !m.has_imag);
        const pool = real.length ? real : modes;
        const ranked = pool
            .filter(m => _ramanOf(m) != null)
            .sort((a, b) => _ramanOf(b) - _ramanOf(a));
        return (ranked[0] || pool[0]).index_1based;
    }

    // ----- Each stage's weights (web/spectra.md § 3.4) ----------
    //
    // A weight column for each stage the load door served
    // (`results.raman_weights`, `spectra.raman_stages.weights_of`): each
    // mode's weight, its state and place under it, as served -- the page
    // computes nothing but the sort.  A number typed is the page's until
    // Write weights or Discard, kept by stage and mode
    // (`viewState.weightsTyped`).
    function _weightStages(r) {
        return (r && r.raman_weights && r.raman_weights.stages) || [];
    }
    /* THE STAGES WHOSE NEWEST RUN IS LIVE -- what keeps the follow going
     * while the shown run is not (web/spectra.md § 3.4, § 7). */
    function _weightsLive() {
        return _weightStages(state.results).filter(column => column.live);
    }
    /* A WEIGHT COLUMN'S SORT KEY (`uiPrefs.sortColumn`, `_modeKey`). */
    function _weightColumnKey(stage) {
        return "weight:" + stage;
    }
    /* A WEIGHT COLUMN'S NAME: its stage and its newest run (§ 3.4). */
    function _weightColumnName(column) {
        return column.stage + " · " + (column.run || "not launched");
    }
    function _weightServed(column, m) {
        return (column.modes || [])
            .find(w => w.index_1based === m.index_1based) || null;
    }
    /* WHAT IS TYPED IN A STAGE'S COLUMN, by mode -- its own map. */
    function _typedOf(stage) {
        return state.viewState.weightsTyped[stage] || {};
    }
    function _weightTyped(stage, mode) {
        const t = _typedOf(stage);
        return Object.prototype.hasOwnProperty.call(t, mode) ? t[mode]
                                                            : undefined;
    }
    /* THE WEIGHT THE STAGE'S FILE GIVES THE MODE, as text -- blank where it
     * gives none, its Raman for weight shown faint instead. */
    function _weightWritten(w) {
        return w && w.weight_from === K.weight_from_line && w.weight != null
            ? String(w.weight) : "";
    }
    /* WHAT A CELL SHOWS: the text typed and not written, else written. */
    function _weightText(column, m) {
        const typed = _weightTyped(column.stage, m.index_1based);
        return typed !== undefined ? typed
            : _weightWritten(_weightServed(column, m));
    }
    /* A CELL'S TEXT READ AS A WEIGHT, by the page's one reading of a typed
     * number (`_numberOf`): a number from 0, a blank, or none. */
    function _weightRead(text) {
        const v = _numberOf(text);
        if (v === null) return { ok: true, value: null };
        return Number.isFinite(v) && v >= 0 ? { ok: true, value: v }
                                            : { ok: false, value: null };
    }
    /* THE WEIGHT A CELL SHOWS, AS A NUMBER -- the sort's and the CSV's: a
     * blank its Raman for weight, a cell that is no number none. */
    function _weightShownValue(column, m) {
        const read = _weightRead(_weightText(column, m));
        if (!read.ok) return null;
        if (read.value != null) return read.value;
        const w = _weightServed(column, m);
        return w ? w.raman_for : null;
    }
    /* WHERE THE SHOWN WEIGHT COMES FROM: *typed* for a number typed and not
     * written, *Raman for* for a blank, else the file's line. */
    function _weightFromShown(column, m) {
        const w = _weightServed(column, m);
        if (!w) return "";
        if (_weightTyped(column.stage, m.index_1based) === undefined) {
            return w.weight_from;
        }
        return _weightRead(_weightText(column, m)).value != null
            ? "typed" : K.weight_from_raman_for;
    }
    function _weightStageTyped(stage) {
        return Object.keys(_typedOf(stage)).length > 0;
    }
    function _weightStageValid(stage) {
        return Object.values(_typedOf(stage)).every(t => _weightRead(t).ok);
    }
    /* A MODE'S WEIGHT CELL: the number, typed or written, a blank its Raman
     * for weight faint; under it the mode's state and place.  A stage that
     * lists no mode yet has no cell: its head says why. */
    function _weightCell(column, m) {
        const td = dom.el("td", "weight-col");
        if (!(column.modes || []).length) return td;
        const w = _weightServed(column, m);
        const input = dom.el("input", "weight-cell");
        input.type = "text";
        input.inputMode = "decimal";
        // FOUND AGAIN after a redraw by its id (ui-contract.md § 4.1).
        input.id = "mode-weight-" + column.stage + "-" + m.index_1based;
        input.dataset.stage = column.stage;
        input.dataset.mode = String(m.index_1based);
        input.value = _weightText(column, m);
        if (w && w.raman_for != null) input.placeholder = String(w.raman_for);
        input.setAttribute("aria-label",
                           column.stage + " weight of mode " + m.index_1based);
        const typed = _weightTyped(column.stage, m.index_1based);
        if (typed !== undefined) {
            td.classList.add("weight-typed");
            if (!_weightRead(typed).ok) td.classList.add("weight-invalid");
        }
        td.appendChild(input);
        if (w) {
            td.appendChild(dom.el("div", "weight-state",
                w.state + (w.place ? " · " + w.place : "")));
        }
        return td;
    }
    /* THE KEYS ON A WEIGHT HEAD'S BUTTON, kept over the heads' redraw:
     * its stage and class, found again after, else that stage's sort. */
    function _weightHeadFocused() {
        const a = document.activeElement;
        const th = a && a.closest ? a.closest("th.weight-col") : null;
        return th ? { col: th.dataset.col, cls: a.className } : null;
    }
    function _focusWeightHead(keep) {
        if (!keep || !els.modesTheadRow) return;
        const th = Array.from(els.modesTheadRow.querySelectorAll(
            "th.weight-col")).find(h => h.dataset.col === keep.col);
        if (!th) return;
        const to = Array.from(th.querySelectorAll("button"))
            .find(b => b.className === keep.cls && !b.disabled)
            || th.querySelector("button.modes-sort");
        if (to) to.focus({ preventScroll: true });
    }
    /* EACH STAGE'S HEAD, before the infrared's: its name and run, Write
     * weights and Discard live once a cell of it is typed -- or, a stage
     * that lists no mode yet, why, in their place. */
    function _drawWeightHeads() {
        const row = els.modesTheadRow;
        if (!row) return;
        const keep = _weightHeadFocused();
        row.querySelectorAll("th.weight-col").forEach(th => th.remove());
        for (const column of _weightStages(state.results)) {
            const th = dom.el("th", "weight-col");
            th.dataset.col = _weightColumnKey(column.stage);
            th.dataset.numeric = "1";
            const sort = dom.el("button", "modes-sort plain",
                                _weightColumnName(column));
            sort.type = "button";
            th.appendChild(sort);
            if (!(column.modes || []).length) {
                th.appendChild(dom.wordsEl("div", "weight-said",
                                           column.said || ""));
                row.insertBefore(th, els.irColHead || null);
                continue;
            }
            const typed = _weightStageTyped(column.stage);
            const write = dom.el("button", "weights-write", "Write weights");
            write.type = "button";
            write.dataset.stage = column.stage;
            write.disabled = !typed || !_weightStageValid(column.stage);
            const discard = dom.el("button", "weights-discard", "Discard");
            discard.type = "button";
            discard.dataset.stage = column.stage;
            discard.disabled = !typed;
            const actions = dom.el("div", "weights-actions");
            actions.append(write, discard);
            th.appendChild(actions);
            row.insertBefore(th, els.irColHead || null);
        }
        _focusWeightHead(keep);
    }
    function onWeightInput(ev) {
        const input = ev.target;
        if (!input.classList || !input.classList.contains("weight-cell")) {
            return;
        }
        const typed = state.viewState.weightsTyped;
        const stage = input.dataset.stage;
        typed[stage] = Object.assign({}, typed[stage],
                                     { [Number(input.dataset.mode)]:
                                       input.value });
        const td = input.closest("td");
        td.classList.add("weight-typed");
        td.classList.toggle("weight-invalid", !_weightRead(input.value).ok);
        _drawWeightHeads();
        _updateSortIndicators();
    }
    function onDiscardWeights(stage) {
        delete state.viewState.weightsTyped[stage];
        renderModesTable();
    }
    /* WRITE WEIGHTS: asked once, then the column as shown sent whole -- a
     * blank no line -- the column read back drawn and the folder written
     * into announced (web/spectra.md § 3.4; web/projects.md § 2); a
     * refusal said on the bar's line, the typed cells kept. */
    async function onWriteWeights(stage) {
        const column = _weightStages(state.results)
            .find(c => c.stage === stage);
        if (!column || !(column.modes || []).length
                || !_weightStageValid(stage)) {
            return;
        }
        const weights = {};
        for (const w of column.modes) {
            const read = _weightRead(_weightText(column, { index_1based:
                                                      w.index_1based }));
            weights[String(w.index_1based)] = read.value;
        }
        const n = Object.values(weights).filter(v => v != null).length;
        const yes = await window.molbuilder.warningModal.confirm({
            title: "Write weights?",
            body: "Write " + n + " weight" + (n === 1 ? "" : "s") + " to "
                + column.file + "? It replaces the file whole — comments "
                + "typed in it are not kept. The run reads it before its "
                + "next call.",
            confirmLabel: "Write weights",
        });
        if (!yes) return;
        const myPath = state.fileState.path;
        const a = await root.molbuilder.server.ask("/api/spectra/weights", {
            method: "POST",
            body: { path: String(myPath), stage: stage, weights: weights },
        });
        if (myPath !== state.fileState.path || !state.results) return;
        if (!a.ok) {
            _barError = "Weights not written: " + a.error;
            _renderBar(state.results);
            return;
        }
        _barError = null;
        const projects = window.molbuilder && window.molbuilder.projects;
        if (projects && typeof projects.publishFolderChanged === "function") {
            projects.publishFolderChanged(
                root.molbuilder.path.dirname(a.body.written));
        }
        const answered = a.body.column;
        state.lifecycle.weightsWritten[stage] = { column: answered,
                                                  at: performance.now() };
        _layWeightsColumn(state.results, answered);
        delete state.viewState.weightsTyped[stage];
        // THE ANSWER'S STAGE LIVE STARTS THE FOLLOW (§ 3.4, *The follow*).
        if (state.machine === "LOADED") _settlePostLoad();
        _renderBar(state.results);
        _showRunStatus(state.results);
        renderModesTable();
    }
    /* WRITE THE TABLE (web/spectra.md § 3.3): the merged table at the
     * bar's applied laser, width and share, composed by the server from
     * the runs as they stand at the click and written by the one writer --
     * no confirm, the file being molbuilder's own summary no run reads.  A
     * refusal on the bar's line; the folder written into announced
     * (web/projects.md § 2), the file named beside the button. */
    async function onWriteTable(button) {
        const myPath = state.fileState.path;
        if (!myPath || !state.results || !state.results.raman_stages) return;
        button.disabled = true;
        const a = await root.molbuilder.server.ask(
            "/api/spectra/raman-stages", {
                method: "POST",
                body: Object.assign({ path: String(myPath) },
                                    _ramanAsk(state.uiPrefs),
                                    _shareAsk(state.uiPrefs)),
            });
        button.disabled = false;
        if (myPath !== state.fileState.path || !state.results) return;
        if (!a.ok) {
            _barError = "Table not written: " + a.error;
            _renderBar(state.results);
            return;
        }
        _barError = null;
        const paths = root.molbuilder.path;
        const projects = window.molbuilder && window.molbuilder.projects;
        if (projects && typeof projects.publishFolderChanged === "function") {
            projects.publishFolderChanged(paths.dirname(a.body.written));
        }
        const line = button.parentNode
            && button.parentNode.querySelector(".raman-stages-written");
        if (line) line.textContent = " written: "
            + paths.basename(a.body.written);
        _renderBar(state.results);
    }
    function onNoteClick(ev) {
        const write = ev.target.closest("button.raman-stages-write");
        if (write) onWriteTable(write);
    }
    function _layWeightsColumn(results, column) {
        const stages = _weightStages(results);
        const k = stages.findIndex(c => c.stage === column.stage);
        if (k >= 0) stages[k] = column;
    }
    /* A WRITE'S ANSWER OVER A FOLLOW'S THAT LEFT BEFORE IT (results.md
     * § 4.2): that answer's column dropped, the written one laid. */
    function _keepWrittenWeights(results, leftAt) {
        for (const got of Object.values(state.lifecycle.weightsWritten)) {
            if (got.at > leftAt) _layWeightsColumn(results, got.column);
        }
    }

    // ----- Mode table: sort + filter + selection + CSV ----------
    //
    // The table is the tabular twin of the spectrum chart
    // (web/spectra.md § 3).
    // Sort + filter + row click all run client-side against
    // state.results.modes; the table is re-rendered on each state
    // change.  Cheap (typical mode counts are <1000).
    /* ``scroll``: bring the chosen row to the top -- on a selection or an
     * auto-pick, never on a redraw for a poll, a sort or a filter, which
     * leave the table where the person scrolled it. */
    function renderModesTable(scroll = false) {
        if (!state.results) return;
        const modes = _modesForTable();
        const anyES = (state.results.modes || []).some(m => !!m.electronic_structure);
        // Build rows via createElement instead of innerHTML+string concat:
        // a future free-text column on a mode would otherwise be an
        // interpolation hazard.  textContent / appendChild keeps the
        // surface trustworthy by construction.
        // DRAWN AGAIN UNDER THE KEYS (`lib/one-stop-list.js`): a filter, a
        // sort, a run followed leave them on the mode they were on -- in
        // the weight cell being typed in, on that cell (web/spectra.md
        // § 3.4).
        _drawWeightHeads();
        const draw = () => els.modesTbody.replaceChildren(
            ...modes.map(m => _renderModeRow(m, anyES)));
        if (state.modeRows) state.modeRows.redraw(draw);
        else draw();

        // Update filter-result count.
        const total = (state.results.modes || []).length;
        if (state.modeFilter) {
            setStatus(els.modesFilterCount,
                      `${modes.length} of ${total} modes match`,
                      "muted");
        } else {
            setStatus(els.modesFilterCount, "", "muted");
        }

        // Re-apply the active-row highlight after the rebuild.
        _highlightActiveRow(scroll);
        _updateSortIndicators();
    }

    function _modesForTable() {
        const modes  = (state.results.modes || []).slice();
        // Filter: case-insensitive substring across all stringified
        // visible column values.
        const filt = (state.modeFilter || "").trim().toLowerCase();
        const filtered = filt
            ? modes.filter(m => _modeMatchesFilter(m, filt))
            : modes;
        // Sort.
        const col = state.sortColumn;
        const dir = state.sortDir === "desc" ? -1 : 1;
        const key = (m) => _modeKey(m, col);
        filtered.sort((a, b) => {
            const ka = key(a), kb = key(b);
            // null/undefined sort to the bottom regardless of dir
            // (a missing value isn't "smaller" than a real one --
            // it just has no value).
            if (ka == null && kb == null) return 0;
            if (ka == null) return 1;
            if (kb == null) return -1;
            if (ka < kb) return -dir;
            if (ka > kb) return dir;
            return 0;
        });
        return filtered;
    }

    function _modeMatchesFilter(m, filt) {
        // Match against the numbers the table shows, written as it shows
        // them, and its two flags by name, "imag" and "es".
        const es = m.electronic_structure;
        const vals = [
            String(m.index_1based),
            Number(m.frequency_cm1).toFixed(1),
            _ramanShown(m) ?? "",
            _ramanShown(m, false) ?? "",
            _irShown(m) ?? "",
            // ...THE STAGE AND THE MOVE ACROSS THE STAGES, as shown.
            (_ramanStageOf(m) || {}).from ?? "",
            (_ramanStageOf(m) || {}).moveWords ?? "",
            // ...AND EACH SHOWN MARK'S WORD (web/spectra.md § 3).
            _ramanActiveOf(m) === false || _irActiveOf(m) === false
                ? "inactive" : "",
            // ...AND A MODE'S STATE, where its Raman cells show it in
            // place of a number (§ 3.3).
            (_ramanStateOf(m) || {}).state ?? "",
            // ...AND EACH STAGE'S WEIGHT, STATE AND PLACE, as the cells
            // show them (§ 3.4).
            ..._weightStages(state.results).flatMap(column => {
                const w = _weightServed(column, m) || {};
                return [_weightText(column, m), w.state || "",
                        w.place || ""];
            }),
            _chargeMovedOf(m) != null ? Number(_chargeMovedOf(m)).toFixed(4)
                                      : "",
            m.has_imag ? "imag" : "",
            es ? "es" : "",
        ];
        // THE PROBE'S SERVED NUMBERS, as the table shows them.
        for (const v of [_homoEq(m), _lumoEq(m), _gapEq(m)]) {
            if (v != null) vals.push(v.toFixed(3));
        }
        if (_gapShift(m) != null) vals.push(_gapShift(m).toFixed(2));
        return vals.some(v => v.toLowerCase().includes(filt));
    }

    function _modeKey(m, col) {
        // A STAGE'S WEIGHT, AS ITS CELL SHOWS IT -- a blank its Raman for
        // weight (web/spectra.md § 3.4).
        if (typeof col === "string"
                && col.startsWith(_weightColumnKey(""))) {
            const column = _weightStages(state.results)
                .find(c => _weightColumnKey(c.stage) === col);
            return column ? _weightShownValue(column, m) : null;
        }
        switch (col) {
            case "index_1based":          return m.index_1based;
            case "frequency_cm1":         return m.frequency_cm1;
            case "raman_activity_a4_amu": return _ramanOf(m);
            case "raman_static":          return _ramanStaticOf(m);
            case "raman_stage": {
                const s = _ramanStageOf(m);
                return s && s.row.stage ? s.row.stage : null;
            }
            case "raman_cut_move": {
                const s = _ramanStageOf(m);
                return s && s.move != null ? Math.abs(s.move) : null;
            }
            case "ir_intensity_km_mol":   return _irOf(m);
            case "charge_moved":          return _chargeMovedOf(m);
            case "has_imag":              return m.has_imag ? 1 : 0;
            case "has_es":                return m.electronic_structure ? 1 : 0;
            case "homo_eq_ev":            return _homoEq(m);
            case "lumo_eq_ev":            return _lumoEq(m);
            case "gap_eq_ev":             return _gapEq(m);
            case "gap_shift_mev":         return _gapShift(m);
            default:                      return m.index_1based;
        }
    }

    /* THE PROBE'S NUMBERS ARE THE LOAD DOOR'S (web/spectra.md § 3.1): each
     * probed mode is served its `probe` -- the record's values and every
     * view across its nodes, as `postprocess.vibration` answers them -- and
     * the page converts Hartree to eV for display, nothing more. */
    function _probeOf(m) {
        return m && m.probe ? m.probe : null;
    }
    function _frontier(m, above) {
        // The equilibrium's (node 0's) HOMO, or the LUMO above it, in eV.
        const p = _probeOf(m);
        if (!p) return null;
        const e = p.mo_energies_eh[0][p.homo_index_in_window + above];
        return e == null ? null : e * K.hartree_ev;
    }
    function _homoEq(m) { return _frontier(m, 0); }
    function _lumoEq(m) { return _frontier(m, 1); }
    function _gapEq(m) {
        const p = _probeOf(m);
        return !p || p.gap_eh == null ? null : p.gap_eh * K.hartree_ev;
    }
    function _gapShift(m) {
        // The gap's shift over the mode's state, meV.
        const p = _probeOf(m);
        return !p || p.gap_shift_eh == null ? null
            : p.gap_shift_eh * K.hartree_ev * 1000;
    }

    function _renderModeRow(m, anyES) {
        // Returns an HTMLTableRowElement; caller appends to tbody.
        const fmt = (v, dp) => v == null ? "—" : Number(v).toFixed(dp);
        // A MODE WHOSE SIDES ARE NOT BOTH DONE names its state, the
        // reason on hover -- never the "—" of a mode no call was made for.
        const notGiven = _ramanStateOf(m);
        // A MODE ITS CHANNEL'S MARK CALLS INACTIVE reads its number and the
        // word -- the number never hidden (web/spectra.md § 3), the IR's
        // below alike.
        const raman = notGiven ? notGiven.state
            : (_ramanOf(m) == null) ? "—" : _ramanShown(m)
              + (_ramanActiveOf(m) === false ? " inactive" : "");
        const ramanStatic = notGiven ? notGiven.state
            : (_ramanStaticOf(m) == null) ? "—"
            : _ramanShown(m, false);
        /* The Raman, IR and orbital cells carry their column's class, so a
         * column the run did not ask for goes with its header
         * (`.route-no-*`, web/spectra.md § 9b.3). */
        /* "—" IS NOT ZERO.  A null means the run did not compute this
         * channel for this mode; a number means it did, *inactive* after it
         * where its mark is false -- CO2's symmetric stretch, its residue
         * by symmetry. */
        const ir = (_irOf(m) == null) ? "—" : _irShown(m)
            + (_irActiveOf(m) === false ? " inactive" : "");
        const moved = (_chargeMovedOf(m) == null) ? "—"
            : Number(_chargeMovedOf(m)).toFixed(4);
        const tr = dom.el("tr", m.has_imag ? "mode-imag" : null);
        tr.dataset.mode = String(m.index_1based);
        const addCell = (text, cls) => tr.appendChild(dom.el("td", cls, text));
        // ...FOUND AGAIN after a redraw by its id (ui-contract.md § 10).
        tr.id = "mode-row-" + m.index_1based;
        addCell(String(m.index_1based));
        addCell(Number(m.frequency_cm1).toFixed(1));
        // THE REASON ON HOVER, the server's, drawn as the server's
        // (ui-contract.md § 12.1).
        addCell(raman, "raman-col");
        if (notGiven) tr.lastChild.title = dom.wordsText(notGiven.why);
        _shade(tr.lastChild, (_ramanModeOf(m, state.results) || {}).relative);
        addCell(ramanStatic, "raman-col raman-static-col");
        if (notGiven) tr.lastChild.title = dom.wordsText(notGiven.why);
        // ACROSS THE STAGES (web/spectra.md § 3.3): the stage and cutoff the
        // strength is from, the others on hover; its move cut lower, or why
        // the cuts say nothing, on hover.
        const across = _ramanStageOf(m);
        addCell(across && across.from ? across.from : "—",
                "raman-col raman-stages-col");
        if (across && across.others.length) {
            tr.lastChild.title = dom.wordsText(
                "also " + across.others.join("; "));
        }
        addCell(across && across.moveWords ? across.moveWords : "—",
                "raman-col raman-stages-col");
        if (across && across.move == null && across.why) {
            tr.lastChild.title = dom.wordsText(across.why);
        }
        // EACH STAGE'S WEIGHT (web/spectra.md § 3.4), its mode's state and
        // place under it.
        for (const column of _weightStages(state.results)) {
            tr.appendChild(_weightCell(column, m));
        }
        addCell(ir, "ir-col");
        _shade(tr.lastChild, (_irModeOf(m, state.results) || {}).relative);
        addCell(moved, "charge-col");
        addCell(m.has_imag ? "✓" : "");
        addCell(m.electronic_structure ? "✓" : "", "es-col");
        /* ALWAYS THE FOUR ES VALUE CELLS, because the header always has
         * their four `es-col` <th> (`_spectra_inspector.html`, beside
         * the ES? column).  An empty cell says "no value"; a missing
         * cell shifts the whole row.  Where the ROUTE has no probe, the
         * table's `route-no-es` class hides the header and these cells
         * together (web/spectra.md § 9b.3), so the two still line up. */
        addCell(anyES ? fmt(_homoEq(m), 3)  : "", "es-col");
        addCell(anyES ? fmt(_lumoEq(m), 3)  : "", "es-col");
        addCell(anyES ? fmt(_gapEq(m),  3)  : "", "es-col");
        addCell(anyES ? fmt(_gapShift(m), 2) : "", "es-col");
        return tr;
    }

    /* A STRENGTH'S CELL SHADED BY ITS SHARE OF THE STRONGEST of its column,
     * as the view serves it (`relative`): one hue each, light to dark, the
     * hue the stylesheet's (web/spectra.md § 3) -- the page computes no
     * share. */
    function _shade(td, level) {
        if (typeof level !== "number" || !isFinite(level) || level < 0) return;
        td.classList.add("shaded");
        td.style.setProperty("--level", String(Math.min(1, level)));
    }

    function _highlightActiveRow(scroll = false) {
        const rows = els.modesTbody.querySelectorAll("tr");
        let chosen = null;
        rows.forEach(r => {
            const active = Number(r.dataset.mode) === state.selectedMode;
            r.classList.toggle("active", active);
            r.setAttribute("aria-selected", active ? "true" : "false");
            if (active) chosen = r;
        });
        if (state.modeRows) state.modeRows.settle();
        if (scroll) _scrollRowToTop(chosen);
    }

    /* Put the chosen row at the top of the table, just under the header.
     *
     * A click on the spectrum can pick a mode hundreds of rows down, and a
     * highlight you have to go looking for is not much of an answer.  The
     * obvious `scrollIntoView({block: "nearest"})` is not enough here: the head
     * is `position: sticky`, so "just in view" means the row sits UNDERNEATH it
     * and is only technically visible.  Hence the arithmetic -- scroll by
     * exactly the distance from the row to the top of the scroll box, less the
     * head that covers it -- and hence the same place every time, so the
     * selected mode is always where the eye already is. */
    function _scrollRowToTop(row) {
        if (!row) return;
        const wrap = row.closest && row.closest(".modes-table-wrap");
        if (!wrap || typeof wrap.scrollTo !== "function") return;
        const head = wrap.querySelector("thead");
        const headHeight = head ? head.getBoundingClientRect().height : 0;
        const offset = row.getBoundingClientRect().top
                     - wrap.getBoundingClientRect().top
                     - headHeight;
        if (Math.abs(offset) < 1) return;            // already there
        wrap.scrollTo({ top: Math.max(0, wrap.scrollTop + offset), behavior: "smooth" });
    }

    function _updateSortIndicators() {
        const headers = els.modesTheadRow.querySelectorAll("th");
        headers.forEach(th => {
            th.classList.remove("sort-asc", "sort-desc");
            th.removeAttribute("aria-sort");
            if (th.dataset.col === state.sortColumn) {
                th.classList.add(state.sortDir === "desc" ? "sort-desc" : "sort-asc");
                th.setAttribute(
                    "aria-sort",
                    state.sortDir === "desc" ? "descending" : "ascending"
                );
            }
        });
    }

    function onTableHeaderClick(ev) {
        const write = ev.target.closest("button.weights-write");
        const discard = ev.target.closest("button.weights-discard");
        if (write) { onWriteWeights(write.dataset.stage); return; }
        if (discard) { onDiscardWeights(discard.dataset.stage); return; }
        const th = ev.target.closest("th");
        if (!th || !th.dataset.col) return;
        const col = th.dataset.col;
        if (state.sortColumn === col) {
            state.sortDir = state.sortDir === "asc" ? "desc" : "asc";
        } else {
            state.sortColumn = col;
            // Default sort direction: numeric columns descending
            // (so "biggest Raman activity first" is the natural reach
            // for the user), index ascending (so "first mode first").
            state.sortDir = (col === "index_1based") ? "asc"
                          : (th.dataset.numeric === "1") ? "desc"
                          : "asc";
        }
        renderModesTable();
    }

    function onTableRowClick(ev) {
        // A CLICK IN A WEIGHT CELL EDITS IT, never selects the row
        // (web/spectra.md § 3.4) -- on its state or its padding too; a
        // stage that lists no mode yet has no cell, its click the row's.
        const cell = ev.target.closest("td.weight-col");
        const box = cell && cell.querySelector("input.weight-cell");
        if (box) {
            if (ev.target !== box) box.focus();
            return;
        }
        const tr = ev.target.closest("tr[data-mode]");
        if (!tr) return;
        selectMode(Number(tr.dataset.mode));
    }

    function onFilterInput() {
        state.modeFilter = els.modesFilter.value || "";
        renderModesTable();
    }

    function selectMode(idx) {
        if (!state.results) return;
        state.selectedMode = Number(idx) || null;
        _highlightActiveRow(true);
        renderESPanel();
        renderModeViewer();
        // The chart mirrors the selection through its cheap door: one mark
        // recoloured, no curve recomputed, no axis moved (spectrumchart § 5.1).
        //
        // Queued on the mount rather than guarded by `if (chart)`: the mount is
        // asynchronous, so a row clicked in the first moments after a result
        // loads would otherwise move the table and the viewer while the chart
        // kept the old highlight.
        _withChart(c => c.setSelected(state.selectedMode));
    }

    // ----- CSV export ------------------------------------------
    function exportCSV() {
        if (!state.results) return;
        const anyES = (state.results.modes || []).some(m => !!m.electronic_structure);
        // BOTH channels, beside each other.
        // THE EXPORT FOLLOWS THE TABLE: a column the route cannot compute
        // is left out of both (web/spectra.md § 9b.3).
        const hasRaman = _ramanAsked(state.results)
            && !_ramanNoneComputed(state.results);
        const ramanView = state.results.raman;
        const hasIr = _irAsked(state.results);
        const view = state.results.infrared;
        const hasCharge = _irFromCharges(state.results);
        const hasEs = _probeAsked(state.results);
        // THE HEADER NAMES WHAT A VIEW IS (web/spectra.md § 3.2): the
        // direction and the partition the infrared was asked for -- the
        // atoms always the free atoms', or a stored dipole's whole system.
        const irHead = view ? "ir_km_mol_" + _irCsvWords(view)
                            : "ir_intensity_km_mol";
        // EACH CHANNEL'S MARK, named as its channel and by the share it was
        // taken at, as the load door served it (web/spectra.md § 3): a
        // view's, else the modes' own.
        const shareOf = (v) => "share_"
            + (v && v.cut ? v.cut.share : state.results.activity_share);
        const irMarkHead = "ir_active_"
            + (view ? _irCsvWords(view) + "_" : "") + shareOf(view);
        // A PySCF ACTIVITY'S MARK is the mode's own; a SIESTA strength's,
        // its view's, none before a laser.
        const ramanMark = hasRaman
            && (!!ramanView || !_ramanOptical(state.results));
        // A SIESTA STRENGTH IS NAMED AS WHAT IT IS (web/spectra.md § 3.3),
        // never under PySCF's activity: the laser and the width with it --
        // the static one the width alone.
        const ramanHeads = !hasRaman ? []
            : ramanView
                ? ["raman_strength_a4_amu_" + _ramanCsvWords(ramanView),
                   "raman_strength_static_a4_amu_"
                   + _ramanCsvWords(ramanView, false),
                   "raman_active_" + _ramanCsvWords(ramanView) + "_"
                   + shareOf(ramanView),
                   "raman_largest_move_ang"]
                : _ramanOptical(state.results) ? ["raman_strength_a4_amu"]
                : ["raman_activity_a4_amu",
                   "raman_active_" + shareOf(null)];
        // ACROSS THE STAGES, where the load door served the table: the
        // stage and cutoff each strength is from, and its move cut lower.
        const stagesHeads = state.results.raman_stages
            ? ["raman_from_stage", "raman_from_cutoff_ev",
               "raman_from_broaden_ev", "raman_cut_move"]
            : [];
        // EACH STAGE'S WEIGHT, WHERE IT COMES FROM, ITS MODE'S STATE AND
        // PLACE, as the cells show them (web/spectra.md § 3.4).
        const weightStages = _weightStages(state.results);
        const weightHeads = weightStages.flatMap(column => [
            "weight_" + column.stage, "weight_from_" + column.stage,
            "state_" + column.stage, "place_" + column.stage]);
        const headers = ["index_1based", "frequency_cm1"]
            .concat(ramanHeads).concat(stagesHeads).concat(weightHeads)
            .concat(hasIr ? [irHead, irMarkHead] : [])
            .concat(hasCharge ? [view
                ? "charge_moved_e_per_amu12_ang_" + view.partition
                : "charge_moved_e_per_amu12_ang"] : [])
            .concat(["has_imag"])
            .concat(hasEs ? ["has_es"] : []);
        if (anyES) headers.push("homo_eq_ev", "lumo_eq_ev",
                                 "gap_eq_ev", "gap_shift_mev");
        const lines = [headers.join(",")];
        for (const m of _modesForTable()) {
            const row = [m.index_1based, Number(m.frequency_cm1).toFixed(4)];
            // EACH NUMBER A MARK STANDS BESIDE AS SERVED, unrounded -- a
            // value is a value (web/spectra.md § 3) -- its mark beside it.
            const mark = (active) => active == null ? "" : String(active);
            if (hasRaman) row.push(_ramanOf(m) == null ? ""
                                                      : String(_ramanOf(m)));
            if (ramanView) {
                row.push(_ramanStaticOf(m) == null ? ""
                    : String(_ramanStaticOf(m)));
                row.push(mark(_ramanActiveOf(m)));
                const v = _ramanModeOf(m, state.results);
                row.push(v ? String(v.largest_move_ang) : "");
            } else if (ramanMark) {
                row.push(mark(_ramanActiveOf(m)));
            }
            if (stagesHeads.length) {
                const s = _ramanStageOf(m);
                row.push(s && s.row.stage ? s.row.stage : "",
                         s && s.row.cutoff_ev != null
                             ? String(s.row.cutoff_ev) : "",
                         s && s.stage && s.stage.broaden_ev != null
                             ? String(s.stage.broaden_ev) : "",
                         s && s.move != null ? String(s.move) : "");
            }
            for (const column of weightStages) {
                const w = _weightServed(column, m) || {};
                const shown = _weightShownValue(column, m);
                row.push(shown == null ? "" : String(shown),
                         _weightFromShown(column, m), w.state || "",
                         w.place || "");
            }
            if (hasIr) {
                row.push(_irOf(m) == null ? "" : String(_irOf(m)));
                row.push(mark(_irActiveOf(m)));
            }
            if (hasCharge) row.push(_chargeMovedOf(m) == null ? ""
                : Number(_chargeMovedOf(m)).toFixed(6));
            row.push(m.has_imag ? "1" : "0");
            if (hasEs) row.push(m.electronic_structure ? "1" : "0");
            if (anyES) {
                const fmt4 = v => v == null ? "" : Number(v).toFixed(4);
                row.push(fmt4(_homoEq(m)));
                row.push(fmt4(_lumoEq(m)));
                row.push(fmt4(_gapEq(m)));
                row.push(_gapShift(m) == null ? ""
                    : Number(_gapShift(m)).toFixed(4));
            }
            lines.push(row.join(","));
        }
        // THE FILE LAYER'S ONE DOWNLOAD (`projects.download`).
        window.molbuilder.projects.download(
            "spectra-modes.csv",
            new Blob([lines.join("\n") + "\n"], { type: "text/csv" }));
    }

    // ----- The Electronic structure tab (web/spectra.md § 3.1) --
    //
    // The level diagram for the selected mode: a stack of MO energies
    // (eV) at each of the probe's nodes, at its coordinate Q, each
    // orbital joined across them; HOMO and LUMO highlighted; the probe's
    // numbers beside it.
    /* ---- the level diagram's own helpers ---------------------------------
     *
     * They serve the electronic-structure diagram alone (the spectrum is its
     * own module, docs/web/spectrumchart.md), so they live beside the diagram
     * and are named for it.
     */
    /* THE LEVEL DIAGRAM'S AND THE THERMOCHEMISTRY'S COLOURS -- from the one
     * chart theme (`lib/plot-theme.js`), which reads every colour from the
     * tokens; nothing here reads a token or keeps a copy of one.  Their
     * curves, bars and frontiers are series, told apart by the series
     * palette in order: the HOMO the first colour, the LUMO the second; the
     * thermochemistry's n-th curve and n-th bar the n-th. */
    function _esTheme() {
        const t = root.molbuilder.plotTheme();
        return {
            axis: t.axis, dim: t.muted,
            homo: t.palette[0], lumo: t.palette[1],
            series: t.palette,
        };
    }

    function renderESPanel() {
        if (!els.esPanel) return;
        if (!state.results || state.selectedMode == null) {
            els.esPanel.hidden = true;
            return;
        }
        const m = (state.results.modes || []).find(
            x => x.index_1based === state.selectedMode
        );
        if (!m) {
            els.esPanel.hidden = true;
            return;
        }
        els.esPanel.hidden = false;
        els.esModeIdx.textContent  = String(m.index_1based);

        const p = _probeOf(m);

        /* THE STATE THE LEVELS WERE COMPUTED IN belongs in the header,
         * beside the mode it describes: the probe's temperature and its
         * nodes are the INPUT every number below depends on (web/spectra.md
         * § 3.1). */
        els.esModeFreq.textContent =
            Number(m.frequency_cm1).toFixed(1) + " cm⁻¹"
            + (m.has_imag ? " (imaginary)" : "")
            + (p ? "  ·  " + p.q_amu12_ang.length + " nodes of its thermal "
                   + "state at " + Number(p.temperature_k) + " K" : "");
        if (!p) {
            /* PURGE BEFORE OVERWRITING.  A mode with no electronic structure
             * replaces the figure with a sentence, and the node may be holding a
             * Plotly figure from the previously selected mode -- clearing its
             * innerHTML underneath the library leaves that figure's internal
             * state attached to a node that no longer contains it. */
            root.molbuilder.plotBox.release(els.esBarDiagram);
            // `.status` keeps newlines (white-space: pre-line), so the "\n"
            // breaks the line.
            /* WHY THERE IS NONE, by role (web/spectra.md § 9b.3): a route
             * with no probe is told what its electronic response will be,
             * never an item it has no way to set. */
            const r = state.results || {};
            // A MODE THE SELECTOR LEFT OUT, by the selection alone: in the
            // file from the first probed mode on, and whole once the probe's
            // phase is held -- so a mode it left out is told so while the
            // probe still runs, or after its run stopped.
            const sel = r.selected_mode_idxs_1based || [];
            const leftOut = (sel.length > 0
                             || _phase("es").standing === "held")
                && !sel.includes(m.index_1based);
            const why = !_routeHas(r, "es_mode_selection")
                ? "This route computes the modes, not the electrons' "
                  + "response along them.\nThat response is the projected "
                  + "density of states at structures displaced along a mode "
                  + "-- planned, not built yet."
                : r.config.es_mode_selection === "skip"
                ? "The per-mode orbital check was not requested in this run "
                  + "(Mode selection: skip)."
                : leftOut
                ? "This mode was not in the run's selection for the per-mode "
                  + "orbital check."
                // ANY OTHER MODE the check has not reached -- *yet* only
                // while its run runs (engines/vibration.md § 4.9).
                : "The per-mode orbital check has not reached this mode"
                  + (_phase("es").yet ? " yet" : "")
                  + ".";
            showNotice(els.esBarDiagram, why, "muted");
            els.esSummary.innerHTML = "";
            return;
        }

        /* THE LEVELS AT EACH NODE, along the coordinate: a node whose SCF
         * did not converge states no levels and is not drawn (the said
         * lines below name it). */
        const nodes = p.q_amu12_ang
            .map((q, j) => ({ q: q, row: p.mo_energies_eh[j] }))
            .filter(n => n.row != null)
            .sort((a, b) => a.q - b.q)
            .map(n => ({ q: n.q, arr: n.row.map(
                e => e == null ? null : e * K.hartree_ev) }));
        const hi = p.homo_index_in_window;
        const li = hi + 1;

        // Y-range: every node's levels.
        const all = [].concat(...nodes.map(n => n.arr)).filter(v => v != null);
        const lo  = Math.min.apply(null, all);
        const up  = Math.max.apply(null, all);
        const pad = (up - lo) * 0.05 || 0.1;
        const yMin = lo - pad, yMax = up + pad;

        /* THE FULL RANGE IS THE STARTING VIEW, not the only one: the user zooms
         * from here.  The zoom belongs to the mode (`uirevision`): a redraw
         * of the same mode -- a poll bringing more of the run -- keeps it, and
         * switching modes lands on the whole picture rather than inside the
         * previous mode's zoom, which would show a different molecule's window
         * without saying so; a load lets the figure go (transition). */
        const fig = _renderLevelDiagram({
            nodes: nodes, homo_idx: hi, lumo_idx: li, marks: p.marks,
        });
        fig.layout.yaxis.range = [yMin, yMax];
        fig.layout.uirevision = m.index_1based;
        // ITS OWN EXPORT: drawn as dashes, so it hands its data, the
        // curves its builder made beside the drawing.
        root.molbuilder.plotBox.draw(els.esBarDiagram, fig.traces,
                                     fig.layout, fig.config,
            _exported("levels", () => ({ mode: m.index_1based }), {
                data: () => ({ curves: fig.curves, marks: [] }) }));

        /* THE NUMBERS, GROUPED BY THE QUESTION THEY ANSWER -- where the
         * levels sit, how they move over the state, how strongly this mode
         * couples -- each the load door's, converted for display; a number
         * the probe's marks leave out is "—", the mark beside it.
         *
         * Value and unit are separate fields so the stylesheet can right-align
         * the digits into a column; "−6.1234 eV" as one string cannot line up
         * with "12.34 meV" below it. */
        const ev = (x, dp) => x == null ? "—" : (x * K.hartree_ev).toFixed(dp);
        const mev = (x, dp) => x == null ? "—"
            : (x * K.hartree_ev * 1000).toFixed(dp);
        const sig = (x) => x == null ? "—" : Number(x).toPrecision(3);
        // A MARKED LEVEL NAMED BY ITS MARK beside every number of it
        // (engines/vibration-record.md § 4): its blank shift, slope or
        // coupling said why, as served.
        const named = (word, i) => word + (p.marks[i] ? " (" + p.marks[i] + ")"
                                                      : "");
        const gapMarks = [[hi, "HOMO"], [li, "LUMO"]]
            .filter(([i]) => p.marks[i])
            .map(([i, w]) => w + " " + p.marks[i]);
        const eq = p.mo_energies_eh[0];
        const groups = [
            ["Where the levels sit", [
                [named("HOMO", hi), ev(eq[hi], 4), "eV"],
                [named("LUMO", li), ev(eq[li], 4), "eV"],
                ["Gap",             ev(p.gap_eh, 4), "eV"],
            ]],
            ["How they move over the state", [
                [named("HOMO shift", hi), mev(p.shift_eh[hi], 3), "meV"],
                [named("LUMO shift", li), mev(p.shift_eh[li], 3), "meV"],
                ["Gap shift" + (gapMarks.length
                                ? " (" + gapMarks.join(", ") + ")" : ""),
                 mev(p.gap_shift_eh, 3), "meV"],
            ]],
            ["Coupling", [
                [named("HOMO slope", hi), mev(p.slope_eh_per_amu12_ang[hi], 2),
                 "meV/(amu½·Å)"],
                [named("LUMO slope", li), mev(p.slope_eh_per_amu12_ang[li], 2),
                 "meV/(amu½·Å)"],
                [named("HOMO g", hi), mev(p.coupling_eh[hi], 3), "meV"],
                [named("LUMO g", li), mev(p.coupling_eh[li], 3), "meV"],
                [named("HOMO S", hi), sig(p.huang_rhys[hi]), ""],
                [named("LUMO S", li), sig(p.huang_rhys[li]), ""],
                ["Harmonicity", p.harmonicity == null ? "—"
                    : Number(p.harmonicity).toFixed(3), ""],
            ]],
        ];

        // ...AND WHAT THE PROBE'S RECORD SAYS, the server's sentences drawn
        // as the server's (ui-contract.md § 12.1).
        els.esSummary.replaceChildren(...groups.map(([title, rows]) => {
            const dl = dom.el("dl");
            for (const [k, v, u] of rows) {
                dl.append(dom.el("dt", null, k), dom.el("dd", "es-val", v),
                          dom.el("dd", "es-unit", u));
            }
            const group = dom.el("div", "es-group");
            group.append(dom.el("h4", "es-group-title", title), dl);
            return group;
        }), ...(p.said || []).map(
            line => dom.wordsEl("p", "status muted", line)));
    }


    /* THE LEVEL DIAGRAM, drawn by the same library as the spectrum above it.
     *
     * The level shifts this panel exists to show are tiny -- a tenth of a
     * meV under a span of eleven eV is a fraction of a pixel (web/spectra.md
     * § 3.1) -- so they cannot be seen without zooming, and zoom means pan,
     * range memory, a reset control and a hover readout, which the chart
     * library already loaded on this page provides.
     *
     * WHAT IS FIXED AND WHAT MOVES.  The x axis is the coordinate Q, each
     * stack at its node's value -- the nodes are all the geometries there
     * are -- so it is `fixedrange`, and dragging or scrolling only ever
     * moves the ENERGY axis.  That is the one axis worth exploring, and
     * locking the other means a stray gesture cannot leave the figure in a
     * state that has to be reasoned about.
     *
     * ONE TRACE PER ROLE, not per level: a scatter trace draws every segment it
     * is given if the runs are separated by nulls, so the whole crowd of
     * occupied levels is one trace, the tie lines another, and HOMO and LUMO
     * carry their own so the legend can name them.
     */
    function _levelSegments(cols, index, centre, half) {
        // The horizontal dash for one orbital, at each node.
        const x = [], y = [];
        cols.forEach((col, c) => {
            if (index >= col.arr.length) return;
            x.push(centre(c) - half, centre(c) + half, null);
            y.push(col.arr[index],   col.arr[index],   null);
        });
        return { x: x, y: y };
    }

    function _tieSegments(cols, index, centre, half) {
        // The bridge across each gap, joining one orbital to itself.
        const x = [], y = [];
        for (let c = 0; c < cols.length - 1; c++) {
            if (index >= cols[c].arr.length || index >= cols[c + 1].arr.length) continue;
            x.push(centre(c) + half, centre(c + 1) - half, null);
            y.push(cols[c].arr[index], cols[c + 1].arr[index], null);
        }
        return { x: x, y: y };
    }

    function _renderLevelDiagram(opts) {
        const th = _esTheme();
        /* THE NODES STAND WHERE THEY ARE ALONG THE MODE: each stack at its
         * node's coordinate Q (amu½·Å), ascending, so five or seven nodes keep
         * their spacing (web/spectra.md § 3.1). */
        const cols = opts.nodes.map(n => ({
            label: (n.q > 0 ? "+" : "") + Number(n.q).toFixed(3), arr: n.arr,
            q: n.q }));
        /* Each level is drawn as a dash of ±HALF around its node: HALF under
         * half the nodes' nearest spacing leaves a gap between neighbours for
         * the tie lines to cross. */
        const gaps = cols.slice(1).map((c, k) => c.q - cols[k].q);
        const HALF = 0.3 * (gaps.length ? Math.min.apply(null, gaps) : 1);
        const centre = (c) => cols[c].q;

        const nLevels = Math.max.apply(null, cols.map(c => c.arr.length));
        const crowd = { x: [], y: [], text: [] }, ties = { x: [], y: [] };
        const traces = [];
        /* WHAT IS DRAWN, as data: each orbital across the nodes along Q,
         * named by its place beside the frontier pair -- the chart's own
         * Export takes these (web/results.md § 1.2), not the dashes. */
        // A MARKED ORBITAL NAMED BY ITS MARK on its line
        // (engines/vibration-record.md § 4).
        const marks = opts.marks || [];
        const place = (i) => (i === opts.homo_idx ? "HOMO"
            : i === opts.lumo_idx ? "LUMO"
            : i < opts.homo_idx ? "HOMO−" + (opts.homo_idx - i)
            : "LUMO+" + (i - opts.lumo_idx))
            + (marks[i] ? " (" + marks[i] + ")" : "");
        const curves = [];

        for (let i = 0; i < nLevels; i++) {
            // ``legend``: the entry it is drawn under, whose hiding the
            // chart's Export reads (lib/chart-export.js).
            curves.push({ tag: "mo_energy", name: place(i),
                          legend: (i === opts.homo_idx || i === opts.lumo_idx)
                              ? place(i) : "other levels",
                          x: cols.map((c) => c.q),
                          y: cols.map((c) => (c.arr[i] === undefined
                                              ? null : c.arr[i])) });
            const seg = _levelSegments(cols, i, centre, HALF);
            const tie = _tieSegments(cols, i, centre, HALF);
            const frontier = (i === opts.homo_idx) ? "homo"
                           : (i === opts.lumo_idx) ? "lumo" : null;
            if (!frontier) {
                crowd.x.push.apply(crowd.x, seg.x); crowd.y.push.apply(crowd.y, seg.y);
                // Each dash hovers its orbital's name, its mark with it.
                crowd.text.push.apply(crowd.text,
                                      seg.x.map(v => v == null ? null : place(i)));
                ties.x.push.apply(ties.x, tie.x);   ties.y.push.apply(ties.y, tie.y);
                continue;
            }
            /* TWO TRACES, NOT ONE, and the difference is the whole readability
             * of the figure.  Drawn at the same weight, a level and its tie line
             * merge into a single bar spanning the plot -- which is exactly what
             * a mode with no shift looks like, so the reader cannot tell three
             * levels joined from one line that never moved.  A thin connector
             * between thick dashes keeps the three geometries legible, and a
             * shift then reads as what it is: a sloping link. */
            const colour = frontier === "homo" ? th.homo : th.lumo;
            traces.push({
                type: "scatter", mode: "lines", showlegend: false, hoverinfo: "skip",
                x: tie.x, y: tie.y,
                line: { color: colour, width: 1.1 }, opacity: 0.8,
            });
            traces.push({
                type: "scatter", mode: "lines", name: place(i),
                x: seg.x, y: seg.y,
                line: { color: colour, width: 3 },
                hovertemplate: place(i) + ": %{y:.4f} eV<extra></extra>",
            });
        }

        // Behind the frontier pair: the tie lines, then the levels themselves.
        traces.unshift(
            { type: "scatter", mode: "lines", name: "other levels",
              x: crowd.x, y: crowd.y, text: crowd.text,
              line: { color: th.dim, width: 1.3 },
              hovertemplate: "%{text}: %{y:.4f} eV<extra></extra>" },
        );
        traces.unshift(
            { type: "scatter", mode: "lines", showlegend: false, hoverinfo: "skip",
              x: ties.x, y: ties.y,
              line: { color: th.axis, width: 1 }, opacity: 0.55 },
        );

        const layout = {
            margin: { t: 8, r: 8, b: 40, l: 52 },
            /* NO `height` HERE.  The box owns the height (spectra.css
             * .es-bar-diagram) and the plot fills it, so the figure follows the
             * layout rather than fighting it -- setting both means the CSS box
             * and the library disagree about how tall the figure is. */
            xaxis: {
                // The nodes are all the geometries there are: their values
                // as ticks, no zoom, and slack so the outer dashes show.
                title: { text: "Q (amu½·Å)", font: { size: 11 } },
                tickmode: "array",
                tickvals: cols.map((_, c) => centre(c)),
                ticktext: cols.map(c => c.label),
                range: cols.length
                    ? [cols[0].q - 2 * HALF, cols[cols.length - 1].q + 2 * HALF]
                    : [-1, 1],
                fixedrange: true,
                zeroline: false, showgrid: false,
            },
            yaxis: {
                title: { text: "Energy (eV)", font: { size: 11 } },
                zeroline: false,
                // This axis is free.  Scroll to zoom,
                // drag to pan, double-click to come back.
                fixedrange: false,
            },
            hovermode: "closest",
            dragmode: "pan",
            legend: { orientation: "h", y: 1.14 },
            showlegend: true,
        };

        const config = {
            scrollZoom: true,          // wheel over the plot zooms the energy axis
        };
        // THE ONE CHART THEME'S LAYOUT -- its font, its axes' colours, the
        // card showing through -- under this diagram's own keys.
        return { traces: traces, layout: root.molbuilder.themedLayout(layout),
                 config: config, curves: curves };
    }

    // ----- Mode-animation viewer (web/spectra.md § 4) ----------
    //
    // The concealed VibrationView module (vibrationview.md) renders the
    // equilibrium structure inside #mode-viewer and animates the selected
    // mode -- it owns the loop that adds the eigenvector displacement times
    // cos(phase) to each atom's equilibrium position every frame.  Spectra
    // just hands it the geometry + mode via vib.showMode; it never touches a
    // raw viewer.
    //
    // Geometry source: the result's own structure, `r.structure`, in the
    // user order (engines/vibration.md § 6.10, part 1; works after page
    // reload).
    //
    // The mode's shape is faithful: eigenvector_display carries the
    // directions and relative sizes, rescaled so its largest absolute
    // component is 1, so every mode reaches the same peak on screen; the
    // physical sizes take eigenvector_canonical, Σ_k m_k|L_k|² = 1
    // (web/spectra.md § 4.1).

    /* ── How big a vibration actually is (web/spectra.md § 4.1;
     *    web/vibrationview.md § 12.2) ──────────────────────────────────────
     *
     * The eigenvector fixes the SHAPE of the motion and not its size: its overall
     * scale is arbitrary until something fixes it. Two things can:
     *
     *   DISPLAY   the largest-moving atom swings by whatever the slider says.
     *             A drawing choice, using the display-normalised eigenvector
     *             (max|L| = 1, dimensionless), so the amplitude is in angstrom.
     *
     *   PHYSICAL  the atoms swing by as much as they do. The size comes from the
     *             mode's own frequency, using the mass-weighted eigenvector
     *             (Σ mᵢ|Lᵢ|² = 1, so L is in amu⁻½) — and the amplitude is then
     *             in amu½·Å, which is why the two can never share a slider.
     *
     *         zero-point   Q = √(ħ / 2ω)
     *         thermal      Q = √(ħ / 2ω · coth(ħω / 2k_BT))
     *
     *     The thermal form reduces to the zero-point one as T → 0, which is the
     *     check that they are one expression and not two.
     *
     * THE ARITHMETIC IS THE SERVER'S (`vibration`), not the tab's and not
     * the viewer's. VibrationView holds no frequency, no temperature and no
     * physical constant (§ 12.2); it is handed a displacement array and a number
     * and animates their product.
     */

    // BOTH PHYSICAL SIZES ARE SERVED, never computed here (web/spectra.md
    // § 4.1): every mode carries `zero_point_amplitude_amu12_ang`, derived at
    // every serialisation from the one constant in constants.py
    // (vibration.md § 6.3, § 6.6), and `thermal_spread_amu12_ang`, which the
    // load door derives at the temperature this page asked for
    // (`fetchResults` sends it; `_refreshThermal` asks again when it changes,
    // and the temperature is the page's once the answer lands).

    function _physicalAmplitude(modeRow, mode) {
        // An imaginary or zero mode carries null: no physical amplitude, the
        // display form stays.
        const q = Number(modeRow && (mode === "thermal"
            ? modeRow.thermal_spread_amu12_ang
            : modeRow.zero_point_amplitude_amu12_ang));
        return (isFinite(q) && q > 0) ? q : null;
    }

    /* THE ONE CUT (vibrationview.md § 11).
     *
     * A spectra result carries far more than an animation needs; this cut takes
     * the three things it does need.  This is the only function that knows both
     * the shape of a
     * `.spectra.json` and the shape of a mode, which is what keeps VibrationView
     * from ever naming spectra and the server from ever naming VibrationView.
     *
     * When the result holds nothing to animate, the panel stays hidden rather
     * than finding a structure somewhere else: whatever MolView holds on
     * /results is whatever the last inspection installed, and an atom count
     * alone cannot tell two molecules of the same size apart.
     */
    /* ONE SHAPE, ALWAYS, so a caller cannot forget a case:
     *
     *     { ready: false }      nothing to draw — no mode selected, or no
     *                           geometry for it to move
     *     { ready: true, structure, mode, amplitude, norm }
     *
     * Checking `ready` is the only thing to remember.
     */
    function _animationInputs() {
        const nothing = { ready: false };
        const r = state.results;
        if (!r || state.selectedMode == null) return nothing;

        // THE STRUCTURE the result states: the equilibrium geometry, stated
        // with the modes (engines/vibration.md § 6.5) -- none before, and so
        // nothing to draw -- its atoms as MolView's translator reads the
        // server's structure (`geometryOf`, `model/structure.md` § 0.1):
        // this page names no field of it.  The Results tab hands the reader
        // in with the mode viewer.
        const eq = (typeof opts.geometryOf === "function")
            ? opts.geometryOf(r.structure) : null;
        if (!eq || !eq.elements.length
                || eq.positions.length !== eq.elements.length) {
            return nothing;
        }
        const mode = (r.modes || []).find(
            m => m.index_1based === state.selectedMode);
        if (!mode || !Array.isArray(mode.eigenvector_display)) return nothing;

        const hz = Number(mode.frequency_cm1);

        /* WHICH PAIRING (§ 12.2). The array and the amplitude go together: a
         * display eigenvector with an amplitude in angstrom, or a canonical one
         * with an amplitude in amu½·Å. Crossing them would be a correctness
         * bug. */
        const wantPhysical = state.animAmplitudeMode !== "display";
        const physical = wantPhysical
            ? _physicalAmplitude(mode, state.animAmplitudeMode)
            : null;
        const usePhysical = physical !== null
            && Array.isArray(mode.eigenvector_canonical);
        /* THE ATOMS THE DISPLACEMENTS BELONG TO: the free set a file lists
         * (`free_atom_idxs`), else every atom of the structure. */
        const free = Array.isArray(r.free_atom_idxs) ? r.free_atom_idxs : null;

        /* THE TEMPERATURE THE SERVED SPREADS ARE AT -- said back with them
         * (`temperature_k`, web/spectra.md § 4.1): the size and the words
         * naming it come from one answer. */
        const thermalAt = r.temperature_k;
        return {
            ready:     true,
            amplitude: usePhysical ? physical : state.animAmplitude,
            /* HOW FAR THE ATOM THAT MOVES MOST GOES PER UNIT OF THIS
             * PAIRING'S AMPLITUDE, and its nearest neighbour -- served
             * (`swing`, web/spectra.md § 4.2); the page multiplies it by
             * the amplitude it draws and sets the move against that
             * neighbour's distance as a percentage, nothing more. */
            swing:     mode.swing || null,
            physical:  usePhysical,
            norm:      usePhysical
                ? (state.animAmplitudeMode === "thermal"
                    ? "physical, thermal at " + thermalAt + " K"
                    : "physical, zero-point")
                : "display",
            /* THE SAME FACT IN THE OTHER REGISTER.  `norm` is a record: it is
             * stamped into exported files, so it is terse and stable and must not
             * be reworded for looks.  This is what a person reads on screen, and
             * "display" is not English.  Built here, beside its twin, because two
             * spellings of one fact built in two places drift apart. */
            saidPlainly: usePhysical
                ? (state.animAmplitudeMode === "thermal"
                    ? "real size at " + thermalAt + " K"
                    : "real size, at absolute zero")
                : "drawn exaggerated",
            structure: eq,
            mode: {
                index:         mode.index_1based,
                displacements: usePhysical ? mode.eigenvector_canonical
                                           : mode.eigenvector_display,
                basis:         free,
                /* WHICH ATOMS THE MODE BELONGS TO -- {"C": 0.914, "H": 0.086}.
                 * The mode's own sums of each free atom's share the result
                 * states, served by /api/spectra/load
                 * (`vibration.Mode.motion_shares`); this page holds no mass
                 * table.  Absent on a mode that states no shares, so every
                 * reader treats it as optional. */
                share:         mode.motion_share_by_element || null,
                // TEXT, not a number (§ 12.3): the sign carries meaning -- a
                // negative frequency is a saddle point, not a small number -- and
                // deciding that is spectroscopy, not drawing.
                label: "Mode " + mode.index_1based + " · "
                     + (isFinite(hz) ? hz.toFixed(1) : "?") + " cm⁻¹"
                     + (mode.has_imag ? " (imag)" : ""),
            },
        };
    }

    function renderModeViewer() {
        // Top-level entry point.  Called whenever the selection, the
        // results, the size or the pairing change.  Shows / hides the
        // viewer, mounts the VibrationView module lazily (_showMode), and
        // starts (or stops) the animation depending on whether a mode is
        // selected with a non-null eigenvector.
        if (!els.modeViewerWrap) return;

        const inputs = _animationInputs();
        if (!inputs.ready) {
            _stopAnimation();
            // Nothing to draw: hide the panel, since there is nothing to
            // explain.
            els.modeViewerWrap.hidden = true;
            return;
        }
        els.modeViewerWrap.hidden = false;
        _showMode(inputs);
    }

    /* THE LINE UNDER THE BOX, written whole -- its words, how they read and
     * the note a hover shows -- so no write leaves another's note standing. */
    function _sayUnderBox(text, kind, why) {
        if (!els.viewerStatus) return;
        setStatus(els.viewerStatus, text, kind);
        els.viewerStatus.title = why || "";
    }

    /* THE MODE BOX LET GO -- its clock, its surface and the host's markup
     * (vibrationview.md § 8) -- with what the page knew of it, so a box built
     * after starts from nothing.  A disposed panel has none. */
    function _releaseViewer() {
        if (state.vib) { try { state.vib.dispose(); } catch (_) {} }
        state.vib = null;
        state.vibStructure = null;
        state.vibShown = null;
        if (els.modeViewer) els.modeViewer.innerHTML = "";
    }

    /* Mounting is ASYNCHRONOUS (vibrationview.md § 8), so this returns a promise
     * and the callers do not wait on it: the molecule appears when the viewer is
     * built, and a second mode click while that is happening finds the viewer
     * already there.  Nothing is deferred or queued -- the handle a mount returns
     * is live, so there is no not-ready state for a caller to get wrong. */
    async function _showMode(inputs) {
        if (!state.vib) {
            // A build is already running: this click will be picked up when it
            // finishes, because that path re-reads the selection rather than
            // using whatever was current when it started.
            if (state.vibMounting || state.vibUnavailable) return;
            const make = opts.mountVibrationView;
            if (typeof make !== "function") {
                // The page that mounted this inspector did not hand the viewer
                // in.  A module cannot be looked up in a global -- that is the
                // point of it -- so this is a wiring fault, not a missing file.
                state.vibUnavailable = true;
                _sayUnderBox("mode animation unavailable on this page", "muted");
                return;
            }
            state.vibMounting = true;
            els.modeViewer.innerHTML = "";
            let handle = null;
            try {
                handle = await make(els.modeViewer, {
                    amplitude: state.animAmplitude,
                    cycleSec:  1 / state.animSpeed,
                });
            } catch (e) {
                handle = { ok: false, error: (e && e.message) || String(e) };
            }
            state.vibMounting = false;
            // PUT AWAY WHILE IT WAS BEING BUILT: the inspector was disposed
            // during the await (dispose -> IDLE), so the viewer just built is
            // released at once, its window back to the pool, never kept by an
            // inspector that is gone (spectra.md § 4, vibrationview.md § 8).
            if (state.machine === "IDLE") {
                if (handle && handle.ok !== false) {
                    try { handle.dispose(); } catch (_) {}
                }
                return;
            }
            if (!handle || handle.ok === false) {
                state.vibUnavailable = true;
                _sayUnderBox("mode animation unavailable"
                             + (handle && handle.error ? " (" + handle.error + ")" : ""),
                             "muted");
                return;
            }
            state.vib = handle;

            /* THE SELECTION MAY HAVE MOVED while the viewer was being built.
             * `inputs` was worked out before the await, and a mount is slow
             * enough to click through.  Using the stale one would show the mode
             * that was selected when the box first appeared rather than the one
             * chosen since — so the current truth is read again here. */
            const fresh = _animationInputs();
            if (fresh.ready) inputs = fresh;
        }

        /* TWO DOORS, and the slow one only when it is the slow fact
         * (§ 5.1): a new result installs a structure and costs a redraw and a
         * refit; clicking through the modes of one result costs neither, which is
         * why the camera stays put while you browse. */
        const key = JSON.stringify([inputs.structure.elements,
                                    inputs.structure.positions]);
        if (state.vibStructure !== key) {
            state.vib.setStructure(inputs.structure);
            state.vibStructure = key;
            state.vibShown = null;      // a new structure ends the mode (§ 5.1)
        }
        /* The amplitude is set BEFORE the mode, and it belongs to the pairing the
         * cut chose: a display eigenvector wants angstrom, a canonical one wants
         * amu½·Å (§ 12.2).  Amplitude has one home on the handle, so the tab
         * decides the number and the viewer just multiplies. */
        state.vib.setAmplitude(inputs.amplitude, inputs.norm);
        /* THE MODE ONLY WHEN IT CHANGED: shown again it would restart from
         * its peak, so a poll that brings nothing new for it leaves it
         * moving.  A mode the viewer cannot show is said where the swing
         * line would be -- that line would describe motion that is not
         * there (vibrationview.md § 6.3). */
        const shown = JSON.stringify(inputs.mode);
        if (state.vibShown !== shown) {
            if (!state.vib.showMode(Object.assign({ norm: inputs.norm }, inputs.mode))) {
                state.vibShown = null;
                _sayUnderBox("Mode " + inputs.mode.index
                             + " can't be animated: its motion doesn't fit the"
                             + " structure on screen.", "error");
                _syncPlayButton();
                return;
            }
            state.vibShown = shown;
        }
        /* WHICH mode is showing is written into the picture itself (§ 12.3), so
         * it rides into every exported frame.  The line under the box carries
         * what the caption cannot: how big the motion actually is, the number a
         * caption in a paper would have to quote -- written here, by the door
         * that has the viewer's verdict, after every change to the size.
         * While an export runs, the box holds what the export was set to
         * (vibrationview.md § 12), so the line waits with it: the export's
         * end draws both again. */
        if (!state.exporting) _reportSwing(inputs);

        /* IT RUNS UNLESS THE USER STOPPED IT.
         *
         * A vibration is the content here, so a still molecule is a viewer showing
         * nothing: whenever there is a mode to animate, it animates.  The only
         * thing that stops it is someone pressing Pause, and that intent is the
         * TAB's to remember -- `state.animPaused` -- not something to read back
         * off the viewer, because the viewer's clock legitimately stops for
         * reasons that are not the user: installing a new structure ends the mode
         * running against the old one (§ 5.1), and a mode that cannot be shown
         * stops it too.
         *
         * The module still never touches play/pause on its own (§ 9.2).  Deciding
         * that a mode should be moving is policy, and policy is the tab's. */
        if (!state.animPaused) state.vib.play();
        _syncPlayButton();
    }

    function _syncPlayButton() {
        if (!els.animToggle) return;
        els.animToggle.textContent = state.animPaused ? "Play" : "Pause";
    }

    /* ── Saving the animation (vibrationview.md § 12) ───────────────────────
     *
     * The module produces BYTES; where they go is the page's business, and here
     * that is a download.  The viewer is asked for a picture of what is on screen
     * at a size and background the user picked, and for nothing else — the maths,
     * the amplitude and the rate are whatever the animation is already using, so
     * the file cannot disagree with the screen.
     */
    /* ── A mode's frame set (web/spectra.md § 4.3) ─────────────────────────
     *
     * The page writes nothing itself: it asks the person the state the
     * frames sample, the rule and where to save, and the motion toolkit's
     * doors answer (`POST /api/spectra/frameset`,
     * engines/vibration-frames.md § 6).  The animation's amplitude above is a
     * drawing choice and never this input.
     */
    /* WHAT A STATE MEANS FOR EACH MODE (web/spectra.md § 4.3): the load
     * door's answer at it -- ``{state, modes}``, ``state`` the state it
     * computed at and each mode's ``frameset`` -- or ``{refused}``, the
     * door's refusal of the state in its words, or null when it did not
     * answer for this file.  The page's own results are left as they are. */
    async function _askFrameSet(asked) {
        const path = state.fileState.path;
        if (!path || !state.fileState.results) return null;
        // THE DIALOG'S STATE IN ITS OWN ASK ALONE (web/spectra.md § 4.3,
        // § 7): never carried on the tab's later loads, which a state the
        // door refuses would turn into refusals.
        const a = (await fetchResults(path, undefined, undefined,
                                      { frameset_state: asked })).answer;
        if (path !== state.fileState.path) return null;
        if (!a.ok) return a.body ? { refused: a.error } : null;
        return { state: a.body.results.frameset_state,
                 modes: a.body.results.modes || [] };
    }

    /* A STATE'S ARGUMENTS AS ONE KEY, whatever their order -- what the
     * door said back is compared with what the box holds by it. */
    const _stateKey = (s) => s
        ? JSON.stringify(Object.keys(s).sort().map(k => [k, Number(s[k])]))
        : "";

    /* THE DIALOG'S STATES (web/spectra.md § 4.3's table), the one list the
     * dialog's choice, the fields it shows and what it reads come from:
     * each state's label and fields -- each field, the argument the doors
     * take it as, and its name.  What a value may be is the doors' to say
     * (`vibration_frames.read_state_ask`): the dialog shows their refusal. */
    const _DIALOG_STATES = {
        thermal: { label: "Thermal", fields: [
            { field: "temperature", arg: "temperature_k",
              words: "the temperature" }] },
        quanta: { label: "n quanta", fields: [
            { field: "quanta", arg: "quanta", words: "the quanta" }] },
    };
    /* Every field a state shows, once: what a change of state shows or
     * hides. */
    const _STATE_FIELDS = [...new Set(Object.values(_DIALOG_STATES).flatMap(
        s => s.fields.map(f => f.field)))];
    /* The fields the state in ``v`` asks. */
    const _fieldsAsked = (v) => (_DIALOG_STATES[v.state] || {}).fields || [];
    /* The names of the fields the state in ``v`` shows: those it asks. */
    const _fieldsShown = (v) => new Set(_fieldsAsked(v).map(f => f.field));

    /* THE STATE THE DIALOG'S FIELDS NAME: its arguments as typed, the
     * doors judging each -- or, while a field it asks is empty, ``{why}``,
     * naming the first: an empty field names no state to ask. */
    function _dialogState(v) {
        const out = {};
        for (const f of _fieldsAsked(v)) {
            const x = _numberOf(v[f.field]);
            if (x === null) return { why: "type " + f.words };
            out[f.arg] = x;
        }
        return out;
    }

    async function onWriteFrameSet() {
        const r = state.results;
        const path = state.fileState && state.fileState.path;
        const mode = r && state.selectedMode != null
            ? (r.modes || []).find(m => m.index_1based === state.selectedMode)
            : null;
        if (!mode || !path) {
            setStatus(els.framesetStatus,
                      "select a mode of a result opened from the tree first",
                      "muted");
            return;
        }
        // THIS MODE'S LARGEST ZERO-POINT ATOM MOVE, as the record states it
        // (`largest_zero_point_move_ang`, engines/vibration-record.md § 3),
        // beside the outermost move it is compared with.
        const zp = mode.largest_zero_point_move_ang != null
            ? Number(mode.largest_zero_point_move_ang) : null;
        const held = state.fileState.results || {};
        // THE RECORD'S TEMPERATURE, which the box starts at.
        const recordT = held.thermo && held.thermo.temperature_K != null
            ? Number(held.thermo.temperature_K) : null;
        // THE FRAME COUNTS THE DOORS OFFER, served with the load, the
        // default first (`vibration.OFFERED_NODES`, § 4.3).
        const RULES = (K.frameset_nodes || []).map(String);
        // EACH BOX'S LABEL, served with the load by the argument the doors
        // take its value as -- the words the routes' refusals name the box
        // by (`blueprints.spectra.FRAMESET_BOXES`, § 4.3).
        const BOXES = K.frameset_boxes || {};
        // WHAT THE DOOR SAID OF THIS MODE: ``{state, f}``, the state it
        // computed at and the mode's ``frameset`` there.
        const saidOf = (answer) => {
            const m = (answer.modes || []).find(
                x => x.index_1based === mode.index_1based);
            return m && m.frameset ? { state: answer.state, f: m.frameset }
                                   : null;
        };
        // WHAT THE STATE MEANS FOR THIS MODE, the door's (§ 4.3's table),
        // each part in the server's words, the page adding the capital and
        // the stop: the state in the set's words (``state``), what it holds
        // -- its quanta and its spread against its zero-point amplitude
        // (``holds``) -- how far the outermost frames move an atom for the
        // frame count chosen (``outermost_words``), beside this mode's
        // largest zero-point move, the record's; and what its straight line
        // does to each bond (``straight_line_stretch``: the sentence where a
        // straight-line stretch exceeds its bond's zero-point width).
        const sentence = (s) => s.charAt(0).toUpperCase() + s.slice(1);
        const meaning = (said, nodes) => {
            const f = said && said.f;
            const move = f && f.outermost_words
                ? f.outermost_words[nodes] : null;
            if (!f || !f.state || move == null) return "";
            const head = sentence(f.state) + ".  " + sentence(f.holds) + ".";
            const bonds = f.straight_line_stretch
                ? f.straight_line_stretch[nodes] : null;
            // THE SERVER'S SENTENCES AS EVERY PLACE DRAWS THEM (ui-contract
            // § 12.1): the dialog takes text, so the words go in drawn.
            return dom.wordsText(head + "  " + sentence(move)
                + (zp !== null ? "; this mode's largest zero-point move is "
                   + zp.toFixed(4) + " Å." : ".")
                + (bonds ? "  " + sentence(bonds) + "." : "")
                + (f.beyond_harmonic ? "  Note: " + f.beyond_harmonic + "."
                                     : ""));
        };
        // THE DOOR'S REFUSAL OF A STATE, in its words -- ``{state, words}``
        // for the last state it refused: the dialog's *Next* waits on it
        // while that state is the one the fields name.
        let refusal = null;
        const refusedNow = (named) => (refusal && !named.why
            && _stateKey(refusal.state) === _stateKey(named))
            ? refusal.words : null;
        // THE DIALOG STARTS THERMAL, ITS BOX AT THE RECORD'S TEMPERATURE,
        // every time (web/spectra.md § 4.3) -- the door asked again there
        // when the page holds its numbers at another state; a result that
        // states none starts it empty.
        const start = recordT === null ? null : { temperature_k: recordT };
        let said = null;
        if (start !== null) {
            said = _stateKey(held.frameset_state) === _stateKey(start)
                ? saidOf({ state: held.frameset_state, modes: held.modes })
                : (await _askFrameSet(start).then(a => a && saidOf(a)));
        }
        const { askFields } = await import("/static/lib/dialog.js");
        const { chooseSavePath } = await import(
            "/static/lib/projects/dialogs.js");
        let timer = null, inBox = start, nodesNow = RULES[0];
        // EACH STATE'S FIELDS SHOWN FOR IT ALONE (`_DIALOG_STATES`), from the
        // first: the dialog opens thermal.
        const opening = _fieldsShown({ state: "thermal" });
        const asked = await askFields({
            title: "Mode " + mode.index_1based + " as a frame set",
            hint: "The state of the motion the frames sample: thermal at a "
                + "temperature -- the junction's, or for a mode pumped at "
                + "random moments its effective temperature -- or n quanta "
                + "exactly.  Each frame's weight is the state's own rule's.",
            fields: [
                { name: "state", label: "State", value: "thermal",
                  options: Object.entries(_DIALOG_STATES).map(
                      ([key, s]) => [key, s.label]) },
                { name: "quanta", label: BOXES.quanta, type: "number",
                  attrs: { min: "0", step: "1" }, value: "1",
                  hidden: !opening.has("quanta") },
                { name: "temperature", label: BOXES.temperature_k,
                  type: "number", attrs: { min: "0", step: "any" },
                  value: recordT == null ? "" : recordT,
                  hidden: !opening.has("temperature") },
                { name: "nodes", label: "Frames", value: RULES[0],
                  options: RULES.map(n => [n, n]) },
            ],
            note: said ? meaning(said, nodesNow) : "",
            validate: (v) => _dialogState(v).why
                || refusedNow(_dialogState(v)),
            // THE NOTE SPEAKS ONLY OF THE STATE THE FIELDS HOLD: another
            // rule is said from what the door already answered there; a
            // state changed asks the door again once the typing pauses,
            // and an answer for a state no longer in the fields is never
            // said.
            onInput: (v, { setNote, show }) => {
                const on = _fieldsShown(v);
                for (const name of _STATE_FIELDS) show(name, on.has(name));
                nodesNow = v.nodes;
                clearTimeout(timer);
                const named = _dialogState(v);
                inBox = named.why ? null : named;
                const now = said && _stateKey(said.state) === _stateKey(inBox);
                setNote(now ? meaning(said, nodesNow)
                            : (refusedNow(named) || ""));
                if (inBox === null || now || refusedNow(named)) return;
                const asking = inBox;
                timer = setTimeout(async () => {
                    const got = await _askFrameSet(asking);
                    if (_stateKey(asking) !== _stateKey(inBox)) return;
                    // A STATE THE DOORS REFUSE, said in their words.
                    if (got && got.refused) {
                        refusal = { state: asking,
                                    words: dom.wordsText(got.refused) };
                        setNote(refusal.words);
                        return;
                    }
                    const fresh = got && saidOf(got);
                    if (!fresh || _stateKey(fresh.state) !== _stateKey(inBox))
                        return;
                    said = fresh;
                    setNote(meaning(said, nodesNow));
                }, 250);
            },
            confirmLabel: "Next",
        });
        clearTimeout(timer);
        if (!asked) return;
        const frameState = _dialogState(asked);
        // MANY QUANTA ARE ASKED TO CONFIRM (the user, 2026-11-24): where the
        // door says the state's quanta put more than 1 eV into the
        // mode (`vibration_frames.HARMONIC_LIMIT_EV`), the person decides;
        // nothing is refused.
        const block = (said && _stateKey(said.state) === _stateKey(frameState))
            ? said.f
            : await _askFrameSet(frameState).then(a => (a && saidOf(a) || {}).f);
        if (block && block.beyond_harmonic) {
            const go = await root.molbuilder.warningModal.confirm({
                title: "Mode " + mode.index_1based + " holds many quanta",
                body: [dom.wordsText(block.beyond_harmonic) + ".",
                       "The set is written as asked if you go on."],
                confirmLabel: "Write anyway",
            });
            if (!go) {
                setStatus(els.framesetStatus, "not written", "muted");
                return;
            }
        }
        let out;
        // THE SUFFIX A STRUCTURE IS WRITTEN UNDER, the projects door's
        // (the server's pairing rule), read when asked.
        const ext = window.molbuilder.projects.pairedSuffix();
        try {
            out = await chooseSavePath({
                title: "Save the frame set where?",
                nameTitle: "Save the frame set as",
                initial: "mode" + mode.index_1based,
                hint: "The set is written as two files: the name with "
                    + ext + ", and with "
                    + window.molbuilder.projects.sidecarSuffix()
                    + " beside it.",
                ext: ext,
            });
        } catch (exc) {
            setStatus(els.framesetStatus, String(exc.message || exc), "error");
            return;
        }
        if (!out) return;
        setStatus(els.framesetStatus, "writing the frame set…", "muted");
        // THE ONE READER (ui-contract.md § 12).
        const a = await root.molbuilder.server.ask("/api/spectra/frameset", {
            method: "POST",
            body: Object.assign({
                path: String(path),
                mode: mode.index_1based,
                nodes: Number(asked.nodes), out: out }, frameState),
        });
        if (!a.ok) {
            setStatus(els.framesetStatus, a.error, "error");
            return;
        }
        const body = a.body;
        /* THE FOLDER WRITTEN INTO, ANNOUNCED (web/projects.md § 2) by its
         * absolute path, the one spelling every subscriber compares
         * (`projects/state.js` folderKey): whoever shows it -- the sidebar,
         * the run history -- follows it. */
        const projects = window.molbuilder && window.molbuilder.projects;
        if (projects && typeof projects.publishFolderChanged === "function") {
            projects.publishFolderChanged(
                root.molbuilder.path.dirname(body.written));
        }
        // IN THE WORDS THE COMMAND LINE PRINTS, the server's one wording
        // (`vibration_frames.ModeFrames.frame_lines`): each frame named as
        // every message names one, then the bond check's numbers
        // (``straight_line_stretch``) -- its sentence among what was said.
        const lines = ["wrote " + body.path, sentence(body.holds) + "."]
            .concat(body.lines,
                    body.straight_line_stretch
                        ? [sentence(body.straight_line_stretch) + "."]
                        : [],
                    body.said);
        setStatus(els.framesetStatus, lines.join("\n"),
                  body.said.length ? "warn" : "muted");
    }

    async function onExportAnimation() {
        if (state.exporting) return;
        // NOT guarded on having a viewer: a button that silently does nothing is
        // worse than one that says why.  With no mode showing, the export door
        // answers "no mode is showing, so there is nothing to export", and the
        // catch below puts that where the user is looking.
        if (!state.vib) {
            setStatus(els.animExportStatus,
                      "no mode is showing, so there is nothing to export", "muted");
            return;
        }
        const controller = new AbortController();
        state.exporting = controller;
        if (els.animExportBtn)    els.animExportBtn.disabled = true;
        if (els.animExportCancel) els.animExportCancel.hidden = false;

        const px = (el, fallback) => {
            const v = parseInt(el && el.value, 10);
            return Number.isFinite(v) && v > 0 ? v : fallback;
        };
        try {
            const out = await state.vib.exportAnimation({
                format:     (els.animExportFormat && els.animExportFormat.value) || "png-zip",
                width:      px(els.animExportWidth, 1600),
                height:     px(els.animExportHeight, 1200),
                background: (els.animExportBackground && els.animExportBackground.value) || undefined,
                cycles:     px(els.animExportCycles, 1),
                signal:     controller.signal,
                onProgress: (fraction, label) => {
                    setStatus(els.animExportStatus,
                              Math.round(fraction * 100) + "% — " + label, "muted");
                },
            });
            _download(out.blob, out.filename);
            // Say what was actually saved. The amplitude means nothing without
            // the normalization beside it (§ 12.2), so both are shown or neither.
            setStatus(els.animExportStatus,
                      "saved " + out.filename + " — " + out.meta.frames + " frames, "
                      + out.meta.normalization, "ok");
        } catch (e) {
            // A CANCEL is the user getting what they asked for, so it is not
            // an error and should not be dressed as one -- told by the mark
            // the person's Cancel set, never by the words (overview.md § 5).
            const msg = (e && e.message) || "the export failed";
            setStatus(els.animExportStatus, msg,
                      controller.signal.aborted ? "muted" : "error");
        } finally {
            state.exporting = null;
            if (els.animExportBtn)    els.animExportBtn.disabled = false;
            if (els.animExportCancel) els.animExportCancel.hidden = true;
            // The box has let in what waited for the export: the line under
            // it, held meanwhile, says what it now draws.
            renderModeViewer();
        }
    }

    function onExportCancel() {
        if (state.exporting) state.exporting.abort();
    }

    /* The page owns the destination, so the page makes the link. The module never
     * touches one: it hands back bytes and a suggested name (§ 12). */
    function _download(blob, filename) {
        // THE FILE LAYER'S ONE DOWNLOAD (`projects.download`): where files
        // may go is the projects module's.
        window.molbuilder.projects.download(filename, blob);
    }

    /* "91% C, 9% H" from {"C": 0.914, "H": 0.086}.
     *
     * BIGGEST FIRST, sorted here rather than trusted from the wire: the server
     * builds the object in that order, but JSON serialisation sorts keys
     * alphabetically, so C would lead H whatever the physics said.
     *
     * Anything under 1% is dropped rather than printed as "0%", which is what
     * rounding would make of the sulphur that barely moves in a C–H stretch.  A
     * dropped element is a truer statement than a zero: it says the mode is not
     * about that atom, which is exactly what a 0.2% share means.
     */
    function _sayComposition(share) {
        if (!share || typeof share !== "object") return "";
        const parts = Object.keys(share)
            .map(el => ({ el: el, pct: Math.round(100 * Number(share[el])) }))
            .filter(p => p.pct >= 1)
            .sort((a, b) => b.pct - a.pct)
            .map(p => p.pct + "% " + p.el);
        return parts.join(", ");
    }

    /* THE LINE UNDER THE VIEWER, in words rather than symbols.
     *
     * A quantity that does not say what it measured cannot be used, so the
     * line is a sentence, and each clause answers one question (spectra.md
     * § 4.2):
     *
     *   the motion is 91% C, 9% H · nothing moves further than 0.173 Å from
     *   rest, 16% of that atom's bond · drawn exaggerated
     *   └── whose mode ──────────┘   └──── how big, against a yardstick ───┘
     *                                                        └ is it real? ┘
     *
     * WHOSE MODE, FIRST.  A reader wants to know they are looking at a ring
     * stretch before they are told how far it swings.
     *
     * A BOUND, NOT A SUBJECT.  The size clause says "nothing moves further than"
     * rather than naming the busiest atom, and that wording is deliberate: the
     * furthest-moving atom is a hydrogen in almost every mode (in all 12 of
     * the carried methanol's, web/spectra.md § 4.2), because a light atom
     * travels furthest for the same energy.  "H moves 0.03 Å" therefore reads
     * as a claim that the mode is a hydrogen motion -- which the C–O stretch
     * disproves, 42% C and 36% O while its hydrogens move furthest.  What the
     * number honestly is, is a ceiling: every atom in the picture stays
     * inside it.
     *
     * THE NUMBERS ARE SERVED (`swing`, web/spectra.md § 4.2): how far the
     * atom that moves most goes per unit of the pairing's amplitude, and its
     * nearest neighbour's distance and word; the page multiplies by the
     * amplitude it draws and divides the move by that distance for the
     * percentage.
     *
     * FROM REST: to one extreme, not the sweep between them, so an atom covers
     * twice this between extremes.  THE YARDSTICK: a percentage of that atom's
     * own bond, because 0.17 Å is a number and "a sixth of a bond" is a picture
     * -- its own bond, since a C–H bond is short and an Au–Au contact is long.
     * IS IT REAL: exaggerated is a drawing convention and the two physical
     * settings are measurements, which is the one thing a reader must not get
     * wrong about a number quoted from this panel.
     */
    function _reportSwing(inputs) {
        if (!els.viewerStatus) return;
        const served = inputs.swing;
        if (!served) return;
        const swing = inputs.amplitude * (inputs.physical
            ? served.largest_move_per_q : served.largest_move_per_display);

        let text = "";
        let why  = "";

        /* WHAT THE MODE IS, before how big it is drawn -- and the order is the
         * point.  A reader wants to know they are looking at a ring stretch
         * before they are told how far it swings. */
        const composition = _sayComposition(inputs.mode.share);
        if (composition) {
            text += "the motion is " + composition + " · ";
            why  += "Each element's share of the mode: its part of the "
                  + "mass-weighted motion (mᵢ|Lᵢ|² over the total), which is how "
                  + "a mode is assigned to the atoms it belongs to. ";
        }

        text += "nothing moves further than " + swing.toFixed(3)
              + " Å from rest";
        why  += "The distance is a ceiling over every atom: the furthest-moving "
              + "one gets this far from its rest position and all the others move "
              + "less. It is measured to one extreme of the swing, so an atom "
              + "covers twice this between extremes.";

        if (served.nearest_neighbour_ang) {
            const share = 100 * swing / served.nearest_neighbour_ang;
            text += ", " + (share < 1 ? "<1" : Math.round(share))
                  + "% of that atom's " + served.nearest_word;
            why  += " The percentage compares it with that atom's own "
                  + "nearest-neighbour distance — the bond it hangs from — "
                  + "because a displacement means nothing except beside a bond "
                  + "length. The atom is deliberately not named: it is usually a "
                  + "hydrogen whatever the mode is, since the lightest atom "
                  + "travels furthest for a given energy, so naming it would "
                  + "suggest the mode belongs to it when it does not.";
        }

        text += " · " + inputs.saidPlainly;
        _sayUnderBox(text, "muted", why);
    }

    /* THE VIEWS OF ONE SELECTION.
     *
     * The modes table and the electronic structure describe the selected
     * mode, the thermochemistry the whole run.  As tabs they share one
     * position, and the selection is what moves; the mode's animation stands
     * beside them, held in view where the card has room for two columns
     * (spectra.md § 3, § 4).
     *
     * SELECTING A MODE DOES NOT SWITCH TAB.  Every view updates underneath;
     * the reader stays where they were looking.  A click that yanks the view
     * away is the same as losing your place.
     *
     * A chart drawn while its tab was hidden sees its box come back by
     * itself, through lib/plot-box.js.  The tabs are the one tab strip's
     * (`lib/tab-strip.js`, ui-contract.md § 4.1), which owns which is shown.
     */

    function _stopAnimation() {
        // Not the user's doing -- there is simply nothing to animate -- so the
        // Pause INTENT is left alone and the motion resumes when a mode returns.
        if (state.vib && typeof state.vib.pause === "function") {
            try { state.vib.pause(); } catch (_) {}
        }
    }

    function onAnimAmplitudeChange() {
        const v = parseFloat(els.animAmplitude.value);
        if (Number.isFinite(v)) state.animAmplitude = v;
        if (els.animAmplitudeVal)
            els.animAmplitudeVal.textContent = v.toFixed(2) + " Å";
        // A live knob (vibrationview.md § 9.2), through the one door that
        // sets the box's size and rewrites the line under it -- the mode is
        // not shown again, so dragging never restarts the animation.
        renderModeViewer();
    }
    /* Switching between the two ways of asking "how big" (§ 12.2).
     *
     * The slider disappears for the physical pairings, because there is nothing
     * to slide: the size follows from the frequency.  What replaces it is a
     * readout of what that size came out as, which is the number a caption would
     * have to quote. */
    function onAmplitudeModeChange() {
        state.animAmplitudeMode = els.animAmplitudeMode.value || "display";
        const physical = state.animAmplitudeMode !== "display";
        if (els.animAmplitudeRow)  els.animAmplitudeRow.hidden  = physical;
        if (els.animTemperatureRow)
            els.animTemperatureRow.hidden = state.animAmplitudeMode !== "thermal";
        renderModeViewer();
    }

    /* Only the SIZE changes with temperature -- the eigenvector is the same one
     * -- so this is a live amplitude write and not a new mode.  Re-showing the
     * mode would restart the cycle from its peak, which on a number box means
     * restarting once per keystroke while somebody types "298".
     *
     * THE SIZE AT THE NEW TEMPERATURE IS THE SERVER'S (web/spectra.md § 4.1):
     * the load door is asked again with the temperature as typed -- the
     * server judges it (`oscillator.checked_temperature_k`) -- and what it
     * says of each mode's spread replaces what the page holds, the file not
     * having changed, so nothing else is repainted; the temperature is the
     * page's once the answer lands, and a refusal is said under the box in
     * the server's words, the temperature kept as it was.  An empty box asks
     * nothing.  Debounced, so typing "298" asks once. */
    function onTemperatureChange() {
        const t = _numberOf(els.animTemperature.value);
        if (t === null) return;
        clearTimeout(state.lifecycle.thermalTimer);
        state.lifecycle.thermalTimer = setTimeout(() => {
            state.lifecycle.thermalTimer = null;
            _refreshThermal(t);
        }, 250);
    }

    async function _refreshThermal(t) {
        const path = state.fileState.path, held = state.fileState.results;
        // NO FILE ON SCREEN YET -- a load on its way -- nothing to ask it
        // of, and nothing written: the box keeps what was typed, and the
        // load, its answer drawn, asks it (`_askTypedTemperature`).
        if (!path || !held || !Array.isArray(held.modes)) return;
        // ITS OWN ASK, in the lifecycle bucket: a newer temperature aborts
        // it, and dispose (`transition("IDLE")`); a load lets it run on, its
        // answer laid only while its file is the one on screen.
        if (state.lifecycle.thermalAbort) state.lifecycle.thermalAbort.abort();
        const asked = new AbortController();
        state.lifecycle.thermalAbort = asked;
        const a = (await fetchResults(path, asked.signal,
            Object.assign(_askOf(), { temperature_k: t }))).answer;
        if (state.lifecycle.thermalAbort === asked)
            state.lifecycle.thermalAbort = null;
        if (a.aborted || path !== state.fileState.path) return;
        // A REFUSAL IN THE SERVER'S WORDS, under the box; a passing trouble,
        // the watch says.
        if (!a.ok) {
            if (a.body) _sayUnderBox(a.error, "warn");
            return;
        }
        state.animTemperature = t;
        const body = a.body;
        // INTO THE RESULTS ON SCREEN NOW: a poll may have replaced the ones
        // held when this ask left.
        const now = state.fileState.results;
        if (path !== state.fileState.path || !now || !Array.isArray(now.modes)
            || !body.results || !Array.isArray(body.results.modes)) return;
        now.temperature_k = body.results.temperature_k;
        body.results.modes.forEach((m, i) => {
            if (now.modes[i]) {
                now.modes[i].thermal_spread_amu12_ang = m.thermal_spread_amu12_ang;
            }
        });
        // The size and the label naming its setting go together, so a saved
        // animation says the temperature it was drawn at (vibrationview.md
        // § 6.1) -- set, with the line under the box, by the one door.
        renderModeViewer();
    }

    /* Speed sets how long ONE OSCILLATION takes, not a frame rate: a cycle is a
     * second by default, so 2x is half a second (vibrationview.md § 10.1).
     * Smoothness is a separate knob the viewer owns, which is why asking for a
     * faster wobble here cannot make it stutter. */
    function onAnimSpeedChange() {
        const v = parseFloat(els.animSpeed.value);
        if (!Number.isFinite(v) || v <= 0) return;
        // ONE home: the multiplier the slider shows and the preferences persist.
        // How long a cycle takes is 1/that, worked out where it is handed over
        // rather than stored beside it as a second copy that can drift.
        state.animSpeed = v;
        if (els.animSpeedVal) els.animSpeedVal.textContent = v.toFixed(1) + "×";
        if (state.vib) { try { state.vib.setCycleSec(1 / v); } catch (_) {} }
    }
    function onAnimToggle() {
        if (!state.vib) return;
        // The button sets the INTENT; the viewer follows it.  Toggling off what
        // the viewer happens to be doing would make the button mean "resume
        // whatever state you drifted into" rather than "I want this stopped".
        state.animPaused = !state.animPaused;
        try {
            if (state.animPaused) state.vib.pause();
            else                  state.vib.play();
        } catch (_) {}
        _syncPlayButton();
    }

    // ----- Spectrum chart --------------------------------------
    //
    // Draws frequency (cm⁻¹) against EVERY channel the run computed --
    // one stacked panel each, sharing the frequency axis (the chart's
    // own contract, docs/web/spectrumchart.md).
    /* THE SPECTRUM CHART IS A MODULE.
     *
     * The traces, the palette, the envelope, the click tolerance and the
     * width watcher live behind one door in
     * lib/spectrumchart/, whose contract is docs/web/spectrumchart.md. What is
     * left in this file is what the CONTRACT says belongs to a tab: the modes,
     * the selection, and the broadening the user typed.
     *
     * The mount is asynchronous and happens once. `chartReady` is the promise of
     * it, so callers can queue work against a chart that is still arriving
     * without any of them having to know whether it has.
     */
    let chart = null;
    let chartReady = null;

    /* Do something with the chart once it exists, whether it exists yet or not. */
    function _withChart(fn) {
        if (chart) { fn(chart); return; }
        if (chartReady) chartReady.then(handle => { if (handle) fn(handle); });
    }

    /* The two channels the chart draws, declared once.  Raman in the upper
     * panel, IR ("down") in the lower one: both peak at the same
     * frequencies, so one panel would make them collide. */
    /* THE IR AXIS IS AN ABSORPTION INDICATOR ON AN ARBITRARY SCALE, and
     * that is the honest label rather than a compromise.
     *
     * An IR spectrum is read as absorption, not as the km/mol a
     * calculation reports.  A TRUE absorbance or transmittance axis is
     * Beer-Lambert -- it needs a concentration and a path length, which
     * a computed gas-phase spectrum does not have, so any calibrated
     * axis here would encode a sample nobody measured.  "Arbitrary
     * units" is the convention that says exactly this, and it is what
     * every uncalibrated computed spectrum in the literature carries:
     * the band POSITIONS and their RELATIVE heights are the result; the
     * absolute scale is not claimed.
     *
     * So the lane is normalised to its own strongest band and the axis
     * says arb. units.  The measured km/mol is untouched and still
     * appears in the readout, the modes table and the CSV export --
     * nothing about the number is lost, only the pretence that the
     * height means a transmittance. */
    const CHART_CHANNELS = [
        // "Raman", not "Raman activity": the lane draws PySCF's activity or
        // SIESTA's strength at a laser, and the column beside it names
        // which (web/spectra.md § 3.3).
        // `tags`: what the lane's bands and curve are in the chart table
        // (data/chart_table.toml), for the chart's own Export.
        { key: "raman", label: "Raman",           unit: "Å⁴/amu", direction: "up",
          tags: { sticks: "raman_strength", curve: "raman_curve" } },
        { key: "ir",    label: "IR absorption",   unit: "arb. units",
          valueUnit: "km/mol", direction: "down", relative: true,
          tags: { sticks: "ir_intensity", curve: "ir_curve" } },
    ];

    /* A CHART'S OWN EXPORT (web/results.md § 1.2): ``chart`` its name in the
     * chart table, drawn from the file on screen; ``chosen()`` what the
     * person chose that it is of, read as a button is pressed; ``more`` --
     * a chart whose data Plotly does not hold -- its ``data`` and
     * ``picture``. */
    function _exported(chart, chosen, more) {
        return Object.assign({ chart: chart,
                               path: () => state.fileState.path || "",
                               chosen: chosen }, more || {});
    }

    /* WHAT DECIDES THE SPECTRUM'S NUMBERS, for its own Export: the width
     * and the floor the person set, and the views the load answered with --
     * the infrared, its direction and partition; the Raman at a laser, its
     * laser, width and direction -- only where it did.  Each direction in
     * the words the view serves (`direction_words`), the one way every
     * note, column and paragraph names it (web/spectra.md § 3.2). */
    function _spectrumChosen() {
        const r = state.results || {};
        return Object.assign({
            fwhm_cm1: state.broadeningFWHM || 0,
            display_floor_percent: Number(
                els.displayFloor && els.displayFloor.value) || 0,
        }, r.infrared ? { infrared: { direction: r.infrared.direction_words,
                                      partition: r.infrared.partition } } : {},
           r.raman ? { raman: { laser_nm: r.raman.laser_nm,
                                // ONE WIDTH WHERE THE STAGES SHARE IT, EACH
                                // STAGE'S BY NAME WHERE THEY DIFFER, as the
                                // table serves them (web/spectra.md § 3.3).
                                broaden_ev: _ramanAlike(r, "broaden_ev")
                                    ?? r.raman_stages.each.broaden_ev,
                                direction: r.raman.direction_words } } : {});
    }

    /* WHAT THE SPECTRUM DRAWS, as its own Export takes it, read through the
     * sealed chart's one door: each lane this page declared, its bands and
     * curve tagged as its row says; a lane that draws no band -- not
     * computed, or the mode positions alone -- holds nothing to export. */
    function _spectrumData(handle) {
        const curves = [];
        handle.drawn().lanes.forEach((lane) => {
            const c = CHART_CHANNELS.find((ch) => ch.key === lane.key);
            if (!c || !lane.sticks.y.some((v) => v !== null)) return;
            curves.push({ tag: c.tags.sticks, name: c.label + " bands",
                          hidden: false, x: lane.sticks.x, y: lane.sticks.y });
            if (lane.curve) {
                curves.push({ tag: c.tags.curve, name: c.label + " curve",
                              hidden: false, x: lane.curve.x, y: lane.curve.y });
            }
        });
        return { curves: curves, marks: [] };
    }

    function _chartModes(modes) {
        // The tab's record in the shape the chart takes: one value per
        // CHANNEL, plus the activity class decided server-side.  `cls` is
        // read, never computed here -- the threshold that separates a
        // band from numerical residue lives in spectra/activity.py, and a
        // second copy of it in the viewer could not be tested against a
        // real run.
        return (modes || []).map(m => ({
            index:     m.index_1based,
            freq:      m.frequency_cm1,
            values: {
                raman: Number.isFinite(_ramanOf(m)) ? _ramanOf(m) : null,
                ir: Number.isFinite(_irOf(m)) ? _irOf(m) : null,
            },
            cls:       m.activity_class,
            imaginary: !!m.has_imag,
        }));
    }

    // ----- Thermochemistry panel (the result's `thermo`;
    //       web/spectra.md § 3.1) -------
    //
    // The DECK computes, this panel draws, and it DERIVES NOTHING
    // (web/spectra.md § 3): the headline, the regime sentence and the
    // T-grid arrays are read off `results.thermo`, and the electronic
    // reference is the file's own equilibrium energy -- PySCF's SCF
    // energy, zero on a route that reports none (SIESTA), whose numbers
    // are then the vibrational contributions alone.
    //
    // THE LABELS FOLLOW THE REGIME: `rrho` is the full gas-phase answer
    // (H, S, G); `vibrational-only` -- any atom held, and every SIESTA
    // result -- is the vibrational part (ZPE + U_vib, S_vib, F_vib), and
    // no pressure enters it (engines/vibration.md § 4.7).
    //
    // Tab-owned Plotly, same rules as the ES level diagram: colours
    // by role from the one chart theme (`_esTheme`, `lib/plot-theme.js`),
    // its layout through `themedLayout`, NO `height` in the layout (the
    // .thermo-chart box owns it).  The panel mounts on /results alone, which
    // loads Plotly (web/spectra.md, *In short*).
    // Hartree in kcal/mol is `K.hartree_kcal_mol`, served with the
    // results (see `K`).

    function renderThermoPanel(results) {
        const th   = (results && results.thermo) || {};
        const grid = th.grid || {};
        const T    = grid.temperatures_K || [];
        const has  = T.length > 0;
        if (els.thermoTabBtn) els.thermoTabBtn.hidden = !has;
        if (!has) {
            // A run that has not reached the thermo stage yet.  If the
            // user was ON the tab when such a run loaded, land them
            // somewhere real.
            if (state.modeStrip && state.modeStrip.active() === "thermo") {
                state.modeStrip.select("table");
            }
            return;
        }
        const rrho = th.regime === "rrho";
        const eq = results.equilibrium || {};
        const eElec = Number.isFinite(eq.scf_energy_eh) ? eq.scf_energy_eh : 0;
        const kcal = (eh) => eh * K.hartree_kcal_mol;
        const calK = (ehk) => ehk * K.hartree_kcal_mol * 1000.0;

        // --- The words: headline numbers + the writer's own note --------
        if (els.thermoNote) {
            const bits = [];
            const zpe = "ZPE " + Number(th.zpe_eh).toFixed(6) + " Eh ("
                      + kcal(th.zpe_eh).toFixed(2) + " kcal/mol)";
            if (rrho) {
                bits.push("At T = " + th.temperature_K + " K, P = "
                    + th.pressure_atm + " atm (full RRHO: electronic + "
                    + "translational + rotational + vibrational): " + zpe
                    + (th.g_eh != null
                       ? "; H − E_elec " + kcal(th.h_eh - eElec).toFixed(2)
                         + " kcal/mol; S " + calK(th.s_eh_k).toFixed(2)
                         + " cal/mol/K; G − E_elec "
                         + kcal(th.g_eh - eElec).toFixed(2) + " kcal/mol"
                       : "") + ".");
            } else {
                bits.push("At T = " + th.temperature_K + " K (vibrational "
                    + "contributions only — no pressure enters them): " + zpe
                    + (th.g_eh != null
                       ? "; ZPE + U_vib " + kcal(th.h_eh - eElec).toFixed(2)
                         + " kcal/mol; S_vib " + calK(th.s_eh_k).toFixed(3)
                         + " cal/mol/K; F_vib = ZPE + U_vib − T·S_vib "
                         + kcal(th.g_eh - eElec).toFixed(2) + " kcal/mol"
                       : "") + ".");
            }
            // ...THE WRITER'S NOTE, the server's sentence drawn as the
            // server's (ui-contract.md § 12.1).
            if (th.note) bits.push(String(th.note) + ".");
            els.thermoNote.replaceChildren(dom.codeWords(bits.join("  ")));
        }

        const t = _esTheme();
        // THE BOX SAYS WHAT ITS CURVES ARE, by the regime (§ 3.1's table).
        if (els.thermoCurves) els.thermoCurves.setAttribute("aria-label",
            rrho ? "G − E_elec, H − E_elec and T·S against temperature, in "
                   + "kcal/mol above the electronic energy"
                 : "F_vib, ZPE + U_vib and T·S_vib against temperature, "
                   + "the vibrational contributions in kcal/mol");
        const hRel = grid.h_eh.map((h) => kcal(h - eElec));
        const gRel = grid.g_eh.map((g) => kcal(g - eElec));
        const ts   = T.map((Ti, i) => kcal(Ti * grid.s_eh_k[i]));
        root.molbuilder.plotBox.draw(els.thermoCurves, [
            { x: T, y: gRel, name: rrho ? "G − E_elec" : "F_vib",
              tag: "thermo_g",
              mode: "lines", line: { color: t.series[0], width: 2 } },
            { x: T, y: hRel, name: rrho ? "H − E_elec" : "ZPE + U_vib",
              tag: "thermo_h",
              mode: "lines", line: { color: t.series[1], width: 2 } },
            { x: T, y: ts, name: rrho ? "T·S" : "T·S_vib", mode: "lines",
              tag: "thermo_ts",
              line: { color: t.series[2], width: 2 } },
        ], root.molbuilder.themedLayout({
            // NO height -- the .thermo-chart box owns it.
            // THE ZOOM BELONGS TO THE FILE: a poll redraws under it.
            uirevision: state.fileState.path,
            margin: { t: 8, r: 8, b: 34, l: 52 },
            showlegend: true,
            legend: { orientation: "h" },
            xaxis: { title: { text: "T (K)", font: { size: 10 } },
                     zeroline: false },
            yaxis: { title: { text: rrho ? "kcal/mol above E_elec"
                                         : "kcal/mol, vibrational contributions",
                              font: { size: 10 } },
                     zeroline: false },
        }), {}, _exported("thermo", () => ({ regime: th.regime })));

        // --- The decomposition at the grid point nearest the headline T --
        // Every bar is read off the grid; the parts sum to the last bar.
        let i0 = 0, dmin = Infinity;
        for (let i = 0; i < T.length; i++) {
            const d = Math.abs(T[i] - th.temperature_K);
            if (d < dmin) { dmin = d; i0 = i; }
        }
        const zpe  = kcal(grid.zpe_eh[i0]);
        const uvib = kcal(grid.u_vib_eh[i0]);
        const mts  = -kcal(T[i0] * grid.s_eh_k[i0]);
        const gnet = kcal(grid.g_eh[i0] - eElec);
        // Full RRHO: what is left of H above E_elec, ZPE and U_vib is the
        // translational and rotational energy and pV -- read, not assumed.
        const rest = kcal(grid.h_eh[i0] - eElec) - zpe - uvib;
        const bars = rrho
            ? { x: ["ZPE", "U_vib", "trans + rot + pV", "−T·S", "G − E_elec"],
                y: [zpe, uvib, rest, mts, gnet] }
            : { x: ["ZPE", "U_vib", "−T·S_vib", "F_vib"],
                y: [zpe, uvib, mts, gnet] };
        root.molbuilder.plotBox.draw(els.thermoDecomp, [{
            type: "bar", x: bars.x, y: bars.y, tag: "thermo_part",
            name: "kcal/mol at " + Math.round(T[i0]) + " K",
            marker: { color: bars.x.map((_, i) => t.series[i % t.series.length]) },
        }], root.molbuilder.themedLayout({
            uirevision: state.fileState.path,
            margin: { t: 8, r: 8, b: 34, l: 52 },
            showlegend: false,
            xaxis: { zeroline: false },
            yaxis: { title: { text: "kcal/mol (at "
                              + Math.round(T[i0]) + " K)",
                              font: { size: 10 } },
                     zeroline: true },
        }), {}, _exported("thermo-parts", () => ({
            regime: th.regime, temperature_k: T[i0] })));
    }

    function renderSpectrumChart(modes) {
        if (!els.spectrumChart) return;
        if (!chartReady) {
            chartReady = _chartModuleOf()
                .then(({ mount }) => mount(els.spectrumChart, {
                    // Declared at mount because they decide the LAYOUT --
                    // how many panels, and which one each occupies.
                    channels: CHART_CHANNELS,
                    // A click enters the tab and comes back as setSelected;
                    // the chart never highlights on its own.
                    onSelect: (index) => selectMode(index),
                }))
                .then((handle) => {
                    // A CHART THAT ARRIVES AFTER ITS PANEL WAS PUT AWAY is
                    // let go as it arrives -- its surface and its box
                    // watcher with it -- never kept (web/spectra.md § 4).
                    if (state.machine === "IDLE") {
                        if (handle.ok) handle.dispose();
                        return null;
                    }
                    if (!handle.ok) {
                        showNotice(els.spectrumChart, handle.error, "muted");
                        return null;
                    }
                    chart = handle;
                    // ITS OWN EXPORT, in the wrap around the sealed chart
                    // (web/results.md § 1.2): what decides its numbers
                    // chosen -- the width, the floor, and the views the
                    // server answered with (the infrared's direction and
                    // partition, the Raman's laser), only where it did --
                    // its data and picture through the chart's one door.
                    root.molbuilder.chartExport.install(els.spectrumWrap,
                        _exported("spectrum", () => _spectrumChosen(), {
                            data: () => _spectrumData(handle),
                            picture: (fmt) => handle.drawn().image(fmt) }));
                    return handle;
                })
                .catch((err) => {
                    showNotice(els.spectrumChart, "spectrum chart unavailable: "
                               + (err && err.message ? err.message : err),
                               "muted");
                    return null;
                });
        }
        chartReady.then((handle) => {
            if (!handle) return;
            handle.setModes(_chartModes(modes));
            // A SIESTA STRENGTH WAITS ON THE LASER (web/spectra.md § 3.3):
            // its lane says so, or the door's reason -- the line's words.
            const wait = _ramanWait(state.results);
            // ...AND A LANE WITH NO BAND says the rule's word for why, as
            // the load door answered it for what the lane draws -- the
            // column shown, else the file's own channel (`band`, `bands`;
            // web/spectra.md § 3): the page judges no floor.
            const r = state.results || {};
            const column = _ramanColumn(r);
            const bandless = (band) => band && !band.holds_a_band
                ? band.found : null;
            // The laser asked for, or why the server gave no view for
            // what was asked: drawn to be seen (spectrumchart.md § 6.2),
            // the server's words as the text they draw (the chart takes
            // text; ui-contract.md § 12.1).
            handle.setAbsentWords("raman", wait ? dom.wordsText(wait.words)
                : bandless(column ? column.band : (r.bands || {}).raman),
                wait ? "attention" : null);
            // ...AND THE LASER A VIEW IS DRAWN AT, in the lane's corner
            // (web/spectra.md § 3.3).
            handle.setLaneNote("raman",
                r.raman ? "laser " + r.raman.laser_nm + " nm" : null);
            handle.setAbsentWords("ir", bandless(
                r.infrared ? r.infrared.band : (r.bands || {}).ir));
            handle.setBroadening(state.broadeningFWHM || 0);
            handle.setSelected(state.selectedMode == null ? null : state.selectedMode);
        });
    }


    function onBroadeningChange() {
        const raw = parseFloat(els.broadeningFwhm.value);
        const v = Number.isFinite(raw) ? Math.max(0, raw) : 0;
        state.broadeningFWHM = v;
        // THE CHART TAKES THE WIDTH; a picture of mode positions draws none
        // (spectrumchart.md § 6.2).
        if (state.results && (state.results.modes || []).length) {
            renderSpectrumChart(state.results.modes);
        }
    }


    // ----- Bootstrap -------------------------------------------
    function init() {
        els.formContainer  = $("spectra-form-container");
        els.form.state     = $("spectra-form-state");
        els.form.common    = $("spectra-form-common");
        els.form.pyscf     = $("spectra-form-pyscf");
        els.form.siesta    = $("spectra-form-siesta");
        els.engineStrip    = $("spectra-engine-strip");
        els.engineNote     = $("spectra-engine-note");
        els.sendBtn        = $("send-to-task-setup");
        els.sendStatus     = $("send-status");
        els.preflightPanel = $("spectra-issues");
        els.resultsSummary = $("results-summary");
        els.resultsMeta    = $("results-summary-list");
        els.methodsBlock   = $("methods-block");
        els.methodsText    = $("methods-text");
        els.methodsCopy    = $("methods-copy");
        els.methodsNote    = $("methods-copy-note");
        els.displayFloor   = $("display-floor");
        els.spectrumWrap   = $("spectrum-chart-wrap");
        els.displayFloorOut = $("display-floor-out");
        els.modesTbody     = $("modes-tbody");
        els.spectrumChart  = $("spectrum-chart");
        els.spectrumSection = $("spectrum-section");
        els.spectrumHeading = $("spectrum-heading");
        els.spectrumControls = $("spectrum-controls");
        els.spectrumAbsent = $("spectrum-absent");
        els.modesTable     = $("modes-table");
        // Mode-table interactions + ES panel.
        els.modesFilter       = $("modes-filter");
        els.modesCsvBtn       = $("modes-csv-btn");
        els.modesFilterCount  = $("modes-filter-count");
        els.modesTheadRow     = $("modes-thead-row");
        els.esPanel           = $("es-panel");
        els.esModeIdx         = $("es-mode-idx");
        els.esModeFreq        = $("es-mode-freq");
        els.esBarDiagram      = $("es-bar-diagram");
        els.thermoTabBtn      = $("mode-tabbtn-thermo");
        els.thermoNote        = $("thermo-note");
        els.thermoCurves      = $("thermo-curves");
        els.thermoDecomp      = $("thermo-decomp");
        els.esSummary         = $("es-summary");
        // The run's progress: the status line and the phase dots.
        els.watchStatus       = $("watch-status");
        els.phaseIndicator    = $("phase-indicator");
        els.broadeningFwhm    = $("broadening-fwhm");
        // 3D mode-animation viewer.
        els.modeViewerWrap    = $("mode-viewer-wrap");
        // The tab strip, found by id like every other element here -- a class query would reach
        // across the whole document, and this inspector is mounted INTO a page
        // that may hold other panels.
        els.modeTabs          = $("mode-tabs");
        els.modeViewer        = $("mode-viewer");
        els.viewerStatus      = $("viewer-status");
        els.animAmplitude     = $("anim-amplitude");
        els.animAmplitudeVal  = $("anim-amplitude-val");
        els.animSpeed         = $("anim-speed");
        els.animSpeedVal      = $("anim-speed-val");
        els.animToggle        = $("anim-toggle");
        els.animAmplitudeMode  = $("anim-amplitude-mode");
        els.animAmplitudeRow   = $("anim-amplitude-row");
        els.animTemperature    = $("anim-temperature");
        els.animTemperatureRow = $("anim-temperature-row");
        els.animExportFormat    = $("anim-export-format");
        els.animExportWidth     = $("anim-export-width");
        els.animExportHeight    = $("anim-export-height");
        els.animExportBackground = $("anim-export-background");
        els.animExportCycles    = $("anim-export-cycles");
        els.animExportBtn       = $("anim-export-btn");
        els.animExportCancel    = $("anim-export-cancel");
        els.animExportStatus    = $("anim-export-status");
        els.framesetBtn         = $("frameset-btn");
        els.framesetStatus      = $("frameset-status");
        els.viewBar             = $("view-bar");
        els.viewUpdate          = $("view-update");
        els.viewStatus          = $("view-status");
        els.irDirection         = $("ir-direction");
        els.irVector            = $("ir-vector");
        els.irDirectionRow      = $("ir-direction-row");
        els.irPartitionRow      = $("ir-partition-row");
        els.irExplain           = $("ir-explain");
        els.irVecX              = $("ir-vec-x");
        els.irVecY              = $("ir-vec-y");
        els.irVecZ              = $("ir-vec-z");
        els.irPartition         = $("ir-partition");
        els.irAbsent            = $("ir-absent");
        els.chargeColHead       = $("charge-col-head");
        els.irColHead           = $("ir-col-head");
        els.ramanControls       = $("raman-controls");
        els.ramanLaser          = $("raman-laser");
        els.ramanBroaden        = $("raman-broaden");
        els.activityShare       = $("activity-share");
        els.activityShareRow    = $("activity-share-row");
        els.ramanColHead        = $("raman-col-head");
        els.ramanStaticColHead  = $("raman-static-col-head");
        els.modesNotes          = $("modes-notes");
        els.noteIr              = $("note-ir");
        els.noteCharge          = $("note-charge");
        els.noteRaman           = $("note-raman");
        els.noteRamanStatic     = $("note-raman-static");
        els.noteRamanStages     = $("note-raman-stages");
        // THE INFRARED'S DEFAULTS ARE THE SERVER'S: the options its partial
        // rendered selected (`spectra.infrared`, web/spectra.md § 3.2),
        // taken into the bucket itself, no save.
        if (els.irDirection) state.uiPrefs.irDirection = els.irDirection.value;
        if (els.irPartition) state.uiPrefs.irPartition = els.irPartition.value;
        // ...and the vector's three boxes, the default direction's numbers.
        if (els.irVecX && els.irVecY && els.irVecZ) {
            state.uiPrefs.irVector = [els.irVecX, els.irVecY, els.irVecZ]
                .map(el => el.value.trim()).join(" ");
        }
        // THE ANIMATION'S TEMPERATURE STARTS AT ITS BOX'S, as the markup
        // writes it (web/spectra.md § 4.1) -- the width, the size and the
        // speed are read in by their controls' own handlers below.
        if (els.animTemperature) {
            state.uiPrefs.animTemperature =
                _numberOf(els.animTemperature.value);
        }

        // --- Describe-side wiring (only present on
        //     /spectrum-calculation) -------
        //
        // The /results inspector partial mounts only the inspect-side
        // ids (results table, mode viewer, ES panel);
        // generate-side ids (form container, Send to Task setup)
        // live only in spectra.html.  Gate the
        // whole generate block on formContainer's presence so a
        // /results-side mount stays a clean inspect-only inspector.
        const hasGenerateSide = Boolean(els.formContainer);
        if (hasGenerateSide) {
            _on(els.sendBtn, "click", sendToTaskSetup);
            // WHERE A SEND WRITES, said beside it, the live check asked
            // again of the folder as the sidebar moves and the last Send's
            // answer emptied (`tabs.md` § 3).
            root.molbuilder.runtime.whenReady("projects").then((proj) =>
                root.molbuilder.taskHandover.followWhere(
                    proj, document.getElementById("send-where"),
                    refreshPreflightDebounced,
                    (kind, msg) => setStatus(els.sendStatus, msg, kind)));
            // Live science check on every edit -- in every part the form is
            // drawn in: the charge and spin in the chemistry card, the
            // shared settings above the strip and each engine's own below
            // it (`_formParts`).
            for (const host of [els.form.state, els.form.common,
                                els.formContainer]) {
                _on(host, "input",  refreshPreflightDebounced);
                _on(host, "change", refreshPreflightDebounced);
            }

        }

        // --- Inspect-side wiring -----------------------------------
        //
        // Gated on the partial's Results panel.  /spectrum-calculation
        // carries no inspect-side partial (it describes, web/spectra.md
        // § 1), so this whole block must no-op when none of the
        // inspect-side ids exist; the same module mounts cleanly into
        // either consumer.
        const hasInspectSide = Boolean(els.resultsSummary);
        if (hasInspectSide) {
            /* THE METHODS COPY BUTTON AND THE DISPLAY FLOOR ARE
             * INSPECT-SIDE: both controls live in the RESULTS panel. */
            _on(els.methodsCopy, "click", copyMethodsText);
            if (els.displayFloor) {
                _on(els.displayFloor, "input", onDisplayFloor);
                onDisplayFloor();   // adopt whatever the markup starts at
            }

            // EACH KNOB'S CONTROL, wired from the one table and applied once:
            // the markup's starting value made the state's, so the panel
            // agrees with itself from the first paint.
            PREF_CONTROLS.forEach(function ([ctl, , event, onChange]) {
                if (els[ctl]) _on(els[ctl], event, onChange);
            });
            _applyPrefControls();
            _on(els.animToggle, "click", onAnimToggle);
            _on(els.animExportBtn,      "click",  onExportAnimation);
            _on(els.framesetBtn,        "click",  onWriteFrameSet);
            _on(els.animExportCancel,   "click",  onExportCancel);

            // Mode-table interactions.
            if (els.modeTabs && window.molbuilder.tabStrip) {
                state.modeStrip = window.molbuilder.tabStrip.mount(
                    els.modeTabs, { listeners: _listeners });
            }
            _on(els.modesTheadRow, "click", onTableHeaderClick);
            _on(els.noteRamanStages, "click", onNoteClick);
            _on(els.modesTbody,    "click", onTableRowClick);
            _on(els.modesTbody,    "input", onWeightInput);
            /* THE MODES ARE A LIST OF CHOICES, the app's one
             * (`lib/one-stop-list.js`, ui-contract.md § 4.1): one tab stop
             * -- the mode shown, else the first -- the arrows moving, Enter
             * showing the mode as a click on its row does. */
            const lists = window.molbuilder.oneStopList;
            if (els.modesTbody && lists) {
                state.modeRows = lists.mount(els.modesTbody, {
                    items: "tr[data-mode]", current: "tr.active",
                    listeners: _listeners });
            }
            _on(els.modesCsvBtn,   "click", exportCSV);
            _on(els.viewUpdate,    "click", onViewUpdate);
        }

        if (hasGenerateSide) {
            initSchemaForm();
        }
    }

    init();

    // The defaults ARE the knobs as the page starts -- the bucket's
    // declaration with what `init` read in: the bar's infrared choices the
    // server's partial rendered selected, and each view knob's starting
    // value as its control holds it -- snapshotted rather than retyped, so a
    // knob added to uiPrefs is persisted and type-checked the day it appears
    // and the two cannot disagree.
    PREFS_DEFAULTS = JSON.parse(JSON.stringify(state.uiPrefs));

    // Put the view knobs back (`spectra.md` § 7).  Kicked here, once per
    // mount, for the reason ui-context is attached after the model exists:
    // the read is async and writes stay disarmed until it has finished, so a
    // default announced during init cannot overwrite the saved value on its
    // way in.  Nothing awaits it -- a slow read must not delay the form.
    _prefsRestore();

    /* WHAT THE CALCULATION'S EXPORT TAKES FROM THIS VIEW (web/spectra.md
     * § 3.3; presenters.md § 2): the laser, width and share the bar
     * applied, where the result's Raman is its optical calls' and a laser
     * is applied -- handed to the Results tab's one Export bar, read as its
     * button is pressed. */
    if (opts && typeof opts.exportAsks === "function") {
        opts.exportAsks(() => {
            const raman = _ramanOptical(state.results)
                && _ramanAsk(state.uiPrefs).raman;
            return raman ? Object.assign({}, raman,
                                         _shareAsk(state.uiPrefs)) : {};
        });
    }

    // The file the caller mounted us for -- /results passes the
    // dropdown's pick as opts.file, the one route to a file.  Guarded on
    // the inspect side because /spectrum-calculation mounts this module
    // with no Results panel and passes no file.
    if (opts.file && els.resultsSummary) {
        loadByPath(opts.file);
    }

    // ---- coming back to the tab: the file on screen asked again ---- //
    //
    // Coming back is the page turning visible, ``visibilitychange`` to
    // ``visible`` -- a tab brought to the front, or a page restored from
    // the back/forward cache, which turns visible just before its
    // ``pageshow`` -- the one event the /results file picker and the
    // trajectory inspector listen to (results.md § 2.1).  The file on
    // screen is asked again AS A POLL ASKS IT, so a result written while
    // you were away appears and the view you left -- the mode, the box's
    // camera, the diagram's zoom -- stays (spectra.md § 7); a load would be
    // the file afresh, its view reset (results.md § 4).
    //
    // Guard on ``state.results !== null`` so a never-loaded inspector
    // doesn't fire spurious /api/spectra/load on every visibility
    // event; the file is the one on screen, `fileState.path`.
    function _onVisibilityChange(_evt) {
        if (document.visibilityState === "visible"
            && state.results !== null && state.fileState.path) {
            watchTick();
        }
    }
    _on(document, "visibilitychange",  _onVisibilityChange);

    // The handle the caller uses to dispose the mounted inspector.
    // /results' registry calls dispose() before mounting the next
    // inspector; /spectrum-calculation's bootstrap holds it for
    // completeness but never disposes (the tab lives forever).
    return {
        /**
         * Tear down every long-lived resource this mount created: the
         * live-watch poller, the VibrationView mode viewer (its animation
         * loop + canvas, via state.vib.dispose()), the spectrum chart (which
         * takes its own surface, watcher and markup down, via chart.dispose())
         * and the level diagram's Plotly figure, which is this tab's own.
         * After dispose() the rootEl's contents are no longer owned by the
         * inspector; caller may clear/replace freely.
         */
        dispose() {
            // Hand the listener scope back (lib/inspectors/lifecycle.js).
            // It tears down in reverse, so the most recent registration goes
            // first -- the order they would be re-attached in on a remount.
            _listeners.disposeAll();
            // dispose -> transition('IDLE') (results.md § 4): aborts
            // loadAbort + watchAbort, stops watchTimer, clears
            // watchInFlight, clears fileState + viewState, sets
            // machine='IDLE'.
            transition("IDLE");
            // The viewer is an external resource rather than bucket state, so
            // it is torn down explicitly.
            _releaseViewer();
            /* The spectrum chart takes itself down: one call, and its surface,
             * its box watcher and its markup go with it.  This tab neither
             * purges it nor knows what it was drawn with. */
            if (chart) { try { chart.dispose(); } catch (_) {} }
            chart = null;
            chartReady = null;
            /* The tab's own figures, let go: the inspector is mounted and
             * disposed every time the user switches result files. */
            for (const el of [els.esBarDiagram, els.thermoCurves,
                              els.thermoDecomp]) {
                if (el) root.molbuilder.plotBox.release(el);
            }
        },
        /* THE VIEWER THIS PAGE MOUNTED, handed over by the page that mounted
         * it.  On the handle, because the viewer it stores is per-mount state:
         * `_viewer` lives inside this function, so a module-level door would be
         * writing into whichever mount happened to run last. */
        useViewer: useViewer,
        /* The engine strip's door, for the page that mounted this: which
         * engine is active, set it, tell the inspector a structure landed
         * (so the structure can pick the default), and hand over what the
         * chemistry card answers for -- the forms, and the structure the
         * tab would hand over.  The page never reaches into the containers
         * (overview.md § 1). */
        activeEngine:    _activeEngine,
        setEngine:       setEngine,
        structureLoaded: structureLoaded,
        stateForms:      stateForms,
        keptForms:       keptForms,
        structureForRequest: structureForRequest,
    };

    }   // ----- end of mountInspector(rootEl, opts) -----

    // Export for both consumers (spectra/viewer.js bootstrap on
    // /spectrum-calculation, lib/inspectors/spectra.js on /results).  Each
    // consumer is responsible for picking when + where to mount;
    // this module does NOT self-bootstrap on page load.
    root.molbuilder = root.molbuilder || {};
    root.molbuilder.spectraInspector = {
        mount: mountInspector,
        // `useViewer` is on what `mount` RETURNS: it stores the viewer for
        // one mounted inspector, and this object is shared by all of them.
    };

})(typeof window !== "undefined" ? window : this);
