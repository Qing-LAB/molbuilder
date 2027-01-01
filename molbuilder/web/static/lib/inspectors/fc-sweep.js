/* fc-sweep.js — a SIESTA vibration's displacement sweep, summarized.
 *
 * `jobset summarize task` on a vibration with two or more force-constant stages
 * writes `<label>.fc-sweep.json` at the calculation root
 * (`spectra/displacement_sweep.py`, `engines/vibration.md` § 5.9): each
 * stage and what it varied, each mode's frequency at every stage (matched by
 * shape; a degenerate set's members rank for rank), how far the force
 * constants moved, and where every
 * stage's own files are.  This draws that record: two tables and the paths.
 *
 * WHAT THIS IS AND IS NOT.  It is the comparison the record carries.  It is
 * NOT a stage's spectrum -- each stage's full result stays in its own attempt,
 * and the table names where, so a person opens it there with the spectrum
 * viewer.  Nothing here is recomputed; a stage still running with no
 * result yet reads as pending, never as a failure, and one holding its
 * result says its run's state beside its files.
 *
 * Reads the record through the server's reader (`/api/spectra/sweep`, the
 * registry's `fc-sweep-json`), as each presenter loads its own data through
 * its kind's route (`web/results.md` § 0.2): a record of any version read by
 * key, what the reader says of it among the page's notes; one that does not
 * read is its reader's refusal, shown in its words.
 */
(function (root) {
    "use strict";

    /* The one element builder, `lib/dom.js`, which the shared header loads
     * for every page; looked up when called. */
    const _el = (tag, cls, text) => root.molbuilder.dom.el(tag, cls, text);

    function _num(x, digits) {
        if (x === null || x === undefined) return "—";
        const n = Number(x);
        return isFinite(n) ? n.toFixed(digits) : "—";
    }

    function _row(cells, cls) {
        const tr = _el("tr", cls);
        cells.forEach((c) => tr.appendChild(
            typeof c === "string" ? _el("td", null, c) : c));
        return tr;
    }

    /* One stage's own overrides, each value in its unit (the record carries
     * the catalogue's), so `0.02` is never read as the Å beside it. */
    function _varies(s) {
        const units = s.varies_units || {};
        return Object.entries(s.varies || {})
            .map(([k, v]) => k + " = " + v + (units[k] ? " " + units[k] : ""))
            .join(", ") || "(the template’s values)";
    }

    /* A file's name, through THE ONE PATH DOOR (`lib/path-utils.js`), which
     * the page header loads; read when called. */
    const _base = (path) => root.molbuilder.path.basename(path);

    /* A table in its own scroller: wider than the card on a narrow panel,
     * it scrolls inside the card rather than spilling past it -- and stays
     * a table, which `display: block` on the table itself would not for
     * every screen reader. */
    function _scroller(table) {
        const box = _el("div", "fcsweep-scroll");
        box.appendChild(table);
        return box;
    }

    function render(host, rec) {
        host.innerHTML = "";
        const wrap = _el("div", "fcsweep-record card");
        const stages = Array.isArray(rec.stages) ? rec.stages : [];
        const modes = Array.isArray(rec.modes) ? rec.modes : [];
        const pending = Array.isArray(rec.pending) ? rec.pending : [];
        const failed = Array.isArray(rec.failed) ? rec.failed : [];
        const names = stages.map((s) => s.name);
        const ref = rec.reference_stage || "";
        const tol = rec.tolerance_cm1;

        wrap.appendChild(_el("h3", "fcsweep-title",
            "Displacement sweep — " + (rec.label || "(unlabelled)")));
        wrap.appendChild(_el("p", "fcsweep-sub",
            stages.length + " force-constant stage"
            + (stages.length === 1 ? "" : "s") + " with a result"
            + (pending.length ? ", " + pending.length + " pending" : "")
            + (failed.length ? ", " + failed.length + " failed" : "")
            + "; modes matched by shape to “" + ref + "”"
            + (tol === null || tol === undefined
                ? "; no tolerance was given, so nothing is flagged"
                : "; flagged when the spread exceeds " + tol + " cm⁻¹")));

        /* THE STAGES: what each varied, the displacement SIESTA used, its own
         * numerics, and where its files are -- the raw data stays there --
         * with its run's state where that run is not complete. */
        const st = _el("table", "fcsweep-table");
        st.appendChild(_row(["Stage", "δ used (Å)", "Varies",
            "Stationary (largest free-atom force / criterion, eV/Å)",
            "Asymmetry (eV/Å²)", "Modes (motions removed)", "SIESTA",
            "Files"].map((h) => _el("th", null, h))));
        stages.forEach((s) => {
            const f = s.max_force_free_ev_ang, c = s.force_criterion_ev_ang;
            st.appendChild(_row([
                s.name, _num(s.fc_displacement_ang, 5), _varies(s),
                (s.stationary === true ? "yes"
                    : s.stationary === false ? "NO" : "—")
                    + " (" + _num(f, 4) + " / " + _num(c, 3) + ")",
                _num(s.fc_asymmetry_max_ev_ang2, 4),
                String(s.n_modes === undefined ? "—" : s.n_modes) + " ("
                    + String(s.removed_motions === undefined
                        || s.removed_motions === null ? "—"
                        : s.removed_motions) + ")",
                s.engine_version || "—",
                // ITS RUN'S STATE where that run is not complete -- still
                // going, or failed, holding its result -- in the words the
                // server serves by the one wording, its joiner with it
                // (`job.its_run_words`), as the record's printed table says it
                // (engines/vibration.md § 5.9), drawn as the server's
                // (ui-contract.md § 12.1).
                root.molbuilder.dom.node("td", null,
                    (s.attempt || "—") + ": " + _base(s.spectrum)
                    + (s.fc_file ? ", " + _base(s.fc_file)
                                 : ", no force-constant file"),
                    s.its_run_words
                        ? root.molbuilder.dom.codeWords(s.its_run_words)
                        : null),
            ]));
        });
        wrap.appendChild(_scroller(st));

        /* THE MODES: one row each, one column per stage -- beside the
         * reference, the change, the shapes' overlap, and the mode it
         * matched when that is not the same rank. */
        const mt = _el("table", "fcsweep-table");
        mt.appendChild(_row(["Mode"].concat(names.map((n) => n + " (cm⁻¹)"))
            .concat(["Spread (cm⁻¹)"])
            .concat(tol === null || tol === undefined ? [] : ["Flag"])
            .map((h) => _el("th", null, h))));
        modes.forEach((m) => {
            const cells = [String(m.index_1based)].concat(names.map((n) => {
                const f = (m.frequency_cm1 || {})[n];
                if (f === null || f === undefined) return "—";
                if (n === ref) return _num(f, 1);
                const d = (m.change_from_reference_cm1 || {})[n];
                const o = (m.overlap || {})[n];
                const j = (m.matched_index_1based || {})[n];
                const bits = [];
                if (d !== null && d !== undefined) {
                    bits.push((d >= 0 ? "+" : "") + _num(d, 2));
                }
                if (o !== null && o !== undefined) bits.push("overlap " + _num(o, 4));
                if (j !== null && j !== undefined && j !== m.index_1based) {
                    bits.push("as mode " + j);
                }
                return _num(f, 1) + (bits.length ? " (" + bits.join("; ") + ")"
                                                 : "");
            })).concat([_num(m.spread_cm1, 2)]);
            if (!(tol === null || tol === undefined)) {
                cells.push(m.flagged === true ? "over"
                    : m.flagged === false ? "ok" : "—");
            }
            mt.appendChild(_row(cells, m.flagged === true ? "fcsweep-flagged"
                                                          : null));
        });
        wrap.appendChild(_scroller(mt));

        (Array.isArray(rec.force_constants) ? rec.force_constants : [])
            .forEach((c) => {
                wrap.appendChild(_el("p", "fcsweep-note",
                    "Force constants, " + c.stage + " against " + c.against + ": "
                    + (c.max_abs_change_ev_ang2 === null
                        || c.max_abs_change_ev_ang2 === undefined
                        ? "not compared (" + (c.why || "") + ")"
                        : "largest change " + _num(c.max_abs_change_ev_ang2, 4)
                          + " eV/Å²"
                          + (c.relative_change === null
                             || c.relative_change === undefined ? ""
                             : " (" + (100 * c.relative_change).toPrecision(3)
                               + "% of the largest constant)"))));
            });

        /* THE STAGES WITHOUT A RESULT, in their attempt's own words: still
         * to come is pending, never a failure; a run that failed says so.
         * Each row's words as the route serves them beside it -- the
         * record's printed table's, its state said once
         * (`displacement_sweep.row_words`, `engines/vibration.md` § 5.9). */
        if (pending.length || failed.length) {
            const wt = _el("table", "fcsweep-table");
            wt.appendChild(_row(["Stage", "", "Why"]
                .map((h) => _el("th", null, h))));
            pending.forEach((p) => wt.appendChild(_row(
                [p.stage, "pending", p.words], "fcsweep-pending")));
            failed.forEach((p) => wt.appendChild(_row(
                [p.stage, "failed", p.words], "fcsweep-failed")));
            wrap.appendChild(_scroller(wt));
        }

        wrap.appendChild(_el("p", "fcsweep-note",
            "Modes of one frequency by the structure’s symmetry are matched "
            + "as a set, so a turn within the set leaves its overlap whole, "
            + "and its members are compared rank for rank, lowest with "
            + "lowest; two other modes a few wavenumbers apart can mix "
            + "between stages, and read a low overlap there.  Each stage’s "
            + "full result — every mode, both eigenvector forms, the "
            + "thermochemistry — and its raw force "
            + "constants stay in its own attempt (the Files column); open a "
            + "spectrum there to see it."));
        host.appendChild(wrap);
    }

    const inspector = {
        name:        "fc-sweep",
        displayName: "Displacement sweep",
        isResult:    true,
        resultCategory: () => "Spectrum",
        // THE SERVER'S PARSE ANSWER (see the spectra inspector).
        match: (file, meta) => !!(meta && meta.parser === "fc-sweep-json"),

        mount(host, file, ctx) {
            let disposed = false;
            (async function () {
                // THE RECORD THROUGH ITS READER (`/api/spectra/sweep`, the
                // registry's `fc-sweep-json`): read by key, never the
                // file's text drawn as it stands; one its reader refuses
                // said here in its words.
                const answer = await root.molbuilder.server.ask(
                    "/api/spectra/sweep?path=" + encodeURIComponent(file));
                if (disposed) return;
                if (!answer.ok) {
                    if (ctx && ctx.showError) ctx.showError(answer.error);
                    else host.replaceChildren(
                        root.molbuilder.dom.codeWords(answer.error));
                    return;
                }
                render(host, answer.body.record);
                /* FIRST RENDER ON SCREEN: the picker drops its "Parsing…"
                 * line on this word (`lib/results/file-picker.js`) rather
                 * than waiting out its fallback timer -- said through the
                 * inspectors' one door, once the table has painted. */
                root.molbuilder.inspectorLifecycle.announceReady("fc-sweep");
            })();
            return {
                dispose() {
                    disposed = true;
                    host.innerHTML = "";
                },
            };
        },
    };

    root.molbuilder = root.molbuilder || {};
    root.molbuilder.inspectors = root.molbuilder.inspectors || {};
    root.molbuilder.inspectors.fcSweepInspector = inspector;
    if (root.molbuilder.inspectors.register) {
        root.molbuilder.inspectors.register(inspector);
    }
})(typeof window !== "undefined" ? window : this);
