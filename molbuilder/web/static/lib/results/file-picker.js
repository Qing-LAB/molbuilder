/* /results tab-level file picker.
 *
 * The dropdown sits
 * at the results-tab header (#results-file-picker-bar) and lists
 * every file in the current directory that any ``isResult: true``
 * inspector would mount.
 *
 * Mount target: ``#results-file-picker-bar`` in
 * ``templates/results.html``.  The bar is pre-shown during the scan
 * itself (with the dropdown empty and the meta line showing
 * "Scanning for output files…") so the user sees an immediate
 * acknowledgement.  It hides for one reason: the inspector registry
 * failed to load, so there is nothing to offer a file to.
 *
 * Picking a different entry from the <select> mirrors the choice
 * to the sidebar via ``projects.setShared(dir, newFile)`` (so the
 * sidebar's "current file" highlight matches) AND dispatches a
 * ``molbuilder:results:fileSelected`` custom event on ``document``.
 * results/viewer.js listens for that event and disposes + remounts
 * the matching inspector.  A sidebar single-click on
 * /results does not steer the inspector.  The single
 * source of truth for "which file is mounted" is the dropdown's
 * selectedOption + the most-recent fileSelected event.
 *
 * One scan, one choice, one announcement (results.md § 2.2): a scan
 * keeps the file already showing if this directory still offers it and
 * otherwise opens the one the server names as the folder's result -- or
 * none, saying so -- then labels the menu with that one value AND
 * announces it.  Labelling without announcing -- or the reverse --
 * would let the menu name one file while displaying another.
 *
 * Status line: the meta row doubles as a status surface.  Shows
 * "Scanning for output files…" during the directory listing fetch,
 * then "Parsing <basename>…" once a file selection lands, then the
 * steady-state "X of N · 5m ago" once the inspector dispatches
 * ``molbuilder:inspector:ready`` on ``document`` (or after the
 * ``PARSE_TIMEOUT_MS`` fallback fires).
 *
 * Visible API on ``window.molbuilder.resultsFilePicker``:
 *
 *   ``mount(root)``    -- one-shot init: attaches the <select>
 *                         handler + Reload-button click handler,
 *                         subscribes to ``molbuilder:inspector:ready``
 *                         + visibilitychange (coming back to the tab
 *                         re-reads the bound folder) + pageshow (a
 *                         fresh load's bind when the mount found no
 *                         folder), and triggers the first scan.  Returns a disposer that
 *                         aborts any in-flight fetch and detaches
 *                         subscriptions.  Subscribes to the sidebar's
 *                         onChange to re-word the header only -- nothing
 *                         in the sidebar moves this panel (results.md
 *                         § 2.1); Reload does.
 *   ``filterToResultFiles(entries, folder, pickResult)`` -- pure helper.
 *   ``absorbSatellites(entries, pickResult)`` -- pure helper that drops
 *                         the files a run's master subsumes, so one run is
 *                         one entry (results.md § 2.3).
 *   ``groupResultFiles(entries, pickResult)`` -- pure helper that
 *                         buckets pre-filtered entries by their
 *                         heading (``headingOf``) into
 *                         ``[{label, entries}]`` for ``<optgroup>``
 *                         rendering (testing).
 *   ``headingOf(inspector, path, meta)`` -- pure: a file's heading in
 *                         the menu, and the name the panel's header
 *                         gives it open (presenters.md § 2).
 *   ``readAnswer(body, pickResult)`` -- pure: the one reading of a
 *                         folder's answer -- what the menu lists, what it
 *                         opens, the point, the run of points' view -- the
 *                         scan's and a run picked off the ladder's.
 *   ``askFolder(dir, opts)`` -- the one question about a folder
 *                         (`/api/results/dir`), the reader's answer as it is.
 *   ``metaOf(row, folder)`` -- pure: the server's reading of a file,
 *                         its ``meta`` for presenters; a listed file
 *                         is built of it.
 *
 * Idempotency note: the picker reacts to onChange events; calling
 * mount() twice on the same root would double-subscribe.  Tests
 * MUST dispose the first handle before remounting.
 */
(function (root) {
    "use strict";

    // -------- pure helpers (exported for testing) --------------- //

    /**
     * Given ``/api/results/dir``'s ``files`` (each ``{name, path, role,
     * label, stage, parser, opens, size, mtime}``, its ``path`` whole),
     * return **the ones this menu lists** — both halves of that: a parser
     * can read it AND a presenter claims it as a result.
     *
     * ``parser`` is the REGISTRY's verdict, decided on the server by
     * ``detect()``; ``null`` means nothing can read the file and it is not
     * offered.
     *
     * Sorted newest-first, but that is only the MENU's order --
     * WHICH file opens is ``openable``, the door's own pick, applied in
     * ``_scan``.
     *
     * Pure (no DOM, no fetch).  Exported for unit tests.
     */
    function filterToResultFiles(entries, folder, pickResult) {
        // WHAT THE FOLDER'S ANSWER SAYS OF ITS RUN, carried onto each file:
        // the engine, its words and the calculation's noun (presenters.md
        // § 2) -- each null where the answer names none.
        const said = folder || {};
        if (!Array.isArray(entries)) return [];
        const out = [];
        for (const entry of entries) {
            if (!entry) continue;
            // THE SERVER SAYS WHETHER A FILE CAN BE OPENED: `parser` is the
            // REGISTRY's answer (`/api/results/dir`).
            if (!entry.parser) continue;
            // ...AND WHERE IT IS: its path, whole -- the page joins none
            // (`results.md` § 0.3).
            const fullPath = entry.path;
            // THE FILE AND THE SERVER'S READING OF IT, the one builder's
            // seven fields (`metaOf`).
            const rec = {
                name:   entry.name,
                path:   fullPath,
                mtime:  entry.mtime,
                size:   entry.size,
                ...metaOf(entry, said),
            };
            // AND A PRESENTER MUST CLAIM IT, which is the SECOND half of
            // "a file this menu lists".
            // `parser != null` is the REGISTRY's verdict (can anything read
            // it); `pickResult` is the PICKER's (is it a result a viewer
            // lists).  Both are
            // answered here, so the meta line counts what the menu shows.
            // One list, one count.
            if (typeof pickResult === "function") {
                let claimed = null;
                try { claimed = pickResult(fullPath, rec); }
                catch (e) {
                    console.warn("[results-file-picker] pickResult() threw "
                                 + "for " + entry.name + ":", e);
                }
                if (!claimed) continue;
            }
            out.push(rec);
        }
        // Newest first; tie-break by name so the order is deterministic
        // across runs even when the filesystem reports mtime with
        // 1-second resolution.
        out.sort((a, b) => {
            const da = (a.mtime != null) ? a.mtime : -Infinity;
            const db = (b.mtime != null) ? b.mtime : -Infinity;
            if (db !== da) return db - da;
            return a.name.localeCompare(b.name);
        });
        return out;
    }

    /**
     * Drop the entries that another listed entry subsumes, so a run shows up
     * as ONE result rather than as its pile of working files
     * (results.md § 2.3).
     *
     * A presenter declares this with an optional ``absorbs(master, other,
     * masterMeta, otherMeta)`` -- the metas being the server's reading of
     * each file (`{role, label, stage, ...}` from `/api/results/dir`), which
     * is what lets a presenter ask *same run?* instead of doing arithmetic on
     * the two names.  The engine naming lives there, with the code that
     * knows it.  Absorption
     * only applies between files that are BOTH in this listing, so a run whose
     * master was deleted or never written still lists its parts and nothing
     * becomes unreachable.
     *
     * An absorbed file cannot absorb anything itself -- that keeps a mutual
     * claim (a presenter bug) from removing both sides and losing the run
     * entirely.  Order is the caller's newest-first list, so which side of a
     * mutual claim survives is deterministic.
     *
     * Pure (no DOM, no fetch).  Exported for unit tests.
     */
    function absorbSatellites(entries, pickResult) {
        if (!Array.isArray(entries) || typeof pickResult !== "function") {
            return Array.isArray(entries) ? entries : [];
        }
        const absorbed = new Set();
        for (const master of entries) {
            if (absorbed.has(master.path)) continue;
            let insp;
            try { insp = pickResult(master.path, master); }
            catch (e) { insp = null; }
            if (!insp || typeof insp.absorbs !== "function") continue;
            for (const other of entries) {
                if (other === master || absorbed.has(other.path)) continue;
                let claims = false;
                try {
                    claims = !!insp.absorbs(master.path, other.path,
                                            master, other);
                } catch (e) {
                    console.warn(
                        "[results-file-picker] absorbs() threw for "
                        + insp.name + ":", e);
                }
                if (claims) absorbed.add(other.path);
            }
        }
        return absorbed.size
            ? entries.filter(e => !absorbed.has(e.path))
            : entries;
    }

    /**
     * Build the <option> label text.  The filename is the primary
     * read; the relative timestamp lives as a parenthesised tail.
     * Keep the prefix short so long base names don't push the
     * timestamp off-screen.
     */
    function labelForResult(entry) {
        const rel = root.molbuilder.timeAgo(entry.mtime);
        return rel ? (entry.name + " (" + rel + ")") : entry.name;
    }

    /**
     * The heading a file sits under in the menu, and the name the panel's
     * header gives it when it is open: its presenter's
     * ``resultCategory(path, meta)``, else its ``displayName`` -- one name
     * for one file in the menu and the header (`web/presenters.md` § 2,
     * `web/results.md` § 1).  ``meta`` is the server's reading of the file
     * (`metaOf`), the answer the presenter was picked on.
     */
    function headingOf(inspector, path, meta) {
        let label;
        try {
            label = (typeof inspector.resultCategory === "function")
                ? inspector.resultCategory(path, meta)
                : inspector.displayName;
        } catch (e) {
            console.warn(
                "[results-file-picker] resultCategory() threw for "
                + inspector.name + ":", e);
            label = inspector.displayName;
        }
        if (typeof label !== "string" || !label) {
            label = inspector.displayName || "Other";
        }
        return label;
    }

    /**
     * Bucket the filtered result entries by their heading (``headingOf``)
     * and return a sorted ``[{label, entries}]`` array suitable for
     * rendering as a sequence of ``<optgroup>`` blocks.
     *
     *   * Inside each group, entries stay in the input order
     *     (callers feed pre-sorted-by-mtime input from
     *     ``filterToResultFiles``, so newest is first within
     *     each group).
     *   * Groups are sorted by their NEWEST entry's mtime
     *     descending, so the group containing the most recent
     *     result floats to the top of the dropdown -- usually
     *     what the user just ran.
     *
     * Pure (no DOM).  Exported for unit tests.
     */
    function groupResultFiles(entries, pickResult) {
        if (!Array.isArray(entries) || typeof pickResult !== "function") {
            return [];
        }
        // Map insertion order matches first-occurrence order in
        // ``entries``; sort step below drops back to mtime order so
        // input order doesn't leak through.
        const buckets = new Map();
        for (const entry of entries) {
            const inspector = pickResult(entry.path, entry);
            if (!inspector) continue;  // already filtered, but defensive.
            /* THE SAME ANSWER THE PICK WAS MADE ON, one line up: `entry`
             * carries the server's reading of the file (`metaOf`,
             * `filterToResultFiles`). */
            const label = headingOf(inspector, entry.path, entry);
            if (!buckets.has(label)) buckets.set(label, []);
            buckets.get(label).push(entry);
        }
        // Group sort key = newest entry's mtime in that group.
        // Negative-infinity fallback for groups whose entries all
        // had null mtime so they land at the bottom deterministically.
        const groups = [];
        for (const [label, list] of buckets) {
            let newest = -Infinity;
            for (const e of list) {
                if (e.mtime != null && e.mtime > newest) newest = e.mtime;
            }
            groups.push({ label, entries: list, _newest: newest });
        }
        groups.sort((a, b) => {
            if (b._newest !== a._newest) return b._newest - a._newest;
            return a.label.localeCompare(b.label);
        });
        // Strip the private sort key before returning.
        return groups.map(g => ({ label: g.label, entries: g.entries }));
    }

    /** THE ONE QUESTION ABOUT A FOLDER -- `/api/results/dir`, the HTTP
     *  surface over `parse.dirs` (results.md § 0.2) -- through the one
     *  reader (ui-contract.md § 12): the picker's scan and the ladder's
     *  run pick ask it here, and read its answer with `readAnswer`. */
    function askFolder(dir, opts) {
        return root.molbuilder.server.ask(
            "/api/results/dir?path=" + encodeURIComponent(dir), opts || {});
    }

    /**
     * THE ONE READING OF A FOLDER'S ANSWER (`/api/results/dir`, results.md
     * § 0.2): what the menu lists -- the file the folder opens outside
     * itself first, a transmission run's report (§ 2) or a run of points'
     * point at work's file (§ 3a), a stage's folder its newest run's result
     * (§ 0.1) -- then the folder's own result files -- the file it opens
     * (its `openable`; at a run of points' root, the view's `points.opens`;
     * at a stage's folder, the view's `stage.opens`), where that first file
     * lies, the point the report opens at, the run of points' view at its
     * root and its stage's folder, the record the Run panel shows (a stage's
     * folder, its newest run's, § 3a), why a stage's folder opens nothing
     * (its pair's `no_result`, § 2.4), and every file with what it is
     * (§ 3b).  The picker's scan and
     * a run picked off the ladder (`results/viewer.js` `_pickRun`, § 2.4)
     * read an answer through it alike.
     *
     * Pure (no DOM, no fetch).  Exported for the viewer and unit tests.
     */
    function readAnswer(body, pickResult) {
        const b = body || {};
        const here = absorbSatellites(
            filterToResultFiles(b.files || [], b, pickResult),
            pickResult);
        const pts = b.points || null;
        const ofPoints = !!(pts && b.place && b.place.of_points);
        // A STAGE'S FOLDER opens its newest run's result, that file's row
        // (§ 0.1) -- never a file of its own.
        const stg = b.stage || null;
        const opens = (ofPoints ? pts.opens
                       : stg ? (stg.opens ? stg.opens.path : null)
                       : b.openable) || null;
        const atWork = ofPoints && pts.at_work && pts.at_work.opens
            && pts.at_work.opens.path === opens ? pts.at_work.opens : null;
        const atStage = stg && stg.opens ? stg.opens : null;
        const leadRow = b.report || atWork || atStage;
        const lead = leadRow
            ? filterToResultFiles([leadRow], b, pickResult) : [];
        return {
            here: here,
            lead: lead,
            results: lead.concat(here),
            opens: opens,
            leadPath: lead.length ? lead[0].path : "",
            leadRow: lead.length ? leadRow : null,
            leadLies: !lead.length ? ""
                : b.report || (stg && stg.opens_report) ? "report"
                : atWork ? "at_work" : "stage",
            // THE POINT THE REPORT OPENS AT: the folder's own (a
            // transmission point's), else, at a run of points' root, its
            // point at work's; at a stage's folder, its newest run's
            // (§ 0.1).
            point: b.report
                ? (b.point || (ofPoints && pts.at_work ? pts.at_work.point
                                                       : null))
                : (stg ? stg.opens_at : null) || null,
            // THE RUN OF POINTS the panel names its point at work by: the
            // folder's own, else a stage's folder's newest run's (§ 3a).
            points: ofPoints ? pts : (stg ? stg.points : null) || null,
            // THE RUN THE PANEL SHOWS: the folder's own, else a stage's
            // folder's newest run's (§ 3a).
            record: b.record || (stg ? stg.record : null) || null,
            // WHY A STAGE'S FOLDER OPENS NOTHING, its pair's sentence (§ 2.4).
            noResult: stg && !stg.opens ? (stg.no_result || null) : null,
            files: (b.files || []).concat(lead.length ? [leadRow] : []),
        };
    }

    /** The server's reading of a file, as presenters take it --
     *  `{role, label, stage, parser, engine, engine_words, noun}`
     *  (`presenters.md` § 2): the file row's catalogue role, the run and
     *  rung its name reads back to (`runfiles.parse`, what `absorbs`
     *  compares) and the registry's verdict; and the engine that ran in the
     *  folder, with its words and the calculation's noun -- ``folder``'s,
     *  the folder answer, else the row's own (a listed file carries them).
     *  ``null`` for no row.  The one list of these fields: a listed file is
     *  built of it, and the mount is handed it. */
    function metaOf(row, folder) {
        if (!row) return null;
        const at = folder || row;
        return { role:   row.role || null,   label:  row.label || null,
                 stage:  row.stage || null,  parser: row.parser || null,
                 engine: at.engine || null,
                 engine_words: at.engine_words || null,
                 noun:   at.noun || null };
    }

    /**
     * Populate the <select> with one ``<optgroup>`` per inspector
     * category, each wrapping one ``<option>`` per result.  Mark
     * the current selection.  Defensive clear via firstChild loop
     * (not ``innerHTML = ""``) to avoid XSS reflection if a
     * filename ever contains tag chars.
     *
     * ``groups`` is the output of ``groupResultFiles``; if it's
     * empty (no results) the dropdown is cleared but stays in the
     * DOM.  Callers gate visibility by toggling ``barEl.hidden``.
     */
    /**
     * Fill the dropdown with a single non-selectable placeholder
     * option whose text explains the current empty state to the
     * user.  Called from the four no-results / error paths so the
     * picker bar stays visible (Refresh button reachable) instead
     * of disappearing entirely.
     */
    function _populatePlaceholder(selectEl, placeholderText) {
        while (selectEl.firstChild) {
            selectEl.removeChild(selectEl.firstChild);
        }
        selectEl.appendChild(_unchosenRow(placeholderText));
    }

    /* A selected, disabled first row for "the door picked nothing".
     * Without it the browser displays the first option anyway, so the menu
     * would name a file that is not mounted. */
    function _prependUnchosen(selectEl, text) {
        selectEl.insertBefore(_unchosenRow(text), selectEl.firstChild);
        selectEl.selectedIndex = 0;
    }

    /* THE MENU'S ROW THAT CHOOSES NOTHING -- disabled, selected, saying why
     * -- the one both of the above are made of. */
    function _unchosenRow(text) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = text;
        opt.disabled = true;
        opt.selected = true;
        return opt;
    }

    function _populate(selectEl, groups, currentPath) {
        while (selectEl.firstChild) {
            selectEl.removeChild(selectEl.firstChild);
        }
        for (const group of groups) {
            const og = document.createElement("optgroup");
            og.label = group.label;
            for (const r of group.entries) {
                const opt = document.createElement("option");
                opt.value = r.path;
                opt.textContent = labelForResult(r);
                opt.title = r.name;
                if (r.path === currentPath) {
                    opt.selected = true;
                }
                og.appendChild(opt);
            }
            selectEl.appendChild(og);
        }
    }

    /**
     * Render the "N of M, last updated X ago" meta line under the
     * dropdown.  Pure derivation from the results list + current
     * file path.
     */
    function _renderMeta(metaEl, results, currentPath) {
        if (!metaEl) return;
        const ix = results.findIndex(r => r.path === currentPath);
        if (ix < 0) {
            metaEl.textContent = results.length + " file" +
                (results.length === 1 ? "" : "s");
            return;
        }
        // The list is sorted newest-first; the user-facing "X of N"
        // counts from oldest to newest so a freshly-created result
        // shows as the highest index.
        const chronIx = results.length - ix;
        const cur = results[ix];
        const rel = root.molbuilder.timeAgo(cur.mtime);
        const parts = [chronIx + " of " + results.length];
        if (rel) parts.push(rel);
        metaEl.textContent = parts.join(" · ");
    }

    // -------- main mount ---------------------------------------- //

    /**
     * One-shot init.  Wires the picker to the projects sidebar so it
     * reacts to directory changes + file selection changes.  Call
     * once at /results page load.
     *
     * ``rootEl`` is the document or any ancestor of
     * #results-file-picker-bar; defaults to ``document`` so the
     * standard /results page just calls ``mount()`` with no args.
     */
    function mount(rootEl) {
        rootEl = rootEl || document;
        const barEl  = rootEl.querySelector("#results-file-picker-bar");
        const selEl  = rootEl.querySelector("#results-file-picker-select");
        const metaEl = rootEl.querySelector("#results-file-picker-meta");
        if (!barEl || !selEl) {
            // Template invariant broken; bail silently.  An empty
            // dispose is safer than throwing -- /results still works
            // without the picker.
            return { dispose() { /* nothing */ } };
        }

        const proj      = (root.molbuilder || {}).projects;
        const inspReg   = (root.molbuilder || {}).inspectors;
        // Shared string-constant namespace.  Centralised in
        // lib/constants.js so the picker's event strings can't drift
        // from the dispatcher's.
        const C         = (root.molbuilder || {}).constants;
        if (!proj || typeof proj.onChange !== "function"
            || !inspReg || typeof inspReg.pickResult !== "function") {
            // The picker depends on both the sidebar AND the inspector
            // registry.  Either missing means /results has a deeper
            // load-order problem; the fallback is to hide the picker
            // entirely and let the rest of the page work.
            console.warn(
                "[results-file-picker] projects sidebar or inspector "
                + "registry unavailable; picker disabled"
            );
            barEl.hidden = true;
            return { dispose() { /* nothing */ } };
        }

        // -- per-scan state.  ``aborter`` is replaced on each scan
        //    so an in-flight stale request is aborted when a new
        //    directory selection lands. -------------------------- //
        let aborter         = null;
        //: THE DIRECTORY THIS PANEL IS BOUND TO -- owned here, changed by
        //: ONE thing (Refresh, via `_alignToSidebar`).
        //: With the panel able to sit on a folder the sidebar has left,
        //: "which folder is this" is state somebody has to own.
        let boundDir        = null;
        //: Set by the Reload click, consumed by the next announcement.
        //: `results.md` 4 states the contract in four words -- *"Reload =
        //: open the same file again"* -- and for a viewer that neither polls
        //: nor listens for a refresh (structure) the
        //: remount IS the re-read, which the same-file no-op would skip.
        let forceNextAnnounce = false;
        //: What the SERVER said this directory is -- `{role, calculation}`
        //: or null when it does not say (project-layout.md § 1.4a).  Kept
        //: from the last scan so the empty state can render the answer
        //: instead of a generic sentence.
        let lastPlace       = null;
        let lastLadder      = null;   // the root's ladder (results.md § 2.4)
        let lastRecord      = null;   // the run's record (results.md § 3a)
        let lastNotifyOff   = null;   // its messages off (results.md § 3a)
        let lastFiles       = [];     // every file, with what it is, the
                                      // lead's row with them (§ 3b)
        //: THE FILE THE FOLDER OPENS OUTSIDE ITSELF, listed first -- a
        //: transmission run's report (§ 2), a run of points' point at
        //: work's file (§ 3a), or a stage's newest run's result (§ 0.1) --
        //: its path, and where it lies by the answer: "report", "at_work"
        //: or "stage".
        let lastLead        = "";
        let lastLeadLies    = "";
        let lastPoint       = null;   // the point the folder opens a report at
        let lastPoints      = null;   // the run of points' view (§ 3a)
        let lastNoResult    = null;   // why a stage's folder opens nothing
        let lastRunDir      = "";     // the folder the menu's paths are in
        let cachedResults   = [];  // last successful scan -- flat, newest first
        let cachedGroups    = [];  // same data bucketed via groupResultFiles;
                                   // ``_populate`` consumes this so we don't
                                   // re-group on every same-dir selection swap.
        let disposed        = false;
        // Transient parse-status timeout.  Set when a file selection
        // kicks off an inspector mount; cleared by the next selection
        // change, a fresh scan, the inspector's "ready" event (see
        // ``molbuilder:inspector:ready`` below), or a fallback timer
        // that reverts the meta line to the steady-state "N of M · X
        // ago" readout.
        let parseTimer      = null;
        // The file the parse status is currently FOR -- the inspector
        // ready handler clears the status only if it still matches
        // (a stale ready event from a previous file's mount can't
        // pull the status off a new file's parse).
        let parsingFor      = null;
        // Fallback "if no inspector ever signals ready, drop the
        // label after this long".  Longer than the real render
        // typically takes so the "Parsing…" label hands off
        // naturally; tuned for SIESTA .out files in the 5-10 MB
        // range which are the user's primary case.
        const PARSE_TIMEOUT_MS = 8000;

        function _abortInFlight() {
            if (aborter) {
                try { aborter.abort(); } catch (_) { /* ignore */ }
                aborter = null;
            }
        }

        // ---- transient-status helpers ------------------------- //
        // The picker's meta line doubles as a status surface: it
        // shows "Scanning for output files…" while a directory
        // listing is in flight, "Parsing <basename>…" while the
        // newly-mounted inspector loads its first frame, and the
        // steady-state "N of M · X ago" readout otherwise.
        //
        // Mutates ``metaEl`` directly so the picker's existing
        // _renderMeta path stays a pure derivation -- this keeps
        // unit tests of the pure helpers unchanged.

        function _showTransientStatus(message) {
            if (!metaEl) return;
            metaEl.textContent = message;
            // Class lets CSS distinguish transient status from the
            // steady-state meta (e.g. italicise + softer colour).
            metaEl.classList.add("is-busy");
        }

        function _showIdleMeta(file) {
            if (!metaEl) return;
            metaEl.classList.remove("is-busy");
            /* THE FILE THE FOLDER OPENS OUTSIDE ITSELF -- a transmission
             * run's report (results.md § 2), a run of points' point at
             * work's file (§ 3a), a stage's newest run's result (§ 0.1) --
             * is not one of the folder's files: the
             * "N of M" counts the folder's own, and it says only its age. */
            if (file && file === lastLead) {
                const hit = cachedResults.find(r => r.path === file);
                metaEl.textContent = (hit && root.molbuilder.timeAgo(hit.mtime))
                    || "";
                return;
            }
            _renderMeta(metaEl,
                        cachedResults.filter(r => r.path !== lastLead), file);
        }

        function _clearParseTimer() {
            if (parseTimer !== null) {
                clearTimeout(parseTimer);
                parseTimer = null;
            }
            parsingFor = null;
        }

        function _startParseStatus(file) {
            _clearParseTimer();
            if (!file) return;
            parsingFor = file;
            _showTransientStatus("Parsing " + _nameOf(file) + "…");
            parseTimer = setTimeout(() => {
                parseTimer = null;
                if (disposed) return;
                _showIdleMeta(file);
                parsingFor = null;
            }, PARSE_TIMEOUT_MS);
        }

        // Every presenter says ``molbuilder:inspector:ready`` on
        // ``document`` once its first render is on screen, or it could
        // not draw (`inspectors/lifecycle.js` `announceReady`; the
        // registry's error card too).  When that lands, drop the
        // "Parsing…" label early -- the user no longer needs the
        // acknowledgement.
        //
        // Guarded by ``parsingFor`` so a stale ready event from a
        // prior load can't clear a fresh parse status (rapid file-
        // switching case: A starts loading, user switches to B,
        // A's deferred ready fires; we want it to be a no-op).
        function _onInspectorReady(_evt) {
            if (disposed) return;
            if (parsingFor === null) return;
            const file = parsingFor;
            _clearParseTimer();
            parsingFor = null;
            _showIdleMeta(file);
        }

        /**
         * Scan ``dir`` via /api/results/dir, filter via
         * registry.pickResult, populate the dropdown.  Async; safe
         * to call concurrently (older calls are aborted).
         */
        function _scan(dir, currentFile) {
            _abortInFlight();
            _clearParseTimer();
            /* FORGET THE LAST DIRECTORY'S ANSWER HERE, once, rather than in
             * each of the four ways this scan can end.  Only the success
             * path can restate it, so a failed listing, an aborted scan or a
             * cleared sidebar cannot leave the previous directory's `place`
             * riding on the next announcement. */
            lastPlace = null;
            lastLadder = null;
            lastRecord = null;
            lastNotifyOff = null;
            lastFiles = [];
            lastLead = "";
            lastLeadLies = "";
            lastPoint = null;
            lastPoints = null;
            lastNoResult = null;
            lastRunDir = "";
            if (!dir) {
                // No directory selected (sidebar cleared).  Show
                // the picker bar in its placeholder state so the
                // user can still see the Refresh button -- they
                // may have just opened the page before navigating
                // the sidebar.  Empty dropdown + idle status.
                _populatePlaceholder(selEl,
                    "(navigate the Projects sidebar to a directory)");
                cachedResults = [];
                cachedGroups  = [];
                _showIdleMeta(null);
                return;
            }
            // Pre-show the picker bar with an empty dropdown + a
            // "Scanning…" status so the user sees that something is
            // happening DURING the fetch -- not just after it
            // resolves.
            while (selEl.firstChild) selEl.removeChild(selEl.firstChild);
            barEl.hidden = false;
            _showTransientStatus("Scanning for output files…");

            aborter = new AbortController();
            const signal = aborter.signal;
            // ASK THE DOOR.  `/api/results/dir` is the HTTP surface over
            // `parse.dirs` -- one call answering what is here, what reads
            // each file, and which one to open -- through THE ONE READER
            // (ui-contract.md § 12), whose ``cache: "no-store"`` keeps an
            // identical URL from serving a cached prior scan; ``signal``
            // aborts a superseded scan.
            askFolder(dir, { signal: signal })
                .then(answer => {
                    if (disposed || signal.aborted) return;
                    /* AND THE ANSWER HAS TO BE ABOUT THE FOLDER WE ASKED
                     * ABOUT -- the rule `said.dir !== _dir` keeps in Task
                     * setup.
                     *
                     * Abort is not the same guarantee.  `_abortInFlight`
                     * covers the common case, but a response already in the
                     * microtask queue when abort lands still resolves, and
                     * an abort that races a re-entrant scan does not order
                     * the two replies.  Clearing state cannot fix a LATE
                     * ANSWER; only tagging can, and the tag is free because
                     * `boundDir` is right here.
                     *
                     * Compared against OUR OWN request, not against
                     * `body.run_dir`: the server resolves symlinks, so its
                     * spelling of the path may legitimately differ from the
                     * one we sent, and a string compare on that would refuse
                     * every correct answer under a symlinked projects root. */
                    if (boundDir !== dir) return;
                    if (!answer.ok) {
                        // The listing failed, said in the reader's words.
                        // Keep the bar visible so Refresh is still
                        // clickable -- a transient error shouldn't
                        // strand the user; one Refresh click retries.
                        if (metaEl) metaEl.classList.remove("is-busy");
                        _populatePlaceholder(selEl,
                            "(directory listing failed: " + answer.error
                            + " — click Reload)");
                        cachedResults = [];
                        cachedGroups  = [];
                        _showIdleMeta(null);
                        return;
                    }
                    const body = answer.body;
                    lastRunDir = body.run_dir || dir;
                    /* THE ANSWER, READ ONCE (`readAnswer`, § 0.2): the
                     * folder's result files -- a run's master absorbing its
                     * working files, so the menu lists the RUN (§ 2.3) --
                     * with the file it opens outside itself listed FIRST,
                     * under its own heading; what it opens; the point the
                     * report opens at; the run of points' view at its root
                     * and at its stage's folder (§ 3a). */
                    const a = readAnswer(body, inspReg.pickResult);
                    const results = a.results;
                    const opens = a.opens;
                    lastLead = a.leadPath;
                    lastLeadLies = a.leadLies;
                    lastPoint = a.point;
                    lastPoints = a.points;
                    lastNoResult = a.noResult;
                    lastPlace = body.place || null;
                    lastLadder = body.ladder || null;
                    lastRecord = a.record;
                    lastNotifyOff = body.notify_off ?? null;
                    lastFiles = a.files;
                    cachedResults = results;
                    cachedGroups = groupResultFiles(a.lead, inspReg.pickResult)
                        .concat(groupResultFiles(a.here, inspReg.pickResult));
                    barEl.hidden = false;

                    /* ---- ONE DECISION ------------------------------- //
                     * What should be mounted for this directory -- a path,
                     * or nothing.  Three answers, one variable, because the
                     * announcement below must not depend on which of them
                     * happened.
                     *
                     * KEEP what is already showing if this directory still
                     * offers it; otherwise take THE DOOR'S PICK -- `openable`
                     * is the run door's answer (`runs.openable`), the path of
                     * the file this CALCULATION produced, the same file
                     * during the run and after it.  Taking `results[0]`
                     * instead differed from the door on 18 of 96 real run
                     * directories.
                     *
                     * AND NOTHING IS AN ANSWER.  When the door offers no
                     * pick, nothing here is this directory's product, so a
                     * fallback to `results[0]` shows something that is not
                     * the result and looks like one: measured 2026-09-19,
                     * the transmission rung -- holding `.TBT.nc` and both
                     * transmission curves -- opened `…util.csv`, the CPU
                     * utilisation samples; and a calculation root opened
                     * its own INPUT structure's sidecar as raw
                     * JSON.  The menu still lists every readable file; only
                     * the guess is gone.
                     *
                     * ONE VALUE: the chosen path both labels the menu and is
                     * announced, so the two cannot name different files. */
                    const keepCurrent =
                        currentFile && results.some(r => r.path === currentFile);
                    const byDoor = opens
                        ? results.find(r => r.path === opens)
                        : null;
                    const chosen = keepCurrent ? currentFile
                                 : (byDoor ? byDoor.path : null);

                    /* ---- ONE EXIT ----------------------------------- //
                     * `results.md` § 2.2: a scan that changes what is
                     * current ALWAYS announces it.  The announcement is
                     * structural: every path out of this scan passes
                     * through it, so the next branch cannot forget. */
                    if (metaEl) metaEl.classList.remove("is-busy");
                    if (chosen === null) {
                        if (a.noResult) {
                            /* A STAGE'S FOLDER WHOSE NEWEST RUN HOLDS NO
                             * RESULT: its pair's sentence, why and the way
                             * on, is the card's note (§ 0.1, § 2.4). */
                            _populatePlaceholder(selEl,
                                "(its newest run holds no result)");
                        } else if (results.length === 0) {
                            _populatePlaceholder(selEl,
                                "(no result file in this folder)");
                        } else {
                            _populate(selEl, cachedGroups, null);
                            _prependUnchosen(selEl,
                                "— nothing here is this directory's result; "
                                + "pick a file —");
                        }
                        _showIdleMeta(null);
                        _emitFileSelected("", true);
                        return;
                    }
                    _populate(selEl, cachedGroups, chosen);
                    /* ONE EXIT, ALWAYS ANNOUNCED, the `keepCurrent` arm too:
                     * on the FIRST scan of a page load that arm is what runs
                     * whenever the remembered file is still in the listing.
                     * The list is
                     * the only thing that decides what is shown, so it says so
                     * every time; `viewer.js` no-ops when the file has not
                     * actually changed, which is what makes a tab-re-entry
                     * rescan cheap instead of a remount. */
                    _adoptSelection(chosen);
                })
                .catch(err => {
                    console.warn(
                        "[results-file-picker] scan failed; "
                        + "showing placeholder",
                        err
                    );
                    if (metaEl) metaEl.classList.remove("is-busy");
                    _populatePlaceholder(selEl,
                        "(scan failed — click Reload to retry)");
                    cachedResults = [];
                    cachedGroups  = [];
                    _showIdleMeta(null);
                });
        }

        /**
         * Make ``path`` the current file: mirror it to the sidebar via
         * ``projects.setShared`` and announce it with
         * ``molbuilder:results:fileSelected`` so the /results dispatcher
         * mounts the matching inspector.  No-op if the sidebar is locked
         * (setShared returns ok:false; we log + don't retry).
         *
         * The CALLER labels the menu with the same path first -- announcing
         * and labelling are two uses of one chosen value (results.md § 2.2),
         * not two derivations.
         */
        /**
         * Mirror this pick into the sidebar's pointer -- ONLY when the
         * sidebar is already listing our folder.  Returns false when the
         * caller should stop (a refusal), true otherwise.
         *
         * MIRRORING IS A COURTESY: it highlights the row you picked, and
         * that is meaningful only while the sidebar is showing this folder.
         * Bound to A, browsing B, a mirrored pick would snap the sidebar back
         * to A: `_divergedFromSidebar()` would then answer false, the header
         * would drop its warning while the sidebar visibly still lists B, and
         * Reload could no longer reach B at all.
         *
         * THIS IS ONE FUNCTION so the automatic pick and the MANUAL one
         * share the guard.  Two call sites, one rule.
         */
        function _mirrorToSidebar(path) {
            if (_divergedFromSidebar()) return true;
            // A FILE OUTSIDE THE FOLDER -- the report a transmission run's
            // folder opens (§ 2), a point at work's file (§ 3a), a stage's
            // newest run's result (§ 0.1) -- has no
            // row in it to highlight: only one of the folder's own files,
            // by the answer (`_liesOf`), is mirrored.
            if (_liesOf(path) !== "folder") return true;
            const r = proj.setShared(lastRunDir, path);
            if (r && r.ok === false) {
                console.warn(
                    "[results-file-picker] selection refused:", r.error);
                return false;
            }
            return true;
        }

        function _adoptSelection(path) {
            if (!path) return;
            if (!_mirrorToSidebar(path)) return;
            _emitFileSelected(path, true);
        }

        /** The name the server gives a file of the answer -- shown, never
         *  cut from its path. */
        function _nameOf(path) {
            const hit = cachedResults.find(r => r.path === path)
                || lastFiles.find(f => f.path === path);
            return hit ? hit.name : path;
        }

        /** Where ``path`` lies, by the answer (results.md § 0.3): one of
         *  the folder's files, or the file it opens outside itself. */
        function _liesOf(path) {
            if (!path) return "";
            if (path === lastLead) return lastLeadLies;
            return lastFiles.some(f => f.path === path) ? "folder" : "";
        }

        /**
         * Re-scope the menu to ``dir`` -- the ONE path that changes which
         * directory the picker is listing.
         *
         * ``preferredFile`` is kept if this directory still offers it, so a
         * reload does not jump you to a different result.
         */
        function _rescanDir(dir, preferredFile) {
            /* BIND FIRST, ANNOUNCE FIRST -- and the header is written to
             * survive it.  `boundDir` has to move before the fetch, because
             * the fetch's own resolver keys off it; so for one round-trip
             * (seconds on a cold NFS mount) the panel is bound to a folder
             * it has not read, still showing the previous folder's file.
             *
             * That window is not hypothetical: if the scan then FAILS -- the
             * folder was deleted, the route answers 404 -- there is no
             * announcement to correct it and the state is permanent until
             * the next Reload.
             *
             * The guard is in `_renderStatus`, not here: until the new
             * folder's answer says where the mounted file lies (`lies`), it
             * says "showing <path>, which is not in this folder".  Binding
             * early is then safe because the header cannot imply the file
             * came from the new folder. */
            boundDir = dir;
            _announceScope();
            _scan(dir, preferredFile || "");
        }

        /* THE SIDEBAR DOES NOT MOVE THIS PANEL.  Browsing is browsing
         * (user, 2026-09-19).
         *
         * The header names the folder these results came from and says when
         * the sidebar has left it; that is what keeps the panel honest
         * without following the sidebar, and it lets you scroll around
         * without losing your place.  If the readout ever goes away, this
         * subscription has to come back.
         *
         * Re-scans happen on two things: Reload (which re-points the panel
         * at the sidebar) and tab re-entry (which re-reads the folder it is
         * already on).  A pick in the menu announces; it does not re-scan.
         */
        function _announceScope() {
            try {
                document.dispatchEvent(new CustomEvent(
                    C.EVENT_SCOPE_CHANGED,
                    { detail: { dir: boundDir,
                                diverged: _divergedFromSidebar() } }));
            } catch (_) { /* older headless runners */ }
        }

        /* The ONE thing the sidebar still reaches: the header's wording.
         * No scan, no re-scope, no mount -- `_announceScope` dispatches a
         * display-only event.  Keeping this subscription is what lets the
         * readout stay true while you browse, which is the condition the
         * note above attaches to not following. */
        const unsubscribeSelection = proj.onChange(function () {
            _announceScope();
        });

        document.addEventListener(C.EVENT_INSPECTOR_READY,
                                  _onInspectorReady);

        /* THE MENU NAMES WHAT IS SHOWN, whoever announced it (§ 2.2): a run
         * picked off the ladder is shown from its own folder
         * (`results/viewer.js` `_pickRun`, § 2.4), so the menu's first row
         * says which run; any other announcement -- back to the
         * calculation, a transmission row's *open*, this picker's own --
         * names its file in the menu again. */
        function _onFileSelected(evt) {
            const d = (evt && evt.detail) || {};
            const was = selEl.querySelector("option[data-picked-run]");
            if (was) selEl.removeChild(was);
            if (d.picked_run) {
                const shownFile = d.name || proj.relativeToProjects(d.file);
                _prependUnchosen(selEl, "(showing " + shownFile
                    + ", a run picked from the ladder)");
                selEl.options[0].setAttribute("data-picked-run", "");
                return;
            }
            _revertSelectTo(d.file || "");
        }
        document.addEventListener(C.EVENT_FILE_SELECTED, _onFileSelected);

        // -- dropdown change handler ----------------------------- //
        //
        // Two side-effects per pick:
        //
        //   1. setShared(dir, file) mirrors the sidebar's current
        //      pointer so the sidebar UI highlights the active
        //      file (cosmetic; the sidebar does not steer the
        //      inspector on /results).
        //
        //   2. dispatch ``molbuilder:results:fileSelected`` so the
        //      /results dispatcher mounts the matching inspector.
        //      A custom event (vs. a method call) keeps the picker
        //      decoupled from the dispatcher's module identity.
        /** The server's answer for one path (`metaOf`), so the viewer
         * dispatches on it instead of re-reading the name. */
        function _metaFor(file) {
            return metaOf((cachedResults || []).find(r => r.path === file));
        }

        /* ``rescan``: this announcement is a scan's, no person's choice --
         * a run picked off the ladder stays picked (results.md § 2.4). */
        function _emitFileSelected(file, rescan) {
            const forced = forceNextAnnounce;
            forceNextAnnounce = false;
            /* "Parsing…" STARTS BEFORE THE ANNOUNCEMENT, because a viewer
             * may answer inside it: the one already showing this file says
             * ready at once, from within the listener this dispatch runs.
             * Started after, the status would meet that answer with nothing
             * to clear and then wait out its whole timer. */
            _startParseStatus(file);
            try {
                document.dispatchEvent(new CustomEvent(
                    C.EVENT_FILE_SELECTED,
                    /* `place` RIDES ALONG so the empty state can say what
                     * this directory IS rather than guessing.  The server
                     * already answered it in the same response the menu was
                     * built from (`/api/results/dir`, project-layout.md
                     * § 1.4a), so a stage container and a folder nobody
                     * described do not get the same sentence. */
                    /* `dir` and `diverged` ride along for the same reason
                     * `place` does -- the header has to NAME the folder these
                     * results come from, and say when the sidebar has moved on
                     * without them.  That readout is not decoration:
                     * unbinding the panel from the sidebar is only safe
                     * because this is said out loud. */
                    /* `record` rides along for the Run panel (§ 3a), which
                     * listens to this event and nothing else: the run the
                     * folder's files came from -- a stage's folder, its
                     * newest run -- or null for a folder with no run in it
                     * -- and `points`, a run of points' view, at its root
                     * and at its stage's folder; `notify_off`, its
                     * messages' switch, and `run_dir`, the folder the answer
                     * was read for, which the switch is sent for.
                     * `files` -- EVERY file of
                     * the folder, each with what it is (`about`), and the
                     * file the menu lists first beside them, the report, the
                     * point at work's or the stage's newest run's -- rides for the file card
                     * (§ 3b), which explains a file the menu does not list
                     * as readily as one it does. */
                    /* `point` rides with the report the folder opens -- a
                     * transmission run's, at its point, or at a run of
                     * points' root or its stage's folder at its point at
                     * work's (§ 0.1, § 2):
                     * the viewer selects it, as the ladder row's *open*
                     * does. */
                    { detail: { file: file || "", meta: _metaFor(file),
                                name: file ? _nameOf(file) : "",
                                lies: _liesOf(file),
                                point: (file && file === lastLead)
                                    ? lastPoint : null,
                                place: lastPlace, ladder: lastLadder,
                                record: lastRecord, points: lastPoints,
                                notify_off: lastNotifyOff,
                                run_dir: lastRunDir,
                                files: lastFiles,
                                no_result: lastNoResult,
                                dir: boundDir,
                                diverged: _divergedFromSidebar(),
                                rescan: !!rescan,
                                force: forced } }));
            } catch (_) {
                // CustomEvent should always be available in supported
                // browsers; the try/catch is belt + braces for older
                // headless test runners.
            }
        }
        function _onSelectChange() {
            const newPath = selEl.value;
            if (!newPath) return;
            if (!_mirrorToSidebar(newPath)) {
                _revertSelectTo(/*last-known good*/ null);
                return;
            }
            _emitFileSelected(newPath);
        }

        function _revertSelectTo(path) {
            const opts = selEl.options;
            for (let i = 0; i < opts.length; i += 1) {
                if (opts[i].value === path) {
                    selEl.selectedIndex = i;
                    return;
                }
            }
        }

        selEl.addEventListener("change", _onSelectChange);

        // -- coming back to the tab: re-read the bound folder, once ---- //
        //
        // Coming back is the page turning visible (`results.md` § 2.1,
        // *Come back to the browser tab*): ``visibilitychange`` to
        // ``visible``.  A tab brought to the front fires it, and so does a
        // page restored from the back/forward cache, which turns visible
        // just before its ``pageshow`` (HTML, *reactivate a Document*).  A
        // restored page holds the listing it had when you left -- no module
        // re-run, no sidebar event -- and a tab left behind holds one as
        // old, so files written while you were away would never appear.
        // One event, one listener, one scan: a second listener on the
        // restore's ``pageshow`` would scan again and throw the first away.
        //
        // The re-read is unconditional: the folder is the same, its
        // listing may not be.

        /** Is the sidebar somewhere else than this panel? */
        function _divergedFromSidebar() {
            if (!boundDir || !proj
                || typeof proj.getCurrentDir !== "function") return false;
            const cur = proj.getCurrentDir();
            return !!cur && cur !== boundDir;
        }

        /**
         * REFRESH -- the one gesture that re-points this panel.
         *
         * Reads where the sidebar is now, binds to it, and scans.  This is
         * the whole of the sidebar's authority over the Results tab
         * (`results.md` § 2.1): browsing does nothing, Refresh
         * adopts.  `preferredFile` keeps your pick when the new listing
         * still offers it.
         */
        function _alignToSidebar() {
            if (disposed) return;
            if (!proj || typeof proj.onChange !== "function") return;
            // ONE reader owns the per-tab keying (projects.md § 2) --
            // projects.getCurrentDir()/getCurrentFile().  When that reader
            // is absent (the sidebar module never mounted) there is nothing
            // compliant to ask: a raw shared-key read here would answer with
            // another tab's place.
            const cur = (typeof proj.getCurrentDir === "function")
                ? proj.getCurrentDir()
                : "";
            if (!cur) {
                // Nothing to adopt -- the sidebar has not resolved a folder
                // yet.  Say so and RELEASE THE BUTTON: the busy class is set
                // by the click handler and cleared only inside `_scan`, so
                // bailing without it would disable Reload for the rest of the
                // page load -- on the one screen whose empty state tells you
                // to press it.
                _populatePlaceholder(selEl,
                    "(no project directory yet — pick one in the sidebar)");
                _showIdleMeta(null);
                return;
            }
            // THE MENU'S CHOICE, NOT THE SIDEBAR'S FILE: a sidebar
            // SINGLE-CLICK -- which the contract says does nothing here --
            // must not decide what the next Reload mounts.  Both rescan
            // paths agree where "the file we want" comes from.
            _rescanDir(cur, _currentChoice());
        }

        /**
         * TAB RE-ENTRY -- re-read the folder we are ALREADY on.
         *
         * Coming back to the browser tab shows files written while you were
         * away; it must not re-point the panel at wherever the sidebar
         * drifted, because nobody asked it to.
         *
         * Before the first bind there is nothing to re-read, so the very
         * first one adopts -- that is the initial bind, not a re-point.
         */
        function _rescanBound() {
            if (disposed) return;
            if (boundDir === null) { _alignToSidebar(); return; }
            _rescanDir(boundDir, _currentChoice());
        }

        /** What the menu is showing right now, so a rescan can keep it. */
        function _currentChoice() {
            return (selEl && selEl.value) ? selEl.value : "";
        }

        function _onPageShow(evt) {
            /* A FRESH LOAD'S BIND, AND NOTHING ELSE.  ``pageshow`` fires on
             * every load (``persisted`` false) and on a restore from the
             * back/forward cache (``persisted`` true).  A restore is a coming
             * back, already re-read by `_onVisibilityChange`: the page turned
             * visible just before this event.  A fresh load was scanned by
             * the mount's initial bind below; only a mount that found no
             * folder yet binds here (`results.md` § 2.1, *Open the tab*). */
            if (!(evt && evt.persisted) && boundDir === null) {
                _alignToSidebar();
            }
        }

        function _onVisibilityChange(_evt) {
            if (root.document
                && root.document.visibilityState === "visible") {
                _rescanBound();
            }
        }

        if (root.addEventListener) {
            root.addEventListener("pageshow", _onPageShow);
        }
        if (root.document && root.document.addEventListener) {
            root.document.addEventListener(
                "visibilitychange", _onVisibilityChange);
        }

        // Initial bootstrap: the bind, made as the mount runs.  A fresh
        // load's ``pageshow`` comes only AFTER mount returns, and binds only
        // a panel this call found no folder for (`_onPageShow`).
        //
        // This one DOES read the sidebar -- it is the initial bind, and
        // `projects` already keeps a per-page folder slot (`projects.md`
        // § 2, "the Results tab keeps its run folder"), so what it adopts is
        // where this tab was last pointed, not some other tab's place.
        _alignToSidebar();

        // -- Refresh button: explicit user-driven rescan -------- //
        //
        // Click-stacking guard: a double-click would otherwise fire
        // two _alignToSidebar calls, each spawning its own fetch +
        // resolver — the later resolver wins, but the wasted scan
        // can leave the meta line flickering through two transient
        // statuses.  Disable the button while a scan is in flight;
        // re-enable when ``cachedResults`` lands or the picker
        // hides itself.  ``aborter`` is the picker's per-scan
        // AbortController; we tie the button state to its
        // presence.  The CSS rule on .result-list-refresh:disabled
        // shifts cursor to ``wait`` so the disabled state reads as
        // "doing it" rather than "not allowed".
        const refreshBtn = rootEl.querySelector("#results-file-picker-refresh");
        function _setRefreshBusy(busy) {
            if (refreshBtn) refreshBtn.disabled = !!busy;
        }
        function _onRefreshClick() {
            if (disposed) return;
            if (refreshBtn && refreshBtn.disabled) return;
            _setRefreshBusy(true);
            // Brief visual ack so the click feels responsive even
            // when the listing is already up-to-date.
            _showTransientStatus("Reloading…");
            // RELOAD OPENS THE FILE AGAIN (web/results.md § 2): the scan's
            // announcement is forced, so the viewer on screen is put away and
            // mounted afresh -- the clean reload a file switch gives (§ 4).
            forceNextAnnounce = true;
            _alignToSidebar();
        }
        if (refreshBtn) {
            refreshBtn.addEventListener("click", _onRefreshClick);
        }
        // Hook the button's busy state to the picker's scan
        // lifecycle without re-plumbing _scan.  Watch the meta
        // line's ``is-busy`` class — true during scan + parse —
        // and clear the busy flag when it goes back to idle.
        // MutationObserver is the cleanest signal that doesn't
        // require touching _scan's internals (and survives the
        // edge case where the scan resolves to an empty dir, which
        // hides the bar entirely).
        const _metaObserver =
            (metaEl && typeof MutationObserver === "function")
                ? new MutationObserver(() => {
                    if (!refreshBtn) return;
                    if (!metaEl.classList.contains("is-busy")) {
                        _setRefreshBusy(false);
                    }
                })
                : null;
        if (_metaObserver) {
            _metaObserver.observe(metaEl, {
                attributes: true,
                attributeFilter: ["class"],
            });
        }

        // -- disposer ------------------------------------------- //
        return {
            dispose() {
                disposed = true;
                _abortInFlight();
                _clearParseTimer();
                try {
                    document.removeEventListener(
                        C.EVENT_INSPECTOR_READY, _onInspectorReady);
                    document.removeEventListener(
                        C.EVENT_FILE_SELECTED, _onFileSelected);
                } catch (_) { /* ignore */ }
                try { selEl.removeEventListener("change", _onSelectChange); }
                catch (_) { /* ignore */ }
                try { if (refreshBtn) {
                    refreshBtn.removeEventListener("click", _onRefreshClick);
                } }
                catch (_) { /* ignore */ }
                try { if (_metaObserver) _metaObserver.disconnect(); }
                catch (_) { /* ignore */ }
                try { if (unsubscribeSelection) unsubscribeSelection(); }
                catch (_) { /* ignore */ }
                try {
                    if (root.removeEventListener) {
                        root.removeEventListener("pageshow", _onPageShow);
                    }
                } catch (_) { /* ignore */ }
                try {
                    if (root.document
                        && root.document.removeEventListener) {
                        root.document.removeEventListener(
                            "visibilitychange", _onVisibilityChange);
                    }
                } catch (_) { /* ignore */ }
            },
        };
    }

    // -------- export -------------------------------------------- //

    root.molbuilder = root.molbuilder || {};
    root.molbuilder.resultsFilePicker = {
        mount:               mount,
        filterToResultFiles: filterToResultFiles,
        groupResultFiles:    groupResultFiles,
        headingOf:           headingOf,
        absorbSatellites:    absorbSatellites,
        readAnswer:          readAnswer,
        askFolder:           askFolder,
        metaOf:              metaOf,
        _labelForResult:     labelForResult,
    };
})(typeof window !== "undefined" ? window : this);
