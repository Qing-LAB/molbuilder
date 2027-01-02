/* /results tab front-end controller (registry-driven dispatch).
 *
 * Mounts whatever the file picker announces, via
 * ``window.molbuilder.inspectors`` (see lib/inspectors/registry.js
 * for the contract).  Nothing in the sidebar reaches this panel;
 * the picker's list is the only source (results.md § 2.1).
 *
 * The dispatch is intentionally tiny: pick + mount + dispose.  All
 * file-type-specific logic lives in the inspector modules under
 * ``static/lib/inspectors/``.  Adding a new file type is one new
 * inspector module + a ``<script>`` tag in results.html; no edit
 * to this file.
 *
 * Mount context: we build it ONCE here and pass it explicitly to
 * registry.mount().  A future /results-style page (e.g. a "compare
 * runs" tab) can build its own context with a custom showError without
 * patching registry.js.
 */
(function () {
    "use strict";

    /* A POINT OF A RUN AS THE UI NAMES IT -- `Frame 2 of 3 · 0.2 V`, *the
     * force constants* -- the one wording the report's table and legend use
     * too (`lib/results/point-words.js`; results.md § 2.5).  A module,
     * loaded once; the ladder is drawn once it is. */
    let _runPointWords = null;
    const _wordsReady = import("/static/lib/results/point-words.js")
        .then((m) => { _runPointWords = m.runPointWords; });

    const $ = (id) => document.getElementById(id);

    const els = {
        host:           null,
        fallback:       null,
        fileReadout:    null,
        kindReadout:    null,
        actions:        null,
        loadingOverlay: null,   // lock-down cover shown during an async load
    };

    // The currently-mounted inspector's handle, or null when the
    // fallback is showing.  Disposing happens BEFORE the next mount
    // so handlers / timers / observers from the previous inspector
    // can't leak into the new one.
    let currentHandle = null;

    // Safety net: never leave the cover up forever if a ready event never lands.
    let loadingTimer = null;
    const LOADING_TIMEOUT_MS = 15000;

    // The mount context built once at init.  Captures the host
    // element.  Inspectors read showError and exportAsks off it.
    let mountContext = null;
    /* WHAT THE MOUNTED VIEWER SHOWS THAT ITS CALCULATION'S EXPORT TAKES
     * (`ctx.exportAsks`, presenters.md § 2), forgotten as it is put away;
     * and the Export bar's own count, so a slower offer never lands over a
     * newer selection's. */
    let shownAsks = null;
    let exportSeq = 0;
    let exportAt = null;      // the selection the bar on screen was decided for
    //: What is on screen right now -- the comparison the re-announce guard
    //: in `_onSelectionChange` makes.  `currentHandle` alone cannot answer
    //: it: it says something is mounted, not which file it is showing.
    let mountedFile = "";
    let mountedName = "";
    //: The name the header gives the file on screen: its heading in the
    //: menu (`resultsFilePicker.headingOf`, presenters.md § 2).
    let mountedHeading = "";
    //: The folder whose announcement last opened the report at its point
    //: -- reading that folder again (a tab re-entry, Reload) leaves the
    //: point you picked since in place, even where the folder's point moved
    //: on, a run of points' point at work (results.md § 2); another
    //: folder's point is a new pick.
    let pointFolder = null;

    //: The scope last announced, so a caller that does not know it cannot
    //: erase it.  See `_renderStatus`.
    let _scope = null;

    /* THE ROOT'S OWN ANNOUNCEMENT, kept while a run picked off its ladder
     * is on screen (results.md § 2.4): `rootDir` names the calculation the
     * ladder belongs to, `rootSel` is what *back to the calculation*
     * re-announces, `pickedRun` says a run is showing in its place. */
    let rootDir = "";
    let rootSel = null;
    /* WHEN EACH LADDER WAS READ -- stamped as its answer lands, so a redraw
     * of the same reading (a run picked off it, *back to the calculation*,
     * both re-announcing the one ladder) keeps the read's own time
     * (results.md § 2.4). */
    const _readAt = new WeakMap();
    let pickedRun = false;
    let pickedDir = "";         // the folder of the run picked
    let pickSeq = 0;            // the newest pick; a later answer wins

    /* WHAT THE LADDER SAYS under its table -- a pick that failed, or how to
     * reach a transmission point when the report is not on screen.  Held
     * here, not on the element: every announcement redraws the ladder, and
     * the click that asks for the line announces too.  Any announcement
     * clears it; what sets it does so after its own. */
    let ladderSaid = ["", null];      // [the words, their severity]
    let ladderSaidEl = null;
    function _sayOnLadder(text, kind) {
        ladderSaid = [text || "", kind || null];
        if (ladderSaidEl) {
            // THE ONE STATUS WRITER (`lib/status.js`), with its severity.
            window.molbuilder.status.set(ladderSaidEl, ladderSaid[0],
                                         ladderSaid[1]);
            ladderSaidEl.hidden = !ladderSaid[0];
        }
    }

    /* PICK A RUN IN PLACE: ask the run door for that run's folder -- the
     * same answer the picker builds a folder's menu from, read through the
     * picker's one reading of it (`readAnswer`, results.md § 0.2) -- and
     * announce the file it opens NOW with the root's ladder kept, so the
     * Run panel reads that run's record and the ladder stays above it; the
     * sidebar is not moved.  Never the ladder's word for the file, read at
     * the last scan: a run of points' point at work moves on between the
     * two (§ 2.4, § 3a).  The row names the folder whole (§ 0.3).
     * `rescan`: the scan's announcement that asks again for the run already
     * picked; what it opens is mounted as that scan's own file would be, and
     * a run that no longer opens leaves the pick, the calculation shown. */
    function _pickRun(r, rescan) {
        const mine = ++pickSeq;
        const shown = _shown(r.dir);
        const mb = window.molbuilder || {};
        const refused = (words, kind) => {
            if (rescan) _backToRoot();
            _sayOnLadder(words, kind);
        };
        // THE FOLDER'S ONE QUESTION, the picker's (`askFolder`).
        mb.resultsFilePicker.askFolder(r.dir)
            .then((answer) => {
                if (mine !== pickSeq) return;
                if (!answer.ok) {
                    refused("Could not open " + shown + ": " + answer.error
                        + ".", "error");
                    return;
                }
                const body = answer.body;
                const a = mb.resultsFilePicker.readAnswer(
                    body, mb.inspectors && mb.inspectors.pickResult);
                if (!a.opens) {
                    refused(shown + " opens no result now"
                        + (rescan ? "." : " \u2014 click Reload to read the "
                                          + "ladder again."), "warn");
                    return;
                }
                const listed = a.results.find((f) => f.path === a.opens)
                    || null;
                const hit = listed
                    || a.files.find((f) => f.path === a.opens) || null;
                pickedRun = true;
                pickedDir = r.dir;
                document.dispatchEvent(new CustomEvent(
                    mb.constants.EVENT_FILE_SELECTED,
                    { detail: {
                        file: a.opens,
                        name: hit ? hit.name : "",
                        lies: "picked",
                        meta: mb.resultsFilePicker.metaOf(listed),
                        place: body.place,
                        dir: rootDir, diverged: false,
                        ladder: rootSel ? rootSel.ladder : null,
                        record: a.record,
                        notify_off: body.notify_off ?? null,
                        run_dir: body.run_dir,
                        point: a.opens === a.leadPath ? a.point : null,
                        points: a.points,
                        files: a.files,
                        force: rescan ? !!rescan.force : true,
                        picked_run: true,
                    } }));
            })
            .catch((e) => {
                if (mine !== pickSeq) return;
                refused("Could not open " + shown + ": "
                    + (e && e.message ? e.message : e) + ".", "error");
            });
    }

    /* REBUILD A STAGE'S RESULT (results.md § 2.4): what `jobset consolidate`
     * does for its newest run, then the ladder read again and drawn; what
     * came of it is said under the table.  A run picked off the ladder stays
     * as it is shown: its row's *open* reads it again. */
    async function _rebuild(stage, dir) {
        const mb = window.molbuilder;
        const root = rootDir;
        // UNDER THE PAGE'S ONE FENCE (ui-contract.md § 10), which gives the
        // focus back to the row's button drawn again.
        await mb.pageBusy.run("Rebuilding " + stage + "'s result from its "
            + "run's files\u2026", [], async () => {
            const a = await mb.server.ask("/api/results/rebuild",
                                          { method: "POST", body: { path: dir } });
            const again = a.ok && !a.body.kept
                ? await mb.resultsFilePicker.askFolder(root) : null;
            // ANOTHER CALCULATION OPENED MEANWHILE: nothing of this one is shown.
            if (root !== rootDir || !rootSel) return;
            if (again && again.ok && again.body.ladder) {
                rootSel = Object.assign({}, rootSel,
                                        { ladder: again.body.ladder });
                _readAt.set(again.body.ladder, new Date());
                _renderLadder(again.body.ladder);
            }
            if (!a.ok) {
                _sayOnLadder(stage + ": not rebuilt \u2014 " + a.error, "error");
            } else if (a.body.kept) {
                _sayOnLadder(stage + ": not rebuilt \u2014 " + a.body.kept,
                             "warn");
            } else {
                // ITS LINE, and each file of its run that did not read.
                const unread = a.body.unread || [];
                _sayOnLadder(stage + ": rebuilt from its run's files"
                    + (a.body.line ? " \u2014 " + a.body.line : "")
                    + (unread.length ? " \u2014 not read: " + unread.join("; ")
                                     : ""),
                    unread.length ? "warn" : null);
            }
        });
    }

    function _backToRoot() {
        if (!rootSel) return;
        /* FORCED ONLY WHEN A RUN IS SHOWING in the root's place: the root's
         * own file is then a new mount.  With the report already on screen
         * the same-file guard keeps it -- the curves added and the tab
         * chosen stay (results.md § 2.5) -- and a selection lands on it. */
        const wasPicked = pickedRun;
        pickedRun = false;
        pickedDir = "";
        document.dispatchEvent(new CustomEvent(
            window.molbuilder.constants.EVENT_FILE_SELECTED,
            { detail: Object.assign({}, rootSel, { force: wasPicked }) }));
    }

    /* A PATH AS SHOWN: from the projects folder, as the sidebar names it --
     * only shown; every path sent stays whole (results.md § 0.3). */
    function _shown(p) {
        const proj = window.molbuilder && window.molbuilder.projects;
        return proj ? proj.relativeToProjects(p) : (p || "");
    }

    /**
     * The header answers WHERE rather than WHAT.
     *
     * The dropdown owns the filename.  This owns the folder, which is the
     * thing that can now differ from where the sidebar is pointing -- and it
     * is the reason the panel is allowed to stop following it.  When the two
     * have parted it says so, and names the gesture that closes the gap.
     */
    function _renderStatus(file, heading, scope) {
        /* THE LAST SCOPE STICKS.  Callers that know nothing about the folder
         * -- `_showFallback`, and `init`'s first paint -- pass none, and the
         * readout keeps the bound folder rather than "No folder selected". */
        if (scope) _scope = scope;
        const sc = _scope || { dir: "", diverged: false };
        /* WHERE THE FILE LIES IS THE ANSWER'S, never a path's prefix
         * (results.md § 0.3): one of the folder's files, the report it
         * opens, the point at work's file, a stage's newest run's result, a
         * run picked off the ladder -- or, its folder's answer not landed
         * yet, elsewhere. */
        const lies = file ? (sc.lies || "elsewhere") : "";
        if (els.fileReadout) {
            const dir = sc.dir || "";
            let text;
            if (!dir) {
                text = file ? (sc.name || _shown(file)) : "No folder selected";
            } else if (!file) {
                text = _shown(dir) + " / (nothing selected)";
            } else if (lies === "folder") {
                text = _shown(dir) + " / " + (sc.name || _shown(file));
            } else if (lies === "report") {
                /* THE FOLDER'S OWN ANSWER, outside it by design: a
                 * transmission run's result is its calculation's report at
                 * its point (results.md § 2). */
                text = _shown(dir) + "  \u2014 its result is its calculation's "
                     + "report, " + _shown(file);
            } else if (lies === "at_work") {
                /* A RUN OF POINTS' ROOT opens its point at work's file until
                 * its own result is written (results.md § 3a). */
                text = _shown(dir) + "  \u2014 the point at work's file, "
                     + _shown(file);
            } else if (lies === "stage") {
                /* A STAGE'S FOLDER opens its newest run's result
                 * (results.md § 0.1). */
                text = _shown(dir) + "  \u2014 its newest run's result, "
                     + _shown(file);
            } else if (lies === "picked") {
                /* A RUN PICKED OFF THE ROOT'S LADDER (results.md § 2.4):
                 * its folder under the calculation, by design -- not the
                 * divergence the readout below warns about. */
                text = _shown(dir) + "  \u2014 a run picked from its ladder, "
                     + _shown(file);
            } else {
                /* THE FILE IS NOT IN THE BOUND FOLDER, so do not write it as
                 * if it were.  `<bound>/<name>` is a path that does not
                 * exist, and printing it would put a plausible name over
                 * another run's numbers.  It happens for one round-trip
                 * after every Reload, and permanently when that Reload's
                 * scan fails. */
                text = _shown(dir) + "  \u2014 showing " + _shown(file)
                     + ", which is not in this folder";
            }
            if (sc.diverged) {
                text += "  \u2014 the sidebar has moved on; Reload to follow";
            }
            els.fileReadout.textContent = text;
            const diverged = !!sc.diverged || lies === "elsewhere";
            els.fileReadout.classList.toggle("is-diverged", diverged);
            window.molbuilder.status.tone(els.fileReadout,
                                          diverged ? "warn" : null);
            // the whole line, warning included -- the ellipsis may hide it
            els.fileReadout.title = text;
        }
        if (els.kindReadout) {
            // The kind readout is rendered as an accent pill by
            // results/style.css; no parens needed, the visual
            // treatment is the separator.  It names the file as the menu
            // heads it (presenters.md § 2).  Empty -> the :empty CSS
            // rule hides the pill entirely (no stray chip when
            // nothing is mounted).
            els.kindReadout.textContent = heading || "";
        }
    }

    //: WHAT THE EMPTY STATE SAYS OF A FOLDER: the server's sentence for what
    //: the folder is (`place.says`, `runs._PLACE_SAYS`), in the same response
    //: the menu is built from.  No role is not "neither" -- it is *unknown*,
    //: and says so; unless the server says why none is known, a record of
    //: the folder's that does not read (`place.says`, its words).
    const PLACE_NOTE_UNKNOWN =
        "This directory is not marked as part of a calculation, so only "
        + "what is in it can be shown \u2014 nothing about what it belongs to.";
    //: A RUN OF POINTS' ROOT, as the server says it is (`place.of_points`):
    //: one run, its points below it
    //: (`execution/runs-of-points.md` § 1.1), nothing at work yet.
    const PLACE_NOTE_POINTS =
        "This is a run of points: one run, each point a folder below it "
        + "\u2014 open a point, or its calculation for every point's state.";

    function _renderPlaceNote(place, noResult) {
        const el = els.fallback
            && els.fallback.querySelector(".results-place-note");
        if (!el) return;
        const role = place && place.role;
        // A STAGE'S FOLDER WHOSE NEWEST RUN HOLDS NO RESULT, in its pair's
        // sentence (results.md § 0.1), the server's words.
        const words = noResult ? noResult
            : !role ? ((place && place.says) || PLACE_NOTE_UNKNOWN)
            : place.of_points ? PLACE_NOTE_POINTS
            : (place.says || "");
        el.replaceChildren(window.molbuilder.dom.codeWords(words));
        el.hidden = !words;
    }

    /* THE LADDER of a calculation root (results.md § 2.4; plan.md § 5c.3
     * c-d).  `/api/results/dir` answers a root with `ladder`, the ladder
     * door's own reading, and the empty-state card draws it: one row per
     * rung in ladder order, its state and detail, the rung to resume from
     * named in the title.  The state chip is the one chip
     * (`lib/state-chip.js`) -- one vocabulary of words and tones
     * (`running-a-job.md` § 4.2). */
    /* THE NEXT STEP under the ladder (results.md \u00a7 2.4; job-system.md,
     * *The task*, *The next step*): each group's words, the next one's lines
     * as the terminal prints them -- a hint, read only, saying when it was
     * read, since the panel reads the ladder again only when the tab is
     * shown again or the folder reloaded. */
    function _renderSteps(host, steps, readAt) {
        if (!steps.length) return;
        const box = document.createElement("div");
        box.className = "results-ladder-steps";
        const head = document.createElement("p");
        head.className = "results-ladder-steps-head";
        head.textContent = "What is next \u2014 read at "
            + readAt.toLocaleTimeString([], { hour: "2-digit",
                                              minute: "2-digit" })
            + "; Reload reads it again.";
        box.appendChild(head);
        const list = document.createElement("ul");
        list.className = "results-ladder-steps-list";
        steps.forEach((g) => {
            const li = document.createElement("li");
            if (g.next) li.className = "is-next";
            li.append("group " + g.group + " (" + g.stages.join(", ")
                      + ") \u2014 ", window.molbuilder.dom.codeWords(g.words),
                      g.next ? " \u2014 next" : "");
            if (g.next && g.lines.length) {
                const pre = document.createElement("pre");
                pre.className = "results-ladder-steps-line";
                pre.textContent = g.lines.join("\n");
                li.appendChild(pre);
            }
            list.appendChild(li);
        });
        box.appendChild(list);
        host.appendChild(box);
    }

    /* A LADDER ROW'S *open*, a stage's and a run's alike (results.md § 2.4)
     * -- `row` what it opens as the server says it: `opens`, its file;
     * `dir`, the folder picked; `opens_report`, whether that file is its
     * calculation's report -- a transmission run's, shown by re-announcing
     * the calculation -- and `opens_at`, the point it opens it at; any other
     * is picked in place.  Every path the row names is whole. */
    function _openButton(row, name) {
        const atRoot = !!row.opens_report;
        const atWords = atRoot && row.opens_at
            ? _runPointWords(row.opens_at) : "";
        const open = document.createElement("button");
        open.type = "button";
        open.className = "results-ladder-open";
        open.textContent = "open";
        open.title = atRoot
            ? (atWords ? "the report at " + atWords : "the report")
            : _shown(row.opens) + " \u2014 shown here; the sidebar stays on "
              + "the calculation.";
        // N identical "open" buttons name their row, and a picked one says
        // it is showing (ui-contract.md § 4.1); the report's carry no pressed
        // state -- its selected point is the report's own, in its table.
        open.setAttribute("aria-label", "open " + name);
        if (!atRoot) {
            open.setAttribute("aria-pressed",
                pickedRun && pickedDir === row.dir ? "true" : "false");
        }
        open.addEventListener("click", () => {
            if (!atRoot) { _pickRun(row); return; }
            const picked = pickedRun;
            _backToRoot();
            const at = row.opens_at && row.opens_at.bias_v != null
                ? row.opens_at : null;
            if (currentHandle
                    && typeof currentHandle.selectPoint === "function") {
                if (at) currentHandle.selectPoint({ frame: at.frame,
                                            bias: Number(at.bias_v) });
            } else if (at || !picked) {
                // THE REPORT IS NOT ON SCREEN -- another file of the
                // calculation is -- so say how to get there.
                _sayOnLadder("To see it, open the report first: "
                    + "choose " + _shown(row.opens) + " in the Result file "
                    + "menu above, then click \u201copen\u201d on this row "
                    + "again.", "warn");
            }
        });
        return open;
    }

    function _renderLadder(ladder) {
        const host = $("results-ladder");
        if (!host) return;
        host.textContent = "";
        if (ladder && ladder.unread) {
            /* A LADDER WHOSE RECORDS DO NOT READ, said in its reader's
             * words -- never a ladder silently missing. */
            host.textContent = "This calculation's ladder does not read: "
                + ladder.unread;
            host.hidden = false;
            return;
        }
        const stages = ladder && Array.isArray(ladder.stages) ? ladder.stages : [];
        if (!stages.length) { host.hidden = true; return; }
        const chip = window.molbuilder.stateChip;
        const title = document.createElement("h3");
        title.className = "results-ladder-title";
        title.textContent = "This calculation's ladder \u2014 " + stages.length
            + " stage" + (stages.length === 1 ? "" : "s")
            + (ladder.complete ? ", every stage finished" : "");
        host.appendChild(title);
        const table = document.createElement("table");
        table.className = "results-ladder-table";
        // A TRANSMISSION ROW'S "open" SHOWS THE REPORT AT ITS POINT -- when
        // the report is what the panel shows; when another file is, this
        // says what to do.
        const said = document.createElement("p");
        said.className = "status";
        ladderSaidEl = said;
        _sayOnLadder(ladderSaid[0], ladderSaid[1]);
        // THE COLUMNS, named -- the state and whether the run converged are
        // two facts (`runstatus.StageStatus.converged`), side by side.
        const head = document.createElement("tr");
        ["#", "stage", "state", "converged", "detail", "result", "files"].forEach((h) => {
            const th = document.createElement("th");
            th.textContent = h;
            head.appendChild(th);
        });
        table.appendChild(head);
        const td = (content) => {
            const c = document.createElement("td");
            if (typeof content === "string") c.textContent = content;
            else c.appendChild(content);
            return c;
        };
        const tdWords = (text) => td(window.molbuilder.dom.codeWords(text));
        stages.forEach((s, i) => {
            const tr = document.createElement("tr");
            if (s.name === ladder.first_incomplete) tr.className = "is-next";
            tr.appendChild(td(String(s.seq != null ? s.seq : i + 1)));
            tr.appendChild(td(String(s.name)));
            tr.appendChild(td(chip(s.state)));
            tr.appendChild(td(s.converged || "\u2014"));
            // A QUEUED RUNG SAYS ITS STANDING as its scheduler states it
            // here, or where to ask (results.md § 2.4) -- the server's
            // words, beside the detail.
            tr.appendChild(tdWords([s.detail,
                s.standing && s.standing.say, s.scratch,
                // A RUN COPIED IN from a finished calculation this one
                // reuses (engines/transport.md \u00a7 2a.16), the server's
                // words -- or its record of it not read, the reader's.
                s.copied_said, s.start_unread,
                // WHAT ITS RUN'S PLUGINS COULD NOT DO, each in the words
                // `jobset status` says it (execution/monitor-plugins.md § 4).
                ...(Array.isArray(s.plugins) ? s.plugins : []),
            ].filter(Boolean).join(" \u00b7 ")));
            /* THE STAGE'S RESULT IN ONE LINE, or why its newest run holds
             * none -- the server's words (results.md § 2.4) -- and its
             * *open*, which opens what the stage's folder opens (§ 0.1):
             * that folder picked in place, as a run's row is. */
            const line = td("");
            const said = s.result_line || s.no_result;
            if (said) line.appendChild(window.molbuilder.dom.codeWords(said));
            if (s.opens) {
                line.append(said ? " " : "", _openButton(
                    { opens: s.opens.path, dir: s.folder,
                      opens_report: s.opens_report, opens_at: s.opens_at },
                    s.name));
            }
            /* REBUILD, beside the line, for a stage whose run is launched
             * (results.md § 2.4). */
            if (s.launch && s.folder) {
                if (said && !s.opens) line.append(" ");
                const again = document.createElement("button");
                again.type = "button";
                again.className = "results-ladder-open";
                again.textContent = "rebuild";
                again.title = "Make this stage's result again from its newest "
                    + "run's files \u2014 what `jobset consolidate` does; "
                    + "nothing is run.";
                again.setAttribute("aria-label", "rebuild " + s.name);
                again.addEventListener("click", () => _rebuild(
                    s.name, s.folder));
                line.appendChild(again);
            }
            tr.appendChild(line);
            tr.appendChild(td(""));
            table.appendChild(tr);
            if (s.runs_unread) {
                /* A STAGE WHOSE RUNS DO NOT LIST, said on its own row --
                 * the other stages kept (results.md § 2.4). */
                const row = document.createElement("tr");
                row.className = "is-run";
                const cell = tdWords("Its runs could not be listed: "
                                     + s.runs_unread);
                cell.setAttribute("colspan", "7");
                row.appendChild(cell);
                table.appendChild(row);
            }
            /* EVERY RUN OF THE RUNG, picked in place (results.md \u00a7 2.4):
             * each attempt and, for a swept rung, each attempt's points,
             * with its own state -- the run door's reading -- and the
             * file that run's folder opens.  Picking one shows that
             * result here while the sidebar stays on the calculation. */
            (Array.isArray(s.runs) ? s.runs : []).forEach((r) => {
                const row = document.createElement("tr");
                row.className = "is-run";
                row.appendChild(td(""));
                const words = _runPointWords(r);
                const name = r.run + (words ? " \u00b7 " + words : "");
                row.appendChild(td(name));
                row.appendChild(td(chip(r.state)));
                row.appendChild(td(r.converged || "\u2014"));
                // WHERE IT CAME FROM, in the server's words: a run, the run
                // it continued from, or the one it is a copy of; a point
                // taken over, from where (execution/job-system.md \u00a7 5.4).
                row.appendChild(tdWords([r.detail, r.came_from, r.copied_said,
                                         r.start_unread]
                    .filter(Boolean).join(" \u00b7 ")));
                const result = td("");
                if (r.opens) {
                    result.appendChild(_openButton(r, s.name + " " + name));
                }
                row.appendChild(result);
                /* WHAT THE RUN READ AND WHAT WAS CHECKED BEFORE IT WAS
                 * WRITTEN (results.md § 2.4): the run's deck and the
                 * `.validation.txt` prep wrote beside it -- each named by
                 * the server, opened in the sidebar's file viewer, as the
                 * Run panel's View opens a deck (§ 3a). */
                const files = td("");
                const proj = window.molbuilder.projects;
                [["input", r.deck], ["check report", r.validation]]
                    .forEach(([word, path]) => {
                        if (!path || !proj
                                || typeof proj.showPreview !== "function") return;
                        const b = document.createElement("button");
                        b.type = "button";
                        b.className = "results-ladder-open";
                        b.textContent = word;
                        b.title = _shown(path) + " — opens in the sidebar's file viewer.";
                        b.setAttribute("aria-label", word + " of " + s.name + " " + name);
                        b.addEventListener("click", () => proj.showPreview(path));
                        files.appendChild(b);
                    });
                row.appendChild(files);
                table.appendChild(row);
            });
        });
        host.appendChild(table);
        _renderSteps(host, Array.isArray(ladder.steps) ? ladder.steps : [],
                     _readAt.get(ladder));
        host.appendChild(said);
        if (pickedRun) {
            const back = document.createElement("button");
            back.type = "button";
            back.className = "results-ladder-back";
            back.textContent = "\u2190 back to the calculation";
            back.addEventListener("click", _backToRoot);
            host.appendChild(back);
        }
        const note = document.createElement("p");
        note.className = "inspector-card-note";
        // A RUN PICKED OFF THE LADDER shows here while the sidebar stays on
        // the calculation (web/results.md 2.4, 3a).
        note.textContent = "\u201copen\u201d shows a run's result here; "
            + "the sidebar stays on the calculation.";
        host.appendChild(note);
        host.hidden = false;
    }

    /* PUT THE MOUNTED VIEWER AWAY -- its handle disposed and what it handed
     * the Export (`ctx.exportAsks`, presenters.md § 2) forgotten with it. */
    function _putAway() {
        if (currentHandle) {
            try { currentHandle.dispose(); } catch (_) { /* swallow */ }
            currentHandle = null;
        }
        shownAsks = null;
    }

    /* THE CALCULATION'S EXPORT, in the top line (results.md § 1.1): the one
     * bar (`projects.exportBar`) for the calculation ``path`` lies in, drawn
     * from its offer; none where it lies in no calculation, or in one whose
     * kind exports nothing.  The bar on screen stays while the selection
     * stays in its calculation -- what its last export said with it; what
     * the mounted viewer shows is read as a button is pressed. */
    function _drawExport(path) {
        const seq = ++exportSeq;
        const proj = (window.molbuilder || {}).projects;
        if (!els.actions) return;
        if (!path || !proj || typeof proj.exportBar !== "function") {
            els.actions.replaceChildren();
            return;
        }
        proj.exportBar(path, { asks: () => (shownAsks ? shownAsks() : {}),
                               at: () => exportAt })
            .then((bar) => {
                if (seq !== exportSeq) return;
                // THE SELECTION ON SCREEN, which the bar exports, read as a
                // button is pressed (`projects.exportBar`'s ``at``) -- set
                // with the bar this selection's offer decided, whichever it
                // is, so no bar exports another calculation's selection.
                exportAt = path;
                const shown = els.actions.firstElementChild;
                const same = bar && shown && bar.dataset.calculation
                    && shown.dataset.calculation === bar.dataset.calculation;
                if (!same) els.actions.replaceChildren(...(bar ? [bar] : []));
            }, () => {
                if (seq === exportSeq) els.actions.replaceChildren();
            });
    }

    function _showFallback(file, sel) {
        _putAway();
        // Restore the fallback section.  The host owns its contents
        // exclusively while an inspector is mounted, so we re-insert
        // the fallback markup here.  Cheap (small static block).
        els.host.innerHTML = "";
        if (els.fallback) {
            els.host.appendChild(els.fallback);
            _renderPlaceNote((sel && sel.place) || null,
                             sel && sel.no_result);
        }
        _renderStatus(file, null);
    }

    // ---- Loading lock-down ------------------------------------------------ //
    // While a presenter that covers while it loads (`coverWhileLoading`) loads,
    // cover the host with an opaque "Loading /
    // parsing…" overlay that BLOCKS interaction (pointer-events).  This kills the
    // confusion the user hit: the previous scene staying live + interactive during
    // the load, so a click/scrub reads as the new result until the view suddenly
    // swaps.  Removed on ``molbuilder:inspector:ready`` (first render on screen) or
    // the safety timer.  The overlay is a SIBLING of the host inside a relative
    // wrapper, so it survives the host's innerHTML churn during the async mount.
    function _showLoading(name) {
        if (!els.loadingOverlay) return;
        const txt = els.loadingOverlay.querySelector(".results-loading-text");
        if (txt) txt.textContent = name ? ("Loading " + name + " — parsing…") : "Loading…";
        els.loadingOverlay.hidden = false;
        if (loadingTimer) clearTimeout(loadingTimer);
        loadingTimer = setTimeout(_hideLoading, LOADING_TIMEOUT_MS);
    }
    function _hideLoading() {
        if (loadingTimer) { clearTimeout(loadingTimer); loadingTimer = null; }
        if (els.loadingOverlay) els.loadingOverlay.hidden = true;
    }

    /** Put down whatever is on screen, and forget it. */
    function _clearMounted() {
        _putAway();
        mountedFile = "";
        mountedName = "";
        mountedHeading = "";
    }

    function _onSelectionChange(sel) {
        const file  = sel && sel.file ? sel.file : "";
        const meta  = (sel && sel.meta) || null;
        const place = (sel && sel.place) || null;
        const ladder = (sel && sel.ladder) || null;
        if (ladder && !_readAt.has(ladder)) _readAt.set(ladder, new Date());
        const scope = { dir: (sel && sel.dir) || "",
                        diverged: !!(sel && sel.diverged),
                        point: (sel && sel.point) || null,
                        // where the announced file lies, and its name, as
                        // the folder's answer says them (results.md § 0.3)
                        lies: (sel && sel.lies) || "",
                        name: (sel && sel.name) || "" };
        _sayOnLadder("");
        /* THE PICKER'S ANNOUNCEMENT OF A ROOT is remembered whole, so a run
         * picked off the ladder can be left again; a picked run's own
         * announcement never replaces it. */
        if (!(sel && sel.picked_run)) {
            /* A RESCAN OF THE SAME ROOT -- Reload, or coming back to the tab --
             * keeps the run picked off the ladder: asked again, as a pick
             * asks, so what it shows is read now (results.md § 2.4).  A choice
             * in the Result file menu is a person's, and leaves it. */
            if (sel && sel.rescan && pickedRun && ladder
                    && scope.dir === rootDir) {
                rootSel = sel;
                _pickRun({ dir: pickedDir }, sel);
                return;
            }
            ++pickSeq;              // a pick still in flight is overtaken
            pickedRun = false;
            pickedDir = "";
            if (ladder) { rootSel = sel; rootDir = scope.dir; }
            else { rootSel = null; rootDir = ""; }
        }
        // THE LADDER, ABOVE THE PANEL, on every answer: a root's product is
        // shown with it, and anything that is not a root hides it -- drawn
        // once its rows' wording has loaded, in the order announced.
        _wordsReady.then(() => _renderLadder(ladder), (e) => {
            // THE WORDING DID NOT LOAD: said where the ladder stands, never
            // a ladder silently missing -- and nothing where there is none.
            const host = $("results-ladder");
            if (!host || !(ladder && Array.isArray(ladder.stages)
                           && ladder.stages.length)) return;
            host.hidden = false;
            host.textContent = "The ladder could not be drawn: a part of "
                + "this page did not load \u2014 reload the page (" + e + ").";
        });
        const reg  = (window.molbuilder || {}).inspectors;
        if (!reg) {
            _hideLoading();
            _clearMounted();
            _showFallback(file, sel);
            _renderStatus("", "", scope);
            _drawExport(file || scope.dir);
            return;
        }
        /* THE SAME FILE IS NOT A NEW MOUNT.  The picker announces its choice
         * on every scan now (that is what makes the list the one source), and
         * a tab-re-entry scan usually re-announces the file already on screen.
         * Remounting it would throw away what the viewer is holding -- the
         * frame you had scrubbed to, the mode you had selected -- to redraw
         * the same thing.  Only the header is refreshed, because the FOLDER
         * may have started diverging while you were away. */
        if (file && file === mountedFile && currentHandle
                 && !(sel && sel.force)) {
            _renderStatus(file, mountedHeading, scope);
            _selectPoint(scope.point, scope.dir, true);
            // ...and what is on screen IS the answer: say so, through the
            // inspectors' one door, or the picker's "Parsing <file>..." line
            // waits out its fallback timer over a view that never went away.
            window.molbuilder.inspectorLifecycle.announceReady(
                mountedName, { unchanged: true });
            return;
        }
        _drawExport(file || scope.dir);
        // Dispatch on THE SERVER'S ANSWER when the picker sent one
        // (`{role, parser, engine}` from `/api/results/dir`), not on
        // the filename.  `null` outside the Results flow, where each
        // inspector falls back to its own suffix test.
        const inspector = reg.pick(file, meta);
        if (!inspector) {
            _hideLoading();
            _clearMounted();
            _showFallback(file, sel);
            _renderStatus("", "", scope);
            return;
        }
        // Lock the view down BEFORE disposing the old inspector, so there is no
        // window where the stale scene is live + interactive.  Only for a
        // presenter that says its first paint comes late (`coverWhileLoading`,
        // its record's; its word that the load ended lifts the cover): while
        // one loads, the PREVIOUS scene must not stay interactive (the user
        // would mistake it for the new result); the others draw at once.
        if (inspector.coverWhileLoading) _showLoading(scope.name || _shown(file));
        else _hideLoading();
        // Dispose the previous inspector BEFORE handing the host
        // to the next one -- listeners / timers / 3Dmol viewers
        // leak otherwise.
        _putAway();
        currentHandle = reg.mount(els.host, file, mountContext, meta);
        mountedFile = file;
        mountedName = inspector.displayName;
        mountedHeading = window.molbuilder.resultsFilePicker.headingOf(
            inspector, file, meta);
        _renderStatus(file, mountedHeading, scope);
        _selectPoint(scope.point, scope.dir, false);
    }

    /* THE POINT A FOLDER OPENS ITS CALCULATION'S REPORT AT (results.md
     * § 0.1, § 2) -- `{frame, of, bias_v}`, the point's wire form -- handed
     * to the report as its ladder row's *open* hands it (§ 2.4).  `again`:
     * the report already on screen, where only another folder's point is a
     * new pick. */
    function _selectPoint(point, dir, again) {
        if (again && dir === pointFolder) return;
        pointFolder = dir;
        if (!point || point.bias_v == null || !currentHandle
                || typeof currentHandle.selectPoint !== "function") return;
        currentHandle.selectPoint({ frame: point.frame,
                                    bias: Number(point.bias_v) });
    }

    function init() {
        els.host        = $("inspector-host");
        els.fallback    = $("results-fallback");
        els.fileReadout = $("results-current-file");
        els.kindReadout = $("results-current-kind");
        els.actions     = $("results-current-actions");
        if (!els.host) return;   // template invariant broken; bail.

        // Build the loading lock-down overlay: wrap the host in a relative box and
        // add the overlay as a SIBLING, so it survives the host's innerHTML churn
        // during an async mount (the inspector replaces host.innerHTML; a child
        // overlay would be wiped).  Built with createElement, like every node here.
        if (els.host.parentNode && !els.loadingOverlay) {
            const wrap = document.createElement("div");
            wrap.className = "results-inspector-wrap";
            els.host.parentNode.insertBefore(wrap, els.host);
            wrap.appendChild(els.host);
            const overlay = document.createElement("div");
            overlay.className = "results-loading-overlay";
            overlay.setAttribute("role", "status");
            overlay.setAttribute("aria-live", "polite");
            overlay.hidden = true;
            const box = document.createElement("div");
            box.className = "results-loading-box";
            const spin = document.createElement("span");
            spin.className = "spinner";
            spin.setAttribute("aria-hidden", "true");
            const txt = document.createElement("span");
            txt.className = "results-loading-text";
            txt.textContent = "Loading…";
            box.appendChild(spin);
            box.appendChild(txt);
            overlay.appendChild(box);
            wrap.appendChild(overlay);
            els.loadingOverlay = overlay;
        }
        // Lift the lock-down when the presenter signals its first render is on
        // screen, or that it could not draw (`announceReady`).
        document.addEventListener(
            window.molbuilder.constants.EVENT_INSPECTOR_READY, _hideLoading);

        // Validate the registry is populated before the dispatch
        // wires up.  An empty registry means the inspector module
        // <script> tags failed to load (or failed to self-register
        // -- e.g., a parse error in one inspector silently breaks
        // the chain).  Surface loud + show the fallback so the
        // user gets a clear "nothing's wired up" view instead of
        // a blank panel.
        const reg = (window.molbuilder || {}).inspectors;
        if (!reg || typeof reg.list !== "function" || reg.list().length === 0) {
            console.error(
                "[/results] inspector registry empty at init; "
                + "no inspector modules registered.  Check that "
                + "static/lib/inspectors/*.js script tags loaded "
                + "(network / parse error)."
            );
            // Continue anyway -- the dispatch will route every
            // file to the fallback, which is the right
            // degradation.
        }

        // Build the mount context ONCE (the host is the only
        // closure variable it captures; an inspector calls
        // ctx.showError / ctx.exportAsks).
        mountContext = reg && reg.createDefaultContext
            ? reg.createDefaultContext(els.host,
                                       (fn) => { shownAsks = fn; })
            : null;

        // Detach the fallback from the DOM so the inspector can
        // take exclusive ownership of the host.  _showFallback
        // re-inserts it when needed.
        if (els.fallback && els.fallback.parentNode === els.host) {
            els.host.removeChild(els.fallback);
        }

        const proj = (window.molbuilder || {}).projects;
        if (!proj) {
            // Sidebar didn't initialise; the fallback view is the
            // graceful degradation.
            _showFallback("");
            return;
        }

        // /results listens for an
        // explicit ``molbuilder:results:fileSelected`` event that
        // the dropdown picker dispatches when the user picks a
        // file from #results-file-picker-select (or when the
        // picker auto-picks on first rescan).  Sidebar single-
        // clicks do not steer the inspector.
        document.addEventListener(
            window.molbuilder.constants.EVENT_FILE_SELECTED,
            /* THE DETAIL IS PASSED THROUGH, NOT RE-LISTED.  A
             * hand-kept field list between two halves of one contract is a
             * second shape of the same record; `_onSelectionChange` already
             * guards every field it reads. */
            (evt) => _onSelectionChange((evt && evt.detail) || {})
        );

        /* The header, kept true between selections.  Divergence starts when
         * the sidebar walks off, which is not a selection -- so the panel
         * would otherwise go on claiming it was in step until you next
         * picked something.  Display only: it re-renders the readout around
         * whatever is already mounted and touches nothing else. */
        document.addEventListener(
            window.molbuilder.constants.EVENT_SCOPE_CHANGED,
            (evt) => {
                const d = (evt && evt.detail) || {};
                // the point, and where the file lies, stay with its folder:
                // a Reload re-binding elsewhere leaves the file outside the
                // new one until its answer lands
                const same = !!_scope && _scope.dir === (d.dir || "");
                _renderStatus(mountedFile, mountedHeading,
                              { dir: d.dir || "", diverged: !!d.diverged,
                                point: same ? _scope.point : null,
                                lies: same ? _scope.lies : "",
                                name: same ? _scope.name : "" });
            }
        );

        // Tab-level result-file picker.  Owns its own
        // directory rescan + dropdown population.  Dispatches
        // ``molbuilder:results:fileSelected`` when the user picks
        // (or the auto-pick fires on a fresh dir); the event
        // listener above mounts the right inspector.
        const picker = (window.molbuilder || {}).resultsFilePicker;
        if (picker && typeof picker.mount === "function") {
            picker.mount(document);
        }

        /* A DOUBLE-CLICK SHOWS THE FILE -- and still does not touch this
         * panel.  The interaction model (2026-06-07) says a commit runs the
         * active tab's "use this file" action: Molbuilder loads the structure
         * onto the canvas, spectra loads the file.
         *
         * Its action is the sidebar's own viewer, NOT a mount.  The panel is
         * built from the list and the list is re-read only when you ask
         * (user, 2026-09-19), so a sidebar gesture never mounts anything.
         * Showing the file answers "what is in this one?" without disturbing
         * what you are reading.
         *
         * `showPreview` reads the global pick, and a double-click's FIRST
         * click already set it, so there is nothing to pass. */
        if (proj && typeof proj.onCommit === "function"
                 && typeof proj.showPreview === "function") {
            // The PAYLOAD, not the global pick -- every other commit
            // subscriber uses `sel`, and the pick can be empty while the
            // payload is right (see showPreview's own note).
            proj.onCommit((sel) => proj.showPreview(sel && sel.file));
        }

        /* NOTHING IS MOUNTED FROM OUTSIDE THE LIST (2026-09-19): the picker
         * announces its choice on every scan, including the "we kept what you
         * had" arm, so the wait is one round-trip and what lands is the
         * server's answer rather than a filename guess.
         */
        _showFallback("");
    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", init);
    } else {
        init();
    }
})();
