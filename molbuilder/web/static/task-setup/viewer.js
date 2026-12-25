/* task-setup/viewer.js — the Task Setup tab's page controller.
 *
 * WHAT THIS TAB DOES:
 *   1. Follow the projects sidebar's selected DIRECTORY.
 *   2. Read that folder's `task.json` and its `job-request.json`, or the
 *      `task.1st.json` hand-over a parameter tab left when there is no
 *      description yet.
 *   3. Show what the description says — its stages, and the machine settings
 *      you either chose or asked to have measured.
 *   4. Let you read and edit the files themselves in the vendored
 *      CodeMirror, a tab each.
 *   5. WRITE THEM — POST /api/task-setup/save, which saves the folder's
 *      state first, always (`checkpointing.md` § 9), and puts `task.json`
 *      and `job-request.json` into it.
 *   6. Read what the page cannot derive: the folder's own answer
 *      (`/api/task-setup/folder` -- its template values, provenance and
 *      the runs launched among it), the sweepable set (`…/sweepable`), the picker
 *      columns (`…/columns`) and the tier presets (`…/presets`); write
 *      through the save door and the prep door (`…/save`, `…/prep`).
 *
 * The contract is `docs/web/task-setup.md`; where this disagrees, that wins.
 */

import { loadCodeMirror, modeFor } from "../lib/codemirror-load.js";
// THE ONE FINDINGS RENDERER (science/validation.md § 4.1 R2): a save's and a
// prep's findings are drawn by it, never listed by this page itself.
import { clear as clearFindings,
         render as renderFindings } from "../lib/validation-findings.js";
import { renderFrameSet } from "../lib/frameset/card.js";
import { fitRow } from "../lib/transport/fit.js";
// THE PAGE'S FENCE (`ui-contract.md` § 10): every card edit, Save, Preview
// and Prep takes it.
import { pageBusy } from "../lib/page-busy.js";
// THE ONE READER of a server's answer (`ui-contract.md` § 12).
import { ask } from "../lib/server.js";
import { basename, join } from "../lib/path-utils.js";

/* The description's, the job request's and the hand-over's names are the
 * folder answer's (`task_name`, `request_name`, `handover_name`): this
 * script spells none -- the hand-over's read from the answer where it is
 * said, the other two kept in `_fs.names` for the sentences said later.  The hand-over a
 * parameter tab leaves (`stages.md` § 6.5a) is read ONLY when there is no
 * description -- a folder holding both is a save that did not finish, and
 * the description wins because it is the one that passed the preflight. */

/* Which items the MACHINE answers (`machineAnswers` below) — DERIVED, never
 * listed here.
 *
 * An item whose `resolver` is an allocation resolver may state the question
 * and never the answer (`engines/template.md` § 6.4), so on this page it can
 * only be a point to measure, never a choice.  The server already computes
 * exactly that (`/api/task-setup/sweepable` ships `machine_answers` per
 * item, from the item's own `allocation` flag). */
/* WHICH ENGINE the hand-over is for.
 *
 * `engine` is an OBJECT in every artifact this system writes -- `{name: ...}`
 * in `task.1st.json` and in `task.json` alike -- so the name is `.engine.name`. */
/** The engine of the open description or hand-over -- `""` when the page
 *  holds neither, never a guess. */
function _handoverEngine(over) {
    const from = (o) => (o && o.engine && o.engine.name) || "";
    return String(from(over) || from(_handover));
}

/* Each bench row's class -- chosen / machine / measured -- as the grid
 * door last answered (`/api/task-setup/bench-grid` `rows`); empty until it
 * has. */
let _rowKinds = {};

/** Repaint the rows' class badges from `_rowKinds` without rebuilding the
 *  card: each row's `data-kind` and its verdict line. */
function paintRowKinds() {
    for (const row of document.querySelectorAll("[data-bench-row]")) {
        const name = row.getAttribute("data-bench-row");
        const kind = _rowKinds[name] || "pending";
        row.setAttribute("data-kind", kind);
        const v = row.querySelector("[data-bench-verdict]");
        if (v) v.textContent = _benchVerdict(kind, row.getAttribute("data-bench-points"));
    }
}

/** The verdict line under a bench row's name, by its class. */
function _benchVerdict(kind, nPoints) {
    const n = Number(nPoints) || 0;
    if (kind === "chosen") return "every trial \u00b7 1 point";
    if (kind === "pending") return "\u2026";
    return `measured \u00b7 ${n} point${n === 1 ? "" : "s"}`;
}

function machineAnswers(name) {
    return (SWEEP.current() || []).some(i => i.name === name && i.machine_answers);
}

/* The second line under a row's name — DERIVED, never a table here.
 *
 * The catalogue already carries each item's `label`, and the server already
 * ships it (`/api/task-setup/sweepable`).  Whether it is one of the grid's
 * shapes is the `machine_answers` flag beside it.  So the note is those two
 * facts read together, and there is nothing to keep in step.
 */
function rowNote(name) {
    const it = (SWEEP.current() || []).find(i => i.name === name);
    if (!it) return "";
    return it.machine_answers ? "a shape to try" : "yours to choose";
}

let _cm = null;
/* THE TWO RECORDS' BUFFERS, one editor document each -- `task.json` and
 * `job-request.json` (`task-setup.md` § 9a), shown a tab at a time; null
 * until the editor boots. */
let _docs = null;
/* WHAT IS ACTUALLY IN THE FOLDER, each record's -- "" when nothing is.  The
 * question "is there something unsaved" is about the FILES, never the last
 * text put into the editor, which the cards change all the time. */
let _disk = { task: "", request: "" };
let _dir        = "";     // the folder currently open
let _mode       = "";     // "description" | "handover" | "empty" | "refused"; "" while a folder is read
let _handover   = null;   // the parsed task.1st.json, in handover mode
/* The parsed description the table is a VIEW of.
 *
 * ONE DIRECTION AT A TIME, because two-way binding between a table and a text
 * buffer is how you get an edit loop.  A table edit mutates this, re-serialises
 * into the editor, and re-renders; a hand edit in the editor re-parses into
 * this when it is valid.  The BUFFER stays what `save` sends (`task-setup.md`
 * § 9a) -- the model is a convenience for the table, never the source. */
let _task       = null;
/* The parsed JOB REQUEST the cards that say how it runs are a view of --
 * the groups, the run cards, the benchmark, the queue, the reports
 * (`execution/job-request.md` § 1) -- one direction at a time, as the
 * description's: a card edit mutates this and re-serialises it into its
 * buffer; a hand edit of the buffer re-parses into this when it is valid. */
let _request    = null;
let _reparse    = null;   // debounce for the table's repaint after a hand edit
let _handEdited = false;  // ...and a hand edit waits in it
/* Does each buffer's text parse -- may a card write over it? */
let _parses = { task: true, request: true };
/* Each record's last text that parsed: what a refused card edit puts its
 * model back to (`syncFromModel`). */
let _parsedText = { task: "", request: "" };

const $ = (id) => document.getElementById(id);

/* ---------- small DOM helpers ---------- */

/* THE ONE ATTRIBUTE BUILDER, every page's (`lib/dom.js` `node`). */
const el = (...a) => window.molbuilder.dom.node(...a);

const { codeWords, wordsText } = window.molbuilder.dom;

function setState(kind, title, body) {
    $("ts-state").setAttribute("data-state", kind);
    $("ts-state-title").textContent = title;
    const words = $("ts-state-body");
    words.textContent = "";
    words.appendChild(codeWords(body));
}

function showPath(dir) {
    const host = $("ts-path");
    host.textContent = "";
    if (!dir) {
        host.appendChild(el("span", { class: "ts-path-seg" }, "no folder selected"));
        return;
    }
    const parts = String(dir).split("/").filter(Boolean);
    parts.forEach((seg, i) => {
        const last = i === parts.length - 1;
        host.appendChild(el("span",
            { class: last ? "ts-path-here" : "ts-path-seg" }, seg));
        if (!last) host.appendChild(el("span", { class: "ts-path-sep" }, "/"));
    });
}

/* A FILE OF THE RAIL, BY ITS NAME: the folder answer's, or a dash where
 * it names none. */
function nameFile(id, name) {
    const named = $(id + "-name");
    if (named) named.textContent = name || "\u2014";
}

function markFile(id, exists, presentText) {
    const n = $(id);
    n.setAttribute("data-exists", exists ? "yes" : "no");
    n.textContent = exists ? presentText : "not there yet";
    window.molbuilder.status.tone(n, exists ? "warn" : null);
}

/* ---------- rendering the description ---------- */

function renderStages(task) {
    const card = $("ts-stages-card");
    const stages = Array.isArray(task && task.stages) ? task.stages : [];
    const varies = Array.isArray(task && task.varies) ? task.varies : [];
    if (!stages.length) { card.hidden = true; return; }

    const table = $("ts-stage-table");
    const thead = table.querySelector("thead");
    const tbody = table.querySelector("tbody");
    thead.textContent = "";
    tbody.textContent = "";

    const hrow = el("tr", null, el("th", null, "Stage"),
                    el("th", { title: "the job each stage runs in -- the "
                               + "stages with one number are one job" }, "Group"),
                    el("th", { title: "what each stage's launch continues "
                               + "from -- another run is chosen on its "
                               + "Continue from, in its group's tab under "
                               + "What each group runs" },
                       "Continues from"));
    for (const col of varies) {
        // A COLUMN A KEPT RUNG STATES stays: removing it drops that rung's
        // value, which an extension keeps (§ 3) -- held, in the one door's
        // sentence for that rung, as its cells are.
        const kept = stages.find((st) => st && fixedByExtension(st.name)
                                         && st.overrides
                                         && col in st.overrides);
        const x = el("button", {
            type: "button",
            class: "ts-rowbtn ts-rowbtn-drop"
                   + (_fs.pendingDrop === col ? " is-pending" : ""),
            title: kept ? extensionSays(kept.name) : "Remove this column",
            "aria-label": "Remove the column " + labelOf(col),
            disabled: kept ? "disabled" : null,
        }, "\u00d7");
        x.addEventListener("click", () => removeColumn(col));
        // ...NAMED BY ITS LABEL, as every form names it (`task-setup.md`
        // § 5); the catalogue's name is in the hover.
        const th = el("th", { title: helpText(col) }, labelOf(col), x);
        hrow.appendChild(th);
    }
    thead.appendChild(hrow);

    /* WHAT THE KIND FIXES (`task-setup.md` § 5.3): a transport folder's
     * rows are its ladder's rungs, every one -- numbered as the Transport
     * tab numbers them, never renamed, moved or removed.  The folder
     * answer's `fixed`, the reader's own rule. */
    const fixed = _fs.fixed;
    stages.forEach((st, i) => {
        const name = (st && st.name) || "(unnamed)";

        if (fixed) {
            const at = fixed.stages.indexOf(name);
            const row = el("tr", null, el("td", null,
                el("span", { class: "ts-cell-name" },
                   (at === -1 ? "" : (at + 1) + " \u00b7 ") + name),
                ranMark(name),
                // AN EXTENSION'S RUNG: one it keeps, fixed by the finished
                // calculation, its cells read-only -- the sentence its
                // title; one it offers, what a change there re-runs (§ 3).
                extensionNote(name)));
            row.appendChild(groupCell(stages, i));
            row.appendChild(continuesCell(stages, i));
            appendCells(row, st, i, name);
            tbody.appendChild(row);
            return;
        }

        const nameInput = el("input", {
            class: "ts-cell ts-cell-name", value: name, id: _rowId(i, "name"),
            "aria-label": "stage " + (i + 1) + " name",
        });
        nameInput.addEventListener("change", () => {
            const v = nameInput.value.trim();
            // The name keys filenames, so the rule is the description's
            // (`stages.md` § 2, `task.py` STAGE_NAME_RE): the edited answer
            // judges it as entered, said under it (`paintEdited`), and Save
            // refuses one it cannot use; the page tests nothing.
            if (!v) {
                nameInput.value = name;
                return;
            }
            // ITS ENTRY IN THE JOB REQUEST GOES WITH IT: the request's
            // stages are the description's, by name (`job-request.md` \u00a7 3).
            _task.stages[i].name = v;
            renameEntry(name, v);
            commitEdit("Renaming the stage\u2026");
        });

        const drop = el("button", {
            type: "button", class: "ts-rowbtn ts-rowbtn-drop",
            title: "Remove this stage", id: _rowId(i, "remove"),
            "aria-label": "Remove stage " + name,
        }, "\u00d7");
        drop.addEventListener("click", () => removeStage(i));

        // Fill this row from a tier (`tuning.md` § 4).  The menu is the
        // server's answer for THIS folder's kind (`task-setup.md` § 9,
        // `jobset.ladder.tiers_of`): a pair with a ladder of its own and no
        // tiers of its own -- a PySCF vibration, a transport calculation --
        // gets an empty list, and its rows draw no menu.
        let preset = null;
        const presets = PRESETS.current() || [];
        if (PRESETS.failed) {
            // A MENU THAT DID NOT LOAD says so, never drawn as none.
            preset = el("select", { class: "ts-preset", disabled: true,
                                    "aria-label": "presets for " + name },
                        el("option", { value: "" }, wordsText(PRESETS.failed)));
        } else if (presets.length) {
            preset = el("select", { class: "ts-preset", id: _rowId(i, "preset"),
                                    "aria-label": "apply a preset to " + name });
            preset.appendChild(el("option", { value: "" }, "preset\u2026"));
            for (const ps of presets) {
                // ...NAMING WHAT EACH SETS, in the cells' words
                // (task-setup.md § 9): *coarse — Optical spectrum cutoff 5 eV*.
                preset.appendChild(el("option", { value: String(ps.tier) },
                    ps.name + "  \u2014  " + Object.keys(ps.values)
                        .map((k) => labelOf(k) + " " + valueWords(k, ps.values[k]))
                        .join(", ")));
            }
            preset.addEventListener("change", () => {
                const ps = presets.find((x) => String(x.tier) === preset.value);
                preset.value = "";
                if (ps) setRowValues(i, ps.values, "the preset");
            });
        }

        // ITS NAME AS THE RULE JUDGES IT, the edited answer's (§ 5, § 2.3),
        // drawn in place by `paintEdited`.
        const nameNote = el("small", { class: "ts-row-note",
                                       id: _rowId(i, "name-note"),
                                       hidden: true });
        const tr = el("tr", null,
            el("td", null, nameInput, drop, preset, ranMark(name), nameNote),
            groupCell(stages, i), continuesCell(stages, i));
        appendCells(tr, st, i, name);
        tbody.appendChild(tr);
    });
    // THE EDITED ANSWER, drawn on the rows as built: it judges by name, so
    // the last one stands until the next lands (§ 2.3).
    paintEdited();

    const actions = $("ts-stage-actions");
    if (actions) actions.hidden = false;
    /* THE TRANSMISSION WINDOW, FITTED TO THE FINISHED GRID, offered beside
     * the stages of a calculation that reuses one
     * (engines/transport-reuse.md): *use these* writes it on the
     * transmission's row. */
    const fitHost = $("ts-window-fit");
    if (fitHost) {
        fitHost.textContent = "";
        const rung = _fs.extension && _fs.extension.window;
        const row = rung ? stages.findIndex((st) => st && st.name === rung)
                         : -1;
        // WHERE THE FOLDER ANSWER STATES AN EXTENSION (task-setup.md § 3).
        fitHost.hidden = row === -1;
        if (!fitHost.hidden) {
            if (extensionSays("window")) {
                fitHost.appendChild(el("p", { class: "hint" },
                                       extensionSays("window")));
            }
            // THE CALCULATION IT REUSES, as the folder answer states it --
            // the one source the row's showing is read from too.
            fitHost.appendChild(fitRow({
                reuses: _fs.extension.reuses,
                name: _fs.extension.name || _fs.extension.reuses,
                use: (v) => setRowValues(row, v, "the fitted window") }));
        }
    }
    paintStageWords();
    card.hidden = false;

    /* One row's cells, a column each -- the same for every kind. */
    function appendCells(tr, st, i, name) {
        const ov = (st && st.overrides) || {};
        const held = fixedByExtension(name);
        for (const col of varies) {
            const has = Object.prototype.hasOwnProperty.call(ov, col);
            // A COLUMN THIS RUNG DOES NOT READ (template.md § 6.4's `stages`,
            // carried on the column payload, by the rung's ROLE): the
            // catalogue names the roles whose rungs read the item, and every
            // other rung's cell would be a control `prep` refuses by name --
            // so it is drawn disabled, naming the readers, never as an
            // editor (task-setup.md § 5).  A transmission window on the
            // seed's row; a relaxation tolerance on a vibration's `freq`.
            const owners = (_meta[col] && Array.isArray(_meta[col].stages)
                            && _meta[col].stages.length)
                ? _meta[col].stages : null;
            if (owners && !readsHere(col, name)) {
                // THE STAGES THAT READ IT, by this calculation's own names
                // -- the rows the table shows; the catalogue's roles only
                // where no row of this calculation reads it.
                const readers = stages.map((s) => s && s.name)
                    .filter((n) => n && readsHere(col, n));
                const who = readers.length ? readers.join(" / ") : owners.join(" / ");
                const foreign = el("input", {
                    class: "ts-cell", value: "", disabled: "yes",
                    placeholder: "\u2014",
                    title: labelOf(col) + " is read by "
                           + (readers.length === 1 ? "the stage " : "the stages ")
                           + who + " \u2014 not this one",
                    "aria-label": labelOf(col) + " on " + name
                        + " \u2014 read by " + who + " only",
                    "data-foreign": "yes",
                });
                tr.appendChild(el("td", { "data-foreign": "yes" }, foreign));
                continue;
            }
            // FIXED BY THE FINISHED CALCULATION an extension reuses: its
            // value shown, read-only, saying so (§ 3).
            if (held) {
                tr.appendChild(el("td", { "data-template": has ? null : "yes" },
                    el("input", {
                        class: "ts-cell", disabled: "yes",
                        value: has ? valueWords(col, ov[col]) : "",
                        placeholder: defaultText(col) || nullLabel(col)
                                     || "template",
                        title: extensionSays(name),
                        "aria-label": name + " " + labelOf(col) + " (fixed)" })));
                continue;
            }
            // An empty cell is not blank: it says what the stage will USE,
            // which is the template's value.  Showing the number rather than
            // the word "template" is what makes "adding a column changes
            // nothing on screen" (§ 9) visible instead of merely true.
            const fallback = defaultText(col);
            // The cell follows the value SHAPE (user, 2026-08-20): a
            // choice or switch column edits through a dropdown of its legal
            // values -- the empty option IS the template state, labeled
            // with the value it means -- and every other column keeps the
            // free input.  One rule with the run card's rows and the
            // machine card's adder (`legalValues`); a value's look never
            // picks the widget.
            const legal = legalValues(col);
            let cell;
            if (legal) {
                cell = el("select", {
                    class: "ts-cell",
                    title: helpText(col),
                    id: _rowId(i, col),
                    "aria-label": name + " " + labelOf(col),
                    "data-template": has ? null : "yes",
                });
                cell.appendChild(el("option", { value: "" },
                    fallback ? "(" + fallback + ")"
                             : nullLabel(col) || "(template)"));
                for (const v of legal) {
                    cell.appendChild(el("option", { value: String(v) },
                                        valueWords(col, v)));
                }
                // A STORED VALUE THIS KIND DOES NOT OFFER is shown as itself,
                // marked -- a select with no option for it would show a blank
                // cell over an override the description still holds, which
                // prep refuses by name (`engines/template.md` § 6.3a).
                if (has && !legal.map(String).includes(String(ov[col]))) {
                    cell.appendChild(el("option", { value: String(ov[col]) },
                        String(ov[col]) + " (not offered here)"));
                }
                cell.value = has ? String(ov[col]) : "";
            } else {
                cell = el("input", {
                    class: "ts-cell", value: has ? String(ov[col]) : "",
                    placeholder: fallback || nullLabel(col) || "template",
                    title: helpText(col),
                    id: _rowId(i, col),
                    "aria-label": name + " " + labelOf(col),
                    "data-template": has ? null : "yes",
                });
            }
            cell.addEventListener("change", () => setCell(i, col, cell.value));
            const td = el("td", { "data-template": has ? null : "yes" }, cell);
            // A SETTING THAT TAKES NO EFFECT UNDER THIS ROW'S VALUES (its
            // `active_when`, the form's rule, task-setup.md § 5): greyed,
            // saying what it waits on -- a lock on editing only; the cell
            // keeps its value and a preset still fills it.
            if (!activeHere(col, ov)) {
                cell.disabled = true;
                td.dataset.inactive = "yes";
                cell.title = _meta[col].active_words
                             + (cell.title ? "\n\n" + cell.title : "");
                // and to a screen reader, as the foreign cell says its own.
                cell.setAttribute("aria-label", cell.getAttribute("aria-label")
                                  + " — " + _meta[col].active_words);
            }
            tr.appendChild(td);
        }
    }
}

/** Whether column ``col`` takes effect on a row whose overrides are
 *  ``ov`` -- the setting's `active_when` (`task-setup.md` § 5), by the
 *  form's one rule (`formSchema.takesEffect`), each setting it waits on
 *  read as the row runs it: the row's own cell, else the template's
 *  value, else the kind's default (`defaultText`'s order). */
function activeHere(col, ov) {
    const m = _meta[col];
    if (!m || !m.active_when) return true;
    return window.molbuilder.formSchema.takesEffect(m.active_when, (name) =>
        Object.prototype.hasOwnProperty.call(ov, name) ? ov[name]
        : (name in _fs.tmpl.values) ? _fs.tmpl.values[name]
        : (_meta[name] ? _meta[name].default : null));
}

/** How many runs of a stage were launched, beside its name -- every row's
 *  one marker, with its words (the folder answer's `attempts`). */
function ranMark(name) {
    const ran = _fs.runs[name];
    return ran === undefined ? null
        : el("span", { class: "ts-ran",
                       title: ran ? ran + " run(s) launched"
                                  : "nothing has run for this stage yet" },
             ran ? ran + "\u00d7" : "\u2014");
}

/* A STAGE ROW'S CONTROLS CARRY AN ID BY THE ROW'S NUMBER: their names carry
 * the stage's name, which a rename changes, and a redraw after a rename, a
 * cell or a regrouping finds the control the person was in by its id
 * (ui-contract.md § 10).  After a removal the row below takes the number,
 * its controls named for its own stage. */
function _rowId(i, part) {
    return "ts-stage-" + i + "-" + part;
}

/** A row's GROUP (`task-setup.md` § 5): the first row's is 1; every
 *  other row repeats the number above (*same as above*) or adds one (*new
 *  group*).  A row the rule forbids to repeat -- it builds on a stage in
 *  the group above as edited -- offers only *new group* and says why, by
 *  the edited answer (§ 2.3: `groups`' `why_same`, asked of
 *  `group.why_not_join` by the server); a group that has run is said
 *  beside its row and the row below (`ran`, § 5), never closed -- each
 *  drawn by :func:`paintGroup`. */
function groupCell(stages, i) {
    const st = stages[i] || {};
    const g = groupOf(st.name);
    if (i === 0) return el("td", { class: "ts-group" }, String(g || 1));
    const above = groupOf((stages[i - 1] || {}).name) || 1;
    const sel = el("select", { class: "ts-cell", id: _rowId(i, "group"),
                               "aria-label": "group of " + st.name });
    sel.append(el("option", { value: "same" },
                  above + " \u2014 same as above"),
               el("option", { value: "new" },
                  (above + 1) + " \u2014 new group"));
    sel.value = g === above ? "same" : "new";
    sel.addEventListener("change", () => setGroup(i, sel.value));
    const td = el("td", { class: "ts-group" }, sel,
                  el("small", { class: "ts-row-note", hidden: true }));
    paintGroup(td, stages, i);
    return td;
}

/** Row ``i``'s group cell ``td`` as the edited answer says it (§ 2.3), IN
 *  PLACE, so the control in use keeps its focus: WHY IT MAY NOT JOIN THE
 *  GROUP ABOVE is the door's sentence (`why_same`, from
 *  `group.why_not_join`: what it builds on, what its card shares), which
 *  Save refuses; and A GROUP THAT HAS RUN -- its own row's, or the one
 *  above -- what a group given it, or joining it, means (`ran`, § 5):
 *  said, the choice left to the person.  The page composes none; a check
 *  that fails keeps the last answer's rows that ran and the row below each
 *  (`refreshPlan`). */
function paintGroup(td, stages, i) {
    const sel = td.querySelector("select");
    const note = td.querySelector(".ts-row-note");
    if (!sel || !note) return;
    const rows = (_fs.edited && _fs.edited.groups) || [];
    const rowOf = (name) => rows.find((r) => r.stage === name) || null;
    const said = rowOf((stages[i] || {}).name);
    // WHY IT MAY NOT JOIN THE GROUP ABOVE, the rule's sentence
    // (`build._group_rows`, § 5) -- *same as above*, the first choice, not
    // offered.
    const whyNot = (said && said.why_same) || null;
    sel.querySelector("option").disabled = !!whyNot;
    // ...AND WHAT A GROUP THAT HAS RUN MEANS HERE, said.
    const words = [whyNot, (said && said.ran) || null].filter(Boolean);
    note.replaceChildren(...words.flatMap((w, k) => k ? [" ", codeWords(w)]
                                                    : [codeWords(w)]));
    note.hidden = !words.length;
}

/** Row ``i``'s *Continues from* cell (`task-setup.md` § 5), read only:
 *  drawn empty, filled by the edited answer (`paintContinues`). */
function continuesCell(stages, i) {
    const td = el("td", { class: "ts-continues", id: _rowId(i, "continues") });
    paintContinues(td, stages, i);
    return td;
}

/** Row ``i``'s *Continues from* cell ``td`` as the edited answer says it
 *  (§ 2.3, § 5): the server's sentences (``continues``, from
 *  `continuation.continues_said`) -- its relation as the records stand,
 *  edited, and what a launch again continues from -- a line each.  The
 *  page composes none. */
function paintContinues(td, stages, i) {
    const rows = (_fs.edited && _fs.edited.groups) || [];
    const name = (stages[i] || {}).name;
    const said = rows.find((r) => r.stage === name) || null;
    const lines = (said && Array.isArray(said.continues)) ? said.continues
                                                          : [];
    td.replaceChildren(...lines.map((w) =>
        el("small", { class: "ts-row-note" }, codeWords(w))));
}

/** Row ``i`` repeats the number above (``"same"``) or adds one (``"new"``);
 *  every row below keeps its own choice, renumbered from it. */
function setGroup(i, rel) {
    const names = ((_task && _task.stages) || []).map((st) => st.name);
    const rels = names.map((n, j) => j === 0 ? "new"
        : (groupOf(n) === groupOf(names[j - 1]) ? "same" : "new"));
    rels[i] = rel;
    let n = 0;
    names.forEach((name, j) => { n += rels[j] === "same" ? 0 : 1;
                                 requestEntry(name, true).group = n; });
    return commitEdit("Regrouping the stages\u2026");
}

/** The numbers again from 1, each stage keeping who it shares a job with
 *  -- after a stage is removed (a number is a position, `stages.md` § 2). */
function compressGroups() {
    const names = ((_task && _task.stages) || []).map((st) => st.name);
    const seen = [];
    for (const n of names) {
        if (seen.indexOf(groupOf(n)) === -1) seen.push(groupOf(n));
    }
    for (const n of names) {
        requestEntry(n, true).group = seen.indexOf(groupOf(n)) + 1;
    }
}

/* ---------- the job request's stages: each one's group and card ---------- */

/** Stage ``name``'s entry in the job request -- its group and its own run
 *  card (`job-request.md` § 3) -- made empty when ``make`` and absent;
 *  ``null`` with no job request open. */
function requestEntry(name, make) {
    if (!_request || typeof _request !== "object") return null;
    if (!_request.stages || typeof _request.stages !== "object") {
        if (!make) return null;
        _request.stages = {};
    }
    if (!_request.stages[name] && make) _request.stages[name] = {};
    return _request.stages[name] || null;
}

/** The job stage ``name`` runs in, as the job request states it. */
function groupOf(name) {
    const e = requestEntry(name, false);
    return e ? e.group : undefined;
}

/** A stage renamed in the description renames its entry, in its place --
 *  never onto another stage's entry: two stages of one name are the
 *  description's reader's to refuse at Save, and meanwhile each entry stays
 *  its own stage's. */
function renameEntry(was, now) {
    if (!_request || !_request.stages || !(was in _request.stages)) return;
    const key = String(now).toLowerCase();
    if (Object.keys(_request.stages).some(
            (k) => k !== was && k.toLowerCase() === key)) return;
    const out = {};
    for (const [k, e] of Object.entries(_request.stages)) {
        out[k === was ? now : k] = e;
    }
    _request.stages = out;
}

/** The card's words and its add button, as the kind has them (§ 5.3): on a
 *  kind that fixes its rungs, the rung sentence and no add button. */
function paintStageWords() {
    const fixed = !!_fs.fixed;
    const show = (id, on) => { const n = $(id); if (n) n.hidden = !on; };
    show("ts-stages-hint", !fixed);
    show("ts-stages-rungs", fixed);
    show("ts-add-stage-hint", !fixed);
    show("ts-add-stage", !fixed);
}

/* ---------- what this machine would actually run ---------- */

/* The grid the axes above would produce, and which queues would take each
 * cell -- painted into the card that sets them, live (user, 2026-08-30:
 * "can't this list be just updated in the same card where the parameters
 * are set... this does not need to be a message with a window").
 *
 * THE BROWSER DOES NOT ENUMERATE IT.  `/api/task-setup/bench-grid` hands
 * the axes to `bench_inputs` -- the one enumerator, the same one `prep`
 * runs -- and returns its report.  A grid computed here would be a second
 * decider: the browser would say a cell is fine and `launch` would refuse it.
 *
 * THE AXES SENT ARE THE MODEL'S, NOT THE FILE'S, so the list tracks
 * typing rather than the last save. */
let _fitTimer = null;
let _fitSeq   = 0;
/* ===================================================================== *
 *  WHAT BELONGS TO THE OPEN FOLDER -- one object, replaced whole.
 *
 * `web/task-setup.md` § 2.1: *"the page holds no state of its own… no
 * in-progress buffer that outlives a directory change."*  These are the
 * buffers.  They cannot come from the folder's answer -- they are what the
 * person has typed, chosen or opened, and the answers the page has shown --
 * so the rule is kept by SCOPING them rather than by fetching them.
 *
 * WHY AN OBJECT: replacing ONE object cannot half-happen, and a field added
 * here is cleared without anyone remembering.
 *
 * Deliberately NOT in here: `_machine` (a choice about the box, not the
 * folder) and the engine-keyed lists `COLUMNS` / `SWEEP` / `PRESETS`
 * (`keyedList`, held by their own key).  Keeping that boundary visible
 * is the point -- "no state of its own" forbids remembering a FOLDER's
 * facts, not caching the engine's vocabulary.
 * ===================================================================== */
function freshFolderState() {
    return {
        /* What THIS FOLDER's template answers, which is not the same thing
         * as what the catalogue recommends.  `stages.md` § 6.2: a stage that
         * sets nothing uses the TEMPLATE's value -- so the k-grid a person
         * chose in the parameter tab is the number an empty cell must name
         * here, and the catalogue default is only the answer when the
         * template is silent.  From the folder answer, once it is the
         * folder's still shown (`readFolder`). */
        tmpl:         { name: null, values: Object.create(null),
                        said: Object.create(null) },
        runs:         {},         // stage name -> its runs launched (T5)
        walks:        {},         // stage -> a run of points' one job, prep's words
        extraRunRows: new Map(),  // rows added to a run card, per stage
        fitBench:     {},         // the bench card's last posted axes
        pendingDrop:  "",         // the armed column drop
        stepTab:      null,       // which group's tab was open (its number)
        queue:        "",         // the chosen domain -> `allocation`
        benchRefusal: null,       // why `prep bench` refuses here, or null
        continueFrom: {},         // stage -> what it can continue from (W37)
        continueChoice: {},       // stage -> the person's choice: "", a run, "--cold"
        answers:      {},         // "task" / "bench:<stage>" -> the last prep answer shown
        setTo:        null,       // the machine its first prep set, or null (M-3)
        names:        {},         // the records' file names, the folder answer's
        prepared:      { bench: {} },  // stage -> prep's own sentence, a benchmark's
        ladder:       { stages: [], offer: [] },  // the ready door's answer per stage
        steps:        [],         // each group's next step, `jobset status`'s
        extension:    null,       // an extension's limits, or null (§ 3)
        kind:         null,       // the kind's entry: cites, carries, leads (§ 3)
        groups:       { groups: [] },  // the saved files' groups, each one's state
        prepPick:     null,       // the groups picked for the task's Prep; null = the offer
        fixed:        null,       // the stages the kind fixes (§ 5.3)
        writtenOpen:  new Set(),  // the file groups opened in *What this calculation writes*
        readAs:       null,       // each record as the folder answer read it -- Save's compare (§ 8)
        plan:         null,       // the last prep-plan answer painted -- repainted when the need comes
        edited:       null,       // the records as edited, judged: the prep-plan answer, or {error, status, names, groups} (§ 2.3)
        need:         null,       // the memory door's last answer: {key, stages, largest, error} (job-request.md § 3.1a)
        needAsking:   null,       // the key a need ask is in flight for
        needSeq:      0,          // the newest need ask; an older answer is dropped
        proposing:    false,      // a hand-over opened, its proposal not landed: Save held (§ 9a)
    };
}

let _fs = freshFolderState();

//: THIS PAGE'S NAME on its own writes' announcements (`web/projects.md`
//: § 2): the writer re-reads the folder itself, once -- a Save inside its
//: fence -- so this page's own subscriber skips them; they are for the
//: other views, and only another writer's change re-reads this page.
const WRITER = "task-setup";


function scheduleFitRefresh(bench) {
    _fs.fitBench = bench || {};
    if (_fitTimer) clearTimeout(_fitTimer);
    // Every keystroke repaints the rows; the server answer is worth one
    // request per pause, not one per character.
    _fitTimer = setTimeout(refreshFit, 300);
}

async function refreshFit() {
    const host = $("ts-machine-fit");
    if (!host) return;
    /* STALE ANSWERS ARE DROPPED -- counted before any early return, so a
     * request still in flight for another folder, or for this one before an
     * edit emptied its grid, never paints here. */
    const seq = ++_fitSeq;
    const bench = _fs.fitBench || {};
    /* ONLY A REAL DESCRIPTION HAS A GRID.  In handover mode `task.json`
     * does not exist yet, and the door reads it -- so this would fire a
     * request that can only 400.  "Empty" likewise. */
    if (_mode !== "description") { host.hidden = true; return; }
    if (!_dir || !Object.keys(bench).length) { host.hidden = true; return; }

    /* Typing outruns the network, and an earlier reply landing after a
     * later one would leave the card showing a grid for axes that no
     * longer exist. */
    const answer = await ask("/api/task-setup/bench-grid", {
        method: "POST",
        // ...AND THE BENCHMARK'S QUEUE, the model's too: the cells are fit
        // on the queue it is sent to -- its own, else the queue card's
        // (`job-request.md` § 3.4a).
        body: { dest: _dir, target: _machine || "", bench: bench,
                domain: benchAsk("domain") },
    });
    if (seq !== _fitSeq) return;

    /* A LIST THAT CANNOT LOAD SAYS SO: a blank where a verdict belongs
     * reads as *nothing objected*.  EACH ROW'S CLASS is the door's word
     * (`rows`) -- its refusal of a grid not yet stated carries them too; an
     * answer without them leaves every row's class not known. */
    if (!answer.ok) {
        _rowKinds = (answer.body && answer.body.rows) || {};
        paintRowKinds();
        sayUnknownFit(host, answer.error);
        return;
    }
    _rowKinds = answer.body.rows || {};
    paintRowKinds();
    if (!Array.isArray(answer.body.cells)) {
        sayUnknownFit(host);
        return;
    }
    paintFit(host, answer.body);
}

/** SAY WHAT IS NOT KNOWN.  A check that could not run shows that it could
 *  not run, and the reason -- it does not disappear: an empty space where an
 *  answer belongs is indistinguishable from *everything fits* *(user,
 *  2026-09-02: "we can't have a fit on. I just said, I don't know. Lack of
 *  information.")*.
 *
 * The server's own words when there are any -- it knows why, and a
 * paraphrase here would be a second author for one sentence.
 */
function sayUnknownFit(host, why) {
    if (!host) return;
    host.textContent = "";
    host.hidden = false;
    host.appendChild(el("div", { class: "ts-fit-head" },
                        "Cannot say whether this fits"));
    host.appendChild(el("p", { class: "status warn" },
        codeWords(why || "the check could not run \u2014 no answer either "
                         + "way, not a pass.")));
}


function paintFit(host, body) {
    const cells = body.cells;
    host.textContent = "";
    host.hidden = false;

    /* "this machine" would be wrong: the queue these are fit on is the
     * TARGET's, and preparing for another machine is an ordinary thing to do
     * here. */
    host.appendChild(el("div", { class: "ts-fit-head" },
        _count(cells.length, "combination")));

    for (const c of cells) {
        // EACH CELL'S FIT on its queue -- the server's lines, one per queue
        // it was fit on (`scheduler.md` R4): the cell is kept whatever they
        // say.
        host.appendChild(el("div", { class: "ts-fit-row" },
            el("code", { class: "ts-fit-label" }, c.label),
            el("span", { class: "ts-fit-shape" }, c.shape),
            el("span", { class: "ts-fit-where" },
               ...(c.fit || []).map((f) => el("div", {}, f.line)))));
    }
}

/* ---------- what the RUN uses -- its own block (stages.md 6.8d) ---------- */
/*
 * ONE VALUE EACH, and INDEPENDENT of the bench: the ordinary case is a grid
 * to measure AND a decision to run, at once (user, 2026-09-02).
 *
 * The rows OFFER the bench's parameters because the thing you measured is
 * the thing you are deciding about; they do not READ them.  What is written
 * is the job request's `execution` -- a stage's own card, or the
 * calculation's in the *every stage* view -- and nothing here touches its
 * `bench`.
 */

//: Rows a person asked to see on a rung -- or, keyed ``null``, on the
//: calculation's card -- but has not filled in.  PAGE state, never the
//: file's: an unstated row is not a fact, and writing `"mpi_np": ""` would
//: make the reader invent a meaning for it.

function extraRunRows(stage) {
    let set = _fs.extraRunRows.get(stage);
    if (!set) { set = new Set(); _fs.extraRunRows.set(stage, set); }
    return set;
}


/* THE RUN'S OWN SCHEDULER ASKS (`job-request.md` § 3.2a).  A bench and a run want
 * different time limits -- a trial's steps are cut so it wants minutes, the
 * run wants days -- so one number cannot serve both: a stage's run states
 * its own on this card, the benchmark its own on What to measure
 * (`bench_allocation`, `job-request.md` § 3.4a).
 *
 * `mem` is deliberately not here.  A trial and a run hold about the same
 * amount, so a second home for it would be a second place to look. */

/** The rows that STAND on every run card (`task-setup.md` § 6.2b): the
 *  catalogue's run settings, every setting the bench
 *  declares, and every one the calculation states, on any stage or for all
 *  of them -- whether or not a card's members read it, which its row says.
 *  A standing row is cleared by its blank, and has no ×.
 *
 *  OFFERED, NEVER READ (user, 2026-09-02): the bench's own points do not
 *  reach this card's values -- what the run uses is `execution`, and the
 *  grid is only what is worth deciding about.
 */
function standingRows() {
    const out = [];
    const add = (n) => { if (out.indexOf(n) === -1) out.push(n); };
    for (const it of (SWEEP.current() || [])) {
        if (it) add(it.name);
    }
    const req = _request || {};
    for (const n of Object.keys(req.bench || {})) add(n);
    for (const n of Object.keys(req.execution || {})) add(n);
    for (const e of Object.values(req.stages || {})) {
        for (const n of Object.keys((e && e.execution) || {})) add(n);
    }
    return out;
}

/** The rows a run card holds: the standing ones, and any the person added
 *  on this card (``members``) and has not filled yet -- the one kind of row
 *  the card's × removes. */
function runRowNames(members) {
    const out = standingRows();
    for (const m of members) {
        for (const n of extraRunRows(m)) if (out.indexOf(n) === -1) out.push(n);
    }
    return out;
}

/** Where a run card's answer is written, in the job request: stage
 *  ``stage``'s own card (`stages.<name>.execution`), or with ``null`` the
 *  calculation's (`execution`, the *every stage* view) -- made when
 *  ``make``. */
function executionOf(stage, make) {
    if (!_request || typeof _request !== "object") return null;
    const holder = stage === null ? _request : requestEntry(stage, make);
    if (!holder) return null;
    if (!holder.execution && !make) return null;
    return holder.execution || (holder.execution = {});
}

/** A card left stating nothing is no card: its block goes (absent is a
 *  state, `job-request.md` § 3). */
function dropEmptyCard(stage) {
    const holder = stage === null ? _request : requestEntry(stage, false);
    if (holder && holder.execution
            && !Object.keys(holder.execution).length) {
        delete holder.execution;
    }
}

/** ``name`` set to ``raw`` on each of ``members`` -- a stage's own card,
 *  every stage of a group for a shared row, or ``[null]``, the
 *  calculation's card (`task-setup.md` § 6.2b). */
function setRunValue(name, raw, members) {
    // EVERY MEMBER READS THE ROW (`runRow`), so any one judges it.
    return editTyped("Writing " + labelOf(name) + "\u2026", name, raw, "run_card",
                     members[0] || null, (read) => {
        for (const stage of members) {
            const box = executionOf(stage, !read.blank);
            if (!box) continue;
            // BLANK IS A STATE: the calculation's own value, or the
            // default, or unstated -- which prep refuses for a launch value
            // (architecture.md § 5.2).
            if (read.blank) delete box[name]; else box[name] = read.value;
            dropEmptyCard(stage);
        }
    });
}

function dropRunRow(name, members) {
    for (const stage of members) {
        extraRunRows(stage).delete(name);
        const box = executionOf(stage, false);
        if (!box) continue;
        delete box[name];
        dropEmptyCard(stage);
    }
    return commitEdit("Removing " + labelOf(name) + "\u2026");
}

/** THE ORDER EVERY RUN CARD LISTS ITS ROWS IN -- the same on every card
 *  (`task-setup.md` § 6.2b): the catalogue's run settings, in its order, then
 *  the run's own asks; a name none of those holds after them, by name. */
function runRowOrder(names) {
    const rank = new Map();
    (SWEEP.current() || []).forEach((it, i) => {
        if (it && it.name) rank.set(it.name, i);
    });
    _laneAsks().forEach((a, i) => rank.set(a.name, 2000 + i));
    const at = (n) => (rank.has(n) ? rank.get(n) : 3000);
    return names.slice().sort((x, y) => at(x) - at(y) || x.localeCompare(y));
}

/** THE RUN CARD -- a rung's, or a group's, built in its tab beside its
 *  `prep task` (user, 2026-09-02: "that selection panel card should be next
 *  to the prep for run button such that it's obvious that this is designed
 *  for the run") -- or, with ``every``, the calculation's own card, the
 *  *every stage* view: the job request's `execution`, which every rung
 *  that reads an item runs at unless its own card says otherwise, and a
 *  benchmark's trials take (`task-setup.md` § 6.2b; `job-request.md`
 *  § 3.2).
 *
 *  THE JOB'S CONTAINER OF SETTINGS (`task-setup.md` § 6.2b; user,
 *  2026-10-12: "the list here is a container that have all parameters
 *  here"): the same rows on every card (`runRowNames`), in one order, each
 *  written only into the members that READ it (the item's `stages`, by
 *  role) -- a row some member does not read names it, and a value stated
 *  on a member that does not read it is shown with a way to remove it.  A
 *  blank row shows what the run uses.  The wall is each
 *  member's own, a row each, the job asking their sum.  ONE VALUE EACH,
 *  never a combination; what it writes is the job request's `execution`
 *  -- the members' own, or the calculation's -- never `bench`. */
function runCard(task, members, every) {
    const group = !every && members.length > 1;
    const box = el("div", { class: "ts-runcard" });
    box.appendChild(el("h3", { class: "ts-reports-head" },
                       every ? "What every stage will use"
                       : group ? "What this job will use"
                       : "What this run will use"));
    box.appendChild(el("p", { class: "hint" }, every
        ? "The calculation's own run card: every stage that reads a row "
          + "runs at its value, unless that stage's own card says "
          + "otherwise; a benchmark's trials take it too. A blank row uses "
          + "the default shown in it; a launch value stated nowhere is "
          + "refused at prep."
        : group
        ? "One job runs " + members.join(", ") + " one after another. One "
          + "value each, written into every stage that reads it; the time "
          + "limit is each stage's own, the job asking their sum. A blank row uses "
          + "the value shown in it; a launch value stated nowhere is "
          + "refused at prep." + walkSaid(members)
        : "One value each \u2014 not a grid. A blank row uses the value "
          + "shown in it; a launch value stated nowhere is refused at prep. "
          + "A benchmark reports here but never fills this in."
          + walkSaid(members)));
    // WHERE THE CARD WRITES: the members' own cards, or the calculation's.
    const card = every ? [null] : members;
    const ownOf = (m) => (executionOf(m, false) || {});
    const names = runRowOrder(runRowNames(card));
    // A ROW ADDED HERE AND NOT FILLED is the only one a × removes.
    const standing = standingRows();
    const removal = (n) => (standing.indexOf(n) === -1
        ? () => dropRunRow(n, card) : null);
    const rows = el("div", { class: "ts-rows" });
    box.appendChild(rows);
    const walls = group && names.indexOf("time") !== -1;
    for (const n of names) {
        if (walls && n === "time") continue;
        const readers = members.filter((m) => readsHere(n, m));
        if (every) {
            // THE CALCULATION'S CARD reaches the stages that read a row; a
            // row no stage reads is shown, not editable -- but a value
            // stated there anyway stays editable, its blank removing what
            // Save and prep refuse.
            const stated = ownOf(null)[n] !== undefined;
            rows.appendChild(runRow(task, n,
                                    readers.length || stated ? [null] : [], {
                unread: members.filter((m) => readers.indexOf(m) === -1),
                remove: removal(n) }));
            continue;
        }
        const stray = members.filter((m) => readers.indexOf(m) === -1
                                          && ownOf(m)[n] !== undefined);
        rows.appendChild(runRow(task, n, readers, {
            unread: members.filter((m) => readers.indexOf(m) === -1),
            stray: stray, remove: removal(n) }));
    }
    // THE WALL IS EACH MEMBER'S OWN, AND THE JOB ASKS FOR THEIR SUM
    // (`task-setup.md` § 6.2b): the server works the sum out
    // (`group.envelope`) and the preview's header shows it; the page sums
    // nothing and says the rule where the rows are, so a day typed on each
    // of three stages is not mistaken for a one-day job (the user,
    // 2026-10-18).
    if (walls) {
        for (const m of members) rows.appendChild(runRow(task, "time", [m],
            { label: "time limit \u00b7 " + m, remove: removal("time") }));
        rows.appendChild(el("p", { class: "hint" },
            "One job, one time limit: the stages of this group run one "
            + "after another in a single job, so the scheduler is asked for "
            + "the sum of the rows above, not the longest \u2014 a day on each "
            + "of three stages is a three-day job. Preview shows the "
            + "--time line it sends."));
    }
    if (!names.length) {
        rows.appendChild(el("p", { class: "hint" },
            "Nothing stated \u2014 prep refuses a run whose launch values "
            + "are stated nowhere. Add a setting to decide it here."));
    }
    box.appendChild(addSetting(task, members, names, card));
    // WHETHER IT FITS THE MACHINE is the preview's to say, from the job the
    // prep would write (`job-system.md` § 5.0's checkpoint 4).
    return box;
}

/** WHAT A RUN OF POINTS' WALL IS, for the members of a run card that run
 *  as one -- the folder answer's `walks`, prep's own words
 *  (`prep.walk_words`): one wall for the whole run, or each point's, the
 *  job asking their sum (`runs-of-points.md` § 1.2).  ``""`` for none. */
function walkSaid(members) {
    const walks = _fs.walks || {};
    const said = members.filter((m) => walks[m]);
    if (!said.length) return "";
    return said.map((m) => " " + (members.length > 1 ? m : "This stage")
                           + " is " + walks[m] + ".").join("");
}

/** One row of a run card: the value ``name`` holds on ``members`` -- the
 *  stages of the card that read it, or ``[null]``, the calculation's card
 *  -- what they state, what a blank uses the placeholder behind it,
 *  writing into each one's card in the job request; a member that states
 *  another value is shown beside it.  ``opts.unread`` names the card's
 *  stages that do not read it, ``opts.stray`` those of them that state it
 *  anyway (each with a way to remove it), ``opts.remove`` removes a row
 *  added on the card and not filled (its ×), ``opts.label`` the row's own
 *  name where it is not the setting's alone (a member's wall). */
function runRow(task, name, members, opts) {
    const o = opts || {};
    const unread = o.unread || [];
    const stray = o.stray || [];
    const every = members.length === 1 && members[0] === null;
    const bench = (_request && _request.bench) || {};
    const ownOf = (m) => (executionOf(m, false) || {});
    const said = members.map((m) => ownOf(m)[name]);
    const value = said.every((v) => v !== undefined
                             && String(v) === String(said[0]))
        ? said[0] : undefined;
    const differ = members.length > 1 && value === undefined
        ? members.filter((m, k) => said[k] !== undefined)
                 .map((m) => m + ": " + String(ownOf(m)[name]))
        : [];
    // BLANK SAYS WHAT THE RUN USES (§ 6.2b): on a stage's card the
    // calculation's own value, marked *(every stage)*; for a wall or a
    // queue, the allocation's, marked *(the queue card)* (`job-request.md`
    // § 3.2a); else the item's default, marked *(default)* (§ 4) -- a run
    // setting has no template value; a launch value none holds is not
    // stated, which prep refuses; and a row no stage of the card reads,
    // nothing.
    const lane = _laneAsks().find((a) => a.name === name);
    const stated = (block) => ((_request && _request[block]) || {})[name];
    const from = every ? undefined : stated("execution");
    const queued = lane ? stated("allocation") : undefined;
    const fallback = defaultText(name);
    const behind = !members.length ? "\u2014 not read here"
        : from !== undefined
        ? "\u2014 " + String(from) + " (every stage)"
        : queued !== undefined
        ? "\u2014 " + String(queued) + " (the queue card)"
        : (fallback ? "\u2014 " + fallback + " ("
                      + ((_meta[name] && _meta[name].default_words)
                         || "default") + ")" : "");
    // AN UNSTATED ROW SAYS ITS BLANK IN THE SETTING'S OWN WORDS
    // (`null_label`: *(no cap)*, *(not stated: prep refuses)*), the row
    // still unstated -- whether prep refuses it is the setting's, said in
    // those words (`architecture.md` § 5.2).
    const unstated = nullLabel(name) ? "\u2014 " + nullLabel(name)
                                     : "\u2014 not stated";
    const legal = legalValues(name);
    // THE FIELD'S NAME, the row's own where it has one (a member's time
    // limit), else the setting's label: the name it is told apart by, and
    // found again by after a write redraws the card (ui-contract.md § 10).
    const fieldName = "value for " + (o.label || labelOf(name));
    let input;
    if (legal) {
        input = el("select", { class: "ts-runval", "aria-label": fieldName });
        input.appendChild(el("option", { value: "" }, behind || unstated));
        for (const v of legal) {
            const opt = el("option", { value: String(v) }, valueWords(name, v));
            if (value !== undefined && String(value) === String(v)) {
                opt.selected = true;
            }
            input.appendChild(opt);
        }
    } else {
        // A LANE ASK SHOWS AN EXAMPLE when nothing is stated: "not stated"
        // is true but useless for a field whose format (`D-HH:MM:SS`) is
        // the thing people get wrong.
        input = el("input", { type: "text", class: "ts-runval",
                              placeholder: behind
                                  || (lane ? "e.g. " + lane.placeholder
                                           : unstated),
                              "aria-label": fieldName });
        input.value = value === undefined ? "" : String(value);
    }
    // NO STAGE OF THE CARD READS IT: shown, never written -- the stated
    // value is removable below.
    if (!members.length) input.disabled = true;
    input.addEventListener("change",
                           () => setRunValue(name, input.value, members));
    // THE BENCH'S POINTS, as information.  Grey, beside the field, filling
    // nothing -- what is being measured, while you type what you want.
    const pts = Array.isArray(bench[name]) ? bench[name] : [];
    const notes = [];
    if (pts.length) {
        notes.push("measuring: " + pts.map((v) => valueWords(name, v)).join(", "));
    }
    if (differ.length) notes.push("stated apart \u2014 " + differ.join(", "));
    // A STAGE NAMED ONCE: one that states the value is said below, with
    // its way out; the rest that do not read it, here.
    const quiet = unread.filter((m) => stray.indexOf(m) === -1);
    if (quiet.length) notes.push("not read by " + quiet.join(", "));
    // A VALUE STATED WHERE ITS STAGE DOES NOT READ IT is refused by Save
    // and by prep, as an override there is (`template.reads`); said, with
    // its own way out.
    const strays = stray.map((m) => {
        const x = el("button", { type: "button",
                                 class: "ts-rowbtn ts-rowbtn-drop",
                                 title: "Stop stating " + labelOf(name) + " on " + m,
                                 "aria-label": "Stop stating " + labelOf(name)
                                               + " on " + m }, "\u00d7");
        x.addEventListener("click", () => dropRunRow(name, [m]));
        return el("small", { class: "ts-row-note" },
                  "stated on " + m + ", which does not read it \u2014 "
                  + "refused until removed ", x);
    });
    // THE ROW'S OWN ×, only on a row added here and not filled: it removes
    // what the field cannot.  A standing row is cleared by its blank.
    let drop = null;
    if (o.remove) {
        drop = el("button", { type: "button",
                              class: "ts-rowbtn ts-rowbtn-drop",
                              title: "Remove the row " + labelOf(name),
                              "aria-label": "Remove the row " + labelOf(name) }, "\u00d7");
        drop.addEventListener("click", o.remove);
    }
    // THE SETTING BY ITS LABEL (`labelOf`); its name, which the files
    // spell, in the hover.
    const shown = o.label || labelOf(name);
    return el("div", { class: "ts-row", "data-setting": name,
                       "data-kind": value !== undefined ? "chosen"
                           : (members.length && behind ? "inherited"
                                                       : "unstated") },
        el("div", { class: "ts-row-name",
                    title: [name, helpText(name) || (lane && lane.help)]
                        .filter(Boolean).join("\n\n") },
           shown,
           notes.length ? el("small", { class: "ts-row-note" },
                             notes.join("; ")) : null,
           ...strays),
        el("div", { class: "ts-points" }, input),
        drop);
}

/** The card's "+ Add setting": a row for ``card`` -- the members' own
 *  cards, or ``[null]``, the calculation's -- every setting the bench lane
 *  speaks that at least one of ``members`` reads, and the run's own two
 *  asks (`job-request.md` § 3.2a) -- not one already listed in ``names``. */
function addSetting(task, members, names, card) {
    const sel = el("select", { class: "ts-pick",
                               "aria-label": "add a setting for "
                                             + (card[0] === null
                                                ? "every stage"
                                                : members.join(", ")) });
    const go = el("button", { type: "button", class: "btn" }, "+ Add setting");
    go.addEventListener("click", () => {
        if (!sel.value) return;
        for (const m of card) extraRunRows(m).add(sel.value);
        sel.value = "";
        renderNext(_task || task);
    });
    // THE BENCH'S VOCABULARY, PLUS THE RUN'S OWN TWO.  Every sweepable
    // execution item, resources and solver alike -- and `time`/`domain`,
    // which are not sweepable and never will be (a benchmark that swept its
    // own wall clock would be measuring the queue), but which a RUN owns
    // separately from the bench (`job-request.md` § 3.2a).
    fillPicker(sel, (SWEEP.current() || []).filter((it) => it && members.some(
                   (m) => readsHere(it.name, m))).concat(_laneAsks()), names,
               SWEEP.failed || "every setting is already listed");
    return el("div", { class: "ts-actions" }, sel, go);
}

function renderMachine(task) {
    const card = $("ts-machine-card");
    const host = $("ts-machine-rows");
    host.textContent = "";
    /* NO JOB REQUEST, NO CARD: the plan to measure is the request's, and a
     * hand-over has none until its proposal (§ 6.2b, § 9a). */
    if (!_request) { card.hidden = true; return; }

    /* NO MEASURE STEP WHERE `prep bench` REFUSES ONE (`task-setup.md`
     * § 11): the folder answer carries the entry's own reason, and the
     * card says it in place of the rows and the adder -- the same answer
     * `renderNext` reads, so the two never disagree. */
    const invite = $("ts-machine-hint");
    if (_fs.benchRefusal) {
        host.appendChild(el("p", { class: "hint" }, _fs.benchRefusal));
        if (invite) invite.hidden = true;
        const noActs = $("ts-machine-actions");
        if (noActs) noActs.hidden = true;
        const fit = $("ts-machine-fit");
        if (fit) fit.hidden = true;
        const asks = $("ts-bench-asks");
        if (asks) asks.hidden = true;
        card.hidden = false;
        return;
    }
    if (invite) invite.hidden = false;
    renderBenchAsks();

    // THE PLAN TO MEASURE IS THE JOB REQUEST'S (`job-request.md` § 3.4).
    const bench = (_request && _request.bench) || {};
    const names = Object.keys(bench);

    for (const name of names) {
        const pts = Array.isArray(bench[name]) ? bench[name] : [bench[name]];
        /* `machine` rows are tinted because WHICH KIND of setting it is
         * stays worth seeing, and it is a fact about the item rather than
         * about the points. */
        // THE ROW'S CLASS is the grid door's answer (`rows`, from prep's own
        // split of the lane); until it answers, the row says so.
        const kind = _rowKinds[name] || "pending";
        const chosen = kind === "chosen";
        // A ONE-POINT ROW IS THE TRIALS' VALUE, NEVER THE RUN'S.  `mpi_np:
        // [8]` is *measure eight*; `use_gpu: [true]` is what every trial
        // runs with (`stages.md` § 6.8) -- neither is read by `prep task`:
        // what the run uses is the card in the rung's own tab (§ 6.8d).
        const verdict = _benchVerdict(kind, pts.length);

        const chips = pts.map((p, i) => {
            const drop = el("button", { type: "button", class: "ts-pt-x",
                                        title: "Remove this point",
                                        "aria-label": "Remove the point "
                                            + valueWords(name, p) + " of "
                                            + labelOf(name) }, "\u00d7");
            drop.addEventListener("click", () => removePoint(name, i));
            return el("span", { class: "ts-pt" }, valueWords(name, p), drop);
        });

        // The adder follows the value SHAPE (user, 2026-08-20): a switch
        // or a choice offers exactly the legal values not already listed -- a
        // dropdown, never a number box -- and a numeric axis keeps the
        // free input.
        const legal = legalValues(name);
        let add;
        if (legal) {
            const left = legal.filter(
                (v) => !pts.some((p) => String(p) === String(v)));
            add = el("select", { class: "ts-pt-add",
                                 "aria-label": "add a point to " + labelOf(name) });
            add.appendChild(el("option", { value: "" },
                               left.length ? "+ add" : "all values listed"));
            for (const v of left) {
                add.appendChild(el("option", { value: String(v) },
                                   valueWords(name, v)));
            }
            add.disabled = !left.length;
            add.addEventListener("change", () => {
                if (add.value) addPoint(name, add.value);
            });
        } else {
            add = el("input", { class: "ts-pt-add", placeholder: "+ add",
                                "aria-label": "add a point to " + labelOf(name) });
            add.addEventListener("change",
                () => { addPoint(name, add.value); add.value = ""; });
        }

        const dropRow = el("button", { type: "button", class: "ts-rowbtn ts-rowbtn-drop",
                                       title: "Stop measuring " + labelOf(name),
                                       "aria-label": "Stop measuring " + labelOf(name) }, "\u00d7");
        dropRow.addEventListener("click", () => removeSetting(name));

        // A VALUE axis with several points SWEEPS (generator.md § 4.3a): the
        // points multiply the machine grid and every trial's deck
        // carries its coordinate.  use_gpu decides which trials run
        // on the GPU at all; submission groups trials by their exact
        // resource ask (one exact-fit job per shelf), so CPU trials
        // never hold a device.
        const _isMachine = machineAnswers(name);
        const _tooMany = (!_isMachine && pts.length > 1)
            ? el("small", { class: "ts-row-note" },
                 name === "use_gpu"
                   ? (pts.length + " points \u2014 the cpu-vs-gpu axis: "
                      + "the grid enumerates per flag, and launch bench "
                      + "groups trials by their exact resource ask \u2014 "
                      + "CPU trials never hold a GPU.")
                   : (pts.length + " points sweep as a value axis \u2014 "
                      + "the machine grid multiplies per value; the "
                      + "winning combination is reported, for you to "
                      + "write into the run card, in the group's tab."))
            : null;
        host.appendChild(el("div", { class: "ts-row", "data-kind": kind,
                                     "data-bench-row": name,
                                     "data-bench-points": String(pts.length) },
            el("div", { class: "ts-row-name", title: helpText(name) },
                labelOf(name), el("small", null, rowNote(name)), _tooMany),
            el("div", { class: "ts-points" }, ...chips, add),
            el("div", { class: "ts-verdict" },
               el("span", { "data-bench-verdict": "" }, verdict), dropRow)));
    }
    const acts = $("ts-machine-actions");
    if (acts) acts.hidden = false;
    // From the task THIS render was given -- see `_fs.fitBench`.
    scheduleFitRefresh(bench);

    /* SAY WHEN THE LABELS ARE MISSING.  The rows above are the real setting
     * names and are usable as they are; the server-side vocabulary that turns
     * `mpi_np` into "MPI ranks (np)" is a separate fetch, and when it fails
     * the honest thing is a card that works and admits what it lacks. */
    let note = $("ts-machine-labels-note");
    const raw = COLUMNS.failed || SWEEP.failed;
    if (raw) {
        if (!note) {
            note = el("p", { class: "status warn",
                             id: "ts-machine-labels-note" }, "");
            card.insertBefore(note, $("ts-machine-rows"));
        }
        // THE READER'S WORDS FOR WHY, through the one status writer.
        window.molbuilder.status.set(
            note, "Showing raw setting names — " + raw + ".",
            "warn");
        note.hidden = false;
    } else if (note) {
        note.hidden = true;
    }
    card.hidden = false;
}

/* ---------- the editor ---------- */

/* SINGLE-FLIGHT: two callers arriving before the first finished would both
 * see `_cm === null` and both construct an editor into `#ts-editor`.
 * Caching the PROMISE is what makes the guard hold across the await. */
let _cmBooting = null;

function ensureEditor() {
    if (_cm) return Promise.resolve(_cm);
    if (_cmBooting) return _cmBooting;
    _cmBooting = _bootEditor();
    return _cmBooting;
}

async function _bootEditor() {
    const CM = await loadCodeMirror();
    // Highlighting comes from the SUFFIX, and the mode file is fetched only
    // when a file of that kind is first opened (`lib/codemirror-load.js`).
    // Both records resolve to the javascript mode with `json: true` — the
    // JSON dialect, since CodeMirror ships no separate json mode.
    const mode = await modeFor(".json");
    _cm = CM($("ts-editor"), {
        value:       "",
        mode:        mode,
        lineNumbers: true,
        lineWrapping: true,
        readOnly:    false,
    });
    /* ONE EDITOR, A DOCUMENT PER RECORD (`task-setup.md` § 9a): each keeps
     * its own text and its own undo, and the tab above shows one. */
    _docs = {};
    for (const which of RECORDS) {
        _docs[which] = CM.Doc("", mode);
        _docs[which].on("change",
                        (doc, change) => _bufferChanged(which, change));
    }
    _cm.swapDoc(_docs.task);
    const tabs = $("ts-editor-tabs");
    if (tabs) {
        window.molbuilder.tabStrip.mount(tabs, { onChange: (which) => {
            if (_docs[which]) { _cm.swapDoc(_docs[which]); _cm.refresh(); }
        } });
    }
    /* THE FOLD REFRESHES THE EDITOR.  CodeMirror measures itself when it
     * mounts, and inside a closed `<details>` every measurement is zero. */
    const card = $("ts-editor-card");
    if (card) card.addEventListener("toggle", () => {
        if (card.open && _cm) _cm.refresh();
    });
    return _cm;
}

/** The records the editor holds, in the order of its tabs. */
const RECORDS = ["task", "request"];

//: WHAT THE SAVE BAR SAYS -- the page holds edits the files do not -- set by
//: `_setDirty` alone; every card drawn from the saved files reads it (§ 2.3).
let _edited = false;

/** The text of record ``which``'s buffer -- "" before the editor boots. */
function bufferText(which) {
    return _docs ? _docs[which].getValue() : "";
}

/** A record's text as its VALUE: its JSON, every object's keys in one
 *  order -- so two texts holding the same record are one value however
 *  their keys were written, as the server reads "the same" (`task-setup.md`
 *  § 8: the records, each read by its reader).  A text that does not parse
 *  is its own text. */
function recordValue(text) {
    const ordered = (v) => Array.isArray(v) ? v.map(ordered)
        : (v && typeof v === "object")
        ? Object.fromEntries(Object.keys(v).sort()
                                   .map((k) => [k, ordered(v[k])]))
        : v;
    try {
        return JSON.stringify(ordered(JSON.parse(text)));
    } catch (_) {
        return "\u0000" + text;
    }
}

/** Whether either buffer holds another record than its file -- by value
 *  (:func:`recordValue`), so a card writing the same values in another
 *  order edits nothing. */
function edited() {
    return RECORDS.some((which) =>
        recordValue(bufferText(which)) !== recordValue(_disk[which]));
}

/** WHETHER THE RECORDS AS EDITED ARE JUDGED (§ 2.3, § 5): a description's,
 *  and a hand-over's once its proposal has landed -- what Save writes. */
function judgedAsEdited() {
    return _mode === "description"
        || (_mode === "handover" && !_fs.proposing);
}

/** A change of record ``which``'s buffer -- ``change`` CodeMirror's.
 *
 * THE BUFFER IS THE SOURCE (§ 9a): a hand edit that parses is the model AT
 * ONCE, so a card edit made the next instant starts from it and never
 * writes an older model over it.  Only the repaint waits for a pause, and
 * a text that does not parse -- mid-typing -- is remembered, so a card
 * does not write over it (`syncFromModel`).  A text the page itself put
 * there (``setValue``: a load, a card's write) is not read back: its
 * writer drew what it changed (§ 7a). */
function _bufferChanged(which, change) {
    const byHand = !(change && change.origin === "setValue");
    // A TEXT THE PAGE PUT THERE is said dirty or not by its writer, once
    // every record it writes is written (`setBuffers`, `patchDoc`): between
    // two records' writes a load is half done, and saying it then would
    // wipe what the last save did (§ 7a, step 3).
    if (byHand) _setDirty(edited());
    let next = null;
    try { next = JSON.parse(bufferText(which)); } catch (_) { next = null; }
    // WHETHER A HAND EDIT PARSES is said here; the page's own writes say it
    // themselves (`setBuffers`, `patchDoc`) -- a write into a document not
    // on show is announced a tick later, and an empty one never parses.
    const parsed = !!(next && typeof next === "object");
    if (byHand) _parses[which] = parsed;
    // A HAND EDIT THAT DOES NOT PARSE is judged all the same, after the
    // pause: the check reads the editor's texts, and says what Save would
    // of them (§ 2.3); the cards keep the last text that parsed.
    if (!parsed && !byHand) return;
    if (parsed) {
        _parsedText[which] = bufferText(which);
        if (which === "task") _task = next; else _request = next;
        // A HAND EDIT WAITING IN THE PAUSE stays read back when the page
        // writes a buffer inside it (a card's change): the pause is one for
        // both.
        if (byHand) _handEdited = true;
    }
    clearTimeout(_reparse);
    _reparse = setTimeout(() => {
        const hand = _handEdited;
        _handEdited = false;
        /* A HAND EDIT IS READ BACK by the cards drawn from the records, so
         * their next change starts from it, never writes an older value
         * over it (§ 9a) -- the stage table, the cards that write a block,
         * the measure card and each group's run card.  A card's own write
         * is not read back: its writer drew the cards, under the fence
         * (§ 7a), and drawn again here, after the release, they took the
         * focus of the control the person had moved to. */
        if (hand) {
            renderStages(_task);
            if (_task && _mode !== "empty") {
                if (_request) {
                    readAsksFromRequest(_request);
                    readNotifyFromRequest(_request, _task);
                    renderQueues();
                }
                renderMachine(_task);
                renderNext(_task);
            }
        }
        // WHAT A PREP WILL WRITE follows the records as they stand.
        if (judgedAsEdited()) schedulePlan(_task);
        refreshSave();
    }, 400);
}

/** Say whether the buffers differ from disk -- in the save bar, which is
 *  on screen whatever is folded (`task-setup.md` § 7a, § 9a.1).
 *
 * The cards already say what the records say; an unsaved edit is the one
 * thing they do not, and a page that did not say it would be one that
 * lost your work quietly.  The heads move with the buffers: every edit
 * passes through here. */
function _setDirty(dirty) {
    // WHAT THE LAST SAVE DID is about text an edit has since changed.
    if (dirty) saidSave("");
    const turned = _edited !== !!dirty;
    _edited = !!dirty;
    const flag = $("ts-dirty");
    if (flag) {
        flag.textContent = SAVE_FIRST;
        flag.hidden = !dirty;
    }
    const bar = $("ts-savebar");
    if (bar) bar.setAttribute("data-dirty", dirty ? "true" : "false");
    refreshSave();
    // WHAT IS DRAWN FROM THE SAVED FILES says so the moment the page holds
    // edits, and stops the moment it holds none (§ 2.3).
    if (turned) paintSaved();
}

/** Put ``texts`` -- ``{task, request}``, either or both -- in their
 *  buffers.  ``fromDisk`` says they are what the folder holds -- the
 *  loader and nothing else, since only a read tells you that. */
async function setBuffers(texts, opts) {
    const cm = await ensureEditor();
    for (const which of RECORDS) {
        if (!(which in texts)) continue;
        if (opts && opts.fromDisk) _disk[which] = texts[which];
        if (_docs[which].getValue() !== texts[which]) {
            _docs[which].setValue(texts[which]);
        }
        _docs[which].clearHistory();   // a fresh file is not an undo step
        _parses[which] = true;
        _parsedText[which] = texts[which];
    }
    _setDirty(edited());
    cm.refresh();               // it mounted inside a card that may have been
                                // hidden or resized since
}

/* ---------- loading a folder ---------- */

/** Forget the folder that was open — `web/task-setup.md` § 2.1.
 *
 * ONE ASSIGNMENT: replacing the object cannot half-happen, and a field
 * added to `freshFolderState` is cleared without anyone touching this.
 *
 * The two ask boxes are DOM, not state: they are inputs the person typed
 * into, and nothing owns their value but the element.
 */
function _resetPerFolderState(keep) {
    const was = _fs;
    _fs = freshFolderState();
    // THE GRID DOOR'S ROW CLASSES are this folder's answer, asked anew.
    _rowKinds = {};
    /* THE SAME FOLDER, READ AGAIN keeps what the person was looking at:
     * the open tab, the Continue-from choices and the prep answers.  It is
     * read again often -- this page's own Prep announces its write, and the
     * sidebar answers that announcement by re-publishing the same selection,
     * so one Prep is two re-reads.  A Save and another writer's restore RETIRE the answers: they
     * describe a description, or files, the person has since changed.  A
     * DIFFERENT folder keeps nothing. */
    if (keep) {
        _fs.stepTab = was.stepTab;
        _fs.continueChoice = was.continueChoice;
        _fs.writtenOpen = was.writtenOpen;
        // ...AND THE RECORDS AS EDITED, JUDGED, until this read's answer
        // lands -- each row keeps the last answer's sentences meanwhile
        // (§ 2.3, § 5).
        _fs.edited = was.edited;
        if (keep === "all") _fs.answers = was.answers;
    }
    for (const id of ["ts-ask-time", "ts-ask-mem"]) {
        const box = $(id);
        if (box) box.value = "";
    }
    { const b = $("ts-ask-gpu-binding"); if (b) b.checked = true; }
    /* THE FILES THE RAIL NAMES ARE THIS FOLDER'S: the folder answer names
     * them (`task_name`, `structure_pair`); until it has, the page spells
     * none of them (:func:`nameFile`). */
    /* ...THE SAME FOLDER, READ AGAIN, keeps them: what it shows is
     * repainted when its answer lands. */
    if (keep) {
        _fs.tmpl = was.tmpl;
    } else {
        // ANOTHER FOLDER HOLDS NO EDIT of this page's yet: the save bar and
        // *Before Prep* say none until its records land (§ 2.3, § 7a).
        _setDirty(false);
        { const card = $("ts-files-card"); if (card) card.hidden = false; }
        for (const id of ["ts-f-task", "ts-f-req", "ts-f-tmpl", "ts-f-struct",
                          "ts-f-side"]) {
            markFile(id, false, "");
            nameFile(id, null);
            const row = $(id).closest("li");
            if (row) row.hidden = false;
        }
    }
    /* THE PREP PLAN AND THE FILE LIST ARE THIS FOLDER'S TOO: a refresh the
     * last folder scheduled is cancelled, one in flight is discarded, and
     * both cards stay hidden until this folder's description paints them. */
    if (_planTimer) { clearTimeout(_planTimer); _planTimer = null; }
    _planSeq++;
    /* ...AND THE GRID'S FIT, which is this folder's too. */
    if (_fitTimer) { clearTimeout(_fitTimer); _fitTimer = null; }
    _fitSeq++;
    { const plan = $("ts-plan"); if (plan) plan.hidden = true; }
    hideWritten();
    paintNeed();
    /* WHAT CAME OVER IS THIS FOLDER'S TOO: hidden until its description
     * paints it, so a folder that answers nothing shows no other's. */
    renderCameOver(null, null, null);
    /* ...AND *BEFORE PREP*: drawn from this folder's state, never another's
     * (§ 2.1, § 2.3). */
    paintTodo();
}


/** Open `dir` -- read it (`readFolder`), and when it is a folder opened
 *  anew, show it as a checklist (`task-setup.md` § 9a.1).
 *
 * FOLDED FIRST, OPENED LAST: every card of the main column folds before
 * the folder paints, and a card holding a question still unanswered opens
 * once it has -- so a card the person opens while it loads is never folded
 * back.  The same folder read again (a Save, a Prep, a restore) leaves the
 * cards as the person left them.  What the last save did is said until
 * another read -- the save's own re-read keeps it. */
async function loadFolder(projects, dir, opts) {
    const fresh = !(dir && dir === _dir);
    const mine = ++_loadSeq;
    const col = $("ts-main");
    // THE COLUMN SAYS IT IS BEING REWRITTEN while a read is in flight --
    // to assistive technology, and to anything waiting for the folder.  The
    // page starts so (the template), until its first read ends.
    if (col) col.setAttribute("aria-busy", "true");
    if (fresh) for (const card of _mainCards()) card.open = false;
    if (!(opts && opts.saved)) saidSave("");
    try {
        await readFolder(projects, dir, opts);
        // THE MACHINE CARD IS THE FOLDER'S TOO, once the machines are listed.
        await _machinesListed;
        if (dir !== _dir) return;
        showTargetCard();
        if (fresh) {
            /* A CARD THAT ASKS FOR YOU OPENS: a line marked `data-attention`
             * -- a question unanswered, a refusal, a warning -- shown. */
            for (const line of document.querySelectorAll("[data-attention]")) {
                const card = line.closest("details.fold");
                if (card && !line.closest("[hidden]")) card.open = true;
            }
        }
        paintHeads();
    } finally {
        if (col && mine === _loadSeq) col.removeAttribute("aria-busy");
    }
}

/** Which read of a folder is the newest -- the one that ends the column's
 *  busy state. */
let _loadSeq = 0;

/** EVERY CARD A DESCRIPTION PAINTS, hidden -- for no folder, an empty one,
 *  or one the page cannot describe -- so nothing of another folder stays on
 *  the page to be read or written here (§ 2.1). */
function hideDescriptionCards() {
    renderCameOver(null);
    for (const id of ["ts-target-card", "ts-queue-card",
                      "ts-stages-card", "ts-machine-card", "ts-groups-card",
                      "ts-prep-card", "ts-notify-card"]) {
        const card = $(id);
        if (card) card.hidden = true;
    }
}

/** The main column's cards, in order. */
function _mainCards() {
    const col = $("ts-main");
    return col ? col.querySelectorAll(":scope > details.fold") : [];
}

async function readFolder(projects, dir, opts) {
    const keep = (dir && dir === _dir)
        ? ((opts && opts.retire) ? "view" : "all") : null;
    _dir = dir;
    /* EVERY per-folder fact resets before the branch, so no branch can
     * act on the previous folder's -- THE MODE TOO: until this folder's
     * branch says what it holds, Save is held, so nothing on the page is
     * written into a folder whose answer has not landed (§ 2.1). */
    _mode = "";
    _task = null;
    _request = null;
    /* ...THE BUFFERS' TOO: every branch below writes the editor from what
     * is on disk, so no hand edit survives a load. */
    _parses = { task: true, request: true };
    _parsedText = { task: "", request: "" };
    _handover = null;
    _resetPerFolderState(keep);
    refreshSave();
    showPath(dir);
    if (!dir) {
        _mode = "empty";
        hideDescriptionCards();
        setState("empty", "Nothing selected",
                 "Pick a calculation folder in the sidebar to read its description.");
        await setBuffers({ task: "", request: "" }, { fromDisk: true });
        return;
    }

    /* ONE ANSWER FOR THE FOLDER (`task-setup.md` § 2.1).  The door answers
     * all of it at once and NAMES THE FOLDER it answered for. */
    const answer = await loadFolderAnswer(dir);
    /* AND IF WE HAVE MOVED ON, THIS ANSWER IS NOT OURS.  `dir` on the
     * answer is what makes that checkable -- `calcdir.json`'s rule
     * (project-layout.md § 1.4a) on the wire. */
    if (dir !== _dir) return;
    /* ITS TEMPLATE'S VALUES, the folder's still shown (§ 5.1: an empty cell
     * shows them) -- set past the check above, so a late answer for a
     * folder left sets nothing. */
    const tmpl = (answer.ok && answer.body.template) || {};
    if (tmpl.ok) _fs.tmpl = { name: tmpl.name, values: tmpl.values || {},
                              said: tmpl.said || {} };
    /* NO ANSWER FOR THE FOLDER STILL SELECTED: said in the server's words,
     * and nothing of the last folder left on the page for Save to write
     * here (§ 6.2b: a check that cannot run says so). */
    if (!answer.ok) {
        // ...AND ITS FILES ARE NOT LISTED: nobody read them (§ 2.1, a card
        // with nothing to show for the folder is hidden).
        $("ts-files-card").hidden = true;
        await refuseFolder("This folder could not be read", answer.error);
        return;
    }
    const said = answer.body;
    if (said.dir !== _dir) return;
    _fs.readAs = said.read_as;

    // The resolved-config view is per FOLDER (the folder's own machine
    // record is one of its sources), so it paints from this folder's answer
    // like everything else.
    renderResolved(said.provenance);

    /* EACH TEXT AS A CARD WRITES IT, its closing newline too
     * (`syncFromModel`), so an edit and its undo leave the bar clean (§ 7a). */
    const taskText = said.description === null
        ? "" : JSON.stringify(said.description, null, 2) + "\n";
    /* ITS JOB REQUEST, as its reader read it -- an object, `{error}`, or
     * null when the folder holds none: then the request a Save writes
     * beside it, as the folder answer proposes it (`proposed`, its stages
     * numbered by the one rule), shown as an edit not yet saved
     * (`execution/job-request.md` § 7). */
    const requestText = (said.request && typeof said.request === "object")
        ? JSON.stringify(said.request, null, 2) + "\n" : "";
    /* THE BASELINE IS SET THE MOMENT IT IS KNOWN, not when the editor is
     * finally filled at the end of this function.  Loading paints cards, and
     * a card that paints can push the model into the buffer
     * (`syncFromModel`) -- against the PREVIOUS folder's baseline, which
     * reads as "unsaved" in the save bar. */
    _disk = { task: taskText, request: requestText };
    const overText = said.handover === null
        ? null : JSON.stringify(said.handover, null, 2) + "\n";

    const templateName = (said.template && said.template.name) || null;
    const names = new Set(said.files || []);

    // THE DESCRIPTION'S FILE NAME is the folder answer's (`task_name`) --
    // kept, with the others, for every sentence that says one.
    _fs.names = {task: said.task_name, request: said.request_name};
    nameFile("ts-f-task", said.task_name);
    // A CALCULATION ITS READERS REFUSE holds Save too (§ 8): its records
    // read, and are not written over.
    const here = (rec) => readerRefused(rec)
        ? "already here — its reader refuses it, so Save is held"
        : said.refused
        ? "already here — this calculation's files are refused, so Save is held"
        : "already here — saving would update it";
    markFile("ts-f-task", !!taskText, here(said.description));
    // ...AND THE JOB REQUEST'S (`request_name`), beside it.
    nameFile("ts-f-req", said.request_name);
    markFile("ts-f-req", !!requestText, here(said.request));
    for (const [which, name] of [["task", said.task_name],
                                 ["request", said.request_name]]) {
        const tab = $("ts-editor-tab-" + which);
        if (tab && name) tab.textContent = name;
    }
    /* THE TEMPLATE IS NOT SAVE'S.  `/api/task-setup/save` writes `task.json`
     * and `job-request.json` alone; the template arrives with the hand-over
     * from the tab the structure came from, and Save leaves it as it is. */
    markFile("ts-f-tmpl", !!templateName, "already here — Save leaves it alone");
    /* WRITTEN EITHER WAY: an absent name is a value to render, not a reason
     * to skip rendering. */
    nameFile("ts-f-tmpl", templateName);

    /* THE STRUCTURE, by the name the description itself gives it.  Globbing
     * for a `.xyz` would answer a different question — "is there a geometry
     * here" rather than "is the one this calculation names here" — and those
     * differ in exactly the case worth showing: a folder that holds someone
     * else's structure and not its own.  `prep` refuses on that, late; this
     * says it on the page where it can still be fixed. */
    let ref = {};
    try {
        const doc = JSON.parse(taskText || overText || "{}");
        ref = (doc && doc.structure) || {};
    } catch (_) { /* a file that does not parse is refused further down */ }
    /* A KIND THAT CITES ITS STRUCTURE HAS NO STRUCTURE PAIR OF ITS OWN: its
     * structure is the citation, composed at prep (`engines/transport.md`
     * § 3.1), so listing "<label>.xyz ... not there yet" would be the page
     * claiming a file is missing that this kind never writes.  It DOES have
     * a template -- the shared electronic description -- so that row
     * stays.  Which kind cites is its entry's (`said.kind`, task-setup.md
     * § 3). */
    const cites = (said.kind && said.kind.cites) || null;
    for (const id of ["ts-f-struct", "ts-f-side"]) {
        const el = $(id);
        const li = el && el.closest("li");
        if (li) li.hidden = !!cites;
    }
    if (cites && taskText) {
        markFile("ts-f-task", true,
                 "already here — its stages and its " + cites
                 + " citation; the structure is the citation, composed "
                 + "at prep");
    }
    // THE PAIR BY ITS RULE'S ONE HOME: the folder answer names both files --
    // WRITTEN EITHER WAY, as the template's: a folder holding no
    // calculation names none, and the last folder's names must not stay.
    const pair = said.structure_pair || {};
    const structName = pair.geometry || "";
    const sideName = pair.sidecar || "";
    nameFile("ts-f-struct", structName);
    nameFile("ts-f-side", sideName);
    markFile("ts-f-struct", structName && names.has(structName),
             "here — " + (ref.atoms || "?") + " atoms");
    markFile("ts-f-side", sideName && names.has(sideName),
             "here — the cell and the labels");

    // A hand-over: the parameters arrived, the description has not been
    // finished.  Show the file so it can be read, and say what is missing.
    // WHICH OF THE THREE IS THE FOLDER ANSWER'S (`mode`), never worked out
    // again here.
    if (said.mode === "handover") {
        const over = JSON.parse(overText);
        /* A HAND-OVER ITS READER REFUSES -- one that does not read, or of
         * another schema -- is the folder answer's `{error}`, said in the
         * reader's words; the page finishes nothing it cannot read. */
        if (readerRefused(over)) {
            await refuseFolder(`${said.handover_name} is here and its `
                               + "reader refuses it", over.error);
            return;
        }
        // WHAT IT WAITS ON, as the file states it (`awaiting`).
        const awaiting = (Array.isArray(over.awaiting) && over.awaiting.length)
            ? `Still needed: ${over.awaiting.join(" and ")}. ` : "";
        // SAVE IS HELD FROM HERE until the proposal lands: what a Save
        // would write is the proposal, not the hand-over as handed.
        _mode = "handover"; _handover = over; _fs.proposing = true;
        _fs.kind = said.kind || null;
        // WHETHER IT TAKES A MEASURE STEP is the folder answer's for a
        // hand-over too: its engine and kind decide (§ 11.1).
        _fs.benchRefusal = said.bench_refusal || null;
        // THE MACHINE CARD AND THE QUEUE CARD, drawn for this folder (§ 2.1).
        applySetMachine();
        renderCameOver(over);
        setState("handover",
                 "Handed over — not a description yet",
                 `${said.handover_name} is here, carrying the parameters. `
                 + `${awaiting}Saving writes ${said.task_name} and `
                 + `${said.request_name} and removes this file.`);
        /* EVERY CARD THE DESCRIPTION BRANCH PAINTS IS PAINTED HERE TOO,
         * with nothing to paint.
         *
         * Through the same renderers rather than by hiding named hosts:
         * each already treats an absent task as *empty*, so a card added to
         * any of them is covered here without anyone remembering. */
        renderStages(null);
        renderNext(null);
        renderMachine(null);
        refreshPickers();
        { const c = $("ts-notify-card"); if (c) c.hidden = true; }
        // THE HAND-OVER IS THE MODEL until its proposal (§ 9a) -- set here,
        // since an editor already holding the same text is not written
        // again, and so not read back.
        _task = over;
        await setBuffers({ task: overText, request: "" }, { fromDisk: true });
        if (said.dir !== _dir) return;          // moved on while it loaded
        // OPENING THE HAND-OVER PROPOSES THE RECORDS (§ 9a): its stages,
        // its job request, and the cards that write it -- awaited, so the
        // folder's read ends with the proposal landed (`aria-busy`).
        await proposeHandover(said.proposed);
        // THE PROPOSAL LANDED: nothing is still needed but Save.
        if (said.dir === _dir && _mode === "handover") {
            setState("handover", "Handed over \u2014 not a description yet",
                     "Stages proposed below \u2014 Save writes "
                     + `${said.task_name} and ${said.request_name} and `
                     + `removes ${said.handover_name}.`);
        }
        return;
    }

    if (said.mode === "empty") {
        _mode = "empty"; _handover = null;
        hideDescriptionCards();
        refreshSave();
        // EVERY DOOR THAT WRITES ONE: the Transport tab writes a `task.json`
        // through its own door (`engines/transport.md` 3.4).
        setState("empty", "No description here yet",
                 `This folder carries no ${said.task_name} and no hand-over.  Send `
                 + "parameters here from Structure optimization or Spectrum "
                 + "calculation, or press Describe on Transport calculation "
                 + "(which writes straight into the folder selected there), "
                 + "or run `" + window.molbuilder.typed("describe") + "`.");
        await setBuffers({ task: "", request: "" }, { fromDisk: true });
        return;
    }

    // The folder answer serves the description as its reader read it --
    // an object, or `{error}` -- so the text is always JSON.
    const task = JSON.parse(taskText);

    /* A DESCRIPTION ITS READER REFUSES -- one that breaks a rule -- is the folder
     * answer's `{error}`, said in the reader's own words; the page edits
     * nothing it cannot read (`task.read_task`). */
    if (readerRefused(task)) {
        await refuseFolder(`${said.task_name} is here and its reader refuses it`,
                           task.error);
        return;
    }
    // ...AND ITS JOB REQUEST, the same way (`job_request.of`) -- or, with
    // none, the one a Save writes, the folder answer's text (`proposed`):
    // the page assembles no record (`handover-procedure.md` § 5).
    const request = said.request || JSON.parse(said.proposed.request);
    if (readerRefused(request)) {
        await refuseFolder(`${said.request_name} is here and its reader `
                           + "refuses it", request.error);
        return;
    }
    /* ...AND A CALCULATION ITS READERS REFUSE -- a template that does not
     * read, two templates -- in their words: never shown as one not yet
     * prepared.  One that reads but holds a value an acting verb refuses (a
     * value that decided the run and does no longer) opens, its words a
     * note, and Save refuses with them (§ 8). */
    if (said.refused) {
        await refuseFolder("This calculation's files are refused by their "
                           + "readers", said.refused);
        return;
    }

    _mode = "description"; _handover = null; _task = task;
    _request = request;
    /* AN EXTENSION'S LIMITS, before the cards that say them are drawn
     * (§ 3; the folder answer's `extension`). */
    _fs.extension = said.extension || null;
    _fs.kind = said.kind || null;
    renderCameOver(task, said.treatment_note, said.frame_set,
                   said.template && said.template.shared);
    /* FROM THE ANSWER ALREADY IN HAND (`task-setup.md` § 2.1), and into
     * `_fs`, which `loadFolder` replaces wholesale.  A separate variable
     * here would be a reset somebody has to remember. */
    for (const [name, st] of Object.entries(
            (said.attempts && said.attempts.stages) || {})) {
        _fs.runs[name] = st.attempts;
    }
    _fs.walks = said.walks || {};
    _fs.benchRefusal = said.bench_refusal || null;
    /* WHAT EACH STAGE CAN CONTINUE FROM, the folder's answer (§ 11): its
     * default, each launched run of the stage it continues from, and
     * `--cold`.  The launch's own answer, served before it acts. */
    _fs.continueFrom = said.continue_from || {};
    /* THE MACHINE IT IS SET TO, and the stages prepared -- the folder's own
     * answer (W55 B4): a calculation's machine is its first prep's and does
     * not change (`configuration.md` M-3), so the card shows it fixed. */
    _fs.setTo = said.set_to || null;
    /* WHAT THE KIND FIXES of the stage table (§ 5.3), the reader's own
     * answer: the rungs, numbered and never renamed. */
    _fs.fixed = said.fixed || null;
    _fs.prepared = said.prepared;
    /* THE TASK'S LADDER, the ready door's (`job-system.md`, *The task*):
     * each stage prepared, ready or waiting -- and the pick starts again
     * from the offer, since what is ready changes with every prep. */
    _fs.ladder = said.ladder || { stages: [], offer: [] };
    _fs.steps = said.steps || [];
    _fs.groups = said.groups || { groups: [] };
    _fs.prepPick = null;
    sayLoaded(task);
    applySetMachine();
    // THE CATALOGUE META COMES FIRST, and it is AWAITED: `renderStages`
    // asks `legalValues()` per cell to decide whether the column edits
    // through a DROPDOWN of its legal values or a free input.
    await refreshPickers();
    // Through the ONE accessor -- `String({name})` is "[object Object]",
    // which 400s the sweepable fetch.
    await loadSweepChoices(task);
    // MOVED ON WHILE IT LOADED: every await above can land after another
    // folder was opened; this folder's description must not paint, or set
    // the baseline Save compares against, under that folder's path.
    if (said.dir !== _dir) return;
    renderStages(task);
    renderNext(task);
    renderMachine(task);
    schedulePlan(task);
    // The card reflects the DESCRIPTION on open, so reopening a folder
    // shows what it already asks for instead of an empty card.
    readAsksFromRequest(request);
    readNotifyFromRequest(request, task);
    // Shown once there IS a description: the card writes into it, so with
    // nothing open there is nothing for a tick to land in.
    { const c = $("ts-notify-card"); if (c) c.hidden = false; }
    renderQueues();
    await setBuffers({ task: taskText, request: requestText },
                     { fromDisk: true });
    // NO JOB REQUEST ON DISK: the one the folder answer proposes is an
    // edit, said as one, which Save writes beside the description.
    if (!requestText) await setBuffers({ request: said.proposed.request });
}

/* ---------- the table edits the description ---------- */

/** Push the model into the buffer and repaint. */
/** A CARD NEVER WRITES OVER TEXT THAT DOES NOT PARSE: that text is a hand
 *  edit in progress, and the model is older than it.  The card's change is
 *  refused, said, and the editor left as typed -- every card's write alike
 *  (`syncFromModel`, `patchDoc`). */
function refuseUnparsed() {
    const which = RECORDS.filter((w) => !_parses[w])
        .map((w) => $("ts-editor-tab-" + w))
        .map((tab) => (tab && tab.textContent) || "a file").join(" and ");
    setState("refuse", "The editor's text does not parse",
             "A card cannot change the records while " + which + " below "
             + "is not valid JSON -- it would write over your edit. Fix "
             + "the text (or revert it), then make the change again.");
}

/** Whether record ``which``'s buffer already says what ``model`` says --
 *  so a card's edit of one record leaves the other's text as it is. */
function _bufferSays(which, model) {
    try {
        return JSON.stringify(JSON.parse(bufferText(which)))
            === JSON.stringify(model);
    } catch (_) {
        return false;
    }
}

/** The job request's stages in the ladder's order -- the description's
 *  (`job-request.md` § 3), each entry kept. */
function _inLadderOrder(request) {
    if (!request || !request.stages || !_task) return request;
    const out = {};
    for (const st of (_task.stages || [])) {
        if (st && request.stages[st.name]) out[st.name] = request.stages[st.name];
    }
    for (const [k, e] of Object.entries(request.stages)) {
        if (!(k in out)) out[k] = e;
    }
    request.stages = out;
    return request;
}

async function syncFromModel() {
    if (!_task) return;
    if (_cm && RECORDS.some((w) => !_parses[w])) {
        // THE CARD'S CHANGE IS REFUSED WHOLE: each model goes back to its
        // last text that parsed, so the change does not wait in a model to
        // be written by the next edit, unseen; the cards are drawn again
        // from those texts.
        for (const w of RECORDS) {
            const back = _parsedText[w] ? JSON.parse(_parsedText[w]) : null;
            if (w === "task") _task = back; else _request = back;
        }
        refuseUnparsed();
        renderStages(_task);
        renderMachine(_task);
        renderNext(_task);
        return;
    }
    // EACH RECORD'S TEXT FROM ITS MODEL, where the edit changed it.
    const texts = {};
    for (const [which, model] of [["task", _task],
                                  ["request", _inLadderOrder(_request)]]) {
        if (model && !_bufferSays(which, model)) {
            texts[which] = JSON.stringify(model, null, 2) + "\n";
        }
    }
    await setBuffers(texts);
    renderStages(_task);
    // THE MACHINE ROWS TOO: every bench verb -- addPoint, removePoint,
    // removeSetting -- ends here.
    await loadSweepChoices(_task);
    renderMachine(_task);
    renderNext(_task);
    schedulePlan(_task);
    refreshPickers();
    refreshSave();
}

/** `stages.md` § 6.5: removing the last stage is refused — a job always has
 *  at least one, so there is no stage-less shape to fall back to. */
function removeStage(i) {
    if (!_task || !Array.isArray(_task.stages)) return;
    if (_task.stages.length <= 1) {
        setState("refuse", "Cannot remove the last stage",
                 "A job always has at least one stage — one is the ordinary "
                 + "case, not a special shape. Rename it or change its values "
                 + "instead.");
        return;
    }
    const [gone] = _task.stages.splice(i, 1);
    // ITS ENTRY IN THE JOB REQUEST GOES WITH IT (`job-request.md` § 3).
    if (gone && _request && _request.stages) delete _request.stages[gone.name];
    compressGroups();
    return commitEdit("Removing the stage\u2026");
}

/** `task-setup.md` § 9: a new stage COPIES the previous one's overrides.
 *  A refinement starts from what came before; a stage that inherits nothing
 *  is a different calculation, not a next step. */
function addStage() {
    if (!_task) return;
    const stages = _task.stages || (_task.stages = []);
    const prev = stages[stages.length - 1];
    let name = "stage" + (stages.length + 1);
    const taken = new Set(stages.map((x) => String(x.name || "").toLowerCase()));
    let n = stages.length + 1;
    while (taken.has(name.toLowerCase())) { n += 1; name = "stage" + n; }
    /* A NEW GROUP: a new stage continues from the one above, and a stage
     * never shares a job with one it builds on -- the row's choice offers
     * *same as above* where the rule allows it. */
    stages.push({
        name,
        overrides: Object.assign({}, (prev && prev.overrides) || {}),
    });
    const entry = requestEntry(name, true);
    if (entry) entry.group = ((prev && groupOf(prev.name)) || 0) + 1;
    return commitEdit("Adding a stage\u2026");
}

function setCell(i, col, raw) {
    if (!_task || !_task.stages || !_task.stages[i]) return;
    const stage = _task.stages[i];
    return editTyped("Writing " + labelOf(col) + "\u2026", col, raw, "override",
                     stage.name, (read) => {
        const ov = stage.overrides || (stage.overrides = {});
        // Empty means "this stage uses the template's value" -- a real
        // state, expressed by the key being ABSENT (`stages.md` § 6.2).
        if (read.blank) delete ov[col]; else ov[col] = read.value;
    });
}

/* ---------- what came over ---------- */

/** The identity facts, read-only (`task-setup.md` § 3).
 *
 * Shown because you are about to commit a week of compute against them, not so
 * they can be changed.  The **id** is displayed and never recomputed: it is
 * read from the file and checked, which is what makes a rename DETECTABLE
 * rather than silent (`run-identity.md` § 3).
 */
/* WHAT THE CALCULATION IS OF (`task-setup.md` § 3): for every kind its
 * name, id and engine; then what identifies the subject, by its kind's
 * entry in the folder answer (`kind`: the slot it cites, the fields it
 * carries, its leads) -- a structure's file, formula and atom count, or
 * the citation, the fields it carries and how it treats a bias list
 * (`treatment_note`, the folder answer's: the record's one wording of the
 * treatment); and every value shared by every stage, with whose it is
 * (`renderShared`, `template.md` § 6.6 obligation 3). */
function renderCameOver(obj, treatment, frameSet, shared) {
    const host = $("ts-facts");
    const card = $("ts-came-card");
    if (!host || !card) return;
    host.textContent = "";
    renderShared(obj ? shared : null);
    /* THE CITED JUNCTION'S FRAMES, by the one card (transport-tab.md § 2),
     * from the folder's answer, its rows as the set stores them; nothing
     * for one structure or another kind. */
    renderFrameSet($("ts-frameset"), obj ? frameSet : null);
    /* WHICH ROWS IT HAS IS ITS KIND'S ENTRY (`_fs.kind`, task-setup.md
     * § 3): a cited slot's where the kind cites one, each carried field's
     * where the kind carries it, the structure's where it holds one. */
    const kind = _fs.kind || {};
    const carries = (f) => (kind.carries || []).indexOf(f) !== -1;
    // WHERE ITS CARRIED FIELDS ARE CORRECTED, said where it carries any.
    const fixHere = $("ts-came-carried");
    if (fixHere) fixHere.hidden = !(obj && (kind.carries || []).length);
    if (!obj) { card.hidden = true; return; }
    const run = obj.run || {};
    const st  = obj.structure || {};
    const rows = [
        ["Calculation", run.name || "\u2014"],
        ["Run id",      run.id   || "\u2014"],
        ["Engine",      (obj.engine && obj.engine.name) || "\u2014"],
    ];
    if (kind.cites) {
        rows.push(
            [kind.cites.charAt(0).toUpperCase() + kind.cites.slice(1),
             (obj.slots && obj.slots[kind.cites]) || "\u2014"],
            // THE CITATION THAT DOES NOT RESOLVE, in its reader's words.
            ...(frameSet && frameSet.why ? [["The citation", frameSet.why]] : []));
    }
    if (carries("bias")) {
        const bias = (obj.bias && obj.bias.voltages_v) || [];
        rows.push(
            // 0 V keeps its full spelling, as the bias list is written;
            // an extension's says what a change of each re-runs (§ 3).
            ["Bias list", bias.length
                ? bias.map((v) => (v === 0 ? "0.0" : String(v))).join(", ")
                  + " V" : "\u2014", extensionSays("bias")],
            ["Treatment", treatment || "\u2014", extensionSays("treatment")]);
    }
    if (carries("swap_electrodes")) {
        // THE RENAME this calculation makes in its own copy of the cited
        // structure (transport.md § 4): it decides which lead is biased
        // positive, so it is said here with the citation -- its leads
        // named as the kind table names them.
        rows.push(["Electrodes", obj.swap_electrodes
            ? (kind.leads || []).join(" and ") + " traded in this "
              + "calculation's copy"
            : "as labelled on the cited " + (kind.cites || "structure")]);
    }
    if (carries("reuses") && obj.reuses) {
        // THE FINISHED CALCULATION IT REUSES, whose groups its prep
        // copies in -- what, and its size, the Preview says
        // (engines/transport.md \u00a7 2a.16).
        rows.push(["Reuses", obj.reuses
            + " \u2014 its prep copies in what that calculation "
            + "computed as this one would now; the Preview says what"]);
    }
    if (st.source) {
        rows.push(
            ["Structure", basename(st.source)],
            ["Formula",   st.formula || "\u2014"],
            ["Atoms",     (st.atoms === undefined ? "\u2014" : String(st.atoms))]);
    }
    for (const [k, v, note] of rows) {
        host.appendChild(el("div", null,
            el("dt", null, k), el("dd", null, v,
                note ? el("br") : null,
                note ? el("small", { class: "ts-row-note" }, note) : null)));
    }
    card.hidden = false;
}

/** EVERY VALUE SHARED BY EVERY STAGE, read-only, each with whose it is --
 *  the folder answer's `template.shared` (task-setup.md § 3,
 *  engines/template.md § 6.6 obligation 3), in the catalogue's category
 *  order and by each one's label.  A value nobody gave shows what the
 *  catalogue calls unset (*(auto)*), beside its words. */
function renderShared(rows) {
    const wrap = $("ts-shared-wrap");
    const host = $("ts-shared");
    if (!wrap || !host) return;
    host.textContent = "";
    wrap.hidden = !(rows && rows.length);
    // AN EXTENSION'S SHARED VALUES are the finished calculation's (§ 3).
    if (_fs.extension && rows && rows.length) {
        host.appendChild(el("p", { class: "hint" },
                            extensionSays("shared") || _fs.extension.error));
    }
    for (const r of rows || []) {
        // ITS VALUE IN ITS WORDS, as the stage cells say it (`wordsOf`)
        // -- and A BLANK ONE IS RESOLVED, never nothing: what
        // the catalogue calls unset (`null_label`), and what the engine
        // then does in the hover.
        const value = wordsOf(r, r.value) || r.null_label || "\u2014";
        host.appendChild(el("div", null,
            el("dt", null, r.label),
            el("dd", { title: (r.value == null && r.not_set) || null },
               value + " \u00b7 " + r.said
               + (r.scope ? " \u00b7 " + r.scope : ""))));
    }
}

/* ---------- the pickers: what may be added, from the catalogue ---------- */

/* THE LISTS THE PAGE ASKS FOR AN (engine, kind) -- the columns, the
 * sweepable settings, the tier presets, the fields a report can carry --
 * each held by ONE RULE (`task-setup.md` § 6.1; :func:`keyedList`). */
const _byKind = (path) => (engine, kind) => path + "?"
    + new URLSearchParams({ engine: engine, calculation: kind });
const COLUMNS = keyedList("column list", _byKind("/api/task-setup/columns"),
                          (body) => body.items);
const SWEEP = keyedList("list of sweepable settings",
                        _byKind("/api/task-setup/sweepable"),
                        (body) => body.items);
// NO PRESETS offers no tier; the settings' names do not hang on it.
const PRESETS = keyedList("list of tier presets",
                          _byKind("/api/task-setup/presets"),
                          (body) => body.presets);
// NOTHING OFFERED on a malformed answer, rather than a guess: a card that
// invented the list would be a second copy of it.
//: ...``null`` until the server has answered -- NOT KNOWN, which is not
//: the same as "none": a card that took an unanswered question for an
//: empty list would rewrite a job request's `notify.report` to `[]`.
const REPORT_FIELDS = keyedList(
    "list of the fields a report can carry",
    (engine, kind) => _byKind("/api/notify/report-fields")(
        engine.toLowerCase(), kind),
    (body) => (Array.isArray(body.fields) ? body.fields : null));

/* How this kind names its rungs' roles, handed with the columns
 * (`template.stage_role_rule`, plan § 5w K4): `{named, otherwise}`, or null
 * for a kind without roles -- read off the columns' held answer, so another
 * kind's is never read.  Read by `rolesOf`, and by the pickers to know
 * whether the kind has roles at all. */
function _roleRule() {
    const a = COLUMNS.answer();
    return (a && a.roles) || null;
}

/* THE RUN'S OWN TWO ASKS -- `time` and `domain` -- with their words, as the
 * sweepable door serves them (`lane_asks`, from `job_request.LANE_ASK_ROWS`;
 * the page kept its own table until 2026-10-18), off its held answer: none
 * until the door answers. */
function _laneAsks() {
    const a = SWEEP.answer();
    return (a && Array.isArray(a.lane_asks)) ? a.lane_asks : [];
}

/* name -> the catalogue's own item, so the table can show what a parameter
 * DEFAULTS to and what it is for.  The catalogue already carries `default`,
 * `unit` and `help`; a second copy here would be the drift the one-source rule
 * exists to prevent, so this is a lookup into what the schema returned. */
const _meta = Object.create(null);

/* ONE LIST PER QUESTION OF AN (engine, kind), held by one rule
 * (`task-setup.md` § 6.1): one fetch per key, the one in flight what every
 * caller for its key awaits; the answer held answered only for the key asked
 * last, so a hand-over of another engine or kind is never offered the last
 * folder's list, nor what that list's answer handed beside it; and a list
 * that did not load -- or whose answer does not read -- said where it is
 * picked from (``failed``) and asked for again, never held as the list
 * (ui-contract.md § 12).  ``name`` its words, ``url(engine, kind)`` the
 * question, ``read(body)`` its list, or null for an answer that does not
 * read.  Each list says when what it holds for the key asked last
 * changes (``onChange``). */
function keyedList(name, url, read) {
    let held = null;          // {items, body}: the answer for ``heldKey``
    let heldKey = null;
    let newest = null;        // the key asked last
    const inflight = Object.create(null);
    const said = (why) => "the " + name + " did not load: " + why;
    const mine = () => heldKey !== null && heldKey === newest;
    const heard = [];
    const list = {
        name: name,
        /* ``fn()`` asked each time what the list holds for the key asked
         * last changes. */
        onChange: (fn) => { heard.push(fn); },
        /* The list for the key asked last -- null while it is asked, when
         * it did not load, and when nothing is asked. */
        current: () => (mine() ? held.items : null),
        /* ...and the whole answer it came in, for what it hands beside. */
        answer: () => (mine() ? held.body : null),
        /* Why the list for the key asked last did not load, or null. */
        failed: null,
        async load(engine, kind) {
            // NOTHING DESCRIBED, NOTHING ASKED: with no description or
            // hand-over open, the page knows no engine and no kind, the
            // server refuses a request that states none, and the page holds
            // no list.
            if (!engine || !kind) {
                newest = null;
                list.failed = null;
                return [];
            }
            const key = engine + ":" + kind;
            if (key !== newest) list.failed = null;
            newest = key;
            if (inflight[key]) return inflight[key];
            if (heldKey === key) return held.items;
            const p = (async () => {
                const got = await ask(url(engine, kind));
                const items = (got.ok && got.body) ? read(got.body) : null;
                const why = !got.ok ? got.error
                    : (items == null ? "its answer does not read" : null);
                if (newest !== key) return items || [];   // a newer key owns the slot
                const was = [list.current(), list.failed];
                list.failed = why ? said(why) : null;
                held = why ? null : { items: items, body: got.body };
                heldKey = why ? null : key;
                if (list.current() !== was[0] || list.failed !== was[1]) {
                    heard.forEach((fn) => fn());
                }
                return items || [];
            })();
            inflight[key] = p;
            try { return await p; } finally { delete inflight[key]; }
        },
    };
    return list;
}

/* THE KEY THE LISTS ARE ASKED BY: the open description's engine and kind
 * -- ``task`` where a caller holds the one it draws, else the page's; on a
 * hand-over, the hand-over's (`_handoverEngine`, `_kindOf`). */
function _openKey(task) {
    const t = task || _task;
    return [_handoverEngine(t), (t && t.calculation) || _kindOf()];
}

/* WHAT IS DRAWN FROM THE LISTS IS REDRAWN WHEN ONE CHANGES -- one that did
 * not load, asked again and loaded, or the reverse: the stage table (its
 * columns' widgets, its rows' preset menus) and the machine card (its
 * labels, and whether it says they are raw). */
function _listsChanged() {
    if (!_task) return;
    renderStages(_task);
    renderMachine(_task);
}

/** Every parameter that may become a column.
 *
 * `stages.md` § 6.2: anything the description is ALLOWED TO HOLD may be a
 * column; the settings the machine answers may not, because the description
 * may not hold them at all.  The server answers that from the catalogue —
 * there is no list here and none there.
 */
async function loadColumnChoices(task) {
    // A vibration description's picker offers the vibration items beside
    // the shared ones; an optimization's never sees them (`keyedList`).
    const items = await COLUMNS.load(..._openKey(task));
    // `_meta` REFILLED from the list held, fetched or not: `refreshPickers`
    // clears it before calling the loaders, and `legalValues()` reads it to
    // decide whether a cell is a DROPDOWN or a text box.
    _fillMeta(COLUMNS.current());
    return items;
}

/** The roles the stage `name` plays, by the rule the columns came with
 *  (`template.stage_role_rule`): a list -- one role for a transport rung,
 *  every phase's for a SIESTA vibration's stage -- or `null` on a kind
 *  without roles.  The rule's names are keyed in any case, as every stage
 *  name compares (`identity.stage_key`, `stages.md` § 2). */
function rolesOf(name) {
    const rule = _roleRule();
    if (!rule) return null;
    const got = (rule.named && rule.named[String(name).toLowerCase()])
        || rule.otherwise;
    return got ? [].concat(got) : [name];
}

/** Does the stage `name` read the item `col`?  Every rung of a kind without
 *  roles does, and so does every rung of an item declaring none; else when
 *  the item names one of the rung's roles (`template.reads`). */
function readsHere(col, name) {
    const own = (_meta[col] && Array.isArray(_meta[col].stages))
        ? _meta[col].stages : [];
    const roles = rolesOf(name);
    return roles === null || !own.length || roles.some(r => own.includes(r));
}

/** Publish a vocabulary's items into `_meta` -- the ONE place a cell's
 *  widget question (`legalValues`) gets its answer from: the columns' and
 *  the run settings', each the setting's one record
 *  (`_shared.item_record`), and never the same setting -- a run setting is
 *  no column (`task-setup.md` § 5).  Asked by both loaders. */
function _fillMeta(items) {
    for (const it of (items || [])) {
        if (it && it.name) _meta[it.name] = it;
    }
}

/** The sweepable set — `execution` category only (`stages.md` § 6.8). */
async function loadSweepChoices(task) {
    /* A LABEL LOOKUP MUST NOT BE ABLE TO STRAND THE PAGE.
     *
     * This is an ENRICHMENT: it turns `mpi_np` into "MPI ranks (np)".  It
     * degrades: rows paint with their raw names and the card says the
     * labels are missing.  A surface that cannot get its nicety shows what it
     * has; only a surface that cannot get its SUBSTANCE may refuse. */
    const items = await SWEEP.load(..._openKey(task));
    _fillMeta(SWEEP.current());      // same reason as the columns above
    return items;
}

/* The LEGAL VALUES of a switch or a choice, from the catalogue meta --
 * null for a free-typed one.  The widget question is the SERVER'S, the one
 * control every form is drawn by (`_shared.control_for`, `form-schema.md`
 * § 4), read here as a cell draws it: a switch, required or optional, its
 * two values; a choice, the members this kind offers; anything else a text
 * box.  A value's look never picks the widget (user, 2026-08-20), which is
 * how use_gpu became a number box. */
function legalValues(name) {
    const m = _meta[name] || {};
    if (m.control === "checkbox" || m.control === "tri-select") {
        return [true, false];
    }
    if (m.control === "select" && Array.isArray(m.choices)) return m.choices;
    return null;
}

/* The value IN FORCE for a run setting -- what the Measure card's first
 * point is offered as: the calculation's card (the job request's
 * `execution`), else the catalogue default (§ 6.2b).  RAW value --
 * `defaultText` below is its DISPLAY sibling (rendered, with the unit);
 * conflating the two puts "300 Ry" into a point list. */
function valueInForce(name) {
    const card = (_request && _request.execution) || {};
    if (name in card) return card[name];
    const m = _meta[name] || {};
    if (m.default !== undefined && m.default !== null) return m.default;
    // NO VALUE IN FORCE: nothing is proposed -- the first point is typed
    // before the row exists (the add control's box; 2026-10-19).
    return undefined;
}

/** Fill a <select> with what is NOT already used. */
function fillPicker(sel, items, taken, empty, cards) {
    if (!sel) return;
    sel.textContent = "";
    const left = items.filter((i) => taken.indexOf(i.name) === -1);
    if (!left.length) {
        sel.appendChild(el("option", { value: "" }, wordsText(empty)));
        sel.disabled = true;
        return;
    }
    sel.disabled = false;
    sel.appendChild(el("option", { value: "" }, "choose a parameter\u2026"));
    /* THE RUNGS OF THIS CALCULATION THAT READ AN ITEM, by their names --
     * the catalogue's `stages` are roles across every kind, and each stage
     * here is matched by its role, as its cells are (`readsHere`). */
    const own = ((_task && _task.stages) || []).map((st) => st && st.name)
        .filter(Boolean);
    /* THE COLUMNS GROUPED BY THE CARD A PARAMETER FORM DRAWS EACH IN, in
     * the form's order (task-setup.md § 5): ``cards`` the columns answer's,
     * each item's record its `card`; a list given no cards (the benchmark
     * row's, the run's own asks among it) stays one list. */
    const groups = (cards || []).map((c) => ({ card: c.card,
        host: el("optgroup", { label: c.title }) }));
    const hostOf = (i) => {
        if (!cards) return sel;
        const g = groups.find((x) => x.card === i.card);
        if (!g) throw new Error("task-setup: " + i.name + " is drawn in "
                                + "card " + i.card + ", which the columns "
                                + "answer does not list");
        return g.host;
    };
    for (const i of left) {
        const d = defaultText(i.name);
        // ...by the one rule (`readsHere`), named only where the kind gives
        // its rungs roles: on a kind without them every rung reads, and
        // nothing is worth saying.
        const readers = (_roleRule() && Array.isArray(i.stages) && i.stages.length)
            ? own.filter((n) => readsHere(i.name, n)) : [];
        hostOf(i).appendChild(el("option", {
            value: i.name,
            title: helpText(i.name) || i.help || "",
        }, labelOf(i.name)
           + (d ? "  \u2014  now: " + d : "")
           + (readers.length ? "  \u00b7 read by " + readers.join(", ") : "")));
    }
    for (const g of groups) {
        if (g.host.children.length) sel.appendChild(g.host);
    }
}

let _pickersSeq = 0;

async function refreshPickers() {
    /* _meta is rebuilt from the lists' answers for the open description's
     * key (`_openKey`: on a hand-over, the hand-over's). */
    for (const k of Object.keys(_meta)) delete _meta[k];
    // A SEQUENCE, like the other in-flight guards here: a refresh that was
    // superseded while its answers were in flight paints nothing.
    const seq = ++_pickersSeq;
    try {
        const [cols, sweep] = await Promise.all([
            loadColumnChoices(), loadSweepChoices(),
            PRESETS.load(..._openKey())]);
        if (seq !== _pickersSeq) return;
        fillPicker($("ts-add-col"), cols,
                   Array.isArray(_task && _task.varies) ? _task.varies : [],
                   COLUMNS.failed || "every parameter is already a column",
                   (COLUMNS.answer() || {}).cards || []);
        // WHAT A BENCHMARK ROW MAY HOLD, by the door's homes.
        fillPicker($("ts-add-setting"),
                   sweep.filter((it) => (it.homes || []).includes("bench")),
                   Object.keys((_request && _request.bench) || {}),
                   SWEEP.failed || "every sweepable setting is already listed");
    } catch (_) { /* the pickers stay empty; nothing else breaks */ }
}

/** THE FOLDER'S OWN LINE in the state box -- what is loaded -- which a
 *  card's question gives way to once it is answered. */
function sayLoaded(task) {
    /* THE TASK'S GROUPS THAT CANNOT BE READ stand above the cards, in their
     * reader's words: nothing is prepared until what they name is done
     * (§ 9a.1, the page's messages). */
    const unread = (_fs.groups || {}).error || (_fs.ladder || {}).error;
    if (unread) {
        setState("refuse", "The task's groups cannot be read", unread);
        return;
    }
    const run  = (task && task.run) || {};
    const name = run.name || run.id || "(unnamed)";
    setState("loaded", `Loaded — ${name}`,
             `engine ${(task.engine && task.engine.name) || "?"}`
             + ` · ${(task.stages || []).length} stage(s)`);
}

/** Whether a record the folder answer serves is its reader's refusal,
 *  `{error}` in the reader's words, rather than the record. */
function readerRefused(record) {
    return !!record && typeof record.error === "string"
        && Object.keys(record).length === 1;
}

/** A FOLDER THE PAGE CANNOT DESCRIBE -- no answer for it, or a
 *  description its reader refuses: said in the state box, every card
 *  hidden, the editor emptied and Save held, so nothing of another folder
 *  stays on the page to be written here (`task-setup.md` § 2.1, § 6.2b). */
async function refuseFolder(title, why) {
    _mode = "refused"; _handover = null; _task = null; _request = null;
    hideDescriptionCards();
    setState("refuse", title, why);
    await setBuffers({ task: "", request: "" }, { fromDisk: true });
    refreshSave();
}


async function loadFolderAnswer(dir) {
    // THE ANSWER WHOLE: a failure is the caller's to say, in its words.
    return ask("/api/task-setup/folder?dir=" + encodeURIComponent(dir));
}

/** Rendered the way it will be written, unit and all. */
function renderValue(v, unit) {
    if (v === undefined || v === null) return "";
    const t = Array.isArray(v) ? v.join(", ") : String(v);
    return t + (unit ? " " + unit : "");
}

/** A setting as a person reads it -- its label, as every form names it
 *  (`task-setup.md` § 5): the catalogue's, else the run's own ask's (the
 *  sweepable door's `lane_asks`); its name only where neither has one.
 *  EVERY PLACE THE PAGE NAMES A SETTING asks here, so no line says a
 *  name the form beside it does not. */
function labelOf(name) {
    if (_meta[name] && _meta[name].label) return _meta[name].label;
    const lane = _laneAsks().find((a) => a.name === name);
    return (lane && lane.label) || name;
}

/** A value of ``name`` in the words a person reads it (`wordsOf`), by the
 *  setting's record the page holds. */
function valueWords(name, v) {
    return wordsOf(_meta[name], v);
}

/** A value in the words a person reads it, by the setting's record
 *  (`_shared.item_record`): a choice's words and a switch's *on* / *off*
 *  (``choice_labels``), as the stage cells show them (`task-setup.md`
 *  § 5.2), else the value with its unit. */
function wordsOf(m, v) {
    if (v === undefined || v === null) return "";
    const words = m && m.choice_labels && m.choice_labels[String(v)];
    return words !== undefined ? words : renderValue(v, m && m.unit);
}

/** What a stage that sets nothing will actually use: the template first. */
function defaultText(name) {
    const m = _meta[name];
    if (name in _fs.tmpl.values) return valueWords(name, _fs.tmpl.values[name]);
    if (!m) return "";
    return valueWords(name, m.default);
}

/** What an optional parameter's blank is, in its own words (`null_label`,
 *  *(no cap)*), else "" -- the catalogue's, as every form says it. */
function nullLabel(name) {
    const m = _meta[name];
    return (m && m.null_label) || "";
}

/** The parameter's own note, for a hover. */
function helpText(name) {
    const m = _meta[name];
    if (!m) return "";   // caller falls back to its own note
    const bits = [m.label && m.label !== name ? m.label : "", m.help || ""];
    /* When the template answers, BOTH numbers are worth reading: one is what
     * this job runs -- and whose it is, in the template's own words
     * (`template.md` § 6.6 obligation 2) -- the other this KIND's default
     * (the routes serve `default_of`, with `default_words`), and a person checking
     * a description before a week of compute wants to see that they differ. */
    if (name in _fs.tmpl.values) {
        const whose = _fs.tmpl.said[name];
        bits.push("This job (" + (_fs.tmpl.name || "template") + "): "
                  + valueWords(name, _fs.tmpl.values[name])
                  + (whose ? " \u2014 " + whose : ""));
    }
    // THIS KIND'S DEFAULT, said by where it comes from -- the server's
    // words (`default_words`, `form-schema.md` § 1.1).
    const d = valueWords(name, m.default);
    const from = m.default_words || "default";
    if (d) bits.push(from.charAt(0).toUpperCase() + from.slice(1) + ": " + d);
    // ...and the catalogue's name, here only, beside what it writes: what a
    // reader of task.json meets (`task-setup.md` § 5).
    if (m.engine_key) bits.push("Writes: " + m.engine_key
                                + " \u00b7 in " + _fs.names.task + ": " + name);
    return bits.filter(Boolean).join("\n\n");
}

/**
 * Fill a stage's row with ``values`` -- a tier's (a preset), or the
 * transmission window fitted to a finished grid (`engines/transport-reuse.md`)
 * -- ``what`` saying which.
 *
 * `task-setup.md` § 9: *"a preset knows several fields.  If some are not
 * columns yet it **adds them first** -- a preset that half-applied would be
 * worse than one that refused."*  So every field the values carry is
 * promoted before any value is written, and the whole thing lands or nothing
 * does.
 *
 * A preset's values are the tiers the calculation is offered
 * (`jobset.ladder.tiers_of`): a kind's own where it has them, else its
 * engine's, the same tiers the engine's shipped ladder is built from, so a
 * stage filled here and stage N of that ladder cannot drift (`tuning.md` § 4
 * is the authority for the numbers).
 */
function setRowValues(i, values, what) {
    if (!_task || !_task.stages || !_task.stages[i]) return;
    const v = variesOf(); if (!v) return;
    // ONLY WHAT THIS RUNG READS (plan § 5w K4, `template.stage_role_rule`):
    // a transport rung takes its role's values alone -- the description's
    // check would refuse another's.
    const read = {};
    for (const key of Object.keys(values)) {
        if (readsHere(key, _task.stages[i].name)) read[key] = values[key];
    }
    const added = [];
    for (const key of Object.keys(read)) {
        if (v.indexOf(key) === -1) { v.push(key); added.push(key); }
    }
    const ov = _task.stages[i].overrides || (_task.stages[i].overrides = {});
    Object.assign(ov, read);
    if (added.length) {
        setState(_mode === "handover" ? "handover" : "loaded",
                 "Applied " + what,
                 "Added " + added.map(labelOf).join(", ") + " as column"
                 + (added.length === 1 ? "" : "s") + ", because " + what
                 + " sets them.");
    }
    return commitEdit("Applying " + what + "\u2026");
}

/* ---------- the columns: which parameters vary ---------- */

/** `varies` is the column set; a stage's `overrides` fills the cells it
 *  chooses to (`stages.md` § 6.2). */
function variesOf() {
    if (!_task) return null;
    if (!Array.isArray(_task.varies)) _task.varies = [];
    return _task.varies;
}

/**
 * Add a column.
 *
 * `task-setup.md` § 9: it "seeds every stage with the current base value, so
 * promoting changes nothing on screen — a statement about STRUCTURE, never
 * about values".  Here that costs nothing to honour: an ABSENT override
 * already means "this stage uses the template's value" (`stages.md` § 6.2),
 * so adding the column and touching no cell IS seeding them all.
 */
function addColumn(name) {
    const v = variesOf(); if (!v) return;
    if (v.indexOf(name) !== -1) return;
    v.push(name);
    return commitEdit("Adding the column " + labelOf(name) + "\u2026");
}

/* Removing a column destroys values, so it is a TWO-CLICK act: the first says
 * what would be lost, the second does it (`task-setup.md` § 9 — "the page says
 * which value it kept, and says it BEFORE the click").  No browser dialog:
 * a `confirm()` blocks everything, including the page's own scripts. */

function removeColumn(name) {
    const v = variesOf(); if (!v) return;
    const stages = (_task && _task.stages) || [];
    // EVERY STAGE THAT STATES IT, each with its value -- what the second
    // click drops.
    const held = stages.filter((st) => st && st.overrides
                                       && name in st.overrides)
        .map((st) => st.name + " " + valueWords(name, st.overrides[name]));

    if (_fs.pendingDrop !== name) {
        _fs.pendingDrop = name;
        // EVERY STAGE'S VALUE GOES: this page edits task.json, not the
        // template, so it names each value for the person to set there, and
        // says so before the click rather than implying one survives.
        setState("refuse", "Remove the column " + labelOf(name) + "?",
                 (!held.length
                    ? "No stage overrides it, so nothing is lost. "
                    : "Every stage's value for it is dropped (" + held.join(", ")
                      + ") — this page edits " + _fs.names.task + ", not the template, so "
                      + "set it there if you want one kept. ")
                 + "Click × again to remove it.");
        renderStages(_task);
        return;
    }

    _fs.pendingDrop = "";
    v.splice(v.indexOf(name), 1);
    for (const st of stages) {
        if (st && st.overrides) delete st.overrides[name];
    }
    sayLoaded(_task);           // the question is answered
    return commitEdit("Removing the column " + labelOf(name) + "\u2026");
}

/* ---------- what a prep will write, per stage (§ 7.1) ---------- */
/*
 * SERVED, NEVER COMPOSED.  The names come from the door that asks the
 * producers.  A list built here would be a second account of the same
 * facts.
 */

let _planTimer = null;
let _planSeq = 0;
/* THE MEMORY EACH STAGE NEEDS, the memory door's answer
 * (`execution/job-request.md` § 3.1a), this folder's (`_fs.need`): asked in a
 * request of its own once the plan has painted, when the folder or a card's
 * ranks change -- the door reads every run of every stage, so it is not asked
 * on every edit, nor twice at once. */
function needKey(task) {
    // WHAT THE NEED FOLLOWS: the folder, and each card's ranks as edited --
    // compared, never read for a value.
    const req = _request || {};
    const own = {};
    for (const st of (task.stages || [])) {
        own[st.name] = (((req.stages || {})[st.name] || {}).execution || {})
            .mpi_np ?? null;
    }
    return JSON.stringify([_dir || null, (req.execution || {}).mpi_np, own]);
}

function paintNeed() {
    const note = $("ts-ask-mem-need");
    if (!note) return;
    const need = _fs.need;
    const most = need && need.largest;
    note.textContent = "";
    /* A CHECK THAT CANNOT RUN SAYS SO, never a blank (§ 6.2b, § 7.1). */
    if (need && need.error) {
        note.hidden = false;
        note.append(codeWords("the memory need could not be worked out: "
                              + need.error));
        tone(note, "error");
        note.setAttribute("data-attention", "");
        return;
    }
    tone(note, null);
    note.removeAttribute("data-attention");
    note.hidden = !most;
    if (most) note.append("memory need: ", codeWords(most.line));
}

/* A PLAN HIDDEN is a plan no need answer brings back: the one painted is
 * dropped, and an ask in flight with it. */
function dropPlan() {
    _fs.plan = null;
    _fs.needAsking = null;
    _fs.needSeq++;
}

async function refreshNeed(task) {
    const key = needKey(task);
    const fs = _fs;
    if ((fs.need && fs.need.key === key) || fs.needAsking === key) return;
    fs.needAsking = key;
    const seq = ++fs.needSeq;
    const answer = await ask("/api/task-setup/prep-plan", {
        method: "POST",
        body: { text: bufferText("task"), request_text: bufferText("request"),
                dest: _dir || null, need: true },
    });
    // ANOTHER FOLDER SINCE, or a newer ask: this answer is not shown.
    if (fs !== _fs || seq !== fs.needSeq) return;
    fs.needAsking = null;
    if (!answer.ok) {
        // ...SAID, and asked again at the next change: no key is held.
        fs.need = { key: null, stages: {}, largest: null,
                    error: answer.error };
        paintNeed();
        return;
    }
    const body = answer.body;
    const stages = {};
    for (const row of body.stages || []) stages[row.stage] = row.need;
    fs.need = { key: key, stages: stages, largest: body.largest_need,
                error: null };
    if (fs.plan) paintPlan($("ts-plan"), $("ts-plan-list"), fs.plan);
    paintNeed();
}

function schedulePlan(task) {
    if (_planTimer) clearTimeout(_planTimer);
    const snapshot = task;
    _planTimer = setTimeout(() => refreshPlan(snapshot), 300);
}

async function refreshPlan(task) {
    const box = $("ts-plan");
    const host = $("ts-plan-list");
    if (!box || !host) return;
    if (!judgedAsEdited() || !task || !(task.stages || []).length) {
        box.hidden = true;
        hideWritten();
        _fs.need = null;
        _fs.edited = null;
        dropPlan();
        paintNeed();
        paintEdited();
        return;
    }
    const seq = ++_planSeq;
    const answer = await ask("/api/task-setup/prep-plan", {
        method: "POST",
        // THE EDITOR'S TEXTS, as Save sends them, each read by the reader
        // Save reads it with (§ 2.3) -- AND THE FOLDER: a stage that has
        // files keeps its number, so the names the plan shows are read
        // where prep reads them.
        body: { text: bufferText("task"), request_text: bufferText("request"),
                dest: _dir || null },
    });
    if (seq !== _planSeq) return;
    /* A DESCRIPTION MID-EDIT IS OFTEN UNREADABLE, and that is ordinary --
     * the list hides rather than showing a stale plan for a document that
     * no longer says what it did.  The cards above are the substance. */
    if (!answer.ok) {
        hideWritten();
        dropPlan();
        // ...SAID, never a list left out (`ui-contract.md` § 12): a
        // description mid-edit often does not read, and the reason is the
        // reader's.
        box.hidden = false;
        host.replaceChildren(el("li", { class: "ts-planrow" },
            codeWords("What prep would write cannot be worked out: "
                      + answer.error)));
        // ...AND IN *BEFORE PREP*, with each name the rule refuses (§ 2.3);
        // a row that has run, and the row below it, keep what the last
        // answer said of them (§ 5).
        _fs.edited = { error: answer.error, status: answer.status,
                       names: (answer.body && answer.body.names) || {},
                       groups: (((_fs.edited || {}).groups) || [])
                           .filter((row, j, rows) => row.launched
                                   || (j > 0 && rows[j - 1].launched)) };
        paintEdited();
        return;
    }
    const body = answer.body;
    _fs.plan = body;
    _fs.edited = body;
    paintEdited();
    paintPlan(box, host, body);
    paintWritten(body);
    paintNeed();
    refreshNeed(task);
}


/** THE RECORDS AS EDITED, JUDGED (§ 2.3): the edited answer (`_fs.edited`)
 *  drawn where it belongs -- each name the rule refuses under its cell,
 *  each group cell, both IN PLACE so the control in use keeps its focus --
 *  and *Before Prep*.  Asked whenever the answer lands. */
function paintEdited() {
    const said = _fs.edited || {};
    const names = said.names || {};
    const stages = (_task && Array.isArray(_task.stages)) ? _task.stages : [];
    stages.forEach((st, i) => {
        const input = $(_rowId(i, "name"));
        const note = $(_rowId(i, "name-note"));
        // BY THE NAME AS ENTERED, so an answer about another row never
        // marks this one.
        const why = input ? names[input.value.trim()] : null;
        if (input) input.setAttribute("aria-invalid", why ? "true" : "false");
        if (note) {
            note.replaceChildren(why ? codeWords(why) : "");
            note.hidden = !why;
            tone(note, why ? "error" : null);
        }
        const group = $(_rowId(i, "group"));
        if (group) paintGroup(group.parentNode, stages, i);
        const continues = $(_rowId(i, "continues"));
        if (continues) paintContinues(continues, stages, i);
    });
    paintTodo();
}

//: WHY PREVIEW AND PREP WAIT, while the page holds edits (§ 2.3, § 7a) --
//: one sentence, said by the save bar, *Before Prep* and the two buttons.
const SAVE_FIRST = "Edited \u2014 not saved: Prep reads the files on disk. "
    + "Save first.";
//: ...AND WHILE NO MACHINE IS CHOSEN (§ 6.4).
const MACHINE_FIRST = "Pick a machine first \u2014 the card \u201cWhich "
    + "machine is this for\u201d.";
/** THE PREP CARD'S NOTE while the page holds edits (§ 2.3): the saved
 *  files' groups -- a hand-over has none saved yet. */
function savedNote() {
    return _mode === "handover"
        ? "Nothing is saved yet \u2014 Save, then Prep."
        : "These are the saved files' groups; this page holds edits that "
          + "are not saved \u2014 Save, then Prep.";
}

//: A LINE COMPOSED FROM THE SAVED FILES, held while they differ (§ 2.3).
const HELD = "(held \u2014 composed from the saved files, which do not hold "
    + "this page's edits: Save first)";

/** LINES COMPOSED FROM THE SAVED FILES (§ 2.3): ``text`` put in ``pre`` --
 *  a new block when none is given, ``null`` while it is asked for -- shown
 *  while the page holds no edit, held while it does (`paintSaved`). */
function filesLines(text, pre) {
    const block = pre || el("pre", { class: "ts-cmd ts-cmd-files" });
    block._lines = text;
    if (text === null) block.setAttribute("data-state", "loading");
    else block.removeAttribute("data-state");
    block.textContent = _edited ? HELD : text === null ? "\u2026" : text;
    // A HELD LINE IS A SENTENCE, wrapped to be read, never a command's width.
    if (_edited) block.dataset.held = "";
    else delete block.dataset.held;
    return block;
}

/** WHAT IS DRAWN FROM THE SAVED FILES, said again IN PLACE when the page
 *  turns edited or not (§ 2.3; `_setDirty`): the Prep card's note, every
 *  line composed from them, the Prep head, Preview and Prep, and *Before
 *  Prep* -- the controls in use keep their focus, and an answer a preview
 *  left stays. */
function paintSaved() {
    const note = $("ts-prep-saved-note");
    if (note) {
        note.hidden = !_edited;
        note.textContent = savedNote();
    }
    for (const pre of document.querySelectorAll("pre.ts-cmd-files"))
        filesLines(pre._lines === undefined ? null : pre._lines, pre);
    paintHeads();
    _syncPrepButtons();
    paintTodo();
}

/** *BEFORE PREP* (§ 2.3): what stands between the records as they are now
 *  and a Prep, a line each -- drawn from the page's state each time, never
 *  from the last thing that happened, so a line goes the moment its cause
 *  does; the preflight's findings through the one renderer
 *  (`lib/validation-findings.js`).  Hidden with nothing to say. */
function paintTodo() {
    const box = $("ts-todo");
    const list = $("ts-todo-list");
    const panel = $("ts-todo-findings");
    if (!box || !list || !panel) return;
    const here = judgedAsEdited();
    const said = (here && _fs.edited) || {};
    const lines = [];
    const names = Object.values(said.names || {});
    for (const why of names) lines.push(["error", why]);
    // WHAT THE READERS REFUSE -- Save reads with the same readers -- unless
    // a name above already says it; a check that could not be made is said
    // as that, never as a refusal.
    if (said.error && !names.some((why) => said.error.indexOf(why) !== -1))
        lines.push(["error", (said.status === 400
                              ? "Save refuses the records: "
                              : "Could not check the records: ")
                             + said.error]);
    if (said.refusal)
        lines.push(["error", "Save refuses the records: " + said.refusal]);
    // WHAT THE RECORDS MEAN FOR WHAT HAS RUN (§ 8): said, never refused.
    for (const words of said.ran || []) lines.push(["warn", words]);
    for (const row of said.stages || [])
        if (row.launch) lines.push(["warn", row.launch]);
    if (here && !_machine) lines.push(["warn", MACHINE_FIRST]);
    if (here && _edited)
        lines.push([null, SAVE_FIRST]);
    list.replaceChildren(...lines.map(([kind, words]) => {
        const li = el("li", { class: "ts-todo-line ts-keeps-lines" },
                      codeWords(words));
        tone(li, kind);
        return li;
    }));
    clearFindings({ panel });
    const findings = Array.isArray(said.findings) ? said.findings : [];
    if (findings.length) renderFindings(findings, { panel });
    box.hidden = !lines.length && !findings.length;
}


/* ---------------------------------------------------------------- *
 *  WHAT A PREP WILL WRITE -- molbuilder's own files, by name.
 *
 *  The names arrive composed (`runfiles.compose`, one per catalogued
 *  role with this rung's token) and this only lays them out.  Nothing
 *  here builds a filename.
 * ---------------------------------------------------------------- */

function hideWritten() {
    const card = $("ts-written-card");
    if (card) card.hidden = true;
}

function fileRow(f) {
    /* A file written only sometimes says when (`only`), and one that lands
     * outside its group's folder says where (`where`) -- the catalogue's
     * own words, what they keep in backticks shown as code. */
    return el("li", {},
        el("span", { class: "ts-file-name" }, f.name),
        el("span", { class: "ts-file-what" }, codeWords(f.what),
           f.where ? " \u00b7 " + f.where : null,
           f.only ? " (only: " : null, f.only ? codeWords(f.only) : null,
           f.only ? ")" : null));
}

/** One group of the card, A FOLD (`task-setup.md` § 7.2): its head the
 *  group's name, where it lands and how many files, so the card reads as
 *  its organization first and one group at a time as its files. */
function writtenGroup(head, where, files) {
    return _keptOpen(head, el("details", { class: "fold ts-written-group" },
        el("summary", {},
           el("h3", { class: "ts-reports-head" }, head),
           el("span", { class: "fold-sum" },
              where + " \u00b7 " + _count(files.length, "file"))),
        el("ul", { class: "ts-files" }, ...files.map(fileRow))));
}

/** A FILE GROUP OPENED STAYS OPEN while the folder does: the card is drawn
 *  again on every edit and every read of the folder (§ 9a.1). */
function _keptOpen(key, group) {
    group.open = _fs.writtenOpen.has(key);
    group.addEventListener("toggle", () => {
        if (group.open) _fs.writtenOpen.add(key);
        else _fs.writtenOpen.delete(key);
    });
    return group;
}

/** `n` and its noun, singular or plural. */
function _count(n, noun) {
    return n + " " + noun + (n === 1 ? "" : "s");
}

function paintWritten(body) {
    const card = $("ts-written-card");
    const host = $("ts-written");
    if (!card || !host) return;
    host.textContent = "";
    const stages = body.stages || [];
    const bundle = body.bundle || [];
    if (!stages.length && !bundle.length) { card.hidden = true; return; }
    card.hidden = false;
    const n = bundle.length + (body.once || []).length
        + stages.reduce((sum, row) => sum + (row.files || []).length, 0);
    _sum("ts-written-card", _count(n, "file") + " molbuilder names");
    /* THE RUN'S OWN RECORDS FIRST: they are written once, and reading them
     * is how a person checks the ladder before spending a queue slot. */
    if (bundle.length) {
        host.appendChild(writtenGroup("For the whole run",
            "in the folder itself", bundle));
    }
    /* THEN WHAT THE CALCULATION WRITES ONCE.  These carry no stage token
     * and that is what the group says: one file for the run, not one per
     * rung (`job-contracts.md` § 2.3). */
    if ((body.once || []).length) {
        host.appendChild(writtenGroup("Once, for the calculation",
            "in the folder itself", body.once));
    }
    /* Then each rung, with the directory it lands in -- the answer's
     * (`naming.stage_home`), never composed here. */
    for (const row of stages) {
        host.appendChild(writtenGroup(
            row.stage, row.dir + "/", row.files || []));
    }
    /* AND WHICH RESTART-FILE LIST THIS CALCULATION FOLLOWS -- its own copy,
     * or molbuilder's for its engine, and where a custom copy goes
     * (job-contracts.md § 4.2a, task-setup.md § 7.2).  The server's answer
     * (`warm`, the one door's), shown as it is. */
    if (body.warm) host.appendChild(warmGroup(body.warm));
}

function warmGroup(w) {
    const kids = [
        el("p", { class: "ts-warm-path" }, el("code", {}, w.path)),
    ];
    if (!w.own && w.copy_to) {
        kids.push(el("p", { class: "ts-warm-howto" },
            "To change what this calculation copies between runs, copy it "
            + "to ", el("code", {}, w.copy_to), " and edit it: that copy is "
            + "read instead, for this calculation alone, and the file says "
            + "what each key does."));
    }
    const head = "Restart files copied between runs";
    return _keptOpen(head, el("details", { class: "fold ts-written-group" },
        el("summary", {},
           el("h3", { class: "ts-reports-head" }, head),
           el("span", { class: "fold-sum" },
              w.own ? "this calculation's own list"
                    : "molbuilder's list for this engine")),
        ...kids));
}

function askLine(a, chosen) {
    const bits = [];
    // THE CHOSEN SHAPE FIRST -- the one-point axes (`generator.md` § 4.3a),
    // which is what a person wants to check before spending a queue slot.
    for (const k of Object.keys(chosen || {})) {
        bits.push(labelOf(k) + " " + valueWords(k, chosen[k]));
    }
    if (a.domain) bits.push(a.domain);
    if (a.time) bits.push(a.time);
    if (a.mem) bits.push(a.mem);
    // NOTHING STATED IS A REAL ANSWER, and naming it is the point: a blank
    // line would read as "no idea" rather than "not yet decided".  Which
    // value prep refuses the run without is the row's own (`launch`, § 7.1).
    return bits.length ? bits.join(" \u00b7 ") : "nothing stated";
}

function paintPlan(box, host, body) {
    host.textContent = "";
    box.hidden = false;
    for (const row of body.stages || []) {
        host.appendChild(el("li", { class: "ts-planrow" },
            el("span", { class: "ts-plan-stage" }, row.stage),
            el("code", { class: "ts-plan-dir" }, row.dir + "/"),
            el("span", { class: "ts-plan-ask" },
               askLine(row.ask, row.chosen)),
            // A LAUNCH VALUE ITS RUN NEEDS AND NO CARD STATES, in prep's
            // words (`placement.launch_refusal`, § 7.1).
            ...(row.launch
                ? [el("span", { class: "ts-plan-need ts-keeps-lines" },
                      codeWords(row.launch))]
                : []),
            // WHAT A RUN OF IT NEEDED, the memory door's line -- or that
            // nothing has measured it (`job-request.md` § 3.1a).
            ...((_fs.need && _fs.need.stages[row.stage])
                ? [el("span", { class: "ts-plan-need" }, "memory need: ",
                      codeWords(_fs.need.stages[row.stage].line))]
                : [])));
    }
    if (body.bench) {
        const axes = Object.keys(body.bench.axes || {})
            .map((k) => labelOf(k) + " "
                 + (body.bench.axes[k] || []).map((v) => valueWords(k, v))
                       .join(", "))
            .join(" \u00d7 ");
        // WHERE IT LANDS IS ASKED FOR, NOT SPELLED HERE: `prep-plan` sends
        // the rungs, each directory from `paths.bench_container` -- the one
        // spelling of that rule, and the same one prep lays the record with.
        //
        // ONE ROW PER RUNG, because `prep bench` takes a stage: each row is a
        // command someone runs, and the row says which rung it is for.
        for (const rung of (body.bench.rungs || [])) {
            host.appendChild(el("li", { class: "ts-planrow ts-planrow--bench" },
                el("span", { class: "ts-plan-stage" }, "bench \u00b7 " + rung.stage),
                el("code", { class: "ts-plan-dir" }, rung.dir + "/"),
                el("span", { class: "ts-plan-ask" },
                   axes + " \u00b7 " + askLine(body.bench.allocation))));
        }
    }
}


/** The exact commands, per stage, in order.
 *
 * `task-setup.md` § 1: this page "turns that into a description on disk and
 * **hands you the command to run it somewhere else**".  Half the tab's purpose,
 * and it has to be EXACT rather than a generic snippet — every verb is given
 * the stage's name (`stages.md` § 6.5).  What a stage continues from is the
 * prep's own answer, the stage before it by default (`job-system.md` § 5.4,
 * plan W37), shown once prep has run.
 */
function renderNext(task) {
    const card = $("ts-groups-card");
    const host = $("ts-groups");
    const prepCard = $("ts-prep-card");
    const prepHost = $("ts-prep");
    if (!card || !host || !prepCard || !prepHost) return;
    host.textContent = "";
    prepHost.textContent = "";
    // The prep widgets are rebuilt with the card, so the list of them is
    // emptied with the card too -- otherwise it accretes one page's worth
    // per folder opened, and `_syncPrepButtons` walks buttons nobody can
    // see.  Owned here because this is the one place they are created.
    _PREP_WIDGETS.length = 0;
    const ladder = (task && task.stages) || [];
    const rungs = [];
    ladder.forEach((st, full) => {
        if (st) rungs.push({ st: st, full: full });
    });
    if (!rungs.length) { card.hidden = true; prepCard.hidden = true; return; }

    /* A STAGE IS SOMETHING TO MEASURE OR SOMETHING TO RUN, and which is a
     * decision only the user has (`task-setup.md` § 11).  The bench axes
     * are declared once for the calculation, so ANY stage can be measured;
     * which is worth measuring is a judgement, and the page hints rather
     * than choosing. */
    const bench = (_request && _request.bench) || {};
    const benchKeys = Object.keys(bench);
    // VARYING AND DECLARED ARE DIFFERENT THINGS: a one-point axis fixes
    // its value (`generator.md` § 4.3a), and only a longer one varies.
    const benchVarying = benchKeys.filter(
        (k) => ((bench[k] || []).length || 0) > 1);

    /* THE TASK'S PREP, ONE FOR THE LADDER (`job-system.md`, *The task*):
     * the groups, where each stands, the ones to pick -- the same question
     * `prep task` asks at the terminal -- in its own card, after the tabs
     * whose values it prepares (`task-setup.md` § 11). */
    prepHost.appendChild(taskPrepCard(task));
    /* ONE TAB PER GROUP (§ 11; user 2026-09-01: "we can make the stage axis
     * as a tab to organize the cards for prep bench and run so the whole
     * page won't extend too long"): a group is one job, so its run card,
     * its lines and its members' benchmarks are one tab -- the description
     * as edited, its numbers the Stages card's. */
    const groups = [];
    for (const e of rungs) {
        const g = groupOf(e.st.name);
        if (!groups.length || groups[groups.length - 1].number !== g) {
            groups.push({ number: g, members: [] });
        }
        groups[groups.length - 1].members.push(e.st.name || "");
    }
    const nav = el("nav", { class: "ts-steptabs", role: "tablist",
                            "aria-label": "groups to prepare" });
    const panels = el("div", { class: "ts-steppanels" });
    host.appendChild(nav);
    host.appendChild(panels);
    // THE CHOICE SURVIVES A REPAINT.  Every edit re-renders this card, and
    // snapping back to the first group would lose the tab a person was
    // reading each time they typed.
    if (!(_fs.stepTab === "every" && _request)
            && !groups.some((g) => g.number === _fs.stepTab)) {
        _fs.stepTab = groups[0].number;
    }
    const launched = {};
    for (const r of ((_fs.ladder || {}).stages || [])) {
        launched[r.stage] = r.state === "launched";
    }

    groups.forEach((g, i) => {
        const active = g.number === _fs.stepTab;
        const tab = el("button", {
            type: "button", class: "ts-steptab", role: "tab",
            id: "ts-steptab-" + i, "aria-controls": "ts-steppanel-" + i,
            "data-tab": String(g.number),
            "aria-selected": active ? "true" : "false" },
            "group " + g.number + " \u00b7 " + g.members.join(", "));
        nav.appendChild(tab);

        const block = el("div", {
            class: "ts-next-step", id: "ts-steppanel-" + i });
        block.hidden = !active;

        /* MEASURE first, PER MEMBER: a benchmark measures one stage, never
         * a group.  The order is shown because it is load-bearing -- but the
         * middle step is a PERSON: `summarize` reports, and what the run
         * uses is what you then write in the card below
         * (`architecture.md` § 5.2).
         *
         * OFFERED WITH NO AXES TOO: its Prep is refused, naming what to
         * state (`generator.md` § 4.3a), as `prep bench` is at the terminal
         * -- the two doors are one prep (`job-system.md` § 5.0).
         * And offered only where that prep takes it: the entry's own
         * refusal (a transport calculation, an engine the bench lane does
         * not speak) comes with the folder, and hides the block. */
        if (!_fs.benchRefusal) {
            block.appendChild(el("p", { class: "hint" },
                "Measure a stage \u2014 "
                + (benchVarying.length
                    ? "varying " + benchVarying.map(labelOf).join(", ") + ". "
                    : "what it tries is stated in What to measure: the "
                      + "ranks, the cores per rank and, on the GPU, the GPU "
                      + "counts. ")
                + "Measure where the expensive stage's shape is cheapest; "
                + "summarize reports a verdict you type into the card "
                + "below."));
            for (const name of g.members) {
                block.appendChild(el("h4", { class: "ts-reports-head" },
                                     "measure " + name));
                block.appendChild(commandsFor("bench", { stages: [name] }));
                block.appendChild(prepButton("bench", [name]));
            }
        }

        /* WHAT THIS JOB WILL USE, IMMEDIATELY ABOVE THE COMMAND THAT USES
         * IT (user, 2026-09-02: "that selection panel card should be next to
         * the prep for run button such that it's obvious that this is
         * designed for the run").  One value each, written into the
         * members' cards in the job request -- never its `bench`. */
        /* A GROUP COPIED IN from the finished calculation this one reuses
         * says where each of its members' runs came from, each by its
         * folder (`.copied-from`, the ladder's answer; § 3) -- launched,
         * its card is what it is launched again with. */
        const copies = g.members.flatMap(copiesOf);
        if (copies.length) {
            /* THE RUN'S FOLDER, sent whole, shown from the projects folder
             * as the sidebar names it (`web/results.md` § 0.3). */
            const proj = window.molbuilder && window.molbuilder.projects;
            const shown = (d) => (proj && typeof proj.relativeToProjects
                                  === "function"
                                  && proj.relativeToProjects(d)) || d;
            block.appendChild(el("p", { class: "hint" },
                copies.map((c) => shown(c.dir) + " " + wordsText(c.said))
                    .join("; ") + "."));
        }
        block.appendChild(runCard(task, g.members));

        block.appendChild(el("p", { class: "hint" },
            "Run it \u2014 prepared by Prep the task below, once saved; "
            + "--np / --cpus-per-task / --time on the command line override "
            + "the card."));
        /* CONTINUE FROM (`job-system.md` § 5.4): for a group of one stage
         * that continues from another stage -- its launch's choice.  The
         * folder's answer, the one the verb acts on. */
        const chooser = g.members.length === 1 ? g.members[0] : null;
        const cf = chooser ? _fs.continueFrom[chooser] : null;
        if (cf) block.appendChild(continueFromChoice(task, chooser, cf));
        // THE LINES THE TERMINAL WOULD PRINT, from its own composer
        // (`jobset/commands.stage_lines`, W55 B4): the group's prep and its
        // one launch, and each member launched before, again alone (D4).
        block.appendChild(commandsFor("task", { groups: [g.number] }));
        for (const name of g.members.filter((n) => launched[n])) {
            block.appendChild(el("p", { class: "hint" },
                name + " launched again alone:"));
            block.appendChild(commandsFor("task", { stages: [name] }));
        }
        panels.appendChild(block);
    });
    /* EVERY STAGE -- the calculation's own run card, the last tab, beside
     * the task's Prep (`task-setup.md` § 6.2b): what every rung that reads
     * an item runs at unless its own card says otherwise, and what a
     * benchmark's trials take. */
    if (_request) {
        const every = groups.length;
        const tab = el("button", {
            type: "button", class: "ts-steptab", role: "tab",
            id: "ts-steptab-" + every,
            "aria-controls": "ts-steppanel-" + every,
            "data-tab": "every",
            "aria-selected": _fs.stepTab === "every" ? "true" : "false" },
            "every stage");
        nav.appendChild(tab);
        const block = el("div", { class: "ts-next-step",
                                  id: "ts-steppanel-" + every });
        block.hidden = _fs.stepTab !== "every";
        block.appendChild(runCard(task, rungs.map((e) => e.st.name || ""),
                                  true));
        panels.appendChild(block);
    }
    // THE ONE TAB STRIP (`lib/tab-strip.js`, ui-contract.md § 4.1): it shows
    // the group's panel; the page keeps which group is chosen, so a repaint
    // stays on it.
    window.molbuilder.tabStrip.mount(nav, { onChange: (name) => {
        _fs.stepTab = name === "every" ? name : Number(name);
    } });

    card.hidden = false;
    prepCard.hidden = false;
}

/** The task's Prep (`job-system.md`, *The task*; `task-setup.md` § 11):
 *  every group with its stages, as the folder's answer gives them -- not
 *  prepared; prepared and never launched, then prepared again whole;
 *  launched; a group not preparable yet, what it waits for -- each
 *  stage's ready-door words beside it.  Every group `prep task` offers --
 *  one that needs a prep and may be prepared now (`ready.prep_offer`) --
 *  is ticked when the folder opens; under them the command for the pick
 *  and the Preview / Prep that do what it does.  Each ticked group is one
 *  job. */
function taskPrepCard(task) {
    const wrap = el("div", { class: "ts-task-prep" });
    const gs = _fs.groups || {};
    const lad = _fs.ladder || {};
    const err = gs.error || lad.error;
    if (err) {
        const p = el("p", { class: "hint", "data-attention": "" },
                     "The task's groups cannot be read: ", codeWords(err));
        tone(p, "error");
        wrap.appendChild(p);
        return wrap;
    }
    // THE SAVED FILES' GROUPS, said so while the page holds edits (§ 2.3;
    // `paintSaved`).
    const note = el("p", { class: "hint", id: "ts-prep-saved-note",
                           hidden: !_edited }, savedNote());
    tone(note, "warn");
    wrap.appendChild(note);
    const groups = gs.groups || [];
    const said = {};
    for (const r of (lad.stages || [])) said[r.stage] = r;
    /* PICKABLE: a group that can be prepared, as the folder's answer says
     * -- a launched one among them, for a change of its job request
     * (`job-request.md` § 5). */
    const pickable = (g) => g.preparable;
    /* TICKED WHEN THE FOLDER OPENS: the groups `prep task` offers -- every
     * one that needs a prep and may be prepared now, a prepared one whose
     * members changed among them (`ready.prep_offer`). */
    if (_fs.prepPick === null) _fs.prepPick = (lad.offer || []).slice();
    _fs.prepPick = _fs.prepPick.filter(
        (n) => groups.some((g) => g.number === n && pickable(g)));
    wrap.appendChild(el("p", { class: "hint" },
        "Pick the groups to prepare \u2014 each group is one job. A group "
        + "already prepared is written again only when something differs; "
        + "a launched group keeps its runs."));
    // THE PLAN LIST'S OWN ROWS (`ts-planlist`), a box column added.
    const list = el("ul", { class: "ts-planlist" });
    for (const g of groups) {
        const box = el("input", { type: "checkbox",
                                  "aria-label": "prepare group " + g.number });
        box.checked = _fs.prepPick.indexOf(g.number) !== -1;
        box.disabled = !pickable(g);
        box.addEventListener("change", () => {
            const at = _fs.prepPick.indexOf(g.number);
            if (box.checked && at === -1) _fs.prepPick.push(g.number);
            if (!box.checked && at !== -1) _fs.prepPick.splice(at, 1);
            renderNext(_task || task);
        });
        // WHERE IT STANDS, in the group answer's words (`said`).
        const state = g.said;
        // A BOX NOT OFFERED SAYS WHY, in the group answer's words.
        const why = (box.disabled && g.why)
            ? el("small", { class: "ts-row-note" }, codeWords(g.why)) : null;
        const members = el("ul", { class: "ts-planlist" });
        for (const st of g.members) {
            const r = said[st] || {};
            const detail = el("span", { class: "ts-plan-detail" },
                codeWords([r.detail, r.scratch].filter(Boolean)
                          .join(" \u00b7 ")));
            if (r.why) detail.title = r.why;
            members.appendChild(el("li", {},
                el("span", { class: "ts-planrow" },
                   el("span", { class: "ts-plan-stage" }, st),
                   // THE ONE STATE CHIP (`lib/state-chip.js`).
                   window.molbuilder.stateChip(r.state || "described"),
                   detail)));
        }
        list.appendChild(el("li", {},
            el("label", { class: "ts-planrow ts-planrow--pick" }, box,
               el("span", { class: "ts-plan-stage" }, "group " + g.number),
               el("span", { class: "ts-plan-detail" }, state), why),
            members));
    }
    wrap.appendChild(list);
    const next = nextSteps();
    if (next) wrap.appendChild(next);
    // IN THE DESCRIPTION'S ORDER, as prep prepares them.
    const picks = groups.map((g) => g.number)
        .filter((n) => _fs.prepPick.indexOf(n) !== -1);
    if (!picks.length) {
        // EVERY ONE PREPARED AS DESCRIBED is the ordinary state after a
        // prep: the next step is the launch, and preparing again a choice.
        const ready = groups.filter(pickable);
        wrap.appendChild(el("p", { class: "hint" },
            // NO GROUPS IN THE ANSWER: no description saved yet.
            !groups.length
                ? "Nothing to prepare yet \u2014 Save writes the description "
                  + "and its job request; its groups are offered here then."
                : !ready.length
                ? "No group to prepare \u2014 each is launched, or waits "
                  + "for what it says."
                // NONE OFFERED: none needs a prep, by the one answer `prep
                // task` offers by (`ready.prep_offer`) -- a member not
                // prepared, its run gone, or changed since and never
                // launched.
                : !(lad.offer || []).length
                ? "Every group is prepared \u2014 what is next is above, "
                  + "launched at the terminal; pick a group to prepare it "
                  + "again after a change."
                : "Pick a group to prepare."));
        /* THE LAST ANSWER STAYS until a new preview replaces it. */
        const kept = _fs.answers.task;
        if (kept) {
            const host = el("div", { class: "ts-prep" });
            const say = el("div", { class: "ts-prep-say ts-keeps-lines" });
            host.appendChild(say);
            _showPrepAnswers(host, say, kept);
            wrap.appendChild(host);
        }
        return wrap;
    }
    /* THE LINES THE PREP BOX'S PREP RUNS: its prep always -- a group
     * prepared and never launched, ticked, is prepared again. */
    wrap.appendChild(commandsFor("task", { groups: picks, prep: true }));
    wrap.appendChild(prepButton("task", picks));
    return wrap;
}

/** Whether ``stage`` is a rung an extension fixes -- one that runs once,
 *  the finished calculation's (§ 3; the folder answer's `extension`). */
function fixedByExtension(stage) {
    const ext = _fs.extension;
    return !!(ext && Array.isArray(ext.fixed)
              && ext.fixed.indexOf(stage) !== -1);
}

/** What an extension says of ``control`` -- a rung, the bias list, the
 *  treatment, the window, the shared values: the one door's sentence
 *  (`Extension.says`), drawn as it is, or null. */
function extensionSays(control) {
    const says = (_fs.extension && _fs.extension.says) || {};
    return says[control] || null;
}

/** What an extension's rung row says -- one it keeps, *fixed by <name>*
 *  (its sentence the title); one it offers, what a change there re-runs --
 *  or null. */
function extensionNote(stage) {
    if (!extensionSays(stage)) return null;
    return fixedByExtension(stage)
        ? el("small", { class: "ts-row-note", title: extensionSays(stage) },
             extensionSays("fixed"))
        : el("small", { class: "ts-row-note" }, extensionSays(stage));
}

/** Each run of ``stage`` copied in from the finished calculation this one
 *  reuses, ``{dir, copied_from, said}`` (`.copied-from`, the ladder's
 *  answer, ``said`` its words) -- none for a stage whose runs are all made
 *  here. */
function copiesOf(stage) {
    const r = ((_fs.ladder || {}).stages || []).find((x) => x.stage === stage);
    return (r && r.copied) || [];
}

/** EACH GROUP'S NEXT STEP (§ 11), as `jobset status` prints it under
 *  *each group, and what is next* -- the folder's answer (`steps`), so the
 *  card says it whatever the page last did: a Save, a reload, a reopened
 *  folder.  The next one carries the lines that move it -- but a group not
 *  prepared, whose line is its prep: that is the pick's below, composed
 *  with the machine chosen (`/api/task-setup/commands`). */
function nextSteps() {
    const steps = _fs.steps || [];
    if (!steps.length) return null;
    const list = el("ul", { class: "ts-planlist" });
    for (const s of steps) {
        const li = el("li", {}, el("span", { class: "ts-planrow" },
            el("span", { class: "ts-plan-stage" }, "group " + s.group),
            el("span", { class: "ts-plan-detail" },
               s.stages.join(", ") + " \u2014 ", codeWords(s.words),
               s.next ? " \u2014 next" : null)));
        if (s.next && s.lines.length && s.state !== "not prepared")
            li.appendChild(filesLines(s.lines.join("\n")));
        list.appendChild(li);
    }
    return el("div", {},
              el("p", { class: "hint" }, "Each group, and what is next:"),
              list);
}

/** The Continue-from choice for one stage (§ 11): a select over the
 *  default, each launched run of the stage it continues from with what it
 *  was, and the structure (`--cold`) -- and under it what the choice
 *  means, the launch's own line for it, or why its launch refuses it for
 *  now. */
function continueFromChoice(task, name, cf) {
    const wrap = el("div", { class: "ts-continue-from" });
    /* WHAT IT CONTINUES FROM COULD NOT BE READ: said in the reader's words,
     * never left out (§ 11; the folder answer's per-stage ``{error}``). */
    if (cf.error) {
        const said = el("p", { class: "hint ts-continue-note" },
                        codeWords("What " + name + " continues from could "
                                  + "not be read: " + cf.error));
        tone(said, "error");
        said.setAttribute("data-attention", "");
        wrap.appendChild(said);
        return wrap;
    }
    const sel = el("select", { "aria-label": "continue " + name + " from" });
    const add = (value, text) => sel.appendChild(el("option", { value }, text));
    // WHAT IT CONTINUES FROM BY DEFAULT, in the server's words: the
    // stage it continues from, or, once it has run, its own latest run.
    add("", wordsText(cf.by_default));
    for (const r of (cf.runs || [])) {
        add(r.source, r.source + " — " + wordsText(r.what));
    }
    add("--cold", wordsText(cf.cold.said) + " (--cold)");
    // A CHOICE THE FOLDER NO LONGER OFFERS shows the default, and is never
    // sent (`continueBody`).
    sel.value = _fs.continueChoice[name] || "";
    if (sel.selectedIndex < 0) sel.value = "";
    sel.addEventListener("change", () => {
        _fs.continueChoice[name] = sel.value;
        renderNext(_task || task);
    });
    const note = el("p", { class: "hint ts-continue-note ts-keeps-lines" });
    if (sel.value === "") {
        if (cf.default) {
            note.append(codeWords(cf.default.line));
        } else {
            // WHOLE, with the commands it names: they are the ways on.
            note.append(codeWords(cf.refused));
            tone(note, "warn");
            note.setAttribute("data-attention", "");
        }
    } else if (sel.value === "--cold") {
        note.append(codeWords(cf.cold.line));
    } else {
        // A RUN NAMED: what its launch would take, or why it refuses it --
        // the launch's own answer for --from, in the server's words.
        const r = (cf.runs || []).find((x) => x.source === sel.value);
        if (r && r.line) {
            note.append(codeWords(r.line));
        } else if (r && r.refused) {
            note.append(codeWords(r.refused));
            tone(note, "warn");
            note.setAttribute("data-attention", "");
        }
    }
    wrap.append(el("label", {}, "Continue from ", sel), note);
    return wrap;
}

/** The command lines for ``pick`` -- ``{groups}`` or ``{stages}`` -- the
 *  server's, from the terminal's own composer (`/api/task-setup/commands`,
 *  W55 B4): a group's prep as chosen (the machine) and its launch (what a
 *  group of one continues from); the
 *  prep of several groups picked; a benchmark's lines; a member's launch
 *  again alone.  The block is filled when the answer lands; a block
 *  rebuilt since is no longer on the page, and its late answer fills
 *  nothing anyone sees. */
function commandsFor(kind, pick) {
    // A HAND-OVER HAS NO LINES YET: they prepare the saved description.
    if (_mode !== "description") {
        return el("pre", { class: "ts-cmd" }, "(none yet \u2014 Save writes "
                  + "the description these lines prepare)");
    }
    // COMPOSED FROM THE SAVED FILES, so held while the page holds edits
    // they do not (§ 2.3, `filesLines`).
    const pre = filesLines(null);
    const body = Object.assign({ dest: _dir, kind,
                                 target: _machine || null },
                               pick, _continueOf(kind, pick));
    ask("/api/task-setup/commands", { method: "POST", body }).then((a) => {
        filesLines(a.ok ? a.body.lines.join("\n") : "(" + a.error + ")",
                   pre);
    });
    return pre;
}

/** The choice as the fields the commands route takes for a launch line --
 *  the CLI's two flags.  A CHOICE THE FOLDER NO LONGER OFFERS IS NEVER
 *  SENT -- a stage set clean since, or a run no longer listed: the one
 *  check, against the folder's answer as it was last read. */
function continueBody(name) {
    const c = _fs.continueChoice[name] || "";
    const cf = _fs.continueFrom[name];
    const offered = !!(cf && cf.from_stage) && (c === "--cold"
        || (cf.runs || []).some((r) => r.source === c));
    if (!offered) return {};
    return c === "--cold" ? { cold: true } : { from: c };
}

/** The members of the groups numbered ``numbers``, in order. */
function membersOf(numbers) {
    return (_fs.groups.groups || [])
        .filter((g) => numbers.indexOf(g.number) !== -1)
        .flatMap((g) => g.members);
}

/** What ``pick`` takes, as the command door takes it: a group of one
 *  stage's Continue-from choice, to its launch; a member launched again alone
 *  carries its own; a group's stages each start as the description says
 *  (`job-system.md` § 5.4). */
function _continueOf(kind, pick) {
    if (kind !== "task") return {};
    if (pick.stages) {
        return pick.stages.length === 1 ? continueBody(pick.stages[0]) : {};
    }
    const members = membersOf(pick.groups);
    return pick.groups.length === 1 && members.length === 1
        ? continueBody(members[0]) : {};
}

//: Every prep widget on the page, so the machine choice can reach them.
//: Declared ABOVE its users: a `const` is hoisted but not initialised, so
//: a push from `prepButton` before this line would throw.
const _PREP_WIDGETS = [];

/** The Preview / Prep pair for ``picks`` -- the task's groups picked, by
 * number, each one job; or a benchmark's one stage.
 *
 * **Prep, never launch** (user, 2026-08-24).  `prep` writes files into the
 * calculation and can be run again; `launch` spends a queue slot and
 * refuses batch submission by design.  The two differ in what they cost to
 * get wrong, so only the cheap one gets a button.
 *
 * **Nothing is prepared unseen.**  The first click asks the server what it
 * WOULD do -- which stage, which machine, what the description asks the
 * scheduler for -- and shows it; the second click runs it.  The same rule
 * the launch door keeps (`submission.md` S4), for the same reason.
 */
function prepButton(kind, picks) {
    /* TWO BUTTONS, AND ONE ENABLES THE OTHER.
     *
     * Each button does ONE thing, always.  `renderNext` rebuilds every stage
     * panel on any repaint, which puts Prep back to disabled -- the truth,
     * since nothing has been previewed on the new panel.
     */
    const wrap = el("div", { class: "ts-prep" });
    const say = el("div", { class: "ts-prep-say ts-keeps-lines" });
    // ONE ANSWER FOR THE TASK'S PREP, whatever it picked; a bench's per stage.
    const key = kind === "task" ? "task" : kind + ":" + picks.join("+");
    const what = kind === "task" ? "group " + picks.join(", ")
                                 : kind + " " + picks.join(", ");
    // A BENCH BOX NAMED FOR ITS STAGE: a group's panel holds one per member,
    // told apart by it -- the words on the button first (ui-contract.md
    // § 10).  The task's box is the panel's one.
    const benchName = (words) => (kind === "task" ? null
                                  : words + " \u2014 " + picks.join(", "));
    const btnPreview = el("button", { type: "button", class: "btn",
                                      "aria-label": benchName("Preview " + kind) },
                          "Preview " + kind);
    const btnWrite = el("button", { type: "button", class: "btn", disabled: true,
                                    "aria-label": benchName("Prep " + kind + " here") },
                        "Prep " + kind + " here");
    /* THE PLAN THE LAST PREVIEW SHOWED, by its identity -- what Prep names,
     * so a prep that would write something else is refused. */
    let planned = null;

    /* WHAT BOTH MUST ANSWER BEFORE EITHER RUNS.  Returns a reason, or null. */
    function blocked() {
        /* PREP READS THE RECORDS FROM DISK -- the door takes a FOLDER, not
         * a document (the one prep entry, `prep.prep_task`), because one
         * assembly serves the CLI and the browser alike (A12) and the CLI has
         * only the files.  An unsaved card is not in the files prep reads,
         * so its preview would show a plan the card does not say. */
        if (_edited) return SAVE_FIRST;
        if (!_machine) {
            const card = $("ts-target-card");
            if (card) card.open = true;
            if (card && card.scrollIntoView) {
                card.scrollIntoView({ behavior: "smooth", block: "center" });
            }
            return MACHINE_FIRST;
        }
        return null;
    }

    /* WHAT A NEW ANSWER REPLACES: the last answer, its end point (A13) and
     * what it would write -- each of a plan the new one replaces, or of
     * none. */
    function retire() {
        for (const sel of [".ts-prep-answer", ".ts-emitted", ".ts-prep-writes"]) {
            for (const stale of wrap.querySelectorAll(sel)) stale.remove();
        }
    }

    function refuse(msg) {
        retire();
        say.replaceChildren(codeWords(msg));
        tone(say, "warn");
        btnWrite.disabled = true;
    }

    btnPreview.addEventListener("click", () => {
        const no = blocked();
        if (no) return refuse(no);
        /* A NEW PREVIEW RETIRES THE LAST ANSWER -- its lines, its end point,
         * what it would write -- and the Prep that named its plan, until this
         * one answers. */
        retire();
        delete _fs.answers[key];
        btnWrite.disabled = true;
        planned = null;
        tone(say, null);
        btnPreview.disabled = true;
        /* UNDER THE PAGE'S FENCE, as every write is (`task-setup.md` § 7a):
         * a Save, a stage tab or another folder taken mid-call would plan,
         * or show, something other than what the person is looking at. */
        const reason = "Previewing " + what + "\u2026";
        return pageBusy.run(reason, [], async () => {
            const counted = _counting(say, reason);
            try {
                /* THE ENTRY'S PREVIEW (`job-system.md` § 5.0): the plan,
                 * stopped before the save -- or the refusal prep would give,
                 * in its own words.  SHOWN AS PREP'S ANSWER IS, through the
                 * one renderer, worded as a preview: what it found (the
                 * deck's own checks among it), what the stage builds on,
                 * what its run would receive -- or the refusal with what it
                 * pointed at.
                 * Prep is not offered for a plan prep refuses. */
                const r = await _prepCall(kind, picks, true);
                counted();
                _showPrepAnswers(wrap, say, r);
                if (!r.ok) return;
                planned = r.body.plan_id || null;
                const several = r.body.answers.length > 1;
                /* A13 -- THE END POINT, as the plan holds it, line for line:
                 * the header where a scheduler runs the job -- the run script
                 * takes its counts from the allocation there -- else the run
                 * script's stated counts.  Nothing worked out again
                 * (`architecture.md` § 5.2). */
                function endPoint(who, lines) {
                    if (!lines.length) return;
                    const box = el("div", { class: "ts-emitted" });
                    box.appendChild(el("div", { class: "ts-emitted-head" },
                        "What " + who + " will actually be launched with"));
                    // NAME THE DOCUMENT.  These come from the records ON
                    // DISK, and saying so is the difference between a
                    // contradiction and a fact.
                    box.appendChild(el("div", { class: "hint" },
                        "from the saved files — save the cards above to "
                        + "change these"));
                    for (const line of lines) {
                        box.appendChild(el("div", { class: "ts-emitted-line" },
                            el("code", {}, line)));
                    }
                    wrap.appendChild(box);
                }
                /* WHAT IT WOULD WRITE, every file the plan leaves
                 * (`job-system.md` § 5.0), folded: the count is the glance,
                 * the list the check. */
                function writesFold(who, writes) {
                    if (!writes.length) return;
                    const det = el("details", { class: "ts-prep-writes" });
                    det.appendChild(el("summary", {},
                        (who ? who + " " : "") + "writes " + writes.length
                        + " file" + (writes.length === 1 ? "" : "s")));
                    det.appendChild(el("pre", { class: "ts-prep-answer-notes" },
                                       writes.join("\n")));
                    wrap.appendChild(det);
                }
                /* EACH PICKED STAGE'S END POINT AND FILES, in order -- a
                 * group's members one after another, then the group's one
                 * job: where its header is written, a first launch sends
                 * that header, not a member's own, so it alone is shown
                 * (`job-system.md` § 5.0, checkpoint 6). */
                for (const a of r.body.answers) {
                    const g = a.group;
                    const job = g && g.launch.header.length ? g : null;
                    if (!job) {
                        const launch = a.launch || {};
                        endPoint(several ? a.stage : "this run",
                                 (launch.header || []).length
                                     ? launch.header
                                     : (launch.run_script || []).map((c) =>
                                         labelOf(c.name) + " "
                                         + valueWords(c.name, c.value)));
                    }
                    writesFold(several ? a.stage : "", a.writes || []);
                    if (g && a.stage === g.members[g.members.length - 1]) {
                        const who = "group " + g.number + " ("
                                  + g.members.join(", ") + ")";
                        if (job) endPoint(who, job.launch.header);
                        writesFold("group " + g.number, g.writes);
                    }
                }

                // NOTHING TO WRITE names no plan, and Prep has none to do.
                btnWrite.disabled = !planned;
            } finally {
                counted();
                btnPreview.disabled = false;
            }
        });
    });

    /* THE ONE ENTRY'S ANSWER, WHOLE (`task-setup.md` § 11.1): the same
     * answer `molbuilder jobset prep` prints -- the state it saved first
     * among it (`checkpointing.md` § 9).  Under the page's fence, as the
     * preview is: the folder, the description and the stage cannot change
     * under it. */
    function write() {
        btnWrite.disabled = true;
        btnPreview.disabled = true;
        const reason = "Prepping " + what + "\u2026";
        return pageBusy.run(reason, [], async () => {
            const counted = _counting(say, reason);
            try {
                tone(say, null);
                const r = await _prepCall(kind, picks, false, planned);
                counted();
                if (!r.ok && r.status === 0 && !r.aborted) {
                    /* THE CONNECTION LOST, NOT THE PREP -- said true whether
                     * or not the server got it; a reload reads the folder
                     * again, a preview does not (`task-setup.md` § 11.2). */
                    r.error = "The connection to the server was lost \u2014 "
                        + "a Prep that reached it goes on there. Reload the "
                        + "page in a moment to see what it wrote.";
                }
                if (!r.ok) retire();
                _showPrepAnswers(wrap, say, r);
                if (r.ok) {
                    // KEPT, for the re-read below: it rebuilds this panel,
                    // and the new one shows it again.
                    _fs.answers[key] = r;
                    // The folder now holds decks and wrappers it did not
                    // before -- the same announcement a restore makes, so
                    // every other open view re-reads rather than showing the
                    // folder as it was; this page re-reads it here, keeping
                    // the answer.
                    const p = window.molbuilder && window.molbuilder.projects;
                    if (p && typeof p.publishFolderChanged === "function") {
                        p.publishFolderChanged(_dir, WRITER);
                    }
                    if (p) await loadFolder(p, _dir, { retire: false });
                }
            } finally {
                counted();
                btnPreview.disabled = false;
                // STAYS DISABLED after a write: what was previewed has been
                // written, so the next write needs a fresh preview to
                // describe it.  Re-enabling would offer a second write of a
                // plan nobody has looked at since.
            }
        });
    }

    btnWrite.addEventListener("click", () => {
        const no = blocked();
        if (no) return refuse(no);
        write();
    });

    wrap.append(btnPreview, btnWrite, say);
    /* THE ANSWER THIS PANEL LAST GAVE, again: a write's own announcement
     * re-reads the folder and rebuilds the panel, and so does every repaint
     * -- the answer stays until a new preview, a Save or a restore retires
     * it, or another folder is opened (`_resetPerFolderState`). */
    const kept = _fs.answers[key];
    if (kept) _showPrepAnswers(wrap, say, kept);
    /* PREPARED ALREADY (W55 B4): a group prepared and never launched is
     * prepared again whole, or has nothing to write (`job-system.md` § 5.0,
     * checkpoint 2a) -- the Prep box offers it as any other.  A benchmark
     * prepared is not prepared again (below): the prep entry's own
     * sentence, from the folder's answer, and no Preview.  It is said over
     * a kept answer, whose lines stay below it. */
    /* WHICH STAGES ARE PREPARED could not be read -- the folder answer's
     * own `error` -- so nothing is offered as if none were: a Prep would
     * meet a stage already prepared, or a folder that does not read. */
    const unread = _fs.prepared.error;
    if (unread) {
        btnPreview.disabled = true;
        say.textContent = "Which stages are prepared cannot be read: "
            + String(unread);
        tone(say, "error");
    }
    /* A BENCHMARK PREPARED is not prepared again (`job-system.md` § 5.0,
     * checkpoint 2a); a task's groups are the Prep box's to offer, each
     * where it may go. */
    const prepared = !unread && kind === "bench"
        && picks.map((st) => (_fs.prepared[kind] || {})[st]).find(Boolean);
    if (prepared) {
        btnPreview.disabled = true;
        say.textContent = String(prepared);
        tone(say, "warn");
    }
    /* THE PREVIEW IS SYNCED WHOLE; THE WRITE, ONLY DISABLED.  `_syncPrepButtons`
     * enables a Preview once nothing stands in its way -- a write it may
     * only ever disable, saying why: only a Preview enables a write, so
     * picking a machine never enables one nobody previewed, and an edit
     * made after a Preview -- one that does not parse, which repaints no
     * panel, included -- disables it at once (§ 2.3). */
    if (!prepared && !unread) {
        _PREP_WIDGETS.push({ btn: btnPreview, say, kind });
        _PREP_WIDGETS.push({ btn: btnWrite, say, kind, write: true });
    }
    _syncPrepButtons();
    return wrap;
}

/** Keep the buttons honest about whether they can run yet.
 *
 *  Disabled-with-a-reason rather than enabled-and-refusing: the question
 *  ("which machine") is answered in a card directly above, and a control
 *  that looks ready but is not is how a person ends up reading a server
 *  refusal to find out they missed a step.
 */
function _syncPrepButtons() {
    // NO CONNECTEDNESS TEST AT ALL: a widget is returned before the caller
    // appends it, so it is detached at its OWN first sync.  The list
    // belongs to `renderNext`, which empties it when it rebuilds -- one
    // owner, no liveness guessing.
    // WHAT IT WAITS ON: a Save while the page holds edits -- prep reads
    // the files (§ 2.3) -- then the machine.
    const why = _edited ? SAVE_FIRST
              : !_machine ? MACHINE_FIRST : null;
    for (const w of _PREP_WIDGETS) {
        // A WRITE IS ONLY EVER DISABLED HERE, saying why; its Preview says
        // the rest in the box they share.
        if (w.write) {
            if (why) w.btn.disabled = true;
            w.btn.title = why || "";
            continue;
        }
        w.btn.disabled = !!why;
        w.btn.title = why || ("Shows what prep would write for " + _machine
                              + " \u2014 writes nothing");
        // ITS OWN WORDS ONLY: an answer a preview left stays.
        const own = w.say.getAttribute("data-state") === "unset";
        if (why && (own || !w.say.textContent)) {
            w.say.replaceChildren(codeWords(why));
            w.say.setAttribute("data-state", "unset");
            tone(w.say, null);
        }
        if (!why && own) {
            w.say.textContent = "";
            w.say.removeAttribute("data-state");
        }
    }
}

/* THE WAIT, COUNTED ON THE COVER: Preview and Prep run prep in a process of
 * its own, a few seconds a click, and the busy cover is the one thing a
 * person can read while it is up (`task-setup.md` § 11.2), so its words
 * say how long it has waited, second by second -- from the clock, true
 * after a tab in the background.  The status line under it says the
 * reason.  Answers the function that stops the count; calling it twice is
 * harmless. */
function _counting(say, reason) {
    const t0 = Date.now();
    say.textContent = reason;
    const id = setInterval(() => {
        pageBusy.say(reason + " "
                     + Math.round((Date.now() - t0) / 1000) + " s");
    }, 1000);
    return () => clearInterval(id);
}

async function _prepCall(kind, picks, plan, planId) {
    const body = Object.assign({ dest: _dir, kind, plan },
                               kind === "task" ? { groups: picks }
                                               : { stages: picks });
    // THE PREVIEW'S PLAN, NAMED: prep refuses a plan that differs from the
    // one previewed -- the folder changed between (`job-system.md` § 5.0).
    if (planId) body.plan_id = planId;
    // The local machine has a NAME, not just a label: the server maps
    // `(this machine)` to it, so sending the label is enough and the two
    // surfaces keep one vocabulary.  A FOLDER SET TO ITS MACHINE names none:
    // its own copy of the record answers (`configuration.md` M-3), as the
    // terminal's prep with no --target.
    if (_machine && !_fs.setTo) body.target = _machine;
    // THE READER'S ANSWER AS IT IS (ui-contract.md § 12): a refusal keeps
    // what it pointed at -- its findings and notes -- in its body, beside
    // the reader's words for why.
    return await ask("/api/task-setup/prep", { method: "POST", body });
}

/** One box of the entry's answer: its findings through the one renderer
 *  (science/validation.md § 4.1 R2), then its lines as the terminal prints
 *  them, composed once by the server (`job-system.md`, *What prep answers*);
 *  ``head`` names the stage when it is one of several. */
function _prepAnswerBox(wrap, { head, findings, lines }) {
    const box = el("div", { class: "ts-prep-answer" });
    if (head) box.appendChild(el("div", { class: "ts-prep-answer-head" }, head));
    for (const list of findings) {
        if (!(list || []).length) continue;
        const ul = el("ul", { class: "issues-panel" });
        renderFindings(list, { panel: ul });
        box.appendChild(ul);
    }
    for (const text of lines || []) {
        box.appendChild(el("div", { class: "ts-prep-answer-line" },
                           codeWords(text)));
    }
    if (box.childNodes.length) wrap.appendChild(box);
}

/** Show the entry's answer under its buttons: a refusal, with what it points
 *  at -- the preflight's notes and what the inputs said -- beside its own
 *  sentence (a refused prep wrote nothing, `job-system.md` § 5.0), or what the
 *  prep says once, then each picked stage's own answer in order. */
function _showPrepAnswers(wrap, say, answer) {
    for (const old of wrap.querySelectorAll(".ts-prep-answer")) old.remove();
    const r = answer.body || {};
    if (!answer.ok) {
        say.textContent = "";
        say.append(codeWords(answer.error));
        tone(say, "error");
        _prepAnswerBox(wrap, { findings: [r.findings], lines: r.notes });
        return;
    }
    const all = r.answers || [];
    _prepAnswerBox(wrap, { findings: [(r.above || {}).findings],
                           lines: (r.above || {}).lines });
    for (const a of all) {
        _prepAnswerBox(wrap, { head: all.length > 1 ? a.stage : null,
                               findings: [a.findings, a.deck_findings],
                               lines: a.lines });
    }
    tone(say, "ok");
    const written = all.filter((a) => !a.unchanged);
    if (!written.length) {
        /* EVERY GROUP PICKED ALREADY AS THIS PREP PLANS IT: nothing to
         * write, and nothing to Prep (`job-system.md` § 5.0, checkpoint
         * 2a). */
        say.textContent = "Nothing to write — every group picked is "
            + "already prepared as this prep would prepare it now.";
        return;
    }
    const first = written[0];
    const would = first.preview;
    if (written.length > 1) {
        /* EACH GROUP ONE JOB, as the saved description groups them. */
        const named = written.map((a) => a.stage);
        const jobs = (_fs.groups.groups || [])
            .filter((g) => g.members.some((st) => named.indexOf(st) !== -1))
            .map((g) => "group " + g.number + " (" + g.members.join(", ")
                        + ")");
        say.textContent = (would ? "Previewed " : "Prepared ")
            + (jobs.length ? jobs.join(", ") + ", each one job,"
                           : named.join(", "))
            + " for " + first.machine
            + (would ? " — nothing is written until Prep." : ".");
        return;
    }
    const dirs = first.dirs || [];
    say.textContent = would
        ? "Previewed for " + first.machine
          + " — nothing is written until Prep."
        : "Prepared for " + first.machine + " — "
          + dirs.length + " director" + (dirs.length === 1 ? "y" : "ies")
          + ": " + dirs.slice(0, 3).join(", ")
          + (dirs.length > 3 ? ", …" : "");
    /* WHAT COMES NEXT is the card's own list, each group's next step from
     * the folder read again after the Prep (§ 11) -- said once. */
}

/* ---------- the machine rows ---------- */

/** What ``raw`` means as ``item``'s declared type in ``home`` (``stage``,
 *  a stage's override or run card) -- THE SETTING DOOR's answer
 *  (`POST /api/task-setup/value`; `task-setup.md` § 5.2), the page
 *  keeping no reader of its own: ``{value}``; ``{blank: true}`` for
 *  nothing typed; refused, the text kept AS TYPED -- ``{value: text}``
 *  -- and the door's sentence said, so the save door refuses it too; or
 *  ``null`` when the door gave no answer, said. */
async function readByDoor(item, raw, home, stage) {
    const text = String(raw == null ? "" : raw).trim();
    const answer = await ask("/api/task-setup/value", {
        method: "POST",
        body:   { engine: _handoverEngine(_task), calculation: _kindOf(),
                  item: item, text: text, home: home,
                  stage: stage || null },
    });
    if (!answer.ok) {
        setState("refuse", labelOf(item) + " was not written", answer.error);
        return null;
    }
    const j = answer.body;
    const refused = labelOf(item) + " is kept as typed and refused";
    if (j.refusal) {
        setState("refuse", refused,
                 j.refusal + " Save refuses it until it is changed.");
        return { value: text };
    }
    // ITS REFUSAL IS ANSWERED once the same item reads.
    if ($("ts-state-title").textContent === refused) sayLoaded(_task);
    return j.blank ? { blank: true } : { value: j.value };
}

/** A typed value's edit (§ 5.2): ``raw`` read by the setting door, then
 *  ``write`` given its answer -- the model's change -- and the records
 *  committed, all under the edit's fence (§ 7a), so no other edit lands
 *  between the reading and the writing. */
function editTyped(reason, item, raw, home, stage, write) {
    return pageBusy.run(reason, [], async () => {
        const read = await readByDoor(item, raw, home, stage);
        // NO ANSWER, NOTHING WRITTEN: the cards drawn again from the model.
        if (read) write(read);
        return syncFromModel();
    });
}

/** The job request's plan to measure (`job-request.md` § 3.4), made when
 *  absent; ``null`` with no job request open. */
function benchOf() {
    if (!_request) return null;
    return _request.bench || (_request.bench = {});
}

function addPoint(name, raw) {
    return editTyped("Adding a point to " + labelOf(name) + "\u2026", name, raw,
                     "bench", null, (read) => {
        const b = benchOf();
        if (!b || read.blank) return;
        const pts = Array.isArray(b[name]) ? b[name]
            : (b[name] === undefined ? [] : [b[name]]);
        // Adding a point to a CHOSEN setting keeps the value as the first
        // point, so measuring never discards what you chose (§ 9).
        if (pts.some((p) => String(p) === String(read.value))) return;
        pts.push(read.value);
        b[name] = pts;
    });
}

function removePoint(name, idx) {
    const b = benchOf(); if (!b || !Array.isArray(b[name])) return;
    b[name].splice(idx, 1);
    // `bench` takes a NON-EMPTY list, so a setting with no points is not a
    // setting with zero points -- it is a setting that is not being measured.
    if (!b[name].length) delete b[name];
    if (!Object.keys(b).length) delete _request.bench;
    return commitEdit("Removing a point of " + labelOf(name) + "\u2026");
}

function removeSetting(name) {
    const b = benchOf(); if (!b) return;
    delete b[name];
    if (!Object.keys(b).length) delete _request.bench;
    return commitEdit("Removing " + labelOf(name) + " from the benchmark\u2026");
}

/* ---------- what a hand-over becomes ---------- */

/* ---------- which machine this is prepared for ---------- */
/* A choice with no default when several answers are possible.  It is the
 * user's because only they know it -- `preparing-for-another-machine.md`
 * § 4 -- and the CLI refuses without it, so the tab asks rather than
 * inventing a second rule. */

let _machine = "";          // the chosen record's name, "" until chosen
let _picked = "";           // the machine the person picked (or the only one)
let _machines = [];         // what /api/task-setup/machines answered

/** The machine the calculation is set to, shown fixed (W55 D12): its
 *  first prep's, which does not change (`configuration.md` M-3) -- the
 *  other machines are not offered, and a line says why.  Before the first
 *  prep the card is the choice it always was. */
function applySetMachine() {
    const card = $("ts-target-card");
    if (!card) return;
    let line = $("ts-target-set");
    if (!line) {
        line = el("p", { class: "hint", id: "ts-target-set" });
        card.appendChild(line);
    }
    for (const b of document.querySelectorAll("#ts-target-choice .opt")) {
        b.disabled = !!_fs.setTo
            && b.getAttribute("data-machine") !== _fs.setTo;
    }
    line.hidden = !_fs.setTo;
    if (_fs.setTo) line.textContent = "Set to " + _fs.setTo + " — the "
        + "machine of this calculation's first prep, which does not change. "
        + "To prepare it for another, go back to the state saved before its "
        + "first prep and prep anew.";
    // THE CARD DRAWN FOR THIS FOLDER either way: the machine it is set to,
    // else the one the person picked -- never another folder's (§ 2.1).
    setMachine(_fs.setTo || _picked);
}

function setMachine(name) {
    _machine = name;
    for (const b of document.querySelectorAll("#ts-target-choice .opt")) {
        b.setAttribute("aria-pressed",
                       b.getAttribute("data-machine") === name ? "true" : "false");
    }
    const needs = $("ts-target-needs");
    if (needs) needs.hidden = !!name;
    // THE QUEUE IS THE JOB REQUEST'S: a machine changes what the queue
    // card offers, never what the request names (§ 6.2b) -- and what the
    // benchmark's queue offers, with or without queues of its own.
    renderQueues();
    renderBenchAsks();
    /* THE GRID'S FIT IS THE MACHINE'S TOO (`task-setup.md` § 2.1: it
     * changes when either the folder or the machine moves). */
    if (_fs.fitBench) scheduleFitRefresh(_fs.fitBench);
    _syncPrepButtons();      // the prep buttons wait on this answer
    paintTodo();             // ...and Before Prep says it
    /* THE CONFIG CARD IS NOT REPAINTED HERE: it shows this machine's
     * `molbuilder.json`, which no machine choice changes.  Which machine
     * RECORD answers does depend on the choice -- and on whether the
     * calculation has its copy yet -- so it is the prep answer's, a
     * preview's too (`_showPrepAnswers`), never this card's. */
    /* AND THE COMMANDS THEMSELVES.  The machine reaches each stage's
     * lines at RENDER time (`commandsFor` asks the server with it), and
     * `renderNext` runs from `loadFolder` -- which finishes before anyone
     * can click a machine.  A copied line without the machine would bake
     * THIS machine's width into a bundle bound for a cluster: invariant C1
     * in `preparing-for-another-machine.md`.  `_fs.stepTab` is module
     * state, so the open tab survives the rebuild. */
    if (_task) renderNext(_task);
    paintHeads();
    const chosen = _machines.find((m) => m.name === name);
    const st = $("ts-target-state");
    if (!st) return;
    const title = $("ts-target-state-title");
    const body = $("ts-target-state-body");
    /* THE MACHINES THEMSELVES COULD NOT BE READ: said where they would be
     * chosen, as a refusal -- nothing can be prepared until they are. */
    if (_machinesRefused) {
        st.hidden = false;
        st.setAttribute("data-state", "refuse");
        st.toggleAttribute("data-attention", true);
        if (title) title.textContent = "The machines could not be read";
        if (body) body.replaceChildren(codeWords(_machinesRefused));
        return;
    }
    if (!chosen) { st.hidden = true; return; }
    /* An unreadable record is shown as a refusal rather than hidden: the
     * user picked it, so silence would leave them waiting for something
     * that cannot happen. */
    st.hidden = false;
    st.setAttribute("data-state", chosen.readable ? "loaded" : "refuse");
    st.toggleAttribute("data-attention", !chosen.readable);
    // CHOSEN, NOT PREPARED: nothing is prepared until a Prep -- and once
    // one is, the machine is the calculation's (`_fs.setTo`).
    if (title) title.textContent = chosen.readable
        ? (_fs.setTo ? "Set to " : "To prepare for ") + chosen.name
        : "Cannot prepare for " + chosen.name;
    if (body) body.replaceChildren(codeWords(chosen.readable
        ? chosen.summary + (chosen.detected_at
            ? "\nmeasured " + chosen.detected_at : "")
        : chosen.summary));
}

/* ===================================================================== *
 *  The queue, and what it allows  (user, 2026-08-24)                    *
 *                                                                       *
 *  Three facts, one card: WHICH queue, how long, how much memory.  The  *
 *  queue's own probed ceilings are shown beside the fields and written  *
 *  into none (submission.md S5).                                        *
 * ===================================================================== */


/* NO CODEC HERE: what is typed is written as typed, and the save door
 * canonicalises it (`job_request.py`, `scheduler.quantities.canonical_time` /
 * `canonical_mem`) or refuses it by name -- the page marks nothing invalid
 * on a verdict of its own (`task-setup.md` § 6.1a). */

function _queuesOf(machineName) {
    const m = _machines.find((x) => x.name === machineName);
    return (m && m.domains) || [];
}

/** Paint the queue buttons for the chosen machine. */
function renderQueues() {
    const card = $("ts-queue-card");
    const host = $("ts-queue-choice");
    const needs = $("ts-queue-needs");
    if (!card || !host) return;
    const qs = _queuesOf(_machine);
    /* SHOWN ONCE THERE IS A JOB REQUEST, as the notify card is: the card
     * writes its `allocation` -- on a hand-over, once its proposal has made
     * one (§ 6.2b, § 9a). */
    card.hidden = !_request;
    if (card.hidden) return;
    host.innerHTML = "";
    if (!_machine) {
        needs.hidden = false;
        needs.textContent = "Pick a machine first";
        $("ts-queue-asks").hidden = true;
        return;
    }
    /* A STATED QUEUE THIS MACHINE DOES NOT LIST is shown as stated, and
     * stays until the person changes it: the request may be written for
     * another machine, and prep judges it on the target (§ 6.2b).  The
     * card says what the record shows, and no more. */
    const unlisted = (_fs.queue && !qs.some((d) => d.name === _fs.queue))
        ? "The job request names the queue " + _fs.queue + ", which "
          + _machine + " does not list; it stays as stated until you "
          + "change it." : "";
    if (!qs.length) {
        needs.hidden = false;
        needs.textContent = _machine + "'s record lists no queues, so there "
            + "is nothing to choose here." + (unlisted ? " " + unlisted : "");
        $("ts-queue-asks").hidden = false;
        // A MACHINE WITH NO QUEUES STILL HAS A MEMORY CEILING: its RAM,
        // shown beside the field (`paintAskNotes`) and written into none --
        // a value is stated, never proposed (`submission.md` S1, S5).
        paintAskNotes();
        return;
    }
    needs.hidden = !unlisted;
    needs.textContent = unlisted;
    for (const d of qs) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "opt";
        b.setAttribute("data-queue", d.name);
        b.setAttribute("aria-pressed", d.name === _fs.queue ? "true" : "false");
        const bits = [];
        // THE QUEUE'S MACHINES AS RANGES -- the server's spelling
        // (`Domain.core_range`, `Domain.mem_range`), never a single figure
        // over a mixture (`scheduler.md` R0).
        if (d.max_time) bits.push(d.max_time);
        if (d.cores && d.cores !== "-") bits.push(d.cores + " cores");
        if (d.memory && d.memory !== "-") bits.push(d.memory);
        if (d.gpu) bits.push("GPU");
        // The SAME shape the machine buttons use -- <b> is what the
        // chosen-tick hooks (style.css `.ts-choice .opt b::before`), so a
        // parallel markup here would silently lose the tick.
        const nm = document.createElement("b");
        nm.textContent = d.name;
        const wh = document.createElement("span");
        wh.textContent = bits.join(" \u00b7 ");
        b.append(nm, wh);
        b.addEventListener("click", () => setQueue(d.name));
        host.appendChild(b);
    }
    $("ts-queue-asks").hidden = false;
    paintAskNotes();
}

/** Choosing a queue names it -- and FILLS NOTHING: its limits are shown
 *  beside the wall and memory fields (`paintAskNotes`), and an empty field
 *  stays empty until it is stated (`submission.md` S5). */
function setQueue(name) {
    // THE CHOSEN QUEUE, CHOSEN AGAIN, IS UNCHOSEN: the field is optional
    // (`task-setup.md` § 7), and the person's to clear.
    _fs.queue = (name === _fs.queue) ? "" : name;
    for (const b of document.querySelectorAll("#ts-queue-choice .opt")) {
        b.setAttribute("aria-pressed",
                       b.getAttribute("data-queue") === _fs.queue ? "true" : "false");
    }
    paintAskNotes();
    applyAsksToDoc();
    refreshSave();
    // THE GRID IS FIT ON THE QUEUE PICKED, so a pick refreshes it.
    if (_fs.fitBench) scheduleFitRefresh(_fs.fitBench);
}

/** Say, under each field, what the queue's machines and rules are -- never
 *  marking what is typed invalid: the record is shown, the scheduler
 *  decides, and the fit of the whole request is the Preview's
 *  (`scheduler.md` R6; `task-setup.md` § 6.2). */
function paintAskNotes() {
    const d = _queuesOf(_machine).find((x) => x.name === _fs.queue);
    // A machine that states no queues: its own RAM is what it has.
    const _me = _machines.find((x) => x.name === _machine);
    // ...IN THE SERVER'S WORDS (`quantities.mem_range`), as the machine's
    // summary says it.
    const _nodeMem = (!d && _me && !(_me.domains || []).length)
        ? _me.mem_words : null;
    const none = _fs.queue
        ? _fs.queue + " is not one of " + _machine + "'s queues"
        : "no queue chosen";
    const said = {
        "ts-ask-time": d ? (d.max_time
                              ? d.name + "'s time limit: " + d.max_time
                              : "this queue states no time limit")
                         : none,
        "ts-ask-mem": d ? (d.memory && d.memory !== "-"
                             ? d.name + "'s machines: " + d.memory
                             : "this queue states no memory")
                        : (_nodeMem ? "its probed node has " + _nodeMem
                                    : none),
    };
    const pairs = [["ts-ask-time", "ts-ask-time-note"],
                   ["ts-ask-mem", "ts-ask-mem-note"]];
    for (const [inId, noteId] of pairs) {
        const el = $(inId);
        const note = $(noteId);
        if (!el || !note) continue;
        let state = "ok";
        let msg = said[inId];
        if (!String(el.value || "").trim()) {
            // EMPTY, AND THE QUEUE STILL SHOWN: what it offers is what
            // helps choose a value (`submission.md` S5).
            state = "unset";
            msg = "left blank \u2014 stated nowhere"
                + (d ? ", prep refuses it for a job sent to a queue" : "")
                + "; " + said[inId];
        }
        note.textContent = msg;
        note.setAttribute("data-state", state);
    }
}

/** The asks as the job request's `allocation` carries them -- the whole block,
 *  since `applyBlockToDoc` writes it whole. */
function askValues() {
    const t = ($("ts-ask-time") || {}).value || "";
    const m = ($("ts-ask-mem") || {}).value || "";
    const b = $("ts-ask-gpu-binding");
    const out = {};
    if (_fs.queue) out.domain = _fs.queue;
    // AS TYPED: the save door writes the record's one spelling
    // (`job_request.py`, `canonical_time` / `canonical_mem`) or refuses by name.
    if (t.trim()) out.time = t.trim();
    if (m.trim()) out.mem = m.trim();
    // Ticked is the rule and writes nothing; unticked is the one value that
    // changes anything (`execution/gpu.md` G9).
    if (b && !b.checked) out.gpu_binding = false;
    return out;
}

/** Run `fn`, then put the page back exactly where it was.
 *
 * **Writing the editor's whole document moves the page.**  `cm.setValue`
 * followed by `setCursor` makes CodeMirror scroll the cursor into view,
 * and the browser drags the scrolling container (`.app-content`) with it.
 *
 * The invariant is the point: **a card edit must not move the page.**  A
 * person ticking a box has said nothing about where they want to be
 * looking, so the answer is to leave them there.  Restored twice --
 * synchronously and on the next frame -- because CodeMirror's own
 * `refresh` can scroll again after this returns.
 *
 * `patchDoc` uses it: the writer that puts the cursor back.
 */
function keepingPagePut(fn) {
    const sc = document.querySelector(".app-content");
    const top = sc ? sc.scrollTop : 0;
    const put = () => { if (sc && sc.scrollTop !== top) sc.scrollTop = top; };
    try {
        return fn();
    } finally {
        put();
        requestAnimationFrame(put);
    }
}


/* THE DOCUMENT CHANGES IN ONE PLACE, AND BOTH COPIES MOVE TOGETHER.
 *
 * `_request` is the model the cards are a view of; its buffer is what
 * `save` sends, and `syncFromModel` serialises `_request` OVER the buffer
 * -- so a card that patched the buffer alone would be overwritten by a
 * stale `_request`.
 *
 * `patchDoc` is how a card whose own controls hold its values -- the queue
 * card, the notify card, written as each control changes -- changes the job
 * request (`job-request.md` § 3.1, § 3.5): it reads the buffer (the newer
 * of the two, since a hand edit lands there first), applies the change, and
 * writes BOTH and repaints nothing itself, so the control being used keeps
 * its place; its caller draws the run cards again (`applyBlockToDoc`).  It
 * runs under the edit's fence; every other
 * card edit leaves by `commitEdit`.  A caller that returns false changed
 * nothing and nothing is written. */
function patchDoc(change) {
    if (!_docs) return false;
    let request;
    try {
        request = JSON.parse(bufferText("request"));
    } catch (e) {
        _parses.request = false;
        refuseUnparsed();    // mid-edit: said, and the text left as typed
        // ...AND THE CARD PUT BACK to what the model says (§ 9a).
        readAsksFromRequest(_request);
        readNotifyFromRequest(_request, _task);
        renderQueues();
        return false;
    }
    if (!request || typeof request !== "object") return false;
    if (change(request) === false) return false;
    _request = request;      // the model moves with the buffer, never after it
    const doc = _docs.request;
    const cur = doc.getCursor && doc.getCursor();
    keepingPagePut(() => {
        doc.setValue(JSON.stringify(request, null, 2) + "\n");
        if (cur && doc.setCursor) doc.setCursor(cur);
    });
    _setDirty(edited());
    return true;
}


/** HOW A CARD EDIT LEAVES (`task-setup.md` § 7a): an edit of the stage table,
 * the machine rows or the plan changes `_task`, then commits it here -- the
 * editor's text and every panel drawn from the model -- under the page-wide
 * fence (`ui-contract.md` § 10), so no other edit, Save, Preview or Prep runs
 * while it writes; the queue and notify cards write theirs through `patchDoc`
 * under the same fence.  The change itself is made synchronously just
 * before, so nothing can come between it and the claim.
 *
 * WHY A PARAMETER WRITE TAKES THE FENCE.  A card edit is three writes that
 * must land together: the model, the editor buffer that `Save` posts, and
 * the panels rendered from both; a second edit arriving inside it would
 * interleave *(user, 2026-09-02: "before the parameter is ready or
 * persistently saved, the user can't do anything … what the fuck do you
 * care about half a second")*.  An edit made inside an operation that holds
 * the fence already is a step of it, and `pageBusy.run` runs it there. */
/** ONCE THE EVENT THAT STARTED A WRITE HAS FINISHED (ui-contract.md
 *  § 10): a redraw inside the change of a field Tab or a click leaves takes
 *  out the control the move is going to, and the browser abandons the
 *  move.  A write that waits on the server is past it already; one that
 *  waits on nothing waits here before it redraws. */
function afterTheEvent() {
    return new Promise((r) => setTimeout(r, 0));
}

function commitEdit(reason) {
    return pageBusy.run(reason || "Writing the records\u2026", [], async () => {
        await afterTheEvent();
        return syncFromModel();
    });
}


/** Write one card's block INTO the open `job-request.json`, which is what
 *  Save sends.
 *
 * ONE FUNCTION FOR BOTH CARDS, the queue card and the notify card: it is
 * the job request's own rule for an optional block.  What differs is the
 * KEY and where the values come from, which is what the two parameters are.
 *
 * `read` returns the block as the controls now state it.  An EMPTY object
 * means the card says nothing, and a block that says nothing is DELETED
 * rather than written empty -- a request that asks for nothing round-trips
 * byte-identical (`job_request.Notify`, `job_request.Allocation`).
 *
 * Returns whether anything actually changed, so `patchDoc` does not move
 * the page's cursor for a keystroke that wrote the same text back.
 */
function applyBlockToDoc(key, read, what) {
    return pageBusy.run("Writing " + what + "\u2026", [], async () => {
        const changed = patchDoc((request) => {
            const want = read();
            const next = Object.keys(want).length ? want : null;
            // A CARD WRITES A CHANGE OF VALUE ONLY (`recordValue`): the same
            // block in its own key order is the block the record holds.
            if (recordValue(JSON.stringify(next))
                === recordValue(JSON.stringify(request[key] || null))) {
                return false;
            }
            if (next) request[key] = next;
            else delete request[key];
            return true;
        });
        /* THE RUN CARDS ARE DRAWN FROM THE JOB REQUEST -- a blank row says
         * what the queue card asks (§ 6.2b) -- so a change draws them again,
         * once the event that made it has finished; the card being written
         * is not, and keeps its place (§ 7a).  The buffers are written at
         * once: the card's listener asks the save bar right after. */
        if (changed) {
            await afterTheEvent();
            renderNext(_task);
        }
        return changed;
    });
}

function applyAsksToDoc() {
    // ...AND THE BENCHMARK'S BLANKS, which show the queue card's values.
    return applyBlockToDoc("allocation", askValues,
                           "where it runs and what it may use")
        .then(() => renderBenchAsks());
}

/* WHERE THE BENCHMARK RUNS (`task-setup.md` § 6.2c; `job-request.md`
 * § 3.4a): its own queue and time limit, the job request's
 * `bench_allocation` -- each left blank the queue card's, which the blank
 * shows.  ``key`` the ask the benchmark is sent with: its own, else the
 * queue card's. */
function benchAsk(key) {
    const own = (_request && _request.bench_allocation) || {};
    const calc = (_request && _request.allocation) || {};
    return own[key] || calc[key] || "";
}

/** The two rows as `bench_allocation` carries them -- the whole block,
 *  since `applyBlockToDoc` writes it whole; the time limit as typed, the
 *  save door writing the record's spelling or refusing by name. */
function benchAskValues() {
    const out = {};
    const q = ($("ts-bench-domain") || {}).value || "";
    const t = ($("ts-bench-time") || {}).value || "";
    if (q) out.domain = q;
    if (t.trim()) out.time = t.trim();
    return out;
}

function applyBenchAsksToDoc() {
    // ...AND THE LIVE FIT, on the benchmark's queue now (§ 6.2a).
    return applyBlockToDoc("bench_allocation", benchAskValues,
                           "where the benchmark runs")
        .then(() => { if (_fs.fitBench) scheduleFitRefresh(_fs.fitBench); });
}

/** Paint the two rows from the job request: the target's queues, a stated
 *  one the machine does not list shown as stated, and each blank naming
 *  the queue card's value. */
function renderBenchAsks() {
    const box = $("ts-bench-asks");
    const sel = $("ts-bench-domain");
    const time = $("ts-bench-time");
    if (!box || !sel || !time) return;
    // NO MEASURE STEP, NO ROWS: where `prep bench` refuses one, the card
    // says why in their place (`task-setup.md` § 11).
    box.hidden = !_request || !!_fs.benchRefusal;
    if (box.hidden) return;
    const own = (_request && _request.bench_allocation) || {};
    const calc = (_request && _request.allocation) || {};
    const names = _queuesOf(_machine).map((q) => q.name);
    if (own.domain && names.indexOf(own.domain) === -1) names.push(own.domain);
    sel.replaceChildren(
        el("option", { value: "" }, calc.domain
            ? calc.domain + " (the queue card)" : "the queue card's"),
        ...names.map((n) => el("option", { value: n }, n)));
    sel.value = own.domain || "";
    if (document.activeElement !== time) time.value = own.time || "";
    time.placeholder = calc.time ? calc.time + " (the queue card)"
                                 : "e.g. 1h, 30m, 0-01:00:00";
}

/** Fill the card FROM the open job request, so reopening a folder shows
 *  what it already asks for rather than an empty card. */
function readAsksFromRequest(request) {
    const a = (request && request.allocation) || {};
    _fs.queue = a.domain || "";
    const t = $("ts-ask-time");
    const m = $("ts-ask-mem");
    const b = $("ts-ask-gpu-binding");
    // Loaded from the JOB REQUEST: a person put these there.
    if (t) t.value = a.time || "";
    if (m) m.value = a.mem || "";
    if (b) b.checked = a.gpu_binding !== false;
}

/* ---------- when this run should tell you something ---------- */

/** The calculation KIND of the open folder -- its description's, else the
 *  hand-over's, as each states it.  Never a default: a request that carries
 *  none is refused by the server, which names it (`build._unstated`). */
function _kindOf() {
    return (_task && _task.calculation)
        || (_handover && _handover.calculation) || "";
}

/** The policy as the job request's `notify` block carries it.
 *
 * WHEN only.  Where to send it is the user's own file on the machine that
 * runs the job, because a description travels and a token must not travel
 * with it (`execution/run-reports.md` § 3.0).
 *
 * The triggers are independent -- checkboxes, not a picker -- so either,
 * both or neither is a valid answer.  Finish is not among them: a run
 * ending always reports, which is why it is not offered as a box.
 */
function notifyValues() {
    const scf = $("ts-notify-scf");
    const per = $("ts-notify-periodic");
    const hrs = $("ts-notify-hours");
    const scfOn = !!(scf && scf.checked);
    // `null` is NEVER, as the job request writes it (`job-request.md` § 3.5).
    let hours = null;
    if (per && per.checked) {
        const n = parseFloat((hrs || {}).value);
        // A number, in HOURS, on both sides -- `job_request.py` refuses "6h" and a
        // string.
        if (isFinite(n) && n > 0) hours = n;
    }
    // `null` from the two pickers is EVERY channel / EVERY field; `[]` is
    // none -- the summary line alone, for the fields.
    const chans = channelSelection();
    const rep = reportSelection();
    // NOTHING SET UP WRITES NO BLOCK (`run-reports.md` § 2): no trigger,
    // and both pickers at "every".
    if (!scfOn && hours === null && chans === null && rep === null) return {};
    // A BLOCK IS WRITTEN WHOLE (`run-reports.md` § 3.0): its four values,
    // "every" spelled `["*"]` and "never" `null`.
    return {
        on_scf_converged: scfOn,
        every_hours: hours,
        channels: chans === null ? ["*"] : chans,
        report: rep === null ? ["*"] : rep,
    };
}

/** A notify list as the job request states it -- `["*"]` every (`null`
 *  here, the pickers' word), else the names: the one reading of both
 *  lists (`job_request.py`'s `_every_or_these`). */
function _everyOrThese(list) {
    if (!Array.isArray(list)) return null;
    return (list.length === 1 && list[0] === "*") ? null : list;
}

/** Write the policy INTO the open `job-request.json`, which is what save
 *  sends.
 *
 * Same rule as the queue card: the editor's text is the page's one source
 * of truth, so a control holding its value beside it would be a second
 * answer -- and the one that never reached disk.
 *
 * NO BLOCK IS NO NOTIFICATION, matching `job_request.py` (`run-reports.md` § 2):
 * nothing set up writes NO `notify` key, and a block is written whole.
 */
function applyNotifyToDoc() {
    applyBlockToDoc("notify", notifyValues, "what to tell you");
}

/** Fill the card FROM the open job request, so reopening a folder shows
 *  what it already asks for rather than an empty card -- the fields it
 *  offers asked for the description's engine and kind. */
function readNotifyFromRequest(request, task) {
    const n = (request && request.notify) || {};
    const scf = $("ts-notify-scf");
    const per = $("ts-notify-periodic");
    const hrs = $("ts-notify-hours");
    if (scf) scf.checked = n.on_scf_converged === true;
    const every = parseFloat(n.every_hours);
    if (per) per.checked = isFinite(every) && every > 0;
    // The box offers its default when the request states no period, so
    // ticking the row does not first make the user think of a number --
    // the page's default, never another folder's number (§ 2.1).
    if (hrs) hrs.value = (isFinite(every) && every > 0)
        ? String(every) : hrs.defaultValue;
    // `["*"]` IS EVERY CHANNEL, `[]` NONE -- a block states which
    // (`run-reports.md` § 3.0); no block reads as every, the card's resting
    // state.  `[]` is a real answer: read as silence, every channel would be
    // ticked back on.
    const named = _everyOrThese(n.channels);
    const all = $("ts-notify-all");
    if (all) all.checked = named === null;
    paintChannelTicks(named);
    // The same three states for the fields.
    const rep = _everyOrThese(n.report);
    const repAll = $("ts-report-all");
    if (repAll) repAll.checked = rep === null;
    paintNotifyNote();
    // THIS CALCULATION'S FIELDS, asked before they are painted: the ticks
    // offered are the ones its engine and kind can state (`job-request.md`
    // § 3.5) -- and
    // with no description open, or one mid-edit stating neither, there are
    // none to ask for.
    REPORT_FIELDS.load(..._openKey(task)).then(() => {
        paintReportTicks(rep);
        paintReportNote();
    });
}

/** WHEN A RUN REPORTS, in the page's words -- the card's note says them in
 *  a sentence and its head in short, the same parts (`run-reports.md` § 2):
 *  each SCF convergence, every N hours. */
function _notifyWhen(n) {
    const parts = [];
    if (n.on_scf_converged) parts.push("each SCF convergence");
    if (n.every_hours) parts.push(`every ${n.every_hours} h`);
    return parts;
}

/** One line saying what this calculation will actually send. */
function paintNotifyNote() {
    const note = $("ts-notify-note");
    if (!note) return;
    const v = notifyValues();
    // NOTHING TICKED WRITES NO BLOCK, and no block is no report at all
    // (`run-reports.md` § 2): the start and the end included.
    if (!Object.keys(v).length) {
        note.textContent = "Sends no reports \u2014 nothing is set up";
        return;
    }
    const parts = _notifyWhen(v);
    parts.push("and when it starts and ends");
    let line = parts.length > 1
        ? "Reports " + parts.slice(0, -1).join(", ") + " " + parts[parts.length - 1]
        : "Reports only when it starts and ends";
    // WHERE, in the same sentence as WHEN, because "reports every 6 h" with
    // no channel ticked is a promise the run cannot keep.
    const chans = _everyOrThese(v.channels);
    if (chans && !chans.length) {
        line = "Reports nothing — no channel is ticked";
    } else if (chans) {
        line += " \u2014 to " + chans.join(", ");
    } else {
        line += " \u2014 to every channel on the machine that runs it";
    }
    note.textContent = line;
}

/** What a `prep` would resolve for the open folder, and from which file.
 *
 *  The block `prep` itself prints, served by the same producer -- a
 *  hand-written notice here would be a second account of the same facts,
 *  free to drift from the one the terminal shows.
 */
/** Which file supplied each setting — rendered from the folder's answer.
 *
 * A PURE RENDER.  This machine's `molbuilder.json` is the same whatever the
 * folder is prepared for, so it comes with the rest of the folder's answer;
 * which machine RECORD answers is the prep answer's (`_showPrepAnswers`),
 * since it turns on the machine a prep names.
 */
function renderResolved(d) {
    const facts = $("ts-resolved");
    if (!facts) return;
    if (!d || !d.ok) { facts.hidden = true; return; }

    facts.textContent = "";
    /* WHICH FILE SUPPLIED EACH SETTING -- the question provenance exists
     * to answer -- each by its key, as the file spells it. */
    const froms = new Set();
    for (const [key, v] of Object.entries(d.effective || {})) {
        froms.add(v.from || "?");
        facts.appendChild(el("div", null,
            el("dt", null, el("code", {}, key)),
            el("dd", null, String(v.value || "\u2014")),
            el("dd", { class: "hint" }, "from " + (v.from || "?"))));
    }
    /* WHAT WAS READ, unless it is the one source every setting above
     * already names. */
    const found = (d.sources || []).filter((s) => s.found);
    const repeats = found.length === 1 && froms.size === 1
        && froms.has(found[0].scope) && !found[0].via;
    if (found.length && !repeats) {
        facts.appendChild(el("div", null,
            el("dt", null, "read from"),
            el("dd", { class: "hint" },
               found.map((s) => s.scope + (s.via ? " (" + s.via + ")" : ""))
                    .join(", "))));
    }
    /* AND WHAT IS WRONG WITH WHERE IT WAS READ FROM.  Showing the resolved
     * path without these would be the worse half of an answer: a person with
     * a `molbuilder.json` in their working directory would see a card naming
     * a different file and nothing saying the one they are editing is never
     * opened.  The terminal prints both.
     *
     * The words are the server's, verbatim -- rewording them here would put a
     * second author on a message that has one home (§ 2.1a, § 2.1b). */
    for (const warning of [d.shadow, d.mode_warning]) {
        if (!warning) continue;
        facts.appendChild(el("div", null,
            el("dt", null, "warning"),
            el("dd", { class: "hint ts-config-warning",
                       "data-attention": "" }, String(warning))));
    }
    facts.hidden = !facts.children.length;

}

/** The machines are listed (`loadMachines`), or the list failed. */
let _machinesOk = false;
/** The reader's sentence when the machines could not be read, else null:
 *  said in the card, never a card left out (`ui-contract.md` § 12). */
let _machinesRefused = null;
/** Settles once the machines have answered -- a folder's read waits on it
 *  before it shows the machine card and opens what asks for you. */
let _machinesListed = Promise.resolve();

/** THE MACHINE CARD IS A DESCRIPTION'S: shown once the machines are listed,
 *  for a folder holding a description or a hand-over -- nothing else is
 *  prepared. */
function showTargetCard() {
    const card = $("ts-target-card");
    if (card) card.hidden = !((_machinesOk || _machinesRefused)
        && (_mode === "description" || _mode === "handover"));
}

async function loadMachines() {
    const card = $("ts-target-card");
    if (!card) return;
    const answer = await ask("/api/task-setup/machines");
    if (!answer.ok) {
        _machinesOk = false;
        _machinesRefused = answer.error;
        showTargetCard();
        setMachine("");
        return;
    }
    const data = answer.body;
    _machines = data.machines || [];
    _machinesOk = true;
    _machinesRefused = null;
    const host = $("ts-target-choice");
    if (!host) return;
    host.textContent = "";
    for (const m of _machines) {
        host.appendChild(el("button", {
            type: "button", class: "opt", "data-machine": m.name,
            "aria-pressed": "false",
        }, el("b", {}, m.name), el("span", {}, codeWords(m.summary))));
    }
    for (const b of host.querySelectorAll(".opt")) {
        b.addEventListener("click", () => {
            _picked = b.getAttribute("data-machine") || "";
            setMachine(_picked);
        });
    }
    /* One machine is not a question.  Choosing it silently is the same
     * rule the CLI applies: there is no ambiguity, so nothing is asked. */
    showTargetCard();
    if (_fs.setTo) {
        applySetMachine();               // a folder set to one: shown fixed
    } else if (!data.choice_required && _machines.length === 1) {
        _picked = _machines[0].name;
        setMachine(_picked);
    } else {
        setMachine("");
    }
}

/** WHAT A HAND-OVER BECOMES, proposed once, when it is opened (§ 9a): the
 *  description and its job request ``proposed``, the folder answer's texts
 *  for the read that opened it -- what Save writes, drawn into the cards.
 *  Save is held from the hand-over's open until it lands (`_fs.proposing`,
 *  set by the folder read) -- cleared on the folder it was opened for,
 *  never on one taken since. */
async function proposeHandover(proposed) {
    const fs = _fs;
    // NO BENCH IS PROPOSED (`task-setup.md` § 6.2a-b): a run needs no
    // benchmark, and a grid is the person's to state.  The sweep vocabulary
    // is loaded for the pickers.
    //
    // UNDER THE FENCE, as every write is (§ 7a): the proposal lands
    // after two fetches, and another folder taken meanwhile would have it
    // written over that folder's description.
    try {
        await pageBusy.run("Proposing the stages\u2026", [], () =>
            Promise.all([loadColumnChoices(), loadSweepChoices(),
                         PRESETS.load(..._openKey())]).then(() => {
                    // THE SERVER'S PROPOSAL, as Save writes it.
                    _task = JSON.parse(proposed.task);
                    _request = JSON.parse(proposed.request);
                    return setBuffers(proposed).then(() => {
                        renderStages(_task);
                        // THE CARDS THAT WRITE THE JOB REQUEST, drawn now
                        // that there is one (§ 6.2b).
                        readAsksFromRequest(_request);
                        readNotifyFromRequest(_request, _task);
                        { const c = $("ts-notify-card"); if (c) c.hidden = false; }
                        renderQueues();
                        renderNext(_task);
                        renderMachine(_task);
                        refreshPickers();
                    });
                }));
    } finally {
        fs.proposing = false;
    }
    refreshSave();
    // THE PROPOSAL, JUDGED AS EDITED (§ 2.3) -- on the folder it was opened
    // for.
    if (fs === _fs) schedulePlan(_task);
}

/* The two asks show the queue's ceilings beside them as they are typed;
 * what is typed is written as typed, and the save door reads it. */
function watchAskControls() {
    // WHERE THE BENCHMARK RUNS: written when a row is left changed.
    for (const id of ["ts-bench-domain", "ts-bench-time"]) {
        const box = $(id);
        if (!box || box.dataset.mbWatched) continue;
        box.dataset.mbWatched = "1";
        box.addEventListener("input", () => refreshSave());
        box.addEventListener("change", () => {
            applyBenchAsksToDoc();
            refreshSave();
        });
    }
    for (const id of ["ts-ask-time", "ts-ask-mem"]) {
        const el = $(id);
        if (!el || el.dataset.mbWatched) continue;
        el.dataset.mbWatched = "1";
        el.addEventListener("input", () => {
            paintAskNotes();
            refreshSave();
        });
        el.addEventListener("change", () => { paintAskNotes(); applyAsksToDoc(); refreshSave(); });
    }
    {
        const el = $("ts-ask-gpu-binding");
        if (el && !el.dataset.mbWatched) {
            el.dataset.mbWatched = "1";
            el.addEventListener("change", () => { applyAsksToDoc(); refreshSave(); });
        }
    }
    // The notify card writes on `change` for the same reason the asks do:
    // rewriting the document under a moving cursor is how an editor fights
    // its user.  A number box also fires `change` on blur, which is when a
    // half-typed "1" has become the "12" the person meant.
    for (const id of ["ts-notify-scf", "ts-notify-periodic", "ts-notify-hours"]) {
        const el = $(id);
        if (!el || el.dataset.mbNotifyWired) continue;
        el.dataset.mbNotifyWired = "1";
        el.addEventListener("change", () => {
            paintNotifyNote();
            applyNotifyToDoc();
            refreshSave();
        });
    }
}

/** Save is enabled only when it could actually succeed. */
function refreshSave() {
    watchAskControls();
    const btn = $("ts-save");
    const why = $("ts-save-why");
    if (!btn) return;
    let blocked = "";
    if (!_dir)                                    blocked = "Pick a folder first.";
    else if (!_mode)                              blocked = "Reading the folder\u2026";
    else if (_mode === "empty")                   blocked = "Nothing to save — this folder carries no description and no hand-over.";
    else if (_mode === "refused")                 blocked = "Nothing to save — this folder could not be described; the reason is above.";
    else if (_fs.proposing)                       blocked = "Not a description yet \u2014 its stages are being proposed.";
    /* EDITED, the bar's own words say so (`_setDirty`); SAVED, what the
     * save did (`saidSave`).  This line says why Save is held, and else,
     * with neither said, that there is nothing to save -- and a
     * description's Save is offered for an edit the page holds alone
     * (§ 8: nothing unsaved, nothing to save). */
    const changed = !!_cm && edited();
    btn.disabled = !!blocked || (_mode !== "handover" && !changed);
    const said = $("ts-save-said");
    const confirmed = !!said && !said.hidden
        && said.getAttribute("data-state") === "ok";
    if (why) {
        why.textContent = blocked
            || (changed || confirmed ? ""
                : _mode === "handover"
                ? `Not a description yet \u2014 Save writes ${_fs.names.task} and `
                  + `${_fs.names.request} from what was handed over.`
                : `Nothing unsaved \u2014 ${_fs.names.task} and ${_fs.names.request} in `
                  + "this folder are what this page shows.");
    }
    paintHeads();
}

/* ---------- each card's head says its answer ---------- */

/** Put `text` in card `id`'s head (`.fold-sum`). */
function _sum(id, text) {
    const n = $(id + "-sum");
    if (n) n.textContent = text || "";
}

/** EACH CARD'S HEAD SAYS ITS ANSWER (`task-setup.md` § 9a.1), so a folded
 *  card still gives what it holds -- read from what the page already holds:
 *  the open description (or the hand-over), the folder's answer, the
 *  machine chosen.  Repainted with the save bar, which every edit reaches. */
function paintHeads() {
    const doc = _task || _handover || {};
    const req = _request || {};
    const proj = window.molbuilder && window.molbuilder.projects;
    _sum("ts-dest-card", !_dir ? "no folder selected"
        : (proj && typeof proj.relativeToProjects === "function")
            ? String(proj.relativeToProjects(_dir) || _dir) : _dir);
    const run = doc.run || {};
    _sum("ts-came-card", [doc.calculation, _handoverEngine(doc),
                          run.name || run.id].filter(Boolean).join(" \u00b7 "));
    const chosen = _machines.find((m) => m.name === _machine);
    _sum("ts-target-card", !_machine ? "not chosen \u2014 needed before Prep"
        : chosen && !chosen.readable ? "cannot prepare for " + _machine
        : (_fs.setTo ? "set to " : "") + _machine);
    const a = req.allocation || {};
    _sum("ts-queue-card", [a.domain, a.time, a.mem].filter(Boolean)
        .join(" \u00b7 ") || "nothing stated");
    const stages = Array.isArray(doc.stages) ? doc.stages : [];
    const groups = new Set(stages.map((st) => st && groupOf(st.name)));
    _sum("ts-stages-card", stages.length
        ? [_count(stages.length, "stage"), _count(groups.size, "group"),
           _count(Array.isArray(doc.varies) ? doc.varies.length : 0,
                  "column")].join(" \u00b7 ")
        : "");
    const axes = Object.values(
        req.bench && typeof req.bench === "object" ? req.bench : {});
    _sum("ts-machine-card", axes.length
        ? _count(axes.length, "setting") : "nothing to measure");
    _sum("ts-groups-card", stages.length ? _count(groups.size, "group") : "");
    const gs = (_fs.groups && _fs.groups.groups) || [];
    _sum("ts-prep-card", (_fs.groups && _fs.groups.error)
        ? "the groups cannot be read"
        // THE SAVED FILES' GROUPS, said so while they differ (§ 2.3).
        : _edited ? (_mode === "handover" ? "Save, then Prep"
                     : "the saved files' groups \u2014 Save, then Prep")
        : gs.map((g) => "group " + g.number + " " + g.said)
            .join(" \u00b7 "));
    const rows = Array.from(document.querySelectorAll("#ts-file-list > li"))
        .filter((li) => !li.hidden);
    const here = rows.filter((li) =>
        li.querySelector('[data-exists="yes"]')).length;
    _sum("ts-files-card", !_dir ? "no folder selected"
        : here + " of the " + rows.length + " listed in the folder");
    const n = req.notify && typeof req.notify === "object" ? req.notify : null;
    _sum("ts-notify-card", !n ? "no reports"
        : [..._notifyWhen(n),
           !Array.isArray(n.channels) || _everyOrThese(n.channels) === null
               ? "every channel"
               : n.channels.length ? _count(n.channels.length, "channel")
               : "no channel"]
          .filter(Boolean).join(" \u00b7 "));
}

/** A NOTE'S OR AN ANSWER'S TONE, the shell's (`lib/status.js` `tone`,
 *  page-shell.css): ``error``, ``warn``, ``ok``, or ``null`` the resting
 *  look -- never a colour, or a word for one, of this page's. */
function tone(node, kind) {
    window.molbuilder.status.tone(node, kind);
}

/** What the last save did, beside the button that did it.
 *
 * Its own surface: `ts-save-why` belongs to `refreshSave` (it says why the
 * button is enabled, and is rewritten on every repaint) and the state box
 * belongs to `loadFolder` -- a save ends by reopening the folder, which
 * paints "Loaded ..." into it. */
function saidSave(text, state, look) {
    const n = $("ts-save-said");
    if (!n) return;
    // THE SERVER'S WORDS, DRAWN (`lib/dom.js`, ui-contract.md § 12.1).
    n.replaceChildren(codeWords(text || ""));
    n.hidden = !text;
    // ITS STATE is what the save button reads (a save confirmed); its LOOK
    // the shell's tone -- the state's own unless ``look`` is given (a save
    // confirmed in the warning tone, § 8).
    if (text) n.setAttribute("data-state", state || "ok");
    tone(n, text ? look || state || "ok" : null);
}

/** Write the description to disk -- **the whole window is blocked while it
 *  runs** (`ui-contract.md` § 10).
 *
 * It is the multi-step save § 10 names as its own example: a checkpoint,
 * then a POST, then a re-read of the folder; switching directories mid-save
 * would retarget the steps after the switch.
 *
 * Every card edit takes the same fence -- through `pageBusy.run`, by
 * `commitEdit` or `applyBlockToDoc` -- so an edit and a save can never be in
 * flight together: whichever is first covers the window and the other
 * cannot start *(user, 2026-09-02: "before the
 * parameter is ready or persistently saved, the user can't do anything")*.
 */
async function save() {
    if (!_cm || !_dir) return;
    return pageBusy.run(`Saving ${_fs.names.task} and ${_fs.names.request}\u2026`,
                        [], _save);
}

async function _save() {
    saidSave("");                       // the last result is not this one's
    const btn = $("ts-save");
    if (btn) btn.disabled = true;

    /* STEP 1 — the folder's current state is the SERVER's (`task-setup.md`
     * § 8): the save route saves it first, always, through the function prep
     * calls, and refuses the write when it cannot (`checkpointing.md` § 9). */
    setState(_mode === "handover" ? "handover" : "loaded", "Saving…", "");
    const answer = await ask("/api/task-setup/save", {
        method: "POST",
        // BOTH BUFFERS, as edited: each is read by its own reader at
        // the door, and written whole (`job-request.md` § 7) -- over the
        // files as this page read them, or not at all (§ 8).
        body:   { dest: _dir, text: bufferText("task"),
                  request_text: bufferText("request"),
                  read_as: _fs.readAs },
    });
    if (!answer.ok) {
        // Refused, not repaired — the server's own words (§ 7a); what its
        // checks said of the records stands in *Before Prep* (§ 2.3), which
        // said it before the click.
        saidSave("Not written — " + answer.error, "error");
        setState("refuse", "Not written", answer.error);
        refreshSave();
        return;
    }
    const body = answer.body;
    /* NOTHING TO SAVE (§ 8): the files already hold what the page sent --
     * nothing was saved or written, so the folder is not read again and a
     * Prep's answer stays where it is. */
    if (body.unchanged) {
        // ...AND WHAT THE PAGE HOLDS IS WHAT THE FOLDER HOLDS: the server,
        // the one reader of these records, read them as the files' own, so
        // the page holds no edit (§ 8).
        _disk = { task: bufferText("task"), request: bufferText("request") };
        _setDirty(edited());
        saidSave(body.said, "ok");
        setState("loaded", "Nothing to save", "");
        refreshSave();
        return;
    }
    // The hand-over's REMOVAL is the browser's, through the content-blind
    // file layer (`web/projects.md` § 1) -- the server writes task.json and
    // job-request.json because it owns their schemas, the way /api/structure/save owns the
    // sidecar, but moving bytes is this layer's job.  AFTER the write
    // succeeded: the reverse order loses the parameters if the write fails.
    const projects = window.molbuilder && window.molbuilder.projects;
    if (projects && body.handover_here
        && typeof projects.deleteEntry === "function") {
        const gone = await projects.deleteEntry(
            join(_dir, body.handover_name), false,
            { by: WRITER })
            .catch(() => null);
        if (!gone || gone.ok === false) {
            // The description is written and correct; a surviving hand-over is
            // untidy, not wrong, and § 6.5a says the description wins.
            console.warn(`[task-setup] ${_fs.names.task} written, but the hand-over `
                         + "could not be removed:", gone && gone.error);
        }
    }
    /* SAID THE MOMENT THE WRITE IS KNOWN TO HAVE SUCCEEDED.
     *
     * `loadFolder` re-reads the folder, the template values and the machine
     * record.  If any of that throws, `save` throws with it and everything
     * after is skipped -- the file is on disk and the page never says so.
     * The confirmation belongs to the write, so it is said before the
     * reload, and a reload failure is reported as its own thing. */
    /* THE FILES THE DOOR SAYS IT WROTE (`wrote`), never a name spelled
     * here. */
    const wrote = Array.isArray(body.wrote) && body.wrote.length
        ? body.wrote.join(" and ") : "the description";
    /* WHAT IT MEANS FOR WHAT HAS RUN (§ 8), in *Before Prep*, which
     * holds it while it stands. */
    const ran = Array.isArray(body.ran) && body.ran.length;
    saidSave("Saved " + wrote + " into this folder"
             + (body.saved ? " · " + body.saved : "")
             + ". Prep reads these files."
             + (ran ? " Before Prep says what this means for what has run."
                    : ""), "ok", ran ? "warn" : "ok");
    /* THE FOLDER CHANGED, said as a prep says it, so the history panel
     * shows the state just saved; this page re-reads below on its own. */
    if (projects && typeof projects.publishFolderChanged === "function") {
        projects.publishFolderChanged(_dir, WRITER);
    }

    // Re-open the folder: it is now a description.
    try {
        if (projects) await loadFolder(projects, _dir,
                                       { retire: true, saved: true });
    } catch (e) {
        saidSave("Saved " + wrote + " \u2014 but the page could "
                 + "not re-read the folder: " + ((e && e.message) || e)
                 + ".  What you see may be the previous state; reload.",
                 "warn");
        return;
    }
}

/* ---------- wiring ---------- */

function start(projects) {

    // WIRED BEFORE THE FOLDER LOADS, and independent of it: the
    // destination is a MACHINE setting, so it is neither gated on a
    // calculation being open nor reset when you pick a different one.
    wireChannels();

    // `getCurrentDir` is the public accessor; reading sessionStorage directly
    // would duplicate the sidebar's own key name in a second place.
    const startDir = typeof projects.getCurrentDir === "function"
        ? projects.getCurrentDir()
        : "";
    // THE MACHINES ARE ASKED FIRST: a folder's read waits on the list
    // before it shows the machine card (`loadFolder`).
    _machinesListed = loadMachines().catch(() => {});
    loadFolder(projects, startDir);

    // Directory changes arrive on onChange; a dblclick commit also lands on
    // onCommit.  Both carry `dir`, and this page cares about the folder only.
    /* A restore rewrites the folder while we are showing it -- same
     * selection, different bytes -- so re-read on the folder-changed
     * channel as well as on selection. */
    if (typeof projects.onFolderChanged === "function") {
        projects.onFolderChanged((ev) => {
            /* THIS PAGE'S OWN WRITE re-reads where it is made, once.  A
             * second read from here would escape a Save's fence and, landing
             * after the next edit, replace it with the disk's. */
            if (ev && ev.by === WRITER) return;
            const changed = (ev && ev.dir) || "";
            if (changed && _dir
                    && changed !== projects.folderKey(_dir)) return;   // not ours
            /* EDITS NOT YET SAVED ARE NEVER DROPPED BY ANOTHER WRITER
             * (`task-setup.md` § 2.1): kept, and the bar says the folder
             * changed -- Save refuses a file changed on disk (§ 8), and
             * the page read again is the person's to ask for. */
            if (_cm && edited()) {
                saidSave("This folder changed on disk since this page read "
                         + "it. What this page holds is not saved, and is "
                         + "kept. Save refuses a record changed on disk; "
                         + "reloading the page reads the folder as it is "
                         + "now, dropping what is not saved.", "warn");
                return;
            }
            // Another writer's change retires the prep answers.
            loadFolder(projects, _dir, { retire: true });
        });
    }
    /* THE SELECTION MOVING replaces the folder (`task-setup.md` § 2.1) --
     * not a publish naming the folder already shown: `onChange` fires once
     * on subscribe, the sidebar re-publishes the selection after every
     * re-list, and a file clicked in the folder publishes it too.  Each would
     * be a second read, and one landing after the person began typing would
     * replace the unsaved edit with the disk's.  The folder's FILES changing arrives on
     * the folder-changed channel above. */
    const moved = (sel) => {
        const dir = (sel && sel.dir) || "";
        if (dir !== _dir) loadFolder(projects, dir);
    };
    if (typeof projects.onChange === "function") projects.onChange(moved);
    if (typeof projects.onCommit === "function") projects.onCommit(moved);

    // The machine options are built from the server's records, so the
    // buttons (and their listeners) are wired inside loadMachines, asked
    // above.
    const addSetting = () => {
        const sel = $("ts-add-setting");
        if (!sel || !sel.value) return;
        // A row starts as ONE point -- a choice -- at the value IN FORCE
        // (the calculation's card, else the catalogue default); a setting
        // with no value in force starts EMPTY, the first point typed
        // (`task-setup.md` § 6.2b: blank until stated, nothing proposed).
        // THE FIRST POINT IS THE BOX'S: the value in force, offered there
        // when there is one, or what the person typed -- never a number
        // invented here (`task-setup.md` § 6.2a; the row was born at 1
        // for a valueless setting until 2026-10-19).
        const box = $("ts-add-setting-value");
        const first = String((box && box.value) || "").trim();
        if (!first) {
            setState("refuse", labelOf(sel.value) + " has no value in force",
                     "Type its first point in the box beside the setting, "
                     + "then add it.");
            return;
        }
        addPoint(sel.value, first);
        if (box) box.value = "";
        sel.value = "";
    };
    // PICKING A SETTING OFFERS ITS VALUE IN FORCE in the box (the
    // calculation's card, else the catalogue default), or leaves it blank
    // for the person to type.
    const pick = $("ts-add-setting");
    const firstBox = $("ts-add-setting-value");
    if (pick && firstBox) {
        pick.addEventListener("change", () => {
            const v = pick.value ? valueInForce(pick.value) : undefined;
            firstBox.value = v === undefined ? "" : String(v);
        });
    }
    const goBtn = $("ts-add-setting-go");
    if (goBtn) goBtn.addEventListener("click", addSetting);
    const addBtn = $("ts-add-stage");
    if (addBtn) addBtn.addEventListener("click", addStage);
    const colBtn = $("ts-add-col-go");
    if (colBtn) colBtn.addEventListener("click", () => {
        const sel = $("ts-add-col");
        if (sel && sel.value) { addColumn(sel.value); sel.value = ""; }
    });
    const saveBtn = $("ts-save");
    if (saveBtn) saveBtn.addEventListener("click", save);
    refreshSave();
}

/* WAIT for the sidebar, never read it.
 *
 * `web/projects.md` § 1: *"A tab waits for it with
 * `runtime.whenReady("projects")` instead of polling."*  The sidebar is a
 * `type=module` script, so its deferred initialisation has NOT run at
 * DOMContentLoaded -- reading `window.molbuilder.projects` there finds
 * `undefined`.  That is what the runtime registry exists to prevent.
 */
function boot() {
    for (const list of [COLUMNS, SWEEP, PRESETS]) list.onChange(_listsChanged);
    const rt = window.molbuilder && window.molbuilder.runtime;
    if (rt && typeof rt.whenReady === "function") {
        rt.whenReady("projects").then(start).catch((e) => {
            const col = $("ts-main");
            if (col) col.removeAttribute("aria-busy");
            setState("refuse", "The projects sidebar did not load",
                     "This page follows the sidebar's selected folder, so it "
                     + "cannot read anything without it. "
                     + (e && e.message ? e.message : ""));
        });
        return;
    }
    // No runtime at all is a page-assembly fault, not a timing one.
    setState("refuse", "The page did not assemble",
             "molbuilder-runtime.js must load before every other script.");
}

/* ---------- which channels this calculation reports to ---------- */
/*
 * NAMES ONLY.  The address and the key live on the This-machine tab, where
 * they are a fact about the box rather than about a calculation
 * (`this-machine.md` 1); this card writes the job request's `notify` and
 * nothing else.
 *
 * The three states of `notify.channels` are three states of this control,
 * and they are not collapsible (`run-reports.md` 3.0):
 *
 *   the "every channel" box ticked  -> ["*"], and the job request uses
 *                                      whatever is set up wherever it lands
 *   some names ticked               -> ["those"]
 *   the box clear and none ticked   -> [], which means send nowhere
 */

//: What this machine has, from `GET /api/notify/channels`.  Names and
//: evidence; the route hands out nothing else, so there is nothing here to
//: leak.  Empty until it answers, and an empty list is a real answer.
let _machineChannels = [];
//: Has the server answered yet?  Distinct from "the list is empty", and the
//: distinction is visible: before the answer, a name in the description
//: cannot be called missing, and painting it as missing would flash a
//: warning about a channel that is in fact set up.
let _channelsKnown = false;
//: Why the server could not say which channels it has, in its words --
//: `""` once it has said: a list that could not be read is not an empty one.
let _channelsWhy = "";

/* WHAT A REPORT OF THIS CALCULATION MAY CARRY -- asked of the server, which
 * answers from the one declaration (`report_fields`, `job-request.md` § 3.5): the
 * fields a run of this engine and kind can state, in the wire's own names
 * (`run-reports.md` § 4.1a), with the words to offer each by.  The page keeps
 * no list: the same table checks the description at save and travels beside
 * the job to the monitor.
 *
 * THE CALCULATION'S NAME IS NOT HERE, on purpose: it is always sent, so
 * offering a box for it would be offering a choice that does not exist. */
/** The ticked report fields, or `null` for "every field it can work out".
 *  Same two-state shape as `channelSelection`, for the same reason. */
function reportSelection() {
    const all = $("ts-report-all");
    if (all && all.checked) return null;
    const host = $("ts-report-items");
    if (!host) return null;
    if (REPORT_FIELDS.current() === null) {
        // NOT KNOWN which fields apply: the job request's own list stands.
        // A card that could not ask must not rewrite what it was told.
        const r = currentRecord("request");
        const n = r && r.notify;
        return n ? _everyOrThese(n.report) : null;
    }
    // ORDER IS THE VOCABULARY'S, not the DOM's -- two people who ticked the
    // same boxes must write the same file.
    const on = new Set(Array.from(host.querySelectorAll("input[type=checkbox]"))
                            .filter(b => b.checked).map(b => b.value));
    return REPORT_FIELDS.current().map(f => f.name).filter(k => on.has(k));
}

/** Paint one tick per report field. */
function paintReportTicks(chosen) {
    const host = $("ts-report-items");
    if (!host) return;
    const named = Array.isArray(chosen) ? chosen : null;
    const all = $("ts-report-all");
    const picking = !(all && all.checked);
    host.textContent = "";
    for (const { name: key, offered_as: label } of (REPORT_FIELDS.current() || [])) {
        const id = "ts-rep-" + key;
        const row = document.createElement("label");
        row.className = "ts-notify-opt";
        row.setAttribute("for", id);
        const box = document.createElement("input");
        box.type = "checkbox";
        box.id = id;
        box.value = key;
        box.disabled = !picking;
        // When the job request names no list, every box reads ticked -- which
        // is the truth: absent means every field.
        box.checked = named === null ? true : named.indexOf(key) !== -1;
        box.addEventListener("change", () => {
            applyNotifyToDoc();
            paintReportNote();
            refreshSave();
        });
        const span = document.createElement("span");
        span.textContent = label;
        span.title = key;
        row.appendChild(box);
        row.appendChild(span);
        host.appendChild(row);
    }
}

/** One line saying what a message will actually carry. */
function paintReportNote() {
    const note = $("ts-report-note");
    if (!note) return;
    const sel = reportSelection();
    // THE NAME IS NAMED, every time, because it is the part that is not a
    // choice and the part a person most needs to know is there.
    if (REPORT_FIELDS.current() === null && sel !== null) {
        note.replaceChildren(codeWords((REPORT_FIELDS.failed
            || "the " + REPORT_FIELDS.name + " is not known yet")
            + "; the description's own list ("
            + (sel.join(", ") || "none") + ") is kept as it is."));
    } else if (sel === null) {
        note.textContent = "Each message: this calculation's name and job id,"
            + " the state, and every field the monitor can work out.";
    } else if (!sel.length) {
        note.textContent = "Each message: this calculation's name and job id,"
            + " the state, and the one-line summary \u2014 no field grid.";
    } else {
        const labels = (REPORT_FIELDS.current() || [])
            .filter(f => sel.indexOf(f.name) !== -1)
            .map(f => f.offered_as.toLowerCase());
        note.textContent = "Each message: this calculation's name and job id,"
            + " the state, plus " + labels.join(", ") + ".";
    }
}

/** The names ticked right now, or `null` for "every channel". */
function channelSelection() {
    const all = $("ts-notify-all");
    if (all && all.checked) return null;
    const host = $("ts-notify-channels");
    if (!host) return null;
    return Array.from(host.querySelectorAll("input[type=checkbox]"))
        .filter(b => b.checked)
        .map(b => b.value);
}

/** Paint one tick per channel: this machine's, plus any the job request
 *  names that this machine does not have.
 *
 *  THE MISSING ONES ARE SHOWN, NOT HIDDEN.  That is the travelling case --
 *  a description written at a desk and opened on a cluster -- and it is the
 *  one worth seeing BEFORE submitting, because a channel that resolves to
 *  nothing is silent by design.
 */
function paintChannelTicks(chosen) {
    const host = $("ts-notify-channels");
    if (!host) return;
    const have = _machineChannels.map(c => c.name);
    const named = Array.isArray(chosen) ? chosen : [];
    const every = have.concat(named.filter(n => have.indexOf(n) === -1));
    const all = $("ts-notify-all");
    const picking = !(all && all.checked);

    host.textContent = "";
    if (!every.length) {
        // A LIST THAT COULD NOT BE READ is said under it (`ts-reports-note`),
        // never as none set up.
        if (_channelsWhy) return;
        const p = document.createElement("p");
        p.className = "hint";
        p.textContent = _channelsKnown
            ? "No channels are set up on this machine yet — a run still "
              + "reports nowhere until one is."
            : "Asking this server which channels it has\u2026";
        host.appendChild(p);
        return;
    }
    for (const name of every) {
        const known = _machineChannels.find(c => c.name === name);
        const id = "ts-ch-" + name;
        const label = document.createElement("label");
        label.className = "ts-notify-opt";
        label.setAttribute("for", id);
        const box = document.createElement("input");
        box.type = "checkbox";
        box.id = id;
        box.value = name;
        box.checked = Array.isArray(chosen) ? named.indexOf(name) !== -1 : true;
        box.disabled = !picking;
        box.addEventListener("change", () => {
            applyNotifyToDoc();
            paintNotifyNote();
        });
        const text = document.createElement("span");
        text.textContent = name + " ";
        const sub = document.createElement("span");
        sub.className = "ts-notify-sub";
        if (!known && !_channelsKnown) {
            sub.textContent = "asking this server about it\u2026";
        } else if (!known && _channelsWhy) {
            sub.textContent = "this server could not be asked about it";
            tone(sub, "error");
        } else if (!known) {
            sub.textContent = "named here, but not set up on this machine — "
                + "nothing is sent there from this box";
            tone(sub, "error");
        } else if (known.tested_ok === true) {
            sub.textContent = known.kind + ", reached when last tested";
        } else if (known.tested_ok === false) {
            sub.textContent = known.kind + ", failed when last tested";
            tone(sub, "error");
        } else {
            sub.textContent = known.kind + ", never tested";
        }
        text.appendChild(sub);
        label.appendChild(box);
        label.appendChild(text);
        host.appendChild(label);
    }
}

/** Ask this server what it can report to.  **Names, never secrets** -- and
 *  that is enforced at the route, not here (`notify_setup.py::_row`). */
async function loadChannelNames() {
    if (!$("ts-notify-channels")) return;
    const answer = await ask("/api/notify/channels");
    // KNOWN, in the sense that asking is over.  A page that stayed in
    // "asking..." after a failed request would look like it was still
    // trying, which is the one thing it is certainly not doing.
    _channelsKnown = true;
    const note = $("ts-reports-note");
    if (answer.ok) {
        _machineChannels = Array.isArray(answer.body.channels)
            ? answer.body.channels : [];
        _channelsWhy = "";
        if (note) {
            note.textContent = _machineChannels.length ? "" :
                "Nothing is set up on this machine — add a channel on the "
                + "This machine tab and it appears here.";
            tone(note, _machineChannels.length ? null : "error");
        }
    } else {
        // A REFUSAL IS NOT "NOTHING SET UP": said, in the server's words.
        _machineChannels = [];
        _channelsWhy = answer.error;
        if (note) {
            note.replaceChildren(codeWords("This machine's channels could "
                + "not be read: " + answer.error));
            tone(note, "error");
        }
    }
    readNotifyFromRequest(currentRecord("request"), currentRecord("task"));
}

/** Record ``which`` as its buffer holds it, or `null` when the buffer holds
 *  no valid JSON. */
function currentRecord(which) {
    if (!_docs) return null;
    try {
        const t = JSON.parse(bufferText(which));
        return (t && typeof t === "object") ? t : null;
    } catch (e) {
        return null;
    }
}

function wireChannels() {
    const all = $("ts-notify-all");
    if (all) {
        all.addEventListener("change", () => {
            // REPAINT FIRST, then write.  `applyNotifyToDoc` asks
            // `channelSelection` again, and what that reads is the set of
            // boxes now in the DOM -- which this repaint is what creates.
            // Writing first would record the tick set from before the
            // toggle, so turning "every channel" off would write the
            // previous answer rather than the new one.
            paintChannelTicks(channelSelection());
            applyNotifyToDoc();
            paintNotifyNote();
        });
    }
    const repAll = $("ts-report-all");
    if (repAll) {
        repAll.addEventListener("change", () => {
            // Same order and the same reason as above: the repaint is what
            // creates the boxes `reportSelection` then reads.
            paintReportTicks(reportSelection());
            applyNotifyToDoc();
            paintReportNote();
            refreshSave();
        });
    }
    paintReportTicks(null);
    paintReportNote();
    loadChannelNames();
}

if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot, { once: true });
} else {
    boot();
}
