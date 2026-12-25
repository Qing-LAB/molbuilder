/* The frame-set card — a citation's frames as the set stores them, for
 * every page that shows a citation (the Transport tab's junction card, Task
 * setup's echo, the Results tab's report).
 *
 * Contract: docs/engines/transport-tab.md § 2 ("A frame set's rows, as it
 *           stores them"); docs/model/structure.md § 2.2f (the rows as
 *           written).
 * Data:     the server's `frame_set` — `{n_frames, definition, said}`,
 *           transport's answer (`frame_average.answer`): the structure's
 *           rows and the frames' columns as stored, each its name, value and
 *           unit, what is said of the weights, and `said`, transport's words
 *           of the citation (a calculation's pair no longer as pinned).
 *           The card keeps no list of names and interprets no row: what a
 *           row means is the set's own (the user, 2026-11-26).
 * Owns:     lib/frameset/card.css.
 *
 * NEVER:
 *   - work out a number. Every value is the answer's, as stored.
 *   - put a row in other words, give it a meaning, or say what made the
 *     frames or where they came from — transport does the transport
 *     calculation, and that is all.
 *   - number a frame on its own: the frame bar's numbers, through MolView's
 *     one translation (`toDisplay`, model/atom-index.md § 1).
 */
import { toDisplay } from "/static/lib/molview/index.js";

/** A value as it reads on the card: a whole number whole, any other number
 *  to six significant figures, anything else as written, and a dash where a
 *  frame states none. */
function _fmt(v) {
    if (v === null || v === undefined) return "—";
    if (typeof v !== "number") return String(v);
    return Number.isInteger(v) ? String(v) : String(Number(v.toPrecision(6)));
}

/** A unit as a page shows it: none for the dimensionless one. */
function _unit(u) {
    return u && u !== "1" ? u : "";
}

/** A warning line -- transport's words, drawn as the server's
 *  (`web/ui-contract.md` § 12.1) -- in the warning tone every surface gives
 *  a warning (§ 5, `status.tone`). */
function _warning(mb, words) {
    const p = mb.dom.wordsEl("p", "frameset-line", "Warning: " + words);
    mb.status.tone(p, "warn");
    return p;
}

/** A row's name with its unit, as stored: ``name (unit)``, or the name
 *  alone where it states none or the dimensionless one. */
function _named(name, unit) {
    const u = _unit(unit);
    return u ? name + " (" + u + ")" : name;
}

/**
 * Draw ``frameSet`` into ``host``: its count, the structure's rows as the
 * set stores them -- a table of each row's name, value and unit -- and a
 * table, a row per frame, numbered as the frame bar numbers them, a column
 * per row the frames state, under its stored name and unit; what is said
 * of the weights and of the citation beneath. For frames stating no rows
 * -- a calculation composed before 2.86.0, whose frames a citation now
 * refuses -- their count alone, the report's average saying why it has
 * none; for one structure, nothing (the host hidden).
 */
export function renderFrameSet(host, frameSet) {
    if (!host) return;
    host.replaceChildren();
    // A CITATION THAT DOES NOT READ draws nothing here: the page that shows
    // the citation says why, once (`task-setup.md` § 3, its facts' row).
    const n = frameSet && frameSet.n_frames != null ? Number(frameSet.n_frames) : 1;
    host.hidden = !(n > 1);
    if (host.hidden) return;
    // ITS PAGE'S ELEMENT BUILDERS AND STATUS WRITER (`lib/dom.js`,
    // `lib/status.js`), each page's one copy, loaded by its header.
    const mb = host.ownerDocument.defaultView.molbuilder;
    const el = mb.dom.el;
    const def = frameSet.definition;
    // WHAT TRANSPORT SAYS OF THE CITATION -- a calculation's pair no longer
    // as its record pinned it -- under whatever the card shows.
    const citationSaid = () => {
        for (const w of frameSet.said || []) {
            host.appendChild(_warning(mb, w));
        }
    };
    host.appendChild(el("p", "frameset-line", n + " frames"));
    if (!def) {
        citationSaid();
        return;
    }
    // THE SET'S ROWS, AS STORED: name, value, unit -- in the order the set
    // writes them, none put in other words.
    if (def.structure.length) {
        const rows = el("table", "num-table frameset-rows");
        const head = el("tr");
        for (const h of ["Name", "Value", "Unit"]) {
            head.appendChild(el("th", null, h));
        }
        rows.appendChild(el("thead")).appendChild(head);
        const body = rows.appendChild(el("tbody"));
        for (const r of def.structure) {
            const tr = el("tr");
            tr.appendChild(el("td", "frameset-name", r.name));
            tr.appendChild(el("td", "frameset-value", _fmt(r.value)));
            tr.appendChild(el("td", "frameset-unit", _unit(r.unit)));
            body.appendChild(tr);
        }
        host.appendChild(rows);
    }
    const table = el("table", "num-table frameset-table");
    const head = el("tr");
    head.appendChild(el("th", null, "Frame"));
    for (const c of def.columns) {
        head.appendChild(el("th", null, _named(c.name, c.unit)));
    }
    table.appendChild(el("thead")).appendChild(head);
    const body = table.appendChild(el("tbody"));
    def.frames.forEach((values, f) => {
        const tr = el("tr");
        tr.appendChild(el("td", "frameset-frame", String(toDisplay(f))));
        values.forEach((v) => tr.appendChild(el("td", null, _fmt(v))));
        body.appendChild(tr);
    });
    host.appendChild(table);
    // HOW THE WEIGHTS BREAK THEIR RULE, where they do -- a frame with none,
    // a sum off 1 -- and WHAT IS SAID OF THE CITATION.
    for (const w of def.warnings || []) {
        host.appendChild(_warning(mb, w));
    }
    citationSaid();
}
