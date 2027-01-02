/* The Run panel -- what ran, with what, and how it went
 * (`web/results.md` § 3a).
 *
 * A viewer shows a FILE; this shows the RUN the folder's files came from:
 * the record `/api/results/dir` composes for a run folder (`model/parse.md`
 * § 5d), which the picker carries in its selection event.  It is not a
 * presenter -- no file picks it -- and `results/viewer.js` does not know it
 * (§ 1: the controller picks, disposes and mounts).
 *
 * GENERIC, SO A NEW FACT IS A LABEL.  The panel knows no engine and no kind
 * of calculation: it walks the record's parts and renders each field through
 * FIELDS, one table of labels and formatters keyed by the field's name.  A
 * field the record leaves out leaves no row (§ 5d.1a: not stated, so not
 * shown); a field the table has no label for shows under its own name, so
 * nothing the record states is hidden, and its label is the whole change.
 *
 * A RUN OF POINTS' ROOT, or a stage's folder whose newest run is one, has
 * no record of its own: the panel shows its point
 * at work -- the run of points' view the scan carries (`points`, § 3a) --
 * under the run's count, the point named in the page's one wording
 * (`lib/results/point-words.js`).
 *
 * RE-READ WITH THE DIRECTORY, never on a timer: the picker's scan is the one
 * source (§ 2.1) -- the switch of the run's messages too, until the panel's
 * own switch answers, whose state is the server's.  Hidden where there is no record -- a container
 * that is no stage's folder with a run, a folder
 * with no run in it -- and from the moment the panel is bound to another
 * folder until that folder's scan lands: a scan that fails announces
 * nothing, and the previous folder's record must not stand under the new
 * one.
 */

import { runPointWords } from "/static/lib/results/point-words.js";
import { ask } from "../server.js";
import { mountLoad } from "/static/lib/results/run-load.js";

const NS = window.molbuilder || {};
const C = NS.constants || {};

/* ---- formatters ------------------------------------------------------ */

const num = (v) => (v === null || v === undefined || v === "" ? NaN : Number(v));

/** A length of time, as every page says one (`lib/time-ago.js`,
 *  `ui-contract.md` § 4). */
function duration(v) {
    return NS.timeSpan(v) || String(v);
}

/** A measured figure in seconds, in the one spelling the SCF line shares
 *  (`lib/time-ago.js`). */
function seconds(v) {
    const said = NS.measuredSeconds(v);
    return said ? said + " s" : String(v);
}

function pct(v) {
    const n = num(v);
    return isFinite(n) ? `${Math.round(n * 10) / 10} %` : String(v);
}

/** An ISO time with a zone, stated in UTC as it was written. */
function utc(v) {
    const s = String(v);
    const z = /(Z|[+-]00:?00)$/.test(s);
    return s.replace("T", " ").replace(/(Z|[+-]00:?00)$/, "") + (z ? " UTC" : "");
}

/** An instant in epoch seconds, stated in UTC as `utc` states one. */
function epochUtc(v) {
    const n = num(v);
    return isFinite(n) ? utc(new Date(n * 1000).toISOString().replace(/\.\d+Z$/, "Z"))
                       : String(v);
}

/** The node's own clock, which the output writes with no zone. */
function local(v) {
    return String(v).replace("T", " ");
}

function yesno(v) {
    return v === true ? "yes" : v === false ? "no" : String(v);
}

function words(v) {
    if (v === null || v === undefined) return "";
    if (Array.isArray(v)) return v.map(words).join(", ");
    if (typeof v === "object") {
        return Object.keys(v).map((k) => `${k} ${words(v[k])}`).join("; ");
    }
    return String(v);
}

function build(v) {
    if (!v || typeof v !== "object") return words(v);
    const on = [], off = [], said = [];
    Object.keys(v).forEach((k) => {
        if (v[k] === true) on.push(k);
        else if (v[k] === false) off.push(k);
        else said.push(words(v[k]));
    });
    return [said.join(" · "),
            on.length ? "with " + on.join(", ") : "",
            off.length ? "without " + off.join(", ") : ""]
        .filter(Boolean).join("; ");
}

function machine(v) {
    if (!v || typeof v !== "object") return words(v);
    // THE NODE'S MEMORY IN THE SERVER'S WORDS (`mem_gb_words`, the one
    // spelling of a size).
    return [v.node,
            v.cores !== undefined ? `${v.cores} logical cores` : "",
            v.mem_gb_words || "",
            v.gpu].filter(Boolean).join(" · ");
}

function gathered(v) {
    if (!Array.isArray(v)) return words(v);
    // EACH IN THE SERVER'S WORDS, the one composer's (`said`).
    return v.map((g) => (g && typeof g === "object"
                         ? String(g.said) : String(g))).join("\n");
}

function force(v) {
    const n = num(v);
    return isFinite(n) ? `${+n.toPrecision(4)} eV/Å` : String(v);
}

/** The stress in the (x, y) plane, each component under the name the
 *  record gives it, in the order it gives them (`stress_in_plane_kbar`,
 *  `[[name, kbar], ...]`, the tensor's one order), as the engine printed
 *  it, in kbar. */
function inPlane(components) {
    return components.map(([name, kbar]) => `${name} ${kbar}`).join(" · ")
        + " kbar";
}

const MONO = "mono";

/* ---- the one table ---------------------------------------------------- *
 * Keyed by the field's NAME, in the order a person asks: its position here
 * is the row's position.  `mono` marks a value that is a path, a command or
 * a hash.  A field `computation` groups by (engine, solver, ...) is a
 * heading.  `PHASED` names the fields a phase's name is appended to. */
const FIELDS = {
    // computation's groups
    engine:   { label: "Engine" },
    solver:   { label: "Solver" },
    host:     { label: "Host and environment" },
    launch:   { label: "Launch" },
    time:     { label: "Time" },
    memory:   { label: "Memory and use" },
    exit:     { label: "Exit" },
    // engine
    program:  { label: "Program" },
    version:  { label: "Version" },
    build:    { label: "Build", fmt: build },
    binary:   { label: "Binary", style: MONO },
    // solver
    algorithm:       { label: "Algorithm" },
    elpa_gpu:        { label: "ELPA on the GPU" },
    diag_blocksize:  { label: "Block size" },
    distribution:    { label: "Process grid" },
    parallel_over_k: { label: "Parallel over k-points" },
    // host
    hostname:              { label: "Host" },
    user:                  { label: "User" },
    machine:               { label: "Machine", fmt: machine },
    node_phys_cores:       { label: "Physical cores" },
    node_sockets:          { label: "Sockets" },
    node_cores_per_socket: { label: "Cores per socket" },
    conda_env:             { label: "Environment" },
    python:                { label: "Python", style: MONO },  // a version, or an interpreter
    cwd:                   { label: "Working directory", style: MONO },
    // launch
    mode:           { label: "Launched" },
    // A NULL IS AN ANSWER here (`job-contracts.md` § 6.1): a run here has
    // no job id and no queue.
    job_id:         { label: "Job id", none: "none -- run here" },
    placed_on:      { label: "Placed on", none: "no queue -- run here" },
    // A RUN A SEQUENCE OF GROUPS' JOB SENT names that sequence -- its job
    // the sequence's (execution/job-system.md § 6.0); null for a run its
    // launch sent itself.
    sequence:       { label: "Sent by the sequence", style: MONO,
                      none: "none -- its launch sent it" },
    ranks_asked:    { label: "Ranks asked" },
    ranks:          { label: "Ranks the engine ran on" },
    threads:        { label: "Threads per rank" },
    threads_engine: { label: "Threads the engine used" },
    command:        { label: "Command", fmt: (v) => (Array.isArray(v) ? v.join(" ") : String(v)), style: MONO },
    launched_at:    { label: "Launched at", fmt: utc },
    // WHAT A RUN CONTINUED FROM -- none said in the server's words, the one
    // composer's (`continued_from_none`, execution/job-system.md § 5.4);
    // a point's: taken over, continued from its own last run's point, or
    // started from a point of its run, each stated only where a record says
    // it (execution/runs-of-points.md § 1.2).
    continued_from:  { label: "Continued from", style: MONO },
    taken_over_from: { label: "Taken over from", style: MONO },
    started_from:    { label: "Started from", style: MONO },
    // time -- the job's start and its limit, as its session log states
    // them (`run-reports.md` § 2.1b)
    job_started_wall_clock_s: { label: "Job started", fmt: epochUtc },
    job_limit_elapsed_s:      { label: "Time limit", fmt: duration },
    run_start_local:  { label: "Started (the node's clock)", fmt: local },
    run_end_local:    { label: "Ended (the node's clock)", fmt: local },
    engine_elapsed_s: { label: "Engine wall time", fmt: duration },
    s_per_iter:       { label: "Seconds per SCF iteration", fmt: seconds },
    iters_measured:   { label: "SCF iterations timed" },
    rows:             { label: "SCF iterations logged" },
    // TBtrans's loop in its one sentence (a transmission), and when its
    // estimate was made while one stands (model/parse.md § 5d.1b, § 5d.5)
    progress:         { label: "TBtrans's loop" },
    estimated_at:     { label: "Estimated at", fmt: utc },
    // memory -- each figure said in the server's words (`_words`)
    mem_peak_gb:     { label: "Peak memory" },
    mem_limit_gb:    { label: "Memory limit" },
    mem_peak_from:   { label: "Peak read from" },
    mem_basis:       { label: "Memory measured on" },
    cpu_mean_pct:    { label: "Mean CPU use", fmt: pct },
    gpu_sm_mean_pct: { label: "Mean GPU use", fmt: pct },
    util_basis:      { label: "Use measured from" },
    basis_said:      { label: "Each % a fraction of" },
    // exit
    code: { label: "Exit code" },
    at:   { label: "Exited at" },
    said: { label: "What the exit record says" },
    // deck
    path:          { label: "File", style: MONO },
    sha256:        { label: "SHA-256", style: MONO },
    current:       { label: "Still the stage's deck",
                     fmt: (v) => (v === false
                                  ? "no — the stage's deck has changed since this ran"
                                  : yesno(v)) },
    gathered_from: { label: "Gathered from", fmt: gathered },
    // load -- the run's samples file, and how many samples it holds
    samples_file:  { label: "Samples file", style: MONO },
    samples:       { label: "Samples" },
};

/** Fields stated per phase as `<name>_<phase>` (`time.s_per_iter_negf`). */
const PHASED = ["s_per_iter", "iters_measured", "rows"];

const RANK = Object.keys(FIELDS);

/** `{label, fmt, style, rank}` for a field's name -- a phase's field under
 *  its base's label, the phase in the run's words (`phaseWords`, the record's
 *  `verdict.phase_words`), an unknown field under its own name. */
function describe(name, phaseWords) {
    if (FIELDS[name]) return { ...FIELDS[name], rank: RANK.indexOf(name) };
    for (const base of PHASED) {
        if (name.startsWith(base + "_") && FIELDS[base]) {
            const phase = name.slice(base.length + 1);
            const said = (phaseWords || {})[phase] || phase;
            return { ...FIELDS[base], label: `${FIELDS[base].label} (${said})`,
                     rank: RANK.indexOf(base) + 0.5 };
        }
    }
    return { label: name, rank: RANK.length };
}

function ordered(part) {
    return Object.keys(part).sort((a, b) => {
        const ra = describe(a).rank, rb = describe(b).rank;
        return ra !== rb ? ra - rb : a.localeCompare(b);
    });
}

/* ---- DOM ---------------------------------------------------------------- */

/* The one element builder the Results tab shares, `lib/dom.js` -- a classic
 * script, so it has run before this module does. */
function el(tag, cls, text) {
    return NS.dom.el(tag, cls, text);
}

/* THE ONE STATE CHIP (`lib/state-chip.js`). */
function chip(state) {
    return NS.stateChip(state);
}

/* A FIELD'S NONE IN THE SERVER'S WORDS: `<field>_none` beside it, said in
 * its field's row. */
const NONE = "_none";
/* A FIELD IN THE SERVER'S WORDS: `<field>_words` beside it -- a size by the
 * one spelling of a size, a switch by the catalogue's *on* / *off* -- said
 * in its field's row in place of its value. */
const WORDS = "_words";

/** One field as a row: its label, its value through its formatter -- or the
 *  server's words for it, `said`, where it sends them. */
function row(name, value, none, said, phaseWords) {
    const d = describe(name, phaseWords);
    const r = el("div", "rp-row");
    r.appendChild(el("span", "rp-key", d.label));
    // A FIELD WHOSE NULL IS AN ANSWER says it -- the server's words where
    // it sends them, else the panel's (`none`); any other null is an empty
    // cell.
    const cls = "rp-val" + (d.style === MONO ? " rp-mono" : "");
    if (value === null && none) {
        // THE SERVER'S SENTENCE, drawn as one (ui-contract.md § 12.1).
        r.appendChild(NS.dom.wordsEl("span", cls, none));
        return r;
    }
    const text = said !== undefined ? String(said)
        : (value === null && d.none) ? d.none
        : (d.fmt ? d.fmt(value) : words(value));
    r.appendChild(el("span", cls, text));
    return r;
}

/** A part of the record as rows -- a nested part with no formatter of its
 *  own as a group under its heading; a phase named in the run's words
 *  (``phaseWords``). */
function rows(part, phaseWords) {
    const box = el("div", "rp-rows");
    ordered(part).forEach((name) => {
        // SAID IN ITS FIELD'S ROW.
        if (name.endsWith(NONE) && name.slice(0, -NONE.length) in part) return;
        if (name.endsWith(WORDS) && name.slice(0, -WORDS.length) in part) return;
        const v = part[name];
        if (v && typeof v === "object" && !Array.isArray(v) && !describe(name).fmt) {
            const g = el("div", "rp-group");
            g.appendChild(el("h4", "rp-group-title",
                             describe(name, phaseWords).label));
            g.appendChild(rows(v, phaseWords));
            box.appendChild(g);
        } else {
            box.appendChild(row(name, v, part[name + NONE],
                                part[name + WORDS], phaseWords));
        }
    });
    return box;
}

function section(title) {
    const s = el("section", "rp-section");
    s.appendChild(el("h3", "rp-section-title", title));
    return s;
}

/* ---- the closed line ----------------------------------------------------- */

/** A phase's convergence, the phase in the run's words (the record's
 *  `verdict.phase_words`; one it gives none for, as written). */
function phaseConverged(phase, ok, words) {
    const said = (words || {})[phase] || phase;
    return ok === true ? `${said} SCF converged`
         : ok === false ? `${said} SCF did not converge`
         : `${said} SCF: no verdict yet`;
}

/** WHEN THE JOB STARTED AND ITS TIME LIMIT (§ 3a): *started 2h ago*, then,
 *  while the run runs, what its job has *left of its 4h time limit* -- the
 *  limit counted from the job's start (`run-reports.md` § 2.1b), at each
 *  drawing -- *its 4h time limit reached* past it; once it ended, what the
 *  engine *took of* it, or, a run stopped before the engine's wall was
 *  written, *its 4h time limit*; a run told no wall, *no time limit*.  A
 *  session log that states no start says the engine's wall time alone. */
function timeParts(time, state) {
    const started = time.job_started_wall_clock_s, limit = time.job_limit_elapsed_s;
    const took = time.engine_elapsed_s;
    if (started === undefined) return took !== undefined ? [duration(took)] : [];
    const parts = [`started ${NS.timeAgo(started)}`];
    const ofLimit = limit !== undefined ? ` of its ${duration(limit)} time limit` : "";
    if (state === "running") {
        if (limit === undefined) parts.push("no time limit");
        else {
            const left = Number(started) + Number(limit) - Date.now() / 1000;
            parts.push(left > 0 ? `${duration(left)} left${ofLimit}`
                                : `its ${duration(limit)} time limit reached`);
        }
    } else if (took !== undefined) {
        parts.push(`took ${duration(took)}${ofLimit}`
                   + (limit === undefined ? ", no time limit" : ""));
    } else {
        parts.push(limit !== undefined ? `its ${duration(limit)} time limit`
                                       : "no time limit");
    }
    return parts;
}

function summary(rec) {
    const comp = rec.computation || {};
    const eng = comp.engine || {}, launch = comp.launch || {}, time = comp.time || {};
    const verdict = rec.verdict || {};
    const parts = [];
    const name = [eng.program, eng.version].filter(Boolean).join(" ");
    if (name) parts.push(name);
    const ranks = launch.ranks !== undefined ? launch.ranks : launch.ranks_asked;
    const threads = launch.threads_engine !== undefined ? launch.threads_engine : launch.threads;
    if (ranks !== undefined) {
        parts.push(`${ranks} rank${Number(ranks) === 1 ? "" : "s"}`
                   + (Number(threads) > 1 ? ` × ${threads} threads` : ""));
    } else if (threads !== undefined) {
        parts.push(`${threads} thread${Number(threads) === 1 ? "" : "s"}`);
    }
    parts.push(...timeParts(time, verdict.state));
    if (verdict.ended) parts.push(verdict.ended);
    Object.keys(verdict.converged || {}).forEach((p) => {
        parts.push(phaseConverged(p, verdict.converged[p],
                                  verdict.phase_words));
    });
    // "No findings" only where a row was compared: a run that has not read
    // its deck yet has asked values and nothing to hold them against.
    const findings = (verdict.findings || []).length;
    const compared = ((rec.setup || {}).rows || []).some((r) => "differs" in r);
    if (findings) parts.push(`${findings} finding${findings === 1 ? "" : "s"}`);
    else if (compared) parts.push("no findings");
    return parts;
}

/* ---- the four sections -------------------------------------------------- */

function verdictSection(rec) {
    const v = rec.verdict || {};
    const s = section("Verdict");
    const head = el("p", "rp-verdict");
    if (v.state) head.appendChild(chip(v.state));
    if (v.detail && v.detail !== v.state) head.appendChild(NS.dom.wordsEl("span", "rp-detail", v.detail));
    s.appendChild(head);
    const box = el("div", "rp-rows");
    const line = (label, text, cls) => {
        const r = el("div", "rp-row");
        r.appendChild(el("span", "rp-key", label));
        r.appendChild(el("span", "rp-val" + (cls ? " " + cls : ""), text));
        box.appendChild(r);
    };
    if (v.ended) line("Ended", v.ended);
    Object.keys(v.converged || {}).forEach((p) => line("Converged",
        phaseConverged(p, v.converged[p], v.phase_words)));
    // THE LAST STEP'S FORCES AND STRESS, or why a TranSIESTA device has
    // none (`model/parse.md` § 5d.6).
    if (v.forces_not_computed) line("Forces", v.forces_not_computed);
    if (v.max_force_free_ev_ang !== undefined) {
        line("Max force", [`${force(v.max_force_free_ev_ang)} on the free atoms`,
                           v.max_force_held_ev_ang !== undefined
                               ? `${force(v.max_force_held_ev_ang)} on the held atoms` : ""]
            .filter(Boolean).join("; "));
    }
    if (v.stress_in_plane_kbar) line("Stress in the (x, y) plane", inPlane(v.stress_in_plane_kbar));
    (v.findings || []).forEach((f) => line("Finding", f.text || words(f), "tone warn"));
    if (box.childNodes.length) s.appendChild(box);
    return s;
}

/** One cell of the setup table: a value, a block's rows, one answer per
 *  keyword, or every reading of a key read to several values. */
function cell(v) {
    if (v === null || v === undefined) return "";
    if (Array.isArray(v)) {
        return v.map((r) => (Array.isArray(r) ? r.join(" ") : String(cell(r)).trim())).join("\n");
    }
    if (typeof v === "object") {
        if (Array.isArray(v.readings)) return v.readings.map(cell).join("\n");
        if ("value" in v) return String(v.value);
        return Object.keys(v).map((k) => `${k} ${cell(v[k])}`).join("\n");
    }
    return String(v);
}

function setupSection(rec) {
    const st = rec.setup || {};
    const s = section("Setup");
    if (st.rows) {
        const t = el("table", "rp-table rp-setup");
        const hr = el("tr");
        ["Parameter", "Default", "Asked", "Used"].forEach((h) => hr.appendChild(el("th", null, h)));
        t.appendChild(el("thead")).appendChild(hr);
        const tb = t.appendChild(el("tbody"));
        st.rows.forEach((r) => {
            const tr = el("tr", r.differs ? "is-differs" : null);
            const p = el("td", "rp-param");
            p.appendChild(el("span", "rp-item", (r.items || [r.item]).join(" + ")));
            if (r.differs) p.appendChild(el("span", "rp-tag tone warn", "differs"));
            if (r.keys && r.keys.length) p.appendChild(el("span", "rp-keys rp-mono", r.keys.join(" ")));
            tr.appendChild(p);
            tr.appendChild(el("td", "rp-mono", cell(r.default)));
            // AN ITEM THE DECK DOES NOT SET reads "engine default" -- which
            // only a deck that was read can say.  With none (an output read
            // alone), what was asked is not stated, and the cell is empty.
            tr.appendChild("asked" in r ? el("td", "rp-mono", cell(r.asked))
                         : rec.deck ? el("td", "rp-default", "engine default")
                         : el("td", null, ""));
            const used = el("td", "rp-mono", cell(r.used));
            if (r.echo !== undefined) used.appendChild(el("span", "rp-echo", "engine says: " + cell(r.echo)));
            tr.appendChild(used);
            tb.appendChild(tr);
        });
        s.appendChild(t);
    }
    if (st.engine_only && st.engine_only.length) {
        const d = el("details", "rp-fold");
        d.appendChild(el("summary", null,
            `Keys the engine read that no parameter above sets (${st.engine_only.length})`));
        const t = el("table", "rp-table");
        const hr = el("tr");
        ["Key", "Read as", "In the deck"].forEach((h) => hr.appendChild(el("th", null, h)));
        t.appendChild(el("thead")).appendChild(hr);
        const tb = t.appendChild(el("tbody"));
        st.engine_only.forEach((e) => {
            const tr = el("tr");
            tr.appendChild(el("td", "rp-mono", e.key));
            tr.appendChild(el("td", "rp-mono", cell(e.readings ? { readings: e.readings } : e.value)));
            tr.appendChild(el("td", null, yesno(e.in_deck)));
            tb.appendChild(tr);
        });
        d.appendChild(t);
        s.appendChild(d);
    }
    if (st.pseudopotentials && st.pseudopotentials.length) {
        s.appendChild(el("h4", "rp-group-title", "Pseudopotentials"));
        const t = el("table", "rp-table");
        const hr = el("tr");
        ["Species", "File", "Functional", "Relativistic", "Generator", "Identity"]
            .forEach((h) => hr.appendChild(el("th", null, h)));
        t.appendChild(el("thead")).appendChild(hr);
        const tb = t.appendChild(el("tbody"));
        st.pseudopotentials.forEach((p) => {
            const tr = el("tr");
            tr.appendChild(el("td", null, p.species));
            tr.appendChild(el("td", "rp-mono", p.file));
            tr.appendChild(el("td", null, [p.xc_family, p.xc_authors].filter(Boolean).join(" ")));
            tr.appendChild(el("td", null, p.relativistic || ""));
            tr.appendChild(el("td", null, p.generator || ""));
            tr.appendChild(el("td", "rp-mono rp-small",
                [p.uuid ? "uuid " + p.uuid : "", p.sha256 ? "sha256 " + p.sha256 : ""]
                    .filter(Boolean).join("\n")));
            tb.appendChild(tr);
        });
        s.appendChild(t);
    }
    return s;
}

function computationSection(rec) {
    const s = section("Computation");
    s.appendChild(rows(rec.computation, (rec.verdict || {}).phase_words));
    return s;
}


function deckSection(rec) {
    const s = section("Deck");
    s.appendChild(rows(rec.deck));
    const proj = NS.projects;
    // THE DECK'S PATH IS WHOLE (results.md § 0.3): opened as it is.
    if (rec.deck.path && proj && typeof proj.showPreview === "function") {
        const b = el("button", "rp-view", "View");
        b.type = "button";
        b.title = "Open the deck in the sidebar's text viewer";
        b.addEventListener("click", () => proj.showPreview(rec.deck.path));
        s.appendChild(b);
    }
    return s;
}

/* ---- the panel ------------------------------------------------------------ */

/* `dir` is the folder the page is bound to (the scope); `record` the run
 * the folder's files came from, or -- at a run of points' root -- its point
 * at work's, `points` that run's view. */
const shown = { record: null, dir: "", points: null, load: null,
                notifyOff: null, runDir: "" };
let open = false;
/* THE LOAD CARD'S FOLD, its own: opening it opens no detail of the run. */
let loadOpen = false;

/** A run of points' line: its count, and the point whose record the panel
 *  shows, named in the page's one wording (results.md § 2.5) -- *at work*
 *  while the run runs, else the last to run. */
function leadOf(points) {
    const at = points.at_work;
    const proj = NS.projects;
    const words = at ? (runPointWords(at.point || {})
                        || (proj ? proj.relativeToProjects(at.dir) : at.dir))
                     : "";
    return [points.detail || points.state,
            at ? (points.state === "running" ? "at work: "
                  : "the last to run: ") + words : ""]
        .filter(Boolean).join(" \u00b7 ");
}

/** ITS MESSAGES, OFF OR ON (§ 3a): the run's switch (`run-reports.md`
 *  § 3.0a), its state the folder answer's, one button that switches it --
 *  sent through the one reader (`POST /api/results/notify`), the state the
 *  server answers drawn, a refusal said beside it. */
function messagesLine() {
    const off = shown.notifyOff === true;
    const line = el("p", "rp-messages");
    line.appendChild(el("span", "rp-part", off
        ? "messages to its channels: off \u2014 its events still recorded, "
          + "sent to none"
        : "messages to its channels: on"));
    const switchIt = el("button", "rp-switch", off ? "Switch on" : "Switch off");
    switchIt.type = "button";
    const said = el("span", "rp-said tone error", "");
    switchIt.addEventListener("click", async () => {
        switchIt.disabled = true;
        // THE FOLDER THE ANSWER WAS READ FOR -- a run picked off a ladder
        // too, never the scope the page is bound to (§ 3a).
        const a = await ask("/api/results/notify",
                            { method: "POST", body: { path: shown.runDir, off: !off } });
        if (!a.ok) {
            switchIt.disabled = false;
            said.replaceChildren(NS.dom.codeWords(a.error));
            return;
        }
        shown.notifyOff = a.body.notify_off;
        // THE LINE ALONE IS DRAWN AGAIN -- the panel's folds stay as the
        // person left them -- and focus goes back to its button
        // (ui-contract.md § 4.1).
        const fresh = messagesLine();
        line.replaceWith(fresh);
        fresh.querySelector(".rp-switch").focus();
    });
    line.append(switchIt, said);
    return line;
}

/** THE CARD'S CLOSED LINE, the Run panel's and the Load card's alike: its
 *  toggle, then its parts. */
function headOf(name, title, isOpen, parts, onToggle) {
    const head = el("div", "rp-head");
    const toggle = el("button", "rp-toggle", name);
    toggle.type = "button";
    toggle.setAttribute("aria-expanded", isOpen ? "true" : "false");
    toggle.title = title;
    head.appendChild(toggle);
    const line = el("span", "rp-summary");
    parts.forEach((p) => line.appendChild(typeof p === "string" ? el("span", "rp-part", p) : p));
    head.appendChild(line);
    head.addEventListener("click", onToggle);
    return head;
}

/** THE LOAD CARD (§ 3a): under the Run panel, its own fold -- its closed
 *  line the samples it holds; open, the record's `load` rows, the chart
 *  (mounted once the card is on the page, the plot box sizing from its box,
 *  asked by the record's own samples file) and the monitor's words for what
 *  each percentage is a fraction of.  The chart is let go before every
 *  drawing of the card. */
function renderLoad() {
    const host = document.getElementById("results-load-panel");
    if (!host) return;
    if (shown.load) { shown.load.release(); shown.load = null; }
    host.textContent = "";
    const rec = shown.record;
    if (!rec || !rec.load) { host.hidden = true; return; }
    host.appendChild(headOf("Load",
        loadOpen ? "Hide the run's load" : "Show the run's load over its time",
        loadOpen, [`${rec.load.samples} sample${Number(rec.load.samples) === 1 ? "" : "s"}`,
                   "use, memory and SCF iterations over the run's time"],
        () => {
            loadOpen = !loadOpen;
            renderLoad();
            const again = host.querySelector(".rp-toggle");
            if (again) again.focus();
        }));
    host.hidden = false;
    if (!loadOpen) return;
    const body = el("div", "rp-body");
    body.appendChild(rows(rec.load));
    const box = el("div", "rp-load-chart plot-box");
    const basis = el("p", "rp-load-basis");
    body.appendChild(box);
    body.appendChild(basis);
    host.appendChild(body);
    shown.load = mountLoad(box, basis, rec);
}

/** Both cards, for the record the page now holds. */
function render() {
    renderLoad();
    renderRun();
}

/** THE RUN PANEL alone -- its own toggle redraws it and leaves the Load
 *  card, and its chart, as they are. */
function renderRun() {
    const host = document.getElementById("results-run-panel");
    if (!host) return;
    host.textContent = "";
    const rec = shown.record;
    if (!rec) { host.hidden = true; return; }

    if (shown.points) host.appendChild(el("p", "rp-lead",
                                          leadOf(shown.points)));
    const head = headOf("Run",
        open ? "Hide what ran" : "Show what ran, with what, and how it went",
        open, [...((rec.verdict || {}).state ? [chip(rec.verdict.state)] : []),
               ...summary(rec)], () => {
        open = !open;
        renderRun();
        // THE PANEL IS DRAWN AGAIN, its toggle with it: focus goes back to
        // the toggle, so a keyboard user stays where they pressed
        // (ui-contract.md § 4.1).
        const again = host.querySelector(".rp-toggle");
        if (again) again.focus();
    });
    host.appendChild(head);
    // A FOLDER IN NO RUN has no switch, and no line.
    if (shown.notifyOff !== null) host.appendChild(messagesLine());

    if (open) {
        const body = el("div", "rp-body");
        if (rec.verdict) body.appendChild(verdictSection(rec));
        if (rec.setup) body.appendChild(setupSection(rec));
        if (rec.computation) body.appendChild(computationSection(rec));
        if (rec.deck) body.appendChild(deckSection(rec));
        host.appendChild(body);
    }
    host.hidden = false;
}

if (C.EVENT_FILE_SELECTED) {
    document.addEventListener(C.EVENT_FILE_SELECTED, (evt) => {
        const d = (evt && evt.detail) || {};
        // A RUN OF POINTS' ROOT, or its stage's folder -- its
        // point at work's record (§ 3a); any other run's folder, its own.
        const points = d.points || null;
        const record = d.record || (points && points.at_work
                                    && points.at_work.record) || null;
        // A FILE PICKED FROM THE SAME SCAN carries the record already shown:
        // nothing to draw again -- the Load chart keeps its zoom, and the
        // switch the state its own answer drew.
        if (record === shown.record && points === shown.points
            && (d.dir || "") === shown.dir) return;
        shown.points = points;
        shown.record = record;
        shown.notifyOff = d.notify_off ?? null;
        shown.runDir = d.run_dir || d.dir || "";
        shown.dir = d.dir || "";
        render();
    });
}
if (C.EVENT_SCOPE_CHANGED) {
    document.addEventListener(C.EVENT_SCOPE_CHANGED, (evt) => {
        const dir = ((evt && evt.detail) || {}).dir || "";
        if (shown.record && dir !== shown.dir) {
            shown.record = null;
            shown.points = null;
            shown.notifyOff = null;
            shown.runDir = "";
            shown.dir = dir;
            render();
        }
    });
}
