/* The Run panel's Load chart -- a run's samples over its time
 * (`web/results.md` § 3a).
 *
 * Owns:     asking `GET /api/results/load` for the run whose record the panel
 *           shows -- by that record's own samples file (`load.samples_file`,
 *           a whole path) -- and drawing the answer: one chart, its lanes on
 *           one time axis -- use in %, memory in GB, seconds per SCF
 *           iteration -- each lane one unit, so no lane holds two scales.
 * Reads from the record the panel holds, never asked again: the memory
 *           lane's reference (`computation.memory.mem_limit_gb`, else, for a
 *           run here, the node's, `computation.host.machine.mem_gb`), each in
 *           the server's words (`_words`); what each percentage is a fraction
 *           of (`computation.memory.basis_said`); the phases' words
 *           (`verdict.phase_words`).
 * Draws through the page's framework alone (§ 2.5, *Shared, not copied*):
 *           the one plot box (`lib/plot-box.js`), the theme and its series
 *           palette (`lib/plot-theme.js`), a threshold's dashed line
 *           (`thresholdMark`), the legend under the axis (`legendBelow`), the
 *           hover label (`hoverLabel`), the chart's own Export -- `run-load`
 *           in the chart table, each curve tagged with the row the server
 *           names it by.  THE TIME IS DRAWN IN HOURS -- Plotly's own ticks,
 *           zoom and hover then read as the axis says -- and handed to the
 *           Export in the seconds the server sent (`data()`, § 1.2), the
 *           chart table's `monitored_elapsed_s`.
 * Called by: `lib/results/run-panel.js`, as its Load section is drawn; the
 *           panel releases the chart before it draws again.
 * NEVER:    judge a lane -- the chart states facts; name a column of the
 *           monitor's samples (the server names each curve, its tag and its
 *           words); size a figure itself (the server's words).
 */

import { ask } from "../server.js";

const NS = window.molbuilder || {};

/* A SAMPLE HOLDS UNTIL THE NEXT: the monitor writes a row only when a value
 * moves, or after its keepalive (`run-reports.md` § 2.1), so a curve is
 * drawn as steps, never a slope between two samples. */
const HELD = "hv";

/* EACH LANE BY THE CHART TABLE'S TAGS (`run-load`): what is a share of what
 * the job holds, and what is a size. */
const USE = ["load_cpu", "load_gpu_compute", "load_gpu_bandwidth"];
const MEMORY = ["load_memory", "load_gpu_memory"];
/* A GPU's memory bandwidth, dotted beside its compute in its colour. */
const DOTTED = "load_gpu_bandwidth";

/** Seconds as the hours the axis draws. */
const hours = (s) => s / 3600;

/** The lanes' traces; a lane with nothing to draw is left out. Colour
 *  follows the device -- the job's own the first, each GPU the next -- so a
 *  GPU's use and its memory read as one thing measured twice. */
function lanesOf(load, phaseWords, theme) {
    const x = (load.monitored_elapsed_s || []).map(hours);
    const colour = (n) => theme.palette[n % theme.palette.length];
    const device = (c) => (c.gpu === null || c.gpu === undefined ? 0 : c.gpu + 1);
    const step = (c) => ({
        x, y: c.values, name: c.label, tag: c.tag, type: "scatter", mode: "lines",
        line: { shape: HELD, width: 1.5, color: colour(device(c)),
                dash: c.tag === DOTTED ? "dot" : "solid" },
        connectgaps: false,
        hovertemplate: "%{y}<extra>" + c.label + "</extra>",
    });
    const curves = load.curves || [];
    const use = curves.filter((c) => USE.includes(c.tag)).map(step);
    const memory = curves.filter((c) => MEMORY.includes(c.tag)).map(step);
    const devices = new Set(curves.map(device)).size;
    // EACH SCF ITERATION, a point at the moment it ended, each phase in the
    // run's words.
    const its = load.iterations || [];
    const scf = [...new Set(its.map((it) => it.phase))].map((phase, k) => {
        const mine = its.filter((it) => it.phase === phase);
        const name = (phaseWords || {})[phase] || phase;
        return {
            x: mine.map((it) => hours(it.monitored_elapsed_s)), y: mine.map((it) => it.seconds),
            name, phase, tag: "load_scf_iteration", type: "scatter", mode: "markers",
            marker: { size: 4, color: colour(devices + k) },
            hovertemplate: "%{y} s<extra>" + name + "</extra>",
        };
    });
    // THE USE LANE SHOWS ALL OF WHAT THE JOB HOLDS -- 100 % -- and past it
    // where a run used more (threads beyond its cores).
    const top = use.reduce((m, tr) => tr.y.reduce(
        (a, v) => (v != null && v > a ? v : a), m), 100);
    return [
        { title: "use, %", traces: use, range: [0, top * 1.05] },
        { title: "memory, GB", traces: memory, rangemode: "tozero", memory: true },
        { title: "seconds per SCF iteration", traces: scf, rangemode: "tozero" },
    ].filter((lane) => lane.traces.length);
}

/** WHAT THE MEMORY IS READ AGAINST, from the record: the job's limit where
 *  its monitor states one; for a run here, which no queue placed, the
 *  node's memory, said as the node's; otherwise none. */
function memoryMark(rec, theme, axis) {
    const comp = rec.computation || {};
    const mem = comp.memory || {};
    const machine = (comp.host || {}).machine || {};
    if (mem.mem_limit_gb != null) {
        return NS.thresholdMark(mem.mem_limit_gb, "limit " + mem.mem_limit_gb_words,
                                theme.muted, false, "load_memory_limit", axis);
    }
    const node = Number(machine.mem_gb);
    if ((comp.launch || {}).placed_on === null && isFinite(node) && machine.mem_gb_words) {
        return NS.thresholdMark(node, "the node's " + machine.mem_gb_words,
                                theme.muted, false, "load_node_memory", axis);
    }
    return null;
}

/** WHAT THE EXPORT HANDS OVER (§ 1.2 `data()`): each curve drawn, its time
 *  in the seconds the server sent, under the legend entry it is drawn as;
 *  the memory line's value. */
function exported(load, traces, mark) {
    const secs = load.monitored_elapsed_s || [];
    const its = load.iterations || [];
    return {
        curves: traces.map((t) => ({
            tag: t.tag, name: t.name, legend: t.name, y: t.y,
            x: t.mode === "markers"
                ? its.filter((it) => ((t.phase === undefined) || it.phase === t.phase))
                     .map((it) => it.monitored_elapsed_s)
                : secs,
        })),
        marks: mark ? [{ tag: mark.shape.tag, value: mark.shape.y0 }] : [],
    };
}

/** Draw `load` into `box`: the lanes stacked, the x-axis under the last. */
function drawLoad(box, load, rec, path) {
    const theme = NS.plotTheme();
    const lanes = lanesOf(load, (rec.verdict || {}).phase_words, theme);
    if (!lanes.length) {
        NS.plotBox.say(box, "The run's samples hold no figure to draw yet.");
        return;
    }
    const gap = 0.06, h = (1 - gap * (lanes.length - 1)) / lanes.length;
    const legend = NS.legendBelow(true);
    const layout = {
        margin: { l: 56, r: 16, t: 8, b: legend.bottom },
        showlegend: legend.showlegend, legend: legend.legend,
        hovermode: "x unified", hoverlabel: NS.hoverLabel(theme),
        shapes: [], annotations: [],
    };
    const traces = [];
    let memoryLine = null;
    lanes.forEach((lane, i) => {
        const suffix = i === 0 ? "" : String(i + 1);
        const top = 1 - i * (h + gap);
        layout["yaxis" + suffix] = {
            title: { text: lane.title }, domain: [top - h, top],
            range: lane.range, rangemode: lane.rangemode, zeroline: false,
        };
        lane.traces.forEach((t) => traces.push(Object.assign(t, { yaxis: "y" + suffix })));
        const mark = lane.memory ? memoryMark(rec, theme, "y" + suffix) : null;
        if (mark) {
            layout.shapes.push(mark.shape); layout.annotations.push(mark.note);
            memoryLine = mark;
        }
    });
    layout.xaxis = {
        title: { text: "hours since the run's monitor started" },
        anchor: "y" + (lanes.length === 1 ? "" : String(lanes.length)),
        rangemode: "tozero", zeroline: false, hoverformat: ".3f",
        unifiedhovertitle: { text: "%{x:.3f} h" },
    };
    NS.plotBox.draw(box, traces, NS.themedLayout(layout, theme), {}, {
        chart: "run-load", path: () => path, chosen: () => ({}),
        data: () => exported(load, traces, memoryLine) });
}

/** Mount the Load chart of the run whose record is `rec` into `box` (a plot
 *  box), what each percentage is a fraction of into `basisEl`;
 *  `{release()}` lets it go -- an answer that lands after is dropped. */
export function mountLoad(box, basisEl, rec) {
    let live = true;
    const path = rec.load.samples_file;
    const basis = ((rec.computation || {}).memory || {}).basis_said;
    NS.plotBox.say(box, "Reading the run's samples…");
    ask("/api/results/load?path=" + encodeURIComponent(path)).then((answer) => {
        if (!live || answer.aborted) return;
        if (!answer.ok) {
            // THE SERVER'S REFUSAL, said as every page says one
            // (`ui-contract.md` § 5, § 12.1).
            NS.plotBox.say(box, "No load chart for this run.");
            NS.status.set(basisEl, answer.error, "error");
            return;
        }
        drawLoad(box, answer.body || {}, rec, path);
        // THE MONITOR'S WORDS, drawn as the server's are (§ 12.1).
        if (basis) basisEl.replaceChildren(NS.dom.wordsEl("span", "", basis));
    });
    return {
        release() {
            live = false;
            NS.plotBox.release(box);
        },
    };
}
