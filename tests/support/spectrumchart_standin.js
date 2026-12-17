/* A stand-in for the drawing library SpectrumChart's sealed layer uses, and
 * for what a browser does around it -- for SpectrumChart's node tests, on the
 * browser stand-in (`molview_dom_standin.js`, loaded first).
 *
 * `web/spectrumchart.md` § 12: the stand-in replaces the drawing LIBRARY,
 * never a file of the module, and obeys § 8.4 -- the whole of what the
 * module asks of that library.  What node cannot run is named once here:
 * Plotly draws into WebGL and SVG, and a page lays it out.
 *
 *   - A browser loads what is appended to the head and says so: a module
 *     that waits for its stylesheet (§ 11) waits on that.
 *   - `Plotly.react` keeps each call (`__calls`: the traces, the layout, the
 *     config) and leaves on the graph element what Plotly leaves -- its
 *     events, the drag layer covering the plot area, the x range drawn
 *     against, and its toolbar, a button inside `modebar-container`
 *     (`__toolbarButton`).  WHERE THE PLOT AREA LIES is the test's to say,
 *     `globalThis.__drawingArea = {left, top, width, height, range}` set
 *     before this file loads: the seal turns a pointer position into a
 *     frequency by it.
 *   - `restyle`, `relayout`, `purge` and `Plots.resize` are kept as calls.
 *   - A `ResizeObserver` keeps what it watches (`__observed`).
 *   - `__host(values?)` is the element a page hands `mount`: 900 px wide,
 *     its children cleared as a browser clears them, the chart's own values
 *     declared on it as its stylesheet declares them (§ 11) -- ``values`` in
 *     their place where a test sets its own.
 */
const __head = document.createElement("head");
const __appendToHead = __head.appendChild.bind(__head);
__head.appendChild = (node) => {
    __appendToHead(node);
    queueMicrotask(() => { if (node.onload) node.onload(); });
    return node;
};
document.head = __head;
document.querySelector = () => null;

globalThis.__calls = [];
globalThis.Plotly = {
    react(el, traces, layout, config) {
        const area = globalThis.__drawingArea;
        if (!area) throw new Error("the test names the drawing area: __drawingArea");
        globalThis.__calls.push({ call: "react", traces, layout, config });
        el.on = (type, fn) => el.addEventListener(type, fn);
        const drag = document.createElement("div");
        drag.className = "nsewdrag";
        drag.getBoundingClientRect = () => ({ left: area.left, width: area.width,
                                              top: area.top, height: area.height });
        el.appendChild(drag);
        const bar = document.createElement("div");
        bar.className = "modebar-container";
        const button = document.createElement("button");
        button.className = "modebar-btn";
        bar.appendChild(button);
        el.appendChild(bar);
        globalThis.__toolbarButton = button;
        el._fullLayout = { xaxis: { range: area.range } };
    },
    restyle(el, update, indices) {
        globalThis.__calls.push({ call: "restyle", update, indices });
    },
    relayout(el, patch) { globalThis.__calls.push({ call: "relayout", patch }); },
    purge() { globalThis.__calls.push({ call: "purge" }); },
    Plots: { resize() { globalThis.__calls.push({ call: "resize" }); } },
};

globalThis.__observed = [];
globalThis.ResizeObserver = class {
    constructor(fn) { this.fn = fn; }
    observe(el) { globalThis.__observed.push(el); el.__resize = this.fn; }
    disconnect() {
        globalThis.__observed = globalThis.__observed.filter((e) => e.__resize !== this.fn);
    }
};

globalThis.__host = function (values) {
    const host = document.createElement("div");
    host.clientWidth = 900;
    host.replaceChildren = () => { host.children.length = 0; };
    host._customProps = values || {
        "--spectrumchart-bg": "#111111", "--spectrumchart-ink": "#eeeeee",
        "--spectrumchart-grid": "#222222", "--spectrumchart-stick": "#3333ff",
        "--spectrumchart-chosen": "#00ff00", "--spectrumchart-edge": "#444444",
        "--spectrumchart-pending": "#666666", "--spectrumchart-imaginary": "#ff0000",
        "--spectrumchart-attention": "#ffbb00",
        "--spectrumchart-hovered": "#cccc00",
        "--spectrumchart-lane-up": "#0066bb", "--spectrumchart-lane-down": "#bb6600",
        "--spectrumchart-rug-both": "#550055", "--spectrumchart-rug-ir": "#bb6601",
        "--spectrumchart-rug-raman": "#0066bc", "--spectrumchart-rug-silent": "#777777",
        "--spectrumchart-rug-partial": "#888888",
    };
    document.body.appendChild(host);
    return host;
};
