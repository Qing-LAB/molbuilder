/**
 * MODULE: spectrumchart — the sealed layer.
 * CALLERS: spectrumchart/index.js (the handle) only. Internal to the module:
 *          nothing outside lib/spectrumchart/ may import this file.
 *
 * THE ONLY FILE IN THIS MODULE THAT NAMES PLOTLY. Commands go down, one number
 * comes up -- and, asked, the drawing as an image (`image`, for the chart's
 * own Export). It answers no question about what is drawn, and it does not
 * know what a mode is: a click leaves here as a position on the frequency
 * axis, and working out which mode that means is the handle's job.
 *
 * Contract: docs/web/spectrumchart.md § 8.4, § 4 (it brings the library and the
 * stylesheet itself) and § 11 (it reads the module's own values for colour).
 */

/** Served by the app from the installed plotly package — app.py `vendor_plotly_js`. */
const PLOTLY_URL = "/vendor/plotly.min.js";
/** The module's own sheet, beside this file wherever the folder is served (§ 4). */
const STYLESHEET_URL = new URL("./_style.css", import.meta.url).href;

const FRAME_CLASS = "spectrumchart";
const SURFACE_CLASS = "spectrumchart-surface";

/* One page, one link and one library, however many charts are mounted. Each
 * promise is kept so a second mount waits on the first fetch instead of
 * starting another. */
let stylesheetOnce = null;
let libraryOnce = null;

function loadStylesheet(doc) {
    if (stylesheetOnce) return stylesheetOnce;
    const already = doc.querySelector(`link[data-spectrumchart="style"]`);
    if (already) {
        stylesheetOnce = Promise.resolve();
        return stylesheetOnce;
    }
    stylesheetOnce = new Promise((resolve, reject) => {
        const link = doc.createElement("link");
        link.rel = "stylesheet";
        link.href = STYLESHEET_URL;
        link.setAttribute("data-spectrumchart", "style");
        link.onload = () => resolve();
        link.onerror = () => {
            stylesheetOnce = null;   // a failure is not an answer to keep
            reject(new Error("the chart stylesheet could not be loaded"));
        };
        (doc.head || doc.documentElement).appendChild(link);
    });
    return stylesheetOnce;
}

function loadLibrary(win) {
    // A page may already carry it — results.html does. Use what is there.
    if (win.Plotly) return Promise.resolve(win.Plotly);
    if (libraryOnce) return libraryOnce;
    const doc = win.document;
    libraryOnce = new Promise((resolve, reject) => {
        const script = doc.createElement("script");
        script.src = PLOTLY_URL;
        script.setAttribute("data-spectrumchart", "library");
        script.onload = () => (win.Plotly
            ? resolve(win.Plotly)
            : reject(new Error("the plotting library loaded but published nothing")));
        script.onerror = () => {
            libraryOnce = null;      // ditto: a later mount may reach the server
            reject(new Error("the plotting library could not be loaded"));
        };
        (doc.head || doc.documentElement).appendChild(script);
    });
    return libraryOnce;
}

/** Every colour the library is handed comes from a value on the frame (§ 11). */
function paletteOf(win, frame) {
    const styles = win.getComputedStyle(frame);
    const read = (name) => String(styles.getPropertyValue(name) || "").trim();
    return {
        bg: read("--spectrumchart-bg"),
        ink: read("--spectrumchart-ink"),
        grid: read("--spectrumchart-grid"),
        stick: read("--spectrumchart-stick"),
        chosen: read("--spectrumchart-chosen"),
        pending: read("--spectrumchart-pending"),
        attention: read("--spectrumchart-attention"),
        imaginary: read("--spectrumchart-imaginary"),
        hovered: read("--spectrumchart-hovered"),
        /* One colour per lane and one per activity class.  Stacked lanes
         * are only readable if each axis is tied to its own curve by
         * colour, and the rug is only readable if its classes differ. */
        laneUp: read("--spectrumchart-lane-up"),
        laneDown: read("--spectrumchart-lane-down"),
        rugBoth: read("--spectrumchart-rug-both"),
        rugIr: read("--spectrumchart-rug-ir"),
        rugRaman: read("--spectrumchart-rug-raman"),
        rugSilent: read("--spectrumchart-rug-silent"),
        rugPartial: read("--spectrumchart-rug-partial"),
    };
}

/* A mark's STATE arrives from above; what that state looks like is decided
 * here and nowhere else. The layer above never names a colour. */
const rugColourFor = (cls, palette) => (
    cls === "both" ? palette.rugBoth
        : cls === "ir-only" ? palette.rugIr
            : cls === "raman-only" ? palette.rugRaman
                : cls === "silent" ? palette.rugSilent
                    : palette.rugPartial
);

const laneColourFor = (direction, palette) => (
    direction === "down" ? palette.laneDown : palette.laneUp
);

/* A mark's colour, from its state's word -- a plain one taking the plain
 * colour it is given; an × of a mode with no strength, the pending colour
 * (§ 6.2). */
const colourFor = (state, palette, plain) => (
    state === "chosen" ? palette.chosen
        : state === "hovered" ? palette.hovered
            : state === "imaginary" ? palette.imaginary
                : plain
);
const markColourFor = (state, palette) => colourFor(state, palette, palette.pending);

/* THE WORDS ON THE SURFACE -- tick labels, titles, the readout, the note, a
 * lane's reason -- in one size, which the strip's rows below are measured
 * against. */
const WORDS_PX = 11;

/* THE STRIP ABOVE THE PLOT, in pixels, measured 2026-11-19 (plotly.js 4,
 * under the module's own type, § 11): the library's toolbar ends 28 px down;
 * a line of WORDS_PX words stands at most 15 px tall in any of the library's
 * fonts, so a row is 16, a pixel between rows; and 2 more keep the first
 * row's box off the toolbar's edge. */
const TOOLBAR_PX = 28;
const LINE_PX = 16;
const GAP_PX = 2;

/* WORDS BROKEN TO A LENGTH, MEASURED AS DRAWN (§ 6.2) -- the one breaker of
 * this surface, a lane's reason across its panel and an axis title along it:
 * as many words to a line as fit `px`, each line measured by `widthOf` in
 * the words' own font and size, never estimated from their letters.  A
 * parenthesised group -- an axis title's unit -- is one word.  A word longer
 * than `px` stands whole on a line of its own.  Answers the lines joined as
 * the library breaks them. */
const brokenTo = (text, px, widthOf) => {
    const words = String(text).match(/(?:[^\s(]|\([^)]*\))+/g) || [];
    const lines = [];
    let line = "";
    words.forEach((word) => {
        const longer = line ? line + " " + word : word;
        if (line && widthOf(longer) > px) { lines.push(line); line = word; }
        else line = longer;
    });
    if (line) lines.push(line);
    return lines.join("<br>");
};

/**
 * Build the drawing surface inside `host` and return its doors (§ 8.4).
 *
 * Resolves once the stylesheet and the library are both there — the mount above
 * is asynchronous anyway, so waiting costs a caller nothing and the palette is
 * readable by the time anything is drawn. Rejects with a message a tab can show.
 */
export async function openSurface(host) {
    const doc = host.ownerDocument || globalThis.document;
    const win = (doc && doc.defaultView) || globalThis;

    await loadStylesheet(doc);
    const Plotly = await loadLibrary(win);

    const frame = doc.createElement("div");
    frame.className = FRAME_CLASS;
    const surface = doc.createElement("div");
    surface.className = SURFACE_CLASS;
    frame.appendChild(surface);
    host.appendChild(frame);

    const palette = paletteOf(win, frame);

    /* THE RULER the breaker measures with: a canvas's own text metrics, in
     * the font the library drew the words in.  Where there is no canvas to
     * measure with, nothing is broken. */
    const ruler = (() => {
        const canvas = doc.createElement("canvas");
        return (canvas && typeof canvas.getContext === "function")
            ? canvas.getContext("2d") : null;
    })();
    const widthIn = (font) => (text) => {
        if (!ruler || !font) return 0;
        ruler.font = `${font.size}px ${font.family}`;
        return ruler.measureText(text).width;
    };

    /* Everything the user reads is drawn ON THE SURFACE (§ 6.2): the
     * pointer's readout at the right on the plot's top edge, the pending
     * note at the left on its own line above it, a lane's reason across
     * the middle of its own panel -- in the attention colour when it asks
     * the person for something -- and a lane's note in its panel's top-right
     * corner. None is a text node beside the chart, which is what keeps a
     * chart one drawing surface.
     *
     * The ORDER is fixed -- the note when there is one, then the readout, then
     * the lanes' words and notes -- because `recolour` reaches the readout by
     * index, and `brokenTexts` each lane's words. */
    const annotationsFor = (picture) => {
        // `line` rows up from the plot's top edge -- see `t` in layoutFor.
        const at = (text, x, anchor, colour, line) => ({
            text, showarrow: false,
            xref: "paper", yref: "paper", x, y: 1, yanchor: "bottom",
            yshift: line * LINE_PX,
            xanchor: anchor, font: { color: colour, size: WORDS_PX },
        });
        const out = [];
        if (picture.note) out.push(at(picture.note, 0, "left", palette.pending, 1));
        out.push(at(picture.readout || "", 1, "right", palette.ink, 0));   // always present, may be empty
        (picture.lanes || []).forEach((lane, i) => {
            if (lane.words) {
                out.push({
                    text: lane.words, showarrow: false,
                    xref: "paper", x: 0.5, xanchor: "center",
                    yref: `${axisRefFor(i)} domain`, y: 0.5, yanchor: "middle",
                    font: { color: lane.wordsTone === "attention"
                        ? palette.attention : palette.pending, size: WORDS_PX },
                });
            }
            // ON THE GROUND, so a curve beneath it never hides it -- its box
            // the line of words alone, no pad and no border around it, so it
            // stands within the row its lane keeps clear (LINE_PX).
            if (lane.note) {
                out.push({
                    text: lane.note, showarrow: false,
                    xref: "paper", x: 1, xanchor: "right",
                    yref: `${axisRefFor(i)} domain`, y: 1, yanchor: "top",
                    bgcolor: palette.bg, borderpad: 0, borderwidth: 0,
                    font: { color: palette.ink, size: WORDS_PX },
                });
            }
        });
        return out;
    };

    /* `t` IS THE STRIP ABOVE THE PLOT (§ 6.2, § 6.3.1): the library's
     * toolbar, which shows in the top-right corner on the same hover as the
     * readout (§ 5.3); then the readout's row on the plot's top edge; then,
     * while a strength is not computed, the note's row above it.  A row
     * each, so no two cover one another at any width; rows in pixels, so
     * they hold at any chart height.
     *
     * `r` is bare, because both axes are on the LEFT. */
    const marginFor = (picture) => ({
        l: 58, r: 14, b: 40,
        t: TOOLBAR_PX + GAP_PX + LINE_PX * (picture.note ? 2 : 1),
    });

    const layoutFor = (picture) => ({
        paper_bgcolor: palette.bg,
        plot_bgcolor: palette.bg,
        font: { color: palette.ink, size: WORDS_PX },
        margin: marginFor(picture),
        showlegend: false,
        /* No hover labels from the library. The chart carries its own readout,
         * which names the nearest mode wherever the pointer is (§ 6.3.1) -- a
         * tooltip that appears only when you are exactly on a stick would say
         * less, and would need the aim the bands exist to make unnecessary. */
        hovermode: false,
        /* Every axis comes from `axesFor` -- including x, which it must
         * own because the anchor depends on how many panels there are. */
        ...axesFor(picture),
        shapes: darkModeLines(picture),
        annotations: annotationsFor(picture),
    });

    /* A MODE WITH NO INTENSITY STILL EXISTS.
     *
     * Spectroscopically dark is not motionless: a mode forbidden in both
     * channels is a real vibration of the molecule, and drawing it only
     * as a tick on the axis says the opposite -- that it is a footnote
     * to the spectra rather than one of the modes they are spectra OF.
     *
     * So it gets a thin line across the FULL HEIGHT of every panel.
     * Full height is what makes it honest: a line that spans the axis
     * asserts a FREQUENCY and no intensity at all, where any finite bar
     * height would be a claim about a quantity that is zero.
     *
     * Drawn `below` the traces, so it marks the position without ever
     * competing with a band for the reader's eye. */
    const darkModeLines = (picture) => {
        const rug = picture.rug;
        const lanes = picture.lanes || [];
        if (!rug || !rug.x || !rug.x.length) return [];
        const dark = rug.x.filter((_, i) => (rug.cls || [])[i] === "silent");
        if (!dark.length) return [];
        const panels = Math.max(1, lanes.length);
        const out = [];
        for (let panel = 0; panel < panels; panel += 1) {
            const ref = axisRefFor(panel);
            for (const x of dark) {
                out.push({
                    type: "line",
                    layer: "below",
                    xref: "x",
                    yref: `${ref} domain`,
                    x0: x, x1: x, y0: 0, y1: 1,
                    line: { color: palette.rugSilent, width: 1, dash: "dot" },
                });
            }
        }
        return out;
    };

    /* TWO PANELS, ONE FREQUENCY AXIS.
     *
     * Both channels peak at the same frequencies, so they cannot share a
     * half-plane -- but they do not need to share a FRAME either.  Each
     * lane gets its own stacked panel with its own axis on the LEFT,
     * against one shared x underneath: the quantities are incommensurate
     * (Å⁴/amu against a normalised absorption scale), and two left axes
     * read as two measurements of one sample, where a left/right pair
     * reads as one plot with a trick in it.
     *
     * The panels are stacked in lane order (§ 8.2).
     *
     * Plotly's domain runs bottom-to-top, so the FIRST lane takes the
     * upper band and the last takes the lower one. */
    const PANEL_GAP = 0.10;

    const domainsFor = (n) => {
        if (n <= 1) return [[0, 1]];
        const each = (1 - PANEL_GAP * (n - 1)) / n;
        const out = [];
        for (let i = 0; i < n; i += 1) {
            const top = 1 - i * (each + PANEL_GAP);
            out.push([Math.max(0, top - each), top]);
        }
        return out;
    };

    const axisKeyFor = (i) => (i === 0 ? "yaxis" : `yaxis${i + 1}`);
    const axisRefFor = (i) => (i === 0 ? "y" : `y${i + 1}`);

    /* A LANE'S RANGE: its tallest value, and 8 % above it -- or, while the
     * lane has a note in its corner, enough more that its tallest band ends
     * below the note's row, a row of the strip's (LINE_PX) in a panel
     * `panelPx` tall (§ 6.2).  A surface not laid out yet, in a hidden tab,
     * has no height to keep a row in: its resize ranges it again. */
    const axisRange = (lane, panelPx) => {
        const vals = (lane.sticks.y || []).map(Math.abs).filter(Number.isFinite);
        const curve = (lane.curve && lane.curve.y) || [];
        const peak = Math.max(0, ...vals, ...curve.map(Math.abs));
        if (!(peak > 0)) return 1;
        const clear = lane.note && panelPx > LINE_PX
            ? panelPx / (panelPx - LINE_PX) : 1;
        return peak * Math.max(1.08, clear);
    };

    /* How tall lane `i`'s panel stands, in pixels, at the surface's height
     * now: the plot area less the margins, times its share of the domain. */
    const panelPxFor = (picture, i) => {
        const [lo, hi] = domainsFor(Math.max(1, (picture.lanes || []).length))[i];
        const m = marginFor(picture);
        return ((surface.clientHeight || 0) - m.t - m.b) * (hi - lo);
    };

    const rangeFor = (picture, i) =>
        [0, axisRange(picture.lanes[i], panelPxFor(picture, i))];

    const axesFor = (picture) => {
        const lanes = picture.lanes || [];
        const domains = domainsFor(Math.max(1, lanes.length));
        const out = {};
        lanes.forEach((lane, i) => {
            out[axisKeyFor(i)] = {
                title: { text: lane.title,
                         font: { color: laneColourFor(lane.direction, palette) } },
                // THE MARGIN BESIDE THE AXIS WIDENS by the lines its title
                // takes (§ 6.2): the library's own measure of what it drew.
                automargin: true,
                domain: domains[i],
                gridcolor: palette.grid,
                zeroline: false,
                rangemode: "tozero",
                range: rangeFor(picture, i),
                tickfont: { color: laneColourFor(lane.direction, palette) },
                // Mode positions have no height to read (§ 6.2): no numbers
                // on an axis whose lines are all one height.
                showticklabels: !lane.positions,
                showgrid: !lane.positions,
            };
        });
        /* One x-axis, anchored under the LAST panel and shared by the
         * rest: the whole point of stacking is that a frequency lines up
         * vertically across every channel. */
        out.xaxis = {
            title: { text: picture.xTitle || "" },
            gridcolor: palette.grid,
            zeroline: false,
            anchor: axisRefFor(Math.max(0, lanes.length - 1)),
        };
        return out;
    };

    /* Where the selection is shown -- its lane's bar trace, its × trace
     * (-1 when it has none), which of its modes are ×s and its plain
     * colour; set by `tracesFor`, read by `recolour`, which must colour the
     * same marks. */
    let chosenOn = { bars: 0, marks: -1, pending: [], plain: "" };

    const tracesFor = (picture) => {
        const lanes = picture.lanes || [];
        const traces = [];
        /* Per lane, the curve and then the sticks; then the rug in every
         * panel; the ×s last, over the rug's ticks at the same place and
         * unclipped at the axis they sit on, so a lit one is seen whole. */
        const markTraces = [];
        /* THE SELECTION IS SHOWN ONCE, in the first panel with something
         * drawn -- one waiting on a strength, or with no band, is passed
         * over -- and in the first panel when none has (§ 6.3.1). */
        const chosenLane = Math.max(0, lanes.findIndex((l) => !l.words));

        lanes.forEach((lane, laneIndex) => {
            /* Each lane draws in its own panel, upright: a channel is
             * placed by which panel it is in, not by pointing its
             * numbers downward, and
             * an axis that reads 0 upward is one less thing between a
             * reader and the value. */
            const axis = axisRefFor(laneIndex);
            const laneColour = laneColourFor(lane.direction, palette);

            if (lane.curve) {
                traces.push({
                    type: "scatter",
                    mode: "lines",
                    x: lane.curve.x,
                    y: lane.curve.y,
                    yaxis: axis,
                    line: { color: laneColour, width: 1.5 },
                    /* A filled envelope is what lets two channels overlap
                     * and still be read apart -- the plan's "transparency
                     * fill".  Against its own panel's axis. */
                    fill: "tozeroy",
                    fillcolor: withAlpha(laneColour, 0.16),
                    hoverinfo: "skip",
                });
            }

            /* The panel showing the selection colours its marks by their
             * states; the others mark only an imaginary mode apart (§ 6.4).
             * A plain stick is the stick colour in the first panel and its
             * channel's own colour in any other, so the panels stay legible. */
            const showsChoice = laneIndex === chosenLane;
            const plain = laneIndex === 0 ? palette.stick : laneColour;
            const pending = lane.sticks.pending;
            const stateAt = (i) => (showsChoice ? lane.sticks.state[i]
                : lane.sticks.imaginary[i] ? "imaginary" : "plain");
            /* A MODE WITH NO STRENGTH IN THE LANE IS NO STICK (§ 6.2): its
             * mark is an × on the axis, lit as a stick would be. */
            const bars = { x: [], y: [], width: [], colour: [] };
            const marks = { x: [], colour: [] };
            lane.sticks.x.forEach((x, i) => {
                if (pending[i]) {
                    marks.x.push(x);
                    marks.colour.push(markColourFor(stateAt(i), palette));
                    return;
                }
                bars.x.push(x);
                bars.y.push(lane.sticks.y[i]);
                bars.width.push(lane.sticks.width[i]);
                bars.colour.push(colourFor(stateAt(i), palette, plain));
            });

            if (showsChoice) {
                chosenOn = { bars: traces.length, marks: -1,
                             pending: pending.slice(), plain };
            }
            traces.push({
                type: "bar",
                x: bars.x,
                y: bars.y,
                width: bars.width,
                yaxis: axis,
                marker: { color: bars.colour },
                hoverinfo: "skip",
            });

            if (marks.x.length) markTraces.push({ showsChoice, trace: {
                type: "scatter",
                mode: "markers",
                x: marks.x,
                y: marks.x.map(() => 0),
                yaxis: axis,
                cliponaxis: false,
                marker: { color: marks.colour, symbol: "x", size: 7 },
                hoverinfo: "skip",
            } });
        });

        /* EVERY MODE, POSITION ONLY.  Ticks on the zero line, one per
         * mode, coloured by activity class -- the only place a mode
         * active in NEITHER channel can honestly appear, since it has no
         * height to draw in either.  Height is fixed, never scaled: a
         * silent mode given a height would be a lie in either direction. */
        const rug = picture.rug;
        /* THE RUG REPEATS IN EVERY PANEL.  A mode active in neither
         * channel belongs to the whole measurement, not to one of its
         * halves -- and a reader comparing the panels has to see the
         * same frequency marked in both, or the rug would look like a
         * property of whichever panel happened to carry it. */
        const rugPanels = Math.max(1, lanes.length);
        if (rug && rug.x && rug.x.length) {
            for (let panel = 0; panel < rugPanels; panel += 1) traces.push({
                type: "scatter",
                mode: "markers",
                x: rug.x,
                y: rug.x.map(() => 0),
                yaxis: axisRefFor(panel),
                /* PER-POINT COLOUR GOES ON `marker.color`, NOT
                 * `marker.line.color`.  An open symbol is stroked, so
                 * `marker.line` looks like the right home -- but Plotly
                 * ignores a per-point ARRAY there and falls back to the
                 * trace's automatic colour. */
                marker: {
                    symbol: "line-ns-open",
                    size: 11,
                    color: (rug.cls || []).map((c) => rugColourFor(c, palette)),
                    line: {
                        width: 2,
                        color: (rug.cls || []).map((c) => rugColourFor(c, palette)),
                    },
                },
                hoverinfo: "skip",
            });
        }
        markTraces.forEach(({ showsChoice, trace }) => {
            if (showsChoice) chosenOn.marks = traces.length;
            traces.push(trace);
        });
        return traces;
    };

    /* Plotly takes a fill colour as its own value, not as an opacity on
     * the line, so the lane's colour has to be re-expressed with alpha.
     * Handles the three forms a CSS custom property actually arrives in. */
    const withAlpha = (colour, alpha) => {
        const c = String(colour || "").trim();
        let m = c.match(/^#([0-9a-f]{6})$/i);
        if (m) {
            const n = parseInt(m[1], 16);
            return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`;
        }
        m = c.match(/^#([0-9a-f]{3})$/i);
        if (m) {
            const [r, g, b] = m[1].split("").map((h) => parseInt(h + h, 16));
            return `rgba(${r}, ${g}, ${b}, ${alpha})`;
        }
        m = c.match(/^rgba?\(([^)]+)\)$/i);
        if (m) {
            const parts = m[1].split(",").map((v) => v.trim());
            return `rgba(${parts[0]}, ${parts[1]}, ${parts[2]}, ${alpha})`;
        }
        return c;   // a named colour or something exotic: leave it opaque
    };

    let lastReadout = null;
    let readoutIndex = 0;   // where the readout sits: after the note, when there is one
    let lastPicture = null; // what `draw` put on the surface, which `resize` ranges again
    let drawnWords = {};    // each broken text's key -> the text the surface holds
    let ownRanges = [];     // each lane's range as the chart set it last
    let disposed = false;

    /* EACH BROKEN TEXT OF A PICTURE, under the key the library holds it by:
     * a lane's reason, reached by the order `annotationsFor` keeps (the
     * note, the readout, then each lane's words and note), and its title. */
    const brokenTexts = (picture) => {
        const out = [];
        let at = (picture.note ? 1 : 0) + 1;
        (picture.lanes || []).forEach((lane, i) => {
            if (lane.words) {
                out.push({ key: `annotations[${at}].text`, text: lane.words,
                           reason: true, lane: i });
                at += 1;
            }
            if (lane.note) at += 1;
            out.push({ key: `${axisKeyFor(i)}.title.text`, text: lane.title,
                       reason: false, lane: i });
        });
        return out;
    };

    /* THE WORDS FITTED TO WHAT WAS DRAWN (§ 6.2), at every draw and every
     * resize: a lane's reason broken to its plot's width, each axis title to
     * its panel's height -- both as the library drew them, in the font it
     * drew the words in -- and sent again only where the lines changed; the
     * title's margin follows by itself (`automargin`), and the reasons are
     * fitted once more to the plot that left.  A surface with no height yet
     * -- a hidden tab -- keeps every title on one line until the resize that
     * gives it one. */
    const fitWords = () => {
        if (disposed || !lastPicture) return;
        const full = surface._fullLayout;
        const plot = full && full._size;
        if (!plot || !(surface.clientHeight > 0)) return;
        const patch = {};
        const send = (key, text) => {
            if (drawnWords[key] === text) return;
            drawnWords[key] = text;
            patch[key] = text;
        };
        const wordsFont = { size: WORDS_PX, family: full.font && full.font.family };
        brokenTexts(lastPicture).forEach((w) => {
            if (w.reason) {
                send(w.key, brokenTo(w.text, plot.w * 0.9, widthIn(wordsFont)));
                return;
            }
            const axis = full[axisKeyFor(w.lane)];
            if (axis && axis._length > 0 && axis.title && axis.title.font) {
                send(w.key, brokenTo(w.text, axis._length, widthIn(axis.title.font)));
            }
        });
        if (Object.keys(patch).length) {
            Promise.resolve(Plotly.relayout(surface, patch)).then(fitWords, () => {});
        }
    };

    /* THE RANGE A RESET RETURNS TO is the chart's own (§ 5.3).  The
     * library's reset -- its toolbar's, a double-click's -- returns an axis
     * to the range it first drew it at, or to its own fit for an axis added
     * since, and a lane first drawn empty keeps [0, 1]; so each range the
     * chart sets is written where that reset reads it, on the library's
     * axis -- this file's to know (§ 8.4). */
    const resetTo = (i, range) => {
        ownRanges[i] = range;
        const axis = surface._fullLayout && surface._fullLayout[axisKeyFor(i)];
        if (!axis) return;
        axis._rangeInitial0 = range[0];
        axis._rangeInitial1 = range[1];
        axis._autorangeInitial = false;
    };
    let clicked = null;   // the handle's callback

    const plotArea = () => surface.querySelector && surface.querySelector(".nsewdrag");

    /* WHERE THE POINTER IS, AND WHAT A PIXEL IS WORTH.
     *
     * The library reports a click only when the pointer is over one of its own
     * points, so nothing it offers can hear a click in the empty space beside a
     * peak — and that space is the whole purpose of the bands (§ 6.3). So the
     * position is taken from the surface itself and converted here, against the
     * axis the library is currently drawing.
     *
     * The SCALE goes up with it, because a band is a width in cm⁻¹ and the
     * layer above has no way to know what that is worth on screen: twenty
     * wavenumbers is a comfortable target across a wide panel and a pixel and a
     * half in a narrow one. Both numbers are about where the pointer is; neither
     * says anything about what is drawn.
     *
     * This is the one place in the module that reads inside the library, and it
     * is the file whose job is to know it (§ 8.4): what goes up is two numbers,
     * and which mode they mean is decided above.
     *
     * VERTICAL POSITION IS NOT CONSULTED. A spectrum is picked by frequency, so
     * anywhere in the chart at that frequency means the same thing — clicking
     * level with a peak's tip and clicking down near the axis are the same
     * request. What is not a position is the library's own toolbar, told by
     * WHAT is under the pointer, not by where: a button is a button wherever
     * the library puts it.
     */
    const positionOf = (event) => {
        if (event.target.closest(".modebar-container")) return null;
        const area = plotArea();
        const axis = surface._fullLayout && surface._fullLayout.xaxis;
        if (!area || !axis || !Array.isArray(axis.range)) return null;
        const box = area.getBoundingClientRect();
        if (!box.width) return null;
        const [from, to] = axis.range;
        const perPixel = (to - from) / box.width;
        return { x: from + (event.clientX - box.left) * perPixel, perPixel };
    };

    let hovered = null;   // the handle's hover callback, if it asked for one
    let pressedAt = null;

    surface.addEventListener("mousemove", (event) => {
        if (disposed || !hovered) return;
        const at = positionOf(event);
        hovered(at && Number.isFinite(at.x) ? at : null);
    });
    surface.addEventListener("mouseleave", () => {
        if (!disposed && hovered) hovered(null);
    });

    /* A DRAG IS NOT A PICK.
     *
     * The browser fires `click` whenever a press and a release share an element,
     * however far the pointer travelled between them — so the library's own
     * drag-to-zoom and drag-to-pan each end in a click, and the chart would
     * select whatever mode happened to sit under the release. Looking at a peak
     * closely would keep changing the selection out from under the user.
     *
     * A few pixels of travel is a shaky hand, not a gesture. */
    const DRAG_SLOP_PX = 4;
    surface.addEventListener("mousedown", (event) => {
        pressedAt = { x: event.clientX, y: event.clientY };
    });

    surface.addEventListener("click", (event) => {
        const from = pressedAt;
        pressedAt = null;
        if (disposed || !clicked) return;
        if (from) {
            const travelled = Math.hypot(event.clientX - from.x, event.clientY - from.y);
            if (travelled > DRAG_SLOP_PX) return;       // a gesture, not a pick
        }
        const at = positionOf(event);
        if (at && Number.isFinite(at.x)) clicked(at);
    });

    return {
        draw(picture) {
            if (disposed) return;
            // `tracesFor` records where the selection is shown as it
            // builds the traces -- with lanes, a rug and optional curves
            // the position is not guessable from outside.
            const traces = tracesFor(picture);
            readoutIndex = picture.note ? 1 : 0;
            lastReadout = picture.readout || "";
            lastPicture = picture;
            // WHAT THE DRAW SENDS: each lane's words and title as the caller
            // wrote them, fitted below once the library has drawn them.
            drawnWords = {};
            brokenTexts(picture).forEach((w) => { drawnWords[w.key] = w.text; });
            const drawn = Plotly.react(surface, traces, layoutFor(picture), {
                // THE LIBRARY'S TOOLBAR, LESS WHAT IS NOT THIS CHART'S
                // (§ 5.3), shown on hover: its picture is the page's Export,
                // in the wrap around the module; a selection picks nothing
                // here; the logo and the share button are ways off the page.
                displayModeBar: "hover",
                displaylogo: false,
                showSendToCloud: false,
                modeBarButtonsToRemove: ["toImage", "select2d", "lasso2d"],
                // A double-click is the toolbar's reset, of the lane it
                // lands in (§ 5.3), never the library's own fit, which
                // knows no note's row (§ 6.2).
                doubleClick: "reset",
                responsive: false,
            });
            ownRanges = [];
            (picture.lanes || []).forEach((_, i) => resetTo(i, rangeFor(picture, i)));
            Promise.resolve(drawn).then(fitWords, () => {});
        },

        /** The cheap door: what the pointer changed, and nothing else (§ 5.1).
         *
         * Either half may be left out — `null` colours when only the words moved,
         * an unchanged readout when only the colours did. No rebuild, no axis. */
        recolour(states, readout) {
            if (disposed) return;
            if (states) {
                // Each state on the mark the drawing gave its mode there: a
                // stick, or the × of a mode with no strength.
                const on = chosenOn;
                const of = (isMark) => states.filter(
                    (_, i) => Boolean(on.pending[i]) === isMark);
                const colours = [of(false).map((s) => colourFor(s, palette, on.plain))];
                const traces = [on.bars];
                if (on.marks >= 0) {
                    colours.push(of(true).map((s) => markColourFor(s, palette)));
                    traces.push(on.marks);
                }
                Plotly.restyle(surface, { "marker.color": colours }, traces);
            }

            /* The words move with the colours: both belong to the pointer, and
             * both are cheap. Only the text of one annotation changes, so this
             * is a touch of the layout rather than a rebuild of it. */
            if (readout !== undefined && readout !== lastReadout) {
                lastReadout = readout;
                Plotly.relayout(surface, { [`annotations[${readoutIndex}].text`]: readout || "" });
            }
        },

        resize() {
            if (disposed) return;
            const resized = Plotly.Plots.resize(surface);
            /* A LANE'S NOTE KEEPS ITS ROW CLEAR at the new height (§ 6.2):
             * that lane's range again -- unless the person zoomed it, the
             * zoom theirs (§ 5.3); a reset returns to the new range either
             * way.  A lane with no note, a box whose height left the range
             * as it was, and a box with no height to keep a row in (a hidden
             * tab, ranged again when shown) change nothing. */
            const lanes = (lastPicture && lastPicture.lanes) || [];
            const patch = {};
            lanes.forEach((lane, i) => {
                if (!lane.note || !(panelPxFor(lastPicture, i) > LINE_PX)) return;
                const range = rangeFor(lastPicture, i);
                const was = ownRanges[i];
                if (was && range[0] === was[0] && range[1] === was[1]) return;
                const axis = surface._fullLayout && surface._fullLayout[axisKeyFor(i)];
                const zoomed = Boolean(was && axis && Array.isArray(axis.range)
                    && (axis.range[0] !== was[0] || axis.range[1] !== was[1]));
                if (!zoomed) patch[`${axisKeyFor(i)}.range`] = range;
                resetTo(i, range);
            });
            if (Object.keys(patch).length) Plotly.relayout(surface, patch);
            /* EACH LANE'S REASON AND TITLE FITTED AGAIN (§ 6.2), once the
             * library has drawn at the new size. */
            Promise.resolve(resized).then(fitWords, () => {});
        },

        /** The drawing as an image, at the size it stands at -- the data
         * URL Plotly makes of it (§ 8.3, `drawn`). */
        image(format) {
            if (disposed) return Promise.reject(
                new Error("the spectrum chart was disposed"));
            return Plotly.toImage(surface, { format: format,
                width: surface.clientWidth, height: surface.clientHeight });
        },

        /** One number goes up: where the click landed on the frequency axis. */
        onClick(cb) {
            clicked = cb;
        },

        /** The same number, continuously, or null over nowhere in particular. */
        onHover(cb) {
            hovered = cb;
        },

        purge() {
            if (disposed) return;
            disposed = true;
            Plotly.purge(surface);
            frame.remove();
        },
    };
}
