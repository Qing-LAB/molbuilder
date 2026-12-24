/* plot-box.js — a Plotly chart drawn into its box, and kept to it.
 *
 * THE ONE DOOR every Plotly chart of the Results page draws through
 * (`web/results.md` § 2.5, *Shared, not copied*); SpectrumChart keeps its own
 * sealed door to the same rules (`web/spectrumchart.md` § 11).
 *
 *   * The box states the size and the drawing fills it: the module's markup
 *     makes the element a box -- the `plot-box` class beside its own, so the
 *     box stands at its size before anything is drawn or after it is let go
 *     (`lib/plot-box.css`) -- its own class gives the height as
 *     `--plot-box-h`, and no layout carries a `width` or a `height`.  `draw`
 *     refuses an element that is not a box.
 *   * The drawing follows its BOX, not the window: a sidebar folding, a tab
 *     shown, a grid reflowing each change the box while the window sits still.
 *     So each box is watched and the chart redrawn at the box's size, and
 *     Plotly's own `responsive` -- the window's resize alone -- is off.
 *   * A box with no size -- in a hidden tab -- is not fitted: Plotly refuses a
 *     hidden plot, and the box's size comes back when it is shown, which the
 *     same watch sees -- the size it had forgotten while hidden, so a chart
 *     drawn meanwhile is fitted again even at the size it had.
 *   * Each y-axis title is fitted to its panel as drawn (`web/results.md`
 *     § 2.5, by `web/spectrumchart.md` § 6.2's rule): one line when it fits,
 *     else broken at its spaces, the words in parentheses kept together, the
 *     margin beside the axis widened by the lines it took (`automargin`) --
 *     the caller's own words, broken again at every draw and every fit, and
 *     sent again only when its lines change.
 */
(function (root) {
    "use strict";

    const BOX = "plot-box";
    const watching = new WeakMap();      // element -> its ResizeObserver
    const live = new WeakSet();          // the boxes a chart is drawn in
    const titled = new WeakMap();        // element -> {axis: {asked, drawn}}: the caller's words, the text drawn

    /* THE RULER titles are measured with: a canvas's own text metrics, in
     * the font Plotly drew the title in.  Where there is none, nothing is
     * broken. */
    let ruler = null;
    function _widthIn(font) {
        if (!ruler) {
            const canvas = root.document && root.document.createElement("canvas");
            ruler = (canvas && canvas.getContext) ? canvas.getContext("2d") : null;
        }
        return (text) => {
            if (!ruler || !font) return 0;
            ruler.font = font.size + "px " + font.family;
            return ruler.measureText(text).width;
        };
    }

    /* A TITLE BROKEN TO ITS PANEL (spectrumchart.md § 6.2): as many words to
     * a line as fit ``px``, measured as drawn; a parenthesised group -- the
     * unit -- is one word, and a word longer than the panel stands whole on
     * its own line. */
    function _brokenTo(text, px, widthOf) {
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
    }

    /* EACH Y-AXIS TITLE FITTED TO ITS PANEL as Plotly drew it -- the panel's
     * height and the title's font read off the drawing -- and sent again
     * only where its lines changed; a box with no height keeps one line. */
    function _fitTitles(el) {
        const words = titled.get(el);
        const full = el._fullLayout;
        if (!words || !full || !(el.clientHeight > 0)) return;
        const patch = {};
        Object.keys(words).forEach((key) => {
            const axis = full[key];
            if (!axis || !(axis._length > 0) || !axis.title || !axis.title.font) return;
            const text = _brokenTo(words[key].asked, axis._length,
                                   _widthIn(axis.title.font));
            if (text === words[key].drawn) return;
            words[key].drawn = text;
            patch[key + ".title.text"] = text;
        });
        if (Object.keys(patch).length) {
            try {
                Promise.resolve(root.Plotly.relayout(el, patch)).catch(() => {});
            } catch (_) { /* let go meanwhile */ }
        }
    }

    /* THE LAYOUT PLOTLY IS HANDED, AND THE CALLER'S TITLES KEPT: each
     * y-axis's words as the layout wrote them, kept for the fitting; the
     * layout the caller's, each titled axis set to widen its margin by the
     * lines its title takes unless the caller said otherwise. */
    function _layoutKeepingTitles(el, layout) {
        const words = {};
        const laid = Object.assign({}, layout);
        Object.keys(laid).forEach((key) => {
            if (!/^yaxis\d*$/.test(key) || !laid[key]) return;
            const title = laid[key].title;
            const text = typeof title === "string" ? title
                : (title && typeof title.text === "string" ? title.text : "");
            if (!text) return;
            words[key] = { asked: text, drawn: text };
            laid[key] = Object.assign({ automargin: true }, laid[key]);
        });
        titled.set(el, words);
        return laid;
    }

    /* Plotly's resize answers with a promise, rejected for a hidden plot;
     * the titles are fitted again at the size it drew. */
    function _fit(el) {
        try {
            Promise.resolve(root.Plotly.Plots.resize(el))
                .then(() => _fitTitles(el), () => {});
        } catch (_) { /* not drawn yet */ }
    }

    /* NO requestAnimationFrame COALESCING: rAF does not run in a tab that is
     * not rendering, so a pending flag set while the tab is hidden would
     * swallow every later resize.  Plotly debounces its own resize. */
    function _watch(el) {
        if (watching.has(el) || typeof root.ResizeObserver !== "function") return;
        // The size just drawn at: Plotly reads the computed size, which the
        // box's content-box sizing makes its content's -- the observer's too.
        const cs = root.getComputedStyle(el);
        let w = parseFloat(cs.width) || 0;
        let h = parseFloat(cs.height) || 0;
        const obs = new root.ResizeObserver((entries) => {
            const r = entries[entries.length - 1].contentRect;
            // HIDDEN, THE SIZE IS FORGOTTEN: a draw meanwhile -- a live
            // run's poll, a point picked that redraws every chart of a
            // report -- leaves its titles unfitted (no height to fit to), so
            // the box shown again is fitted even at the size it had.
            if (!r.width || !r.height) { w = 0; h = 0; return; }
            if (Math.abs(r.width - w) < 1 && Math.abs(r.height - h) < 1) return;
            w = r.width;
            h = r.height;
            _fit(el);
        });
        obs.observe(el);
        watching.set(el, obs);
    }

    /* PLOTLY'S TOOLBAR, LESS WHAT IS NOT OURS -- this door's rule, never a
     * caller's (web/results.md § 1.2): shown on hover, zoom, pan and reset
     * stay; the picture button goes, a chart's picture being its own
     * Export's; box and lasso select go, no chart here acting on a
     * selection; the logo and the share button go, each a way off the page
     * (the share button sends the chart's numbers to Plotly's cloud). */
    const TOOLBAR = { displayModeBar: "hover", displaylogo: false,
                      showSendToCloud: false,
                      modeBarButtonsToRemove: ["toImage", "select2d", "lasso2d"] };

    /** Draw ``traces`` with ``layout`` into ``el`` and keep it to its box.
     *  ``config`` is Plotly's, less ``responsive`` and the toolbar
     *  (``TOOLBAR``), which this door owns.
     *  ``exported`` -- ``{chart, path, chosen, data?, picture?}`` -- names
     *  a chart the chart table knows: its own Export goes in a strip above
     *  the drawing (`lib/chart-export.js`, web/results.md § 1.2). */
    function draw(el, traces, layout, config, exported) {
        if (!el.classList.contains(BOX)) {
            throw new Error("plotBox.draw: #" + (el.id || "?") + " is not a"
                + " plot box -- its markup carries no '" + BOX + "' class");
        }
        // A BOX WITH NO CHART IN IT holds only words standing in for one --
        // `say`'s, or a module's notice -- and they go before it is drawn.
        if (!live.has(el)) el.replaceChildren();
        const drawn = root.Plotly.react(el, traces, _layoutKeepingTitles(el, layout),
            Object.assign({}, config, TOOLBAR, { responsive: false }));
        live.add(el);
        _watch(el);
        if (exported) root.molbuilder.chartExport.install(el, exported);
        Promise.resolve(drawn).then(() => _fitTitles(el), () => {});
        return drawn;
    }

    /** A sentence in place of the chart -- why there is none: the chart let
     *  go first, so a later draw builds it afresh (Plotly's state left on
     *  an element whose drawing was overwritten updates a drawing that is
     *  no longer there), then the words, in the box at its size. */
    function say(el, text) {
        release(el);
        el.textContent = text;
    }

    /** The chart gone from ``el``: Plotly's state purged, the box let go. */
    function release(el) {
        const obs = watching.get(el);
        if (obs) { obs.disconnect(); watching.delete(el); }
        live.delete(el);
        titled.delete(el);
        try { root.Plotly.purge(el); } catch (_) { /* never drawn */ }
    }

    root.molbuilder = root.molbuilder || {};
    root.molbuilder.plotBox = { draw, say, release };
})(typeof window !== "undefined" ? window : this);
