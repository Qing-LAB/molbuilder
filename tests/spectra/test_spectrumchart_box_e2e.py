"""The chart's box, and the words above its plot, measured in a real browser.

`spectrumchart.md` § 11: *"The frame states its size; the surface fills it,
carries no padding, and never spills past it."*  All three from real breakage
on one day: a height that came from the plot collapsed to a strip; a padded
surface drew wider than its frame, because the plotting library asks the
surface how wide it is and the browser's answer counts padding in; and the
drawing then overflowed across the panel beside it.

WHY THIS IS NOT A REGEX ON `_style.css`.  A stylesheet is not a file, it is a
cascade: a page sheet, a reset, a `.spectrumchart *` shorthand or a later
rule in this very file can put the padding back, and the regex goes on
finding the declaration it was told to look for.  Computed style is the
answer the browser actually gives the library.
"""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.e2e


@pytest.fixture(scope="module")
def flask_server(isolated_projects_root_module):
    from support.live_server import serve
    with serve() as base_url:
        yield base_url


def test_the_frame_states_its_size_and_the_surface_carries_no_padding(
        page, flask_server):
    """Mount a real chart on the real server; read what the browser computed.

    The real app is used rather than a synthetic page because the module
    fetches two things through absolute URLs -- its own stylesheet at
    `/static/lib/spectrumchart/_style.css` and the plotting library at
    `/vendor/plotly.min.js`, which the app serves out of the installed
    `plotly` package -- and a hand-rolled fixture would have to reproduce
    both routes to prove anything about either.
    """
    page.goto(f"{flask_server}/results")
    got = page.evaluate("""async () => {
        const m = await import("/static/lib/spectrumchart/index.js");
        const pad = (el) => {
            const s = getComputedStyle(el);
            return [s.paddingTop, s.paddingRight, s.paddingBottom, s.paddingLeft];
        };
        const host = document.createElement("div");
        host.style.width = "640px";
        host.style.height = "320px";
        document.body.appendChild(host);
        const handle = await m.mount(host);
        const frame = host.querySelector(".spectrumchart");
        const surf  = host.querySelector(".spectrumchart-surface");
        if (!frame || !surf) {
            return {error: "the module mounted no frame/surface pair; "
                           + "host held: " + host.innerHTML.slice(0, 200)};
        }
        const cs = getComputedStyle(frame);
        const out = {surface: pad(surf),
                     overflow: cs.overflow,
                     // WHERE THE NUMBER CAME FROM, which is the whole claim.
                     // The token is `clamp(252px, 34vh, 460px)`, so its raw
                     // text can never equal a resolved `cs.height`: a PROBE
                     // is given that height and the browser resolves it, and
                     // the two resolved numbers are what get compared.
                     //
                     // It has to be this and not a two-mounts-two-hosts
                     // comparison, measured 2026-09-07: under `height: auto`
                     // the frame is the SAME height in a 320px host and a
                     // 700px one, because the plotting library sets an
                     // explicit height on the div it owns.  That version of
                     // this assertion passed the mutation it existed for.
                     stated: (() => {
                         const probe = document.createElement("div");
                         probe.style.height = "var(--spectrumchart-height)";
                         frame.appendChild(probe);
                         const h = getComputedStyle(probe).height;
                         probe.remove();
                         return h;
                     })(),
                     painted: cs.height,
                     surfaceInner: surf.clientWidth,
                     frameInner: frame.clientWidth};
        if (handle && handle.dispose) handle.dispose();
        host.remove();
        return out;
    }""")

    assert "error" not in got, got.get("error")
    assert got["surface"] == ["0px", "0px", "0px", "0px"], (
        f"the surface computes padding {got['surface']} -- the library asks "
        f"this element how wide it is and the browser counts padding in, so "
        f"the drawing comes out wider than the frame and is clipped")
    assert 0 < got["surfaceInner"] <= got["frameInner"], (
        f"the surface reports {got['surfaceInner']}px of drawable width "
        f"inside a {got['frameInner']}px frame")

    assert got["stated"], (
        "the frame declares no --spectrumchart-height token, so there is no "
        "stated height for the painted one to have come from")
    assert got["painted"] == got["stated"], (
        f"the frame paints {got['painted']} while its token says "
        f"{got['stated']} -- the height is coming from the content, and a "
        f"frame that takes its height from a child sized in PERCENT is a "
        f"definition in a circle the browser resolves to a strip")
    assert got["overflow"] == "hidden", (
        f"the frame computes overflow:{got['overflow']} -- a drawing that "
        f"exceeds it spills across whatever sits beside it")


#: (what, the window's height, the page's font size, the chart's width,
#: whether a mode waits on its strength): 1400 and 600 px windows put the
#: frame at its height's ceiling and floor (§ 11); a large page font is what
#: the toolbar must not take its height from; a mode waiting draws the note's
#: row; and a narrow chart puts the note and the readout side by side.
STRIPS = [
    ("a tall window", 1400, None, 900, False),
    ("a short window", 600, None, 900, False),
    ("a large page font", 1400, "24px", 900, False),
    ("a mode waiting on its strength", 600, None, 900, True),
    ("a narrow chart, a mode waiting", 900, None, 400, True),
]


@pytest.mark.parametrize("what, height, page_font, width, waits", STRIPS,
                         ids=[s[0] for s in STRIPS])
def test_the_words_above_the_plot_keep_clear_of_the_toolbar(
        page, flask_server, what, height, page_font, width, waits):
    """§ 6.3.1: the line naming the mode nearest the pointer is drawn on the
    chart's surface, "in the strip above the plot area, below the library's
    toolbar, which shows in the same corner on the same hover (§ 5.3) and
    never covers it; the note of § 6.2 ... has a row of its own above it".

    THE SILENT FAILURE: on a tall window the readout climbed under the
    toolbar and its words were covered as the pointer moved; beside the note
    on a narrow chart the two lines wrote over each other."""
    page.set_viewport_size({"width": 1200, "height": height})
    page.goto(f"{flask_server}/results")
    page.evaluate("""async ([font, width, waits]) => {
        if (font) {
            document.documentElement.style.fontSize = font;
            document.body.style.fontSize = font;
        }
        const m = await import("/static/lib/spectrumchart/index.js");
        const host = document.createElement("div");
        host.id = "readout-probe";
        host.style.width = width + "px";
        document.body.prepend(host);
        const chart = await m.mount(host);
        chart.setModes([
            { index: 1, freq:  323.5, values: { activity:  2.9 } },
            { index: 2, freq:  826.6, values: { activity:  5.4 } },
            { index: 3, freq: 1131.8, values: { activity: 12.9 } },
        ].concat(waits ? [{ index: 4, freq: 1490.0 }] : []));
        chart.setBroadening(20);
    }""", [page_font, width, waits])
    area = page.locator("#readout-probe .nsewdrag").bounding_box()
    page.mouse.move(area["x"] + area["width"] * 0.6, area["y"] + area["height"] / 2)
    page.wait_for_function("""() => [...document.querySelectorAll(
        '#readout-probe .annotation-text')].some((t) => /mode \\d/.test(t.textContent))""")
    got = page.evaluate("""() => {
        const box = (el) => { const r = el.getBoundingClientRect();
                              return { top: r.top, bottom: r.bottom,
                                       left: r.left, right: r.right }; };
        const said = (re) => [...document.querySelectorAll(
            '#readout-probe .annotation-text')].find((t) => re.test(t.textContent));
        const bar = document.querySelector('#readout-probe .modebar');
        const note = said(/not computed/);
        return { readout: box(said(/mode \\d/)), note: note && box(note),
                 toolbar: bar && box(bar),
                 surface: box(document.querySelector('#readout-probe .spectrumchart-surface')),
                 plot: box(document.querySelector('#readout-probe .nsewdrag')) };
    }""")
    readout, note, toolbar = got["readout"], got["note"], got["toolbar"]
    surface, plot = got["surface"], got["plot"]
    apart = lambda a, b: (a["bottom"] <= b["top"] or b["bottom"] <= a["top"]
                          or a["right"] <= b["left"] or b["right"] <= a["left"])
    assert toolbar, "no toolbar drawn to keep clear of"
    assert apart(readout, toolbar), (
        f"on {what} the toolbar {toolbar} covers the readout {readout}")
    assert bool(note) == waits, f"on {what} the note is {'missing' if waits else 'drawn'}"
    if waits:
        assert apart(note, toolbar), f"on {what} the toolbar {toolbar} covers the note {note}"
        assert apart(note, readout), (
            f"on {what} the note {note} and the readout {readout} overlap")
    for name, line in (("readout", readout), ("note", note)):
        if not line:
            continue
        assert surface["top"] <= line["top"], (
            f"on {what} the {name} {line} is cut off above the surface {surface}")
        assert line["bottom"] <= plot["top"], (
            f"on {what} the {name} {line} is inside the plot {plot}")


#: A Raman lane that first draws empty -- the spectrum page's at no laser --
#: then its strengths at 633 nm, its note in the corner over the strongest
#: band, a C-H stretch at the right edge; the infrared lane below it.
_TWO_LANES_AT_A_LASER = """async () => {
    const m = await import("/static/lib/spectrumchart/index.js");
    const host = document.createElement("div");
    host.id = "zoom-probe";
    host.style.width = "900px";
    document.body.prepend(host);
    const chart = await m.mount(host, { channels: [
        { key: "raman", label: "Raman", unit: "Å⁴/amu", direction: "up" },
        { key: "ir", label: "IR", unit: "km/mol", direction: "down" }] });
    const bands = [[400, 2, 1], [1000, 30, 2], [1600, 25, 5], [3050, 40, 10],
                   [3070, 120, 15]];
    chart.setBroadening(20);
    chart.setModes(bands.map(([freq, , ir], i) =>
        ({ index: i + 1, freq, values: { ir } })));
    chart.setModes(bands.map(([freq, raman, ir], i) =>
        ({ index: i + 1, freq, values: { raman, ir } })));
    chart.setLaneNote("raman", "laser 633 nm");
}"""

#: What the person sees of each lane's range, and where the note and the
#: Raman lane's tallest band are drawn, in pixels.
_DRAWN = """() => {
    const gd = document.querySelector("#zoom-probe .spectrumchart-surface");
    const fl = gd._fullLayout;
    const tops = [...gd.querySelectorAll(
        ".subplot.xy .barlayer .point path, .subplot.xy .scatterlayer .trace .lines path")]
        .map((p) => p.getBoundingClientRect().top);
    const note = [...gd.querySelectorAll("g.annotation")]
        .find((a) => a.textContent === "laser 633 nm");
    return { y: [...fl.yaxis.range], y2: [...fl.yaxis2.range],
             wide: gd.clientWidth, tall: gd.clientHeight,
             band: Math.min(...tops),
             note: note.querySelector("rect.bg").getBoundingClientRect().bottom };
}"""

#: The box changed from (wide, tall) and the library has filled it.
_SETTLED = ("([wide, tall]) => { const gd = document.querySelector("
            "'#zoom-probe .spectrumchart-surface'); const fl = gd._fullLayout;"
            " return (gd.clientWidth !== wide || gd.clientHeight !== tall)"
            " && fl.width === gd.clientWidth && fl.height === gd.clientHeight; }")


def _zoom(page, subplot):
    """A person's box drag inside one lane's plot area."""
    area = page.locator(
        f'#zoom-probe .nsewdrag[data-subplot="{subplot}"]').bounding_box()
    page.mouse.move(area["x"] + area["width"] * 0.3, area["y"] + area["height"] * 0.4)
    page.mouse.down()
    page.mouse.move(area["x"] + area["width"] * 0.6, area["y"] + area["height"] * 0.8,
                    steps=8)
    page.mouse.up()


def test_a_zoom_the_person_set_stays_as_the_box_changes(page, flask_server):
    """§ 5.3, § 8.4 resize: a zoom is the person's -- each lane's, the one
    with a note included -- and stays while the box changes: a narrower
    chart (a sidebar folding), then a taller one (the window).  THE SILENT
    FAILURE: with a laser applied, every change of the box snapped both
    lanes back to their full height, the band being studied flat at the
    bottom of its panel."""
    page.set_viewport_size({"width": 1200, "height": 900})
    page.goto(f"{flask_server}/results")
    page.evaluate(_TWO_LANES_AT_A_LASER)
    _zoom(page, "xy")
    _zoom(page, "xy2")
    zoomed = page.evaluate(_DRAWN)
    page.evaluate("() => { document.getElementById('zoom-probe').style.width = '860px'; }")
    page.wait_for_function(_SETTLED, arg=[zoomed["wide"], zoomed["tall"]])
    narrower = page.evaluate(_DRAWN)
    page.set_viewport_size({"width": 1200, "height": 1150})
    page.wait_for_function(_SETTLED, arg=[narrower["wide"], narrower["tall"]])
    taller = page.evaluate(_DRAWN)
    for after in (narrower, taller):
        assert (after["y"], after["y2"]) == (zoomed["y"], zoomed["y2"]), (
            zoomed, after)
    assert narrower["wide"] < zoomed["wide"], (zoomed, narrower)
    assert taller["tall"] > zoomed["tall"], (zoomed, taller)


def test_a_reset_returns_the_charts_own_range(page, flask_server):
    """§ 5.3, § 6.2: the toolbar's *Reset axes* returns a zoomed lane (the
    Raman lane, the one zoomed and read here; the toolbar resets every
    lane), and a double-click the lane it lands in, to the chart's own
    range at its height now -- the Raman lane's tallest band below the
    note -- after a
    zoom and a change of the window's height; a double-click on a lane as
    drawn leaves it as drawn.  THE SILENT FAILURES: the lane reset to the
    range the library first drew it at, empty at no laser, 0 to 1 -- its
    bands run off the top of the panel; a double-click on a lane nobody
    zoomed fitting it to its bands, the tallest under the note."""
    page.set_viewport_size({"width": 1200, "height": 900})
    page.goto(f"{flask_server}/results")
    page.evaluate(_TWO_LANES_AT_A_LASER)
    own = page.evaluate(_DRAWN)
    area = page.locator('#zoom-probe .nsewdrag[data-subplot="xy"]').bounding_box()
    page.mouse.dblclick(area["x"] + area["width"] / 2, area["y"] + area["height"] / 2)
    as_drawn = page.evaluate(_DRAWN)
    assert as_drawn["y"] == own["y"], (own, as_drawn)
    assert as_drawn["band"] >= as_drawn["note"], as_drawn
    page.wait_for_timeout(400)
    _zoom(page, "xy")
    page.set_viewport_size({"width": 1200, "height": 1150})
    page.wait_for_function(_SETTLED, arg=[own["wide"], own["tall"]])
    area = page.locator('#zoom-probe .nsewdrag[data-subplot="xy"]').bounding_box()
    page.mouse.move(area["x"] + area["width"] / 2, area["y"] + area["height"] / 2)
    page.click('#zoom-probe .modebar-btn[data-title="Reset axes"]')
    by_button = page.evaluate(_DRAWN)
    _zoom(page, "xy")
    # A person's pause: the library counts a press within 300 ms of the
    # last -- the drag's -- as one more click.
    page.wait_for_timeout(400)
    page.mouse.dblclick(area["x"] + area["width"] / 2, area["y"] + area["height"] / 2)
    by_double_click = page.evaluate(_DRAWN)
    for how, after in (("Reset axes", by_button), ("a double-click", by_double_click)):
        assert after["y"][1] > 120, (how, after)
        assert after["band"] >= after["note"], (how, after)
