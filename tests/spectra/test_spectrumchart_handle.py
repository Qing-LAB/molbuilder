"""SpectrumChart `index.js` — the handle, driven exactly as a page drives it.

`web/spectrumchart.md` § 12's middle level: node, with a stand-in that takes
the drawing LIBRARY's
place. Nothing here reaches past `mount`; every fact goes in through a door and
the only thing that comes back is a click.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests._node_esm import run_node

MODULE = (
    Path(__file__).resolve().parents[2]
    / "molbuilder" / "web" / "static" / "lib" / "spectrumchart"
)
ENTRY = MODULE / "index.js"

DOM = (Path(__file__).resolve().parents[1] / "support" / "molview_dom_standin.js").read_text()

BROWSER = DOM + """
/* Browser behaviours the shared stand-in does not carry, added here rather than
   in it: a head that loads what you append, and replaceChildren. */
const head = document.createElement("head");
const appendToHead = head.appendChild.bind(head);
head.appendChild = (node) => {
    appendToHead(node);
    queueMicrotask(() => { if (node.onload) node.onload(); });
    return node;
};
document.head = head;
document.querySelector = () => null;

const PLOTLY_CALLS = [];
globalThis.__calls = PLOTLY_CALLS;
globalThis.Plotly = {
    react(el, traces, layout, config) {
        PLOTLY_CALLS.push({ call: "react", traces, layout });
        const area = document.createElement("div");
        area.className = "nsewdrag";
        area.getBoundingClientRect = () => ({ left: 0, width: 1000, top: 0, height: 200 });
        el.appendChild(area);
        el.querySelector = (sel) => (sel === ".nsewdrag" ? area : null);
        el._fullLayout = { xaxis: { range: [0, 1000] } };   // 1 px == 1 cm-1
    },
    restyle(el, update, indices) { PLOTLY_CALLS.push({ call: "restyle", update, indices }); },
    relayout(el, patch) { PLOTLY_CALLS.push({ call: "relayout", patch }); },
    purge() { PLOTLY_CALLS.push({ call: "purge" }); },
    Plots: { resize() { PLOTLY_CALLS.push({ call: "resize" }); } },
};

globalThis.__observed = [];
globalThis.ResizeObserver = class {
    constructor(fn) { this.fn = fn; }
    observe(el) { globalThis.__observed.push(el); el.__resize = this.fn; }
    disconnect() { globalThis.__observed = globalThis.__observed.filter(e => e.__resize !== this.fn); }
};

globalThis.__host = function () {
    const host = document.createElement("div");
    host.clientWidth = 900;
    host.replaceChildren = () => { host.children.length = 0; };
    host._customProps = {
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

globalThis.__move = function (host, atCm1) {
    const el = host.children[0].children[0];
    el.dispatch("mousemove", { clientX: atCm1, clientY: 100, target: el });
};
globalThis.__leave = function (host) {
    host.children[0].children[0].dispatch("mouseleave", {});
};
globalThis.__click = function (host, atCm1) {
    const el = host.children[0].children[0];
    el.dispatch("click", { clientX: atCm1, clientY: 100, target: el });
};
"""

# A mode carries one value PER CHANNEL, not "the activity": one Hessian
# yields several property derivatives on one set of eigenvectors, so
# activity is an attribute of a mode in a channel.  These tests declare no
# channels at mount, so the chart draws its single generic lane, keyed
# "activity" -- which is what a caller with only one quantity still means.
MODES = [
    {"index": 1, "freq": 100.0, "values": {"activity": 4.0}, "imaginary": False},
    {"index": 2, "freq": 500.0, "values": {"activity": 9.0}, "imaginary": False},
    {"index": 3, "freq": 900.0, "values": {"activity": 2.0}, "imaginary": False},
]


def drive(body: str, *, modes=MODES):
    program = (
        f"const {{ mount }} = await import({json.dumps(ENTRY.resolve().as_uri())});\n"
        f"const MODES = {json.dumps(modes)};\n"
        "const host = globalThis.__host();\n"
        "const picked = [];\n"
        "const chart = await mount(host, { onSelect: (i) => picked.push(i) });\n"
        f"{body}"
    )
    return run_node([], program, globals_js=BROWSER)


def last_react(calls):
    return [c for c in calls if c["call"] == "react"][-1]


# --- § 7  mount and dispose --------------------------------------------------

def test_a_host_that_is_not_an_element_is_the_one_refusal():
    """§ 8.2 — it resolves with ok false and a message; it does not throw."""
    program = (
        f"const {{ mount }} = await import({json.dumps(ENTRY.resolve().as_uri())});\n"
        "const bad = await mount(null);\n"
        "const alsoBad = await mount('#chart');\n"
        "bad.dispose(); alsoBad.dispose();\n"
        "console.log(JSON.stringify({ keys: Object.keys(bad).sort(),"
        " ok: bad.ok, hasMessage: typeof bad.error === 'string' && bad.error.length > 0,"
        " second: alsoBad.ok }));"
    )
    got = run_node([], program, globals_js=BROWSER)
    assert got == {"keys": ["dispose", "error", "ok"], "ok": False,
                   "hasMessage": True, "second": False}


def test_the_module_owns_the_inside_of_its_host():
    """§ 7 — mount empties it, dispose empties it again, twice is safe."""
    got = drive(
        "console.log(JSON.stringify({"
        " afterMount: host.children.map(c => c.className),"
        " disposedTwice: (chart.dispose(), chart.dispose(), host.children.length) }));"
    )
    assert got == {"afterMount": ["spectrumchart"], "disposedTwice": 0}


def test_dispose_stops_the_box_watcher():
    """§ 7 — a resize after dispose draws nothing."""
    got = drive(
        "host.__resize();\n"
        "chart.dispose();\n"
        "__calls.length = 0;\n"
        "if (host.__resize) host.__resize();\n"
        "console.log(JSON.stringify(__calls.map(c => c.call)));"
    )
    assert got == []


def test_a_box_that_changes_size_redraws_while_the_window_sits_still():
    """§ 5.4 — the module watches its own box."""
    got = drive(
        "__calls.length = 0;\n"
        "host.__resize();\n"
        "console.log(JSON.stringify(__calls.map(c => c.call)));"
    )
    assert got == ["resize"]


# --- § 8.3  the doors --------------------------------------------------------

def test_the_handle_is_the_doors_and_nothing_else():
    """§ 4 — no hidden way in; § 8.3 — nothing the caller wrote is read back,
    and one door reads back what is drawn."""
    got = drive("console.log(JSON.stringify(Object.keys(chart).sort()));")
    assert got == ["dispose", "drawn", "ok", "refit", "setAbsentWords",
                   "setBroadening", "setDisplayFloor", "setLaneNote",
                   "setModes", "setSelected"]


def test_what_is_drawn_is_read_back_through_its_one_door():
    """§ 8.3 `drawn` -- each lane's bands as drawn and its curve as computed:
    a band the display floor hides comes back null, the others their
    values, and the curve reaches the strongest band; at zero width there is
    no curve.  The silent failure: a chart's export holding a band the
    person hid, or a curve that is not the one on screen."""
    got = drive(
        "chart.setModes(MODES);\nchart.setBroadening(20);\n"
        "chart.setDisplayFloor(30);\n"
        "const d = chart.drawn();\nchart.setBroadening(0);\n"
        "const bare = chart.drawn();\n"
        "console.log(JSON.stringify({ keys: d.lanes.map(l => l.key),"
        " x: d.lanes[0].sticks.x, y: d.lanes[0].sticks.y,"
        " peak: Math.max(...d.lanes[0].curve.y),"
        " same: d.lanes[0].curve.x.length === d.lanes[0].curve.y.length,"
        " bare: bare.lanes[0].curve, image: typeof d.image }));")
    assert got["keys"] == ["activity"], got
    assert got["x"] == [100.0, 500.0, 900.0], got
    assert got["y"] == [4.0, 9.0, None], got        # 2 < 30 % of 9: hidden
    assert got["same"] and 9.0 <= got["peak"] < 9.1, got
    assert got["bare"] is None and got["image"] == "function", got


def test_an_empty_lane_says_the_callers_words_until_restored():
    """§ 6.2, § 8.3 setAbsentWords -- a lane with no value says the caller's
    reason across its own panel in place of *not computed*, ``null``
    restores it, and its axis names its quantity alone throughout: the
    spectrum page's Raman lane waiting on a laser beside a drawn infrared
    lane (`web/spectra.md` § 3.3), whose reason, on the axis, ran into the
    infrared lane's title."""
    got = drive(
        "const two = await mount(globalThis.__host(), { channels: [\n"
        "  { key: 'raman', label: 'Raman', unit: 'A4/amu', direction: 'up' },\n"
        "  { key: 'ir', label: 'IR', unit: 'km/mol', direction: 'down' }] });\n"
        "two.setModes([{ index: 1, freq: 100, values: { ir: 4 } },\n"
        "              { index: 2, freq: 500, values: { ir: 9 } }]);\n"
        "const drawn = () => { const r = __calls.filter(c => c.call === 'react');\n"
        "  const l = r[r.length - 1].layout;\n"
        "  return { titles: Object.keys(l).filter(k => k.startsWith('yaxis'))\n"
        "             .sort().map(k => (l[k].title || {}).text),\n"
        "           panel: (l.annotations || []).filter(a => a.yref === 'y domain')\n"
        "             .map(a => a.text) }; };\n"
        "two.setAbsentWords('raman', 'type the laser');\n"
        "const said = drawn();\n"
        "two.setAbsentWords('raman', null);\n"
        "console.log(JSON.stringify({ said, restored: drawn() }));")
    assert got["said"] == {"titles": ["Raman (A4/amu)", "IR (km/mol)"],
                           "panel": ["type the laser"]}, got
    assert got["restored"] == {"titles": ["Raman (A4/amu)", "IR (km/mol)"],
                               "panel": ["not computed"]}, got


#: A Raman lane waiting beside a drawn infrared lane, and what each lane's
#: panel holds as drawn: every annotation in a lane's own domain, the panel
#: it is in (the first lane's, ``y``; the second's, ``y2``), its words,
#: colour, corner and ground.
_TWO_LANES = (
    "const twoHost = globalThis.__host();\n"
    "const two = await mount(twoHost, { channels: [\n"
    "  { key: 'raman', label: 'Raman', unit: 'A4/amu', direction: 'up' },\n"
    "  { key: 'ir', label: 'IR', unit: 'km/mol', direction: 'down' }] });\n"
    "const panel = () => { const r = __calls.filter(c => c.call === 'react');\n"
    "  return (r[r.length - 1].layout.annotations || [])\n"
    "    .filter(a => a.yref && a.yref.endsWith('domain'))\n"
    "    .map(a => ({ panel: a.yref, text: a.text, colour: a.font.color,\n"
    "                 x: a.x, y: a.y, ground: a.bgcolor || null })); };\n")


def test_words_that_ask_are_drawn_in_the_attention_colour():
    """§ 6.2, § 8.3 setAbsentWords -- words given the tone ``attention``,
    what the person must name first, are drawn in the chart's attention
    colour; the same words with no tone in the colour of what is not
    computed; a tone the door does not know leaves the words and tone set
    standing.  The spectrum page's Raman lane at no laser (`web/spectra.md`
    § 3.3).  THE SILENT FAILURE: what the person must do before the lane can
    draw, drawn as grey as a footnote (the user, 2026-12-07: "when none was
    set, it is clear (with some colored message)")."""
    got = drive(
        _TWO_LANES +
        "two.setModes([{ index: 1, freq: 100, values: { ir: 4 } }]);\n"
        "two.setAbsentWords('raman', 'type the laser', 'attention');\n"
        "const asks = panel();\n"
        "two.setAbsentWords('raman', 'type the laser', 'loud');\n"
        "const stands = panel();\n"
        "two.setAbsentWords('raman', 'type the laser');\n"
        "console.log(JSON.stringify({ asks, stands, plain: panel() }));")
    assert [(a["panel"], a["text"], a["colour"]) for a in got["asks"]] == [
        ("y domain", "type the laser", "#ffbb00")], got
    assert got["stands"] == got["asks"], got
    assert [(a["text"], a["colour"]) for a in got["plain"]] == [
        ("type the laser", "#666666")], got


def test_a_lane_names_what_it_is_drawn_at_in_its_corner():
    """§ 6.2, § 8.3 setLaneNote -- a lane's note stands in its own panel's
    top-right corner, in the ink, on the chart's ground, whether the lane
    waits or draws; ``null`` removes it.  The spectrum page's Raman lane at
    633 nm (`web/spectra.md` § 3.3).  THE SILENT FAILURE: a Raman spectrum
    on screen, or exported from the chart, that does not say which laser it
    was drawn at (the user, 2026-12-07: "when one is selected it is also
    displayed with some normal color on the corner")."""
    got = drive(
        _TWO_LANES +
        "two.setModes([{ index: 1, freq: 100, values: { ir: 4 } }]);\n"
        "two.setLaneNote?.('raman', 'laser 633 nm');\n"
        "const waiting = panel();\n"
        "two.setModes([{ index: 1, freq: 100, values: { ir: 4, raman: 2 } }]);\n"
        "const drawing = panel();\n"
        "two.setLaneNote?.('raman', null);\n"
        "console.log(JSON.stringify({ waiting, drawing, gone: panel() }));")
    corner = {"panel": "y domain", "text": "laser 633 nm", "colour": "#eeeeee",
              "x": 1, "y": 1, "ground": "#111111"}
    assert corner in got["waiting"], got
    assert got["drawing"] == [corner], got
    assert got["gone"] == [], got


def test_a_lanes_note_covers_no_band_at_any_height():
    """§ 6.2, § 8.4 resize -- while a lane names what it is drawn at, its
    tallest band ends below the note's row: the 15 px a line of the chart's
    words stands, at the top of the lane's panel -- at the surface's height,
    and again after the box changes size; with no note, the lane keeps its
    plain range, and a resize ranges no lane without a note, nor one whose
    height did not move.  The spectrum page's Raman lane at 633 nm, its
    strongest band at the right edge, where C-H stretches stand.  THE SILENT
    FAILURES: the corner's *laser 633 nm* drawn over the top of the strongest
    band; the infrared lane's zoom taken away each time the box changes."""
    got = drive(
        _TWO_LANES +
        "const surface = twoHost.children[0].children[0];\n"
        "surface.clientHeight = 300;\n"
        "two.setModes([{ index: 1, freq: 100, values: { ir: 4, raman: 3 } },\n"
        "              { index: 2, freq: 3070, values: { ir: 1, raman: 120 } }]);\n"
        "const at = () => { const r = __calls.filter(c => c.call === 'react');\n"
        "  return r[r.length - 1].layout; };\n"
        "const plain = at().yaxis.range;\n"
        "two.setLaneNote('raman', 'laser 633 nm');\n"
        "const noted = at();\n"
        "surface.clientHeight = 200;\n"
        "twoHost.__resize();\n"
        "const again = __calls.filter(c => c.call === 'relayout').pop();\n"
        "const relayouts = __calls.filter(c => c.call === 'relayout').length;\n"
        "twoHost.__resize();\n"
        "const still = __calls.filter(c => c.call === 'relayout').length - relayouts;\n"
        "console.log(JSON.stringify({ plain, noted, again: again && again.patch, still }));")
    layout = got["noted"]
    m, (lo, hi) = layout["margin"], layout["yaxis"]["domain"]

    def clear_px(height, top):
        # The pixels between the strongest band's top (120) and the panel's.
        panel_px = (height - m["t"] - m["b"]) * (hi - lo)
        return (top - 120) / top * panel_px

    assert clear_px(300, layout["yaxis"]["range"][1]) >= 15, got
    assert got["again"] is not None, got
    assert clear_px(200, got["again"]["yaxis.range"][1]) >= 15, got
    assert "yaxis2.range" not in got["again"], got
    assert got["still"] == 0, got
    assert got["plain"][1] < layout["yaxis"]["range"][1], got


def test_a_lane_whose_values_hold_no_band_draws_none_and_says_why():
    """§ 6.2, § 8.3 setAbsentWords -- a lane WITH values that its caller
    says holds no band draws no stick and no curve and says the caller's
    word across its panel, rather than scaling its residue to full height;
    ``null`` draws its values again.  The rule of what a band is lives with
    the caller (the spectrum page's: the load door's `band`,
    `web/spectra.md` § 3), never here.  The silent failure: a lane of
    numerical dust drawn as a full-height spectrum beside the word that
    says it holds no band."""
    got = drive(
        "const two = await mount(globalThis.__host(), { channels: [\n"
        "  { key: 'raman', label: 'Raman', unit: 'A4/amu', direction: 'up' },\n"
        "  { key: 'ir', label: 'IR', unit: 'km/mol', direction: 'down' }] });\n"
        "two.setModes([{ index: 1, freq: 100, values: { raman: 3, ir: 2e-9 } },\n"
        "              { index: 2, freq: 500, values: { raman: 7, ir: 5e-9 } }]);\n"
        "two.setBroadening(20);\n"
        "const lane = (k) => two.drawn().lanes.find(l => l.key === k);\n"
        "const panel = () => { const r = __calls.filter(c => c.call === 'react');\n"
        "  return (r[r.length - 1].layout.annotations || [])\n"
        "    .filter(a => a.yref && a.yref.endsWith('domain')).map(a => a.text); };\n"
        "two.setAbsentWords('ir', 'no band');\n"
        "const none = { y: lane('ir').sticks.y, curve: lane('ir').curve,\n"
        "               raman: lane('raman').sticks.y, panel: panel() };\n"
        "two.setAbsentWords('ir', null);\n"
        "const back = { y: lane('ir').sticks.y, curve: lane('ir').curve !== null,\n"
        "               panel: panel() };\n"
        "console.log(JSON.stringify({ none, back }));")
    assert got["none"] == {"y": [None, None], "curve": None,
                           "raman": [3.0, 7.0], "panel": ["no band"]}, got
    assert got["back"] == {"y": [2e-9, 5e-9], "curve": True,
                           "panel": []}, got


def test_selecting_recolours_and_does_not_redraw():
    """§ 5.1 — the door says the cost: no curve, no axis, one restyle."""
    got = drive(
        "chart.setModes(MODES);\nchart.setBroadening(20);\n__calls.length = 0;\n"
        "chart.setSelected(2);\n"
        "console.log(JSON.stringify(__calls.map(c => c.call)));"
    )
    assert got == ["restyle"]


def _stick_colours(react):
    """The selectable sticks' colours, found rather than assumed.

    With a rug drawn on top of every mode they are not the last trace, and
    an index would silently read the rug's marker.  The
    sticks are the bar trace that carries a per-point colour list.
    """
    for t in react["traces"]:
        if t.get("type") == "bar" and isinstance(
                (t.get("marker") or {}).get("color"), list):
            return t["marker"]["color"]
    raise AssertionError(f"no stick trace in {react['traces']!r}")


def test_the_chosen_mode_is_the_one_the_caller_named():
    calls = drive(
        "chart.setModes(MODES);\nchart.setSelected(2);\n"
        "console.log(JSON.stringify(__calls));"
    )
    assert calls[-1]["update"]["marker.color"] == [["#3333ff", "#00ff00", "#3333ff"]]


#: A lane whose second mode has no strength yet: it is marked, not a stick.
WITH_A_PENDING_MODE = [
    {"index": 1, "freq": 100.0, "values": {"activity": 4.0}},
    {"index": 2, "freq": 300.0},
    {"index": 3, "freq": 500.0, "values": {"activity": 9.0}},
    {"index": 4, "freq": 900.0, "values": {"activity": 2.0}},
]


def test_the_highlight_lands_on_its_own_mark_past_a_mode_with_no_strength():
    """§ 6.3.1: "moving over a band recolours that mode, and only it", and a
    chosen mode is drawn as chosen (§ 8.3) -- each on its own mark: its
    stick, or, for a mode with no strength in the lane, its × (§ 6.2), which
    stands through a redraw while it is chosen.

    THE SILENT FAILURE: the chosen colour one stick to the side of the mode
    the table shows, the pointer's colour on a neighbour."""
    got = drive(
        "chart.setModes(MODES);\nchart.setBroadening(20);\n"
        "const last = (call) => __calls.filter(c => c.call === call).pop();\n"
        "const traces = () => last('react').traces;\n"
        "const at = { bars: traces().findIndex(t => t.type === 'bar'),\n"
        "             marks: traces().findIndex(t => t.marker && t.marker.symbol === 'x') };\n"
        "const xs = { bars: traces()[at.bars].x, marks: traces()[at.marks].x };\n"
        "const painted = () => { const r = last('restyle');\n"
        "  return { on: r.indices, colours: r.update['marker.color'] }; };\n"
        "chart.setSelected(3);\nconst chosen = painted();\n"
        "__move(host, 905);\nconst hovered = painted();\n"
        "__move(host, 305);\nconst overMark = painted();\n"
        "chart.setSelected(2);\nconst markChosen = painted();\n"
        "chart.setBroadening(30);\n"
        "const after = traces().find(t => t.marker && t.marker.symbol === 'x');\n"
        "console.log(JSON.stringify({ at, xs, chosen, hovered, overMark, markChosen,\n"
        "  after: after.marker.color }));",
        modes=WITH_A_PENDING_MODE,
    )
    plain, chosen, hovered, pending = "#3333ff", "#00ff00", "#cccc00", "#666666"
    assert got["xs"] == {"bars": [100, 500, 900], "marks": [300]}
    on = [got["at"]["bars"], got["at"]["marks"]]
    assert got["chosen"] == {"on": on, "colours": [[plain, chosen, plain], [pending]]}
    assert got["hovered"] == {"on": on, "colours": [[plain, chosen, hovered], [pending]]}
    assert got["overMark"] == {"on": on, "colours": [[plain, chosen, plain], [hovered]]}, (
        "the pointer over the mode with no strength lit a stick, not its ×")
    assert got["markChosen"] == {"on": on, "colours": [[plain, plain, plain], [chosen]]}
    assert got["after"] == [chosen], "the chosen ×'s colour went at a redraw"


def test_the_choice_shows_in_the_first_panel_that_draws():
    """§ 6.3.1: chosen is shown once, "in the first panel with something
    drawn" -- the spectrum page's Raman lane waiting on a laser above a drawn
    infrared lane (`web/spectra.md` § 3.3).

    THE SILENT FAILURE: the choice painted on the empty panel's invisible
    sticks, and nothing on the chart saying which mode is picked.  Its plain
    sticks keep their channel's colour."""
    got = drive(
        "const two = await mount(globalThis.__host(), { channels: [\n"
        "  { key: 'raman', label: 'Raman', unit: 'A4/amu', direction: 'up' },\n"
        "  { key: 'ir', label: 'IR', unit: 'km/mol', direction: 'down' }] });\n"
        "two.setModes([{ index: 1, freq: 100, values: { ir: 4 } },\n"
        "              { index: 2, freq: 500, values: { ir: 9 } }]);\n"
        "const traces = __calls.filter(c => c.call === 'react').pop().traces;\n"
        "const irBars = traces.findIndex(t => t.type === 'bar' && t.yaxis === 'y2');\n"
        "two.setSelected(2);\n"
        "const r = __calls.filter(c => c.call === 'restyle').pop();\n"
        "console.log(JSON.stringify({ irBars, on: r.indices,\n"
        "  colours: r.update['marker.color'][0] }));")
    assert got["on"] == [got["irBars"]], got
    assert got["colours"] == ["#bb6600", "#00ff00"], got


def test_the_selection_is_recorded_before_any_modes_exist():
    """§ 8.3 — order does not matter, and a mirror that refused would drift."""
    calls = drive(
        "chart.setSelected(3);\nchart.setModes(MODES);\n"
        "console.log(JSON.stringify(__calls));"
    )
    colours = _stick_colours(last_react(calls))
    assert colours == ["#3333ff", "#3333ff", "#00ff00"]


def test_an_index_no_list_holds_highlights_nothing_and_raises_nothing():
    """§ 8.3 — and it costs nothing either: no colour changes, so no call is
    made. What is asserted is the state on screen, not the traffic."""
    calls = drive(
        "chart.setModes(MODES);\n__calls.length = 0;\nchart.setSelected(99);\n"
        "console.log(JSON.stringify(__calls));"
    )
    assert calls == []


def test_a_bad_width_leaves_the_one_already_set_standing():
    """§ 8.3 — substituting a default would hide the caller's bug."""
    got = drive(
        "chart.setModes(MODES);\nchart.setBroadening(20);\n"
        "const before = __calls.length;\n"
        "chart.setBroadening(-5);\nchart.setBroadening('wide');\nchart.setBroadening(NaN);\n"
        "console.log(JSON.stringify(__calls.length - before));"
    )
    assert got == 0


def test_an_empty_list_is_a_state_not_a_failure():
    got = drive(
        "chart.setModes([]);\n"
        "console.log(JSON.stringify(last(__calls).traces[0].x));\n"
        "function last(a) { return a.filter(c => c.call === 'react').pop(); }"
    )
    assert got == []


# --- § 6.1  what a list must be ----------------------------------------------

def test_one_malformed_record_empties_the_chart():
    """§ 6.1 — the refusal takes the whole call, and the last spectrum does not
    stay on screen looking as though it worked."""
    got = drive(
        "chart.setModes(MODES);\n"
        "chart.setModes([{ index: 1, freq: 100 }, { index: 2 }]);\n"
        "console.log(JSON.stringify(__calls.filter(c => c.call === 'react').pop().traces.pop().x));"
    )
    assert got == []


def test_the_same_index_twice_is_refused():
    got = drive(
        "chart.setModes([{ index: 7, freq: 100, activity: 1 },"
        " { index: 7, freq: 200, activity: 1 }]);\n"
        "console.log(JSON.stringify(__calls.filter(c => c.call === 'react').pop().traces.pop().x));"
    )
    assert got == []


def test_a_list_that_is_not_a_list_is_refused():
    got = drive(
        "chart.setModes('modes');\n"
        "console.log(JSON.stringify(__calls.filter(c => c.call === 'react').pop().traces.pop().x));"
    )
    assert got == []


# --- § 6.2  heights only where strengths exist --------------------------------

def test_an_imaginary_mode_is_marked_apart_in_every_lane():
    """§ 6.4 — an imaginary mode is marked apart, in every lane it is drawn
    in: the second lane, which draws its channel's colour and shows no
    selection, marks it too -- and the first lane's choice of it does not
    hide the mark there.

    THE SILENT FAILURE (F10's reading, 2026-11-16): a later lane drew every
    stick in its channel's colour, so an imaginary mode read there as an
    ordinary line."""
    program = (
        f"const {{ mount }} = await import({json.dumps(ENTRY.resolve().as_uri())});\n"
        f"const MODES = {json.dumps(MODES)};\n"
        "const host = globalThis.__host();\n"
        "const chart = await mount(host, { onSelect: () => {},\n"
        "  channels: [{ key: 'raman', label: 'Raman', unit: '', direction: 'up' },\n"
        "             { key: 'ir', label: 'IR', unit: '', direction: 'down' }] });\n"
        "chart.setModes(MODES.map((m, i) => ({ index: m.index, freq: m.freq,\n"
        "  imaginary: i === 0,\n"
        "  values: { raman: m.values.activity, ir: 2 * m.values.activity } })));\n"
        "chart.setSelected(MODES[0].index);\n"
        "const drawn = __calls.filter(c => c.call === 'react').pop();\n"
        "console.log(JSON.stringify(drawn));"
    )
    react = run_node([], program, globals_js=BROWSER)
    lanes = [t["marker"]["color"] for t in react["traces"]
             if t.get("type") == "bar"
             and isinstance((t.get("marker") or {}).get("color"), list)]
    assert len(lanes) == 2, lanes
    first, second = lanes
    assert second[0] == "#ff0000", (
        f"the second lane drew the imaginary mode as an ordinary line: "
        f"{second}")
    assert len(set(second[1:])) == 1 and second[1] != "#ff0000", second


def test_with_no_strengths_anywhere_the_modes_are_drawn_as_positions():
    """§ 6.2 — with nothing computed the chart draws where each mode is: one
    lane, one line of one height at every mode, no curve whatever the width,
    and no numbers on the height axis -- and a click still picks a mode
    (user, 2026-09-28: "just bar/line to show where the mode is").  Mounted
    with the Results tab's two channels, since what it must not do is draw
    one lane per channel.  An imaginary mode is a position like any other,
    marked apart (§ 6.4).  And the picture is the DATA's: once strengths
    land, the same chart draws its two lanes with heights and a curve.

    MUTATIONS THIS MUST FAIL AGAINST: the curve kept (a width draws a
    distribution again); one lane per channel (the same lines twice read as
    two spectra that agree); the picture fixed at mount."""
    program = (
        f"const {{ mount }} = await import({json.dumps(ENTRY.resolve().as_uri())});\n"
        f"const MODES = {json.dumps(MODES)};\n"
        "const host = globalThis.__host();\n"
        "const picked = [];\n"
        "const chart = await mount(host, { onSelect: (i) => picked.push(i),\n"
        "  channels: [{ key: 'raman', label: 'Raman', unit: '', direction: 'up' },\n"
        "             { key: 'ir', label: 'IR', unit: '', direction: 'down' }] });\n"
        "chart.setModes(MODES.map((m, i) => ({ index: m.index, freq: m.freq,\n"
        "                                      imaginary: i === 0 })));\n"
        "chart.setBroadening(20);\n"
        "__click(host, MODES[1].freq);\n"
        "const positions = __calls.filter(c => c.call === 'react').pop();\n"
        "chart.setModes(MODES.map(m => ({ index: m.index, freq: m.freq,\n"
        "  values: { raman: m.values.activity, ir: 2 * m.values.activity } })));\n"
        "const heights = __calls.filter(c => c.call === 'react').pop();\n"
        "console.log(JSON.stringify({ positions, heights, picked }));"
    )
    out = run_node([], program, globals_js=BROWSER)
    react = out["positions"]
    bars = [t for t in react["traces"] if t["type"] == "bar"]
    assert len(bars) == 1, bars
    assert bars[0]["x"] == [m["freq"] for m in MODES], bars[0]
    assert len(set(bars[0]["y"])) == 1, bars[0]["y"]
    colours = bars[0]["marker"]["color"]
    assert colours[0] == "#ff0000" != colours[2], colours  # imaginary, marked
    assert not [t for t in react["traces"] if t.get("mode") == "lines"]
    assert react["layout"]["yaxis"]["showticklabels"] is False
    assert "yaxis2" not in react["layout"], sorted(react["layout"])
    assert out["picked"] == [MODES[1]["index"]], out["picked"]

    # the strengths land: two lanes, heights, a curve under the width set
    react = out["heights"]
    assert "yaxis2" in react["layout"], sorted(react["layout"])
    assert react["layout"]["yaxis"]["showticklabels"] is not False
    assert [t for t in react["traces"] if t.get("mode") == "lines"]
    bars = [t for t in react["traces"] if t["type"] == "bar"]
    assert len(bars) == 2 and len(set(bars[0]["y"])) == 3, bars


def test_a_mode_with_no_strength_is_marked_not_drawn_at_zero():
    """§ 6.2 — not computed can never be read as a strength of zero."""
    calls = drive(
        "chart.setModes([{ index: 1, freq: 100, values: { activity: 4 } },\n"
        "                 { index: 2, freq: 500 }]);\n"
        "console.log(JSON.stringify(__calls));"
    )
    react = last_react(calls)
    bars = [t for t in react["traces"] if t["type"] == "bar"][0]
    marks = [t for t in react["traces"]
             if (t.get("marker") or {}).get("symbol") == "x"]
    assert bars["x"] == [100]                    # the one with a strength
    assert marks and marks[0]["x"] == [500]      # the other is marked, not zero
    assert marks[0]["marker"]["symbol"] == "x"


# --- § 6.4  imaginary modes --------------------------------------------------

def test_an_imaginary_mode_is_drawn_marked_and_clickable():
    calls = drive(
        "chart.setModes(MODES);\nchart.setBroadening(20);\n__click(host, 100);\n"
        "console.log(JSON.stringify({ calls: __calls, picked }));",
        modes=[
            {"index": 1, "freq": 100.0, "values": {"activity": 4.0}, "imaginary": True},
            {"index": 2, "freq": 500.0, "values": {"activity": 9.0}, "imaginary": False},
        ],
    )
    react = last_react(calls["calls"])
    bars = [t for t in react["traces"] if t["type"] == "bar"][0]
    assert bars["marker"]["color"][0] == "#ff0000"   # marked apart
    assert calls["picked"] == [1]                     # and clickable like any other


# --- § 6.3 / § 8.4  a click becomes a mode -----------------------------------

def test_a_click_beside_a_peak_selects_that_mode():
    """§ 6.3 — the band is why picking a mode is not a test of aim. The stand-in
    maps one pixel to one cm-1, so a click 15 cm-1 off a mode is inside its
    20 cm-1 band."""
    got = drive(
        "chart.setModes(MODES);\nchart.setBroadening(20);\n"
        "__click(host, 515);\n"
        "console.log(JSON.stringify(picked));"
    )
    assert got == [2]


def test_a_click_in_a_gap_reports_nothing_at_all():
    """§ 8.3 — not `null`: the event means a user picked a mode."""
    got = drive(
        "chart.setModes(MODES);\nchart.setBroadening(20);\n"
        "__click(host, 300);\n"
        "console.log(JSON.stringify(picked));"
    )
    assert got == []


def test_the_index_reported_is_the_one_that_was_handed_in():
    """§ 6.1 — the caller's numbering is carried, not interpreted."""
    got = drive(
        "chart.setModes(MODES);\nchart.setBroadening(20);\n__click(host, 900);\n"
        "console.log(JSON.stringify(picked));",
        modes=[
            {"index": 41, "freq": 900.0, "values": {"activity": 1.0}, "imaginary": False},
            {"index": 7, "freq": 100.0, "values": {"activity": 1.0}, "imaginary": False},
        ],
    )
    assert got == [41]


def test_setting_the_selection_never_reports_a_click():
    """§ 8.3 — the event means a user clicked, not the selection changed."""
    got = drive(
        "chart.setModes(MODES);\nchart.setSelected(2);\nchart.setSelected(null);\n"
        "console.log(JSON.stringify(picked));"
    )
    assert got == []


def test_a_chart_with_no_onSelect_still_draws():
    """§ 5.2 — a figure nobody is meant to click is a legitimate thing to be."""
    program = (
        f"const {{ mount }} = await import({json.dumps(ENTRY.resolve().as_uri())});\n"
        "const host = globalThis.__host();\n"
        "const chart = await mount(host);\n"
        f"chart.setModes({json.dumps(MODES)});\n"
        "globalThis.__click(host, 100);\n"
        "console.log(JSON.stringify(__calls.filter(c => c.call === 'react').length > 0));"
    )
    assert run_node([], program, globals_js=BROWSER) is True


# --- § 8.2  the mount options ------------------------------------------------

def test_a_mount_option_is_the_first_write_through_the_same_door():
    """§ 8.2 — `mount({broadening: 20})` and `setBroadening(20)` reach the same
    one place, so the chart ends in the same state either way.

    What is compared is the state, not the calls: through the options the
    selection is known before the last draw, through the doors it arrives after
    as a recolour. Same chart, different route — which is the point.
    """
    onscreen = """
    function onscreen() {
        const react = __calls.filter(c => c.call === "react").pop();
        const restyle = __calls.filter(c => c.call === "restyle").pop();
        const bar = react.traces.filter(t => t.type === "bar")[0];
        return {
            x: bar.x, y: bar.y,
            colours: restyle ? restyle.update["marker.color"][0] : bar.marker.color,
            curve: react.traces.filter(t => t.mode === "lines").map(t => t.y.length),
            note: (react.layout.annotations[0] || {}).text || "",
        };
    }
    """
    program = (
        f"const {{ mount }} = await import({json.dumps(ENTRY.resolve().as_uri())});\n"
        f"const MODES = {json.dumps(MODES)};\n"
        + onscreen +
        "const a = await mount(globalThis.__host(), { modes: MODES, broadening: 20, selected: 2 });\n"
        "const viaOptions = onscreen();\n"
        "__calls.length = 0;\n"
        "const b = await mount(globalThis.__host());\n"
        "b.setModes(MODES); b.setBroadening(20); b.setSelected(2);\n"
        "const viaDoors = onscreen();\n"
        "console.log(JSON.stringify({ viaOptions, viaDoors }));"
    )
    got = run_node([], program, globals_js=BROWSER)
    assert got["viaOptions"] == got["viaDoors"]
    assert got["viaOptions"]["colours"] == ["#3333ff", "#00ff00", "#3333ff"]


def test_the_host_is_never_resized_by_the_module():
    """§ 8.2 — the host sizes the chart, not the other way round."""
    got = drive(
        "chart.setModes(MODES);\nchart.setBroadening(20);\nchart.refit();\n"
        "console.log(JSON.stringify({ w: host.style.width || null, h: host.style.height || null }));"
    )
    assert got == {"w": None, "h": None}


def test_the_entry_resolves_by_the_path_the_page_uses():
    """§ 4 — one entry point, reached the way a browser reaches it.

    The unit tests above import by file path; the spectra viewer imports
    "/static/lib/spectrumchart/index.js". This walks the real module graph
    through that specifier, so a wrong relative import inside the package
    fails here rather than in a browser.
    """
    static = Path(__file__).resolve().parents[2] / "molbuilder" / "web" / "static"
    got = run_node(
        [],
        'const m = await import("/static/lib/spectrumchart/index.js");\n'
        "console.log(JSON.stringify(Object.keys(m).sort()));",
        globals_js=BROWSER,
        static_root=static,
    )
    assert got == ["mount", "strengthsKnown"]


@pytest.mark.parametrize("modes, keys, heights", [
    ([{"index": 1, "freq": 100.0}, {"index": 2, "freq": 500.0}],
     ["raman", "ir"], False),
    ([{"index": 1, "freq": -50.0, "imaginary": True,
       "values": {"raman": 9.0}}, {"index": 2, "freq": 500.0}],
     ["raman", "ir"], False),
    ([{"index": 1, "freq": 100.0, "values": {"ir": 0.0}},
      {"index": 2, "freq": 500.0}], ["raman", "ir"], True),
    ([{"index": 1, "freq": 100.0, "values": {"activity": 4.0}}],
     ["raman", "ir"], False),
], ids=["no value anywhere", "an imaginary mode's value alone",
        "a real mode's zero", "a value under a lane not declared"])
def test_the_picture_a_list_makes_is_the_one_exported_rule(
        modes, keys, heights):
    """§ 6.2, § 6.4 — which picture a list makes is the chart's one rule,
    exported for a page to name its picture by (`strengthsKnown`, § 4):
    heights where a REAL mode carries a value, zero included, in a lane the
    chart declared; mode positions otherwise -- an imaginary mode's value
    never makes one.  And the chart draws by the same rule: the positions
    picture -- one lane, no height numbers -- exactly where the rule says
    none.  THE SILENT FAILURE: the rule a page names its picture by and the
    picture the chart draws two answers -- the heading the spectra viewer
    writes by it is asserted over real runs' files in
    `test_spectra_no_spectrum_sentence_e2e.py`."""
    static = Path(__file__).resolve().parents[2] / "molbuilder" / "web" / "static"
    program = (
        'const m = await import("/static/lib/spectrumchart/index.js");\n'
        f"const MODES = {json.dumps(modes)};\n"
        f"const KEYS = {json.dumps(keys)};\n"
        "const host = globalThis.__host();\n"
        "const chart = await m.mount(host, { channels: KEYS.map((key, i) =>\n"
        "  ({ key, label: key, unit: '', direction: i ? 'down' : 'up' })) });\n"
        "chart.setModes(MODES);\n"
        "const react = __calls.filter(c => c.call === 'react').pop();\n"
        "console.log(JSON.stringify({ rule: m.strengthsKnown(MODES, KEYS),\n"
        "  numbered: react.layout.yaxis.showticklabels !== false }));"
    )
    got = run_node([], program, globals_js=BROWSER, static_root=static)
    assert got == {"rule": heights, "numbered": heights}, got


# --- the hover indicator: the band, made visible -----------------------------

def test_the_mode_a_click_would_pick_lights_up_under_the_pointer():
    """A band is invisible, so which mode a click would take is a guess until the
    chart says so."""
    calls = drive(
        "chart.setModes(MODES);\nchart.setBroadening(20);\n"
        "__calls.length = 0;\n__move(host, 505);\n"
        "console.log(JSON.stringify(__calls));"
    )
    assert [c["call"] for c in calls] == ["restyle", "relayout"]
    assert calls[0]["update"]["marker.color"] == [["#3333ff", "#cccc00", "#3333ff"]]
    assert "mode 2" in list(calls[1]["patch"].values())[0]


def test_sliding_along_inside_one_band_costs_nothing():
    """§ 5.1 — a pointer fires hundreds of times a second; the chart redraws only
    when the ANSWER changes."""
    got = drive(
        "chart.setModes(MODES);\nchart.setBroadening(20);\n"
        "__move(host, 495);\n__calls.length = 0;\n"
        "for (const x of [496, 498, 500, 502, 505]) __move(host, x);\n"
        "console.log(JSON.stringify(__calls.length));"
    )
    assert got == 0


def test_leaving_the_plot_puts_the_indicator_out():
    got = drive(
        "chart.setModes(MODES);\nchart.setBroadening(20);\n__move(host, 500);\n"
        "__calls.length = 0;\n__leave(host);\n"
        "console.log(JSON.stringify(__calls));"
    )
    colours = [c["update"]["marker.color"][0] for c in got if c["call"] == "restyle"]
    assert colours == [["#3333ff", "#3333ff", "#3333ff"]]
    assert readouts(got) == [""]


def test_what_you_picked_does_not_flicker_away_under_the_pointer():
    """Chosen outranks hovered — so pointing at the mode you already picked
    changes the words and not one colour, and no colour is repainted to say so."""
    got = drive(
        "chart.setModes(MODES);\nchart.setBroadening(20);\nchart.setSelected(2);\n"
        "__calls.length = 0;\n__move(host, 500);\n"
        "console.log(JSON.stringify(__calls));"
    )
    assert [c["call"] for c in got] == ["relayout"]
    assert "mode 2" in list(got[0]["patch"].values())[0]


# --- the readout: what am I near, at every moment -----------------------------

def readouts(calls):
    """Every line of text the chart put on screen, in order."""
    out = []
    for c in calls:
        if c["call"] == "react":
            # The readout is the line at the right; a note and a lane's
            # words stand elsewhere.
            notes = [a for a in c["layout"]["annotations"]
                     if a.get("xanchor") == "right"]
            out.append(notes[0]["text"] if notes else "")
        elif c["call"] == "relayout":
            out.extend(v for k, v in c["patch"].items() if "text" in k)
    return out


def test_the_mode_nearest_the_pointer_is_named_at_every_position():
    """Naming what you are near answers a question that has an answer everywhere
    on the plot, unlike "what would a click take"."""
    got = readouts(drive(
        "chart.setModes(MODES);\nchart.setBroadening(20);\n__calls.length = 0;\n"
        "__move(host, 100);\n__move(host, 300);\n__move(host, 880);\n"
        "console.log(JSON.stringify(__calls));"
    ))
    # Three moves, two lines: 300 is a gap where mode 1 is still the nearest, so
    # the words do not change and nothing is redrawn to repeat them.
    assert got == [
        # No channels declared at mount, so the lane has no unit to name
        # -- the number stands alone.  A caller that declares units (the
        # spectra viewer does) gets them here.
        "mode 1  ·  100.0 cm⁻¹  ·  4.00",
        "mode 3  ·  900.0 cm⁻¹  ·  2.00",
    ]


def test_a_gap_names_the_nearest_without_lighting_anything_up():
    """The two questions have different answers there, and the chart shows both:
    the words say what is near, the colours say what a click would take."""
    calls = drive(
        "chart.setModes(MODES);\nchart.setBroadening(20);\n__calls.length = 0;\n"
        "__move(host, 300);\n"
        "console.log(JSON.stringify(__calls));"
    )
    # Nothing lights up — a click at 300 would take nothing — so no colours are
    # repainted at all, and the only thing that happens is the words.
    assert [c["call"] for c in calls] == ["relayout"]
    assert "mode 1" in readouts(calls)[0]


def test_leaving_the_plot_takes_the_words_with_it():
    got = readouts(drive(
        "chart.setModes(MODES);\nchart.setBroadening(20);\n__move(host, 100);\n"
        "__calls.length = 0;\n__leave(host);\n"
        "console.log(JSON.stringify(__calls));"
    ))
    assert got == [""]


def test_the_readout_is_drawn_on_the_surface_not_beside_it():
    """§ 6.2 — the module's markup is a frame and a surface; every word the user
    reads is drawn on the surface."""
    got = drive(
        "chart.setModes(MODES);\n__move(host, 100);\n"
        "console.log(JSON.stringify({ frame: host.children.map(c => c.className),"
        " inside: host.children[0].children.map(c => c.className) }));"
    )
    assert got == {"frame": ["spectrumchart"], "inside": ["spectrumchart-surface"]}
