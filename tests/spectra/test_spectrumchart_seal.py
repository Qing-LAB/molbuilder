"""SpectrumChart `_seal.js` — what `web/spectrumchart.md` § 8.4 asks of it.

What the seal DOES with a drawing library — the seven doors, the palette, the
click that comes up as a position (§ 8.4). Run in node against a stand-in that
takes Plotly's place, per § 12's middle level: the stand-in replaces the
LIBRARY, never a file of this module.

What is left over is the loading path itself — a real `<link>` and a real
`<script>` reaching a real server — which belongs to § 12's third level, a real
page, and is not mimed here.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from support.node_esm import LIB, run_node

MODULE = LIB / "spectrumchart"
SEAL = MODULE / "_seal.js"

#: The browser and the drawing library, stood in for in node: the browser
#: stand-in the MolView tests use (it stands in for the BROWSER, not for any
#: module), and the drawing library's (`support/spectrumchart_standin.js`,
#: § 12's middle level) -- its plot area 400 px from x = 100, over 0 to
#: 4000 cm⁻¹: 10 cm⁻¹ a pixel.
_SUPPORT = Path(__file__).resolve().parents[1] / "support"
BROWSER = ((_SUPPORT / "molview_dom_standin.js").read_text()
           + "globalThis.__drawingArea = { left: 100, width: 400, top: 50,"
             " height: 200, range: [0, 4000] };\n"
           + (_SUPPORT / "spectrumchart_standin.js").read_text())

PICTURE = """
const picture = {
    lanes: [{
        key: "raman", direction: "up", title: "strength", words: "",
        sticks: { x: [100, 200, 300], y: [1, 2, 3], width: [2, 2, 2],
                  state: ["plain", "chosen", "imaginary"],
                  imaginary: [false, false, true],
                  pending: [false, false, false],
                  value: [1, 2, 3] },
        curve: { x: [90, 100, 110], y: [0.1, 1.0, 0.1] },
    }],
    rug: { x: [100, 200, 300],
           cls: ["raman-only", "both", "silent"] },
    xTitle: "frequency (cm-1)",
};
"""


def seal(snippet: str):
    """Open a surface on a stand-in host and evaluate `snippet` against it."""
    program = (
        f"const S = await import({json.dumps(SEAL.resolve().as_uri())});\n"
        "const host = globalThis.__host();\n"
        "const surface = await S.openSurface(host);\n"
        f"{PICTURE}\n{snippet}"
    )
    return run_node([], program, globals_js=BROWSER)


# --- § 11  the stylesheet keeps to itself -----------------------------------


# The three § 11 box traps are read off the painted chart, in
# test_spectrumchart_box_e2e.py: a stylesheet is a CASCADE, so a regex on
# this file cannot see them.


# --- § 8.4  commands down, one number up ------------------------------------

class TestTheDoors:

    def test_draw_puts_the_picture_on_the_surface(self):
        """§ 8.4 — draw(picture): the curve, the sticks, and the bands."""
        calls = seal("surface.draw(picture);\nconsole.log(JSON.stringify(__calls));")
        assert [c["call"] for c in calls] == ["react"]
        traces = calls[0]["traces"]
        assert [t["type"] for t in traces] == ["scatter", "bar", "scatter"], (
            "curve, sticks, then the rug -- every mode's position, last so "
            "it draws on top")
        assert traces[1]["x"] == [100, 200, 300]

    def test_a_click_comes_up_with_its_frequency_and_the_scale(self):
        """§ 8.4 — where the pointer was, and what a pixel is worth there. The
        stand-in draws over 400px starting at x=100 across a 0–4000 range, so a
        click a quarter of the way in is 1000 cm⁻¹ and a pixel is 10 cm⁻¹."""
        got = seal(
            "const seen = [];\n"
            "surface.onClick((at) => seen.push(at));\n"
            "surface.draw(picture);\n"
            "const el = host.children[0].children[0];\n"
            "el.dispatch('click', { clientX: 200, clientY: 150, target: el });\n"
            "console.log(JSON.stringify(seen));"
        )
        assert got == [{"x": 1000, "perPixel": 10}]

    def test_the_vertical_position_is_not_consulted(self):
        """A spectrum is picked by frequency: level with a peak's tip and down
        near the axis are the same request."""
        got = seal(
            "const seen = [];\n"
            "surface.onClick((at) => seen.push(at.x));\n"
            "surface.draw(picture);\n"
            "const el = host.children[0].children[0];\n"
            "for (const y of [20, 60, 150, 240, 400]) {\n"
            "  el.dispatch('click', { clientX: 200, clientY: y, target: el });\n"
            "}\n"
            "console.log(JSON.stringify(seen));"
        )
        assert got == [1000, 1000, 1000, 1000, 1000]

    def test_a_drag_does_not_pick_a_mode(self):
        """§ 8.4 — the library's own drag-to-zoom ends in a click."""
        got = seal(
            "const seen = [];\n"
            "surface.onClick((at) => seen.push(at.x));\n"
            "surface.draw(picture);\n"
            "const el = host.children[0].children[0];\n"
            "el.dispatch('mousedown', { clientX: 150, clientY: 150 });\n"
            "el.dispatch('click',     { clientX: 300, clientY: 150, target: el });\n"
            "console.log(JSON.stringify(seen));"
        )
        assert got == []

    def test_a_toolbar_button_is_not_a_pick(self):
        """§ 5.3, § 8.4 — the library's toolbar sits at the chart's top right,
        above some frequency: pressing its zoom or reset must not select a
        mode, nor hovering it name one. Told by WHAT is under the pointer --
        so the stand-in's button is pressed where a pick would land."""
        got = seal(
            "const clicks = [], hovers = [];\n"
            "surface.onClick((at) => clicks.push(at.x));\n"
            "surface.onHover((at) => hovers.push(at && at.x));\n"
            "surface.draw(picture);\n"
            "const el = host.children[0].children[0];\n"
            "el.dispatch('mousemove', { clientX: 200, clientY: 150, target: __toolbarButton });\n"
            "el.dispatch('click', { clientX: 200, clientY: 150, target: __toolbarButton });\n"
            "console.log(JSON.stringify([clicks, hovers]));"
        )
        assert got == [[], [None]]

    def test_a_shaky_hand_still_picks(self):
        got = seal(
            "const seen = [];\n"
            "surface.onClick((at) => seen.push(at.x));\n"
            "surface.draw(picture);\n"
            "const el = host.children[0].children[0];\n"
            "el.dispatch('mousedown', { clientX: 200, clientY: 150 });\n"
            "el.dispatch('click',     { clientX: 202, clientY: 151, target: el });\n"
            "console.log(JSON.stringify(seen));"
        )
        assert got == [pytest.approx(1020, abs=1)]

    def test_a_state_becomes_a_colour_here_and_only_here(self):
        """§ 8.4 — the layer above says which mark is chosen, never what colour."""
        calls = seal("surface.draw(picture);\nconsole.log(JSON.stringify(__calls));")
        colours = calls[0]["traces"][1]["marker"]["color"]
        assert colours == ["#3333ff", "#00ff00", "#ff0000"]

    def test_every_colour_comes_from_a_value_on_the_frame(self):
        """§ 11 — the values are declared, not sampled: change them, the chart changes."""
        program = (
            "const host = globalThis.__host({"
            '"--spectrumchart-bg": "#abcabc", "--spectrumchart-ink": "#defdef",'
            '"--spectrumchart-stick": "#010101", "--spectrumchart-chosen": "#020202",'
            '"--spectrumchart-imaginary": "#030303",'
            '"--spectrumchart-grid": "#050505", "--spectrumchart-pending": "#060606"'
            "});\n"
            f"const S = await import({json.dumps(SEAL.resolve().as_uri())});\n"
            "const surface = await S.openSurface(host);\n"
            f"{PICTURE}\n"
            "surface.draw(picture);\n"
            "console.log(JSON.stringify(__calls));"
        )
        calls = run_node([], program, globals_js=BROWSER)
        layout = calls[0]["layout"]
        assert layout["paper_bgcolor"] == "#abcabc"
        assert layout["font"]["color"] == "#defdef"
        assert calls[0]["traces"][1]["marker"]["color"] == ["#010101", "#020202", "#030303"]

    def test_recolour_changes_colours_without_a_rebuild(self):
        """§ 5.1 — the cheap door: no react, no layout, no axis."""
        calls = seal(
            "surface.draw(picture);\n"
            "__calls.length = 0;\n"
            'surface.recolour(["chosen", "plain", "plain"]);\n'
            "console.log(JSON.stringify(__calls));"
        )
        assert [c["call"] for c in calls] == ["restyle"]
        assert calls[0]["update"]["marker.color"] == [["#00ff00", "#3333ff", "#3333ff"]]

    def test_resize_fills_the_box_without_redrawing(self):
        """§ 8.4 — resize(): the box changed; fill it."""
        calls = seal(
            "surface.draw(picture);\n__calls.length = 0;\n"
            "surface.resize();\nconsole.log(JSON.stringify(__calls));"
        )
        assert [c["call"] for c in calls] == ["resize"]

    def test_purge_releases_the_surface_and_empties_the_host(self):
        """§ 7 — dispose leaves the host element empty, and is safe twice."""
        got = seal(
            "surface.draw(picture);\n__calls.length = 0;\n"
            "surface.purge();\nsurface.purge();\n"
            "console.log(JSON.stringify({ calls: __calls.map(c => c.call),"
            " left: host.children.length }));"
        )
        assert got == {"calls": ["purge"], "left": 0}

    def test_the_seal_answers_no_question_about_what_is_drawn(self):
        """§ 8.4 — the seal faces downward: its doors, and nothing to read
        back but the drawing as an image."""
        got = seal("console.log(JSON.stringify(Object.keys(surface).sort()));")
        assert got == ["draw", "image", "onClick", "onHover", "purge",
                       "recolour", "resize"]

    def test_the_pointer_position_comes_up_continuously(self):
        """§ 8.4 — the same conversion as a click, so the layer above can show
        which mode a click would pick."""
        got = seal(
            "const seen = [];\n"
            "surface.onHover((at) => seen.push(at && at.x));\n"
            "surface.draw(picture);\n"
            "const el = host.children[0].children[0];\n"
            "el.dispatch('mousemove', { clientX: 200, clientY: 150, target: el });\n"
            "el.dispatch('mousemove', { clientX: 300, clientY: 150, target: el });\n"
            "el.dispatch('mouseleave', {});\n"
            "console.log(JSON.stringify(seen));"
        )
        assert got == [1000, 2000, None]

    def test_the_frame_and_the_surface_are_the_only_markup(self):
        """§ 11 — the sheet styles the frame and the surface and nothing else."""
        got = seal(
            "console.log(JSON.stringify({"
            " frame: host.children.map(c => c.className),"
            " inside: host.children[0].children.map(c => c.className) }));"
        )
        assert got == {"frame": ["spectrumchart"], "inside": ["spectrumchart-surface"]}
