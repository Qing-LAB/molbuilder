"""THE RAMAN LANE SAYS ITS LASER (`web/spectra.md` § 3.3,
`web/spectrumchart.md` § 6.2): a SIESTA result's Raman lane, drawn at no
laser, asks for one in the chart's attention colour; once one is applied,
the lane names it in its top-right corner in the chart's ink.  Driven on the
Results tab as a person drives it, on the carried CO₂ run
(`engines/vibration-frames.md` § 6.1), read off the chart's own drawing.
"""
from __future__ import annotations

#: The laser a person types -- a helium-neon's.
LASER_NM = 633

#: What the chart draws with, as its stylesheet declares them
#: (`spectrumchart/_style.css`), and the words the lane asks with.
ATTENTION, INK = "#fbbf24", "#c8ccd4"
PROMPT = "type the laser's wavelength — the strength depends on it"

#: The Raman lane's words and notes, as the chart drew them: every
#: annotation inside a lane's own panel (its y axis' domain), with its colour
#: -- none before the chart has drawn.
_LANE_WORDS = (
    "() => (((document.querySelector('#spectrum-chart .spectrumchart-surface')"
    "  || {}).layout || {}).annotations || [])"
    "  .filter(a => String(a.yref || '').endsWith('domain'))"
    "  .map(a => ({ text: a.text, colour: (a.font || {}).color,"
    "               x: a.x, y: a.y, ground: a.bgcolor || null }))")

#: Where the browser drew an annotation's words, against the Raman lane's
#: plot area (the first panel, Plotly's subplot ``xy``), in pixels: the
#: words' box and the panel's -- null while either is not drawn.
_DRAWN_IN_THE_RAMAN_PANEL = (
    "(words) => { const chart = document.querySelector("
    "  '#spectrum-chart .spectrumchart-surface');"
    "  const note = [...chart.querySelectorAll('.annotation')]"
    "    .find(a => a.textContent === words);"
    "  const area = chart.querySelector('.nsewdrag[data-subplot=\"xy\"]');"
    "  if (!note || !area) return null;"
    "  const box = (r) => ({ left: r.left, right: r.right, top: r.top,"
    "                         bottom: r.bottom });"
    "  return { note: box(note.getBoundingClientRect()),"
    "           panel: box(area.getBoundingClientRect()) }; }")


def test_the_raman_lane_asks_for_its_laser_then_names_it(
        isolated_projects_root, page):
    """Before a laser the Raman lane's words are the bar's, *type the laser's
    wavelength -- the strength depends on it*, drawn in the attention colour;
    633 nm applied, the lane draws its strengths and names *laser 633 nm* in
    its panel's top-right corner, in the ink, on the chart's ground.  THE
    SILENT FAILURES: a chart with no laser whose request reads as a grey
    footnote; a Raman spectrum on screen, or exported, that does not say
    which laser it was drawn at."""
    from molbuilder.runfiles import ROLE_SPECTRA
    from molbuilder.runs import on_label_at
    from support.live_server import serve
    from support.real_runs import carried
    from support.sidebar import WAIT_MS, result_picked, results_on
    attempt = carried(isolated_projects_root, "CO2") / "01_freq" / "run-0"
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    with serve() as base:
        results_on(page, base, attempt)
        result_picked(page, on_label_at(attempt, ROLE_SPECTRA))
        page.wait_for_function(
            f"() => ({_LANE_WORDS})().some(a => a.text === {PROMPT!r})",
            timeout=WAIT_MS)
        before = page.evaluate(_LANE_WORDS)
        asked = [a for a in before if a["text"] == PROMPT]
        assert [a["colour"] for a in asked] == [ATTENTION], before
        assert not any(a["text"].startswith("laser ") for a in before), before
        page.fill("#raman-laser", str(LASER_NM))
        page.click("#view-update")
        # THE VIEW APPLIED, as the table says it: the Raman lane then draws.
        page.wait_for_function(
            "() => document.getElementById('raman-col-head').textContent"
            "  === 'Raman strength\u2021 (\u00c5\u2074/amu)'",
            timeout=WAIT_MS)
        page.wait_for_function(
            f"() => !({_LANE_WORDS})().some(a => a.text === {PROMPT!r})",
            timeout=WAIT_MS)
        after = page.evaluate(_LANE_WORDS)
        drawn = page.evaluate(_DRAWN_IN_THE_RAMAN_PANEL, f"laser {LASER_NM} nm")
    named = [a for a in after if a["text"] == f"laser {LASER_NM} nm"]
    assert [(a["colour"], a["x"], a["y"]) for a in named] == [(INK, 1, 1)], \
        after
    assert named[0]["ground"], after
    # ...DRAWN IN THE RAMAN LANE'S OWN PANEL, at its top-right corner: inside
    # it, its right and top edges the panel's to the library's pad.
    note, panel = drawn["note"], drawn["panel"]
    assert panel["left"] <= note["left"] and note["bottom"] <= panel["bottom"], drawn
    assert abs(note["right"] - panel["right"]) <= 3, drawn
    assert abs(note["top"] - panel["top"]) <= 3, drawn
    assert errors == [], errors
