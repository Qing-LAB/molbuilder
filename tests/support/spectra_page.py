"""THE SPECTRA PAGE, DRIVEN AS A PERSON DRIVES IT (`web/spectra.md`).

The doors a browser test opens the Results tab's spectra viewer through, and
reads its mode box by: a run's spectrum picked from the file menu
(:func:`spectrum_opened`), the box showing its mode (:data:`MODE_SHOWN`,
:func:`mode_shown`), the box's molecule paused and turned by a drag
(:func:`mode_box_turned`), and its picture (:func:`mode_box_picture`),
compared within a rounding (:func:`pictures_alike`).

And the viewer's own pieces a node test runs, lifted from the shipped module
(:data:`CORE`; `process/testing.md` § 4): its state as it declares it, every
bucket in it (:func:`state_declared`), and as its page starts, on the
inspector's partial as the app serves it (:data:`PARTIAL`,
:func:`state_started`, the handlers its knobs' table names stood in for by
:data:`KNOB_HANDLERS`), one of its functions or constants by name
(:func:`function_of`, :func:`constant`), and its readers of a result whole
(:func:`readers`) -- so a bucket, a constant or a reader added to the
shipped module reaches every harness the day it appears; and what the page
says of a load's answer by those pieces, on its partial (:func:`page_says`).
"""
from __future__ import annotations

from contextlib import contextmanager

from support.sidebar import WAIT_MS, result_picked, results_on
from support.node_esm import LIB, lifted

#: The spectra viewer's shipped module, the one both its halves mount.
CORE = LIB / "spectra" / "core.js"


def state_declared() -> str:
    """``const state = { … };`` as the shipped viewer declares it: the
    machine at IDLE, every bucket at its start (`web/results.md` § 4.2)."""
    return lifted(CORE, "    const state = {", "\n    };") + "\n    };"


#: The page's handlers the knobs' table names, stood in for in a harness
#: started by :func:`state_started` -- what they do is not what it asks.
KNOB_HANDLERS = """
function onFilterInput() {}
function onBroadeningChange() {}
function onAnimAmplitudeChange() {}
function onAnimSpeedChange() {}
function onTemperatureChange() {}
function onBarInput() {}
function onAmplitudeModeChange() {}
"""


#: The inspector's partial, the markup the viewer's controls are on, as the
#: app serves it -- the page a node harness runs on (`run_node(dom=...)`).
PARTIAL = "/partials/spectra-inspector"


def state_started() -> str:
    """THE VIEWER AS ITS PAGE STARTS, for a node harness run on the markup
    the app serves at :data:`PARTIAL` (`run_node(dom=...)`): ``els`` holding
    the page's controls as `init` finds them, the state as the shipped
    module declares it (:func:`state_declared`), the starting values `init`
    reads from those controls read in by `init`'s own lines -- the infrared's
    direction, partition and vector the partial renders, the animation's
    temperature its box's -- the knobs' table, the flat names wired to the
    buckets, and the defaults snapshotted as the module snapshots them
    (``PREFS_DEFAULTS``).  The width, size and speed are read in by their
    controls' handlers, which a harness stands in for: they stay as
    declared.  The harness puts the handlers the knobs' table names before
    it (:data:`KNOB_HANDLERS`)."""
    return (
        "const root = globalThis;\n"
        "const rootEl = document;\n"
        + constant("$") + "\n"
        + lifted(CORE, "    const els = {", "\n    };") + "\n    };\n"
        + lifted(CORE, "        els.formContainer  = $(",
                 "\n        // THE INFRARED'S DEFAULTS") + "\n"
        + state_declared() + "\n"
        + function_of("_numberOf") + "\n"
        + lifted(CORE, "        // THE INFRARED'S DEFAULTS",
                 "\n        // --- Describe-side wiring") + "\n"
        + "function _prefsSchedule() {}\n"
        + constant("PREF_CONTROLS") + "\n"
        + lifted(CORE, "    (function _wireFlatNamesToBuckets()", "})();")
        + "})();\n"
        "const PREFS_DEFAULTS = JSON.parse(JSON.stringify(state.uiPrefs));\n")


def function_of(name: str) -> str:
    """The viewer's function ``name``, lifted whole."""
    src = CORE.read_text(encoding="utf-8")
    start = (f"    async function {name}("
             if f"    async function {name}(" in src
             else f"    function {name}(")
    return lifted(CORE, start, "\n    }\n") + "\n    }"


def constant(name: str) -> str:
    """The viewer's constant ``name``, as it declares it."""
    return lifted(CORE, f"    const {name} =", ";") + ";"


def readers() -> str:
    """THE VIEWER'S READERS OF A RESULT, lifted whole: what its route can
    compute, each mode's numbers, marks and state by its one accessor, the
    sentence under the mode positions, the views' and the notes' words and
    the run summary's two lines -- every function from `_routeHas` to
    `_ramanRouteLabel`, each calling the others as the page does; those that
    say how the run stands or where a phase stands read the page's state as
    the load leaves it, `state.fileState.run` and `.phases` (the load's
    `run` and `phases`, `web/spectra.md` § 7), which a harness declares."""
    return lifted(CORE, "    function _routeHas(",
                  "\n    function _renderInfraredColumns(")


def page_says(answer, partial: str) -> dict:
    """What the page says of the load's ``answer`` -- its results, its run
    and where each phase stands, as the page holds them (`state.fileState`)
    -- by its own pieces, lifted from the shipped core (:data:`CORE`), on
    ``partial``, the inspector's markup as the app serves it
    (:data:`PARTIAL`): the REAL `updatePhaseIndicator` on the partial's own
    phase indicator -- whether it then shows, and each of its dots' class,
    title and whether its label shows, by the phase the dot names; the
    sentence under the mode positions; the run summary's infrared line;
    and the status line the page writes once the run is not followed
    (`_runOwnLine`: its words and their kind)."""
    import json
    from support.node_esm import run_node
    return run_node([], f"""
        const els = {{
            phaseIndicator: document.getElementById("phase-indicator") }};
        const state = {{ fileState: {{
            results: {json.dumps(answer["results"])},
            run: {json.dumps(answer["run"])},
            phases: {json.dumps(answer["phases"])} }} }};
        {readers()}
        {function_of("updatePhaseIndicator")}
        {function_of("_watchProgressLine")}
        {function_of("_runOwnLine")}
        const r = state.fileState.results;
        updatePhaseIndicator(r);
        const dots = [...els.phaseIndicator.querySelectorAll(
            ".spectra-phase-dot")];
        console.log(JSON.stringify({{
            hidden: els.phaseIndicator.hidden,
            dots: Object.fromEntries(dots.map((d) => [d.dataset.phase,
                {{ className: d.className, title: d.title,
                   shown: !d.closest(".spectra-phase").hidden }}])),
            sentence: _noSpectrumSentence(r),
            infrared: _irRouteLabel(r),
            status: _runOwnLine(r),
        }}));
    """, dom=partial)


@contextmanager
def spectrum_opened(page, run, setenv):
    """``run``'s spectrum (its `freq` run's) picked on the Results tab of the
    app's own server, the one door pointed at its tree with ``setenv``, and
    the mode box's host shown: the server's address."""
    from conftest import point_the_one_door_at
    from molbuilder.runfiles import ROLE_SPECTRA
    from molbuilder.runs import on_label_at
    from support.live_server import serve
    folder = run.attempt("freq")
    point_the_one_door_at(run.tree.parent, setenv)
    with serve() as base:
        results_on(page, base, folder)
        result_picked(page, on_label_at(folder, ROLE_SPECTRA))
        page.locator("#mode-viewer").wait_for(state="visible", timeout=WAIT_MS)
        yield base


#: THE MODE BOX SHOWS ITS MODE: the line under it is written once it does,
#: saying how far the mode moves (`web/spectra.md` § 4.2) -- a Pause
#: pressed before that finds no box and is lost.
MODE_SHOWN = '#viewer-status:has-text("further than")'


def mode_shown(page) -> None:
    """Wait until the spectra page's mode box shows its mode
    (:data:`MODE_SHOWN`)."""
    page.locator(MODE_SHOWN).wait_for(state="attached", timeout=WAIT_MS)


def mode_box_picture(page) -> bytes:
    """What the spectra page's mode box draws: its canvas, as a screenshot --
    the molecule and its caption, not the box's frame around them."""
    canvas = page.locator("#mode-viewer canvas").first
    canvas.scroll_into_view_if_needed()
    return canvas.screenshot()


def mode_box_turned(page) -> bytes:
    """The spectra page's mode box, once it shows a mode, paused and its
    molecule turned by a drag, as a person turns it: the box's picture after
    the turn.  It differs from the picture before, or the drag turned nothing
    and a test comparing pictures after it would compare the fitted camera
    with itself."""
    from playwright.sync_api import expect
    mode_shown(page)
    page.locator("#anim-toggle").click()
    expect(page.locator("#anim-toggle")).to_have_text("Play", timeout=WAIT_MS)
    fitted = mode_box_picture(page)
    box = page.locator("#mode-viewer canvas").first.bounding_box()
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.down()
    page.mouse.move(box["x"] + box["width"] * 0.8, box["y"] + box["height"] * 0.6,
                    steps=8)
    page.mouse.up()
    turned = mode_box_picture(page)
    assert not pictures_alike(turned, fitted), "the drag turned nothing"
    return turned


def pictures_alike(a: bytes, b: bytes) -> bool:
    """Two screenshots of one drawing alike: of one size, and no channel of
    any pixel off by more than 8 of 255.  Measured 2026-11-19: the mode box
    laid out a fraction of a pixel aside re-antialiased its rounded corner,
    9 pixels off by 1; a molecule turned by a drag moves hundreds of pixels
    by tens to hundreds.  Read with the standard library alone."""
    one, two = _pixels(a), _pixels(b)
    if one[:3] != two[:3]:
        return False
    return max(abs(x - y) for x, y in zip(one[3], two[3])) <= 8


def _pixels(png: bytes):
    """A screenshot's pixels -- (width, height, bytes a pixel, the rows) --
    from the PNG a browser writes: 8 bits a channel, RGB or RGBA, not
    interlaced, each row's filter undone (the PNG specification, § 9)."""
    import struct
    import zlib
    assert png[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"
    at, packed, head = 8, b"", None
    while at < len(png):
        size, kind = struct.unpack(">I4s", png[at:at + 8])
        data = png[at + 8:at + 8 + size]
        if kind == b"IHDR":
            head = struct.unpack(">IIBBBBB", data)
        elif kind == b"IDAT":
            packed += data
        at += 12 + size
    width, height, depth, colour, _method, _filter, interlace = head
    assert depth == 8 and colour in (2, 6) and interlace == 0, head
    step = 3 if colour == 2 else 4
    raw, stride = zlib.decompress(packed), width * step
    rows, above = [], bytearray(stride)
    for y in range(height):
        start = y * (stride + 1)
        kind, line = raw[start], bytearray(raw[start + 1:start + 1 + stride])
        for i in range(stride):
            left = line[i - step] if i >= step else 0
            up = above[i]
            corner = above[i - step] if i >= step else 0
            if kind == 1:
                line[i] = (line[i] + left) & 255
            elif kind == 2:
                line[i] = (line[i] + up) & 255
            elif kind == 3:
                line[i] = (line[i] + (left + up) // 2) & 255
            elif kind == 4:
                guess = left + up - corner
                near = min((abs(guess - left), 0, left), (abs(guess - up), 1, up),
                           (abs(guess - corner), 2, corner))
                line[i] = (line[i] + near[2]) & 255
        rows.append(bytes(line))
        above = line
    return width, height, step, b"".join(rows)
