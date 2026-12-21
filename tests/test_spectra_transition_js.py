"""`results.md` § 4 on the SPECTRA side, run: the spectra viewer's own
`transition()` -- a second implementation of the rules the trajectory
viewer's keeps (`test_trajectory_transition_js.py`), asked of its own
state -- and the choices a person kept, on the route's own answers.

* a file switch releases the last file's requests and forgets it, resets
  the view and keeps the preferences; a run no longer live is not polled,
  a live one is (§ 4; `spectra.md` § 7);
* the page's own write of an answer: under its own file's name or not at
  all, one that names no file refused, after dispose nothing (§ 4.2) --
  the answer an opaque token here, as no line of this asks inside it;
* the flat names and the buckets are one value, and a knob's write
  is saved (`spectra.md` § 7);
* the choices a person kept: a load refused for one of its asks puts back
  that ask's choices alone, and a temperature typed while a load is on its
  way is asked once the load lands -- each on the real route's answers
  (`spectra.md` § 4.1, § 7);
* a load the server refuses is said in the server's words
  (`ui-contract.md` § 12.1).

What the viewer makes of the server's ANSWERS -- whether it follows the run
a load or a poll names, a poll answered after the file was opened again, a
poll answering an older ask -- is fed what `/api/spectra/load` answered of a
real run: `test_the_viewers_follow_a_real_run_e2e.py`.

**These RUN the shipped functions** on the state the shipped module
declares, lifted from `lib/spectra/core.js` (`support.spectra_page`) and run
against fakes at the edge -- the timers, the abort controllers -- so what
is asserted is what the viewer then holds.
"""
from __future__ import annotations

import json

import pytest

from support.node_esm import LIB, lifted, run_node, served
from support.spectra_page import (CORE, KNOB_HANDLERS, PARTIAL, constant,
                                  function_of, state_declared, state_started)


LIFECYCLE = LIB / "inspectors" / "lifecycle.js"


# --------------------------------------------------------------------- #
#  What the viewer holds after each event                               #
# --------------------------------------------------------------------- #

_A = "/p/CO2/02_freq/run-0/CO2.spectra.json"
_B = "/p/CO2/02_freq/run-1/CO2.spectra.json"
_PREFS = {"modeFilter": "ir", "broadeningFWHM": 12}
#: What the viewer holds of the run a server answer named -- a token here:
#: no function these rows run reads inside it.
_HELD_RUN = {"held": "the run a server answer named"}


def _viewer(script, *, machine, path=_A, results="A", polling=True,
            run=None):
    """The spectra viewer's state as the shipped module declares it
    (`support.spectra_page`) -- ``machine``, showing ``path`` with
    ``results`` (a mark, or none), the person's preferences, its poll timer
    running when ``polling`` and a poll on the wire -- driven by ``script``
    through the REAL `transition` and `dispose`; what it then holds, and
    the preferences as they were before ``script``.

    Faked at the edge: the timers and the abort controllers (each says
    when it is used), the listener registrar, and what dispose lets go of
    besides the state."""
    held = {"from": results} if results else None
    harness = f"""
        const _aborted = [];
        const _ac = (name) => ({{ abort: () => _aborted.push(name) }});
        // THE ANIMATION TEMPERATURE'S PAUSE, a timer: what is cleared.
        const _cleared = [];
        globalThis.clearTimeout = (t) => {{ if (t != null) _cleared.push(t); }};
        let _polling = {json.dumps(polling)};
        globalThis.setInterval = () => {{ _polling = true; return 7; }};
        globalThis.clearInterval = () => {{ _polling = false; }};
        {constant("WATCH_INTERVAL_MS")}
        // What the poll timer runs: its ticks are not what these rows ask.
        function watchTick() {{}}
        const _listeners = {{ disposeAll() {{}} }};
        const document = {{}};
        let chart = null, chartReady = null;
        const els = {{}};
        const root = globalThis;
        {state_declared()}
        state.machine = {json.dumps(machine)};
        Object.assign(state.fileState, {{ path: {json.dumps(path)},
                                         results: {json.dumps(held)},
                                         run: {json.dumps(run)} }});
        state.viewState.selectedMode = 3;
        // A WEIGHT TYPED AND NOT WRITTEN, and a write's answer kept over the
        // follow (web/spectra.md § 3.4; results.md § 4.2): the file's.
        state.viewState.weightsTyped = {{ freq: {{ 1: "3" }} }};
        state.lifecycle.weightsWritten = {{ freq: {{ column: {{}}, at: 1 }} }};
        Object.assign(state.uiPrefs, {json.dumps(_PREFS)});
        Object.assign(state.lifecycle, {{
            loadAbort: _ac("load"), watchAbort: _ac("watch"),
            watchInFlight: true,
            watchTimer: {json.dumps(7 if polling else None)},
            watchErrors: 2, thermalTimer: 9, thermalAbort: _ac("thermal") }});
        const prefsBefore = JSON.stringify(state.uiPrefs);
        {function_of("transition")}
        {function_of("_abortViews")}
        {function_of("_releaseViewer")}
        const handle = {{
        {lifted(CORE, "        dispose() {", "\n        },")}
        }}
        }};
        let threw = null;
        (async () => {{
        try {{ {script} }}
        catch (e) {{ threw = String((e && e.message) || e); }}
        console.log(JSON.stringify({{
            machine: state.machine,
            path: state.fileState.path,
            results: state.fileState.results && state.fileState.results.from,
            run: state.fileState.run,
            selectedMode: state.viewState.selectedMode,
            typed: Object.keys(state.viewState.weightsTyped).length,
            written: Object.keys(state.lifecycle.weightsWritten).length,
            prefsKept: JSON.stringify(state.uiPrefs) === prefsBefore,
            polling: _polling,
            aborted: _aborted.sort(),
            thermalPause: state.lifecycle.thermalTimer,
            cleared: _cleared,
            watchErrors: state.lifecycle.watchErrors,
            threw,
        }}));
        }})();
    """
    return run_node([], harness)


@pytest.mark.parametrize("start,script,holds", [
    pytest.param(
        {"machine": "WATCHING", "run": _HELD_RUN},
        f'transition("LOADING", {{ path: "{_B}" }});',
        {"machine": "LOADING", "path": _B, "results": None, "run": None,
         "selectedMode": None, "typed": 0, "written": 0, "prefsKept": True,
         "polling": False, "aborted": ["load", "watch"], "thermalPause": 9,
         "cleared": []},
        id="a file switch releases the last file and keeps the preferences"),
    pytest.param(
        {"machine": "WATCHING", "run": _HELD_RUN},
        'transition("LOADED");',
        {"machine": "LOADED", "polling": False},
        id="a run no longer live is not polled"),
    pytest.param(
        {"machine": "LOADED", "polling": False},
        'transition("WATCHING");',
        {"machine": "WATCHING", "polling": True},
        id="a live run is polled"),
    pytest.param(
        {"machine": "LOADED"},
        f'transition("APPLY", {{ path: "{_B}", results: {{ from: "answer" }} }});',
        {"path": _A, "results": "A", "watchErrors": 2},
        id="an answer for another file writes nothing"),
    pytest.param(
        {"machine": "LOADING", "results": None},
        f'transition("APPLY", {{ path: "{_A}", results: {{ from: "answer" }} }});',
        {"path": _A, "results": "answer", "watchErrors": 0, "typed": 1,
         "written": 1},
        id="an answer for the file on screen is written"),
    pytest.param(
        {"machine": "LOADED"},
        'transition("APPLY", { results: { from: "answer" } });',
        {"results": "A", "threw": "APPLY without a path"},
        id="an answer that names no file is refused"),
    pytest.param(
        {"machine": "WATCHING", "run": _HELD_RUN},
        f'handle.dispose(); transition("APPLY", {{ path: "{_A}", '
        f'results: {{ from: "late" }} }});',
        {"machine": "IDLE", "path": None, "results": None, "polling": False,
         "aborted": ["load", "thermal", "watch"], "thermalPause": None,
         "cleared": [9], "typed": 0, "written": 0},
        id="after dispose a late answer for the file writes nothing"),
])
def test_what_the_spectra_viewer_holds_after(start, script, holds):
    """THE SILENT FAILURES: a late answer for a file you have moved off,
    drawn under the one on screen; a disposed viewer painted; a file switch
    that keeps the last file's requests, view or run, or drops your
    preferences, or keeps the weights typed for it (`spectra.md` § 3.4);
    a finished run polled every two seconds for as long as the tab is open,
    or a live one never followed; the animation temperature's
    pause or ask outliving the panel, writing a value nobody checked into
    the choices kept (`results.md` § 4.2); a poll's count of passing
    failures never started again by an answer laid.

    MUTATIONS THIS MUST FAIL AGAINST: APPLY's path guard gone; IDLE leaving
    the path; dispose not reaching IDLE; LOADING keeping a request or
    clearing the preferences; LOADED leaving the timer; WATCHING starting
    none; IDLE leaving the temperature's pause or ask; APPLY leaving the
    failure count."""
    out = _viewer(script, **start)
    for key, want in holds.items():
        if key == "threw":
            assert out["threw"] and want in out["threw"], out
        else:
            assert out[key] == want, (key, out)
    if "threw" not in holds:
        assert out["threw"] is None, out


# --------------------------------------------------------------------- #
#  The flat names and the buckets are one value                         #
# --------------------------------------------------------------------- #

#: Each flat name the render code reads that is not a knob -> the bucket
#: that owns its value (`results.md` § 4.2).  The knobs are every name the
#: viewer's `uiPrefs` declares, read from the shipped module; the lifecycle
#: is written in its bucket by name, no flat name read.
_NOT_KNOBS = [
    ("results",           "fileState"),
    ("selectedMode",      "viewState"),
]


@pytest.fixture(scope="module")
def wired():
    """Run the shipped `_wireFlatNamesToBuckets` on the state the shipped
    module declares (`support.spectra_page`), and report, for each knob its
    `uiPrefs` declares and each other flat name, what a write of the flat
    name did.

    Everything it reaches outside itself is real or faked at the edge:
    `inspectorLifecycle.alias` is the module the core actually calls, and
    `_prefsSchedule` is a counter -- the save the uiPrefs setters kick is
    itself a behaviour (`spectra.md` § 7), so it is observed rather than
    stubbed away.
    """
    body = lifted(CORE, "(function _wireFlatNamesToBuckets()",
                  "})();") + "})();"
    probe = state_declared() + """
let scheduled = 0;
function _prefsSchedule() { scheduled += 1; }
const root = globalThis;
const knobs = Object.keys(state.uiPrefs);
""" + body + """
const out = { knobs, roundTrip: {}, saves: {} };
const names = knobs.map((k) => [k, "uiPrefs"]).concat(%s);
for (const [flat, bucket] of names) {
    const before = scheduled;
    state[flat] = "v:" + flat;                     // write the FLAT name
    out.roundTrip[flat] = (state[bucket][flat] === "v:" + flat)  // bucket sees it
                       && (state[flat] === "v:" + flat);         // and reads back
    out.saves[flat] = scheduled - before;
}
console.log(JSON.stringify(out));
""" % json.dumps([[f, b] for f, b in _NOT_KNOBS])
    return run_node([LIFECYCLE], probe)


class TestFlatNamesAndBuckets:
    """The flat names and the buckets are ONE value.

    The render and event code in `spectra/core.js` reads and writes
    `state.modeFilter`, `state.results`, `state.selectedMode` and the rest.
    The canonical home is a bucket (`results.md` § 4), and an alias is what
    keeps the two from ever disagreeing.  Lose one and the flat write lands
    on a plain property while every reader of the bucket sees nothing —
    silently, because both spellings still exist.

    **This RUNS the real wiring**, the way `test_trajectory_transition_js.py`
    runs the real `transition()`: `_wireFlatNamesToBuckets` is lifted from the
    shipped module and executed in node against the shared alias helper it
    actually calls, so what is asserted is the round trip — write the flat
    name, read the bucket — and not the spelling of the call that wired it.
    The knobs are the ones the shipped `uiPrefs` declares, so a knob added
    there without its alias is caught the day it appears.
    """

    def test_the_flat_name_and_the_bucket_are_one_value(self, wired):
        assert wired["knobs"], "the shipped uiPrefs declares no knob"
        apart = sorted(f for f, one in wired["roundTrip"].items() if not one)
        assert apart == [], (
            f"writing ``state.<name>`` did not land in its bucket for "
            f"{apart}.  The alias is gone, so the flat name and the bucket "
            f"are now two values and the render code reading one cannot "
            f"see the other.")

    def test_a_write_schedules_the_save_exactly_when_it_is_a_knob(
            self, wired):
        """`spectra.md` § 7: the viewer's knobs survive a reload, and the
        alias setter is the one door every write in the body passes
        through.  A knob aliased WITHOUT the save persists nothing — the
        state is right and the reload is empty.  And the lane is the UI's
        knobs and nothing else: a timer handle or a parsed file scheduling
        a save would write per poll tick."""
        want = {**{k: 1 for k in wired["knobs"]},
                **{f: 0 for f, _ in _NOT_KNOBS}}
        assert wired["saves"] == want, (
            "a knob's write must schedule one preferences save, and "
            "nothing else's any")


# --------------------------------------------------------------------- #
#  The remembered choices, and what puts them back                       #
# --------------------------------------------------------------------- #

def _prefs_harness(body: str) -> str:
    """The viewer's remembered choices as the shipped module holds them on
    its page, run on the partial the app serves (`run_node(dom=...)`): its
    state as its page starts (`support.spectra_page.state_started`) --
    the controls, the starting values `init` reads, the knobs' table, the
    flat names wired, the defaults snapshotted -- showing a file, then
    ``body``."""
    return (KNOB_HANDLERS + state_started()
            + f"state.fileState.path = {json.dumps(_A)};\n"
            + "let _barError = null;\n" + body)


def _partial(web_client) -> str:
    """The inspector's partial as the app serves it: the page the
    harnesses run on."""
    return web_client.get(PARTIAL).get_data(as_text=True)


def _carried_methanol(isolated_projects_root, monkeypatch):
    """The carried methanol's result (`engines/vibration-frames.md` § 6.1)
    copied into this test's projects tree, the one door pointed at it, as
    the Results tab opens it."""
    from conftest import point_the_one_door_at
    from molbuilder.projects import find_projects_root
    from support.real_runs import carried
    result = carried(isolated_projects_root, "methanol") / "01_freq" \
        / "run-0" / "methanol.spectra.json"
    point_the_one_door_at(find_projects_root(result).parent,
                          monkeypatch.setenv)
    return result


#: THE CHOICES A PERSON KEPT, a row each, what the page's loads ask of them
#: in turn -- each load after the one before it was refused, the value it
#: named put back -- and the choices the refusals put back, in order
#: (`spectra.md` § 7; the user, 2026-12-02, "Only the refused one"): each
#: refused value alone goes back to its default -- a width without its
#: laser, a partition without its direction -- the others kept, the bar's
#: line naming each.  Values no door reads -- remembered under a release
#: that took them, or a temperature typed while a load was on its way and
#: saved unasked (the test below).
_KEPT = {
    "a remembered width refused, the laser kept": (
        {"ramanLaserNm": "633", "ramanBroadenEv": "0",
         "animTemperature": 400},
        [{"temperature_k": 400,
          "raman": {"laser_nm": 633, "broaden_ev": 0}}],
        ["ramanBroadenEv"]),
    "a remembered partition refused, the direction kept": (
        {"irDirection": "x", "irPartition": "mulliken",
         "activityShare": "0.01"},
        [{"infrared": {"direction": "x", "partition": "mulliken"},
          "activity_share": 0.01}],
        ["irPartition"]),
    "a temperature and a share refused in turn, each named": (
        {"animTemperature": -5, "activityShare": "1.5",
         "ramanLaserNm": "633"},
        [{"temperature_k": -5, "activity_share": 1.5,
          "raman": {"laser_nm": 633}},
         {"temperature_k": 298, "activity_share": 1.5,
          "raman": {"laser_nm": 633}}],
        ["animTemperature", "activityShare"]),
}


@pytest.mark.parametrize("row", list(_KEPT))
def test_a_refused_value_alone_goes_back_to_its_default(
        row, web_client, monkeypatch, isolated_projects_root):
    """`spectra.md` § 7, § 6: a load refused for one value it asks (the
    route's ``kind`` ``ask``, the value named by its key as sent, ``ask``)
    where that value is not the default is a remembered choice the server
    will not read -- it alone goes back to its default, the person's other
    choices kept, the bar's line says it in the server's words, and the
    file is asked again; two refused in turn, the line names each.  The
    answers are the real route's, to what the page asks of the carried
    methanol.  THE SILENT FAILURE: one refused value costing the person
    another they kept -- a width refused and the laser gone with it, a
    partition refused and the direction gone -- or the line naming the
    last refusal alone."""
    kept, asks, refused = _KEPT[row]
    result = _carried_methanol(isolated_projects_root, monkeypatch)
    answers = []
    for ask in asks:
        body = web_client.post("/api/spectra/load", json={
            "path": str(result), **ask}).get_json()
        assert body["ok"] is False, body
        answers.append({"ok": False, "error": body["error"], "body": body})
    out = run_node([LIFECYCLE], _prefs_harness((
        "const reloaded = [];\n"
        "function _prefsToControls() { _barError = null; }\n"
        "function loadByPath(p) { reloaded.push(p); }\n"
        + lifted(CORE, "    const ASK_CHOICES = new Map([",
                 "\n    function _askAgainIfChanged(") + "\n"
        + f"Object.assign(state.uiPrefs, {json.dumps(kept)});\n"
        + f"const did = {json.dumps(answers)}.map(_askedRefused);\n"
        + "const now = {}; for (const k of " + json.dumps(list(kept))
        + ") now[k] = state.uiPrefs[k];\n"
        + "console.log(JSON.stringify({ did, now, defaults: PREFS_DEFAULTS,"
          " barError: _barError, reloaded }));")), dom=_partial(web_client))
    want = {k: (out["defaults"][k] if k in refused else v)
            for k, v in kept.items()}
    assert (out["did"], out["now"], out["reloaded"]) == (
        [True] * len(asks), want, [_A] * len(asks)), out
    assert out["barError"] == " · ".join(
        "a remembered choice was refused: " + answer["error"]
        + " — it is back at its default" for answer in answers), out


#: THE PAGE'S OWN PIECES A LOAD AND THE ANIMATION'S TEMPERATURE RUN, lifted
#: from the shipped module -- a name, the function lifted whole
#: (`support.spectra_page.function_of`); a pair, the stretch from the one
#: line to the other, a function with the pieces it is declared beside: the
#: ask a load sends, the one door to the load route, the load itself and
#: what it does with a refusal -- the controls a refused remembered value is
#: written back to -- the temperature's box, its pause and its ask.
_THE_LOAD = [
    "_vectorOf", "_prefsToControls", "_applyPrefControls",
    ("    async function fetchResults(path, signal, ask, besides) {",
     "\n    /** Load the file"),
    ("    async function loadByPath(path) {", "\n    /** The status line"),
    "_ramanAsk", "_shareAsk", "_infraredAsk", "_abortViews", "_sayUnderBox",
    ("    function onTemperatureChange() {", "\n    /* Speed sets"),
]


def _the_load_page(share: str) -> str:
    """The page a load runs on, as the shipped module holds it, run on the
    partial the app serves (`run_node(dom=...)`): its state as its page
    starts (`support.spectra_page.state_started`) -- the controls, the
    starting values `init` reads, the knobs' table, the flat names wired,
    the defaults snapshotted -- ``share`` remembered in its box as a restore
    leaves it, and the pieces a load and the temperature run
    (:data:`_THE_LOAD`).  What the page says is kept in ``said``, by the
    line it says it on; what a load draws is not what this asks -- the
    results written as `renderResults` writes them, through the one door.
    """
    lifts = "\n".join(function_of(piece) if isinstance(piece, str)
                      else lifted(CORE, *piece)
                      for piece in _THE_LOAD)
    return (
        KNOB_HANDLERS.replace("function onTemperatureChange() {}\n", "")
        + "const said = [];\n"
        "function setStatus(el, text) {\n"
        "    said.push([el === els.viewerStatus ? 'under the box'\n"
        "               : el === els.watchStatus ? 'the status line'\n"
        "               : 'else', text]); }\n"
        "function renderResults(results, path) {\n"
        "    transition('APPLY', { path, results }); }\n"
        "function renderModeViewer() {}\nfunction updatePhaseIndicator() {}\n"
        "function _settlePostLoad() {}\nfunction _showRunStatus() {}\n"
        "function watchTick() {}\nfunction _renderBar() {}\n"
        + state_started()
        # THE SHARE REMEMBERED, in its box and its bucket, as the restore
        # put it in.
        + f"els.activityShare.value = {json.dumps(share)};\n"
        f"state.uiPrefs.activityShare = {json.dumps(share)};\n"
        "let _barError = null;\n"
        + function_of("transition") + "\n"
        + lifts + "\n")


#: A TEMPERATURE TYPED WHILE A LOAD IS ON ITS WAY, a row each: the share
#: remembered, its box showing it as a restore leaves it ("" the default),
#: and the temperature typed; then what the page asks of the load route in
#: turn -- the temperature and the share each ask carries -- how the route
#: answers each, what the page holds once every answer has landed (the
#: temperature it took, the two boxes), and whether a refusal is said under
#: the temperature's box (`spectra.md` § 4.1, § 7).
_TYPED_DURING_A_LOAD = {
    "refused once its load lands, said under the box": (
        "", "-5",
        [[298, None], [-5, None]],
        [[True, None, None], [False, "ask", "temperature_k"]],
        {"temperature": 298, "temperatureBox": "-5", "shareBox": ""}, True),
    "asked once the load asked again lands, a remembered share refused": (
        "1.5", "500",
        [[298, 1.5], [298, None], [500, None]],
        [[False, "ask", "activity_share"], [True, None, None],
         [True, None, None]],
        {"temperature": 500, "temperatureBox": "500", "shareBox": ""},
        False),
}


@pytest.mark.parametrize("row", list(_TYPED_DURING_A_LOAD))
def test_a_temperature_typed_while_a_load_is_on_its_way_is_asked_when_it_lands(
        row, app_at, web_client, isolated_projects_root, monkeypatch):
    """`spectra.md` § 4.1, § 7; `results.md` § 4.2: the animation's
    temperature is the page's only once the server took it -- one typed
    while the file's load is on its way writes nothing then, and once the
    load's answer is drawn it is asked of the load route as typed; refused,
    it is said under the box in the server's words, the temperature the
    page holds -- and remembers -- the one drawn.  A load refused for a
    remembered share puts back the share alone, its box with it, and asks
    the file again: the temperature typed waits in its box through both
    and is asked once the second answer is drawn.  On the carried
    methanol, every answer the real route's, the load held off the wire
    while the person types.  THE SILENT FAILURES: -5 typed during a
    reload's load taken unchecked and saved, every later load asking at -5
    and refused -- the follow of a live run stopped, and the next reload
    throwing away the person's other choices; 500 typed while a load
    refused for the remembered share was on its way wiped from its box by
    the share's put-back, and never asked."""
    share, typed, asks, answers, holds, said_under_the_box = \
        _TYPED_DURING_A_LOAD[row]
    result = _carried_methanol(isolated_projects_root, monkeypatch)
    script = (
        _the_load_page(share)
        + f"const PATH = {json.dumps(str(result))};\n"
        "const pause = () => new Promise((r) => setTimeout(r, 400));\n"
        "__hold((c) => c.url.startsWith('/api/spectra/load'));\n"
        "const loading = loadByPath(PATH);\n"
        # THE PERSON TYPES while the load is on its way, and the box's pause
        # runs out before it lands.
        f"els.animTemperature.value = {json.dumps(typed)};\n"
        "onTemperatureChange();\n"
        "await pause();\n"
        "const during = state.uiPrefs.animTemperature;\n"
        "__release();\n"
        "await loading;\n"
        "await __quiet(); await pause(); await __quiet();\n"
        "console.log(JSON.stringify({ during,\n"
        "    holds: { temperature: state.uiPrefs.animTemperature,\n"
        "             temperatureBox: els.animTemperature.value,\n"
        "             shareBox: els.activityShare.value },\n"
        "    asked: __calls.map((c) => [c.body.temperature_k,\n"
        "                               c.body.activity_share ?? null]),\n"
        "    answered: __answered.map((a) => [a.ok, a.kind || null,\n"
        "                                     a.ask || null, a.error || null]),\n"
        "    underTheBox: said.filter(([where]) => where === 'under the box')\n"
        "                     .map(([, text]) => text) }));\n")
    out = run_node([LIB / "server.js", LIFECYCLE], script,
                   globals_js="globalThis.window = globalThis;\n"
                   + served(app_at), dom=_partial(web_client))
    # NOTHING WRITTEN while the load is on its way...
    assert out["during"] == 298, out
    # ...EACH ANSWER DRAWN, the temperature typed asked as typed -- after
    # the file asked again where a remembered value was refused -- and
    # answered as the route answers it...
    assert (out["asked"], [a[:3] for a in out["answered"]]) == (
        asks, answers), out
    # ...taken, or said under the box in the server's words, the one drawn
    # kept; the share put back to its default, the box with it.
    assert (out["holds"], out["underTheBox"]) == (
        holds, [out["answered"][-1][3]] if said_under_the_box else []), out


def test_a_file_the_server_cannot_find_is_said_in_its_words(
        app_at, web_client, isolated_projects_root, monkeypatch):
    """`ui-contract.md` § 12.1: a load the server refuses is said on the
    status line in the server's own words -- a file gone from the folder
    after the Results tab listed it among them: the route says where it
    looked and why it found nothing.  The load is the page's own
    (`loadByPath`), its answer the real route's for a result the carried
    methanol's folder no longer holds.  THE SILENT FAILURE: the page saying
    a sentence of its own over the server's -- a file *removed after the
    folder was listed*, where the server said why it is not there."""
    result = _carried_methanol(isolated_projects_root, monkeypatch)
    gone = result.with_name("gone.spectra.json")
    script = (
        _the_load_page("")
        + f"await loadByPath({json.dumps(str(gone))});\n"
        "await __quiet();\n"
        "console.log(JSON.stringify({\n"
        "    answered: __answered.map((a) => [a.ok, a.kind || null,\n"
        "                                     a.error || null]),\n"
        "    statusLine: said.filter(([where]) => where === 'the status line')\n"
        "                    .map(([, text]) => text) }));\n")
    out = run_node([LIB / "server.js", LIFECYCLE], script,
                   globals_js="globalThis.window = globalThis;\n"
                   + served(app_at), dom=_partial(web_client))
    [(ok, kind, error)] = out["answered"]
    assert (ok, kind) == (False, "not_found"), out
    assert out["statusLine"][-1] == error, out


def test_a_vector_applied_reads_as_typed_after_a_reload(web_client):
    """`spectra.md` § 2.1, § 7: the light's vector applied by *Update* is
    put back in its three boxes as it was typed -- "1.0" as "1.0" -- so the
    bar after a reload holds the choices applied and does not call itself
    changed.  THE SILENT FAILURE: the bar saying *changed — Update to show
    it* on every reload of a vector typed with a decimal point, *Update*
    enabled for a change nobody made."""
    out = run_node([LIFECYCLE], _prefs_harness((
        "function _renderBar() {}\nfunction _applyPrefControls() {}\n"
        + "\n".join(function_of(name) for name in (
            "_vectorOf", "_prefsToControls", "_barChoices", "_barChanged"))
        + "\n"
        + "Object.assign(state.uiPrefs, { irDirection: 'vector',"
          " irVector: '1.0 0 0' });\n"
        + "_prefsToControls();\n"
        + "console.log(JSON.stringify({ boxes: [els.irVecX.value,"
          " els.irVecY.value, els.irVecZ.value], changed: _barChanged() }));")),
        dom=_partial(web_client))
    assert out == {"boxes": ["1.0", "0", "0"], "changed": False}, out
