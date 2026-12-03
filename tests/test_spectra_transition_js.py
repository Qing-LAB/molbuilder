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
* the legacy flat names and the buckets are one value, and a knob's write
  is saved (`spectra.md` § 7);
* the choices a person kept: a load refused for one of its asks puts back
  that ask's choices alone, and a temperature typed while a load is on its
  way is asked once the load lands -- each on the real route's answers
  (`spectra.md` § 4.1, § 7).

What the viewer makes of the server's ANSWERS -- whether it follows the run
a load or a poll names, a poll answered after the file was opened again, a
poll answering an older ask -- is fed what `/api/spectra/load` answered of a
real run: `test_the_viewers_follow_a_real_run_e2e.py`.

**These RUN the shipped functions**, lifted from `lib/spectra/core.js`
(`_node_esm.lifted`) and run against fakes at the edge -- the timers, the
abort controllers -- so what is asserted is what the viewer then holds.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests._node_esm import lifted, run_node, served


_LIB = Path(__file__).resolve().parents[1] / "molbuilder/web/static/lib"
MODULE = _LIB / "spectra" / "core.js"
LIFECYCLE = _LIB / "inspectors" / "lifecycle.js"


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
    """The spectra viewer's state -- ``machine``, showing ``path`` with
    ``results`` (a mark, or none), its poll timer running when ``polling``
    and a poll on the wire -- driven by ``script`` through the REAL
    `transition` and `dispose`; what it then holds.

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
        const WATCH_INTERVAL_MS = 2000;
        // What the poll timer runs: its ticks are not what these rows ask.
        function watchTick() {{}}
        const _listeners = {{ disposeAll() {{}} }};
        const document = {{}};
        let chart = null, chartReady = null;
        const els = {{}};
        const root = globalThis;
        const state = {{
            machine: {json.dumps(machine)},
            fileState: {{ path: {json.dumps(path)}, results: {json.dumps(held)},
                         run: {json.dumps(run)} }},
            viewState: {{ selectedMode: 3 }},
            uiPrefs: {json.dumps(_PREFS)},
            lifecycle: {{ loadAbort: _ac("load"), watchAbort: _ac("watch"),
                         watchInFlight: true,
                         watchTimer: {json.dumps(7 if polling else None)},
                         watchErrors: 2,
                         thermalTimer: 9, thermalAbort: _ac("thermal") }},
            derived: {{}},
            vib: null,
        }};
        {lifted(MODULE, "    function transition(target, payload) {",
                "\n    function ")}
        {lifted(MODULE, "    function _abortViews() {", "\n    }")}
        }}
        {lifted(MODULE, "    function _releaseViewer() {", "\n    }")}
        }}
        const handle = {{
        {lifted(MODULE, "        dispose() {", "\n        },")}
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
            prefs: state.uiPrefs,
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
         "selectedMode": None, "prefs": _PREFS, "polling": False,
         "aborted": ["load", "watch"], "thermalPause": 9, "cleared": []},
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
        {"path": _A, "results": "answer", "watchErrors": 0},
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
         "cleared": [9]},
        id="after dispose a late answer for the file writes nothing"),
])
def test_what_the_spectra_viewer_holds_after(start, script, holds):
    """THE SILENT FAILURES: a late answer for a file you have moved off,
    drawn under the one on screen; a disposed viewer painted; a file switch
    that keeps the last file's requests, view or run, or drops your
    preferences; a finished run polled every two seconds for as long as the
    tab is open, or a live one never followed; the animation temperature's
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
#  The legacy names and the buckets are one value                       #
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
    """Run the shipped `_wireFlatNamesToBuckets` on a state whose `uiPrefs`
    is the shipped declaration, and report, for each knob it declares and
    each other legacy name, what a write of the flat name did.

    Everything it reaches outside itself is real or faked at the edge:
    `inspectorLifecycle.alias` is the module the core actually calls, the
    other buckets are bare, and `_prefsSchedule` is a counter -- the save
    the uiPrefs setters kick is itself a behaviour (`spectra.md` § 7), so it
    is observed rather than stubbed away.
    """
    prefs = (lifted(MODULE, "        uiPrefs: {", "\n        },")
             + "\n        },")
    body = lifted(MODULE, "(function _wireFlatNamesToBuckets()",
                  "})();") + "})();"
    probe = """
const state = { fileState: {}, viewState: {}, lifecycle: {},
""" + prefs + """
};
let scheduled = 0;
function _prefsSchedule() { scheduled += 1; }
const root = globalThis;
const knobs = Object.keys(state.uiPrefs);
""" + body + """
const out = { knobs, roundTrip: {}, saves: {} };
const names = knobs.map((k) => [k, "uiPrefs"]).concat(%s);
for (const [flat, bucket] of names) {
    const before = scheduled;
    state[flat] = "v:" + flat;                     // write the LEGACY name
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

    def test_the_legacy_name_and_the_bucket_are_one_value(self, wired):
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

#: The page's handlers the knobs' table names -- what they do is not what
#: these rows ask.
_HANDLERS = """
function onFilterInput() {}
function onBroadeningChange() {}
function onAnimAmplitudeChange() {}
function onAnimSpeedChange() {}
function onTemperatureChange() {}
function onBarInput() {}
function onAmplitudeModeChange() {}
"""


def _prefs_harness(els_js: str, body: str) -> str:
    """The viewer's remembered choices as the shipped module holds them --
    its `uiPrefs` declaration, the knobs' table, the flat names wired to the
    buckets, the defaults snapshotted as `mountInspector` snapshots them --
    on the page's controls ``els_js``, then ``body``."""
    prefs = (lifted(MODULE, "        uiPrefs: {", "\n        },")
             + "\n        },")
    return (
        "const root = globalThis;\n" + _HANDLERS
        + f"const els = {els_js};\n"
        + "const state = { fileState: { path: " + json.dumps(_A)
        + ", results: null }, viewState: {}, lifecycle: {},\n" + prefs
        + "\n};\nfunction _prefsSchedule() {}\n"
        + lifted(MODULE, "    const PREF_CONTROLS = [", "\n    ];")
        + "\n    ];\n"
        + lifted(MODULE, "    (function _wireFlatNamesToBuckets()", "})();")
        + "})();\nconst PREFS_DEFAULTS = JSON.parse(JSON.stringify("
          "state.uiPrefs));\nlet _barError = null;\n" + body)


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
    out = run_node([LIFECYCLE], _prefs_harness("{}", (
        "const reloaded = [];\n"
        "function _prefsToControls() { _barError = null; }\n"
        "function loadByPath(p) { reloaded.push(p); }\n"
        + lifted(MODULE, "    const ASK_CHOICES = new Map([",
                 "\n    /* THE DOOR'S REFUSAL OF") + "\n"
        + lifted(MODULE, "    function _refusedWords(a, path) {", "\n    }")
        + "\n    }\n"
        + f"Object.assign(state.uiPrefs, {json.dumps(kept)});\n"
        + f"const did = {json.dumps(answers)}.map(_askedRefused);\n"
        + "const now = {}; for (const k of " + json.dumps(list(kept))
        + ") now[k] = state.uiPrefs[k];\n"
        + "console.log(JSON.stringify({ did, now, defaults: PREFS_DEFAULTS,"
          " barError: _barError, reloaded }));")))
    want = {k: (out["defaults"][k] if k in refused else v)
            for k, v in kept.items()}
    assert (out["did"], out["now"], out["reloaded"]) == (
        [True] * len(asks), want, [_A] * len(asks)), out
    assert out["barError"] == " · ".join(
        "a remembered choice was refused: " + answer["error"]
        + " — it is back at its default" for answer in answers), out


#: THE PAGE'S OWN PIECES A LOAD AND THE ANIMATION'S TEMPERATURE RUN, lifted
#: from the shipped module: the ask a load sends, the one door to the load
#: route, the load itself and what it does with a refusal -- the controls a
#: refused remembered value is written back to -- the temperature's box,
#: its pause and its ask.
_THE_LOAD = [
    ("    function _numberOf(text) {", "\n    }"),
    ("    function _vectorOf(text) {", "\n    }"),
    ("    function _prefsToControls(", "\n    }"),
    ("    function _applyPrefControls(", "\n    }"),
    ("    async function fetchResults(path, signal, ask, besides) {",
     "\n    /** Load the file"),
    ("    async function loadByPath(path) {", "\n    /** The status line"),
    ("    function _ramanAsk(c) {", "\n    }"),
    ("    function _shareAsk(c) {", "\n    }"),
    ("    function _infraredAsk(c) {", "\n    }"),
    ("    function _abortViews() {", "\n    }"),
    ("    function _sayUnderBox(text, kind, why) {", "\n    }"),
    ("    function onTemperatureChange() {", "\n    /* Speed sets"),
]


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
        row, app_at, isolated_projects_root, monkeypatch):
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
    lifts = "\n".join(lifted(MODULE, start, end)
                      + ("\n    }\n" if end == "\n    }" else "\n")
                      for start, end in _THE_LOAD)
    script = (
        "const root = globalThis;\n"
        + _HANDLERS.replace("function onTemperatureChange() {}\n", "")
        # WHAT THE PAGE SAYS, by the line it says it on; what a load draws
        # is not what this asks -- the results written as `renderResults`
        # writes them, through the one door.
        + "const said = [];\n"
        "const els = { watchStatus: {}, viewerStatus: {},\n"
        "              animTemperature: { value: '298' },\n"
        f"              activityShare: {{ value: {json.dumps(share)} }} }};\n"
        "function setStatus(el, text) {\n"
        "    said.push([el === els.viewerStatus ? 'under the box' : 'else',\n"
        "               text]); }\n"
        "function renderResults(results, path) {\n"
        "    transition('APPLY', { path, results }); }\n"
        "function renderModeViewer() {}\nfunction updatePhaseIndicator() {}\n"
        "function _settlePostLoad() {}\nfunction _showRunStatus() {}\n"
        "function watchTick() {}\nfunction _renderBar() {}\n"
        "const state = { machine: 'IDLE',\n"
        "    fileState: { path: null, results: null, run: null },\n"
        "    viewState: {}, lifecycle: {}, derived: {},\n"
        + lifted(MODULE, "        uiPrefs: {", "\n        },") + "\n        },\n"
        "};\n"
        # THE BAR'S DEFAULTS AS `init` READS THEM from the served partial.
        "Object.assign(state.uiPrefs, { irDirection: 'z',"
        " irPartition: 'hirshfeld' });\n"
        "function _prefsSchedule() {}\n"
        + lifted(MODULE, "    const PREF_CONTROLS = [", "\n    ];") + "\n    ];\n"
        + lifted(MODULE, "    (function _wireFlatNamesToBuckets()", "})();")
        + "})();\n"
        "const PREFS_DEFAULTS = JSON.parse(JSON.stringify(state.uiPrefs));\n"
        # THE SHARE REMEMBERED, as the restore put it in.
        f"state.uiPrefs.activityShare = {json.dumps(share)};\n"
        "let _barError = null;\n"
        + lifted(MODULE, "    function transition(target, payload) {",
                 "\n    function ") + "\n"
        + lifts + "\n"
        f"const PATH = {json.dumps(str(result))};\n"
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
    out = run_node([_LIB / "server.js", LIFECYCLE], script,
                   globals_js="globalThis.window = globalThis;\n"
                   + served(app_at))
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


def test_a_vector_applied_reads_as_typed_after_a_reload():
    """`spectra.md` § 2.1, § 7: the light's vector applied by *Update* is
    put back in its three boxes as it was typed -- "1.0" as "1.0" -- so the
    bar after a reload holds the choices applied and does not call itself
    changed.  THE SILENT FAILURE: the bar saying *changed — Update to show
    it* on every reload of a vector typed with a decimal point, *Update*
    enabled for a change nobody made."""
    boxes = {"irDirection": {"value": "z", "tagName": "SELECT"},
             "irVecX": {"value": "0"}, "irVecY": {"value": "0"},
             "irVecZ": {"value": "1"},
             "irPartition": {"value": "hirshfeld", "tagName": "SELECT"},
             "ramanLaser": {"value": ""}, "ramanBroaden": {"value": ""},
             "activityShare": {"value": ""}}
    out = run_node([LIFECYCLE], _prefs_harness(json.dumps(boxes), (
        "function _renderBar() {}\nfunction _applyPrefControls() {}\n"
        + lifted(MODULE, "    function _vectorOf(text) {", "\n    }")
        + "\n    }\n"
        + lifted(MODULE, "    function _prefsToControls(", "\n    }")
        + "\n    }\n"
        + lifted(MODULE, "    function _barChoices() {", "\n    }")
        + "\n    }\n"
        + lifted(MODULE, "    function _barChanged() {", "\n    }")
        + "\n    }\n"
        + "Object.assign(state.uiPrefs, { irDirection: 'vector',"
          " irVector: '1.0 0 0' });\n"
        + "_prefsToControls();\n"
        + "console.log(JSON.stringify({ boxes: [els.irVecX.value,"
          " els.irVecY.value, els.irVecZ.value], changed: _barChanged() }));")))
    assert out == {"boxes": ["1.0", "0", "0"], "changed": False}, out
