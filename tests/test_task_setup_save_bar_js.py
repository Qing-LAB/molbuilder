"""The save bar says what is unsaved — `task-setup.md` § 7a, § 9a.1.

Every card of the page folds, the editor of `task.json` and
`job-request.json` among them, and Save sits in a bar pinned to the bottom of
the window. ONE rule is load-bearing:

    a buffer that differs from its file on disk is said, in the bar --
    either record's.

Getting that wrong is silent and expensive — you set up a calculation through
the cards, never press Save, and close the tab with nothing written. It was
wrong once already: "dirty" was measured against the last text *put into* the
editor, which the cards rewrite on every edit, so a card edit was never
unsaved. These drive the real functions, lifted by the shared lifter
(`tests._node_esm.lifted`), on a calculation's own records as `molbuilder
describe` wrote them (`support.road.described`).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests._node_esm import lifted, run_node

ROOT = Path(__file__).resolve().parents[1]
VIEWER = ROOT / "molbuilder/web/static/task-setup/viewer.js"

#: WHAT THE HARNESS LIFTS: the records' buffers, their dirt and their
#: read-back, as the page runs them.
_BUFFERS = ("/** The records the editor holds",
            "/* ---------- loading a folder ---------- */")
#: ...and the one sentence the bar says while the page holds edits.
_SAVE_FIRST = ("const SAVE_FIRST", "//: ...AND WHILE NO MACHINE IS CHOSEN")


def _doc() -> str:
    return """{ _v: "",
                setValue(v) { this._v = v; },
                getValue() { return this._v; },
                clearHistory() {} }"""


#: The bar's two elements, and the buffers.  `refreshSave` repaints why
#: Save is held and the cards' heads, `saidSave` what the last save did, and
#: `paintSaved` the cards drawn from the saved files -- none is what this
#: file asks about.  `ensureEditor` boots CodeMirror
#: over the network; the harness hands its own editor, the only part
#: `setBuffers` asks of it.
HARNESS = f"""
    const _attrs = {{}};
    const _els = {{ "ts-dirty": {{ hidden: true }},
                   "ts-savebar": {{ setAttribute(k, v) {{ _attrs[k] = v; }} }} }};
    globalThis.$ = (id) => _els[id] || null;
    globalThis.refreshSave = () => {{}};
    globalThis.saidSave = () => {{}};
    globalThis.paintSaved = () => {{}};
    const _cm = {{ refresh() {{}} }};
    globalThis.ensureEditor = async () => _cm;
    const _docs = {{ task: {_doc()}, request: {_doc()} }};
    let _disk = {{ task: "", request: "" }};
    let _parses = {{ task: true, request: true }};
    let _parsedText = {{ task: "", request: "" }};
"""


def _run(js: str) -> dict:
    return run_node([], HARNESS + lifted(VIEWER, *_SAVE_FIRST) + "\n"
                    + lifted(VIEWER, *_BUFFERS)
                    + "\n" + js)


@pytest.fixture
def records(tmp_path, monkeypatch):
    """A calculation's two records as `molbuilder describe` wrote them, and
    each with one value a card would change: the description's first stage
    renamed, the job request's threads per rank from one to two (its
    `execution`, the Run card's)."""
    from molbuilder.runfiles import JOB_REQUEST_FILE
    from molbuilder.task import path_of
    from support.road import described, road_tree
    calc = described(road_tree(tmp_path, monkeypatch))
    task = path_of(calc).read_text()
    request = (calc / JOB_REQUEST_FILE).read_text()
    t = json.loads(task)
    t["stages"][0]["name"] = t["stages"][0]["name"] + "x"
    r = json.loads(request)
    assert r["execution"]["omp_threads"] == 1, r["execution"]
    r["execution"]["omp_threads"] = 2
    return {"task": task, "request": request,
            "task_edited": json.dumps(t, indent=2),
            "request_edited": json.dumps(r, indent=2)}


def _said(records, moves: str) -> bool:
    """Whether the bar says *edited — not saved*: its words shown, and the
    bar marked so (the mark is what hides the "nothing unsaved" line)."""
    out = _run(f"""
        const R = {json.dumps(records)};
        {moves}
        console.log(JSON.stringify({{
            words: !_els["ts-dirty"].hidden,
            bar:   _attrs["data-dirty"] }}));
    """)
    assert out["bar"] == ("true" if out["words"] else "false"), (
        "the bar's mark and its words disagree: " + json.dumps(out))
    return out["words"]


#: What the folder holds, read: both records' files.
_READ = ("await setBuffers({ task: R.task, request: R.request },"
         " { fromDisk: true });")

#: (what happened, the buffers' moves, is it unsaved)
_ROWS = [
    ("what the folder holds is not an unsaved edit", _READ, False),
    ("a card edit of the description is unsaved",
     _READ + " await setBuffers({ task: R.task_edited });", True),
    ("a card edit of the job request alone is unsaved",
     _READ + " await setBuffers({ request: R.request_edited });", True),
    ("saving settles it -- the folder re-read carries the edit",
     _READ + " await setBuffers({ request: R.request_edited });"
     " await setBuffers({ task: R.task, request: R.request_edited },"
     " { fromDisk: true });", False),
    ("a folder with no description starts clean",
     "await setBuffers({ task: '', request: '' }, { fromDisk: true });",
     False),
]


@pytest.mark.parametrize("what,moves,unsaved", _ROWS,
                         ids=[r[0] for r in _ROWS])
def test_the_bar_says_what_is_not_on_disk(records, what, moves, unsaved):
    assert _said(records, moves) is unsaved, what


#: (what changed the buffers, each change's record and CodeMirror's word
#: for it, how many times the read-back draws the stage table)
_READ_BACK = [
    ("a hand edit in the editor is read back into the stage table",
     [("task", "+input")], 1),
    ("the page's own write is not drawn again after its fence",
     [("task", "setValue")], 0),
    ("a card's write inside a hand edit's pause leaves it read back",
     [("task", "+input"), ("request", "setValue")], 1),
]


@pytest.mark.parametrize("what,changes,drawn", _READ_BACK,
                         ids=[r[0] for r in _READ_BACK])
def test_the_stage_table_is_drawn_again_from_a_hand_edit_only(
        records, what, changes, drawn):
    """§ 7a: a card's write draws the cards once, under the fence; § 9a: a
    hand edit in the editor is read back into them, a card's write inside
    its pause too.  Through 2.68.2 the read-back drew the stage table again
    after the page's own write, after the fence's release, and a value typed
    in a stage cell and Tab left the person on the page's body.

    MUTATIONS THIS MUST FAIL AGAINST: the read-back drawing the stage table
    at every change of a buffer; the read-back judging by the last change
    of its pause alone."""
    out = _run(f"""
        const R = {json.dumps(records)};
        globalThis._reparse = undefined;
        globalThis._handEdited = false;
        globalThis._mode = "description";
        globalThis._task = null;
        globalThis._request = null;
        let drawn = 0;
        globalThis.renderStages = () => {{ drawn++; }};
        for (const f of ["readAsksFromRequest", "readNotifyFromRequest",
                         "renderQueues", "renderMachine", "renderNext",
                         "schedulePlan"]) {{
            globalThis[f] = () => {{}};
        }}
        {_READ}
        for (const [which, origin] of {json.dumps(changes)}) {{
            _docs[which].setValue(which === "task" ? R.task_edited
                                                   : R.request_edited);
            _bufferChanged(which, {{ origin }});
        }}
        await new Promise((r) => setTimeout(r, 450));
        console.log(JSON.stringify({{ drawn }}));
    """)
    assert out == {"drawn": drawn}, what
