"""The views a folder is read with, served beside its own answer
(`execution/architecture.md` § 3.2, *the views a folder is read with*;
`web/results.md` § 0.2, § 2.4, § 3a; `web-api.md` `/api/results/dir`).

**Why this is needed.**  `/api/results/dir` serves the run door's answer for
the one folder and, beside it, floor 6's views: a calculation root's ladder
with each stage's every run, a run of points' view at its root and at each
of its points' folders, and the point a folder is.  Every path the page
opens is whole, so the page joins none.  Without these, the page composed
paths itself, a run of points' root opened nothing and hid its Run panel,
and the run door walked a run's points to answer one folder (plan F1).

**Category: API** -- through the road (`molbuilder describe`, `jobset
prep`), no engine run: the folders and records are prep's; each case is a
row of the table below, its expectations from the contract.  The page reads
each answer through its one reading (`file-picker.js` `readAnswer`, run
under node): the picker's scan and a run picked off the ladder alike.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from support.node_esm import LIB, run_node



#: ``(calculation, folder below the bundle, what the answer states)`` --
#: ``status``: the run door's state for the folder (``None`` for a
#: container); ``points``: the run of points' view's state (``None``: no
#: view); ``point``: the phase of the point the folder is (``None``: none);
#: ``ladder``: each stage's runs as ``(folder below the bundle, phase)``;
#: ``page_points``: whether the page's reading carries the run of points'
#: view -- at a run of points' root alone, never at a point's folder, which
#: shows its own record (§ 3a).  Every folder of a SIESTA calculation is
#: answered with the engine's words and its kind's noun, from the two tables
#: -- what a run's heading reads (`web/presenters.md` § 2).
CASES = [
    ("vibration", "", {
        "status": None, "points": None, "point": None,
        "ladder": {"freq": [("01_freq/run-0", None),
                            ("01_freq/run-0/relax", "relax"),
                            ("01_freq/run-0/fc", "fc")]},
        "page_points": False}),
    ("vibration", "01_freq/run-0", {
        "status": None, "points": "pending", "point": None,
        "ladder": None, "page_points": True}),
    ("vibration", "01_freq/run-0/relax", {
        "status": "pending", "points": "pending", "point": "relax",
        "ladder": None, "page_points": False}),
    ("vibration", "01_freq/run-0/fc", {
        "status": "pending", "points": "pending", "point": "fc",
        "ladder": None, "page_points": False}),
    ("optimization", "01_coarse/run-0", {
        "status": "pending", "points": None, "point": None,
        "ladder": None, "page_points": False}),
]


def _page_reading(body: dict) -> dict:
    """``body`` read as the page reads a folder's answer -- the picker's
    one reading (`resultsFilePicker.readAnswer`), under node, the picker
    loaded as `results.html` loads it, the one "ago" first
    (`support.node_esm.run_node`) -- with the words every listed file's ``meta``
    carries to its presenter."""
    return run_node(
        [LIB / "time-ago.js", LIB / "results" / "file-picker.js"],
        "const m = window.molbuilder.resultsFilePicker;\n"
        "const a = m.readAnswer(" + json.dumps(body) + ", null);\n"
        "console.log(JSON.stringify({opens: a.opens, points: a.points,\n"
        "  words: a.results.map((r) => { const x = m.metaOf(r);\n"
        "    return [x.engine_words, x.noun]; })}));")


@pytest.mark.parametrize("calculation,where,want", CASES,
                         ids=[f"{c}:{w or 'root'}" for c, w, _ in CASES])
def test_a_folder_is_served_with_the_views_it_is_read_with(
        tmp_path, monkeypatch, calculation, where, want):
    """Each folder's answer, through the route: its own state (the run
    door's), the views it is read with -- by what it is -- and every path
    whole: each file's, each run's folder, what a ladder row opens."""
    from support.road import prep_groups, served
    from support.road import described, road_tree
    tree = road_tree(tmp_path, monkeypatch)
    client = served()
    bundle = described(tree, calculation=calculation)
    prep_groups(bundle, 1)
    whole = bundle.resolve()
    folder = whole / where if where else whole

    body = client.get("/api/results/dir?path=" + str(folder)).get_json()
    assert body["ok"] is True, body
    assert ((body["status"] or {}).get("state")) == want["status"], (
        body["status"])
    assert ((body["points"] or {}).get("state")) == want["points"], (
        body["points"])
    if body["points"] is not None:
        # NOTHING RAN: no point at work, nothing the run opens yet (§ 3a).
        assert (body["points"]["at_work"], body["points"]["opens"]) == (
            None, None), body["points"]
    assert ((body["point"] or {}).get("phase")) == want["point"], (
        body["point"])
    # THE HEADING'S WORDS, from the two tables -- the engine's and the
    # kind's noun (`web/presenters.md` § 2) -- carried onto every file the
    # page lists, which its presenter heads with them.
    from molbuilder.engine_table import engine as _engine
    from molbuilder.kind_table import kind as _kind
    words = [_engine("siesta").words, _kind(calculation).noun]
    assert [body["engine_words"], body["noun"]] == words, body
    assert words == ["SIESTA", calculation], words
    # THE PAGE'S ONE READING: the run of points' view at its root alone,
    # and what it opens -- the view's there, the run door's elsewhere.
    page = _page_reading(body)
    # ...every result the page lists carries them: one pair per file it
    # reads (a row whose folder holds none at prep reads none).
    assert len(page["words"]) == sum(1 for f in body["files"]
                                     if f["parser"]), page
    assert all(w == words for w in page["words"]), page
    assert (page["points"] is not None) == want["page_points"], page
    assert page["opens"] == (body["points"]["opens"] if want["page_points"]
                             else body["openable"]), page
    # EVERY FILE'S PATH, WHOLE -- the page joins none (§ 0.3).
    assert body["files"] and all(f["path"] == str(folder / f["name"])
                                 for f in body["files"]), body["files"]
    if want["ladder"] is None:
        assert body["ladder"] is None, body["ladder"]
        return
    runs = {s["name"]: [(str(Path(r["dir"]).relative_to(whole)),
                         r.get("phase")) for r in s["runs"]]
            for s in body["ladder"]["stages"]}
    assert runs == want["ladder"], runs
    assert not any(r["opens_report"] for s in body["ladder"]["stages"]
                   for r in s["runs"]), body["ladder"]


def test_a_runs_messages_switch_is_read_and_set_through_the_results_routes(
        tmp_path, monkeypatch):
    """`web/results.md` § 3a, `execution/run-reports.md` § 3.0a (the person,
    2026-12-18: "result tab can expose the switch too for the current
    selected run"): a run's folder is answered with its messages' state
    (`notify_off`), and `POST /api/results/notify` switches it -- the file
    `notify-off` set in the run's folder, and taken away; a point's folder
    switches its run's; a calculation's root, in no run, is answered
    ``null`` and refused.  THE SILENT FAILURE: a switch the page shows that
    is not the one the run's monitor reads."""
    from support.road import described, prep_groups, road_tree, served
    tree = road_tree(tmp_path, monkeypatch)
    client = served()
    bundle = described(tree, calculation="vibration")
    prep_groups(bundle, 1)
    run = bundle.resolve() / "01_freq" / "run-0"
    point = run / "relax"

    def answer(folder):
        return client.get("/api/results/dir?path=" + str(folder)).get_json()

    def switch(folder, off):
        return client.post("/api/results/notify",
                           json={"path": str(folder), "off": off})

    assert answer(run).get("notify_off") is False
    off = switch(point, True)
    assert off.status_code == 200 and off.get_json()["notify_off"] is True
    assert (run / "notify-off").exists() and not (point / "notify-off").exists()
    assert answer(run).get("notify_off") is True
    assert answer(point).get("notify_off") is True
    on = switch(run, False)
    assert on.get_json()["notify_off"] is False
    assert not (run / "notify-off").exists()
    assert answer(bundle.resolve()).get("notify_off", "absent") is None
    assert switch(bundle.resolve(), True).status_code == 400
