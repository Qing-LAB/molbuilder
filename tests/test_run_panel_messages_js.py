"""The Run panel's switch for a run's messages (`web/results.md` § 3a;
`execution/run-reports.md` § 3.0a; the person, 2026-12-18: "result tab can
expose the switch too for the current selected run").

The page as the app serves it -- the Results tab's markup and its header's
scripts, under node with a DOM -- with its own picker and viewer: the
projects sidebar, another module, stands in by the folder it names as bound
(`projects.getCurrentDir`), and every request goes to the app's own routes.
A run's folder bound, the picker scans it and the panel draws its switch; a
calculation's root bound, its ladder's *open* picks the run.  The run is the
road's prepared optimization; nothing runs.  A file of the same scan picked
after a switch is the one case the prepared run cannot reach through the
picker (it lists no result file): that test sends the scan's own event again
for another file -- the record a menu pick carries -- and says so.
"""
from __future__ import annotations

import json

from support.node_esm import STATIC, run_node, served, served_page

RUN_PANEL = STATIC / "lib" / "results" / "run-panel.js"

#: The state's words, the page's (§ 3a).
ON = "messages to its channels: on"
OFF = "messages to its channels: off — its events still recorded, sent to none"


def _prepared_run(tmp_path, monkeypatch):
    from support.road import described, prep_groups, road_tree
    tree = road_tree(tmp_path, monkeypatch)
    bundle = described(tree, calculation="optimization")
    prep_groups(bundle, 1)
    return bundle.resolve(), bundle.resolve() / "01_coarse" / "run-0"


def _sidebar(bound) -> str:
    """The projects sidebar, by what the Results tab asks of it: the folder
    it names as bound, and nothing it is told back changing that."""
    return f"""
globalThis.__bound = {json.dumps(str(bound))};
molbuilder.projects = Object.assign(molbuilder.projects || {{}}, {{
  getCurrentDir: () => __bound, getCurrentFile: () => "",
  onChange: () => () => {{}}, onCommit: () => {{}},
  setShared: () => ({{ ok: true }}), relativeToProjects: (p) => p,
  showPreview: () => {{}}, exportBar: () => Promise.resolve(null),
}});
"""


#: The panel's line, read as a person reads it, and the page left to settle
#: after an act -- every request it sent answered.
_READ = """
    const shownNow = () => {
        const p = document.querySelector("#results-run-panel .rp-messages");
        if (!p) return null;
        return { words: p.querySelector(".rp-part").textContent,
                 button: p.querySelector(".rp-switch").textContent,
                 said: p.querySelector(".rp-said").textContent };
    };
    const settle = async () => {
        for (let i = 0; i < 6; i++) {
            await __quiet();
            await new Promise((r) => setTimeout(r, 40));
        }
    };
    const click = async () => {
        document.querySelector("#results-run-panel .rp-switch")?.click();
        await settle();
    };
"""


def _on_the_page(app_at, bound, snippet):
    page, classic = served_page(app_at, "/results")
    viewer = [c for c in classic if c.name == "viewer.js"]
    rest = [c for c in classic if c.name != "viewer.js"]
    return run_node([*rest], f"""
        await import({json.dumps((STATIC / "lib" / "server.js").as_uri())});
        await import({json.dumps(RUN_PANEL.as_uri())});
        await import({json.dumps(viewer[0].as_uri())});
        {_READ}
        await settle();
        {snippet}
    """, globals_js=served(app_at) + _sidebar(bound), dom=page,
        static_root=STATIC, storage=True, timeout=60)


def test_the_run_panel_switches_the_bound_runs_messages(
        app_at, tmp_path, monkeypatch):
    """A run's folder bound: the panel says its messages go to its channels,
    *Switch off*; clicked, the run's `notify-off` is set and the panel says
    so, *Switch on*, focus on it; the tab come back, the folder read again,
    it still says so; the file taken away from outside (`jobs notify on`,
    `rm`), the next return says *on*.  THE SILENT FAILURE: messages the
    person cannot stop from the page that shows the run."""
    _root, run = _prepared_run(tmp_path, monkeypatch)
    got = _on_the_page(app_at, run, """
        const before = shownNow();
        await click();
        const after = shownNow();
        const focused = document.activeElement
            && document.activeElement.classList.contains("rp-switch");
        document.dispatchEvent(new Event("visibilitychange"));
        await settle();
        const back = shownNow();
        (await import("node:fs")).rmSync(__bound + "/notify-off",
                                         { force: true });
        document.dispatchEvent(new Event("visibilitychange"));
        await settle();
        console.log(JSON.stringify({ before, after, focused, back,
                                     taken: shownNow() }));
    """)
    assert got["before"] == {"words": ON, "button": "Switch off", "said": ""}, got
    assert got["after"] == {"words": OFF, "button": "Switch on", "said": ""}, got
    assert got["focused"] is True, got
    assert got["back"] == got["after"], got
    assert got["taken"] == got["before"], got


def test_a_run_picked_off_its_ladder_is_the_run_switched(
        app_at, tmp_path, monkeypatch):
    """The calculation's root bound, a run picked off its ladder with its
    *open* (`web/results.md` § 2.4): the panel shows that run's switch, and
    it is sent for that run's folder -- never the root, which lies in no
    run."""
    root, run = _prepared_run(tmp_path, monkeypatch)
    got = _on_the_page(app_at, root, """
        const atRoot = shownNow();
        [...document.querySelectorAll("#results-ladder button.results-ladder-open")]
            .find((b) => b.textContent === "open")?.click();
        await settle();
        const picked = shownNow();
        await click();
        console.log(JSON.stringify({ atRoot, picked, after: shownNow() }));
    """)
    assert got["atRoot"] is None, got
    assert got["picked"] == {"words": ON, "button": "Switch off", "said": ""}, got
    assert (run / "notify-off").exists(), got
    assert got["after"] == {"words": OFF, "button": "Switch on", "said": ""}, got


def test_a_file_of_the_same_scan_picked_after_a_switch_keeps_it(
        app_at, tmp_path, monkeypatch):
    """After a switch, another file of the same scan picked in the menu: the
    picker sends the scan's record again (`file-picker.js`, a menu pick
    announces, it does not re-scan) -- here the scan's own event, sent again
    for another file --
    and the panel keeps the state its switch drew (§ 3a)."""
    _root, run = _prepared_run(tmp_path, monkeypatch)
    got = _on_the_page(app_at, run, """
        const C = molbuilder.constants;
        let scan = null;
        document.addEventListener(C.EVENT_FILE_SELECTED,
                                  (e) => { scan = e.detail; }, { once: true });
        document.dispatchEvent(new Event("visibilitychange"));
        await settle();
        await click();
        const after = shownNow();
        document.dispatchEvent(new CustomEvent(C.EVENT_FILE_SELECTED,
            { detail: { ...scan, file: "another" } }));
        console.log(JSON.stringify({ after, picked: shownNow(),
                                     scanned: !!scan }));
    """)
    assert got["scanned"] is True, got
    assert got["after"] == {"words": OFF, "button": "Switch on", "said": ""}, got
    assert got["picked"] == got["after"], got
    assert (run / "notify-off").exists(), got
