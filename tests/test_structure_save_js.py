"""The Save panel — `modify/structure/save.js`.

**It is a panel, not a save.**  `tabs.md` § 6: the writing is
`projects.molviewFiles.save("project", stem, viewer.exportFile())` — the one
door, which asks *where*, posts `/api/structure/save`, runs the overwrite
confirmation and refreshes the sidebar.  What this file owns is the readout,
the button's enabled state, and recording where the bytes went.

The door's own behaviour is `test_molview_files_door_js.py`; the server's 409
overwrite contract is `test_structure_save_endpoint.py`; the menu-to-door handoff is
`test_molview_mount.py`.  Those are where the rules live, so a copy here would
be a second statement of them free to drift.

What this file pins is what nothing else can say: that the PANEL delegates, and
that it tells the page where the bytes went.

RUN ON MOLVIEW'S PAGE AS A NODE TEST PLAYS IT (`support.molview_page`): the
real model; the Molbuilder page's own module (`page.js`), handed the viewer as
the page's bootstrap hands it, the structure loaded through its gate from its
file as the Load button loads one -- each saved as the road saves one
(`support.road.saved_by_name`), or a PDB a person brought in; the real MolView
files door (`projects/molview-doors.js`) under the projects door
(`projects/state.js`), the app's own routes answering.  The save-where
question and the one confirm are answered as a person answers them.  What node
cannot run is put on the page: the page header the server rendered, and the
panel's three elements.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from support import molview_page
from support.node_esm import LIB, STATIC
from support.road import (H2, WATER, saved_by_name,
                          water_with_an_assigned_origin)

SAVE_JS = STATIC / "modify/structure/save.js"
PAGE_JS = STATIC / "modify/structure/page.js"
STATE = LIB / "projects" / "state.js"
DOORS = LIB / "projects" / "molview-doors.js"
FINDINGS = LIB / "validation-findings.js"

#: A PDB a person brings in from another program (`tests/data`, conftest's
#: ``data_dir``): molbuilder reads a `.pdb` and never writes one
#: (`model/structure.md` § 2.4).
_A_PDB = "multi_chain_well_formed.pdb"


@pytest.fixture(scope="module")
def pairs(isolated_projects_root_module, data_dir):
    """The structures the tests load, by name: the road's water and H2, and
    water whose box corner the Cell page's own op set at the origin, its
    atoms around it (`support.road.water_with_an_assigned_origin`) -- each
    saved as the road saves one (`support.road.saved_by_name`); and
    :data:`_A_PDB`, which states no box, as a person puts it in the
    project."""
    root = isolated_projects_root_module
    pairs = saved_by_name(root, {
        "water": WATER, "H2": H2,
        "water, its origin assigned":
            water_with_an_assigned_origin([0.0, 0.0, 0.0])[1]})
    pdb = Path(pairs["water"]).with_name(_A_PDB)
    shutil.copy(data_dir / _A_PDB, pdb)
    pairs[_A_PDB] = str(pdb)
    return pairs


#: What node cannot run, put on the page before its modules: the page
#: header the server rendered (``HEADER``, its data); and the save-where
#: question answered as a person answers it
#: (`molview_page.SAVE_WHERE_ANSWERED`), the folder ``FOLDER`` picked.
BEFORE = r"""
globalThis.document = {
    querySelector: (sel) => (sel === ".app-header" ? { dataset: HEADER } : null),
};
""" + molview_page.SAVE_WHERE_ANSWERED

#: This file's own page script, after MolView's page (`support.
#: molview_page`).
PAGE = """
globalThis.FOLDER = FOLDER;

/* THE PAGE'S CLASSIC SCRIPTS, as each hands its api to `module.exports`:
 * each one loaded is the page opened afresh. */
const { createRequire } = await import("node:module");
const _require = createRequire(SAVE_JS);
function fresh(file) {
    delete _require.cache[_require.resolve(file)];
    return _require(file);
}

/* THE PROJECTS DOOR AND THE MOLVIEW FILES DOOR, published as the sidebar
 * publishes them (`projects-sidebar.js`). */
const { projects } = await import(STATE);
const { molviewFiles } = await import(DOORS);
projects.molviewFiles = molviewFiles;
molbuilder.projects = projects;

/* THE ONE CONFIRM (`warningModal`), a person's click its answer. */
molbuilder.warningModal = {
    confirm: async () => VERDICT,
    confirmDiscardUnsaved: async () => VERDICT,
};

/* A project file as the Load button reads it: the load route's answer. */
async function read(name) {
    const a = await ask("/api/build/load", { method: "POST",
        body: { path: PAIRS[name], restore: true } });
    if (!a.ok) throw new Error("load " + name + ": " + a.error);
    return { structure: a.body.structure };
}

/* A viewer as the page mounts it -- with the page's workspace, under the
 * Molbuilder tab's tag, where the page has one. */
function mounted() {
    const m = createModel(typeof ws === "undefined" ? {}
                          : { workspace: ws, owner: "modify" });
    return { ok: true, data: m };
}

/* THE PAGE (`page.js`), handed the viewer as its bootstrap hands it, its
 * note read back, and `name` loaded through its gate from its file as the
 * Load button loads one. */
async function pageHolding(name) {
    const page = fresh(PAGE_JS);
    const viewer = mounted();
    page.useViewer(viewer);
    await page.restorePanelNote();
    await page.loadIntoCanvas(await read(name), { file: PAIRS[name] });
    return { page, viewer, m: viewer.data };
}

/* The panel, the page and the projects door registered where the page
 * registers them (`window.molbuilder`), and the viewer handed over. */
function panelOn(page, viewer) {
    globalThis.molbuilder = globalThis.molbuilder || {};
    globalThis.molbuilder.projects = projects;
    globalThis.molbuilder.structurePage = page;
    const mod = fresh(SAVE_JS);
    if (viewer) mod.useViewer(viewer);
    return mod;
}

/* A PERSON'S EDIT: a label written on the first atom. */
function edited(m) {
    m.pickAtom(0);
    m.selection.writeLabel("L-electrode");
}
"""


def _run(app_at, pairs, snippet: str, *, workspace: bool = False, **given):
    """The test's script on MolView's page (`support.molview_page`), the
    save-where question's folder the project's own (``FOLDER``) and the one
    confirm's verdict Cancel unless given; ``workspace`` -- the page's
    workspace in one browser tab; ``given`` -- values worked out here, as
    constants of the same names."""
    project = Path(pairs["water"]).parent.parent
    given = {"SAVE_JS": str(SAVE_JS), "PAGE_JS": str(PAGE_JS),
             "STATE": STATE.as_uri(), "DOORS": DOORS.as_uri(),
             "FOLDER": str(project), "VERDICT": False,
             "HEADER": molview_page.header(app_at), **given}
    return molview_page.run(app_at, pairs, PAGE + snippet,
                            workspace=workspace, globals_js=BEFORE,
                            given=given)


# --------------------------------------------------------------------- #
#  Saving = delegating                                                  #
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("loaded", ["water", _A_PDB],
                         ids=["an xyz", "a pdb"])
def test_save_hands_the_viewers_export_to_the_project_door(
        app_at, pairs, loaded):
    """One door out (`tabs.md` § 6).  The panel supplies WHAT and a suggested
    stem -- the loaded file's name without its extension, for a save writes
    `<name>.xyz` with its sidecar whatever was loaded (a `.pdb` is read,
    never written: `model/structure.md` § 2.4); the door owns WHERE, the
    overwrite flow and the refresh.  THE SILENT FAILURE (to 2.69.16): a
    `.pdb` loaded was offered as `bdt.pdb`, and saved as `bdt.pdb.xyz`."""
    out = _run(app_at, pairs, """
        const { page, viewer } = await pageHolding(LOADED);
        const mod = panelOn(page, viewer);
        __calls.length = 0;
        const r = await mod.save();
        console.log(JSON.stringify({
            r: r, offered: __offered,
            routes: __calls.map((c) => c.url)
                .filter((u) => u.startsWith("/api/structure/")),
            sent: __calls.filter((c) => c.url === "/api/structure/save")
                .map((c) => !!c.body.structure) }));
    """, LOADED=loaded)
    assert out["r"]["ok"] is True
    assert out["routes"] == ["/api/structure/save"], (
        f"the door did not write to the project, once: {out['routes']}")
    assert out["sent"] == [True], (
        "the door was handed no structure -- the model serialises itself and "
        "the panel passes that through")
    assert out["offered"] == [Path(pairs[loaded]).stem], (
        f"the loaded file's stem should be SUGGESTED as the name: {out}")


def test_the_page_records_the_path_the_door_answered(app_at, pairs):
    """The page records where the door says the bytes went, never the name
    the panel suggested.  The door answers the path the person chose in its
    save-where dialog (`molview-doors.js`, `projects.md` § 3), which may be
    any name, not the suggested stem: recording the suggestion would name a
    file nobody saved.

    The person types another name than the one offered, and the real door
    writes there; what this pins is that the panel takes the door's
    answer."""
    out = _run(app_at, pairs, """
        const { page, viewer } = await pageHolding("water");
        const mod = panelOn(page, viewer);
        globalThis.__typing = () => "water-relaxed";
        const r = await mod.save();
        console.log(JSON.stringify({ answered: r.path,
                                     noted: page.getCanvasSnapshot().lastSaveTo,
                                     target: mod.targetPath() }));
    """)
    chosen = str(Path(pairs["water"]).parent.parent / "water-relaxed.xyz")
    assert out["answered"] == chosen, out
    assert Path(chosen).is_file(), "the door did not write where it answered"
    assert out["noted"] == chosen
    assert out["target"] == chosen


def test_a_cancelled_save_records_nothing(app_at, pairs):
    """Cancelling either half of the door's dialog writes no file, so the
    page must not claim a target it does not have."""
    out = _run(app_at, pairs, """
        const { page, viewer } = await pageHolding("water");
        const mod = panelOn(page, viewer);
        globalThis.__typing = () => null;
        __calls.length = 0;
        const r = await mod.save();
        console.log(JSON.stringify({
            cancelled: !!r.cancelled,
            noted: page.getCanvasSnapshot().lastSaveTo,
            sent: __calls.filter((c) => c.url === "/api/structure/save").length }));
    """)
    assert out["cancelled"] is True
    assert (out["noted"], out["sent"]) == (None, 0)


#: The panel's three elements (node has no DOM), its readout read back.
_PANEL = """
function panelDoc() {
    const el = () => ({ textContent: "", disabled: false,
                        addEventListener() {} });
    const nodes = { "save-to-source-btn": el(),
                    "save-readout": el(), "save-status": el() };
    return { getElementById: (id) => nodes[id] || null, _nodes: nodes };
}
molbuilder.status = { set() {} };
const doc = panelDoc();
"""

#: THE THREE ARRIVALS the readout must follow, each a page script ending
#: with the readout's words:
#:
#: * ``viewerFirst`` -- the viewer first: handed to the page
#:   and the panel as the bootstrap hands it, the panel wired at
#:   DOMContentLoaded, H2 loaded from its file, then a person's edit;
#: * ``panelFirst`` -- the panel wired at DOMContentLoaded before the
#:   bootstrap's `await mount` hands the viewer over -- its first paint asks
#:   the page, which answers nothing yet (`getCanvasSnapshot`, null before
#:   its viewer) -- then H2 loaded from its file, then a person's edit;
#: * ``byTheNote`` -- the page opened afresh after an edit: the viewer's
#:   own restore, then the note read back, the viewer announcing nothing --
#:   the page's own channel alone repaints.
_ARRIVALS = {
    "viewerFirst": """
        const page = fresh(PAGE_JS);
        const mod = panelOn(page, null);
        const viewer = mounted();
        page.useViewer(viewer);
        mod.useViewer(viewer);
        mod.wirePanel({ doc });
        await page.restorePanelNote();
        await page.loadIntoCanvas(await read("H2"), { file: PAIRS.H2 });
        edited(viewer.data);
    """,
    "panelFirst": """
        // the panel wired at DOMContentLoaded BEFORE the bootstrap's
        // `await mount` hands the viewer over; then H2 loaded, then an edit
        const page = fresh(PAGE_JS);
        const mod = panelOn(page, null);
        mod.wirePanel({ doc });
        const viewer = mounted();
        page.useViewer(viewer);
        mod.useViewer(viewer);
        await page.restorePanelNote();
        await page.loadIntoCanvas(await read("H2"), { file: PAIRS.H2 });
        edited(viewer.data);
    """,
    "byTheNote": """
        // the page's first opening: H2 loaded from its file, then edited
        const first = await pageHolding("H2");
        edited(first.m);
        await __quiet();
        // the page opened afresh in the same tab: the viewer mounted and
        // handed over, its own restore started; the panel wired at
        // DOMContentLoaded; the restore, then the note read back
        const page = fresh(PAGE_JS);
        const mod = panelOn(page, null);
        const viewer = mounted();
        const restoring = viewer.data.load(0);
        page.useViewer(viewer);
        mod.useViewer(viewer);
        mod.wirePanel({ doc });
        await restoring;
        await page.restorePanelNote();
    """,
}


@pytest.mark.parametrize("order", list(_ARRIVALS))
def test_the_readout_follows_the_model_whichever_arrives_first(
        app_at, pairs, order):
    """**A race the page does not control, and neither order may lose.**

    `wirePanel` runs from `DOMContentLoaded`; the viewer arrives through
    `useViewer`, after an `await mount(...)` in `selection-bootstrap.js`.
    Either can be second.  When the panel wired first there was no model to
    subscribe to, the `_wired` guard stopped a second attempt, and **the
    readout never moved again** — you could edit the structure and it went
    on saying "Target: x.xyz" with no "Unsaved", for the rest of the session.

    Nothing about that is visible in a reading of either file: each half is
    correct on its own and the defect is in their order.  Pinned in both
    directions because fixing one order and not the other is the shape the
    bug already had -- and on the page's own channel (:data:`_ARRIVALS`)."""
    out = _run(app_at, pairs, _PANEL + _ARRIVALS[order] + """
        await __quiet();
        console.log(JSON.stringify(doc._nodes["save-readout"].textContent));
    """, workspace=True)
    assert "Unsaved" in out, (
        f"with the {order} order the readout did not follow the model after "
        f"an edit: {out!r} -- the panel is wired to nothing")


#: THE STRUCTURE CHECK'S ROWS in a save's answer -- the box's and the
#: geometry's, what `web/molview.md` § 6.8 calls the conditions -- by the
#: ids the documents give them (`science/validation.md` § 4.1 R1).
_CONDITION_IDS = ("cell.", "geometry.")


def _a_save_said(app_at, pairs, which, folder):
    """``which`` loaded on the page, the panel's Save pressed as a person
    presses it, the save-where question answered ``folder``: the line the
    panel's status got last, and the save's answer."""
    out = _run(app_at, pairs, """
        const said = [];
        molbuilder.status = { set: (el, msg, kind) => said.push({ msg, kind }) };
        let click = null;
        const el = () => ({ textContent: "", disabled: false,
            addEventListener: (t, f) => { if (t === "click") click = f; } });
        const nodes = { "save-to-source-btn": el(), "save-readout": el(),
                        "save-status": el() };
        const { page, viewer } = await pageHolding(WHICH);
        const mod = panelOn(page, viewer);
        mod.wirePanel({ doc: { getElementById: (id) => nodes[id] || null } });
        // THE PAGE'S ONE COMPOSER, the real module (what the page's
        // `validation-findings-global.js` publishes).
        molbuilder.validationFindings = await import(FINDINGS);
        __answered.length = 0;
        click();
        await __quiet();
        console.log(JSON.stringify({ last: said[said.length - 1],
                                     answered: __answered }));
    """, WHICH=which, FINDINGS=FINDINGS.as_uri(), FOLDER=folder)
    answer, = out["answered"]           # the one request: the save
    return out["last"], answer


def test_a_save_leaves_the_boxs_conditions_to_the_viewer(app_at, pairs):
    """`tabs.md` § 6 step 4 and § 2: on success the panel's line says what the
    save did and none of the box's conditions, which the viewer draws and
    drops at the edit that ends them.  A pair whose stated origin leaves the
    atoms outside its box: its save answers that condition, a warning
    (`periodicity_gate.validate_periodicity`), and says nothing else of it --
    no title folded, no order put back, no records -- so its line is the
    outcome alone, in no tone.

    THE SILENT FAILURE: through 2.116.0 the line said the box's conditions
    too, beside the viewer's and in their tone -- a line that went on saying
    them after the edit that ended them."""
    which = "water, its origin assigned"
    last, answer = _a_save_said(
        app_at, pairs, which,
        # the project's own topic for a person's files, where nothing of
        # this file's other saves lands
        str(Path(pairs["water"]).parent.parent / "user"))
    assert last == {"msg": f"Saved {Path(pairs[which]).stem}.xyz.",
                    "kind": None}, last
    assert "cell.atoms_outside" in [n["where"] for n in answer["notices"]], (
        f"the save's answer did not carry the box's condition: {answer}")


def test_a_save_says_what_it_did(app_at, pairs, recorded_pair):
    """`tabs.md` § 6 step 4: the panel's line says what the save did after
    *Saved <name>.xyz.* -- here the records the pair carries -- each of the
    answer's notices verbatim but the box's and the geometry's conditions,
    in the tone of the most severe of what it says, an info notice the
    line's own (`science/validation.md` R2a, R4).  The road's H2 carrying
    the record its run leaves, saved in its own project; its box the deck's,
    so its save answers no condition (the other half is
    :func:`test_a_save_leaves_the_boxs_conditions_to_the_viewer`'s).

    THE SILENT FAILURE: through 2.69.8 the line dropped what the server
    said."""
    project = Path(recorded_pair).parent.parent
    last, answer = _a_save_said(app_at, dict(pairs, recorded=recorded_pair),
                                "recorded", str(project / "user"))
    own = [n for n in answer["notices"]
           if not n["where"].startswith(_CONDITION_IDS)]
    assert "structure.records" in [n["where"] for n in own], (
        f"the save of a pair carrying its run's record did not say it: "
        f"{answer}")
    severities = {n["severity"] for n in own}
    tone = ("error" if "error" in severities
            else "warn" if "warn" in severities else None)
    assert last == {"msg": "  ".join(
                        [f"Saved {Path(recorded_pair).stem}.xyz."]
                        + [n["message"] for n in own]),
                    "kind": tone}, (
        f"the line does not say what the save did, and only that: {last} "
        f"for the answer {answer}")
