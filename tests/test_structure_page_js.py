"""The Molbuilder page's own module -- ``modify/structure/page.js``, the gate
every Sources panel routes Load / Generate calls through, and the page's own
note of where the structure came from and went (`tabs.md` § 2, § 6).  Its
load-bearing job is the load gate:

  * empty canvas → install directly
  * something open → the incoming structure is appended to it, no modal

RUN ON MOLVIEW'S PAGE AS A NODE TEST PLAYS IT (`support.molview_page`): the
real model, the app's own routes answering, the structures saved as the road
saves them (`support.road.saved_by_name`) and handed to the gate as the
page's panels hand them -- the load route's answer for a project file (the
Load button, `selection-bootstrap.js`), the build route's for a SMILES
(`panel-deps.js`).  The page is handed its viewer as its bootstrap hands it
(`useViewer`); a row that follows the page's note across a reload, or the
viewer's timeline, has the page's workspace in one browser tab.  The one
confirm (`warningModal`) is answered as a person answers it -- the verdict a
test's; the save-where question too, for the door the page hands its viewer
(the real `projects/molview-doors.js`).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from support import molview_page
from support.road import H2, WATER, saved_by_name

ROOT = Path(__file__).resolve().parents[1]
PAGE_JS = ROOT / "molbuilder/web/static/modify/structure/page.js"
DOORS = ROOT / "molbuilder/web/static/lib/projects/molview-doors.js"


@pytest.fixture(scope="module")
def pairs(isolated_projects_root_module):
    """The structures the tests open, by name: the road's H2 and its water,
    each saved as the road saves one (`support.road.saved_by_name`)."""
    return saved_by_name(isolated_projects_root_module,
                         {"H2": H2, "water": WATER})


#: This file's own page script, after MolView's page (`support.
#: molview_page`).
PAGE = """
/* THE PAGE'S OWN MODULE, as its classic script hands its api to
 * `module.exports`: each one loaded is the page opened afresh. */
const { createRequire } = await import("node:module");
const _require = createRequire(PAGE_JS);
function freshPage() {
    delete _require.cache[_require.resolve(PAGE_JS)];
    return _require(PAGE_JS);
}

/* THE VIEWER THE PAGE MOUNTED, handed over as its bootstrap hands it
 * (`selection-bootstrap.js`: `page.useViewer`) -- with the page's workspace,
 * under the Molbuilder tab's tag, where the page has one. */
function viewerOf(page) {
    const m = createModel(typeof ws === "undefined" ? {}
                          : { workspace: ws, owner: "modify" });
    page.useViewer({ ok: true, data: m });
    return m;
}

/* THE ONE CONFIRM (`warningModal`), a person's click its answer: VERDICT;
 * each question it was asked kept in `asked`. */
const asked = [];
molbuilder.warningModal = {
    confirm: async (q) => { asked.push(q && q.title); return VERDICT; },
    confirmDiscardUnsaved: async () => { asked.push("discard"); return VERDICT; },
};

/* A STRUCTURE AS A PANEL HANDS ONE TO THE GATE: the server's answer -- the
 * load route's for a project file (the Load button), the build route's for
 * a SMILES (`panel-deps.js`). */
async function read(name) {
    const a = await ask("/api/build/load", { method: "POST",
        body: { path: PAIRS[name], restore: true } });
    if (!a.ok) throw new Error("load " + name + ": " + a.error);
    return { structure: a.body.structure };
}
async function built(smiles) {
    const a = await ask("/api/build/molecule", { method: "POST",
        body: { kind: "smiles", input: smiles } });
    if (!a.ok) throw new Error("build " + smiles + ": " + a.error);
    return { structure: a.body.structure };
}

/* A PERSON'S EDIT: a label written on the first atom. */
function edited(m) {
    m.pickAtom(0);
    m.selection.writeLabel("L-electrode");
}
"""


def _run(app_at, pairs, snippet: str, *, workspace: bool = False,
         globals_js: str = "", **given):
    """The test's script on MolView's page (`support.molview_page`), the
    person's verdict ``VERDICT`` (Cancel unless given); ``workspace`` -- the
    page's workspace in one browser tab; ``given`` -- values worked out here,
    as constants of the same names."""
    given = {"PAGE_JS": str(PAGE_JS), "VERDICT": False, **given}
    return molview_page.run(app_at, pairs, PAGE + snippet,
                            workspace=workspace, globals_js=globals_js,
                            given=given)


# ----- loadIntoCanvas gate --------------------------------------- #


class TestLoadGateEmptyCanvas:

    def test_empty_canvas_sets_directly_no_modal(self, app_at, pairs):
        out = _run(app_at, pairs, '''
            const page = freshPage();
            const m = viewerOf(page);
            const ethanol = await built("CCO");
            __calls.length = 0;
            const r = await page.loadIntoCanvas(ethanol,
                { kind: "smiles", generator_input: { smiles: "CCO" } });
            console.log(JSON.stringify({
                envelope: r,
                sent:     __calls.map((c) => ({ url: c.url, body: c.body })),
                handed:   ethanol.structure,
                asked:    asked,
            }));
        ''')
        # The gate says how many atoms it put on the canvas (tabs.md § 2):
        # the whole of what it was handed, the canvas having held none.
        assert out["envelope"] == {"ok": True,
                                   "added": len(out["handed"]["elements"])}
        # Routed through the ONE atomic load door, carrying the envelope
        # itself.  The gate forwards what it was handed and adds nothing:
        # a document written in the browser is what web-api.md § 1 forbids.
        loads = [c for c in out["sent"] if c["url"].endswith("/api/build/load")]
        assert len(loads) == 1
        assert loads[0]["body"] == {"structure": out["handed"]}
        assert "text" not in loads[0]["body"]
        # Modal NOT consulted — the empty canvas gate didn't ask.
        assert out["asked"] == []
        # AND NOT APPENDED INTO (2026-09-07).  A load into a canvas that holds
        # something adds to it; with NOTHING open there is nothing to add to,
        # and an install is also what anchors the timeline at point 0 -- which
        # an appended-into canvas would have no floor to retract to.
        assert not [c for c in out["sent"]
                    if c["url"].endswith("/api/modify/append")], (
            "an empty canvas was appended into rather than installed")


class TestLoadGateNonEmptyCanvas:
    """SOMETHING OPEN -> the incoming structure is ADDED to it.

    *"the load from project or other generators should by default ADD their
    results into the molview structure instead of clear the existing one"*
    (user, 2026-09-07).

    Nothing is discarded, so there is nothing to confirm and no cancel to
    make -- the modal is not consulted in either case below.  Replacing rather than adding is a separate
    gesture: Clear structure, then load.
    """

    def test_a_loaded_canvas_is_appended_to(self, app_at, pairs):
        out = _run(app_at, pairs, '''
            const page = freshPage();
            const m = viewerOf(page);
            await page.loadIntoCanvas(await read("H2"), { file: PAIRS.H2 });
            const held = m.getStructure().elements.slice();
            const nitrogen = await built("N#N");
            __calls.length = 0;
            const r = await page.loadIntoCanvas(nitrogen,
                { kind: "smiles", generator_input: { smiles: "N#N" } });
            console.log(JSON.stringify({
                envelope: r,
                asked:    asked,
                sent:     __calls.map((c) => ({ url: c.url, body: c.body })),
                handed:   nitrogen.structure,
                held:     held,
                elements: m.getStructure().elements,
            }));
        ''')
        # The atoms it ADDED, not the canvas's whole count (tabs.md § 2).
        assert out["envelope"] == {"ok": True,
                                   "added": len(out["handed"]["elements"])}
        assert out["asked"] == [], (
            "the discard confirm was asked for a load that discards nothing")
        urls = [c["url"] for c in out["sent"]]
        assert not [u for u in urls if u.endswith("/api/build/load")], (
            f"a loaded canvas was replaced instead of added to: {urls}")
        append, = [c for c in out["sent"]
                   if c["url"].endswith("/api/modify/append")]
        assert append["body"]["addition"] == out["handed"]
        assert out["elements"] == out["held"] + out["handed"]["elements"], (
            f"the two structures did not both survive: {out['elements']}")

    def test_a_dirty_canvas_is_appended_to_without_asking(self, app_at, pairs):
        """Unsaved work is not a reason to ask: an append does not
        overwrite it.  It also cannot be lost -- every edit records a timeline
        point (§ 11.2, 2026-09-07), so there is nothing sitting off the
        sequence for a dialog to protect.
        """
        out = _run(app_at, pairs, '''
            const page = freshPage();
            const m = viewerOf(page);
            await page.restorePanelNote();
            await page.loadIntoCanvas(await read("H2"), { file: PAIRS.H2 });
            edited(m);
            await __quiet();
            const dirty = page.getCanvasSnapshot().isDirty;
            const held = m.getStructure().elements.slice();
            const water = await read("water");
            const r = await page.loadIntoCanvas(water, { file: PAIRS.water });
            console.log(JSON.stringify({
                envelope: r,
                dirty:    dirty,
                asked:    asked,
                elements: m.getStructure().elements,
                expected: held.concat(water.structure.elements),
            }));
        ''', workspace=True)
        assert out["dirty"] is True, "the canvas held no unsaved work"
        assert out["envelope"] == {"ok": True, "added": 3}, (
            "the gate did not say the water's three atoms it added")
        assert out["asked"] == [], (
            "a dirty canvas still triggered the discard confirm, which would "
            "let a Cancel refuse a load that discards nothing")
        assert out["elements"] == out["expected"]

    def test_a_canvas_cleared_by_the_person_answers_the_atoms_it_put_there(
            self, app_at, pairs):
        """The Load's question answered *Clear current view* installs the file
        over what was open, and the gate says the atoms it put on the canvas
        -- the file's, none of the cleared structure's (tabs.md § 2) -- so the
        Load's line reads *Loaded water.xyz -- 3 atoms*, not the difference
        between the two structures."""
        out = _run(app_at, pairs, '''
            const page = freshPage();
            const m = viewerOf(page);
            await page.loadIntoCanvas(await read("H2"), { file: PAIRS.H2 });
            const water = await read("water");
            const r = await page.loadIntoCanvas(water, { file: PAIRS.water },
                                                { replace: true });
            console.log(JSON.stringify({
                envelope: r,
                elements: m.getStructure().elements,
            }));
        ''')
        assert out["elements"] == ["O", "H", "H"], out
        assert out["envelope"] == {"ok": True, "added": 3}, (
            "the gate did not say the three atoms it put on the cleared "
            "canvas")


# ----- modifier helpers ------------------------------------------ #


class TestModifierHelpers:

    def test_where_it_was_saved_is_the_pages_own_note(self, app_at, pairs):
        """The page chose the destination, so the page remembers it.

        The viewer tracks contents, not files (molview.md § 6.7): it was never
        told where anything was written.
        """
        saved = str(Path(pairs["H2"]).with_name("saved.xyz"))
        out = _run(app_at, pairs, '''
            const page = freshPage();
            const m = viewerOf(page);
            await page.loadIntoCanvas(await read("H2"), { file: PAIRS.H2 });
            await __quiet();
            let told = 0;
            m.subscribe(() => { told += 1; });
            __calls.length = 0;
            page.markSavedTo(SAVED);
            await __quiet();
            console.log(JSON.stringify({
                lastSavedTo: page.getCanvasSnapshot().lastSaveTo,
                touched:     __calls.map((c) => c.url),
                told:        told,
            }));
        ''', SAVED=saved)
        assert out["lastSavedTo"] == saved
        assert (out["touched"], out["told"]) == ([], 0), (
            "recording where the page saved must not write to the viewer"
        )


class TestALoadRetiresTheSaveTarget:
    """`lastSaveTo` means "where the thing on the canvas was written".

    After a load, the thing on the canvas is something else -- so the note
    is about a structure that is no longer there.  Left standing, the Save
    readout names the PREVIOUS structure's file: ethanol built over a
    restored BDT-Au junction, and the panel saying "Target:
    BDT-Au-junction.xyz" (browser walk, 2026-08-24).

    `_saveDataset` does confirm an overwrite, so this misled rather than
    silently destroyed -- but a confirmation you answer while reading the
    wrong filename is not much of a guard.
    """

    def test_loading_a_file_clears_where_the_last_one_was_saved(
            self, app_at, pairs):
        saved = str(Path(pairs["H2"]).with_name("saved.xyz"))
        out = _run(app_at, pairs, '''
            const page = freshPage();
            viewerOf(page);
            await page.loadIntoCanvas(await read("H2"), { file: PAIRS.H2 });
            page.markSavedTo(SAVED);
            const before = page.getCanvasSnapshot().lastSaveTo;
            page.markLoadedFrom(PAIRS.water);
            console.log(JSON.stringify({
                before: before,
                after:  page.getCanvasSnapshot().lastSaveTo,
                loaded: page.getCanvasSnapshot().loadedFrom,
            }));
        ''', SAVED=saved)
        assert out["before"] == saved
        assert out["after"] is None, (
            "a load must retire the previous structure's save target")
        assert out["loaded"] == pairs["water"]

    def test_a_generator_build_clears_it_too(self, app_at, pairs):
        """A SMILES / DNA / peptide build passes no filename, so the page
        records `null` -- and must equally stop claiming the old target."""
        saved = str(Path(pairs["H2"]).with_name("saved.xyz"))
        out = _run(app_at, pairs, '''
            const page = freshPage();
            viewerOf(page);
            await page.loadIntoCanvas(await read("H2"), { file: PAIRS.H2 });
            page.markSavedTo(SAVED);
            page.markLoadedFrom(undefined);
            console.log(JSON.stringify({
                after:  page.getCanvasSnapshot().lastSaveTo,
                loaded: page.getCanvasSnapshot().loadedFrom,
            }));
        ''', SAVED=saved)
        assert out["after"] is None
        assert out["loaded"] is None


# ----- snapshot -------------------------------------------------- #


class TestSnapshot:

    def test_getCanvasSnapshot_returns_full_state(self, app_at, pairs):
        out = _run(app_at, pairs, '''
            const page = freshPage();
            const m = viewerOf(page);
            await page.loadIntoCanvas(await read("water"), { file: PAIRS.water });
            console.log(JSON.stringify({ snapshot: page.getCanvasSnapshot(),
                                         held: m.getStructure() }));
        ''')
        snap = out["snapshot"]
        assert snap["isEmpty"] is False
        # Loaded from its file and not edited since: the page's own note
        # (tabs.md § 6), never the viewer's timeline flag.
        assert snap["isDirty"] is False
        assert snap["structure"] == out["held"]
        assert snap["structure"]["elements"] == WATER["elements"]
        # No `source`: the viewer tracks contents, not where they came from
        # (molview.md § 6.7), so the snapshot cannot carry one.
        assert "source" not in snap
        assert snap["lastSaveTo"] is None


#: EDITED SINCE WRITTEN, the page's own note (tabs.md § 6, 2.68.2), through
#: the page's API with the viewer it follows -- one row per road, each step a
#: call, a person's act or the viewer's own, then what the snapshot says.
#: Each road starts on a page whose note was read back, H2 loaded from its
#: file through the gate.  The viewer's timeline flag clears at every edit
#: (each edit lays down its own point), so it never answered "Unsaved --
#: Target".
#:
#: The steps: ``save`` -- what the view holds written to H2's file
#: (`markSavedTo`, the payload the door sent); ``save-before`` -- the payload
#: taken before the last edit; ``edit`` -- a person's label; ``Save state``
#: / ``Retract`` -- the viewer's timeline (`save(1)`, `load(-1)`); ``load a
#: file`` / ``build`` -- the water's file, a SMILES build, installed over the
#: view; ``reload`` -- the page opened afresh in the same tab: the viewer's
#: own restore (`load(0)`), then the note read back.
_NOTE_ROWS = [
    ("an edit after a save reads unsaved",
     "save; edit", True),
    ("...and the next save clears it",
     "save; edit; save", False),
    ("the viewer's own restore, before the note is read back, is no edit",
     "reload; reload", False),
    ("a file loaded over the view is what the file holds",
     "edit; load a file", False),
    ("a generator's build is held by no file",
     "build", True),
    ("a timeline save changes nothing and is no edit",
     "save; Save state", False),
    ("a Retract back to the written structure reads saved",
     "save; edit; Retract", False),
    ("an edit landing while the save's dialog is open stays unsaved",
     "edit; save-before", True),
]


@pytest.mark.parametrize("road, steps, edited", _NOTE_ROWS,
                         ids=[r[0] for r in _NOTE_ROWS])
def test_the_page_knows_whether_the_view_was_edited_since_written(
        app_at, pairs, road, steps, edited):
    """MUTATION THIS MUST FAIL AGAINST: the snapshot reading the viewer's
    timeline flag again (each edit clears it); the note not marked by the
    page's own listener; a save or a load not clearing it."""
    out = _run(app_at, pairs, '''
        let page = freshPage();
        let m = viewerOf(page);
        await page.restorePanelNote();
        await page.loadIntoCanvas(await read("H2"), { file: PAIRS.H2 });
        await __quiet();
        const before = m.exportFile().structure;
        for (const s of STEPS.split("; ")) {
            if (s === "edit") edited(m);
            else if (s === "Save state") await m.save(1);
            else if (s === "Retract") await m.load(-1);
            else if (s === "save") page.markSavedTo(PAIRS.H2, m.exportFile().structure);
            // the payload captured BEFORE the last edit landed
            else if (s === "save-before") page.markSavedTo(PAIRS.H2, before);
            else if (s === "load a file") {
                await page.loadIntoCanvas(await read("water"),
                    { file: PAIRS.water }, { replace: true });
            } else if (s === "build") {
                await page.loadIntoCanvas(await built("CCO"),
                    { kind: "smiles", generator_input: { smiles: "CCO" } },
                    { replace: true });
            } else if (s === "reload") {
                page = freshPage();
                m = viewerOf(page);
                await m.load(0);
                await page.restorePanelNote();
            } else throw new Error("no step " + s);
            await __quiet();
        }
        console.log(JSON.stringify({
            isDirty: page.getCanvasSnapshot().isDirty }));
    ''', workspace=True, STEPS=steps)
    assert out["isDirty"] is edited, (road, out)


def test_the_note_survives_a_reload_through_what_was_stored(app_at, pairs):
    """What the page wrote is what it reads back: a save, an edit, then a
    fresh page over the same workspace says Unsaved with its target -- the
    round trip through the workspace, which returns what was stored
    (tabs.md § 6) -- and the readout painted before the note is read back
    hears it, else it says "Not saved yet" over a structure saved before the
    reload.

    MUTATIONS THIS MUST FAIL AGAINST: the note persisted without its edited
    fact; `restorePanelNote` setting the note without telling the page's own
    channel."""
    out = _run(app_at, pairs, '''
        const page = freshPage();
        const m = viewerOf(page);
        await page.restorePanelNote();
        await page.loadIntoCanvas(await read("H2"), { file: PAIRS.H2 });
        page.markSavedTo(PAIRS.H2, m.exportFile().structure);
        edited(m);
        await __quiet();
        // the page opened afresh in the same tab: the viewer restores what
        // it held, then the page reads its note back
        const again = freshPage();
        const shown = viewerOf(again);
        const heard = [];
        again.onPanelChange((note) => heard.push(note));
        await shown.load(0);
        await again.restorePanelNote();
        const s = again.getCanvasSnapshot();
        console.log(JSON.stringify({ isDirty: s.isDirty,
                                     lastSaveTo: s.lastSaveTo,
                                     heard: heard }));
    ''', workspace=True)
    assert (out["isDirty"], out["lastSaveTo"]) == (True, pairs["H2"]), out
    assert [(n.get("lastSavedTo"), n.get("edited")) for n in out["heard"]] \
        == [(pairs["H2"], True)], out


#: What node cannot run, put on the page before its modules: the page
#: header the server rendered (``HEADER``, its data -- the pairing rule the
#: projects door reads, `projects/state.js`); a browser download, each one
#: kept in ``__downloads``; and the save-where question answered as a person
#: answers it (`molview_page.SAVE_WHERE_ANSWERED`) -- the folder ``FOLDER``
#: picked, the name it offers taken.
DOOR_PAGE = r"""
globalThis.__downloads = [];
globalThis.document = {
    querySelector: (sel) => (sel === ".app-header" ? { dataset: HEADER } : null),
    createElement: () => ({ click() { __downloads.push(this.download); },
                            remove() {} }),
    body: { appendChild() {} },
};
""" + molview_page.SAVE_WHERE_ANSWERED


def test_the_viewers_own_export_to_the_project_is_a_save(app_at, pairs):
    """The door the page hands its viewer records a structure written to the
    project, as Save to project does; an image, or a download, records
    nothing (tabs.md § 6, one door out).  Each leaves as the viewer's Export
    menu sends it, through the real door (`molview-doors.js`): the picture
    through ``saveBinary``, the structure through ``save``.

    MUTATION THIS MUST FAIL AGAINST: the viewer handed the bare door."""
    folder = str(Path(pairs["H2"]).parent.parent)
    out = _run(app_at, pairs, '''
        globalThis.FOLDER = FOLDER;
        const { molviewFiles } = await import(DOORS);
        const page = freshPage();
        const m = viewerOf(page);
        await page.restorePanelNote();
        await page.loadIntoCanvas(await read("H2"), { file: PAIRS.H2 });
        edited(m);
        await __quiet();
        const door = page.savingThrough(molviewFiles);
        const stem = m.exportFile().name;
        // a picture of the view, as the drawing hands one over
        const picture = new Blob([new Uint8Array([137, 80, 78, 71])],
                                 { type: "image/png" });
        const image = await door.saveBinary("project", stem + ".png", picture);
        const afterImage = page.getCanvasSnapshot();
        const download = await door.save("download", stem, m.exportFile());
        const afterDownload = page.getCanvasSnapshot();
        const saved = await door.save("project", stem, m.exportFile());
        const afterSave = page.getCanvasSnapshot();
        console.log(JSON.stringify({
            went: [image.ok, download.ok, saved.ok, saved.path],
            image: [afterImage.isDirty, afterImage.lastSaveTo],
            download: [afterDownload.isDirty, afterDownload.lastSaveTo],
            save: [afterSave.isDirty, afterSave.lastSaveTo] }));
    ''', workspace=True, globals_js=DOOR_PAGE, FOLDER=folder,
        DOORS=DOORS.as_uri(), HEADER=molview_page.header(app_at))
    path = str(Path(folder) / (Path(pairs["H2"]).stem + ".xyz"))
    assert out.pop("went") == [True, True, True, path], out
    assert out == {"image": [True, None], "download": [True, None],
                   "save": [False, path]}, out
