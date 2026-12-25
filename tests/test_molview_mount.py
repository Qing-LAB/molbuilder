"""Mounting, and the handle — every test derived from ``docs/web/molview.md``,
never from the source it checks (§ 13).

The rows of ``docs/web/molview.md`` § 13.3 guarded here:

    § 4    the module is self-contained
    § 8    mount always resolves
    § 8.2  the floor is the stacked minimum, not the row sum
    § 8.3  the arrow turns, the handle does not
    § 8.5  a control reads a fact from where it lives
    § 9.2  the handle refuses appearance
    § 5.6  a viewer is owned
    § 6.9  a filter the server refuses says why

Level 2 of § 13.2: boundary behaviour, the real mount.  THE SERVER IS THE
APP'S OWN (`support.node_esm.served`, `molview.md` § 13.1): each structure a pair on
disk, written as the road writes one (`support.road`), opened by path through
`/api/build/load` -- its labels, the kinds' labels and its notices the
route's own answer; the workspace a viewer is handed is the real one
(`lib/workspace/dispatcher.js`), in one browser tab on Node's own storage
(`tab_storage`), its writes read on the wire and back through its own door.

TWO STAND-INS STAY, each for what node cannot run (`process/testing.md` § 3b):

  * the drawing library (`support/molview_3dmol_standin.js`): 3Dmol needs
    WebGL.  It records what it is told, so a test counts the work a change
    cost -- in a record of its own (`__drawn`), apart from the wire's
    (`__calls`).
  * a DOM (`support/molview_dom_standin.js`): node has none, and mount builds
    the card in one.  It does no layout -- what a viewer LOOKS like is § 13.2's
    third level, in a real page, and nothing here pretends to check it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from molbuilder.kind_table import labels as kind_labels
from molbuilder.structure import (_HELD_LABELS, FROZEN_FOR_SPECTRUM_LABEL,
                                  FROZEN_LABEL)
from support import molview_page
from support.road import CO2, H2, WATER, saved_by_name
from support.node_esm import LIB

MODULE_DIR = LIB / "molview"
INDEX = MODULE_DIR / "index.js"
SUPPORT = Path(__file__).parent / "support"

#: THE TWO STAND-INS, for what node cannot run (the module's docstring); a
#: viewer is mounted in the DOM one's host (`__makeHost`).
STAND_INS = ((SUPPORT / "molview_3dmol_standin.js").read_text()
             + (SUPPORT / "molview_dom_standin.js").read_text())

#: THE NAMES OFFERED BEFORE ANYONE HAS USED THEM, in their order
#: (`web/molview.md` § 6.6), each read from its owner: the labels a kind reads
#: (the kind table's), MolView's own `interface`, then the held labels (the
#: structure model's).
KIND_LABELS = [name for name, _ in kind_labels()]
OFFERED = KIND_LABELS + ["interface", FROZEN_LABEL, FROZEN_FOR_SPECTRUM_LABEL]


def _reference(metal: str) -> str:
    """The readout's reference line for ``metal`` and its anchor, read from
    the package's measured table through its one reader
    (`modify.contact_distances`, § 11.6)."""
    from molbuilder.modify import contact_distances
    anchor, d = next((a, d) for m, a, d in contact_distances() if m == metal)
    return f"{metal}–{anchor} reference: {d:.2f} Å"


#: A gold atom with a thiol sulfur on it and the carbon beyond -- the
#: metal-anchor pair § 11.6's reference table holds, beside a pair it does
#: not -- at the distances its test reads.
AU_S_C = {"elements": ["Au", "S", "C"],
          "positions": [[0.0, 0.0, 0.0], [0.0, 0.0, 2.412], [0.0, 0.0, 4.0]],
          "cell": [10.0, 10.0, 10.0]}


@pytest.fixture(scope="module")
def pairs(isolated_projects_root_module):
    """The structures the tests open, by name -- the road's own
    (`support.road`), each saved as the road saves one (`structure_saved`)
    and opened by path: its H2 (its first atom held), its water, its CO2;
    H2 carrying the labels a test reads beside its held atom -- the names
    MolView offers and one of the user's own, a label on both atoms, a
    label no list offers; :data:`AU_S_C`; a peptide the one build door
    builds (`builders.build`), its identity columns the builder's own, two
    labels on its first atom; and crowded water whose box was put where it
    does not hold it, by the Cell page's own op (:func:`_crowded_outside`),
    so its load answers a warning about the box beside a warning and a remark
    about the rest."""
    from molbuilder.builders import build
    root = isolated_projects_root_module

    def labelled(spec, **more):
        return dict(spec, regions={**spec.get("regions", {}), **more})
    peptide = build("peptide", "GA").structure.replace(
        regions={"bridge": [0], "frozen_atoms": [0]})
    return saved_by_name(root, {
        "H2": H2, "water": WATER, "CO2": CO2,
        "H2, the offered names": labelled(
            H2, **{"L-electrode": [0], "bridge": [0], "my-notes": [0],
                   "frozen_for_spectrum": [1]}),
        "H2, bridged": labelled(H2, bridge=[0, 1]),
        "H2, a label of its own": labelled(H2, **{"custom-tag": [0]}),
        "peptide, labelled": peptide,
        "Au S C": AU_S_C,
        "water, outside its box": _crowded_outside(),
    })


#: What the mount puts on the page before any of its modules: the stand-ins
#: for what node cannot run, what the page holds then, and the viewer loaded
#: through its one public import -- what loading it put on the page read
#: before the page's own modules load.
BEFORE = STAND_INS + f"""
globalThis.__pageHeld = Object.keys(globalThis.molbuilder);
const MV = await import({json.dumps(INDEX.resolve().as_uri())});
globalThis.__viewerPublished = Object.keys(globalThis.molbuilder)
    .filter((k) => !globalThis.__pageHeld.includes(k));
"""


def _crowded_outside():
    """Water with one hydrogen pressed 0.3 Å against its oxygen, its box put
    where it does not hold it -- the corner set at the origin by the Cell
    page's own op (`support.road.water_with_an_assigned_origin`): a load
    answers a warning about the box, a warning about the atoms, and a remark
    (§ 6.8)."""
    from support.road import water_with_an_assigned_origin
    return water_with_an_assigned_origin(
        [0.0, 0.0, 0.0],
        positions=[[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [-0.757, 0.586, 0.0]])[1]


#: This file's own page script, after MolView's page (`support.
#: molview_page`, its workspace on): a viewer mounted as a page mounts it,
#: and its drawing waited for.
MOUNT = """
/* The drawing lands a TURN after the model does.
 *
 * `installMolecule` resolves when the MODEL has the structure; the rebuild that
 * puts it on screen yields a turn first, deliberately -- that turn is what lets
 * the busy cover be painted and lets it catch the input a freeze queues up
 * (molview.md § 10.9). So a test that reads the drawing's call log straight
 * after the await reads it too early, and these two did.
 *
 * Waits for the CONDITION rather than a fixed delay: a sleep long enough to be
 * safe is long enough to be slow, and one that is neither is a flake. */
async function waitForDrawing(check, why) {
    for (let i = 0; i < 200; i++) {
        if (check()) return true;
        await new Promise((r) => setTimeout(r, 5));
    }
    throw new Error("the drawing never received it: " + why);
}

async function mounted(opts) {
    const host = globalThis.__makeHost(opts && opts.width, opts && opts.minWidth);
    const viewer = await mount(host, ws,
        Object.assign({ owner: "test" }, (opts && opts.mount) || {}));
    return { host, viewer };
}

/* THE PANEL, DRIVEN AS A PERSON DRIVES IT -- the selection's writes a tab
 * cannot reach through the handle (§ 9.2a): the editor chosen by its label,
 * a name assigned to what is selected, the bulk buttons, a filter row added.
 * Atoms are picked through `pickAtom`, the one door a click goes through. */
const cardOf = (host) => host.querySelector(".molviewer-card");
function chooseEditor(host, label) {                  // "Atom list" | "Filter"
    const radio = cardOf(host).querySelectorAll(".molviewer-selection-mode-option")
        .find((o) => o.children[1].textContent === label).children[0];
    radio.dispatch("change", { target: radio });
}
function assign(host, name) {
    const chooser = cardOf(host).querySelector(".molviewer-selection-assign-select");
    chooser.value = name;
    chooser.dispatch("change", { target: chooser });
    cardOf(host).querySelectorAll(".molviewer-selection-assign-btn")[0].click();
}
function press(host, text) {                          // "Clear" | "Invert" | "All"
    cardOf(host).querySelectorAll(text === "Clear"
            ? ".molviewer-selection-clear-btn" : ".molviewer-selection-add-btn")
        .find((b) => b.textContent === text).click();
}
function addFilterRow(host) {
    cardOf(host).querySelector(".molviewer-selection-add-filter-row").click();
}
"""


def _run(app_at, pairs, snippet: str, **given):
    """The test's script on MolView's page, the viewer mounted in the DOM
    stand-in (`support.molview_page`); ``given`` -- values worked out here,
    as constants of the same names."""
    return molview_page.run(app_at, pairs, MOUNT + snippet, workspace=True,
                            globals_js=BEFORE, given=given)


# ---------------------------------------------------------------------------
# § 4 — the module is self-contained
# ---------------------------------------------------------------------------

def test_the_entry_point_offers_its_five_names_and_no_others(app_at, pairs):
    """§ 4, § 9.1: "`mount`, `formula`, `toDisplay`, `fromDisplay` and
    `geometryOf`. Nothing else in the module is importable, and this is the
    only import a consumer ever writes."  The two translations are the one
    place a number is made from an index (`model/atom-index.md` § 2): frame
    index 0 reads as 1, and back."""
    out = _run(app_at, pairs,
        """
        console.log(JSON.stringify({
            exports: Object.keys(MV).sort(),
            formula: MV.formula(["C","H","H","H","H"]),
            empty: MV.formula([]),
            shown: MV.toDisplay(0),
            back: MV.fromDisplay(MV.toDisplay(7)),
        }));
        """
    )
    assert out["exports"] == ["formula", "fromDisplay", "geometryOf", "mount",
                              "toDisplay"], (
        f"the entry point exports other than the contract allows: {out['exports']}"
    )
    assert (out["shown"], out["back"]) == (1, 7)
    assert out["formula"] == "CH4", "C and H first, then the rest"
    assert out["empty"] == "—"


def test_geometry_of_reads_a_structure_as_the_server_states_it(app_at, pairs):
    """§ 4: `geometryOf` reads a structure as the server states it -- its
    elements and frame-0 positions, a frame set's first frame -- and
    nothing for what states no atoms (`model/structure.md` § 0.1).  Handed
    the module's own dicts: a water, and a frame set of it."""
    from molbuilder.structure import Structure
    water = [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]
    stated = Structure(elements=["O", "H", "H"], positions=water).to_dict()
    frames = [water, [[0.0, 0.0, 0.1], [0.97, 0.0, 0.0], [-0.25, 0.92, 0.0]]]
    framed = Structure(elements=["O", "H", "H"], positions=water,
                       frames=frames).to_dict()
    assert "frames" in framed and "positions" not in framed, framed.keys()
    out = _run(app_at, pairs,
        """
        console.log(JSON.stringify({
            one: MV.geometryOf(STATED),
            framed: MV.geometryOf(FRAMED),
            none: [MV.geometryOf(null), MV.geometryOf({ metadata: {} })],
        }));
        """, STATED=stated, FRAMED=framed,
    )
    assert out["one"] == {"elements": ["O", "H", "H"],
                          "positions": stated["positions"]}
    assert out["framed"] == {"elements": ["O", "H", "H"],
                             "positions": frames[0]}, (
        "a frame set's atoms are not its first frame's")
    assert out["none"] == [None, None]


def test_mounting_needs_only_what_it_is_handed(app_at, pairs):
    """§ 13.3: "the module mounts given only a host element, something that
    satisfies the workspace door, and the server door".

    § 8: "The workspace is handed in when the viewer is created; MolView
    never goes looking for one" -- the calls `workspace.md` § 5 lists, and
    that is § 4's "nothing it needs comes from a global".  And it publishes nothing:
    neither loading the viewer nor mounting one adds a name to the page's
    namespace -- one that did would be the viewer reaching onto the page.
    """
    out = _run(app_at, pairs,
        """
        const host = globalThis.__makeHost();
        // The workspace door a page hands in: the real one, taken by the
        // page -- and then NOTHING LEFT ON THE PAGE TO REACH FOR: the doors'
        // globals taken off, so a viewer that reached for one instead of
        // what it was handed finds none.
        const handed = ws;
        delete globalThis.molbuilder.workspace;
        delete globalThis.molbuilder.server;
        const before = Object.keys(globalThis.molbuilder);
        const viewer = await MV.mount(host, handed,
            { owner: "results-structure", server: { ask } });
        // ...and it works with what it was handed: a structure opened, and
        // an edit's point kept IN THE WORKSPACE HANDED IN, read back there.
        await opened(viewer.data, "H2");
        const held = viewer.data.getStructure();
        await viewer.data.applyOp("translate", { dx: 1 });
        await __quiet();
        const kept = await handed.readState("results-structure", 1);
        // ...and the view lane's look, kept in the same workspace (§ 11.2b).
        viewer.data.view.set("style", "sphere");
        await settled();
        const look = await handed.readDraft("results-structure:ui");
        console.log(JSON.stringify({
            ok: viewer.ok,
            atoms: held && held.elements.length,
            kept: kept !== null,
            look: look && look.view && look.view.style,
            loaded: globalThis.__viewerPublished,
            mounted: Object.keys(globalThis.molbuilder)
                .filter((k) => !before.includes(k)),
        }));
        """
    )
    assert out["ok"] is True, "a viewer must mount with what it is handed"
    assert out["atoms"] == 2, f"the viewer did not work with its doors: {out}"
    assert out["kept"] is True, (
        f"an edit's point did not reach the workspace handed in: {out}")
    assert out["look"] == "sphere", (
        f"the view lane's look did not reach the workspace handed in: {out}")
    assert (out["loaded"], out["mounted"]) == ([], []), (
        f"the viewer published into the app's global namespace: {out}")


# ---------------------------------------------------------------------------
# § 8 — mount always resolves
# ---------------------------------------------------------------------------


def test_mount_always_resolves_with_a_working_dispose(app_at, pairs):
    """§ 13.3: "a mount that cannot fit still returns `ok === false` AND a working
    `dispose`; nothing rejects, nothing returns nothing."

    § 8: so a caller's teardown path needs no special case for the viewer that
    did not build.
    """
    out = _run(app_at, pairs,
        """
        const results = [];
        for (const [name, run] of [
            ["no host",  () => mount(null, ws, { owner: "x" })],
            ["no owner", () => mount(globalThis.__makeHost(), ws, {})],
            // ...a viewer that could take nothing in (§ 4).
            ["no server door", () => MV.mount(globalThis.__makeHost(), ws,
                                              { owner: "x" })],
            ["too narrow", () => mount(
                globalThis.__makeHost(200, 350), ws, { owner: "x" })],
        ]) {
            let v, threw = false, disposeThrew = false;
            try { v = await run(); } catch (e) { threw = true; }
            if (v) { try { v.dispose(); } catch (e) { disposeThrew = true; } }
            results.push({
                name, threw, returned: v !== undefined && v !== null,
                ok: v && v.ok, hasError: !!(v && v.error), disposeThrew,
            });
        }
        console.log(JSON.stringify({ results }));
        """
    )
    for row in out["results"]:
        assert row["threw"] is False, f"{row['name']}: mount rejected"
        assert row["returned"] is True, f"{row['name']}: mount returned nothing"
        assert row["ok"] is False, f"{row['name']}: should not have mounted"
        assert row["hasError"] is True, f"{row['name']}: no error said why"
        assert row["disposeThrew"] is False, f"{row['name']}: dispose did not work"


def test_the_floor_is_the_stacked_minimum_not_the_row_sum(app_at, pairs):
    """§ 8.2: "below the sum the card does not break — it STACKS, window above
    panel, and both are still usable. So the floor a host has to respect is the
    stacked minimum."

    § 13.3: "a host narrower than the side-by-side sum still mounts, and stacks;
    only one narrower than the wider single piece gets the blank card and the
    error."

    Getting this backwards makes MolView refuse hosts where it would have worked
    perfectly well by stacking — which is the failure this pins.
    """
    out = _run(app_at, pairs,
        """
        // A card whose stacked floor is 350 and whose side-by-side sum is 692.
        const narrow = await mount(globalThis.__makeHost(500, 350), ws,
                                      { owner: "x" });
        const broken = await mount(globalThis.__makeHost(200, 350), ws,
                                      { owner: "x" });
        console.log(JSON.stringify({
            betweenSumAndFloor: narrow.ok,
            belowFloor: broken.ok,
            error: broken.error,
        }));
        """
    )
    assert out["betweenSumAndFloor"] is True, (
        "a host narrower than the side-by-side sum but wider than the stacked "
        "minimum must MOUNT and stack — refusing it is the mistake § 8.2 names"
    )
    assert out["belowFloor"] is False
    assert "350" in out["error"], (
        f"the error must say what MolView needed: {out['error']}"
    )


def test_a_viewer_that_cannot_fit_draws_a_blank_card_with_the_error_in_it(app_at, pairs):
    """§ 8: "renders a blank card with the error written in it, rather than a
    half-built viewer."
    """
    out = _run(app_at, pairs,
        """
        const host = globalThis.__makeHost(200, 350);
        const viewer = await mount(host, ws, { owner: "x" });
        const card = host.querySelector(".molviewer-card");
        console.log(JSON.stringify({
            ok: viewer.ok,
            hasCard: !!card,
            hasViewer: !!(card && card.querySelector(".molviewer-window")),
            hasPanel: !!(card && card.querySelector(".molviewer-panel")),
            errorText: card && card.querySelector(".molviewer-embed-error")
                ? card.querySelector(".molviewer-embed-error").textContent : null,
        }));
        """
    )
    assert out["hasCard"] is True, "there must still be a card"
    assert out["hasViewer"] is False and out["hasPanel"] is False, (
        "a half-built viewer was left on the page instead of a blank card"
    )
    assert out["errorText"] and "350" in out["errorText"]


# ---------------------------------------------------------------------------
# § 9.2 — the handle
# ---------------------------------------------------------------------------

def test_the_handle_contains_the_model_and_does_not_mirror_it(app_at, pairs):
    """§ 9.2: "The handle CONTAINS the model; it does not mirror it … Adding a
    read to the handle that the model already answers is the specific move this
    rule forbids."

    A mirrored read is a second surface over the same fact, and one of the two is
    the one somebody forgets to update.
    """
    out = _run(app_at, pairs,
        """
        const { viewer } = await mounted();
        const handleNames = Object.keys(viewer);
        const modelNames = Object.keys(viewer.data);
        const mirrored = handleNames.filter(n => n !== "data" && modelNames.includes(n));
        console.log(JSON.stringify({ handleNames: handleNames.sort(), mirrored }));
        """
    )
    assert out["mirrored"] == [], (
        f"the handle mirrors reads the model already answers: {out['mirrored']}"
    )
    assert "data" in out["handleNames"], (
        "the handle must carry one route to the model"
    )


def test_playback_moves_the_frame_through_the_same_write_everyone_uses(app_at, pairs):
    """§ 9.2: the handle owns the timer, but "playback lives in the mount layer
    and moves the frame through the same write everyone else uses (§ 6.4)".

    § 6.4: the write "tells EVERY subscriber regardless of what did the moving",
    so a subscriber never has to know which.

    § 8.5: the frame bar reads playback from the handle -- so a movie that
    stops by itself, at the last frame with loop off, leaves its button
    saying Play.
    """
    out = _run(app_at, pairs,
        """
        const { host, viewer } = await mounted();
        await opened(viewer.data, "H2");
        viewer.data.reloadFrames([[[0,0,0],[1,0,0]], [[2,0,0],[3,0,0]]]);

        const heard = [];
        viewer.data.onFrameChange((f) => heard.push(f));

        // Moved by the model directly, and by playback — indistinguishable
        // downstream, which is the point.
        viewer.data.setCurrentFrame(1);
        const byHand = heard.slice();
        viewer.data.setCurrentFrame(0);
        // Speed is SET and then played at — `play` takes no knobs (§ 9.2).
        viewer.setSpeed(20);
        viewer.play();
        await new Promise(r => setTimeout(r, 150));
        viewer.pause();
        const playing = viewer.isPlaying();

        // To the end with loop off: it stops by itself.
        viewer.setLoop(false);
        viewer.data.setCurrentFrame(0);
        viewer.play();
        await new Promise(r => setTimeout(r, 150));
        const button = host.querySelector(".molviewer-frames-play");
        console.log(JSON.stringify({
            byHand, heard, playing,
            stopped: !viewer.isPlaying(),
            button: button.getAttribute("aria-label"),
        }));
        """
    )
    assert out["byHand"] == [1], "a direct write must reach the subscriber"
    assert len(out["heard"]) > 1, (
        "playback must move the frame through the same write, so the same "
        f"subscriber hears it: {out['heard']}"
    )
    assert out["playing"] is False, "pause must stop the timer"
    assert out["stopped"] is True, "the movie did not stop at its last frame"
    assert out["button"] == "Play", (
        f"the movie stopped and its button still says {out['button']!r}")


def test_a_movie_saves_the_frame_it_stops_on_and_none_it_passes(app_at, pairs):
    """§ 9.2, § 11.2b: "a frame the movie passes through is not one being
    looked at" -- while it plays the view context writes nothing, and its stop
    writes once, the frame it stopped on; playback is announced once per start
    and once per stop, never on a restart at a new speed.

    THE SILENT FAILURE: a slow movie -- a frame each 450 ms, past the lane's
    400 ms wait -- saves the view to the server at every frame it passes; or a
    stopped movie saves nothing and the page comes back on the frame it started
    from.  Through the real mount: its playback, its model, its lane -- and
    the real workspace, the lane's writes read on the wire and its draft read
    back through its own door.
    """
    out = _run(app_at, pairs,
        """
        const host = globalThis.__makeHost();
        const viewer = await mount(host, ws, { owner: "test" });
        await opened(viewer.data, "H2");
        viewer.data.reloadFrames([[[0,0,0],[1,0,0]], [[2,0,0],[3,0,0]],
                                  [[4,0,0],[5,0,0]]]);
        await settled();                               // the load's own write
        // THE LANE'S OWN FILE, named by the workspace itself: the id its
        // draft is read under (`<owner>:ui`, § 11.2b).
        await ws.readDraft("test:ui");
        const laneId = __calls.filter((c) =>
            c.url.endsWith("/api/workspace-storage/read"))
            .at(-1).body.workspace_id;
        const lane = () => __calls.filter((c) =>
            c.url.endsWith("/api/workspace-storage/write")
            && c.body.workspace_id === laneId).map((c) => c.body.data.frame);
        const before = lane().length;

        const told = [];
        viewer.onPlaybackChange((on) => told.push(on));
        const passed = [];
        viewer.data.onFrameChange((f) => passed.push(f));
        viewer.setSpeed(450);
        viewer.play();
        await new Promise(r => setTimeout(r, 700));
        viewer.setSpeed(450);                         // a restart, mid-movie
        await new Promise(r => setTimeout(r, 1000));
        const during = lane().slice(before);
        viewer.pause();
        const stoppedOn = viewer.data.currentFrame();
        await settled();
        const after = lane().slice(before + during.length);
        const kept = await ws.readDraft("test:ui");
        console.log(JSON.stringify({
            passed, during, told, after, stoppedOn,
            keptFrame: kept && kept.frame,
        }));
        """
    )
    assert len(out["passed"]) >= 2, f"the movie never moved: {out['passed']}"
    assert out["during"] == [], (
        f"the playing movie saved the view at frames it passed: {out['during']}"
    )
    assert out["after"] == [out["stoppedOn"]], (
        f"its stop must save once, the frame it stopped on "
        f"({out['stoppedOn']}): {out['after']}"
    )
    assert out["keptFrame"] == out["stoppedOn"], (
        f"the view the workspace keeps is not on the frame the movie stopped "
        f"on, so the page comes back elsewhere: {out['keptFrame']}")
    assert out["told"] == [True, False], (
        f"playback is told once as it starts and once as it stops, the "
        f"restart at a new speed not at all: {out['told']}"
    )


# ---------------------------------------------------------------------------
# § 8.3 / § 8.5 — the card's own controls
# ---------------------------------------------------------------------------

def test_the_arrow_turns_and_the_handle_does_not(app_at, pairs):
    """§ 8.3: "Rotating the handle itself would swap its width and height, which
    in the stacked layout turns a small grip into a tall rail lying across the
    window. Only the glyph turns."

    So folding must change a class on the CARD (which the stylesheet keys both
    layouts off) and leave the button's own box alone.
    """
    out = _run(app_at, pairs,
        """
        const { host } = await mounted();
        const card = host.querySelector(".molviewer-card");
        const fold = card.querySelector(".molviewer-panel-fold-btn");
        const chevron = card.querySelector(".molviewer-panel-fold-chevron");

        const before = { folded: card.classList.contains("molviewer-is-folded"),
                         expanded: fold.getAttribute("aria-expanded"),
                         btnStyle: JSON.stringify(fold.style) };
        fold.click();
        const after = { folded: card.classList.contains("molviewer-is-folded"),
                        expanded: fold.getAttribute("aria-expanded"),
                        btnStyle: JSON.stringify(fold.style) };
        console.log(JSON.stringify({ before, after, hasChevron: !!chevron }));
        """
    )
    assert out["hasChevron"] is True, (
        "the glyph must be its own element, so only it can be rotated"
    )
    assert out["before"]["folded"] is False and out["after"]["folded"] is True
    assert out["before"]["expanded"] == "true" and out["after"]["expanded"] == "false", (
        "folding must say so, for anyone not looking at the arrow"
    )
    assert out["before"]["btnStyle"] == out["after"]["btnStyle"], (
        "folding changed the handle's own box — the stylesheet decides both "
        "layouts, and rotating the box lays a rail across the window"
    )


def test_the_frame_bar_appears_only_once_there_is_more_than_one_frame(app_at, pairs):
    """§ 8: "the frame bar is the one piece that is not decided at mount: a viewer
    mounts before it has a structure, and the bar appears once a structure with
    more than one frame is loaded into it."
    """
    out = _run(app_at, pairs,
        """
        const { host, viewer } = await mounted();
        const bar = host.querySelector(".molviewer-frames-bar");
        const atMount = bar.hidden;

        await opened(viewer.data, "H2");
        const oneFrame = bar.hidden;

        viewer.data.reloadFrames([[[0,0,0],[1,0,0]], [[2,0,0],[3,0,0]]]);
        const manyFrames = bar.hidden;

        viewer.data.setCurrentFrame(1);
        const counter = bar.querySelector(".molviewer-frames-counter").textContent;
        console.log(JSON.stringify({ atMount, oneFrame, manyFrames, counter }));
        """
    )
    assert out["atMount"] is True, "no structure, no bar"
    assert out["oneFrame"] is True, "one frame is not a trajectory"
    assert out["manyFrames"] is False, "the bar appears once there is a movie"
    assert out["counter"] == "2 / 2", (
        f"the counter reads 1-based, through the one translation: {out['counter']}"
    )


def test_a_switch_and_a_selection_reach_the_drawing(app_at, pairs):
    """§ 9.5: the switches live in the selection store, and the renderEngine
    reads them "when working out a processed frame" (§ 9.6's table). § 10.5: a
    switch flip costs an overlay refresh; a change to the set of drawn atoms
    costs a rebuild.

    This is the test the suite did not have, and its absence cost six features at
    once. The renderEngine was correct and was tested against a stand-in data
    source that offered `switches()` and `selection()`; the MODEL handed it four
    doors and neither of those, so every frame was worked out from no switches
    and an empty selection. Atom-number labels, force arrows, the cell, the axes,
    the highlight and isolate were dead together, and every layer passed its own
    tests.

    So this one asserts across the seam — a switch set through the model's own
    door, and what arrives at the drawing.
    """
    out = _run(app_at, pairs,
        """
        const { viewer } = await mounted();
        await opened(viewer.data, "H2");
        // The load's own rebuild has to FINISH first. While it is in flight the
        // engine is in its rebuild window, where a switch is deliberately not
        // held and not drawn -- "the rebuild reads the switches when it runs"
        // (§ 10.9). Exercising switches before then tests the window, not the
        // wiring this test is about.
        await waitForDrawing(() => globalThis.__drawnNames().includes("addModelsAsFrames"),
                    "the load's rebuild to finish");

        globalThis.__resetDrawn();
        viewer.data.selection.setSwitch("showIndex", true);
        const labelled = globalThis.__countDrawn("addLabel");

        globalThis.__resetDrawn();
        viewer.data.pickAtom(1);
        const highlighted = globalThis.__countDrawn("addSphere");

        // Isolate changes WHICH atoms are drawn, so the movie is reloaded and
        // carries only the selected one (§ 10.5's rebuild).
        globalThis.__resetDrawn();
        viewer.data.selection.setSwitch("isolate", true);
        await new Promise((r) => setTimeout(r, 0));
        const reloads = globalThis.__countDrawn("addModelsAsFrames");
        const drawn = globalThis.__lastDrawn("setStyle") ? true : false;

        console.log(JSON.stringify({
            labelled, highlighted, reloads, drawn,
            frames: globalThis.__lastDrawn("addModelsAsFrames") ? 1 : 0,
        }));
        """
    )
    assert out["labelled"] > 0, (
        "turning on atom numbers drew no labels — the switch reached nothing"
    )
    assert out["highlighted"] > 0, (
        "selecting an atom drew no highlight — the selection reached nothing"
    )
    assert out["reloads"] == 1, (
        f"isolate did not rebuild the movie: {out['reloads']} reloads"
    )


def test_the_switches_are_a_rail_of_buttons_outside_the_window(app_at, pairs):
    """§ 1.1 / § 8.5: icon buttons down the left edge, "always outside the
    canvas, never on top of the molecule" — Reset view, axes, atom labels, force
    vectors, unit cell, show-selected-only, and **measure**, in
    that order.

    The seventh is the one that is not the selection's: § 8.5 says each
    button reads its lit state "from the store that owns it", so this test also
    pins that a switch living in `measurement` lights from there.

    Two things are asserted and both are the design rather than decoration: that
    they are one-press controls a user can see without opening anything, and that
    they are OUTSIDE the window — the card's own arithmetic pays for the column
    (`--rail-w`) precisely so the controls never cover the molecule.

    Each reads its lit state from the store (§ 5.2), so a switch flipped
    somewhere else lights the right button with nothing kept in step.
    """
    out = _run(app_at, pairs,
        """
        const { host, viewer } = await mounted();
        const card = host.querySelector(".molviewer-card");
        const rail = card.querySelector(".molviewer-rail");
        const buttons = rail.children;

        // Reset is an action, so it is the one with no lit state.
        const shape = { pressed: buttons.map((b) => b.getAttribute("aria-pressed")) };

        // A press writes the store...
        buttons[4].click();                       // the unit cell
        const afterPress = viewer.data.selection.getState().showCell;
        // ...and a switch set anywhere else lights the button.
        viewer.data.selection.setSwitch("showAxis", true);
        const litFromStore = buttons[1].getAttribute("aria-pressed");

        // The seventh button reads a DIFFERENT store (§ 11.6), so both
        // directions are checked against it too.
        buttons[6].click();
        const measuringAfterPress = viewer.data.measurement.getState().active;
        viewer.data.measurement.setActive(false);
        const measureLitFromStore = buttons[6].getAttribute("aria-pressed");
        // ...and pressing it must not have moved anything in the selection.
        const selectionUntouched = viewer.data.selection.get();

        // The load's rebuild runs in its own turn and a press cannot reach
        // the window until its cover is down (§ 10.9), so the turn is given.
        await new Promise((r) => setTimeout(r, 0));
        globalThis.__resetDrawn();
        buttons[0].click();                       // Reset view
        const refit = globalThis.__countDrawn("zoomTo");

        console.log(JSON.stringify({ shape, afterPress, litFromStore, refit,
                                    measuringAfterPress, measureLitFromStore,
                                    selectionUntouched }));
        """
    )
    assert out["shape"]["pressed"][0] is None, (
        "Reset view carries a pressed state; it is an action, not a switch"
    )
    assert all(p == "false" for p in out["shape"]["pressed"][1:]), (
        "every switch starts off (§ 9.5)"
    )
    assert out["afterPress"] is True, "pressing a rail button set no switch"
    assert out["litFromStore"] == "true", (
        "a switch set elsewhere did not light its button, so the rail shows one "
        "answer while the viewer holds another"
    )
    # MEASURED LIMIT (2026-09-11): making the click read `aria-pressed` instead
    # of the store passes this, because the attribute is kept in step by the
    # subscription -- the two only part when something sets the switch without
    # the rail hearing.  What IS caught is a press that writes nothing.
    assert out["refit"] == 1, "Reset view did not re-fit the camera"
    assert out["measuringAfterPress"] is True, (
        "the measure button wrote nothing — a rail switch whose home is not "
        "`selection` still has to reach it (§ 8.5)"
    )
    assert out["measureLitFromStore"] == "false", (
        "turning measuring off elsewhere left its button lit — the rail is "
        "reading the wrong store, or remembering its own answer"
    )
    assert out["selectionUntouched"] == [], (
        "turning the ruler on moved the selection (§ 11.6's wall)"
    )


def test_an_open_menu_is_placed_against_its_own_trigger(app_at, pairs):
    """§ 8.5: MolView's menus are controls the module draws, and a control that
    opens onto nothing is not one.

    The popover is fixed to the viewport — it has to be, because it opens over
    the 3D window and the window clips its own contents, so an in-flow popover is
    cut off at the canvas edge. Fixed positioning has no anchor, so the module
    measures: the panel hangs under its trigger, and is pulled back inside the
    window rather than allowed off the edge.

    Until this was wired the menu opened, took its open state, and showed
    nothing: the stylesheet parks the panel off-screen until something places it,
    so it was on screen the whole time at -9999px.
    """
    out = _run(app_at, pairs,
        """
        const { host } = await mounted();
        const card = host.querySelector(".molviewer-card");
        const menu = card.querySelector("DETAILS");
        const summary = menu.querySelector("SUMMARY");
        const body = menu.querySelector(".molviewer-menu-body");

        const parked = { top: body.style.top || null, left: body.style.left || null };

        // A trigger with room below it.
        summary._rect = { top: 100, left: 40, width: 60, height: 20 };
        body._rect = { width: 200, height: 150 };
        menu.open = true;
        const under = { top: body.style.top, left: body.style.left };

        // The same menu, its trigger against the right edge (window: 1200).
        summary._rect = { top: 100, left: 1150, width: 60, height: 20 };
        menu.open = false;
        menu.open = true;
        const clamped = body.style.left;

        // And with no room below it (window: 800 tall).
        summary._rect = { top: 700, left: 40, width: 60, height: 20 };
        menu.open = false;
        menu.open = true;
        const flipped = body.style.top;

        console.log(JSON.stringify({ parked, under, clamped, flipped }));
        """
    )
    assert out["parked"] == {"top": None, "left": None}, (
        "the module placed the panel before it was opened — the stylesheet owns "
        "where it rests"
    )
    # 100 + 20 + the 4px it hangs by; the trigger's own left edge.
    assert out["under"] == {"top": "124px", "left": "40px"}, (
        f"an open menu was not placed under its trigger: {out['under']}"
    )
    # 1200 - 8 of margin - 200 of panel: pulled back, not left hanging off.
    assert out["clamped"] == "992px", (
        f"a menu near the edge was left off the screen: {out['clamped']}"
    )
    # 700 - 4 - 150: it opens upwards rather than off the bottom.
    assert out["flipped"] == "546px", (
        f"a menu with no room below it did not open upwards: {out['flipped']}"
    )


def test_a_menu_closes_on_a_click_elsewhere_and_leaves_nothing_behind(app_at, pairs):
    """§ 8.5 again, and § 8's teardown: "dispose still works".

    An open popover is fixed to the VIEWPORT, so the module listens for the
    things that move its trigger out from under it. Those listeners are on the
    window and the document — outside the card — so nothing removes them when the
    card goes. Disposing has to.
    """
    out = _run(app_at, pairs,
        """
        const { host, viewer } = await mounted();
        const card = host.querySelector(".molviewer-card");
        const menus = card.querySelectorAll("DETAILS");
        menus[0].open = true;

        // Opening the second closes the first: one open at a time.
        menus[1].open = true;
        const exclusive = { first: menus[0].open, second: menus[1].open };

        // A click anywhere else closes it.
        document.dispatch("click", { target: document.body });
        const afterOutsideClick = menus[1].open;

        const listening = {
            scroll: globalThis.listenerCount("scroll"),
            resize: globalThis.listenerCount("resize"),
            click:  document.listenerCount("click"),
        };
        viewer.dispose();
        const afterDispose = {
            scroll: globalThis.listenerCount("scroll"),
            resize: globalThis.listenerCount("resize"),
            click:  document.listenerCount("click"),
        };
        console.log(JSON.stringify({
            exclusive, afterOutsideClick, listening, afterDispose,
        }));
        """
    )
    assert out["exclusive"] == {"first": False, "second": True}, (
        "two menus were open at once"
    )
    assert out["afterOutsideClick"] is False, (
        "a click outside left the menu open — the trigger is not the only way out"
    )
    assert out["listening"] == {"scroll": 1, "resize": 1, "click": 1}, (
        f"the open menu is not being followed: {out['listening']}"
    )
    assert out["afterDispose"] == {"scroll": 0, "resize": 0, "click": 0}, (
        f"disposing left listeners on the window and the document: "
        f"{out['afterDispose']}"
    )


def test_each_write_costs_what_the_cost_table_says_it_costs(app_at, pairs):
    """§ 10.5: the pipeline "does the least work that still produces the correct
    result", and the cost is chosen by WHAT CHANGED — a frame swap, an overlay
    refresh, an append, or a rebuild.

    That decision is the engine's, but it can only make it if the model says
    which change this was. Saying "the data changed" for every write, which is
    what the model did, collapses the four into one: a streamed append reloaded
    the whole movie, a cell edit reloaded it, and tagging an atom — which moves
    nothing and draws nothing — reloaded it too. The table was correct and
    unreachable, and no test noticed because every test that knew about costs
    drove the engine directly.

    So this drives the MODEL's own doors and counts what the drawing was asked
    to do. `addModelsAsFrames` is a movie reload; nothing else is.
    """
    out = _run(app_at, pairs,
        """
        const { host, viewer } = await mounted();
        await opened(viewer.data, "H2");
        viewer.data.reloadFrames([[[0,0,0],[1,0,0]], [[0,1,0],[1,1,0]]]);
        await new Promise((r) => setTimeout(r, 0));

        const reloads = () => globalThis.__countDrawn("addModelsAsFrames");
        const counted = {};

        globalThis.__resetDrawn();
        viewer.data.addFrames([[[0,2,0],[1,2,0]]]);
        await new Promise((r) => setTimeout(r, 0));
        counted.append = reloads();

        globalThis.__resetDrawn();
        viewer.data.pickAtom(0);
        assign(host, "L-electrode");
        await new Promise((r) => setTimeout(r, 0));
        counted.tag = reloads();

        globalThis.__resetDrawn();
        viewer.data.setForces([[[0,0,1],[0,0,1]], [[0,0,1],[0,0,1]],
                               [[0,0,1],[0,0,1]]]);
        await new Promise((r) => setTimeout(r, 0));
        counted.forces = reloads();

        globalThis.__resetDrawn();
        viewer.data.setCurrentFrame(1);
        await new Promise((r) => setTimeout(r, 0));
        counted.seek = reloads();

        // And the one that IS a rebuild, so the counter is not simply dead.
        globalThis.__resetDrawn();
        viewer.data.reloadFrames([[[9,0,0],[9,1,0]]]);
        await new Promise((r) => setTimeout(r, 0));
        counted.load = reloads();

        console.log(JSON.stringify(counted));
        """
    )
    assert out["append"] == 0, "a streamed append reloaded the movie"
    assert out["tag"] == 0, (
        "tagging an atom reloaded the movie — a label moves nothing and draws "
        "nothing (§ 6.6)"
    )
    assert out["forces"] == 0, "new forces reloaded the movie"
    assert out["seek"] == 0, "moving the displayed frame reloaded the movie"
    assert out["load"] == 1, (
        "a full load must rebuild — if this is 0 the test is counting nothing"
    )


#: The readout's head line while the ruler is on (molview.md § 11.6).
MEASURING_ON = ("Measuring is on: clicks pick atoms for the ruler, not the "
                "selection. ∡ turns it off.")


def test_the_readout_measures_from_the_truth_in_pick_order(app_at, pairs):
    """§ 11.6: the readout's atoms come from the MEASUREMENT TRACK in pick order
    — "which is why the vertex of a three-atom angle is the atom picked second,
    not the middle one by number" — and its coordinates from the master copy at
    the current frame, never from the drawing.

    A selection can arrive with no pick order (All, Invert, a filter), a track
    cannot, so no geometric-vertex guess is asserted here.

    The road's CO2 -- THREE atoms, fixed at load (§ 10.8) -- and a run's two
    frames of it bent, delivered through the frame door: the geometry the
    angles below are worked out on.
    """
    out = _run(app_at, pairs,
        """
        const { host, viewer } = await mounted();
        await opened(viewer.data, "CO2");
        // A bent three-atom frame: 1 is the geometric middle, 0 is not.
        viewer.data.reloadFrames([
            [[-1, 0, 0], [0, 0, 0], [0, 1, 0]],
            [[-2, 0, 0], [0, 0, 0], [0, 2, 0]],
        ]);
        const card = host.querySelector(".molviewer-card");
        const readout = card.querySelector(".molviewer-overlay--measure");
        const lines = () => Array.from(
            readout.querySelectorAll(".molviewer-measure-line"))
            .map((n) => n.textContent);
        const result = () => Array.from(
            readout.querySelectorAll(".molviewer-measure-result"))
            .map((n) => n.textContent);
        // What the readout says while the ruler is on, picks or none, and
        // whether its Clear shows.
        const state = () => {
            const on = readout.querySelector(".molviewer-measure-on");
            return { hidden: readout.hidden, on: on ? on.textContent : null,
                     clear: !readout.querySelector(".molviewer-measure-clear").hidden };
        };

        // Off, it says nothing at all — even with atoms selected.
        for (const i of [0, 1, 2]) viewer.data.pickAtom(i);
        const whileOff = readout.hidden;

        viewer.data.measurement.setActive(true);
        const emptyTrack = state();

        // Picks go in through `pickAtom`, the one router -- writing them
        // straight into the store would skip the rule that decides whether a
        // click means measuring or selecting, which is the thing under test.
        // (`toggle` is not on the handed-out surface at all any more.)

        // One atom: where it is.
        viewer.data.pickAtom(1);
        const one = lines();

        // Two: both positions, the distance, and the signed delta.
        viewer.data.pickAtom(2);
        const two = lines();

        // Three, picked 2nd-1st-3rd, so the VERTEX IS ATOM 0 — the one picked
        // second — even though atom 1 is the middle by number and by geometry.
        viewer.data.measurement.clear();
        viewer.data.pickAtom(1);
        viewer.data.pickAtom(0);
        viewer.data.pickAtom(2);
        const picked = result();

        // A BULK SELECTION CANNOT REACH THE TRACK, so the no-trail case the
        // geometric guess existed for cannot arise.
        press(host, "All");
        const afterBulk = result();
        const trackAfterBulk = viewer.data.measurement.getState().picks;

        // It follows the frame, because it re-reads the master copy.
        viewer.data.setCurrentFrame(1);
        const laterFrame = result();
        const laterLines = lines();

        // And it is not the drawing's numbering: under isolate the drawn set is
        // cut down and renumbered, and the answer must not move.
        viewer.data.selection.setSwitch("isolate", true);
        const isolated = result();

        // Clear is on the chip, and it clears the RULER, not the selection.
        readout.querySelector(".molviewer-measure-clear").click();
        console.log(JSON.stringify({
            whileOff, emptyTrack, one, two, picked, afterBulk, trackAfterBulk,
            laterFrame, laterLines, isolated,
            afterClear: Object.assign(state(),
                { picks: viewer.data.measurement.getState().picks }),
            selectionAfterClear: viewer.data.selection.get(),
        }));
        """
    )
    assert out["whileOff"] is True, (
        "the chip showed with the ruler off — it was reading the selection"
    )
    # THE RULER ON, SAID BY THE VIEWER before any atom is picked, with no
    # Clear while there is nothing to clear (§ 11.6): the walk left the Cell
    # tab with the ruler on and nothing saying so, an atom row's click then
    # picking for the ruler with no word of why the box did not tick.
    assert out["emptyTrack"] == {"hidden": False, "on": MEASURING_ON,
                                 "clear": False}, out["emptyTrack"]

    # § 1.1's formats, WORD FOR WORD -- each atom named by its own element.
    e1, e2, e3 = CO2["elements"]
    assert out["one"] == [f"{e2} #2 — (0.000, 0.000, 0.000) Å"], out["one"]
    # EVERY picked atom's coordinates, then the derived answers: the position is
    # what a reader checks the distance against (§ 11.6).
    assert out["two"] == [
        f"{e2} #2 — (0.000, 0.000, 0.000) Å",
        f"{e3} #3 — (0.000, 1.000, 0.000) Å",
        f"|{e2} #2 – {e3} #3| = 1.000 Å",
        "Δ = (0.000, 1.000, 0.000) Å",
    ], out["two"]

    # Picked 1→0→2, so the vertex is atom 0 — off to the side, giving 45°. By
    # number or by geometry the vertex would be atom 1, giving 90°: the two
    # answers differ, which is what makes this test able to tell them apart.
    assert out["picked"] == [f"∠{e2} #2 – {e1} #1 – {e3} #3 = 45.0°"], (
        out["picked"])
    assert out["afterBulk"] == out["picked"], (
        "a bulk SELECTION changed the measurement — the two tracks are joined"
    )
    assert out["trackAfterBulk"] == [1, 0, 2]

    assert out["laterFrame"] == out["picked"], (
        "the angle is 45° in both frames; only the coordinates should move"
    )
    assert out["laterLines"][0] == f"{e2} #2 — (0.000, 0.000, 0.000) Å"
    assert out["laterLines"][1] == f"{e1} #1 — (-2.000, 0.000, 0.000) Å", (
        "the readout did not re-read the master copy at the new frame: "
        f"{out['laterLines']}"
    )
    assert out["isolated"] == out["laterFrame"], (
        "isolate changed the measurement — it is reading the drawing's numbering "
        "instead of the master copy (§ 6.5)"
    )
    assert out["afterClear"] == {"hidden": False, "on": MEASURING_ON,
                                 "clear": False, "picks": []}, (
        "the chip's Clear did not empty the track, or the readout stopped "
        f"saying the ruler is on: {out['afterClear']}")
    assert out["selectionAfterClear"] == [0, 1, 2], (
        "the chip's Clear emptied the SELECTION — the two Clears in this card "
        "are exactly the confusion § 11.6 separates them to avoid"
    )


def test_a_known_pair_shows_its_literature_distance(app_at, pairs):
    """§ 11.6: measuring two atoms whose elements are a known metal-anchor pair
    adds the reference distance beside the measured one.

    **A reference, not a default and not a verdict** *(user ruling,
    2026-09-03)*.  Metal is added by hand and a slab is placed by its z
    offset, so the table's job
    is to answer *"what is this bond usually"* at the moment you are looking at
    one.  It is the number alone: no deviation, no judgement on a geometry you
    may have set deliberately.

    It shows at ANY distance.  Appearing only near the reference would make
    silence mean two different things -- "not a known pair" and "you are far
    off" -- and the second is the one worth seeing.

    Gold, a thiol sulfur on it and the carbon beyond (:data:`AU_S_C`).
    """
    out = _run(app_at, pairs,
        """
        const { host, viewer } = await mounted();
        await opened(viewer.data, "Au S C");
        const card = host.querySelector(".molviewer-card");
        const readout = card.querySelector(".molviewer-overlay--measure");
        const refs = () => Array.from(
            readout.querySelectorAll(".molviewer-measure-reference"))
            .map((n) => n.textContent);

        viewer.data.measurement.setActive(true);
        viewer.data.pickAtom(0);
        viewer.data.pickAtom(1);
        const known = refs();

        // The SAME pair the other way round: you may click the sulfur first.
        viewer.data.measurement.clear();
        viewer.data.pickAtom(1);
        viewer.data.pickAtom(0);
        const reversed = refs();

        // Far apart, same pair -- the line does not go away.
        viewer.data.reloadFrames([[[0,0,0], [0,0,7.5], [0,0,4.0]]]);
        const farApart = refs();

        // S-C is not in the table: nothing is said rather than something
        // invented.
        viewer.data.measurement.clear();
        viewer.data.pickAtom(1);
        viewer.data.pickAtom(2);
        const unknown = refs();

        // One atom is not a pair.
        viewer.data.measurement.clear();
        viewer.data.pickAtom(0);
        const single = refs();
        console.log(JSON.stringify({ known, reversed, farApart, unknown, single }));
        """
    )
    assert out["known"] == [_reference("Au")], out["known"]
    assert out["reversed"] == [_reference("Au")], (
        "the pair must be unordered -- the click order is not chemistry: "
        f"{out['reversed']}")
    assert out["farApart"] == [_reference("Au")], (
        "the reference vanished at 7.5 Å.  Silence would then mean both "
        f"'unknown pair' and 'far off', and the second is the useful one: "
        f"{out['farApart']}")
    assert out["unknown"] == [], f"S–C is not in the table: {out['unknown']}"
    assert out["single"] == [], f"one atom is not a pair: {out['single']}"


def test_two_viewers_on_one_page_share_no_name(app_at, pairs):
    """§ 5.6 and § 12.6: two mounts are two viewers that share nothing — and a
    NAME is something they can share by accident, because ids and radio-group
    names are global to the document, not to the card.

    Both halves are guarded here because only one of them was fixed the first
    time: the radio groups were made owner-specific while the panel's structural
    hooks stayed ids, so a second viewer still duplicated `panel-page-cell` and
    the two sections beneath it.
    """
    out = _run(app_at, pairs,
        """
        const first = globalThis.__makeHost();
        const second = globalThis.__makeHost();
        await mount(first, ws, { owner: "left" });
        await mount(second, ws, { owner: "right" });

        const ids = [];
        (function walk(node) {
            const id = node.getAttribute && node.getAttribute("id");
            if (id) ids.push(id);
            for (const child of node.children || []) walk(child);
        })(globalThis.document.body);

        const groups = [first, second].map((host) =>
            host.querySelector(".molviewer-panel-tab-switch").children[0].children[0].name);

        console.log(JSON.stringify({
            ids, duplicates: ids.filter((id, at) => ids.indexOf(id) !== at),
            groups, groupsDiffer: groups[0] !== groups[1],
        }));
        """
    )
    assert out["duplicates"] == [], (
        f"two viewers wrote the same id twice: {out['duplicates']}"
    )
    assert out["ids"] == [], (
        f"MolView wrote ids at all — an id is a document-global name, and a "
        f"module that mounts twice may not claim one: {out['ids']}"
    )
    assert out["groupsDiffer"] is True, (
        "both viewers' page tabs are in one radio group, so choosing a page in "
        "one un-chooses it in the other"
    )


# ---------------------------------------------------------------------------
# § 6.7 — no hand-rolled file handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("which", ["water", "peptide, labelled"],
                         ids=["a box", "residues"])
def test_the_structure_leaves_through_the_door_and_its_facts_go_with_it(
        app_at, pairs, which):
    """§ 11.7: what leaves is "what the viewer holds — the atoms, their positions,
    and the facts about them". NOT bytes: a coordinate document is a format the
    server owns, and a second writer in the browser is a second answer to what a
    saved structure looks like on disk. Both halves had already drifted — the
    document in its decimals, the sidecar in the version key that makes one
    loadable at all.

    One call with a destination argument, not two paths to keep in step: a
    separate download path is how the sidecar came to be dropped from one of
    them. Whether a sidecar is written at all is the codec's rule now, applied
    server-side on the one generator both destinations go through.

    The menu is § 11.3's two sections; the DATA rows are the
    truth's, the payload is `{structure, frames}`, and a one-frame structure
    asks no range (the dialog exists for a quantity there is only one of).
    """
    out = _run(app_at, pairs,
        """
        const saved = [];
        const host = globalThis.__makeHost();
        const viewer = await mount(host, ws, {
            owner: "x",
            files: {
                save: async (destination, stem, payload) => {
                    saved.push({ destination, stem, payload });
                    return { ok: true };
                },
                saveBinary: async () => ({ ok: true }),
            },
        });
        await opened(viewer.data, WHICH);

        // A label, so there is something for the export to lose.
        viewer.data.pickAtom(0);
        assign(host, "L-electrode");

        const card = host.querySelector(".molviewer-card");
        const sections = card.querySelectorAll(".molviewer-export-section");
        const dataButtons = sections[0].querySelectorAll(".molviewer-export-btn");
        for (const item of dataButtons) item.click();
        await new Promise((r) => setTimeout(r, 20));   // the sends are async

        console.log(JSON.stringify({
            sections: sections.length,
            destinations: saved.map(s => s.destination),
            stems:        saved.map(s => s.stem),
            envelope:     saved[0].payload.structure,
            framesSent:   saved.map(s => s.payload.frames !== undefined),
            dialogOpen:   !!document.body.querySelector(".molviewer-export-dialog"),
            identical:    JSON.stringify(saved[0].payload.structure)
                          === JSON.stringify(saved[1].payload.structure),
        }));
        """, WHICH=which
    )
    assert out["sections"] == 2, (
        f"§ 11.3's menu is Data and Image — {out['sections']} section(s) found"
    )
    assert out["destinations"] == ["project", "download"], (
        "both destinations must go through the same door, differing only in the "
        f"destination they name: {out['destinations']}"
    )
    came_in = Path(pairs[which]).stem
    assert out["stems"] == [came_in, came_in], (
        f"the stem is the name the structure came in under (§ 11.4): {out['stems']}"
    )
    assert out["dialogOpen"] is False, (
        "a one-frame structure never asks (§ 11.3) — a range dialog opened"
    )
    assert out["framesSent"] == [False, False], (
        "a one-frame export carries no frames array"
    )
    assert out["identical"] is True, (
        "the two destinations handed over different structures"
    )

    # WHAT LEAVES, not merely that something did. Asserting only that bytes went
    # out is what let this ship a server-request payload into a `.molstruct.json`
    # — a good .xyz paired with a .json the codec cannot read, losing every label
    # at the next open.  So what leaves is read by the server's ONE reader of
    # the envelope (`struct_from_body`, web-api.md § 1), which refuses a key
    # the envelope does not define, and holds the atoms the pair holds and
    # the label written here.
    from molbuilder.web.blueprints._shared import struct_from_body
    from support.road import road_structure
    left = struct_from_body({"structure": out["envelope"]})
    made = road_structure(Path(pairs[which]))
    assert (left.elements, left.positions.tolist()) == (
        made.elements, made.positions.tolist()), (
        "what leaves is not the atoms the viewer holds")
    assert left.labels() == {**made.labels(), "L-electrode": [0]}, (
        f"the labels did not leave with the atoms: {left.labels()}"
    )
    # ...AND EVERY OTHER FACT THE PAIR HOLDS (§ 11.3: "the atoms, their
    # positions, and the facts about them"): its box, and its residues.
    assert (left.cell is None) == (made.cell is None) and (
        made.cell is None or np.allclose(left.cell, made.cell)), (
        f"the box did not leave with the atoms: {left.cell}")
    assert list(left.residue_names) == list(made.residue_names), (
        f"the residues did not leave with the atoms: {left.residue_names}")


def test_a_picture_is_the_view_and_leaves_through_saveBinary(app_at, pairs):
    """§ 11.3's Image, single frame: the dialog asks a RESOLUTION (the user's
    2026-08-19 addition; no range — one frame never asks one), the picture is
    asked of the drawing (§ 9.7's bounded asking), and the bytes leave
    through the door's binary half named `<stem>.png`."""
    out = _run(app_at, pairs,
        """
        const saved = [];
        const host = globalThis.__makeHost();
        const viewer = await mount(host, ws, {
            owner: "x",
            files: {
                save: async () => ({ ok: true }),
                saveBinary: async (destination, filename, blob) => {
                    saved.push({ destination, filename,
                                 isBlob: typeof blob === "object" && !!blob });
                    return { ok: true };
                },
            },
        });
        await opened(viewer.data, "H2");

        const card = host.querySelector(".molviewer-card");
        const imageRow = card.querySelectorAll(".molviewer-export-section")[1];
        imageRow.querySelectorAll(".molviewer-export-btn")[1].click(); // Download
        await new Promise((r) => setTimeout(r, 10));
        const dialog = document.body.querySelector(".molviewer-export-dialog");
        const rangeInputs = dialog ? dialog.querySelectorAll("input").length : -1;
        dialog.querySelector("button.primary").click();   // Export at defaults
        await new Promise((r) => setTimeout(r, 30));

        console.log(JSON.stringify({ rangeInputs, saved }));
        """
    )
    assert out["rangeInputs"] == 0, (
        "a one-frame Image export asked a frame range (§ 11.3: it never asks)"
    )
    assert out["saved"] == [{"destination": "download",
                             "filename": Path(pairs["H2"]).stem + ".png",
                             "isBlob": True}], (
        f"the picture did not leave as <stem>.png through saveBinary: "
        f"{out['saved']}"
    )


def test_a_trajectorys_data_export_asks_the_range_and_sends_it(app_at, pairs):
    """§ 11.3: the dialog opens ON THE DISPLAYED FRAME (accepting it unchanged
    is the common case), widening it is what the dialog is for, and the range
    reaches `exportFile` — the frames ride inside the envelope (§ 11.7), and
    the stem names both ends (§ 11.4's `_frameA-B`).
    """
    out = _run(app_at, pairs,
        """
        const saved = [];
        const host = globalThis.__makeHost();
        const viewer = await mount(host, ws, {
            owner: "x",
            files: {
                save: async (destination, stem, payload) => {
                    saved.push({ destination, stem, payload });
                    return { ok: true };
                },
                saveBinary: async () => ({ ok: true }),
            },
        });
        await opened(viewer.data, "H2");
        viewer.data.addFrames([
            [[0,0,1],[1,0,1]], [[0,0,2],[1,0,2]], [[0,0,3],[1,0,3]],
        ]);
        viewer.data.setCurrentFrame(1);

        const card = host.querySelector(".molviewer-card");
        const dataRow = card.querySelectorAll(".molviewer-export-section")[0];
        dataRow.querySelectorAll(".molviewer-export-btn")[1].click();  // Download
        await new Promise((r) => setTimeout(r, 10));

        const dialog = document.body.querySelector(".molviewer-export-dialog");
        const onOpening = {
            exists: !!dialog,
            defaults: dialog
                ? Array.from(dialog.querySelectorAll("input"))
                      .map((i) => i.value)
                : null,
        };
        // Widen: frames 2..4 on screen = 1..3 in code.
        const inputs = dialog.querySelectorAll("input");
        inputs[0].value = "2";
        inputs[1].value = "4";
        dialog.querySelector("button.primary").click();   // Export
        await new Promise((r) => setTimeout(r, 20));

        console.log(JSON.stringify({
            onOpening,
            stem: saved[0] && saved[0].stem,
            frameCount: saved[0] && saved[0].payload.structure.frames
                ? saved[0].payload.structure.frames.length : null,
            dialogGone: !document.body.querySelector(".molviewer-export-dialog"),
        }));
        """
    )
    assert out["onOpening"]["exists"] is True
    assert out["onOpening"]["defaults"] == ["2", "2"], (
        f"the dialog must open on the DISPLAYED frame: {out['onOpening']['defaults']}"
    )
    assert out["stem"] == Path(pairs["H2"]).stem + "_frame1-3", (
        f"the stem names both ends by their index (§ 11.4): {out['stem']!r}"
    )
    assert out["frameCount"] == 3, (
        f"the chosen range did not reach exportFile: {out['frameCount']}"
    )
    assert out["dialogGone"] is True


# ---------------------------------------------------------------------------
# § 8.4 / § 9.5 — the panel
# ---------------------------------------------------------------------------

def test_switching_editors_redraws_the_panel_and_moves_no_selection(app_at, pairs):
    """§ 9.5: "the selection is the truth; click and filter are two EDITORS of
    it. Switching between them does not touch what is selected."

    § 13.3: "moving between click and filter mode leaves the selection exactly as
    it was."
    """
    out = _run(app_at, pairs,
        """
        const { host, viewer } = await mounted();
        await opened(viewer.data, "H2");
        viewer.data.pickAtom(0);
        viewer.data.pickAtom(1);

        const card = host.querySelector(".molviewer-card");
        const clickBody = card.querySelector(".molviewer-selection-click-section");
        const filterBody = card.querySelector(".molviewer-filter-section");

        const inClick = { click: clickBody.hidden, filter: filterBody.hidden,
                          selection: viewer.data.selection.get() };
        chooseEditor(host, "Filter");
        const inFilter = { click: clickBody.hidden, filter: filterBody.hidden,
                           selection: viewer.data.selection.get() };
        console.log(JSON.stringify({ inClick, inFilter }));
        """
    )
    assert out["inClick"] == {"click": False, "filter": True, "selection": [0, 1]}
    assert out["inFilter"] == {"click": True, "filter": False, "selection": [0, 1]}, (
        f"switching editors moved the selection: {out['inFilter']}"
    )


def test_the_page_tabs_are_the_switch_the_stylesheet_draws(app_at, pairs):
    """§ 8.1: the panel has two pages and a tab bar that switches them — and the
    carried stylesheet is what draws that bar, so the markup is as much its
    contract as the class name is.

    It draws the chosen tab from a checked input inside the option and its type
    from a `span` inside it. Written as a plain button carrying its own text,
    NEITHER rule can match: the switch renders as two words in the browser's
    default font with nothing saying which page you are looking at. That is what
    shipped, and it is invisible to any test that only asks whether the click
    worked.

    Two viewers on a page get two groups, because a radio group is named
    document-wide (§ 5.6: a viewer owns everything in it).
    """
    out = _run(app_at, pairs,
        """
        const { host } = await mounted();
        const card = host.querySelector(".molviewer-card");
        const options = card.querySelector(".molviewer-panel-tab-switch").children;
        const pages = card.querySelectorAll(".molviewer-panel-tab");

        const atMount = {
            checked: options.map((o) => !!o.children[0].checked),
            shown:   pages.map((p) => !p.hidden),
        };

        options[1].click();                            // choose Cell, as a user does
        const afterClick = {
            checked: options.map((o) => !!o.children[0].checked),
            shown:   pages.map((p) => !p.hidden),
        };

        // A second viewer on the same page: its tabs are its own.
        const otherHost = globalThis.__makeHost();
        await mount(otherHost, ws, { owner: "second-viewer" });
        const otherOptions = otherHost.querySelector(".molviewer-panel-tab-switch").children;

        console.log(JSON.stringify({
            atMount, afterClick,
            groups: [options[0].children[0].name, otherOptions[0].children[0].name],
        }));
        """
    )
    assert out["atMount"] == {"checked": [True, False, False],
                              "shown": [True, False, False]}, (
        f"nothing said which page the panel opened on: {out['atMount']}"
    )
    assert out["afterClick"] == {"checked": [False, True, False],
                                 "shown": [False, True, False]}, (
        f"choosing the other tab did not move both the switch and the page: "
        f"{out['afterClick']}"
    )
    assert out["groups"][0] == "molview-page-test", (
        f"the radio group is not named after the viewer that owns it: "
        f"{out['groups'][0]}"
    )
    assert out["groups"][0] != out["groups"][1], (
        "two viewers on one page share a radio group, so choosing a page in one "
        "un-chooses it in the other"
    )


def test_the_atom_list_reads_one_based_and_a_click_goes_through_the_store(app_at, pairs):
    """§ 11.5: the first atom reads as #1 everywhere even though the code sees 0.

    And the panel holds nothing: a click asks the STORE to change, and the list
    redraws from the snapshot that comes back (§ 8.4).
    """
    out = _run(app_at, pairs,
        """
        const { host, viewer } = await mounted();
        await opened(viewer.data, "H2");
        const card = host.querySelector(".molviewer-card");
        const rows = card.querySelectorAll(".molviewer-atoms-table")[0].children;

        const numbers = Array.from(rows).map(
            r => r.querySelectorAll(".molviewer-atoms-column-idx")[0].textContent);
        rows[1].click();                       // the SECOND atom, which reads #2
        console.log(JSON.stringify({
            numbers,
            selection: viewer.data.selection.get(),
            count: card.querySelector(".molviewer-selection-count").textContent,
        }));
        """
    )
    assert out["numbers"] == ["1", "2"], (
        f"the atom list must read 1-based: {out['numbers']}"
    )
    assert out["selection"] == [1], (
        "clicking the row that reads #2 must select the atom the code calls 1"
    )
    assert "1 of 2 selected" in out["count"]


def test_an_atom_row_ticks_shows_its_labels_and_lets_one_be_taken_off(app_at, pairs):
    """The atom list is a list of things you TICK, and each row shows the labels
    that atom carries with a × to take one off.

    § 6.2 fixes the columns: an atom's facts are its element, the labels it
    carries and its residue — so those are what a row shows, beside the number
    (§ 11.5, 1-based) and the tick.

    The × is a change to the STRUCTURE (§ 9.5), so it goes through the same
    label door with the same gate — it just names the atom instead of letting the
    door default to the selection. Two things follow, and both are asserted here:
    it works without the atom being selected first, and it leaves the selection
    exactly as it was.

    A reserved label is an ordinary one (§ 6.6): it arrives in the same list,
    wears the same chip, and comes off the same way. There is no second kind of
    tag and no case for it here.

    The peptide the build door builds, its residues the builder's own, its
    first atom carrying ``bridge`` and the reserved label.
    """
    from support.road import road_structure
    pep = road_structure(Path(pairs["peptide, labelled"]))
    out = _run(app_at, pairs,
        """
        const { host, viewer } = await mounted();
        await opened(viewer.data, "peptide, labelled");
        const card = host.querySelector(".molviewer-card");
        const rows = () => card.querySelectorAll(".molviewer-atoms-table")[0].children;

        const first = rows()[0];
        const columns = {
            index:   first.querySelectorAll(".molviewer-atoms-column-idx")[0].textContent,
            element: first.querySelectorAll(".molviewer-atoms-column-el")[0].textContent,
            residue: first.querySelectorAll(".molviewer-atoms-column-res")[0].textContent,
            labels:  first.querySelectorAll(".molviewer-atoms-column-labels .molviewer-selection-tag")
                          .map(t => t.children[0].textContent),
        };
        // THE ELEMENT, NOT THE ATOM'S NAME: on the second atom the two differ.
        const secondElement = rows()[1]
            .querySelectorAll(".molviewer-atoms-column-el")[0].textContent;

        // THE TICK. Driven as a change on the box itself, not a row click.
        const box = first.querySelectorAll(".molviewer-atoms-column-check input")[0];
        const tickedBefore = box.checked;
        box.dispatch("change", { target: box });
        const afterTick = viewer.data.selection.get();

        // Set from elsewhere: the box follows the store (§ 8.4).
        press(host, "Clear");
        const afterClear = rows()[0].querySelectorAll(".molviewer-atoms-column-check input")[0].checked;

        // THE ×, on an atom nothing has selected — and on the RESERVED label,
        // because § 6.6 says it comes off exactly like any other.
        const selectionBefore = viewer.data.selection.get();
        rows()[0].querySelectorAll(".molviewer-atoms-column-labels .molviewer-selection-tag")
                 .find((t) => t.children[0].textContent === "frozen_atoms")
                 .querySelector(".molviewer-selection-tag-remove")
                 .dispatch("click", {});
        const left = rows()[0].querySelectorAll(".molviewer-atoms-column-labels .molviewer-selection-tag")
                              .map(t => t.children[0].textContent);

        console.log(JSON.stringify({
            columns, secondElement, tickedBefore, afterTick, afterClear,
            selectionBefore, left,
            selectionAfter: viewer.data.selection.get(),
            otherAtomUntouched: viewer.data.getAtoms()[1].labels,
        }));
        """
    )
    assert out["columns"]["index"] == "1", "the row must read 1-based (§ 11.5)"
    assert out["columns"]["element"] == pep.elements[0]
    assert pep.atom_names[1] != pep.elements[1], pep.atom_names[:2]
    assert out["secondElement"] == pep.elements[1], (
        f"the element column shows something else -- the atom's name? "
        f"{out['secondElement']!r} for {pep.elements[1]!r} "
        f"(named {pep.atom_names[1]!r})")
    assert out["columns"]["residue"] == pep.residue_names[0], (
        "§ 6.2 makes the residue one of the three facts an atom carries"
    )
    assert out["columns"]["labels"] == ["bridge", "frozen_atoms"], (
        "every label the atom carries must show, the reserved one among them "
        f"and wearing the same chip (§ 6.6): {out['columns']['labels']}"
    )
    assert out["tickedBefore"] is False
    assert out["afterTick"] == [0], (
        f"ticking the box did not reach the selection store: {out['afterTick']}"
    )
    assert out["afterClear"] is False, (
        "the box kept its own answer instead of following the store (§ 8.4)"
    )
    assert out["selectionBefore"] == [], "the × is being tested on an unselected atom"
    assert out["left"] == ["bridge"], (
        f"the × did not take that one label off that one atom: {out['left']}"
    )
    assert out["selectionAfter"] == [], (
        "taking a label off disturbed the selection — the door defaulted to the "
        "selection instead of using the atom it was given"
    )
    assert out["otherAtomUntouched"] == [], (
        "removing a label from one atom reached another"
    )


def test_a_notice_is_drawn_where_its_subject_is_and_the_tab_says_so(app_at, pairs):
    """A message goes where it can be ACTED ON, not where it came from.

    A warning about the box names an axis and a clearance — those numbers are
    the Cell page's four rows, so that is where it belongs and where a user
    would go to change them -- the same sentence about the same subject goes
    to one place, whichever answer brought it.

    AND A PAGE YOU ARE NOT LOOKING AT STILL HAS TO REACH YOU. Loading happens
    from the Selection page, so putting the words on the Cell page alone would
    warn into a page nobody is on. The TAB carries a mark — visible from either
    page — and the words stay where they are useful. Opening the page clears it,
    because by then it has been seen; leaving it does not raise it again for
    what was read, and a notice not yet read does.

    The notices are the load's own (§ 6.8): crowded water whose box was put
    where it does not hold it answers a warning about the box, a warning about
    its atoms and a remark -- so a warning not about the box must not land
    beside it (routed by severity, it would).
    """
    out = _run(app_at, pairs,
        """
        const { host, viewer } = await mounted();
        await opened(viewer.data, "water, outside its box");
        const said = __answered.find((a) => a && a.structure).notices || [];
        const card = host.querySelector(".molviewer-card");

        // The stand-in understands tags, classes and descendant chains -- no
        // attribute selectors -- so the two pages are told apart by the
        // attribute the stylesheet keys on, read off the elements themselves.
        let cellPage = null;
        for (const pg of card.querySelectorAll(".molviewer-panel-tab")) {
            if (pg.getAttribute("data-page") === "cell") cellPage = pg;
        }
        // The rows are `.issue-item` -- `lib/validation-findings.js` draws
        // them for every surface.  What is MolView's is WHICH BOX each one
        // lands in, and that is what this test is about.
        const notesIn = (box) => box.querySelectorAll(".issue-item")
            .map(n => n.textContent);
        const boxes = card.querySelectorAll(".molviewer-notices");
        const onCell = [], aboveTabs = [];
        for (const box of boxes) {
            (cellPage.contains(box) ? onCell : aboveTabs).push(...notesIn(box));
        }
        const tab = () => {
            for (const el of card.querySelectorAll(".molviewer-panel-tab-option")) {
                if (el.textContent.indexOf("Cell") >= 0) return el;
            }
            return null;
        };
        const marked = () => !!(tab() && tab().getAttribute("data-has-notices"));

        const before = { onCell, aboveTabs, tabMarked: marked() };
        // Open the Cell page: the mark has done its job.
        const pageTabs = card.querySelectorAll(".molviewer-panel-tab-option input");
        pageTabs[1].dispatch("change", {});
        const markedAfterOpening = marked();
        // Back to the Selection page: those notices have been read.
        pageTabs[0].dispatch("change", {});
        const markedAfterLeaving = marked();
        // The atoms moved: the box's warning says new numbers -- news.
        await viewer.data.applyOp("translate", { dx: 0.5, dy: 0, dz: 0 });
        await __quiet();
        console.log(JSON.stringify({ said, before, markedAfterOpening,
                                     markedAfterLeaving,
                                     markedOnNews: marked() }));
        """
    )
    about_the_box = [n["message"] for n in out["said"] if n["about"] == "cell"]
    the_rest = [n["message"] for n in out["said"] if n["about"] != "cell"]
    assert about_the_box and the_rest, (
        f"the load answered no notice of each kind to route: {out['said']}")
    assert any(n["about"] != "cell" and n["severity"] == "warn"
               for n in out["said"]), (
        f"no warning about anything but the box, so a routing by severity "
        f"could not be told from one by subject: {out['said']}")
    assert out["before"]["onCell"] == about_the_box, (
        f"the box warning is not beside the box: {out['before']}. Routed by "
        f"where it came from, it lands above the atom list — nowhere near the "
        f"only control that can fix it"
    )
    assert out["before"]["aboveTabs"] == the_rest, (
        f"a notice about no particular part was hidden on the Cell page, or the "
        f"cell warning was drawn twice: {out['before']}"
    )
    assert out["before"]["tabMarked"] is True, (
        "a warning was put on a page the user is not looking at with nothing to "
        "say it was there"
    )
    assert out["markedAfterOpening"] is False, (
        "the mark stayed after the page was opened, so it says nothing"
    )
    assert out["markedAfterLeaving"] is False, (
        "the mark came back on leaving the page, for notices already read"
    )
    assert out["markedOnNews"] is True, (
        "a notice not yet read -- the box's new numbers after a move -- left "
        "no mark on the tab")


def test_the_names_molview_offers_each_read_differently_and_frozen_stands_out(app_at, pairs):
    """MolView offers names before anyone has used them — `L-electrode`,
    `R-electrode`, `bridge`, `interface`, `buffer` — because nearly every device structure
    needs them and typing one by hand is where `L-Electrode` comes from. They
    are SPELLINGS: MolView reads no meaning into any of them.

    Each wears its own colour for one reason: so you can tell them apart on a
    crowded atom list.

    THE TWO HELD LABELS ARE DIFFERENT, and look it. A calculation acts on
    them — the atoms wearing `frozen_atoms` are held still by every one,
    those wearing `frozen_for_spectrum` by a vibration alone — so they are the
    ones a user is owed a warning about before tagging atoms with one by
    accident, each in a warning's tone of its own. "This changes your run" and
    "this is a name I picked" must not look the same.

    THE FOUR A KIND READS COME WITH THE STRUCTURE (decided 6, 2.65.0), never
    handed in at mount -- five pages would each have had to repeat them (the
    user, 2026-08-03) -- and so do the held labels, each with what it does,
    from the structure model; MolView keeps its own `interface`.
    """
    out = _run(app_at, pairs,
        """
        const m = await mounted();
        await opened(m.viewer.data, "H2, the offered names");
        const chips = m.host.querySelector(".molviewer-card")
            .querySelectorAll(".molviewer-atoms-column-labels .molviewer-selection-tag")
            .map(t => ({ name: t.children[0].textContent,
                         classes: t.className.split(" ").sort().join(" "),
                         title: t.title || null }));
        console.log(JSON.stringify({ chips }));
        """
    )
    chip = {c["name"]: c for c in out["chips"]}
    assert set(chip) == {FROZEN_LABEL, "L-electrode", "bridge", "my-notes",
                         FROZEN_FOR_SPECTRUM_LABEL}, (
        "every label the atom carries must show, offered by MolView or not"
    )
    assert "molviewer-label-region" in chip["my-notes"]["classes"], (
        "a name the user invented must read as an ordinary label"
    )
    for name in ("L-electrode", "bridge", FROZEN_LABEL,
                 FROZEN_FOR_SPECTRUM_LABEL):
        assert "molviewer-label-region" not in chip[name]["classes"], (
            f"{name} is one of the names MolView offers and reads as an "
            f"ordinary label — which is what it looked like when nobody handed "
            f"the list in: every chip the same colour"
        )
    assert chip["L-electrode"]["classes"] != chip["bridge"]["classes"], (
        "two of the offered names look identical, so the colour says only that "
        "they came from the list — the point is telling them apart"
    )
    frozen, for_spectrum = chip[FROZEN_LABEL], chip[FROZEN_FOR_SPECTRUM_LABEL]
    assert "molviewer-label-frozen" in frozen["classes"], (
        f"{FROZEN_LABEL} is the one the calculation acts on and must not look "
        f"like the conveniences beside it: {frozen['classes']}"
    )
    assert _HELD_LABELS[FROZEN_LABEL] in (frozen["title"] or ""), (
        "the chip must say what the name does, so a user can find out without "
        "leaving the panel"
    )
    # THE SECOND HELD LABEL looks it too, and apart from the first: each holds
    # different calculations' atoms (`web/molview.md` § 6.6; the user,
    # 2026-12-10: "make sure UI support for the additional reserved label is
    # built too").
    assert "molviewer-label-frozen-spectrum" in for_spectrum["classes"], \
        for_spectrum
    assert for_spectrum["classes"] != frozen["classes"], chip
    assert _HELD_LABELS[FROZEN_FOR_SPECTRUM_LABEL] in (
        for_spectrum["title"] or ""), for_spectrum


@pytest.mark.parametrize("held, does", list(_HELD_LABELS.items()),
                         ids=list(_HELD_LABELS))
def test_typing_a_reserved_name_says_what_it_does(app_at, pairs, held, does):
    """`web/molview.md`, *Typing a reserved name is allowed, and the viewer
    says so*: nothing refuses it, but the moment what is typed matches a
    reserved name, the line under the box says it is reserved and what it
    does -- the silent failure it prevents is a group labelled `frozen_atoms`
    as a note, held still in the next calculation.  An ordinary name says
    nothing.

    MUTATION THIS MUST FAIL AGAINST: the box's input listener dropped (only
    the hover titles left, as before 2026-10-13)."""
    out = _run(app_at, pairs,
        """
        const { host, viewer } = await mounted();
        await opened(viewer.data, "water");
        const card = host.querySelector(".molviewer-card");
        const chooser = card.querySelector(".molviewer-selection-assign-select");
        const box = card.querySelector(".molviewer-selection-new-label");
        const said = card.querySelector(".molviewer-selection-reserved-note");
        chooser.value = chooser.children[chooser.children.length - 1].value;
        chooser.dispatch("change", { target: chooser });
        const before = said.hidden;
        box.value = HELD;
        box.dispatch("input", { target: box });
        const reserved = { hidden: said.hidden, text: said.textContent };
        box.value = "my_group";
        box.dispatch("input", { target: box });
        console.log(JSON.stringify({ before, reserved, plain: said.hidden }));
        """.replace("HELD", repr(held))
    )
    assert out["before"] is True
    assert out["reserved"]["hidden"] is False, out
    assert f"{held} is a reserved name" in out["reserved"]["text"], out
    assert does in out["reserved"]["text"], out
    assert out["plain"] is True, out


def test_the_labels_in_play_are_offered_so_none_has_to_be_retyped(app_at, pairs):
    """A label is offered, never retyped — a typo while retyping makes a SECOND
    label that looks like the first, which is a whole extra region as far as
    anything downstream is concerned.

    TWO SOURCES, ONE LIST. The offered names -- the labels a calculation kind
    reads, served with the structure, then MolView's own `interface`, then the
    held labels, served too (`web/molview.md` § 6.6) -- come before anyone has
    used them, because nearly every device
    structure needs them and typing `L-electrode` by hand is where
    `L-Electrode` comes from. Everything the
    structure itself carries is offered beside them, read from `getRegions` and
    never kept (§ 5.2), so the list follows the structure with nothing to keep in
    step. A predefined name is a SPELLING, not a meaning: MolView assigns none of
    them (§ 6.6).
    """
    out = _run(app_at, pairs,
        """
        const { host, viewer } = await mounted();
        await opened(viewer.data, "H2, bridged");
        const card = host.querySelector(".molviewer-card");
        const chooser = card.querySelector(".molviewer-selection-assign-select");
        const box = card.querySelector(".molviewer-selection-new-label");
        const options = () => chooser.children.map(o => o.value);

        const offered = options();
        // Choosing an existing one hides the typing box; it is not needed.
        chooser.value = "bridge";
        chooser.dispatch("change", { target: chooser });
        const boxHiddenForExisting = box.hidden;

        // Applying uses the CHOSEN name, with nothing typed anywhere.
        viewer.data.pickAtom(1);
        card.querySelectorAll(".molviewer-selection-assign-btn")[0].click();
        const afterAssign = viewer.data.getRegions();

        // A brand-new name still needs the box, so choosing "+ new" shows it.
        chooser.value = chooser.children[chooser.children.length - 1].value;
        chooser.dispatch("change", { target: chooser });
        const boxShownForNew = !box.hidden;
        box.value = "interface";
        press(host, "Clear");
        viewer.data.pickAtom(0);
        card.querySelectorAll(".molviewer-selection-assign-btn")[0].click();

        console.log(JSON.stringify({
            offered, boxHiddenForExisting, boxShownForNew,
            afterAssign,
            nowOffered: options(),
            regions: viewer.data.getRegions(),
        }));
        """
    )
    assert out["offered"][:len(OFFERED)] == OFFERED, (
        "the kind's four come first, as the kind table lists them, then "
        f"MolView's own, then the held labels (web/molview.md): {out['offered']}"
    )
    assert out["offered"][-1] == "", (
        f"the last entry is the way to name a new label: {out['offered']}"
    )
    # `bridge` and `frozen_atoms` are BOTH carried here and predefined -- offered
    # once, not twice, or the same name would appear as two choices.
    assert out["offered"].count("bridge") == 1, out["offered"]
    assert out["offered"].count("frozen_atoms") == 1, (
        "the reserved label is offered like any other, and only once — it is an "
        f"ordinary label (§ 6.6): {out['offered']}"
    )
    assert len(out["offered"]) == len(OFFERED) + 1, (
        f"the offered names + nothing else carried + a way to name a new one: {out['offered']}"
    )
    assert out["boxHiddenForExisting"] is True, (
        "the typing box is in the way once an existing label is chosen"
    )
    assert out["afterAssign"]["bridge"] == [1], (
        "applying used the chosen label with nothing typed — and replace means "
        f"the label's set BECOMES the selection (§ 9.5): {out['afterAssign']}"
    )
    assert out["boxShownForNew"] is True, "a new name still needs somewhere to type"
    assert out["regions"]["interface"] == [0], (
        f"the typed name was not applied: {out['regions']}"
    )
    assert "interface" in out["nowOffered"], (
        "a label just created is not offered next time, so it would have to be "
        f"retyped after all: {out['nowOffered']}"
    )


def test_typing_in_a_filter_row_does_not_replace_the_control_being_typed_in(app_at, pairs):
    """§ 8.4: the filter "is edited a row at a time... A surface that only
    accepted the whole set of rows at once would make the panel rebuild and
    re-send state it was in the middle of editing."

    The store took one row at a time exactly as that says — and the panel
    redrew the whole set on every snapshot anyway, so each keystroke emptied the
    container and built fresh rows. The input the user was typing in was
    destroyed and replaced between characters, taking the caret with it: typing
    a two-letter element meant clicking back into the box in between.

    ELEMENT IDENTITY is the assertion. Focus lives in the browser, but "is the
    thing I was typing in still the thing that is there" is the same question and
    it is answerable here. What must survive is the node; what must change is
    only the store.
    """
    out = _run(app_at, pairs,
        """
        const { host, viewer } = await mounted();
        await opened(viewer.data, "H2");
        chooseEditor(host, "Filter");
        addFilterRow(host);
        const card = host.querySelector(".molviewer-card");

        const typedInto = card.querySelector(".molviewer-filter-text");
        const kindSelect = card.querySelector(".molviewer-filter-kind");

        // Type, one character at a time, the way a user does.
        const survived = [];
        for (const text of ["A", "Au", "Au,"]) {
            typedInto.value = text;
            typedInto.dispatch("input", { target: typedInto });
            survived.push(card.querySelector(".molviewer-filter-text") === typedInto);
        }

        // Changing the kind is also a change to a row, not to the set.
        kindSelect.value = "by_element";
        kindSelect.dispatch("change", { target: kindSelect });
        const survivedKind =
            card.querySelector(".molviewer-filter-text") === typedInto;

        // Selecting an atom redraws the panel from the same snapshot — and must
        // not take the row out from under the typing either.
        viewer.data.pickAtom(0);
        const survivedSelection =
            card.querySelector(".molviewer-filter-text") === typedInto;

        // But ADDING a row is a change to the SET, so the rows are rebuilt.
        addFilterRow(host);
        const rowsNow = card.querySelectorAll(".molviewer-filter-row").length;

        console.log(JSON.stringify({
            survived, survivedKind, survivedSelection, rowsNow,
            stored: viewer.data.selection.getState().filters[0],
        }));
        """
    )
    assert out["survived"] == [True, True, True], (
        "the input was replaced between keystrokes, so the caret and the focus "
        f"went with it: {out['survived']}"
    )
    assert out["survivedKind"] is True, (
        "changing a row's kind rebuilt the row being typed in"
    )
    assert out["survivedSelection"] is True, (
        "clicking an atom rebuilt the filter row being typed in — the panel is "
        "redrawing the whole set because something unrelated changed"
    )
    assert out["stored"] == {"kind": "by_element", "value": "Au,"}, (
        f"what was typed did not reach the store: {out['stored']}"
    )
    assert out["rowsNow"] == 2, (
        "adding a row IS a change to the set and must rebuild them"
    )


def test_by_label_offers_the_defined_names_and_nothing_else(app_at, pairs):
    """§ 9.5: what is worth offering is read from the structure — and for a label
    rule, what is worth offering is the whole of what can match.

    A label that is not defined matches no atom, so a free-text box on this rule
    can only ever produce an empty selection and a user wondering why. It is also
    the second place a name gets retyped into a near-duplicate, after the Assign
    chooser. So `by label` CHOOSES; the other three rules still type, because an
    element symbol, an index range and a residue name are typed, not chosen.
    """
    out = _run(app_at, pairs,
        """
        const { host, viewer } = await mounted();
        await opened(viewer.data, "H2, a label of its own");
        chooseEditor(host, "Filter");
        const card = host.querySelector(".molviewer-card");
        card.querySelector(".molviewer-selection-add-filter-row").click();

        const kindOf = () => card.querySelector(".molviewer-filter-kind");
        const valueOf = () => card.querySelector(".molviewer-filter-text");

        // A fresh row is `by_element`: typed, not chosen.
        const asElement = valueOf().tagName;

        // Type an atom range FIRST, then re-kind: the value must not follow.
        const typed = valueOf();
        typed.value = "3-7";
        typed.dispatch("input", { target: typed });

        kindOf().value = "by_label";
        kindOf().dispatch("change", { target: kindOf() });
        const asLabel = valueOf().tagName;
        const offered = valueOf().children.map(o => o.value);
        const shownAfterReKind = valueOf().value;
        const storedAfterReKind = viewer.data.selection.getState().filters[0].value;

        // Choosing one reaches the store like any other row edit.
        const box = valueOf();
        box.value = "custom-tag";
        box.dispatch("change", { target: box });
        const stored = viewer.data.selection.getState().filters[0];

        // Back to a typed rule: the control swaps back.
        kindOf().value = "by_residue";
        kindOf().dispatch("change", { target: kindOf() });
        const backToTyped = valueOf().tagName;

        console.log(JSON.stringify({
            asElement, asLabel, backToTyped, offered, stored,
            shownAfterReKind, storedAfterReKind,
        }));
        """
    )
    assert out["asElement"] == "INPUT", (
        f"`by element` is typed, not chosen: {out['asElement']}"
    )
    assert out["asLabel"] == "SELECT", (
        "`by label` must offer the defined names rather than a free-text box: "
        f"{out['asLabel']}"
    )
    assert out["backToTyped"] == "INPUT", (
        "re-kinding back to a typed rule must swap the control back — a chooser "
        f"left behind is a rule the user cannot express: {out['backToTyped']}"
    )
    assert out["storedAfterReKind"] == "", (
        f"the atom range survived the change of rule: "
        f"{out['storedAfterReKind']!r}. A value belongs to its kind — \"3-7\" "
        f"is not a label, and carrying it across left the row saying something "
        f"its new rule cannot mean"
    )
    assert out["shownAfterReKind"] == "", (
        f"the chooser opened on something instead of nothing: "
        f"{out['shownAfterReKind']!r}"
    )
    assert out["offered"][0] == "", (
        f"a row nobody has filled in must say so, not pick the first label on "
        f"the user's behalf: {out['offered']}"
    )
    assert "3-7" not in out["offered"], (
        f"the leftover atom range was offered as though somebody had defined a "
        f"label called it: {out['offered']}"
    )
    assert out["offered"][1:1 + len(OFFERED)] == OFFERED, (
        f"the names offered come first -- the kind's, then MolView's own, then "
        f"the held labels: {out['offered']}"
    )
    assert "custom-tag" in out["offered"], (
        "a label the structure carries must be offered beside the predefined "
        f"ones: {out['offered']}"
    )
    assert out["stored"]["value"] == "custom-tag", (
        f"choosing a name must reach the store like any other row edit: {out['stored']}"
    )


def test_a_filter_row_is_added_typed_and_removed_from_the_panel(app_at, pairs):
    """§ 8.4: "a user adds a row, types in it, changes its kind, removes it" —
    each its own change, because that is what the controls are.
    """
    out = _run(app_at, pairs,
        """
        const { host, viewer } = await mounted();
        await opened(viewer.data, "H2");
        chooseEditor(host, "Filter");
        const card = host.querySelector(".molviewer-card");

        const empty = card.querySelector(".molviewer-filter-empty") !== null;
        card.querySelector(".molviewer-selection-add-filter-row").click();
        const afterAdd = viewer.data.selection.getState().filters;

        const text = card.querySelector(".molviewer-filter-text");
        text.value = "Au";
        text.dispatch("input", { target: text });
        const afterType = viewer.data.selection.getState().filters;

        card.querySelector(".molviewer-filter-remove").click();
        console.log(JSON.stringify({
            empty, afterAdd, afterType,
            afterRemove: viewer.data.selection.getState().filters,
        }));
        """
    )
    assert out["empty"] is True, "no rows yet means the panel says so"
    assert out["afterAdd"] == [{"kind": "by_element", "value": ""}]
    assert out["afterType"] == [{"kind": "by_element", "value": "Au"}], (
        f"typing must reach the store a row at a time: {out['afterType']}"
    )
    assert out["afterRemove"] == []


def test_a_filter_the_server_refuses_says_why_and_keeps_the_selection(
        app_at, pairs):
    """§ 6.9 (the person, 2026-12-24): a filter the server refuses says why
    on the filter panel's line, in the server's words, quoting the atom
    numbers as typed (§ 9.5), and leaves the selection as it was; the line
    goes when the row changes, as *No atoms matched* does.  THE SILENT
    FAILURE: atom numbers past the count typed, Apply pressed, and the panel
    silent -- alike to a rule that ran -- or, once it spoke, numbers the
    person never typed."""
    out = _run(app_at, pairs,
        """
        const { host, viewer } = await mounted();
        await opened(viewer.data, "H2");
        viewer.data.pickAtom(0);
        chooseEditor(host, "Filter");
        addFilterRow(host);
        const card = host.querySelector(".molviewer-card");
        const kind = card.querySelector(".molviewer-filter-kind");
        kind.value = "by_index";
        kind.dispatch("change", { target: kind });
        const typed = card.querySelector(".molviewer-filter-text");
        typed.value = "2-5";
        typed.dispatch("input", { target: typed });
        __answered.length = 0;
        card.querySelector(".molviewer-selection-apply-filter-btn").click();
        await __quiet();
        const note = () => card.querySelector(
            ".molviewer-filter-section .molviewer-notices");
        const said = note().hidden ? "" : note().textContent;
        const answer = __answered.at(-1);
        const kept = viewer.data.selection.get();

        const again = card.querySelector(".molviewer-filter-text");
        again.value = "1";
        again.dispatch("input", { target: again });
        console.log(JSON.stringify({
            said, answer, kept,
            after: note().hidden ? "" : note().textContent,
        }));
        """
    )
    answer = out["answer"]
    assert answer and answer.get("ok") is False and answer.get("error"), answer
    assert answer["error"] in out["said"], out
    assert "2-5" in out["said"], out
    assert out["kept"] == [0], out
    assert out["after"] == "", out


def test_the_view_menu_holds_all_four_drawing_settings(app_at, pairs):
    """§ 1.1: "The View menu holds style (stick, ball & stick, sphere, line), a
    radius slider from 0.2 to 2.5 that scales stick thickness / sphere size /
    line width, and a background colour with preset swatches plus a picker. One
    preset is transparent — choose it before exporting a picture to drop onto a
    slide." Plus Perspective / Orthographic.

    All four are § 9.6's `view` — settings that change how the same frame is
    PAINTED — so each control writes there and reads its state back from there
    (§ 8.5), never from what it last did.

    The radius and the background lived in the store with no control that could
    write them: two of the four settings the menu promises were unreachable, and
    the stylesheet had been carrying their design the whole time.
    """
    out = _run(app_at, pairs,
        """
        const { host, viewer } = await mounted();
        const card = host.querySelector(".molviewer-card");
        const view = viewer.data.view;

        // § 1.1's range, read off the control itself.
        const slider = card.querySelector(".molviewer-menu-radius-row input");
        const spec = { min: slider.min, max: slider.max, step: slider.step };
        const startedAt = slider.value;

        // Drive it the way a user does.
        slider.value = "2.5";
        slider.dispatch("input", { target: slider });
        const afterDrag = view.get().radius;
        const shownAfterDrag = card.querySelector(".molviewer-menu-radius-row output")
                                   .textContent;

        // Set it from ELSEWHERE: the control must follow the store, not itself.
        view.set("radius", 0.5);
        const followed = { value: slider.value,
                           shown: card.querySelector(
                               ".molviewer-menu-radius-row output").textContent };

        // The background presets, and the one that is transparent.
        const swatches = card.querySelectorAll(".molviewer-menu-background-swatch");
        const transparent = card.querySelectorAll(
            ".molviewer-menu-background-swatch.molviewer-is-transparent");
        const picker = card.querySelectorAll(".molviewer-menu-background-custom input");

        // Nothing is lit until the user chooses: `background: null` is "the
        // window's own ground", not a colour (§ 9.6).
        const litAtStart = card.querySelectorAll(
            ".molviewer-menu-background-swatch.molviewer-is-active").length;

        transparent[0].click();
        const afterSwatch = view.get().background;
        const litAfter = card.querySelectorAll(
            ".molviewer-menu-background-swatch.molviewer-is-active").length;

        console.log(JSON.stringify({
            spec, startedAt, afterDrag, shownAfterDrag, followed,
            swatches: swatches.length, transparent: transparent.length,
            picker: picker.length, litAtStart, afterSwatch, litAfter,
        }));
        """
    )
    assert out["spec"] == {"min": "0.2", "max": "2.5", "step": "0.05"}, (
        f"§ 1.1 fixes the radius range at 0.2 to 2.5: {out['spec']}"
    )
    assert out["startedAt"] == "1", "the slider must open on the store's default"
    assert out["afterDrag"] == 2.5, (
        f"dragging the slider did not reach `view`: {out['afterDrag']}"
    )
    assert out["shownAfterDrag"] == "2.50"
    assert out["followed"] == {"value": "0.5", "shown": "0.50"}, (
        "the slider did not follow a radius set from elsewhere — it is holding "
        f"its own answer rather than reading the store (§ 8.5): {out['followed']}"
    )
    assert out["swatches"] == 3 and out["transparent"] == 1, (
        f"§ 1.1 asks for preset swatches, one of them transparent: {out}"
    )
    assert out["picker"] == 1, "§ 1.1 asks for a picker beside the presets"
    assert out["litAtStart"] == 0, (
        "a swatch was lit before the user chose one — `background: null` means "
        "the window's own ground, which is not one of the presets (§ 9.6)"
    )
    assert out["afterSwatch"] == "transparent", (
        f"clicking a swatch did not reach `view`: {out['afterSwatch']}"
    )
    assert out["litAfter"] == 1, "the chosen swatch must light, and only it"


def test_the_view_menu_opens_showing_what_the_store_already_says(app_at, pairs):
    """§ 8.5: "None of them holds a fact of its own."

    `view.subscribe` hands nothing over when you subscribe — unlike
    `selection.subscribe`, which fires immediately — so a view subscriber has to
    take its own first pass. The menu used to take it for the RADIUS ALONE, and
    style, background and projection opened showing hand-written initial markup
    instead of the store.

    That was visible, not theoretical: the store says `style: "stick"` from the
    first moment, and NO style button was lit until the user changed something.
    The menu opened claiming nothing was selected while the drawing was already
    drawing sticks.
    """
    out = _run(app_at, pairs,
        """
        const { host, viewer } = await mounted();
        const card = host.querySelector(".molviewer-card");
        const lit = card.querySelectorAll(".molviewer-menu-style-btn.molviewer-is-active");

        console.log(JSON.stringify({
            style:       viewer.data.view.get().style,
            litCount:    lit.length,
            litLabel:    lit.length === 1 ? lit[0].textContent : null,
            radiusShown: card.querySelector(".molviewer-menu-radius-row input").value,
            projection:  card.querySelector(".molviewer-menu-projection")
                             .getAttribute("aria-pressed"),
        }));
        """
    )
    assert out["litCount"] == 1, (
        "the View menu opened with "
        f"{out['litCount']} style buttons lit. The store already says "
        f"style={out['style']!r} — a control that shows nothing until the user "
        "touches it is holding its own answer instead of reading `view` (§ 8.5)"
    )
    assert out["litLabel"] == "Sticks", (
        f"the lit style must be the store's, not the first in the list: {out}"
    )
    assert out["radiusShown"] == "1", "the slider must open on the store's radius"
    assert out["projection"] == "false", (
        "the projection toggle must open showing the store's `orthographic`, "
        f"not a hand-written attribute: {out['projection']}"
    )


def test_the_projection_toggle_reads_the_store_not_its_own_attribute(app_at, pairs):
    """§ 8.5: every control reads its state back from `view`, "never from what
    it last did".

    The toggle used to compute its next value from its own `aria-pressed`, and
    that is worse than untidy because `view.set` DEDUPES — `if (settings[name]
    === value) return`. Let the attribute drift from the store once and every
    click computes the same stale value, sets what the store already holds,
    fires nothing and repaints nothing. The control is dead for good, and
    silently: no error, no visible change, just a button that stops working.

    The drift is forced here rather than waited for. Writing the attribute IS
    the test — if the DOM were where the setting lived, that write would matter,
    and it must not.
    """
    out = _run(app_at, pairs,
        """
        const { host, viewer } = await mounted();
        const card = host.querySelector(".molviewer-card");
        const view = viewer.data.view;
        const toggle = card.querySelector(".molviewer-menu-projection");
        const readBack = () => toggle.getAttribute("aria-pressed");

        toggle.click();
        const afterOne = { store: view.get().orthographic, shown: readBack() };

        // Set from ELSEWHERE: the control must follow the store.
        view.set("orthographic", false);
        const followed = readBack();

        // Now make the ATTRIBUTE lie, and click. The store says false; the
        // attribute claims true. A control that reads itself would set false,
        // hit the dedupe, fire nothing, and stick here forever.
        view.set("orthographic", true);
        toggle.setAttribute("aria-pressed", "false");
        toggle.click();
        const afterLie = { store: view.get().orthographic, shown: readBack() };

        console.log(JSON.stringify({ afterOne, followed, afterLie }));
        """
    )
    assert out["afterOne"] == {"store": True, "shown": "true"}, (
        f"one click must set `orthographic` and light the button: {out['afterOne']}"
    )
    assert out["followed"] == "false", (
        "the toggle did not follow a projection set from elsewhere — it is "
        f"holding its own answer rather than reading `view` (§ 8.5): {out['followed']}"
    )
    assert out["afterLie"] == {"store": False, "shown": "false"}, (
        "with the store at `true` and the attribute lying `false`, the click "
        "must still flip the STORE to false. It did not, which means the next "
        "value was computed from the DOM: `view.set` then deduped the write, "
        f"nothing fired, and the toggle is now stuck: {out['afterLie']}"
    )


def test_the_speed_box_sets_playback_and_shows_what_playback_took(app_at, pairs):
    """§ 8.5: "None of them holds a fact of its own." § 9.2: the handle exposes
    what a viewer DOES, not the knobs it does it with.

    Speed used to live in the `<input>` and nowhere else, with `mount.js`
    keeping a private `fps` it would accept through `play({fps})`. Two partial
    homes, neither authoritative — and they disagreed: the box displayed
    § 1.1's 150 ms while the timer started at `DEFAULT_FPS = 12`, 83 ms.

    Now the handle owns it in the module's own unit, and the box is a control
    over it like any other: it sets, then shows what was taken.
    """
    out = _run(app_at, pairs,
        """
        const { host, viewer } = await mounted();
        const card = host.querySelector(".molviewer-card");
        const box = card.querySelector(".molviewer-frames-speed-input");
        const type = (v) => { box.value = String(v); box.dispatch("change", { target: box }); };

        const onOpening = { shown: box.value, held: viewer.getSpeed(),
                         min: box.min, max: box.max };

        type(500);
        const afterTyping = { shown: box.value, held: viewer.getSpeed() };

        // The clamp is the HANDLE's, so it holds for every caller — and the box
        // settles to what playback actually took, not to what was typed.
        type(99999);
        const clampedHigh = { shown: box.value, held: viewer.getSpeed() };
        type(1);
        const clampedLow = { shown: box.value, held: viewer.getSpeed() };

        // Nonsense leaves the speed alone rather than stopping the timer dead.
        viewer.setSpeed("not a number");
        const afterNonsense = viewer.getSpeed();

        // The knob is gone: play() takes no arguments.
        const playArity = viewer.play.length;

        console.log(JSON.stringify({
            onOpening, afterTyping, clampedHigh, clampedLow, afterNonsense, playArity,
        }));
        """
    )
    assert out["onOpening"] == {"shown": "150", "held": 150, "min": "20", "max": "3000"}, (
        "the box must open on what playback is set to, within § 1.1's range — "
        f"not on a number written into the control: {out['onOpening']}"
    )
    assert out["afterTyping"] == {"shown": "500", "held": 500}, (
        f"typing a speed must reach the handle: {out['afterTyping']}"
    )
    assert out["clampedHigh"] == {"shown": "3000", "held": 3000}, (
        "§ 1.1 caps the speed at 3000 ms and the HANDLE must enforce it, then "
        f"the box must show what was actually taken: {out['clampedHigh']}"
    )
    assert out["clampedLow"] == {"shown": "20", "held": 20}, (
        f"§ 1.1 floors the speed at 20 ms: {out['clampedLow']}"
    )
    assert out["afterNonsense"] == 20, (
        f"nonsense must leave the speed alone, not zero the timer: {out['afterNonsense']}"
    )
    assert out["playArity"] == 0, (
        "`play` must take no arguments — `play({fps})` published the timer's own "
        f"parameter and let a caller run at a speed the bar never showed: {out['playArity']}"
    )


def test_the_slowest_setting_really_is_the_slowest_setting(app_at, pairs):
    """§ 1.1 offers 20–3000 ms per frame. The top of that range did not work.

    Speed was carried as frames per second, and the guard against a zero rate
    — `Math.max(1, fps)` — also capped the SLOW end at 1 fps. 3000 ms is
    0.33 fps, so the contract's slowest setting played at 1000 ms: three times
    too fast, with nothing on screen to say so. Carrying milliseconds instead
    removes the division and the floor together.

    1500 ms over a 1200 ms window separates the two cleanly and without a
    stopwatch's flakiness: correctly, the interval has not elapsed even once,
    so the frame CANNOT have moved. Under the old cap it fires at 1000 ms and
    moves once. `setInterval` never fires early, so a loaded machine can only
    make the count lower — and it is already zero.
    """
    out = _run(app_at, pairs,
        """
        const { viewer } = await mounted();
        await opened(viewer.data, "H2");
        viewer.data.reloadFrames([[[0,0,0],[1,0,0]], [[2,0,0],[3,0,0]]]);

        let moved = 0;
        viewer.data.onFrameChange(() => { moved += 1; });
        viewer.setSpeed(1500);
        viewer.play();
        await new Promise(r => setTimeout(r, 1200));
        viewer.pause();

        console.log(JSON.stringify({ moved, held: viewer.getSpeed() }));
        """
    )
    assert out["held"] == 1500, f"1500 ms is inside § 1.1's range: {out['held']}"
    assert out["moved"] == 0, (
        f"the frame moved {out['moved']} time(s) in 1200 ms at a setting of "
        "1500 ms per frame — it cannot have, unless playback is running faster "
        "than it was told. That is the fps floor capping the slow end at 1000 ms"
    )


def test_a_read_only_viewer_hides_the_control_the_gate_would_swallow(app_at, pairs):
    """§ 9.4: "A control that would do nothing should not be offered … MolView
    hides the ones it draws — the label box, the edit operations."

    "The gate is the contract; the hiding is courtesy, and it may never be the
    only thing standing between a read-only viewer and a changed structure" — so
    this test checks the hiding, and the model tests check the gate.
    """
    out = _run(app_at, pairs,
        """
        async function panelFor(mode) {
            const host = globalThis.__makeHost();
            // Each its own owner, so neither reads the other's saved work.
            const viewer = await mount(host, ws,
                                       { owner: mode || "editable", mode });
            await opened(viewer.data, "H2");
            const card = host.querySelector(".molviewer-card");
            return {
                assignHidden: card.querySelector(".molviewer-selection-assign").hidden,
                isolateOffered: card.querySelector(".molviewer-selection-mode-option") !== null,
            };
        }
        console.log(JSON.stringify({
            editable: await panelFor(undefined),
            readonly: await panelFor("readonly"),
        }));
        """
    )
    assert out["editable"]["assignHidden"] is False
    assert out["readonly"]["assignHidden"] is True, (
        "a read-only viewer must not offer the label box — the gate would "
        "swallow it, and a button that silently does nothing is a bad answer"
    )
    assert out["readonly"]["isolateOffered"] is True, (
        "isolate is NOT an edit (§ 9.4) — a read-only viewer isolates freely"
    )


def test_loading_a_structure_reaches_the_drawing(app_at, pairs):
    """The first attempt's worst bug, guarded.

    A rename left `mount` asking for a factory the module no longer published,
    and the guard around it turned a missing factory into a no-op — so EVERY
    VIEWER MOUNTED AND THEN NEVER DREW. It was invisible to every node test in
    the suite, because they all stubbed the engine.

    This is the cheapest check that the wiring is continuous: load a structure
    through the public door and assert the frames arrived at the bottom. It does
    not replace the browser (§ 13.2's third level) — nothing here proves anything
    LOOKS right — but it does prove the chain is joined.
    """
    out = _run(app_at, pairs,
        """
        globalThis.__resetDrawn();
        const { viewer } = await mounted();
        await opened(viewer.data, "H2");
        await waitForDrawing(() => globalThis.__drawnNames().includes("addModelsAsFrames"),
                    "addModelsAsFrames after a load");
        const afterLoad = globalThis.__drawnNames().slice();

        viewer.data.reloadFrames([[[0,0,0],[1,0,0]], [[5,0,0],[6,0,0]]]);
        viewer.data.setCurrentFrame(1);

        console.log(JSON.stringify({
            drewOnLoad: afterLoad.includes("addModelsAsFrames"),
            swapped: globalThis.__countDrawn("setFrame") > 0,
            painted: globalThis.__countDrawn("render") > 0,
            styled: globalThis.__countDrawn("setStyle") > 0,
            fitted: globalThis.__countDrawn("zoomTo") > 0,
        }));
        """
    )
    assert out["drewOnLoad"] is True, (
        "a structure was loaded and nothing reached the drawing — this is the "
        "mount-but-never-draw failure, and it is what every stubbed test misses"
    )
    assert out["styled"] is True, "the structure was drawn with no style applied"
    assert out["fitted"] is True, (
        "the camera must be fitted to the structure on load (§ 9.6)"
    )
    assert out["swapped"] is True, "scrubbing did not reach the drawing"
    assert out["painted"] is True, "nothing was ever painted"


# ---------------------------------------------------------------------------
# § 9.2 — what leaves through the handle is narrower than the module
# ---------------------------------------------------------------------------

def test_the_handle_hands_out_surfaces_not_the_stores(app_at, pairs):
    """User, 2026-08-31: *"why would you expose all internal when there is no
    need for outside user to have them?"*

    `mount` returns `data`, and a tab is not the module.  "Reads are open, and
    the only writes that leave are the ones a consumer was found to need"
    (§ 9.2a): the selection's reads and one write, a switch -- picking,
    filtering and labelling are the panel's.  And a door with a ROUTER never
    leaves: a pick is written by `pickAtom`, which decides
    measuring-vs-selecting, so `toggle` must not be reachable beside it.
    """
    out = _run(app_at, pairs, """
        const { viewer } = await mounted();
        console.log(JSON.stringify({
            select:     Object.keys(viewer.data.selection).sort(),
            selToggle:  typeof viewer.data.selection.toggle,
            measToggle: typeof viewer.data.measurement.toggle,
            measAdopt:  typeof viewer.data.measurement.adopt,
            measure:    Object.keys(viewer.data.measurement).sort(),
            // the doors a consumer was found to need still work
            hasGet:     typeof viewer.data.selection.get,
            hasSwitch:  typeof viewer.data.selection.setSwitch,
            hasViewSet: typeof viewer.data.view.set,
            // and everything else on the model still passes through
            hasApplyOp: typeof viewer.data.applyOp,
            hasInstall: typeof viewer.data.installMolecule,
            hasPick:    typeof viewer.data.pickAtom,
        }));
    """)
    assert out["select"] == ["get", "getState", "setSwitch", "subscribe"], (
        "the selection hands a tab a write no consumer needs -- the panel's "
        f"picking, filtering and labelling (§ 9.2a): {out['select']}"
    )
    assert out["selToggle"] == "undefined", (
        "`selection.toggle` is reachable from a tab — a caller can write a pick "
        "without `pickAtom`, so the measuring-vs-selecting rule never runs"
    )
    assert out["measToggle"] == "undefined"
    assert out["measAdopt"] == "undefined"
    assert out["measure"] == ["clear", "getState", "positions",
                              "setActive", "subscribe"]
    for door in ("hasGet", "hasSwitch", "hasViewSet", "hasApplyOp",
                 "hasInstall", "hasPick"):
        assert out[door] == "function", f"{door} stopped passing through"


# ---------------------------------------------------------------------------
# § 11.6 — the ruler's marks carry the ORDER
# ---------------------------------------------------------------------------

def test_a_pick_reaches_the_drawing_as_a_mark_then_an_arrow(app_at, pairs):
    """The whole chain, end to end: a click goes through `pickAtom`, the engine
    derives the marks, and the sealed layer draws them — one pick a mark, two
    an arrow running first→second (§ 11.6).

    The road's H2: two atoms, and the three-pick chain is covered where the
    drawing layer is driven directly (`test_molview_3dmol_embed.py`).  Its
    atoms differ along z alone, so the arrow's ends are read whole.
    """
    out = _run(app_at, pairs, """
        const { viewer } = await mounted();
        await opened(viewer.data, "H2");
        await waitForDrawing(() => globalThis.__lastDrawn("addModelsAsFrames"),
                             "the structure never reached the window");
        const frame = viewer.data.getFrameAllAtoms(viewer.data.currentFrame());
        viewer.data.measurement.setActive(true);

        globalThis.__resetDrawn();
        viewer.data.pickAtom(1);
        const one = { arrows: globalThis.__countDrawn("addArrow"),
                      marks:  globalThis.__countDrawn("addSphere") };

        globalThis.__resetDrawn();
        viewer.data.pickAtom(0);
        const arrow = globalThis.__lastDrawn("addArrow");
        const at = (p) => p ? [p.x, p.y, p.z] : null;
        console.log(JSON.stringify({
            one,
            twoArrows: globalThis.__countDrawn("addArrow"),
            start: arrow ? at(arrow.args[0].start) : null,
            end:   arrow ? at(arrow.args[0].end)   : null,
            atom1: frame[1], atom0: frame[0],
        }));
    """)
    assert out["one"]["arrows"] == 0, "one pick has no direction to draw"
    assert out["one"]["marks"] >= 1, "...but it is marked, or the pick is invisible"
    assert out["twoArrows"] == 1, "the second pick makes it an arrow"
    assert out["atom1"] != out["atom0"], "two atoms in one place show no order"
    assert (out["start"], out["end"]) == (out["atom1"], out["atom0"]), (
        f"the arrow runs {out['start']} -> {out['end']}, but atom 1 was picked "
        f"FIRST (at {out['atom1']}) and atom 0 second (at {out['atom0']}) — the "
        f"arrow must follow the click order, which is what it exists to show"
    )


def test_a_pick_that_is_not_drawn_breaks_the_chain(app_at, pairs):
    """§ 11.6: "a pick that is not on screen costs the arrows, not their
    correctness" -- under isolate a picked atom may not be drawn, and joining
    the two that are would assert a step the person never made; a broken
    chain marks what is visible.

    THE SILENT FAILURE: the hidden pick dropped before the drawing sees the
    chain, so an arrow runs from the first pick to the third.

    The road's water: its first and last atoms selected and isolated, then
    all three picked in order, the middle one not drawn.
    """
    out = _run(app_at, pairs, """
        const { viewer } = await mounted();
        await opened(viewer.data, "water");
        await waitForDrawing(() => globalThis.__lastDrawn("addModelsAsFrames"),
                             "the structure never reached the window");
        viewer.data.pickAtom(0);
        viewer.data.pickAtom(2);
        globalThis.__resetDrawn();
        viewer.data.selection.setSwitch("isolate", true);
        await waitForDrawing(() => globalThis.__lastDrawn("addModelsAsFrames"),
                             "isolating never redrew the window");
        viewer.data.measurement.setActive(true);
        viewer.data.pickAtom(0);
        viewer.data.pickAtom(1);
        globalThis.__resetDrawn();
        viewer.data.pickAtom(2);
        console.log(JSON.stringify({
            picks:  viewer.data.measurement.getState().picks,
            arrows: globalThis.__countDrawn("addArrow"),
            marks:  globalThis.__countDrawn("addSphere"),
        }));
    """)
    assert out["picks"] == [0, 1, 2], f"the picks did not land: {out['picks']}"
    assert out["arrows"] == 0, (
        "an arrow joins the first and third picks across the one not drawn -- "
        "a step the person never made")
    assert out["marks"] >= 2, "the two picks on screen are not marked"


#: (what the person picked before the structure arrived, what the Assign
#: chooser shows after): a default is nobody's choice -- it follows the
#: offered list when the kind's labels arrive with the structure -- and a
#: pick is kept (`web/molview.md`, *Where a label can be chosen*).
CHOOSER_ROWS = [
    (None, KIND_LABELS[0]),
    ("interface", "interface"),
]


@pytest.mark.parametrize("picked, shown", CHOOSER_ROWS,
                         ids=["no-pick-follows", "a-pick-stays"])
def test_both_choosers_follow_the_labels_a_structure_arrives_with(
        app_at, pairs, picked, shown):
    """THE SILENT FAILURE (2.65.0, the round reviews): the kind's labels
    arrive after the first draw at mount, and the Assign chooser kept
    MolView's first name as if someone had chosen it, while the filter's
    `by label` row, opened on an empty viewer, kept MolView's two -- two
    controls disagreeing about what exists.

    Category: API -- the module in Node, the app's own routes answering."""
    out = _run(app_at, pairs,
        """
        const { host, viewer } = await mounted();
        chooseEditor(host, "Filter");
        const card = host.querySelector(".molviewer-card");
        const chooser = card.querySelector(".molviewer-selection-assign-select");
        const picked = PICKED;
        if (picked) {
            chooser.value = picked;
            chooser.dispatch("change", { target: chooser });
        }
        card.querySelector(".molviewer-selection-add-filter-row").click();
        const kindOf = () => card.querySelector(".molviewer-filter-kind");
        kindOf().value = "by_label";
        kindOf().dispatch("change", { target: kindOf() });
        const filterOffered = () => card.querySelector(".molviewer-filter-text")
            .children.map(o => o.value).filter(Boolean);
        const before = filterOffered();
        await opened(viewer.data, "H2");
        console.log(JSON.stringify({
            before, after: filterOffered(), shown: chooser.value,
            assignOffered: chooser.children.map(o => o.value).filter(Boolean),
        }));
        """, PICKED=picked
    )
    # Before a structure, MolView's own alone: the kind's labels and the held
    # ones come with the structure (§ 6.6).
    assert out["before"] == ["interface"], out
    assert out["after"] == out["assignOffered"], out
    assert out["after"][:len(KIND_LABELS)] == KIND_LABELS, out
    assert out["shown"] == shown, out
