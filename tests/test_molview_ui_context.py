"""The view context (molview.md § 11.2b) — run, not described.

A viewer MOUNTED as a page mounts it (`molview_host.mount`): the real
model, the real lane wired by the mount itself, the real sealed layer, against
the app's own routes and the real workspace, in one browser tab on Node's own
storage (`support.node_esm.served`, `tab_storage`; `molview.md` § 13.1).  The two
stand-ins are for what node cannot run (`process/testing.md` § 3b): the
drawing library (WebGL, `support/molview_3dmol_standin.js` -- a person's drag
on its window is `__dragCamera`) and a page's DOM
(`support/molview_dom_standin.js`).  What these pin:

  1. looking is never changing — a lane write raises no badge and rewrites
     no draft but its own (the user's rule, verbatim: "not a change of
     data");
  2. the round trip — switches, style, frame, the ruler's on/off and camera
     come back;
  3. the match guard — a different structure gets the preferences but
     never the pose, the frame, or the selection — the same molecule
     listed in another order among them;
  4. selection ownership — the truth lane owns it where one exists, the
     ui lane carries it only for read-only viewers;
  5. ordering — the context applies AFTER a draft restore's view.reset(),
     not under it.

Each structure is a pair on disk, written as the road writes one, opened by
path.  A viewer reopened is a second session in the same browser tab, as a
page reloaded is.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from support import molview_page
from support.road import saved_by_name

SUPPORT = Path(__file__).parent / "support"

#: The two stand-ins, for what node cannot run (the module's docstring).
STAND_INS = ((SUPPORT / "molview_3dmol_standin.js").read_text()
             + (SUPPORT / "molview_dom_standin.js").read_text())


@pytest.fixture(scope="module")
def pairs(isolated_projects_root_module):
    """The structures the tests open, by name -- the road's own
    (`support.road`), each saved as the road saves one: its H2 and its water,
    each also as a three-frame set so a frame has somewhere to be
    (`Structure.with_frames`, the door the road's own frame sets use -- theirs
    move a transport bridge, which these have none of), its CO2 (O O C), as
    a three-frame set too, and the same molecule listed C O O (the order
    `CO2_HELD_FIRST` names), saved as a molecule of its own in the user
    order -- the lane's match reads its elements and its frame count, not
    which atom is held -- and the same O O C as an engine's own copy, its
    stated order the one thing apart."""
    import numpy as np
    from support.road import CO2, CO2_HELD_FIRST, H2, WATER, road_structure
    root = isolated_projects_root_module

    def framed(spec):
        s = road_structure(spec)
        return s.with_frames(np.array([s.positions + 0.01 * f
                                       for f in range(3)]))
    order = CO2_HELD_FIRST["sorted_to_original"]
    coo = {"elements": [CO2["elements"][i] for i in order],
           "positions": [CO2["positions"][i] for i in order],
           "cell": CO2["cell"]}
    # THE SAME ELEMENTS IN THE SAME SEQUENCE, LISTED IN AN ENGINE'S ORDER: the
    # road's CO2 with an oxygen held, sorted held-first as a vibration's decks
    # are -- O O C still -- written as the product writes an engine's copy,
    # its order record beside it (`StructureCodec.write(..., engine_record=
    # True)`, `model/overview.md` § 2.2a; a pair in the user order is refused
    # in an engine's order).
    from molbuilder.workingcopy_structure import StructureCodec
    from support.road import co2_in_engine_order
    listed = co2_in_engine_order(held=[1])
    assert list(listed.elements) == list(CO2["elements"]), listed.elements
    engine = root / "P" / "structure" / "ooc-engine.xyz"
    StructureCodec().write(listed, engine, engine_record=True)
    return {**saved_by_name(root, {
                "two": H2, "three": WATER,
                "two framed": framed(H2), "three framed": framed(WATER),
                "O O C": CO2, "O O C framed": framed(CO2), "C O O": coo}),
            "O O C, an engine's order": str(engine)}


#: This file's own page script, after MolView's page with its workspace
#: (`support.molview_page`): a viewer mounted as a page mounts it, the lane
#: wired by the mount.  ``session(opts)`` -- ``opts.owner``, ``opts.mode`` --
#: answers ``{data, off}``: the handle's ``data``, and closing the viewer.
#: ``pointedAt(pose)`` -- whether the window's camera was pointed at ``pose``
#: since the session opened, as the library was told (`setView`).
LANE = """
async function session(opts) {
    const o = opts || {};
    const viewer = await mount(globalThis.__makeHost(), ws,
                               { owner: o.owner || "s", mode: o.mode });
    globalThis.__resetDrawn();
    return { data: viewer.data, off: () => viewer.dispose() };
}
const pointedAt = (pose) => globalThis.__drawn.some((c) =>
    c.name === "setView" && JSON.stringify(c.args[0]) === JSON.stringify(pose));
/* The structure reached the window -- its rebuild ran, and the camera
 * actions held during it with it (molview.md § 10.9) -- and the wire is quiet.
 * Waits on the condition, never on a time of its own. */
async function drawn() {
    for (let i = 0; i < 200; i++) {
        if (globalThis.__drawn.some((c) => c.name === "addModelsAsFrames")) {
            await __quiet();
            return;
        }
        await new Promise((r) => setTimeout(r, 5));
    }
    throw new Error("the structure never reached the window");
}
"""


def _run(app_at, pairs, snippet: str, **given):
    """The test's script on MolView's page with its workspace and the view
    lane on a model (`support.molview_page`, :data:`LANE`); ``given`` --
    values worked out here, as constants of the same names."""
    return molview_page.run(app_at, pairs, LANE + snippet, workspace=True,
                            globals_js=STAND_INS, given=given)


def test_looking_is_never_changing(app_at, pairs):
    """A lane write raises no badge and rewrites no draft but its own -- the
    timeline cannot even see it (the module holds no reference to the
    history): after a look changes, the one write on the wire is the lane's
    draft, which reads back as the look."""
    out = _run(app_at, pairs, """
        const one = await session();
        await opened(one.data, "two");
        await settled();
        const before = writes().length;

        one.data.selection.setSwitch("showCell", true);
        one.data.view.set("style", "sphere");
        await settled();

        const sent = writes().slice(before).map((c) => c.body.data);
        const lane = await ws.readDraft("s:ui");
        console.log(JSON.stringify({
            sent, lane,
            badge: one.data.uncommitted,
            at: one.data.state_index,
        }));
        """)
    assert len(out["sent"]) == 1, (
        f"a look change wrote {len(out['sent'])} times — the draft and the "
        f"points are the truth's, and looking is not changing")
    assert out["sent"][0] == out["lane"], (
        "the one write was not the lane's own draft")
    assert out["badge"] is False
    assert out["at"] == 0


def test_the_round_trip_restores_how_you_were_looking(app_at, pairs):
    out = _run(app_at, pairs, """
        // A FRAME SET OPENS READ-ONLY (an editable viewer refuses one,
        // § 9.4) -- the Results tab's road, where a frame has somewhere to be.
        const one = await session({ mode: "readonly" });
        await opened(one.data, "three framed");
        await drawn();
        await settled();
        globalThis.__dragCamera(POSE);           // the person turns the camera
        one.data.view.set("style", "sphere");
        one.data.selection.setSwitch("showAxis", true);
        one.data.selection.setSwitch("forceScale", 2);
        one.data.setCurrentFrame(2);
        one.data.measurement.setActive(true);
        await settled();
        one.off();

        const two = await session({ mode: "readonly" });
        await opened(two.data, "three framed");
        await drawn();
        const state = two.data.selection.getState();
        console.log(JSON.stringify({
            style: two.data.view.get().style,
            axis: state.showAxis,
            scale: state.forceScale,
            frame: two.data.currentFrame(),
            measuring: two.data.measurement.getState().active,
            pointed: pointedAt(POSE),
            badge: two.data.uncommitted,
        }));
        """, POSE=[1, 2, 3, 4, 5, 6, 7, 8])
    assert out["style"] == "sphere"
    assert out["axis"] is True and out["scale"] == 2
    assert out["frame"] == 2, "the displayed frame did not come back"
    assert out["measuring"] is True, "the ruler's on/off did not come back"
    assert out["pointed"] is True, (
        "the pose was not put back on a matching structure"
    )
    assert out["badge"] is False, "restoring a look raised the badge"


def test_a_different_structure_gets_the_preferences_never_the_pose(app_at,
                                                                   pairs):
    """§ 11.2b's guard: style and switches are the user's standing
    preferences; the camera, the frame and the selection belonged to a
    structure, and a stale pose can leave a molecule off-screen."""
    out = _run(app_at, pairs, """
        // A frame set opens read-only.
        const one = await session({ mode: "readonly" });
        await opened(one.data, "two framed");
        await drawn();
        await settled();
        globalThis.__dragCamera(POSE);           // the person turns the camera
        one.data.view.set("style", "sphere");
        one.data.setCurrentFrame(2);
        await settled();
        one.off();

        const two = await session({ mode: "readonly" });
        await opened(two.data, "three framed");
        await drawn();
        console.log(JSON.stringify({
            style: two.data.view.get().style,
            pointed: pointedAt(POSE),
            frame: two.data.currentFrame(),
        }));
        """, POSE=[9, 9, 9, 9, 9, 9, 9, 9])
    assert out["style"] == "sphere", "the standing preference must carry over"
    assert out["pointed"] is False, (
        "a pose was applied onto a different structure")
    assert out["frame"] == 0


def test_selection_rides_the_lane_only_where_no_truth_lane_exists(app_at,
                                                                  pairs):
    out = _run(app_at, pairs, """
        // READ-ONLY: the lane carries the selection home.
        const ro1 = await session({ owner: "ro", mode: "readonly" });
        await opened(ro1.data, "two");
        await settled();
        ro1.data.pickAtom(1);
        await settled();
        ro1.off();
        const ro2 = await session({ owner: "ro", mode: "readonly" });
        await opened(ro2.data, "two");

        // EDITABLE: the draft owns the selection; the lane must not fight it.
        const ed1 = await session({ owner: "ed" });
        await opened(ed1.data, "two");
        await settled();
        ed1.data.pickAtom(0);
        ed1.data.pickAtom(1);
        await settled();
        ed1.off();
        const uiSlot = await ws.readDraft("ed:ui");

        console.log(JSON.stringify({
            roSelection: ro2.data.selection.get(),
            editableLaneCarries: "selection" in (uiSlot || {}),
        }));
        """)
    assert out["roSelection"] == [1], (
        "a read-only viewer's selection did not survive — it has no other "
        "way home"
    )
    assert out["editableLaneCarries"] is False, (
        "the lane carries a selection beside a truth lane that owns it — "
        "two lanes restoring one fact is the drift § 5.2 forbids"
    )


def test_the_context_applies_after_a_draft_restore_not_under_it(app_at,
                                                                 pairs):
    """§ 11.2b's ordering sentence: a draft's own restore calls
    `view.reset()` after its settle announces; the context must land on
    top of that, or the style comes back only to be reset."""
    out = _run(app_at, pairs, """
        const one = await session();
        await opened(one.data, "two");
        await settled();
        one.data.view.set("style", "sphere");
        await settled();
        one.off();

        // A reopened page: a FRESH viewer adopts the draft (load(0) calls
        // view.reset()), and the context must still win the ordering.
        const two = await session();
        const adopted = await two.data.load(0);
        await __quiet();
        console.log(JSON.stringify({
            adopted: adopted !== null && adopted !== undefined,
            style: two.data.view.get().style,
        }));
        """)
    assert out["adopted"] is True
    assert out["style"] == "sphere", (
        "the draft's view.reset() landed AFTER the context — the ordering "
        "§ 11.2b states is broken"
    )


@pytest.mark.parametrize("now, restored", [
    pytest.param("O O C", [2], id="the structure it was made on: put back"),
    pytest.param("C O O", [],
                 id="the same molecule, its elements in another order"),
    pytest.param("O O C framed", [],
                 id="the same elements, as a frame set"),
    pytest.param("O O C, an engine's order", [],
                 id="the same elements in the same sequence, an engine's order"),
])
def test_a_selection_is_put_back_only_on_the_structure_it_was_made_on(
        app_at, pairs, now, restored):
    """§ 11.2b's `match`: an atom index holds only against the structure it
    was made on (`model/overview.md` § 2.1), so the read-only viewer's
    selection comes back only where the elements, in order, and the order
    the structure is listed in are the ones it was made on.  The silent
    failure: a selection made on the user's pair put back onto a run's own
    file of the same molecule, as many atoms listed in the engine's order --
    other atoms selected, and the transport report asking their PDOS -- the
    last row the match on the stated order alone, the elements' sequence the
    same."""
    out = _run(app_at, pairs, """
        const one = await session({ owner: "m", mode: "readonly" });
        await opened(one.data, "O O C");
        await settled();
        one.data.pickAtom(2);
        await settled();
        one.off();
        const two = await session({ owner: "m", mode: "readonly" });
        await opened(two.data, NOW);
        console.log(JSON.stringify({ selection: two.data.selection.get() }));
        """, NOW=now)
    assert out["selection"] == restored, out
