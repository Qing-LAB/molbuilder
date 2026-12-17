"""The renderEngine — every test derived from ``docs/web/molview.md``, never from
the source it checks (§ 13).

The rules guarded here, by § 13.3's rows:

    § 10.5  the cost matches what changed; the choice never consults the atom count
    § 10.4  playing does not re-process
    § 10.1, § 8.5  a drawing setting derives nothing; a switch and a drawing
            setting cost different things
    § 10.3  the two triads; the cell box and the axes are worked out once; cell
            geometry and cell visibility travel separately
    § 10.8  rule 5 -- an append leaves the displayed frame where it was
    § 10.9  nothing is lost during a rebuild; the cover reaches the screen
            before the work, and only a rebuild raises it
    § 10.10 the offered frames are drawable
    § 9.7   the renderEngine answers nothing
    § 9.6   the camera is fitted on load and on Reset, and at no other moment
    § 6.7a  an empty window is drawn, its triad handed down

Level 2 of § 13.2: boundary behaviour.  The engine is assembled as
`mount.js` assembles it: over the REAL sealed layer (`3dmol-embed.js`), the
data source the REAL model (`createModel`, through the page's host,
`support.molview_page`), the drawing settings seeded and followed.  THE
SERVER IS THE APP'S OWN (`support.node_esm.served`, `molview.md` § 13.1): each
structure a pair on disk, saved by the road's saver (`support.road`) and
opened by path through `/api/build/load`; a cell edit goes to
`/api/structure/periodicity`, an operation to `/api/modify/*`.  Frames and
forces a run delivers come through the doors that deliver them, computed
from the atoms the viewer holds.  A test asks the engine what a change cost
(`__costs()`, its own record of its instructions) and the drawing what work
it was handed.

STAND-INS STAY ONLY FOR WHAT NODE CANNOT RUN (`process/testing.md` § 3b):

  * the drawing library (`support/molview_3dmol_standin.js`): 3Dmol needs
    WebGL.  It records what it is told, in a record of its own (`__drawn`).
  * a DOM (`support/molview_dom_standin.js`), for the two tests of the cover
    only: the cover is the card's (`mount.js` builds it), so those two mount a
    viewer as a page mounts one.

And ONE hook, in the one test whose need it is: a drawing that comes back
short of what it was handed (§ 10.10), which node cannot cause.
"""
from __future__ import annotations

import json

from pathlib import Path

import numpy as np
import pytest

from support import molview_page
from support.node_esm import LIB
from support.road import (H2, WATER, road_structure, saved_by_name,
                          water_in_vacuum, water_with_an_assigned_origin)

MODULE_DIR = LIB / "molview"
ENGINE = MODULE_DIR / "render-engine.js"
EMBED = MODULE_DIR / "3dmol-embed.js"
SUPPORT = Path(__file__).parent / "support"
#: The drawing library's stand-in: what node cannot run (WebGL).
LIBRARY = (SUPPORT / "molview_3dmol_standin.js").read_text()
#: ...and a DOM, for a viewer mounted as a page mounts one.
DOM = (SUPPORT / "molview_dom_standin.js").read_text()

ATOMS = len(WATER["elements"])
#: The corner a person sets on the road's water through the Cell page
#: (`box_corner`, `model/structure-periodicity.md` § 6.2): its typed 10 Å box
#: from here holds the molecule.
CORNER = [1.0, 1.0, 1.0]
#: The corner the road's water arrives with, its origin assigned by the Cell
#: page's own op (`support.road.water_with_an_assigned_origin`), and the one a
#: person moves it to.
ASSIGNED = [-3.0, -3.0, -3.0]
MOVED = [-4.0, -4.0, -4.0]


def _water_box(per_edge: int):
    """The road's water, ``per_edge`` cubed copies of it 3 Å apart in a box
    that holds them -- the molecule the road's own, many times over, built
    by the road's one builder (`support.road.road_structure`)."""
    at = np.asarray(WATER["positions"]) - WATER["positions"][0]
    seats = [np.array([i, j, k]) * 3.0 + 2.0 for i in range(per_edge)
             for j in range(per_edge) for k in range(per_edge)]
    return road_structure({
        "elements": WATER["elements"] * len(seats),
        "positions": np.concatenate([at + s for s in seats]).tolist(),
        "cell": [3.0 * per_edge + 4.0] * 3})


@pytest.fixture(scope="module")
def pairs(isolated_projects_root_module):
    """The structures the tests open, by name -- the road's own
    (`support.road`), each saved as the road saves one and opened by path:
    its H2 and its water (a typed 10 Å box, an Automatic origin); the water
    with its origin assigned at :data:`ASSIGNED` by the Cell page's own op;
    the water as a molecule that states no box (`water_in_vacuum`, the box the
    server's own); and :func:`_water_box`, over fifteen hundred atoms."""
    return saved_by_name(isolated_projects_root_module, {
        "H2": H2, "water": WATER,
        "water, its origin assigned":
            water_with_an_assigned_origin(ASSIGNED)[1],
        "no box stated": water_in_vacuum(),
        "a water box": _water_box(8),
    })


#: This file's own page script, after MolView's page (`support.molview_page`).
PAGE = f"""
const {{ createRenderEngine }} = await import({json.dumps(ENGINE.as_uri())});
const {{ create }} = await import({json.dumps(EMBED.as_uri())});

/* What a run delivers for the atoms a viewer holds: `frame` moved `dz` Å
 * along z; a force of `fz` along z on each of its atoms; `n` frames after the
 * one it opened with, each 0.1 Å further. */
const shifted = (frame, dz) => frame.map((p) => [p[0], p[1], p[2] + dz]);
const pushed = (frame, fz) => frame.map(() => [0, 0, fz]);
const delivered = (m, n) => Array.from({{ length: n }},
    (_, k) => shifted(m.getFrameAllAtoms(0), 0.1 * (k + 1)));

/* A CONDITION waited for, never a time of the test's own: a rebuild is drawn
 * a turn after the change that asked for it (§ 10.9), and its cover lowered
 * a beat after that. */
async function until(holds, what) {{
    for (let i = 0; i < 400 && !holds(); i++) {{
        await new Promise((r) => setTimeout(r, 5));
    }}
    if (!holds()) throw new Error("never happened: " + what);
}}

/* A VIEWER AS `mount.js` ASSEMBLES ONE, without the card: the sealed layer
 * over the library stand-in, the renderEngine over it, the model attached,
 * and the drawing settings seeded and followed. */
function assembled() {{
    __resetDrawn();
    const embed = create(__makeDrawingHost());
    const engine = createRenderEngine(embed);
    const m = createModel({{}});
    m._attachRenderer(engine);
    engine.drawingChanged(m.view.get());
    m.view.subscribe((settings) => engine.drawingChanged(settings));
    return {{ m, engine, embed }};
}}

/* A change, and the rebuild it asked for drawn: the model hands that turn
 * back to nobody, so the engine's own record of a rebuild done is waited for. */
const rebuilds = (engine) => engine.__costs().filter((c) => c === "rebuild").length;
async function rebuilt(engine, change) {{
    const before = rebuilds(engine);
    await change();
    await until(() => rebuilds(engine) > before, "a rebuild drawn");
}}

/* `name` opened in a viewer so assembled, its load drawn. */
async function viewing(name) {{
    const v = assembled();
    await rebuilt(v.engine, () => opened(v.m, name));
    return v;
}}

/* What a change cost, in § 10.5's bands. */
async function costOf(engine, change) {{
    const n = engine.__costs().length;
    await change();
    return engine.__costs().slice(n);
}}

/* The texts the drawing was asked to label since its record was cleared. */
const labelled = () => __drawn.filter((c) => c.name === "addLabel")
    .map((c) => c.args[0]);
"""


def _run(app_at, pairs, snippet: str, **given):
    """The test's script on MolView's page, the library a stand-in; ``given``
    -- values worked out here from the road's structures, as constants of the
    same names."""
    return molview_page.run(app_at, pairs, PAGE + snippet,
                            globals_js=LIBRARY, given=given)


#: A viewer MOUNTED as a page mounts one, for the cover: the card's own,
#: which only a rebuild raises (§ 10.5).
MOUNTED = """
async function mounted() {
    const host = __makeHost();
    const viewer = await mount(host, ws, { owner: "render-engine" });
    if (!viewer.ok) throw new Error(viewer.error);
    const cover = host.querySelector(".molviewer-window-busy");
    const said = () => cover.querySelector(".molviewer-window-busy-msg").textContent;
    return { m: viewer.data, cover, said };
}
"""


def _run_mounted(app_at, pairs, snippet: str, **given):
    """The test's script on MolView's page with the real workspace, a viewer
    mounted in the DOM stand-in (`support.molview_page`)."""
    return molview_page.run(app_at, pairs, PAGE + MOUNTED + snippet,
                            workspace=True, globals_js=LIBRARY + DOM,
                            given=given)


# ---------------------------------------------------------------------------
# § 10.5 — the cost matches what changed
# ---------------------------------------------------------------------------

def test_each_change_costs_what_the_table_says(app_at, pairs):
    """§ 10.5's table is exhaustive of the changes that reach this pipeline. Each
    row is driven here, through the model's own doors, and its cost asserted.

    The two worth reading twice, because both are easy to get wrong:
      - a CELL EDIT is an overlay refresh, not a rebuild — the atoms did not move
      - a streamed APPEND extends the movie; it is not a reload

    The road's water, a run's frame and forces delivered to it, its box's
    corner set on the Cell page.
    """
    out = _run(app_at, pairs, """
        const { m, engine } = await viewing("water");
        const cost = {};
        cost.append = await costOf(engine, () => m.addFrames(delivered(m, 1)));
        cost.swap = await costOf(engine, () => m.setCurrentFrame(1));
        cost.overlaySwitch = await costOf(engine,
            () => m.selection.setSwitch("showIndex", true));
        cost.cellEdit = await costOf(engine,
            () => m.commitPeriodicityOp("box_corner", CORNER));
        cost.forces = await costOf(engine, () => m.setForces(
            m.getCoordinates().frames.map((f) => pushed(f, 0.5))));
        cost.highlight = await costOf(engine, () => m.selection.adopt([1, 2]));
        cost.isolate = await costOf(engine, () => rebuilt(engine,
            () => m.selection.setSwitch("isolate", true)));
        console.log(JSON.stringify(cost));
        """, CORNER=CORNER)
    assert out["swap"] == ["swap"], "scrubbing must be a frame swap"
    assert out["overlaySwitch"] == ["overlay"], (
        "an overlay switch with the same atoms drawn is an overlay refresh"
    )
    assert out["cellEdit"] == ["overlay"], (
        "a cell edit is an overlay refresh, NOT a rebuild — the atoms did not move"
    )
    assert out["forces"] == ["overlay"]
    assert out["highlight"] == ["overlay"], (
        "the highlight while not isolating is an overlay refresh"
    )
    assert out["append"] == ["append"], (
        "a streamed append extends the movie; it is not a reload"
    )
    assert out["isolate"] == ["rebuild"], (
        "toggling isolate changes the set of drawn atoms, so it rebuilds"
    )


def test_the_axes_and_the_force_arrows_are_drawn_together(app_at, pairs):
    """§ 10.3 lists the overlays as independent things a switch adds, and § 10.11
    says the scene is "a fixed stack of independent layers … no switch can
    corrupt another".

    The axis triad rides the ordinary arrow door carrying its own colours, and
    the drawing has ONE such door — so the two must be composed into a single
    set, not written one after the other. Written in sequence, whichever went
    last erased the other: with both switches on the force arrows disappeared,
    and a frame swap (which re-places the overlays but not the scene) erased the
    axes instead.

    Counting is enough here and is the honest assertion: the question is whether
    both sets survived the same write, not what an arrow looks like.  The
    road's water, two frames and a force on each atom delivered to it.
    """
    out = _run(app_at, pairs, """
        const { m } = await viewing("water");
        m.addFrames(delivered(m, 1));
        m.setForces(m.getCoordinates().frames.map((f) => pushed(f, 0.5)));

        // The arrows on screen after a change: each the library was asked to
        // draw, batched by colour or not, since it last took an arrow shape
        // away -- a write takes the last write's arrows away first.
        const arrowsBy = (change) => {
            __resetDrawn();
            change();
            let from = 0;
            __drawn.forEach((c, i) => {
                if (c.name === "removeShape" && String(c.args[0]).startsWith("arrow")) {
                    from = i + 1;
                }
            });
            return __drawn.slice(from).filter(
                (c) => c.name === "addArrow" || c.name === "addArrow:batched").length;
        };
        console.log(JSON.stringify({
            // Forces alone: one arrow per atom.
            forcesOnly: arrowsBy(() => m.selection.setSwitch("showForces", true)),
            // Both: the three axes ride along with them.
            both: arrowsBy(() => m.selection.setSwitch("showAxis", true)),
            // A swap re-places the overlays — and must not drop the axes doing it.
            afterSwap: arrowsBy(() => m.setCurrentFrame(1)),
            // Axes alone, with the forces switched back off.
            axesOnly: arrowsBy(() => m.selection.setSwitch("showForces", false)),
        }));
        """)
    assert out["forcesOnly"] == ATOMS, "one force arrow per atom"
    assert out["axesOnly"] == 3, "three axes"
    assert out["both"] == ATOMS + 3, (
        f"with both switches on the drawing got {out['both']} arrows, not both "
        f"sets — one write erased the other"
    )
    assert out["afterSwap"] == ATOMS + 3, (
        f"a frame swap dropped one of the two sets: {out['afterSwap']} arrows"
    )


def test_the_cost_never_consults_the_atom_count(app_at, pairs):
    """§ 10.5: "THE COST IS CHOSEN BY WHAT CHANGED, NEVER BY HOW BIG THE SYSTEM
    IS. There is no atom-count threshold and no magic number anywhere in this
    decision", and "a change that adds it has changed the design."

    The same sequence of changes on the road's H2 and on its water copied
    into a box of over fifteen hundred atoms.
    """
    out = _run(app_at, pairs, """
        async function costsFor(name) {
            const { m, engine } = await viewing(name);
            engine.__resetCosts();
            m.addFrames(delivered(m, 1));
            m.setCurrentFrame(1);
            m.selection.setSwitch("showIndex", true);
            m.selection.adopt([0]);
            await rebuilt(engine, () => m.selection.setSwitch("isolate", true));
            return engine.__costs();
        }
        console.log(JSON.stringify({
            tiny: await costsFor("H2"),
            huge: await costsFor("a water box"),
        }));
        """)
    assert out["tiny"] == out["huge"], (
        "the same sequence of changes cost differently at a different atom "
        f"count: {out['tiny']} vs {out['huge']}"
    )
    assert out["tiny"] == ["append", "swap", "overlay", "overlay", "rebuild"]


def test_only_a_rebuild_raises_the_cover(app_at, pairs):
    """§ 10.5's last column: the cover is shown for a rebuild and for nothing
    else. § 10.6: a rebuild "is the only one that raises the cover."

    A viewer mounted as a page mounts one -- the cover is the card's -- the
    road's water loaded into it, then a run's frame and forces, a scrub, a
    switch and a cell edit.  The cover is raised at once when a rebuild is
    asked for and held while it works (§ 10.9), so a cheaper change that
    raised it would leave it up when its door returns.
    """
    out = _run_mounted(app_at, pairs, """
        const { m, cover, said } = await mounted();
        await m.installMolecule({ path: PAIRS["water"] });
        const onLoad = { up: !cover.hidden, said: said() };
        await until(() => cover.hidden && __countDrawn("addModelsAsFrames") === 1,
                    "the load drawn and its cover lowered");

        const raised = {};
        const raisedBy = async (name, change) => {
            await change();
            raised[name] = !cover.hidden;
        };
        await raisedBy("append", () => m.addFrames(delivered(m, 1)));
        await raisedBy("swap", () => m.setCurrentFrame(1));
        await raisedBy("overlay switch", () => m.selection.setSwitch("showIndex", true));
        await raisedBy("cell edit", () => m.commitPeriodicityOp("box_corner", CORNER));
        await raisedBy("forces", () => m.setForces(
            m.getCoordinates().frames.map((f) => pushed(f, 0.5))));
        console.log(JSON.stringify({ onLoad, raised }));
        """, CORNER=CORNER)
    assert out["onLoad"] == {"up": True, "said": "Updating view…"}, (
        f"a rebuild must raise the cover, saying what is happening: {out['onLoad']}"
    )
    assert out["raised"] and not any(out["raised"].values()), (
        f"a swap, an overlay refresh or an append raised the cover: {out['raised']}"
    )


# ---------------------------------------------------------------------------
# § 10.4 / § 10.1 / § 8.5 — what does NOT re-derive
# ---------------------------------------------------------------------------

def test_playing_reloads_nothing(app_at, pairs):
    """§ 13.3: "stepping or playing issues no per-frame derivation; the frames
    were finished at load."

    § 10.4: load once; playing is a frame swap, not a redraw.  Twenty frames
    of the road's water, played to the end and round to the first through the
    one write playback uses (`setCurrentFrame`, § 6.4).
    """
    out = _run(app_at, pairs, """
        const { m, engine } = await viewing("water");
        m.addFrames(delivered(m, 19));
        __resetDrawn();
        engine.__resetCosts();
        for (let f = 1; f <= 20; f++) m.setCurrentFrame(f % 20);
        console.log(JSON.stringify({
            loads: __countDrawn("removeAllModels") + __countDrawn("addModelsAsFrames"),
            costs: engine.__costs(),
            swapped: __drawn.filter((c) => c.name === "setFrame").map((c) => c.args[0]),
        }));
        """)
    assert out["loads"] == 0, (
        "playing reloaded the movie — the frames were finished at load"
    )
    assert out["costs"] == ["swap"] * 20, (
        f"a step of playback cost more than a frame swap: {out['costs']}"
    )
    assert out["swapped"] == list(range(1, 20)) + [0]


def test_an_append_leaves_the_displayed_frame_where_it_was(app_at, pairs):
    """§ 10.8 rule 5: "A user watching frame 12 keeps watching frame 12 while the
    run grows past it."

    Twenty frames of the road's water, frame 12 shown, then five poll ticks
    each delivering one more.
    """
    out = _run(app_at, pairs, """
        const { m } = await viewing("water");
        m.addFrames(delivered(m, 19));
        m.setCurrentFrame(12);
        __resetDrawn();
        for (let k = 0; k < 5; k++) m.addFrames(delivered(m, 1));
        console.log(JSON.stringify({
            moved: __drawn.filter((c) => c.name === "setFrame").map((c) => c.args[0]),
            frame: m.currentFrame(),
        }));
        """)
    assert out["moved"] == [], (
        f"an append moved the displayed frame: {out['moved']}"
    )
    assert out["frame"] == 12


def test_one_menu_two_owners(app_at, pairs):
    """§ 8.5: the View menu writes to two different stores, and § 9.6's question
    is what sorts them — does working out what a frame contains require reading
    this?

    § 13.3: "turning on atom numbers re-derives frames; changing the style does
    not — the rail writes the first, the View menu the second" -- and § 10.1:
    "changing style, radius, background or projection re-derives no frame and
    reloads no movie; the picture changes and the frames do not."

    The menu is one piece of UI. That does not make its contents one kind of
    thing, and the cost is where the difference shows.  The road's water; the
    switch written to the selection store, the four drawing settings to the
    view store, which the drawing follows as a mount wires it.
    """
    out = _run(app_at, pairs, """
        const { m, engine } = await viewing("water");
        engine.__resetCosts();

        // A SWITCH: atom-number labels change what is IN a frame.
        m.selection.setSwitch("showIndex", true);
        const afterSwitch = engine.__costs();

        // THE DRAWING SETTINGS change how the same frame is PAINTED.
        __resetDrawn();
        m.view.set("style", "sphere");
        m.view.set("radius", 2);
        m.view.set("background", "#000000");
        m.view.set("orthographic", true);
        console.log(JSON.stringify({
            afterSwitch,
            afterSetting: engine.__costs(),
            reloaded: __countDrawn("removeAllModels") + __countDrawn("addModelsAsFrames"),
            painted: __drawn.filter((c) => c.name === "setStyle")
                .some((c) => c.args[1] && c.args[1].sphere),
            projected: __drawn.filter((c) => c.name === "setProjection")
                .map((c) => c.args[0]),
        }));
        """)
    assert out["afterSwitch"] == ["overlay"], (
        f"turning on atom numbers must re-derive the overlays: {out['afterSwitch']}"
    )
    assert out["afterSetting"] == ["overlay"], (
        "a drawing setting must cost nothing in § 10.5's bands — it derived "
        f"something: {out['afterSetting']}"
    )
    assert out["reloaded"] == 0, "a drawing setting reloaded the movie"
    assert out["painted"] and out["projected"][-1] == "orthographic", (
        "the drawing settings did not reach the drawing"
    )


# ---------------------------------------------------------------------------
# § 10.9 — nothing is lost during a rebuild
# ---------------------------------------------------------------------------

def test_frames_arriving_mid_rebuild_all_appear_afterwards(app_at, pairs):
    """§ 13.3: "frames that arrive mid-rebuild all appear afterwards", once
    each.

    § 10.9: nothing is held -- the rebuild reads the frames when it runs, so
    every poll tick that arrived is drawn by it; losing one would leave a hole
    in the middle of the run.

    THE SILENT FAILURE: an append replayed after the rebuild that already drew
    its frames draws them again; every later frame then sits at the wrong
    index, and the frame bar shows another step's geometry.  The road's
    water, two frames; the frames reloaded, three poll ticks in the rebuild's
    window and one after it.
    """
    out = _run(app_at, pairs, """
        const { m, engine, embed } = await viewing("water");
        m.addFrames(delivered(m, 1));
        await rebuilt(engine, () => {
            m.reloadFrames(m.getCoordinates().frames);     // a rebuild...
            for (let k = 0; k < 3; k++) m.addFrames(delivered(m, 1));   // ...its window
        });
        m.addFrames(delivered(m, 1));                      // and a poll tick after it
        console.log(JSON.stringify({
            drawn: embed.drawnFrameCount(), master: m.frameCount(),
        }));
        """)
    assert out["drawn"] == out["master"] == 6, (
        f"the drawing holds {out['drawn']} frames of a run of {out['master']}: "
        f"a frame drawn twice, or one lost")


def test_a_seek_and_new_forces_keep_only_the_last(app_at, pairs):
    """§ 13.3: "a seek and a force update keep only the last."

    § 10.9: "only the frame you end on matters", and only the last forces are the
    current answer.  The road's water, ten frames; the frames reloaded, and in
    the rebuild's window three seeks and three sets of forces.
    """
    out = _run(app_at, pairs, """
        const { m, engine } = await viewing("water");
        m.addFrames(delivered(m, 9));
        const frames = m.getCoordinates().frames;
        __resetDrawn();
        engine.__resetCosts();
        await rebuilt(engine, () => {
            m.reloadFrames(frames);
            for (const f of [2, 5, 9]) m.setCurrentFrame(f);
            for (const fz of [0.1, 0.2, 0.3]) {
                m.setForces(frames.map((f) => pushed(f, fz)));
            }
        });
        // The rebuild itself shows the current frame; the replayed seek is the
        // one that follows it.
        console.log(JSON.stringify({
            shown: __drawn.filter((c) => c.name === "setFrame").map((c) => c.args[0]),
            costs: engine.__costs(),
        }));
        """)
    shown = out["shown"]
    assert shown and shown[-1] == 9, (
        f"only the frame the user ended on should be replayed: {shown}"
    )
    assert 2 not in shown and 5 not in shown, (
        f"a superseded seek was replayed: {shown}"
    )
    assert out["costs"].count("swap") == 1 and out["costs"].count("overlay") == 1, (
        f"a superseded seek or set of forces was replayed: {out['costs']}"
    )


def test_a_switch_change_during_a_rebuild_is_not_held(app_at, pairs):
    """§ 10.9: "nothing is held. The rebuild reads the switches WHEN IT RUNS, not
    when it was scheduled — the latest value is the one it should use, so there
    is nothing to replay."

    The road's water; the frames reloaded, atom numbers turned on in the
    rebuild's window.
    """
    out = _run(app_at, pairs, """
        const { m, engine } = await viewing("water");
        __resetDrawn();
        engine.__resetCosts();
        await rebuilt(engine, () => {
            m.reloadFrames(m.getCoordinates().frames);
            m.selection.setSwitch("showIndex", true);    // must be dropped, not queued
        });
        console.log(JSON.stringify({ costs: engine.__costs(), labels: labelled() }));
        """)
    assert out["costs"] == ["rebuild"], (
        f"a switch change during a rebuild was replayed as extra work: "
        f"{out['costs']}"
    )
    assert sorted(out["labels"]) == [str(i + 1) for i in range(ATOMS)], (
        "the rebuild must read the switch value as it stood WHEN IT RAN, so the "
        f"labels turned on mid-rebuild are drawn: {out['labels']}"
    )


def test_a_camera_action_during_a_rebuild_lands_after_the_fit(app_at, pairs):
    """§ 10.9: a camera action -- Reset, "look along this axis", "point the
    camera here" -- arriving during a rebuild is held and lands AFTER the
    rebuild's own fit; only the last survives.

    Silent on the page: a report that opens a junction and asks for the
    side-on view in the same breath got the end-on view (plan § 5x.7 F3).
    The load's rebuild runs in a later turn than the load, so the action
    landed on the drawing being replaced and the load's fit undid it.
    Reading the engine does not show it: the order is across event-loop
    turns, which is what this harness runs.  The road's water opened, and
    two looks asked for the moment the load returns, as a report asks.
    """
    out = _run(app_at, pairs, """
        /* Each fit the drawing was asked for, by the axis it looks along: the
         * library's camera turned from a new window's view -- a quarter turn
         * about y looks along x, about x along y, none along z -- then zoomed
         * (§ 9.6). */
        const fits = () => {
            const along = [];
            let turn = null;
            for (const c of __drawn) {
                if (c.name === "setView") turn = null;
                else if (c.name === "rotate") turn = c.args[1];
                else if (c.name === "zoomTo") {
                    along.push(turn === "y" ? "x" : turn === "x" ? "y" : "z");
                }
            }
            return along;
        };
        const { m, engine } = assembled();
        let during;
        await rebuilt(engine, async () => {
            await m.installMolecule({ path: PAIRS["water"] });
            engine.lookAlong("y");                         // superseded...
            engine.lookAlong("x");                         // ...by the last
            during = fits();
        });
        const afterLoad = fits();
        __resetDrawn();
        engine.resetView();                                // idle: at once, and
        const onReset = fits();                            // along the home axis
        console.log(JSON.stringify({ during, afterLoad, onReset }));
        """)
    assert out["during"] == [], (
        f"a camera action was applied during the rebuild, onto the drawing "
        f"being replaced: {out['during']}"
    )
    assert out["afterLoad"] and all(c == "x" for c in out["afterLoad"]), (
        f"after the load every fit must look along the last axis asked for, "
        f"and nothing may be left end-on: {out['afterLoad']}"
    )
    assert out["onReset"] == ["x"], (
        f"Reset must re-fit along the viewer's home axis, at once when idle: "
        f"{out['onReset']}"
    )


def test_a_full_load_supersedes_a_rebuild_and_drops_what_was_held(app_at, pairs):
    """§ 13.3: "a full load cancels what was queued and supersedes the rebuild."

    § 10.9: anything held "refers to atoms or frames that no longer exist. A full
    load is never itself refused: it is the more authoritative statement about
    what the structure is."  The road's water, two frames; the frames reloaded,
    new forces in that rebuild's window, and the frames reloaded again over
    both.
    """
    out = _run(app_at, pairs, """
        const { m, engine } = await viewing("water");
        m.addFrames(delivered(m, 1));
        const frames = m.getCoordinates().frames;
        __resetDrawn();
        engine.__resetCosts();
        await rebuilt(engine, () => {
            m.reloadFrames(frames);                                  // a rebuild...
            m.setForces(frames.map((f) => pushed(f, 0.5)));          // ...forces held...
            m.reloadFrames(frames);                                  // ...a full load over both
        });
        console.log(JSON.stringify({
            costs: engine.__costs(), loads: __countDrawn("addModelsAsFrames"),
        }));
        """)
    assert "overlay" not in out["costs"], (
        "held forces were replayed after a full load replaced the atoms they "
        f"referred to: {out['costs']}"
    )
    assert out["costs"] == ["rebuild"] and out["loads"] == 1, (
        "the rebuild a full load superseded still drew, so the structure it "
        f"replaced was drawn over the new one: {out}"
    )


def test_the_cover_reaches_the_screen_before_the_work_starts(app_at, pairs):
    """§ 10.9: the cover is the lock, so it has to be VISIBLE while the lock is on.

    THE DEFECT THIS CLOSES, measured on a real page before the fix: the cover was
    raised and lowered 8.8 ms apart with NO task boundary between them. A browser
    only redraws BETWEEN pieces of work, so raising the cover, drawing the
    molecule and lowering it as one piece meant the first chance to redraw came
    after it was already hidden. The sign went up and came down while the door
    was shut.

    WHAT THIS HAD TO ASSERT, and did not on the first attempt. The old test
    checked `setBusy` was CALLED with the right arguments -- true throughout the
    bug, because a call is not a pixel. My replacement checked that a task
    boundary fell somewhere inside the cover's window, which the
    minimum-on-screen wait satisfies ON ITS OWN; it passed with the bug
    deliberately restored. The condition that actually separates them is WHERE
    the boundary falls: between raising the cover and STARTING THE WORK.
    Handing the library the movie is the work.

    A viewer mounted as a page mounts one, the road's water in it; an atom
    picked and only it shown -- the rail's isolate, a rebuild.
    """
    out = _run_mounted(app_at, pairs, """
        const { m, cover, said } = await mounted();
        await opened(m, "water");
        await until(() => cover.hidden && __countDrawn("addModelsAsFrames") === 1,
                    "the load drawn and its cover lowered");
        m.pickAtom(0);
        const before = __countDrawn("addModelsAsFrames");
        // A macrotask can only run BETWEEN pieces of work. Scheduled BEFORE the
        // rebuild starts, so it takes the first boundary that opens up.
        let atBoundary = null;
        setTimeout(() => { atBoundary = {
            covered: !cover.hidden, said: said(),
            workStarted: __countDrawn("addModelsAsFrames") - before,
        }; }, 0);
        m.selection.setSwitch("isolate", true);
        await until(() => cover.hidden && __countDrawn("addModelsAsFrames") > before,
                    "the rebuild drawn and its cover lowered");
        console.log(JSON.stringify({
            atBoundary, worked: __countDrawn("addModelsAsFrames") - before,
        }));
        """)
    assert out["worked"] == 1, "the rebuild never handed the drawing its movie"
    assert out["atBoundary"] is not None, (
        "no task boundary ran during the rebuild at all -- the whole thing is "
        "one piece of work and the browser never gets to draw the cover")
    assert out["atBoundary"]["covered"] and \
        out["atBoundary"]["said"] == "Updating view…", (
            "the boundary fell before the cover was even raised")
    assert out["atBoundary"]["workStarted"] == 0, (
        "the browser's first chance to draw came only AFTER the rebuild work had "
        "started, so the cover cannot have been painted -- raise it, yield to a "
        "real task boundary, THEN work")


# ---------------------------------------------------------------------------
# § 10.10 — keeping the offered frames drawable
# ---------------------------------------------------------------------------

def test_the_offered_frames_are_drawable(app_at, pairs):
    """§ 13.3: "appending to a structure with no movie rebuilds instead of
    extending nothing; a short drawing heals."

    § 10.10: "A drawing found short of the master copy is rebuilt from it" --
    the check is only worth making against something that could disagree;
    asking the copy you just grew how big it is confirms nothing.  And
    "appending where no movie has been drawn becomes a rebuild": appending to
    a movie that does not exist quietly does nothing at all, the case the "is
    there a movie?" question exists to catch.

    THE ONE HOOK, for the one need: a drawing that comes back SHORT of what it
    was handed -- by some of its frames, or by all of them, no movie at all --
    is what both rules exist for, and a failure node cannot cause (the library
    taking fewer frames than it was given: a lost GL context, a parse it gave
    up on).  The narrowest thing that makes it: the library stand-in's movie
    cut by `short.by` frames on each of its next `short.times` loads.

    The road's water, five frames; the frames reloaded into a drawing that
    comes back two short, then into one that comes back with nothing on the
    load and on the heal's retry, and a run's frame arriving after it.
    """
    out = _run(app_at, pairs, """
        const short = { by: 0, times: 0 };
        const makeViewer = globalThis.$3Dmol.createViewer;
        globalThis.$3Dmol.createViewer = function (el, opts) {
            const viewer = makeViewer(el, opts);
            const load = viewer.addModelsAsFrames;
            viewer.addModelsAsFrames = function (text, fmt) {
                load(text, fmt);
                if (short.times > 0) {
                    short.times -= 1;
                    viewer._frames.length = Math.max(0, viewer._frames.length - short.by);
                }
            };
            return viewer;
        };

        const { m, engine, embed } = await viewing("water");
        m.addFrames(delivered(m, 4));
        const frames = m.getCoordinates().frames;

        engine.__resetCosts();
        Object.assign(short, { by: 2, times: 1 });          // two frames short
        await rebuilt(engine, () => m.reloadFrames(frames));
        const healed = {
            costs: engine.__costs(), drawn: embed.drawnFrameCount(), master: m.frameCount(),
        };

        Object.assign(short, { by: frames.length, times: 2 });   // nothing, twice
        await rebuilt(engine, () => m.reloadFrames(frames));
        const lost = embed.hasMovie();

        engine.__resetCosts();
        m.addFrames(delivered(m, 1));                       // a run's frame arrives
        console.log(JSON.stringify({
            healed, lost,
            appended: {
                costs: engine.__costs(), hasMovie: embed.hasMovie(),
                drawn: embed.drawnFrameCount(), master: m.frameCount(),
            },
        }));
        """)
    healed = out["healed"]
    assert healed["costs"].count("rebuild") > 1, (
        "a short drawing must trigger another rebuild rather than being left "
        f"unable to show frames the bar offers: {healed}"
    )
    assert healed["drawn"] == healed["master"] == 5, healed
    assert out["lost"] is False, "the drawing kept a movie it was never given"
    appended = out["appended"]
    assert appended["costs"] == ["rebuild"], (
        f"appending with no movie must become a rebuild: {appended['costs']}"
    )
    assert appended["hasMovie"] is True and \
        appended["drawn"] == appended["master"] == 6, (
            "after the rebuild the drawing must hold every frame the structure "
            f"has: {appended}"
        )


# ---------------------------------------------------------------------------
# § 10.3 — the scene: the two triads, worked out once, the cell's corner
# ---------------------------------------------------------------------------

def test_the_world_triad_and_the_cell_triad_are_on_screen_together(app_at, pairs):
    """The two triads answer different questions and a user needs both at once:
    x/y/z is the frame every coordinate in the file is written in, a/b/c is the
    way the box repeats. On a skewed or rotated cell those are different
    directions, and the angle between them is the thing worth looking at.

    `sceneFor` used to return ONE of them — a/b/c if the structure had a cell,
    x/y/z if it did not — so the world frame vanished the moment a cell appeared
    and there was nothing to compare the cell against.

    Each rides its own switch, so each switch means one thing: "Show axes" is the
    world triad; the cell's own directions belong to the cell and come and go
    with the box they describe (§ 10.3).  The road's water in its 10 Å box,
    then emptied (`clear`): no structure, no cell, no cell triad.
    """
    out = _run(app_at, pairs, """
        const { m, engine } = await viewing("water");
        const seen = { neither: labelled() };               // the load, both off
        const shownBy = async (change) => {
            __resetDrawn();
            await change();
            return labelled();
        };
        seen.axesOnly = await shownBy(() => m.selection.setSwitch("showAxis", true));
        seen.both = await shownBy(() => m.selection.setSwitch("showCell", true));
        seen.cellOnly = await shownBy(() => m.selection.setSwitch("showAxis", false));
        // And with no cell at all there is no cell triad to show, however the
        // cell switch is set — whether there IS one is the structure's business.
        seen.noCell = await shownBy(() => rebuilt(engine, () => m.clear()));
        console.log(JSON.stringify(seen));
        """)
    assert out["neither"] == [], "a triad was drawn with both switches off"
    assert out["axesOnly"] == ["x", "y", "z"], (
        f"'Show axes' must draw the world triad: {out['axesOnly']}"
    )
    assert out["both"] == ["x", "y", "z", "a", "b", "c"], (
        "the two triads must be on screen TOGETHER — one did not replace the "
        f"other: {out['both']}"
    )
    assert out["cellOnly"] == ["a", "b", "c"], (
        f"the cell's triad rides the cell switch, on its own: {out['cellOnly']}"
    )
    assert not set(out["noCell"]) & {"a", "b", "c"}, (
        f"a cell triad was drawn for a structure with no cell: {out['noCell']}"
    )


def test_the_scene_is_worked_out_once_and_follows_the_cell_when_it_changes(
        app_at, pairs):
    """§ 6.5 / § 10.3: the cell box and the axes "are the same for every frame
    unless the cell itself changes, so they are worked out once as scene-level
    data and are not recomputed per frame."

    **What this test can and cannot see.** Deriving the scene once versus four
    hundred times produces the *same* answer, so the saving is a cost and not an
    output — there is nothing at this boundary that tells them apart, and a test
    claiming otherwise would be asserting its own fixture. What IS observable, and
    what holding the scene between frames could break, is the other half of the
    same sentence: *unless the cell itself changes*. A scene held too long is a
    box drawn at the previous structure's corner, which is § 10.3's own failure
    written from the other side.

    So: it stays put across a played trajectory, and it moves for each of the two
    things allowed to move it — a cell edit, and a new structure.  The cell edit
    here moves only the CORNER -- an origin assigned on the Cell page, the
    lattice unchanged (`model/structure-periodicity.md` § 6.2) -- so a scene
    held past it would draw the box at the old corner, the failure named
    above.  The road's water, four hundred frames; then the road's water as a
    molecule that states no box, the box the server's own.
    """
    out = _run(app_at, pairs, """
        // The CELL's triad, which is the one that moves when the cell does; it
        // rides the cell switch beside the box it describes, and alone here
        // (no forces, no world axes) it is every arrow the drawing is handed.
        const arrows = () => __drawn.filter((c) => c.name === "addArrow")
            .map((c) => c.args[0]);
        const lastTriad = () => JSON.stringify(arrows().slice(-3));

        const { m, engine } = await viewing("water");
        m.selection.setSwitch("showCell", true);
        m.addFrames(delivered(m, 399));

        // Play the whole trajectory: the axes ride every swap (they share the
        // one arrow door with the frame's force arrows, § 10.6) and none of the
        // four hundred may differ from the first.
        __resetDrawn();
        for (let f = 1; f <= 400; f++) m.setCurrentFrame(f % 400);
        const perSwap = labelled().filter((t) => t === "a").length;
        const distinctWhilePlaying = new Set(arrows().map((a) => JSON.stringify(a))).size;
        const whilePlaying = lastTriad();

        // A CELL EDIT must move them: the same lattice, an origin assigned.
        __resetDrawn();
        await m.commitPeriodicityOp("box_corner", CORNER);
        const afterCellEdit = lastTriad();
        const cellEditStarts = arrows().map((a) => [a.start.x, a.start.y, a.start.z]);

        // A NEW STRUCTURE must move them too.
        __resetDrawn();
        await rebuilt(engine, () => opened(m, "no box stated"));
        const afterNewStructure = lastTriad();

        console.log(JSON.stringify({
            perSwap, distinctWhilePlaying,
            whilePlaying, afterCellEdit, cellEditStarts, afterNewStructure }));
        """, CORNER=CORNER)
    assert out["perSwap"] == 400, (
        "the axes must still be re-sent on each swap — they share the one arrow "
        "door with the frame's force arrows (§ 10.6)"
    )
    assert out["distinctWhilePlaying"] == 3, (
        "the axis geometry changed while only the frame moved"
    )
    assert out["afterCellEdit"] != "[]" and \
        out["afterCellEdit"] != out["whilePlaying"], (
            "a cell edit left the axes at the old cell — the scene is being held "
            "past the one thing allowed to change it (§ 10.3)"
        )
    assert out["cellEditStarts"] == [CORNER] * 3, (
        f"the cell's axes do not start at the new corner: {out['cellEditStarts']}"
    )
    assert out["afterNewStructure"] != "[]" and \
        out["afterNewStructure"] != out["afterCellEdit"], (
            "a new structure left the axes at the previous structure's cell"
        )


def test_a_cell_shown_after_a_hidden_load_is_drawn_at_the_servers_corner(
        app_at, pairs):
    """§ 10.3's named failure: gate the geometry behind the visibility switch,
    and "turning the cell ON AFTER A HIDDEN LOAD draws the box from the world
    origin instead of the structure's corner".  The geometry travels whatever
    the switch says; the switch decides only whether it is drawn -- so "a cell
    edit while the cell is hidden still updates the anchor" (§ 13.3).  The
    corner is the server's `box_corner` (`model/structure-periodicity.md`
    § 6.0), read and never worked out here; the assertion is where the
    wireframe is drawn, not what the cell data says.

    The road's water in its typed 10 Å box, its origin assigned at
    :data:`ASSIGNED` by the Cell page's own op, loaded with the cell hidden;
    then hidden again and its origin moved to :data:`MOVED`.
    """
    out = _run(app_at, pairs, """
        // Where the wireframe is drawn: the lowest and the highest corner over
        // every edge the library was asked to draw.
        const box = () => {
            const ends = __drawn.filter((c) => c.name === "addCylinder")
                .flatMap((c) => [c.args[0].start, c.args[0].end]);
            if (!ends.length) return null;
            const at = (k, pick) => pick(...ends.map((p) => p[k]));
            return { lo: ["x", "y", "z"].map((k) => at(k, Math.min)),
                     hi: ["x", "y", "z"].map((k) => at(k, Math.max)) };
        };
        const { m } = await viewing("water, its origin assigned");
        const hidden = box();                                // loaded hidden

        __resetDrawn();
        m.selection.setSwitch("showCell", true);             // and now shown
        const shown = box();

        m.selection.setSwitch("showCell", false);
        __resetDrawn();
        await m.commitPeriodicityOp("box_corner", MOVED);    // moved while hidden
        const editedHidden = box();
        m.selection.setSwitch("showCell", true);
        console.log(JSON.stringify({ hidden, shown, editedHidden, movedShown: box() }));
        """, MOVED=MOVED)
    edge = 10.0
    assert out["hidden"] is None, f"a hidden cell was drawn: {out['hidden']}"
    assert out["shown"] == {"lo": ASSIGNED,
                            "hi": [c + edge for c in ASSIGNED]}, (
        "the box shown after a hidden load is not at the server's corner: "
        f"{out['shown']}")
    assert out["editedHidden"] is None, (
        f"a hidden cell was drawn by a cell edit: {out['editedHidden']}")
    assert out["movedShown"] == {"lo": MOVED, "hi": [c + edge for c in MOVED]}, (
        "a cell edit while the cell was hidden did not move the box's anchor: "
        f"{out['movedShown']}")


# ---------------------------------------------------------------------------
# § 9.7 — the renderEngine answers nothing
# ---------------------------------------------------------------------------

def test_the_engine_offers_no_read_of_the_data_or_the_frame(app_at, pairs):
    """§ 13.3: "it offers no read of the data and no read of the displayed
    frame."

    § 9.7: every entry is an instruction; none is a question, "because the
    renderEngine is told what to draw and is never consulted about what the data
    is."  The road's water, a run's frames delivered, the one shown carrying a
    coordinate that appears nowhere else, so a leak is visible.
    """
    far = WATER["positions"][0][2] + 7777.0
    out = _run(app_at, pairs, """
        const { m, engine } = await viewing("water");
        m.addFrames(delivered(m, 5));
        m.addFrames([shifted(m.getFrameAllAtoms(0), 7777)]);
        m.setCurrentFrame(6);

        // Call every door and look at what comes back.
        const answers = {};
        for (const name of Object.keys(engine)) {
            if (name === "dispose" || name === "setDataSource") continue;
            let r;
            try { r = engine[name](); } catch (e) { r = "threw"; }
            if (r && typeof r.then === "function") r = "promise";
            answers[name] = JSON.stringify(r === undefined ? null : r);
        }
        const blob = JSON.stringify(answers);
        console.log(JSON.stringify({
            answers,
            leaksCoordinate: blob.indexOf(String(FAR)) >= 0,
            leaksFrame: /"(currentFrame|frame|frameCount)"/.test(blob),
        }));
        """, FAR=far)
    assert out["answers"], "no door to check"
    assert out["leaksCoordinate"] is False, (
        f"the renderEngine answered a question about the data: {out['answers']}"
    )
    assert out["leaksFrame"] is False, (
        "the renderEngine offered a read of the displayed frame"
    )


# ---------------------------------------------------------------------------
# § 9.6 — the camera is fitted on load and on Reset, and at no other moment
# ---------------------------------------------------------------------------

def test_the_camera_is_fitted_on_load_and_on_reset_and_at_no_other_moment(
        app_at, pairs):
    """§ 9.6: "On load, and on Reset, the camera is fitted to the structure."
    Those two moments, and no other.

    Isolate is a REBUILD (§ 10.5), and fitting on every rebuild threw the user's
    angle away the moment they pressed the isolate switch. Nothing above the
    drawing keeps the camera (§ 9.6), so a fit that should not have happened
    cannot be undone afterwards — it has to be withheld.  The road's water
    opened; isolated and back, a run's frame, a switch and a scrub, an
    operation on the Build tab (`translate`), and Reset.
    """
    out = _run(app_at, pairs, """
        const { m, engine } = assembled();
        const fits = () => __countDrawn("zoomTo");

        await rebuilt(engine, () => opened(m, "water"));     // a load
        const onLoad = fits();

        __resetDrawn();
        m.selection.adopt([0, 1]);
        await rebuilt(engine, () => m.selection.setSwitch("isolate", true));
        const onIsolate = fits();                            // isolate — a rebuild

        __resetDrawn();
        await rebuilt(engine, () => m.selection.setSwitch("isolate", false));
        const offIsolate = fits();                           // and back off — a rebuild

        __resetDrawn();
        m.addFrames(delivered(m, 1));                        // an append
        m.selection.setSwitch("showIndex", true);            // an overlay refresh
        m.setCurrentFrame(1);                                // a frame swap
        const elsewhere = fits();

        __resetDrawn();
        await rebuilt(engine, () => m.applyOp("translate", { dx: 1 }));
        const onEdit = fits();                               // an edit -- a rebuild

        __resetDrawn();
        engine.resetView();                                  // the other sanctioned moment
        const onReset = fits();

        console.log(JSON.stringify({
            onLoad, onIsolate, offIsolate, elsewhere, onEdit, onReset }));
        """)
    assert out["onLoad"] == 1, "a load must fit the camera on the structure"
    assert out["onEdit"] == 0, (
        "an edit re-fitted the camera, so the angle the user turned to was "
        "thrown away by a change to the structure they were looking at"
    )
    assert out["onReset"] == 1, "Reset must re-fit the camera"
    assert out["onIsolate"] == 0 and out["offIsolate"] == 0, (
        "isolating re-fitted the camera, so the angle the user set was thrown "
        "away by a switch that only changes which atoms are drawn"
    )
    assert out["elsewhere"] == 0, (
        "an append, an overlay refresh or a frame swap moved the camera"
    )


# ---------------------------------------------------------------------------
# § 6.7a — an empty window is drawn
# ---------------------------------------------------------------------------

def test_a_model_emptied_to_NOTHING_still_clears_the_drawing(app_at, pairs):
    """**The reported bug** *(user, 2026-09-02: "when i click 'start empty'
    the atom list is clear, but 3dmol is not updated with an empty window.
    it stays with the old model displayed")*.

    `doRebuild` opened with `if (!s || !processed.length) return;` — it told
    the drawing NOTHING when there was nothing to draw, so a model emptied to
    null left the previous molecule on screen beside an empty atom list.

    Deleting every atom took a different route and so looked fixed: there a
    structure still EXISTS with zero elements, `loadFrames` is reached, and
    the embed clears itself (molview.md § 6.7a). This is the same mistake one
    layer up — *nothing to draw* read as *nothing to do* — and it is the layer
    `clear()` goes through.  The road's water drawn, then *Start empty*."""
    out = _run(app_at, pairs, """
        const { m, engine, embed } = await viewing("water");
        const drew = embed.hasMovie();
        __resetDrawn();
        await rebuilt(engine, () => m.clear());
        console.log(JSON.stringify({
            drew, cleared: __countDrawn("removeAllModels"), hasMovie: embed.hasMovie(),
        }));
        """)
    assert out["drew"] is True, "the fixture never drew anything to begin with"
    assert out["cleared"] >= 1 and out["hasMovie"] is False, (
        "emptying the model told the drawing nothing -- the previous molecule "
        f"is still on screen: {out}")


def test_an_empty_rebuild_HANDS_DOWN_the_triad_rather_than_assuming_it_is_there(
        app_at, pairs):
    """§ 6.7a: *"the axis triad, turned on for you"* -- and the arrows have to
    ARRIVE for that to be true.

    The embed's empty path redraws the arrows it is HOLDING, which reads as
    correct when a structure was on screen a moment ago.  It is false on the
    path that matters: a viewer whose first drawing is an empty one has handed
    no arrows down at all, so there was nothing to redraw and the window came
    back a blank rectangle with *Show axes* reading ON -- exactly the
    "working viewer or broken one?" question the triad exists to answer
    (browser walk, 2026-09-02).

    Two arrivals, one rule, so both are checked here: the road's water on
    screen with its axes on, then emptied; and *Start empty* on a viewer that
    never held anything, whose FIRST rebuild is the empty one.  And the switch
    is still the switch on the empty viewer: *Show axes* turned off there
    takes the triad away, as it does over a molecule.
    """
    out = _run(app_at, pairs, """
        // (a) a molecule on screen, its axes on, then emptied
        const a = await viewing("water");
        a.m.selection.setSwitch("showAxis", true);
        __resetDrawn();
        await rebuilt(a.engine, () => a.m.clear());
        const emptied = labelled();

        // (b) a viewer whose FIRST rebuild is the empty one
        const b = assembled();
        await rebuilt(b.engine, () => b.m.clear());
        const firstEver = labelled();

        // (c) the empty viewer's axes switched off
        __resetDrawn();
        const n = b.engine.__costs().length;
        b.m.selection.setSwitch("showAxis", false);
        await until(() => b.engine.__costs().length > n, "the switch drawn");
        const switchedOff = {
            taken: __drawn.filter((c) => c.name === "removeLabel").length,
            drawn: labelled(),
        };

        console.log(JSON.stringify({ emptied, firstEver, switchedOff }));
        """)
    assert sorted(set(out["emptied"])) == ["x", "y", "z"], (
        "emptying the model did not hand the three axis arrows down: "
        f"{out['emptied']}")
    assert sorted(set(out["firstEver"])) == ["x", "y", "z"], (
        "a viewer whose first rebuild was empty drew no triad -- the drawing "
        "was left to redraw arrows it had never been given: "
        f"{out['firstEver']}")
    assert out["switchedOff"]["taken"] >= 3 and not out["switchedOff"]["drawn"], (
        "Show axes turned off on the empty viewer left the triad drawn -- the "
        f"switch was not handed down: {out['switchedOff']}")
