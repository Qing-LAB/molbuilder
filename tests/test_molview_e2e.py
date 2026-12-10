"""MolView in a real page — `web/molview.md` § 13.2's THIRD level.

    | Level | Runs | Derived from | Shows |
    | End to end | a real page | § 1.1 | what a user does: select, isolate,
      measure, scrub, play, export |

The first two levels run in node against stand-ins, and a level that cannot
see a blank window cannot defend § 1.1.

So every assertion here is about what a USER can see: a control that is on
screen, a press that changes the picture, a number that reads correctly. Where
"the picture changed" is the claim, it is checked against the CANVAS PIXELS —
the only end-to-end evidence that a switch reached WebGL rather than merely
reaching a store.

The page under test is the in-repo demo (§ 13.4), which is MolView mounted
through its one public import and nothing else.
"""
from __future__ import annotations

import pytest


# --------------------------------------------------------------------- #
#  A real server, on its own port, with no login                        #
# --------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def molview_server(isolated_projects_root_module):
    """The app on a free port, through THE way a test starts one
    (`support/live_server.serve`): the no-auth, no-TLS build, with a
    projects tree of its own (`process/testing.md` § 2a)."""
    from support.live_server import serve
    with serve() as base_url:
        yield base_url


#: A workspace a test's own viewer saves through: the calls `workspace.md`
#: § 5 lists, answered from memory -- the demo page's stand-in, as a
#: JavaScript expression (`molview.md` § 8: a stand-in provides those same
#: calls, or the viewer's view context goes quietly off).
_MEMORY_WORKSPACE = """(() => {
    const drafts = new Map(), points = new Map();
    const of = (tag) => {
        if (!points.has(tag)) points.set(tag, new Map());
        return points.get(tag);
    };
    return {
        persist(tag, bytes, step) { of(tag).set(step, bytes); return true; },
        async readState(tag, step) {
            return of(tag).has(step) ? of(tag).get(step) : null;
        },
        pruneStatesAbove(tag, index) {
            for (const step of Array.from(of(tag).keys())) {
                if (step > index) of(tag).delete(step);
            }
        },
        persistDraft(tag, bytes) { drafts.set(tag, bytes); return true; },
        async readDraft(tag) { return drafts.has(tag) ? drafts.get(tag) : null; },
        onPersistError() { return () => {}; },
    };
})()"""


@pytest.fixture
def demo(page, molview_server):
    """The demo page with a structure loaded and the drawing settled."""
    page.goto(f"{molview_server}/molview-demo")
    page.wait_for_selector(".molviewer-card .molviewer-rail button")
    page.click("#demo-benzene")
    page.wait_for_function(
        "() => document.querySelectorAll('.molviewer-atoms-table tr').length === 12"
    )
    _settle(page)
    return page


def _settle(page):
    """Let the drawing library finish a frame before the pixels are read."""
    page.wait_for_timeout(250)


def _canvas_pixels(page):
    """What is actually painted, as bytes.

    The sealed layer offers no way to ask what it drew (§ 9.9) and that is
    correct — so the honest end-to-end question is the one a user asks by
    looking: did the picture change?
    """
    return page.evaluate(
        """() => {
            const canvas = document.querySelector(".molviewer-window-canvas canvas");
            return canvas ? canvas.toDataURL().length : 0;
        }"""
    )


# --------------------------------------------------------------------- #
#  § 1.1 — the toolbar switches                                         #
# --------------------------------------------------------------------- #

def test_the_rail_is_buttons_beside_the_window_not_over_it(demo):
    """§ 1.1 / § 8.5: icon buttons down the left edge, "always outside the
    canvas, never on top of the molecule."

    Both halves are the design: one press each, visible without opening
    anything, and never covering what the user is looking at.
    """
    buttons = demo.locator(".molviewer-rail button")
    assert buttons.count() == 7

    glyphs = [buttons.nth(i).inner_text() for i in range(7)]
    assert glyphs == ["⟲", "✚", "#", "➤", "▦", "◉", "∡"], glyphs

    rail = demo.locator(".molviewer-rail").bounding_box()
    canvas = demo.locator(".molviewer-window-canvas").bounding_box()
    assert rail["x"] + rail["width"] <= canvas["x"] + 1, (
        f"the rail overlaps the 3D window: rail ends at "
        f"{rail['x'] + rail['width']}, canvas starts at {canvas['x']}"
    )
    for i in range(7):
        assert buttons.nth(i).is_visible()


@pytest.mark.parametrize(
    "index,name",
    [(1, "Show axes"), (2, "Show atom labels")],
)
def test_a_switch_changes_the_picture(demo, index, name):
    """§ 1.1 through § 10.5: pressing a switch draws something.

    This is the test the suite could not have: at the two node levels the
    switches wrote a store correctly, the store fired correctly, and the
    drawing never heard about any of it. The only place that is visible is a
    page — so the assertion is the canvas itself, before and after.
    """
    before = _canvas_pixels(demo)
    assert before > 0, "nothing is painted at all"

    button = demo.locator(".molviewer-rail button").nth(index)
    assert button.get_attribute("aria-pressed") == "false"
    button.click()
    _settle(demo)

    assert button.get_attribute("aria-pressed") == "true", f"{name} did not light"
    assert _canvas_pixels(demo) != before, (
        f"{name} lit its button and changed nothing on screen"
    )


def test_showing_the_unit_cell_draws_the_box_the_structure_uses(demo):
    """§ 1.1's `▦` switch, in a real page: pressing it draws the cell -- and
    draws it at the structure's corner whenever the switch goes on.

    § 10.3: "The visibility switch carries ONLY a boolean: show it or don't. It
    never carries geometry" — the geometry travels on its own, unconditionally,
    so it is already there when the switch goes on. And § 9.3: the cell a reader
    is given is the one "as it will actually be used... so it always has an
    answer", which means EVERY structure has a box to show, not only one that was
    handed an explicit lattice.

    WHERE THE WIREFRAME IS DRAWN is what § 10.3 asks a test to assert, "not
    what the cell data says": two viewers, one shown the cell before its load
    and one only after a hidden load, each fitted again by Reset on what it
    then holds -- the box among it -- draw one picture.

    MUTATION THIS MUST FAIL AGAINST: the cell's geometry handed down only
    while the cell is shown -- turned on after a hidden load, the box is
    drawn from the world origin, or not at all.
    """
    before = _canvas_pixels(demo)
    button = demo.locator(".molviewer-rail button").nth(4)
    button.click()
    _settle(demo)

    assert button.get_attribute("aria-pressed") == "true"
    assert _canvas_pixels(demo) != before, (
        "pressing 'Show unit cell' changed nothing on screen — the box the "
        "structure actually uses was not drawn"
    )
    assert demo.locator(".molviewer-card").is_visible(), "the switch broke the card"

    # And off again: a boolean both ways, with the geometry untouched underneath.
    button.click()
    _settle(demo)
    assert button.get_attribute("aria-pressed") == "false"
    assert _canvas_pixels(demo) == before, (
        "turning the cell off left something of the box behind"
    )

    # WHERE THE BOX IS DRAWN.  Each step waited out by the window's own
    # cover, which a redraw raises and lowers (§ 10.9); the pictures compared
    # whole.
    out = demo.evaluate(
        """async () => {
            const { mount } = await import("/static/lib/molview/index.js");
            // ...HANDED THE PAGE'S ONE READER, as a page that mounts a viewer
            // hands it (`molview.md` § 4).
            const { ask } = await import("/static/lib/server.js");
            const ws = """ + _MEMORY_WORKSPACE + """;
            const water = { text: "3\\n\\nO 0 0 0\\nH 0.957 0 0\\nH -0.239 0.927 0\\n",
                            filename: "water.xyz" };
            const host = () => {
                const h = document.createElement("div");
                h.style.width = "400px";
                document.body.appendChild(h);
                return h;
            };
            const picture = (h) => {
                const c = h.querySelector(".molviewer-window-canvas canvas");
                return c ? c.toDataURL() : "";
            };
            const drawn = async (...hosts) => {
                await new Promise((r) => setTimeout(r, 0));
                for (let i = 0; i < 250; i++) {
                    if (hosts.every((h) => {
                        const c = h.querySelector(".molviewer-window-busy");
                        return c && c.hidden; })) return;
                    await new Promise((r) => setTimeout(r, 20));
                }
                throw new Error("a window's cover never came down");
            };

            const hostFirst = host(), hostAfter = host();
            const first = await mount(hostFirst, ws,
                                      { server: { ask }, owner: "cell-shown-first", mode: "readonly" });
            const after = await mount(hostAfter, ws,
                                      { server: { ask }, owner: "cell-shown-after", mode: "readonly" });
            first.data.selection.setSwitch("showCell", true);
            await first.data.installMolecule(water);
            await after.data.installMolecule(water);
            await drawn(hostFirst, hostAfter);
            const hidden = picture(hostAfter);
            after.data.selection.setSwitch("showCell", true);
            await drawn(hostAfter);
            const shown = picture(hostAfter);
            // One fit for both, on what each window now holds -- the box
            // among it -- so the camera cannot tell them apart.
            first.resetView();
            after.resetView();
            await drawn(hostFirst, hostAfter);
            const out = { hidden, shown,
                          first: picture(hostFirst), after: picture(hostAfter) };
            first.dispose(); after.dispose();
            hostFirst.remove(); hostAfter.remove();
            return out;
        }"""
    )
    assert out["hidden"] and out["shown"] != out["hidden"], (
        "turned on after a hidden load, the cell drew nothing")
    assert out["after"] == out["first"], (
        "the box turned on after a hidden load is not where it is drawn when "
        "the cell was shown at the load -- its geometry came with the switch "
        "(§ 10.3)")


def test_selecting_an_atom_draws_a_highlight(demo):
    """§ 1.1: "Click an atom and a soft amber sphere appears over it."

    Selected from the PANEL, because the panel and the window select into one
    store (§ 9.5) — and because a click in the window would be testing 3Dmol's
    hit detection rather than MolView's.
    """
    before = _canvas_pixels(demo)
    demo.locator(".molviewer-atoms-table tr").first.click()
    _settle(demo)

    assert demo.locator(".molviewer-selection-count").inner_text().startswith("1 of 12")
    assert _canvas_pixels(demo) != before, (
        "an atom was selected and the drawing did not change — the highlight "
        "never reached the window"
    )


def test_a_shift_click_on_a_tick_box_selects_the_run(demo):
    """§ 9.5: a shift-click selects every row from the last row clicked to this
    one, inclusive, and adds them -- on a row's tick box too, which is part of
    the row.

    THE SILENT FAILURE: the tick box's own `change` carries no shift key, so a
    shift-click there ticked that one atom and moved the anchor.
    """
    rows = demo.locator(".molviewer-atoms-table tr")
    rows.nth(1).click()
    rows.nth(4).locator("input[type=checkbox]").click(modifiers=["Shift"])
    ticked = rows.locator("input[type=checkbox]").evaluate_all(
        "boxes => boxes.map(b => b.checked)")
    assert [i for i, on in enumerate(ticked) if on] == [1, 2, 3, 4], (
        f"a shift-click on row 5's tick box did not select rows 2-5: {ticked}")


def test_isolate_hides_the_rest_and_gives_them_back(demo):
    """§ 6.3: under isolate the drawing holds only the selection, and "the whole
    structure comes back the moment isolate is turned off" — because the master
    copy was never cut down.

    § 1.1: isolate STAYS SET when the selection empties, and the whole
    structure is drawn because there is nothing to hide -- and it *"starts
    hiding the rest the moment you pick something"*.

    Every pick here is a panel row's.  The window's own click gate, which
    reads the same answer (`isolateInEffect`, § 1.1), is the node level's:
    the sealed layer answers no atom's drawn position (§ 9.9), so a page
    cannot aim a click at one.
    """
    # The untouched view: every atom, nothing highlighted.  Captured BEFORE
    # anything is selected, because it is what the window must look like again
    # at the end -- isolate on, selection empty, nothing to hide.
    untouched = _canvas_pixels(demo)

    demo.locator(".molviewer-atoms-table tr").first.click()
    _settle(demo)
    whole = _canvas_pixels(demo)

    isolate = demo.locator(".molviewer-rail button").nth(5)
    isolate.click()
    _settle(demo)
    isolated = _canvas_pixels(demo)
    assert isolated != whole, "isolate drew the same picture"

    isolate.click()
    _settle(demo)
    assert _canvas_pixels(demo) != isolated, "the structure did not come back"

    # CLEARING WITH ISOLATE ON: the switch stays set, and every atom comes
    # back -- there is nothing to hide, not nothing to show.  Asserted as a
    # person sees it: the picture, and the button.
    isolate.click()
    _settle(demo)
    demo.locator(".molviewer-selection-clear-btn").click()
    _settle(demo)
    assert isolate.get_attribute("aria-pressed") == "true", (
        "the store un-set the switch the user pressed"
    )
    assert _canvas_pixels(demo) == untouched, (
        "isolate is on with nothing selected and the window does not look "
        "like the untouched structure -- with nothing to hide it must draw "
        "everything"
    )

    # ...and the next pick is hidden around at once.  The same atom picked
    # again, isolate still on: the drawing holds only it, exactly as when it
    # was isolated above -- the camera has not moved since (§ 9.6), so it is
    # the same picture.
    demo.locator(".molviewer-atoms-table tr").first.click()
    _settle(demo)
    assert demo.locator(".molviewer-selection-count").inner_text().startswith("1 of"), (
        "selecting stopped working while isolate was on with an empty "
        "selection"
    )
    assert _canvas_pixels(demo) == isolated, (
        "isolate stayed set but did not hide the rest when an atom was picked "
        "again -- the button reads on and the drawing reads off"
    )


# --------------------------------------------------------------------- #
#  § 1.1 — measuring                                                    #
# --------------------------------------------------------------------- #

def test_measuring_reads_one_two_and_three_atoms(demo):
    """§ 1.1: one atom gives its coordinates, two give a distance, three give an
    angle — and § 11.6 puts the vertex at the atom picked SECOND.

    Benzene's ring carbons are 1.396 Å from the centre and 120° apart, so the
    numbers are checkable rather than merely present.

    The ruler has its own toggle and its own track, so this
    walk starts by pressing the rail's seventh button — and ends by checking on
    screen that three atoms were measured and NONE was selected, which is the
    user's rule stated where only a page can show it.
    """
    rows = demo.locator(".molviewer-atoms-table tr")
    readout = demo.locator(".molviewer-overlay--measure")
    result = demo.locator(".molviewer-measure-result")
    count = demo.locator(".molviewer-selection-count")

    # Nothing is measured until the ruler is on: a row click is a selection.
    rows.nth(0).click()
    _settle(demo)
    assert not readout.is_visible(), "the chip showed with the ruler off"
    assert count.inner_text().startswith("1 of "), count.inner_text()

    demo.locator(".molviewer-rail button").nth(6).click()   # ∡ Measure
    _settle(demo)
    before_pixels = _canvas_pixels(demo)

    # THE FORMAT IS THE CONTRACT'S, spelled out in § 1.1 and § 11.6:
    #   one atom    -> `Au #3 — (0.000, 0.000, 0.000) Å`
    #   two atoms   -> `|H #5 – O #1| = 0.957 Å`, then `Δ = (…) Å`
    #   three atoms -> `∠H #5 – O #1 – H #6 = 104.5°`
    rows.nth(0).click()
    _settle(demo)
    assert readout.is_visible()
    text = readout.inner_text()
    assert text.startswith("C #1 — ("), text          # the atom, then its place
    assert result.count() == 0, "one atom has a position, not a result"

    rows.nth(1).click()
    _settle(demo)
    lines = [result.nth(i).inner_text() for i in range(result.count())]
    assert lines[0].startswith("|C #1 – C #2| = "), lines   # both atoms named
    assert lines[0].endswith("Å"), lines
    assert lines[1].startswith("Δ = ("), lines
    assert lines[1].endswith("Å"), lines

    rows.nth(2).click()
    _settle(demo)
    text = result.nth(0).inner_text()
    assert text.endswith("°"), text
    # Picked 1 → 2 → 3, so atom 2 is the vertex: the interior angle of the ring.
    # The MIDDLE POSITION IS THE CLAIM (§ 11.6) -- writing the three in pick
    # order is what says which one the vertex is, so the order is asserted here
    # rather than only the number.
    assert text.startswith("∠C #1 – C #2 – C #3 = "), (
        f"the vertex is not the atom picked second: {text}")
    assert "120." in text, f"benzene's interior angle is 120 degrees: {text}"

    # THE MARK ON THE ATOM (user, 2026-08-30: "the measurement selection need
    # some indicator at the atom?").  The chip naming three atoms is not an
    # indicator ON the molecule, and the only place "it reached WebGL" can be
    # asserted is a page — the store being right and the engine deriving the
    # marks correctly is exactly the state six other features were in while the
    # window showed nothing.
    assert _canvas_pixels(demo) != before_pixels, (
        "measuring three atoms changed nothing on screen — the marks reach "
        "the store and the engine but not the drawing"
    )

    # THE WALL, on screen: three atoms measured, and the selection is still the
    # ONE that was picked before the ruler came on.
    assert count.inner_text().startswith("1 of "), (
        f"measuring changed the selection: {count.inner_text()}")

    # Clear is on the chip, and it clears the ruler alone.
    demo.locator(".molviewer-measure-clear").click()
    _settle(demo)
    assert not readout.is_visible()
    assert count.inner_text().startswith("1 of "), (
        f"the chip's Clear emptied the selection: {count.inner_text()}")


def test_the_view_menu_opens_onto_something(demo):
    """§ 8.5: the menus are controls MolView draws, and a control that opens onto
    nothing is not one.

    The popover is fixed to the viewport and placed by script; when that
    placement was missing the menu opened, took its open state, and sat at
    -9999px. Nothing in node could see it, and this is what does.
    """
    body = demo.locator(".molviewer-menu-body").first
    assert not body.is_visible()

    demo.locator(".molviewer-menu summary").first.click()
    _settle(demo)

    assert body.is_visible()
    box = body.bounding_box()
    viewport = demo.viewport_size
    assert box["x"] >= 0 and box["y"] >= 0, f"the menu opened off-screen: {box}"
    assert box["x"] + box["width"] <= viewport["width"], f"clipped right: {box}"
    assert box["height"] > 0 and box["width"] > 0

    trigger = demo.locator(".molviewer-menu summary").first.bounding_box()
    assert box["y"] >= trigger["y"], "the menu is not below its own trigger"

    # A click elsewhere closes it.
    demo.locator(".molviewer-selection-count").click()
    _settle(demo)
    assert not body.is_visible()


def test_the_panel_switches_pages_without_resizing_the_card(demo):
    """§ 8.1: "Switching pages never resizes the card." Every page is a
    zero-basis fill of the panel (§ 8.2), so the panel's height does not
    depend on which page is showing.
    """
    before = demo.locator(".molviewer-card").bounding_box()
    pages = demo.locator(".molviewer-panel-tab")

    demo.locator(".molviewer-panel-tab-option").nth(1).click()      # Cell
    _settle(demo)
    assert pages.nth(1).is_visible() and not pages.nth(0).is_visible()

    after = demo.locator(".molviewer-card").bounding_box()
    assert (before["width"], before["height"]) == (after["width"], after["height"]), (
        f"switching pages resized the card: {before} -> {after}"
    )

    demo.locator(".molviewer-panel-tab-option").nth(0).click()      # Selection
    _settle(demo)
    assert pages.nth(0).is_visible()


def test_the_panel_bottom_aligns_with_the_window(demo):
    """§ 8.2: the panel is not measured and is not told a height by script — it
    is given the SAME extent the square is as its minimum, so the two
    bottom-align whenever the panel's content fits, "with no JavaScript and no
    fixed number anywhere"; the panel's bottom is never above the window's.

    A layout that computed one from the other would be a second place the same
    fact lives, and it would be wrong for one frame after every resize.
    """
    window = demo.locator(".molviewer-window").bounding_box()
    panel = demo.locator(".molviewer-panel").bounding_box()
    assert (panel["y"] + panel["height"]) - (window["y"] + window["height"]) >= -1, (
        f"window ends at {window['y'] + window['height']}, "
        f"panel at {panel['y'] + panel['height']}"
    )
    assert abs(window["width"] - window["height"]) <= 1, (
        f"the 3D window is not a square: {window}"
    )


def test_a_trajectory_gets_a_frame_bar_that_scrubs(demo):
    """§ 1.1: "When a structure has more than one frame, a playback bar appears
    under the viewer… a slider with an `i / N` counter. One frame shows no bar."

    § 6.4: every control reads the frame from the model, so the counter follows
    whatever moved it.
    """
    bar = demo.locator(".molviewer-frames-bar")
    assert not bar.is_visible(), "a single structure showed a playback bar"

    demo.click("#demo-trajectory")
    demo.wait_for_function(
        "() => document.querySelector('.molviewer-frames-counter')"
        " && document.querySelector('.molviewer-frames-counter').textContent.includes('/')"
    )
    _settle(demo)

    assert bar.is_visible()
    assert demo.locator(".molviewer-frames-counter").inner_text() == "1 / 6"

    painted = _canvas_pixels(demo)
    demo.locator(".molviewer-frames-step").nth(1).click()               # ›
    _settle(demo)
    assert demo.locator(".molviewer-frames-counter").inner_text() == "2 / 6"
    assert _canvas_pixels(demo) != painted, "the frame moved and the picture did not"


def test_playing_runs_the_movie_and_pauses(demo):
    """§ 1.1's play-pause: playing advances the frame counter, and pausing
    stops it.  (§ 10.4's *a frame swap, not a re-render* is the node level's
    to show, § 13.2 -- a page sees only the counter.)
    """
    demo.click("#demo-trajectory")
    demo.wait_for_function(
        "() => document.querySelector('.molviewer-frames-counter')"
        " && document.querySelector('.molviewer-frames-counter').textContent.includes('/')"
    )
    play = demo.locator(".molviewer-frames-play")
    play.click()
    demo.wait_for_function(
        "() => document.querySelector('.molviewer-frames-counter').textContent !== '1 / 6'"
    )
    play.click()                                            # pause
    _settle(demo)
    stopped = demo.locator(".molviewer-frames-counter").inner_text()
    demo.wait_for_timeout(400)
    assert demo.locator(".molviewer-frames-counter").inner_text() == stopped, (
        "pausing did not stop the movie"
    )


# --------------------------------------------------------------------- #
#  § 5.4, § 8.1 — the card's surfaces are the module's own              #
# --------------------------------------------------------------------- #

def test_the_card_brings_its_own_surfaces(demo):
    """§ 5.4: a host hands over an empty element and gets a working viewer — so
    the card's surfaces are the module's, not a class the host happens to have.

    Three grounds, and which is which is the whole of the visual organisation
    (§ 8.1): the module's box is the ground, the window and the panel are the
    cards raised on it, and the drawing has a darker ground of its own.
    """
    colour = lambda sel: demo.eval_on_selector(
        sel, "el => getComputedStyle(el).backgroundColor"
    )
    ground = colour(".molviewer-card")
    window_card = colour(".molviewer-card .molviewer-window-frame")
    panel_card = colour(".molviewer-card .molviewer-selection-card")
    scene = colour(".molviewer-window-canvas")

    assert window_card == panel_card, "the two cards are not one surface"
    assert ground != window_card, (
        "the ground and the cards are the same colour, so nothing separates them"
    )
    assert scene != window_card, "the 3D window has no ground of its own"


def test_the_cell_door_speaks_the_route_it_posts_to(demo):
    """§ 6.2: the cell is "one fact that travels together, which is why there is
    one door to change it" — and a door the server refuses is not one.

    This runs against the REAL route, deliberately. Both halves of this had been
    wrong for as long as they existed and no stand-in could have caught either,
    because a stand-in written beside the code agrees with the code:

      - the door posted `{op, params, structure}`; the route reads
        `{data: {xyz, sidecar}, op, payload}` and answers 400 without it;
      - the block that comes back is `{cell, engine_offset, box_corner, …}` and
        the module read `lattice` and `origin`, so the cell was null however the
        round trip went.

    § 13.1's rule about stand-ins is exactly this failure: one that "copies how
    the code happens to work" confirms behaviour that cannot happen.

    AND THE ORIGIN, through the same door (`model/structure-periodicity.md`
    § 6.0, *A stated offset*; molview § 9.3): with none assigned the box is
    drawn where the server's rule puts it and the raw read says *Automatic*;
    an assigned corner comes back as the corner and leaves as the offset that
    puts it there; clearing it returns to the rule.
    """
    got = demo.evaluate(
        """async () => {
            const { mount } = await import("/static/lib/molview/index.js");
            // ...HANDED THE PAGE'S ONE READER, as a page that mounts a viewer
            // hands it (`molview.md` § 4).
            const { ask } = await import("/static/lib/server.js");
            const host = document.createElement("div");
            host.style.width = "900px";
            document.body.appendChild(host);
            const ws = """ + _MEMORY_WORKSPACE + """;
            const v = await mount(host, ws, { server: { ask }, owner: "cell-door" });

            await v.data.installMolecule({
                text: "2\\n\\nAu 0 0 0\\nAu 2 2 0\\n", filename: "au.xyz" });

            // Give it a cell through the one door, then read it back through
            // the one read (§ 9.3's main way in).
            // The payload IS the value for that op — the route's ops are
            // vacuum / axis_kind / cell / box_corner / block, each taking its
            // own field directly. MolView carries it through and interprets
            // none of it (§ 6.2).
            const answer = await v.data.commitPeriodicityOp(
                "cell", [[8,0,0],[0,8,0],[0,0,8]]);
            const info = v.data.getUnitCellInfo();   // the block's own names
            // What LEAVES the viewer is the structure, not a file (§ 11.7):
            // `exportFile()` "returns the structure as data and stops", and the
            // cell rides in its metadata under the names it arrived with (§ 6.2).
            const leaving = v.data.exportFile().structure;
            // The three states of the origin, each read back the same three ways.
            const origin = () => ({
                corner:   v.data.getUnitCellInfo().box_corner,
                assigned: v.data.getUnitCellOrigin(),
                offset:   v.data.exportFile().structure.metadata.engine_offset,
            });
            const automatic = origin();
            await v.data.commitPeriodicityOp("box_corner", [-1, -1, -1]);
            const assigned = origin();
            await v.data.commitPeriodicityOp("box_corner", null);
            const cleared = origin();
            return {
                answered: answer !== null,
                cell:     info.cell,
                exported: leaving.metadata.cell,
                automatic, assigned, cleared,
            };
        }"""
    )
    assert got["answered"] is True, (
        "the cell door was refused by the route it posts to"
    )
    assert got["cell"] == [[8, 0, 0], [0, 8, 0], [0, 0, 8]], (
        f"the cell did not come back through the module's own read: {got}"
    )
    assert got["exported"] == got["cell"], (
        "the cell reached the viewer but not the sidecar, so a saved structure "
        f"would lose it: {got}"
    )
    # Au at (0,0,0) and (2,2,0) in an 8 Å cube: the rule centres their span,
    # so the box's corner is at (-3, -3, -4).
    assert got["automatic"] == {"corner": [-3, -3, -4], "assigned": None,
                                "offset": None}, got["automatic"]
    assert got["assigned"] == {"corner": [-1, -1, -1], "assigned": [-1, -1, -1],
                               "offset": [1, 1, 1]}, got["assigned"]
    assert got["cleared"] == got["automatic"], (
        f"clearing the origin did not return the box to the rule: {got['cleared']}")


def test_the_chip_says_which_origin_the_box_has(demo):
    """§ 10.3, *The origin is said* (the user, 2026-12-10:
    ""automatic" or fixed origin can be somehow made clear either with a
    overlay label or some color marking"): with the cell shown, the chip
    hung under the chrome row reads *Cell origin: Automatic* for a structure
    stating no offset, *Cell origin: fixed* once an origin is set through the
    cell door, and *Automatic* again once it is cleared -- the Cell page's
    Origin row saying the same -- and it is not shown while the cell is not;
    a read-only viewer shows it too (2026-12-10: "Every viewer").  And it
    takes no room in the row ("can we have the "cell origin" notion put as a
    overlay in the view window?"): in a narrow window holding a frame set,
    whose row carries the frame bar, the chip hangs below the row's bottom
    edge, inside the window's right edge, and showing it leaves the row's
    height as it was.  THE SILENT FAILURE: a fixed origin nobody can see on
    the box; a chip that pushes the viewer's controls onto another line.
    """
    got = demo.evaluate(
        """async () => {
            const { mount } = await import("/static/lib/molview/index.js");
            const { ask } = await import("/static/lib/server.js");
            const host = document.createElement("div");
            host.style.width = "900px";
            document.body.appendChild(host);
            const ws = """ + _MEMORY_WORKSPACE + """;
            const v = await mount(host, ws, { server: { ask }, owner: "origin-chip" });
            await v.data.installMolecule({
                text: "2\\n\\nAu 0 0 0\\nAu 2 2 0\\n", filename: "au.xyz" });
            await v.data.commitPeriodicityOp("cell", [[8,0,0],[0,8,0],[0,0,8]]);
            const chip = host.querySelector(".molviewer-origin-chip");
            const row = () => {
                const term = [...host.querySelectorAll("dt")]
                    .find((t) => t.textContent === "Origin");
                return term ? term.nextElementSibling.textContent : null;
            };
            const said = () => ({
                chip: chip && getComputedStyle(chip).display !== "none"
                    ? chip.textContent : null,
                row:  row(),
            });
            const unshown = said();
            host.querySelector('button[aria-label="Show unit cell"]').click();
            const automatic = said();
            await v.data.commitPeriodicityOp("box_corner", [-1, -1, -1]);
            const fixed = said();
            await v.data.commitPeriodicityOp("box_corner", null);
            const cleared = said();

            // A NARROW READ-ONLY WINDOW HOLDING A FRAME SET, whose chrome
            // row carries the frame bar.
            const roHost = document.createElement("div");
            roHost.style.width = "420px";
            document.body.appendChild(roHost);
            const ro = await mount(roHost, ws, { server: { ask },
                owner: "origin-chip-readonly", mode: "readonly" });
            await ro.data.installMolecule({
                text: "2\\n\\nAu 0 0 0\\nAu 2 2 0\\n"
                    + "2\\n\\nAu 0 0 0\\nAu 2.1 2 0\\n",
                filename: "au2.xyz" });
            const frame = () => new Promise((r) => requestAnimationFrame(() => r()));
            const roRow = roHost.querySelector(".molviewer-menu-bar");
            await frame();
            const rowHeightWithout = roRow.getBoundingClientRect().height;
            roHost.querySelector('button[aria-label="Show unit cell"]').click();
            await frame();
            const roChip = roHost.querySelector(".molviewer-origin-chip");
            const box = (e) => e.getBoundingClientRect();
            const win = roHost.querySelector(".molviewer-window-canvas");
            const frames = roRow.querySelector(".molviewer-frames-bar:not([hidden])");
            const view = roRow.querySelector(".molviewer-menu > summary");
            const readonly = {
                chip: roChip && getComputedStyle(roChip).display !== "none"
                    ? roChip.textContent : null,
                // THE ROW WRAPS: the frame bar on a line below View.
                rowWraps: !!frames && box(frames).top >= box(view).bottom,
                belowRow: box(roChip).top >= box(roRow).bottom,
                insideRight: box(roChip).right <= box(win).right,
                atTheRight: box(roChip).left - box(win).left
                          > box(win).right - box(roChip).right,
                rowHeightKept: box(roRow).height === rowHeightWithout,
            };
            return { unshown, automatic, fixed, cleared, readonly };
        }"""
    )
    assert got["unshown"]["chip"] is None, got
    assert got["automatic"]["chip"] == "Cell origin: Automatic", got
    assert got["automatic"]["row"].endswith("(Automatic)"), got
    assert got["fixed"]["chip"] == "Cell origin: fixed", got
    assert got["fixed"]["row"] == "-1.000, -1.000, -1.000 (fixed)", got
    assert got["cleared"] == got["automatic"], got
    assert got["readonly"]["chip"] == "Cell origin: Automatic", got
    assert got["readonly"]["rowWraps"], got
    assert got["readonly"]["belowRow"], got
    assert got["readonly"]["insideRight"], got
    assert got["readonly"]["atTheRight"], got
    assert got["readonly"]["rowHeightKept"], got


def test_two_viewers_on_one_page_collide_over_nothing(demo, molview_server):
    """§ 5.6 and § 12.6: two mounts are two viewers that share nothing — and the
    things they can collide over in a real document are NAMES: element ids, and
    radio-group names.

    Mounted through the module's one public import, exactly as a second tab
    would (§ 4).
    """
    demo.evaluate(
        """async () => {
            const host = document.createElement("div");
            host.style.width = "900px";
            document.body.appendChild(host);
            const { mount } = await import("/static/lib/molview/index.js");
            // ...HANDED THE PAGE'S ONE READER, as a page that mounts a viewer
            // hands it (`molview.md` § 4).
            const { ask } = await import("/static/lib/server.js");
            const ws = """ + _MEMORY_WORKSPACE + """;
            window.__second = await mount(host, ws, { server: { ask }, owner: "second-viewer" });
        }"""
    )
    demo.wait_for_function("() => document.querySelectorAll('.molviewer-card').length === 2")

    report = demo.evaluate(
        """() => {
            // MolView's OWN markup. The drawing library builds its canvas
            // inside the window and names it as it likes — that DOM is its
            // business, and § 5.3 keeps it invisible from up here.
            const ids = [...document.querySelectorAll(".molviewer-card [id]")]
                .filter(el => el.tagName !== "CANVAS")
                .map(el => el.tagName + "." + String(el.className) + "#" + el.id);
            const groups = [...document.querySelectorAll(".molviewer-panel-tab-switch")]
                .map(sw => sw.querySelector("input").name);
            return { ids, groups, unique: new Set(groups).size };
        }"""
    )
    assert report["ids"] == [], (
        f"MolView wrote element ids, which are document-global: {report['ids']}"
    )
    assert report["unique"] == 2, (
        f"both viewers' page tabs share one radio group: {report['groups']}"
    )

    # And they are genuinely separate: choosing in one leaves the other alone.
    demo.locator(".molviewer-card").nth(1).locator(".molviewer-panel-tab-option").nth(1).click()
    _settle(demo)
    first_pages = demo.locator(".molviewer-card").nth(0).locator(".molviewer-panel-tab")
    assert first_pages.nth(0).is_visible(), (
        "choosing a page in the second viewer moved the first viewer's"
    )


def test_a_viewer_on_a_kept_surface_draws_as_a_new_one(demo):
    """§ 9.9a: a viewer's drawing surface is kept when it is disposed and lent
    to the next mount -- and a surface taken is a new one.

    THE SILENT FAILURE either way: made per mount, every viewer opened left a
    drawing window alive for the page's life; kept without care, the next
    viewer would open on the last one's camera, or with its molecule still in
    the window.

    Viewer A, in a host of another width, draws a structure with its axes
    and atom numbers, on another ground, the other projection and a turned
    camera -- which change its picture -- and is disposed; viewer B, mounted
    next, takes A's surface, and viewer C, mounted beside it, a new one.  B
    and C draw the same picture, empty and with the same structure
    installed.  Each step is waited out by the window's own cover, which a
    redraw raises and lowers (§ 10.9).

    MUTATIONS THIS MUST FAIL AGAINST: a returned surface keeping its
    models, its shapes or its labels; a surface kept at the last window's
    size."""
    out = demo.evaluate(
        """async () => {
            const { mount } = await import("/static/lib/molview/index.js");
            // ...HANDED THE PAGE'S ONE READER, as a page that mounts a viewer
            // hands it (`molview.md` § 4).
            const { ask } = await import("/static/lib/server.js");
            const ws = """ + _MEMORY_WORKSPACE + """;
            const water = { elements: ["O", "H", "H"],
                            positions: [[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]],
                            metadata: {} };
            const host = (width) => {
                const h = document.createElement("div");
                h.style.width = width;
                document.body.appendChild(h);
                return h;
            };
            const picture = (h) => {
                const c = h.querySelector(".molviewer-window-canvas canvas");
                return c ? c.toDataURL() : "";
            };
            // DRAWN: the turn the redraw was started in has ended, and the
            // window's cover is down.
            const drawn = async (...hosts) => {
                await new Promise((r) => setTimeout(r, 0));
                for (let i = 0; i < 250; i++) {
                    if (hosts.every((h) => {
                        const c = h.querySelector(".molviewer-window-busy");
                        return c && c.hidden; })) return;
                    await new Promise((r) => setTimeout(r, 20));
                }
                throw new Error("a window's cover never came down");
            };

            const hostA = host("400px");
            const a = await mount(hostA, ws, { server: { ask }, owner: "first", mode: "readonly" });
            await a.data.installMolecule({ structure: water });
            await drawn(hostA);
            const plain = picture(hostA);
            a.data.view.set("background", "#ffffff");
            a.data.view.set("orthographic", true);
            a.data.selection.setSwitch("showAxis", true);
            a.data.selection.setSwitch("showIndex", true);
            a.lookAlong("x");
            await drawn(hostA);
            const dressed = picture(hostA);
            a.dispose();
            hostA.remove();

            const hostB = host("900px"), hostC = host("900px");
            const b = await mount(hostB, ws, { server: { ask }, owner: "second", mode: "readonly" });
            const c = await mount(hostC, ws, { server: { ask }, owner: "third", mode: "readonly" });
            await drawn(hostB, hostC);
            const empty = [picture(hostB), picture(hostC)];
            await b.data.installMolecule({ structure: water });
            await c.data.installMolecule({ structure: water });
            await drawn(hostB, hostC);
            const full = [picture(hostB), picture(hostC)];
            b.dispose(); c.dispose();
            hostB.remove(); hostC.remove();
            return { plain, dressed, empty, full };
        }"""
    )
    assert out["plain"] and out["dressed"] != out["plain"], (
        "viewer A's settings did not change its picture -- nothing it left "
        "would show")
    assert out["empty"][0] and out["full"][0] != out["empty"][0], (
        "the viewer on a kept surface drew nothing for its structure")
    assert out["full"][1] != out["empty"][1], (
        "the viewer on a new surface drew nothing for its structure")
    assert out["empty"][0] == out["empty"][1], (
        "the viewer on a kept surface opened differently from a viewer on a "
        "new one -- the last one's drawing, or the last window's size")
    assert out["full"][0] == out["full"][1], (
        "the viewer on a kept surface drew its structure differently from a "
        "viewer on a new one -- the last viewer's camera or setting survived")


def test_a_molecule_along_z_is_seen_side_on(demo):
    """§ 9.6: the fit looks along the axis the drawn atoms span least.

    THE SILENT FAILURE: the window's own camera looks down z, so a fit that
    only zooms shows a molecule lying along z end on -- every atom behind
    the first, one dot -- and nothing says anything is hidden.

    Each row is a pair drawn one after the other, each fitted on its load,
    that must cover the same share of the window, counted in painted
    pixels: a chain of four hydrogens lying along z and along x -- both
    seen side on -- and a square of four lying flat in the x-z plane and in
    the x-y plane -- both seen face on.  A chain seen end on paints nothing
    at all (measured), so a fit along the axis spanned MOST shows as the
    chain along x painting nothing.

    MUTATIONS THIS MUST FAIL AGAINST: a fit that keeps the window's view
    down z; a fit that looks along the axis spanned MOST; a wrong turn for
    the view along y."""
    out = demo.evaluate(
        """async () => {
            const { mount } = await import("/static/lib/molview/index.js");
            // ...HANDED THE PAGE'S ONE READER, as a page that mounts a viewer
            // hands it (`molview.md` § 4).
            const { ask } = await import("/static/lib/server.js");
            const ws = """ + _MEMORY_WORKSPACE + """;
            const chain = (k) => ({
                elements: ["H", "H", "H", "H"],
                positions: [0, 0.74, 2.0, 2.74].map((d) => {
                    const p = [0, 0, 0]; p[k] = d; return p; }),
                metadata: {} });
            // A square in the plane of axes a and b.
            const square = (a, b) => ({
                elements: ["H", "H", "H", "H"],
                positions: [[0, 0], [1.5, 0], [1.5, 1.5], [0, 1.5]].map((c) => {
                    const p = [0, 0, 0]; p[a] = c[0]; p[b] = c[1]; return p; }),
                metadata: {} });
            const painted = (h) => {
                const c = h.querySelector(".molviewer-window-canvas canvas");
                const flat = document.createElement("canvas");
                flat.width = c.width; flat.height = c.height;
                const g = flat.getContext("2d");
                g.drawImage(c, 0, 0);
                const px = g.getImageData(0, 0, flat.width, flat.height).data;
                let n = 0;
                for (let i = 0; i < px.length; i += 4) {
                    if (Math.abs(px[i] - px[0]) + Math.abs(px[i + 1] - px[1])
                        + Math.abs(px[i + 2] - px[2]) > 24) n++;
                }
                return n;
            };
            const drawn = async (h) => {
                await new Promise((r) => setTimeout(r, 0));
                for (let i = 0; i < 250; i++) {
                    const c = h.querySelector(".molviewer-window-busy");
                    if (c && c.hidden) return;
                    await new Promise((r) => setTimeout(r, 20));
                }
                throw new Error("the window's cover never came down");
            };
            const seen = async (structure) => {
                const h = document.createElement("div");
                h.style.width = "400px";
                document.body.appendChild(h);
                const v = await mount(h, ws, { server: { ask }, owner: "seen", mode: "readonly" });
                await v.data.installMolecule({ structure });
                await drawn(h);
                const n = painted(h);
                v.dispose();
                h.remove();
                return n;
            };
            return {
                "chain along z": await seen(chain(2)),
                "chain along x": await seen(chain(0)),
                "square in x-z": await seen(square(0, 2)),
                "square in x-y": await seen(square(0, 1)),
            };
        }"""
    )
    for turned, plain in (("chain along z", "chain along x"),
                          ("square in x-z", "square in x-y")):
        assert out[plain] > 0, f"the {plain} drew nothing: {out}"
        assert abs(out[turned] - out[plain]) <= 0.1 * out[plain], (
            f"the {turned} covers {out[turned]} pixels, the {plain} "
            f"{out[plain]} -- the fit did not turn to see it whole: {out}")


@pytest.mark.parametrize("width, mounts", [(340, False), (1100, True)],
                         ids=["narrower-than-its-floor", "wide-enough"])
def test_a_host_narrower_than_the_stylesheets_floor_says_so(
        page, molview_server, width, mounts):
    """`web/molview.md` § 8.2: the card's floor is the stylesheet's -- the
    card's `min-width`, the wider of the window and the panel plus the
    card's own surface (`molview.css`) -- and mount reads it there: a host
    narrower than it gets a blank card naming the floor, one wide enough
    gets the viewer.  The floor expected is the one this browser resolves
    for a card on this page, read apart from the mount.

    THE SILENT FAILURE (2.70.15): the floor read as the custom property's
    text, a `calc(...)` no number parses from, so no host was ever too
    narrow -- a viewer squeezed into a sliver, with no word."""
    page.set_viewport_size({"width": width, "height": 900})
    page.goto(f"{molview_server}/molview-demo")
    floor = page.evaluate("""() => {
        const card = document.createElement("div");
        card.className = "molviewer-card";
        document.body.appendChild(card);
        const px = parseFloat(getComputedStyle(card).minWidth);
        card.remove();
        return px;
    }""")
    assert floor > 0, floor
    if mounts:
        page.wait_for_selector(".molviewer-card .molviewer-rail button")
        assert page.locator(".molviewer-embed-error").count() == 0
    else:
        said = page.locator(".molviewer-embed-error")
        said.wait_for()
        assert f"needs at least {floor:g}px" in said.inner_text(), (
            floor, said.inner_text())


@pytest.mark.parametrize("scale", ["1", "2", "4"])
def test_a_picture_exported_is_the_view_as_drawn(demo, scale):
    """`web/molview.md` § 11.3: a picture is THE VIEW -- one frame is a
    `.png` rendered from the drawing as it is set, at "1×/2×/4× of the
    window".  Export → Image → Download on the benzene the demo shows hands
    the person a PNG of that size -- the window's own at 1×, twice it at 2×,
    four times at 4× -- with the molecule on it: more than the background's
    one colour.

    THE SILENT FAILURES: a blank picture -- captured before the drawing
    library painted, or from a cleared canvas -- with every node test green,
    since the stand-ins there answer the capture themselves; and the size
    asked not the size given -- measured 2026-11-15, every choice gave the
    one picture the canvas held, twice the window (the drawing library
    keeps its own pixels and its picture call takes no size); and the window
    left drawn at the picture's size."""
    import io
    from PIL import Image
    demo.locator(".molviewer-menu summary", has_text="Export").click()
    image = demo.locator(".molviewer-export-section", has_text="Image")
    image.wait_for()
    image.locator(".molviewer-export-btn", has_text="Download").click()
    asked = demo.locator("dialog.molviewer-export-dialog")
    asked.wait_for()
    asked.locator("select").first.select_option(scale)
    window = demo.evaluate("""(scale) => {
        const c = document.querySelector(".molviewer-window-canvas canvas");
        return [c.clientWidth * scale, c.clientHeight * scale];
    }""", int(scale))
    held = """() => {
        const c = document.querySelector(".molviewer-window-canvas canvas");
        return [c.width, c.height, c.style.width, c.style.height];
    }"""
    before = demo.evaluate(held)
    with demo.expect_download() as got:
        asked.locator("[data-action='confirm']").click()
    # ...AND THE WINDOW PUT BACK AS IT WAS: its pixels and its size on the
    # page, whatever size the picture was drawn at.
    assert demo.evaluate(held) == before, (demo.evaluate(held), before)
    picture = Image.open(io.BytesIO(open(got.value.path(), "rb").read()))
    assert got.value.suggested_filename.endswith(".png"), \
        got.value.suggested_filename
    assert list(picture.size) == window, (picture.size, window)
    colours = picture.convert("RGB").getcolors(maxcolors=1 << 20)
    assert colours is None or len(colours) > 1, colours


def test_a_movie_exported_holds_every_frame_at_the_size_asked(demo):
    """`web/molview.md` § 11.3's export table: a range of frames is a movie
    -- *"one frame → `.png`; more → the chosen `.webm` / `.gif`"* -- at the
    resolution asked.  The demo's six-frame trajectory, exported whole as a
    gif at 4×, is six frames each four times the window, and the window is put
    back as it was after every frame was drawn at that size.

    THE SILENT FAILURES: a movie of fewer frames than its range; and the
    window left drawn at the movie's size -- each frame is drawn at it for
    its capture (`3dmol-embed.js` `capture`).  (The movie's size alone
    cannot tell a frame drawn at that size from one stretched to it: the
    encoder sizes every frame to the movie.)"""
    import io
    from PIL import Image
    demo.click("#demo-trajectory")
    demo.wait_for_function(
        "() => (document.querySelector('.molviewer-frames-counter') || {})"
        "  .textContent === '1 / 6'")
    _settle(demo)
    demo.locator(".molviewer-menu summary", has_text="Export").click()
    image = demo.locator(".molviewer-export-section", has_text="Image")
    image.wait_for()
    image.locator(".molviewer-export-btn", has_text="Download").click()
    asked = demo.locator("dialog.molviewer-export-dialog")
    asked.wait_for()
    # THE WHOLE RANGE, typed as a person types it: the dialog offers the
    # frame on screen at both ends.
    asked.locator("input[type='number']").nth(0).fill("1")
    asked.locator("input[type='number']").nth(1).fill("6")
    asked.locator("select").nth(0).select_option("4")
    asked.locator("select").nth(1).select_option("gif")
    held = """() => {
        const c = document.querySelector(".molviewer-window-canvas canvas");
        return [c.width, c.height, c.style.width, c.style.height,
                c.clientWidth, c.clientHeight];
    }"""
    before = demo.evaluate(held)
    with demo.expect_download(timeout=120_000) as got:
        asked.locator("[data-action='confirm']").click()
    assert got.value.suggested_filename.endswith(".gif"), \
        got.value.suggested_filename
    movie = Image.open(io.BytesIO(open(got.value.path(), "rb").read()))
    assert (movie.n_frames, list(movie.size)) == (
        6, [before[4] * 4, before[5] * 4]), (movie.n_frames, movie.size, before)
    assert demo.evaluate(held) == before, (demo.evaluate(held), before)


def test_a_named_value_applied_is_made_by_the_servers_rule(demo):
    """§ 9.3, `model/structure.md` § 2.2d: the Metadata page's Apply -- the
    one place a person makes a row in the browser -- asks the server's one
    rule: a count stating no unit is not applied, the page saying why in the
    rule's words and keeping what was typed; its unit stated, it is applied;
    a unit its name carries is applied without it, the name saying it; a
    double click applies the row once and says nothing false.  THE SILENT
    FAILURE: the click waits for the server now -- a row the server refused
    set anyway, one it answered lost or set as typed, or a second click
    answered with a refusal of a row already applied."""
    from playwright.sync_api import expect
    demo.locator(".molviewer-panel-tab-option",
                 has_text="Metadata").first.click()
    _settle(demo)
    unit = demo.get_by_label("The named value's unit (1 for a count; blank "
                             "if the name ends in it)").first
    apply = demo.locator(".molviewer-info-editor").first.get_by_role(
        "button", name="Apply")
    said = demo.locator(".molviewer-info-error").first

    def typed(name, value, stated=""):
        demo.get_by_role("button", name="Add a named value").first.click()
        demo.get_by_label("The named value's name").first.fill(name)
        demo.get_by_label("The named value's value").first.fill(value)
        unit.fill(stated)

    typed("weight", "0.5")
    apply.click()
    expect(said).to_contain_text(
        "Not applied -- the named value ('weight'): a number whose name "
        "carries no unit")
    expect(demo.locator('[data-row="weight"]')).to_have_count(0)
    unit.fill("1")
    apply.click()
    expect(demo.locator('[data-row="weight"] .molviewer-info-value')
           ).to_have_text("0.5")
    typed("temperature_k", "300", "K")
    apply.click()
    expect(demo.locator('[data-row="temperature_k"] .molviewer-info-value')
           ).to_have_text("300")
    typed("n_layers", "3", "1")
    apply.dblclick()
    expect(demo.locator('[data-row="n_layers"]')).to_have_count(1)
    _settle(demo)
    expect(said).to_be_hidden()
