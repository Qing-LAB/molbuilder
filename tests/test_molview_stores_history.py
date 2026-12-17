"""The stores and the session history — every test derived from
``docs/web/molview.md``, never from the source it checks (§ 13).

The rows of ``docs/web/molview.md`` § 13.3 guarded here:

    § 9.5  the selection survives an editor switch
    § 9.5  a half-typed row constrains nothing
    § 9.5  by atom number crosses the numbering boundary once
    § 9.5  a label is a change to the truth
    § 9.6  the camera is not kept, saved or read back
    § 11.2 state is the truth, not the view of it
    § 11.2 there is no automatic write
    § 11.2 a bracketed change writes once, at the end
    § 1.1, § 11.2 an operation that declares no point: the next Retract
           discards its work
    § 11.2 a Retract spends unsaved work first
    § 11.2 Save state drops what was above it
    § 11.2 `load(0)` puts back the point you are on
    § 11.2 a read waits for a write that has not finished
    § 11.2 a new structure invalidates the old one's pending writes
    § 11.2 the history is offered as calls, not as a control
    § 11.3 the draft and a saved point are separate files

THE WORKSPACE IS THE REAL ONE (`molview.md` § 13.1): the history is handed
the page's own workspace door (`lib/workspace/dispatcher.js`, in one browser
tab on Node's own storage, `support.workspace_page`), its files on the app's
own routes (`support.node_esm.served`).  What the history wrote is read back through
that door (`readState`, `readDraft`) or seen on the wire (`writes()`).  The
history's other end -- a way to make a state and a way to put
one back -- is the test's own, because the history never looks inside either
(§ 11.2).  A filter is asked of the app's own `/api/selection/eval`, about a
structure the road saved, through a model from MolView's page
(`support.molview_page`).
"""
from __future__ import annotations

import json

import pytest

from support import molview_page, workspace_page
from support.node_esm import LIB, run_node
from support.road import saved_by_name

MODULE_DIR = LIB / "molview"
STORES = MODULE_DIR / "stores.js"
HISTORY = MODULE_DIR / "history.js"

PRELUDE = f"""
const S = await import({json.dumps(STORES.resolve().as_uri())});
"""


def _run(snippet: str):
    """A store's test: the stores alone, no page, no server."""
    return run_node([], PRELUDE + snippet)


#: The history's page script, after the workspace's (`support.workspace_page`:
#: ``ws``, the workspace's door, and ``writes()``, its writes on the wire).
HISTORY_PAGE = f"""
const H = await import({json.dumps(HISTORY.resolve().as_uri())});

/* Whose bytes these are (workspace.md § 4): the viewer's owner. */
const TAG = "test-viewer";

/* The history handed the real workspace, and the model's end: a way to make
 * a state and a way to put one back, which the history never looks inside. */
function makeHistory() {{
    const restored = [];
    let truth = "opened";
    const h = H.createHistory({{
        recordState: () => truth,
        restoreState: (s) => restored.push(s),
        workspace: ws,
        tag: TAG,
    }});
    return {{
        h, restored,
        edit: (t) => {{ truth = t; return h.edited(); }},
    }};
}}

/* The points the workspace holds for TAG, read back through its own door. */
async function pointsOf() {{
    const laid = [];
    for (let k = 0; k < 8; k += 1) {{
        if (await ws.readState(TAG, k) !== null) laid.push(k);
    }}
    return laid;
}}

/* The points written on the wire, in order -- each its step and the state
 * the history put in it.  A tag's draft is its id with `-draft`
 * (workspace.md § 4), so a write to any other id is a point. */
const pointWrites = () => writes()
    .filter((c) => !c.body.workspace_id.endsWith("-draft"))
    .map((c) => ({{ step: c.body.state_index, state: c.body.data.state }}));
"""


def _history(app_at, snippet: str, *, tab=None, **given):
    """A history's test on the page, the app at ``app_at`` answering:
    ``tab`` -- what this browser tab kept in an earlier opening (a page
    reopened in it); ``given`` -- values the test worked out in Python, as
    constants of the same names."""
    consts = "".join(f"const {k} = {json.dumps(v)};\n"
                     for k, v in given.items())
    return workspace_page.run(app_at, HISTORY_PAGE + consts + snippet,
                              tab=tab)


# ---------------------------------------------------------------------------
# § 9.5 — the selection
# ---------------------------------------------------------------------------

def test_the_selection_survives_an_editor_switch():
    """§ 13.3: "moving between click and filter mode leaves the selection exactly
    as it was."

    § 9.5: the selection is the truth; click and filter are two EDITORS of it.
    """
    out = _run(
        """
        const sel = S.createSelectionStore({});
        sel.add([3, 1, 7]);
        const before = sel.get();
        sel.setEditor("filter");
        const inFilter = sel.get();
        sel.setEditor("click");
        console.log(JSON.stringify({ before, inFilter, back: sel.get() }));
        """
    )
    assert out["before"] == [1, 3, 7]
    assert out["inFilter"] == [1, 3, 7], "switching editors moved the selection"
    assert out["back"] == [1, 3, 7]


def test_invert_takes_the_complement_and_reports_no_pick_trail():
    """`invert` is the COMPLEMENT against the atom count it is handed -- not
    against whatever happens to be drawn -- and, like All and an applied
    filter, it is NOT a click: order belongs to the ruler, and this store is a
    SET (`molview.md` § 9.5).
    """
    out = _run(
        """
        const sel = S.createSelectionStore({});
        sel.add([1, 3]);
        sel.invert(5);
        const state = sel.getState();
        console.log(JSON.stringify({
            selection: state.selection,
            keys: Object.keys(state).sort(),
        }));
        """
    )
    assert out["selection"] == [0, 2, 4], (
        f"invert is the complement against the count it was handed: {out['selection']}")
    assert "pickOrder" not in out["keys"], (
        "the snapshot must not carry an order field: this store is a set, and "
        "a second field for 'in what order' is what made the two tracks "
        "overlap (molview.md § 9.5)")


def test_isolate_survives_an_invert_that_empties_the_selection():
    """The switch is the user's, whichever operation emptied the selection.

    Invert follows the same rule as Clear -- the setting stays, and `isolateInEffect` decides whether anything
    is actually hidden."""
    out = _run(
        """
        const sel = S.createSelectionStore({});
        sel.add([0, 1, 2]);
        sel.setIsolate(true);
        const on = sel.getState().isolate;
        sel.invert(3);                      // everything was selected -> none is
        const state = sel.getState();
        console.log(JSON.stringify({
            on, after: state.isolate, selection: state.selection,
        }));
        """
    )
    assert out["on"] is True
    assert out["selection"] == []
    assert out["after"] is True, (
        "invert un-set the switch the user had pressed; with nothing selected "
        "the whole structure is drawn, which is `isolateInEffect`'s job")


def test_a_half_typed_row_constrains_nothing():
    """§ 13.3: "a blank row combined under AND leaves the other rows' result
    intact rather than emptying it."

    § 9.5: "You have not told me anything to intersect with yet" is the correct
    reading of a blank row; treating it as "match nothing" would make the panel
    feel broken mid-typing.
    """
    out = _run(
        """
        const one = S.buildRule([{ kind: "by_element", value: "Au" }], "and");
        const withBlank = S.buildRule([
            { kind: "by_element", value: "Au" },
            { kind: "by_residue", value: "   " },
        ], "and");
        const allBlank = S.buildRule([{ kind: "by_element", value: "" }], "and");
        const none = S.buildRule([], "and");
        console.log(JSON.stringify({
            one, withBlank, allBlank, none,
            same: JSON.stringify(one) === JSON.stringify(withBlank),
        }));
        """
    )
    assert out["same"] is True, (
        f"a blank row changed the rule: {out['one']} vs {out['withBlank']}"
    )
    assert out["allBlank"] is None and out["none"] is None, (
        "no rows means no filter at all — not a filter that matches nothing"
    )


def test_by_atom_index_crosses_the_numbering_boundary_exactly_once():
    """§ 13.3: "a typed range like `1-4, 6` selects the atoms a user would count
    off on screen, at any structure size, without drifting by one — and the shift
    happens at one point, not at each row."
    """
    out = _run(
        """
        const rule = S.buildRule([{ kind: "by_index", value: "1-4, 6" }], "and");
        const two = S.buildRule([
            { kind: "by_index", value: "1-4" },
            { kind: "by_index", value: "10-11" },
        ], "or");
        const named = S.buildRule([{ kind: "by_element", value: "Au" }], "and");
        console.log(JSON.stringify({ rule, two, named }));
        """
    )
    assert out["rule"] == {"op": "by_index_range", "expression": "0-3, 5"}, (
        f"the typed range must shift once, into the server's rule: {out['rule']}"
    )
    assert [r["expression"] for r in out["two"]["operands"]] == ["0-3", "9-10"], (
        "each index row shifts, and shifts once"
    )
    assert out["named"] == {"op": "by_element", "elements": ["Au"]}, (
        f"a row that compares names to names must never touch a number: {out['named']}"
    )


#: A label a person wrote on the peptide, on atoms of both its residues.
LABEL = "anchor"
#: What a person types in each kind's row (§ 9.5's table), on the peptide.
TYPED = {"by_element": "N, O", "by_index": "1-4, 6",
         "by_residue": "ALA", "by_label": LABEL}


@pytest.fixture(scope="module")
def peptide(isolated_projects_root_module):
    """The peptide the one build door builds (`builders.build`, the Build
    tab's `/api/build/molecule`) -- its residue names the builder's own --
    with :data:`LABEL` written on three of its atoms (`Structure.set_label`),
    saved as the road saves one (`support.road.saved_by_name`): the
    structure, and the pairs a page opens it by."""
    from molbuilder.builders import build
    structure = build("peptide", "GA").structure
    structure.set_label(LABEL, [2, 6, 10])
    return structure, saved_by_name(isolated_projects_root_module,
                                    {"peptide": structure})


def test_the_rule_vocabulary_is_the_servers(app_at, peptide):
    """A row kind the panel offers whose rule the server cannot evaluate --
    a rule name `molbuilder/selection.py` does not know, a field it reads
    otherwise, an atom number shifted twice or not at all -- selects nothing
    or the wrong atoms, and no test of the panel alone notices: one that
    compares the rule built with a shape typed beside it passes it.

    § 9.5: four kinds of rule, and they compose; filtering is a question
    asked of the server.  `stores.js` `FILTER_ROWS`: the rules are the
    server's vocabulary, one table the menu and the rule builder both read.
    § 13.1: the server is the app's own route.  Every kind the menu offers
    is applied through the model's selection door to `/api/selection/eval`,
    about a structure the road saved (:func:`peptide`), and then two kinds
    under Match any; the atoms each matched are the ones the structure says,
    worked out here -- an atom number as a person counts it off on screen,
    from 1 (§ 9.5, § 11.5).
    """
    structure, pairs = peptide
    of_element = [i for i, e in enumerate(structure.elements) if e in ("N", "O")]
    expected = {
        "by_element": of_element,
        "by_index": [n - 1 for n in (1, 2, 3, 4, 6)],
        "by_residue": [i for i, r in enumerate(structure.residue_names)
                       if r == "ALA"],
        "by_label": structure.label(LABEL),
    }
    out = molview_page.run(app_at, pairs, """
        const { FILTER_ROWS } = await import(STORES_AT);
        const m = await loaded("peptide");
        const sel = m.selection;

        /* The rows applied, from an empty selection: a filter the server
         * could not answer leaves it empty. */
        async function applied(rows, combinator) {
            while (sel.getState().filters.length) sel.removeFilter(0);
            sel.clear();
            rows.forEach((row) => sel.addFilter(row));
            sel.setCombinator(combinator);
            await sel.applyFilter();
            return sel.get();
        }

        const matched = {};
        const untried = [];
        for (const row of FILTER_ROWS) {
            if (!(row.kind in TYPED)) { untried.push(row.kind); continue; }
            matched[row.kind] = await applied(
                [{ kind: row.kind, value: TYPED[row.kind] }], "and");
        }
        const composed = await applied([
            { kind: "by_element", value: TYPED.by_element },
            { kind: "by_label", value: TYPED.by_label },
        ], "or");
        console.log(JSON.stringify({ matched, untried, composed }));
        """, given={"TYPED": TYPED, "STORES_AT": STORES.resolve().as_uri()})
    assert out["untried"] == [], (
        f"the menu offers a row kind this test types nothing for, so nothing "
        f"shows the server evaluates its rule: {out['untried']}")
    assert set(out["matched"]) == set(expected), out["matched"]
    for kind, atoms in expected.items():
        assert sorted(out["matched"][kind]) == atoms, (
            f"a {kind} row typed {TYPED[kind]!r} matched "
            f"{out['matched'][kind]}, not the atoms the structure says: "
            f"{atoms}")
    assert sorted(out["composed"]) == sorted(set(of_element)
                                             | set(structure.label(LABEL))), (
        f"two rows under Match any must match every atom either matches: "
        f"{out['composed']}")


def test_a_label_is_written_through_the_model_not_the_store():
    """§ 9.5: writing a label "is a change to the structure … so it behaves like
    every other truth change and not like its neighbours."

    § 9.4: it is the one truth change reached through the selection door, which
    is precisely why it is listed in § 9.3's table where the gate can see it. A
    change the gate cannot see is a change the gate does not stop.
    """
    out = _run(
        """
        const wrote = [];
        const sel = S.createSelectionStore({
            writeLabel: (name, atoms) => { wrote.push({ name, atoms }); return true; },
        });
        sel.add([2, 5]);
        sel.writeLabel("anchor");
        console.log(JSON.stringify({ wrote }));
        """
    )
    assert out["wrote"] == [{"name": "anchor", "atoms": [2, 5]}], (
        "a label must leave the store through the door the gate stands on"
    )


def test_the_panel_is_handed_one_settled_state_whole():
    """A fact the store keeps but leaves out of the snapshot never reaches
    the panel: a switch added to the store is accepted and kept, and its
    button never lights.

    § 8.4: the panel is given ONE snapshot — what is selected, which editor
    is showing, the rows and how they combine, and every switch — handed over
    on subscribing and again after every change.  A FACT THE STORE KEEPS BUT
    DOES NOT HAND OVER DOES NOT EXIST, so the check is what the snapshot
    carries: every switch the store keeps, at the value it keeps, beside the
    facts that are not switches.
    """
    out = _run(
        """
        const sel = S.createSelectionStore({});
        // Handed one on subscribing, so the first paint needs no separate fetch.
        const seen = [];
        sel.subscribe((state) => seen.push(state));
        const onSubscribe = seen.length;

        sel.toggle(7); sel.toggle(2); sel.toggle(5);
        sel.setIsolate(true);
        sel.setSwitch("showIndex", true);
        sel.addFilter({ kind: "by_element", value: "Au" });
        sel.setCombinator("or");
        sel.setEditor("filter");
        const latest = seen[seen.length - 1];

        console.log(JSON.stringify({
            onSubscribe,
            latest,
            switches: sel.switches(),
        }));
        """
    )
    latest = out["latest"]
    assert out["onSubscribe"] == 1, (
        "subscribing must hand over a state immediately, or the first paint "
        "needs a separate fetch"
    )
    assert latest["selection"] == [7, 2, 5], (
        "clicks APPEND -- `toggle` does not sort, so what a click-built "
        "selection holds is what was clicked.  That is a fact about this "
        "store, not an order promise: `add`, `all`, `invert` and a filter all "
        "sort, and nothing may depend on the difference (molview.md § 9.5)")
    assert latest["isolate"] is True
    assert latest["filters"] == [{"kind": "by_element", "value": "Au"}]
    assert latest["combinator"] == "or"
    assert latest["mode"] == "filter", "which editor is showing never arrived"
    # `filterOutcome` is what the last apply matched, so the panel can say
    # "that rule found nothing" — which an empty selection alone cannot
    # distinguish from never having filtered.
    assert "filterOutcome" in latest, (
        f"the snapshot carries no filter outcome: {sorted(latest)}")
    missing = {name: value for name, value in out["switches"].items()
               if latest.get(name, "absent") != value}
    assert out["switches"] and not missing, (
        f"switches the store keeps did not reach the snapshot as it keeps "
        f"them, so their buttons cannot show them: {missing}")


def test_a_filter_row_is_edited_one_at_a_time():
    """§ 8.4: "a user adds a row, types in it, changes its kind, removes it, and
    chooses how the rows combine — each of those is its own small change, because
    that is what the controls are."

    A surface that only accepted the whole set at once would make the panel
    rebuild and re-send state it was in the middle of editing.
    """
    out = _run(
        """
        const sel = S.createSelectionStore({});
        const states = [];
        sel.subscribe((s) => states.push(s.filters));

        sel.addFilter();                                  // "+ Add filter"
        const blankRow = states[states.length - 1];
        sel.updateFilter(0, { value: "Au" });              // typing
        sel.addFilter({ kind: "by_label", value: "" });
        sel.updateFilter(1, { kind: "by_residue" });       // re-kinding
        const two = states[states.length - 1];
        sel.removeFilter(0);                              // the row's ×
        console.log(JSON.stringify({
            blankRow, two, afterRemove: states[states.length - 1],
        }));
        """
    )
    assert out["blankRow"] == [{"kind": "by_element", "value": ""}], (
        "adding a row must give a blank row of a sensible default kind, not "
        f"require the caller to supply one: {out['blankRow']}"
    )
    assert out["two"] == [{"kind": "by_element", "value": "Au"},
                          {"kind": "by_residue", "value": ""}], (
        f"each edit must touch only its own row: {out['two']}"
    )
    assert out["afterRemove"] == [{"kind": "by_residue", "value": ""}]


def test_filtering_asks_the_server_and_holds_no_matching_logic():
    """§ 9.5: "Filtering is a question asked of the server, not a scan done here.
    MolView holds no matching logic" — the same boundary as § 2's: one place
    decides what a structure means.
    """
    out = _run(
        """
        const asked = [];
        const sel = S.createSelectionStore({
            resolveFilter: async (rule) => { asked.push(rule); return [4, 9]; },
        });
        sel.add([1]);
        sel.addFilter({ kind: "by_element", value: "Au" });
        const result = await sel.applyFilter();
        console.log(JSON.stringify({ asked, result, selection: sel.get() }));
        """
    )
    assert out["asked"] == [{"op": "by_element", "elements": ["Au"]}]
    assert out["selection"] == [4, 9], (
        "applying a filter REPLACES the selection (§ 9.5)"
    )


# ---------------------------------------------------------------------------
# § 9.6 — the camera is not kept, saved or read back
# ---------------------------------------------------------------------------


def test_isolate_stays_on_when_the_selection_empties():
    """Isolate is a preference, and it stays where you put it (user,
    2026-09-07).

    Nothing left to show is a reason to draw everything, not to forget the
    setting, and the renderer says exactly that (`isolateInEffect`).
    """
    out = _run(
        """
        const sel = S.createSelectionStore({});
        sel.add([0, 1]);
        sel.setSwitch("isolate", true);
        const isolating = sel.getState().isolate;

        const seen = [];
        sel.subscribe((s) => seen.push({ isolate: s.isolate, selection: s.selection }));
        sel.clear();
        const atClear = seen[seen.length - 1];   // the snapshot the clear sent

        // And it does not switch itself back on when atoms are picked again:
        // it is a switch the user sets.
        sel.add([2]);
        console.log(JSON.stringify({
            isolating,
            afterClear:   sel.getState().isolate,
            snapshotSaw:  atClear,
            afterPicking: sel.getState().isolate,
        }));
        """
    )
    assert out["isolating"] is True
    assert out["afterClear"] is True, (
        "isolate un-set itself when the selection emptied -- the user pressed "
        "the button and the store took it back"
    )
    assert out["snapshotSaw"] == {"isolate": True, "selection": []}, (
        f"the snapshot rewrote the switch: {out['snapshotSaw']}.  A reader "
        f"seeing isolate ON with nothing selected is correct and expected -- "
        f"`isolateInEffect` is what decides whether anything is hidden"
    )
    assert out["afterPicking"] is True, (
        "isolate was still set, so picking an atom again must simply start "
        "hiding the rest -- which is what the button was pressed for")


def test_a_drawing_setting_is_not_a_switch():
    """§ 9.6's test, which is checkable rather than a convention: "does working
    out what a frame contains require reading it?"

    A switch the frame calculation has to read belongs to `selection`; a setting
    the sealed layer applies without that calculation ever seeing it belongs to
    `view`. Neither store may hold the other's.
    """
    out = _run(
        """
        const sel = S.createSelectionStore({});
        const view = S.createViewStore();
        sel.setSwitch("style", "sphere");        // a drawing setting, not a switch
        view.set("isolate", true);               // a switch, not a drawing setting
        console.log(JSON.stringify({
            switches: Object.keys(sel.switches()).sort(),
            view: Object.keys(view.get()).sort(),
            styleLeaked: "style" in sel.switches(),
            isolateLeaked: "isolate" in view.get(),
        }));
        """
    )
    assert out["styleLeaked"] is False, "a drawing setting got into the switches"
    assert out["isolateLeaked"] is False, "a switch got into the drawing settings"
    assert out["switches"] == ["forceScale", "isolate", "showAxis", "showCell",
                               "showForces", "showIndex"], (
        f"the switches must be exactly § 6.2's: {out['switches']}"
    )


# ---------------------------------------------------------------------------
# § 11.2 — the history
# ---------------------------------------------------------------------------

def test_an_edit_refreshes_the_session_copy_and_lays_down_no_point(app_at):
    """A change that rewrote a point already laid would send Retract back to
    something other than the point as it was laid; a change that skipped the
    draft would be lost to a reload.

    § 11.2 and § 11.3 — the two rules that must not collapse into each other
    (§ 13.3: "a change rewrites the draft and never a point already laid").
    Every change **refreshes the draft**, what would be lost if the tab
    closed; a point is laid only when one is asked for — `save`, which an
    operation declaring `checkpoint` and Save state both call — never by the
    change itself.  Persistence is about the accident; the timeline is about
    going back.
    """
    out = _history(app_at, """
        const { h, edit } = makeHistory();
        await h.anchor();                        // opening a structure
        await __quiet();
        const pointsAfterOpen = (await pointsOf()).length;
        await edit("one"); await edit("two"); await edit("three");
        await __quiet();
        console.log(JSON.stringify({
            pointsAfterOpen,
            points:  await pointsOf(),
            draft:   await ws.readDraft(TAG),
            badge:   h.uncommitted,
            at:      h.state_index,
        }));
        """)
    assert out["pointsAfterOpen"] == 1, "opening a structure lays down point 0"
    assert out["points"] == [0], (
        f"a change laid down a point of its own — nobody asked for one: "
        f"{out['points']}"
    )
    assert out["at"] == 0, "an edit moved the position on the sequence"
    assert out["draft"]["state"] == "three", (
        f"the draft does not hold the latest edit, so a reload would lose it: "
        f"{out['draft']!r}"
    )
    # AND WHERE THAT LEFT YOU (molview.md § 11.2a).  A reopened page builds a
    # fresh viewer that starts at position 0 with no sequence, so these three are
    # the only way it can come back standing where the user left off.  Asserted
    # as a whole envelope rather than key-by-key: this is the shape the reader
    # in `adopt()` expects, and the two drifting apart is the failure that would
    # restore the right structure into the wrong place on the sequence.
    stamp = out["draft"].get("v")
    assert out["draft"] == {
        "v": stamp, "state": "three", "at": 0, "highest": 0, "dirty": True,
    }, f"the draft does not describe where the session was: {out['draft']!r}"
    # The version stamp is not decoration: the reader parses the bytes, looks for
    # it, and hands back nothing without it. Every save went in unstamped until
    # 2026-08-02 and no read ever came back out.
    assert isinstance(stamp, int), "the draft carries no version stamp"
    assert out["badge"] is True, (
        "an edit must raise the badge — the work is kept against an accident, "
        "but it is not on the sequence and Retract cannot reach it"
    )


def test_one_retract_discards_every_change_no_point_holds(app_at):
    """A Retract that stepped back one change at a time through work no point
    holds -- or kept some of it -- would leave the user between states nobody
    chose to come back to.

    § 13.3 (§ 1.1, § 11.2): "an operation that declares no point raises the
    badge, and the next Retract discards its work" — three such changes are
    one stretch of work on top of point 0, and one Retract lands on point 0.
    """
    out = _history(app_at, """
        const { h, edit, restored } = makeHistory();
        await h.anchor();                        // point 0 == "opened"
        edit("one"); edit("two"); edit("three");
        await h.undo();
        console.log(JSON.stringify({
            restored, at: h.state_index, badge: h.uncommitted,
        }));
        """)
    assert out["restored"] == ["opened"], (
        f"undo must land on the state before all three edits: {out['restored']}"
    )
    assert out["at"] == 0
    assert out["badge"] is False


def test_a_retract_spends_unsaved_work_first(app_at):
    """A first Retract that skipped the point under unsaved work would throw
    away what the user had decided to keep along with what they just did.

    § 13.3: "from a point with work no point holds on top, one Retract lands
    ON that point with the work discarded; a second lands on the point before
    it."  § 11.2: the first press undoes what you just did.
    """
    out = _history(app_at, """
        const { h, edit, restored } = makeHistory();
        await h.anchor();                        // point 0 == "opened"
        edit("first edit");
        await h.save(1);                         // point 1 == "first edit"
        edit("unsaved work");                    // sits on top of point 1

        await h.undo();
        const afterFirst = { at: h.state_index, restored: restored.slice() };
        await h.undo();
        const afterSecond = { at: h.state_index, restored: restored.slice() };
        console.log(JSON.stringify({ afterFirst, afterSecond }));
        """)
    assert out["afterFirst"]["at"] == 1, (
        "the first Retract must land ON the saved point, discarding the edits — "
        f"it went to {out['afterFirst']['at']}"
    )
    assert out["afterFirst"]["restored"] == ["first edit"]
    assert out["afterSecond"]["at"] == 0, (
        "only the second Retract steps to the point before it"
    )
    assert out["afterSecond"]["restored"] == ["first edit", "opened"]


def test_save_state_drops_what_was_above_it(app_at):
    """A save on a retracted point that kept the abandoned points would let
    a step forward -- or a later session -- land on a path the user left.

    § 13.3: "after retracting past two points and saving, stepping forward is
    no longer possible — the abandoned points are gone."  § 11.2: the moment
    a user commits to a different path, the abandoned one stops existing —
    in this session and in the workspace's files (§ 11.2a, `pruneStatesAbove`).
    """
    out = _history(app_at, """
        const { h, edit } = makeHistory();
        await h.anchor();
        edit("a"); await h.save(1);              // point 1
        edit("b"); await h.save(1);              // point 2
        const top = h.state_index;

        await h.load(-1);                        // back to 1
        await h.load(-1);                        // back to 0
        edit("different path");
        await h.save(1);                         // a new point 1, dropping 2
        const afterSave = h.state_index;
        const forward = await h.load(+1);        // nothing above to step into
        await __quiet();
        console.log(JSON.stringify({
            top, afterSave, forward, abandoned: await ws.readState(TAG, 2),
        }));
        """)
    assert out["top"] == 2
    assert out["afterSave"] == 1
    assert out["forward"] is None, (
        "stepping forward must be impossible after a save dropped the abandoned "
        f"points: {out['forward']}"
    )
    assert out["abandoned"] is None, (
        f"the abandoned point is still in the workspace, for a later session "
        f"to find: {out['abandoned']!r}"
    )


def test_stepping_forward_lasts_until_you_save(app_at):
    """A Retract that could not be stepped forward again would make every
    look back a loss.

    § 11.2: "After a Retract you can step forward again into the points you
    moved away from. The next edit or save ends that."
    """
    out = _history(app_at, """
        const { h, edit } = makeHistory();
        await h.anchor();
        edit("a"); await h.save(1);
        edit("b"); await h.save(1);
        await h.load(-1);
        const back = h.state_index;
        const forward = await h.load(+1);
        console.log(JSON.stringify({ back, forward }));
        """)
    assert out["back"] == 1
    assert out["forward"] == 2, "a Retract must be reversible until a save"


def test_load_zero_puts_back_the_point_you_are_on_without_moving(app_at):
    """`load(0)` read as "move by nothing" from the anchor, or as a step,
    would put back the wrong point or move the user off theirs.

    § 11.2: `load(0)` is not "move by nothing" — it is a different verb. The
    three things this surface does are *step back*, *step forward*, and
    *restore where I was*, and this is the third.  On a fresh viewer it adopts
    the stored sequence
    (`test_a_sequence_outlives_its_page_and_a_fresh_viewer_takes_it_up`).
    """
    out = _history(app_at, """
        const { h, edit, restored } = makeHistory();
        await h.anchor();
        edit("a"); await h.save(1);
        edit("b"); await h.save(1);              // sitting on point 2

        const at = await h.load(0);
        console.log(JSON.stringify({
            at, position: h.state_index, restored,
        }));
        """)
    assert out["at"] == 2 and out["position"] == 2, (
        f"load(0) must put back the point you were on, and not move: {out}"
    )
    assert out["restored"] == ["b"], (
        "load(0) put back another point than the current one"
    )


def test_a_bracketed_change_writes_once_at_the_end(app_at):
    """A write landing mid-bracket stores a structure that never existed:
    the new positions carrying the previous file's labels.

    § 13.3: "a write requested mid-bracket does not land until the bracket
    closes, and what lands is the settled state."  § 11.2: between the
    coordinates arriving and the labels arriving, the viewer holds the new
    positions with the previous file's labels.
    """
    out = _history(app_at, """
        const { h, edit } = makeHistory();
        await h.anchor();
        await __quiet();
        __calls.length = 0;

        h.beginChange();
        const during = h.writeState;
        edit("halfway"); await h.save(1);
        edit("also halfway"); await h.save(1);
        await __quiet();
        const midBracket = writes().length;
        edit("settled");
        await h.endChange();
        await __quiet();
        console.log(JSON.stringify({
            during, midBracket, after: pointWrites().map((w) => w.state),
        }));
        """)
    assert out["during"] == "changing"
    assert out["midBracket"] == 0, (
        f"a write landed while the structure was halfway between two files: "
        f"{out['midBracket']}"
    )
    assert len(out["after"]) == 1, (
        f"a bracket must write once, not once per request: {out['after']}"
    )
    assert out["after"] == ["settled"], (
        f"what lands must be the SETTLED state, not the halfway one: {out['after']}"
    )


def test_a_saved_state_wins_over_a_routine_write_held_beside_it(app_at):
    """A routine write held after a save and sent in its place would leave
    the user's Save state unsaved, the position where it was.

    § 11.2: "At most one is remembered; if a SAVED STATE is among them, that
    is the one sent, and a routine write arriving after it does not replace it."

    Two rules of § 11.2 meet here and it is worth separating them, because they
    answer different questions:

      - WHICH BYTES land is settled by "what lands is the settled state" — so
        they are taken when the write goes out, not when it was asked for.
      - WHICH REQUEST wins is what this rule decides, and the difference between
        a save and a routine write is that A SAVE MOVES YOUR POSITION. So the
        assertion is about the position, not the payload.

    Getting that backwards would mean holding stale bytes in order to honour a
    rule that was never about bytes.
    """
    out = _history(app_at, """
        const { h, edit } = makeHistory();
        await h.anchor();
        await __quiet();
        __calls.length = 0;

        h.beginChange();
        edit("halfway"); await h.save(1);         // a SAVE, held
        edit("also halfway"); await h.save(0);    // a routine write, held after it
        edit("settled");                          // the change finishes
        await h.endChange();
        await __quiet();
        console.log(JSON.stringify({
            wrote: pointWrites(),
            at: h.state_index,
            badge: h.uncommitted,
        }));
        """)
    assert len(out["wrote"]) == 1, f"a bracket must write once: {out['wrote']}"
    assert out["at"] == 1, (
        "the held SAVE is the one that went out, so the position moved — a "
        f"routine write would have left it at 0: {out['at']}"
    )
    assert out["wrote"][0]["step"] == 1
    assert out["wrote"][0]["state"] == "settled", (
        f"the bytes must be the settled state, not the halfway one: {out['wrote']}"
    )
    assert out["badge"] is False, "a landed save clears the badge"


def test_a_new_structure_drops_what_was_held_for_the_old_one(app_at):
    """A write held for the structure just replaced, sent after the new one
    opened, would put an old state over the freshly opened structure.

    § 13.3: "a save still in flight when a new structure is opened does not
    apply its state over the new one."  § 11.2: the more authoritative
    statement about what the structure is beats whatever is in flight.
    """
    out = _history(app_at, """
        const { h, edit } = makeHistory();
        await h.anchor();
        await __quiet();

        h.beginChange();
        edit("belongs to the OLD structure");
        await h.save(1);                          // held, never sent
        __calls.length = 0;

        // A new structure arrives and anchors over it.
        edit("the NEW structure");
        await h.anchor();
        await h.endChange();
        await __quiet();

        console.log(JSON.stringify({
            wrote: pointWrites(),
            at: h.state_index,
        }));
        """)
    assert out["wrote"] == [{"step": 0, "state": "the NEW structure"}], (
        f"a held write for the replaced structure was applied over the new "
        f"one, or the new one's point 0 never went out: {out['wrote']}"
    )
    assert out["at"] == 0, "a new structure anchors at point 0"


def test_the_mechanism_never_looks_inside_a_state(app_at):
    """A history that read, reshaped or refused what it was handed would
    need a new mechanism for every new thing the truth carries — and a
    trajectory saved through it would come back changed.

    § 11.2: "The mechanism does not know or care what is in it … So NOTHING
    ABOUT SAVING CONSTRAINS WHAT MAY BE SAVED."  Each state is read back
    through the workspace's own door exactly as it was handed over.
    """
    out = _history(app_at, """
        // States that are not text at all, and are never the same shape twice.
        const shapes = [
            { frames: [[[0,0,0]]], labels: {} },
            "a string",
            [1, 2, 3],
            null,
        ];
        let which = 0;
        const h = H.createHistory({
            recordState: () => shapes[which],
            restoreState: () => {},
            workspace: ws,
            tag: TAG,
        });
        await h.anchor();
        for (which = 1; which < shapes.length; which++) { h.edited(); await h.save(1); }
        await __quiet();
        const points = [];
        for (let k = 0; k < shapes.length; k += 1) {
            points.push((await ws.readState(TAG, k)).state);
        }
        console.log(JSON.stringify({ points }));
        """)
    assert out["points"][0] == {"frames": [[[0, 0, 0]]], "labels": {}}, (
        "a structure with frames must pass through untouched — frames are the "
        "truth and need no new mechanism"
    )
    assert out["points"][1:] == ["a string", [1, 2, 3], None], out["points"]


# ---------------------------------------------------------------------------
# § 11.2 — a read waits for a write that has not finished
# ---------------------------------------------------------------------------

def test_a_read_cannot_answer_from_before_a_write_that_is_under_way(app_at):
    """A read of "put me back where I am" asked while a save is on its way,
    answered early, hands back the point before it — or finds the save's
    bytes not yet written.

    § 11.2: "a read waits for a write that has not finished" — finished
    meaning the server has answered it.  `save` moves the position the
    moment the point is handed to the workspace, which sends it without
    waiting; the read then waits for the server's answer to every point
    already handed over before it fetches, so it asks for the point the save
    created and finds its bytes stored.

    What is asserted is the property, not the mechanism: interleaved as
    tightly as this module allows, the read answers about the point the save
    created.
    """
    out = _history(app_at, """
        const { h, restored, edit } = makeHistory();
        await h.anchor();
        await edit("first edit");
        await h.save(1);
        await edit("second edit");

        // Started, not awaited — then a read immediately behind it.
        const saving = h.save(1);
        const reading = h.load(0);
        await saving;
        const target = await reading;
        await __quiet();

        console.log(JSON.stringify({
            target, restored, points: await pointsOf(),
        }));
        """)
    assert out["points"] == [0, 1, 2], (
        f"the save did not land: {out['points']}"
    )
    assert out["target"] == 2, (
        f"the read answered about point {out['target']}, which the save had "
        f"already moved past"
    )
    assert out["restored"] == ["second edit"], (
        f"the read returned bytes from before the save: {out['restored']}"
    )


def test_a_sequence_outlives_its_page_and_a_fresh_viewer_takes_it_up(app_at):
    """PINS molview.md § 11.2a — coming back to a session without re-opening the file.

    § 11.2 says the sequence is persistent: "it outlives the page". A reopened
    page builds a FRESH viewer, so `load(0)` is the one call that has to work
    before anything has been installed. It used to refuse — `if (!anchored)
    return null` — which made that sentence false: the bytes sat on disk and
    nothing could reach them.

    WHAT COMES BACK IS THE DRAFT, NOT THE POINT. The point is where the user last
    chose to be able to return to; the draft is what was actually on screen.
    Coming back to the point throws away every edit made after it, silently,
    because the structure that appears looks perfectly reasonable.

    The second session is the page reopened in the same browser tab: a new
    page, a new history, sharing only what the tab kept and the server's
    files.
    """
    first = _history(app_at, """
        // Session one: open, edit, save a point, then edit again.
        const one = makeHistory();
        await one.h.anchor();
        await one.edit("after-open");
        await one.h.save(1);              // the point the user chose
        await one.edit("work-since-the-save");
        await __quiet();
        console.log(JSON.stringify({ tab: tabStorage() }));
        """)
    out = _history(app_at, """
        // Session two: the page reopened in the same tab builds a new viewer.
        const two = makeHistory();
        const beforeAdopt = { at: two.h.state_index, badge: two.h.uncommitted };
        const adopted = await two.h.load(0);
        // READ THE MOMENT IT LANDS. The Retract below correctly lowers the
        // badge, so asking afterwards measures the retract, not the restore.
        const afterAdopt = {
            at: two.h.state_index, badge: two.h.uncommitted,
            restored: two.restored.slice(),
        };

        // And the sequence is usable: Retract spends the unsaved work first,
        // landing on the point that was saved (§ 11.2).
        const retracted = await two.h.load(-1);

        console.log(JSON.stringify({
            beforeAdopt,
            adopted,
            restored: afterAdopt.restored,
            at: afterAdopt.at,
            badge: afterAdopt.badge,
            retracted,
            atAfterRetract: two.h.state_index,
            restoredAfterRetract: two.restored[two.restored.length - 1],
        }));
        """, tab=first["tab"])
    assert out["beforeAdopt"] == {"at": 0, "badge": False}, (
        "a fresh viewer must start knowing nothing — otherwise this test is "
        "measuring leftover state, not a restore"
    )
    assert out["adopted"] == 1, (
        f"load(0) on a fresh viewer did not take up the sequence: {out['adopted']!r}. "
        f"§ 11.2 says it outlives the page"
    )
    assert out["restored"][0] == "work-since-the-save", (
        f"the reopened page came back to the POINT, losing the work done after "
        f"it — the exact loss persistence exists to prevent: {out['restored']!r}"
    )
    assert out["at"] == 1, (
        f"the work came back but the position did not: standing on {out['at']}, "
        f"not on the point the session was on. Retract would go somewhere the "
        f"user never was"
    )
    assert out["badge"] is True, (
        "the badge came back down over work that is not on the sequence — a "
        "history that lies about this loses work silently (§ 11.2)"
    )
    # And the adopted sequence actually works.
    assert out["retracted"] == 1 and out["atAfterRetract"] == 1, (
        f"Retract on an adopted sequence did not spend the unsaved work first: "
        f"{out['retracted']!r} / {out['atAfterRetract']!r}"
    )
    assert out["restoredAfterRetract"] == "after-open", (
        f"Retract restored the wrong point: {out['restoredAfterRetract']!r}"
    )


def test_a_first_visit_finds_nothing_and_stays_empty(app_at):
    """A first visit read as a restore would put something on screen nobody
    opened, or write a sequence over nothing.

    The other half of § 11.2a: no draft is a FIRST VISIT, not a failure.
    `load(0)` answers null, the viewer stays EMPTY and ready for an install,
    nothing is restored, and nothing is written — adopting is not anchoring.
    """
    out = _history(app_at, """
        const fresh = makeHistory();
        const answer = await fresh.h.load(0);
        await __quiet();
        console.log(JSON.stringify({
            answer, restored: fresh.restored, wrote: writes().length,
        }));
        """)
    assert out["answer"] is None, "a first visit must answer nothing"
    assert out["restored"] == [], "nothing was stored, so nothing may be restored"
    assert out["wrote"] == 0, (
        "adopting wrote something — it must not: the sequence being taken up is "
        "the one that was already there (§ 11.2a, adopting is not anchoring)"
    )


#: (who wrote it, the draft as it wrote it) -- 2.110.0's held the viewer's own
#: working copy (`structure`, `coordinates`, `selection`), its stamp 1.
_DRAFTS_OF_ANOTHER_BUILD = [
    ("2.110.0", {"v": 1, "state": {
        "structure": {"elements": ["H", "H"], "annotations": [{}, {}]},
        "coordinates": {"frames": [[[0, 0, 0], [0, 0, 0.74]]],
                        "forcesPerFrame": None, "rowsPerFrame": None},
        "selection": []}, "at": 3, "highest": 3, "dirty": True}),
    ("a later molbuilder", {"v": 99, "state": "from-a-later-molbuilder",
                            "at": 3, "highest": 3}),
]


@pytest.mark.parametrize("who, draft", _DRAFTS_OF_ANOTHER_BUILD,
                         ids=[w for w, _ in _DRAFTS_OF_ANOTHER_BUILD])
def test_a_draft_this_build_cannot_read_is_not_guessed_at(app_at, who, draft):
    """A draft from a layout this build has never seen, read anyway, puts a
    structure on screen assembled from fields that meant something else.

    A version stamp this code does not know reads as nothing (§ 11.2a).
    These files outlive the code that wrote them: someone upgrades molbuilder
    and opens a tab whose draft another build wrote -- 2.110.0's, which held
    the viewer's own working copy where this build's holds the structure as
    it crosses every door (§ 11.2), or a later one's.  The draft is written
    here, through the workspace's own door, as that build wrote it.
    """
    out = _history(app_at, f"""
        ws.persistDraft(TAG, {json.dumps(draft)});
        await __quiet();
        const fresh = makeHistory();
        const answer = await fresh.h.load(0);
        console.log(JSON.stringify({{
            answer, restored: fresh.restored, at: fresh.h.state_index,
        }}));
        """)
    assert out["answer"] is None, f"{who}'s draft must answer nothing"
    assert out["restored"] == [], (
        "bytes from an unknown layout were restored anyway — a structure "
        "assembled from fields that meant something else"
    )
    assert out["at"] == 0, "an unreadable draft moved the position"


def test_match_none_is_the_complement_of_match_any():
    """§ 1.1's third combine option, and the reading that makes it useful.

    "Match none" wraps the rows in the server's own `not` (selection.py::Not) —
    MolView still holds no matching logic (§ 9.5). It complements ANY, not ALL:
    with rows `Au` and `S` a user wants every atom that is neither, and
    NOT(Au AND S) would be almost the whole structure, since no atom is both.
    """
    out = _run(
        """
        const rows = [{ kind: "by_element", value: "Au" },
                      { kind: "by_element", value: "S" }];
        console.log(JSON.stringify({
            and:  S.buildRule(rows, "and"),
            or:   S.buildRule(rows, "or"),
            nor:  S.buildRule(rows, "nor"),
            one:  S.buildRule([rows[0]], "nor"),
        }));
        """
    )
    assert out["nor"]["op"] == "not", out["nor"]
    # The complement is taken over OR, so every atom matching NO row is picked.
    assert out["nor"]["rule"] == out["or"], (
        f"Match none must complement Match any, not Match all: {out['nor']}")
    # One row negates too — "everything except the gold" is a real request.
    assert out["one"] == {"op": "not", "rule": out["and"]["operands"][0]}, out["one"]


def test_an_applied_filter_says_how_many_it_matched():
    """A filter that matches nothing empties the selection, and an empty
    selection is indistinguishable from never having filtered — so the panel
    could not tell the user their rule found nothing, which is the one thing
    they need to hear (and why `◉` then appears to do nothing: isolate requires
    a non-empty selection).

    The outcome rides in the snapshot like every other fact the panel draws, and
    is cleared the moment the rule changes so a stale answer cannot show.
    """
    out = _run(
        """
        const store = S.createSelectionStore({
            resolveFilter: async () => [],        // the rule matches nothing
            writeLabel:    async () => null,
        });
        const before = store.getState().filterOutcome;
        store.addFilter({ kind: "by_element", value: "Xx" });
        await store.applyFilter();
        const after = store.getState().filterOutcome;
        store.updateFilter(0, { value: "Au" });   // the question changed
        const edited = store.getState().filterOutcome;
        console.log(JSON.stringify({ before, after, edited,
                                     selected: store.getState().selection }));
        """
    )
    assert out["before"] is None, "nothing applied yet is not an outcome"
    assert out["after"] == {"matched": 0, "isolateNotInEffect": False}, out["after"]
    assert out["selected"] == [], "a filter matching nothing selects nothing"
    assert out["edited"] is None, (
        "editing a row must clear the recorded outcome — a stale answer to a "
        "question the user has since changed is worse than none")


def test_a_filter_that_empties_the_selection_says_isolate_is_not_in_effect():
    """After a filter matches nothing, isolate stays set but hides nothing
    (`isolateInEffect`), so the outcome records it and the panel can say the
    whole structure is still shown.
    """
    out = _run(
        """
        const store = S.createSelectionStore({
            resolveFilter: async () => [],
            writeLabel:    async () => null,
        });
        store.add([1, 2]);                    // something to isolate
        store.setIsolate(true);
        const litBefore = store.getState().isolate;
        store.addFilter({ kind: "by_element", value: "Xx" });
        await store.applyFilter();
        const st = store.getState();
        console.log(JSON.stringify({
            litBefore, isolateAfter: st.isolate, outcome: st.filterOutcome,
        }));
        """
    )
    assert out["litBefore"] is True
    assert out["isolateAfter"] is True, (
        "the filter matched nothing and the store took the user's switch away")
    assert out["outcome"] == {"matched": 0, "isolateNotInEffect": True}, (
        f"the outcome must record that isolate is on but hiding nothing, so "
        f"the panel can say the whole structure is still shown: "
        f"{out['outcome']}")


def test_a_filter_verdict_does_not_outlive_the_selection_it_described():
    """Apply a filter that matches nothing, then press All.

    The panel read two contradictory lines at once: "No atoms matched this
    filter, so nothing is selected" beside "12 of 12 selected".  The verdict
    was cleared whenever the QUESTION changed -- a row added, edited, removed,
    the combinator switched -- and never when the ANSWER did, so any door that
    replaced the selection left the old verdict standing over it.

    The store's own rule, stated where the verdict is recorded: "a stale
    answer to a question nobody asked is worse than none."
    """
    out = _run(
        """
        const store = S.createSelectionStore({
            resolveFilter: async () => [],       // matches nothing
            writeLabel:    async () => null,
        });
        store.addFilter({ kind: "by_element", value: "Xx" });
        await store.applyFilter();
        const afterFilter = store.getState().filterOutcome;

        store.all(12);                            // the answer changes
        const afterAll = store.getState().filterOutcome;

        // ...and every other door that replaces the selection, too.
        await store.applyFilter();
        store.clear();
        const afterClear = store.getState().filterOutcome;
        await store.applyFilter();
        store.add([3]);
        const afterAdd = store.getState().filterOutcome;
        await store.applyFilter();
        store.invert(5);
        const afterInvert = store.getState().filterOutcome;

        console.log(JSON.stringify({
            afterFilter, afterAll, afterClear, afterAdd, afterInvert,
        }));
        """
    )
    assert out["afterFilter"] == {"matched": 0, "isolateNotInEffect": False}, (
        "the door that produced the verdict must keep it -- it is the answer "
        "to the question just asked"
    )
    for door in ("afterAll", "afterClear", "afterAdd", "afterInvert"):
        assert out[door] is None, (
            f"the filter's verdict survived {door[5:].lower()}, so the panel "
            f"can say 'no atoms matched this filter' beside a selection that "
            f"has atoms in it: {out[door]}"
        )
