"""The frame-contract gate — structure-periodicity.md § 6.0 (where the box
sits: the rule, or an offset the structure states) + § 6.1 (what is stored)
+ § 6.2 v3 (the unified door's regime model).

Python owns every periodicity-metadata change (the gate); the JS only
calls.  These tests pin the three box states -- derived, typed, typed with an
assigned origin (plan § 5q.1) -- each op's semantics, and the unified
endpoint envelope.
"""
from __future__ import annotations

import re

import numpy as np
import pytest

from molbuilder import cell as cellmod
from molbuilder.structure import FROZEN_LABEL, Structure
from molbuilder.periodicity_gate import apply_edit, validate_periodicity


def _mol(off=(10.0, 10.0, 10.0), vacuum=(2.5, 2.5, 2.5)):
    """Two H atoms 2 Å apart along x, offset from the world origin."""
    o = np.asarray(off, dtype=float)
    return Structure(
        elements=["H", "H"],
        positions=np.array([o, o + [2.0, 0.0, 0.0]]),
        vacuum=tuple(vacuum),
    )


# --------------------------------------------------------------------- #
#  Keying on the ID, not the prose                                      #
#                                                                       #
#  The gate's own header says "callers surface notices; they never parse #
#  the message text".  Notices carry ``where``, the same stable id       #
#  ``Issue`` uses, so a test can name the finding it means.              #
# --------------------------------------------------------------------- #


def _problems(notices):
    """Findings that say something is WRONG -- warn or error.

    A legal state may still have something worth saying about it (an INFO such
    as ``cell.vacuum_ignored``); what it may not have is a complaint.
    """
    return [n for n in (notices or []) if n.get("severity") in ("warn", "error")]


def _wheres(notices):
    """The stable ids in a notice list."""
    return [n.get("where") for n in (notices or [])]


def _said(notices, where):
    """Did the gate report this specific finding?"""
    return where in _wheres(notices)


class TestTheStateTable:
    """PINS: docs/model/structure-periodicity.md § 6.0 + § 6.1 — the three box
    states: derived (nothing stored), a typed cell (the rule places the atoms),
    and a typed cell with an origin the person assigned (stored as the offset
    that puts the box there).

    INVARIANT: the gate never REWRITES the truth.  The rule's offset is a view
    (§ 6.1 clause 1), an assigned one is the person's, and the gate validates
    and reports.

    PREVENTS: the 2026-07 hemeC corruption class — a resolved cell materialised
    into ``cell`` with the origin dropped, which drew the box from (0,0,0) with
    the molecule outside it.
    """

    def test_derived_state_is_untouched(self):
        """Row 1: a plain molecule must come back with NOTHING stored and NOTHING said.

        Catches the gate materialising a cell onto a structure that never had one
        (the 2026-07 corruption class, from the other end), and a gate that
        complains about the most ordinary state in the app -- either turns "open a
        molecule" into a warning surface users learn to ignore.

        Contract: `model/structure-periodicity.md` § 6.1, state-table row 1
        (cell None, origin None -> validate, change nothing).
        """
        s = _mol()
        checked, notes = validate_periodicity(s)
        assert checked.cell is None and not notes    # row 1

    def test_a_typed_cell_with_no_assigned_origin_stores_nothing_and_wraps_the_atoms(self):
        """A typed cell and no origin -- the hemeC state, atoms far from the
        world origin: the gate stores nothing, says nothing is wrong, and the
        box the rule places wraps the atoms.

        Catches the gate INVENTING an origin -- writing the rule's offset into
        the truth, which § 6.1 clause 1 forbids and which made a saved pair
        differ from the pair loaded -- and a box drawn at (0,0,0) with the
        molecule outside it, the 2026-07 hemeC symptom.

        Contract: `model/structure-periodicity.md` § 6.0 (absent means the
        rule) + § 6.1 clause 1.
        """
        s = _mol()                                   # atoms near (10,10,10)
        s = s.replace(cell=np.eye(3) * 7.0)
        checked, notes = validate_periodicity(s)
        assert checked.engine_offset is None, "the rule's offset was stored"
        assert not _problems(notes), notes
        assert cellmod.resolve(checked).contains_atoms, (
            "the box is not drawn round the atoms")
        # A notice says how loud it is, what it says, and WHAT IT IS ABOUT --
        # the subject is what decides where it is shown. What it must never
        # carry is a key saying "and I changed something", because nothing
        # here changes anything: that is the whole of clause 1.
        assert all(set(n) == {"severity", "message", "where", "about"}
                   for n in notes), notes
        assert all(n["about"] == "cell" for n in notes), notes


    def test_too_small_cell_is_kept_and_said_naming_the_axis(self):
        """SCIENCE. A cell shorter than the molecule's extent is the person's:
        kept, and said naming the axis that is too short -- along it SIESTA
        computes the molecule meeting its own periodic image, a system the
        person may not mean (`model/structure-periodicity.md` § 6.0, check 1;
        the user, 2026-12-04: "they're all advisory").  `_mol()` is 2 Å
        across and the cell is 1 Å, so no choice of origin can fit it.

        Catches the box refused, and the note naming no axis or the wrong one.
        """
        s = _mol()
        s = s.replace(cell=np.eye(3) * 1.0)  # extent 2 Å can't fit
        kept, notes = validate_periodicity(s)
        assert np.allclose(kept.cell, np.eye(3))
        said = [n for n in notes if n["where"] == "cell.unfittable"]
        assert [n["severity"] for n in said] == ["warn"], notes
        # `along a` is the smallest string that can only come from naming
        # this axis.
        msg = said[0]["message"]
        assert "along a" in msg and "along b" not in msg \
            and "along c" not in msg, msg

    def test_a_left_handed_cell_is_kept_and_said(self):
        """A lattice with det < 0 is the person's: kept, and said.

        SIESTA takes the volume's absolute value (`volcel.f`) and divides by
        the signed triple product for its reciprocal vectors (`reclat.f`), so
        b_i · a_i = 2π whatever the handedness and a mirrored cell runs.  The
        silent failure: a box the engine runs, refused by molbuilder.

        Contract: `model/structure-periodicity.md` § 6.1a table B
        (`cell.left_handed`, warn); the user, 2026-12-04: "they're all
        advisory".
        """
        s = _mol()
        s = s.replace(cell=np.diag([7.0, 7.0, -7.0]))
        kept, notes = validate_periodicity(s)
        assert np.allclose(kept.cell, np.diag([7.0, 7.0, -7.0]))
        assert [(n["where"], n["severity"]) for n in notes
                if n["where"] == "cell.left_handed"] == [
                    ("cell.left_handed", "warn")], notes


# ------------------------------------------------------------------ #
#  § 6.2 v3 op semantics (the regime model)                           #
# ------------------------------------------------------------------ #


class TestApplyEditV3:
    """PINS: docs/model/structure-periodicity.md § 6.2 — the v3 regime model,
    one row per Cell-page op.

    INVARIANT: an edit to an UPSTREAM parameter never silently contradicts
    downstream state — it resets it, loudly.  Editing vacuum or axis kinds
    returns the box to the DERIVED regime, and an assigned origin goes with the
    typed cell; an explicit cell demotes vacuum to reference-only; an origin is
    assigned on a typed cell only, and the edits that keep the cell keep it
    (§ 6.0, *A stated offset*).  No op ever moves an atom: coordinate
    rewrites are a Modify op, not a periodicity edit.
    """

    def test_an_op_the_gate_does_not_know_is_refused_at_the_gate(self):
        """An op outside the closed set is an ERROR at the gate itself, not a
        silent no-op -- whoever calls ``apply_edit``, not only the door, whose
        own check stops a request before it gets here.

        Catches ``apply_edit`` growing a permissive fall-through: an unknown op
        that returns the structure unchanged tells the caller its edit landed
        when nothing happened.  ``calibrate`` is a retired op a client could
        still send.
        (`tools/verify_subsumption.py`, 2026-09-25: the door's 400 test does
        not reach this refusal.)

        Contract: `model/structure-periodicity.md` § 6.2 (the closed op set).
        """
        with pytest.raises(ValueError, match="unknown periodicity op"):
            apply_edit(_mol(), "calibrate", None)

    def test_vacuum_edit_resets_manual_state_to_derived(self):
        """Editing vacuum -- an UPSTREAM parameter -- discards the explicit cell and
        origin instead of keeping a box the new vacuum contradicts.

        Catches the half-applied state: a user widens the vacuum, the stored cell
        ignores it, and the box on screen no longer matches the number in the
        field. The reset must also be announced ("DERIVED regime"), because
        silently dropping a cell the user typed is worse than refusing.

        Contract: `model/structure-periodicity.md` § 6.2, the v3 regime model.
        """
        s = _mol(off=(1.0, 1.0, 1.0))
        s = s.replace(cell=np.eye(3) * 10.0,
                      engine_offset=np.array([-0.5] * 3))  # an origin assigned
        out, notes = apply_edit(s, "vacuum", [3.0, 3.0, 3.0])
        assert out.cell is None and out.engine_offset is None
        assert out.vacuum == (3.0, 3.0, 3.0)
        assert any("is derived again" in n["message"] for n in notes)

    def test_vacuum_edit_refused_on_a_periodic_axis(self):
        """SCIENCE. Vacuum cannot be set on a `periodic` axis; the edit is refused,
        naming the axis kind.

        Catches padding being added to an axis that wraps. On a periodic axis the
        lattice constant IS the length -- inserting vacuum there breaks
        commensurability with the bulk crystal, and the run silently models a
        slab with a gap instead of the periodic solid the user asked for.

        Contract: `model/structure-periodicity.md` § 2 (what each axis kind means)
        + § 6.2 (which ops each kind accepts).
        """
        s = _mol()
        s = s.replace(cell=np.diag([10.0, 10.0, 4.0]),
                      axis_kind=("isolated", "isolated", "periodic"))
        with pytest.raises(ValueError, match="periodic"):
            apply_edit(s, "vacuum", [3.0, 3.0, 3.0])

    def test_axis_edit_resets_to_derived_when_nonperiodic(self):
        """Turning every axis back to `isolated` drops the explicit cell that only
        made sense while an axis was periodic, and says so.

        Catches the stale-downstream case in the other direction: an axis kind
        changed while a commensurate cell stays stored, so the box still has the
        crystal's length on an axis that is now a molecule in vacuum.

        Contract: `model/structure-periodicity.md` § 6.2 (an upstream edit resets
        downstream state, loudly).
        """
        s = _mol(off=(1.0, 1.0, 1.0))
        s = s.replace(cell=np.eye(3) * 10.0,
                      engine_offset=np.array([-0.5] * 3))  # an origin assigned
        out, notes = apply_edit(
            s, "axis_kind", ["isolated", "isolated", "isolated"])
        assert out.cell is None and out.engine_offset is None
        assert any("is derived again" in n["message"] for n in notes)
        # A transport axis with zero structure extent would be a
        # box with no volume -> refused
        # (TestSiestaNeverReceivesAZeroVolumeCell).

    def test_axis_to_periodic_keeps_the_explicit_cell(self):
        """The reset is CONDITIONAL: turning an axis periodic while an explicit cell
        is stored keeps that cell, and says it was respected.

        Catches an over-eager reset. This is the pair to the test above -- if
        `axis_kind` reset unconditionally, a user making an axis periodic would
        lose the lattice they had just typed and land in the state the very next
        test shows is refused.

        Contract: `model/structure-periodicity.md` § 6.2.
        """
        s = _mol(off=(1.0, 1.0, 1.0))
        s = s.replace(cell=np.eye(3) * 10.0)
        out, notes = apply_edit(
            s, "axis_kind", ["isolated", "isolated", "periodic"])
        assert out.cell is not None                      # respected, kept
        assert any("respected" in n["message"] for n in notes)

    def test_axis_to_periodic_without_a_cell_is_refused(self):
        """SCIENCE. An axis cannot become `periodic` unless an explicit commensurate
        cell is stored.

        Catches a periodic axis whose length comes from a derived bounding box +
        vacuum -- a lattice constant nobody chose. Every periodic property (band
        structure, k-sampling, the image separation) is a function of that length,
        so a derived one produces a run that converges on the wrong crystal.

        Contract: `model/structure-periodicity.md` § 2 + § 6.2; the atomic form of
        the same pairing rule is `TestTheBlockOp`.
        """
        with pytest.raises(ValueError, match="needs an explicit cell"):
            apply_edit(_mol(), "axis_kind",
                       ["isolated", "isolated", "periodic"])

    def test_cell_edit_keeps_an_assigned_origin(self):
        """Typing a new cell keeps an origin the person had already assigned.

        Catches a cell edit dropping a stated offset -- the user resizes the box
        and it jumps back to the rule's place, the frame moving under the
        coordinates without anyone asking.

        Contract: `model/structure-periodicity.md` § 6.0, *A stated offset*
        (edits keep it).
        """
        s = _mol(off=(1.0, 1.0, 1.0))
        s = s.replace(cell=np.eye(3) * 10.0,
                      engine_offset=np.array([-0.5] * 3))
        out, _ = apply_edit(s, "cell", (np.eye(3) * 12.0).tolist())
        np.testing.assert_allclose(out.engine_offset, [-0.5] * 3)


    def test_cell_null_returns_to_derived(self):
        """`cell: null` is the way back to the derived regime, and it clears the
        origin with it.

        Catches an orphaned assigned origin: an offset left behind after the
        cell it placed is gone. That state is refused by the block op two
        classes down, so leaving it reachable here makes the field-at-a-time
        path able to build a structure the atomic path rejects.

        Contract: `model/structure-periodicity.md` § 6.0 (an origin is assigned
        on a typed cell only) + § 6.2.
        """
        s = _mol()
        s = s.replace(cell=np.eye(3) * 10.0,
                      engine_offset=np.array([-1.0] * 3))
        out, _ = apply_edit(s, "cell", None)
        assert out.cell is None and out.engine_offset is None


    def test_automatic_clears_a_stated_offset_on_a_box_sized_from_vacuum(self):
        """*Automatic* clears an engine's stated 0 on a box sized from the
        vacuum -- how a PySCF run saves its geometry -- and stores None.

        Catches the typed-cell check refusing the way back: an origin is
        ASSIGNED on a typed cell only, but clearing one needs no cell, and a
        structure refused here could never return to the rule.  (The typed-cell
        case is `test_origin_reset_null_payload_through_the_door`.)

        Contract: `model/structure-periodicity.md` § 6.0, *A stated offset*
        (*Automatic* clears it; an engine's output states 0).
        """
        s = _mol(off=(1.0, 1.0, 1.0))
        s = s.replace(engine_offset=np.zeros(3))
        assert s.cell is None
        out, _ = apply_edit(s, "box_corner", None)
        assert out.engine_offset is None

    def test_no_op_ever_moves_atoms(self):
        """SCIENCE. No periodicity op moves an atom -- across vacuum, cell, origin
        and their resets.

        Catches a metadata edit that "helpfully" wraps or recentres coordinates.
        That silently changes the physical system: bond lengths across a boundary,
        which atoms are neighbours, and the frozen-atom indices that name them.
        The atoms are placed where the engine gets them, at emission -- never
        on the stored structure.

        Contract: `model/structure-periodicity.md` § 6.2 (the ops change metadata
        only) + § 6.0 (placement happens at emission).
        """
        s = _mol()
        out, _ = apply_edit(s, "vacuum", [1.0, 1.0, 1.0])
        assert np.allclose(out.positions, s.positions)
        withcell, _ = apply_edit(s, "cell", (np.eye(3) * 9.0).tolist())
        assert np.allclose(withcell.positions, s.positions)
        for op, payload in [("box_corner", [7.0, 7.0, 7.0]),
                            ("box_corner", None),
                            ("cell", None),
                            ("block", {"cell": (np.eye(3) * 9.0).tolist(),
                                       "box_corner": [1.0, 2.0, 3.0],
                                       "axis_kind": ["isolated"] * 3,
                                       "vacuum": None})]:
            out, _ = apply_edit(withcell, op, payload)
            assert np.allclose(out.positions, s.positions), op


# ------------------------------------------------------------------ #
#  The unified endpoint                                               #
# ------------------------------------------------------------------ #


class TestTheBlockOp:
    """`block` sets § 6.2's whole cell and checks ONCE.

    IT EXISTS BECAUSE THE FIELD-AT-A-TIME OPS CANNOT EXPRESS A CHANGE TO TWO
    OF THEM.  Two requests are not atomic -- the second can be refused after
    the first has landed -- and two of the transitions are unreachable in
    EITHER order, which is what these tests are mostly about:

      * an axis cannot become `periodic` until an explicit `cell` is stored;
      * that cell cannot be cleared while an axis IS `periodic`.

    So "become a periodic crystal" and "go back to a derived box" were both
    journeys through a state the gate refuses.  `block` builds the result and
    validates that, so the intermediate states never exist.
    """

    def test_becoming_a_periodic_crystal_takes_one_request(self):
        """Unreachable field at a time: `axis_kind` refuses periodic with no cell, and
        `cell` alone leaves the axes isolated."""
        s = _mol()
        assert s.cell is None
        out, notes = apply_edit(s, "block", {
            "cell": [[10, 0, 0], [0, 10, 0], [0, 0, 20]],
            "box_corner": None,
            "axis_kind": ["periodic", "periodic", "transport"],
            "vacuum": [5.0, 5.0, 0.0],
        })
        assert out.axis_kind == ("periodic", "periodic", "transport")
        assert np.allclose(out.cell, np.diag([10.0, 10.0, 20.0]))
        assert any("explicit cell" in n["message"] for n in notes), notes

    def test_going_back_to_a_derived_box_takes_one_request(self):
        """The other direction: back to a derived box in one request."""
        s = _mol()
        s = s.replace(cell=np.diag([10.0, 10.0, 20.0]),
                      axis_kind=("periodic", "periodic", "transport"),
                      engine_offset=np.array([-1.0] * 3))  # an origin assigned
        out, notes = apply_edit(s, "block", {
            "cell": None, "box_corner": None,
            "axis_kind": ["isolated"] * 3, "vacuum": [4.0, 4.0, 4.0],
        })
        assert out.cell is None and out.engine_offset is None
        assert out.axis_kind == ("isolated",) * 3
        assert out.vacuum == (4.0, 4.0, 4.0)
        assert any("derived" in n["message"] for n in notes), notes

    def test_a_periodic_axis_with_no_cell_is_refused_on_the_whole_block(self):
        """The one pairing rule, stated on the RESULT rather than on the order
        the fields arrived in."""
        with pytest.raises(ValueError, match="periodic axis needs an explicit cell"):
            apply_edit(_mol(), "block", {
                "cell": None, "box_corner": None,
                "axis_kind": ["periodic", "isolated", "isolated"],
                "vacuum": None,
            })

    def test_an_origin_is_assigned_on_a_typed_cell_only(self):
        """An origin is assigned on a typed cell and nowhere else, whichever
        door asks -- and on a typed cell, the block's corner is stored as the
        offset that puts the box there (P -> -P).

        Catches the meaningless state slipping through the ATOMIC door: `block`
        is the one path that could build it in a single request, so it runs
        the same pairing check on the RESULT.  The positive half is the Cell
        page's own path: `modify/periodicity.js` sends the whole block.

        Contract: `model/structure-periodicity.md` § 6.0, *A stated offset*
        (D1) + § 6.2 (the block op validates the composed result).
        """
        with pytest.raises(ValueError, match="typed cell only"):
            apply_edit(_mol(), "block", {
                "cell": None, "box_corner": [0.0, 0.0, 0.0],
                "axis_kind": ["isolated"] * 3, "vacuum": None,
            })
        with pytest.raises(ValueError, match="typed cell only"):
            apply_edit(_mol(), "box_corner", [0.0, 0.0, 0.0])
        out, _ = apply_edit(_mol(), "block", {
            "cell": (np.eye(3) * 9.0).tolist(), "box_corner": [1.0, 2.0, 3.0],
            "axis_kind": ["isolated"] * 3, "vacuum": None})
        np.testing.assert_allclose(out.engine_offset, [-1.0, -2.0, -3.0])

    def test_a_partial_block_is_refused_rather_than_half_applied(self):
        """A key this op does not know is a caller sending a shape it invented,
        and quietly ignoring it is how half a cell lands."""
        with pytest.raises(ValueError, match="unknown key"):
            apply_edit(_mol(), "block", {
                "cell": None, "box_corner": None,
                "axis_kind": ["isolated"] * 3, "vacuum": None,
                "kgrid": [4, 4, 1],
            })
        with pytest.raises(ValueError, match="whole cell"):
            apply_edit(_mol(), "block", [[10, 0, 0], [0, 10, 0], [0, 0, 10]])

    def test_a_flat_block_is_refused_by_the_one_checker(self):
        """`block` runs the same check the field-at-a-time ops run -- once, on
        the result -- so nothing is enforced less because it arrived together;
        a mirrored block is applied, as a mirrored cell op is.
        """
        with pytest.raises(ValueError, match="flat"):
            apply_edit(_mol(), "block", {
                "cell": [[4, 0, 0], [0, 4, 0], [0, 0, 0]],
                "box_corner": None,
                "axis_kind": ["isolated"] * 3, "vacuum": None,
            })
        mirrored, _ = apply_edit(_mol(), "block", {
            "cell": [[-4, 0, 0], [0, 4, 0], [0, 0, 4]],
            "box_corner": None,
            "axis_kind": ["isolated"] * 3, "vacuum": None,
        })
        assert float(np.linalg.det(mirrored.cell)) < 0

    def test_a_null_vacuum_stays_never_chosen(self):
        """Vacuum has three states (§ 6.1) and `block` must carry all three:
        the panel sends null for "nobody decided", which is what the 3 Å
        default exists FOR.  Sending a number instead would stamp a value the
        user never chose and lose the (default) mark."""
        s = _mol()
        s = s.replace(vacuum=(7.0, 7.0, 7.0))
        out, _notes = apply_edit(s, "block", {
            "cell": None, "box_corner": None,
            "axis_kind": ["isolated"] * 3, "vacuum": None,
        })
        assert out.vacuum is None
        assert out.effective_vacuum() == (3.0, 3.0, 3.0)


class TestPeriodicityDoor:
    """PINS: docs/model/structure-periodicity.md § 6.2 — the unified door
    ``POST /api/structure/periodicity``.

    INVARIANT: Python owns every metadata change and the client only calls.  The
    door takes THE ENVELOPE every other structure door takes (web-api.md § 1) and
    returns the cell block the gate accepted -- raw values and the § 3 resolved
    views together, in the shape ``/api/build/load`` sends -- which the client
    adopts verbatim; an unknown op is a 400, never a silent no-op.
    """

    @pytest.fixture
    def client(self):
        from molbuilder.web.app import create_app
        return create_app(config={}).test_client()

    def _envelope(self, struct):
        """What MolView hands over: the atoms as NUMBERS and the facts beside
        them -- ``structureForServer``'s output shape."""
        return struct.to_dict()

    def test_vacuum_op_round_trips_the_truth(self, client):
        """The door's happy path: the op is applied, the manual state resets, and the
        answer carries BOTH the raw values (the structure's ``metadata``) and
        the § 3 resolved views (``resolved_box`` beside it).

        Catches the client being handed a box whose "as it will actually be
        used" half is missing -- MolView adopts it, so a missing
        `resolved_cell` draws no box at all, and a missing warn level loses the
        only notice that says the user's typed cell was just discarded.

        Contract: `model/structure-periodicity.md` § 6.2 (the door's answer shape)
        + `web/molview.md` § 9.3 (both halves travel together).
        """
        s = _mol(off=(1.0, 1.0, 1.0))
        # ...with an origin assigned
        s = s.replace(cell=np.eye(3) * 10.0,  # manual state...
                      engine_offset=np.array([-1.0] * 3))
        r = client.post("/api/structure/periodicity", json={
            "structure": self._envelope(s), "op": "vacuum",
            "payload": [3.0, 3.0, 3.0]})
        assert r.status_code == 200, r.get_json()
        j = r.get_json()
        assert j["ok"] is True
        per = j["structure"]["metadata"]
        assert per["cell"] is None                   # ...reset to derived
        assert per["vacuum"] == [3.0, 3.0, 3.0]
        # The RESOLVED views ride in the same answer, so the client cannot be
        # handed a box whose "as it will actually be used" half is missing
        # (molview.md § 9.3).
        box = j["resolved_box"]
        assert box["resolved_cell"] is not None
        assert box["box_corner"] is not None and "resolved_vacuum" in box
        # The reset takes the assigned origin with the typed cell (§ 6.0).
        assert per["engine_offset"] is None
        assert any(n["severity"] == "warn" for n in j["notices"])

    def _explicit_box_structure(self):
        """Three atoms in a row inside a box the USER typed: a 4 A cube with its
        origin assigned at the world origin, all three axes isolated.  Manual,
        so no rule recomputes where it sits -- what happens to it is only ever
        reported.
        """
        s = Structure(elements=["H", "H", "H"],
                      positions=np.array([[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0]]))
        s = s.replace(cell=np.eye(3) * 4.0,
                      engine_offset=np.zeros(3),
                      axis_kind=("isolated",) * 3)
        return s

    def test_moving_one_atom_out_of_an_explicit_box_is_reported(self, client):
        """A PARTIAL translate moves atoms and leaves the box where it is
        (the translate route in ``modify.py``), so it can strand a manual
        box.  The user
        typed this box, so nothing rewrites it; the validation at the single
        exit says what is now true of it.
        """
        s = self._explicit_box_structure()
        r = client.post("/api/modify/translate", json={
            "structure": self._envelope(s),
            "dx": 50.0, "dy": 0.0, "dz": 0.0, "indices": [0]})
        assert r.status_code == 200
        body = r.get_json()
        assert body["structure"]["metadata"]["cell"][0][0] == 4.0, \
            "the typed box is kept"
        # THE SHARPER OF THE TWO containment findings, and the right one here:
        # atom 0 went from 0 to 50 while the others stayed, so the structure is
        # now 49 Å across in a 4 Å box.  No corner can make that fit, and
        # `cell.unfittable` says exactly that -- where `cell.atoms_outside`
        # would suggest moving the origin, which cannot help.
        assert _said(body.get("notices"), "cell.unfittable"), (
            f"the stranded box was not reported: {_wheres(body.get('notices'))}")

    def test_a_derived_box_regrows_around_an_atom_that_moved(self, client):
        """The box the USER did not type.  Nothing stores a cell for it: the
        resolver computes one from the atoms + vacuum every time the structure
        is serialised (``to_wire`` -> ``resolve_cell``), so moving an atom
        moves the box that reports back.  No healing, no write-back -- the
        derived cell was never a stored value to correct.
        """
        s = Structure(elements=["H", "H", "H"],
                      positions=np.array([[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0]]))
        s = s.replace(axis_kind=("isolated",) * 3,
                      vacuum=(5.0, 5.0, 5.0))
        assert s.cell is None, "this structure has no cell of its own"

        before = client.post("/api/modify/translate", json={
            "structure": self._envelope(s),
            "dx": 0.0, "dy": 0.0, "dz": 0.0}).get_json()
        after = client.post("/api/modify/translate", json={
            "structure": self._envelope(s),
            "dx": 20.0, "dy": 0.0, "dz": 0.0, "indices": [2]}).get_json()

        span_before = before["resolved_box"]["resolved_cell"][0][0]
        span_after = after["resolved_box"]["resolved_cell"][0][0]
        assert span_after > span_before + 15.0, (
            f"the derived box did not follow the atom: {span_before} -> {span_after}")
        assert after["structure"]["metadata"]["cell"] is None, \
            "still nothing stored"
        assert not _said(after.get("notices"), "cell.atoms_outside"), (
            f"a derived box cannot fail to contain: {_wheres(after.get('notices'))}")

    def test_translating_the_whole_molecule_leaves_the_box_and_says_so(self,
                                                                       client):
        """Every atom moved 50 Å: a box whose origin the person ASSIGNED stays
        where they put it, and the atoms now outside it are named.

        The user's ruling: *"leave the cell alone, moving atoms only moves
        atoms"* (`model/structure-periodicity.md` § 6.0).  Under *Automatic* the rule places the box around the atoms
        wherever they now are, so this holds for an assigned origin only.
        """
        s = self._explicit_box_structure()
        r = client.post("/api/modify/translate", json={
            "structure": self._envelope(s), "dx": 50.0, "dy": 0.0, "dz": 0.0})
        assert r.status_code == 200
        body = r.get_json()
        assert body["structure"]["metadata"]["engine_offset"] == [0.0, 0.0, 0.0] \
            and body["resolved_box"]["box_corner"] == [0.0, 0.0, 0.0], \
            "the box moved with the atoms"
        said = [n for n in body.get("notices") or []
                if n.get("where") == "cell.atoms_outside"]
        assert said, (f"atoms left the box and nothing said so: "
                      f"{_wheres(body.get('notices'))}")
        # ...and NAMED, as the deck will name them (plan § 5q D12).
        assert "a (isolated): atom indices 0, 1, 2" in said[0]["message"], said

    def test_a_fixed_box_is_not_still_reported_as_broken(self, client):
        """molview.md § 6.8: a CONDITION describes the state the answer carries.

        The door used to validate what ARRIVED, then apply the edit, then return
        both sets together — so correcting a box that did not contain the
        structure came back with the edit's receipt AND the pre-edit warning that
        it does not contain the structure. The user fixes the problem and is told
        it is still broken, which is how a warning surface gets ignored.
        """
        import numpy as np
        from molbuilder.structure import Structure

        # A box that does NOT contain the structure: an origin assigned far
        # from the atoms.
        s = Structure(elements=["H", "H"],
                      positions=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
        s = s.replace(cell=np.eye(3) * 5.0,
                      engine_offset=np.array([-50.0, -50.0, -50.0]),
                      axis_kind=("isolated",) * 3)

        broken = client.post("/api/structure/periodicity", json={
            "structure": self._envelope(s), "op": "box_corner",
            "payload": [50.0, 50.0, 50.0]})
        assert broken.status_code == 200, broken.get_json()
        assert _said(broken.get_json()["notices"], "cell.atoms_outside"), (
            "a box that does not contain the structure must be reported: "
            f"{_wheres(broken.get_json()['notices'])}")

        # Now FIX it — an origin that does contain the atoms.
        fixed = client.post("/api/structure/periodicity", json={
            "structure": self._envelope(s), "op": "box_corner",
            "payload": [-1.0, -2.0, -2.0]})
        assert fixed.status_code == 200, fixed.get_json()
        notices = fixed.get_json()["notices"]
        assert not _said(notices, "cell.atoms_outside"), (
            "the box now contains the structure, so the answer must not carry "
            f"the pre-edit warning that it does not: {_wheres(notices)}")

    def test_a_condition_is_reported_once_not_twice(self, client):
        """§ 6.8: `apply_edit` emits RECEIPTS, `validate_periodicity` emits
        CONDITIONS. Setting a cell whose result still does not contain the
        structure used to produce the containment fact twice — once from each —
        in two different wordings.
        """
        import numpy as np
        from molbuilder.structure import Structure

        # The INCOMING structure already has a box that does not contain it --
        # so the incoming validation has something to say -- and the edit leaves
        # it not containing (a `cell` edit keeps the assigned origin), so the
        # edit path has the same thing to say.
        # The box runs 5..15 along x; an atom sits at x = 0.
        s = Structure(elements=["H", "H"],
                      positions=np.array([[0.0, 0.0, 0.0], [9.0, 0.0, 0.0]]))
        s = s.replace(cell=np.eye(3) * 10.0,
                      engine_offset=np.array([-5.0, 0.0, 0.0]),
                      axis_kind=("isolated",) * 3)

        r = client.post("/api/structure/periodicity", json={
            "structure": self._envelope(s), "op": "cell",
            "payload": [[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]]})
        assert r.status_code == 200, r.get_json()
        notices = r.get_json()["notices"]
        containment = [n for n in notices
                       if n.get("where") == "cell.atoms_outside"]
        assert len(containment) == 1, (
            f"the same condition was reported {len(containment)} times: "
            f"{_wheres(notices)}")

    def test_the_door_takes_the_envelope_molview_can_actually_produce(self, client):
        """molview.md § 11.7: the browser hands over the structure and writes no
        coordinate document, so the door must accept the atoms as numbers."""
        s = _mol()
        env = self._envelope(s)
        assert "elements" in env and "positions" in env, (
            "the envelope is the atoms as numbers")
        assert "xyz" not in env, "the browser writes no coordinate document"
        r = client.post("/api/structure/periodicity", json={
            "structure": env, "op": "cell",
            "payload": [[9, 0, 0], [0, 9, 0], [0, 0, 9]]})
        assert r.status_code == 200, r.get_json()
        assert r.get_json()["structure"]["metadata"]["cell"] == [
            [9, 0, 0], [0, 9, 0], [0, 0, 9]]

    def test_a_missing_envelope_is_a_400(self, client):
        """A request with no `structure` is a 400 that names the missing key.

        Catches the door reaching into `None` and answering 500 with an HTML page:
        the browser's `r.json()` then reports a network failure and the real
        reason never reaches anybody -- the same failure mode `TestARefusedCellIsA400`
        exists for, at the envelope layer instead of the cell layer.

        Contract: `web/web-api.md` § 1 (every structure door takes the envelope;
        contract violations are a clean 400).
        """
        r = client.post("/api/structure/periodicity",
                        json={"op": "vacuum", "payload": [1, 1, 1]})
        assert r.status_code == 400
        assert "structure" in r.get_json()["error"]

    def test_unknown_op_is_a_400(self, client):
        """An op the door does not implement is a 400, not a silent 200.

        Catches the dangerous no-op: a client asking for `calibrate` (retired) and
        being told OK while the structure came back untouched. The user believes
        the edit landed; nothing did.

        Contract: `model/structure-periodicity.md` § 6.2 (the op set is closed).
        """
        r = client.post("/api/structure/periodicity", json={
            "structure": self._envelope(_mol()), "op": "calibrate"})
        assert r.status_code == 400


# ------------------------------------------------------------------ #
#  The LOADER gate (§ 6.1 clause 1-2) — the live hemeC symptom        #
# ------------------------------------------------------------------ #


class TestLoaderGate:
    """PINS: docs/model/structure-periodicity.md § 6.1 clause 2 — ONE gate,
    on both seams of the .xyz/.molstruct.json pair.

    Both seams must answer the same way.  While the in-memory seam derived the
    corner and the read seam did not, /api/build/load served a pair whose box
    MolView drew from the world origin while the Cell page showed the wrapping
    corner: one state, two answers (observed live on projects/hemeC-dithiol,
    2026-07-29).  Where the box sits is now the rule's unless the structure
    states an offset (§ 6.0), so the seams have one thing to agree on: nothing
    is invented."""

    def _write_pair_stating_no_offset(self, dirpath):
        """A pair whose sidecar holds an explicit cell and NO origin, with the
        atoms outside it at the world origin — the hemeC state, and a legal one.
        Written through the codec, as a save writes it."""
        from molbuilder.workingcopy_structure import StructureCodec
        s = _mol()                          # atoms near (10,10,10), vac 2.5
        # explicit cell, no origin, atoms far outside [0, cell)
        s = s.replace(cell=np.eye(3) * 7.0)
        return StructureCodec().write(s, dirpath / "m.xyz")

    def test_the_read_seam_invents_no_corner(self, tmp_path):
        """The READ seam of the pair states nothing it did not read: no offset
        is invented, and the box the rule places wraps the atoms.

        Catches the hemeC divergence at its source: while the read seam invented
        an origin (or refused to derive one), the same file gave two answers
        depending on which door opened it, and re-saving it changed a file the
        user had not edited.

        Contract: `model/structure-periodicity.md` § 6.1 clause 2 (ONE gate, both
        seams) + § 6.0. Commemorates
        projects/hemeC-dithiol, observed live 2026-07-29.
        """
        from molbuilder.workingcopy_structure import StructureCodec
        xyz = self._write_pair_stating_no_offset(tmp_path)
        out = StructureCodec().load(xyz)
        assert out.engine_offset is None, "an offset was invented on the read"
        assert cellmod.resolve(out).contains_atoms, (
            "the box is not drawn round the atoms")

    def test_the_load_door_serves_the_rules_box_corner(
            self, isolated_projects_root):
        """The same state, one layer out: `/api/build/load` serves the corner the rule
        places the box at, in `box_corner`, so the browser draws the box where the
        file means -- and states no offset, because the file states none.

        Catches the seam between the codec and the wire dropping the resolved half
        -- the exact live symptom of 2026-07-29, where MolView drew the box from
        the world origin while the Cell page showed the wrapping corner. The
        codec-level test above cannot see that; only the served payload can.

        Contract: `model/structure-periodicity.md` § 6.0 (the rule; the wire's
        `box_corner`) + § 8.1 (where the gate runs).
        """
        sdir = isolated_projects_root / "P" / "structure"
        sdir.mkdir(parents=True)
        xyz = self._write_pair_stating_no_offset(sdir)
        from molbuilder.web.app import create_app
        client = create_app(config={}).test_client()
        r = client.post("/api/build/load", json={"path": str(xyz)})
        assert r.status_code == 200, r.get_json()
        j = r.get_json()
        assert j["structure"]["metadata"]["engine_offset"] is None
        # Centred on the atoms (x 10..12, y and z at 10), stated as the
        # atoms' own middle rather than as a literal corner.
        np.testing.assert_allclose(
            np.asarray(j["resolved_box"]["box_corner"]) + 3.5, [11.0, 10.0, 10.0])


# ------------------------------------------------------------------ #
#  Per-axis-kind containment (review findings, 2026-07-29)            #
# ------------------------------------------------------------------ #


class TestPeriodicAxesAreNeverContained:
    """PINS: docs/model/structure-periodicity.md § 2 (which axis an image
    belongs to decides whether it is a defect) + § 6.0, check 1 (containment
    is required along NON-PERIODIC axes only).

    Along a periodic axis, atoms past a face are periodic images — legal, and
    WARNED (`cell.beyond_periodic_face`, or `cell.origin_past_periodic_face`
    where an origin put them there; user 2026-09-25: *"warning/error when
    atoms are outside boundary for all cases"*).  Requiring containment there
    made real crystal and junction files unopenable."""

    @pytest.mark.parametrize("kinds, too_long", [
        (("periodic",) * 3, False),
        (("periodic", "periodic", "transport"), True)],
        ids=["crystal", "junction"])
    def test_a_span_wider_than_the_cell_is_legal_only_along_a_periodic_axis(
            self, kinds, too_long):
        """SCIENCE. Two atoms 12 Å apart along c, in a 10 Å cell.  Along a
        PERIODIC c that is an image the engine wraps -- legal, and warned; along
        a TRANSPORT c it is a device longer than its box, said naming c, and
        kept (§ 6.0, check 1; the user, 2026-12-04: "they're all advisory").

        Catches the containment check being applied to periodic axes -- it was,
        and it made real crystal and junction files unopenable: a fractional
        coordinate of -0.3 is the same atom as +0.7 where the box repeats -- and
        the opposite failure, an axis that does not repeat judged as if it did.
        Whether an atom outside is a defect is decided by the axis kind, nothing
        else.

        Contract: `model/structure-periodicity.md` § 2 (the axis-kind table) +
        § 6.0, check 1. Review finding, 2026-07-29.
        """
        s = Structure(elements=["H", "H"],
                      positions=np.array([[0.0, 0, 0], [0.0, 0, 12.0]]),
                      cell=np.eye(3) * 10.0, axis_kind=kinds)
        _, notes = validate_periodicity(s)
        if too_long:
            said = [n for n in _problems(notes)
                    if n["where"] == "cell.unfittable"]
            assert [n["severity"] for n in said] == ["warn"], notes
            assert "along c" in said[0]["message"], said
        else:
            assert [(n["where"], n["severity"]) for n in _problems(notes)] == [
                ("cell.beyond_periodic_face", "warn")], notes


    @pytest.mark.parametrize("assigned", [True, False],
                             ids=["an origin on a picked atom", "Automatic"])
    def test_atoms_past_a_periodic_face_under_an_origin_are_the_origins(
            self, assigned):
        """§ 6.0, *A stated offset*, and its findings table (the user,
        2026-12-09: "i set a manual origin when i selected the corner atom
        ... i thought the run would correct it"): on a typed periodic cell
        whose origin is put on a picked atom -- the Cell op-tab's gesture,
        through the block it applies -- the atoms below it lie past the face,
        and the finding names them and says whose origin it can be, its way
        on Automatic -- the origin's own finding, never the crystal's.  Under
        Automatic the rule centres the molecule and nothing is said.  THE
        SILENT FAILURE: a person told only that crossing a periodic face is
        legal, while the run is handed atoms they believe centred."""
        water = Structure(elements=["O", "H", "H"],
                          positions=np.array([[0.0, 0.0, 0.0],
                                              [0.957, 0.0, 0.0],
                                              [-0.239, 0.927, 0.0]]))
        block = {"cell": [[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]],
                 "axis_kind": ["periodic"] * 3, "vacuum": None,
                 "box_corner": ([-0.239, 0.927, 0.0] if assigned else None)}
        s, _receipts = apply_edit(water, "block", block)
        _, notes = validate_periodicity(s)
        said = [n["message"] for n in notes
                if n["where"] == "cell.origin_past_periodic_face"]
        assert not [n for n in notes
                    if n["where"] == "cell.beyond_periodic_face"], notes
        # THE SAME VERDICT RIDES THE STRUCTURE (`web-api.md` § 1): the box's
        # findings that atoms lie outside, current with it -- what the Cell
        # op-tab's check and the save's reminder read.
        outside = s.to_wire()["resolved_box"]["outside"]
        if assigned:
            assert len(said) == 1, notes
            assert "b (periodic): atom indices 0, 1" in said[0], said
            assert "every calculation keeps it" in said[0], said
            assert "Automatic" in said[0], said
            assert [o["message"] for o in outside] == said, outside
        else:
            assert said == [], notes
            assert outside == [], outside

    def test_an_unfittable_cell_edit_is_applied_and_said_naming_the_axis(self):
        """A cell the structure cannot fit is the person's: applied, and said
        naming the axis it is too short along.  The silent failure: a box
        SIESTA computes refused by molbuilder.

        CONTRACT: `model/structure-periodicity.md` § 6.0, check 1.  The
        molecule is 2 Å along x in a 1 Å cube, so a is the axis; the
        sentence is the checker's (``cell.unfittable``)."""
        out, _ = apply_edit(_mol(), "cell", (np.eye(3) * 1.0).tolist())
        assert np.allclose(out.cell, np.eye(3))
        said = [i for i in cellmod.resolve_and_check(out)[1]
                if i.where == "cell.unfittable"]
        assert [i.severity for i in said] == ["warn"], said
        assert re.search(r"along a\b", said[0].message), said

    def test_reset_to_derived_survives_a_zero_extent_isolated_axis(self):
        """A structure with a zero-extent ISOLATED axis can go back to the
        derived box.

        CLEARING the vacuum is the way back -- the § 6.1 default then gives that
        axis 3 Å per side.  Asking for an explicit zero there is still refused,
        and must be: the value is honoured, so the box really would have no
        volume (see TestSiestaNeverReceivesAZeroVolumeCell).  A transport
        axis, where vacuum has no meaning, refuses either way."""
        s = _mol(vacuum=(2.5, 2.5, 0.0))              # extent 0 on y,z
        s = s.replace(cell=np.eye(3) * 10.0)
        out, notes = apply_edit(s, "vacuum", None)
        assert out.cell is None                        # reset went through
        assert float(np.linalg.det(out.resolve_cell())) > 0.0
        assert out.effective_vacuum()[2] == 3.0
        assert any("cleared" in n["message"] for n in notes)


# ------------------------------------------------------------------ #
#  THE INVARIANT (user, 2026-07-29): the model's metadata reaches     #
#  the engine — a render body's periodicity governs the emitted frame #
# ------------------------------------------------------------------ #


class TestTabEmitContract:
    """structure-periodicity.md § 7: the tab sends the MODEL's
    periodicity truth in the render body (never a second source), and
    the emitted deck reflects it.  This wire was severed 2026-06-14 by
    the label-presence branch; these pins make it un-severable."""

    @pytest.fixture
    def client(self):
        from molbuilder.web.app import create_app
        return create_app(config={}).test_client()

    _XYZ = ("2\nvacuum-pin\n"
            "H 10.0 10.0 10.0\n"
            "H 12.0 10.0 10.0\n")

    def test_preflight_sees_what_generate_sees(self, client):
        """A planar molecule with vacuum: preflight must NOT judge the vacuum-0
        phantom -- it judges the body's own 4 Å, which SIESTA's advice calls
        thin (§ 6.1a: under 8 Å per side is advised against, not refused)."""
        r = client.post("/api/build/preflight", json={
            "structure": _env_per(self._XYZ, {"cell": None,
                            "axis_kind": ["isolated"] * 3,
                            "vacuum": [4.0, 4.0, 4.0]}), "engine": "siesta",
            "calculation": "optimization",
            "params": {"system_label": "pin"},
        })
        assert r.status_code == 200, r.get_json()
        issues = r.get_json().get("issues") or []
        wheres = {i["where"] for i in issues}
        assert "cell.no_volume" not in wheres, wheres
        assert not any(i["severity"] == "error" for i in issues), issues
        assert "cell.vacuum_thin" in wheres, (
            "the body's vacuum never reached the judge", wheres)


import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))
from support.envelope import from_xyz_with_periodicity as _env_per


class TestReadingDoesNotJudge:
    """§ 8.2 (2026-08-03): a file whose sidecar holds an unusable box OPENS.

    The reader used to raise, and that put a user in a trap with no way out
    inside the app: the Cell page is the one place a box can be corrected, and
    it cannot be reached without the structure on screen.

    What must never happen is a CALCULATION built on an impossible box, and that
    is refused where it belongs -- by the validator, at every emitter.
    """

    def _pair(self, tmp_path, cell):
        """The pair as a save writes it, its cell ``cell`` -- a structure
        holds an unusable box until a door that computes refuses it."""
        from molbuilder.workingcopy_structure import StructureCodec
        return StructureCodec().write(
            Structure(elements=["O", "H"],
                      positions=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
                      cell=np.array(cell, dtype=float),
                      regions={"frozen_atoms": [0]}),
            tmp_path / "wire.xyz")

    def test_an_unusable_box_still_opens_with_its_labels(self, tmp_path):
        """A pair whose sidecar holds a cell with no volume OPENS -- with its
        regions intact and the bad cell still present.

        Catches two distinct traps. Raising at the read leaves the user unable to
        reach the one page where a box can be corrected (the Cell page needs the
        structure on screen). Silently DROPPING the bad cell is worse: the user
        cannot correct a value they were never shown. Losing `regions` on the way
        in costs them the frozen-atom work they had already done.

        Contract: `model/structure-periodicity.md` § 8.2, "reading does not judge"
        (2026-08-03).
        """
        from molbuilder.workingcopy_structure import StructureCodec
        path = self._pair(tmp_path, [[7, 0, 0], [0, 7, 0], [0, 0, 0]])
        struct = StructureCodec().load(path)          # must not raise
        assert len(struct.elements) == 2
        assert struct.labels() == {FROZEN_LABEL: [0]}, (
            "the labels were lost on the way in, so 'open it and fix it' costs "
            "the user the work they had already done"
        )
        assert struct.cell is not None, (
            "the bad box was silently dropped; the user cannot correct a value "
            "they were never shown"
        )


class TestTheLoadAnswerIsNotSilent:
    """§ 6.1 clause 6 (approved 2026-07-29): what the gate finds at the load
    door must never be silent — the answer carries it.

    Nothing rewrites stored state, so there is no correction marker: the answer
    reports, and the pair on disk is still what the user saved."""

    def test_the_load_answer_carries_what_the_gate_found(
            self, isolated_projects_root):
        """A load of a pair whose assigned origin leaves the atoms outside the box
        reports it (`cell.atoms_outside`), with `about: cell` -- serves the origin
        as stored -- and carries NO key claiming anything was corrected.

        Catches two failures at once: a load that gates silently (the user is never
        told the box no longer wraps the atoms), and a load that
        "fixes" the origin and carries a correction marker -- a phantom dirty state
        that makes the session look edited and re-saves a file the user did not
        touch. `about` is what puts the sentence on the Cell page rather than
        above the atom list.

        Contract: `model/structure-periodicity.md` § 6.1 clause 6 + § 8.2 ("the
        report has to arrive"); `web/molview.md` § 6.8 for the notice shape.
        """
        from molbuilder.workingcopy_structure import StructureCodec
        sdir = isolated_projects_root / "P" / "structure"
        sdir.mkdir(parents=True)
        s = _mol()
        # the corner at 50 Å
        s = s.replace(cell=np.eye(3) * 7.0,
                      engine_offset=np.array([-50.0, -50.0, -50.0]))
        StructureCodec().write(s, sdir / "m.xyz")
        from molbuilder.web.app import create_app
        client = create_app(config={}).test_client()
        r = client.post("/api/build/load",
                        json={"path": str(sdir / "m.xyz")})
        assert r.status_code == 200
        j = r.get_json()
        notices = j.get("notices") or []
        # The load REPORTS what is wrong and changes nothing -- and the
        # shape says so: no key claiming a correction, hence no phantom
        # dirty state.
        assert _said(notices, "cell.atoms_outside"), _wheres(notices)
        assert all(set(n) == {"severity", "message", "where", "about"}
                   for n in notices), notices
        # ...and `about` is the SUBJECT, which is what puts the sentence on
        # the Cell page rather than above the atom list (molview.md § 6.8).
        assert all(n["about"] == "cell" for n in notices), notices
        # The served model: the origin as stored through the v10 pair,
        # nothing corrected.
        offset = j["structure"]["metadata"]["engine_offset"]
        corner = j["resolved_box"]["box_corner"]
        assert offset == [-50.0] * 3, offset
        assert corner == [50.0] * 3, corner


class TestDoorHygieneAndRemainingOps:
    """PINS: docs/model/structure-periodicity.md § 6.2 — the door's error
    contract and the remaining op paths end to end.

    INVARIANT: every contract violation reaches the caller as a clean 400 with
    a reason (never a 500, never a silent success): a malformed blob, a bad cell
    shape, and an edit the gate refuses.  Each op is exercised through the HTTP
    door, not just the Python function, so the endpoint and the gate cannot
    drift apart.
    """

    @pytest.fixture
    def client(self):
        from molbuilder.web.app import create_app
        return create_app(config={}).test_client()

    def _envelope(self, struct):
        return struct.to_dict()

    def test_malformed_envelope_is_a_clean_400(self, client):
        """Six malformed envelopes -- including metadata at the top level instead of
        inside the structure -- each answer 400 with `ok: False` and a reason.

        Catches the door crashing into a 500 on a shape it did not expect. Flask's
        500 is an HTML page, of which the page's reader can say only that it
        could not be read -- no reason at all (`ui-contract.md` § 12). The
        top-level-`regions` case is the realistic one: a caller that flattened the
        envelope by hand.

        Contract: `web/web-api.md` § 1 (the envelope) + `model/structure-periodicity.md`
        § 6.2 (the door's error contract).
        """
        for bad in (5, "x", [], {"positions": []}, {"elements": ["C"]},
                    {"elements": ["C"], "positions": [[0, 0, 0]],
                     "regions": {}}):     # metadata at the top level
            r = client.post("/api/structure/periodicity",
                            json={"structure": bad, "op": "vacuum",
                                  "payload": [1, 1, 1]})
            assert r.status_code == 400, (bad, r.get_json())
            assert r.get_json()["ok"] is False
            assert r.get_json().get("error"), bad

    def test_bad_cell_shape_is_a_clean_400(self, client):
        """A `cell` payload that is not 3x3 is a 400 whose message says what shape was
        wanted.

        Catches a malformed lattice reaching numpy, where `[1, 2, 3]` broadcasts or
        raises deep in the gate and surfaces as a 500 with a traceback -- rather
        than the one sentence that tells the caller what to send.

        Contract: `model/structure-periodicity.md` § 6.2 (the door's error contract).
        """
        r = client.post("/api/structure/periodicity", json={
            "structure": self._envelope(_mol()), "op": "cell",
            "payload": [1, 2, 3]})
        assert r.status_code == 400
        assert "3×3 matrix" in r.get_json()["error"]

    def test_refused_edit_maps_to_a_clean_400(self, client):
        """A REFUSED edit -- vacuum on a periodic axis -- reaches the client as a 400
        carrying the gate's own reason.

        Catches the gate's `ValueError` escaping the door as a 500. This is the
        Cell-page arm of the failure `TestARefusedCellIsA400` documents for the
        other doors: the refusal is the user's to fix, so the reason has to
        survive the trip.

        Contract: `model/structure-periodicity.md` § 6.2 + § 8.2 (one way in, two
        verdicts).
        """
        s = _mol()
        s = s.replace(cell=np.diag([10.0, 10.0, 4.0]),
                      axis_kind=("isolated", "isolated", "periodic"))
        r = client.post("/api/structure/periodicity", json={
            "structure": self._envelope(s), "op": "vacuum",
            "payload": [3, 3, 3]})
        assert r.status_code == 400
        assert "periodic" in r.get_json()["error"]


    def test_axis_kind_op_resets_to_derived_through_the_door(self, client):
        """The `axis_kind` op's reset survives the door: the answer carries
        `cell: null`.

        Catches the endpoint and the gate drifting apart -- a door that applies the
        edit but serialises the INCOMING cell would report the reset as having not
        happened, and the browser would keep drawing the discarded box.

        Contract: `model/structure-periodicity.md` § 6.2.
        """
        s = _mol(off=(1.0, 1.0, 1.0))
        s = s.replace(cell=np.eye(3) * 10.0)
        r = client.post("/api/structure/periodicity", json={
            "structure": self._envelope(s), "op": "axis_kind",
            "payload": ["isolated"] * 3})
        assert r.status_code == 200, r.get_json()
        assert r.get_json()["structure"]["metadata"]["cell"] is None

    def test_origin_reset_null_payload_through_the_door(self, client):
        """A JSON `null` payload reaches the gate as *Automatic*, and a MISSING
        payload is a 400 rather than a silent clear.

        Catches the door treating `payload: null` as absent and skipping the op --
        the Automatic button then does nothing, silently, with a 200 -- and the
        converse, a dropped key read as a clear.  `box_corner` is an op whose
        payload is legitimately null, so it is one where "missing" and "null"
        must not be conflated.

        Contract: `model/structure-periodicity.md` § 6.0, *A stated offset*
        (*Automatic* clears it) + § 6.2; the door's docstring (a payload is
        required, and may be null).
        """
        s = _mol(off=(1.0, 1.0, 1.0))
        s = s.replace(cell=np.eye(3) * 10.0,
                      engine_offset=np.array([-0.5] * 3))
        r = client.post("/api/structure/periodicity", json={
            "structure": self._envelope(s), "op": "box_corner",
            "payload": None})
        assert r.status_code == 200, r.get_json()
        assert r.get_json()["structure"]["metadata"]["engine_offset"] is None
        missing = client.post("/api/structure/periodicity", json={
            "structure": self._envelope(s), "op": "box_corner"})
        assert missing.status_code == 400, missing.get_json()


class TestTheDefaultVacuumGap:
    """§ 6.1 (2026-08-03): vacuum has THREE states, and the third is what makes
    the rule sayable.

      * A vacuum is SET -> used verbatim, however small.  Never overridden.
      * NOTHING is set   -> every ISOLATED axis gets 3 A per side.

    THE DISTINCTION THAT MATTERS: 3 A is a default GAP, not a minimum box
    length.  3 A of empty space is 3 A whether the molecule is 2 A across or
    200, so a large molecule gets it too -- and a typed 1.0 A is kept, not
    raised.
    """

    @staticmethod
    def _planar():
        """Water: exactly zero extent along z."""
        return Structure(
            elements=["O", "H", "H"],
            positions=np.array([[0.0, 0.0, 0.0],
                                [0.757, 0.586, 0.0],
                                [-0.757, 0.586, 0.0]]))

    @staticmethod
    def _linear():
        """A diatomic: zero extent along TWO axes."""
        return Structure(elements=["H", "H"],
                         positions=np.array([[0.0, 0.0, 0.0],
                                             [0.0, 0.0, 0.74]]))

    @staticmethod
    def _big():
        """A molecule 20 A across: its box already exceeds 3 A."""
        return Structure(elements=["H", "H"],
                         positions=np.array([[0.0, 0.0, 0.0],
                                             [20.0, 20.0, 20.0]]))

    # -- nothing set: the default gap -------------------------------------- #

    def test_nothing_set_means_unset_not_zero(self):
        """The whole rule rests on this: `None` is a state the model can hold,
        distinct from a deliberate zero."""
        s = self._planar()
        assert s.vacuum is None, "an unstated vacuum must not become (0,0,0)"
        assert s.effective_vacuum() == (3.0, 3.0, 3.0)
        assert s.defaulted_vacuum_axes() == [0, 1, 2]

    def test_a_planar_molecule_gets_a_three_dimensional_box(self):
        """Water has exactly zero extent along z; with no vacuum and no default
        the box would have zero thickness there (a zero determinant)."""
        s = self._planar()
        cell = s.resolve_cell()
        assert float(np.linalg.det(cell)) > 0.0, "box is still degenerate"
        assert np.diag(cell)[2] == pytest.approx(6.0)   # 0 extent + 2 x 3
        assert s.vacuum is None, "the STORED vacuum must stay unset"

    def test_a_linear_molecule_gets_a_three_dimensional_box(self):
        """A diatomic is the harder case: TWO axes have zero extent."""
        cell = self._linear().resolve_cell()
        assert float(np.linalg.det(cell)) > 0.0
        assert min(np.diag(cell)) == pytest.approx(6.0)

    def test_a_large_molecule_gets_THE_SAME_gap(self):
        """3 A is the vacuum DISTANCE, not the size of the molecule.

        A big molecule needs the empty space just as much as a small one; it
        needs MORE box, not less gap.
        """
        s = self._big()
        assert s.effective_vacuum() == (3.0, 3.0, 3.0), (
            "a large molecule was denied the default gap -- the old floor's "
            "bug, where 'the box is already big enough' was mistaken for "
            "'the molecule already has vacuum'")
        assert np.diag(s.resolve_cell()) == pytest.approx([26.0, 26.0, 26.0])

    # -- a value that IS set: used verbatim --------------------------------- #

    def test_a_typed_vacuum_is_used_however_small(self):
        """You dictate what you want: a thin gap is warned about (cell.vacuum_thin), never overridden."""
        s = self._planar()
        s = s.replace(vacuum=(1.0, 1.0, 1.0))
        assert s.effective_vacuum() == (1.0, 1.0, 1.0)
        assert s.defaulted_vacuum_axes() == [], "nothing was defaulted"
        assert np.diag(s.resolve_cell())[2] == pytest.approx(2.0)

    def test_setting_one_axis_sets_them_all(self):
        """Vacuum is stored as a whole triple, so a zero on one axis is a
        DELIBERATE zero -- it does not fall back to the default there."""
        s = self._planar()
        s = s.replace(vacuum=(4.0, 4.0, 0.0))
        assert s.effective_vacuum() == (4.0, 4.0, 0.0)
        assert s.defaulted_vacuum_axes() == []

    def test_a_periodic_or_transport_axis_never_gets_a_default(self):
        """Vacuum has no meaning there: the lattice / device length sets it."""
        s = self._planar()
        s = s.replace(cell=np.diag([5.0, 5.0, 5.0]),
                      axis_kind=("periodic", "transport", "isolated"))
        eff = s.effective_vacuum()
        assert eff[0] == 0.0 and eff[1] == 0.0
        assert eff[2] == 3.0
        assert s.defaulted_vacuum_axes() == [2]

    # -- it is never silent -------------------------------------------------- #

    def test_the_default_is_announced_on_every_hand_over(self):
        """A number the user did not choose is sizing their box, so it must be
        said -- and said by the check EVERY hand-over runs, not only by the edit
        path."""
        _, notes = validate_periodicity(self._planar())
        # BY ITS ID, not by a phrase in it. `where` is the stable finding id
        # (validation contract); the sentence is wording, and a rewording is
        # exactly the edit a prose match turns into a false failure.
        said = [n for n in notes if n["where"] == "cell.vacuum_defaulted"]
        assert said, [n["message"][:70] for n in notes]
        assert said[0]["severity"] == "info"
        assert said[0]["about"] == "cell"
        msg = said[0]["message"]
        assert "3 Å" in msg          # the gap it chose, in the message
        # It must state the physical consequence in the currency that matters:
        # vacuum is per side, so the gap between images is TWICE it.
        assert "6 Å" in msg, f"the image gap is not named: {msg}"

    def test_a_calculation_in_free_space_hears_no_box_advice(self):
        """A calculation's structure is judged for its engine
        (`structure-periodicity.md` § 2.1, `cell.box_findings_for`): SIESTA
        computes in the box and is told the vacuum was defaulted; PySCF on a
        molecule computes in free space and hears only what binds every
        engine -- the box's advice is about a calculation it does not run.

        THE SILENT FAILURE: through 2.69.7 the hand-over of a PySCF molecule
        said the vacuum was too thin for an accurate result."""
        heard = {engine: [n["where"] for n in
                          validate_periodicity(self._planar(), engine=engine)[1]]
                 for engine in ("siesta", "pyscf")}
        assert "cell.vacuum_defaulted" in heard["siesta"], heard
        assert "cell.vacuum_defaulted" not in heard["pyscf"], heard

    def test_a_set_vacuum_is_not_announced(self):
        """Nothing was defaulted, so there is nothing to disclose.

        BY ITS ID, for the reason the test above states in full.  A negative
        test that cannot see the thing it denies passes whatever the code does.
        """
        s = self._planar()
        s = s.replace(vacuum=(5.0, 5.0, 5.0))
        _, notes = validate_periodicity(s)
        assert not [n for n in notes
                    if n["where"] == "cell.vacuum_defaulted"], (
            "a vacuum the user SET was announced as defaulted")

    # -- clearing it back to unset ------------------------------------------ #

    def test_null_clears_the_vacuum(self):
        """A `null` payload clears the vacuum back to unset."""
        s = self._planar()
        s = s.replace(vacuum=(4.0, 4.0, 4.0))
        out, notes = apply_edit(s, "vacuum", None)
        assert out.vacuum is None
        assert out.effective_vacuum() == (3.0, 3.0, 3.0)
        assert [n for n in notes if "cleared" in n["message"]]

    def test_a_planar_structure_can_reset_to_derived(self):
        """A planar molecule with an explicit cell can go back to the derived
        box.  Clearing the vacuum is the way back -- the default gives z a thickness.
        """
        s = self._planar()
        s = s.replace(cell=np.diag([9.0, 9.0, 9.0]),
                      axis_kind=("isolated", "isolated", "isolated"))
        out, _ = apply_edit(s, "vacuum", None)
        assert out.cell is None
        assert float(np.linalg.det(out.resolve_cell())) > 0.0

    # -- the wire ------------------------------------------------------------ #

    def test_the_wire_carries_unset_and_the_resolved_view(self):
        """Clause 1 on the wire: `vacuum` is the truth the user typed -- or
        `null` -- in the structure's ``metadata`` (`to_dict`), and
        `resolved_vacuum` the view the box was built from, in ``resolved_box``
        beside it (`to_wire`).  The Cell page needs both so a box built from a
        number nobody typed is never a surprise.

        And the same for WHERE the box sits (plan § 5q.3, D4): under
        Automatic `engine_offset` travels as `null`, and `box_corner`, where
        the box is drawn, is the rule's -- centred on the atoms."""
        s = self._planar()
        meta, box = s.to_dict()["metadata"], s.to_wire()["resolved_box"]
        assert meta["vacuum"] is None, "unset must travel as null, not [0,0,0]"
        assert box["resolved_vacuum"] == [3.0, 3.0, 3.0]
        assert meta["engine_offset"] is None
        lo, hi = s.positions.min(axis=0), s.positions.max(axis=0)
        np.testing.assert_allclose(
            np.asarray(box["box_corner"]) + np.diag(box["resolved_cell"]) / 2.0,
            (lo + hi) / 2.0, err_msg="the rule's box is not centred on the atoms")

    def test_a_stored_zero_means_a_deliberate_zero(self):
        """`None` and `[0,0,0]` are DIFFERENT and both are honoured.

        A stored all-zero is a deliberate zero, not UNSET.
        """
        s = self._planar()
        s.apply_metadata_dict({"vacuum": [0.0, 0.0, 0.0]})
        assert s.vacuum == (0.0, 0.0, 0.0)
        assert s.effective_vacuum() == (0.0, 0.0, 0.0), (
            "a vacuum you set is used verbatim, and zero is a value")
        s.apply_metadata_dict({"vacuum": None})
        assert s.vacuum is None
        assert s.effective_vacuum() == (3.0, 3.0, 3.0)

class TestSiestaNeverReceivesAZeroVolumeCell:
    """PINS: docs/model/structure-periodicity.md § 6.1 (the default vacuum gap)
    + § 6.1a (*a box with no volume is refused in one sentence, the
    checker's*).

    INVARIANT: no code path can hand SIESTA a zero-volume lattice.  SIESTA
    builds reciprocal vectors from the cell, so a zero determinant fails the run
    outright -- refused first, by the one checker, at every door about to act
    on it, in one sentence that names the flat side and its way out.

    § 8.2 says reading does not judge, so a bad box can be HELD and the load
    REPORTS it -- in the sentence the acting doors refuse with.
    """

    #: (the axis kinds under the stated cell, the edit and its payload, the
    #: box the edit makes -- held as a file holds it -- and the words the
    #: sentence names that box's flat side and way out by).
    _ISOLATED = ("isolated",) * 3
    _TRANSPORT_C = ("isolated", "isolated", "transport")
    _FLAT_ROW = [[8.0, 0, 0], [0, 8.0, 0], [0, 0, 0.0]]
    _ONE_PLANE = [[8.0, 0, 0], [0, 8.0, 0], [8.0, 8.0, 0]]

    @pytest.mark.parametrize("kinds, op, payload, made, names", [
        # A vacuum of 0 SET on the flat axis: honoured, never overridden.
        (_ISOLATED, "vacuum", [3.0, 3.0, 0.0],
         dict(axis_kind=_ISOLATED, vacuum=(3.0, 3.0, 0.0)),
         "Along c, the structure is flat"),
        # A transport axis: vacuum does not apply there, whatever is set --
        # by the vacuum edit, or by the edit that makes the axis transport.
        (_TRANSPORT_C, "vacuum", [3.0, 3.0, 3.0],
         dict(axis_kind=_TRANSPORT_C, vacuum=(3.0, 3.0, 3.0)),
         "Along c, a transport axis"),
        (_ISOLATED, "axis_kind", list(_TRANSPORT_C),
         dict(axis_kind=_TRANSPORT_C),
         "Along c, a transport axis"),
        # A stated cell: a row with no length, or three rows in one plane.
        (_ISOLATED, "cell", _FLAT_ROW,
         dict(axis_kind=_ISOLATED, cell=np.array(_FLAT_ROW)),
         "no length along c"),
        (_ISOLATED, "cell", _ONE_PLANE,
         dict(axis_kind=_ISOLATED, cell=np.array(_ONE_PLANE)),
         "lie in one plane"),
    ], ids=["a-vacuum-of-0-on-the-flat-axis", "a-flat-transport-axis",
            "an-axis-made-transport", "a-stated-cell-with-a-flat-row",
            "a-stated-cell-in-one-plane"])
    def test_a_flat_box_is_refused_in_the_checkers_one_sentence(
            self, prepared, kinds, op, payload, made, names):
        """The edit that makes a flat box, prep's deck of it, and a load of
        the file holding it: one sentence, the checker's, naming the flat side
        and the way out that side takes.  The edit and the deck refuse; the
        load opens the file and reports (§ 8.2).  An edit that clears the
        cell the structure stated says so before the sentence, whose box is
        then the one sized from the atoms, not the cell on screen.

        GOAL: the vacuum and axis-kind edits and the SIESTA deck each refused
        this box in words of their own beside the checker's -- whose sentence
        told a transport axis to add vacuum, where vacuum does not apply."""
        typed = self._flat()
        typed = typed.replace(cell=np.eye(3) * 9.0,
                              axis_kind=kinds)
        with pytest.raises(ValueError) as edit:
            apply_edit(typed, op, payload)
        held = Structure(elements=list(typed.elements),
                         positions=typed.positions, **made)
        _dest, _stage, at_prep = prepared(held, "siesta", refused=True)
        # THE LOAD: the pair the road saved, opened by the load route.
        from molbuilder.projects import projects_root
        from molbuilder.web.app import create_app
        from support.road import STRUCTURE
        r = create_app(config={}).test_client().post(
            "/api/build/load", json={"path": str(projects_root() / STRUCTURE)})
        assert r.status_code == 200, r.get_json()
        said = [n["message"] for n in r.get_json()["notices"]
                if n["where"] == "cell.no_volume"]
        assert len(said) == 1 and names in said[0], said
        clears = held.cell is None
        assert str(edit.value).endswith(said[0]), (str(edit.value), said[0])
        assert (str(edit.value) != said[0]) == clears, str(edit.value)
        refused = [line.strip() for line in at_prep.splitlines()
                   if line.strip().startswith("* [")]
        assert refused == [f"* [cell.no_volume] {said[0]}"], at_prep

    @staticmethod
    def _flat():
        return Structure(elements=["O", "H", "H"],
                         positions=np.array([[0.0, 0.0, 0.0],
                                             [0.757, 0.586, 0.0],
                                             [-0.757, 0.586, 0.0]]))

    def test_the_default_gap_makes_an_unset_isolated_axis_never_zero(self):
        """A flat molecule with no vacuum: the § 6.1 default closes it -- for
        the UNSET case only.  A deliberate zero is still honoured (that is the
        rule)."""
        cell = self._flat().resolve_cell()
        assert abs(float(np.linalg.det(cell))) > 1e-6
        assert min(np.diag(cell)) == pytest.approx(6.0)


class TestEveryOpIsChecked:
    """The guarantee is not "this op can break the box" -- it is that the
    check RUNS, on every op, every time.

    Each op below is handed a structure that is ALREADY outside its typed
    box.  Whatever the op does to it, the single exit
    (``_shared.ok_structure_response``) validates what comes out, so every
    one of them must say so.  An op that stays silent has found a way past
    the exit.

    The route list is read from the app, not typed here, so an op added
    later fails this test until it is covered.
    """

    #: op -> the minimum body it accepts (the structure is added per-test).
    #: Read from each route's own validation, molbuilder/web/blueprints/modify.py.
    OPS = {
        "/api/modify/delete":      {"indices": [2]},
        "/api/modify/add_atom":    {"element": "H", "anchor_index": 0,
                                    "offset": [0.0, 0.0, 1.0]},
        "/api/modify/orient":      {"anchors": [0, 1]},
        "/api/modify/rotate":      {"axis": "z", "angle": 30.0},
        "/api/modify/translate":   {"dx": 1.0, "dy": 0.0, "dz": 0.0},
        # The slab op.  It reads no selection -- dx, dy and start_z are
        # absolute -- so it needs no `indices` to have something to do.
        # 2 x 2 is the smallest slab the builder accepts -- a one-wide
        # surface cell puts anything on it in contact with its own image.
        # The size is incidental here; this fixture is about the gate.
        "/api/modify/slab":        {"element": "Au", "plane": "111",
                                    "m": 2, "n": 2, "layers": 2},
        # Adding one structure into another (user, 2026-09-07).  It takes a
        # SECOND envelope beside the one every op takes, and reads no selection
        # -- the incoming fragment is placed on the world origin.
        "/api/modify/append":      {"addition": {
            "elements": ["N"], "positions": [[0.0, 0.0, 0.0]], "metadata": {},
        }},
    }

    @pytest.fixture
    def client(self):
        from molbuilder.web.app import create_app
        return create_app(config={}).test_client()

    #: Routes that return no structure, so there is nothing to validate.
    NOT_AN_OP = {
        # GET, returns dropdown enums -- no structure goes in or out.
        "/api/modify/meta",
        # Measures a bulk run's lattice constant and returns NUMBERS (a, the
        # spacings it implies, and notes).  It reads a file the user points
        # at and never touches the structure on the bench.
        "/api/modify/lattice-from-run",
        # GET, and a pure lookup: element + surface + lattice constant ->
        # the layer spacing and the bond length that follow from them.  No
        # structure is sent, none comes back, and nothing on the bench is
        # read -- it answers a question about a CRYSTAL, not about the
        # thing being edited.
        "/api/modify/spacings",
    }

    def _stranded(self):
        """Atoms at x = 50..52 in a 4 A box the user typed, its origin ASSIGNED
        at the world origin -- so it stays there and the atoms are outside."""
        s = Structure(elements=["H", "H", "H"],
                      positions=np.array([[50.0, 0, 0], [51.0, 0, 0], [52.0, 0, 0]]))
        s = s.replace(cell=np.eye(3) * 4.0,
                      engine_offset=np.zeros(3),
                      axis_kind=("isolated",) * 3)
        return s

    def test_the_op_list_is_complete(self, client):
        """ARTIFACT LINT. Every live `/api/modify/*` route is either covered by the
        always-checked sweep or explicitly excused with a reason.

        Catches the real drift: a modify op added later that never goes past the
        periodicity check on its way out, and no one notices because the sweep only
        tested the ops that existed when it was written. The route list is read
        from the running app, so a new op fails this test the day it lands. This is
        what replaces the manual sweep -- there is no per-op test to forget.

        Contract: `model/structure-periodicity.md` § 8.1 (the gate runs at every
        exit) + `process/testing.md` § 3b (an artifact lint over a whole class).
        """
        live = {str(r.rule) for r in client.application.url_map.iter_rules()
                if str(r.rule).startswith("/api/modify/")}
        missing = live - set(self.OPS) - self.NOT_AN_OP
        assert not missing, (
            "these modify ops are not covered by the always-checked test:\n  "
            + "\n  ".join(sorted(missing))
            + "\n\nAdd it to OPS with the body it needs, or to NOT_AN_OP with"
              "\nthe reason it returns no structure."
        )

    @pytest.mark.parametrize("route", sorted(OPS))
    def test_every_op_runs_the_check(self, client, route, monkeypatch):
        """The check RAN.  Not "it printed something" -- a silent response can
        be perfectly correct (``/api/modify/slab`` turns two axes periodic,
        and an atom cannot be outside an axis that wraps), so absence of a
        message proves nothing in either direction.  What must
        hold for every op is that the structure it returns went past the
        validator on its way out.
        """
        from molbuilder.web.blueprints import _shared
        # SPIES ON THE FINDINGS, not on the gate: ``validate_periodicity``
        # RAISES, and a modify door reports rather than refuses (§ 8.2), so the
        # doors ask the structure's own findings, the checker's among them
        # (``validation.box_and_geometry``).  Whatever these routes return
        # went past the checker.
        real, seen = _shared.box_and_geometry, []

        def spy(struct):
            seen.append(struct.n_atoms)
            return real(struct)

        monkeypatch.setattr(_shared, "box_and_geometry", spy)
        body = dict(self.OPS[route])
        body["structure"] = self._stranded().to_dict()
        r = client.post(route, json=body)
        assert r.status_code == 200, f"{route}: {r.get_json()}"
        assert seen, (
            f"{route} returned a structure that never went past the "
            f"periodicity check.  Every op leaves through "
            f"_shared.ok_structure_response; this one found another way out.")


    @pytest.fixture
    def run_record(self, tmp_path, monkeypatch):
        """The record a run leaves on its structure, as the road makes it --
        H2 described and prepped, its run's view (`support.road.
        carried_into_runs`; NOT RUN: the deck's record)."""
        from support.road import carried_into_runs, road_tree
        (_, _, came_out, _), = carried_into_runs(
            road_tree(tmp_path, monkeypatch), runs=1)
        return came_out.info["calculation"]

    @pytest.mark.parametrize("route", sorted(OPS))
    def test_every_op_says_the_record_it_first_outdates(self, client, route,
                                                        run_record):
        """`web/molview.md` § 8.4a (the user, 2026-12-09: "the user should be
        notified"): every edit leaves through the one exit, and the edit that
        first marks a run's record outdated says so there, naming the record
        -- each op handed a structure carrying a run's contract, its answer
        carrying `structure.record_outdated` once.  THE SILENT FAILURE: an op
        that outdates the record without a word, because its route never
        handed the exit the structure it was given."""
        source = run_record["source"]
        stranded = self._stranded()
        stranded.set_info("calculation", run_record)
        body = dict(self.OPS[route])
        body["structure"] = stranded.to_dict()
        r = client.post(route, json=body)
        assert r.status_code == 200, f"{route}: {r.get_json()}"
        said = [n["message"] for n in r.get_json().get("notices") or []
                if n["where"] == "structure.record_outdated"]
        assert len(said) == 1 and source in said[0], (route, said)


    def test_a_cell_edit_says_the_record_it_first_outdates(self, client,
                                                           run_record):
        """The Cell page's door leaves through the same exit (§ 8.4a): a
        vacuum committed on a structure carrying a run's contract says it
        outdates the record, once -- and committed again on the answer, the
        record already marked, says nothing of it."""
        source = run_record["source"]
        stranded = self._stranded()
        stranded.set_info("calculation", run_record)
        said = lambda answer: [
            n["message"] for n in answer.get("notices") or []
            if n["where"] == "structure.record_outdated"]
        first = client.post("/api/structure/periodicity", json={
            "structure": stranded.to_dict(), "op": "vacuum",
            "payload": [5.0, 5.0, 5.0]}).get_json()
        again = client.post("/api/structure/periodicity", json={
            "structure": first["structure"], "op": "vacuum",
            "payload": [6.0, 6.0, 6.0]}).get_json()
        assert len(said(first)) == 1 and source in said(first)[0], first
        assert said(again) == [], again


class TestARefusedCellIsA400:
    """A cell the gate REFUSES is the user's to fix, so the door has to say so.

    ``validate_periodicity`` raises ``ValueError`` for a state that cannot be
    represented at all -- here a box with no volume.
    ``_shared.checked_periodicity`` raises ``PeriodicityRefused`` and ONE
    handler in ``web/app.py`` answers it, the way the 413 handler beside it
    works.  Each test asserts the gate's OWN
    words come back, because a 400 from some earlier check would otherwise pass
    this test while the bug survived.
    """

    #: c has no length: no volume, refused by the one checker whatever the
    #: atoms, so no test here depends on containment or atom count.
    FLAT = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 0.0]]
    XYZ = "1\nrefused-cell fixture\nH 0.000 0.000 0.000\n"

    @pytest.fixture
    def client(self):
        from molbuilder.web.app import create_app
        return create_app(config={}).test_client()

    def _assert_refused(self, response, door):
        assert response.status_code == 400, (
            f"{door}: a refusable cell answered {response.status_code}, not 400"
            f" -- the gate's ValueError escaped the door")
        body = response.get_json()
        assert body is not None, f"{door}: answered with something that is not JSON"
        assert body.get("ok") is False, f"{door}: {body}"
        # PROSE, because a refusal raises and only its sentence reaches the
        # wire -- there is no `where` on an error body. Matched on the term the
        # message is built around; if that has to change, this changes with it.
        assert "flat" in (body.get("error") or ""), (
            f"{door}: answered 400, but not with the gate's reason: "
            f"{body.get('error')!r}")


    def test_the_preflight_door_refuses(self, client):
        """The preflight door answers a box with no volume with 400 and the
        GATE's own sentence.

        Catches the refusal escaping as an unhandled exception: Flask answers 500
        with HTML, the browser's `r.json()` throws, and the one line that says what
        to do ("give that row a real length") never reaches the user. Asserting the
        gate's own word rather than just the status matters -- a 400 from some
        earlier check would otherwise pass while the bug survived.

        Contract: `model/structure-periodicity.md` § 6.1a (`cell.no_volume`) +
        § 8.1 (the seven doors that run the gate on the way in).
        """
        self._assert_refused(client.post("/api/build/preflight", json={
            # THE BOX IS PART OF THE STRUCTURE.
            "structure": _env_per(self.XYZ, {"cell": self.FLAT}), "engine": "siesta",
            "calculation": "optimization",
            "params": {}}), "/api/build/preflight")

    def test_the_export_door_refuses(self, client):
        """The export door reads the cell off the ENVELOPE and runs the same
        wrapper (``checked_periodicity``)."""
        s = Structure(elements=["H"], positions=np.zeros((1, 3)))
        s = s.replace(cell=self.FLAT)
        self._assert_refused(client.post("/api/structure/export", json={
            "structure": s.to_dict(), "name": "refused"}),
            "/api/structure/export")


class TestTheCellPageCanRepairWhatItRefuses:
    """A bad box is ADMITTED at the load door precisely so it can be fixed
    here (`blueprints/build.py`: *"refusing would make it unopenable, and so
    unfixable"*).

    The edit door then gated on the INCOMING state, so every op was
    refused with the very sentence that asks the user to perform it.
    """

    def _flat(self):
        import numpy as np
        from molbuilder.structure import Structure
        s = Structure(elements=["H", "H"],
                      positions=np.array([[0., 0., 0.], [0., 0., 1.]]))
        s = s.replace(cell=np.array([[10., 0, 0], [0, 10., 0], [0, 0, 0.]]))
        return s

    def test_setting_a_good_cell_over_a_flat_one_is_ACCEPTED(self):
        """The fix the refusal asks for -- 'give that row a real length' --
        is accepted."""
        import numpy as np
        from molbuilder.periodicity_gate import apply_edit
        out, _receipts = apply_edit(self._flat(), "cell",
                                    [[10., 0, 0], [0, 10., 0], [0, 0, 10.]])
        assert abs(float(np.linalg.det(np.asarray(out.cell, float)))) > 0

    def test_clearing_a_flat_cell_is_ACCEPTED(self):
        from molbuilder.periodicity_gate import apply_edit
        out, _receipts = apply_edit(self._flat(), "cell", None)
        assert out.cell is None

    def test_an_edit_that_LEAVES_the_box_flat_is_still_refused(self):
        """The result is what is gated, so a repair that does not repair
        must still be refused -- otherwise this fix would open a hole."""
        import pytest as _pytest
        from molbuilder.periodicity_gate import apply_edit
        with _pytest.raises(ValueError, match="flat"):
            apply_edit(self._flat(), "cell",
                       [[10., 0, 0], [0, 20., 0], [0, 0, 0.]])




@pytest.mark.parametrize("field, bad", [
    ("vacuum", [-1.0, 0.0, 0.0]),
    ("vacuum", [float("inf"), 3.0, 3.0]),
    ("axis_kind", ["bogus", "isolated", "isolated"]),
    ("cell", "not a matrix"),
    ("box_corner", [1.0, "x", 2.0]),
    ("box_corner", [1.0, True, 2.0]),
], ids=["vacuum", "vacuum-infinite", "axis_kind", "cell", "box_corner",
        "box_corner-a-truth-value"])
def test_a_bad_value_is_refused_in_one_sentence_whichever_op_carries_it(
        field, bad):
    """`r2-8` C-6: the Cell page's ``block`` and the single-field op read each
    field through one reader, so a bad value is refused in the same words
    whichever op carried it; each number is read as every door reads one
    (`units.finite_number`), so an infinity or a truth value is no number
    here -- no engine takes an infinite box.  THE SILENT FAILURE: a rule
    changed for one op still enforced by the other -- the two refusals of a
    bad origin already differed, "or null for Automatic" in one only -- and
    ``--vacuum inf`` describing a calculation in an infinite box, said
    nowhere."""
    s = _mol()
    s = s.replace(cell=np.eye(3) * 20.0)
    block = {"cell": (np.eye(3) * 20.0).tolist(), "box_corner": None,
             "axis_kind": ["isolated"] * 3, "vacuum": None, field: bad}
    with pytest.raises(ValueError) as by_block:
        apply_edit(s, "block", block)
    with pytest.raises(ValueError) as by_field:
        apply_edit(s, field, bad)
    assert str(by_block.value) == str(by_field.value)
