"""`cell.classify_seam` — what the periodic boundary does to the crystal.

`science/junction-cell.md` § 4.1 (the verdicts) and § 3.1 (why a distance
check is not enough).  **The distance alone is not the test**: a twin has the correct bulk bond length, so a distance check passes it;
only the registry separates continuation from a twin.

And the registry is not tested by arithmetic.  Two earlier versions compared
the seam's lateral step against the in-slab step -- directly, then reduced
modulo the cell -- and both called a perfectly continuous 3-layer Au(111)
boundary `unknown`, because consecutive layers step by `period` different
vectors that agree only modulo the PRIMITIVE lattice while the cell on hand is
the supercell's.  So the tests below drive the real builders across every
layer count rather than checking one hand-picked slab.
"""
from __future__ import annotations

import numpy as np
import pytest

from molbuilder.cell import STACKING_PERIOD, classify_seam, detect_layers
from molbuilder.modify import _build_ase_slab

_A = 4.078
#: (plane, orthogonal) -- (100) and (110) have no non-orthogonal cell at all
#: (junction-cell.md § 2b).
_SURFACES = [("111", False), ("100", True), ("110", True)]


def _padded(plane, orthogonal, n_layers, mn=(2, 2)):
    """An ASE slab in a box padded by exactly one interlayer spacing.

    That is the cell `add_slab` captures, and the only one where "does the
    crystal continue across the boundary" is a question with an answer.
    """
    slab = _build_ase_slab("Au", plane, (mn[0], mn[1], n_layers), orthogonal, _A)
    pos = np.asarray(slab.positions, dtype=float)
    zs = detect_layers(pos[:, 2])          # the one layer rule
    d = zs[1] - zs[0]
    cell = np.asarray(slab.get_cell(), dtype=float)
    cell[2] = [0.0, 0.0, (zs[-1] - zs[0]) + d]
    return pos, cell


class TestAWholeNumberOfPeriodsContinues:
    """§ 3.1's layer-count condition, driven across every count."""

    @pytest.mark.parametrize("plane,orthogonal", _SURFACES)
    @pytest.mark.parametrize("n_layers", range(2, 10))
    def test_it_continues_exactly_when_the_layers_make_whole_periods(
            self, plane, orthogonal, n_layers):
        period = STACKING_PERIOD[plane]
        verdict = classify_seam(*_padded(plane, orthogonal, n_layers))
        continues = verdict.verdict == "continues" and verdict.period == period
        assert continues == (n_layers % period == 0), (
            f"fcc({plane}) x{n_layers} (period {period}) came back "
            f"{verdict.verdict!r} / period {verdict.period}")

    @pytest.mark.parametrize("n_layers", range(2, 10))
    def test_a_chain_continues_at_every_count(self, n_layers):
        """A stack of period one -- a chain, every layer on one site, the
        transport e2e's hydrogen lead -- continues at any count: the layer
        one cell up lands on the top layer's site, which IS the layer one
        period below it, never an eclipse."""
        d = 0.9
        pos = np.array([[0.0, 0.0, i * d] for i in range(n_layers)])
        verdict = classify_seam(pos, [[10.0, 0, 0], [0, 10.0, 0],
                                      [0, 0, n_layers * d]])
        assert (verdict.verdict, verdict.period) == ("continues", 1), verdict

    def test_a_slab_too_thin_to_have_a_stacking_says_so(self):
        """Two layers of (111) are `A,B` -- fcc and hcp alike.

        The boundary genuinely continues them, as a 2-period stack.  Reporting
        `continues` alone would be read as "this is the fcc(111) you asked
        for", so the MEASURED period is what makes it checkable.
        """
        verdict = classify_seam(*_padded("111", False, 2))
        assert verdict.verdict == "continues"
        assert verdict.period == 2 != STACKING_PERIOD["111"]


class TestTheFailuresAreToldApart:

    def test_an_unpadded_box_is_a_collision_not_a_seam(self):
        pos, cell = _padded("111", False, 6)
        cell[2, 2] -= 2.3545          # take the padding back out
        verdict = classify_seam(pos, cell)
        assert verdict.verdict == "collision"
        assert verdict.z_room == pytest.approx(0.0, abs=1e-3)
        assert verdict.gap > 1.0, (
            "and this is why room is not the closest approach: the faces are "
            "at the same z with no room at all, yet the nearest atoms are "
            "1.66 Å apart because the layers sit laterally offset")

    def test_room_for_a_molecule_is_vacuum_not_a_seam(self):
        """Registry agreement across empty space is a coincidence.

        A slab built beside a molecule gets a box tall enough for both, and
        its two faces came back `continues` across 7.5 Å of nothing because
        the layers happened to land on matching sites.
        """
        pos, cell = _padded("111", False, 6)
        cell[2, 2] += 6.0
        verdict = classify_seam(pos, cell)
        assert verdict.verdict == "vacuum"
        assert verdict.z_room == pytest.approx(2.3545 + 6.0, abs=0.01)
        assert "free surface" in verdict.message

    def test_a_mirrored_junction_is_caught_though_its_bond_length_is_right(self):
        """The real `Au-BDT-Au` topology: 6 layers a side, mirrored.

        Measured on the shipped junction: seam 2.4008 Å at step (0.000,
        0.000) -- a correct bulk bond length, so a distance check passes it.
        Only the registry catches it.
        """
        pos, cell = _padded("111", False, 6)
        d = 2.3545
        top = pos[:, 2].max()
        upper = pos.copy()
        upper[:, 2] = (top + d) + (top - pos[:, 2])
        both = np.vstack([pos, upper])
        cell = cell.copy()
        cell[2, 2] = (both[:, 2].max() - both[:, 2].min()) + d

        verdict = classify_seam(both, cell)
        assert verdict.verdict == "eclipsed"
        assert verdict.gap == pytest.approx(d, abs=0.01), (
            "the bond length across a mirror seam is CORRECT -- that is why "
            "the distance cannot be the test")
        assert verdict.z_room == pytest.approx(d, abs=0.01)
        assert np.allclose(verdict.seam_step, (0.0, 0.0), atol=1e-6)

    @pytest.mark.parametrize("plane, orthogonal", _SURFACES)
    def test_c_pointing_down_is_the_same_boundary(self, plane, orthogonal):
        """+c and -c are one lattice, so the boundary's verdict and its room
        do not depend on which way ``c`` points -- a cell picked on the Cell
        page top atom first states ``c`` down, a mirrored cell said and never
        refused (`model/structure-periodicity.md` § 6.1a).  THE SILENT
        FAILURE: measured as if ``c`` pointed up, such a junction was told
        its leads' end layers collide, -25.9 Å of room."""
        from molbuilder.cell import transport_room
        pos, cell = _padded(plane, orthogonal, STACKING_PERIOD[plane] * 2)
        down = cell.copy()
        down[2] = -down[2]
        up_v, down_v = classify_seam(pos, cell), classify_seam(pos, down)
        assert (down_v.verdict, round(down_v.z_room, 6)) == (
            up_v.verdict, round(up_v.z_room, 6)) == ("continues",
                                                     round(up_v.z_room, 6))
        leads = [list(range(len(pos)))]
        assert transport_room(pos, down, leads) == transport_room(
            pos, cell, leads)

    def test_the_message_names_which_condition_failed(self):
        """§ 4.1: name which condition failed -- layer count or placement.

        And it does not follow from the verdict -- the real junction is
        `eclipsed` with 6 layers a side, a whole number of periods, so § 3.1
        HOLDS there and only the mirror is wrong.  Reading the condition off
        the verdict called that one backwards.
        """
        pos, cell = _padded("111", False, 6)
        d = 2.3545
        top = pos[:, 2].max()
        upper = pos.copy()
        upper[:, 2] = (top + d) + (top - pos[:, 2])
        both = np.vstack([pos, upper])
        cell = cell.copy()
        cell[2, 2] = (both[:, 2].max() - both[:, 2].min()) + d
        mirrored = classify_seam(both, cell)
        assert ("PLACEMENT" in mirrored.message
                and "LAYER COUNT" not in mirrored.message)

        short = classify_seam(*_padded("111", False, 4))
        assert "LAYER COUNT" in short.message and "PLACEMENT" not in short.message


class TestItRefusesToGuess:

    def test_one_layer_is_not_a_seam(self):
        pos, cell = _padded("111", False, 2)
        one = pos[pos[:, 2] < pos[:, 2].min() + 0.1]
        verdict = classify_seam(one, cell)
        assert verdict.verdict == "unknown"
        assert "one atomic layer" in verdict.message

    def test_no_cell_no_verdict(self):
        verdict = classify_seam(np.zeros((1, 3)), np.eye(3))
        assert verdict.verdict == "unknown"


class TestTheWarningReachesTheUser:
    """A measurement nobody is told about is not a warning.

    It travels in the RECEIPTS slot -- `ok_structure_response`'s `notices`,
    "what the edit did first, what is now true after it".  Using it is what
    puts the message on screen without any display code: `applyOp` already
    hands `payload.notices` to the viewer.  A private `notes` key would be a
    second door onto the same fact.
    """

    def _slab(self, web_client, **kw):
        from support.envelope import from_xyz
        body = {"structure": from_xyz("1\nx\nAu 0 0 0\n"), "element": "Au",
                "plane": "111", "m": 2, "n": 2, "layers": 6, "start_z": 0.0}
        body.update(kw)
        return web_client.post("/api/modify/slab", json=body).get_json()

    @pytest.mark.parametrize("gap, said", [
        (0.0, "slab.seam_collision"),
        (None, "slab.seam_continues"),          # one layer spacing
        (10.0, "slab.seam_vacuum")],
        ids=["c at the extent", "c one spacing more", "c with vacuum"])
    def test_the_cell_page_answers_the_box_it_sets(self, web_client, gap, said):
        """`junction-cell.md` § 6.1: the junction walk -- build the slab, see
        `collision`, set `c` on the Cell page -- is answered where `c` is set,
        with the slab build's own verdict on the box that now exists: the
        extent collides, one layer spacing more continues the crystal, and a
        wide gap is an open face.  The silent failure (plan X3): the Cell page
        committed the box and said nothing about the boundary, at the one
        moment the geometry is complete."""
        slab = self._slab(web_client, layers=6)["structure"]
        z = [p[2] for p in slab["positions"]]
        layers = detect_layers(z)              # the one layer rule
        cell = [list(row) for row in slab["metadata"]["cell"]]
        cell[2] = [0.0, 0.0, (max(z) - min(z))
                   + ((layers[1] - layers[0]) if gap is None else gap)]
        r = web_client.post("/api/structure/periodicity", json={
            "structure": slab, "op": "cell", "payload": cell})
        assert r.status_code == 200, r.get_json()
        notices = r.get_json()["notices"]
        assert [n["where"] for n in notices
                if n["where"].startswith("slab.seam_")] == [said], notices

    def test_the_cell_page_says_what_it_did_then_what_is_now_true(self, web_client):
        """The Cell page's answer comes in one order (`_shared.
        ok_structure_response`; `model/structure-periodicity.md` § 8.1): what
        the edit did (the receipt, `cell.edit`), then what is now true of the
        box (its conditions), then what the boundary does to the crystal (the seam
        verdict, `science/junction-cell.md` § 6.1), then the geometry's
        advice (`science/overview.md` § 3).  Only the box's and the
        geometry's rows are marked conditions (`web-api.md` § 1): the receipt
        and the seam verdict never are.

        The road's structure: the six-layer slab the Slab panel builds over
        its seed atom, committed whole on the Cell page with a vacuum typed
        beside the cell -- a condition (the vacuum no longer sets the box),
        the collision of a `c` left at the extent, and a slab atom landed
        closer than any bond to the seed atom.  THE SILENT FAILURE: the page
        lists a condition or a verdict before the receipt of the edit that
        caused it, or the seam verdict lands among the box's conditions."""
        slab = self._slab(web_client)["structure"]
        meta = slab["metadata"]
        r = web_client.post("/api/structure/periodicity", json={
            "structure": slab, "op": "block",
            "payload": {"cell": meta["cell"], "box_corner": None,
                        "axis_kind": meta["axis_kind"],
                        "vacuum": [0.0, 0.0, 5.0]}})
        assert r.status_code == 200, r.get_json()
        assert [n["where"] for n in r.get_json()["notices"]] == [
            "cell.edit", "cell.vacuum_ignored", "slab.seam_collision",
            "geometry.min_distance"], r.get_json()["notices"]
        assert [n.get("condition") is True
                for n in r.get_json()["notices"]] == [
            False, True, False, True], r.get_json()["notices"]

    def test_the_cell_page_says_no_seam_with_no_fcc_metal(self, web_client):
        """A box committed around no metal the slab builder makes has no
        crystal to continue: nothing is said about a seam."""
        from support.envelope import from_xyz
        mol = from_xyz("3\nm\nS 0 0 -1\nC 0 0 0\nS 0 0 1\n")
        r = web_client.post("/api/structure/periodicity", json={
            "structure": mol, "op": "cell",
            "payload": [[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]]})
        assert r.status_code == 200, r.get_json()
        assert not [n for n in r.get_json()["notices"]
                    if n["where"].startswith("slab.seam_")], r.get_json()

    def test_a_fresh_slab_reports_the_c_nobody_has_set_yet(self, web_client):
        """`junction-cell.md` § 6: the builder leaves `c` as the extent, so a
        fresh slab collides with its own image -- and is TOLD SO, on the build,
        rather than the person discovering it at the engine.

        With no padding the boundary is a collision first, and the stacking question
        cannot be asked of a box whose faces are on top of each other."""
        j = self._slab(web_client, layers=4)
        assert j["ok"] is True, "a warning, never a refusal (§ 4.1)"
        warns = [n for n in j["notices"] if n["severity"] == "warn"]
        assert warns, "a slab with an unset c must say so"
        assert "collision" in warns[0]["message"]
        assert "not padded" in warns[0]["message"]

    def test_a_slab_grown_onto_a_molecule_reports_the_box_not_just_the_metal(
            self, web_client):
        """THE JUNCTION CASE, which read green until 2026-09-21.

        The registry verdict is measured on the METAL alone and must be:
        `detect_layers` would read a molecule's atoms as extra layers and the
        "which layer does the imaged one land on" question would stop meaning
        anything.  But `c` is the extent of EVERY atom, so the metal can
        continue happily across a boundary where the molecule's own image is
        already touching.

        Measured before the fix: a 3x3x3 Au(111) slab at z=2.4 over a molecule
        spanning z=-1..1 answered `info: the crystal continues, layers 3.400 Å
        apart` -- and 3.400 Å is the molecule-to-slab standoff, not a layer
        spacing -- for a boundary with 0.00 Å of room.  The one mechanism
        § 6 relies on to make the unset `c` visible reported success.
        """
        from support.envelope import from_xyz
        body = {"structure": from_xyz(
                    "3\nm\nS 0 0 -1\nC 0 0 0\nS 0 0 1\n"),
                "element": "Au", "plane": "111", "m": 3, "n": 3,
                "layers": 3, "start_z": 2.4}
        j = web_client.post("/api/modify/slab", json=body).get_json()
        assert j["ok"] is True, "a warning, never a refusal (§ 4.1)"

        wheres = [n["where"] for n in j["notices"]]
        assert "slab.seam_box_collision" in wheres, (
            "the box collided and only the metal's verdict was reported")
        said = next(n for n in j["notices"]
                    if n["where"] == "slab.seam_box_collision")
        assert said["severity"] == "warn"
        assert "0.00" in said["message"], said["message"]

    def test_the_box_fact_is_not_repeated_when_there_is_only_metal(
            self, web_client):
        """One structure, one boundary: when every atom IS the metal the two
        atom sets are the same set, and saying it twice would be two doors
        onto one fact."""
        j = self._slab(web_client, layers=4)
        wheres = [n["where"] for n in j["notices"]]
        assert "slab.seam_box_collision" not in wheres, wheres

    def test_it_says_the_same_thing_whatever_the_layer_count(self, web_client):
        """The layer-count question belongs to the seam, and there is no seam
        until `c` is set.  A good layer count does not buy a quiet build --
        it cannot, because nothing has been decided about the box yet.

        Asked of the slab's own verdict (`about: "slab"`): the answer also
        carries the geometry's advice on the structure it built (`science/
        overview.md` § 3), and the six-layer slab here lands an atom closer
        than any bond to the seed atom it grows over -- a finding about those
        atoms, not about the boundary."""
        for layers in (4, 6):
            j = self._slab(web_client, layers=layers)
            assert [(n["severity"], n["where"]) for n in j["notices"]
                    if n["about"] == "slab"] == [
                ("warn", "slab.seam_collision")], (layers, j["notices"])

    def test_it_uses_the_one_channel_and_not_a_second_door(self, web_client):
        j = self._slab(web_client, layers=4)
        assert "notes" not in j, (
            "a private key beside `notices` is a second door onto the same "
            "fact, and nothing on the client reads it")

    def test_the_receipt_carries_the_shape_every_notice_carries(self, web_client):
        """`level` + `message` + a stable `where` + the subject it is about.

        `where` is the id, so a finding is identifiable without parsing its
        prose.  `about` decides WHERE it is shown -- and it is deliberately
        not "cell", which routes to the Cell page: a seam is fixed by changing
        the layer count or the placement, both of which are in the Slab panel.
        """
        seen = self._slab(web_client, layers=4)["notices"]
        assert {"severity", "message", "where", "about"} <= set(seen[0])
        assert seen[0]["where"] == "slab.seam_collision"
        assert seen[0]["about"] != "cell"

    def test_the_periodicity_receipts_are_not_trampled(self, web_client):
        """The merge, not an assignment.

        `ok_structure_response` computes the cell's own conditions and
        prepends the caller's receipts.  Handing it a list must not cost the
        gate its findings, which is the failure that helper exists to make
        impossible.
        """
        from support.envelope import from_xyz
        body = {"structure": from_xyz("1\nx\nAu 0 0 0\n"), "element": "Au",
                "plane": "111", "m": 2, "n": 2, "layers": 4, "start_z": 0.0}
        got = web_client.post("/api/modify/slab", json=body).get_json()["notices"]
        assert got[0]["about"] == "slab", "receipts come first (model/structure-periodicity.md § 8.1)"
        assert all("where" in n for n in got)
