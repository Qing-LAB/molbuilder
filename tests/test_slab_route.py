"""`POST /api/modify/slab` — the slab op's door (`web/tabs.md` § 2: *"one
fcc slab, placed from absolute coordinates rather than relative to a picked
group"*).

**The door reads no selection**, and that is asserted here rather than assumed:
it places from absolute coordinates.  Sending `indices` must change nothing.
"""
from __future__ import annotations

import numpy as np
import pytest


_H2 = "2\nh2\nH 0 0 0\nH 0 0 0.74\n"


def _env(xyz):
    from support.envelope import from_xyz
    return from_xyz(xyz)


def _post(web_client, **kw):
    body = {"structure": _env(_H2), "element": "Au", "plane": "111",
            "m": 2, "n": 2, "layers": 3, "start_z": 5.0}
    body.update(kw)
    return web_client.post("/api/modify/slab", json=body)


def _coords(answer):
    """The coordinates of the structure an answer carries."""
    return np.array(answer["structure"]["positions"], dtype=float)


class TestItBuildsWhatItWasTold:

    def test_a_slab_is_appended_and_the_molecule_survives(self, web_client):
        d = _post(web_client).get_json()
        assert d["ok"] is True, d
        n = len(d["structure"]["elements"])
        assert n == 2 + 2 * 2 * 3, n
        assert d["structure"]["elements"][:2] == ["H", "H"], "the molecule was disturbed"
        assert set(d["structure"]["elements"][2:]) == {"Au"}

    def test_the_starting_layer_lands_on_start_z(self, web_client):
        z = _coords(_post(web_client, start_z=7.5).get_json())[2:, 2]
        assert abs(z.min() - 7.5) < 1e-6, z.min()

    def test_growth_direction_puts_the_slab_on_the_stated_side(self, web_client):
        up = _coords(_post(web_client, grow="+z", start_z=0.0).get_json())[2:, 2]
        down = _coords(_post(web_client, grow="-z", start_z=0.0).get_json())[2:, 2]
        assert up.max() > 0 and abs(up.min()) < 1e-6
        assert down.min() < 0 and abs(down.max()) < 1e-6

    def test_growth_and_stacking_unsaid_build_as_add_slab_does_unsaid(
            self, web_client):
        """`web-api.md`, the slab route's row: growth and stacking unsaid are
        `add_slab`'s defaults (`modify.SLAB_GROWS`, `SLAB_SEQUENCES`, the
        first of each) -- a request naming neither builds what
        `add_slab` builds unasked, the route adding no default of its own.
        A guard: the route's own defaults agreed with `add_slab`'s."""
        from molbuilder.modify import SLAB_GROWS, SLAB_SEQUENCES
        unsaid = _coords(_post(web_client).get_json())
        said = _coords(_post(web_client, grow=SLAB_GROWS[0],
                             sequence=SLAB_SEQUENCES[0]).get_json())
        np.testing.assert_allclose(unsaid, said, atol=1e-9)

    def test_dx_dy_are_absolute(self, web_client):
        """Moving `dx, dy` moves the slab by exactly that, and nothing else.

        Which point realises
        the placement is the builder's business; that the numbers translate
        it rigidly is the contract.
        """
        here = _coords(_post(web_client, dx=0.0, dy=0.0).get_json())[2:, :2]
        there = _coords(_post(web_client, dx=3.0, dy=-2.0).get_json())[2:, :2]
        assert np.allclose(there - here, [3.0, -2.0], atol=1e-6)

    def test_a_lattice_constant_override_reaches_the_builder(self, web_client):
        a = _coords(_post(web_client, lattice_constant=4.0).get_json())[2:]
        b = _coords(_post(web_client, lattice_constant=4.4).get_json())[2:]
        span = lambda p: float(p[:, 2].max() - p[:, 2].min())
        assert span(b) > span(a) * 1.05, (span(a), span(b))


class TestItReadsNoSelection:

    def test_sending_indices_changes_nothing(self, web_client):
        """Asserted as behaviour: placement is absolute, so a selection is not merely ignored by the
        client — it cannot reach the answer even if sent."""
        plain = _post(web_client).get_json()["structure"]
        with_sel = _post(web_client, indices=[0], center_indices=[0, 1]).get_json()["structure"]
        assert plain == with_sel



class TestWhatItRefuses:

    @pytest.mark.parametrize("bad", ["112", "", "0001", None])
    def test_a_plane_it_does_not_support(self, web_client, bad):
        r = _post(web_client, plane=bad)
        assert r.status_code == 400
        assert "plane" in r.get_json()["error"]

    def test_a_missing_element(self, web_client):
        assert _post(web_client, element=None).status_code == 400

    @pytest.mark.parametrize("field,value", [("m", 0), ("n", -1), ("layers", -1)])
    def test_a_count_below_its_floor(self, web_client, field, value):
        r = _post(web_client, **{field: value})
        assert r.status_code == 400 and field in r.get_json()["error"]

    def test_a_non_numeric_count(self, web_client):
        r = _post(web_client, m="two")
        assert r.status_code == 400 and "whole number" in r.get_json()["error"]

    def test_a_growth_direction_it_does_not_know(self, web_client):
        r = _post(web_client, grow="sideways")
        assert r.status_code == 400 and "grow must be" in r.get_json()["error"]

    def test_a_sequence_it_does_not_know(self, web_client):
        r = _post(web_client, sequence="ABCA")
        assert r.status_code == 400 and "sequence must be" in r.get_json()["error"]

    def test_a_lattice_constant_that_is_not_a_length(self, web_client):
        assert _post(web_client, lattice_constant=0).status_code == 400
        assert _post(web_client, lattice_constant=-4.0).status_code == 400

    def test_zero_layers_is_a_no_op_not_an_error(self, web_client):
        d = _post(web_client, layers=0).get_json()
        assert d["ok"] is True and len(d["structure"]["elements"]) == 2

