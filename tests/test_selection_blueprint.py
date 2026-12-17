"""`/api/selection/eval` — the one selection door, and what it evaluates.

**The browser sends the structure it is looking at**, in the envelope every
edit sends (`web/web-api.md` § 1): MolView holds the structure, and a filter
is answered by handing the server that structure plus the rule
(`lib/molview/model-jobs.js`, the single call site). No file is opened,
because the file on disk may not be what is on screen.

The rule operators themselves are pure and live in `molbuilder/selection.py`;
they are covered at that layer by `tests/test_atom_selection.py`. What this
file covers is the DOOR: the body it accepts, what it refuses, and the
envelope it answers with.
"""
from __future__ import annotations

import pytest

from support.envelope import envelope


def _au_bdt():
    """Two gold atoms labelled in the panel, one sulphur of the BDT residue
    -- the structure as the viewer holds it, in the envelope
    (`support.envelope`)."""
    return envelope(["Au", "Au", "S"],
                    [[0.0, 0.0, 0.0], [2.9, 0.0, 0.0], [1.45, 0.0, 2.4]],
                    regions={"L-electrode": [0, 1], "BDT": [2]},
                    residue_names=["AU", "AU", "BDT"])


class TestTheDoor:
    """What the browser sends, and what comes back."""

    def test_a_label_assigned_in_the_panel_is_found_before_it_is_saved(self, web_client):
        """The bug `71729ff9` fixed, and the reason the door takes the
        structure the viewer holds.

        Assign "L-electrode" in the panel, filter by it, and it is found —
        even though nothing has been written to disk. Reading a file here
        would answer about a structure the person is not looking at.
        """
        r = web_client.post("/api/selection/eval", json={
            "structure": _au_bdt(),
            "rule": {"op": "by_region", "name": "L-electrode"}})
        assert r.status_code == 200, r.get_json()
        j = r.get_json()
        assert j["selected_indices"] == [0, 1]
        assert j["n_atoms_total"] == 3

    def test_the_envelope_is_the_uniform_one(self, web_client):
        r = web_client.post("/api/selection/eval", json={
            "structure": _au_bdt(),
            "rule": {"op": "by_element", "elements": ["Au"]}})
        j = r.get_json()
        assert j["ok"] is True
        assert set(j) >= {"ok", "selected_indices", "count", "n_atoms_total"}
        assert j["count"] == len(j["selected_indices"]) == 2

    @pytest.mark.parametrize("rule,expected", [
        ({"op": "by_element", "elements": ["Au"]},        [0, 1]),
        ({"op": "by_region",  "name": "BDT"},            [2]),
        ({"op": "by_index_range", "expression": "1-2"},  [1, 2]),
        ({"op": "by_residue_name", "names": ["BDT"]},    [2]),
        ({"op": "not", "rule": {"op": "by_element", "elements": ["Au"]}}, [2]),
    ])
    def test_the_operators_the_panel_can_build_reach_the_evaluator(
            self, web_client, rule, expected):
        """The four row kinds the filter UI can produce, and the complement
        it wraps them in, through the door.

        Not a re-test of the operators — `tests/test_atom_selection.py` owns
        those as pure functions. This asserts the WIRING: that a rule the
        panel builds arrives intact, is evaluated against the structure the
        envelope carries — its residue column too — and its answer comes back
        as indices.
        """
        r = web_client.post("/api/selection/eval",
                            json={"structure": _au_bdt(), "rule": rule})
        assert r.status_code == 200, r.get_json()
        assert r.get_json()["selected_indices"] == expected


class TestWhatItRefuses:
    """The refusals."""

    def test_a_body_with_neither_a_structure_nor_a_rule_is_refused(self, web_client):
        r = web_client.post("/api/selection/eval", json={})
        assert r.status_code == 400
        assert r.get_json()["ok"] is False

    def test_a_rule_the_evaluator_does_not_know_is_refused(self, web_client):
        r = web_client.post("/api/selection/eval",
                            json={"structure": _au_bdt(), "rule": {"op": "by_vibes"}})
        assert r.status_code == 400
        assert r.get_json()["ok"] is False

    def test_a_region_no_atom_carries_is_refused_by_name(self, web_client):
        """`SelectionError` reaches the caller as a 400 that names the label."""
        r = web_client.post("/api/selection/eval",
                            json={"structure": _au_bdt(),
                           "rule": {"op": "by_region", "name": "nope"}})
        assert r.status_code == 400
        assert "nope" in r.get_json()["error"]

    def test_a_body_that_is_not_json_is_refused(self, web_client):
        r = web_client.post("/api/selection/eval", data="not json",
                            content_type="text/plain")
        assert r.status_code == 400
        assert "json" in r.get_json()["error"].lower()

    def test_a_top_level_array_is_refused(self, web_client):
        r = web_client.post("/api/selection/eval", json=[1, 2, 3])
        assert r.status_code == 400
        assert r.get_json()["ok"] is False
