"""Spectra blueprint tests: the page, and what `POST /api/spectra/load` and
`POST /api/spectra/frameset` refuse before they read any result.

What the load door serves of a result is asked of a result a run wrote, in
`tests/test_spectrum_results_e2e.py` -- and here of the run molbuilder
carries, the methanol example (`data/examples/vibration-frames-run`).
"""

from __future__ import annotations

import json

import pytest


# --------------------------------------------------------------------- #
#  Page route                                                           #
# --------------------------------------------------------------------- #


class TestSpectraPage:

    def test_vendor_plotly_route_serves_js(self, web_client):
        """The /vendor/plotly.min.js route serves the JS bundle the
        installed plotly package ships -- plotly is one of molbuilder's
        dependencies (`pyproject.toml`), so the browser needs no CDN."""
        r = web_client.get("/vendor/plotly.min.js")
        assert r.status_code == 200, r.status_code
        assert "application/javascript" in r.content_type
        # First few bytes of plotly.min.js are an IIFE / use-strict
        # banner.  Just confirm we got a sizeable JS payload.
        assert len(r.data) > 100_000, len(r.data)

    def test_the_spectrum_page_names_the_vendored_3Dmol(self, web_client):
        """The Inspect-structure card draws with the vendored 3Dmol
        (``/static/vendor/3Dmol-min.js``), so the page must name it.  That
        no page names an asset off molbuilder's own origin -- a CDN -- is
        `test_wheel_ships_the_front_end.py`'s, over every page served."""
        r = web_client.get("/spectrum-calculation")
        assert r.status_code == 200
        body = r.data.decode()
        assert "/static/vendor/3Dmol-min.js" in body, (
            "/spectrum-calculation should ship the vendored 3Dmol "
            "for the inspect-structure card (task #296)"
        )


class TestLoadEndpoint:

    @pytest.mark.parametrize("ask, refused", [
        ({}, "asked every time"),
        ({"temperature_k": -5}, "temperature"),
        ({"temperature_k": "warm"}, "temperature"),
        ({"temperature_k": 300, "nodes": 9}, "3, 5 or 7"),
        ({"quanta": 1, "temprature_k": 300},
         "did you mean 'temperature_k'"),
        ({"quanta": 1}, "no run of ours"),
        ({"mean_quanta": 0.5}, "no run of ours"),
    ], ids=["no state", "below zero", "not a number", "nine frames",
            "a misspelled key", "n quanta, no temperature", "mean quanta"])
    def test_a_frame_set_asked_without_its_state_or_rule_is_refused(
            self, web_client, isolated_projects_root, ask, refused):
        """`engines/vibration-frames.md` § 2, § 6: the write door asks the
        state every time -- refused in the toolkit's words (its rows,
        `test_vibration_frames.py`) and before it reads any run: no state
        named (never the record's temperature assumed), a temperature that
        is not a number of kelvin, 0 or more, another frame count than
        three, five or seven, a key the door does not take (with the one it
        is close to); a state that needs no temperature -- n quanta, mean
        quanta -- goes on to the run (here no run at all).  The silent
        failures: a set written at a state the person never stated -- a
        misspelled temperature left out -- at a rule the page does not
        offer, or a valid state refused for a temperature it does not
        need."""
        from molbuilder.projects import populate_project_skeleton
        tree = isolated_projects_root
        # The pair asked where a file may be written: a project's folder,
        # the project made as New project makes it.
        populate_project_skeleton(tree / "P", project_name="P")
        out = tree / "P" / "structure" / "frames.xyz"
        body = {"path": str(tree / "x.spectra.json"), "mode": 1,
                "nodes": 3, "out": str(out), **ask}
        r = web_client.post("/api/spectra/frameset", data=json.dumps(body),
                            content_type="application/json")
        said = r.get_json()
        assert r.status_code == 400 and refused in said["error"], said
        assert not out.exists()

    def test_a_pair_already_there_is_refused_before_the_run_is_read(
            self, web_client, isolated_projects_root):
        """`engines/vibration-frames.md` § 5: the pair's name is asked before
        anything is read -- a pair already at ``out`` is refused in the
        writer's words, its run never read (here no run at all).  The silent
        failure: a refusal naming the run when the name was the fault, its
        way out (another run) refused again for the name."""
        from molbuilder.projects import populate_project_skeleton
        from molbuilder.structure import Structure
        from molbuilder.workingcopy_structure import StructureCodec
        tree = isolated_projects_root
        populate_project_skeleton(tree / "P", project_name="P")
        out = tree / "P" / "structure" / "frames.xyz"
        # A PAIR ALREADY THERE, written by the codec as any structure is.
        StructureCodec().write(Structure.from_xyz(
            "2\nH2\nH 0 0 0\nH 0 0 0.74\n"), out)
        body = {"path": str(tree / "x.spectra.json"), "mode": 1, "nodes": 3,
                "temperature_k": 300, "out": str(out)}
        r = web_client.post("/api/spectra/frameset", data=json.dumps(body),
                            content_type="application/json")
        said = r.get_json()
        assert r.status_code == 400 and "already exist" in said["error"], \
            said

    @pytest.mark.parametrize("ask, refused", [
        ({"temperature_k": "warm"}, "temperature_k"),
        ({"frameset_state": {"temperature_k": -1}}, "temperature"),
        ({"frameset_state": {}}, "asked every time"),
        ({"frameset_state": {"temprature_k": 300}},
         "did you mean 'temperature_k'"),
    ], ids=["the animation's, not a number", "the frame set's, below zero",
            "the frame set's, no state", "a misspelled key"])
    def test_a_temperature_or_state_that_is_not_one_is_refused_by_name(
            self, web_client, ask, refused):
        """`web/spectra.md` § 4.1, § 4.3: the animation's temperature that is
        not a number of kelvin, 0 or more, and a frame set's state that names
        none, a value the table refuses (its rows,
        `test_vibration_frames.py`), or a key it does not take (with the one
        it is close to), are refused by name, before any result is read.
        The silent failure: a spread or a frame set's readout at a state
        nobody said."""
        r = web_client.post("/api/spectra/load", json={"path": "x", **ask})
        assert r.status_code == 400 and refused in r.get_json()["error"], \
            r.get_json()

    def test_no_input_400(self, web_client):
        r = web_client.post(
            "/api/spectra/load",
            data=json.dumps({}),
            content_type="application/json",
        )
        assert r.status_code == 400
        body = r.get_json()
        assert body["ok"] is False
        assert "path" in body["error"].lower(), body

    def test_missing_file_path_404(self, web_client,
                                   isolated_projects_root):
        bad = isolated_projects_root / "does_not_exist.json"
        r = web_client.post(
            "/api/spectra/load",
            data=json.dumps({"path": str(bad)}),
            content_type="application/json",
        )
        assert r.status_code == 404
        body = r.get_json()
        assert body["kind"] == "not_found"
        # ...naming it: the poller watches one path and the person picked
        # another, and the sentence is what there is to compare.
        assert str(bad) in body["error"], body


def test_a_channel_no_mode_states_has_no_band_answer(web_client,
                                                     isolated_projects_root,
                                                     monkeypatch):
    """`web/web-api.md`, the load route's ``bands``; `spectra/activity.py`:
    *Not-computed is not silent*.  The carried methanol run asked its
    infrared and not its Raman: its infrared channel answers whether it
    holds a band, in the rule's word; its Raman channel, which no mode
    states, answers nothing -- ``null`` -- so the chart's lane says *not
    computed*, never a rule's word for strengths that were never computed.
    THE SILENT FAILURE: a lane of a channel the run never asked saying *no
    real strength*, as if its modes had been computed imaginary."""
    import shutil
    from molbuilder import data_dir
    from support.pages import spectra_served
    calc = isolated_projects_root / "P" / "spectrum" / "methanol"
    shutil.copytree(data_dir() / "examples" / "vibration-frames-run"
                    / "methanol", calc)
    served = spectra_served(web_client, monkeypatch, calc / "01_freq"
                            / "run-0" / "methanol.spectra.json")
    # ...its infrared's twelve strengths spanning 2.2 decades, the weakest
    # 6.4e-3 of the strongest (`engines/vibration.md` § 6.6): no gap two
    # decades wide among them, and a band.
    assert served["bands"] == {"ir": {"holds_a_band": True,
                                      "found": "no gap"},
                               "raman": None}, served["bands"]


def test_the_load_door_serves_the_classes_at_the_share_asked(
        web_client, isolated_projects_root, monkeypatch):
    """`engines/vibration.md` § 6.6, *The share is the person's to judge*
    (the user, 2026-11-30: "When reading results (Recommended)");
    `web/web-api.md`, the load route's ``activity_share``.  The carried
    methanol run, its infrared's weakest band 6.4e-3 of the strongest: asked
    at a hundredth, every mode's infrared verdict is its strength against a
    hundredth of the strongest -- that band alone inactive -- its class still
    ``partial``, the run having computed no Raman; the share said back; the
    file on disk the same bytes, and asked with no share the stored verdicts,
    a ten-thousandth's; a share not between 0 and 1 a 400, ``kind``
    ``field``, in the reader's words.  THE SILENT FAILURE: a share asked and
    the verdicts served at the default; the file rewritten at the share a
    page asked; a share of 1 taken, every band inactive."""
    import shutil
    from molbuilder import data_dir
    from support.pages import spectra_served
    calc = isolated_projects_root / "P" / "spectrum" / "methanol"
    shutil.copytree(data_dir() / "examples" / "vibration-frames-run"
                    / "methanol", calc)
    result = calc / "01_freq" / "run-0" / "methanol.spectra.json"
    before = result.read_bytes()
    strict = spectra_served(web_client, monkeypatch, result,
                            activity_share=1e-2)
    ir = [m["ir_intensity_km_mol"] for m in strict["modes"]]
    assert [m["ir_active"] for m in strict["modes"]] == [
        v > 1e-2 * max(ir) for v in ir], strict["modes"]
    assert ({m["activity_class"] for m in strict["modes"]},
            strict.get("activity_share")) == ({"partial"}, 1e-2)
    assert min(ir) / max(ir) == pytest.approx(6.41e-3, rel=1e-2)
    assert result.read_bytes() == before
    stored = spectra_served(web_client, monkeypatch, result)
    assert ([m["ir_active"] for m in stored["modes"]],
            stored.get("activity_share")) == ([True] * len(ir), 1e-4)
    r = web_client.post("/api/spectra/load",
                        json={"path": str(result), "activity_share": 1})
    assert (r.status_code, r.get_json().get("kind"), r.get_json()["error"]) == (
        400, "field", "activity_share is a share of the strongest real "
        "mode's strength, between 0 and 1 -- a ten-thousandth by default -- "
        "not 1"), r.get_json()


def test_a_scripts_infrared_view_marks_each_mode_at_the_share_asked(
        isolated_projects_root):
    """`engines/vibration.md` § 5.10 ②, § 6.6; `engines/vibration-
    postprocessing.md` § 3: a script's infrared view (`postprocess.
    infrared_view`) marks each mode at the share it is asked, and states it.
    The carried methanol, free, its infrared the stored dipole change's
    orientation average: its weakest band, mode 4's, 6.4e-3 of the
    strongest -- active at the default, inactive at a hundredth, every
    other band active at both, the cut naming the share.  THE SILENT
    FAILURE: a share a script asks and the marks taken at the default, or
    a cut that does not say the share it was drawn at."""
    import shutil
    from molbuilder import data_dir
    from molbuilder.postprocess import infrared_view
    calc = isolated_projects_root / "P" / "spectrum" / "methanol"
    shutil.copytree(data_dir() / "examples" / "vibration-frames-run"
                    / "methanol", calc)
    run = calc / "01_freq" / "run-0"
    for share, inactive in ((None, set()), (1e-2, {4})):
        view = infrared_view(run, activity_share=share)
        assert ({m.index_1based: getattr(m, "ir_active", None)
                 for m in view.modes},
                (getattr(view, "cut", None) or {}).get("share")) == (
            {m.index_1based: m.index_1based not in inactive
             for m in view.modes}, share or 1e-4), view
