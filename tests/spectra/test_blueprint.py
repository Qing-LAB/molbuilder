"""Spectra blueprint tests: the page, and what `POST /api/spectra/load` and
`POST /api/spectra/frameset` refuse before they read any result.

What the load door serves of a result is asked of a result a run wrote, in
`tests/test_spectrum_results_e2e.py` -- and here of a run molbuilder
carries, the PySCF methanol example (`data/examples/vibration-frames-run`,
`engines/vibration-frames.md` § 6.1): infrared and Raman for every mode.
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
            "for the inspect-structure card"
        )


class TestLoadEndpoint:

    @pytest.mark.parametrize("ask, refused", [
        ({}, "asked every time"),
        ({"temperature_k": -5}, "temperature"),
        ({"temperature_k": "warm"}, "temperature"),
        ({"temperature_k": 300, "nodes": 9}, "3, 5 or 7"),
        ({"quanta": 1, "temprature_k": 300},
         "did you mean 'temperature_k'"),
        ({"quanta": 1}, "no file or folder at"),
        ({"mean_quanta": 0.5}, "no file or folder at"),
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
        quanta -- goes on to the result the page shows (here none at
        all).  The silent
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
        ({"temperature_k": "warm"},
         "box is a number of kelvin, 0 or more; got 'warm'"),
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


def test_the_load_door_serves_the_classes_at_the_share_asked(
        web_client, isolated_projects_root, monkeypatch):
    """`engines/vibration.md` § 6.6, *The share is the person's to judge*
    (the user, 2026-11-30: "When reading results (Recommended)");
    `web/web-api.md`, the load route's ``activity_share``.  The carried
    methanol run, its infrared's weakest band -- mode 4's -- 6.4e-3 of the
    strongest and its Raman's weakest -- mode 2's -- 7.1e-3: asked at a
    hundredth, every mode's verdict in each channel is its strength against a
    hundredth of that channel's strongest, and its class the rule's of the
    two (both active, infrared only, Raman only, neither) -- those two bands
    alone inactive, each in its own channel; the share said back; the file
    on disk the same bytes, and asked with no share the stored verdicts, a
    ten-thousandth's; a share not between 0 and 1 a 400, ``kind`` ``ask``,
    in the reader's words, the box named by its label on the page as
    served.  THE SILENT FAILURES: a share asked
    and the verdicts served at the default; a class not the two channels'
    verdicts; the file rewritten at the share a page asked; a share of 1
    taken, every band inactive."""
    from support.pages import label_of, spectra_served
    from support.real_runs import carried
    calc = carried(isolated_projects_root, "methanol")
    result = calc / "01_freq" / "run-0" / "methanol.spectra.json"
    before = result.read_bytes()
    strict = spectra_served(web_client, monkeypatch, result,
                            activity_share=1e-2)
    ir = [m["ir_intensity_km_mol"] for m in strict["modes"]]
    raman = [m["raman_activity_a4_amu"] for m in strict["modes"]]
    ir_active = [v > 1e-2 * max(ir) for v in ir]
    raman_active = [v > 1e-2 * max(raman) for v in raman]
    assert [m["ir_active"] for m in strict["modes"]] == ir_active
    assert [m["raman_active"] for m in strict["modes"]] == raman_active
    # THE CLASS, the rule's of the two verdicts (§ 6.6).
    rule = {(True, True): "both", (True, False): "ir-only",
            (False, True): "raman-only", (False, False): "silent"}
    assert ([m["activity_class"] for m in strict["modes"]],
            strict.get("activity_share")) == (
        [rule[pair] for pair in zip(ir_active, raman_active)], 1e-2)
    assert (min(ir) / max(ir), min(raman) / max(raman)) == pytest.approx(
        (6.4e-3, 7.1e-3), rel=1e-2)
    assert ({k + 1 for k, a in enumerate(ir_active) if not a},
            {k + 1 for k, a in enumerate(raman_active) if not a}) == ({4}, {2})
    assert result.read_bytes() == before
    stored = spectra_served(web_client, monkeypatch, result)
    assert ([m["ir_active"] for m in stored["modes"]],
            [m["raman_active"] for m in stored["modes"]],
            stored.get("activity_share")) == (
        [True] * len(ir), [True] * len(raman), 1e-4)
    r = web_client.post("/api/spectra/load",
                        json={"path": str(result), "activity_share": 1})
    share_box = label_of(web_client.get("/partials/spectra-inspector")
                         .get_data(as_text=True), "activity-share")
    assert (r.status_code, r.get_json().get("kind"), r.get_json()["error"]) == (
        400, "ask", f"the {share_box} box is a share of the strongest real "
        f"mode's strength, between 0 and 1 -- a ten-thousandth by default "
        f"-- not 1"), r.get_json()


def test_a_scripts_infrared_view_marks_each_mode_at_the_share_asked(
        isolated_projects_root):
    """`engines/vibration.md` § 5.10 ②, § 6.6; `engines/vibration-
    postprocessing.md` § 3: a script's infrared view (`postprocess.
    infrared_view`) marks each mode at the share it is asked, and states it.
    The carried methanol, free, its infrared the stored dipole change's
    orientation average (with Raman on, the finite difference the Raman
    loop takes, `engines/vibration.md` § 4.6): its weakest band, mode 4's,
    6.4e-3 of the
    strongest -- active at the default, inactive at a hundredth, every
    other band active at both, the cut naming the share.  THE SILENT
    FAILURE: a share a script asks and the marks taken at the default, or
    a cut that does not say the share it was drawn at."""
    from molbuilder.postprocess import infrared_view
    from support.real_runs import carried
    run = carried(isolated_projects_root, "methanol") / "01_freq" / "run-0"
    for share, inactive in ((None, set()), (1e-2, {4})):
        view = infrared_view(run, activity_share=share)
        assert ({m.index_1based: getattr(m, "ir_active", None)
                 for m in view.modes},
                (getattr(view, "cut", None) or {}).get("share")) == (
            {m.index_1based: m.index_1based not in inactive
             for m in view.modes}, share or 1e-4), view


#: THE MARKS AND THE CLASS A MODE IS SERVED WITH, a row each, on the carried
#: CO2 (its carbon held): what the load is asked, and the class each mode's
#: two shown marks make by the rule (`engines/vibration.md` § 6.6: both,
#: ir-only, raman-only, silent, or partial where a mark is none) -- the
#: infrared view's marks on every load (its charges', § 3.2), the Raman's
#: only once a laser is applied (§ 3.3): before, no Raman mark, every class
#: partial; at 633 nm, the antisymmetric stretch IR-active alone and the
#: symmetric one Raman-active alone, the bends dark to both.
_MARKS_SHOWN = {
    "no laser applied": ({}, ["partial"] * 4),
    "a laser applied": ({"raman": {"laser_nm": 633.0}},
                        ["silent", "silent", "ir-only", "raman-only"]),
}


@pytest.mark.parametrize("row", list(_MARKS_SHOWN))
def test_each_modes_class_follows_the_marks_shown(
        row, web_client, isolated_projects_root, monkeypatch):
    """`web/spectra.md` § 2.1, § 3 (the user, 2026-12-02: "Server decides"):
    the load serves each mode's ``ir_active`` and ``raman_active`` as the
    marks the page shows -- a view's where one is shown -- and its
    ``activity_class`` the class those two make, which the rug draws.  THE
    SILENT FAILURE: the rug's colours the stored classes' -- every SIESTA
    tick *never computed* -- while the cells beside them mark modes active.
    """
    from support.pages import spectra_served
    from support.real_runs import carried
    ask, classes = _MARKS_SHOWN[row]
    result = carried(isolated_projects_root, "CO2") / "01_freq" / "run-0" \
        / "CO2.spectra.json"
    served = spectra_served(web_client, monkeypatch, result, **ask)
    ir = {m["index_1based"]: m["ir_active"]
          for m in served["infrared"]["modes"]}
    raman = ({m["index_1based"]: m["raman_active"]
              for m in served["raman"]["modes"]} if "raman" in served else {})
    assert [(m["ir_active"], m["raman_active"]) for m in served["modes"]] == [
        (ir[m["index_1based"]], raman.get(m["index_1based"]))
        for m in served["modes"]]
    assert [m["activity_class"] for m in served["modes"]] == classes


def test_a_result_finished_by_hand_says_each_call_as_its_run_answers_it(
        web_client, isolated_projects_root, monkeypatch):
    """`engines/vibration.md` § 5.5, step 3: a result finished by hand
    beside the force-constant call's deck is its run's -- the Spectra
    page's load and a script's Raman view each say a side with no spectrum
    by the call's state as the run answers it (`runstatus.run_reading`),
    the run's state with it: the carried CO2, its result and its optical
    calls written into its `fc` folder, one optical call short of its
    spectrum -- its file gone from its folder, its frame holding none.

    THE SILENT FAILURE: a result outside the run's root read as one of no
    run -- its sides with no spectrum *not ended*, a call the run ended
    named as still to come, and the run's state the `fc` call's own."""
    import shutil
    from molbuilder.postprocess import raman_view
    from molbuilder.spectra import optical_data
    from support.pages import spectra_answered
    from support.real_runs import carried
    run = carried(isolated_projects_root, "CO2") / "01_freq" / "run-0"
    fc = run / "fc"
    for name in ("CO2.spectra.json", "CO2.spectra.nc"):
        shutil.copy(run / name, fc / name)
    (run / "optical" / "f003" / "CO2.EPSIMG").unlink()
    written = optical_data.read_optical_data(run / "CO2.optical.nc")
    frames = [{**f, "eps2": None} if f["call"] == "optical/f003" else f
              for f in written["frames"]]
    optical_data.write_optical_data({
        **written, "frames": frames, "engine": json.loads(
            (run / "CO2.spectra.json").read_text())["engine"]},
        fc / "CO2.optical.nc")
    mode = next(f["mode"] for f in frames if f["call"] == "optical/f003")
    result = fc / "CO2.spectra.json"

    page = spectra_answered(web_client, monkeypatch, result,
                            raman={"laser_nm": 633.0})
    script = raman_view(result, laser_nm=633.0).to_wire()

    for view in (page["results"]["raman"], script):
        assert {m["index_1based"]: m["state"] for m in view["modes"]
                if m["state"] != "finished"} == {mode: "not done"}, view
    # THE RUN'S STATE, not the `fc` call's: one call short, it ended failed.
    assert page["run"]["state"] == "failed", page["run"]


def test_a_frame_set_of_a_result_finished_by_hand_is_written_said_so(
        web_client, isolated_projects_root, monkeypatch):
    """`engines/vibration-frames.md` § 1, *What a set says of its
    provenance*; `engines/vibration.md` § 5.5, step 3: *Write frame set…*
    on a result finished by hand beside the force-constant call's deck --
    the run's finish never ended, its root holding no result -- reads the
    result the page shows, through its file, in its run: the set written,
    naming no vibration run, and said so with the way that holds there --
    the stage launched again warm, its finish writing the run's result --
    never *read the run's folder*, which reads none.  The carried CO2, its
    result moved into its `fc` folder.  THE SILENT FAILURE: the result the
    page shows refused, its run's folder read in its place and found
    holding none."""
    from pathlib import Path
    from conftest import point_the_one_door_at
    from molbuilder.projects import find_projects_root
    from support.real_runs import carried
    run = carried(isolated_projects_root, "CO2") / "01_freq" / "run-0"
    for name in ("CO2.spectra.json", "CO2.spectra.nc"):
        (run / name).rename(run / "fc" / name)
    result = run / "fc" / "CO2.spectra.json"
    point_the_one_door_at(find_projects_root(result).parent,
                          monkeypatch.setenv)
    out = isolated_projects_root / "P" / "frames.xyz"
    r = web_client.post("/api/spectra/frameset", json={
        "path": str(result), "mode": 1, "nodes": 3, "temperature_k": 300.0,
        "out": str(out)})
    got = r.get_json()
    assert r.status_code == 200, got
    assert Path(got["written"]).is_file(), got
    assert (
        "this frame set names no vibration run and carries no record of "
        "its relaxation, so a transport calculation, which takes its "
        "settings from that relaxation, cannot cite the set: its result "
        "was finished by hand in fc/, which the run's folder does not "
        "read. To write one it can cite, launch the stage again warm (its "
        "finish writes the run's result) and write the set from the run's "
        "folder.") in got["said"], got["said"]


def test_the_line_under_the_mode_box_is_served(
        web_client, isolated_projects_root, monkeypatch):
    """`web/spectra.md` § 4.2 (the user, 2026-12-02: "Server decides"): the
    load serves each mode's ``swing`` -- how far the atom that moves most
    goes per unit of each pairing's amplitude, and that atom's nearest
    neighbour -- and the element shares and the held atoms as the result
    reads them; the bonds no page reads it no longer serves.  On the carried
    methanol's C–O stretch, drawn at its zero-point amplitude: nothing
    moves further than 0.033 Å, against a methyl hydrogen's C–H bond of
    1.109 Å; 42 % C, 36 % O, 22 % H; no atom held -- and on the carried
    CO2 its held carbon, the third atom.  THE SILENT FAILURE: the page
    working out a move or a neighbour the server never stated, or the run
    summary counting held atoms the reader did not read."""
    from support.pages import spectra_served
    from support.real_runs import carried
    result = carried(isolated_projects_root, "methanol") / "01_freq" \
        / "run-0" / "methanol.spectra.json"
    served = spectra_served(web_client, monkeypatch, result)
    stretch = served["modes"][2]
    swing = stretch.get("swing")
    assert swing is not None, "the load serves no swing for the mode"
    assert round(stretch["zero_point_amplitude_amu12_ang"]
                 * swing["largest_move_per_q"], 3) == 0.033, swing
    assert (round(swing["nearest_neighbour_ang"], 3),
            swing["nearest_word"]) == (1.109, "bond"), swing
    assert {e: round(100 * f) for e, f in
            stretch["motion_share_by_element"].items()} == {
        "C": 42, "O": 36, "H": 22}
    assert served["frozen_atom_idxs"] == []
    assert "bonds" not in served and "bond_stretches" not in stretch
    # THE HELD ATOMS OF A RESULT THAT HOLDS ONE: the carried CO2's carbon,
    # the third atom (O, O, C).
    co2 = carried(isolated_projects_root, "CO2") / "01_freq" / "run-0" \
        / "CO2.spectra.json"
    served = spectra_served(web_client, monkeypatch, co2)
    assert (served["frozen_atom_idxs"], served.get("held_said")) == (
        [2], "1 frozen_atoms")
    plain = spectra_served(web_client, monkeypatch, result)
    assert ("held_said", None) in plain.items(), "no share said for none held"
    # ...AND HELD BY THE SPECTRUM'S OWN LABEL (`engines/vibration.md`
    # § 2.3a): the carbon relabelled through the structure's doors.
    import json
    from molbuilder.structure import (FROZEN_FOR_SPECTRUM_LABEL,
                                      FROZEN_LABEL, Structure)
    d = json.loads(co2.read_text())
    s = Structure.from_dict(d["structure"])
    s.set_label(FROZEN_LABEL, [])
    s.set_label(FROZEN_FOR_SPECTRUM_LABEL, [2])
    co2.write_text(json.dumps({**d, "structure": s.to_dict(view=False)}))
    served = spectra_served(web_client, monkeypatch, co2)
    assert (served["frozen_atom_idxs"], served.get("held_said")) == (
        [2], "1 frozen_for_spectrum")


def test_a_light_direction_and_a_partition_are_named_one_way(
        web_client, isolated_projects_root, monkeypatch):
    """`web/spectra.md` § 3.2, *A view is named one way everywhere*: the
    infrared view serves its direction's words -- an axis by its name, a
    vector by its normalised components to three decimals -- and its
    partition's, SIESTA's table's word, which every note, the summary and
    the CSV read.  On the carried CO2 along (1, 1, 0): (0.707, 0.707, 0),
    Voronoi.  THE SILENT FAILURE: the page and the Methods paragraph naming
    one direction two ways."""
    from support.pages import spectra_served
    from support.real_runs import carried
    result = carried(isolated_projects_root, "CO2") / "01_freq" / "run-0" \
        / "CO2.spectra.json"
    along_z = spectra_served(web_client, monkeypatch, result)["infrared"]
    vector = spectra_served(web_client, monkeypatch, result, infrared={
        "direction": [1, 1, 0], "partition": "voronoi"})["infrared"]
    assert (along_z.get("direction_words"),
            along_z.get("partition_words")) == ("z", "Hirshfeld")
    assert (vector.get("direction_words"),
            vector.get("partition_words")) == ("(0.707, 0.707, 0)",
                                               "Voronoi")


#: THE RUN SUMMARY'S ROUTE WORDS AND THE RAMAN'S TWO FACTS, a row for each
#: carried run (`web/spectra.md` § 9b.3, the run summary's rows; § 3.2's
#: table, *from the run's charges*): the infrared's route words, the
#: Raman's, whether the Raman is SIESTA's optical calls', and whether a
#: Raman asked computed none.  The methanol is PySCF's, its strengths by
#: finite differences of ±0.005 Å (`raman_fd_step_ang`); the CO2 SIESTA's,
#: its infrared its charges' and its Raman its optical calls'.
_ROUTE_WORDS = {
    "methanol": ("computed — finite-difference dipoles",
                 "computed — finite-difference polarizabilities (±0.005 Å)",
                 False, False),
    "CO2": ("from the run's charges",
            "SIESTA's optical calculation at ±δQ along each mode computed",
            True, False),
}


@pytest.mark.parametrize("name", list(_ROUTE_WORDS))
def test_the_run_summarys_route_words_are_served(
        name, web_client, isolated_projects_root, monkeypatch):
    """`web/spectra.md` § 9b.3; `architecture.md` § 3, the browser holds no
    copy (the person, 2026-12-16: the same wording): the load door
    serves how each strength was obtained in the run summary's words, from
    the route wording's one home (`spectra.methods`), and the two facts the
    page's switches read -- the Raman SIESTA's optical calls', a Raman
    asked and none computed -- so the page compares no route word.  THE
    SILENT FAILURE: the summary's words for a route drifting from the
    Methods paragraph's, or a route the page does not spell met as a word
    it shows as typed."""
    from support.pages import spectra_served
    from support.real_runs import carried
    result = carried(isolated_projects_root, name) / "01_freq" / "run-0" \
        / f"{name}.spectra.json"
    served = spectra_served(web_client, monkeypatch, result)
    assert (served.get("ir_route_words"), served.get("raman_route_words"),
            served.get("raman_optical"),
            served.get("raman_none_computed")) == _ROUTE_WORDS[name]


def test_the_bar_offers_the_infrared_views_own_choices(web_client):
    """`web/spectra.md` § 3.2 (the user, 2026-12-02: "Server decides"): the
    bar's *Light along* and *Charges* offer what the load reads -- the
    infrared view's axes and a vector, the partitions SIESTA's table holds
    by its words -- each with the view's own default selected, as the
    Results tab's partial is served.  THE SILENT FAILURE: the page's list
    of choices or its default drifting from the server's, the page
    deciding what the server reads."""
    from html.parser import HTMLParser
    from molbuilder.parse.engines.siesta_grammar import CHARGE_PARTITIONS
    from molbuilder.spectra.infrared import (DEFAULT_DIRECTION,
                                             DEFAULT_PARTITION, DIRECTIONS)

    class _Options(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.select, self.at, self.found = None, None, {}

        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            if tag == "select":
                self.select = attrs.get("id")
                self.found[self.select] = []
            elif tag == "option" and self.select:
                self.at = [attrs.get("value"), "", "selected" in attrs]
                self.found[self.select].append(self.at)

        def handle_data(self, data):
            if self.at is not None:
                self.at[1] += data.strip()

        def handle_endtag(self, tag):
            if tag == "option":
                self.at = None
            elif tag == "select":
                self.select = None

    page = _Options()
    page.feed(web_client.get("/partials/spectra-inspector")
              .get_data(as_text=True))
    assert page.found["ir-direction"] == [
        [axis, axis, axis == DEFAULT_DIRECTION] for axis in DIRECTIONS] + [
        ["vector", "a vector…", False]]
    assert page.found["ir-partition"] == [
        [p.name, p.method, p.name == DEFAULT_PARTITION]
        for p in CHARGE_PARTITIONS]


@pytest.mark.parametrize("partition, refused", [
    ("voronoi", None), ("hirsfeld", "the partition is one of")],
    ids=["a partition the dipole view takes none of", "a misspelled one"])
def test_a_dipole_results_infrared_reads_the_partition_by_its_rule(
        partition, refused, isolated_projects_root):
    """`engines/vibration-postprocessing.md` § 3, `engines/vibration.md`
    § 5.10 ②: a partition asked of a result whose infrared is the engine's
    own dipole change -- the carried methanol's -- is read by the one rule
    of a partition: one SIESTA's table holds goes unused, a misspelled one
    is refused by name.  THE SILENT FAILURE: a typo taken silently by one
    source of infrared and refused by the other."""
    from molbuilder.postprocess import infrared_view
    from support.real_runs import carried
    run = carried(isolated_projects_root, "methanol") / "01_freq" / "run-0"
    if refused is None:
        assert infrared_view(run, partition=partition).partition == ""
        return
    with pytest.raises(ValueError) as said:
        infrared_view(run, partition=partition)
    assert refused in str(said.value), said.value


@pytest.mark.parametrize("ask, refused", [
    ({"mode": 1.7}, "a mode's number is a whole number, 1 or more; got 1.7"),
    ({"mode": True},
     "a mode's number is a whole number, 1 or more; got True"),
    ({"nodes": 3.0}, "not 3.0"),
], ids=["a mode of 1.7", "a mode that is a truth value", "three frames as 3.0"])
def test_a_frame_sets_mode_or_count_that_is_no_whole_number_is_refused(
        ask, refused, web_client, isolated_projects_root, monkeypatch):
    """`web/spectra.md` § 4.3, `engines/vibration-frames.md` § 6: the write
    door hands the mode's number and the frame count to the doors as sent,
    and a number that is no whole one is refused there in their words --
    never cut to one, a set written for mode 1 when 1.7 was sent.  THE
    SILENT FAILURE: another mode's or another rule's frame set written."""
    from conftest import point_the_one_door_at
    from molbuilder.projects import find_projects_root
    from support.real_runs import carried
    result = carried(isolated_projects_root, "methanol") / "01_freq" \
        / "run-0" / "methanol.spectra.json"
    point_the_one_door_at(find_projects_root(result).parent,
                          monkeypatch.setenv)
    out = isolated_projects_root / "P" / "frames.xyz"
    body = {"path": str(result), "mode": 1, "nodes": 3,
            "temperature_k": 300.0, "out": str(out), **ask}
    r = web_client.post("/api/spectra/frameset", json=body)
    said = r.get_json()
    assert r.status_code == 400 and refused in said["error"], said
    assert not out.exists()


#: THE FRAME-SET DIALOG'S STATE THE DOORS REFUSE, a row each
#: (`web/spectra.md` § 4.3): the state as the dialog sends it, the argument
#: whose box the refusal names -- by the label the load serves the dialog,
#: which it draws (``constants.frameset_boxes``) -- and the doors' words,
#: ``{box}`` where the label stands.
_REFUSED_STATES = {
    "a temperature below zero": (
        {"temperature_k": -5}, "temperature_k",
        "the {box} box is a number of kelvin, 0 or more -- the temperature "
        "the frames sample, the junction's or a pumped mode's effective "
        "one; -5 is not one"),
    "quanta that are no whole number": (
        {"quanta": 2.5}, "quanta",
        "the {box} box is a whole number, 0 or more; 2.5 is not one"),
}


@pytest.mark.parametrize("row", list(_REFUSED_STATES))
def test_the_frame_set_dialogs_refused_state_names_its_box_by_its_label(
        row, web_client, isolated_projects_root, monkeypatch):
    """`web/spectra.md` § 4.3 and § 3.3 (*a sentence that names a box names
    it by its label on the page*): a value of the *Write frame set…*
    dialog's state the doors refuse is said in the dialog's note naming its
    box by the label the dialog shows -- served with the load, which the
    dialog draws -- at the load route, which answers the note (a 400 of the
    ask's kind), and at the write route alike, nothing written; a script and
    the command line keep the doors' own words (`engines/vibration-
    frames.md` § 6).  On the carried methanol.  THE SILENT FAILURE: the
    note naming *the number of quanta* or *the temperature* beside a box the
    page labels otherwise."""
    from conftest import point_the_one_door_at
    from molbuilder.projects import find_projects_root
    from support.real_runs import carried
    state, argument, words = _REFUSED_STATES[row]
    result = carried(isolated_projects_root, "methanol") / "01_freq" \
        / "run-0" / "methanol.spectra.json"
    point_the_one_door_at(find_projects_root(result).parent,
                          monkeypatch.setenv)
    served = web_client.post("/api/spectra/load", json={
        "path": str(result)}).get_json()["results"]["constants"]
    said = words.format(box=served.get("frameset_boxes", {}).get(argument))
    r = web_client.post("/api/spectra/load", json={
        "path": str(result), "frameset_state": state})
    assert (r.status_code, (r.get_json() or {}).get("kind"),
            (r.get_json() or {}).get("ask"),
            (r.get_json() or {}).get("error")) == (
        400, "ask", "frameset_state", said), (r.status_code, r.get_data())
    out = isolated_projects_root / "P" / "frames.xyz"
    w = web_client.post("/api/spectra/frameset", json={
        "path": str(result), "mode": 1, "nodes": 3, "out": str(out),
        **state})
    assert (w.status_code, (w.get_json() or {}).get("error")) == (
        400, said), (w.status_code, w.get_data())
    assert not out.exists()


#: WHAT THE LOAD ROUTE REFUSES OF AN ASK, a row each (`web/spectra.md`
#: § 2.1, § 6, § 7): what the page asks beside the carried methanol's
#: result, the value the refusal names -- by the key the page sent it as,
#: inside a view's ask the one its reader refused -- the box it names --
#: its id on the page as served, whose label the words name it by
#: (`None`: a choice named by its own words) -- and the door's words,
#: ``{box}`` where the label stands.  Each a 400 of the ask's own kind,
#: ``ask``.
_REFUSED_ASKS = {
    "the animation's temperature below zero": (
        {"temperature_k": -5}, "temperature_k", "anim-temperature",
        "the {box} box is a number of kelvin, 0 or more; got -5"),
    "a laser that is no positive number": (
        {"raman": {"laser_nm": -633}}, "laser_nm", "raman-laser",
        "the {box} box is the laser's wavelength in nm, a positive number -- "
        "not -633"),
    "a width that is no positive number": (
        {"raman": {"laser_nm": 633, "broaden_ev": 0}}, "broaden_ev",
        "raman-broaden",
        "the {box} box is the broadening in eV, a positive number -- not 0"),
    "a share outside the rule's": (
        {"activity_share": 1.5}, "activity_share", "activity-share",
        "the {box} box is a share of the strongest real mode's strength, "
        "between 0 and 1 -- a ten-thousandth by default -- not 1.5"),
    "a light's direction past every float": (
        {"infrared": {"direction": [0, 0, 10 ** 400]}}, "direction", None,
        "the direction is three finite numbers, not all zero -- not "
        "[0, 0, " + str(10 ** 400) + "]"),
    "a light's direction of a truth value": (
        {"infrared": {"direction": [True, 0, 0]}}, "direction", None,
        "the direction is three finite numbers, not all zero -- not "
        "[True, 0, 0]"),
    "a partition the view does not offer": (
        {"infrared": {"direction": "x", "partition": "mulliken"}},
        "partition", None,
        "the partition is one of ['hirshfeld', 'voronoi'], not 'mulliken'"),
}


@pytest.mark.parametrize("row", list(_REFUSED_ASKS))
def test_a_refused_ask_is_its_own_kind_and_names_its_box(
        row, web_client, isolated_projects_root, monkeypatch):
    """`web/spectra.md` § 2.1, § 6, § 7: what the page asks that a door
    refuses -- the animation's temperature, the Raman's laser and width,
    the share, the light's direction and the partition -- is a 400 of its
    own kind, ``ask``, in the door's words, each box named by its label on
    the page as served (as the export route names its asks,
    `model/datafiles.md` § 5a), the value refused named by the key the page
    sent it as -- the one remembered value the page puts back, the others
    kept; a direction is three numbers by the one reading of a number, one
    past every float or a truth value refused by name, never a 500.  THE
    SILENT FAILURES: a refusal naming a key no person types; a refusal that
    does not say which value it refused, so one refused value costs the
    person another they kept -- a width refused and the laser with it; a
    direction the route cannot read answered with a crash."""
    from conftest import point_the_one_door_at
    from molbuilder.projects import find_projects_root
    from support.pages import label_of
    from support.real_runs import carried
    ask, refused, box, words = _REFUSED_ASKS[row]
    result = carried(isolated_projects_root, "methanol") / "01_freq" \
        / "run-0" / "methanol.spectra.json"
    point_the_one_door_at(find_projects_root(result).parent,
                          monkeypatch.setenv)
    page = web_client.get("/partials/spectra-inspector").get_data(
        as_text=True)
    label = label_of(page, box) if box else None
    assert box is None or label, f"the page holds no labelled {box} box"
    r = web_client.post("/api/spectra/load",
                        json={"path": str(result), **ask})
    said = r.get_json() or {}
    assert (r.status_code, said.get("kind"), said.get("ask"),
            said.get("error")) == (
        400, "ask", refused, words.format(box=label)), (r.status_code,
                                                         r.get_data())


def test_a_scripts_direction_is_read_by_the_number_rule(
        isolated_projects_root):
    """`engines/vibration-postprocessing.md` § 3, `web/spectra.md` § 3.2: a
    script's light direction is three numbers, each by the one reading of a
    number (`units.finite_number`) -- one numpy value that is no list of
    three, or a list holding an integer past every float, refused by name
    in the view's words, never a bare crash.  THE SILENT FAILURE: a script
    stopped by a ``TypeError`` naming ``len()``, or an ``OverflowError``,
    for a direction it typed."""
    import numpy as np
    from molbuilder.postprocess import infrared_view
    from support.real_runs import carried
    run = carried(isolated_projects_root, "CO2") / "01_freq" / "run-0"
    for direction in (np.array(1.0), [0, 0, 10 ** 400]):
        with pytest.raises(ValueError) as refused:
            infrared_view(run, direction=direction)
        assert "the direction is three finite numbers, not all zero" in str(
            refused.value), refused.value


#: THE MODE BOX'S NEIGHBOUR ACROSS THE CELL'S BOUNDARY, by the axis's kind
#: (`web/spectra.md` § 4.2): the model hydroxyl whose O-H crosses a 10 Å
#: cell along x, its free hydrogen the atom that moves most -- along a
#: periodic or a transport axis its neighbour is the oxygen's image, the
#: O-H bond; along an isolated one the oxygen across the box, no bond.
_NEIGHBOUR_ACROSS = {
    "periodic along x": (("periodic", "isolated", "isolated"), "bond"),
    "transport along x": (("transport", "isolated", "isolated"), "bond"),
    "isolated along x": (("isolated", "isolated", "isolated"),
                         "nearest contact"),
}


@pytest.mark.parametrize("case", list(_NEIGHBOUR_ACROSS))
def test_the_mode_boxs_neighbour_is_found_across_a_repeating_box(case):
    """`web/spectra.md` § 4.2: the line under the mode box sets the move
    against the moving atom's nearest neighbour, taken by the one image
    rule (`cell.nearest_image`) along every axis the result's engine
    repeats -- the axes and the box the vibration states -- as the bond
    rule takes it: on the model hydroxyl across a 10 Å cell, a periodic or
    transport x finds the oxygen's image 0.971 Å away, a bond; an isolated
    x the oxygen across the box, 9.03 Å, a nearest contact.  THE SILENT
    FAILURE: a slab's or a junction's move set against an atom across the
    cell instead of its bond, the line saying a few percent of a contact
    where it is a large share of a bond."""
    from dataclasses import replace
    import numpy as np
    from molbuilder.web.blueprints.spectra import _swing_of
    from support.model_vibration import (ACROSS_CELL_ANG, ACROSS_POSITIONS,
                                         model_hydroxyl_across)
    kinds, word = _NEIGHBOUR_ACROSS[case]
    v = replace(model_hydroxyl_across(kinds), engine_axis_kinds=kinds,
                engine_cell_ang=np.eye(3) * ACROSS_CELL_ANG)
    o, h = (np.array(p) for p in ACROSS_POSITIONS)
    apart = abs(h[0] - o[0])
    want = ACROSS_CELL_ANG - apart if word == "bond" else apart
    swing = _swing_of(v.mode(3), {"eigenvector_display": [[1.0, 0.0, 0.0]]})
    assert (swing["nearest_neighbour_ang"], swing["nearest_word"]) == (
        pytest.approx(want, abs=1e-9), word), swing


# --------------------------------------------------------------------- #
#  The displacement sweep's page                                        #
# --------------------------------------------------------------------- #


def test_the_sweep_page_is_served_each_rows_words_as_the_record_prints_them(
        web_client, isolated_projects_root, monkeypatch):
    """`web/spectra.md` § 6, `engines/vibration.md` § 5.9 (*each such row
    says its state once*, the printed record's and the Results tab's): the
    route the sweep page asks (`GET /api/spectra/sweep`) serves each row of
    a stage without a result with its ``words`` -- the words the record's
    printed table gives that row, a stage with no run yet by its state and
    the ready door's words -- which the page shows, composing none.  On the
    carried CO2, its force-constant stage run, a second stage described
    beside it at half the displacement and the sweep summarized: the road's
    record of a stage with no run yet.  THE SILENT FAILURE: the page's
    table saying a row by a rule of its own, apart from the printed
    record's the day either changes."""
    from conftest import point_the_one_door_at
    from molbuilder.projects import find_projects_root
    from support.real_runs import carried
    from support.road import jobset, ladder_edited
    calc = carried(isolated_projects_root, "CO2")
    point_the_one_door_at(find_projects_root(calc).parent, monkeypatch.setenv)
    assert ladder_edited({"added": [{"name": "freq_half", "overrides":
                                     {"fc_displacement": 0.02}}]}, calc)
    printed = jobset("summarize", "task", "--bundle", calc)
    assert printed.exit_code == 0, printed.output
    got = web_client.get("/api/spectra/sweep", query_string={
        "path": str(calc / "CO2.fc-sweep.json")}).get_json()
    (row,) = got["record"]["pending"]
    (line,) = [ln for ln in printed.output.splitlines()
               if ln.split()[:2] == ["freq_half", "pending"]]
    assert (row.get("words"), line.split(" pending -- ", 1)[1]) == (
        f"{row['state']}: {row['detail']}",) * 2, (row, line)
