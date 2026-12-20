"""A *Refine Raman* stage on a real run (`engines/vibration.md` § 5.12): the
suite's CO2 vibration (`support.real_runs.vibration` -- Raman for its two
stretches at the tight tier's 20 eV) with a stage added through Task setup's
Save that refines the higher stretch alone at 25 eV, prepared and
launched as a person types it.  What only the engine shows: the run takes the
first stage's relaxation and force constants over and computes none of them,
plans its own optical calls from them -- its own *Raman for*, its own cutoff
-- and the calculation is read across its stages, each mode's strength from
the stage with the finest cutoff that computed it.
"""
from __future__ import annotations

import pytest

from support.real_runs import (RealRun, copy_of, makes_a_real_run, prepped,
                               road_at, stage_status, taken)

#: THE REFINEMENT'S OWN SETTINGS: the switch, *Raman for* above 1280 cm-1 --
#: of the shared run's two stretches (1250 and 1312 cm-1 at its 150 Ry), the
#: higher alone, mode 4 -- a finer optical cutoff than the first stage's
#: 20 eV, and its own Optical resolution, 0.054 eV beside the first stage's
#: default 0.027 (`engines/vibration.md` § 5.12, item 3).
REFINE = {"raman_refine": True, "raman_freq_min_cm1": 1280.0,
          "optical_energy_max": 25.0, "optical_broaden": 0.054}


@makes_a_real_run("module", "molbuilder-siesta")
def refined(real_co2_vibration, tmp_path_factory) -> RealRun:
    """The shared CO2 vibration's copy with `refine` added, prepared and
    launched, waited on, on the road the run was made on (`road_at`) -- its
    launch's words written down."""
    from support.road import ladder_edited

    def alter(copy: RealRun) -> None:
        with road_at(copy.tree.parent, tmp_path_factory):
            assert ladder_edited({"added": [{"name": "refine",
                                             "overrides": REFINE}]},
                                 copy.bundle)
            prepped(copy, "prep refine", stages=("refine",))
            taken(copy, "launch refine", "launch", "task", "--stage",
                  "refine", "--mode", "direct", "--foreground", "--yes")
    run = copy_of(real_co2_vibration, "refined", alter)
    status = stage_status(run.bundle, "refine")
    assert status.state == "finished", (status.state, status.detail)
    return run


def test_a_refinement_takes_the_force_constants_over_and_runs_its_own_optical_calls(
        refined):
    """§ 5.12, items 2 and 3: the refinement's run takes the first stage's
    relaxation and force-constant calls over from its run -- each entry's
    `taken_from` that run's call -- runs neither, and plans its own optical
    calls from the force constants -- every mode's (§ 5.12, part 0), its own
    *Raman for* (the higher stretch alone) on and the rest left out, at its
    own cutoff, each computed frame's HOMO-LUMO gap recorded; its result
    states its own selection.  Its launch says the force
    constants are taken over and planned again.  THE SILENT FAILURE: the
    first stage's selection planned again, or its cutoff -- a refinement that
    refines nothing -- or the force constants computed again."""
    from molbuilder.paths import run_folder_of
    from molbuilder.runfiles import ROLE_OPTICAL, ROLE_SPECTRA
    from molbuilder.runpoints import entry_of, index_at
    from molbuilder.runs import on_label_at
    from molbuilder.sidecars.spectra import parse_spectra_json
    from molbuilder.siesta.vibration_phases import FC, OPTICAL, RELAX, calls_of
    from molbuilder.calculation import open as open_calculation
    from molbuilder.spectra.optical_data import read_optical_data
    first = refined.attempt("freq").relative_to(refined.bundle).as_posix()
    run = refined.attempt("refine")
    index = index_at(run, open_calculation(refined.bundle).home(
        "refine").names)
    for phase in (RELAX, FC):
        origin = entry_of(index, phase)["taken_from"]
        assert run_folder_of(origin).as_posix() == first, (phase, origin)
    optical = [c for c in calls_of(index) if c.phase == OPTICAL]
    assert sorted((c.mode or 0, c.side or 0) for c in optical) == [(0, 0)] + [
        (m, side) for m in (1, 2, 3, 4) for side in (-1, 1)], optical
    data = read_optical_data(on_label_at(run, ROLE_OPTICAL))
    assert data["settings"]["keywords"]["Optical.Energy.Maximum"].startswith(
        "25"), data["settings"]["keywords"]
    assert {f["mode"] for f in data["frames"]
            if f["state"] == "finished"} == {None, 4}, data["frames"]
    assert all(f["homo_lumo_gap_ev"] and f["homo_lumo_gap_ev"][0] > 0
               for f in data["frames"] if f["state"] == "finished"), \
        data["frames"]
    result = parse_spectra_json(on_label_at(run, ROLE_SPECTRA))
    from molbuilder.spectra.results import modes_computed
    assert (result.optical["selection"]["applied"],
            modes_computed(result.optical)) == ([1, 2, 3, 4], [4]), \
        result.optical
    said = refined.said["launch refine"].output
    assert "taken over, planning this stage's calls again" in said, said


def test_a_refinement_finished_by_hand_states_what_its_own_finish_states(
        refined):
    """`engines/vibration.md` § 5.5 (the finish by hand, step 3) and § 5.12
    (a stage that took the force constants over reads its own `vibration`
    block wherever it reads the force constants -- the finish too): the
    analysis run by hand in the refinement's force-constant call's folder,
    as a person runs it -- ``mb_vibration.pyz finish <deck> <output>``, the
    job environment's own Python -- states the refinement's stage and its
    *Raman for*, as the refinement's own finish wrote them.  THE SILENT
    FAILURE (the Raman audit, 2026-12-18): read with the block of the deck
    the force constants were computed with -- the first stage's -- the
    result named stage `freq` and the first stage's Raman picks beside the
    refinement's own optical calls."""
    import subprocess
    from support.real_engine import env_bin
    from molbuilder.runfiles import ROLE_SPECTRA, VIBRATION_BUNDLE, compose
    from molbuilder.runs import on_label_at, run_of
    from molbuilder.sidecars.spectra import parse_spectra_json
    from molbuilder.siesta.vibration_phases import FC

    def finished_by_hand(copy):
        fc = run_of(copy.call("refine", FC))
        bundle = next(copy.attempt("refine").rglob(VIBRATION_BUNDLE))
        copy.said["finish"] = subprocess.run(
            [str(env_bin("molbuilder-siesta") / "python"), str(bundle),
             "finish", fc.deck.name, fc.stdout.name],
            cwd=fc.folder, capture_output=True, text=True, timeout=300)
    copy = copy_of(refined, "refined-finished-by-hand", finished_by_hand)
    said = copy.said["finish"]
    assert said.returncode == 0, said.stdout + said.stderr
    fc = run_of(copy.call("refine", FC))
    by_hand = parse_spectra_json(str(fc.folder / compose(fc.label,
                                                         ROLE_SPECTRA)))
    own = parse_spectra_json(on_label_at(copy.attempt("refine"),
                                         ROLE_SPECTRA))
    assert by_hand.config["stage"] == own.config["stage"] == "refine", (
        by_hand.config["stage"], own.config["stage"])
    assert by_hand.methods_text == own.methods_text, (by_hand.methods_text,
                                                      own.methods_text)

def test_the_calculation_is_read_across_its_stages_from_the_finest_cutoff(
        refined, tmp_path):
    """§ 5.12, item 5: each computed mode's strength from the merged stage
    with the finest cutoff that computed it -- the higher stretch
    from `refine` at 25 eV, the first stage's 20 eV beside it; the lower one
    from `freq` alone -- the refinement merged, its force constants the
    first stage's shown run's; each stage cut lower at 0.45, 0.50 and 0.55
    of its cutoff, the cuts above the molecule's gap and twice the laser's
    photon energy, so each mode it computed that the merged column marks
    Raman-active has its move, and no other.  The same answer
    a script reads (`postprocess.raman_stages`); a script's export of the
    calculation says where that table is."""
    from molbuilder.postprocess import export, raman_stages
    table = raman_stages(refined.bundle, laser_nm=633.0)
    by = {s.stage: s for s in table.stages}
    assert by["refine"].merged and by["refine"].force_constants_from == \
        refined.attempt("freq").relative_to(refined.bundle).as_posix()
    assert (by["freq"].cutoff_ev, by["refine"].cutoff_ev) == \
        pytest.approx((20.0, 25.0))
    modes = {m.index_1based: m for m in table.modes}
    for stage, picked in (("freq", (3, 4)), ("refine", (4,))):
        cuts = by[stage].cuts
        assert list(cuts.cuts_ev) == pytest.approx(
            [share * by[stage].cutoff_ev for share in (0.45, 0.50, 0.55)])
        assert cuts.gap_ev and min(cuts.cuts_ev) > cuts.gap_ev
        assert cuts.why == "" and {
            k for k, v in cuts.moves.items() if v is not None} == {
            k for k in picked if modes[k].row["raman_active"]}, (stage, cuts)
    assert (modes[4].stage, modes[4].cutoff_ev) == ("refine",
                                                    pytest.approx(25.0))
    assert [o["stage"] for o in modes[4].others] == ["freq"]
    # ...THE REFINEMENT LEFT THE LOWER ONE OUT: nothing of it beside
    # (§ 5.12, part 0).
    assert (modes[3].stage, modes[3].others) == ("freq", ())
    written = export(refined.bundle, tmp_path / "export")
    assert any("freq's, refined by refine -- is postprocess.raman_stages "
               "over the calculation" in w for w in written.said), \
        written.said


def test_the_spectra_page_serves_the_table_beside_the_result(
        refined, web_client, monkeypatch):
    """`web/spectra.md` § 3.3, *A calculation read across its stages*: the
    load door, asked for the first stage's result at a laser -- or the
    refinement's, whose force constants are that run's -- serves the table
    beside its view: each mode's row in the view's shape with its stage and
    cutoff, the merged column judged once (each share of the column's
    strongest), and each mode's Raman mark the table's, the Methods
    paragraph stating the table's cut."""
    from conftest import point_the_one_door_at
    from molbuilder.runfiles import ROLE_SPECTRA
    from molbuilder.runs import on_label_at
    point_the_one_door_at(refined.tree.parent, monkeypatch.setenv)
    path = on_label_at(refined.attempt("freq"), ROLE_SPECTRA)
    # THE ASK AS THE PAGE SENDS IT: the Raman's laser in its own block.
    body = web_client.post("/api/spectra/load", json={
        "path": str(path), "raman": {"laser_nm": 633.0}}).get_json()
    assert body["ok"], body
    table = body["results"]["raman_stages"]
    rows = {m["index_1based"]: m for m in table["modes"]}
    assert (rows[4]["stage"], rows[3]["stage"]) == ("refine", "freq")
    assert "strength_laser_a4_amu_words" in rows[4]
    strengths = {k: r["strength_laser_a4_amu"] for k, r in rows.items()
                 if r["strength_laser_a4_amu"] is not None}
    top = max(strengths.values())
    assert {k: rows[k]["relative"] for k in strengths} == pytest.approx(
        {k: v / top for k, v in strengths.items()})
    marks = {m["index_1based"]: m["raman_active"]
             for m in body["results"]["modes"]}
    assert all(marks[k] == r["raman_active"] for k, r in rows.items())
    # ...AND THE METHODS PARAGRAPH STATES THE CUT THOSE MARKS FOLLOW.
    assert table["cut"]["words"] in body["results"]["methods_text"]
    own = on_label_at(refined.attempt("refine"), ROLE_SPECTRA)
    body = web_client.post("/api/spectra/load", json={
        "path": str(own), "raman": {"laser_nm": 633.0}}).get_json()
    assert body["ok"] and body["results"].get("raman_stages"), body


def test_the_page_names_each_stages_width_where_the_stages_differ(
        refined, web_client, monkeypatch):
    """`web/spectra.md` § 3.3, *The step and the width, once or stage by
    stage*: the refinement smoothed by 0.054 eV, the first stage by its
    0.027 eV -- the load door serves each stage's width by name and no one
    width for both; the run summary's Raman line says each stage broadened
    to its own width, and the CSV's strength column names no width, each
    row's then its own.  Read by the shipped page's own readers in node
    (`support.spectra_page.readers`) on what the load route serves for the
    first stage's result at 633 nm, as a page first asks it.  THE SILENT
    FAILURE (the Raman audit, 2026-12-18): the opened run's 0.027 eV named
    over the refined mode computed at 0.054 eV -- in the summary, and in the
    CSV a script reads."""
    import json
    from conftest import point_the_one_door_at
    from molbuilder.runfiles import ROLE_SPECTRA
    from molbuilder.runs import on_label_at
    from support.node_esm import run_node
    from support.spectra_page import readers
    point_the_one_door_at(refined.tree.parent, monkeypatch.setenv)
    path = on_label_at(refined.attempt("freq"), ROLE_SPECTRA)
    body = web_client.post("/api/spectra/load", json={
        "path": str(path), "raman": {"laser_nm": 633.0}}).get_json()
    assert body["ok"], body
    results = body["results"]
    table = results["raman_stages"]
    assert table["each"]["broaden_ev"] == pytest.approx(
        {"freq": 0.027, "refine": 0.054}), table["each"]
    assert table["alike"]["broaden_ev"] is None, table["alike"]
    label, csv = run_node([], readers() + f"""
        const r = {json.dumps(results)};
        console.log(JSON.stringify([_ramanRouteLabel(r),
                                    _ramanCsvWords(r.raman, true, r)]));
    """)
    assert "; at 633 nm, each stage broadened to its own width" in label, \
        label
    assert csv.endswith("_633nm"), csv


@makes_a_real_run("module", "molbuilder-siesta")
def refine_prepared(real_co2_vibration, tmp_path_factory) -> RealRun:
    """The shared CO2 vibration's copy with `refine` added and prepared, not
    launched -- its weights file written before its launch, mode 4 put
    ahead, as a person writes it; every other mode as its own *Raman for*
    leaves it, off."""
    from support.road import ladder_edited

    def alter(copy: RealRun) -> None:
        with road_at(copy.tree.parent, tmp_path_factory):
            assert ladder_edited({"added": [{"name": "refine",
                                             "overrides": REFINE}]},
                                 copy.bundle)
            prepped(copy, "prep refine", stages=("refine",))
        stage = next(p for p in copy.bundle.iterdir()
                     if p.name.endswith("_refine"))
        (stage / "raman-order").write_text("4 2\n", encoding="utf-8")
    return copy_of(real_co2_vibration, "refine-prepared", alter)


def test_what_a_refinement_not_launched_will_run_is_its_weights_over_the_first_stages_modes(
        refine_prepared, monkeypatch):
    """`engines/vibration.md` § 5.12, part 0, the queue row; item 2: a
    Refine Raman stage prepared, not launched -- what it will run is its own
    optical calls as its launch will plan them, the equilibrium and both
    calls of every mode of the first stage's newest result, each with its
    turn by the stage's own weights file and its own *Raman for* (the
    higher stretch alone): mode 4 ahead, every mode with no line off by
    that *Raman for* -- the first stage's would put mode 3 on -- so the
    equilibrium, then mode 4's two calls, nothing else
    (`postprocess.raman_queue`); `jobset status refine` lists each with
    its weight and place; and the calculation's ladder opens.  THE SILENT
    FAILURE: weights set before the launch that nothing shows, shown on
    the first stage's calls, or read by the first stage's *Raman for*."""
    from conftest import point_the_one_door_at
    from support.road import jobset
    from molbuilder.postprocess import raman_queue
    point_the_one_door_at(refine_prepared.tree.parent, monkeypatch.setenv)
    stage = next(p for p in refine_prepared.bundle.iterdir()
                 if p.name.endswith("_refine"))
    queue = raman_queue(stage)
    assert [(q["call"], q["mode"], q["side"]) for q in queue] == [
        ("f000", None, 0)] + [(f"f{2 * m - 1 + (s < 0):03d}", m, s)
                              for m in (1, 2, 3, 4) for s in (1, -1)], queue
    assert [(q["call"], q["turn"]) for q in queue
            if q["turn"] is not None] == [("f000", 0), ("f007", 1),
                                          ("f008", 2)], queue
    said = jobset("status", "refine", "--bundle", refine_prepared.bundle)
    assert said.exit_code == 0, said.output
    assert "weight 2 (its line), #2 to run" in said.output, said.output
    assert "weight 0 (Raman for), off" in said.output, said.output
    # ...AND THE CALCULATION'S LADDER STILL OPENS (`web/results.md` § 2.4),
    # the Results tab's and Task setup's: what the stage will run is no
    # run's points, so its prepared run lists as it is.  THE FAILURE: the
    # ladder read the rows to come as the run's own, and failed whole.
    from molbuilder.calculation import open as open_calculation
    from molbuilder.jobset.runstatus import ladder_view
    ladder = ladder_view(open_calculation(refine_prepared.bundle))
    row = next(r for r in ladder["stages"] if r["name"] == "refine")
    assert "runs_unread" not in row and row["runs"], row
