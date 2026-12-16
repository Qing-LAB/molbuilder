"""A *Refine Raman* stage, before any engine runs (`engines/vibration.md`
§ 5.12): what prep records and says of it, the job it is, the notes its
description draws, that it is no displacement sweep's stage, that a launch
again of its run that planned nothing plans again, and the table the
Spectra page serves while it has not run -- each on the road's CO2 (or
the carried one) described as a SIESTA vibration with Raman on, a stage
added through Task setup's Save as the page adds one.  What its run does --
the force constants taken over, its own optical calls planned from them,
the table across the stages -- is the end-to-end's
(`tests/test_refine_raman_e2e.py`).
"""
from __future__ import annotations

import pytest


def _co2_with(tmp_path, monkeypatch, *stages):
    """The road's CO2 as a SIESTA vibration with Raman on, each of
    ``stages`` -- ``(name, its overrides)`` -- added after `freq` through
    Task setup's Save (`support.road.ladder_edited`)."""
    from molbuilder.calculation import open as open_calculation
    from molbuilder.engine_table import config_class
    from molbuilder.template import with_values_set
    from support.road import CO2, described, ladder_edited, road_tree
    bundle = described(road_tree(tmp_path, monkeypatch, CO2), name="CO2",
                       calculation="vibration")
    calc = open_calculation(bundle)
    calc.template.path.write_text(with_values_set(
        calc.template_text, config_class("siesta"), calculation="vibration",
        values={"compute_raman": True}, source="person"))
    if stages:
        assert ladder_edited({"added": [{"name": n, "overrides": o}
                                        for n, o in stages]}, bundle)
    return bundle


def test_a_refine_raman_stage_is_prepared_to_take_the_first_stages_force_constants_over(
        tmp_path, monkeypatch):
    """§ 5.12, items 2 and 3; the developer table's first rows: prep records
    on the stage's job the phases it takes over -- the relaxation and the
    force constants -- and that it continues from `freq`; its count says
    both taken over, the force constants' SCFs counted only as a launch
    `--cold` would run them; and beside its force-constant call's run script
    it writes that call's step alone (the plan script), which a launch taking
    the call over runs.  THE SILENT FAILURE: a refinement prepared as a
    displacement sweep's stage -- its force constants computed again, every
    hour of them."""
    from molbuilder.calculation import open as open_calculation
    from support.road import group_words, jobset
    bundle = _co2_with(tmp_path, monkeypatch,
                       ("refine", {"raman_refine": True}))
    r = jobset("prep", "task", *group_words(bundle, "refine"),
               "--bundle", bundle, "--target", "this")
    assert r.exit_code == 0, r.output
    job = open_calculation(bundle).job("refine")
    assert (job.continues_from, job.carried) == ("freq", ["relax", "fc"])
    line = next(ln for ln in r.output.splitlines() if "the run:" in ln)
    assert "would take over relax from `freq`" in line, line
    assert "would take over fc from `freq` (with --cold, 13 SCFs (1 + 6 × 2 free atoms)" in line, line
    home = open_calculation(bundle).home("refine")
    assert (home.dir / "fc" / home.names.name(".plan.sh")).is_file()


def test_a_refinement_launched_again_before_it_planned_plans_again(
        tmp_path, monkeypatch):
    """`runs-of-points.md` § 1.2; § 5.12, item 2: a Refine Raman stage's run
    that took the force constants over and planned nothing -- its job
    stopped before its planning ran, or that planning failed -- is
    continued by a launch again, which takes the force constants over from
    it and plans this stage's optical calls again from the plan script.
    The road's CO2
    with a refinement, both prepared; `freq` launched, its relaxation and
    force constants then done (the done door answering so); `refine`
    launched once, its run standing as launch wrote it; its next launch is
    planned, not sent.  THE SILENT FAILURE: the launch again runs the
    finish alone -- a result that says no optical calculation ran, the run
    read finished."""
    from conftest import write_machine_record
    from support.road import SHELL_CARRIED, group_words, jobset
    from molbuilder import calculation as _calc
    from molbuilder.jobset import continuation
    from molbuilder.jobset.submit import plan_launch
    for var in SHELL_CARRIED:
        monkeypatch.delenv(var, raising=False)
    write_machine_record(env_init={"activation": "false",
                                   "preamble": "true"})
    bundle = _co2_with(tmp_path, monkeypatch,
                       ("refine", {"raman_refine": True}))
    r = jobset("prep", "task", *group_words(bundle, "freq", "refine"),
               "--bundle", bundle, "--target", "this")
    assert r.exit_code == 0, r.output
    launch = ("launch", "task", "--bundle", bundle, "--mode", "direct",
              "--foreground", "--yes")
    jobset(*launch, "--stage", "freq")
    monkeypatch.setattr(continuation, "point_done",
                        lambda calc, stage, prev, folder, pt, names, st=None:
                        (pt.rel in ("relax", "fc"), None))
    first = _calc.open(bundle).home("freq").dir / "run-0"
    r = jobset(*launch, "--stage", "refine", "--from",
               str(first.relative_to(bundle)))
    home = _calc.open(bundle).home("refine")
    assert (home.dir / "run-0").is_dir(), r.output
    plan = plan_launch(_calc.open(bundle), mode="direct", told={},
                       record=False, only="refine")
    said = "; ".join(m.said() for s in plan.submissions for m in s.members)
    assert ("the force constants taken over, planning this stage's calls "
            "again") in said, said
    assert "its finish alone" not in said, said


def test_a_later_stage_with_raman_off_takes_no_force_constants_over(
        tmp_path, monkeypatch):
    """§ 5.12, item 2: a refinement refines Raman -- a stage whose Raman is
    off plans no optical call, so its switch takes nothing but the
    relaxation over, as a displacement sweep's stage."""
    from molbuilder.calculation import open as open_calculation
    from support.road import group_words, jobset
    bundle = _co2_with(tmp_path, monkeypatch,
                       ("refine", {"raman_refine": True,
                                   "compute_raman": False}))
    r = jobset("prep", "task", *group_words(bundle, "refine"),
               "--bundle", bundle, "--target", "this")
    assert r.exit_code == 0, r.output
    assert open_calculation(bundle).job("refine").carried == ["relax"]


def test_each_refinement_is_a_job_of_its_own(tmp_path, monkeypatch):
    """§ 5.12, item 2; `job-request.md` § 3.3: the default grouping puts a
    Refine Raman stage in no group above it, so a first stage and two
    refinements are grouped 1, 2, 3 -- each launched, read and stopped
    alone -- where two displacement-sweep stages share one job (1, 2, 2),
    and a sweep's stage after a refinement joins it not either; the reason
    the stage table shows says so."""
    from molbuilder.calculation import open as open_calculation
    from molbuilder.jobset.group import default_groups, why_not_join
    refined = open_calculation(_co2_with(
        tmp_path / "a", monkeypatch, ("refine", {"raman_refine": True}),
        ("finer", {"raman_refine": True})))
    swept = open_calculation(_co2_with(
        tmp_path / "b", monkeypatch, ("half", {"fc_displacement": 0.02}),
        ("quarter", {"fc_displacement": 0.01})))
    assert default_groups(refined.task, None,
                          refined.template_text) == (1, 2, 3)
    assert default_groups(swept.task, None, swept.template_text) == (1, 2, 2)
    why = why_not_join(refined.task, None, "finer", ["refine"],
                       refined.template_text)
    assert why and "a job of its own" in why, why
    after = open_calculation(_co2_with(
        tmp_path / "c", monkeypatch, ("refine", {"raman_refine": True}),
        ("half", {"fc_displacement": 0.02})))
    assert default_groups(after.task, None, after.template_text) == (1, 2, 3)
    why = why_not_join(after.task, None, "half", ["refine"],
                       after.template_text)
    assert why and why.startswith("`refine`, in the group above,") \
        and "give `half` a new group" in why, why


@pytest.mark.parametrize("stages,said", [
    ((("refine", {"raman_refine": True, "mesh_cutoff": 450.0}),),
     ("`refine` takes `freq`'s force constants over",
      "its Raman is not its own model's")),
    ((("refine", {"raman_refine": True, "kgrid": [2, 2, 2]}),),
     ("`refine` takes `freq`'s force constants over",
      "its Raman is not its own model's")),
    ((("refine", {"raman_refine": True,
                  "optical_direction": [1.0, 0.0, 0.0]}),),
     ("refines the Raman for another light",)),
    ((("refine", {"raman_refine": True, "optical_energy_max": 25.0}),), ()),
], ids=["another-model", "other-k-points", "another-light",
        "what-it-may-change"])
def test_a_refinements_description_notes_what_it_states_otherwise(
        tmp_path, monkeypatch, stages, said):
    """§ 5.12, item 3: the description's check notes a level-of-theory
    or k-point setting, or a light's direction, a refinement states
    otherwise than the first stage -- the modes it takes over were not
    computed at it -- and stops nothing; one that changes only what its
    optical calls read (its cutoff) draws no such note."""
    from molbuilder.calculation import open as open_calculation
    from molbuilder.validation.task import preflight
    calc = open_calculation(_co2_with(tmp_path, monkeypatch, *stages))
    notes = [i.message for i in preflight(calc.task,
                                          template_text=calc.template_text)
             if "force constants over" in i.message]
    assert all(i.severity != "error" for i in preflight(
        calc.task, template_text=calc.template_text)
        if "force constants over" in i.message)
    assert bool(notes) == bool(said), notes
    for words in said:
        assert any(words in n for n in notes), notes


def test_the_switch_on_a_first_stage_is_said_to_take_nothing_over(
        tmp_path, monkeypatch):
    """§ 5.12, item 3: on the first stage there is nothing before it to take
    over -- said, and the stage computes its own force constants."""
    from molbuilder.calculation import open as open_calculation
    from molbuilder.engine_table import config_class
    from molbuilder.template import with_values_set
    from molbuilder.validation.task import preflight
    calc = open_calculation(_co2_with(tmp_path, monkeypatch))
    calc.template.path.write_text(with_values_set(
        calc.template_text, config_class("siesta"), calculation="vibration",
        values={"raman_refine": True}, source="person"))
    calc = open_calculation(calc.base)
    notes = [i.message for i in preflight(calc.task,
                                          template_text=calc.template_text)]
    assert any("`freq` is the first stage: there is nothing before it to "
               "take over" in n for n in notes), notes


def test_a_refinement_is_no_displacement_sweeps_stage(tmp_path, monkeypatch):
    """§ 5.9, § 5.12: the sweep compares stages that compute their own force
    constants; a refinement takes the first stage's over, so a calculation
    of a first stage and a refinement has one force-constant stage and no
    sweep."""
    from molbuilder.calculation import open as open_calculation
    from molbuilder.spectra.displacement_sweep import (sweep_stages,
                                                       why_no_sweep)
    calc = open_calculation(_co2_with(tmp_path, monkeypatch,
                                      ("refine", {"raman_refine": True})))
    assert sweep_stages(calc) == ["freq"]
    assert "1 force-constant stage(s) (freq)" in why_no_sweep(calc)


def test_the_first_stages_result_is_served_the_table_saying_the_refinement_not_run_yet(
        isolated_projects_root, web_client, tmp_path):
    """§ 5.12, item 5; `web/spectra.md` § 3.3: the carried CO2 with a Refine
    Raman stage added through Task setup's Save, not prepared -- the load
    door, asked for the first stage's result at a laser, serves the table
    beside its view: the refinement among the stages not shown yet, in the
    sweep's words, its state said once (`displacement_sweep.row_words`,
    § 5.9), and the Methods paragraph stating the cut the marks follow, the
    table's, each stage's width served in the view's words.  A script
    reads the same table naming the result file
    (`postprocess.raman_stages`, any file in the calculation), and its
    export of that run says where the table is.  THE SILENT FAILURE: a
    stage not prepared said in the words of one waiting only to launch."""
    from support.real_runs import carried
    from support.road import ladder_edited
    bundle = carried(isolated_projects_root, "CO2")
    assert ladder_edited({"added": [{"name": "refine", "overrides": {
        "raman_refine": True}}]}, bundle)
    path = bundle / "01_freq" / "run-0" / "CO2.spectra.json"
    body = web_client.post("/api/spectra/load", json={
        "path": str(path), "raman": {"laser_nm": 633.0}}).get_json()
    assert body["ok"], body
    table = body["results"]["raman_stages"]
    waiting = {p["stage"]: p for p in table["pending"]}
    assert waiting["refine"]["state"] == "described", waiting
    assert waiting["refine"].get("words") == (
        "described: " + waiting["refine"]["detail"]), waiting
    assert table["cut"]["words"] in body["results"]["methods_text"]
    # ...EACH STAGE'S WIDTH IN THE VIEW'S WORDS, which the note under the
    # table names (a refinement may set its own resolution).
    shown = next(s for s in table["stages"] if s["stage"] == "freq")
    view = body["results"]["raman"]
    assert (shown["broaden_words"], shown["run_broaden_words"]) == (
        view["broaden_words"], view["run_broaden_words"]), shown
    from molbuilder.postprocess import export, raman_stages
    read = raman_stages(path, laser_nm=633.0).to_wire()
    assert ([p["stage"] for p in read["pending"]], read["cut"]["words"]) == (
        ["refine"], table["cut"]["words"]), read
    written = export(path, tmp_path / "export")
    assert any("freq's, refined by refine -- is postprocess.raman_stages "
               "over the calculation" in w for w in written.said), \
        written.said
