"""A *Refine Raman* stage, before any engine runs (`engines/vibration-raman.md`
§ 3): what prep records and says of it, the job it is, the notes its
description draws, that it is no displacement sweep's stage, that a launch
again of its run that planned nothing plans again, the table the Spectra
page serves while it has not run, that table written by a script and read
back (`postprocess.write_raman_stages`), and each stage's weight column the page
is served and draws -- what a refinement waiting to plan will run, and
nothing for one launched cold, the
first stage's result followed while it runs, a stage that lists no mode
yet saying why -- each on the road's CO2 (or
the carried one) described as a SIESTA vibration with Raman on, a stage
added through Task setup's Save as the page adds one.  What its run does --
the force constants taken over, its own optical calls planned from them,
the table across the stages -- is the end-to-end's
(`tests/test_refine_raman_e2e.py`).
"""
from __future__ import annotations

import json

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
    """`engines/vibration-raman.md` § 4, items 2 and 3; § 5, the developer table's first rows: prep records
    on the stage's job the phases it takes over -- the relaxation and the
    force constants -- and that it continues from `freq`; its count says
    both taken over, the force constants' SCFs counted only as a launch
    `--cold` would run them; and beside its force-constant call's run script
    it writes that call's step alone (the plan script), which a launch taking
    the call over runs.  THE SILENT FAILURE: a refinement prepared as a
    displacement sweep's stage -- its force constants computed again, every
    hour of them."""
    from molbuilder.calculation import open as open_calculation
    from support.road import prep_groups
    bundle = _co2_with(tmp_path, monkeypatch,
                       ("refine", {"raman_refine": True}))
    r = prep_groups(bundle, stages=("refine",))
    job = open_calculation(bundle).job("refine")
    assert (job.continues_from, job.carried) == ("freq", ["relax", "fc"])
    line = next(ln for ln in r.output.splitlines() if "the run:" in ln)
    assert "would take over relax from `freq`" in line, line
    assert "would take over fc from `freq` (with --cold, 13 SCFs (1 + 6 × 2 free atoms)" in line, line
    home = open_calculation(bundle).home("refine")
    assert (home.dir / "fc" / home.names.name(".plan.sh")).is_file()


def test_a_refinement_launched_again_before_it_planned_plans_again(
        tmp_path, monkeypatch):
    """`runs-of-points.md` § 1.2; `engines/vibration-raman.md` § 4, item 2: a Refine Raman stage's run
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
    from support.road import SHELL_CARRIED, jobset, prep_groups
    from molbuilder import calculation as _calc
    from molbuilder.jobset import continuation
    from molbuilder.jobset.submit import plan_launch
    for var in SHELL_CARRIED:
        monkeypatch.delenv(var, raising=False)
    write_machine_record(env_init={"activation": "false",
                                   "preamble": "true"})
    bundle = _co2_with(tmp_path, monkeypatch,
                       ("refine", {"raman_refine": True}))
    r = prep_groups(bundle, stages=("freq", "refine"))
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
    assert "its end alone" not in said, said


def test_a_later_stage_with_raman_off_takes_no_force_constants_over(
        tmp_path, monkeypatch):
    """`engines/vibration-raman.md` § 4, item 2: a refinement refines Raman -- a stage whose Raman is
    off plans no optical call, so its switch takes nothing but the
    relaxation over, as a displacement sweep's stage."""
    from molbuilder.calculation import open as open_calculation
    from support.road import prep_groups
    bundle = _co2_with(tmp_path, monkeypatch,
                       ("refine", {"raman_refine": True,
                                   "compute_raman": False}))
    prep_groups(bundle, stages=("refine",))
    assert open_calculation(bundle).job("refine").carried == ["relax"]


def test_each_refinement_is_a_job_of_its_own(tmp_path, monkeypatch):
    """`engines/vibration-raman.md` § 4, item 2; `job-request.md` § 3.3: the default grouping puts a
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
    """`engines/vibration-raman.md` § 4, item 3: the description's check notes a level-of-theory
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
    """`engines/vibration-raman.md` § 4, item 3: on the first stage there is nothing before it to take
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
    """`engines/vibration.md` § 5.9, `engines/vibration-raman.md` § 4, item 5: the sweep compares stages that compute their own force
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
    """`engines/vibration-raman.md` § 4, item 5; `web/spectra.md` § 3.3: the carried CO2 with a Refine
    Raman stage added through Task setup's Save, not prepared -- the load
    door, asked for the first stage's result at a laser, serves the table
    beside its view: the refinement among the stages not shown yet, in the
    sweep's words, its state said once (`displacement_sweep.row_words`,
    `engines/vibration.md` § 5.9), and the Methods paragraph stating the cut the marks follow, the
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



def test_a_script_writes_the_table_and_reads_it_back(isolated_projects_root):
    """A script that writes the table across the stages and reads it back
    must get the table as composed at that moment, and writing it again
    must replace it -- or a script trusts a file that is not current
    (`engines/vibration-raman.md` § 3.1, item 7: *write it, then read
    it*, *Writing it again is the refresh*; part 0.2, *the table as a
    file*: the composer's answer as it is served).  The carried CO2 with a
    Refine Raman stage added through Task setup's Save, not prepared: `freq`
    merged, `refine` pending -- written at 633 nm and read back through
    `postprocess.parse`, then written again at 785 nm."""
    from molbuilder.postprocess import parse, raman_stages, write_raman_stages
    from support.real_runs import carried
    from support.road import ladder_edited
    bundle = carried(isolated_projects_root, "CO2")
    assert ladder_edited({"added": [{"name": "refine", "overrides": {
        "raman_refine": True}}]}, bundle)

    def composed(laser_nm):
        # THE COMPOSER'S ANSWER AS A FILE HOLDS IT: through JSON.
        return json.loads(json.dumps(
            raman_stages(bundle, laser_nm=laser_nm).to_wire()))

    path = write_raman_stages(bundle, laser_nm=633.0)
    got = parse(path).payload
    wire = composed(633.0)
    assert [p["stage"] for p in wire["pending"]] == ["refine"], wire
    assert {k: got.get(k) for k in wire} == wire
    assert got["label"] == "CO2", got
    # WRITTEN AGAIN, at another laser: the same file, now that table.
    assert write_raman_stages(bundle, laser_nm=785.0) == path
    got = parse(path).payload
    wire = composed(785.0)
    assert (got["laser_nm"], {k: got.get(k) for k in wire}) == (785.0, wire)

#: HOW THE REFINEMENT IS LAUNCHED, and the calls `postprocess.raman_queue`
#: then says are to come, each with its turn: from the first stage's run,
#: its force constants taken over -- the equilibrium, then mode 4's two at
#: its line's 2, every other mode off by its own *Raman for* above
#: 1280 cm-1 (the carried modes at 325, 325, 1245 and 1305 cm-1); cold,
#: computing its own -- none, its calls coming with them.
_LAUNCHED = {"warm": [("f000", 0), ("f007", 1), ("f008", 2)],
             "cold": []}


@pytest.mark.parametrize("how", sorted(_LAUNCHED))
def test_a_refinement_launched_and_not_yet_planned_shows_what_it_will_run(
        how, tmp_path, monkeypatch):
    """A refinement launched and not yet planned must list what it will run
    where it took the first stage's force constants over, and nothing where
    it was launched cold, while its run's own rows stay apart -- or `jobset
    status` and `postprocess.raman_queue` miss the calls to come while the
    job waits, or list the first stage's modes for a run whose modes are its
    own (`execution/runs-of-points.md` § 2.2, `to_come`; `engines/
    vibration-raman.md` § 4, item 2: "`--cold` takes nothing"; § 3.2, *the
    queue*).  The road's CO2 with a refinement on the stretch above
    1280 cm-1, both prepared; `freq` launched, its relaxation and force
    constants then done (its index, their files and the done door saying
    so) and the carried CO2's
    result laid in its run, where a finished run leaves it; `refine`
    launched once, from it or cold, its run standing as launch wrote it --
    nothing planned -- its `raman-order` putting mode 4 ahead.  THE SILENT
    FAILURE: the calls to come missing while the job waits in the queue, or
    put among the run's points -- rows of another shape, which the Results
    ladder's every run cannot read, the ladder then no longer opening."""
    import shutil
    from conftest import write_machine_record
    from support.road import SHELL_CARRIED, done_files, jobset, prep_groups
    from molbuilder import calculation as _calc, data_dir
    from molbuilder.jobset import continuation
    from molbuilder.jobset.runstatus import ladder_view
    from molbuilder.runpoints import index_path, read_index, write_index
    from molbuilder.runfiles import ROLE_SPECTRA, compose
    from molbuilder.task import of as task_of
    for var in SHELL_CARRIED:
        monkeypatch.delenv(var, raising=False)
    write_machine_record(env_init={"activation": "false",
                                   "preamble": "true"})
    bundle = _co2_with(tmp_path, monkeypatch,
                       ("refine", {"raman_refine": True,
                                   "raman_modes": "range",
                                   "raman_freq_min_cm1": 1280.0}))
    prep_groups(bundle, stages=("freq", "refine"))
    launch = ("launch", "task", "--bundle", bundle, "--mode", "direct",
              "--foreground", "--yes")
    jobset(*launch, "--stage", "freq")
    monkeypatch.setattr(continuation, "point_done",
                        lambda calc, stage, prev, folder, pt, names, st=None:
                        (pt.rel in ("relax", "fc"), None))
    freq = _calc.open(bundle).home("freq")
    first = freq.dir / "run-0"
    index_file = index_path(first, freq.names)
    index = read_index(index_file)
    done_files(first, index, "relax", "fc")
    write_index(index_file, index)
    shutil.copy(data_dir() / "examples" / "vibration-frames-run" / "CO2"
                / "01_freq" / "run-0" / "CO2.spectra.json",
                first / compose(task_of(bundle).label, ROLE_SPECTRA))
    to_come = _LAUNCHED[how]
    r = jobset(*launch, "--stage", "refine",
               *(("--from", str(first.relative_to(bundle))) if how == "warm"
                 else ("--cold",)))
    home = _calc.open(bundle).home("refine")
    assert (home.dir / "run-0").is_dir(), r.output
    (home.dir / "raman-order").write_text("4 2\n", encoding="utf-8")
    said = jobset("status", "refine", "--bundle", bundle)
    assert said.exit_code == 0, said.output
    if to_come:
        assert "weight 2 (its line), #2 to run" in said.output, said.output
        assert "weight 0 (Raman for), off" in said.output, said.output
    # ...AND A SCRIPT READS THE SAME (`postprocess.raman_queue`).
    from molbuilder.postprocess import raman_queue
    assert [(q["call"], q["turn"]) for q in raman_queue(home.dir)
            if q["turn"] is not None] == to_come
    # ...AND THE RESULTS LADDER OPENS ON THE RUN'S OWN ROWS: run-0, then the
    # relaxation and the force constants it took over.
    from pathlib import Path
    ladder = ladder_view(_calc.open(bundle))
    row = next(s for s in ladder["stages"] if s["name"] == "refine")
    assert "runs_unread" not in row, row
    assert [Path(r["dir"]).name for r in row["runs"]] == [
        "run-0", "relax", "fc"], row["runs"]


def test_the_first_stages_result_follows_while_its_refinement_runs(
        tmp_path, monkeypatch, web_client):
    """The first stage's finished result must keep following while a stage
    it shows a weight column for is live, and stop once that run has ended
    -- or the refinement's states and places freeze on the page while it
    runs (`web/spectra.md` § 3.4, § 7; the person, 2026-12-20: "Follow any
    live column").  The road's CO2: `freq` launched and ended, the carried
    CO2's result laid in its run (`test_a_refinement_launched_and_not_yet_
    planned_shows_what_it_will_run`'s road); `refine` launched in the
    background, its job's activation a sleep -- live; the load door asked of
    `freq`'s result, and the page's own follow rule (`_settlePostLoad`,
    lifted from the shipped module) run on its answer; the job then
    stopped, and both asked again."""
    import os
    import shutil
    import signal
    import time
    from conftest import point_the_one_door_at, write_machine_record
    from support.node_esm import run_node
    from support.road import SHELL_CARRIED, jobset, prep_groups
    from support.spectra_page import function_of, state_declared
    from molbuilder import calculation as _calc, data_dir
    from molbuilder.jobset import continuation, ledger
    from molbuilder.runfiles import ROLE_SPECTRA, compose
    from molbuilder.task import of as task_of
    for var in SHELL_CARRIED:
        monkeypatch.delenv(var, raising=False)
    # EVERY CALL'S JOB WAITS, then fails: its run script, written by prep,
    # activates by a sleep -- `refine`'s first step runs the force
    # constants' script it took over from `freq`, so one activation for
    # both; live while it sleeps.
    write_machine_record(env_init={"activation": "sleep 15; false",
                                   "preamble": "true"})
    bundle = _co2_with(tmp_path, monkeypatch,
                       ("refine", {"raman_refine": True}))
    prep_groups(bundle, stages=("freq", "refine"))
    jobset("launch", "task", "--bundle", bundle, "--mode", "direct",
           "--foreground", "--yes", "--stage", "freq")
    monkeypatch.setattr(continuation, "point_done",
                        lambda calc, stage, prev, folder, pt, names, st=None:
                        (pt.rel in ("relax", "fc"), None))
    first = _calc.open(bundle).home("freq").dir / "run-0"
    result = first / compose(task_of(bundle).label, ROLE_SPECTRA)
    shutil.copy(data_dir() / "examples" / "vibration-frames-run" / "CO2"
                / "01_freq" / "run-0" / "CO2.spectra.json", result)
    jobset("launch", "task", "--bundle", bundle, "--mode", "direct",
           "--yes", "--stage", "refine", "--from",
           str(first.relative_to(bundle)))
    pid = next(e["pid"] for e in reversed(ledger.read(bundle))
               if e["decision"] == "launched" and e.get("background"))
    point_the_one_door_at(tmp_path, monkeypatch.setenv)

    def followed() -> tuple:
        body = web_client.post("/api/spectra/load",
                               json={"path": str(result)}).get_json()
        live = {s["stage"]: s["live"]
                for s in body["results"]["raman_weights"]["stages"]}
        out = run_node([], state_declared() + function_of("_weightStages")
                       + function_of("_weightsLive")
                       + function_of("_settlePostLoad") + f"""
            let _to = null;
            function transition(target) {{ _to = target; }}
            state.results = {json.dumps(body["results"])};
            state.fileState.run = {json.dumps(body["run"])};
            _settlePostLoad();
            console.log(JSON.stringify(_to));
        """)
        return live, out

    try:
        live, settled = followed()
        assert live.get("refine") is True, live
        assert settled == "WATCHING", (live, settled)
    finally:
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
    for _ in range(40):
        live, settled = followed()
        if not live.get("refine"):
            break
        time.sleep(0.5)
    assert (live.get("refine"), settled) == (False, "LOADED"), live


def test_a_stage_with_no_modes_yet_says_why_and_offers_nothing_to_write(
        tmp_path, monkeypatch, web_client):
    """A stage served no modes yet must say why in its column's place and
    offer no cell to type in and no *Write weights*, or a person setting
    weights while the first stage's cold relaunch computes its force
    constants writes an empty `raman-order` over their own (`web/spectra.md`
    § 3.4, *Where*: "A stage that gives no column says why in its place").
    The road's CO2: `freq` launched, the carried CO2's result laid in its
    run-0, then launched again cold -- run-1, which plans its optical calls
    only once its force constants are done; the load door asked of run-0's
    result; the page's own weight heads and cells (lifted from the shipped
    module) drawn on the inspector's partial as the app serves it."""
    import shutil
    from conftest import point_the_one_door_at, write_machine_record
    from support.node_esm import LIB, run_node
    from support.road import SHELL_CARRIED, jobset, prep_groups
    from support.spectra_page import (KNOB_HANDLERS, PARTIAL, constant,
                                      function_of, state_started)
    from molbuilder import calculation as _calc, data_dir
    from molbuilder.runfiles import ROLE_SPECTRA, compose
    from molbuilder.task import of as task_of
    for var in SHELL_CARRIED:
        monkeypatch.delenv(var, raising=False)
    write_machine_record(env_init={"activation": "false",
                                   "preamble": "true"})
    bundle = _co2_with(tmp_path, monkeypatch)
    prep_groups(bundle, stages=("freq",))
    launch = ("launch", "task", "--bundle", bundle, "--mode", "direct",
              "--foreground", "--yes", "--stage", "freq")
    jobset(*launch)
    first = _calc.open(bundle).home("freq").dir / "run-0"
    result = first / compose(task_of(bundle).label, ROLE_SPECTRA)
    shutil.copy(data_dir() / "examples" / "vibration-frames-run" / "CO2"
                / "01_freq" / "run-0" / "CO2.spectra.json", result)
    r = jobset(*launch, "--cold")
    assert (first.parent / "run-1").is_dir(), r.output
    point_the_one_door_at(tmp_path, monkeypatch.setenv)
    body = web_client.post("/api/spectra/load",
                           json={"path": str(result)}).get_json()
    assert body["ok"], body
    stages = body["results"]["raman_weights"]["stages"]
    # THE PREMISE: one column, freq's newest run, no mode yet, and why.
    assert [(s["stage"], s["run"], s["modes"]) for s in stages] == [
        ("freq", "run-1", [])], stages
    assert stages[0]["said"], stages
    partial = web_client.get(PARTIAL).get_data(as_text=True)
    out = run_node([LIB / "dom.js", LIB / "inspectors" / "lifecycle.js"],
                   KNOB_HANDLERS + state_started() + """
        const dom = window.molbuilder.dom;
    """ + constant("K") + "\n" + "\n".join(function_of(n) for n in (
        "_weightStages", "_weightColumnKey", "_weightColumnName",
        "_weightServed", "_typedOf", "_weightTyped",
        "_weightWritten", "_weightText", "_weightRead", "_weightStageTyped",
        "_weightStageValid", "_weightCell", "_weightHeadFocused",
        "_focusWeightHead", "_drawWeightHeads")) + f"""
        state.results = {json.dumps(body["results"])};
        Object.assign(K, state.results.constants);
        _drawWeightHeads();
        for (const m of state.results.modes) {{
            const tr = document.createElement("tr");
            for (const x of _weightStages(state.results)) {{
                tr.appendChild(_weightCell(x, m));
            }}
            els.modesTbody.appendChild(tr);
        }}
        const th = els.modesTheadRow.querySelector(
            "th.weight-col[data-col='weight:freq']");
        console.log(JSON.stringify({{
            head: th ? th.textContent : null,
            // the stage's words as the page draws the server's words
            said: dom.wordsEl("div", "", state.results.raman_weights
                                             .stages[0].said).textContent,
            cells: els.modesTbody.querySelectorAll(
                "input.weight-cell[data-stage='freq']").length,
            buttons: th ? th.querySelectorAll(
                "button.weights-write, button.weights-discard").length
                : null }}));
    """, dom=partial)
    assert out["said"] in out["head"], out
    assert (out["cells"], out["buttons"]) == (0, 0), out
