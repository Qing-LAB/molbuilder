"""A run's count says what it took over, in each kind's words.

PINS: ``docs/execution/job-system.md`` § 5.4, *the count* -- a point taken
over is counted so, its run index naming where from (``taken_from``):
a transport run *k of N points done, t taken over (F frames × V
voltages)* (``docs/engines/transport.md`` § 2a.11), a vibration's one
call *relax taken over* (``docs/engines/vibration-siesta-run.md`` § 6) --
one rule for both kinds (`runpoints.tally`), read from the job's rows of an
index its writers wrote (`runpoints.rows_of`).

PREVENTS: a count that says *done* of a point it never ran, so a launch
again reads as having computed what it took over.

Nothing here launches an engine.
"""
from __future__ import annotations

from molbuilder import runpoints
from molbuilder.kind_table import run_of_points
from molbuilder.siesta import vibration_phases
from molbuilder.transport import run_words


def _rows(run_dir, calculation, points):
    """The job's rows of a run whose index lists ``points`` -- each
    ``(rel, phase, facts, taken_from)``: one taken over where it names
    where from, else walked and ended converged."""
    index = runpoints.empty_index(
        stage="s", record=run_of_points(calculation, "siesta"))
    for rel, phase, facts, taken in points:
        runpoints.add_point(index, rel=rel, words=rel, phase=phase,
                            round="0", taken_from=taken, facts=facts)
        if taken is None:
            runpoints.stamp_start(index, rel, "2026-12-09T10:00:00Z")
            runpoints.stamp_end(index, rel, "2026-12-09T11:00:00Z", 0,
                                ("SCF", True))
    run = run_dir / "04_s" / "run-1"
    run.mkdir(parents=True)
    return runpoints.rows_of(index, run)


def test_a_transport_count_says_the_points_taken_over(tmp_path):
    rows = _rows(tmp_path, "transport", [
        ("v0", "device", {"frame": 0, "bias_v": 0.0},
         "04_device/run-0/v0"),
        ("v0.2", "device", {"frame": 0, "bias_v": 0.2},
         "04_device/run-0/v0.2"),
        ("v0.4", "device", {"frame": 0, "bias_v": 0.4}, None)])
    assert run_words.count_words(rows) == (
        "3 of 3 points done, 2 taken over (1 frame × 3 voltages)")


def test_a_vibration_count_says_the_calls_taken_over(tmp_path):
    rows = _rows(tmp_path, "vibration", [
        ("relax", "relax", {}, "01_freq/run-0/relax"),
        ("fc", "fc", {}, "01_freq/run-0/fc")])
    said = vibration_phases.count_words(rows, {"phases": ["relax", "fc"]})
    assert said.startswith("relax taken over · fc taken over"), said


def _refinement_rows(tmp_path, step_error=None):
    """The job's rows of a Refine Raman stage's run whose relaxation and
    force constants were taken over from the first stage's run, as launch
    writes its index -- the force constants' planning failed where
    ``step_error`` says so, stamped as the monitor's ``point planned``
    stamps it."""
    index = runpoints.empty_index(
        stage="refine", record=run_of_points("vibration", "siesta"),
        facts={"phases": ["relax", "fc", "optical"]})
    for rel in ("relax", "fc"):
        runpoints.add_point(index, rel=rel, words=rel, phase=rel, round=rel,
                            taken_from=f"01_freq/run-0/{rel}", facts={})
    if step_error:
        runpoints.stamp_step_error(index, "fc", step_error)
    run = tmp_path / "02_refine" / "run-0"
    run.mkdir(parents=True)
    return runpoints.rows_of(index, run)


def test_a_taken_over_planner_whose_planning_failed_is_counted_failed(
        tmp_path):
    """`docs/execution/runs-of-points.md` § 4.1: a point taken over ran,
    unless its kind's step run on it again here failed -- a Refine Raman
    stage's force constants, whose planning failed, read failed in that
    step's words (`docs/engines/vibration-raman.md` § 4, item 2).  PREVENTS: a
    refinement that planned nothing read as having its force constants."""
    rows = _refinement_rows(tmp_path, "mb_vibration.pyz record exited 1")
    fc = next(r for r in rows if r["rel"] == "fc")
    assert (fc["ran"], fc["state"], fc["why"]) == (
        False, "failed", "mb_vibration.pyz record exited 1"), fc
    said = vibration_phases.count_words(rows, {"phases": ["relax", "fc",
                                                          "optical"]})
    assert said == "relax taken over · fc failed · optical: after fc", said


def test_no_call_planned_is_said_once_the_planning_is_recorded(tmp_path):
    """`docs/engines/vibration-siesta-run.md` § 7, *the count*: before a
    taken-over planner plans, the optical calls are *after fc*; *no call
    planned* once its planning is recorded (the index's ``selection``) and
    planned none -- every mode's calls are planned (`engines/vibration-raman.md` § 3), so a
    run of no mode.  PREVENTS: a refinement waiting to plan said to have
    planned nothing."""
    rows = _refinement_rows(tmp_path)
    facts = {"phases": ["relax", "fc", "optical"]}
    said = vibration_phases.count_words(rows, facts)
    assert said == "relax taken over · fc taken over · optical: after fc", \
        said
    planned = vibration_phases.count_words(rows, {**facts,
                                                  "selection": {"applied": []}})
    assert planned.endswith("optical: no call planned"), planned
