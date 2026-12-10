"""A run's count says what it took over, in each kind's words.

PINS: ``docs/execution/job-system.md`` § 5.4, *the count* -- a point taken
over is counted so, its run index naming where from (``taken_from``):
a transport run *k of N points done, t taken over (F frames × V
voltages)* (``docs/engines/transport.md`` § 2a.11), a vibration's one
call *relax taken over* (``docs/engines/vibration.md`` § 5.11, part 6) --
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
