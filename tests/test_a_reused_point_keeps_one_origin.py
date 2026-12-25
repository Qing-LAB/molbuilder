"""A point holds one computation, whichever calculation it is read from.

PINS: ``docs/engines/transport-reuse.md`` -- *Two folders hold the same
computation exactly when their origins are one* (`transport.reuse.origin`):
what a point taken over is matched by, and what a copy's `.copied-from`
says.  A finished calculation's device, launched again warm, took its 0 V
point over from its first run (its run index's ``taken_from``, the point
that computed it); a calculation that reuses it copies that device group in
whole -- every run under its own name, its index as it lies, each run's
`.copied-from` naming the finished run (`reuse.copy_in`).  The 0 V point of
the newest run is one computation read from either: the first run's.

PREVENTS: the same point given two origins -- the finished calculation's
the point that computed it, the copy's the folder it was copied from -- so
a transmission prep promised to take over is computed again at launch
(`reuse._given_the_same`), hours a point.

Nothing here launches an engine.
"""
from __future__ import annotations

from molbuilder import runfiles, runpoints
from molbuilder.jobset.planned import Plan
from molbuilder.kind_table import run_of_points
from molbuilder.runrecord import RunRef, write_copied_from
from molbuilder.transport import reuse


def _device_run(calc, n, taken):
    """``calc``'s device run ``n``, its points 0 V and 0.2 V in its index --
    0 V taken over from ``taken`` where given -- by the index's writers."""
    names = runfiles.RunNames("T", "04_device")
    run = calc / "04_device" / f"run-{n}"
    index = runpoints.empty_index(
        stage="device", record=run_of_points("transport", "siesta"))
    for rel, came in (("v0", taken), ("v0.2", None)):
        (run / rel).mkdir(parents=True)
        runpoints.add_point(index, rel=rel, words=rel, phase="device",
                            round="0", taken_from=came)
    runpoints.write_index(runpoints.index_path(run, names), index)
    return run


def test_a_point_taken_over_has_one_origin_in_a_copy_of_its_calculation(
        tmp_path, monkeypatch):
    from conftest import point_the_one_door_at
    tree = point_the_one_door_at(tmp_path, monkeypatch.setenv)
    finished = tree / "P" / "transport" / "O"
    reuser = tree / "P" / "transport" / "W"
    for calc in (finished, reuser):
        calc.mkdir(parents=True)
    _device_run(finished, 0, None)
    first = _device_run(finished, 1, str(RunRef.at(
        finished, finished / "04_device" / "run-0" / "v0")))
    # THE COPY, as `reuse.copy_in` lays it: every run under its own name,
    # its index as it lies, its `.copied-from` the finished run's origin.
    # API-LEVEL: the suite's road describes no transport calculation that
    # reuses another, and the origin door is asked as the reuse asks it.
    plan = Plan()
    for n in (0, 1):
        _device_run(reuser, n, None if n == 0 else str(RunRef.at(
            finished, finished / "04_device" / "run-0" / "v0")))
        write_copied_from(reuser / "04_device" / f"run-{n}",
                          reuse.origin(finished,
                                       finished / "04_device" / f"run-{n}"),
                          plan=plan)
    plan.carry_out()
    computed = "P/transport/O/04_device/run-0/v0"
    assert reuse.origin(finished, first / "v0") == computed
    assert reuse.origin(
        reuser, reuser / "04_device" / "run-1" / "v0") == computed


def test_a_point_taken_over_from_a_run_once_rung_takes_no_launch_record(
        tmp_path, monkeypatch):
    """`engines/transport-reuse.md` § 6, *what is copied*: a point taken over from a finished
    calculation whose rung ran once -- its run folder the point's source --
    takes the engine's files and the run's own account, never its launch
    record (`materialize.take_over`, the one copier).  THE SILENT FAILURE:
    the finished run's `run.json` -- its job, its launch time -- lying in
    this calculation's point as if it were this one's."""
    from conftest import point_the_one_door_at
    from molbuilder.jobset.materialize import take_over
    from molbuilder.runrecord import write_launch
    tree = point_the_one_door_at(tmp_path, monkeypatch.setenv)
    ran = tree / "P" / "transport" / "O" / "04_device" / "run-0"
    ran.mkdir(parents=True)
    (ran / "AuBDT.TSDE").write_text("density\n")
    (ran / "AuBDT.out").write_text("siesta: Job completed\n")
    write_launch(ran, mode="direct", command=["bash", "AuBDT.run.sh"])
    point = tree / "P" / "transport" / "W" / "04_device" / "run-0" / "v0"
    point.mkdir(parents=True)
    plan = Plan()
    take_over(tree / "P" / "transport" / "W", point, ran, plan)
    plan.carry_out()
    held = sorted(f.name for f in point.iterdir())
    assert held == ["AuBDT.TSDE", "AuBDT.out"], held
