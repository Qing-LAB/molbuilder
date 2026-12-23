"""The one walk script (`submit._walk_script`), run as bash -- what a
group's job, a benchmark's shelf and a run of points execute in one
submission (`job-system.md` § 6.0; `engines/transport.md` § 2a.11)."""
from __future__ import annotations

import subprocess

import pytest


def test_a_point_whose_start_cannot_be_copied_is_not_run(tmp_path):
    """`engines/transport.md` § 2a.11 -- each walked point starts from the
    point before it in its frame, and its record says so (`.continued-from`,
    written with the plan).  A point before it that ended without leaving
    that file leaves nothing to start from: the point is not run -- run from
    its deck, its record would name a start it never had -- it counts as
    failed, and the points after it in its chain are not run either -- and
    why the copy failed, the shell's own words, is in the walk's log, not on
    a terminal a walk left in the background no longer has (`job-system.md`
    § 6.0).  Run as bash, since what runs is the shell's answer, not the
    text's.

    A STAND-IN, FOR A NAMED NEED (`process/testing.md` § 3b): a point that
    ends without leaving the file the next starts from is what only an
    engine's run can leave, and the road makes no run without one -- so the
    generated walk runs on members that only record that they ran.  The real
    copy along a frame, each point's `.continued-from`, is the real-junction
    e2e's (`test_transport_on_a_real_junction_e2e.py::
    test_launched_cold_every_point_runs_again`)."""
    from molbuilder.jobset.submit import _walk_script
    for p in ("p0", "p1", "p2"):
        (tmp_path / p).mkdir()
        (tmp_path / p / "run.sh").write_text("touch ran\n")
    steps = [("dev@p0", "p0", "run.sh", "", ()),
             ("dev@p1", "p1", "run.sh", "", (("p0/H2.TSDE", "p1"),)),
             ("dev@p2", "p2", "run.sh", "", (("p1/H2.TSDE", "p2"),))]
    script = _walk_script("walk", steps, where="a run of points",
                          log="walk.log", member_word="point",
                          needs=[None, 0, 1])
    r = subprocess.run(["bash", "-c", script], cwd=tmp_path,
                       capture_output=True, text=True)
    ran = sorted(p for p in ("p0", "p1", "p2")
                 if (tmp_path / p / "ran").exists())
    log = (tmp_path / "walk.log").read_text()
    assert ran == ["p0"], (ran, log)
    assert r.returncode != 0, log
    assert "dev@p1 not run -- its start could not be copied" in log, log
    assert "dev@p2 not run -- what it builds on failed" in log, log
    assert "p0/H2.TSDE" in log and r.stderr == "", (log, r.stderr)


def test_a_walk_started_again_runs_no_point(tmp_path, monkeypatch):
    """`execution/runs-of-points.md` § 3 -- the walk starts once, as every
    run does (`project-layout.md` § 1.6.1): the walk a launch wrote,
    started again in its run -- as a job its scheduler requeued starts
    again -- refuses before it starts a point, since a point it walks holds
    a start, names the launch that opens the next run, and says so in its
    log.  THE SILENT FAILURE: a requeued job running, in the same run, the
    points its first start never reached.

    The road: H2's vibration launched here, its relaxation point ending in
    its activation, its force constants not run -- then its walk started
    again from the stage's folder, as its header would."""
    from support.road import jobset, prepared_here
    bundle, run, names = prepared_here(tmp_path, monkeypatch, "false",
                                       name="H2vib", calculation="vibration",
                                       stage="freq")
    r = jobset("launch", "task", "--bundle", bundle, "--mode", "direct",
               "--foreground", "--yes")
    assert r.exit_code == 1, r.output
    log = names.name(".runwrap.log")
    relax, fc = run / "relax", run / "fc"
    first = (relax / log).read_bytes()
    assert not (fc / log).exists()
    home = run.parent
    (walk,) = (home / "launch").glob("*.run.sh")
    again = subprocess.run(["bash", str(walk)], cwd=home,
                           capture_output=True, text=True)
    said = (home / "launch" / walk.name.replace(".run.sh", ".log")
            ).read_text()
    assert again.returncode == 2, said
    assert (f"refused -- this run already holds a start (run-0/relax/{log})"
            f": a run is one start; to continue it, launch the stage again"
            in said), said
    assert (relax / log).read_bytes() == first and not (fc / log).exists()


@pytest.mark.parametrize("calculation, stage", [
    ("vibration", "freq"),          # a run of points
    ("optimization", "coarse"),     # a run of one
])
def test_a_warm_launch_with_nothing_to_take_starts_from_the_beginning_and_says_so(
        calculation, stage, tmp_path, monkeypatch):
    """`job-system.md` § 5.4, *a run left nothing to go on from* -- the one
    definition, for a run of points as for a run of one (the person,
    2026-12-22: "if run-0 did not finish anything, then say it ... what
    matters is run-1 knows what's next"): a stage launched again warm from a
    run that left nothing a launch again takes -- no point done and none
    going on from what it left; none of the files a run of one continues
    from -- is launched, never refused: the new run starts from the
    beginning, its launch record naming no run it continued from, as a cold
    launch's does; launch and `status` say so in one sentence, *01_freq/run-0
    left nothing to go on from, so it starts from the beginning*, and
    `status`'s step for its group (*The next step*, a failed group's line) is
    the launch it says, no `--cold` in it; launch's own line, once sent,
    says the sentence first and offers no `--cold` to start it over.  THE
    SILENT FAILURES: the launch refused, naming `--cold` (to 2.115.4); a
    new run recorded as continuing from one it took nothing from; a line
    that says it starts from the beginning and then how to start it over.  The road: H2 launched here, its run
    ending in its activation before it wrote anything, then `status`, then
    launched again warm."""
    from molbuilder.runrecord import read_continued_from
    from support.road import jobset, prepared_here
    bundle, run, _names = prepared_here(tmp_path, monkeypatch, "false",
                                        name="H2here",
                                        calculation=calculation,
                                        stage=stage)
    r = jobset("launch", "task", "--stage", stage, "--bundle", bundle,
               "--mode", "direct", "--foreground", "--yes")
    assert r.exit_code == 1, r.output
    status = jobset("status", "--bundle", bundle)
    assert status.exit_code == 0, status.output
    step = status.output.split("each group, and what is next:\n", 1)[1]
    again = jobset("launch", "task", "--stage", stage, "--bundle", bundle,
                   "--mode", "direct", "--foreground", "--yes")
    assert "which is impossible here" not in again.output, again.output
    assert (run.parent / "run-1").is_dir(), again.output
    said = (f"{run.relative_to(bundle).as_posix()} left nothing to go on "
            f"from, so it starts from the beginning")
    flat = " ".join(again.output.split())
    # LAUNCH'S OWN LINE, the run's sentence first, and no way offered to
    # start over what already starts from the beginning.
    assert f"launched again into run-1: {said}" in flat, again.output
    assert "To start it over" not in flat, again.output
    assert said in " ".join(step.split()), step
    launches = [ln.strip() for ln in step.splitlines()
                if "jobset launch" in ln]
    assert launches and not any("--cold" in ln for ln in launches), step
    assert read_continued_from(run.parent / "run-1") is None



def test_the_loop_runs_the_point_its_pick_names_until_it_names_none(
        tmp_path):
    """`runs-of-points.md` § 1.2, *The kind's pick*, rules 2, 3 and 6: in a
    container whose kind picks, the loop step runs the pick script in the
    container before each point, runs the point its ``next-point`` then
    names, and ends when it names none -- no name order, no fallback, a
    point not named never run; then the run's end, the finish script, in
    the container, once.  A pick that fails ends the loop too, the walk
    saying so and exiting non-zero, and the run's end still runs.  Run as
    bash.

    A STAND-IN, FOR A NAMED NEED (`process/testing.md` § 3b): the pick here
    names points from a list, as the kind's pick names them from the
    stage's weights; the kind's own pick is `tests/test_raman_order.py`'s,
    and a real walk over a vibration's optical calls is
    `test_siesta_vibration_e2e.py`'s."""
    from molbuilder.jobset.submit import WalkLoop, _walk_script
    for picks, fails in (("f003\nf000\nf004\n", False), ("", True)):
        here = tmp_path / ("fails" if fails else "names")
        opt = here / "run-0" / "optical"
        for name in ("f000", "f001", "f002", "f003", "f004"):
            (opt / name).mkdir(parents=True)
            (opt / name / "run.sh").write_text(
                f"echo {name} >> ../../../order.log\n")
        (opt / "picks").write_text(picks)
        (opt / "pick.sh").write_text(
            "exit 3\n" if fails else
            "head -n 1 picks > next-point\n"
            "tail -n +2 picks > picks.left && mv picks.left picks\n")
        (opt / "finish.sh").write_text("echo finish >> ../../order.log\n")
        loop = WalkLoop(run_sh="run.sh", args="", home="run-0/optical",
                        pick="pick.sh", next="run-0/optical/next-point",
                        finish="finish.sh")
        script = _walk_script("walk", [("freq@optical", "run-0/optical/*/",
                                        loop, "", ())],
                              where="a run of points", log="walk.log",
                              member_word="point")
        # A TIMEOUT: a loop that never ended would never return.
        r = subprocess.run(["bash", "-c", script], cwd=here,
                           capture_output=True, text=True, timeout=60)
        log = (here / "walk.log").read_text()
        ran = (here / "order.log").read_text().split()
        if fails:
            assert ran == ["finish"], (ran, log)
            assert "the pick failed" in log and r.returncode != 0, log
        else:
            assert ran == ["f003", "f000", "f004", "finish"], (ran, log)
            assert r.returncode == 0 and r.stderr == "", (log, r.stderr)
