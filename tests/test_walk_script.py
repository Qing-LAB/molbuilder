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
def test_a_warm_launch_with_nothing_to_take_is_refused_and_status_says_cold(
        calculation, stage, tmp_path, monkeypatch):
    """`job-system.md` R-L17, for a run of points as for a run of one: a
    stage launched again warm continues from its newest launched run, so a
    run that left nothing it takes -- no point done, no point's warm files;
    none of the files a run of one continues from -- is refused before
    anything is written, naming the cold launch; and `status`'s step for
    its group (*The next step*, a failed group's line) is that cold launch,
    line for line.  THE SILENT FAILURE: a new run recorded as continuing
    from one it took nothing from; `status` printing the warm launch its own
    launch refuses.  The road: H2 launched here, its run ending in its
    activation before it wrote anything, then `status`, then launched again
    warm."""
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
    assert again.exit_code != 0, again.output
    assert "which is impossible here" in again.output, again.output
    launches = lambda said: [ln.strip() for ln in said.splitlines()
                             if "jobset launch" in ln]
    cold = launches(again.output)
    assert cold and all("--cold" in ln for ln in cold), again.output
    assert launches(step) == cold, (step, again.output)
    assert ("its latest run left nothing a warm launch takes, so `--cold` "
            "starts it over") in " ".join(step.split()), step
    assert not (run.parent / "run-1").exists()



def test_the_loop_runs_the_point_its_next_file_names_and_else_name_order(
        tmp_path):
    """`runs-of-points.md` § 1.2, *the next point*: the loop step runs the
    planned point its container's ``next-point`` names when that one is still
    to run here -- neither run nor taken over -- and else the first still to
    run in name order; the kind's own step rewrites the file after each point
    (here each stub writes the name it was given), so an edit counts from
    the next pick; the shell decides nothing.  Run as bash.

    A STAND-IN, FOR A NAMED NEED (`process/testing.md` § 3b): the kind's
    step writes ``next-point`` after a point its engine ran, so the order is
    the shell's to keep only on points that ran -- the stubs record the order
    they ran in and name the next as that step does, a name of each sort.
    The kind's own step is `siesta.vibration_phases`' (`tests/
    test_raman_order.py`); a real walk over a vibration's optical calls is
    `test_siesta_vibration_e2e.py`'s."""
    import dataclasses
    from molbuilder.jobset.submit import WalkLoop, _walk_script
    opt = tmp_path / "run-0" / "optical"
    then = {"f002": "f004",     # named: still to run
            "f004": "f002",     # names one that ran: name order, f000
            "f000": "../x",     # not a folder's name: name order, f001
            "f001": "f009",     # no such point: name order, f003
            "f003": ""}         # names none: name order -- none left
    for name in ("f000", "f001", "f002", "f003", "f004", "f005"):
        (opt / name).mkdir(parents=True)
        (opt / name / "run.sh").write_text(
            f'echo {name} >> ../../../order.log\n'
            f'printf "%s\\n" "{then.get(name, "")}" > ../next-point\n')
    (opt / "next-point").write_text("f002\n")
    told = {"next": "run-0/optical/next-point"}
    has = {f.name for f in dataclasses.fields(WalkLoop)}
    loop = WalkLoop(run_sh="run.sh", args="", skip=("f005",),
                    **{k: v for k, v in told.items() if k in has})
    script = _walk_script("walk", [("freq@optical", "run-0/optical/*/", loop,
                                    "", ())],
                          where="a run of points", log="walk.log",
                          member_word="point")
    # A TIMEOUT: a loop that ran a point again would never end.
    r = subprocess.run(["bash", "-c", script], cwd=tmp_path,
                       capture_output=True, text=True, timeout=60)
    log = (tmp_path / "walk.log").read_text()
    ran = (tmp_path / "order.log").read_text().split()
    assert ran == ["f002", "f004", "f000", "f001", "f003"], (ran, log)
    assert "freq@optical@f005 taken over -- not run" in log, log
    assert r.returncode == 0 and r.stderr == "", (log, r.stderr)


def test_with_no_next_file_the_loop_runs_its_points_in_name_order(tmp_path):
    """The same loop with no ``next-point`` yet -- a kind that orders its
    points before its planner wrote the first, or a file lost: name order,
    each point once.  A guard: name order is the loop's own since it began.
    The stand-in points of the test above, for its need."""
    import dataclasses
    from molbuilder.jobset.submit import WalkLoop, _walk_script
    opt = tmp_path / "run-0" / "optical"
    for name in ("f002", "f000", "f001"):
        (opt / name).mkdir(parents=True)
        (opt / name / "run.sh").write_text(
            f"echo {name} >> ../../../order.log\n")
    has = {f.name for f in dataclasses.fields(WalkLoop)}
    loop = WalkLoop(run_sh="run.sh", args="",
                    **({"next": "run-0/optical/next-point"}
                       if "next" in has else {}))
    script = _walk_script("walk", [("freq@optical", "run-0/optical/*/", loop,
                                    "", ())],
                          where="a run of points", log="walk.log",
                          member_word="point")
    subprocess.run(["bash", "-c", script], cwd=tmp_path, capture_output=True,
                   text=True, timeout=60)
    assert (tmp_path / "order.log").read_text().split() == [
        "f000", "f001", "f002"]
