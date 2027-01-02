"""What molbuilder does with runs that happened -- each made once in this pass
with the real SIESTA (`support/real_runs.py`; `process/testing.md` § 0,
tier 3) and read here.

A stage builds on the newest run of the stage before it, and launched again
continues from its own latest run, warm, or takes nothing, cold
(`execution/job-system.md` § 5.4, *A stage launched again*); a launch shows
what it will run, asks, and writes down each decision as it is made, and a
dry run of it writes nothing (§ 6.0); a launch that names no stage sends the
one prepared and not launched; a benchmark run here walks its unlaunched
trials under one per-trial bound, passing over the ones launched before by
name; the run script's own dry run says where its ranks and threads came
from (`execution/running-a-job.md` § 3.1, § 3.2, § 3.4); and every name the
Task setup card gives a stage is a file on disk (`job-contracts.md` § 2.2).

Every expectation is the contract's words, read off what the commands
answered while the runs were made and off the folders they left -- never
a reader's number.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest


def _said(run, step, *words):
    """What ``step`` answered holds each of ``words``."""
    said = run.said[step]
    for w in words:
        assert w in said.output, f"{step}: {w!r} not in:\n{said.output}"


def _records(run, source: str) -> None:
    """The run in ``run`` records ``source`` as the run it continues from --
    its `.continued-from` and its launch record, read through their doors
    (`checkpointing.md` S3; `job-system.md` § 5.4)."""
    from molbuilder.runrecord import RunRef, launch_record, read_continued_from
    assert read_continued_from(run) == RunRef.read(source)
    assert launch_record(run)["continued_from"] == source


def _decided(bundle):
    """The decisions the calculation's ledger holds: each one's decision,
    and its verb's (``launch continues``)."""
    from molbuilder.jobset import ledger
    lines = ledger.read(bundle)
    return ({e["decision"] for e in lines}
            | {f"{e['verb']} {e['decision']}" for e in lines})


# --------------------------------------------------------------------- #
#  A launch, as it is shown, asked and written down (job-system.md § 6.0) #
# --------------------------------------------------------------------- #

def test_a_run_here_is_shown_and_asked_and_written_down(real_h2_layered):
    """A run on this machine is shown and asked as a submission is, then
    run -- waited on, under `--foreground`, saying where its output is as a
    run left in the background does -- and the ledger holds the question as
    asked, its answer and the launch (`job-system.md` § 6.0).

    And the run script was handed what the launch passed: `jobset launch`
    hands the counts, ``-np`` and ``-omp``, and nothing else
    (`running-a-job.md` § 3.4), and the run's session log says so on its
    ``argv:`` line -- § 1's own example, from this road's H2: ``argv:
    H2_01_coarse.run.sh -np 1 -omp 1`` -- the line the launch record keeps
    (``command``).  THE SILENT FAILURE (2.63.0): the line logged after the
    arguments were read, so it said nothing of what the launch passed."""
    from molbuilder.jobset import ledger
    from molbuilder.runrecord import launch_record
    from molbuilder.runs import run_of
    _said(real_h2_layered, "launch coarse", "about to run here, waited on:",
          "bash H2_01_coarse.run.sh", "its output: 01_coarse/run-0/",
          "(--yes)", "[ran]")
    ran = real_h2_layered.attempt("coarse")
    log = run_of(ran).session_log.read_text(errors="replace")
    argv = re.search(r"\] argv:(.*)$", log, re.M)
    assert argv is not None, log[:3000]
    assert argv.group(1).split() == ["H2_01_coarse.run.sh", "-np", "1",
                                     "-omp", "1"], argv.group(0)
    assert launch_record(ran)["command"] == ["bash", *argv.group(1).split()]
    lines = ledger.read(real_h2_layered.bundle)
    first = [e for e in lines if e.get("verb") == "launch"
             and e["decision"] in ("question", "launched")]
    assert (first[0].get("about"), first[0].get("answer")) == (
        "run here, in the foreground", "yes (--yes)"), first[:2]
    assert first[1]["decision"] == "launched" \
        and "background" not in first[1], first[:2]


def test_a_run_here_left_in_the_background_loses_nothing_it_prints(
        real_h2_layered):
    """A run here starts in the background unless said (`job-system.md`
    § 6.0): the launch shows it, takes `--yes` as the answer, starts it and
    returns, saying where its output is and naming its process in the
    ledger -- its own session, so closing the terminal does not end it, and
    not waited for: still this test's to wait for once the launch returned
    -- and nothing the run prints is lost: the run script's own lines are in
    its runwrap log, read by that log's reader through the engine's end
    (the engine's wall, which it prints once the engine has ended), the
    engine's own output is the run's `.out`, read by its parser to its end,
    and the run finished, by the one status door.  The silent failures: a
    launch that waits anyway, a run its terminal's closing ends, and a run
    whose terminal was gone with its account of how it ended printed to
    nowhere."""
    from molbuilder.jobset import ledger
    from molbuilder.parse import detect
    from molbuilder.jobset.runstatus import run_answer
    from molbuilder.runs import folder_answer, openable
    _said(real_h2_layered, "launch naming no stage",
          "about to start here, in the background:", "(--yes)",
          "its output: 02_medium/run-0/", "[started in the background]")
    medium = real_h2_layered.attempt("medium")
    said = run_answer(medium)
    assert (said["state"], said["detail"]) == ("finished",
                                               "ended, exit 0"), said
    comp = folder_answer(medium)["record"]["computation"]
    assert comp["host"]["hostname"], comp
    assert comp["time"]["engine_elapsed_s"] > 0, comp
    out, trail = openable(medium)
    assert out is not None, trail
    traj = detect(out).parse(str(out))
    assert traj.run_state == "ended" and traj.frames, traj.run_state
    lines = ledger.read(real_h2_layered.bundle)
    asked = [e for e in lines if e["decision"] == "question"
             and e.get("about") == "run here, in the background"]
    assert asked and asked[-1]["answer"] == "yes (--yes)", asked
    went = [e for e in lines if e["decision"] == "launched"
            and e.get("background")]
    assert len(went) == 1 and isinstance(went[0]["pid"], int), went
    left = real_h2_layered.left
    assert left["sid"] == left["pid"] and left["waited_here"], left


def test_a_run_here_that_ended_is_said_once_by_the_jobs_list(real_h2_layered):
    """Every launch here leaves its address, named on its ledger line
    (`job-system.md` § 6.0a): a run waited on is told by its own launch and
    leaves none behind; a run left in the background, once it has ended, is
    said by `molbuilder jobs status` once -- its process ended, its member's
    run in the status door's words -- and then dropped.  The silent
    failures: a list that holds every run that ever went, and a run that
    ended said as going."""
    from molbuilder.jobset import ledger
    from support.road import job_lines
    lines = ledger.read(real_h2_layered.bundle)
    went = [e for e in lines if e["decision"] == "launched"]
    left = [e["job"] for e in went if e.get("background")]
    waited = [e["job"] for e in went if not e.get("background")]
    assert len(left) == 1 and waited, went
    after = real_h2_layered.jobs["after it ended"]
    assert after.exit_code == 0, after.output
    host, pid = left[0].rsplit("-", 1)
    mine = job_lines(after.output, left[0])
    assert mine and mine[0] == (f"{left[0]}  run here on {host}, in the "
                                f"background, pid {pid} -- its process has "
                                f"ended"), after.output
    assert any(ln.startswith("    medium  02_medium/run-0  finished")
               for ln in mine), mine
    assert mine[-1] == "  ended -- said once; its address is removed", mine
    assert not any(job_lines(after.output, job) for job in waited), \
        after.output
    again = real_h2_layered.jobs["again"]
    assert again.output.strip() == ("no job launched from this machine is "
                                    "on file."), again.output


def test_a_run_here_asked_at_a_terminal_goes_the_way_answered(
        real_h2_layered):
    """At a terminal a run here is asked *launch in the background?
    [Y/n/foreground(F)]*, and typed ``f`` it runs in the foreground: waited
    on, its line saying it ran, and the ledger holding the question as asked
    with the answer given and the launch with no background
    (`job-system.md` § 6.0).  The silent failure: a person typing ``f`` and
    the run left in the background, or the ledger saying what was not
    asked."""
    from molbuilder.jobset import ledger
    _said(real_h2_layered, "launch coarse again cold",
          "launch in the background? [Y/n/foreground(F)]", "[ran]")
    lines = ledger.read(real_h2_layered.bundle)
    cold = [e for e in lines if e.get("verb") == "launch"
            and e["decision"] in ("question", "launched")
            and e.get("flags") == [["--cold", True]]]
    assert [(e["decision"], e.get("about"), e.get("answer"),
             e.get("background")) for e in cold] == [
        ("question", "run here, in the background", "foreground", None),
        ("launched", None, None, None)], cold


def test_a_dry_run_of_launching_again_writes_nothing(real_h2_layered):
    """It says what the launch would do -- the next run, warm from the
    stage's own latest -- and leaves every file as it was."""
    _said(real_h2_layered, "dry run of launching coarse again",
          "WOULD launch it again into run-1: it continues from "
          "01_coarse/run-0 (its own latest run; concluded rc=0",
          "would copy H2.XV")
    before, after = real_h2_layered.files_before, real_h2_layered.files_after
    assert before == after, sorted(set(before.items()) ^ set(after.items()))


# --------------------------------------------------------------------- #
#  A stage launched again (job-system.md § 5.4)                          #
# --------------------------------------------------------------------- #

def test_launched_again_warm_it_continues_from_its_own_latest_run(
        real_h2_layered):
    """Warm, the next run takes the restart file the stage's latest run
    left, recorded as prep's hand-over is -- beside the run and in the
    ledger."""
    _said(real_h2_layered, "launch coarse again",
          "launched again into run-1: it continues from 01_coarse/run-0 "
          "(its own latest run; concluded rc=0", "copied H2.XV")
    warm = real_h2_layered.attempt("coarse", 1)
    assert (warm / "H2.XV").is_file()
    _records(warm, "01_coarse/run-0")
    assert "launch continues" in _decided(real_h2_layered.bundle)


def test_launched_again_cold_it_takes_nothing_of_its_own(real_h2_layered):
    """`--cold` takes nothing from a run of its own: the next run is opened
    with none of them (`job-system.md` § 5.4, *A stage launched again*) --
    the launch says it starts from its deck alone, and the run records no
    run it continues from.

    THE SILENT FAILURE: a cold launch again that copies the latest run's
    restart files in all the same, so SIESTA starts from the geometry the
    person asked to leave behind."""
    from molbuilder.runrecord import read_continued_from
    _said(real_h2_layered, "launch coarse again cold",
          "launched again into run-2: it starts cold -- from its deck alone")
    cold = real_h2_layered.attempt("coarse", 2)
    assert cold.is_dir() and read_continued_from(cold) is None


def test_a_run_launched_again_is_left_as_it_was(real_h2_layered):
    """`project-layout.md` § 1.5: a run is immutable -- `coarse` launched
    again, warm and then cold, opens `run-1` and `run-2` and leaves `run-0`
    as it was: no file added, none written, none taken away.

    THE SILENT FAILURE: a launch again that writes into the run it
    continues from -- a second start there, a record rewritten -- so the
    run read later is not the run that ran.  MUTATION THIS MUST FAIL
    AGAINST: launch again sending the stage into its newest run's folder
    rather than opening the next."""
    r = real_h2_layered
    first = r.attempt("coarse").relative_to(r.bundle)

    def in_first(files):
        return {k: v for k, v in files.items()
                if first in Path(k).parents}
    was, now = in_first(r.files_after), in_first(r.relaunched)
    assert was and now == was, sorted(set(was.items()) ^ set(now.items()))


# --------------------------------------------------------------------- #
#  What the next stage builds on (job-system.md § 5.4)                   #
# --------------------------------------------------------------------- #

def test_the_next_stage_builds_on_the_newest_run_of_the_stage_before_it(
        real_h2_layered):
    """`medium` is prepared taking nothing -- its prep and the plan's table
    say what its first launch will take, and from which stage -- and its
    first launch continues from `coarse`'s newest run, which finished (the
    cold one), saying so and what it copied (`job-system.md` § 5.0, § 6.0
    step 1)."""
    from molbuilder.runfiles import PLAN_FILE
    b = real_h2_layered.bundle
    _said(real_h2_layered, "prep medium",
          "at launch: continues from `coarse`'s newest run, which must have "
          "finished: would copy ")
    plan = (b / PLAN_FILE).read_text()
    for words in ("restart files it declares",
                  "This prep: `medium` at launch: continues from `coarse`"):
        assert words in plan, (words, plan)
    _said(real_h2_layered, "launch naming no stage",
          "continues from 01_coarse/run-2 (the stage before it; concluded "
          "rc=0", ": copied H2.XV")
    medium = real_h2_layered.attempt("medium")
    assert (medium / "H2.XV").is_file()
    _records(medium, "01_coarse/run-2")


def test_every_run_s_history_is_its_own(real_h2_layered):
    """A run that continues its stage's own run (`coarse`'s run-1, warm) and
    one that continues the stage before it (`medium`'s run-0) take no history
    from the run they continue: SIESTA's ``H2.MD.nc`` in each run folder
    holds that run's own steps, as the first run's does
    (`job-contracts.md` § 2.2: no hand-over copies a history into a new run;
    `project-layout.md` § 2.3.4).

    MUTATION THIS MUST FAIL AGAINST: a launch that copies the history in
    with the restart files -- SIESTA appends to it, and the run's history
    holds the steps of the run it continued."""
    from molbuilder.runs import run_of
    from support.road import history_is_the_runs_own
    r = real_h2_layered
    for run in (r.attempt("coarse", 0), r.attempt("coarse", 1),
                r.attempt("medium", 0)):
        out = run_of(run).stdout
        assert out is not None, sorted(p.name for p in run.iterdir())
        history_is_the_runs_own(out, "H2")


def test_a_run_that_ended_on_its_own_is_not_followed(real_h2_layered):
    """The server's one answer to a viewer about a stage's newest run
    (`runstatus.run_answer`, `web/results.md` § 4.1): finished, and not live."""
    from molbuilder.jobset.materialize import latest_attempt
    from molbuilder.jobset.naming import stage_home
    from molbuilder.jobset.runstatus import run_answer
    from molbuilder.task import of as task_of
    b = real_h2_layered.bundle
    home = stage_home(b, task_of(b), "coarse")
    got = run_answer(str(latest_attempt(home.dir) / home.names.name(".fdf")))
    assert (got.get("state"), got.get("live")) == ("finished", False), got


# --------------------------------------------------------------------- #
#  The names on the card are the files on disk (job-contracts.md § 2.2)  #
# --------------------------------------------------------------------- #

def test_every_name_the_card_gives_a_stage_is_on_disk(real_h2_layered):
    """A launched stage's names for its prep, its launch and its run, and
    the stage prepared after it, are the files the road wrote
    (`job-contracts.md` § 2.2; `project-layout.md` § 5, the manifest).

    THE SILENT FAILURE: the Task setup card naming a file the road writes
    under another name -- the card points a person at a file that is not
    there, while every run goes on."""
    from support.road import card_written
    card_written([{"stage": "coarse", "moments": ["prep", "launch", "run"]},
                        {"stage": "medium", "moments": ["prep"]}],
                       real_h2_layered.bundle)


# --------------------------------------------------------------------- #
#  The run script's own dry run (running-a-job.md § 3.1, § 3.2, § 3.4)   #
# --------------------------------------------------------------------- #

def test_the_run_script_runs_the_stated_ranks_and_threads(real_h2_layered):
    """With no flag and no count in its shell, the run script resolves the
    ranks and threads stated at prep -- the last rung of each precedence
    (`running-a-job.md` § 3.1, § 3.2) -- and its `--dry-run` says each
    count's source (§ 3.4).

    THE SILENT FAILURE: a run script running a count of its own -- a
    default, the node's cores -- where the run card stated one, or its dry
    run naming the wrong source, so the person cannot check the line before
    a real run."""
    said = real_h2_layered.said["script dry run"]
    assert said.exit_code == 0, said.output
    _said(real_h2_layered, "script dry run",
          "MPI ranks    : 1   (source: stated at prep)",
          "OMP threads  : 1   (source: stated at prep)")


def test_a_flag_on_the_run_script_still_overrides_and_says_so(
        real_h2_layered):
    """`-np` typed on the run script wins over the stated count -- the
    highest rung of the precedence (`running-a-job.md` § 3.1) -- and its dry
    run says the flag was the source.

    THE SILENT FAILURE: the flag `jobset launch` hands the run script
    (§ 3.4) losing to the baked value, so a launch's counts never reach the
    engine."""
    said = real_h2_layered.said["script dry run -np 2"]
    assert said.exit_code == 0, said.output
    _said(real_h2_layered, "script dry run -np 2",
          "MPI ranks    : 2   (source: -np flag)")


def test_the_ranks_a_scheduler_grants_rule_the_run_said_by_name(
        real_h2_layered):
    """`scheduler.md` § 6a: what the scheduler tells a job reaches the run
    script in molbuilder's names, said once by the header prep wrote, before
    it starts the run script -- so the ranks SLURM granted, not the count
    stated at prep, are the run's, and its dry run says where the count came
    from (`running-a-job.md` § 3.1).

    MUTATION THIS MUST FAIL AGAINST: the header saying none of it, mapping
    it to another name, or saying it after it starts the run script."""
    step = "header dry run under a SLURM grant of 2 ranks"
    said = real_h2_layered.said[step]
    assert said.exit_code == 0, said.output
    _said(real_h2_layered, step,
          "MPI ranks    : 2   (source: MB_NTASKS (the ranks the scheduler "
          "granted))")


# --------------------------------------------------------------------- #
#  A benchmark run here (job-system.md § 6.0)                            #
# --------------------------------------------------------------------- #

def test_a_benchmark_walks_its_unlaunched_trials_passing_the_launched_over(
        real_h2_bench):
    """One trial launched by name; the benchmark's launch then passes it
    over by name and walks the rest in one walk, as a shelf does on a
    queue -- its walk, its log and its folder mark written, the launch in
    the ledger."""
    b = real_h2_bench.bundle
    _said(real_h2_bench, "launch the benchmark", "G0N1C1",
          "skipped -- already launched", "bench-group", "rides the group",
          "[ran]")
    launch = b / "01_coarse" / "bench" / "launch"
    for name in ("bench-group.run.sh", "bench-group.log", "calcdir.json"):
        assert (launch / name).is_file(), name
    assert "launch launched" in _decided(b)


def test_a_benchmarks_per_trial_bound_is_the_walks(real_h2_bench):
    """Asked for five minutes a trial (``--trial-timeout 5``: minutes,
    taken as given, nothing derived), the walk bounds each trial at 300 s,
    killed thirty seconds after -- the bound around whatever runs the trial
    -- read in the walk script prep wrote, the bound and the line it puts
    around each trial (`job-system.md` § 6.0, *A benchmark's walk*;
    `generator.md`, *The shelves*: `--trial-timeout MINUTES`).

    THE SILENT FAILURE: the bound read in another unit, or not put around
    the trial, so one trial that hangs holds the whole walk."""
    walk = (real_h2_bench.bundle / "01_coarse" / "bench" / "launch"
            / "bench-group.run.sh").read_text()
    for words in ("per-trial-bound=300s", "timeout -k 30 300 "):
        assert words in walk, words


@pytest.mark.parametrize("ranks", [1, 16], ids=["at the runs' ranks",
                                                "at more ranks"])
def test_a_stage_s_memory_need_is_what_its_finished_runs_held(
        real_h2_layered, ranks):
    """The memory a stage needs, in prep's answer -- the one entry both doors
    call, previewed, so nothing is written (`execution/job-request.md`
    § 3.1a): a finished run that held X at N ranks needs at most
    X · max(1, M/N) at M, every such bound holds, so the stage's need is the
    smallest of its finished runs', said in tenths of a GB rounded up --
    *at most* from the kernel's counter, *about* from the largest sample --
    and naming that run -- X the run's memory peak and N the ranks its wrapper
    launched, as the contract defines them: as the run's record states them,
    read through the door the Results tab reads (`runs.record_of`).  Sixteen
    ranks, so an H2 run's tens of MB scaled stand above the tenth of a GB
    the figure is said in."""
    import math
    from molbuilder import calculation
    from molbuilder.jobset.model import Resources
    from molbuilder.jobset.prep import prep_task
    from molbuilder.paths import attempt_name, attempts_in
    from molbuilder.runs import record_of, run_of, state_of
    bundle = real_h2_layered.bundle
    bounds, read_from = [], set()
    for n in attempts_in(bundle / "01_coarse"):
        run = run_of(bundle / "01_coarse" / attempt_name(n))
        st = state_of(run)
        comp = record_of(run, status=st)["computation"]
        if st.state == "finished":
            read_from.add(comp["memory"]["mem_peak_from"])
            bounds.append((comp["memory"]["mem_peak_gb"]
                           * max(1, ranks / comp["launch"]["ranks_asked"]),
                           f"01_coarse/{attempt_name(n)}"))
    assert len(bounds) == 3, bounds
    gb, run_dir = min(bounds)
    answer, = prep_task(calculation.open(bundle), "task", groups=[1],
                        target="this", allocation=Resources(mpi_np=ranks),
                        preview=True)
    need = answer.need.to_wire()
    assert (need["gb"], need["ranks"], need["run"]) == (
        math.ceil(round(gb * 10, 6)) / 10, ranks, run_dir)
    # AT MOST from the kernel's counter, ABOUT from the largest sample.
    word, = {"kernel counter": "at most"}.get(*read_from, "about"),
    assert need["line"].startswith(f"{word} {need['gb']} GB at {ranks} rank")
    assert f"{run_dir} on " in need["line"] and "finished" in need["line"]


def test_a_benchmarks_summary_says_each_trials_memory_as_its_card_does(
        real_h2_bench, monkeypatch):
    """`web/bench-summary.md` B2 and *what it used*; `job-system.md` § 7.1
    (composed once, shown twice): `summarize bench` prints each trial's peak
    memory in the words its bench card draws it in -- the one spelling of a
    size, GB 1024-based (`units.size_words`) -- and its machine as the card
    names it.  On a copy of the road's benchmark, so the shared one keeps
    no result file.  THE SILENT FAILURE (2.110.2's review, round 1): the
    table spelling the peak by its own rule -- *0.3 GB* in the terminal
    beside the card's *317.4 MB*."""
    from conftest import point_the_one_door_at
    from support.real_runs import copy_of
    from support.road import jobset, served
    copy = copy_of(real_h2_bench, "summarized", lambda _copy: None)
    point_the_one_door_at(copy.tree.parent, monkeypatch.setenv)
    bundle = copy.bundle
    page = served().get("/api/bench/summary?path="
                        f"{bundle / '01_coarse' / 'bench' / 'job-set.json'}")
    assert page.status_code == 200, page.get_data(as_text=True)[:300]
    cards = [c for c in page.get_json()["trials"] if c["metrics_words"]]
    assert cards, page.get_json()["trials"]
    r = jobset("summarize", "bench", "coarse", "--bundle", bundle)
    assert r.exit_code == 0, r.output
    rows = {}                         # each trial's table row, its first line
    for ln in r.output.splitlines():
        if ln.strip():
            rows.setdefault(ln.split()[0], ln)
    for card in cards:
        row = rows.get(card["label"])
        assert row is not None, (card["label"], r.output)
        assert card["metrics_words"]["mem_peak_gb"] in row, (card, row)
        assert card["machine_brief"] in row, (card, row)
        # ...the machine's memory in the same spelling: *48c 500 GB A100*.
        assert " GB " in card["machine_brief"], card["machine_brief"]


@pytest.mark.parametrize("fixture, folder", [
    ("real_h2_layered", "01_coarse"), ("real_h2_pyscf", "01_coarse"),
    ("real_water_vibration", "01_freq")],
    ids=["SIESTA optimization", "PySCF optimization", "PySCF vibration"])
def test_a_stages_line_says_what_its_run_holds(
        fixture, folder, request, monkeypatch):
    """A stage's one line must give its run's own numbers, or the person
    reads a wrong result off the ladder (`web/results.md` § 2.4).  Each
    calculation's ladder as the Results tab is served it, its stage's newest
    run: an optimization's steps and the force it aims at, the same numbers
    as the relaxation record a viewer makes of that run's output
    (`parse.contract.relaxation_of`); a free water's three modes, its Raman,
    which it was asked for, named and its infrared, which it was not, not.
    *Break:* the first geometry counted as a step; every phase named whether
    the result holds it or not."""
    from conftest import point_the_one_door_at
    from molbuilder.parse.contract import relaxation_of
    from support.road import served
    real = request.getfixturevalue(fixture)
    point_the_one_door_at(real.tree.parent, monkeypatch.setenv)
    got = served().get("/api/results/dir",
                       query_string={"path": str(real.bundle)}).get_json()
    row, = [s for s in got["ladder"]["stages"]
            if s["launch"] and s["dir"].endswith(folder)]
    line = row["result_line"]
    assert line, row
    if fixture == "real_water_vibration":
        assert line.startswith("3 modes"), line
        assert "Raman" in line and "infrared" not in line, line
        return
    want = relaxation_of(Path(row["opens"]["path"]), source="its output")
    steps, aimed = re.fullmatch(
        r"(\d+) steps?, forces below (\S+) eV/Å", line).groups()
    assert (int(steps), float(aimed)) == (
        want["n_steps"], pytest.approx(want["force_tolerance_ev_ang"],
                                       rel=1e-4)), (line, want)
