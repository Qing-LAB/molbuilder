"""The jobs a person retires and reads (`execution/job-system.md` § 6.0a,
*`molbuilder jobs log`*, *`forget` and `clean`*).

The person, 2026-12-18, on Sol: twelve job records an older molbuilder wrote,
which `jobs status` cannot ask about, said on every command for ever --
*"jobs clean time_stamp, with time_stamp meaning all finished/error record
before that is cleaned up"*, *"your forget is fine for individual id too"*;
and *"some times it is hard to explore and find the correct slurm err/log
files for each job"*.

The addresses are written by the job list's own constructors and writer
(`joblist.queue_job`, `run_here`, `write`), the launch record by the run
record's (`runrecord.write_launch`), as the one sender writes them; nothing
is asked of a scheduler -- a queue job whose cluster was not recorded is one
`jobs status` cannot ask about, which is the person's case.
"""
from __future__ import annotations

import dataclasses
import os

from click.testing import CliRunner


def _jobs(*args):
    from molbuilder.jobs_cli import jobs_group
    return CliRunner().invoke(jobs_group, [str(a) for a in args])


def _queue_job(tmp_path, job_id: str, *, launched_at: str, cluster=None):
    """A queue job's address, of a calculation folder of its own, its
    cluster unread when it went (an older molbuilder's)."""
    from molbuilder import joblist
    calc = tmp_path / f"calc-{job_id}"
    (calc / "01_coarse" / "run-0").mkdir(parents=True)
    job = dataclasses.replace(joblist.queue_job(
        job_id=job_id, cluster=cluster, calculation=calc,
        members={"coarse": {"run": "01_coarse/run-0"}}),
        launched_at=launched_at)
    joblist.write(job)
    return calc


def _on_file():
    from molbuilder import joblist
    return sorted(j.id for j in joblist.every() if isinstance(j, joblist.Job))


def test_forget_removes_a_job_status_cannot_ask_about(tmp_path):
    """`jobs forget <id>`: the address goes, on the person's word -- and
    nothing else: its run's folder stays; with nobody to ask, nothing goes.
    THE SILENT FAILURE: a job whose cluster was never read kept on the list
    for ever."""
    calc = _queue_job(tmp_path, "66232809", launched_at="2026-10-20T10:00:00Z")
    assert _on_file() == ["66232809"]
    unasked = _jobs("forget", "66232809")
    assert unasked.exit_code != 0 and _on_file() == ["66232809"], \
        unasked.output
    r = _jobs("forget", "66232809", "--yes")
    assert r.exit_code == 0, r.output
    assert _on_file() == []
    assert (calc / "01_coarse" / "run-0").is_dir()


def test_forget_refuses_a_job_still_going(tmp_path):
    """A job molbuilder sees still going is never forgotten: `forget`
    refuses it, naming `jobs stop`.  The job is a run here: this test's own
    process."""
    from molbuilder import joblist
    here = tmp_path / "calc-here"
    (here / "01_coarse" / "run-0").mkdir(parents=True)
    going = joblist.run_here(pid=os.getpid(), background=True,
                             calculation=here,
                             members={"coarse": {"run": "01_coarse/run-0"}})
    joblist.write(going)
    r = _jobs("forget", going.id, "--yes")
    assert r.exit_code != 0 and "jobs stop" in r.output, r.output
    assert _on_file() == [going.id]


def test_clean_removes_every_job_before_the_date_but_one_still_going(tmp_path):
    """`jobs clean <before>`: every job launched before the date that is not
    still going goes; one still going is kept and said, one launched after
    is untouched.  The job still going is a run here: this test's own
    process."""
    from molbuilder import joblist
    _queue_job(tmp_path, "65999920", launched_at="2026-10-01T10:00:00Z")
    _queue_job(tmp_path, "66027146", launched_at="2026-10-15T10:00:00Z")
    _queue_job(tmp_path, "70000001", launched_at="2026-12-15T10:00:00Z")
    here = tmp_path / "calc-here"
    (here / "01_coarse" / "run-0").mkdir(parents=True)
    going = dataclasses.replace(joblist.run_here(
        pid=os.getpid(), background=True, calculation=here,
        members={"coarse": {"run": "01_coarse/run-0"}}),
        launched_at="2026-10-10T10:00:00Z")
    joblist.write(going)
    r = _jobs("clean", "2026-11-01", "--yes")
    assert r.exit_code == 0, r.output
    assert _on_file() == sorted(["70000001", going.id]), r.output
    assert going.id in r.output and "still going" in r.output, r.output


def test_log_names_a_queue_jobs_files_and_shows_their_last_lines(tmp_path):
    """`jobs log <id>`: the scheduler's output and error files, where the
    job's run's launch record says the scheduler writes them, each path and
    its last lines; `--err` the one; and `jobs status` names both.  THE
    SILENT FAILURE: the person searching the folders for `slurm.<id>.err`."""
    from molbuilder.runrecord import write_launch
    calc = _queue_job(tmp_path, "66232804", launched_at="2026-12-18T10:00:00Z")
    run = calc / "01_coarse" / "run-0"
    write_launch(run, mode="submit", command=["sbatch", "job.sbatch"],
                 job_id="66232804",
                 scheduler={"kind": "slurm",
                            "stderr": "../launch/slurm.66232804.err"})
    launch = calc / "01_coarse" / "launch"
    launch.mkdir()
    (launch / "slurm.66232804.out").write_text(
        "".join(f"out line {i}\n" for i in range(50)))
    (launch / "slurm.66232804.err").write_text(
        "mpirun: not enough slots\n===== SIESTA exited with code 1 =====\n")
    r = _jobs("log", "66232804", "--lines", "3")
    assert r.exit_code == 0, r.output
    assert str(launch / "slurm.66232804.out") in r.output
    assert str(launch / "slurm.66232804.err") in r.output
    assert "out line 49" in r.output and "out line 46" not in r.output
    assert "SIESTA exited with code 1" in r.output
    err = _jobs("log", "66232804", "--err")
    assert "out line" not in err.output and "not enough slots" in err.output
    status = _jobs("status")
    assert str(launch / "slurm.66232804.out") in status.output, status.output
    assert str(launch / "slurm.66232804.err") in status.output, status.output


def test_clean_reads_the_date_in_this_machines_local_time(tmp_path,
                                                          monkeypatch):
    """`clean 2026-11-01` on a machine in Phoenix (UTC-7) is 07:00 UTC: a job
    launched at 05:00 UTC -- 31 October, 22:00 there -- goes, one at 08:00
    UTC stays."""
    import time
    monkeypatch.setenv("TZ", "America/Phoenix")
    time.tzset()
    try:
        _queue_job(tmp_path, "1", launched_at="2026-11-01T05:00:00Z")
        _queue_job(tmp_path, "2", launched_at="2026-11-01T08:00:00Z")
        r = _jobs("clean", "2026-11-01", "--yes")
        assert r.exit_code == 0, r.output
        assert _on_file() == ["2"], r.output
    finally:
        monkeypatch.delenv("TZ")
        time.tzset()


def test_clean_gives_an_ended_run_its_one_look_before_its_address_goes(
        tmp_path, monkeypatch):
    """A run left in the background and killed outright: `clean` reads the
    job's members before its address goes, as `status` does, so the run's
    ending is written and it reads *failed* -- and the ledger records the
    removal (`running-a-job.md` § 4.2; `job-system.md` § 6.0a).  THE SILENT
    FAILURE: the run reading *running* for ever, nothing left to ask."""
    from molbuilder.jobset.ledger import read
    from molbuilder.runs import concluded
    from support.road import (killed_outright, left_in_the_background,
                              prepared_here, until)
    bundle, run, names = prepared_here(tmp_path, monkeypatch, "sleep 60;")
    with left_in_the_background("task", "--stage", "coarse",
                                "--bundle", bundle) as job:
        until(lambda: (run / names.name(".runwrap.log")).is_file(),
              within=15, what="its start")
        killed_outright(job)
        r = _jobs("clean", "2100-01-01", "--yes")
    assert r.exit_code == 0, r.output
    assert job.id not in _on_file(), r.output
    assert concluded(run, names, base=bundle).state == "failed", r.output
    assert any(e["verb"] == "jobs clean" and e["decision"] == "forgotten"
               and e.get("job") == job.id for e in read(bundle))


def test_status_lists_every_job_past_one_whose_run_record_does_not_read(
        tmp_path):
    """A member whose `run.json` does not read is said in its words, and the
    jobs after it are listed -- `status` never stops at it (`job-system.md`
    § 6.0a: a file that does not read is said, with its path, and kept)."""
    first = _queue_job(tmp_path, "100", launched_at="2026-12-01T10:00:00Z")
    (first / "01_coarse" / "run-0" / "run.json").write_text("{ not json")
    _queue_job(tmp_path, "200", launched_at="2026-12-02T10:00:00Z")
    r = _jobs("status")
    assert r.exit_code == 0, r.output
    assert "queue job 100" in r.output and "queue job 200" in r.output, \
        r.output
    first_job = r.output[r.output.index("queue job 100"):
                         r.output.index("queue job 200")]
    assert "unreadable" in first_job, r.output


def test_log_says_a_file_not_written_yet_and_a_run_heres_folder(tmp_path):
    """A queue job still queued: its files are named, *not written yet*.  A
    run here writes no scheduler files: `log` names its run's folder."""
    from molbuilder import joblist
    from molbuilder.runrecord import write_launch
    calc = _queue_job(tmp_path, "300", launched_at="2026-12-18T10:00:00Z")
    write_launch(calc / "01_coarse" / "run-0", mode="submit",
                 command=["sbatch", "job.sbatch"], job_id="300",
                 scheduler={"kind": "slurm",
                            "stderr": "../launch/slurm.300.err"})
    queued = _jobs("log", "300")
    assert queued.exit_code == 0, queued.output
    assert "slurm.300.out" in queued.output and \
        "not written yet" in queued.output, queued.output
    here = tmp_path / "calc-here"
    (here / "01_coarse" / "run-0").mkdir(parents=True)
    job = joblist.run_here(pid=os.getpid(), background=True, calculation=here,
                           members={"coarse": {"run": "01_coarse/run-0"}})
    joblist.write(job)
    ran = _jobs("log", job.id)
    assert ran.exit_code == 0, ran.output
    assert str(here / "01_coarse" / "run-0") in ran.output, ran.output


def test_log_names_a_sequences_files_before_its_first_group_starts(tmp_path):
    """A sequence of groups sent as one queue job: until its first group's
    launch inside it adds a run, its address names none -- its files are
    where its own launch record says the scheduler writes (`job-system.md`
    § 6.0a).  THE SILENT FAILURE: a job that dies at its start, the one
    whose error file matters most, said to have recorded none."""
    from molbuilder import joblist
    from molbuilder.jobset.sequence import Record, record_path, write_record
    from molbuilder.runfiles import GroupNames
    calc = tmp_path / "calc-seq"
    (calc / "launch").mkdir(parents=True)
    names = GroupNames.of_sequence("chain", ["01_seed", "02_device"])
    groups = [{"number": 1, "stages": ["seed"]},
              {"number": 2, "stages": ["device"]}]
    write_record(record_path(calc, names), Record(
        groups=groups, mode="submit", command=["sbatch", "seq.sbatch"],
        placed_on=None, scheduler={"kind": "slurm", "outputs_in": "launch"},
        launched_at="2026-12-18T10:00:00Z", job_id="777"))
    joblist.write(joblist.queue_job(
        job_id="777", cluster=None, calculation=calc, members={},
        sequence={"name": names.stem, "groups": groups}))
    r = _jobs("log", "777")
    assert r.exit_code == 0, r.output
    assert str(calc / "launch" / "slurm.777.err") in r.output, r.output


def test_notify_switches_one_jobs_messages_off_and_on_in_its_runs(tmp_path):
    """`jobs notify <id> off|on` (`job-system.md` § 6.0a; the person,
    2026-12-18: "Is that for a selected job? That's what I need, not a
    global switch"): the switch the monitor looks at -- `notify-off` in the
    run's folder (`run-reports.md` § 3.0a) -- set in that job's run, taken
    away again; another job's run untouched."""
    calc = _queue_job(tmp_path, "400", launched_at="2026-12-18T10:00:00Z")
    other = _queue_job(tmp_path, "401", launched_at="2026-12-18T10:00:00Z")
    run = calc / "01_coarse" / "run-0"
    off = _jobs("notify", "400", "off")
    assert off.exit_code == 0, off.output
    assert (run / "notify-off").exists()
    assert not (other / "01_coarse" / "run-0" / "notify-off").exists()
    on = _jobs("notify", "400", "on")
    assert on.exit_code == 0, on.output
    assert not (run / "notify-off").exists()
