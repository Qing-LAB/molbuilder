"""FIELD TEST -- the run door asks the scheduler about a sent run where this
machine sent its job, and writes down a job it no longer lists
(`docs/process/testing.md` § 0, tier 2).

Goal: a sent run whose job the scheduler has forgotten reads `failed` --
*the scheduler no longer listed job N (asked on <its cluster> at …)* -- the
first time its state is asked on the machine that sent it, by the one rule
`molbuilder jobs` asks by (`joblist.address_of`, `asked_here`), and the
answer is written into the run's launch record; a run no address on this
machine names is left as its folder says; a job the account's own list does
not hold -- one sent just after that list was asked -- is asked alone, never
read as ended (`job-system.md` § 6.0a, *Asked once for all*).  Contract: `execution/
running-a-job.md` § 4.2, *Asked once, written once*; `job-system.md`
§ 6.0a.  Nothing is submitted: the launch record and the address are
written by the product's own writers (`runrecord.write_launch`,
`joblist.queue_job`) for an id the scheduler has forgotten, or for another
account's job it holds waiting, and what the scheduler answers is read here, where it answers (user, 2026-10-06).

PREVENTS: Sol's job 66232804, cancelled, reading *queued* on the Results
tab for ever (2026-10-22) -- the check asked whether this server's record
named the machine the calculation's copy names, and a probed record names
none.

Run ON the target, with its record (`molbuilder jobset probe --write`):

    MOLBUILDER_FIELD_RECORD=<the record> "${CONDA_PREFIX:?}/bin/python" tools/testrun.py run field
"""
from __future__ import annotations

from pathlib import Path

import pytest

from conftest import FIELD_RECORD
from molbuilder.scheduler.record import read_environment


#: An id no scheduler holds -- one it has forgotten, as
#: `test_the_queue_says_why.py` asks it.
_FORGOTTEN = "999999999"

#: Each kind's own words for *every job it lists waiting, with whose it is*
#: -- the contract's (`scheduler.md` § 6a), never the kinds file's.
_WAITING_WHOSE = {"slurm": ["--noheader", "--states=PENDING",
                            "--format=%i|%u"]}


def _waiting_for_another_account(scheduler):
    """A job the scheduler holds waiting for an account other than this
    one -- one the account's own list does not hold, as a job sent just
    after that list was asked is not -- or ``None`` where it holds none
    (an array's range rows are not one job, and are passed over)."""
    import getpass
    import subprocess
    out = subprocess.run([scheduler.query, *_WAITING_WHOSE[scheduler.kind]],
                         capture_output=True, text=True,
                         timeout=60).stdout.splitlines()
    rows = [tuple(x.strip() for x in r.split("|", 1)) for r in out
            if r.strip()]
    return next((job for job, user in rows if user != getpass.getuser()
                 and "[" not in job and "_" not in job), None)


@pytest.fixture
def sent(request, tmp_path, monkeypatch):
    """An H2 stage prepared on this machine, the target, its coarse run --
    the run folder prep opened (`materialize.latest_attempt`) -- recorded as
    sent to the queue as job :data:`_FORGOTTEN`, or the job the test's
    parameter finds on the scheduler, and the job's address kept as the one
    sender keeps it."""
    env = read_environment(FIELD_RECORD)
    assert env is not None, f"{FIELD_RECORD} does not read as a machine record"
    if not env.kind.queue:
        pytest.skip("a machine with no scheduler holds no job")
    assert env.scheduler.query and Path(env.scheduler.query).is_file(), (
        f"the record's query command, {env.scheduler.query}, is not here: "
        f"run this on the machine {FIELD_RECORD.name} describes")
    found = getattr(request, "param", None)
    job_id = found(env.scheduler) if found is not None else _FORGOTTEN
    if job_id is None:
        pytest.skip("the scheduler holds no job waiting for another account")
    # THIS MACHINE IS THE TARGET: its record, as the probe wrote it.
    from support.road import prepared_on_the_target
    flat = prepared_on_the_target(tmp_path, monkeypatch, env, "H2sent")
    from molbuilder import joblist
    from molbuilder.jobset.materialize import latest_attempt
    from molbuilder.jobset.naming import stage_home
    from molbuilder.runrecord import RunRef, write_launch
    from molbuilder.scheduler.queue import cluster
    from molbuilder.task import of as task_of
    home = stage_home(flat, task_of(flat), "coarse")
    run = latest_attempt(home.dir)
    write_launch(run, mode="submit",
                 command=[env.scheduler.submit or "sbatch", "x.sbatch"],
                 job_id=job_id,
                 placed_on={"domain": None, "partition": None, "qos": None,
                            "time": "0-00:05:00", "mem": None},
                 scheduler={"kind": env.scheduler.kind, "stderr": None})
    member = {"run": str(RunRef.at(flat, run))}
    joblist.write(joblist.queue_job(
        job_id=job_id, cluster=cluster(env.scheduler),
        calculation=flat, members={"coarse": member}))
    return flat, run, home.names, env


def test_a_forgotten_job_is_written_down_where_this_machine_sent_it(sent):
    from molbuilder.runrecord import launch_record
    from molbuilder.runs import concluded
    from molbuilder.scheduler.queue import cluster
    flat, run, names, env = sent
    st = concluded(run, names, base=flat)
    assert st.state == "failed", st
    assert (f"the scheduler no longer listed job {_FORGOTTEN}"
            in st.detail), st.detail
    rec = launch_record(run)["ended"]
    assert rec["listed"] is False and rec["said"] == "", rec
    assert rec["asked_on"] == cluster(env.scheduler), rec


def test_a_job_no_address_here_names_is_not_asked(sent):
    from molbuilder import joblist
    from molbuilder.runrecord import launch_record
    from molbuilder.runs import concluded
    flat, run, names, _env = sent
    joblist.forget(joblist.find(_FORGOTTEN))
    st = concluded(run, names, base=flat)
    assert (st.state, st.detail) == ("queued", f"queued as job {_FORGOTTEN}")
    assert launch_record(run)["ended"] is None


@pytest.mark.parametrize("sent", [_waiting_for_another_account],
                         indirect=True, ids=["another account's waiting job"])
def test_a_job_the_accounts_list_does_not_hold_is_asked_alone(sent):
    """A job the account's list does not hold is asked alone and read as
    the scheduler says, so a job sent just after the list was asked is never
    written down as ended (`job-system.md` § 6.0a, *Asked once for all*).
    The job stands in for one sent just after the account's list was asked:
    a job the scheduler holds waiting, another account's, which that list
    does not hold.  Nothing is submitted.  The run reads as queued, nothing
    is written into its launch record, and its address is kept."""
    from molbuilder import joblist
    from molbuilder.runrecord import launch_record
    from molbuilder.runs import concluded
    flat, run, names, _env = sent
    job_id = launch_record(run)["job_id"]
    st = concluded(run, names, base=flat)
    assert st.state == "queued", st
    assert launch_record(run)["ended"] is None, launch_record(run)["ended"]
    assert joblist.find(job_id) is not None, job_id
