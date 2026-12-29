"""FIELD TEST -- `molbuilder jobs status` asks the target's own scheduler
about a job and says its state with the scheduler's reason for it
(`docs/process/testing.md` § 0, tier 2).

Goal: a job the scheduler took but holds says why, in the scheduler's own
words -- the scheduler decides, and its answer is shown (`execution/
scheduler.md` R6; `job-system.md` § 6.0a) -- asked alone, or read off the
account's own list of its jobs, which `jobs status` asks once for all
(`scheduler.md` § 6a) -- and a job it has forgotten reads as no longer
listed.  Read here, where a scheduler prints it: what it prints
is never assumed (user, 2026-10-06).  Nothing is submitted: the job asked
about is one the scheduler already holds, whoever's.

Run ON the target, with its record (`molbuilder jobset probe --write`):

    MOLBUILDER_FIELD_RECORD=<the record> "${CONDA_PREFIX:?}/bin/python" tools/testrun.py run field
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from conftest import FIELD_RECORD
from molbuilder.scheduler.queue import listed, standing
from molbuilder.scheduler.record import read_environment


#: Each kind's own words for *every job it lists in these states, with its
#: state and reason* -- the contract's (`scheduler.md` § 6a), never the
#: kinds file's, which is what this tests.
_LISTED = {"slurm": lambda states: ["--noheader", f"--states={states}",
                                    "--format=%i|%T|%r"]}
_WAITING = {"slurm": "PENDING"}
_ENDED = {"slurm": "COMPLETED,FAILED,TIMEOUT,CANCELLED,OUT_OF_MEMORY,"
                   "NODE_FAIL,PREEMPTED,BOOT_FAIL,DEADLINE"}


def _said(state, reason):
    """A state with the scheduler's reason for it, as `job-system.md`
    § 6.0a says it; a reason SLURM gives as ``None`` is none."""
    return state if reason in ("", "None") else f"{state} ({reason})"


def _rows(scheduler, states, job=None, user=None):
    """``[(id, state, reason)]`` of the jobs the scheduler lists in
    ``states`` -- whoever's, or ``job`` alone, or ``user``'s.  A REASON MAY
    HOLD SPACES ("ReqNodeNotAvail, Reserved for maintenance"): split on the
    bar only."""
    words = (_LISTED[scheduler.kind](states)
             + ([f"--jobs={job}"] if job else [])
             + ([f"--user={user}"] if user else []))
    out = subprocess.run([scheduler.query, *words], capture_output=True,
                         text=True, timeout=60).stdout.splitlines()
    return [tuple(x.strip() for x in r.split("|", 2))
            for r in out if r.strip()]


def _settled(scheduler, states, read, user=None):
    """``(the scheduler's own row, what ``read`` gave)`` for one job it
    lists in ``states`` -- whoever's, or ``user``'s -- its row asked just
    before and just after ``read`` and equal, so a job whose state or
    reason moved between is asked again (an array's range rows are not one
    job and are passed over); ``None`` when it lists none, or none held
    still."""
    for _try in range(3):
        rows = [r for r in _rows(scheduler, states, user=user)
                if "[" not in r[0] and "_" not in r[0]]
        if not rows:
            return None
        job = rows[0][0]
        before = _rows(scheduler, states, job)
        got = read(job)
        after = _rows(scheduler, states, job)
        if before and before == after:
            return before[0], got
    return None


@pytest.fixture(scope="module")
def scheduler():
    env = read_environment(FIELD_RECORD)
    assert env is not None, f"{FIELD_RECORD} does not read as a machine record"
    if not env.kind.queue:
        pytest.skip("a machine with no scheduler holds no job")
    assert env.scheduler.query and Path(env.scheduler.query).is_file(), (
        f"the record's query command, {env.scheduler.query}, is not here: "
        f"run this on the machine {FIELD_RECORD.name} describes")
    return env.scheduler


def _asked_alone(scheduler, tmp_path, monkeypatch):
    """A job read by its kind's `listed` query, asked alone -- whoever's:
    ``(the account it must be, or None; the reader)``."""
    return None, lambda job: listed(scheduler, job)


def _read_off_the_accounts_list(scheduler, tmp_path, monkeypatch):
    """A job read as `jobs status` reads one (`joblist.listed_now`), on an
    address made as the one sender makes it (`joblist.queue_job`) for a
    calculation prepared here -- the account's own job, which its list
    holds."""
    import getpass
    from molbuilder import joblist
    from molbuilder.scheduler.queue import cluster
    from support.road import prepared_on_the_target
    calc = prepared_on_the_target(tmp_path, monkeypatch,
                                  read_environment(FIELD_RECORD), "H2listed")
    here = cluster(scheduler)
    # THE NAMED NEED (`process/testing.md` § 3b): the ten-second rule would
    # answer `_settled`'s retry, after a job's row moved, from its first
    # read -- so every read here asks anew.
    monkeypatch.setattr(joblist, "_ASKED_TTL_S", 0.0)

    def read(job):
        return joblist.listed_now(joblist.queue_job(
            job_id=job, cluster=here, calculation=calc, members={}))
    return getpass.getuser(), read


@pytest.mark.parametrize("reader", [_asked_alone, _read_off_the_accounts_list],
                         ids=["listed", "the account's own list"])
def test_a_job_the_scheduler_holds_says_its_state_and_why(
        scheduler, reader, tmp_path, monkeypatch):
    user, read = reader(scheduler, tmp_path, monkeypatch)
    seen = _settled(scheduler, _WAITING[scheduler.kind], read, user=user)
    if seen is None:
        pytest.skip("the scheduler holds no waiting job that held still"
                    + (f" of {user}'s" if user else ""))
    (job, state, reason), got = seen
    assert got == (True, _said(state, reason)), job
    if user is not None:
        # READ OFF THE ACCOUNT'S LIST, not asked alone: the list holds it.
        from molbuilder.joblist import the_accounts_jobs
        mine = the_accounts_jobs(scheduler)
        assert job in [j["id"] for j in (mine or {}).get("jobs", ())], mine


def test_a_job_the_scheduler_lists_ended_says_how_it_ended(scheduler):
    seen = _settled(scheduler, _ENDED[scheduler.kind],
                    lambda job: listed(scheduler, job))
    if seen is None:
        pytest.skip("the scheduler lists no ended job that held still")
    (job, state, reason), got = seen
    assert got == (False, _said(state, reason)), job


def test_a_job_the_scheduler_lists_ended_no_longer_stands(scheduler):
    """Both readers agree: the job's standing, which the Results ladder shows,
    does not call a job listed that `jobs status` says has ended."""
    seen = _settled(scheduler, _ENDED[scheduler.kind],
                    lambda job: standing(scheduler, job))
    if seen is None:
        pytest.skip("the scheduler lists no ended job that held still")
    (job, _state, _reason), got = seen
    assert got == {"listed": False}, job


def test_a_job_the_scheduler_has_forgotten_is_no_longer_listed(scheduler):
    assert listed(scheduler, "999999999") == (False, "")
