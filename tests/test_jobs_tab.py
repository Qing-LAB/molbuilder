"""The Jobs tab's routes -- a launch through the one entry, and a cancel
(`web/tabs.md` § 4a; `web/web-api.md` § 4, *Jobs*).

PINS: `execution/job-system.md` § 6.0, *From the Jobs tab* -- the plan, then
the send, two requests: nothing written by the plan, the ledger included;
Send sends the plan shown, the question's *yes*, and refuses one the folder
no longer makes (R-L22); a run sent from the tab goes to the background,
always.  § 6.0a and `execution/scheduler.md` § 6a -- a cancel's first call
shows the line it will run, and its second runs the record's cancel; the
read after it asks the scheduler anew.

The scheduler's submit, query and cancel commands are stand-ins where the
machine's record says each is, off PATH, that write each call down -- the
submit and the query refusing it, the cancel taking it without a word
(`support.road.a_machine_with_queues`); a run here runs a script
that sleeps (`support.road.prepared_here`).  Every route asks the gate on
running code here, so the supervisor it asks for is stood in
(`support.road.a_supervisor_here`).  Nothing here launches an engine.
"""
from __future__ import annotations

import os

import pytest

from support.road import (a_machine_with_queues, a_supervisor_here,
                          calls_made, cancels_made, described, killed_outright,
                          prep_groups, prepared_here, queries_made,
                          read_request, road_tree, sbatch_line, two_queues,
                          write_request)


def _ledger(bundle):
    """The calculation's decisions, as its one reader reads them."""
    from molbuilder.jobset import ledger
    return ledger.read(bundle)


def _launch(client, bundle, **body):
    """One request of the tab's launch -- ``plan: true`` its plan, else its
    Send -- for group 1 of ``bundle``: the answer's status and body."""
    r = client.post("/api/jobs/launch",
                    json=dict({"dest": str(bundle), "group": 1}, **body))
    return r.status_code, r.get_json()


def _queue(allocation_domain: str) -> dict:
    """The calculation's allocation on the record's queue
    ``allocation_domain``: a wall within `debug`'s and a memory, as a run on
    a scheduler states them (`architecture.md` § 5.2)."""
    return {"domain": allocation_domain, "time": "0-00:10:00", "mem": "8G"}


@pytest.mark.parametrize("between", ["unchanged", "prepared again"])
def test_send_sends_the_plan_shown_and_refuses_one_the_folder_no_longer_makes(
        web_client, tmp_path, monkeypatch, between):
    """A Send from the Jobs tab sends the plan it showed and refuses one the
    folder no longer makes, so a queue slot is never spent on a plan nobody
    saw (`job-system.md` § 6.0, *From the Jobs tab*; R-L22).  The plan
    itself sends nothing and writes nothing, the ledger included; the Send
    of the plan shown is one call of the record's submit, its line the one
    shown, and the question with its *yes* written as at the terminal.
    Prepared again for the other queue between the two, the Send is refused
    in R-L22's words, and nothing is sent."""
    calls = a_machine_with_queues(tmp_path, monkeypatch, two_queues())
    bundle = described(road_tree(tmp_path, monkeypatch),
                       allocation=_queue("debug"))
    prep_groups(bundle, 1)
    a_supervisor_here(monkeypatch)
    before = _ledger(bundle)
    st, plan = _launch(web_client, bundle, mode="submit", plan=True)
    assert calls_made(calls) == [] and _ledger(bundle) == before, plan
    assert st == 200, plan
    if between == "prepared again":
        request = read_request(bundle)
        request["allocation"] = _queue("htc")
        write_request(bundle, request)
        prep_groups(bundle, 1)
    written = len(_ledger(bundle))
    st, sent = _launch(web_client, bundle, mode="submit",
                       plan_id=plan["plan_id"])
    if between == "prepared again":
        assert st == 400, sent
        assert "the folder changed since this launch was planned" \
            in sent["error"], sent
        assert calls_made(calls) == [], calls_made(calls)
        return
    (_where, argv), = calls_made(calls)
    assert argv == sbatch_line("\n".join(plan["shown"]))[1:], (argv, plan)
    asked = [(e["decision"], e.get("answer"))
             for e in _ledger(bundle)[written:]]
    assert ("question", "yes") in asked, asked


def test_a_run_sent_from_the_tab_goes_on_in_a_session_of_its_own(
        web_client, tmp_path, monkeypatch):
    """A run sent from the Jobs tab is left in the background, leading a
    session of its own, so Send answers while it runs and the server's
    terminal cannot end it (`job-system.md` § 6.0, *From the Jobs tab*).
    The run's script sleeps a minute before anything else; the Send's answer
    comes back while it still goes."""
    from molbuilder.joblist import every, find, going_here
    bundle, _run, _names = prepared_here(tmp_path, monkeypatch, "sleep 60;")
    a_supervisor_here(monkeypatch)
    st, plan = _launch(web_client, bundle, mode="direct", plan=True)
    assert st == 200, plan
    try:
        st, sent = _launch(web_client, bundle, mode="direct",
                           plan_id=plan["plan_id"])
        assert st == 200, sent
        job = find(sent["job"])
        assert going_here(job), (sent, job)
        assert os.getsid(job.pid) == job.pid, "the run leads no session"
    finally:
        for job in every():
            if going_here(job):
                killed_outright(job)


def test_a_cancel_runs_the_records_cancel_for_that_job_on_its_second_call_only(
        web_client, tmp_path, monkeypatch):
    """A Cancel asked of the Jobs tab runs nothing on its first call and the
    record's cancel for that job on its second, so a misclick never ends a
    queue job molbuilder did not launch (`job-system.md` § 6.0a;
    `web/tabs.md` § 4a).  The first call names the line it will run; the
    second runs it -- the record's cancel, with that job's id -- and THE
    READ AFTER IT ASKS ANEW, so the list shows what the act did, never the
    scheduler's answer of a moment before (`job-system.md` § 6.0a, *Asked
    once for all*).  THE FAILURE (found 2026-12-28, the Jobs tab's
    independent review): the list read at once after a Cancel or a queue
    job's Stop was answered from the ten seconds' answers, the job still
    waiting and its Stop offered again."""
    calls = a_machine_with_queues(tmp_path, monkeypatch, two_queues())
    a_supervisor_here(monkeypatch)
    web_client.get("/api/jobs")
    asked = len(queries_made(calls))
    url = "/api/jobs/queue/4242/cancel"
    r = web_client.post(url, json={"dry": True})
    shown = r.get_json()
    assert r.status_code == 200, shown
    assert cancels_made(calls) == [], cancels_made(calls)
    assert shown["shown"][0].split()[1:] == ["4242"], shown
    web_client.post(url, json={})
    (_where, argv), = cancels_made(calls)
    assert argv == ["4242"], argv
    web_client.get("/api/jobs")
    assert len(queries_made(calls)) == asked + 1, queries_made(calls)
