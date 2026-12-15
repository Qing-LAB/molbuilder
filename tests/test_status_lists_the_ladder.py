"""`jobset status` lists the description's ladder -- through the road:
`molbuilder describe`, the Task-setup save, `prep`, `status`, the Results tab.

PINS: ``docs/execution/job-system.md`` § 5.3 (the table is the description's
ladder: every stage with its number from the moment `molbuilder describe`
writes it, the ones not prepared yet as `ready` or `waiting`, a disabled
one never the stage to resume from; `status <stage>` is a stage in full --
its deck, what it declares, its resources) and ``docs/web/results.md``
§ 2.4 (the Results tab's ladder is `jobset_status`'s answer).

PREVENTS, each read in the code before 2026-10-01:

* `status` refusing a described calculation until its first prep, and listing
  only the stages prepared so far -- while the Results tab listed all of them,
  having composed the ladder itself;
* a stage disabled in the description named as the stage to resume from;
* the deck, carry set and resources behind a second verb, `plan`, that
  listed the same ladder from the same file.

Nothing here launches an engine.
"""
from __future__ import annotations

import json
from contextlib import contextmanager

import pytest



def _row(output, name):
    """The status table's row for ``name``: ``[seq, stage, group, attempt, state,
    ...]``."""
    return next(ln.split() for ln in output.splitlines()
                if ln.split()[1:2] == [name])


def _steps(output):
    """`status`'s next step, one entry a group: ``[group 1's words and
    lines, group 2's, ...]``."""
    steps = output.split("each group, and what is next:\n", 1)[1]
    return steps.split("\n  group ")


def test_status_answers_what_it_cannot_read_and_where_it_was_asked(
        tmp_path, monkeypatch):
    """A template prep would refuse is said in the table's last line, never
    a traceback; a stage renamed in case only keeps its prepared job; asked
    from inside one of its stage folders, `status` names the calculation it
    belongs to.

    MUTATIONS THIS MUST FAIL AGAINST: the continuation door raising (a
    traceback); stages joined to jobs by exact name; a stage folder told to
    run `molbuilder describe`."""
    from support.road import (described, jobset, read_request, road_tree,
                              save_both)
    bundle = described(road_tree(tmp_path, monkeypatch))

    template = next(bundle.glob("*.template.toml"))
    kept = template.read_text()
    template.write_text("this is not a template [\n")
    r = jobset("status", "--bundle", bundle)
    assert r.exit_code == 0 and r.exception is None, r.output
    assert "group 1  coarse" in r.output, r.output
    assert "waits before it can be prepared" in r.output, r.output
    assert "continues from cannot be read" in r.output, r.output
    template.write_text(kept)

    assert jobset("prep", "task", "--group", "1", "--bundle", bundle,
                  "--target", "this").exit_code == 0

    task = json.loads((bundle / "task.json").read_text())
    task["stages"][0]["name"] = "COARSE"
    r = save_both(bundle, task, read_request(bundle))
    assert r.status_code == 200, r.get_json()
    r = jobset("status", "--bundle", bundle)
    assert r.exit_code == 0, r.output
    assert _row(r.output, "COARSE")[4] == "pending", r.output

    r = jobset("status", "--bundle", bundle / "01_coarse")
    assert r.exit_code != 0, r.output
    assert "is a folder of the calculation at" in r.output, r.output
    assert "molbuilder describe" not in r.output, r.output


def test_status_ends_with_each_groups_next_step(tmp_path, monkeypatch):
    """`job-system.md`, *The task*, *The next step*: `status` ends with every
    group, where it stands and the line that moves it, the first group not
    finished the next.  A described ladder: its first group not prepared,
    its line `prep task --group 1`; prepared, ready to launch, its line the
    launch of group 1 -- the groups after it not prepared, with no line.
    The silent failures: a person told no next line after a prep, or the
    line of a group whose turn has not come."""
    from support.road import described, jobset, road_tree
    bundle = described(road_tree(tmp_path, monkeypatch))
    r = jobset("status", "--bundle", bundle)
    assert r.exit_code == 0, r.output
    first, *rest = steps = _steps(r.output)
    assert "not prepared -- next:" in first, steps
    assert "prep task --group 1 --bundle" in first, steps
    assert rest and all("next" not in g and "jobset" not in g
                        for g in rest), steps
    assert jobset("prep", "task", "--group", "1", "--bundle", bundle,
                  "--target", "this").exit_code == 0
    r = jobset("status", "--bundle", bundle)
    first, *rest = steps = _steps(r.output)
    assert "ready to launch -- next:" in first, steps
    assert "launch task --group 1" in first, steps
    assert rest and all("not prepared" in g and "jobset" not in g
                        for g in rest), steps


@contextmanager
def _sent_to_a_queue(calc, run, *, from_here: bool = True):
    """``run`` of ``calc`` recorded as sent to a queue, job 4242, as the one
    sender writes it for a job its scheduler took (`submit._go`): the run's
    launch record (`runrecord.write_launch`) and the job's address
    (`joblist.queue_job`, `write`) -- or, sent from another machine
    (``from_here`` false), the launch record alone, and ``None``.  The road
    to a queue is refused in the basic suite -- no scheduler text is
    fabricated -- so the product's own writers write the records the doors
    read, as `test_a_sent_run_the_scheduler_forgot.py` does."""
    from molbuilder import joblist
    from molbuilder.runrecord import RunRef, write_launch
    write_launch(run, mode="submit", command=["sbatch", "x.sbatch"],
                 job_id="4242",
                 placed_on={"domain": "public", "partition": "public",
                            "qos": "public", "time": "0-00:05:00",
                            "mem": None},
                 scheduler={"kind": "slurm", "stderr": None})
    if not from_here:
        yield None
        return
    job = joblist.queue_job(job_id="4242", cluster=None, calculation=calc,
                            members={"coarse": {"run": str(RunRef.at(calc,
                                                                     run))}})
    joblist.write(job)
    yield job


#: How the stage's run goes, and whether `molbuilder jobs stop` stops it
#: (`job-system.md` § 6.0a): left in the background, or a queue job, yes;
#: waited on at its terminal, stopped there; a job no address on this
#: machine names, ``None`` -- none to name.
_GOING = {
    "left in the background": (
        lambda road, calc, run: road.left_in_the_background(
            "task", "--stage", "coarse", "--bundle", calc), True),
    "waited on at a terminal": (
        lambda road, calc, run: road.waited_on_at_a_terminal(
            "task", "--stage", "coarse", "--bundle", calc), False),
    "sent to a queue": (
        lambda road, calc, run: _sent_to_a_queue(calc, run), True),
    "sent from another machine": (
        lambda road, calc, run: _sent_to_a_queue(calc, run, from_here=False),
        None),
}


@pytest.mark.parametrize("how", list(_GOING))
def test_a_group_whose_job_is_going_names_its_job_and_the_lines_that_act_on_it(
        how, tmp_path, monkeypatch):
    """`job-system.md`, *The next step* (a run queued or running) and § 6.0a:
    a group whose job, launched from this machine, holds its run says *in
    job N, let it finish* -- N the id on file -- the lines under it
    `molbuilder jobs status` and, for a run left in the background or a
    queue job, `molbuilder jobs stop N`; a run waited on at its terminal is
    stopped there, so `jobs status` alone; a job no address here names, the
    words alone and `status`.  The road: `coarse` prepared here and
    launched, left going or waited on at a terminal of its own while
    `status` is asked from another (no engine runs); or recorded as sent to
    a queue, from here or from another machine.  THE SILENT FAILURE: a person told only to ask `status` again,
    with nothing naming the job or the verb that stops it -- or offered a
    stop that verb refuses."""
    import support.road as road
    going, stops_here = _GOING[how]
    calc, run, _names = road.prepared_here(tmp_path, monkeypatch,
                                           "sleep 60;")
    with going(road, calc, run) as job:
        r = road.jobset("status", "--bundle", calc)
    assert r.exit_code == 0, r.output
    first = _steps(r.output)[0]
    head, *lines = [ln.strip() for ln in first.splitlines()]
    if job is None:
        assert head.endswith("queued, let it finish -- next:") \
            and "in job" not in head, first
        assert [ln.split(" --bundle")[0] for ln in lines] == [
            f"{road.TYPED} jobset status"], first
        return
    assert head.endswith(f"in job {job.id}, let it finish -- next:"), first
    assert lines == [f"{road.TYPED} jobs status"] + (
        [f"{road.TYPED} jobs stop {job.id}"] if stops_here else []), first


def test_a_stage_put_into_a_group_that_has_run_is_offered_no_prep_refused(
        tmp_path, monkeypatch, web_client):
    """`job-system.md`, *The task* (a launched group's members are fixed;
    R-P5): `coarse` prepared here and launched, its run ended badly; a
    stage `extra` then put into its group, as Task setup's Save writes it,
    and the group after it prepared.  `status`'s step for the group offers
    no prep its own refusal refuses -- it says the group rule's way on, each
    way with its lines, the start from the beginning's included -- and
    `prep task` naming no group says why none is offered, never that each
    is prepared.  THE SILENT FAILURE: `status` offering `prep task --group
    1`, which prep refuses, and its last way on ending with no line under
    it; prep claiming every group prepared while one is held."""
    from support.road import (group_words, jobset, left_in_the_background,
                              prepared_here, read_request, save_both)
    calc, _run, _names = prepared_here(tmp_path, monkeypatch, "sleep 60;")
    with left_in_the_background("task", "--stage", "coarse", "--bundle",
                                calc):
        pass
    task = json.loads((calc / "task.json").read_text())
    req = read_request(calc)
    task["stages"].insert(1, {"name": "extra",
                              "overrides": {"restart": "clean"}})
    task["varies"] = sorted(set(task["varies"]) | {"restart"})
    req["stages"]["extra"] = {**req["stages"]["coarse"], "group": 1}
    saved = save_both(calc, task, req, web_client)
    assert saved.status_code == 200, saved.get_json()
    r = jobset("prep", "task", *group_words(calc, "medium"), "--bundle",
               calc, "--target", "this")
    assert r.exit_code == 0, r.output
    r = jobset("status", "--bundle", calc)
    assert r.exit_code == 0, r.output
    (step,) = [s for s in _steps(r.output)
               if s.lstrip().startswith(("1  coarse", "group 1  coarse"))]
    words = " ".join(step.split())
    assert "a launched stage is prepared again for its job request" \
        not in words, step
    assert "give `extra` a group of its own" in words, step
    tail = step.split("or, to form the group anew")[1]
    assert "checkpoint save" in tail and "checkpoint restore" in tail \
        and "prep task --group 1" in tail, step
    r = jobset("prep", "task", "--bundle", calc, "--target", "this")
    said = " ".join(r.output.split())
    assert r.exit_code != 0, r.output
    assert ("it offers no group -- each is prepared, or not offered as said "
            "below") in said, r.output
    assert "group 1 is not offered:" in said, r.output


def test_a_launched_run_says_what_it_continued_from_on_the_results_tab(
        tmp_path, monkeypatch, web_client):
    """`job-system.md` § 5.4, *One place on each surface*: the Run panel's
    *Continued from* row -- its none sentence the one composer's
    (`runrecord.no_run_said`) -- for a first stage's run, which continued
    from no run: the record the Results tab serves for the run states it
    (`results.md` § 3a).  `coarse` is prepared on the road and launched,
    left going (no engine runs).  THE SILENT FAILURE: the record's field
    list cutting the sentence, the row left empty."""
    from support.road import left_in_the_background, prepared_here
    calc, run, _names = prepared_here(tmp_path, monkeypatch, "sleep 60;")
    with left_in_the_background("task", "--stage", "coarse", "--bundle",
                                calc):
        got = web_client.get("/api/results/dir",
                             query_string={"path": str(run)})
    assert got.status_code == 200, got.get_json()
    launch = got.get_json()["record"]["computation"]["launch"]
    assert launch.get("continued_from") is None, launch
    assert launch.get("continued_from_none") == (
        "no run -- the calculation's structure"), launch
