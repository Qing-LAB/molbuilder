"""Task setup's records as edited, judged by the server before a Save
(`web/task-setup.md` § 2.3; `web/web-api.md`, `POST /api/task-setup/prep-plan`):
what Save would refuse, the preflight's findings, each stage's launch line,
each name the rule refuses, each stage's group -- said, never a failure,
so Save refuses nothing the page has not said.  The page sends the editor's
texts, as Save does.  (A file of another version, at Task setup's folder and
its Save: `test_a_file_that_does_not_read.py`.)

THE SILENT FAILURES: the edited answer failing (HTTP 500) on a value a
person types, so the page says only that the server could not answer; a
Save refused in words the page never said -- a hand edit that does not
parse among them.

Each calculation is the road's, as `molbuilder describe` writes it
(`support.road.described`): SIESTA's H2 optimization, its shipped ladder.
"""
from __future__ import annotations

import json

import pytest

from support.road import (described, left_in_the_background, prepared_here,
                          read_as, road_tree)


def _records(calc):
    """The description and the job request as the folder holds them -- what
    the page holds before an edit."""
    return (json.loads((calc / "task.json").read_text()),
            json.loads((calc / "job-request.json").read_text()))


def _text(record) -> str:
    """A record as the editor holds it: its text -- a record, or text a
    hand edit left as it is."""
    return record if isinstance(record, str) else json.dumps(record, indent=2)


def _judged(client, calc, task, request):
    """The edited answer for ``task`` and ``request`` in ``calc``, as the
    page asks it, the editor's texts: ``(status, body)``."""
    got = client.post("/api/task-setup/prep-plan", json={
        "text": _text(task), "request_text": _text(request),
        "dest": str(calc)})
    return got.status_code, got.get_json()


def _saved(client, calc, task, request):
    """Save of ``task`` and ``request`` in ``calc``, as the page sends it:
    ``(status, body)``."""
    got = client.post("/api/task-setup/save", json={
        "dest": str(calc), "text": _text(task),
        "request_text": _text(request),
        "read_as": read_as(calc, client)})
    return got.status_code, got.get_json()


@pytest.fixture
def calc(tmp_path, monkeypatch):
    return described(road_tree(tmp_path, monkeypatch))


def test_what_save_would_refuse_is_said_before_the_click(web_client, calc):
    """The calculation renamed in the editor (§ 9a), its run id with it:
    Save refuses it -- another calculation than the folder's, its template
    another's name; the edited answer says the same words before the click
    (`refusal`), nothing written."""
    task, request = _records(calc)
    task["run"]["name"] = "H2other"
    task["run"]["id"] = task["run"]["id"].replace("H2_", "H2other_", 1)
    status, said = _judged(web_client, calc, task, request)
    assert status == 200, said
    on_disk = (calc / "task.json").read_bytes()
    status, saved = _saved(web_client, calc, task, request)
    assert status == 409, saved
    assert said.get("refusal") == saved["error"], (said.get("refusal"),
                                                    saved["error"])
    assert (calc / "task.json").read_bytes() == on_disk


def test_each_stage_says_the_launch_value_its_card_does_not_state(
        web_client, calc):
    """A stage whose run card states no ranks, the calculation's stating
    none: its row's `launch` is prep's sentence; a stage stating them has
    none."""
    task, request = _records(calc)
    first, second = (st["name"] for st in task["stages"][:2])
    request.pop("execution", None)
    request["stages"][first]["execution"] = {"mpi_np": 2, "omp_threads": 1}
    request["stages"][second].pop("execution", None)
    status, said = _judged(web_client, calc, task, request)
    assert status == 200, said
    launch = {row["stage"]: row.get("launch") for row in said["stages"]}
    assert launch[first] is None, launch
    assert launch[second] and f"stage '{second}' states no ranks" in \
        launch[second], launch


def test_a_value_the_run_card_refuses_is_a_finding_never_a_failure(
        web_client, calc):
    """Ranks typed as a word (`task-setup.md` § 5.2: kept as typed): the
    answer still comes, the card's refusal among the preflight's findings
    and no launch line made of it."""
    task, request = _records(calc)
    first = task["stages"][0]["name"]
    request["stages"][first]["execution"] = {"mpi_np": "eight"}
    status, said = _judged(web_client, calc, task, request)
    assert status == 200, said
    assert any("eight" in f["message"] for f in said.get("findings", [])), said
    row = next(r for r in said["stages"] if r["stage"] == first)
    assert row["launch"] is None, row


def test_an_override_the_engine_has_no_setting_for_is_said_never_a_failure(
        web_client, calc):
    """A stage's override misspelled in the editor (§ 9a): the answer still
    comes, saying the name -- what Save would refuse -- and each stage's
    group."""
    task, request = _records(calc)
    task["stages"][1].setdefault("overrides", {})["geom_max_stepz"] = 5
    task["varies"] = [*task["varies"], "geom_max_stepz"]
    status, said = _judged(web_client, calc, task, request)
    assert status == 200, said
    words = " ".join([said.get("refusal") or ""]
                     + [f["message"] for f in said.get("findings", [])])
    assert "geom_max_stepz" in words, said
    assert [r["stage"] for r in said["groups"]] == [
        st["name"] for st in task["stages"]], said["groups"]


def test_a_name_the_rule_refuses_is_said_by_the_name(web_client, calc):
    """A stage renamed with a hyphen: refused by the description's reader,
    in its words, the name said under its cell (`names`)."""
    task, request = _records(calc)
    old = task["stages"][0]["name"]
    task["stages"][0]["name"] = "coarse-1"
    request["stages"]["coarse-1"] = request["stages"].pop(old)
    status, said = _judged(web_client, calc, task, request)
    assert status == 400, said
    assert "must match [A-Za-z0-9_]+" in said.get("names", {}).get("coarse-1", ""), \
        said


def test_a_hand_edit_that_does_not_parse_is_said_as_save_would(web_client,
                                                               calc):
    """A comma typed away in the editor (§ 9a): the text does not parse,
    and the edited answer says Save's refusal of it -- 400, Save's own
    words -- before the click, nothing written.  THE SILENT FAILURE: no
    answer for a text that does not parse, the cards and *Before Prep*
    saying the last text that did."""
    task, request = _records(calc)
    text = _text(task)
    broken = text.replace('",\n', '"\n', 1)
    assert broken != text
    on_disk = (calc / "task.json").read_bytes()
    status, said = _judged(web_client, calc, broken, request)
    assert status == 400, said
    status, saved = _saved(web_client, calc, broken, request)
    assert status == 400, saved
    assert said["error"] == saved["error"], (said["error"], saved["error"])
    assert (calc / "task.json").read_bytes() == on_disk


def test_a_group_that_has_run_is_said_beside_its_row_and_the_row_below(
        web_client, tmp_path, monkeypatch):
    """§ 5 (the user, 2026-12-08: "don't assume users to be reckless or
    stupid"): a group that has run is said, never closed -- beside its row,
    that launch sends the job it ran in as it ran; beside the row below,
    that a stage put in its group is not prepared there (`ran`,
    `web-api.md`) -- while why a row may not join the group above stays the
    group rule's alone (`why_same`).  The calculation is prepared on the
    road and its first group launched and left going (no engine runs).  THE
    SILENT FAILURE: the row below put in a job that ran with nothing said,
    then never prepared; or its choice closed on what ran."""
    calc, _run, _names = prepared_here(tmp_path, monkeypatch, "sleep 60;")
    with left_in_the_background("task", "--stage", "coarse", "--bundle",
                                calc):
        pass
    task, request = _records(calc)
    status, said = _judged(web_client, calc, task, request)
    assert status == 200, said
    rows = said["groups"]
    assert rows[0]["launched"], rows
    assert ("`coarse` has run in group 1's job: launch sends that job as it "
            "ran") in (rows[0].get("ran") or ""), rows
    assert ("put in its group, `medium` is not prepared"
            in (rows[1].get("ran") or "")), rows
    assert "has run" not in (rows[1]["why_same"] or ""), rows


def test_each_row_says_what_its_stage_continues_from(
        web_client, tmp_path, monkeypatch):
    """§ 5, the *Continues from* column (`job-system.md` § 5.4, *How a
    continuation is said*): each row of the edited answer says what its
    stage continues from, of the records as edited (`continues`) -- the
    first stage no run, the next the stage before it; that next stage set
    `restart: clean` in the editor, no run -- what its prep recorded is the
    Prep card's to compare, never the column's; the first stage, launched,
    what a launch again continues from: its own latest run.  The
    calculation is prepared on the road, both groups, and its first launched
    and left going once it left its first files (no engine runs).  THE
    SILENT FAILURE: no place on Task setup saying what a stage builds on."""
    from support.road import group_words, jobset, until
    calc, run, _names = prepared_here(tmp_path, monkeypatch,
                                      RUN_LEFT_ITS_FILES)
    r = jobset("prep", "task", *group_words(calc, "medium"), "--bundle",
               calc, "--target", "this")
    assert r.exit_code == 0, r.output
    task, request = _records(calc)
    status, said = _judged(web_client, calc, task, request)
    assert status == 200, said
    rows = {r["stage"]: r.get("continues") for r in said["groups"]}
    assert rows["coarse"] == ["no run -- the calculation's structure"], rows
    assert rows["medium"] == ["the stage before it, coarse"], rows
    with left_in_the_background("task", "--stage", "coarse", "--bundle",
                                calc):
        until(lambda: (run / "H2here.DM").is_file(), within=15,
              what="the run's first files")
    medium = next(st for st in task["stages"] if st["name"] == "medium")
    medium.setdefault("overrides", {})["restart"] = "clean"
    task["varies"] = sorted(set(task["varies"]) | {"restart"})
    status, said = _judged(web_client, calc, task, request)
    assert status == 200, said
    rows = {r["stage"]: r.get("continues") for r in said["groups"]}
    assert rows["medium"] == ["no run -- the calculation's structure"], rows
    assert rows["coarse"] == [
        "no run -- the calculation's structure",
        f"launched again: its own latest run, "
        f"{run.relative_to(calc).as_posix()}"], rows


#: A relaxation cut off before it ends: the files SIESTA writes first, left
#: in its folder, then the wait the launch is killed in.
RELAXATION_LEFT_ITS_FILES = ": > H2vib.XV; : > H2vib.DM; sleep 60;"

#: ...and so a run of one, the road's H2 (`support.road.prepared_here`).
RUN_LEFT_ITS_FILES = ": > H2here.XV; : > H2here.DM; sleep 60;"


@pytest.mark.parametrize("left, going", [(True, False), (False, False),
                                         (False, True)],
                         ids=["the relaxation left its files",
                              "the job ended before any file",
                              "still going, no file yet"])
def test_a_vibration_launched_says_a_launch_again_takes_its_latest_run(
        web_client, tmp_path, monkeypatch, left, going):
    """§ 5 and § 11 (`job-system.md` § 5.4, *A stage launched again*): a
    SIESTA vibration launched -- a run of calls -- launched again takes
    over each call done in its own latest run (`runs-of-points.md` § 3),
    and continues its relaxation, not done, from the files it left there:
    the column says what its walk takes, in the kind's unit.  A job that
    ended before the relaxation left a file -- failed at its start,
    cancelled in the queue -- left nothing a warm launch takes: the column
    says so, the sentence the Prep card's next step says, `--cold` its way
    on (R-L17).  A job still going that has written nothing yet has not
    ended: the column says what its walk takes.  Prepared on the road and
    its launch left going, asked while it goes or once it ended (no engine
    runs).  THE SILENT FAILURES: the column saying *no run* while the launch
    takes over every call done; a warm launch again promised from a run
    that left it nothing; or a run still going told to start over cold."""
    from support.road import until
    calc, run, _names = prepared_here(
        tmp_path, monkeypatch,
        RELAXATION_LEFT_ITS_FILES if left else "sleep 60;",
        name="H2vib", calculation="vibration", stage="freq", engine="siesta")

    def column():
        task, request = _records(calc)
        status, said = _judged(web_client, calc, task, request)
        assert status == 200, said
        return {r["stage"]: r.get("continues") for r in said["groups"]}
    with left_in_the_background("task", "--stage", "freq", "--bundle",
                                calc):
        if left:
            until(lambda: (run / "relax" / "H2vib.DM").is_file(),
                  within=15, what="the relaxation's first files")
        rows = column() if going else None
    rows = rows or column()
    took = (f"launched again: takes over every call done in its own latest "
            f"run, {run.relative_to(calc).as_posix()}")
    assert rows["freq"] == [
        "no run -- the calculation's structure",
        took + "; the relaxation, not done, continues from it" if left
        else took if going else
        "launched again: its latest run left nothing a warm launch takes, "
        "so `--cold` starts it over"], rows


def test_a_vibration_launched_prepared_again_says_its_relaxation_continues(
        tmp_path, monkeypatch):
    """`job-system.md` § 5.4 (*what a launched stage's next launch will
    take*, `commands.relaunch_words`): a SIESTA vibration launched, its
    relaxation not done, its group prepared again for its job request --
    prep's preview says what the launch again takes: every call done
    taken over, and the relaxation continued from the files it left in that
    run.  Prepared on the road and its launch left going once the
    relaxation left its first files (no engine runs).  THE SILENT FAILURE:
    a relaxation cut off before it ends read as one that starts over."""
    from support.road import group_words, jobset, until
    calc, run, _names = prepared_here(tmp_path, monkeypatch,
                                      RELAXATION_LEFT_ITS_FILES,
                                      name="H2vib", calculation="vibration",
                                      stage="freq", engine="siesta")
    with left_in_the_background("task", "--stage", "freq", "--bundle",
                                calc):
        until(lambda: (run / "relax" / "H2vib.DM").is_file(), within=15,
              what="the relaxation's first files")
        r = jobset("prep", "task", *group_words(calc, "freq"),
                   "--bundle", calc, "--target", "this")
    assert r.exit_code == 0, r.output
    assert ("at its next launch: launched again, it takes over every call "
            "done in its own latest run, the relaxation, not done, "
            "continuing from it, or `--cold` runs them all again"
            in " ".join(r.output.split())), r.output


#: WHAT PREP'S PREVIEW SAYS A LAUNCH AGAIN TAKES (`job-system.md` § 5.4, the
#: words row; R-L17): (calculation, stage, its run, the sentence after *at its
#: next launch: launched again,*).  A run that failed at its start left
#: nothing a warm launch takes; one still going has left nothing yet, and is
#: said as its kind's launch again; a stage set `restart: clean` starts over.
_PREP_AGAIN = {
    "a run of points that failed at its start": (
        "vibration", "freq", "failed",
        "its latest run left nothing a warm launch takes, so `--cold` "
        "starts it over"),
    "a run of one that failed at its start": (
        "optimization", "coarse", "failed",
        "its latest run left nothing a warm launch takes, so `--cold` "
        "starts it over"),
    "a run of points still going": (
        "vibration", "freq", "going",
        "it takes over every call done in its own latest run, or `--cold` "
        "runs them all again"),
    "a run of one still going": (
        "optimization", "coarse", "going",
        "it continues from its own latest run, or `--cold` starts it over"),
    "a stage set restart: clean that failed at its start": (
        "optimization", "coarse", "clean",
        "it starts over, nothing handed on from a run of its own"),
}


@pytest.mark.parametrize("case", list(_PREP_AGAIN))
def test_prep_again_says_what_a_launch_again_takes(case, tmp_path,
                                                   monkeypatch):
    """`job-system.md` § 5.4 (*what a launched stage's next launch will
    take*, `commands.relaunch_words`; R-L17): a launched stage's group
    prepared again -- prep's preview says what its launch again takes, the
    sentence `status` says: nothing warm from a run that failed at its start,
    so `--cold` starts it over; its kind's launch again for a run still going,
    which has left nothing yet; a stage set `restart: clean`, it starts over.
    On the road, no engine runs (a run's activation `false`, or `sleep 60;`
    left going).  THE SILENT FAILURES: prep promising a warm launch its
    launch refuses; prep telling a person to throw away a run still going."""
    from support.road import group_words, jobset, save_both
    calculation, stage, run_is, said = _PREP_AGAIN[case]
    calc, _run, _names = prepared_here(
        tmp_path, monkeypatch, "sleep 60;" if run_is == "going" else "false",
        name="H2here", calculation=calculation, stage=stage)
    if run_is == "clean":
        task, request = _records(calc)
        task["varies"] = sorted({*task.get("varies", []), "restart"})
        next(st for st in task["stages"] if st["name"] == stage).setdefault(
            "overrides", {})["restart"] = "clean"
        saved = save_both(calc, task, request)
        assert saved.status_code == 200, saved.get_json()
        r = jobset("prep", "task", *group_words(calc, stage), "--bundle",
                   calc, "--target", "this")
        assert r.exit_code == 0, r.output

    def prepared_again():
        r = jobset("prep", "task", *group_words(calc, stage), "--bundle",
                   calc, "--target", "this")
        assert r.exit_code == 0, r.output
        return r
    if run_is == "going":
        with left_in_the_background("task", "--stage", stage, "--bundle",
                                    calc):
            r = prepared_again()
    else:
        launched = jobset("launch", "task", "--stage", stage, "--bundle",
                          calc, "--mode", "direct", "--foreground", "--yes")
        assert launched.exit_code == 1, launched.output
        r = prepared_again()
    assert (f"at its next launch: launched again, {said}"
            in " ".join(r.output.split())), r.output


@pytest.mark.parametrize("above", [False, True],
                         ids=["as it stands", "a stage added above it"])
def test_a_change_to_a_stage_that_has_run_is_saved_and_said(
        web_client, tmp_path, monkeypatch, above):
    """§ 8 (the user, 2026-12-08: "just be explicit to user that what could
    broken"): a setting of a stage that has run, changed on Task setup, is
    written -- and what it means is said, by the comparison `status` makes
    against what its prep recorded: before the click (the edited answer's
    `ran`) and in Save's answer, the same sentence -- its runs stay as they
    ran, prep does not prepare it again as described, the stage not
    launched that builds on it takes its runs as they ran, and the ways to
    compute it, its group started from the beginning by the number prep
    gave its job (`job-system.md`, *Changed since prepared*) -- a stage
    added above it in the same Save, the job request numbering it 2 now,
    among them.  The calculation is prepared on the road and its first
    group launched and left going (no engine runs).  THE SILENT FAILURES:
    the change refused though nothing breaks until a prep; written with
    nothing said, every verb then reading a calculation its runs never
    computed; or its way back preparing *group 2*, the job request's number
    now, which after the restore names another group."""
    calc, _run, _names = prepared_here(tmp_path, monkeypatch, "sleep 60;")
    with left_in_the_background("task", "--stage", "coarse", "--bundle",
                                calc):
        pass
    task, request = _records(calc)
    coarse = next(st for st in task["stages"] if st["name"] == "coarse")
    coarse["overrides"] = {**coarse.get("overrides", {}),
                           "mesh_cutoff": 555.0}
    task["varies"] = sorted(set(task["varies"]) | {"mesh_cutoff"})
    if above:
        # A NEW STAGE ABOVE, a new group, every stage below it moved one on
        # -- as the page adds one (`task-setup.md` § 5.3).
        task["stages"].insert(0, {"name": "warmup"})
        request["stages"] = {
            "warmup": {**request["stages"]["coarse"], "group": 1},
            **{k: {**v, "group": v["group"] + 1}
               for k, v in request["stages"].items()}}
    status, judged = _judged(web_client, calc, task, request)
    assert status == 200, judged
    status, saved = _saved(web_client, calc, task, request)
    assert status == 200, saved
    assert saved["ran"] == judged["ran"], (saved["ran"], judged["ran"])
    said = "\n".join(saved["ran"])
    for words in ("`coarse` has run, and the description now gives it "
                  "otherwise -- mesh_cutoff:",
                  "→ 555",
                  "Its runs stay as they ran",
                  "Prep does not prepare `coarse` again as described now",
                  "`medium`, not launched, takes `coarse`'s runs as they ran",
                  "describe another stage with these values; or start "
                  "group 1 (coarse) from the beginning",
                  "jobset prep task --group 1 --bundle"):
        assert words in said, said
    assert "group 2 (coarse)" not in said, said
    written = json.loads((calc / "task.json").read_text())
    assert next(st for st in written["stages"] if st["name"] == "coarse"
                )["overrides"]["mesh_cutoff"] == 555.0, written
