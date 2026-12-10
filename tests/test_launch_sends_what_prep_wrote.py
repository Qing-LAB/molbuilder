"""`launch task` and `status` read what prep wrote (`execution/job-system.md`
§ 3; *Changed since prepared*).

*(the user, 2026-12-07: "launch should not need config file, it should
only require prep info. in addition, group should be already explicitly
claimed so launch should not get lost. we should also allow jobset status
to correctly present what prep shows if the prep is done")*

After prep, a prepared stage is read from prep's records alone: its row in
`job-set.json` -- the group it was prepared in, the stage its first launch
continues from -- its folder and `prepared-with.json`.  The template,
`task.json`'s settings and `job-request.json` are compared with it, never
needed: a difference, or one of them that does not read, is said beside
the stage, never a refusal.
"""
from __future__ import annotations

import json

from support.road import (described, description_with_overrides, jobset,
                          ladder_edited, left_in_the_background,
                          prepared_here, read_request, road_tree, save_both,
                          write_request)


def _prep(bundle, *groups):
    for g in groups:
        r = jobset("prep", "task", "--group", str(g), "--bundle", bundle,
                   "--target", "this")
        assert r.exit_code == 0, r.output


def _launch_dry(bundle, *words):
    return jobset("launch", "task", *words, "--bundle", bundle,
                  "--mode", "direct", "--dry-run", "--yes")


def _row(output, name):
    """`status`'s table row for ``name``: ``[seq, stage, group, attempt,
    state, ...]``."""
    return next(ln.split() for ln in output.splitlines()
                if ln.split()[1:2] == [name])


def _first_step(output):
    """`status`'s step for its first group: that group's line and the lines
    under it, up to the next group's."""
    lines = output.split("each group, and what is next:")[1].splitlines()
    at = [i for i, ln in enumerate(lines)
          if ln.lstrip().startswith("group ")] + [len(lines)]
    return "\n".join(lines[at[0]:at[1]])


def test_a_group_the_job_request_splits_after_prep_launches_as_prep_formed_it(
        tmp_path, monkeypatch):
    """`coarse` and `medium` prepared as one job (group 1); the job request
    then puts `medium` in a group of its own.  `launch task --group 1` sends
    the job prep formed -- both stages -- the new grouping said before it
    runs; `status` lists group 1 as prep formed it, the note beside it.
    THE SILENT FAILURE: the launch refused, a prepared job held hostage by
    a file that only describes how the next prep groups."""
    bundle = described(road_tree(tmp_path, monkeypatch))
    task = description_with_overrides(bundle, {"medium": {"restart":
                                                          "clean"}})
    request = read_request(bundle)
    request["stages"]["medium"]["group"] = 1
    assert save_both(bundle, task, request).status_code == 200
    _prep(bundle, 1)
    request["stages"]["medium"]["group"] = 2
    task = json.loads((bundle / "task.json").read_text())
    assert save_both(bundle, task, request).status_code == 200

    r = _launch_dry(bundle, "--group", "1")
    assert r.exit_code == 0, r.output
    assert "H2_group-01_coarse-02_medium.run.sh" in r.output, r.output
    assert "it launches as prepared" in r.output, r.output

    st = jobset("status", "--bundle", bundle)
    assert st.exit_code == 0, st.output
    assert _row(st.output, "coarse")[2] == "1", st.output
    assert _row(st.output, "medium")[2] == "1", st.output
    assert "it launches as prepared" in st.output, st.output


def test_task_setups_prep_card_says_a_regrouped_job_by_the_diagrams_name(
        tmp_path, monkeypatch, web_client):
    """`coarse` and `medium` prepared as one job (group 1); the job request
    then puts `medium` in a group of its own.  Task setup's Prep card says
    each of the job request's groups in the state diagram's words
    (`task-setup.md`, *The task's one Prep*; `job-system.md`, *The task*):
    group 1, *prepared, grouped otherwise now*.  THE SILENT FAILURE: a name
    the diagram does not have."""
    bundle = described(road_tree(tmp_path, monkeypatch))
    task = description_with_overrides(bundle, {"medium": {"restart":
                                                          "clean"}})
    request = read_request(bundle)
    request["stages"]["medium"]["group"] = 1
    assert save_both(bundle, task, request).status_code == 200
    _prep(bundle, 1)
    request["stages"]["medium"]["group"] = 2
    task = json.loads((bundle / "task.json").read_text())
    assert save_both(bundle, task, request).status_code == 200

    groups = web_client.get("/api/task-setup/folder?dir=" + str(bundle)
                            ).get_json()["groups"]["groups"]
    said = {g["number"]: g["said"] for g in groups}
    assert said[1] == "prepared, grouped otherwise now", said


def test_a_job_holding_a_stage_the_description_dropped_is_launched_by_nothing(
        tmp_path, monkeypatch):
    """`coarse` and `medium` prepared as one job; `medium` then removed from
    the description.  The job prep formed would run it, and nothing launches
    a stage removed (*The states*): `launch task --group 1` is refused,
    naming it and the prep that forms the job without it; `status` says
    the same as group 1's step (R-L7).  THE SILENT FAILURE: a stage the
    person removed run by a launch that reads only the plan."""
    bundle = described(road_tree(tmp_path, monkeypatch))
    task = description_with_overrides(bundle, {"medium": {"restart":
                                                          "clean"}})
    request = read_request(bundle)
    request["stages"]["medium"]["group"] = 1
    assert save_both(bundle, task, request).status_code == 200
    _prep(bundle, 1)
    assert ladder_edited({"removed": ["medium"]}, bundle)

    r = _launch_dry(bundle, "--group", "1")
    assert r.exit_code != 0, r.output
    for words in ("`medium`, which the description no longer holds",
                  "prep task --group 1 --bundle"):
        assert words in r.output, r.output
    st = jobset("status", "--bundle", bundle)
    assert st.exit_code == 0, st.output
    assert "which the description no longer holds" in st.output, st.output
    assert not any(ln.split()[1:2] == ["medium"]
                   for ln in st.output.splitlines()), st.output
    # ...AND THE GROUPS A LAUNCH LISTS SAY IT IN THE SAME WORDS: a job never
    # launched is no launched group whose members changed.
    r = _launch_dry(bundle)
    assert "(its job holds a stage removed)" in r.output, r.output
    assert "launched, its members changed" not in r.output, r.output


def _removed_then_another_prepared(bundle):
    """`coarse` removed on Task setup and `tight` added at the end, then
    `tight`'s group prepared -- a prep that drops `coarse`'s row from the
    plan, `coarse` having never been launched."""
    assert ladder_edited({"removed": ["coarse"],
                          "added": [{"name": "tight"}]}, bundle)
    _prep(bundle, read_request(bundle)["stages"]["tight"]["group"])


def test_a_job_whose_removed_stage_a_later_prep_dropped_is_refused_alike_everywhere(
        tmp_path, monkeypatch):
    """`coarse` and `medium` prepared as one job; `coarse` then removed, and
    a later prep drops its row.  The job prep formed still holds `coarse` --
    its rows record it (`job-system.md` § 3) -- so `status` and `launch task
    --group 1` both refuse it in the same words, with the prep that forms
    the job without it, and `launch task` sends nothing (R-L7).  THE SILENT
    FAILURES: `launch task --group 1` sending `medium` alone, a job prep
    never formed; `status` saying *waits for: ;* with no reason, or *waits
    before it can be prepared*, a wait where the launch is refused."""
    bundle = described(road_tree(tmp_path, monkeypatch))
    task = description_with_overrides(bundle, {"medium": {"restart":
                                                          "clean"}})
    request = read_request(bundle)
    request["stages"]["medium"]["group"] = 1
    assert save_both(bundle, task, request).status_code == 200
    _prep(bundle, 1)
    _removed_then_another_prepared(bundle)

    refused = ("group 1's job holds `coarse`, which the description no "
               "longer holds")
    st = jobset("status", "--bundle", bundle)
    assert st.exit_code == 0, st.output
    # GROUP 1'S STEP is the refusal itself, its way on the prep -- the next
    # step's first row (*The next step*), never a wait.
    assert _first_step(st.output).startswith(
        "  group 1  coarse, medium  " + refused), st.output
    assert "waits" not in _first_step(st.output), st.output
    r = _launch_dry(bundle, "--group", "1")
    assert r.exit_code != 0, r.output
    for words in (refused, "prep task --group 1 --bundle"):
        assert words in r.output, r.output
    r = _launch_dry(bundle)
    assert r.exit_code != 0, r.output
    assert "H2_02_medium.run.sh" not in r.output, r.output


def test_a_stage_described_again_after_a_prep_dropped_its_row_is_refused_naming_the_restore(
        tmp_path, monkeypatch):
    """`coarse` and `medium` prepared as one job; `coarse` then removed, a
    later prep drops its row, and `coarse` is added back at the top on Task
    setup.  The job prep formed holds `coarse`, which has no row now:
    `launch task --group 1` refuses it, naming the one way back -- the state
    saved before `coarse` was removed, restored (R-L5; `project-layout.md`
    § 4.2) -- and `status` reads.  THE SILENT FAILURES: a traceback; a prep
    offered that forms the job again in place of the restore."""
    bundle = described(road_tree(tmp_path, monkeypatch))
    task = description_with_overrides(bundle, {"medium": {"restart":
                                                          "clean"}})
    request = read_request(bundle)
    request["stages"]["medium"]["group"] = 1
    assert save_both(bundle, task, request).status_code == 200
    _prep(bundle, 1)
    _removed_then_another_prepared(bundle)
    assert ladder_edited({"added": [{"name": "coarse", "at": 0}]}, bundle)

    st = jobset("status", "--bundle", bundle)
    assert st.exit_code == 0, st.output
    r = _launch_dry(bundle, "--group", "1")
    assert r.exit_code != 0 and isinstance(r.exception, SystemExit), (
        r.output, r.exception)
    for words in ("`coarse` was removed, and a later prep dropped its row",
                  "go back to the state saved before `coarse` was removed --",
                  "the folder's saved states:"):
        assert words in r.output, r.output
    assert "prep task" not in r.output, r.output


def test_task_setups_continue_from_card_says_the_launchs_refusal_for_a_removed_stage(
        tmp_path, monkeypatch, web_client):
    """`medium` prepared to continue from `coarse`; `coarse` then removed,
    and a later prep drops its row.  Task setup's *Continue from* card for
    `medium` says what its launch says -- prepared to continue from a stage
    the description no longer holds, with its prep -- and offers no run of
    `coarse`: nothing continues from a stage removed (`task-setup.md`,
    *Continue from*; `project-layout.md` § 4.2).  THE SILENT FAILURE: the
    card showing a reader's error in place of the refusal."""
    bundle = described(road_tree(tmp_path, monkeypatch))
    _prep(bundle, 1, 2)
    _removed_then_another_prepared(bundle)

    card = web_client.get("/api/task-setup/folder?dir=" + str(bundle)
                          ).get_json()["continue_from"]["medium"]
    assert "error" not in card, card
    assert ("`medium` was prepared to continue from `coarse`, which the "
            "description no longer holds") in card["refused"], card
    assert card["runs"] == [], card


def test_task_setups_continue_from_card_is_the_launchs_own_answer(
        tmp_path, monkeypatch, web_client):
    """`coarse` and `medium` prepared as groups 1 and 2.  Task setup's
    *Continue from* for `medium` is the launch's own answer
    (`web/task-setup.md` § 11): before `coarse` is launched it offers no
    run of it -- a run never launched is no choice; once `coarse`'s run is
    launched, that run, the default named by its relation, and, named, the
    launch's own answer for `--from` it -- here its refusal: a run that
    wrote nothing holds none of the files `medium` continues from -- and
    `--cold`, no run, in the one composer's words; once `medium`
    has run, its default is its own latest run, the default of a launch
    again (`job-system.md` § 5.4).  Each launch record is written by the
    product's own writer.  THE SILENT FAILURES: a run never launched
    offered, its launch then refused (R-L37); a stage that has run told it
    continues from the stage before it's newest run."""
    from molbuilder.jobset.materialize import latest_attempt
    from molbuilder.runrecord import write_launch
    bundle = described(road_tree(tmp_path, monkeypatch))
    _prep(bundle, 1, 2)

    def card():
        return web_client.get("/api/task-setup/folder?dir=" + str(bundle)
                              ).get_json()["continue_from"]["medium"]
    assert card()["runs"] == [], card()
    write_launch(latest_attempt(bundle / "01_coarse"), mode="here",
                 command=["bash", "H2_01_coarse.run.sh"])
    got = card()
    assert [r["source"] for r in got["runs"]] == ["01_coarse/run-0"], got
    assert got["by_default"].startswith("the stage before it, coarse"), got
    assert got["runs"][0]["refused"].startswith(
        "--from '01_coarse/run-0': that attempt holds none of the files"), got
    assert got["cold"] == {
        "said": "no run -- the calculation's structure",
        "line": "continues from no run -- the calculation's structure"}, got
    write_launch(latest_attempt(bundle / "02_medium"), mode="here",
                 command=["bash", "H2_02_medium.run.sh"])
    got = card()
    assert got["by_default"] == "its own latest run, 02_medium/run-0", got
    assert got["default"]["line"].startswith(
        "continues from 02_medium/run-0 (its own latest run"), got


def test_a_run_of_points_launched_again_is_said_by_what_its_walk_takes():
    """`web/task-setup.md` § 11 (`job-system.md` § 5.4, the words table): the
    *Continue from* default of a run of points launched again says what its
    walk takes from its own latest run -- every call done there taken over,
    in its kind's unit, and the relaxation, not done, continued from it --
    never *continues from* a run its launch records only where it takes
    something.  API-LEVEL: the card is a stage's that continues from
    another's run -- a displacement sweep's later stage -- which the
    suite's road does not prepare; the line is the composer's, asked as
    `continuation.continue_from_choices` asks it.  THE SILENT FAILURE: a
    relaxation cut off at its wall read as one that starts over."""
    from molbuilder.jobset.continuation import Continuation
    c = Continuation(stage="freq", source="01_freq/run-0", by_default=True,
                     concluded=None, state="stopped", converged=None,
                     points=True, own=True, unit="call",
                     resumes=("the relaxation",))
    assert c.line(would=True) == (
        "would take over every call done in 01_freq/run-0 (its own latest "
        "run; NOT concluded -- stopped without its conclusion marker); the "
        "relaxation, not done, would continue from it")


def test_task_setups_continue_from_names_the_stage_by_name_once(
        tmp_path, monkeypatch, web_client):
    """`coarse` and `medium` prepared; then `warmup` added at the top and
    `extra` between them, neither prepared.  `medium`'s *Continue from*
    default names the stage its prep recorded by its relation -- here the
    stage by name, neither the one before it nor the first
    (`job-system.md` § 5.4) -- once: *stage `coarse` -- its newest run*.
    THE SILENT FAILURE: the name said twice."""
    bundle = described(road_tree(tmp_path, monkeypatch))
    _prep(bundle, 1, 2)
    assert ladder_edited({"added": [{"name": "warmup", "at": 0},
                                    {"name": "extra", "at": 2}]}, bundle)
    got = web_client.get("/api/task-setup/folder?dir=" + str(bundle)
                         ).get_json()["continue_from"]["medium"]
    assert got["by_default"] == "stage `coarse` -- its newest run", got


def test_status_of_a_prepared_stage_that_waits_gives_its_way_on(
        tmp_path, monkeypatch):
    """`coarse` and `medium` prepared as groups 1 and 2, `coarse` never
    launched.  `status medium` -- the look before a launch
    (`job-system.md` § 5.3) -- says what it waits for with the commands that
    move it, as it does for a stage not prepared.  THE SILENT FAILURE: the
    row's first line alone, the launch of `coarse` it names left out."""
    bundle = described(road_tree(tmp_path, monkeypatch))
    _prep(bundle, 1, 2)
    r = jobset("status", "medium", "--bundle", bundle)
    assert r.exit_code == 0, r.output
    waits = r.output.split("It waits:")[-1]
    assert "It waits:" in r.output, r.output
    assert "launch task --group 1" in waits, r.output


def test_a_stage_added_above_a_prepared_one_is_said_beside_it_in_one_wording(
        tmp_path, monkeypatch):
    """`coarse` and `medium` prepared as groups 1 and 2, never launched;
    `warmup` then added at the top on Task setup.  `coarse` launches as
    prepared, starting clean, and `status` says the description now has it
    continue from `warmup` -- on its row and in its group's step, in one
    wording (`job-system.md`, *Changed since prepared*, *The next step*) --
    with the prep that takes it.  THE SILENT FAILURES: `coarse` said ready
    to launch and nothing of the stage now above it; one note worded two
    ways in one print."""
    bundle = described(road_tree(tmp_path, monkeypatch))
    _prep(bundle, 1, 2)
    assert ladder_edited({"added": [{"name": "warmup", "at": 0}]}, bundle)

    st = jobset("status", "--bundle", bundle)
    assert st.exit_code == 0, st.output
    table, steps = st.output.split("each group, and what is next:")
    assert ("changed since prepared: continues from: nothing → `warmup` -- "
            "it launches as prepared") in table, st.output
    # ...THE GROUP'S STEP naming the member each change is of.
    coarse = steps.split("group 1  warmup")[0]
    assert ("changed since prepared: coarse: continues from: nothing → "
            "`warmup` -- it launches as prepared") in coarse, steps
    assert "prep task --group 2 --bundle" in coarse, steps


def test_a_stage_added_above_a_launched_one_is_no_change_since_prepared(
        tmp_path, monkeypatch):
    """`coarse` and `medium` prepared as groups 1 and 2 and launched --
    their launch records written by the product's own writer -- then
    `warmup` added at the top on Task setup.  What a stage continues from is
    compared only before its first launch: `coarse`'s first launch has taken
    what it continues from, and a stage put above a launched one is not an
    insertion (`job-system.md`, *Changed since prepared*;
    `project-layout.md` § 4.2).  THE SILENT FAILURE: a launched stage told
    *changed since prepared: continues from: nothing → `warmup`*, with the
    restore lines for a change Task setup's Save took."""
    from molbuilder.jobset.materialize import latest_attempt
    from molbuilder.runrecord import write_launch
    bundle = described(road_tree(tmp_path, monkeypatch))
    _prep(bundle, 1, 2)
    for folder in ("01_coarse", "02_medium"):
        write_launch(latest_attempt(bundle / folder), mode="here",
                     command=["bash", f"H2_{folder}.run.sh"])
    assert ladder_edited({"added": [{"name": "warmup", "at": 0}]}, bundle)

    st = jobset("status", "--bundle", bundle)
    assert st.exit_code == 0, st.output
    assert "continues from:" not in st.output, st.output


def test_a_changed_value_is_said_in_one_wording_on_the_row_and_the_step(
        tmp_path, monkeypatch):
    """`coarse` prepared, never launched; its mesh cutoff then changed.
    `status` says the change on its row and in its group's step in the
    words `job-system.md` gives (*The next step*): *it launches as
    prepared*.  THE SILENT FAILURE: the row adding words no document gives,
    *preparing it again takes the change*, beside the step's."""
    bundle = described(road_tree(tmp_path, monkeypatch))
    _prep(bundle, 1)
    task = description_with_overrides(bundle, {"coarse": {"mesh_cutoff":
                                                          450}})
    assert save_both(bundle, task, read_request(bundle)).status_code == 200

    st = jobset("status", "--bundle", bundle)
    assert st.exit_code == 0, st.output
    table, steps = st.output.split("each group, and what is next:")
    for part in (table, steps):
        assert "→ 450.0 -- it launches as prepared" in part, st.output
    assert "takes the change" not in st.output, st.output


def test_a_stage_prepared_to_continue_from_one_since_removed_is_refused(
        tmp_path, monkeypatch):
    """`medium` prepared to continue from `coarse`; `coarse` then removed
    from the description.  Nothing continues from a stage removed
    (`project-layout.md` § 4.2): `medium`'s launch is refused, naming
    `coarse` and its prep, which takes what it continues from now; the job
    it was prepared as is still group 2, as prep numbered it, though the
    job request numbers it 1 now.  THE SILENT FAILURE: a launch that reads
    only the plan taking the removed stage's run."""
    bundle = described(road_tree(tmp_path, monkeypatch))
    _prep(bundle, 1, 2)
    assert ladder_edited({"removed": ["coarse"]}, bundle)

    r = _launch_dry(bundle, "--group", "2")
    assert r.exit_code != 0, r.output
    for words in ("`medium` was prepared to continue from `coarse`, which "
                  "the description no longer holds",
                  "prep task --group 1 --bundle"):
        assert words in r.output, r.output


def test_a_job_of_a_removed_stage_alone_is_not_listed_and_the_next_waits_on_its_prep(
        tmp_path, monkeypatch):
    """`coarse` and `medium` prepared, groups 1 and 2; `coarse` then removed
    from the description, so the job request numbers `medium` 1.  The job of
    `coarse` alone is not listed (*The states*: removed, not listed);
    `medium`'s step waits on a stage removed and carries its prep, by the
    number `prep task --group` reads -- the job request's 1 -- and its row
    reads as one sentence.  THE SILENT FAILURES: the removed stage's job
    listed as a step that cannot move; the step ending *prepare its group
    again* with no line, or with prep's number 2, which prepares nothing of
    it; *removed.;* in the row."""
    bundle = described(road_tree(tmp_path, monkeypatch))
    _prep(bundle, 1, 2)
    assert ladder_edited({"removed": ["coarse"]}, bundle)

    st = jobset("status", "--bundle", bundle)
    assert st.exit_code == 0, st.output
    assert not any(ln.split()[1:2] == ["coarse"]
                   for ln in st.output.splitlines()), st.output
    steps = st.output.split("each group, and what is next:")[1]
    assert [ln.split()[:3] for ln in steps.splitlines()
            if ln.split()[:1] == ["group"]] == [["group", "2", "medium"]], \
        steps
    assert "group 2  medium  waits for" in steps, steps
    assert "prep task --group 1 --bundle" in steps, steps
    assert ".;" not in st.output, st.output


def _numbered_otherwise(tmp_path, monkeypatch):
    """`coarse` and `medium` prepared as groups 1 and 2; a stage added at the
    top on Task setup, so the job request numbers them 2 and 3; `coarse`
    then changed."""
    bundle = described(road_tree(tmp_path, monkeypatch))
    _prep(bundle, 1, 2)
    assert ladder_edited({"added": [{"name": "warmup", "at": 0}]}, bundle)
    task = description_with_overrides(bundle, {"coarse": {"mesh_cutoff":
                                                          450}})
    assert save_both(bundle, task, read_request(bundle)).status_code == 200
    return bundle


def test_a_job_the_job_request_numbers_otherwise_is_said_with_each_verbs_number(
        tmp_path, monkeypatch):
    """*Changed since prepared*: a job the job request numbers otherwise
    since its prep, its members the same, is said beside it -- it launches
    by prep's number -- and each command is printed with the number it
    reads: `launch task --group` prep's 1, `prep task --group` the job
    request's 2.  THE SILENT FAILURE: `prep task --group 1`, which now
    prepares `warmup`, printed as the way to take `coarse`'s change."""
    bundle = _numbered_otherwise(tmp_path, monkeypatch)

    st = jobset("status", "--bundle", bundle)
    assert st.exit_code == 0, st.output
    assert ("`coarse` was prepared as group 1, and the job request numbers "
            "it 2 now -- it launches as group 1") in st.output, st.output
    steps = st.output.split("each group, and what is next:")[1]
    coarse = steps.split("group 1  warmup")[0]
    assert "launch task --group 1 --mode direct" in coarse, steps
    assert "prep task --group 2 --bundle" in coarse, steps
    assert "prep task --group 1 --bundle" not in coarse, steps


def test_a_job_request_group_prep_formed_no_job_of_names_the_one_launch_sends(
        tmp_path, monkeypatch):
    """R-L10: `launch task --group 3` -- the job request's number for
    `medium`, prepared as group 2 -- is refused, naming the job launch
    sends, `--group 2`.  THE SILENT FAILURE: *group 3 is not prepared*,
    though it is."""
    bundle = _numbered_otherwise(tmp_path, monkeypatch)

    r = _launch_dry(bundle, "--group", "3")
    assert r.exit_code != 0, r.output
    assert "`medium` was prepared as group 2, which launch sends" in r.output, \
        r.output
    assert "launch task --group 2 --mode direct" in r.output, r.output


def test_a_stage_added_inside_a_prepared_group_launches_as_prep_formed_it(
        tmp_path, monkeypatch):
    """`coarse` and `medium` prepared as group 1; `alt` then described
    between them, in the same group, and the group prepared again: `alt`'s
    folder takes the next number, `03_alt` (`project-layout.md` § 4.2), and
    the job prep forms is `coarse, alt, medium` -- its members in ladder
    order (`job-system.md` § 3, `members`).  `status` offers it, and a
    launch sends it.  THE SILENT FAILURE: the group read in its folders'
    order -- not the job prep formed, so never offered, and a launch on a
    scheduler looking for a header prep never wrote."""
    bundle = described(road_tree(tmp_path, monkeypatch))
    task = description_with_overrides(bundle, {"medium": {"restart":
                                                          "clean"}})
    request = read_request(bundle)
    request["stages"]["medium"]["group"] = 1
    assert save_both(bundle, task, request).status_code == 200
    _prep(bundle, 1)
    task = json.loads((bundle / "task.json").read_text())
    task["stages"].insert(1, {"name": "alt",
                              "overrides": {"restart": "clean"}})
    request = read_request(bundle)
    request["stages"] = {s["name"]: dict(request["stages"].get(s["name"], {}),
                                         group=1)
                         for s in task["stages"]}
    assert save_both(bundle, task, request).status_code == 200
    _prep(bundle, 1)

    st = jobset("status", "--bundle", bundle)
    assert st.exit_code == 0, st.output
    steps = st.output.split("each group, and what is next:")[1]
    assert "launch task --group 1 --mode direct" in steps, steps
    r = _launch_dry(bundle)
    assert r.exit_code == 0, r.output


def test_a_stage_grouped_with_a_prepared_jobs_member_is_told_every_group_its_prep_forms(
        tmp_path, monkeypatch):
    """`coarse` and `medium` prepared as one job (group 1); Task setup then
    puts `medium` in group 2 beside a new stage `alt`.  Preparing group 2
    forms `medium` again, out of job 1, so its prep names group 1 too
    (R-P6); every line that prints `alt`'s prep prints that one -- `status
    alt`, and the launch refused for it (`architecture.md` § 3.2, *a prep
    line for stages*: `commands.prep_of`).  THE SILENT FAILURE: `prep task
    --group 2` printed, which prep refuses."""
    bundle = described(road_tree(tmp_path, monkeypatch))
    task = description_with_overrides(bundle, {"medium": {"restart":
                                                          "clean"}})
    request = read_request(bundle)
    request["stages"]["medium"]["group"] = 1
    assert save_both(bundle, task, request).status_code == 200
    _prep(bundle, 1)
    task = json.loads((bundle / "task.json").read_text())
    task["stages"].append({"name": "alt", "overrides": {"restart": "clean"}})
    request = read_request(bundle)
    request["stages"] = {s["name"]: dict(request["stages"].get(s["name"], {}),
                                         group=1 if s["name"] == "coarse"
                                         else 2)
                         for s in task["stages"]}
    assert save_both(bundle, task, request).status_code == 200

    one = jobset("status", "alt", "--bundle", bundle)
    assert one.exit_code == 0, one.output
    assert "prep task --group 1 --group 2 --bundle" in one.output, one.output
    refused = _launch_dry(bundle, "--stage", "alt")
    assert refused.exit_code != 0, refused.output
    assert "prep task --group 1 --group 2 --bundle" in refused.output, \
        refused.output


def test_task_setups_group_tab_prints_the_launch_by_preps_number(
        tmp_path, monkeypatch, web_client):
    """Task setup's group tab names the job request's groups; for `medium`,
    the job request's group 3, prepared as group 2, the launch it prints is
    the one `launch task` takes: `--group 2` (`job-system.md` § 5.3, *what
    molbuilder prints, you can type*).  THE SILENT FAILURE: `launch task
    --group 3`, which launch refuses."""
    bundle = _numbered_otherwise(tmp_path, monkeypatch)

    lines = web_client.post("/api/task-setup/commands", json=dict(
        dest=str(bundle), kind="task", groups=[3])).get_json()["lines"]
    assert any("launch task --group 2 --mode direct" in ln
               for ln in lines), lines


def test_the_scratch_a_removed_stages_runs_keep_is_still_listed(tmp_path,
                                                                monkeypatch):
    """`medium` prepared, its run holding an engine's scratch file, then
    removed from the description: its folder and runs are kept (*The
    states*), so `jobset scratch` still lists the scratch they hold, to be
    emptied.  THE SILENT FAILURE: the folders walked by the description's
    ladder alone, a removed stage's scratch kept on disk and never said."""
    from molbuilder.jobset.materialize import latest_attempt
    bundle = described(road_tree(tmp_path, monkeypatch))
    _prep(bundle, 1, 2)
    (latest_attempt(bundle / "02_medium") / "H2.TSGFL").write_bytes(
        b"x" * 1000)
    assert ladder_edited({"removed": ["medium"]}, bundle)

    r = jobset("scratch", "--bundle", bundle)
    assert "02_medium/run-0/H2.TSGFL" in r.output, r.output


def test_a_launch_copies_the_files_prep_listed_beside_the_deck(tmp_path,
                                                               monkeypatch):
    """The files that travel beside a deck are the ones its prep listed
    (`job-set.json`'s `beside_deck`, `job-system.md` § 3): a launch copies
    them into the run whatever the catalogue lists at the launch -- here a
    later molbuilder's, listing none.  THE SILENT FAILURE: the run opened
    without its run script, the list worked out again at the launch."""
    import molbuilder.runfiles as runfiles
    from molbuilder.calculation import open as open_calculation
    from molbuilder.jobset.submit import plan_launch
    bundle = described(road_tree(tmp_path, monkeypatch))
    _prep(bundle, 1)
    monkeypatch.setattr(runfiles, "beside_the_deck", lambda *a, **k: ())
    plan = plan_launch(open_calculation(bundle, as_prepared=True),
                       mode="direct", group=1, told={}, record=False)
    names = {p.name for p in plan.writes.writes() if "run-0" in str(p)}
    assert "H2_01_coarse.run.sh" in names, sorted(names)


def test_a_job_request_that_does_not_read_after_prep_is_said_not_refused(
        tmp_path, monkeypatch):
    """`job-request.json` replaced, after prep, by one of another version:
    `status` lists the prepared stage, *not compared*, in the reader's
    words; `launch task --group 1` sends it, saying the same.  THE SILENT
    FAILURE: a prepared folder that no longer launches, or shows nothing,
    because a file it does not need does not read."""
    bundle = described(road_tree(tmp_path, monkeypatch))
    _prep(bundle, 1)
    request = read_request(bundle)
    request["schema"] = "molbuilder/job-request@2"
    (bundle / "job-request.json").write_text(json.dumps(request))

    st = jobset("status", "--bundle", bundle)
    assert st.exit_code == 0, st.output
    assert _row(st.output, "coarse")[4] == "pending", st.output
    assert "not compared" in st.output and "job-request" in st.output, \
        st.output
    r = _launch_dry(bundle, "--group", "1")
    assert r.exit_code == 0, r.output
    assert "coarse: not compared" in r.output, r.output
    assert "WOULD" in r.output, r.output


def test_a_job_request_that_does_not_read_after_prep_lets_its_stage_be_sent(
        tmp_path, monkeypatch):
    """`launch task` sends a prepared stage whose `job-request.json` a later
    molbuilder replaced: the folder checked again just before the send
    (`job-system.md` § 6.0, step 4) is opened as prepared, as the launch
    first opened it (§ 3) -- one job sent.  THE SILENT FAILURE: the send's
    own check refusing the folder as changed since the launch was planned,
    on every launch, with nothing sent -- though its dry run said it
    would start."""
    calc, _run, _names = prepared_here(tmp_path, monkeypatch, "sleep 60;")
    request = read_request(calc)
    request["schema"] = "molbuilder/job-request@2"
    write_request(calc, request)
    with left_in_the_background("task", "--stage", "coarse", "--bundle",
                                calc) as job:
        assert job.pid, job


def test_a_stage_renamed_in_case_after_prep_is_read_in_the_folder_prep_wrote(
        tmp_path, monkeypatch, web_client):
    """`coarse` prepared and launched -- its launch record written by the
    product's own writer, no engine on this road -- then renamed `COARSE` in
    the description, the same stage (`identity.stage_key`).  Its runs are in
    the folder prep wrote, `01_coarse`, found by its plan row
    (`Calculation.home`): `medium`, prepared to continue from it, waits for
    that run, and Task setup counts it.  THE SILENT FAILURE: the folder
    composed from the description's spelling, `01_COARSE`, which is not
    there -- `medium` told `COARSE` has not run, Task setup counting no
    run."""
    from molbuilder.jobset.materialize import latest_attempt
    from molbuilder.runrecord import write_launch
    bundle = described(road_tree(tmp_path, monkeypatch))
    _prep(bundle, 1, 2)
    write_launch(latest_attempt(bundle / "01_coarse"), mode="here",
                 command=["bash", "H2_01_coarse.run.sh"])
    task = json.loads((bundle / "task.json").read_text())
    task["stages"][0]["name"] = "COARSE"
    assert save_both(bundle, task, read_request(bundle)).status_code == 200

    st = jobset("status", "--bundle", bundle)
    assert st.exit_code == 0, st.output
    medium = " ".join(_row(st.output, "medium"))
    assert "01_coarse/run-0" in medium, st.output
    assert "has not run yet" not in medium, st.output
    answer = web_client.get("/api/task-setup/folder",
                            query_string={"dir": str(bundle)}).get_json()
    assert answer["attempts"]["stages"]["COARSE"]["attempts"] == 1, answer


def test_prep_records_what_travels_beside_each_deck_and_its_run_holds_it(
        tmp_path, monkeypatch):
    """Prep records on each stage's row the files that travel beside its
    deck (`job-set.json`'s `beside_deck`, `job-system.md` § 3) -- what every
    launch copies into a run with the deck, never worked out again -- and
    the run it opens holds each of them that prep wrote beside the deck.
    THE SILENT FAILURE: a launch working the list out again from the
    catalogue as the molbuilder launching reads it, missing a file the
    molbuilder that prepared it wrote."""
    from molbuilder.jobset.materialize import latest_attempt
    bundle = described(road_tree(tmp_path, monkeypatch))
    _prep(bundle, 1)
    row = next(j for j in json.loads((bundle / "job-set.json").read_text())
               ["jobs"] if j["name"] == "coarse")
    assert "H2_01_coarse.run.sh" in row.get("beside_deck", []), row
    run = latest_attempt(bundle / "01_coarse")
    for name in row["beside_deck"]:
        if (bundle / "01_coarse" / name).is_file():
            assert (run / name).is_file(), (name, sorted(
                p.name for p in run.iterdir()))


def test_a_launched_group_is_prepared_again_for_its_job_request(
        tmp_path, monkeypatch):
    """`coarse` launched, then its job request given four ranks on Task
    setup's run card and its group prepared again: prepared as asked
    (`execution/job-request.md` § 5, *how it runs may change*) -- prep
    reading each copy of the code shipped beside the decks that the
    launched run holds, to say one this prep writes differently.  THE
    SILENT FAILURE: a traceback where the prep should go on."""
    calc, _run, _names = prepared_here(tmp_path, monkeypatch, "sleep 60;")
    with left_in_the_background("task", "--stage", "coarse", "--bundle",
                                calc):
        pass
    task = json.loads((calc / "task.json").read_text())
    req = read_request(calc)
    execution = req["stages"]["coarse"].setdefault("execution", {})
    execution.update(mpi_np=4, omp_threads=1)
    assert save_both(calc, task, req).status_code == 200
    r = jobset("prep", "task", "--group", "1", "--bundle", calc,
               "--target", "this")
    assert r.exit_code == 0, (r.output, repr(r.exception))
    assert "a launched stage is prepared again for its job request" \
        in " ".join(r.output.split()), r.output


def test_a_run_card_value_a_prep_flag_gave_is_said_with_the_flag(
        tmp_path, monkeypatch):
    """`coarse` prepared with `--np 4` over the run card's two ranks; the
    run card then states three.  `status` says the run card's change with
    the value its job was prepared with (*Changed since prepared*: *run card
    mpi_np: 2 → 3 (prepared with --np 4)*), and so does its launch, before
    it runs.  THE SILENT FAILURE: *2 → 3* alone, read as a job of two ranks
    when it runs four."""
    bundle = described(road_tree(tmp_path, monkeypatch))
    r = jobset("prep", "task", "--group", "1", "--np", "4", "--bundle",
               bundle, "--target", "this")
    assert r.exit_code == 0, r.output
    request = read_request(bundle)
    request["execution"]["mpi_np"] = 3
    task = json.loads((bundle / "task.json").read_text())
    assert save_both(bundle, task, request).status_code == 200

    st = jobset("status", "--bundle", bundle)
    assert st.exit_code == 0, st.output
    assert "mpi_np: 2 → 3 (prepared with --np 4)" in st.output, st.output
    r = _launch_dry(bundle, "--group", "1")
    assert r.exit_code == 0, r.output
    assert "mpi_np: 2 → 3 (prepared with --np 4)" in r.output, r.output
