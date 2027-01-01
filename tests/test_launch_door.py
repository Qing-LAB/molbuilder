"""The launch door -- through the road: `molbuilder describe`, `prep`, `launch`.

PINS: ``docs/execution/job-system.md`` § 6.0 (launch sends the header its
prep wrote, each stage its own; `-J <calculation>/<job>`);
``docs/execution/architecture.md`` § 5.2 (every launch value is stated, at
prep); ``docs/execution/submission.md`` S4 (nothing is submitted unseen --
every door); ``docs/execution/job-system.md``, *Every refusal, and its way
on*, R-L4 (a flag the launch would not read is refused) and R-L37 (what
`--from` cannot take: a run of a stage the description no longer holds).

PREVENTS: the queue one stage's prep baked routing every stage of the
ladder; a direct run without the ranks and threads its prep stated; a send
over a folder changed since its plan.

The scheduler's submit command is a stub where the machine's record says it
is, off PATH, that queues nothing and writes every call down
(`support.road.a_machine_with_queues`).  Nothing here launches an engine.
"""
from __future__ import annotations

import json

import pytest
from molbuilder.calculation import open as open_calculation

from support.road import (a_machine_with_queues, calls_made, described,
                          jobset, prep_groups, read_request, road_tree,
                          stage_file, two_queues)


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    """A machine whose record names two queues -- `debug` (15 minutes) and
    `htc` (4 hours) -- an `sbatch` that writes down each call and refuses
    it (no scheduler text in the basic tests), and the H2 ladder described
    on it: ``(bundle, calls)``.  The calculation states its wall and its
    memory -- its job request's `allocation` -- as a run on a scheduler
    does, or prep refuses (`architecture.md` § 5.2); its QUEUE each prep
    names for its own stage (`--domain`), which is what this file is
    about."""
    calls = a_machine_with_queues(tmp_path, monkeypatch, two_queues())
    return described(road_tree(tmp_path, monkeypatch),
                     allocation={"time": "0-01:00:00", "mem": "8G"}), calls


from support.road import sbatch_line as _line


def _flag(argv, flag):
    return argv[argv.index(flag) + 1]


def _ledger(bundle):
    from molbuilder.jobset import ledger
    return ledger.read(bundle)


def test_the_queue_prep_baked_belongs_to_its_own_stage(cluster):
    """`prep task --stage coarse --domain debug` names coarse's queue -- not
    medium's.  Medium, prepared naming none, is refused at its prep with the
    record's queues listed (a run on a scheduler names its queue,
    `architecture.md` § 5.2); named, its header carries its own -- and
    launch sends each stage's own header.

    MUTATION THIS MUST FAIL AGAINST: a header rendered from another stage's
    placement (medium's on coarse's `debug`)."""
    bundle, calls = cluster
    prep_groups(bundle, stages=("coarse",),
                more=("--domain", "debug", "--time", "10m"))
    r = prep_groups(bundle, 2, taken=False)
    assert r.exit_code != 0, r.output
    for said in ("the target's record lists:", "htc/debug", "htc/public"):
        assert said in r.output, r.output
    prep_groups(bundle, stages=("medium",), more=("--domain", "htc"))
    for stage, qos in (("coarse", "debug"), ("medium", "public")):
        header = stage_file(bundle, stage, ".sbatch")
        assert f"#SBATCH -q {qos}" in header.read_text().splitlines(), stage
        # MEDIUM'S FIRST LAUNCH from the structure (`--cold`): coarse has
        # not run, and what medium would take from it is not this test's
        # question.
        r = jobset("launch", "task", "--stage", stage, "--bundle", bundle,
                   "--mode", "submit", "--dry-run",
                   *(("--cold",) if stage == "medium" else ()))
        assert r.exit_code == 0, r.output
        assert header.name in _line(r.output), r.output


def test_direct_runs_what_was_typed_and_refuses_what_it_would_not_read(
        cluster):
    """`--mode direct` runs the stage's own wrapper here, the ranks and
    threads its prep stated as arguments; a submitted job's wall (`--time`)
    beside it is refused by name.
    A bundle whose config says `launch.mode: submit` launches that way when
    nothing is typed -- sending the header its prep wrote -- and `--mode
    direct` typed over it runs here.

    MUTATION THIS MUST FAIL AGAINST: a direct run without -np/-omp."""
    bundle, _calls = cluster
    prep_groups(bundle, stages=("coarse",),
                more=("--np", "4", "--cpus-per-task", "2", "--domain", "htc"))
    r = jobset("launch", "task", "--stage", "coarse", "--bundle", bundle,
               "--mode", "direct", "--dry-run")
    assert r.exit_code == 0, r.output
    run = next(ln.split() for ln in r.output.splitlines()
               if "WOULD start" in ln)
    assert run[run.index("bash") + 1] == "H2_01_coarse.run.sh", run
    assert (_flag(run, "-np"), _flag(run, "-omp")) == ("4", "2"), run
    r = jobset("launch", "task", "--stage", "coarse", "--bundle", bundle,
               "--mode", "direct", "--time", "1h")
    assert r.exit_code != 0 and "--time" in r.output, r.output

    from molbuilder.runtime_config import write_config_scope
    write_config_scope({"launch": {"mode": "submit"}})
    r = jobset("launch", "task", "--stage", "coarse", "--bundle", bundle, "--dry-run")
    assert r.exit_code == 0, r.output
    assert (stage_file(bundle, "coarse", ".sbatch").name
            in _line(r.output)), r.output
    r = jobset("launch", "task", "--stage", "coarse", "--bundle", bundle,
               "--mode", "direct", "--dry-run")
    assert r.exit_code == 0, r.output


def test_a_send_over_a_folder_changed_since_its_plan_is_refused(cluster):
    """`job-system.md` § 6.0, step 4: the send checks the folder against the
    one its plan was made from -- a file the plan read, written since, is
    refused, saying to launch again; nothing is sent, and the refusal is
    written down.

    API-LEVEL because the road cannot reach it: one `launch` makes its plan
    and sends it in one command, and the folder changes in between only
    while the person reads the question.  The plan and the send are the
    entry's own two calls (`submit.plan_launch`, `submit.send_launch`); the
    change between them is a person's: a line added to the deck by hand.

    MUTATION THIS MUST FAIL AGAINST: the send comparing nothing."""
    from molbuilder.jobset.submit import SubmitError, plan_launch, send_launch
    from molbuilder.jobset.ask import Said
    bundle, calls = cluster
    prep_groups(bundle, stages=("coarse",),
                more=("--domain", "debug", "--time", "10m"))
    attempt = bundle / "01_coarse" / "run-0"

    def plan():                  # the queue its prep placed it on: `debug`
        return plan_launch(open_calculation(bundle), mode="submit",
                           only="coarse",
                           told=dict(kind="task", stage="coarse", trial=None,
                                     mode="submit", flags=[]))

    shown = plan()
    # THE FILE THE PLAN READ -- prep's deck in the stage's folder, which the
    # run is filled from at the send (`_Member.read_from`).
    deck = next((bundle / "01_coarse").glob("*.fdf"))
    assert any(deck.name in r for r in shown.reads), shown.reads
    deck.write_text(deck.read_text() + "# looked over before the send\n")
    with pytest.raises(SubmitError) as e:
        send_launch(shown, said=Said(True, "yes (--yes)"))
    said = str(e.value)
    assert "the folder changed since this launch was planned" in said, said
    assert deck.name in said and "Launch again" in said, said
    assert calls_made(calls) == [] and not (attempt / "run.json").exists()
    assert _ledger(bundle)[-1]["decision"] == "refused"


def _steps_run(plan, text: str, cwd):
    """Every script a walk's steps run, and their walks' in turn -- the
    folder each step goes to from ``cwd``, where the walk runs, and the
    script it runs there with bash -- each as the plan leaves it."""
    import shlex
    out = []
    for line in text.splitlines():
        if 'run_member "' not in line:
            continue
        words = shlex.split(line.strip())
        at = words.index("run_member")
        assert words[at + 3] == "bash", line
        folder = cwd / words[at + 2]
        script = folder / words[at + 4]
        out.append(script)
        if plan.writes.is_file(script):
            out += _steps_run(plan, plan.writes.read_text(script), folder)
    return out


def test_a_groups_run_in_phases_is_walked_by_its_own_walk(tmp_path,
                                                          monkeypatch):
    """`job-system.md` § 6.0, step 1 -- a group's one job runs each member's
    run: "a run of points, its points".  A SIESTA displacement sweep
    (`engines/vibration.md` § 5.9) of a structure stated relaxed -- its
    stages relax nothing, so none builds on another and they may share a
    job (`execution/job-request.md` § 3.3) -- a second stage of its own
    displacement added on Task setup and put in the first stage's group,
    prepared as group 1 and its launch planned: every step of the group's
    walk runs a script the launch leaves -- each stage's own walk, written
    by the plan, whose steps run the run's calls.

    API-LEVEL: the plan is the launch verb's own (`submit.plan_launch`); a
    send would start the engine.

    THE SILENT FAILURE: the group's job stepping into each stage's run for
    a run script a run in phases does not have there -- every stage
    failing at once, its calls never run.  MUTATION THIS MUST FAIL
    AGAINST: `_plan_group` walking every member as a single run
    (`_walk_of([m], base)` for a run of points too)."""
    from molbuilder.jobset.submit import plan_launch
    from support.road import save_both, set_by_the_person
    bundle = described(road_tree(tmp_path, monkeypatch),
                       calculation="vibration")
    set_by_the_person(bundle, {"already_relaxed": True})
    task = json.loads((bundle / "task.json").read_text())
    request = read_request(bundle)
    task["stages"].append({"name": "fine",
                           "overrides": {"fc_displacement": 0.02}})
    task["varies"] = sorted(set(task.get("varies") or [])
                            | {"fc_displacement"})
    request["stages"]["fine"] = {"group": 1}
    r = save_both(bundle, task, request)
    assert r.status_code == 200, r.get_json()
    prep_groups(bundle, 1)

    plan = plan_launch(open_calculation(bundle), mode="direct", group=1,
                       record=False,
                       told=dict(kind="task", stage=None, trial=None,
                                 mode="direct", flags=[]))
    (sub,) = plan.submissions
    walk = sub.cwd / sub.command[-1]
    ran = _steps_run(plan, plan.writes.read_text(walk), sub.cwd)
    # Each stage's walk, then its run's one call: fc.
    assert len(ran) == 4, ran
    assert all(plan.writes.is_file(s) for s in ran), [
        s.relative_to(bundle) for s in ran if not plan.writes.is_file(s)]
    assert {s.relative_to(bundle).parts[0] for s in ran} == {
        "01_freq", "02_fine"}, ran


def test_a_calculation_whose_machine_record_is_gone_is_refused(cluster):
    """`job-system.md` R-L38: a launch reads the calculation's own copy of
    its machine's record, which its prep wrote, first, in every mode; a copy
    that is gone is refused -- *"a calculation is launched after its prep,
    which copies the record"* -- never read past to this machine's record.
    The copy is taken away after prep, as a person's hand would.

    THE SILENT FAILURE: the job sent with another machine's scheduler line
    -- this one's -- for a calculation prepared for a cluster."""
    from molbuilder.scheduler.record import calculation_record
    bundle, calls = cluster
    prep_groups(bundle, stages=("coarse",), more=("--domain", "debug"))
    calculation_record(bundle).unlink()
    r = jobset("launch", "task", "--stage", "coarse", "--bundle", bundle,
               "--mode", "submit", "--yes")
    assert r.exit_code != 0, r.output
    assert "holds no record of its machine" in r.output, r.output
    assert calls_made(calls) == [], calls_made(calls)


def test_a_calculation_whose_machine_record_names_no_machine_is_refused(
        cluster):
    """`job-system.md` R-L38 and `preparing-for-another-machine.md` § 4: a
    calculation's copy of its machine's record that names no machine is no
    answer to *which machine* -- refused, never any target's -- by the
    copy's one reader, so the launch refuses it as prep's next look would,
    in the same words.
    The name is taken out of the copy after prep, as a person's hand would.

    THE SILENT FAILURE: the job sent on a record that says no machine,
    with whatever scheduler line it happens to carry."""
    from molbuilder.scheduler.record import calculation_record
    bundle, calls = cluster
    prep_groups(bundle, stages=("coarse",), more=("--domain", "debug"))
    copy = calculation_record(bundle)
    record = json.loads(copy.read_text())
    assert record.pop("machine"), "prep names the machine it sets"
    copy.write_text(json.dumps(record))
    r = jobset("launch", "task", "--stage", "coarse", "--bundle", bundle,
               "--mode", "submit", "--yes")
    assert r.exit_code != 0, r.output
    assert "names no machine" in r.output, r.output
    assert calls_made(calls) == [], calls_made(calls)


def test_from_naming_a_run_of_a_stage_taken_out_is_refused_saying_so(
        tmp_path, monkeypatch):
    """`job-system.md` R-L37 and `project-layout.md` § 4.2: a stage that
    has run, taken out of the description, keeps its folder and runs, and
    nothing continues from it -- `--from` naming one of its runs is refused
    before anything is sent, saying the description no longer holds that
    stage, and the ways on.  `coarse` is launched on the road and left
    going (no engine runs), then taken out of the description and the job
    request by hand -- the description is the person's to write, on Task
    setup or by hand (*Changed after it ran*) -- and `medium` prepared.
    THE SILENT FAILURE: the refusal saying the run is in no stage folder of
    the calculation, which sends the person looking for a folder that is
    there."""
    from support.road import (left_in_the_background, prepared_here,
                              write_request)
    calc, _run, _names = prepared_here(tmp_path, monkeypatch, "sleep 60;")
    with left_in_the_background("task", "--stage", "coarse", "--bundle",
                                calc):
        pass
    task = json.loads((calc / "task.json").read_text())
    request = read_request(calc)
    task["stages"] = [st for st in task["stages"] if st["name"] != "coarse"]
    request["stages"] = {k: {**v, "group": v["group"] - 1}
                         for k, v in request["stages"].items()
                         if k != "coarse"}
    (calc / "task.json").write_text(json.dumps(task, indent=2))
    write_request(calc, request)
    first = task["stages"][0]["name"]
    prep_groups(calc, stages=(first,))
    r = jobset("launch", "task", "--stage", first, "--from",
               "01_coarse/run-0", "--bundle", calc, "--mode", "direct",
               "--dry-run", "--yes")
    words = " ".join(r.output.split())
    assert r.exit_code != 0, r.output
    assert ("--from '01_coarse/run-0': a run of 'coarse', which the "
            "description no longer holds -- nothing continues from a stage "
            "removed; describe it again, or name a run of a stage it "
            "holds.") in words, words


def test_a_warm_launch_again_from_its_run_still_going_is_refused_naming_it(
        tmp_path, monkeypatch):
    """A warm launch again from a run of one still going that holds none of
    its stage's files yet must be refused naming that run as still going,
    its state as `status` says it, with the cold launch in a line to type
    -- or it is said to have left nothing and a cold run starts beside it
    (`execution/job-system.md` § 5.4, R-L47; *Every refusal*: "names the
    way on in lines you can type")."""
    from support.real_runs import stage_status
    from support.road import (each_is_taken, left_in_the_background,
                              prepared_here, printed_commands, until)
    calc, run, names = prepared_here(tmp_path, monkeypatch, "sleep 60;")
    with left_in_the_background("task", "--stage", "coarse", "--bundle",
                                calc):
        until(lambda: (run / names.name(".runwrap.log")).is_file(),
              within=15, what="its start")
        st = stage_status(calc, "coarse")
        r = jobset("launch", "task", "--stage", "coarse", "--bundle", calc,
                   "--mode", "direct", "--dry-run", "--yes")
        words = " ".join(r.output.split())
        assert r.exit_code != 0, words
        assert st.state == "running", st
        assert ("01_coarse/run-0) is still going "
                f"({st.state} -- {st.detail}) and holds none") in words, words
        typed = list(printed_commands(r.output))
        assert typed and all(w[:4] == ["launch", "task", "--stage", "coarse"]
                             and "--cold" in w for w in typed), r.output
        assert each_is_taken(r.output) == len(typed), r.output
    assert "Did it run?" not in words, words
    assert "left nothing to go on from" not in words, words


def test_from_on_a_pyscf_stage_set_clean_is_refused_in_no_other_engines_words(
        tmp_path, monkeypatch):
    """`job-system.md` § 5.4: a stage whose description says `restart: clean`
    carries none of the files a continuation copies, so `--from` naming a run
    for it is refused before anything is sent, saying why and the ways on --
    in words that hold for the stage's own engine.  A PySCF optimization's
    second stage, set clean on Task setup's stage table, `--from` its first
    stage's run.  THE SILENT FAILURE (the F12 review, r2-1 F3): the refusal
    telling a PySCF person their deck omits `MD.UseSaveXV / DM.UseSaveDM /
    MD.UseSaveCG`, SIESTA's keywords, which no PySCF deck has."""
    from molbuilder.jobset.materialize import latest_attempt
    from molbuilder.runrecord import write_launch
    from support.road import description_with_overrides, save_both
    bundle = described(road_tree(tmp_path, monkeypatch), engine="pyscf",
                       stage_strategy="publishable")
    names = [st["name"] for st in
             json.loads((bundle / "task.json").read_text())["stages"]]
    assert len(names) >= 2, names
    first, second = names[:2]
    task = description_with_overrides(bundle, {second: {"restart": "clean"}})
    assert save_both(bundle, task, read_request(bundle)).status_code == 200
    prep_groups(bundle, stages=(first,))
    prep_groups(bundle, stages=(second,))
    first_dir = next(p for p in bundle.iterdir()
                     if p.is_dir() and p.name.endswith("_" + first))
    write_launch(latest_attempt(first_dir), mode="here",
                 command=["bash", "run.sh"])
    r = jobset("launch", "task", "--stage", second, "--from",
               f"{first_dir.name}/run-0", "--bundle", bundle, "--mode",
               "direct", "--dry-run", "--yes")
    words = " ".join(r.output.split())
    assert r.exit_code != 0, r.output
    assert "`restart: clean`" in words, words
    assert not any(k in words for k in ("MD.UseSaveXV", "DM.UseSaveDM",
                                        "MD.UseSaveCG")), words
