"""The order a SIESTA vibration's Raman calls run in, and which run at all
(`engines/vibration-raman.md` § 3; `execution/runs-of-points.md` § 1.2,
*The kind's pick*): every mode's calls are planned at the force constants,
and the stage's ``raman-order`` weights choose -- 0 off, 1 on, above 1 on
and ahead, a mode with no line as the stage's *Raman for* picks it.  Before
each call the pick names the next in the container's ``next-point``;
naming none ends the calls, those never picked *left out*, and the run is
finished.  A launch again writes no pick of its own: it asks the same pick,
dry, and with nothing to pick runs the run's end alone.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from molbuilder.kind_table import run_of_points
from molbuilder.runpoints import (add_point, empty_index, rows_and_queue,
                                  rows_of)
from molbuilder.siesta.vibration_phases import (OPTICAL, Call, count_words,
                                                point_entry, stage_weights)

#: *Raman for* as a run records it: the modes between 150 and 400 cm⁻¹ --
#: of the three below, modes 2 and 3 on with no line, mode 1 off.
_RANGE = {"modes": "range", "freq_min_cm1": 150.0, "freq_max_cm1": 400.0}


def _index(**stamps):
    """A run's index as launch and its force constants' planning write it
    (`runpoints.empty_index`, `add_point`): the relaxation and the force
    constants done, then the equilibrium and both calls of three modes at
    100, 200 and 300 cm⁻¹ -- ``stamps`` by folder, what the run did since."""
    index = empty_index(stage="freq",
                        record=run_of_points("vibration", "siesta"),
                        facts={"phases": ["relax", "fc", "optical"],
                               "selection": {"asked": _RANGE}})
    for rel in ("relax", "fc"):
        add_point(index, rel=rel, words=rel, phase=rel, round=rel)
        index["points"][-1].update(ended="t", exit=0, started="t")
    calls = [Call(OPTICAL, "f000", mode=None, side=0)] + [
        Call(OPTICAL, f"f{2 * m - 1 + (side < 0):03d}", mode=m, side=side,
             frequency_cm1=100.0 * m, dq_amu12_ang=0.1)
        for m in (1, 2, 3) for side in (+1, -1)]
    for c in calls:
        e = point_entry(c, "CO2")
        add_point(index, rel=e["rel"], words=e["words"], phase=e["phase"],
                  round=e["round"], must_hold=e["must_hold"],
                  verdict_counts=e["verdict_counts"], needs=["fc"],
                  planned_by="fc", facts=e["facts"])
        index["points"][-1].update(stamps.get(c.name, {}))
    return index


def _coming(stage, index):
    """What is to come, as the job composes it -- the ``queue`` part its
    index names, over the run's rows (`runpoints.rows_and_queue`) -- the
    folder names in turn order."""
    run = stage / "run-1"
    run.mkdir(parents=True, exist_ok=True)
    _rows, queue = rows_and_queue(index, run)
    return [rel.split("/")[-1] for rel in queue.turns], queue


def test_the_weights_file_reads_a_mode_from_1_and_a_weight_from_0(tmp_path):
    """Part 0, item 2: each line a mode and its weight, a mode listed twice
    its last line, a comment after ``#`` and a blank line nothing; a line
    for mode 0 (the equilibrium), a negative weight, one that is not a
    number and a line short of its weight are lines read wrong, said and
    skipped -- never a stop; no file, no line."""
    stage = tmp_path / "01_freq"
    stage.mkdir()
    assert stage_weights(stage) == ({}, [])
    (stage / "raman-order").write_text(
        "# mode weight\n3 2\n2 5   # the bend\n\n0 1\n4 -1\n5 nan\n6\n"
        "half a line\n3 4\n", encoding="utf-8")
    assert stage_weights(stage) == ({3: 4.0, 2: 5.0},
                                    ["0 1", "4 -1", "5 nan", "6",
                                     "half a line"])


def test_what_is_to_come_follows_the_weights_and_raman_for(tmp_path):
    """Part 0, items 2-3: with no file, the modes *Raman for* picks run, in
    mode order, the equilibrium first; a line sets a mode's weight -- 0 off,
    the largest first, +δQ before −δQ; a mode whose first call the walk has
    picked runs its other next, whatever its weight now; a call ended is
    out; with no mode on, nothing.  Beside each call, its mode's weight,
    where it comes from and its place, in words."""
    stage = tmp_path / "01_freq"
    turns, _q = _coming(stage, _index())
    assert turns == ["f000", "f003", "f004", "f005", "f006"]
    (stage / "raman-order").write_text("3 2\n2 0\n1 1\n", encoding="utf-8")
    turns, queue = _coming(stage, _index())
    assert turns == ["f000", "f005", "f006", "f001", "f002"]
    assert queue.beside["optical/f003"]["coming"] == "weight 0 (its line), off"
    assert queue.beside["optical/f005"]["coming"] == \
        "weight 2 (its line), #2 to run"
    begun = _index(f000={"ended": "t", "exit": 0},
                   f001={"picked": "t", "started": "t"})
    (stage / "raman-order").write_text("3 2\n2 0\n1 0\n", encoding="utf-8")
    turns, _q = _coming(stage, begun)
    assert turns == ["f002", "f005", "f006"]
    (stage / "raman-order").write_text("1 0\n2 0\n3 0\n", encoding="utf-8")
    turns, queue = _coming(stage, _index())
    assert turns == [] and queue.why_left_out == "its mode is off"
    assert queue.none_left == ("no mode on is left to run: raise a weight in "
                               "01_freq/raman-order")


def test_the_pick_ends_the_calls_left_out_and_the_run_finished(tmp_path):
    """`runs-of-points.md` § 1.2, rules 3, 5, 7: the pick stamps the call it
    names; a pick that finds nothing records why, and the run's end then
    stamps every call never picked *left out* -- ended, never short of done
    -- and the run is finished."""
    from molbuilder.runpoints import LEFT_OUT, close, pick, run_state
    stage = tmp_path / "01_freq"
    (stage / "run-1").mkdir(parents=True)
    (stage / "raman-order").write_text("2 5\n", encoding="utf-8")
    index = _index()
    _rows, queue = rows_and_queue(index, stage / "run-1")
    assert pick(index, queue, "t1") == "optical/f000"
    for name in ("f000", "f003", "f004", "f005", "f006"):
        e = next(p for p in index["points"] if p["rel"] == f"optical/{name}")
        e.update(picked="t", started="t", ended="t", exit=0)
        # ...each leaving what it must hold, as a call done leaves it.
        for _held, words in e["must_hold"]:
            (stage / "run-1" / e["rel"]).mkdir(parents=True, exist_ok=True)
            (stage / "run-1" / e["rel"] / words).write_text("x\n")
    rows, queue = rows_and_queue(index, stage / "run-1")
    assert pick(index, queue, "t2") is None
    assert index["pick_ended"] == {"how": "empty", "why": "its mode is off"}
    close(index, rows)
    rows = rows_of(index, stage / "run-1")
    assert [r["state"] for r in rows if r["rel"] in (
        "optical/f001", "optical/f002")] == [LEFT_OUT, LEFT_OUT]
    assert all(not r["done"] for r in rows if r["state"] == LEFT_OUT)
    # FINISHED: every call done or left out (rule 7), the calls left out
    # counted and never named short of done.
    assert run_state(rows, index) == ("finished", None)
    assert count_words(rows, index["facts"]).endswith(
        "optical 5 of 7 done (2 left out)"), count_words(rows, index["facts"])


def test_a_pick_that_fails_leaves_every_call_not_ended_not_run(tmp_path):
    """`runs-of-points.md` § 1.2, rule 8: a pick that fails is recorded,
    and the run's end stamps each call not ended *not run*, its reason the
    pick's failure -- never *left out*, which is the pick's choice -- and
    the run is failed, its first call short of done named.  THE SILENT
    FAILURE: a run whose pick broke read as finished, its calls left out."""
    from molbuilder.runpoints import NOT_RUN, close, pick_failed, run_state
    stage = tmp_path / "01_freq"
    (stage / "run-1").mkdir(parents=True)
    index = _index(f000={"picked": "t", "started": "t", "ended": "t",
                         "exit": 0})
    # ...THE EQUILIBRIUM COMPUTED: its call's own file there, done.
    e = next(p for p in index["points"] if p["rel"] == "optical/f000")
    for _held, name in e["must_hold"]:
        (stage / "run-1" / e["rel"]).mkdir(parents=True, exist_ok=True)
        (stage / "run-1" / e["rel"] / name).write_text("x\n")
    pick_failed(index, "mb_vibration.pyz pick exited 1")
    close(index, rows_of(index, stage / "run-1"))
    rows = rows_of(index, stage / "run-1")
    assert {(r["state"], r["why"]) for r in rows
            if r["rel"].startswith("optical/") and r["rel"] != "optical/f000"
            } == {(NOT_RUN, "the pick failed: mb_vibration.pyz pick exited 1")}
    state, why = run_state(rows, index)
    assert state == "failed" and why.startswith(
        "mode 1 (100 cm⁻¹), +δQ: not run -- the pick failed: "
        "mb_vibration.pyz pick exited 1"), why


def _launched_h2(tmp_path, monkeypatch):
    """The road's H2 vibration, prepared with Raman on and launched once --
    its first run standing as one whose force constants planned the three
    calls of its one mode, the equilibrium and the mode's two sides.  The
    launch is sent with an activation that fails, so no engine runs."""
    from conftest import write_machine_record
    from support.road import (SHELL_CARRIED, described, jobset, prep_groups,
                              road_tree, set_by_the_person)
    from molbuilder.jobset.materialize import latest_attempt
    from molbuilder.jobset.naming import stage_home
    from molbuilder.runpoints import index_path, read_index, write_index
    from molbuilder.task import of as task_of
    for var in SHELL_CARRIED:
        monkeypatch.delenv(var, raising=False)
    write_machine_record(env_init={"activation": "false",
                                   "preamble": "true"})
    bundle = described(road_tree(tmp_path, monkeypatch, engine="siesta"),
                       engine="siesta", calculation="vibration",
                       name="H2vib")
    set_by_the_person(bundle, {"compute_raman": True})
    prep_groups(bundle, stages=("freq",))
    home = stage_home(bundle, task_of(bundle), "freq")
    run0, names = latest_attempt(home.dir), home.names
    jobset("launch", "task", "--bundle", bundle, "--mode", "direct",
           "--foreground", "--yes")
    path = index_path(run0, names)
    index = read_index(path)
    for e in index["points"]:
        e.update(ended="t", exit=0, started="t")
    index["facts"]["selection"] = {"asked": {"modes": "all",
                                             "freq_min_cm1": None,
                                             "freq_max_cm1": None}}
    label = task_of(bundle).label
    for name, mode, side in [("f000", None, 0), ("f001", 1, 1),
                             ("f002", 1, -1)]:
        c = Call(OPTICAL, name, mode=mode, side=side,
                 frequency_cm1=100.0 * (mode or 0), dq_amu12_ang=0.1)
        e = point_entry(c, label)
        add_point(index, rel=e["rel"], words=e["words"], phase=e["phase"],
                  round=e["round"], must_hold=e["must_hold"],
                  verdict_counts=e["verdict_counts"], needs=["fc"],
                  planned_by="fc", facts=e["facts"])
        (run0 / c.rel).mkdir(parents=True, exist_ok=True)
        (run0 / c.rel / "coordinates.fdf").write_text("x\n")
    write_index(path, index)
    return bundle, home, run0, names, path


def test_the_pick_step_names_its_call_where_the_walk_reads_it(
        tmp_path, monkeypatch):
    """Rule 3, the pick's step on the job (`mb_vibration.pyz pick`, run in
    the run's `optical/`): the call it names written whole in `next-point`,
    stamped picked, its pick recorded -- what a script reads by the run's
    folder (`postprocess.next_optical_call`) -- and, with no mode on, the
    file emptied and the pick's end recorded; the equilibrium ended and the
    mode on again, its +δQ named, recorded with its mode's weight then.  The
    stage's weights read by
    the stage the path lies in (`postprocess.read_raman_order`), and what
    is to come by `postprocess.raman_queue`; a path not there refused by
    each."""
    from molbuilder.postprocess import (next_optical_call, raman_queue,
                                        read_raman_order)
    from molbuilder.runpoints import read_index, stamp_end, write_index
    from molbuilder.runrecord import stamp
    from molbuilder.spectra.siesta_vibration import pick_call
    bundle, home, run0, names, path = _launched_h2(tmp_path, monkeypatch)
    deck = run0 / "optical" / names.name(".fdf")
    (home.dir / "raman-order").write_text("1 5\n0 1\n", encoding="utf-8")
    pick_call(deck)
    nxt = run0 / "optical" / "next-point"
    assert nxt.read_text() == "f000\n"
    index = read_index(path)
    assert next(e for e in index["points"]
                if e["rel"] == "optical/f000")["picked"] is not None
    for asked in (run0, path, run0 / "optical"):
        assert next_optical_call(asked) == {"call": "f000", "mode": None,
                                            "weight": None}, asked
    assert read_raman_order(run0) == ({1: 5.0}, ["0 1"])
    # ...ITS WALK OVER (its launch's activation failed), what is to come is
    # what a launch again would run: no call done, none picked.
    queue = raman_queue(home.dir)
    assert [(q["call"], q["turn"]) for q in queue] == [
        ("f000", 0), ("f001", 1), ("f002", 2)], queue
    with pytest.raises(ValueError, match="lies in no stage"):
        read_raman_order(bundle)
    # ...A PATH NOT THERE refused by each, never answered as no file or no
    # run (`engines/vibration-postprocessing.md`, the script's table).
    for door in (read_raman_order, raman_queue, next_optical_call):
        with pytest.raises(FileNotFoundError):
            door(run0 / "not-there")
    (home.dir / "raman-order").write_text("1 0\n", encoding="utf-8")
    pick_call(deck)
    assert nxt.read_text() == ""
    assert read_index(path)["pick_ended"] == {"how": "empty",
                                              "why": "its mode is off"}
    # ...THE EQUILIBRIUM ENDED, mode 1 on again at 5: the pick names its
    # +δQ, and records the call, its mode and its mode's weight then
    # (`engines/vibration-raman.md` § 3.2, note 1).
    index = read_index(path)
    stamp_end(index, "optical/f000", stamp(), 0, None)
    write_index(path, index)
    (home.dir / "raman-order").write_text("1 5\n", encoding="utf-8")
    pick_call(deck)
    assert nxt.read_text() == "f001\n"
    assert next_optical_call(run0) == {"call": "f001", "mode": 1,
                                       "weight": 5.0}


def test_a_weight_changed_while_a_call_runs_shows_in_its_next_status_line(
        tmp_path, monkeypatch):
    """A weight changed in the stage's `raman-order` while a call runs must
    show in that call's next status line, never the order the last pick saw,
    which the next pick no longer follows (`execution/run-reports.md` § 2.8;
    Sol, 2026-12-30).  The road's H2 run: its pick names the equilibrium,
    whose start is stamped as `point started` stamps it; the member monitor
    of that call reads its line with mode 1 at 5; the file then says 2, the
    run's index unchanged, and the same monitor's next line says 2
    (`runs-of-points.md` § 1.2, rule 4; `engines/vibration-raman.md` § 3.1,
    item 5).  THE SILENT FAILURE: an hours-long call whose every message
    names the weight the last pick read."""
    import time
    from molbuilder.monitor import WatchedRun
    from molbuilder.runpoints import read_index, stamp_start, write_index
    from molbuilder.runrecord import stamp
    from molbuilder.spectra.siesta_vibration import pick_call
    _bundle, home, run0, names, path = _launched_h2(tmp_path, monkeypatch)
    order = home.dir / "raman-order"
    order.write_text("1 5\n", encoding="utf-8")
    pick_call(run0 / "optical" / names.name(".fdf"))
    index = read_index(path)
    stamp_start(index, "optical/f000", stamp())
    write_index(path, index)
    watched = WatchedRun(names, directory=run0 / "optical" / "f000",
                         launched_in=run0)
    now = time.time()
    line = watched.read(now - 1, now).as_text()
    assert "next mode 1 (100 cm⁻¹), +δQ (weight 5)" in line, line
    order.write_text("1 2\n", encoding="utf-8")
    line = watched.read(now - 1, now + 10).as_text()
    assert "next mode 1 (100 cm⁻¹), +δQ (weight 2)" in line, line


def test_a_launch_again_writes_no_pick_and_with_none_on_runs_the_end_alone(
        tmp_path, monkeypatch):
    """Rules 2 and 10: a launch again writes no `next-point` -- its walk's
    pick names each call on the job -- and, asked dry here with no mode on
    and no other call to walk, runs no call: the run's end alone, in the
    run's `optical/`, the pick's end recorded in the index it writes, so
    the end stamps the calls not done *left out*.  The road's H2 run: its
    equilibrium and mode 1's +δQ done, its −δQ failed; mode 1 then set
    off.

    A STAND-IN, FOR A NAMED NEED (`process/testing.md` § 3b): the done door
    is answered for the calls the run computed, as their files would."""
    from molbuilder import calculation as _calc
    from molbuilder.jobset import continuation
    from molbuilder.jobset.submit import plan_launch
    from molbuilder.runpoints import index_path, read_index, write_index
    bundle, home, run0, names, path = _launched_h2(tmp_path, monkeypatch)
    index = read_index(path)
    for e in index["points"]:
        if e["rel"].startswith("optical/"):
            e.update(picked="t", started="t", ended="t",
                     exit=1 if e["rel"] == "optical/f002" else 0)
    write_index(path, index)
    done = {"relax", "fc", "optical/f000", "optical/f001"}
    monkeypatch.setattr(continuation, "point_done",
                        lambda calc, stage, prev, folder, pt, names,
                        st=None: (pt.rel in done, None))
    (home.dir / "raman-order").write_text("1 2\n", encoding="utf-8")
    plan = plan_launch(_calc.open(bundle), mode="direct", told={},
                       record=False, only="freq")
    run1 = home.dir / "run-1"
    assert not plan.writes.is_file(run1 / "optical" / "next-point")
    written = json.loads(plan.writes.read_text(index_path(run1, names)))
    assert written["pick_ended"] is None
    # ...THE CALL OPENED AGAIN HOLDS WHAT IS ITS OWN, never the programs:
    # it runs `optical/`'s (`runs-of-points.md` § 1.2, *What a planned
    # point's folder holds*; § 3, op. 6).
    again = run1 / "optical" / "f002"
    assert plan.writes.is_file(again / names.run_script), \
        [str(p) for p in plan.writes.writes()]
    assert not [p for p in plan.writes.writes()
                if Path(p).parent == again and Path(p).suffix == ".pyz"]
    (home.dir / "raman-order").write_text("1 0\n", encoding="utf-8")
    plan = plan_launch(_calc.open(bundle), mode="direct", told={},
                       record=False, only="freq")
    written = json.loads(plan.writes.read_text(index_path(run1, names)))
    assert written["pick_ended"] == {"how": "empty",
                                     "why": "its mode is off"}, written
    walk = next(plan.writes.read_text(p) for p in plan.writes.writes()
                if str(p).endswith("-sweep.run.sh"))
    assert names.name(".finish.sh") in walk and "pick.sh" not in walk, walk


def test_status_says_each_calls_weight_and_place_and_why_one_was_left_out(
        tmp_path, monkeypatch):
    """Part 0, item 5; `runs-of-points.md` § 1.2, rules 4 and 9: the road's
    H2 run ended -- its equilibrium and mode 1's +δQ done, its −δQ left out
    when mode 1 was off -- and mode 1 then set to 2.  `jobset status freq`
    says each call by its own word, a call left out with its kind's reason,
    and beside it what is to come as a launch again would run it: *weight 2
    (its line), next* -- the run's count too.  (A left-out call's folder read
    alone, as the Results tab reads it, is the real run's,
    `test_siesta_vibration_e2e.py`.)  THE SILENT FAILURE: a call left out
    shown with no reason, or as not run, and nothing said of what a raised
    weight will run.

    A STAND-IN, FOR A NAMED NEED (`process/testing.md` § 3b): the done door
    is answered for the calls the run computed, as their files would."""
    from support.road import jobset
    from molbuilder.jobset import continuation
    from molbuilder.runpoints import read_index, write_index
    bundle, home, _run0, names, path = _launched_h2(tmp_path, monkeypatch)
    index = read_index(path)
    for e in index["points"]:
        if e["rel"] in ("optical/f000", "optical/f001"):
            e.update(picked="t", started="t", ended="t", exit=0)
        elif e["rel"] == "optical/f002":
            e.update(left_out="its mode is off")
    index["pick_ended"] = {"how": "empty", "why": "its mode is off"}
    write_index(path, index)
    done = {"relax", "fc", "optical/f000", "optical/f001"}
    monkeypatch.setattr(continuation, "point_done",
                        lambda calc, stage, prev, folder, pt, names,
                        st=None: (pt.rel in done, None))
    (home.dir / "raman-order").write_text("1 2\n", encoding="utf-8")
    said = jobset("status", "freq", "--bundle", bundle)
    assert said.exit_code == 0, said.output
    row = next(ln for ln in said.output.splitlines()
               if ln.lstrip().startswith("mode 1 (100 cm⁻¹), −δQ"))
    assert "left out -- its mode is off" in row and \
        "weight 2 (its line), next" in row, row
    # ...AND THE RUN'S COUNT, the next call and how many modes on are left,
    # as a launch again would run them.
    detail = next(ln for ln in said.output.splitlines()
                  if ln.lstrip().startswith("detail"))
    assert ("(1 left out) · next mode 1 (100 cm⁻¹), −δQ (weight 2) · 1 mode "
            "on left") in detail, detail


def test_the_pace_counts_only_the_calls_still_to_come(tmp_path):
    """What is left to run, as the pace and the time-limit warning count
    it, must count the call the pick named while it runs and the calls to
    come, never a call of a mode off (`execution/runs-of-points.md` § 4.7).
    The equilibrium picked and started; mode 2 put ahead and mode 3 on by
    *Raman for*, to come; mode 1 off (`runpoints.left_to_run`, over the
    rows the job composes, `runpoints.rows_and_queue`).  THE SILENT
    FAILURE: a pace counting every call planned, a time-limit warning for
    calls that never run -- or one forgetting the call underway."""
    from molbuilder.runpoints import left_to_run, pick, stamp_start
    stage = tmp_path / "01_freq"
    run = stage / "run-1"
    run.mkdir(parents=True)
    (stage / "raman-order").write_text("2 5\n", encoding="utf-8")
    index = _index()
    _rows, queue = rows_and_queue(index, run)
    pick(index, queue, "t1")
    stamp_start(index, "optical/f000", "t1")
    rows, _queue = rows_and_queue(index, run)
    assert sorted(r["rel"] for r in left_to_run(rows)) == [
        "optical/f000", "optical/f003", "optical/f004", "optical/f005",
        "optical/f006"]


def test_a_pick_that_fails_on_the_job_is_recorded_and_ends_the_loop(
        tmp_path, monkeypatch):
    """Rule 8, on the job: `point pick` -- the report step the pick script
    runs -- whose kind's step exits non-zero records how the pick ended,
    failed and why, and exits non-zero, which ends the walk's loop.  The
    road's H2 run; the kind's step stood in by a bundle that is not there,
    which exits non-zero as a pick that fails does.  THE SILENT FAILURE: a
    failed pick that leaves nothing in the index, its calls then read
    *left out*."""
    from molbuilder.monitor import _point_main
    from molbuilder.runpoints import read_index
    bundle, home, run0, names, path = _launched_h2(tmp_path, monkeypatch)
    monkeypatch.chdir(run0 / "optical")
    rc = _point_main(["pick", "--label", names.label, "--stage",
                      names.stage, "--deck", names.name(".fdf"),
                      "--bundle", "nowhere.pyz", "--pick", "pick"])
    assert rc != 0
    assert read_index(path).get("pick_ended") == {
        "how": "failed", "why": "nowhere.pyz pick exited 1"}


def test_the_runs_end_at_the_loops_end_runs_once(tmp_path, monkeypatch):
    """Rule 6: every mode on (the default), the last call's `point ended`
    ran the run's end; the loop's next pick then finds nothing and the walk
    runs the finish script in the container -- `point finish`, which does
    nothing where the index already holds a `finish`.  The road's H2 run.
    THE SILENT FAILURE: the finish step run twice, a second `finish`
    sent."""
    from molbuilder.monitor import _point_main
    from molbuilder.runpoints import read_index, write_index
    bundle, home, run0, names, path = _launched_h2(tmp_path, monkeypatch)
    index = read_index(path)
    index["finish"] = {"started": "t", "ended": "t", "exit": 0}
    write_index(path, index)
    before = path.read_bytes()
    monkeypatch.chdir(run0 / "optical")
    rc = _point_main(["finish", "--label", names.label, "--stage",
                      names.stage, "--deck", names.name(".fdf"),
                      "--bundle", "mb_vibration.pyz", "--finish",
                      "finish-run"])
    assert (rc, path.read_bytes() == before) == (0, True), read_index(path)


def _done_files(run: Path, index, *rels) -> None:
    """Each call at ``rels`` stamped ended with exit 0 and its own files
    left in its folder, as its run leaves a call done."""
    for e in index["points"]:
        if e["rel"] in rels:
            e.update(started="t", ended="t", exit=0)
            for _held, name in e["must_hold"]:
                (run / e["rel"]).mkdir(parents=True, exist_ok=True)
                (run / e["rel"] / name).write_text("x\n")


@pytest.mark.parametrize("case", ["planned, nothing run",
                                  "ended on an empty pick, a call failed"])
def test_a_modes_state_and_place_come_from_its_two_calls(tmp_path, case):
    """A mode's state and place must come from its two calls by
    `engines/vibration-raman.md` § 3.2's rule -- a side failed reads *failed*, never *done*, and
    modes are ranked *next*, 2, … by their first call to come, the
    equilibrium's turn not counted -- or the person sets weights on a wrong
    reading (`engines/vibration-raman.md` § 3.2, *a mode's state and
    place*; `web/spectra.md` § 3.4).  The rows as the run's own writers make
    them (`_index`), through `rows_of` and the kind table's record's `queue`
    part, resolved here, as `continuation.points_state` composes them
    (`runs-of-points.md` § 2.1); once the walk has ended --
    its empty pick and its end stamped by the run's own writers
    (`runpoints.pick_empty`, `runpoints.close`) -- as a launch again would
    walk them, the rows `continuation._with_turns` hands the queue (no
    calculation here to ask it of) (`runs-of-points.md` § 1.2, rule 4)."""
    from molbuilder.kind_table import part
    from molbuilder.runpoints import close, pick_empty, with_queue
    from molbuilder.siesta.vibration_phases import mode_queue
    stage = tmp_path / "01_freq"
    run = stage / "run-1"
    run.mkdir(parents=True)
    index = _index()
    if case == "planned, nothing run":
        (stage / "raman-order").write_text("3 2\n", encoding="utf-8")
        rows = rows_of(index, run)
        asked = rows
        expect = {1: ("queued", "off"), 2: ("queued", "2"),
                  3: ("queued", "next")}
    else:
        _done_files(run, index, "optical/f000", "optical/f005",
                    "optical/f006", "optical/f003")
        for e in index["points"]:
            if e["rel"] == "optical/f004":
                e.update(started="t", ended="t", exit=1)
        pick_empty(index, "its mode is off")
        close(index, rows_of(index, run))
        rows = rows_of(index, run)
        asked = [dict(r, ended=bool(r["done"]), picked=None) for r in rows]
        expect = {1: ("left out", "off"), 2: ("failed", "next"),
                  3: ("done", None)}
    queue = part(run_of_points("vibration", "siesta").queue,
                 record="vibration on siesta", key="points.queue")(
        asked, index["facts"], stage)
    got = {m["index_1based"]: (m["state"], m["place"])
           for m in mode_queue(with_queue(rows, queue))}
    assert got == expect, got


def test_write_weights_writes_the_file_the_run_reads_and_answers_it_read_back(
        tmp_path, monkeypatch, web_client):
    """*Write weights*' route must write the stage's `raman-order` whole --
    creating it on the stage's first write, a mode sent blank losing its
    line, 2.5 kept 2.5 -- and answer the column as read back, or the run
    picks by weights the page never showed (`web/spectra.md` § 3.4, § 6;
    `web/web-api.md`, the weights row).  The road's H2 run, launched and
    its one mode's calls planned, no `raman-order` yet: the column sent as
    the page sends it -- first with no file there, then over one written by
    hand (a comment, mode 1 at 5); the file read through the layer a script
    imports (`postprocess.read_raman_order`); the answer the file written
    and the column the load serves (`raman_stages.weights_of`)."""
    from molbuilder.calculation import open as open_calculation
    from molbuilder.postprocess import read_raman_order
    from molbuilder.spectra.raman_stages import weights_of
    bundle, home, run0, names, path = _launched_h2(tmp_path, monkeypatch)
    order = home.dir / "raman-order"
    assert not order.exists()
    # THE RUN'S FOLDER, the path the page's result lies in -- no engine ran
    # here, so no result file stands in it.
    result = run0
    for by_hand, sent, read in ((None, {"1": 2.5}, ({1: 2.5}, [])),
                                ("# mine\n1 5\n", {"1": None}, ({}, []))):
        if by_hand is not None:
            order.write_text(by_hand, encoding="utf-8")
        r = web_client.post("/api/spectra/weights", json={
            "path": str(result), "stage": "freq", "weights": sent})
        assert r.status_code == 200, r.get_json()
        answer = r.get_json()
        assert (answer["ok"], answer["stage"], answer["written"]) == (
            True, "freq", str(order.resolve())), answer
        assert read_raman_order(home.dir) == read, sent
        column = next(c for c in weights_of(open_calculation(bundle),
                                            result)["stages"]
                      if c["stage"] == "freq")
        assert answer["column"] == column, (answer["column"], column)
