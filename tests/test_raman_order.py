"""The order a SIESTA vibration's Raman points run in
(`engines/vibration.md` § 5.12, item 4): the stage's ``raman-order`` weights
the modes, and the next optical call is the unfinished one whose mode
weighs most -- asked by launch for the first and by each call's record step
after it, through the kind's one door (`runs-of-points.md` § 2.2,
``next_point``).  "Unfinished" is the run's index's: a call ended, or taken
over from an earlier run, is never picked again.
"""
from __future__ import annotations

from molbuilder.spectra.vibration_points import POINTS


def _entry(name, mode, side, **stamps):
    return {"rel": f"optical/{name}", "phase": "optical",
            "facts": {"name": name, "mode": mode, "side": side}, **stamps}


def _index():
    return {"points": [
        {"rel": "relax", "phase": "relax", "facts": {}, "ended": "t"},
        {"rel": "fc", "phase": "fc", "facts": {}, "ended": "t"},
        _entry("f000", None, 0),
        _entry("f001", 1, 1, ended="t"),
        _entry("f002", 1, -1),
        _entry("f003", 2, 1, taken_from="run-0/optical/f003"),
        _entry("f004", 2, -1),
        _entry("f005", 3, 1),
        _entry("f006", 3, -1)]}


def _next(run_dir, index):
    ask = getattr(POINTS, "next_point", lambda run_dir, index: None)
    return ask(run_dir, index)


def test_the_unfinished_call_whose_mode_weighs_most_runs_next(tmp_path):
    run = tmp_path / "01_freq" / "run-1"
    run.mkdir(parents=True)
    (tmp_path / "01_freq" / "raman-order").write_text(
        "# mode weight\n2 3\n3 1\nnot a line\n")
    # mode 2's + side was taken over: its - side is the one left.
    assert _next(run, _index()) == "f004"


def test_with_no_order_file_the_first_unfinished_call_in_the_listing_runs(
        tmp_path):
    run = tmp_path / "01_freq" / "run-1"
    run.mkdir(parents=True)
    index = _index()
    assert _next(run, index) == "f000"
    index["points"][2]["ended"] = "t"                  # the equilibrium ran
    assert _next(run, index) == "f002"                 # mode 1's other side


def test_the_record_steps_pick_is_written_whole_where_the_walk_reads_it(
        tmp_path):
    from molbuilder.runfiles import NEXT_POINT_FILE
    from molbuilder.siesta.vibration_phases import write_next_point
    run = tmp_path / "01_freq" / "run-1"
    (run / "optical").mkdir(parents=True)
    there = write_next_point(run, "f004")
    assert there == run / "optical" / NEXT_POINT_FILE
    assert there.read_text() == "f004\n"
    write_next_point(run, None)
    assert there.read_text() == ""
    assert [p.name for p in (run / "optical").iterdir()] == [NEXT_POINT_FILE]


def test_a_weight_changed_counts_from_the_next_pick(tmp_path):
    """§ 5.12, item 4: the file is read again at every pick, so a weight
    written while the run goes counts from the next one."""
    run = tmp_path / "01_freq" / "run-1"
    run.mkdir(parents=True)
    order = tmp_path / "01_freq" / "raman-order"
    order.write_text("3 1\n")
    assert _next(run, _index()) == "f005"
    order.write_text("3 1\n1 2\n")
    assert _next(run, _index()) == "f002"


def test_a_launch_again_writes_the_first_pick_beside_its_index(
        tmp_path, monkeypatch):
    """`runs-of-points.md` § 1.2 and § 3, op. 7: a launch again of a SIESTA
    vibration whose force constants and one optical call it takes over
    writes, with the run's index, the call the stage's weights put first --
    the walk it writes reads that file -- and records the pick in that
    index, which `status` says.  The road's H2 vibration, prepared
    with Raman on and launched once; its first run then stands as a run
    whose force constants planned the three optical calls its one mode has
    -- the equilibrium and the mode's two sides -- and ran the mode's +
    side (the done door answering so); the next launch is planned, not
    sent.  Its weights put mode 1 before the equilibrium, so the first pick
    is mode 1's - side, where name order would run the equilibrium.  The
    run's own record step records its pick alike, which a script reads by
    the run's folder, or a file or folder in it."""
    from conftest import write_machine_record
    from support.road import (SHELL_CARRIED, described, group_words, jobset,
                              road_tree, set_by_the_person)
    from molbuilder import calculation as _calc
    from molbuilder.jobset import continuation
    from molbuilder.jobset.materialize import latest_attempt
    from molbuilder.jobset.naming import stage_home
    from molbuilder.jobset.submit import plan_launch
    from molbuilder.runpoints import (add_point, index_path, read_index,
                                      write_index)
    from molbuilder.siesta.vibration_phases import Call, OPTICAL, point_entry
    from molbuilder.task import of as task_of
    for var in SHELL_CARRIED:
        monkeypatch.delenv(var, raising=False)
    write_machine_record(env_init={"activation": "false",
                                   "preamble": "true"})
    bundle = described(road_tree(tmp_path, monkeypatch, engine="siesta"),
                       engine="siesta", calculation="vibration",
                       name="H2vib")
    set_by_the_person(bundle, {"compute_raman": True})
    r = jobset("prep", "task", *group_words(bundle, "freq"), "--bundle",
               bundle, "--target", "this")
    assert r.exit_code == 0, r.output
    home = stage_home(bundle, task_of(bundle), "freq")
    run0, names = latest_attempt(home.dir), home.names
    jobset("launch", "task", "--bundle", bundle, "--mode", "direct",
           "--foreground", "--yes")
    path = index_path(run0, names)
    index = read_index(path)
    for e in index["points"]:
        e.update(ended="t", exit=0, started="t")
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
    next(e for e in index["points"] if e["rel"] == "optical/f001").update(
        ended="t", exit=0, started="t")
    write_index(path, index)
    done = {"relax", "fc", "optical/f001"}
    monkeypatch.setattr(continuation, "point_done",
                        lambda calc, stage, prev, folder, pt, names:
                        (pt.rel in done, None))
    (home.dir / "raman-order").write_text("1 5\n0 -1\n")
    plan = plan_launch(_calc.open(bundle), mode="direct", told={},
                       record=False, only="freq")
    first = home.dir / "run-1" / "optical" / "next-point"
    assert plan.writes.is_file(first), [str(p) for p in plan.writes.writes()]
    assert plan.writes.read_text(first) == "f002\n"
    # ...THE PICK RECORDED in the index it writes, which `status` reads.
    import json
    written = json.loads(plan.writes.read_text(
        index_path(home.dir / "run-1", names)))
    assert written["facts"]["next"] == {"call": "f002", "mode": 1,
                                        "weight": 5.0}, written["facts"]
    # ...AND THE RECORD STEP'S PICK IN THE RUN'S OWN INDEX, which a script
    # reads by the run's folder, or any folder or file inside it
    # (`postprocess.next_optical_call`).
    from molbuilder.postprocess import next_optical_call
    from molbuilder.spectra.vibration_points import POINTS
    assert POINTS.next_point(run0, index) == "f002"
    write_index(path, index)
    for asked in (run0, path, run0 / "optical"):
        assert next_optical_call(asked) == {"call": "f002", "mode": 1,
                                            "weight": 5.0}, asked
    # ...AND THE STAGE'S WEIGHTS, read in the stage the path lies in -- its
    # folder, its run's, a file in the run -- as the run reads them
    # (`postprocess.read_raman_order`); the calculation's own folder, in no
    # stage, refused by name; a path that is not there refused by both,
    # never answered as no file or no run.
    import pytest
    from molbuilder.postprocess import read_raman_order
    for asked in (home.dir, run0, path):
        assert read_raman_order(asked) == ({1: 5.0, 0: -1.0}, []), asked
    with pytest.raises(ValueError, match="lies in no stage"):
        read_raman_order(bundle)
    for door in (read_raman_order, next_optical_call):
        with pytest.raises(FileNotFoundError):
            door(run0 / "not-there")


def test_a_stages_weights_are_read_as_written_and_the_pick_follows_them(
        tmp_path):
    """`engines/vibration.md` § 5.12, item 4: the stage's ``raman-order``
    read as the run reads it before each pick -- the weights, a mode listed
    twice its last line, and each line read wrong as written -- and the
    next pick follows those weights; no file, no weight and the listing
    order."""
    from molbuilder.siesta.vibration_phases import stage_weights
    stage = tmp_path / "01_freq"
    run = stage / "run-1"
    run.mkdir(parents=True)
    assert stage_weights(stage) == ({}, [])
    (stage / "raman-order").write_text(
        "# mode weight\n3 2\n2 5\nhalf a line\n3 4\n", encoding="utf-8")
    weights, skipped = stage_weights(stage)
    assert (weights, skipped) == ({3: 4.0, 2: 5.0}, ["half a line"])
    assert _next(run, _index()) == "f004"


def test_the_pick_and_its_weight_are_recorded_in_the_index_and_said(tmp_path):
    """`engines/vibration.md` § 5.12, item 4, *what status says*: the next
    optical call is recorded once, in the run's index -- its call, its mode
    and the weight the stage's file gave it -- with the index the picker
    writes; the count says it in the call's own words while that call has
    neither started nor runs, as the job's rows and `status`'s rows each
    say it.  THE SILENT FAILURE: status naming a pick the walk will not
    take, or one already at work."""
    from molbuilder.kind_table import run_of_points
    from molbuilder.runpoints import add_point, empty_index, rows_of
    from molbuilder.siesta.vibration_phases import (OPTICAL, Call,
                                                    count_words, point_entry)
    stage = tmp_path / "01_freq"
    run = stage / "run-1"
    run.mkdir(parents=True)
    (stage / "raman-order").write_text("2 5\n", encoding="utf-8")
    # THE RUN'S INDEX AS LAUNCH WRITES IT -- its record, each call by the one
    # writer, in its own words -- holding the calls of :func:`_index`.
    index = empty_index(stage="freq",
                        record=run_of_points("vibration", "siesta"),
                        facts={"phases": ["relax", "fc", "optical"]})
    for e in _index()["points"]:
        f = e["facts"]
        words = (point_entry(Call(OPTICAL, f["name"], mode=f["mode"],
                                  side=f["side"],
                                  frequency_cm1=100.0 * (f["mode"] or 0),
                                  dq_amu12_ang=0.1), "CO2")["words"]
                 if e["phase"] == "optical" else e["rel"])
        add_point(index, rel=e["rel"], words=words, phase=e["phase"],
                  round=e["phase"], facts=e["facts"],
                  planned_by="fc" if e["phase"] == "optical" else None,
                  taken_from=e.get("taken_from"))
        index["points"][-1].update({k: e[k] for k in ("ended",) if k in e})
    assert _next(run, index) == "f004"
    assert index["facts"]["next"] == {"call": "f004", "mode": 2,
                                      "weight": 5.0}
    rows = rows_of(index, run)
    said = count_words(rows, index["facts"])
    assert said.endswith("next mode 2 (200 cm⁻¹), −δQ (weight 5)"), said
    # ...NOT ONCE IT HAS STARTED, by the job's rows (its start stamped) or
    # by `status`'s (its folder's state, running).
    started = dict(index, points=[dict(p, started="t")
                                  if p["rel"] == "optical/f004" else p
                                  for p in index["points"]])
    assert "weight" not in count_words(rows_of(started, run),
                                       index["facts"])
    running = [dict(r, state="running") if r["rel"] == "optical/f004"
               else r for r in rows]
    assert "weight" not in count_words(running, index["facts"])
