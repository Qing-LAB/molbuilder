"""A run's plugins (`execution/monitor-plugins.md`): what one that fails does
to the run it runs for -- nothing, and it is said.

**Category: API** -- through the road (`molbuilder describe`, `jobset prep`,
`launch`), no engine run: the run's folder, its programs and its table of
plugins are prep's and launch's own.
"""
from __future__ import annotations

import dataclasses
import shutil
import time
import zipfile
from types import SimpleNamespace

import pytest

#: WHAT A PLUGIN THAT GOES WRONG DOES, in the words its author and the
#: machine would use, and the words the run then says it in.
_BAD = ("import time\n"
        "def raises(run, event, point, *, handed=None):\n"
        "    raise OSError('no space left on the disk')\n"
        "def overruns(run, event, point, *, handed=None):\n"
        "    time.sleep(60)\n"
        "    return []\n")
_SAID = {"raises": "no space left on the disk",
         "overruns": "it took longer than its 1 s"}


@pytest.mark.parametrize("how", sorted(_SAID))
def test_a_plugin_that_fails_or_overruns_leaves_the_run_as_it_was_and_is_said(
        tmp_path, monkeypatch, how):
    """A plugin that fails or hangs must leave the run as it was and be said,
    or an upkeep step ends a calculation (`execution/monitor-plugins.md` § 4,
    rule 5).  The road's H2 vibration, launched with an activation that
    fails, so no engine runs; its relaxation's end then raised as its run
    script raises it (`run_plugins.raise_event`), the run's table holding one
    plugin more, first, that raises or that sleeps past its time.

    A STAND-IN, FOR A NAMED NEED (`process/testing.md` § 3b): no road makes a
    shared disk full or slow.  The plugin is put into the run's own table by
    the table's own writer, and into a copy of the job's own program.
    *Break:* `run_plugins._in_its_own_process` without its time limit, or
    `run_plugins.main` without its catch."""
    from molbuilder import persist, run_plugins
    from molbuilder import calculation as _calc
    from molbuilder.jobset.runstatus import jobset_status, ladder_view
    from molbuilder.runfiles import MONITOR_BUNDLE, PLUGINS_FILE
    from support.road import jobset, prepared_here
    bundle, run, _names = prepared_here(
        tmp_path, monkeypatch, "false", name="H2vib",
        calculation="vibration", stage="freq")
    jobset("launch", "task", "--bundle", bundle, "--mode", "direct",
           "--foreground", "--yes")
    shutil.copy(run / "relax" / MONITOR_BUNDLE, run / "relax" / "bad.pyz")
    with zipfile.ZipFile(run / "relax" / "bad.pyz", "a") as z:
        z.writestr("bad.py", _BAD)
    table = run_plugins.table_of(run)
    bad = run_plugins.Entry(name="bad", run=f"bad:{how}",
                            when=(run_plugins.POINT_ENDED,), timeout=1.0,
                            program="bad.pyz")
    persist.write_json(run / PLUGINS_FILE, run_plugins.table_record(
        dataclasses.replace(table, entries=(bad, *table.entries))))

    def stands():
        s, = jobset_status(_calc.open(bundle)).stages
        return s.state, [(p["rel"], p["state"], p["done"]) for p in s.points]
    before, began = stands(), time.monotonic()
    done = run_plugins.raise_event(run, run_plugins.POINT_ENDED, "relax")
    assert time.monotonic() - began < 30
    assert stands() == before
    # THE ONES AFTER IT RAN.
    assert [(o.plugin, o.ok) for o in done][0] == ("bad", False), done
    assert ("summary", True) in [(o.plugin, o.ok) for o in done], done
    # SAID, in the same words, by the status and the Results tab's ladder.
    said = jobset("status", "freq", "--bundle", bundle).output
    row, = ladder_view(_calc.open(bundle))["stages"]
    for where in (" ".join(said.split()), " ".join(row["plugins"])):
        assert "bad: failed -- " in where and _SAID[how] in where, where


def _ended_run(tmp_path, monkeypatch):
    """The road's H2 vibration, its job launched with an activation that
    fails, so it has ended and no engine ran: ``(calculation, run)``."""
    from support.road import jobset, prepared_here
    bundle, run, _names = prepared_here(
        tmp_path, monkeypatch, "false", name="H2vib",
        calculation="vibration", stage="freq")
    jobset("launch", "task", "--bundle", bundle, "--mode", "direct",
           "--foreground", "--yes")
    return bundle, run


def test_a_run_is_over_only_once_its_job_has_let_go_of_it(
        isolated_projects_root, monkeypatch):
    """`execution/runs-of-points.md` § 4.4: a run whose every point is done
    reads *running* while its job still has its end to do -- its index not
    closed, or its summary still kept, its plugins at work -- or the page
    stops following it before its last result is written; and *finished* once
    they are through, or its job has gone.  The carried CO2, its index and
    lock as each moment leaves them.

    A STAND-IN, FOR A NAMED NEED (`process/testing.md` § 3b): the scheduler's
    answer about the job (`joblist.going_of`).
    *Break:* `continuation.points_state` reading the points alone."""
    import json
    from molbuilder import joblist, run_plugins, runpoints
    from molbuilder.calculation import open as open_calculation
    from molbuilder.jobset.continuation import stage_shown
    from molbuilder.runfiles import (PLUGINS_FILE, VIBRATION_BUNDLE,
                                     RunNames)
    from molbuilder.runwrap import plugins_table
    from support.real_runs import carried
    bundle = carried(isolated_projects_root, "CO2")
    run, names = bundle / "01_freq" / "run-0", RunNames("CO2", "01_freq")
    going = [True]
    monkeypatch.setattr(joblist, "going_of",
                        lambda base, run, asked=None: (going[0], object(), ""))
    path = runpoints.index_of(run, names)
    index = runpoints.read_index(path)

    def state():
        return stage_shown(open_calculation(bundle), "freq").state
    (run / PLUGINS_FILE).write_text(json.dumps(run_plugins.table_record(
        plugins_table(names, "siesta", "vibration", VIBRATION_BUNDLE))))
    assert state() == "finished", "closed, and no job keeps it"
    run_plugins.take(run)
    assert state() == "running", "its plugins are at work"
    next(run.glob("*.summary.lock")).unlink()
    runpoints.write_index(path, {**index, "finish": None})
    assert state() == "running", "its last point's own step is at work"
    going[0] = False
    assert state() == "finished", "its job has gone"


def test_a_monitor_a_person_starts_keeps_nothing_of_the_run(
        tmp_path, monkeypatch):
    """`execution/monitor-plugins.md` § 6: `molbuilder monitor` on a run
    leaves its job's lock and summary as they are -- or a person watching a
    job takes its run from it.
    *Break:* `monitor.main` taking the lock whoever starts it."""
    from molbuilder import monitor, persist, run_plugins
    _bundle, run = _ended_run(tmp_path, monkeypatch)
    run_plugins.take(run)
    lock, = run.glob("*.summary.lock")
    persist.write_json(lock, {**persist.read_json(lock), "job": "4711"})
    names = run_plugins.table_of(run).names
    held = [(p, p.read_bytes()) for p in (lock, *run.glob("*.summary.jsonl"))]
    monitor.main(["--dir", str(run), "--label", names.label, "--stage",
                  names.stage, "--interval", "1", "--watch-pid", "999999999"],
                 prog="molbuilder monitor")
    assert all(p.read_bytes() == b for p, b in held)


def test_consolidate_stops_for_a_job_launched_from_another_machine(
        tmp_path, monkeypatch):
    """`execution/monitor-plugins.md` § 6: a run that reads live and whose
    job this machine did not launch cannot be asked about, so `jobset
    consolidate` stops and names it -- or it writes over a running job's
    files.  The road's run, its end not yet written and no address of its
    job here.
    *Break:* `materialize.consolidate` taking no job known for a job over."""
    from molbuilder import (joblist, persist, run_plugins, runpoints,
                            runrecord)
    from molbuilder.runfiles import LAUNCH_RECORD_FILE, ROLE_CONCLUDED
    from support.road import jobset
    bundle, run = _ended_run(tmp_path, monkeypatch)
    run_plugins.take(run)
    # AS IT STOOD WHILE ITS FIRST CALL RAN: begun, no end said.
    names = run_plugins.table_of(run).names
    path = runpoints.index_of(run, names)
    index = runpoints.read_index(path)
    runpoints.stamp_start(index, "relax", runrecord.stamp())
    runpoints.write_index(path, index)
    (run / "relax" / names.name(ROLE_CONCLUDED)).unlink()
    launch = persist.read_json(run / LAUNCH_RECORD_FILE)
    launch.pop("ended", None)
    persist.write_json(run / LAUNCH_RECORD_FILE, launch)
    for job in joblist.holding(bundle, run):
        joblist.forget(job)
    r = jobset("consolidate", "--stage", "freq", "--bundle", bundle)
    assert r.exit_code == 1, r.output
    assert "cannot be asked about from this machine" in r.output, r.output


@pytest.mark.parametrize("going, options, rebuilt", [
    (False, (), True), (True, (), False), (None, (), False),
    (True, ("--force",), True)])
def test_consolidate_leaves_a_run_its_job_keeps_unless_forced(
        tmp_path, monkeypatch, going, options, rebuilt):
    """`execution/monitor-plugins.md` § 6: `jobset consolidate` rebuilds a run
    no job keeps, and one whose job has ended though its lock stayed (a job
    killed at its time limit); beside a job still going, or one this machine
    cannot ask about, it stops and names the job, and ``--force`` rebuilds
    all the same -- or a person writes over the files of a running job.

    A STAND-IN, FOR A NAMED NEED (`process/testing.md` § 3b): the scheduler's
    answer about the job (`joblist.going_of`).
    *Break:* `materialize.consolidate` without its look at the lock."""
    from molbuilder import joblist, run_plugins
    from support.road import jobset
    bundle, run = _ended_run(tmp_path, monkeypatch)
    run_plugins.take(run)
    job = "its-id-in-the-jobs-list"
    monkeypatch.setattr(joblist, "going_of", lambda base, run, asked=None: (
        going, SimpleNamespace(id=job), ""))
    summary, = run.glob("*.summary.jsonl")
    before = summary.stat().st_ino
    r = jobset("consolidate", "--stage", "freq", "--bundle", bundle, *options)
    assert r.exit_code == (0 if rebuilt else 1), r.output
    assert (summary.stat().st_ino != before) is rebuilt, r.output
    assert (f"job {job} on" in r.output) is not rebuilt, r.output


def test_a_summary_line_cut_short_loses_that_line_alone(tmp_path, monkeypatch):
    """`execution/monitor-plugins.md` § 5: a job killed as it adds to the
    summary leaves its last line cut short; the lines before it are read, and
    the next one added is read too -- or one kill empties a run's row.
    *Break:* `run_plugins._read_lines` refusing the file, or `add` writing on
    the cut line."""
    from molbuilder import run_plugins
    _bundle, run = _ended_run(tmp_path, monkeypatch)
    run_plugins.add(run, [run_plugins.reading_line("missing", "fc", "first")])
    summary, = run.glob("*.summary.jsonl")
    with summary.open("a", encoding="utf-8") as f:
        f.write('{"about": "reading", "outcome": "refu')
    run_plugins.add(run, [run_plugins.reading_line("missing", "relax",
                                                   "second")])
    said = [t["words"] for t in run_plugins.read_summary(run).troubles]
    assert said == ["first", "second"], summary.read_text()


def test_a_plugin_with_every_runs_no_oftener_while_steps_finish(
        tmp_path, monkeypatch):
    """`execution/monitor-plugins.md` § 3, ``every``: a step that finishes
    sooner than that after the plugin last ran starts nothing, and a point's
    end always does -- or a run of fast steps spends its cores on its own
    summary.  *Break:* `run_plugins._waits` answering no."""
    from molbuilder import run_plugins
    _bundle, run = _ended_run(tmp_path, monkeypatch)
    run_plugins.take(run)
    every = next(e.every for e in run_plugins.table_of(run).entries
                 if e.name == "summary")

    def ran(event, now):
        return [o.plugin for o in run_plugins.raise_event(
            run, event, "relax", now=now)]
    step, later = run_plugins.STEP_FINISHED, time.time() + 2 * every
    assert ran(step, later) == ["summary"]
    assert ran(step, later + every / 2) == []
    assert "summary" in ran(run_plugins.POINT_ENDED, later + every / 2)
    assert ran(step, later + 2 * every) == ["summary"]


def test_a_rebuild_names_the_file_it_could_not_read(isolated_projects_root):
    """`execution/monitor-plugins.md` § 6: a rebuild names each file of the
    run that did not read and leaves the result it cannot make again -- on a
    run prepared before runs kept a summary too, whose row has nowhere else
    to say it -- or a run that lost a file reads as rebuilt whole; with no
    result left to show, it fails.  The
    carried CO2, whose engine's outputs the package leaves out.
    *Break:* `materialize.consolidate` keeping the readings to itself."""
    from support.real_runs import carried
    from support.road import jobset
    bundle = carried(isolated_projects_root, "CO2")
    result = bundle / "01_freq" / "run-0" / "CO2.spectra.json"
    before = result.read_bytes()
    r = jobset("consolidate", "--stage", "freq", "--bundle", bundle)
    assert r.exit_code == 0 and "4 modes" in r.output, r.output
    assert "fc: missing -- CO2_01_freq.out: not there" in r.output, r.output
    assert result.read_bytes() == before
    result.unlink()
    r = jobset("consolidate", "--stage", "freq", "--bundle", bundle)
    assert r.exit_code == 1 and "FAILED" in r.output, r.output
