"""The monitor watching a real run (`execution/run-reports.md` § 2), and the
files it ships with reading one with molbuilder absent.

The run is made in this pass, on the road, once for every module that reads
it: the `relax` call of a vibration's run in phases, the road's CO2 with its
carbon held, run with the real SIESTA (`support/real_runs.py`).
The monitor is then shown that run as it grew -- a copy of the run's own
folder, its output written up to a line and grown on, under its own names
(`process/testing.md` § 6) -- with the clock and the wakes the test's own, so
its policy is asked of a real output stream.  Where the run's lines fall, and
what it states at each, is read off the run's own output here: the SCF rows,
the moves SIESTA began, the criteria its ``redata:`` lines state; the forces
it stated, through its parser.

The run is made, never saved (user, 2026-10-06: "when a test need siesta's
output why is it not part of a e2e test?").
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from molbuilder import monitor
from molbuilder.monitor import NotifyPolicy
from molbuilder.scheduler.quantities import slurm_time
from support.machines import SLURM
from support.replay import Output, output_lines, replay, statuses


@pytest.fixture(scope="module")
def run(real_co2_vibration):
    """The relaxation's folder -- the `relax` call of the run in phases,
    made on the road (`RealRun.call`)."""
    from molbuilder.siesta.vibration_phases import RELAX
    return real_co2_vibration.call("freq", RELAX)


def _ran(run: Path):
    """The run, by the run door (`runs.run_of`): its label, its stage, its
    files' names and its output -- every name this test uses."""
    from molbuilder.runs import run_of
    return run_of(run)


@pytest.fixture(autouse=True)
def _clean_notifiers():
    monitor.clear_notifiers()
    yield
    monitor.clear_notifiers()


def _fake_clock(values):
    """Successive ``values``, holding the last when drained."""
    it = iter(values)
    box = {"last": values[0] if values else 0.0}

    def _c():
        try:
            box["last"] = next(it)
        except StopIteration:
            pass
        return box["last"]
    return _c


def _forces_stated(out: Path):
    """``(free, every)``: the largest force on the free atoms -- those the run does not hold,
    what a relaxation's tolerance is judged against (`run-reports.md`
    § 2.7) -- and over every atom, the held ones included, as the output's
    last step that stated them gives them, read through its parser."""
    from molbuilder.parse import detect
    stated = [f for f in detect(out).parse(out).frames
              if f.max_force is not None]
    assert stated, f"{out} states no forces"
    return stated[-1].max_force_constrained, stated[-1].max_force


def _whole(run: Path) -> int:
    return len(Output(run).lines)


# --------------------------------------------------------------------- #
#  The PID says WHEN; the framework says HOW (`run-reports.md` § 2.3)    #
# --------------------------------------------------------------------- #

def test_a_completion_marker_does_not_stop_the_sampling(run, tmp_path):
    """The loop keeps going while the watched PID lives, whatever the output
    says: the whole run is on disk, ``>> End of run`` included, and this
    process -- certainly alive -- is the watched PID (`run-reports.md` § 2.2,
    *Why no convergence phrase is read*: *when* it ended is the watched
    PID's answer or the run script's signal, never an output marker; § 2.3).
    THE SILENT FAILURE: sampling stopped at an end line, leaving a job that
    still holds its CPUs and GPUs unwatched."""
    _, watched, _grow = replay(run, tmp_path, _whole(run))
    slept = []
    final = monitor.run_monitor(
        watched, interval=1, watch_pid=os.getpid(), max_ticks=3,
        sleep=lambda s: slept.append(s),
        clock=_fake_clock([1000.0, 1001.0, 1002.0, 1003.0, 1004.0]))
    assert len(slept) == 3, f"the loop ran {len(slept)} time(s)"
    assert final.state == "running", "the watched PID is alive"


def test_when_the_pid_goes_the_verdict_is_run_status_s(run, tmp_path):
    """Asked once the PID has gone, HOW it ended is the Results tab's own
    reading -- `run_status` over the rung's files -- with each phase's
    convergence, the process's goodbye, and whether the geometry converged
    as the output states it."""
    from molbuilder.parse.dirs import run_status
    there, watched, _grow = replay(run, tmp_path, _whole(run))
    final = monitor.run_monitor(
        watched, interval=1, watch_pid=999_999_999,
        sleep=lambda s: None, clock=_fake_clock([0.0, 0.0, 1.0]))
    rs = run_status(there, _ran(run).names.stem)
    assert (final.state, final.detail) == (rs.state, rs.detail) == (
        "finished", "ended, exit 0")
    assert final.converged == {"periodic": True}
    assert final.exit and final.exit.startswith("rc=0")
    closing = statuses(watched)[-1]
    assert "finished (ended, exit 0)" in closing
    assert "converged: periodic yes" in closing
    assert final.relaxed is True and "geometry relaxed" in closing, closing
    assert "job ended" in watched.path(".monitor.log").read_text()


# --------------------------------------------------------------------- #
#  Looking often, logging on change                                      #
# --------------------------------------------------------------------- #

def test_each_advance_is_a_status_line_stating_where_the_run_is(run,
                                                                tmp_path):
    """A progressing run logs a [STATUS] line on each advance, saying what is
    going on: the phase and iteration, each residual beside the criterion the
    run states for it, the step SIESTA began in its own words and number,
    and the force against its tolerance -- and the held carbon's after it,
    being the larger."""
    o = Output(run)
    assert len(o.moves) >= 3, "the relaxation made fewer than three moves"
    first = o.rows_of(0)
    k = min(7, len(first))
    there, watched, grow = replay(run, tmp_path, o.through(first[0]))
    chunks = iter([o.through(first[k - 1]), o.end_of_move(1),
                   o.end_of_move(2)])
    monitor.run_monitor(watched, interval=1, watch_pid=0,
                        sleep=lambda _: grow(next(chunks)), max_ticks=3,
                        clock=_fake_clock([0.0, 0.0, 1.0, 2.0, 3.0]))
    lines = statuses(watched)
    assert len(lines) == 3, lines
    assert f"periodic SCF iteration {k}" in lines[0], lines[0]
    dm = o.criterion("DM")
    h = o.criterion("H|Hamiltonian")
    assert "dDmax" in lines[0] and f"(tol {dm:g})" in lines[0], lines[0]
    assert "dHmax" in lines[0] and f"(tol {h:g})" in lines[0], lines[0]
    assert re.search(r"\w+ opt\. move 2\b", lines[-1]), lines[-1]
    free, every = _forces_stated(there / _ran(run).stdout.name)
    assert every > free, (
        "the held carbon carries no larger force at move 2: the line's held "
        "part goes unasked")
    tol = o.criterion("Force")
    # THE FORCE'S UNIT AS EVERY LINE WRITES IT, the units table's
    # (`units.UNIT_ON_A_PAGE`), as the relaxation's milestones say it.
    assert (f"max force {free:.4g} eV/Å (tol {tol:g}); "
            f"{every:.4g} eV/Å on the held atoms") in lines[-1], lines[-1]


def test_a_run_that_does_not_advance_writes_and_sends_nothing(run, tmp_path):
    """A live run that does not advance -- for over an hour here, as a heavy
    SCF step does -- adds no status line and tells no channel anything: the
    monitor judges no stall (`run-reports.md` § 2)."""
    o = Output(run)
    there, watched, _grow = replay(run, tmp_path,
                                    o.through(o.rows_of(0)[1]))
    seen = []
    monitor.register_notifier(lambda st, ev: seen.append(ev))
    monitor.run_monitor(watched, interval=1, watch_pid=0,
                        sleep=lambda s: None, max_ticks=4,
                        clock=_fake_clock([0.0, 0.0, 0.0, 1200.0, 2400.0,
                                           3600.0, 4800.0]))
    text = watched.path(".monitor.log").read_text()
    assert "[STATUS]" not in text, text
    assert [e for e in seen if e not in ("start", "finish")] == [], seen


def test_util_rows_are_change_gated(run, tmp_path):
    """`run-reports.md` § 2.1, § 2.5: the run's `.util.csv` holds a header and
    a first row at start, then a row only when a metric moved by >= 10 % of
    its LAST WRITTEN value (or the keepalive passed -- not reached here).
    The samples are scripted -- the SAMPLER is the monitor's own hook, and
    what it reads is the machine, not a file -- and hold no GPU, as this run
    (a CPU SIESTA run) holds none: *a GPU is sampled only for a run that
    uses one* (§ 2.1a).  No PID is watched (0), so every wake samples.

    CPU at 50, then 54, 58, 58: 54 moved 4 of the 5 that 10 % of 50 asks,
    58 moved 8 from the last row written, the second 58 nothing -- so the
    rows are 50 and 58.

    THE SILENT FAILURE: a row per wake, the series growing with the wake
    rate; or a slow drift never written.  MUTATIONS THIS MUST FAIL AGAINST:
    every sample written (54 appears); the move measured from the last
    SAMPLE instead of the last row (58 is 4 from 54, and never written)."""
    import csv

    _there, watched, _grow = replay(run, tmp_path, _whole(run))
    seq = [monitor.UtilSample(float(t), cpu, 2.0)
           for t, cpu in enumerate((50.0, 54.0, 58.0, 58.0))]
    it = iter(seq)
    last = {"s": seq[0]}

    def _sampler():
        try:
            last["s"] = next(it)
        except StopIteration:
            pass
        return last["s"]

    monitor.run_monitor(watched, interval=1, watch_pid=0,
                        sleep=lambda s: None, max_ticks=3, util=True,
                        util_keepalive_s=1e9, sampler=_sampler,
                        clock=_fake_clock([0.0, 0.0, 1.0, 2.0, 3.0]))
    with open(watched.path(".util.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    assert [float(r["cpu_pct"]) for r in rows] == [50.0, 58.0], rows



def test_a_run_still_going_states_what_its_percentages_are_a_fraction_of(
        run, tmp_path, monkeypatch):
    """`run-reports.md` § 2.1a, § 2.5: the monitor states its basis -- what
    every percentage is a fraction of, and the memory limit -- as its
    samples start, so a run still going says it (the Load card's chart,
    `web/results.md` § 3a); the kernel's peak, which only the end
    knows, is not on that line.

    THE SILENT FAILURE: a running job's Load chart with no word of what
    100 % is, its memory drawn against nothing of its own, until the job
    has ended."""
    from molbuilder import monitor_log as ML
    monkeypatch.setattr(monitor, "_read_mem_peak_gb", lambda: 2.5)
    _there, watched, _grow = replay(run, tmp_path, _whole(run))
    sample = monitor.UtilSample(0.0, 50.0, 2.0)
    monitor.run_monitor(watched, interval=1, watch_pid=0,
                        sleep=lambda s: None, max_ticks=2, util=True,
                        util_keepalive_s=1e9, sampler=lambda: sample,
                        clock=_fake_clock([0.0, 0.0, 1.0, 2.0]))
    lines = watched.path(".monitor.log").read_text().splitlines()
    ended = next((i for i, ln in enumerate(lines) if ML.MONITOR_ENDED in ln), len(lines))
    basis = [ln for ln in lines[:ended] if ML.UTIL_BASIS_TAG in ln]
    assert basis and "cpu% of" in basis[0], lines
    assert ML.PEAK_KERNEL not in basis[0], basis

def test_a_failing_notifier_does_not_break_the_loop(run, tmp_path):
    """`run-reports.md` § 3: each channel is guarded on its own -- *"A
    failure costs the run nothing"*.  A notifier that raises leaves the
    monitor watching to the end, and the next notifier still hears
    ``finish``; the watched PID gone is what ends it here (§ 2.6).

    THE SILENT FAILURE: one broken channel ending the monitor, or silencing
    every channel after it."""
    _, watched, _grow = replay(run, tmp_path, _whole(run))

    def _boom(st, ev):
        raise RuntimeError("notifier blew up")

    seen = []
    monitor.register_notifier(_boom)
    monitor.register_notifier(lambda st, ev: seen.append(ev))
    final = monitor.run_monitor(watched, interval=1, watch_pid=999_999_999,
                                sleep=lambda s: None,
                                clock=_fake_clock([0.0, 0.0, 1.0]))
    assert final.state == "finished"
    assert "finish" in seen, "the second notifier ran despite the first"


# --------------------------------------------------------------------- #
#  Who is TOLD: the policy (`run-reports.md` § 2)                         #
# --------------------------------------------------------------------- #

def _events(run, tmp_path, *, upto, chunks=(), notify_on_scf=False,
            notify_every_hours=0.0, **kw):
    """The monitor over the replayed run -- ``chunks`` are where the output
    has grown to at each wake -- and the events its notifiers saw."""
    _, watched, grow = replay(run, tmp_path, upto)
    it = iter(chunks)

    def _sleep(_):
        to = next(it, None)
        if to is not None:
            grow(to)

    seen = []
    monitor.register_notifier(lambda st, ev: seen.append(ev))
    monitor.run_monitor(watched, interval=1,
                        notify=NotifyPolicy(on_scf=notify_on_scf,
                                            every_hours=notify_every_hours),
                        sleep=_sleep, **kw)
    return seen


def _rows_of_the_first_move(o: Output):
    """Each wake adds one more SCF row of the first move."""
    return [o.through(r) for r in o.rows_of(0)[1:]]


def _the_next_moves(o: Output):
    """Each wake completes one more move's SCF, up to three."""
    assert len(o.moves) >= 3, "the relaxation made fewer than three moves"
    return [o.end_of_move(k) for k in range(1, min(4, len(o.moves)))]


def test_an_advancing_job_notifies_nothing_by_default(run, tmp_path):
    """THE REGRESSION.  With no policy set, a job actively progressing
    produces no notification beyond its start and end."""
    o = Output(run)
    seen = _events(run, tmp_path, upto=o.through(o.rows_of(0)[0]),
                   chunks=_rows_of_the_first_move(o), watch_pid=0,
                   max_ticks=6, clock=_fake_clock([0, 1, 2, 3, 4, 5, 6, 7]))
    assert [e for e in seen if e not in ("start", "finish")] == [], seen


def test_one_message_per_geometry_step(run, tmp_path):
    """A geometry step advancing means the previous SCF reached its
    criterion -- SIESTA begins the next move -- so each move begun is one
    message."""
    o = Output(run)
    moves = _the_next_moves(o)
    seen = _events(run, tmp_path, upto=o.end_of_move(0), chunks=moves,
                   watch_pid=0, max_ticks=len(moves), notify_on_scf=True,
                   clock=_fake_clock(list(range(len(moves) + 3))))
    assert seen.count("scf_converged") == len(moves), seen


def test_periodic_counts_hours_not_wakes(run, tmp_path):
    """Eight wakes an hour apart, a two-hour period: four messages at most,
    not eight.  The wake interval and the reporting period are independent."""
    o = Output(run)
    seen = _events(run, tmp_path, upto=o.through(o.rows_of(0)[0]),
                   chunks=_rows_of_the_first_move(o), watch_pid=0,
                   max_ticks=8, notify_every_hours=2,
                   clock=_fake_clock([i * 3600.0 for i in range(0, 9)]))
    assert 3 <= seen.count("periodic") <= 4, seen


def test_the_first_period_is_a_full_period_in(run, tmp_path):
    """"Every 6 hours" must not mean "now, and then every 6 hours": the clock
    starts at the job's start, so nothing is due on the first wake."""
    o = Output(run)
    seen = _events(run, tmp_path, upto=o.through(o.rows_of(0)[0]),
                   watch_pid=0, max_ticks=2, notify_every_hours=6,
                   clock=_fake_clock([0.0, 60.0, 120.0]))
    assert "periodic" not in seen, seen


def test_a_step_and_a_period_on_one_wake_is_one_message(run, tmp_path):
    """Both triggers coming due together is one thing worth saying: the step
    is the more informative, so it wins and resets the clock."""
    o = Output(run)
    moves = _the_next_moves(o)
    seen = _events(run, tmp_path, upto=o.end_of_move(0), chunks=moves,
                   watch_pid=0, max_ticks=len(moves), notify_on_scf=True,
                   notify_every_hours=1,
                   clock=_fake_clock([i * 3600.0
                                      for i in range(len(moves) + 2)]))
    assert "periodic" not in seen, f"the step already said it; {seen}"
    assert seen.count("scf_converged") == len(moves), seen


def test_a_relaxation_with_the_trigger_OFF_reports_no_steps(run, tmp_path):
    """The steps genuinely advance and the trigger is off, so a message
    would be one the person did not ask for."""
    o = Output(run)
    moves = _the_next_moves(o)
    seen = _events(run, tmp_path, upto=o.end_of_move(0), chunks=moves,
                   watch_pid=0, max_ticks=len(moves), notify_on_scf=False,
                   clock=_fake_clock(list(range(len(moves) + 3))))
    assert "scf_converged" not in seen, seen


def test_a_displacement_is_no_step_message(real_co2_vibration, tmp_path):
    """`run-reports.md` § 2.2: only a step that moves the geometry is a
    message.  The force constants' call steps by displacements -- one atom
    moved away from one geometry and back -- so with the step tick on, its
    displacements finishing send no `scf_converged`; their count and pace
    are the periodic report's, which still comes.

    THE SILENT FAILURE: a force-constant call with the tick on sends a
    message per displacement -- 1 + 6 per free atom of them, hundreds on a
    junction -- each saying a geometry step converged when no geometry
    moved."""
    from molbuilder.siesta.vibration_phases import FC
    fc = real_co2_vibration.call("freq", FC)
    lines = output_lines(fc)
    steps = [i for i, ln in enumerate(lines)
             if re.match(r"\s*Begin FC step\s*=", ln)]
    assert len(steps) >= 4, "the force constants took fewer than four steps"
    # each wake writes on through the next displacement's opening line, so
    # one more displacement has finished at every wake
    chunks = [i + 1 for i in steps[2:]]
    # WHAT EACH MESSAGE READ: the displacements did finish, wake by wake --
    # so no message is the rule's, not a reading that saw no step end.
    read = []
    monitor.register_notifier(
        lambda st, ev: read.append((ev, st.steps_done, st.step_moves)))
    seen = _events(fc, tmp_path, upto=steps[1] + 1, chunks=chunks,
                   watch_pid=0, max_ticks=len(chunks), notify_on_scf=True,
                   notify_every_hours=1,
                   clock=_fake_clock([i * 3600.0
                                      for i in range(len(chunks) + 3)]))
    assert "scf_converged" not in seen, seen
    assert "periodic" in seen, seen
    done = [n for ev, n, _moves in read if ev == "periodic"]
    assert len(done) >= 2 and done == sorted(set(done)), read
    assert not any(moves for _ev, _n, moves in read), read


# --------------------------------------------------------------------- #
#  Where it ran (`run-reports.md` § 2.5)                                  #
# --------------------------------------------------------------------- #

def _clock():
    it = iter([0.0, 0.0, 1.0, 2.0, 3.0, 4.0])
    last = [0.0]

    def clock():
        last[0] = next(it, last[0])
        return last[0]
    return clock


def test_the_machine_is_the_logs_first_line(run, tmp_path):
    """Written at START, not in the terminal block: a monitor killed with
    its allocation must still have said where it died."""
    _, watched, _grow = replay(run, tmp_path, _whole(run))
    monitor.run_monitor(watched, interval=1, watch_pid=999_999_999,
                        sleep=lambda s: None, clock=_clock())
    first = watched.path(".monitor.log").read_text(
        encoding="utf-8").splitlines()[0]
    assert "[MACHINE]" in first, first
    assert f"node={os.uname().nodename[:128]}" in first


# --------------------------------------------------------------------- #
#  The shipped files, beside a job, with molbuilder absent (§ 2.3)       #
# --------------------------------------------------------------------- #

def test_every_file_that_ships_beside_a_job_reads_the_run_without_molbuilder(
        run, tmp_path):
    """`runwrap.members` of the monitor's bundle travel to the machine that runs the job
    and executes under the job's own python, where molbuilder is not
    installed: staged into a copy of the run with the bundle beside it, the
    shipped monitor imports, reads the run through the SHIPPED readers, and
    answers how it ended as the package's own `run_status` does."""
    from molbuilder.parse.dirs import run_status
    from molbuilder.runfiles import MONITOR_BUNDLE
    there, _watched, _grow = replay(run, tmp_path, _whole(run))
    ran = _ran(run)
    # A JOB'S PYTHON, molbuilder's absence enforced (`support.job_python`):
    # the host env finds this checkout from any folder.
    from support import job_python
    held = dict(bundle=MONITOR_BUNDLE, cwd=there)
    control = job_python.run(["import molbuilder"], **held)
    assert control.returncode != 0, (
        "molbuilder is importable from the run folder, so this cannot "
        "reproduce a compute node")
    probe = (
        "import json, os, sys, mb_monitor as M\n"
        "assert M.default_notify_path().name == 'notify'\n"
        # EACH LIVE READER AS THE MONITOR MAKES IT -- its output's row in
        # the catalogue (`runfiles.reader(role, 'live')`, 2.65.5).
        f"live = {{type(M._rf.reader(r, 'live')({ran.stage!r})).__name__:\n"
        "         type(M._rf.reader(r, 'live')(" + repr(ran.stage) + "))\n"
        "        for r in M._rf.read_roles('live')}\n"
        "P = sys.modules[live['SiestaReader'].__module__]\n"
        "where = {n: getattr(o, '__module__', getattr(o, '__name__', ''))\n"
        "         for n, o in (('status', M.run_status),\n"
        "                      ('siesta', live['SiestaReader']),\n"
        "                      ('molwatch', live['MolwatchReader']),\n"
        "                      ('grammar', P._G), ('rules', P.compile_rules),\n"
        "                      ('names', M._rf))}\n"
        "where['from'] = os.path.basename(os.path.dirname(M.__file__))\n"
        f"w = M.WatchedRun(names=M._rf.RunNames({ran.label!r}, "
        f"{ran.stage!r}))\n"
        "st = w.conclude(w.read(0.0, 1.0))\n"
        "print(json.dumps({'where': where, 'state': st.state,\n"
        "                  'detail': st.detail, 'converged': st.converged,\n"
        "                  'energy': st.energy, 'text': st.as_text()}))\n")
    done = job_python.run(probe.splitlines(), **held)
    assert done.returncode == 0, f"{done.stdout}{done.stderr}"
    got = json.loads(done.stdout.strip().splitlines()[-1])
    assert got["where"] == {"status": "job", "siesta": "siesta_reader",
                            "molwatch": "molwatch_reader",
                            "grammar": "siesta_grammar",
                            "rules": "_section_rules",
                            "names": "runfiles",
                            "from": MONITOR_BUNDLE}, got["where"]
    here = run_status(run, ran.names.stem)
    assert (got["state"], got["detail"]) == (here.state, here.detail), got
    speaker = here.endings[here.active_source]
    assert got["converged"] == {speaker.phase_words.get(ph, ph): ok
                                for ph, ok in speaker.phases.items()}, got
    assert got["energy"] is not None, got["text"]


#: (where the run was launched, the launch record its launch writes, what
#: the start card says of the wall): the record as `jobset.submit` writes it
#: (`runrecord.write_launch`) -- for the queue, as a SLURM queue's answer
#: fills it, its job's number made up here, where no scheduler answers (a
#: scheduler's own text belongs to the field tier, `testing.md`); a run
#: here, placed on no queue.
START_CARD_WALLS = [
    ("sent to a queue with four hours",
     {"mode": "submit", "command": [Path(SLURM.submit).name, "x.sbatch"],
      "job_id": "4242",
      "placed_on": {"domain": "public", "partition": "public", "qos": "public",
                    "time": slurm_time(4 * 3600), "mem": None},
      "scheduler": {"kind": "slurm", "stderr": None}},
     "time limit 4h"),
    ("run here",
     {"mode": "direct", "command": ["bash", "H2.run.sh"], "job_id": None,
      "placed_on": None, "scheduler": None},
     None),
]


@pytest.mark.parametrize("where, launch, says", START_CARD_WALLS,
                         ids=[r[0] for r in START_CARD_WALLS])
def test_the_start_card_states_the_wall_where_the_monitor_counts_one(
        run, tmp_path, where, launch, says):
    """`run-reports.md` § 4.1c: a start card's summary says where the run is
    "and, for a job sent to a queue with one, its wall as § 2.1b counts it
    -- a run here states none" -- the wall read off the run's launch record,
    the sender's (`runrecord.write_launch`), and counted from the job's
    start.

    THE SILENT FAILURE: the start card sent before the wall was read, a
    queued job's first report saying nothing of its four hours."""
    from molbuilder.runrecord import write_launch
    o = Output(run)
    there, watched, _grow = replay(run, tmp_path, o.through(o.rows_of(0)[1]))
    write_launch(there, **launch)
    cards = []
    monitor.register_notifier(lambda st, ev: cards.append((ev, st.as_text())))
    monitor.run_monitor(watched, interval=1, watch_pid=0, job_started=0.0,
                        sleep=lambda s: None, max_ticks=1,
                        clock=_fake_clock([0.0, 0.0, 1.0]))
    start = next(text for ev, text in cards if ev == "start")
    if says:
        assert says in start, start
    else:
        assert "time limit" not in start, start


@pytest.mark.parametrize("where, launch, says", START_CARD_WALLS,
                         ids=[r[0] for r in START_CARD_WALLS])
def test_a_run_of_points_start_card_states_the_wall_too(
        run, tmp_path, monkeypatch, where, launch, says):
    """`run-reports.md` § 4.1c, for a run of points: its start is sent by a
    point's report step (`mb_monitor.pyz notify start`), and says the wall
    as the run's monitor counts it -- the same records, the same words.

    THE SILENT FAILURE: a run of points sent to a queue whose one start card
    says nothing of its four hours, while a run's says it."""
    from molbuilder.runrecord import write_launch
    from molbuilder.runtime_info import JOB_STARTED_VAR
    o = Output(run)
    there, watched, _grow = replay(run, tmp_path, o.through(o.rows_of(0)[1]))
    write_launch(there, **launch)
    monkeypatch.setenv(JOB_STARTED_VAR, "0")
    cards = []
    monitor.register_notifier(lambda st, ev: cards.append((ev, st.as_text())))
    assert monitor.main(["notify", "start", "--label", watched.names.label,
                         "--stage", watched.names.stage,
                         "--dir", str(there)]) == 0
    start = next(text for ev, text in cards if ev == "start")
    if says:
        assert says in start, start
    else:
        assert "time limit" not in start, start


#: (the run, its notify policy, whether an unreadable card layout stops it):
#: a channel set up on this machine either way.
CARD_COPY_ROWS = [
    ("a run that sends none", NotifyPolicy(channels=()), False),
    ("a run that sends reports", NotifyPolicy(channels=None), True),
]


@pytest.mark.parametrize("what, policy, stops", CARD_COPY_ROWS,
                         ids=[r[0] for r in CARD_COPY_ROWS])
def test_an_unreadable_card_layout_stops_only_a_run_that_sends_reports(
        run, tmp_path, monkeypatch, what, policy, stops):
    """`run-reports.md` § 4.1c: a copy of the card's layout that does not
    read is refused by "the monitor of a run that sends reports ... and the
    monitor stops there -- a run that sends none never reads it" (the user,
    2026-11-18).  The refusal comes before anything is sent.

    THE SILENT FAILURE: a run with reports off losing its utilization
    record, its status lines and its closing record to a file it never
    needed."""
    from molbuilder import report_cards as C
    monkeypatch.setenv("MOLBUILDER_CONFIG_DIR", str(tmp_path / "config"))
    channels = monitor.default_notify_path()
    channels.parent.mkdir(parents=True, exist_ok=True)
    channels.write_text(json.dumps(
        {"channels": {"here": {"url": "https://example.invalid/hook"}}}))
    C.layout_path().write_text("{ not a layout")
    o = Output(run)
    _there, watched, _grow = replay(run, tmp_path, o.through(o.rows_of(0)[1]))
    go = lambda: monitor.run_monitor(
        watched, interval=1, watch_pid=0, notify=policy,
        sleep=lambda s: None, max_ticks=1, clock=_fake_clock([0.0, 0.0, 1.0]))
    if stops:
        with pytest.raises(C.LayoutError):
            go()
    else:
        go()
    log = watched.path(".monitor.log").read_text()
    assert ("[MONITOR] the card's layout is refused" in log) is stops, log


def test_a_relaxation_killed_at_its_time_limit_keeps_how_far_it_got(
        real_h2_layered, tmp_path):
    """A relaxation killed at its time limit must keep its last step count in
    its summary, or its stage says nothing of days of work
    (`execution/monitor-plugins.md` § 2: "A job killed at its time limit
    raises nothing more. Its records stand as its last event left them").
    An optimization's run as it stood in its first geometry, grown on into
    its second and its third, the monitor waking every two minutes, the run's
    lock taken; then nothing more, no end raised.  Its summary holds the
    steps done as the output then stood, the newer count winning, and the
    force aimed at, as the output states the deck's.  *Break:* the monitor not raising `step_finished`."""
    from molbuilder import run_plugins
    run = real_h2_layered.attempt("coarse")
    o = Output(run)
    assert len(o.moves) >= 3, "the optimization made fewer than three moves"
    _there, watched, grow = replay(run, tmp_path, o.end_of_move(0))
    facts, chunks = [], iter([o.end_of_move(1), o.end_of_move(2)])

    def wake(_):
        facts.append(run_plugins.read_summary(watched.run_folder).facts)
        grow(next(chunks))
    run_plugins.take(watched.run_folder)
    monitor.run_monitor(watched, interval=1, watch_pid=0, max_ticks=2,
                        notify=NotifyPolicy(), sleep=wake,
                        clock=_fake_clock([120.0 * i for i in range(9)]))
    facts.append(run_plugins.read_summary(watched.run_folder).facts)
    assert [f and f["steps"] for f in facts] == [None, 1, 2], facts
    assert facts[-1]["force_ev_ang"] == pytest.approx(
        o.criterion("Max atomic force|Force")), facts
