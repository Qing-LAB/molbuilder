"""Background job monitor + notifier hooks.

The front end of the job-monitor/watcher + notifier surface
(`execution/running-a-job.md` § 4.1, `execution/job-contracts.md` — the
monitor's section).  A lightweight, periodically-waking process that
**reads** a running job's artifacts -- every engine's -- through the
framework's own readers, which travel beside it
(`execution/run-reports.md` § 2.3), appends a status line to its
``.monitor.log``, samples utilisation into its ``.util.csv``, and
notifies -- rarely, and only when the calculation's own policy says to.

**It never runs inside molbuilder.**  A verbatim copy of this file ships
beside the job inside ``mb_monitor.pyz`` -- one file, holding it as
``mb_monitor.py`` with the framework modules it reads through
(`runfiles.MONITOR_BUNDLE`) -- and runs with the JOB's own python from
the working directory: molbuilder is deliberately never pip-installed into
any env, so ``import molbuilder`` fails on the job's python.  It is
stdlib-only because it is the instrument that reports a failure: it must
load when the env's own packages do not, so a broken numpy is reported by
it, never hidden by it.

**WHICH python it gets is the ENV's**: the activated env's own,
``$CONDA_PREFIX/bin/python3`` -- never the first ``python3`` on PATH
(`running-a-job.md` § 2).  Every recipe pins ``_PYTHON_SPEC``, so the
version parsing this file is one the registry names.

The run script backgrounds it at low OS priority (``nice -n 19``) so it
never competes with the compute ranks on the same node: it sleeps almost
all of the time and does a few ms of tail-reads per wake (default 10 s),
far below any benchmark's measurement noise.

**Looking and telling are separate.**  It looks often, because
``util.csv`` is the diagnostic record.  It tells rarely, because a message
per wake is a message every ten seconds for the length of a run -- which
is what a notifier registered on every wake would receive.  When to
tell is the calculation's, carried from `job-request.json`'s ``notify`` block:
``--notify-on-scf``, ``--notify-every-hours``, and a run ending, always.
So is WHICH CHANNELS, by name -- ``--notify-channels``, ``*`` for every
channel this machine has, absent or ``""`` for none (`run-reports.md` 3.0).

CLI (also available as ``molbuilder monitor``)::

    nice -n 19 "$_mb_py" -I mb_monitor.pyz \\
        --label job --stage 01_coarse --util --cores 8 \\
        --notify-every-hours 6 --watch-pid $$ &

**Where** a name POINTS is never here and never in the job request: the
addresses and their credentials are the user's own file,
:func:`default_notify_path`, mode 0600 on the machine that runs the job.
A job request carries names; this reads what they mean.  ``MB_NOTIFY_URL`` (with ``MB_NOTIFY_KEY`` for our
own listener) overrides it for a one-off.  A notifier can
also be registered programmatically::

    from molbuilder import monitor
    monitor.register_notifier(lambda st, ev: my_push(st.as_text()))

Design notes:
- **stdlib-only hot path** -- no heavy imports in the loop.
- Each tick feeds each live output's parser only what the file GAINED since
  the last wake -- one reader per file, kept between wakes -- so a large
  output costs its growth, never its length; the timing log is read by the
  timing instrument's own reader.
- It stops when ``--watch-pid`` goes away (the job wrapper's PID) or when
  the wrapper stops it: SIGTERM at the job's end -- the scheduler's own
  SIGTERM at a walltime or a cancel reads the same.  Output markers are
  not consulted: they can appear before a run is actually over, which would
  end the sampling early (`job-contracts.md`, the monitor's section).
- The seconds per iteration are the timing instrument's, one phase at a
  time (`scf_timing_rows.timing_of`, `model/parse.md` § 5c): the SIESTA
  family's tee, a PySCF run's stamped progress log -- SIESTA's own per-scf
  time is not trusted.
- **It judges no stall** (`run-reports.md` § 2): a step can take hours, and
  nothing in the output tells a slow one from a stuck one.  The loop wakes
  often (default 10 s) but logs a ``[STATUS]`` line only when the SCF
  iteration count / geometry move / energy / state changed.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import signal
import subprocess
import socket
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import (Any, Callable, Dict, List, Optional, Sequence,
                    Tuple)


# --------------------------------------------------------------------- #
#  What it reads, and through what                                      #
# --------------------------------------------------------------------- #
#
# THE MONITOR HAS NO READER OF ITS OWN (`execution/run-reports.md` § 2.3).
# Every fact below is read by the reader the rest of molbuilder reads that
# file with -- `run_status`, the Results tab's own status door; the ONE
# SIESTA parser's and the ONE molwatch parser's reading passes, fed as the
# output grows; the timing instrument; `runfiles` for every name; and what a
# report may carry, from the one declaration of it -- and those
# modules travel beside the job (`runwrap.members`): imported from
# the package here, from the copies beside the job there, as `config_dir`
# always has been.
try:                                        # inside molbuilder
    from .parse.engines import _run_ending as _ending
    from . import report_cards as _cards
    from . import report_fields as _fields
    from .runtime_info import (JOB_STARTED_VAR, gpu_models, gpu_reading,
                               mem_total_gb)
    from . import runfiles as _rf
    from . import runrecord as _rr
    from . import monitor_log as _ML
    from .parse.dirs.job import LIVE_STATES, run_status
    from .parse.instruments.scf_timing_rows import timing_file, timing_of
    from . import calcdirs as _cd
    from . import persist as _persist
    from . import run_plugins as _plugins
    from . import runpoints as _rp
    from .trajectory_log import keys as _K
    from .units import UNIT_ON_A_PAGE
    from .wrapper_log import FINISH_STARTED, say
except ImportError:                         # beside the job
    import _run_ending as _ending
    import report_cards as _cards
    import report_fields as _fields
    from runtime_info import (  # type: ignore[no-redef]
        JOB_STARTED_VAR, gpu_models, gpu_reading, mem_total_gb)
    import runfiles as _rf
    import runrecord as _rr
    import monitor_log as _ML
    from job import LIVE_STATES, run_status
    from scf_timing_rows import timing_file, timing_of
    import calcdirs as _cd
    import persist as _persist
    import run_plugins as _plugins
    import runpoints as _rp
    import keys as _K
    from units import UNIT_ON_A_PAGE  # type: ignore[no-redef]
    from wrapper_log import FINISH_STARTED, say

#: AN ENERGY'S AND A FORCE'S UNITS AS A STATUS LINE WRITES THEM -- the units
#: table's (`units.UNIT_ON_A_PAGE`), the one spelling every page and line
#: shows, the relaxation's milestones among them.
_ENERGY_UNIT = UNIT_ON_A_PAGE["eV"]
_FORCE_UNIT = UNIT_ON_A_PAGE["eV/angstrom"]


@dataclass
class JobStatus:
    """One snapshot of the watched run, in the framework's words.

    ``state`` is ``running`` while the watched PID lives, and at the end
    `run_status`'s verdict with its ``detail`` (`run-reports.md` § 2.3).  The
    rest is the live reading: each field present only when the run's files
    state it, ``None`` otherwise -- a reader must be able to tell *not
    stated* from zero.  Each residual, the step and the finished steps are
    the output's own parser's (its catalogue row's ``live`` reader); the
    monitor displays them.
    """
    state: str = "running"
    elapsed_s: float = 0.0
    detail: Optional[str] = None
    #: The SCF phase the latest row belongs to (SIESTA family): ``periodic``,
    #: or TranSIESTA's ``negf``.
    phase: Optional[str] = None
    #: SCF iterations run so far in that phase -- a SIESTA run's timing rows,
    #: a PySCF run's SCF history across its finished steps.
    n_iters: Optional[int] = None
    #: The latest row's own iteration number, as the output printed it.
    cycle: Optional[int] = None
    #: The timing instrument's seconds per iteration, that phase's own.
    per_iter_s: Optional[float] = None
    energy: Optional[float] = None
    geom_step: Optional[int] = None
    #: What a step of this run IS, in the engine's own words (``Broyden opt.
    #: move``, ``FC step``); ``None`` when the output names none.
    step_kind: Optional[str] = None
    #: How many steps have finished -- each one an SCF that reached its
    #: criterion (`run-reports.md` § 2.2).  SIESTA begins step N once N are
    #: done; a PySCF block is written when its step ends.
    steps_done: Optional[int] = None
    #: Whether a step of this run moves the geometry, as the reading pass
    #: states it from its grammar (`run-reports.md` § 2.2): a relaxation's
    #: move does, a force-constant displacement does not.
    step_moves: Optional[bool] = None
    #: How a relaxation ended -- ``True`` converged, ``False`` out of steps
    #: -- as its output states it: a SIESTA one's once it printed the
    #: geometry it ends on, and every one's at the run's end
    #: (`_run_ending.RunEnding.relaxed`); ``None`` before, and for a run that
    #: relaxes nothing.  Said at the end alone (`run-reports.md` § 2.8).
    relaxed: Optional[bool] = None
    #: ``{name: (value, tolerance or None, unit)}`` -- dDmax, dHmax, and a
    #: NEGF loop's dQ, each beside the criterion the run states for it.
    residuals: Dict[str, Tuple[float, Optional[float], str]] = field(
        default_factory=dict)
    #: The largest force component on the free atoms -- those the run does
    #: not hold -- and its
    #: tolerance; and every atom's, only when it is the larger -- a held atom
    #: carries it (`run-reports.md` § 2.7).
    max_force: Optional[float] = None
    max_force_tol: Optional[float] = None
    max_force_held: Optional[float] = None
    #: A TranSIESTA run that computes no forces: the sentence said in their
    #: place, the reading pass's (`model/parse.md` § 4a).
    forces_not_computed: Optional[str] = None
    #: THE PROGRAM'S OWN LOOP beside the SCF -- TBtrans's k-point x energy
    #: loop -- as the output's reading pass states it (`model/parse.md`
    #: § 4a, ``loop``) -- not a report field: the summary line says it in
    #: the words its output's family gives (its row's ``loop_words``).
    loop: Optional[Dict[str, Any]] = None
    #: The role of the output the run's live state was read from -- what
    #: picks the words its loop is said in.
    heard_from: Optional[str] = None
    #: WHERE THE RUN IS, in the reading pass's words (`model/parse.md`
    #: § 2b, ``doing``: the row in flight's phase and iteration, or a
    #: TranSIESTA device's set-up until its first SCF row) -- the summary
    #: line says it as given; ``None`` when the output states neither.
    doing: Optional[str] = None
    #: The pass underway's share done, in per cent, and the time TBtrans
    #: says it has left, as its latest progress line states them
    #: (`run-reports.md` § 4.1a); ``None`` when no pass is underway.
    done_pct: Optional[float] = None
    eta_s: Optional[float] = None
    #: At the end: each SCF phase's convergence, keyed by the phase in its
    #: words (`RunEnding.phase_words`), and the process's goodbye.
    converged: Dict[str, Optional[bool]] = field(default_factory=dict)
    exit: Optional[str] = None
    #: A job sent with a wall: the wall, and the time it has left, counted
    #: from the job's start (`run-reports.md` § 2.1b); ``None`` for a run
    #: whose record states no wall -- a run here.
    wall_s: Optional[float] = None
    wall_left_s: Optional[float] = None
    #: THE PART OF THE RUN UNDERWAY (`run-reports.md` § 2.8), the reading
    #: pass's: a row of the output's parts table by name -- ``doing`` its
    #: sentence -- ``None`` while the SCF speaks and once the run has ended;
    #: when this monitor first read it begin; and the last SCF's verdict,
    #: which an ended SCF's facts are said with.
    part: Optional[str] = None
    part_since: Optional[float] = None
    scf_converged: Optional[bool] = None
    #: A MEMBER'S RUN (§ 2.8): the run's count in its own words (its one
    #: index, `runpoints`), this point's -- ``call_unit``
    #: what one is called in the kind's words, a vibration's *call*, a
    #: transport sweep's *point* -- and this point's clock, ``elapsed_s``
    #: being the run's.
    run_words: Optional[str] = None
    call_words: Optional[str] = None
    call_unit: Optional[str] = None
    call_elapsed_s: Optional[float] = None
    #: THE PACE (§ 2.8): what a unit of the run's work is, in words -- an
    #: engine's step, a run of points' call -- how many are finished and,
    #: where the run states how many there are, left; the mean a finished
    #: one took; and the time the left need at it.
    unit_words: Optional[str] = None
    units_done: Optional[int] = None
    units_left: Optional[int] = None
    unit_s: Optional[float] = None
    left_at_pace_s: Optional[float] = None

    def as_text(self) -> str:
        """The summary line every channel shows, in the order of
        `run-reports.md` § 2.8: the state; a member's run and call; the part
        underway -- since when, for one that prints nothing until it ends;
        the SCF's facts, as they stand or, once another part is underway,
        as ended; the energy, the force and the step; TBtrans's loop; the
        pace; at the end how each phase converged and the exit; the clocks;
        the wall."""
        span = _fields.span_words
        head = self.state + (f" ({self.detail})" if self.detail else "")
        bits = [head]
        if self.run_words:
            bits.append(f"the run: {self.run_words}")
        if self.call_words:
            bits.append(f"this {self.call_unit or 'call'}: "
                        f"{self.call_words}")
        # WHERE THE RUN IS, in the reading pass's one sentence
        # (`model/parse.md` § 2b, ``doing``) -- a part of the output's parts
        # table with when this monitor saw it begin; not repeated when the
        # head's detail, the run door's, already says it.
        if self.doing and not (self.detail and self.doing in self.detail):
            bits.append(self.doing + (
                "" if self.part is None or self.part_since is None else
                " (since " + time.strftime(
                    "%H:%M", time.localtime(self.part_since)) + ")"))
        residuals = [f"{name} {value:.3g}{(' ' + unit) if unit else ''}"
                     + (f" (tol {tol:g})" if tol is not None else "")
                     for name, (value, tol, unit) in self.residuals.items()]
        # A PART'S FACTS ENDED once another part is underway (§ 2.8), each
        # field by its own declaration; the SCF's sentence -- its
        # iterations, their time, its residuals -- by its iterations'.
        ended = {f.name: f.ended(self.part) for f in _fields.FIELDS}
        scf_ended = ended["n_iters"]
        if scf_ended and (self.n_iters or residuals):
            # AN SCF THAT HAS ENDED, said as ended (§ 2.8) -- its facts
            # together, never its last row as the row in flight.
            said = {True: "converged", False: "did not converge"}.get(
                self.scf_converged, "ended")
            took = (f" ({span(self.n_iters * self.per_iter_s)})"
                    if self.n_iters and self.per_iter_s is not None else "")
            bits.append(", ".join(
                [f"its SCF {said}"
                 + (f" in {self.n_iters} iterations{took}"
                    if self.n_iters else "")] + residuals))
        elif self.n_iters:
            bits.append(f"{self.n_iters} SCF rows")
        if self.energy is not None:
            bits.append(f"E {self.energy:.6f} {_ENERGY_UNIT}")
        if not scf_ended:
            bits += residuals
        if self.forces_not_computed:
            bits.append(self.forces_not_computed)
        elif self.max_force is not None:
            bits.append(f"max force {self.max_force:.4g} {_FORCE_UNIT}"
                        + (f" (tol {self.max_force_tol:g})"
                           if self.max_force_tol is not None else "")
                        + (f"; {self.max_force_held:.4g} {_FORCE_UNIT} on "
                           f"the held atoms" if self.max_force_held is not None
                           else ""))
        if self.geom_step is not None:
            bits.append(f"{self.step_kind or 'step'} {self.geom_step}")
        if self.per_iter_s is not None and not ended["per_iter_s"]:
            bits.append(f"{self.per_iter_s:.2f} s/iter")
        words = (_rf.reader(self.heard_from, "loop_words")
                 if self.heard_from else None)
        loop = (words(self.loop, over=self.state not in LIVE_STATES)
                if words is not None and self.loop else "")
        if loop:
            bits.append(loop)
        if self.unit_s is not None and self.units_done:
            bits.append(f"each {self.unit_words or 'step'} takes "
                        f"{span(self.unit_s)} ({self.units_done} done)"
                        + (f" -- the {self.units_left} left need about "
                           f"{span(self.left_at_pace_s)} at that pace"
                           if self.units_left and self.left_at_pace_s
                           is not None else ""))
        if self.converged:
            bits.append("converged: " + ", ".join(
                f"{ph} {'yes' if ok else 'no' if ok is False else '?'}"
                for ph, ok in self.converged.items()))
        if self.relaxed is not None and self.state not in LIVE_STATES:
            bits.append("geometry relaxed" if self.relaxed
                        else "geometry did not converge within its moves")
        if self.exit:
            bits.append(f"exit {self.exit.split(' at ')[0]}")
        bits.append(f"the run {span(self.elapsed_s)}"
                    + (f" · this {self.call_unit or 'call'} "
                       f"{span(self.call_elapsed_s)}"
                       if self.call_elapsed_s is not None else ""))
        if self.wall_s is not None and self.wall_left_s is not None:
            bits.append(f"time limit {span(self.wall_s)}: "
                        f"{span(max(0.0, self.wall_left_s))} left")
        return " | ".join(bits)


# NO COMPLETION MARKERS DECIDE ANYTHING HERE.  `job-contracts.md` states the
# rule: the monitor "follows the launcher's PID -- so it knows authoritatively
# when the run ended, rather than guessing from output markers":
# `siesta: Final energy` prints BEFORE a run is over, so a loop that read it
# could return while the job was still holding CPUs and GPUs.  HOW the
# run ended is reported the way the Results tab reads it -- `run_status`,
# asked once the PID has said it is over (`run-reports.md` § 2.2).

#: What a live reading must state to say where the run IS -- an SCF row, a
#: step, TBtrans's loop (TBtrans states no SCF), or the words of where it
#: is (`model/parse.md` § 2b, ``doing``: a device's set-up until its first
#: SCF row).
_POSITION = ("cycle", "step", "energy", "loop", "doing")


#: How much of a file's beginning, and of what was last read, identifies it
#: between wakes.
_HEAD_BYTES = 256
_TAIL_BYTES = 64


class _Growth:
    """One output as it grows, fed to its reader a line at a time -- the
    monitor never reads a growing output whole.  A last line still being
    written waits for its newline.

    **A file rewritten in place is read afresh**, and it is told by its
    CONTENT, not its size: a PySCF deck truncates the progress log prep
    seeded and writes its own header, and by the next wake the new file is
    longer than the old -- read on from the old offset, the header and its
    convergence targets were skipped (measured on a real water run,
    2026-09-26: its force had no tolerance beside it).  So each wake checks
    that the file still begins as it did and still holds, just before the
    offset, what was last read there."""

    def __init__(self, reader):
        self.reader = reader
        self.offset = 0
        self.partial = ""
        self.head = b""
        self.tail = b""

    def _same_file(self, fh) -> bool:
        if fh.read(len(self.head)) != self.head:
            return False
        fh.seek(self.offset - len(self.tail))
        return fh.read(len(self.tail)) == self.tail

    def feed_from(self, path: Path, make) -> None:
        try:
            with path.open("rb") as fh:
                if self.offset and not self._same_file(fh):
                    self.reader, self.offset, self.partial = make(), 0, ""
                    self.head = self.tail = b""
                fh.seek(self.offset)
                data = fh.read()
        except OSError:
            return
        if self.offset < _HEAD_BYTES:
            self.head = (self.head + data)[:_HEAD_BYTES]
        self.offset += len(data)
        self.tail = (self.tail + data)[-_TAIL_BYTES:]
        text = self.partial + data.decode("utf-8", "replace")
        lines = text.split("\n")
        self.partial = lines.pop()
        for line in lines:
            self.reader.feed(line.rstrip("\r"))


@dataclass
class WatchedRun:
    """The run this monitor watches, as the wrapper names it -- its stage's
    names (`runfiles.RunNames`) -- in the directory the job runs in.

    Every file is named and found through `runfiles` (`run-reports.md`
    § 2.3), the way `project-layout.md` § 4.5 has every caller ask for our
    names; the wrapper passes no paths.
    """
    names: "_rf.RunNames"
    directory: Path = field(default_factory=lambda: Path("."))
    #: THE RUN'S FOLDER, for a member of a run of points (`run-reports.md`
    #: § 2.1b; `engines/vibration-siesta-run.md` § 7a): where the run's one
    #: launch record and its notification record lie -- ``None`` for a run in
    #: its own folder, which holds them itself.
    launched_in: Optional[Path] = None
    #: Each live output, and the reader fed from it.
    _growth: Dict[Path, "_Growth"] = field(default_factory=dict)
    #: The part of the run last read underway, and when this monitor first
    #: read it (`run-reports.md` § 2.8).
    _part_seen: Optional[Tuple[Optional[str], float]] = None
    #: A member's run's index, read once per version of it: ``(the index's
    #: mtime, the index)`` -- its rows, and what is to come, composed on
    #: every wake (:meth:`_read_run`).
    _run_cache: Optional[Tuple[int, Dict[str, Any]]] = None

    @property
    def label(self) -> str:
        return self.names.label

    @property
    def stage(self) -> str:
        return self.names.stage

    @property
    def stem(self) -> str:
        """``<label>_<stage>`` -- the rung's files all begin with it."""
        return self.names.stem

    def path(self, role: str) -> Path:
        """This run's file in ``role``, by its stage's names."""
        return self.directory / self.names.name(role)

    def files(self) -> Dict[str, Path]:
        """This run's files by role (`runfiles.RunNames`)."""
        return {rf.role: p for p, rf in _rf.find(self.directory, self.label,
                                                 stage=self.stage)}

    def read(self, start_epoch: float, now_epoch: float) -> JobStatus:
        """Where the run is now, as its files' own parsers read them -- each
        fed what the file gained since the last wake.  Never raises on a
        missing or locked file, and never judges whether the run is over:
        that is the watched PID's answer alone."""
        st = JobStatus(elapsed_s=max(0.0, now_epoch - start_epoch))
        files = self.files()
        # EVERY CHANNEL THAT STATES WHERE THE RUN IS, and the freshest of
        # them speaks.  A channel that states nothing is not a candidate: a
        # SIESTA run's progress log is the prep's seed, whose mtime says
        # nothing about the run (a copied tree reorders it).
        heard = []
        # THE FILES WHOSE ROW NAMES A LIVE READING PASS (`runfiles.
        # read_roles`): a PySCF run's is its progress log, its stdout being
        # block-buffered and saying nothing live.
        for role in _rf.read_roles("live"):
            path = files.get(role)
            if path is None:
                continue
            make = _rf.reader(role, "live")
            grow = self._growth.get(path)
            if grow is None:
                grow = self._growth[path] = _Growth(make(self.stage))
            try:
                grow.feed_from(path, lambda: make(self.stage))
            except ValueError:
                # A LOG THAT DOES NOT READ -- a header line its reader
                # refuses (`molwatch_grammar.parse_atom_index_map_line`) --
                # leaves its facts out, as every file the monitor reads
                # does; read afresh next time.
                self._growth.pop(path, None)
                continue
            state = grow.reader.now()
            if any(k in state for k in _POSITION):
                heard.append((_mtime(path), role, state))
        if heard:
            _when, st.heard_from, state = max(heard, key=lambda h: h[0])
            self._apply(st, state)
        # THE RUN'S STAMPED SCF ROWS, by the one rule (`model/parse.md`
        # § 5c): its timing file, the one choice (`timing_file`).
        timing = timing_file(files)
        if timing is not None:
            m = timing_of(timing)
            st.n_iters = m.get("rows") or st.n_iters
            st.per_iter_s = m.get("s_per_iter")
        # WHEN THE PART UNDERWAY BEGAN, as this monitor first read it -- within
        # one wake of its opening line (`run-reports.md` § 2.8).
        if self._part_seen is None or self._part_seen[0] != st.part:
            self._part_seen = (st.part, now_epoch)
        if st.part is not None:
            st.part_since = self._part_seen[1]
        if self.launched_in is not None:
            self._read_run(st, now_epoch)
        return st

    def _read_run(self, st: JobStatus, now_epoch: float) -> None:
        """A MEMBER'S RUN (`run-reports.md` § 2.8; `execution/
        runs-of-points.md` § 3, op. 15): its count and this point, in its
        kind's words, from the run's one index and its one rule each
        (`runpoints`) -- what is to come, where its kind picks, composed now
        from the stage's files through the one door
        (`runpoints.rows_and_queue`), never kept from an earlier wake; the
        run's clock from its first point this run computed, this point's
        from this monitor's start; and the pace of the phase underway's
        points, once one has finished.  An index that does not read --
        being rewritten, or none -- leaves the line without them, as does
        what is to come that cannot be composed.  The index is the run's, in
        its folder (``launched_in``), named on its stage's stem, read again
        only when it changes."""
        try:
            idx = _rp.index_of(self.launched_in, self.names)
            if idx is None:
                return
            version = idx.stat().st_mtime_ns
        except (OSError, ValueError):
            return
        if self._run_cache is None or self._run_cache[0] != version:
            try:
                self._run_cache = (version, _rp.read_index(idx))
            except (OSError, ValueError, KeyError, TypeError):
                return
        _version, index = self._run_cache
        try:
            rows, _queue = _rp.rows_and_queue(index, self.launched_in)
        except (OSError, ValueError, KeyError, TypeError):
            return
        rel = _point_of(self.directory)[1]
        me = next((r for r in rows if r["rel"] == rel), None)
        try:
            st.run_words = _rp.count(index, rows)
        except (ValueError, KeyError, TypeError):
            return
        if me is None:
            return
        unit = index["unit"]
        st.call_words = me["words"]
        st.call_unit = unit
        st.call_elapsed_s = st.elapsed_s
        clock = _run_clock(rows, now_epoch)
        if clock is not None:
            st.elapsed_s = clock
        same = [r for r in rows if r["phase"] == me["phase"]]
        if len(same) < 2:
            return
        # THE PACE, over the points this run computed -- as its clock is --
        # never one taken over from an earlier run's allocation; a phase's,
        # said with the phase where the run has more than one
        # (`runs-of-points.md` § 4.7).
        took = []
        for r in same:
            if r["ran"] and not r.get("taken_from"):
                a = _rr.stamp_time(r.get("started"))
                b = _rr.stamp_time(r.get("ended_at"))
                if a is not None and b is not None:
                    took.append((b - a).total_seconds())
        st.unit_words = (f"{me['phase']} {unit}"
                         if len({r["phase"] for r in rows}) > 1 else unit)
        # THE POINTS THE PACE IS TAKEN OVER: those of the phase this run
        # computed -- ran here, never one taken over (§ 4.7).
        st.units_done = sum(1 for r in same
                            if r["ran"] and not r.get("taken_from"))
        # LEFT: what the walk will still run of this phase, by the one rule
        # -- in a run its kind picks, the point its pick named and those
        # with a turn.
        st.units_left = sum(1 for r in _rp.left_to_run(rows)
                            if r["phase"] == me["phase"])
        if took:
            st.unit_s = sum(took) / len(took)
            st.left_at_pace_s = st.unit_s * st.units_left

    @staticmethod
    def _apply(st: JobStatus, state: Dict[str, Any]) -> None:
        """A parser's live reading onto the report -- as the parser states
        it: the residuals come with the criteria the run states for them."""
        st.phase = state.get("phase")
        st.cycle = state.get("cycle")
        st.energy = state.get("energy")
        if "step" in state:
            st.geom_step = state["step"]
            st.step_kind = state.get("step_kind")
        st.steps_done = state.get("steps_done")
        st.step_moves = state.get("step_moves")
        st.relaxed = state.get("relaxed")
        if "scf_rows" in state:
            st.n_iters = state["scf_rows"]
        st.residuals.update(state.get("residuals") or {})
        st.forces_not_computed = state.get("forces_not_computed")
        if state.get("max_force") is not None:
            st.max_force = state["max_force"]
            st.max_force_tol = (state.get("targets") or {}).get(
                _K.MAX_FORCE_TOL)
            every = state.get("max_force_all")
            # THE HELD ATOMS' FORCE, said only when it is the larger.
            st.max_force_held = (every if every is not None
                                 and every > st.max_force else None)
        st.loop = state.get("loop")
        st.doing = state.get("doing")
        st.part = state.get("part")
        st.scf_converged = state.get("scf_converged")
        st.done_pct = state.get("done_pct")
        st.eta_s = state.get("eta_s")

    @property
    def run_folder(self) -> Path:
        """Where the run's records lie: the run's folder for a member of a
        run of points, else this one."""
        return self.launched_in if self.launched_in is not None else self.directory

    def launch(self) -> Optional[Dict[str, Any]]:
        """This run's launch record (`runrecord.launch_record`) -- ``None``
        while it is not written: the sender writes it as the scheduler
        answers, and a job can start first.  One that does not read is
        :class:`LaunchRecordError`.  A member of a run of points reads the
        run's, in the run's folder."""
        return _rr.launch_record(self.run_folder)

    def notified(self) -> List[Dict[str, Any]]:
        """Every event sent for the run so far (`runrecord.read_notified`)."""
        return _rr.read_notified(self.run_folder)

    def note(self, event: str, at: float,
             reason: Optional[str] = None) -> None:
        """``event`` sent for the run at ``at`` -- a failed part's
        ``reason`` with it -- into its notification record
        (`runrecord.note_notified`, `run-reports.md` § 2.5)."""
        _rr.note_notified(self.run_folder, event, at, reason=reason)

    def conclude(self, st: JobStatus) -> JobStatus:
        """How the run ended, as the Results tab reads it: `run_status` over
        the run's own files (`run-reports.md` § 2.3) -- its state and
        detail, each phase's convergence from the ending of the file that
        speaks, and the process's goodbye.  Asked after the closing record
        is written: a forced stop leaves no other word, and `run_status`
        reads it there."""
        try:
            rs = run_status(self.directory, self.stem)
        except Exception as exc:                        # noqa: BLE001
            # THE MONITOR NEVER STOPS THE JOB, and never calls one that ended
            # running: its closing line and its message say this instead.
            st.state = "unreadable"
            st.detail = f"how the run ended could not be read: {exc}"
            return st
        st.state, st.detail = rs.state, rs.detail
        ending = rs.endings.get(rs.active_source) if rs.active_source else None
        if ending is not None and ending.phases:
            # EACH PHASE IN ITS WORDS (`RunEnding.phase_words`), as every
            # surface names it; one the run gives none for, as written.
            st.converged = {ending.phase_words.get(ph, ph): ok
                            for ph, ok in ending.phases.items()}
        if ending is not None:
            st.relaxed = ending.relaxed
        st.exit = rs.concluded
        return st


def _run_clock(rows: List[Dict[str, Any]], now_epoch: float
               ) -> Optional[float]:
    """A RUN OF POINTS' CLOCK (`run-reports.md` § 2.8): since its first call
    this run computed started -- a call taken over from an earlier run is
    not this run's time; ``None`` before one has started."""
    starts = [t for t in (_rr.stamp_time(r["started"]) for r in rows
                          if r.get("started") and not r.get("taken_from"))
              if t is not None]
    return (max(0.0, now_epoch - min(starts).timestamp()) if starts
            else None)


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


# --------------------------------------------------------------------- #
#  Utilization sampling (cpu% / mem / GPU sm% / VRAM)                    #
# --------------------------------------------------------------------- #
#
# The SAME monitor loop that watches SCF progress also samples machine
# utilization, so a post-run plot answers "were we GPU-bound or host/CPU-
# bound?" (sustained GPU sm% high => GPU-bound; low while cpu% pegged =>
# host-bound).  To keep the file small it is CHANGE-GATED like the status
# log: a row is written only when some metric moved >= ``change_frac``
# from the last logged row (or a keepalive elapsed).  With timestamps the
# sparse series still plots cleanly.  Stdlib only: ``/proc`` + nvidia-smi.


def _cgroup_paths() -> Dict[str, str]:
    """``{controller: path}`` from ``/proc/self/cgroup``, both generations.

    **The path must come from here.**  Reading ``/sys/fs/cgroup/cpu.stat``
    directly lands on the ROOT cgroup and silently answers for the whole
    node -- the very defect this reader exists to end, in a new spelling.

    v2 writes one ``0::/path`` line, registered under the key ``""``.  v1
    writes one line per hierarchy, ``id:controllers:/path``, controllers
    comma-separated -- so ``cpu,cpuacct`` is registered under its joined
    spelling (which is also the mount directory) AND under each name.
    """
    out: Dict[str, str] = {}
    try:
        with open(_PROC_CGROUP, encoding="ascii") as fh:
            for line in fh:
                bits = line.rstrip("\n").split(":", 2)
                if len(bits) != 3:
                    continue
                ctrls, path = bits[1], bits[2]
                if not ctrls:                      # v2: "0::/path"
                    out[""] = path
                    continue
                out[ctrls] = path                  # the mount-dir spelling
                for c in ctrls.split(","):
                    out.setdefault(c, path)
    except OSError:
        pass
    return out


#: ``memory.limit_in_bytes`` reads ``2**63 - 4096`` when nothing is
#: enforced.  MEASURED on ASU Sol 2026-08-26: the *task* cgroup carries
#: exactly that while the *job* cgroup one level up carries the real ask.
#: A reader that takes the sentinel for a limit reports 0% of an
#: astronomical number, so it is recognised as NO LIMIT STATED.
_NO_LIMIT = 1 << 62

#: cgroup v1's mount layout is ``/sys/fs/cgroup/<controller>/<path>``; v2's
#: is ``/sys/fs/cgroup/<path>``.
_CG = "/sys/fs/cgroup"
_PROC_CGROUP = "/proc/self/cgroup"


def _read_int(path: str) -> Optional[int]:
    try:
        with open(path, encoding="ascii") as fh:
            return int(fh.read().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def _job_cgroup(path: str) -> str:
    """The JOB cgroup for a step/task path.

    SLURM nests ``<job>/step_N/task_M`` and enforces memory on the JOB.
    Measured on Sol: the task level answers with the no-limit sentinel
    while the job level answers ``8589934592`` for ``--mem=8G``.
    """
    cut = path.find("/step_")
    return path[:cut] if cut > 0 else path


def _read_cpu_used_ns() -> Optional[Tuple[int, str]]:
    """``(cpu-nanoseconds this job has consumed, which rung answered)``.

    THE NUMERATOR.  ``/proc/stat``'s aggregate line counts every process on
    the node, including other people's jobs, so it is the last resort and
    labels itself ``node`` -- a caller must be able to see when the number
    it is showing is not the job's.
    """
    cg = _cgroup_paths()
    p = cg.get("cpuacct") or cg.get("cpu")
    if p:                                          # cgroup v1
        for d in ("cpu,cpuacct", "cpuacct"):
            ns = _read_int(_CG + "/" + d + p + "/cpuacct.usage")
            if ns is not None:
                return ns, "cgroup-v1"
    v2 = cg.get("")
    if v2 is not None:                             # cgroup v2
        try:
            with open(_CG + v2 + "/cpu.stat", encoding="ascii") as fh:
                for line in fh:
                    if line.startswith("usage_usec"):
                        return int(line.split()[1]) * 1000, "cgroup-v2"
        except (OSError, ValueError, IndexError):
            pass
    node = _read_node_busy_ns()
    if node is not None:
        return node, "node"                        # NOT this job's
    return None


def _read_node_busy_ns() -> Optional[int]:
    """Node-wide busy time in nanoseconds, from ``/proc/stat``.

    The fallback rung, kept honest: converted to the same unit as the
    cgroup readings so one subtraction serves all three, and always
    reported under the label ``node`` so nobody mistakes it for the job.
    """
    try:
        with open("/proc/stat", encoding="ascii") as fh:
            parts = fh.readline().split()
        vals = [int(x) for x in parts[1:]]
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)   # idle + iowait
        hz = os.sysconf("SC_CLK_TCK") or 100
        return int((sum(vals) - idle) * (1000000000 // hz))
    except (OSError, ValueError, IndexError, AttributeError):
        return None


def _alloc_cores() -> Tuple[int, str]:
    """``(cores this job may use, which rung answered)``.

    THE DENOMINATOR, and the whole of the rule: *a run reports how well it
    used WHAT IT WAS GIVEN.*  Cores it did not ask for are unpredictable and
    are not its business -- and a fraction taken over them makes a job that
    is saturating its own allocation look starved, which argues for a bigger
    machine, which is the queue this practice exists to stay out of.

    The affinity mask answers first: measured on Sol, a ``-c 4`` job reports
    exactly 4 through it, it needs no cgroup path, and it works on both
    generations.
    """
    try:
        n = len(os.sched_getaffinity(0))
        if n > 0:
            return n, "affinity"
    except (AttributeError, OSError):
        pass
    # WHAT THE SCHEDULER GRANTED, in molbuilder's names -- the job's header
    # says them once for everything it starts (`scheduler/kinds.py`).
    for var in ("MB_CPUS_ON_NODE", "MB_CPUS_PER_TASK"):
        try:
            n = int(os.environ.get(var, ""))
            if n > 0:
                return n, var
        except ValueError:
            pass
    return (os.cpu_count() or 1), "node"


def _read_mem_used_gb() -> Optional[Tuple[float, str]]:
    """``(GB this job's cgroup holds, which rung)``, else the node's.

    ``MemTotal - MemAvailable`` is every process on the machine -- on a
    shared node, other people's jobs as much as this one's -- so it is the
    last resort and labels itself ``node``.
    """
    cg = _cgroup_paths()
    p = cg.get("memory")
    if p:
        b = _read_int(_CG + "/memory" + p + "/memory.usage_in_bytes")
        if b is not None:
            return round(b / 1073741824.0, 2), "cgroup-v1"
    v2 = cg.get("")
    if v2 is not None:
        b = _read_int(_CG + v2 + "/memory.current")
        if b is not None:
            return round(b / 1073741824.0, 2), "cgroup-v2"
    try:
        info: Dict[str, int] = {}
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                k, _, rest = line.partition(":")
                info[k] = int(rest.split()[0])           # kB
        avail = info.get("MemAvailable", info.get("MemFree", 0))
        return round((info.get("MemTotal", 0) - avail) / 1048576.0, 2), "node"
    except (OSError, ValueError, IndexError):
        return None


def _read_mem_peak_gb() -> Optional[float]:
    """The kernel's OWN running peak, when it keeps one.

    v1's ``memory.max_usage_in_bytes`` is a counter the kernel maintains, so
    it is a true peak rather than the largest value a 10-second sampler
    happened to catch.  Measured on Sol it read ABOVE ``usage_in_bytes``,
    which is what proves it is not a copy of current.
    """
    cg = _cgroup_paths()
    p = cg.get("memory")
    if p:
        b = _read_int(_CG + "/memory" + p + "/memory.max_usage_in_bytes")
        if b is not None:
            return round(b / 1073741824.0, 2)
    v2 = cg.get("")
    if v2 is not None:                             # newer v2 kernels only
        b = _read_int(_CG + v2 + "/memory.peak")
        if b is not None:
            return round(b / 1073741824.0, 2)
    return None


def _read_mem_limit_gb() -> Optional[float]:
    """The limit the kernel ENFORCES, or ``None`` when nothing is stated.

    Read from the JOB cgroup, never the task one.  ``None`` for the no-limit
    sentinel: `scheduler.md` R3 -- *an unstated limit never bars* -- and a
    sentinel is an absence wearing a number.
    """
    cg = _cgroup_paths()
    p = cg.get("memory")
    if p:
        b = _read_int(_CG + "/memory" + _job_cgroup(p)
                      + "/memory.limit_in_bytes")
        if b is not None:
            return None if b >= _NO_LIMIT else round(b / 1073741824.0, 2)
    v2 = cg.get("")
    if v2 is not None:
        try:
            with open(_CG + _job_cgroup(v2) + "/memory.max",
                      encoding="ascii") as fh:
                raw = fh.read().strip()
            return None if raw == "max" else round(int(raw) / 1073741824.0, 2)
        except (OSError, ValueError):
            pass
    return None


# --------------------------------------------------------------------- #
#  A run started DIRECTLY has no job cgroup: its job is its process tree  #
# --------------------------------------------------------------------- #
#
# Under a scheduler the job is its cgroup, and the readers above read it.
# A run started directly (`job-system.md` § 6.0, ``--mode direct``) has
# none: `/proc/self/cgroup` then names the cgroup the LAUNCHING session sits
# in -- a login scope, the web server's service -- and every other process
# there.  MEASURED 2026-09-26 on a real 2-rank H2 relaxation: the monitor
# reported "cpu mean=4% of 40 core(s) [affinity]; cpu time [cgroup-v2]" --
# the session's CPU over the whole node, which is § 2.1a's defect exactly.
# So there the job is the watched process and its descendants, and the cores
# it holds are the ones it was launched on.

_PROC = "/proc"


def _in_scheduler_job() -> bool:
    """Is this run inside a scheduler's job?  Then the job is its cgroup.
    The scheduler's id for it, in molbuilder's name (`scheduler/kinds.py`),
    says so."""
    return bool(os.environ.get(_plugins.JOB_ID_VARIABLE))


def _proc_stat(pid: str) -> Optional[List[str]]:
    """``/proc/<pid>/stat``'s fields after the command name (which may hold
    spaces and parentheses, so the split is at the LAST ``)``)."""
    try:
        with open(f"{_PROC}/{pid}/stat", "rb") as fh:
            raw = fh.read().decode("ascii", "replace")
    except OSError:
        return None
    return raw[raw.rfind(")") + 2:].split()


def _tree(root: int, skip: int) -> List[int]:
    """The watched process and every descendant -- the job, when it has no
    cgroup of its own -- minus ``skip`` (this monitor, a child of the
    wrapper it watches) and whatever it started."""
    kids: Dict[int, List[int]] = {}
    try:
        names = os.listdir(_PROC)
    except OSError:
        return []
    for name in names:
        if not name.isdigit():
            continue
        f = _proc_stat(name)
        if f is None or len(f) < 2:
            continue
        try:
            kids.setdefault(int(f[1]), []).append(int(name))
        except ValueError:
            continue
    out: List[int] = []
    todo = [root]
    while todo:
        pid = todo.pop()
        if pid == skip or pid in out:
            continue
        out.append(pid)
        todo.extend(kids.get(pid, ()))
    return out


def _read_tree_cpu_ns(root: int, skip: int) -> Optional[int]:
    """CPU-nanoseconds the tree has consumed: each live process's own time
    and its reaped children's (``utime + stime + cutime + cstime``), so a
    rank that has exited still counts once, in whoever waited for it.

    ``None`` -- no reading -- when a process listed a moment ago is gone: it
    may have been reaped between its parent's read and its own, and then its
    time is in neither, to land whole in the next reading as a spike.  A
    missed reading only lengthens the next interval."""
    hz = os.sysconf("SC_CLK_TCK") or 100
    total = 0
    for pid in _tree(root, skip):
        f = _proc_stat(str(pid))
        if f is None or len(f) < 15:
            return None
        try:
            total += sum(int(x) for x in f[11:15])
        except ValueError:
            return None
    return total * (1000000000 // hz)


def _read_tree_mem_gb(root: int, skip: int) -> Optional[Tuple[float, str]]:
    """``(GB the tree holds, which reading)``: each process's PROPORTIONAL
    set size where the kernel reports one (``smaps_rollup``'s ``Pss``) --
    MPI ranks map the same libraries and shared segments, and summing their
    RSS counts those pages once per rank -- else its RSS."""
    total_kb = 0
    how = "Pss"
    seen = False
    for pid in _tree(root, skip):
        kb = None
        try:
            with open(f"{_PROC}/{pid}/smaps_rollup", encoding="ascii") as fh:
                for line in fh:
                    if line.startswith("Pss:"):
                        kb = int(line.split()[1])
                        break
        except (OSError, ValueError, IndexError):
            kb = None
        if kb is None:
            try:
                with open(f"{_PROC}/{pid}/status", encoding="ascii") as fh:
                    for line in fh:
                        if line.startswith("VmRSS:"):
                            kb = int(line.split()[1])
                            how = "RSS"
                            break
            except (OSError, ValueError, IndexError):
                kb = None
        if kb is not None:
            total_kb += kb
            seen = True
    return (round(total_kb / 1048576.0, 2), how) if seen else None


@dataclass(frozen=True)
class _Basis:
    """What this run's percentages are fractions OF and whose time and
    memory they count -- resolved ONCE, at start: a basis that changed
    mid-series would silently change what every number means (§ 2.1a)."""
    cores: int
    cores_from: str
    #: The job's process-tree root when it has no cgroup of its own.
    tree: Optional[int] = None

    def cpu_ns(self) -> Optional[Tuple[int, str]]:
        if self.tree is None:
            return _read_cpu_used_ns()
        ns = _read_tree_cpu_ns(self.tree, os.getpid())
        return (ns, "process tree") if ns is not None else None

    def mem_gb(self) -> Optional[Tuple[float, str]]:
        if self.tree is None:
            return _read_mem_used_gb()
        got = _read_tree_mem_gb(self.tree, os.getpid())
        return (got[0], f"process tree {got[1]}") if got else None


def _basis(watch_pid: int = 0, cores: Optional[int] = None) -> _Basis:
    """The job this run's numbers are about.  Under a scheduler -- or with
    no process to watch -- its cgroup and its allocation; started directly,
    the watched process tree and the cores it was launched on (``cores``,
    the wrapper's ranks x threads), else its affinity, labelled as such."""
    if watch_pid > 0 and not _in_scheduler_job():
        if cores and cores > 0:
            return _Basis(int(cores), "launched on", tree=watch_pid)
        n, src = _alloc_cores()
        return _Basis(n, src, tree=watch_pid)
    n, src = _alloc_cores()
    return _Basis(n, src)


_GPU_QUERY = ["nvidia-smi",
              "--query-gpu=index,utilization.gpu,utilization.memory,"
              "memory.used",
              "--format=csv,noheader,nounits"]


def _gpu_models() -> List[str]:
    """The distinct device models this job can see, via ``nvidia-smi -L``.

    ``nvidia-smi -L`` prints one line per visible device::

        GPU 0: NVIDIA A100-SXM4-80GB (UUID: GPU-8f...)

    and the model is the text between the index and the UUID.  Distinct
    models only, first-seen order: the **count** is deliberately not
    reported anywhere, because inside a scheduled job the device cgroup
    shows only what the job was granted -- a count would be the
    allocation's, not the node's (`scheduler.md` R12).  Empty list when no
    device is visible or the tool is absent, which are the same honest
    answer: this run could not touch one.
    """
    try:
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True,
                           text=True, timeout=5)
        if r.returncode != 0:
            return []
    except (OSError, subprocess.SubprocessError):
        return []
    # THE LISTING READ BY ITS ONE READER (`runtime_info.gpu_models`), the
    # distinct models kept, first-seen.
    return list(dict.fromkeys(m for m in gpu_models(r.stdout) if m))


def _gpu_present() -> bool:
    return bool(_gpu_models())


def machine_identity() -> Dict[str, str]:
    """What kind of node is under this run -- `scheduler.md` **R12**.

    NOT the allocation.  Every source here reads the NODE and ignores what
    this job was given, and each choice is load-bearing:

    * ``cores`` is ``os.cpu_count()`` -- the online processors, which a
      cgroup does not shrink.  ``_alloc_cores()`` reads the affinity mask,
      which the scheduler DOES shrink; use it here and a rank-scaling sweep
      (48 vs 64 vs 128 ranks on identical nodes) would report a different
      machine per trial, breaking the comparison this record exists for.
    * ``mem_gb`` is ``/proc/meminfo`` MemTotal -- the node's, where the
      cgroup limit is the allocation's.
    * ``gpu`` is the device **model** (:func:`_gpu_models`), never a count.

    ``node`` is the one exception: the host NAME is provenance (which box,
    for tracing a bad one), not identity -- SLURM spreads a sweep over
    whatever boxes are free, so readers compare the other fields and only
    report the name (`scheduler.md` R11).
    """
    ident: Dict[str, str] = {}
    try:
        ident["node"] = os.uname().nodename[:128]
    except (AttributeError, OSError):
        ident["node"] = "?"
    ident["cores"] = str(os.cpu_count() or 0)
    mem = mem_total_gb()
    ident["mem_gb"] = f"{mem:.1f}" if mem is not None else "?"
    ident["gpu"] = ", ".join(_gpu_models()) or "none"
    return ident


def machine_line() -> str:
    """:func:`machine_identity` as the ``[MACHINE]`` line's payload.

    ``gpu`` comes LAST because device models contain spaces: a reader
    splits the three fixed ``key=value`` fields and takes the rest of the
    line as the model list.
    """
    m = machine_identity()
    return " ".join(f"{k}={m[k]}" for k in _ML.MACHINE_FIELDS)


def _sample_gpus() -> List[Tuple[int, Optional[float], Optional[float],
                                  Optional[float]]]:
    """Per-GPU ``(index, sm%, mem_util%, vram_gb)`` via nvidia-smi -- each
    field read by its one reader (`runtime_info.gpu_reading`), ``None`` for
    one the card does not expose, its others kept; empty list on any
    failure -- best-effort."""
    try:
        r = subprocess.run(_GPU_QUERY, capture_output=True, text=True,
                          timeout=10)
        if r.returncode != 0:
            return []
        out = []
        for line in r.stdout.strip().splitlines():
            f = [x.strip() for x in line.split(",")]
            if len(f) >= 4:
                vram = gpu_reading(f[3])
                out.append((int(f[0]), gpu_reading(f[1]), gpu_reading(f[2]),
                            None if vram is None
                            else round(vram / 1024.0, 2)))     # MiB -> GB
        return out
    except (OSError, subprocess.SubprocessError, ValueError):
        return []


def _metric_moved(new, old, frac: float) -> bool:
    """True if ``new`` differs from ``old`` by >= ``frac`` (relative, with
    a floor of 1 so near-zero values still register a real jump)."""
    if old is None or new is None:
        return new is not None
    return abs(new - old) >= max(abs(old), 1.0) * frac


@dataclass
class UtilSample:
    epoch: float
    cpu_pct: Optional[float]
    mem_gb: Optional[float]
    gpus: List[Tuple[int, Optional[float], Optional[float],
                     Optional[float]]] = field(default_factory=list)

    def changed_from(self, other: "UtilSample", frac: float) -> bool:
        if other is None:
            return True
        if _metric_moved(self.cpu_pct, other.cpu_pct, frac):
            return True
        if _metric_moved(self.mem_gb, other.mem_gb, frac):
            return True
        og = {g[0]: g for g in other.gpus}
        for idx, sm, mu, vram in self.gpus:
            o = og.get(idx)
            if o is None or _metric_moved(sm, o[1], frac) \
                    or _metric_moved(vram, o[3], frac):
                return True
        return False


@dataclass
class UtilAccum:
    """Running cpu% + per-GPU sm% stats for the end-of-run verdict.
    Flat memory (sum/min/max/count), so it is safe for arbitrarily long
    runs -- no per-sample list."""
    cpu_sum: float = 0.0
    cpu_n: int = 0
    cpu_min: float = 1e9
    cpu_max: float = -1e9
    gpu_sum: Dict[int, float] = field(default_factory=dict)
    gpu_n: Dict[int, int] = field(default_factory=dict)
    gpu_min: Dict[int, float] = field(default_factory=dict)
    gpu_max: Dict[int, float] = field(default_factory=dict)

    def add(self, s: UtilSample) -> None:
        if s.cpu_pct is not None:
            self.cpu_sum += s.cpu_pct
            self.cpu_n += 1
            self.cpu_min = min(self.cpu_min, s.cpu_pct)
            self.cpu_max = max(self.cpu_max, s.cpu_pct)
        for idx, sm, _mu, _vram in s.gpus:
            if sm is None:          # a card that does not expose it
                continue
            self.gpu_sum[idx] = self.gpu_sum.get(idx, 0.0) + sm
            self.gpu_n[idx] = self.gpu_n.get(idx, 0) + 1
            self.gpu_min[idx] = min(self.gpu_min.get(idx, 1e9), sm)
            self.gpu_max[idx] = max(self.gpu_max.get(idx, -1e9), sm)

    def summary(self) -> str:
        bits = []
        if self.cpu_n:
            bits.append(f"{_ML.CPU_MEAN}{self.cpu_sum / self.cpu_n:.0f}% "
                        f"({self.cpu_min:.0f}-{self.cpu_max:.0f})")
        gpu_means = []
        for idx in sorted(self.gpu_n):
            m = self.gpu_sum[idx] / self.gpu_n[idx]
            gpu_means.append(m)
            bits.append(f"gpu{idx}{_ML.GPU_MEAN}{m:.0f}% "
                        f"({self.gpu_min[idx]:.0f}-{self.gpu_max[idx]:.0f})")
        verdict = ""
        if gpu_means:
            mx = max(gpu_means)
            verdict = _ML.verdict_said(
                _ML.GPU_BOUND if mx >= 85 else
                _ML.HOST_BOUND if mx <= 60 else _ML.MIXED_BOUND)
        return "; ".join(bits) + verdict


def _util_csv_header(ngpu: int) -> str:
    cols = [_ML.CSV_EPOCH, _ML.CSV_ISO, _ML.CSV_CPU, _ML.CSV_MEM]
    for i in range(ngpu):
        cols += [t.format(i) for t in (_ML.CSV_GPU_SM, _ML.CSV_GPU_MEMUTIL,
                                       _ML.CSV_GPU_VRAM)]
    return ",".join(cols)


def _util_csv_row(s: UtilSample, ngpu: int) -> str:
    def _f(v):
        return "" if v is None else f"{v:g}"
    cells = [f"{s.epoch:.0f}", _iso(s.epoch), _f(s.cpu_pct), _f(s.mem_gb)]
    by_idx = {g[0]: g for g in s.gpus}
    for i in range(ngpu):
        g = by_idx.get(i)
        if g is None:
            cells += ["", "", ""]
        else:
            cells += [_f(g[1]), _f(g[2]), _f(g[3])]
    return ",".join(cells)


# --------------------------------------------------------------------- #
#  Notifier hooks                                                       #
# --------------------------------------------------------------------- #

# A notifier is ``fn(status, event)`` where ``event`` is one of
# "start" | "scf_converged" | "periodic" | "wall_near" | "milestone" |
# "part_failed" | "finish" (`run-reports.md` § 2).
# Register as many as you like; they are
# called in registration order and individually guarded (one failing
# hook never breaks the loop or the other hooks).
Notifier = Callable[[JobStatus, str], None]

_NOTIFIERS: List[Notifier] = []


def register_notifier(fn: Notifier) -> None:
    """Add a notifier hook.  This is the connection point for a real
    push (webhook/email/molwatch)."""
    _NOTIFIERS.append(fn)


def clear_notifiers() -> None:
    """Drop all registered notifiers (used by tests)."""
    _NOTIFIERS.clear()


def _fire(status: JobStatus, event: str, log: Optional[Path] = None,
          where: Optional[Path] = None) -> None:
    """``event`` to every channel -- unless the run in ``where`` has its
    messages switched off, looked at now, before each message
    (`run-reports.md` § 3.0a): then said in the log, and sent to none."""
    if where is not None and _rr.notify_off(where):
        _notify_say(f"{event}: off for this run ({_rf.NOTIFY_OFF_FILE}): "
                    f"not sent", log)
        return
    for fn in list(_NOTIFIERS):
        try:
            fn(status, event)
        except Exception as exc:                       # noqa: BLE001
            # A notifier must never break monitoring, and what it lost is said
            # where it can be read (:func:`_notify_say`).
            _notify_say(f"notifier {getattr(fn, '__name__', fn)!r} raised: "
                        f"{exc!r}", log)


#: How long a POST may take before the monitor gives up on it.  Short on
#: purpose: this runs beside compute ranks, the server may be down, and a
#: notification is never worth costing the run anything.  Each hook is also
#: individually guarded, so a dead endpoint cannot break the loop either.
NOTIFY_TIMEOUT_S = 2.0

#: The override that reports to one address instead of the channels file,
#: and the key a molbuilder listener there needs (`run-reports.md` § 3).
NOTIFY_URL_VAR = "MB_NOTIFY_URL"
NOTIFY_KEY_VAR = "MB_NOTIFY_KEY"

#: The destination file's name inside molbuilder's config directory.  NOT in
#: the calculation's description: `task.json` travels -- to a cluster, into a
#: citation's composed copy, to whoever is handed the calculation -- and a token must
#: not travel with it.  The policy is in the description; the secret is here.
NOTIFY_FILENAME = "notify"
#: The operator's signing keys for those reports.  Named beside the file they
#: sign for, because this module owns that exchange's format (A11).
NOTIFY_KEYS_FILENAME = "notify_keys"


def _secrets_dir():
    """Where every credential lives, from the one module that defines it.

    Imported two ways because this file runs two ways: inside the package on
    a login node, and from `mb_monitor.pyz` on a compute node with no
    molbuilder installed, where `config_dir.py` travels with it in that one
    file (`runfiles.MONITOR_BUNDLE`), so the SAME LINES answer on both
    machines.

    Restating the rule here -- joining ``config_dir() / "secrets"`` -- would
    be another copy of it, which review exists to refuse
    (`process/code-audit.md` § 1c): *"a comment is not a mechanism"*.
    """
    try:
        from .config_dir import secrets_dir     # inside the package
    except ImportError:                          # in the shipped bundle
        from config_dir import secrets_dir
    return secrets_dir()


def default_notify_path() -> Path:
    """Where the destination file lives: ``<config dir>/secrets/notify``.

    Honouring ``XDG_CONFIG_HOME`` -- which :func:`_secrets_dir` does, because
    `config_dir.py` does -- is load-bearing HERE in particular.  On an HPC
    login node ``$HOME`` is NFS-mounted and often snapshotted, and
    ``XDG_CONFIG_HOME=/scratch/$USER`` is how a person keeps a token off it.
    This file is read on a compute node; a path hardcoded to ``$HOME`` would
    give them no way to.
    """
    return _secrets_dir() / NOTIFY_FILENAME


def notify_keys_path():
    """The operator's run-report signing keys.

    Beside :func:`default_notify_path` because this module owns the format of
    the exchange they belong to (A11).
    """
    return _secrets_dir() / NOTIFY_KEYS_FILENAME


# ── The server's key file, whole (A11: this module owns the format) ──────────
#
# IT CARRIES ITS OWN ROUTE (user, 2026-08-31: *"why would you have to repeat
# the notify_route twice, with one in the file and one in the molbuilder.json
# which has its own pointer to that same file"*).
#
# One place for one fact (`run-reports.md` § 4.3): `notify-token` cannot read
# molbuilder.json, so a route kept there would let a second key generate a
# NEW segment and move the route out from under everyone already set up --
# each report then refused, said only in its run's monitor log.
#
# With the route in here the command reads what it already issued, the server
# reads the same file, and `molbuilder.json` needs nothing at all.

#: One URL segment: letters, digits, '-' or '_'.  A value with a slash in it
#: would silently mean a different path than the one written down, and the
#: destination file's url is built from this -- so the two ends would disagree
#: about where reports go.  The rule belongs with the file that carries the
#: value.
_ROUTE_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def read_notify_keys():
    """``(route, {user: key})`` from the operator's 0600 file.

    ``(None, {})`` when the file is absent, unreadable, malformed, or carries
    no route -- and that is the safe reading in every case: no route means the
    listener is not registered, and no keys means it accepts nothing.  A
    misconfiguration here removes a capability; it never grants one.
    """
    try:
        obj = _persist.read_object(notify_keys_path())
    except (OSError, ValueError):
        return None, {}
    route = obj.get("route")
    keys = obj.get("keys")
    if not isinstance(route, str):
        return None, {}
    route = route.strip().strip("/")      # whitespace first, then the slashes
    if not is_route_segment(route):
        return None, {}
    if not isinstance(keys, dict):
        return None, {}
    return route, {str(k): str(v) for k, v in keys.items()
                   if isinstance(v, str) and v}


def notify_keys_document(route, keys):
    """The file's bytes, from the two things it holds.

    One writer, so the shape cannot drift from :func:`read_notify_keys`;
    its bytes every JSON file's one shape (`persist.json_text`).
    """
    return _persist.json_text({"route": route, "keys": dict(keys)})



@dataclass(frozen=True)
class NotifyPolicy:
    """WHEN to speak -- the two settable occasions, as one value.

    They are one thing everywhere else: born together in `task.Notify`,
    carried together on `jobset.Resources`, consumed together here.  Passing
    them as two loose arguments is the shape `architecture.md` § 3.1's rule
    A8 forbids, and for a measured reason -- a caller re-assembling an
    object the callee should have been handed is how a third field gets
    forgotten.

    Not imported from `task.Notify`: this module ships to a compute node as
    a standalone file with no molbuilder importable (see the module
    docstring).  The wire between them is the CLI flag pair.
    """
    #: WHAT each report carries beyond the name (`job-request.md` § 3.5).
    #: `None` is every field this monitor could determine; `()` is the
    #: summary line alone.
    report: Optional[Tuple[str, ...]] = None

    on_scf: bool = False
    every_hours: float = 0.0
    #: WHICH channels, by name.  ``None`` means every channel this machine
    #: has (``--notify-channels *``, :func:`_channels_from_flag`).
    #: An EMPTY tuple is the opposite and is not the same state: reports off
    #: for this calculation on a machine where they are set up.  The two
    #: spellings exist because they are two intentions (`run-reports.md`
    #: 3.0); collapsing them would send a report to a channel the person
    #: had just unticked.
    channels: Optional[Tuple[str, ...]] = None


def _notify_say(msg: str, log: Optional[Path] = None) -> None:
    """Say something about notification setup, where it can be READ.

    The wrapper backgrounds this process with its stdout at ``/dev/null``
    (its stderr goes to the session log, which carries its start --
    `run-reports.md` § 2.6), so anything printed goes nowhere: a misconfigured channel would produce no
    notifications and no explanation, which is the worst of both.  ``log`` is
    the monitor log the user actually opens; printing is the fallback for a
    caller that has no log yet -- an interactive `molbuilder monitor`, or a
    test.

    **One writer**: one function written twice is two places for a fix to
    miss.
    """
    line = f"[{_iso(time.time())}] [NOTIFY] {msg}"
    if log is not None:
        _append(Path(log), line)
    else:
        print(f"[monitor] {msg}", flush=True)


def is_route_segment(route) -> bool:
    """Is this a usable run-report route segment?  One home for the rule.

    **It has to be asked at BOTH ends.**  :func:`read_notify_keys` applies
    `_ROUTE_RE` on the way IN and returns ``(None, {})`` for anything failing
    it, so a bad route written unchecked leaves the server with no route and
    NO KEYS AT ALL -- every key already issued stops working, each report
    refused and said only in its run's monitor log.
    `auth_setup.issue_notify_key` asks it on the way OUT.

    This module ships to a compute node as a standalone stdlib-only file,
    so it owns the rules for the exchange it defines and nobody restates
    them.
    """
    return bool(isinstance(route, str) and _ROUTE_RE.fullmatch(route))


#: A run-report user id: it becomes a log FILENAME on the listener, so it is
#: what is safe as one -- no path separator, nothing a shell reads.
_USER_RE = re.compile(r"^[A-Za-z0-9._@+-]{1,128}$")


def is_notify_user(user) -> bool:
    """Is this a usable run-report user id?  One home for the rule, asked at
    both ends: when a key is issued (`auth_setup.issue_notify_key` -- a key
    that authenticates and then cannot be recorded is worse than none) and
    when a report arrives (`web/blueprints/notify.py`, which writes the log
    file it names)."""
    return bool(isinstance(user, str) and _USER_RE.fullmatch(user))


#: What molbuilder calls itself on the wire.  **Not decoration**: Discord's
#: edge answers a default ``Python-urllib/3.x`` with ``403`` and Cloudflare
#: code 1010 -- before the request reaches Discord, so a live webhook and a
#: deleted one look identical and the status says nothing about either
#: (`run-reports.md` § 4.1b).
USER_AGENT = "molbuilder (https://github.com/qqing/molbuilder, 1.0)"

#: WHAT A RUN OF POINTS' EVENT ADDS TO ITS CARD'S TITLE, after the run's
#: state (`run-reports.md` § 2.9, *The card*): a point short of done, a
#: round's end.  The card is otherwise laid out as any other of its state.
EVENT_TITLE = {"part_failed": "a point short of done",
               "milestone": "a round ended"}


def card(report: Dict[str, Any],
         items: "Optional[Tuple[str, ...]]" = None,
         receiver: str = "web",
         layout: "Optional[_cards.Layout]" = None) -> Dict[str, Any]:
    """The report as a CHAT CARD, before either vocabulary is chosen -- laid
    out for ``receiver``, the This machine tab's by default (`this-machine.md`
    § 4.1).  A page drawing many reads the layout once and passes it.

    Discord embeds, Slack attachments and the This machine tab's card are
    the same picture -- a coloured bar, a title, a summary, a grid of
    fields -- so the picture is built once here and each sender only
    spells it (`run-reports.md` § 4.1b).  Building it twice is how two
    channels of the same event stop looking alike.  HOW it is laid out for
    ``receiver`` -- the fields' order for the report's event, side by side
    or not, how many at most, whether the summary shows, the bar's colour
    -- is the layout file's (`run-reports.md` § 4.1c), read here when the
    caller did not read it once already.
    """
    lay = layout if layout is not None else _cards.load()
    rc = lay.receiver(receiver)
    state = str(report.get("state") or "")
    # THE NAME IS ALWAYS IN THE TITLE.  A report you cannot attribute to a
    # job is a notification you have to go and look up, which is the thing
    # a notification exists to save you (`job-request.md` § 3.5).
    run = str(report.get("run") or "molbuilder")
    job = str(report.get("job") or "")
    # A RUN OF POINTS' OWN EVENT says itself after the state, so a point
    # short of done or a round's end does not read as any periodic card.
    event = EVENT_TITLE.get(str(report.get("event") or ""))
    title = (run + (f" · {job}" if job else "")
             + (f" — {state}" if state else "")
             + (f" — {event}" if event else ""))
    # `items` IS A CEILING, NEVER A FLOOR (`job-request.md` § 3.5): the layout's
    # order, narrowed by it, then by what the run stated, then cut at the
    # receiver's limit (`report_cards.Layout.fields`).
    text = str(report.get("text") or "") or "(no summary)"
    return {"title": title[:256],
            "text": text if rc.summary else "",
            "color": lay.color(state),
            "fields": lay.fields(receiver, report, items),
            "inline": rc.inline}


#: The three wire formats.  `run-reports.md` § 4.1b.
_KINDS = ("molbuilder", "slack", "discord")


def channel_kind(dest: Dict[str, Any]) -> str:
    """Which wire format this channel wants -- DECLARED, host as the default.

    `run-reports.md` § 4.1b.  The file may say ``"kind"``; absent, the URL's
    host supplies one.  Declared wins, so a webhook reached through a proxy
    or a relay is still expressible -- a rule discovered from a string stops
    holding the moment the string changes.
    """
    said = str(dest.get("kind") or "").strip().lower()
    if said in _KINDS:
        return said
    host = urllib.parse.urlparse(str(dest.get("url") or "")).hostname or ""
    host = host.lower()
    if host == "hooks.slack.com":
        return "slack"
    if host in ("discord.com", "www.discord.com", "discordapp.com",
                "ptb.discord.com", "canary.discord.com"):
        return "discord"
    return "molbuilder"


#: The schemes a channel's address may take (`run-reports.md` § 3).
_SCHEMES = ("https", "http")


def address_refusal(url, kind: Optional[str] = None) -> Optional[str]:
    """Why ``url`` cannot be a channel's address, or ``None`` -- THE ONE
    RULE, asked by the This machine tab's save and by :func:`load_channels`
    (`run-reports.md` § 3): it reads as ``scheme://host/…`` with no space or
    control character; its scheme is ``https``, or ``http`` for a molbuilder
    listener on a host you trust; and a channel whose address IS its
    credential -- Slack, Discord (:func:`channel_kind`, ``kind`` as
    declared) -- is ``https``, since over ``http`` the credential would travel
    unencrypted.  **The sentence never quotes the address**: for those two
    kinds it is the secret."""
    url = str(url or "")
    if not url:
        return "the address is empty"
    if any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url):
        return "the address holds a space or a control character"
    try:
        parts = urllib.parse.urlsplit(url)
        parts.port                       # a port that is no number raises
    except ValueError:
        return "the address does not read as a web address (scheme://host/…)"
    if parts.scheme.lower() not in _SCHEMES or not parts.hostname:
        return ("the address must start with https:// -- or http:// for a "
                "molbuilder listener on a host you trust")
    which = channel_kind({"url": url, "kind": kind})
    if which in ("slack", "discord") and parts.scheme.lower() != "https":
        return (f"a {which} address is its credential, so it must start "
                f"with https:// -- over http:// it would travel unencrypted")
    return None


def delivery_failure(exc: BaseException) -> str:
    """What a failed send says -- THE ONE COMPOSER, for the monitor's log
    and the This machine tab's Test (`run-reports.md` § 3): what failed,
    from the exception's structured parts -- an HTTP status, the operating
    system's own words, a TLS reason -- and **never the exception's text**,
    which quotes the address it was sent to, for Slack and Discord the
    credential."""
    if isinstance(exc, urllib.error.HTTPError):
        return f"the service answered HTTP {exc.code}"
    reason = (exc.reason if isinstance(exc, urllib.error.URLError)
              else exc)
    if isinstance(reason, (socket.timeout, TimeoutError)):
        return "it timed out"
    if isinstance(reason, ssl.SSLError):
        return ("the TLS handshake failed"
                + (f" ({reason.reason})" if getattr(reason, "reason", None)
                   else ""))
    if isinstance(reason, socket.gaierror):
        return "the host could not be found"
    if isinstance(reason, ConnectionRefusedError):
        return "the connection was refused"
    if isinstance(reason, OSError) and reason.strerror:
        return f"the connection failed: {reason.strerror}"
    return f"it could not be sent ({type(exc).__name__})"


def webhook_request(dest: Dict[str, Any],
                    report: Dict[str, Any],
                    items: "Optional[Tuple[str, ...]]" = None,
                    layout: "Optional[_cards.Layout]" = None
                    ) -> "tuple[bytes, Dict[str, str]]":
    """THE ONE PRODUCER of a webhook's ``(body, headers)`` pair.

    The report is one thing; the ENVELOPE it travels in is the
    destination's, and the three destinations do not read the same one
    (`run-reports.md` § 4.1b).  Every sender calls this -- the monitor's
    notifier and the setup page's *Test* button both: built separately, the
    button that exists to prove the path could pass while the path failed.
    ``layout`` is the card's layout read once (`report_cards.load`); absent,
    it is read here.
    """
    kind = channel_kind(dest)
    head = {"Content-Type": "application/json", "User-Agent": USER_AGENT}

    if kind in ("slack", "discord"):
        said = card(report, items, kind, layout)

        if kind == "slack":
            # `attachments` rather than a bare `text`: same picture as the
            # Discord embed, in Slack's words.  `text` at the top level is
            # the notification/fallback line, which is what a phone shows.
            # The field count is the layout's, capped at Slack's own ten
            # when it is read (`report_cards.WIRE_LIMIT`).
            att = {"color": "#%06X" % said["color"],
                   "title": said["title"],
                   "text": said["text"],
                   "fallback": said["title"]}
            if said["fields"]:
                att["fields"] = [{"title": n, "value": v,
                                  "short": said["inline"]}
                                 for n, v in said["fields"]]
            return json.dumps({"text": said["title"],
                               "attachments": [att]}).encode(), head

        # DISCORD IGNORES `text` ENTIRELY.  Execute Webhook wants at least one
        # of content / embeds / components / file / poll, and a body with none
        # of them is refused 400.  The field count is the layout's, capped at
        # Discord's own twenty-five when it is read.
        embed = {"title": said["title"],
                 "description": said["text"][:4096],
                 "color": said["color"]}
        if said["fields"]:
            embed["fields"] = [{"name": n, "value": v,
                                "inline": said["inline"]}
                               for n, v in said["fields"]]
        return json.dumps({"embeds": [embed]}).encode(), head

    # A molbuilder listener: the `run-reports.md` § 4.1a record, whole,
    # signed.
    body = json.dumps(report).encode()
    head.update(dest.get("headers") or {})
    if dest.get("key"):
        # The timestamp is signed WITH the body, not sent beside it --
        # otherwise it could be rewritten freely.
        ts = "%d" % int(time.time())
        head[TIMESTAMP_HEADER] = ts
        head[SIGNATURE_HEADER] = sign_report(dest["key"], ts, body)
    return body, head


def read_channels_file() -> Dict[str, Any]:
    """The channels file as it stands (:func:`default_notify_path`), through
    `persist`'s one record reader -- THE ONE READ of it: :func:`load_channels`
    judges what it holds, and the This machine tab merges a save over it and
    says what is wrong with it (`web/blueprints/notify_setup.py`).  The
    person's own file, kept by hand as well as by the tab: a byte-order mark
    an editor adds is read past (`persist.read_object`).  Raises what that
    reader raises: `OSError` where there is no file to read, `ValueError`
    for one that does not read, in words -- not UTF-8 text, not JSON, not
    one object."""
    return _persist.read_object(default_notify_path())


def channels_shape_problem(obj: Dict[str, Any]) -> str:
    """What is wrong with the channels file's SHAPE, in words, or ``""`` --
    the monitor's line and the This machine tab's note alike.  The
    single-destination file is NAMED: ``{"url": ...}`` is a valid JSON
    object, so a silent skip would be indistinguishable from never having
    set anything up -- the failure `run-reports.md` 3.1 exists to stop."""
    if isinstance(obj.get("channels"), dict):
        return ""
    if isinstance(obj.get("url"), str):
        return ("this is the old single-destination file. It is now a map of "
                "named channels -- re-save it on the This machine tab, or "
                'wrap it as {"channels": {"<name>": {...}}}')
    return "needs a 'channels' object"


def load_channels(log: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    """The named webhook channels, or ``{}`` when none are set up.

    The file is ``{"channels": {name: {"url": ..., "key"?: ...,
    "kind"?: ..., "headers"?: ...}}}``.  ``kind`` is
    ``"molbuilder" | "slack" | "discord"`` and says which WIRE FORMAT the
    destination reads; absent, it is read off the URL's host
    (`run-reports.md` § 4.1b).  Two shapes of channel, one mechanism -- Slack and
    Discord put the credential IN the url, because a third party handed
    nothing but a URL has nowhere else to keep one; a molbuilder listener
    takes a plain url and a ``key`` that **signs the body and never
    travels**.  Either way the file is the user's own, mode 0600, and
    nothing here is created on anybody's behalf.

    **Absent is not an error.**  No file means no notifier, and the run
    proceeds exactly as it does with the feature switched off.  A malformed
    file is not an error either: this is a monitor, and refusing to watch a
    job because a notification could not be configured would be the tail
    wagging the dog.  It says so and carries on.

    **One bad channel does not cost the others.**  A file with three
    channels and a typo in the second reports on two.  Refusing the file
    whole would turn one mistake into total silence, which is the failure
    this whole area keeps producing.

    **It says so in the LOG**, not on stdout.  The wrapper backgrounds this
    process with its stdout at ``/dev/null`` (its stderr goes to the session
    log, which carries its start), so anything printed goes nowhere:
    a misconfigured channel would produce no notifications and no
    explanation, which is the worst of both.  ``log`` is the monitor log the
    user actually reads.  Printing is the fallback for a caller that has no
    log yet -- an interactive `molbuilder monitor`, or a test.
    """
    def _say(msg: str) -> None:
        _notify_say(msg, log)

    # ONE RESOLVER, no `path=`.  For Slack and Discord the URL in this
    # file IS the credential, so it is reached the way every other
    # credential in this tree is: through the door that owns it.  A second
    # way to name a file with one home is how a file gets written where
    # nothing reads it.
    p = default_notify_path()
    try:
        from .config_dir import (CHANNEL_NAME_RULE,      # inside the package
                                 is_channel_name)
    except ImportError:                                # in the shipped bundle
        from config_dir import CHANNEL_NAME_RULE, is_channel_name
    try:
        obj = read_channels_file()
    except OSError:
        # NO CHANNELS FILE ON THIS MACHINE is reports off -- and SAID, once,
        # for the same reason a named channel absent here is said
        # (`run-reports.md` § 3.0): a calculation that asked for every
        # channel on this machine and found none sends nothing, which is
        # indistinguishable from working unless the log says so.  Channels
        # are set up on the machine that RUNS the job (its This machine
        # tab, or the file copied there), not where it was prepared.
        _say(f"no channels set up on this machine ({p}): nothing is sent -- "
             f"set them up on the machine that runs the job (its This "
             f"machine tab), where the monitor reads them")
        return {}
    except ValueError as exc:
        _say(f"{p}: {exc}; not notifying")
        return {}
    problem = channels_shape_problem(obj)
    if problem:
        _say(f"{p}: {problem}; not notifying")
        return {}
    chans = obj["channels"]
    out: Dict[str, Dict[str, Any]] = {}
    for name, spec in chans.items():
        name = str(name)
        if not is_channel_name(name):
            _say(f"{p}: channel name {name!r} is not {CHANNEL_NAME_RULE}; "
                 f"skipping it")
            continue
        if not isinstance(spec, dict) or not isinstance(spec.get("url"), str) \
                or not spec["url"]:
            _say(f"{p}: channel {name!r} needs an object with a 'url' "
                 f"string; skipping it")
            continue
        headers = spec.get("headers") or {}
        if not isinstance(headers, dict):
            _say(f"{p}: channel {name!r}: 'headers' must be an object; "
                 f"ignoring them")
            headers = {}
        key = spec.get("key")
        if key is not None and not (isinstance(key, str) and key):
            _say(f"{p}: channel {name!r}: 'key' must be a non-empty string; "
                 f"skipping it")
            continue
        kind = spec.get("kind")
        if kind is not None and str(kind).strip().lower() not in _KINDS:
            # NAMED AND WRONG is not the same as absent: the host would
            # supply a default here, and a typo'd `"kind": "discrod"` would
            # silently take it -- sending a Slack-shaped body to Discord and
            # getting a 400 nobody could trace back to a spelling.
            _say(f"{p}: channel {name!r}: 'kind' must be one of "
                 f"{', '.join(sorted(_KINDS))}; reading it off the URL "
                 f"instead")
            kind = None
        why = address_refusal(spec["url"], kind)
        if why:
            # THE ADDRESS SAID BY ITS FAULT, NEVER QUOTED: for Slack and
            # Discord it is the credential (`run-reports.md` § 3).
            _say(f"{p}: channel {name!r}: {why}; skipping it")
            continue
        out[name] = {"url": spec["url"], "key": key, "kind": kind,
                     "headers": {str(k): str(v) for k, v in headers.items()}}
    return out


def _report_from_flag(value: Optional[str]) -> Optional[Tuple[str, ...]]:
    """``--notify-report`` as :class:`NotifyPolicy` carries it.

    Absent is ``None`` -- every field this monitor can determine.  ``""`` is
    ``()`` -- the summary line with no grid.  The two are different answers
    and the default of ``None`` is what keeps them apart
    (`job-request.md` § 3.5).

    **An unknown name is dropped, not fatal.**  The wrapper already refused
    one at `prep`; a monitor that died here would cost a running job its
    whole report over a field it could simply not show.
    """
    if value is None:
        return None
    return tuple(n for n in (p.strip() for p in value.split(","))
                 if n in _fields.NAMES)


def _channels_from_flag(value: Optional[str]) -> Optional[Tuple[str, ...]]:
    """``--notify-channels`` as :class:`NotifyPolicy` carries it.

    The flag ABSENT is nothing set up, so nothing is sent: ``()``
    (user, 2026-09-26: *"when no set up for notification that means no
    notification"*).  ``*`` (``config_dir.ALL_CHANNELS``) is every channel
    this machine has -- ``None`` in the policy -- and ``""`` is none.  **The
    reason this is a function**: those spellings are a character apart on a
    command line and opposite in meaning.
    """
    try:                                        # inside the package
        from .config_dir import ALL_CHANNELS
    except ImportError:                         # beside the job
        from config_dir import ALL_CHANNELS  # type: ignore[no-redef]
    if value is None:
        return ()
    if value.strip() == ALL_CHANNELS:
        return None
    return tuple(n for n in (part.strip() for part in value.split(",")) if n)


def channels_for(wanted: Optional[Sequence[str]],
                 available: Dict[str, Dict[str, Any]]
                 ) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    """``(chosen, missing)`` -- **the one door** for `run-reports.md` 3.0.

    ``wanted`` is the job request's ``notify.channels``: ``None`` for every
    channel this machine has, a list for those and only those, an empty list
    for none at all.  Written once here rather than at each caller, because
    a rule with three cases and two of them spelled almost the same is the
    shape that gets restated slightly wrong.

    ``missing`` is what the description named and this machine does not
    have.  Returned rather than logged, so the caller decides where it goes
    -- and it must go SOMEWHERE: a channel that resolves to nothing is
    silent by design, and this is the only moment anything knows.
    """
    if wanted is None:
        return dict(available), []
    chosen, missing = {}, []
    for name in wanted:
        if name in available:
            chosen[name] = available[name]
        else:
            missing.append(name)
    return chosen, missing


#: The two headers a signed report carries, named once for both ends (the
#: listener reads them by these names, `web/blueprints/notify.py`).
TIMESTAMP_HEADER = "X-Molbuilder-Timestamp"
SIGNATURE_HEADER = "X-Molbuilder-Signature"


def sign_report(key: str, timestamp: str, body: bytes) -> str:
    """The signature a report carries, and the one the listener checks it
    against: **one definition**.  This file ships to a compute node as a
    standalone stdlib-only script, and the server imports this same function
    (`web/blueprints/notify.py`), so the two ends cannot come to disagree.

    The timestamp is inside the signed material rather than beside it:
    signing the body alone would leave the timestamp free to be rewritten.

    Why a signature rather than a bearer token: a token is on the wire every time, so one capture yields a
    credential good forever and for any body.  This key never leaves the
    cluster, and what travels is valid for one exact body.
    """
    msg = timestamp.encode("ascii", "replace") + b"." + body
    return hmac.new(key.encode("utf-8"), msg, hashlib.sha256).hexdigest()


#: A RUN REPORT'S ENVELOPE -- who sent it, from where, when, and what
#: happened -- beside the declared fields (`report_fields.NAMES`): the keys
#: the webhook notifier sends and every listener keeps
#: (`web/blueprints/notify.py`), one list.
REPORT_ENVELOPE = ("run", "job", "host", "sent_at", "event", "text", "state",
                   "part", "call_unit")


def make_webhook_notifier(url: str, *,
                          key: Optional[str] = None,
                          headers: Optional[Dict[str, str]] = None,
                          ident: Optional[Dict[str, str]] = None,
                          kind: Optional[str] = None,
                          report: Optional[Sequence[str]] = None,
                          layout: "Optional[_cards.Layout]" = None,
                          channel: Optional[str] = None,
                          log: Optional[Path] = None
                          ) -> Notifier:
    """A stdlib webhook notifier: POSTs ``event`` + the status summary to
    ``url`` as JSON.  Best-effort, short timeout, never raises out: a send
    that fails costs the run nothing and is SAID in the monitor log ``log``
    -- the channel's name and what failed (:func:`delivery_failure`), never
    the address (`run-reports.md` § 3).  ``channel`` is the name it was
    chosen by; ``None`` is ``MB_NOTIFY_URL``'s.  ``layout`` is the card's
    layout the monitor read at its start (`run-reports.md` § 4.1c).

    JSON rather than form encoding because both destinations want it: Slack
    and Discord read a JSON body, and a private endpoint that appends to a
    record log wants structure rather than one flattened string.

    ``key`` signs the body for a molbuilder listener.  ``headers`` stays for
    a third party that has no other way to be told who is calling -- Slack
    and Discord put the credential in the URL itself, so they need neither.

    **Both are keyword-only, deliberately**: two optional parameters of
    different types in a row invite a call site to pass one where the other
    goes -- binding silently, and failing only later inside the signing.
    """
    def _hook(status: JobStatus, event: str) -> None:
        said = {
            # WHO AND WHERE, first, so a line is self-contained: run label,
            # scheduler job id, host.  `sent_at` is the SENDER's clock --
            # the listener stamps its own arrival separately, and when they
            # disagree that is itself worth seeing.
            **(ident or {}),
            "sent_at":    round(time.time(), 3),
            "event":      event,
            "text":       status.as_text(),
            # The one-line summary.  A chat card uses it as its description;
            # our own listener parses the fields beside it.  It is NOT the
            # whole Discord body -- Discord ignores a bare `text`
            # (`run-reports.md` § 4.1b).
            "state":      status.state,
            # THE PART UNDERWAY, which a field of an ended part is said by
            # (`report_fields.ReportField.ended`, § 2.8).
            "part":       status.part,
            # WHAT A MEMBER'S POINT IS CALLED, which its clock's label says
            # (`report_cards`, `run-reports.md` § 2.8).
            "call_unit":  status.call_unit,
        }
        record = {
            # THE ENVELOPE, by its one list (:data:`REPORT_ENVELOPE`), which
            # every listener keeps -- a key not on it is not sent.
            **{k: said[k] for k in REPORT_ENVELOPE if k in said},
            # EVERY FIELD THE DECLARATION NAMES, by its own name -- which is
            # the status's attribute (`report_fields`, `job-request.md` § 3.5).
            **{f.name: getattr(status, f.name) for f in _fields.FIELDS},
            "elapsed_s":  round(status.elapsed_s, 1),
        }
        # THE ENVELOPE IS THE DESTINATION'S, and one producer decides it --
        # the User-Agent among it, without which Discord's edge answers 403
        # before the request arrives (`run-reports.md` § 4.1b).
        body, head = webhook_request(
            {"url": url, "key": key, "headers": headers, "kind": kind},
            record, tuple(report) if report is not None else None, layout)
        req = urllib.request.Request(
            url, data=body, method="POST", headers=head)
        try:
            urllib.request.urlopen(req, timeout=NOTIFY_TIMEOUT_S).close()
        except Exception as exc:                       # noqa: BLE001
            who = f"channel {channel!r}" if channel else NOTIFY_URL_VAR
            _notify_say(f"{who}: {event} not delivered -- "
                        f"{delivery_failure(exc)}", log)
    _hook.__name__ = "webhook_notifier"
    return _hook


def run_identity(watched: Optional["WatchedRun"] = None) -> Dict[str, str]:
    """Who this report is ABOUT — gathered once, sent on every line.

    **A report with no identity is a result you cannot use**: with two jobs
    running, or two clusters, a line that does not say which calculation,
    on which machine, or when it was sent is indistinguishable.  These
    reports are a record of COMPUTATION, not of molbuilder's
    own health, so every line has to stand on its own -- somebody will
    parse this file a year from now with no session to ask.

    ``run`` is the rung's **stem** -- the label and the stage token, *"the
    stem of every file"* (`run-identity.md`) -- as `runfiles` composes it
    for the run the wrapper named (`project-layout.md` § 4.5).

    Everything is best-effort: an identity that cannot be gathered must
    never stop a run reporting.  A missing field is simply absent, which a
    reader can tell from a wrong one.
    """
    ident: Dict[str, str] = {}
    if watched is not None:
        try:
            ident["run"] = watched.stem[:200]
        except Exception:                               # noqa: BLE001
            pass                     # an identity never stops a report
    # THE SCHEDULER'S ID FOR THE JOB, in molbuilder's name -- set only
    # inside one (`scheduler/kinds.py`).
    v = os.environ.get(_plugins.JOB_ID_VARIABLE)
    if v:
        ident["job"] = str(v)[:64]
    try:
        ident["host"] = os.uname().nodename[:128]
    except (AttributeError, OSError):
        pass
    return ident


def _wall_of(watched: "WatchedRun", job_started: Optional[float]
             ) -> Tuple[Optional[float], bool, Optional[str]]:
    """THE JOB'S WALL, from the run's launch record (`run-reports.md`
    § 2.1b): the wall in seconds or None; whether the record answered --
    False while it is not written yet, to be read again; and why the wall
    is not counted, or None.  A run here names no queue, so its record
    answers no wall; a job sent with one counts it from its header's start
    (``MB_JOB_STARTED``), so a header that states none counts nothing."""
    try:
        record = watched.launch()
        if record is None:
            return None, False, None
        wall = _rr.sent_wall_s(record)
    except _rr.LaunchRecordError as exc:
        return None, True, str(exc)
    if wall is not None and job_started is None:
        return None, True, (f"the job's header states no start "
                            f"({JOB_STARTED_VAR}) -- it was written before "
                            f"it did")
    return wall, True, None


def _install_env_notifiers(log: Optional[Path] = None,
                           ident: Optional[Dict[str, str]] = None,
                           channels: Optional[Sequence[str]] = None,
                           report: Optional[Sequence[str]] = None) -> None:
    """Register the user's notifiers, if they configured any -- and, once
    one will be, read the card's layout, this machine's copy or the shipped
    file (`run-reports.md` § 4.1c), handed to every notifier.  A layout
    that does not read raises :class:`report_cards.LayoutError`, said by
    the caller; a run that sends nothing never reads it.

    ``MB_NOTIFY_URL`` wins when set -- an explicit environment override is
    how you test a destination once without editing a file.  It names no
    channel and needs none: one URL, used directly, and ``channels`` is not
    consulted.  Pair it with ``MB_NOTIFY_KEY`` for a molbuilder listener; a
    third party that keeps its credential in the URL (Slack, Discord) needs
    no key.  Otherwise the standing configuration at
    :func:`default_notify_path` is used.  Neither present means no notifier
    at all.

    ``channels`` is the job request's own selection, straight from
    :class:`NotifyPolicy`; :func:`channels_for` owns what its three states
    mean.  **One notifier per chosen channel**, so a run can reach a Slack
    and a listener at once.

    **Registers once per process.**  :data:`_NOTIFIERS` is module state and
    ``run_monitor`` calls this every time, so without the guard a second
    call in one process adds a second copy of every webhook and every
    event is POSTed twice.  The shipped monitor runs one job per
    process and would never have shown it; anything embedding this would.
    """
    if any(getattr(fn, "__name__", "") == "webhook_notifier"
           for fn in _NOTIFIERS):
        return
    url = os.environ.get(NOTIFY_URL_VAR)
    if url:
        # THE SAME RULE AS A CHANNEL'S ADDRESS (:func:`address_refusal`),
        # said by its fault and never quoted.
        why = address_refusal(url)
        if why:
            _notify_say(f"{NOTIFY_URL_VAR}: {why}; nothing is sent", log)
            return
        # ``MB_NOTIFY_KEY`` rides with it, because without a key the
        # override could not reach OUR OWN listener at all: an unsigned
        # report is refused there with a 404 -- said in the log as a
        # failed delivery, never the address.
        register_notifier(make_webhook_notifier(
            url, key=os.environ.get(NOTIFY_KEY_VAR) or None, ident=ident,
            report=report, layout=_cards.load(), log=log))
        return
    if channels is not None and len(channels) == 0:
        # NONE ASKED FOR (`notify.channels = []`, `run-reports.md` § 3.0):
        # reports off for this calculation -- nothing to look up, nothing
        # to say about a machine with no channels file.
        return
    chosen, missing = channels_for(channels, load_channels(log=log))
    if missing:
        # NAMED IN THE DESCRIPTION, ABSENT HERE -- the travelling case, and
        # the run is not wrong, so this cannot be an error.  It must not be
        # silent either: a channel that resolves to nothing sends nothing,
        # which is indistinguishable from a channel that is working.
        _notify_say(f"this calculation asks for {', '.join(sorted(missing))}"
                    f" -- not set up on this machine, so nothing is sent "
                    f"there", log)
    layout = _cards.load() if chosen else None
    for name in sorted(chosen):
        dest = chosen[name]
        register_notifier(make_webhook_notifier(
            dest["url"], key=dest.get("key"), headers=dest["headers"],
            ident=ident, kind=dest.get("kind"), report=report,
            layout=layout, channel=name, log=log))


# --------------------------------------------------------------------- #
#  The monitor loop                                                     #
# --------------------------------------------------------------------- #


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return True   # not watching a pid
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True   # exists, not ours
    except OSError:
        return True


def _append(log_path: Path, line: str) -> None:
    try:
        with Path(log_path).open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


def _progressed(curr: JobStatus, prev: JobStatus) -> bool:
    """Did real work advance between two ticks?  True iff the SCF row count,
    the row's own iteration, the phase or the step moved -- or TBtrans's
    loop did: a progress line, a pass begun or completed -- or TranSIESTA's
    set-up did, until its first SCF row."""
    if (curr.n_iters or 0) > (prev.n_iters or 0):
        return True
    if (curr.phase, curr.cycle) != (prev.phase, prev.cycle):
        return curr.cycle is not None
    if curr.loop != prev.loop:
        return curr.loop is not None
    if curr.part != prev.part:
        # A PART OF THE OUTPUT BEGAN -- its opening line read, the SCF's
        # last row unchanged (`run-reports.md` § 2.8).
        return curr.part is not None
    if curr.cycle is None and curr.doing != prev.doing:
        # TRANSIESTA'S SET-UP MOVED, before the first SCF row: a lead's
        # cell checked, its surface Green's function begun, sized, written
        # or found, the charge distribution (`run-reports.md` § 2.2).
        return curr.doing is not None
    return (curr.geom_step or 0) > (prev.geom_step or 0)


def _job_started() -> Optional[float]:
    """The epoch second the job started, as its header set it for
    everything it runs (`runtime_info.JOB_STARTED_VAR`): what the job's wall
    counts down from (`run-reports.md` § 2.1b) -- or None."""
    started = os.environ.get(JOB_STARTED_VAR, "")
    return float(started) if started.isdigit() else None


def _set_wall(st: "JobStatus", wall: Optional[float],
              job_started: Optional[float], now: float) -> None:
    """The job's wall on a status, and what is left of it -- where
    :func:`_wall_of` counted one."""
    if wall is not None and job_started is not None:
        st.wall_s = wall
        st.wall_left_s = wall - (now - job_started)


def run_monitor(watched: "WatchedRun", *,
                interval: float = 10.0,
                watch_pid: int = 0,
                start_epoch: Optional[float] = None,
                max_ticks: Optional[int] = None,
                util: bool = False,
                cores: Optional[int] = None,
                gpu: bool = False,
                util_change_frac: float = 0.10,
                util_keepalive_s: float = 300.0,
                sampler: Optional[Callable[[], "UtilSample"]] = None,
                notify: "NotifyPolicy" = NotifyPolicy(),
                job_started: Optional[float] = None,
                sleep: Callable[[float], None] = time.sleep,
                clock: Callable[[], float] = time.time,
                member: bool = False) -> JobStatus:
    """Periodically read + log + notify until the watched job ends.

    ``member``: this run is one point of a run of points, which reports as
    one run (`run-reports.md` § 2.4; `execution/runs-of-points.md` § 1.4) --
    it sends no `start` and no `finish` of its own, those are its points'
    report steps', and its N-hour clock counts from the last event the
    run's notification record holds (``watched.launched_in``).  Every
    monitor writes each event it sends into its run's record.

    ``watched`` names the run; its log and its utilisation CSV (with
    ``util``) are its own files, named through `runfiles`.  Every reading is
    the framework's (:class:`WatchedRun`, `run-reports.md` § 2.3).
    ``cores`` is what a run started directly was launched on and ``gpu``
    whether it uses a GPU -- the wrapper's to say (:func:`_basis`,
    :func:`_make_default_sampler`).

    Returns the final :class:`JobStatus`.  ``max_ticks`` bounds the loop
    (tests pass a small value); ``sleep``/``clock`` are injectable for
    deterministic testing.

    ``job_started`` is when the job began -- its header's
    :data:`JOB_STARTED_VAR` -- from which a job sent with a wall counts
    down (`run-reports.md` § 2.1b): for every run in it, a walk's later
    member too.

    **How often it LOOKS and how often it TELLS you are different numbers.**
    It wakes every ``interval`` seconds and writes a ``[STATUS]`` line
    whenever the job advanced -- that is the record, and it stays dense.
    Notifying is separate and rare, set by ``notify``
    (`execution/run-reports.md` § 2).

    Wakes every ``interval`` seconds but is QUIET when nothing changed: a
    ``[STATUS]`` line is written only when the job advanced (SCF iteration,
    geometry move, or TBtrans's loop) or its energy/state
    changed.  **It judges no stall**
    (`run-reports.md` § 2): a step can take hours, and nothing in the output
    tells a slow one from a stuck one.
    """
    log = watched.path(_rf.ROLE_MONITOR_LOG)
    util_path: Optional[Path] = (watched.path(_rf.ROLE_UTIL_CSV) if util
                                 else None)
    start = clock() if start_epoch is None else start_epoch

    st0 = watched.read(start, clock())
    # FIRST line, before [MONITOR] start: the machine is known now, and a
    # run killed with its allocation still says where it died -- writing it
    # in the terminal block (as [UTIL-BASIS]'s kernel peak is) would lose
    # exactly the runs whose machine most needs explaining (`scheduler.md`
    # R12).  One
    # clock() for both lines: they describe the same moment, and the fake
    # clocks tests inject are counted.
    t0 = _iso(clock())
    _append(log, f"[{t0}] {_ML.MACHINE_TAG} {machine_line()}")
    _append(log, f"[{t0}] [MONITOR] start "
                 f"(interval={interval:.0f}s watch_pid={watch_pid}) "
                 f"{st0.as_text()}")
    # The channels AFTER the first two lines: what they say about themselves
    # (a channel not set up here, a malformed file) follows the machine.
    # A RUN THAT SENDS REPORTS reads the card's layout as its channels are
    # chosen (`run-reports.md` § 4.1c), and one that does not read stops
    # this monitor here, said with its reason -- the person's own file,
    # nothing guessed at; a run that sends none never reads it (the user,
    # 2026-11-18).
    try:
        _install_env_notifiers(log, run_identity(watched), notify.channels,
                               notify.report)
    except _cards.LayoutError as exc:
        _append(log, f"[{t0}] [MONITOR] the card's layout is refused -- {exc}")
        raise

    def _said(st: JobStatus, event: str, now: float) -> None:
        # ONE EVENT SENT, and written into the run's notification record --
        # never breaking the monitor over the record.  EVERY MESSAGE
        # RESTARTS THE N-HOUR CLOCK (`run-reports.md` § 2).
        nonlocal last_notify
        _fire(st, event, log, where=watched.run_folder)
        last_notify = now
        try:
            watched.note(event, now)
        except Exception as exc:                       # noqa: BLE001
            _append(log, f"[{_iso(now)}] [NOTIFY] not recorded: {exc}")

    # Policy state (`run-reports.md` § 2).  ``last_notify`` starts at the
    # job's start, so
    # the first periodic message lands one full period in -- not immediately,
    # which would make "every 6 hours" mean "now, then every 6 hours".  A
    # member's counts from the last event sent for the RUN, its record.
    last_notify = start
    warned_before = False
    if member:
        try:
            sent = watched.notified()
            if sent:
                last_notify = max(float(e.get("at") or start) for e in sent)
            # THE WALL WARNED OF ONCE FOR THE RUN
            # (`engines/vibration-siesta-run.md` § 7a): a `wall_near` its
            # record holds is not sent again.
            warned_before = any(e.get("event") == "wall_near" for e in sent)
        except Exception as exc:                       # noqa: BLE001
            _append(log, f"[{t0}] [NOTIFY] the run's record not read: {exc}")
    notify_period_s = max(0.0, notify.every_hours) * 3600.0

    # THE TIME THE JOB HAS LEFT (`run-reports.md` § 2.1b): its wall, from
    # the run's launch record, read on each wake until it is there -- the
    # sender writes it as the scheduler answers, and a job can start first
    # -- counted from the job's start.  Warned of once, when it falls below
    # the longest step the run has taken.
    wall: Optional[float] = None
    wall_settled = False
    step_began = start
    longest_s: Optional[float] = None
    steps_timed = 0
    step_times: List[float] = []
    wall_warned = warned_before

    def _count_down(st: JobStatus, now: float) -> None:
        nonlocal wall, wall_settled
        if not wall_settled:
            wall, wall_settled, why = _wall_of(watched, job_started)
            if why:
                _append(log, f"[{_iso(now)}] [WALL] not counted: {why}")
        _set_wall(st, wall, job_started, now)

    # --- utilization sampling setup (same loop, separate change-gated
    # output file; `run-reports.md` § 2.1).  ``sampler`` is injectable for
    # tests. ---
    # WHAT THE JOB HOLDS, once (§ 2.1a): its cgroup and allocation under a
    # scheduler; started directly, the watched process tree and the cores
    # it was launched on.
    basis = _basis(watch_pid, cores)
    _sample = (sampler if sampler is not None
               else _make_default_sampler(clock, basis, gpu))
    util_accum = UtilAccum()
    util_prev: Optional[UtilSample] = None
    util_ngpu = 0
    util_last_log = start
    if util_path is not None:
        first = _sample()
        util_ngpu = len(first.gpus)
        try:
            Path(util_path).write_text(
                _util_csv_header(util_ngpu) + "\n", encoding="utf-8")
        except OSError:
            util_path = None
        if util_path is not None:
            _append(util_path, _util_csv_row(first, util_ngpu))
            util_accum.add(first)
            util_prev = first
            # WHAT EVERY PERCENTAGE IS A FRACTION OF, stated as it is fixed
            # (§ 2.1a) -- so a run still going says it, and the job's memory
            # limit with it; the closing line restates it with the kernel's
            # peak, which only the end knows, and the last one is read.
            _append(log, f"[{_iso(clock())}] {_ML.UTIL_BASIS_TAG} "
                         f"{measurement_provenance(basis, peak=False)}")

    def _util_tick(now: float, *, force: bool = False,
                   count: bool = True) -> None:
        nonlocal util_prev, util_last_log
        if util_path is None:
            return
        s = _sample()
        if count:
            util_accum.add(s)
        if (force or util_prev is None
                or s.changed_from(util_prev, util_change_frac)
                or now - util_last_log >= util_keepalive_s):
            _append(util_path, _util_csv_row(s, util_ngpu))
            util_prev = s
            util_last_log = now

    _count_down(st0, start)
    # THE START CARD, once its wall is counted (`run-reports.md` § 4.1c): a
    # job sent to a queue states it -- read off its launch record, there
    # unless the job started before the sender wrote it -- and a run here,
    # whose record names no queue, states none.
    if not member:
        _said(st0, "start", start)
    prev = st0
    ticks = 0
    while True:
        sleep(interval)
        ticks += 1
        now = clock()
        # STOPPED IS OVER -- for this process.  The wrapper stops it when the
        # job ends (its EXIT trap), while the watched pid is still alive.
        # Asked BEFORE sampling:
        # a sample taken after the stop is not the run's.
        alive = _pid_alive(watch_pid) and _STOPPED_BY is None
        if alive:
            _util_tick(now)
        st = watched.read(start, now)
        _count_down(st, now)
        # A STEP'S LENGTH, from one step finishing to the next (§ 2.2), and
        # the pace of the run's steps where its index states no other unit
        # of work (`run-reports.md` § 2.8).
        if (st.steps_done is not None
                and st.steps_done > (prev.steps_done or 0)):
            took = now - step_began
            step_times.append(took)
            longest_s = took if longest_s is None else max(longest_s, took)
            step_began, steps_timed = now, st.steps_done
        if st.unit_s is None and step_times:
            st.unit_words = st.step_kind or "step"
            st.units_done = st.steps_done
            st.unit_s = sum(step_times) / len(step_times)

        if not alive:
            # WHY IT STOPPED comes first: the closing record is evidence
            # `run_status` reads -- a forced stop leaves no other word
            # (`run-reports.md` § 2.4) -- and HOW IT ENDED, asked next, is
            # the Results tab's own reading of the run's files.
            _append(log, f"[{_iso(now)}] " + _ML.ended_record(
                f"stopped by {_STOPPED_BY}" if _STOPPED_BY
                else f"watched pid {watch_pid} gone"))
            st = watched.conclude(st)
            _append(log, f"[{_iso(now)}] [STATUS] {st.as_text()}")
            if util_path is not None:
                _append(log, f"[{_iso(now)}] {_ML.UTIL_SUMMARY_TAG} "
                             f"{util_accum.summary()}")
                _append(log, f"[{_iso(now)}] {_ML.UTIL_BASIS_TAG} "
                             f"{measurement_provenance(basis)}")
            if not member:
                _said(st, "finish", now)
            # The series' end, LAST: a GPU sample can take seconds and the
            # wrapper waits for this process only so long, so the closing
            # lines and the `finish` message go out before it.
            _util_tick(now, force=True, count=False)
            return st

        if (_progressed(st, prev) or st.energy != prev.energy
                or st.state != prev.state):
            _append(log, f"[{_iso(now)}] [STATUS] {st.as_text()}")

        # THE ONE WARNING (§ 2.1b): a run of points whose units left need
        # more than the wall leaves at the measured pace (§ 2.8);
        # else the step underway that may not finish before the wall.
        if (not wall_warned and st.wall_left_s is not None
                and st.left_at_pace_s is not None and st.units_left
                and st.wall_left_s < st.left_at_pace_s):
            wall_warned = True
            _append(log, f"[{_iso(now)}] [WALL] "
                         f"{_fields.span_words(max(0.0, st.wall_left_s))} "
                         f"left before the time limit; the {st.units_left} "
                         f"{st.unit_words}s left need about "
                         f"{_fields.span_words(st.left_at_pace_s)} at "
                         f"{_fields.span_words(st.unit_s)} each "
                         f"({st.units_done} done) -- the run may not "
                         f"finish before it")
            _said(st, "wall_near", now)
        elif (not wall_warned and st.wall_left_s is not None
                and st.left_at_pace_s is None
                and longest_s is not None and st.wall_left_s < longest_s):
            wall_warned = True
            steps = ("the one step so far" if steps_timed == 1 else
                     f"the longest of {steps_timed} steps so far")
            _append(log, f"[{_iso(now)}] [WALL] "
                         f"{_fields.span_words(max(0.0, st.wall_left_s))} "
                         f"left; {steps} took "
                         f"{_fields.span_words(longest_s)} -- the step "
                         f"underway may not finish before the time limit")
            _said(st, "wall_near", now)

        # A STEP OF THE ENGINE'S WORK IS DONE -- a geometry step, or the SCF
        # of a run that states no step: the run's plugins
        # (`execution/monitor-plugins.md` § 2), handed what this wake read;
        # a member's are its run's, which no one point's reading speaks for.
        if (st.steps_done is not None
                and st.steps_done > (prev.steps_done or 0)
                or st.steps_done is None and st.scf_converged
                and not prev.scf_converged):
            _plugins_at(watched.run_folder, _plugins.STEP_FINISHED,
                        handed=None if member else asdict(st), now=now)

        # --- the two settable triggers (`run-reports.md` § 2) ------------
        #
        # A STEP FINISHING means its SCF reached its criterion
        # (`run-reports.md` § 2.2): SIESTA begins step N once N are done
        # (`Begin <CG|Broyden|FIRE> opt. move = N`), and a PySCF block is
        # written when its step ends -- the parser counts them
        # (`JobStatus.steps_done`).  Read that way rather than by scanning
        # for a convergence phrase.  ONLY A STEP THAT MOVES THE GEOMETRY is
        # a message, as the reading pass states it (`JobStatus.step_moves`):
        # a force-constant displacement's count and pace are the periodic
        # report's.  A single point states no step, so nothing fires and
        # the finish message is the whole report.
        if (notify.on_scf and st.step_moves and st.steps_done is not None
                and st.steps_done > (prev.steps_done or 0)):
            _said(st, "scf_converged", now)
        elif notify_period_s > 0 and now - last_notify >= notify_period_s:
            # `elif`: a step and a period landing on the same wake is one
            # thing worth saying, not two.  The step is the more informative
            # of them, so it wins and resets the clock.  A MEMBER asks its
            # run's record first: its points' report steps speak too -- a
            # milestone its point's report step sent while this monitor
            # still watched (`run-reports.md` § 2.9) -- and the N hours
            # count from the run's last word.
            if member:
                try:
                    sent = watched.notified()
                    if sent:
                        last_notify = max(last_notify, max(
                            float(e.get("at") or 0.0) for e in sent))
                except Exception as exc:               # noqa: BLE001
                    _append(log, f"[{_iso(now)}] [NOTIFY] the run's record "
                                 f"not read: {exc}")
            if now - last_notify >= notify_period_s:
                _said(st, "periodic", now)

        prev = st
        if max_ticks is not None and ticks >= max_ticks:
            return st


def _plugins_at(run, event: str, point: Optional[str] = None,
                **said) -> None:
    """``event`` raised for the run's plugins (`run_plugins.raise_event`):
    nothing of theirs stops a monitor or a run's script -- what cannot even
    be raised is said in the session log."""
    try:
        _plugins.raise_event(run, event, point, **said)
    except Exception as exc:                            # noqa: BLE001
        say("WARN", f"the run's plugins were not run at {event} -- "
            f"{type(exc).__name__}: {exc}")


def _keeps(run) -> None:
    """THE JOB TAKES THE RUN'S LOCK as it starts (`run_plugins.take`,
    `execution/monitor-plugins.md` § 6); a run prepared without plugins has
    none."""
    try:
        if _plugins.table_of(run) is not None:
            _plugins.take(run)
    except (OSError, ValueError) as exc:
        say("WARN", f"the run's lock was not taken -- {exc}")


def _concluded_main(argv) -> int:
    """``mb_monitor.pyz concluded`` -- A RUN SCRIPT'S LAST CALL, in its
    folder, once its conclusion is written (`running-a-job.md` § 1, row
    22; `execution/monitor-plugins.md` § 2): ``point_ended`` for a point of
    a run of points, and ``ended`` where this script ended the run -- its
    engine was the run's one, or its point's end closed the index.  Always
    0: the script's exit is the engine's."""
    here = Path.cwd().resolve()
    run, rel = _point_of(here)
    if run is None or rel is None:
        _plugins_at(run or here, _plugins.ENDED)
        return 0
    _plugins_at(run, _plugins.POINT_ENDED, rel)
    found = _rp.index_in(run)
    try:
        over = (found is not None
                and _rp.read_index(found).get("finish") is not None)
    except (OSError, ValueError, KeyError) as exc:
        say("WARN", f"the run's index not read -- {exc}")
        return 0
    if over:
        _plugins_at(run, _plugins.ENDED)
    return 0


def measurement_provenance(basis: Optional[_Basis] = None, *,
                           peak: bool = True) -> str:
    """One line naming what every percentage in this run is a fraction OF --
    written as the samples start and again as the monitor closes
    (`run-reports.md` § 2.5); ``peak``: the kernel's peak, which only the
    closing line states (read at the start it is the start's, and would
    outrank the samples' while the run goes on).

    **A percentage whose denominator is invisible is how the Au-BDT-Au sweep
    went wrong**: 48 ranks on a 128-core node capped the node-wide reading at
    37.5%, and 32.2% read as idleness rather than as a job at 86% of its own
    allocation.  With two cgroup generations in play a number that does not
    say where it came from cannot be checked at all, so the rung that
    answered is part of the measurement, not a debug aid.
    """
    b = basis if basis is not None else _basis()
    # A PROCESS TREE IS ITS OWN SOURCE.  One read at the end that met a
    # process exiting -- the wrapper's `sleep`s while it waits for this
    # monitor -- says nothing about what every sample was read from; a PySCF
    # water run closed on "cpu time [unavailable]" (2026-09-26).
    if b.tree is not None:
        cpu_from = "process tree"
    else:
        cpu = b.cpu_ns()
        cpu_from = cpu[1] if cpu else "unavailable"
    mem = b.mem_gb()
    bits = [f"cpu% of {b.cores} core(s) [{b.cores_from}]",
            f"cpu time [{cpu_from}]",
            _ML.BASIS_MEM.format(mem[1] if mem else "unavailable")]
    # The kernel's peak and limit are a CGROUP's: a process tree has neither.
    kernel_peak = _read_mem_peak_gb() if peak and b.tree is None else None
    if kernel_peak is not None:
        bits.append(_ML.BASIS_PEAK.format(f"{kernel_peak:g}"))
    lim = _read_mem_limit_gb() if b.tree is None else None
    bits.append(_ML.BASIS_LIMIT.format(f"{lim:g}") if lim is not None
                else "limit not stated")
    return "; ".join(bits)


#: The shortest interval a CPU rate is taken over.  A process tree's counters
#: tick in 1/``SC_CLK_TCK`` s (10 ms), and the monitor's first sample follows
#: the sampler's baseline by microseconds: one tick over those read as
#: 262144% on a real 2-rank run (2026-09-26).  Shorter than this, a sample
#: states no rate and the baseline waits for the next.
_RATE_MIN_S = 1.0


def _make_default_sampler(clock: Callable[[], float],
                          basis: Optional[_Basis] = None,
                          gpu: bool = False) -> Callable[[], "UtilSample"]:
    """A stateful sampler closure.

    cpu% is ``delta cpu-time / (delta wall-time x cores held)``, so it holds
    the previous cumulative reading and the wall clock that went with it.
    **The denominator is what the job holds** (:func:`_basis`), resolved once
    up front: it cannot change during a run, and re-reading it per tick
    would let a percentage silently change meaning mid-series.

    **GPUs are sampled only for a run that uses one** (``gpu``, the wrapper's
    to say): a CPU run on a GPU node holds no GPU, and what the node's GPUs
    are doing is somebody else's -- sampled, a CPU-only relaxation would
    close on *"GPU starved"*.  Presence is probed
    once (no per-tick ``nvidia-smi -L``).
    """
    b = basis if basis is not None else _basis()
    cores = b.cores
    first = b.cpu_ns()
    state = {"ns": first[0] if first else None, "t": clock()}
    gpu_on = gpu and _gpu_present()

    def _s() -> "UtilSample":
        now = clock()
        cur = b.cpu_ns()
        cpu_pct = None
        d_t = now - state["t"]
        if d_t >= _RATE_MIN_S:
            if cur is not None and state["ns"] is not None:
                d_ns = cur[0] - state["ns"]
                if cores > 0 and d_ns >= 0:
                    cpu_pct = round(100.0 * d_ns / (d_t * 1e9 * cores), 1)
            # THE TWO BASES MOVE TOGETHER: a missed reading leaves both, so
            # the next rate spans two intervals of CPU over two of wall time.
            if cur is not None:
                state["ns"] = cur[0]
                state["t"] = now
        mem = b.mem_gb()
        return UtilSample(epoch=now, cpu_pct=cpu_pct,
                          mem_gb=mem[0] if mem is not None else None,
                          gpus=_sample_gpus() if gpu_on else [])
    return _s


def _iso(epoch: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(epoch))


# --------------------------------------------------------------------- #
#  Default log notifier (the PoC stub)                                  #
# --------------------------------------------------------------------- #


def make_log_notifier(log: Path) -> Notifier:
    """The PoC notifier: records into the monitor log what *would* be
    pushed.  Swap/extend with a real channel via :func:`register_notifier`."""
    def _hook(status: JobStatus, event: str) -> None:
        # Every event a notifier can see.  `start` is here because the log
        # is also the record of what the monitor did; a real destination
        # gets the same set, and it is the POLICY upstream -- not this
        # list -- that decides which of them ever occur.
        _append(Path(log),
                f"[{_iso(time.time())}] "
                + _ML.NOTIFY_STUB.format(event, status.as_text()))
    _hook.__name__ = "log_notifier"
    return _hook


# --------------------------------------------------------------------- #
#  Standalone entry (stdlib only -- runs WITHOUT the molbuilder package) #
# --------------------------------------------------------------------- #
#
# CRITICAL: shipped, this module needs ONLY the stdlib (os/re/signal/time/
# urllib/dataclasses/pathlib/typing) and the framework modules that travel
# with it (`runwrap.members`) -- no molbuilder package, no numpy.
# That is what lets the run script SHIP this file -- as ``mb_monitor.py``
# inside ``mb_monitor.pyz`` -- next to the job and run it with the JOB's own
# python, from the working directory, with no install and no repo on PATH,
# whatever else that env's packages can or cannot import.


#: Why this process was stopped, or None: ``"SIGTERM"`` -- the job ended (the
#: wrapper's EXIT trap, or the scheduler's walltime or cancel).
#: Set by PLAIN ASSIGNMENT in the handler: a handler that took a lock could
#: meet the loop holding it and hang the monitor for good.  Only `main`
#: installs the handler: a library call of `run_monitor` gets no
#: process-wide signal behaviour.
_STOPPED_BY: Optional[str] = None


def _on_stop_signal(_signum, _frame) -> None:
    global _STOPPED_BY
    _STOPPED_BY = "SIGTERM"


def _sleep_until_stopped(seconds: float) -> None:
    """The loop's sleep in `main`: short slices, so a stop is acted on within
    a fifth of a second instead of at the end of the interval."""
    end = time.monotonic() + seconds
    while _STOPPED_BY is None:
        left = end - time.monotonic()
        if left <= 0:
            return
        time.sleep(min(0.2, left))


def main(argv=None, *, prog=None) -> int:
    """The entry of the SHIPPED bundle, ``mb_monitor.pyz``
    (`runfiles.MONITOR_BUNDLE`): argparse for the monitor, and each verb that
    is no monitor -- ``ending``, ``point``, ``notify``, ``deck``,
    ``concluded``, ``plugin`` -- handed to
    its handler (:data:`BUNDLE_VERBS`), all travelling in the same file.

    ONE command line: ``molbuilder monitor`` hands its arguments here, so
    the monitor a person starts from the package is the one the job runs;
    ``prog`` is how its usage names it, the command as that person types
    it (`job-system.md` § 5.3) -- the bundle's file name for the job's.
    Zero third-party deps, so it runs in any python.  Self-lowers priority
    via ``os.nice`` and installs the default log notifier.
    """
    import sys
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] and args[0] in BUNDLE_VERBS:
        return BUNDLE_VERBS[args[0]](args[1:])
    import argparse
    p = argparse.ArgumentParser(
        prog=prog or _rf.MONITOR_BUNDLE,
        description="molbuilder background job-monitor + notifier hooks "
                    "(reads the run through the framework's readers, which travel in this same file).  Its other verbs: " + ", ".join(BUNDLE_VERBS)
                    + ".")
    # WHICH RUN, never a path: every file is named through `runfiles`
    # (`run-reports.md` § 2.3), from the identity the wrapper was rendered for.
    p.add_argument("--label", required=True,
                   help="the run's label -- the stem every file begins with")
    p.add_argument("--stage", required=True,
                   help="the stage token (e.g. 01_coarse)")
    p.add_argument("--dir", default=".", dest="directory",
                   help="the directory the run is in (default: here, where "
                        "the wrapper starts it)")
    p.add_argument("--interval", type=float, default=10.0,
                   help="seconds between wakes (default 10; this is the "
                        "utilization sample rate -- status lines stay "
                        "change-gated, so a fast rate does not spam)")
    p.add_argument("--util", action="store_true", dest="util",
                   help="append change-gated cpu%%/mem/GPU-sm%%/VRAM samples "
                        "to the run's .util.csv")
    # WHAT THE JOB HOLDS, from the wrapper that launched it (§ 2.1a): the
    # cores a run started directly was launched on -- under a scheduler the
    # allocation answers instead -- and whether it uses a GPU at all.
    p.add_argument("--cores", type=int, default=None, dest="cores",
                   help="the cores the run was launched on (ranks x "
                        "threads); the denominator of cpu%% for a run "
                        "started directly")
    p.add_argument("--gpu", action="store_true", dest="gpu",
                   help="the run uses a GPU: sample and judge it")
    p.add_argument("--util-keepalive", type=float, default=300.0,
                   dest="util_keepalive_s",
                   help="even with no >10%% change, write a util row at "
                        "least this often (seconds, default 300) so the "
                        "plotted series has anchor points")
    p.add_argument("--watch-pid", type=int, default=0, dest="watch_pid",
                   help="stop when this PID disappears; 0 = until done")
    p.add_argument("--nice", type=int, default=19, dest="nice_level",
                   help="self-lower OS priority by this much (default 19)")
    # WHEN to tell someone -- the calculation's own policy, carried here from
    # `job-request.json`'s `notify` block by the wrapper.  Neither flag says WHERE:
    # the destination is the user's file on this machine (NOTIFY_FILENAME,
    # `run-reports.md` § 3).
    p.add_argument("--notify-on-scf", action="store_true",
                   dest="notify_on_scf",
                   help="notify when a step finishes (its SCF reached its "
                        "criterion)")
    p.add_argument("--notify-every-hours", type=float, default=0.0,
                   dest="notify_every_hours",
                   help="notify every N hours; 0 = never (default)")
    # WHICH channels -- names only, never an address and never a key.  `*`
    # is every channel this machine has; a job request that names none
    # renders no flag, or `--notify-channels ""`, and both mean none at
    # all (`run-reports.md` 3.0, `_channels_from_flag`).
    p.add_argument("--notify-channels", type=str, default=None,
                   dest="notify_channels",
                   help="comma-separated channel names to report to; "
                        "'*' for every channel; omit it, or pass '', "
                        "for none")
    # WHAT each report carries.  Same two-state shape as the channels above:
    # absent is every field this monitor can determine, `""` is the summary
    # line alone (`job-request.md` § 3.5).  The calculation's own name is always
    # sent and is not one of these.
    p.add_argument("--notify-report", type=str, default=None,
                   dest="notify_report",
                   help="comma-separated report fields ("
                        + ", ".join(_fields.NAMES)
                        + "); omit for all of them, pass '' for none")
    # A MEMBER OF A RUN OF POINTS (`run-reports.md` § 2.4): the run's
    # folder -- found by this folder's record -- holds its launch record and
    # its notification record; the run's start and finish are its points'
    # report steps'.
    p.add_argument("--member", action="store_true", dest="member",
                   help="this run is one point of a run of points: no start "
                        "or finish of its own, its clock the run's -- the "
                        "run found by this folder's record")
    a = p.parse_args(args)
    watched = WatchedRun(names=_rf.RunNames(a.label, a.stage),
                         directory=Path(a.directory),
                         launched_in=(_run_of(Path(a.directory))
                                      if a.member else None))
    if prog is None:
        # THE JOB'S OWN MONITOR: one a person starts only watches.
        _keeps(watched.run_folder)
    signal.signal(signal.SIGTERM, _on_stop_signal)
    try:
        os.nice(max(0, a.nice_level))
    except (OSError, AttributeError):
        pass
    register_notifier(make_log_notifier(watched.path(_rf.ROLE_MONITOR_LOG)))
    try:
        run_monitor(watched, job_started=_job_started(),
                    interval=a.interval, watch_pid=a.watch_pid,
                    sleep=_sleep_until_stopped,
                    util=a.util, cores=a.cores, gpu=a.gpu,
                    util_keepalive_s=a.util_keepalive_s,
                    notify=NotifyPolicy(
                        on_scf=a.notify_on_scf,
                        every_hours=a.notify_every_hours,
                        channels=_channels_from_flag(a.notify_channels),
                        report=_report_from_flag(a.notify_report)),
                    member=a.member)
    except _cards.LayoutError:
        return 1                # said in the monitor's log, where it stops
    return 0


#: THE POLICY'S CHANNELS AND REPORT, in the environment of a run of
#: points' calls (`runwrap._monitor_block` exports them from the monitor's
#: own flags), so the run's own python can send the run's events -- its
#: start, milestones, failed parts and finish -- through
#: :func:`_notify_main` with the policy the job request stated.
NOTIFY_CHANNELS_VAR = "MB_NOTIFY_CHANNELS"
NOTIFY_REPORT_VAR = "MB_NOTIFY_REPORT"


def _deck_main(args) -> int:
    """``deck READER DECK`` -- the deck as its engine reads it, by
    ``READER``, the keyword reader its engine's record names
    (``keyword_reader``, ``module:NAME``, resolved from the bundle as every
    part is, `runpoints.part`): a block read from a file beside it inlined,
    each line the engine parses, no blank or comment line -- the run
    script's record of what the engine will read (`job-contracts.md`
    § 2.6).  1, saying why on stderr, for a deck that does not read."""
    import sys
    if len(args) != 2:
        print(f"usage: {_rf.MONITOR_BUNDLE} {DECK_VERB} READER DECK",
              file=sys.stderr)
        return 2
    reader, deck = args
    try:
        text = _rp.part(reader).read_deck(deck)
    except (OSError, ValueError) as exc:
        print(f"deck: {deck} does not read -- {exc}", file=sys.stderr)
        return 1
    for line in text.splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            print(line)
    return 0


#: A POINT'S TWO REPORT STEPS (`execution/runs-of-points.md` § 3,
#: operations 9 and 10): the verb and its two words, as every point's run
#: script renders them (`runwrap._point_block`) -- and the kind's steps
#: alone, as their scripts render them (`runwrap.render_step_alone`): the
#: run's end (op. 17, and at a picking container's loop's end), a
#: planner's step after the engine, where the walk plans its points again,
#: and the kind's pick before each point of a picking container (§ 1.2).
POINT_VERB, POINT_STARTED, POINT_ENDED = "point", "started", "ended"
POINT_FINISH, POINT_PLANNED, POINT_PICK = "finish", "planned", "pick"

def _point_of(folder: Path) -> "Tuple[Optional[Path], Optional[str]]":
    """THE RUN A POINT'S FOLDER LIES IN, AND WHICH POINT IT IS -- its path
    below the run -- by the folder door (`calcdirs.where`: ``run_folder``,
    ``point``; `execution/runs-of-points.md` § 2.4); ``(None, None)`` for a
    folder below no run."""
    try:
        w = _cd.where(Path(folder).resolve())
    except (OSError, ValueError):
        return None, None
    if w.run_folder is None:
        return None, None
    return Path(w.run_folder).resolve(), w.point


def _run_of(folder: Path) -> Optional[Path]:
    """The run a point's folder lies in (:func:`_point_of`)."""
    return _point_of(folder)[0]


def _program_name(bundle: Optional[str]) -> str:
    """A program as a step's words name it -- its file's name, never the
    folder a script found it in (`runs-of-points.md` § 1.2, *What a
    planned point's folder holds*)."""
    return Path(bundle).name if bundle else "the job bundle"


def _kind_step(bundle: Optional[str], verb: str, *args: str) -> int:
    """ONE OF THE KIND'S OWN STEPS, run in its place (`runs-of-points.md`
    § 1.2): the job's bundle -- where the run script names the job's
    programs, beside the deck or in a planned point's container -- with
    the job's python, this one, isolated as every bundle is
    (:data:`BUNDLE_PYTHON_FLAGS`); its lines in the point's session log;
    its exit."""
    import subprocess
    import sys
    if not bundle or not Path(bundle).is_file():
        where = Path(bundle).resolve().parent if bundle else Path.cwd()
        say("ERROR", f"report step: {_program_name(bundle)} is not in "
            f"{where} -- its {verb} step not run")
        return 1
    return subprocess.run([sys.executable, *BUNDLE_PYTHON_FLAGS, bundle,
                           verb, *args]).returncode


def _point_main(argv) -> int:
    """``mb_monitor.pyz point started|ended|finish|planned|pick --label L
    --stage S --deck D [--exit RC --output OUT] [--bundle B --before V
    --after V --pick V]`` -- ONE OF A POINT'S TWO REPORT STEPS,
    run in the point's folder by its run script, or a kind's step alone,
    run by its script -- the run's end (its finish script: op. 17, or a
    picking container's loop's end, in the container, once), a planner's
    step after the engine (its plan script), or the kind's pick before each
    point of a picking container (its pick script, § 1.2) -- the one
    report path of every run of points (`execution/runs-of-points.md` § 3,
    operations 9, 10 and 17; `run-reports.md`
    § 2.4, § 2.9).  The run is found by the folders' records
    (:func:`_run_of`).

    ``started``, before the engine: the point's start into the run's index
    (`runpoints.stamp_start`); its kind's step before the engine, where it has one (``--before``);
    the run's `start`, sent once whichever point asks first.  Exits with
    that step's code: **its failure is the point's** -- the run script then
    starts no engine.

    ``ended``, after the engine, success or failure: its end, its engine's
    exit and its verdict into the index (`runpoints.stamp_end`, the verdict
    by the status door's own reader, `_run_ending.verdict_of`); its kind's
    step after the engine (``--after``), which reads its point already
    stamped -- its failure after a clean engine the point's, a
    ``step_error`` stamped where the step wrote none; then what the run's
    rule calls for (`runpoints.said`): with no point left to run, the index
    closed and stamped, and the run's `finish` sent with its state; else a round's
    `milestone`, or a `part_failed` once per reason.  Exits with the
    after-step's code after a clean engine, else 0.

    ``finish``, the run's end alone, as ``ended`` ends it with no point
    left to run -- a picking container's loop ended, or a launch again with
    nothing left to pick, run in the container (§ 1.2, rules 6 and 10) by
    its finish script -- then the event ``ended`` raised.  Where the index
    holds a ``finish`` already, the run's end has run: nothing done (rule
    6, once).

    ``pick``, before each point of a picking container: its kind's pick
    (``--pick``) run in the container, naming the point to run next in its
    ``next-point`` file, nothing where none is left -- the pick's end then
    recorded; one that fails records ``pick_ended: failed`` and why
    (`runpoints.pick_failed`) and exits non-zero, which ends the loop
    (§ 1.2, rules 3, 5 and 8).

    ``planned``, where the walk plans a planner's points again (§ 1.2; op.
    11 alone): its kind's step after the engine (``--after``) run alone on
    the point as computed, told its output and a clean exit -- nothing of
    the point stamped again, its failure the point's, a ``step_error``
    stamped; then, where it failed or planned no point left to run, the
    run's end as ``ended`` ends it.  The event ``point_ended`` is raised for
    the planner, and ``ended`` where the run ended.  Run in the planner's
    folder by its plan script.  Exits with the step's code.

    **The report never fails a point**: what it cannot do -- an index that
    does not read, a message not sent -- is said in the point's session
    log."""
    import argparse
    p = argparse.ArgumentParser(prog=f"{_rf.MONITOR_BUNDLE} {POINT_VERB}")
    p.add_argument("verb", choices=(POINT_STARTED, POINT_ENDED,
                                    POINT_FINISH, POINT_PLANNED,
                                    POINT_PICK))
    p.add_argument("--label", required=True)
    p.add_argument("--stage", required=True)
    p.add_argument("--deck", required=True)
    p.add_argument("--exit", type=int, default=None, dest="exit_code",
                   help="the engine's exit (point ended)")
    p.add_argument("--output", default=None,
                   help="the engine's output, its verdict's source "
                        "(point ended)")
    p.add_argument("--bundle", default=None,
                   help="the job's bundle, whose verbs the kind's steps are")
    p.add_argument("--before", default=None)
    p.add_argument("--after", default=None)
    p.add_argument("--pick", default=None)
    a = p.parse_args(argv)
    here = Path.cwd().resolve()
    names = _rf.RunNames(a.label, a.stage)
    run_dir, rel = _point_of(here)
    if run_dir is None:
        say("WARN", f"report step: {here} lies below no run (the "
            f"folders' records) -- the run's index not "
            f"stamped")
    path = _rp.index_path(run_dir, names) if run_dir is not None else None

    def _write(change) -> Optional[Dict[str, Any]]:
        # THE INDEX, read, changed and written whole -- what cannot be is
        # said in the session log, never the point's failure.
        if path is None:
            return None
        try:
            index = _rp.read_index(path)
            change(index)
            _rp.write_index(path, index)
            return index
        except (OSError, ValueError, KeyError) as exc:
            say("WARN", f"report step: the run's index not stamped "
                f"-- {exc}")
            return None
    said_as = (["--label", a.label, "--stage", a.stage, "--dir",
                str(run_dir)] if run_dir is not None else None)

    def _the_run_ends(index, rows, detail) -> None:
        # THE WALK IS OVER: a point it never ran said *not run*, as the
        # status door says it; the run's state by its one rule
        # (`runpoints.run_state`).
        closed = _write(lambda index: _rp.stamp_finish(
            _rp.close(index, rows), _rr.stamp()))
        if closed is not None:
            index, rows = closed, _rp.rows_of(closed, run_dir)
        state, why = _rp.run_state(rows, index)
        words = "; ".join(w for w in (why, detail) if w) or None
        _notify_main(["finish"] + said_as + ["--state", state]
                     + (["--detail", words] if words else []))

    def _own_step(verb: str, *args: str, counts: bool = True) -> int:
        # THE KIND'S OWN STEP ``verb`` -- its before or after step -- by its
        # bundle; where it fails and the failure is the point's
        # (``counts``), said as the step's, in the index
        # (`runs-of-points.md` § 2.3, ``step_error``).
        rc = _kind_step(a.bundle, verb, *args)
        if rc != 0 and counts:
            _write(lambda index: _rp.stamp_step_error(
                index, rel, f"{_program_name(a.bundle)} {verb} exited {rc}"))
        return rc
    if a.verb == POINT_PICK:
        # THE KIND'S PICK, before each point of a picking container
        # (`runs-of-points.md` § 1.2, *The kind's pick*): its step stamps
        # the index and writes the container's next-point.  Its failure is
        # recorded (`pick_ended`), and the exit non-zero ends the loop; the
        # run's end follows it (rules 6, 8).
        rc = _kind_step(a.bundle, a.pick or "", a.deck)
        if rc != 0:
            why = f"{_program_name(a.bundle)} {a.pick} exited {rc}"
            _write(lambda index: _rp.pick_failed(index, why))
            say("ERROR", f"the pick failed -- {why}")
        return rc
    if a.verb == POINT_FINISH:
        # THE RUN'S END ALONE (`runs-of-points.md` § 3, op. 17; § 1.2, rule
        # 6, at a picking container's loop's end) -- ONCE: a run whose end
        # ran at a point's end already says so and does nothing more.
        if said_as is None:
            return 1
        try:
            index = _rp.read_index(path)
            rows = _rp.rows_of(index, run_dir)
        except (OSError, ValueError, KeyError) as exc:
            say("ERROR", f"report step: the run's index not read -- {exc}")
            return 1
        if index.get("finish") is not None:
            say("INFO", "report step: the run's end ran already, at its "
                "last point's end")
            return 0
        # THE LOCK BEFORE THE END: the index closed with none reads as over.
        _keeps(run_dir)
        _the_run_ends(index, rows, None)
        _plugins_at(run_dir, _plugins.ENDED)
        return 0
    if a.verb == POINT_PLANNED:
        # A PLANNER TAKEN OVER, ITS STAGE PLANNING AGAIN: its step after the
        # engine alone, the engine's exit the one its run stamped -- clean,
        # or the call would not have been taken over (`runs-of-points.md`
        # § 3; `engines/vibration-raman.md` § 3).
        if run_dir is not None:
            _keeps(run_dir)
        rc = (_own_step(a.after, a.deck, a.output or "", "--exit", "0")
              if a.after else 0)
        if said_as is None:
            return rc
        try:
            index = _rp.read_index(path)
            rows = _rp.rows_of(index, run_dir)
        except (OSError, ValueError, KeyError) as exc:
            say("WARN", f"report step: the run's index not read -- {exc}")
            return rc
        over = rc != 0 or not _rp.still_to_run(rows)
        if over:
            # IT FAILED, OR PLANNED NOTHING LEFT TO RUN -- a run of no
            # mode: the run's end, as a point's end with none left;
            # the walk runs no step that needs this one.
            _the_run_ends(index, rows, None)
        _plugins_at(run_dir, _plugins.POINT_ENDED, rel)
        if over:
            _plugins_at(run_dir, _plugins.ENDED)
        return rc
    if a.verb == POINT_STARTED:
        if run_dir is not None:
            _keeps(run_dir)
        _write(lambda index: _rp.stamp_start(index, rel, _rr.stamp()))
        # ITS OWN STEP COULD NOT RUN: the step's failure -- the engine never
        # runs, and the run script tells `point ended` this exit.
        rc = _own_step(a.before, a.deck) if a.before else 0
        if said_as is not None:
            _notify_main(["start"] + said_as)
        return rc
    if a.exit_code is None:
        say("WARN", "report step: point ended is told the engine's "
            "exit (--exit)")
        return 0
    verdict = None
    out = here / a.output if a.output else None
    if out is not None and out.is_file():
        try:
            verdict = _ending.verdict_of([_ending.ending_of(out)])
        except Exception as exc:                       # noqa: BLE001
            say("WARN", f"report step: {out.name}'s verdict not read "
                f"-- {exc}")
    _write(lambda index: _rp.stamp_end(index, rel, _rr.stamp(), a.exit_code,
                                       verdict))
    rc = 0
    if a.after:
        say("INFO", f"{FINISH_STARTED} {_program_name(a.bundle)} {a.after} "
            f"{a.deck} "
            f"{a.output or ''}")
        # AFTER A CLEAN ENGINE, the step's failure is the point's; after a
        # failed one, the engine's is, and the step's is logged
        # (`runs-of-points.md` § 3, op. 10).
        rc = _own_step(a.after, a.deck, a.output or "", "--exit",
                       str(a.exit_code), counts=a.exit_code == 0)
    back = rc if a.exit_code == 0 else 0
    if said_as is None:
        return back
    try:
        index = _rp.read_index(path)
        rows = _rp.rows_of(index, run_dir)
    except (OSError, ValueError, KeyError) as exc:
        say("WARN", f"report step: the run's index not read -- {exc}")
        return back
    outcome = None
    if _rp.round_ended(rows, rel):
        # THE ROUND'S OUTCOME; words that cannot be composed are logged,
        # never the reason a run is silent.
        try:
            outcome = _rp.round_outcome(index, rows, rel, run_dir, names)
        except Exception as exc:                       # noqa: BLE001
            say("WARN", f"report step: the round's outcome not put in "
                f"words -- {type(exc).__name__}: {exc}")
    got = _rp.said(rows, rel, outcome)
    if got is None:
        return back
    event, detail, reason = got
    if event == "finish":
        _the_run_ends(index, rows, detail)
    elif event == "milestone":
        _notify_main(["milestone"] + said_as + ["--detail", detail])
    else:
        # SAID ONCE PER REASON (`run-reports.md` § 2.9): the `notify` verb
        # sends no second failure for a reason the run already reported.
        _notify_main(["part_failed"] + said_as + ["--detail", detail,
                                                  "--reason", reason])
    return back


def _notify_main(argv) -> int:
    """``mb_monitor.pyz notify start|milestone|part_failed|finish --label L
    --stage S --dir RUN [--state S --detail D --reason R]`` -- ONE event for
    a run of points, sent by its points' report steps (:func:`_point_main`)
    through the channels and card the monitor uses, with the run's
    identity, and written into the run's notification record
    (`execution/runs-of-points.md` § 4.6; `run-reports.md` § 2.4, § 2.9).
    Every event says the run's count -- the start's, its points before any
    has ended -- and, once a point has started, its clock, read from its one
    index (`runpoints`), which the step sending it has just written.  The channels and
    report fields are the policy's, from the environment the call's run
    script, or the run's finish script, set (:data:`NOTIFY_CHANNELS_VAR`,
    :data:`NOTIFY_REPORT_VAR`; `runwrap.notify_policy_exports`);
    none set up, nothing is sent -- the record holds what was said all the
    same, whether or not a channel took it."""
    import argparse
    p = argparse.ArgumentParser(prog=f"{_rf.MONITOR_BUNDLE} {NOTIFY_VERB}")
    p.add_argument("event",
                   choices=("start", "milestone", "part_failed", "finish"))
    p.add_argument("--label", required=True)
    p.add_argument("--stage", required=True)
    p.add_argument("--dir", default=".", dest="directory",
                   help="the run's folder")
    p.add_argument("--state", default="running",
                   help="the run's state: a finish's by the one rule over "
                        "the run's index; running until then")
    p.add_argument("--detail", default=None)
    p.add_argument("--reason", default=None,
                   help="a failed part's why: a part_failed whose reason "
                        "the run has already reported is not sent again")
    a = p.parse_args(argv)
    # THE RUN'S FOLDER, its log named on the stage's names as any run's.
    watched = WatchedRun(names=_rf.RunNames(a.label, a.stage),
                         directory=Path(a.directory))
    log = watched.path(_rf.ROLE_MONITOR_LOG)
    now = time.time()
    try:
        sent = watched.notified()
    except Exception as exc:                           # noqa: BLE001
        # A RECORD THAT DOES NOT READ silences nothing: the event is sent,
        # and the log says why it may be a second time.
        _append(log, f"[{_iso(now)}] [NOTIFY] the run's record not read: "
                     f"{exc}")
        sent = []
    # THE RUN STARTS ONCE: a start the record already holds is not sent
    # again -- whichever point's `point started` asks
    # (`execution/runs-of-points.md` § 3, op. 9).
    if a.event == "start" and any(e.get("event") == "start" for e in sent):
        return 0
    # A FAILED PART SPEAKS ONCE PER REASON (`run-reports.md` § 2.9): a run
    # whose calls fail alike -- its wall reached, a file missing -- says it
    # once, and the finish counts the calls short of done; never as many
    # messages as calls.
    if a.event == "part_failed" and a.reason is not None and any(
            e.get("event") == "part_failed" and e.get("reason") == a.reason
            for e in sent):
        return 0
    register_notifier(make_log_notifier(log))
    try:
        _install_env_notifiers(
            log, run_identity(watched),
            _channels_from_flag(os.environ.get(NOTIFY_CHANNELS_VAR)),
            _report_from_flag(os.environ.get(NOTIFY_REPORT_VAR)))
    except _cards.LayoutError as exc:
        _append(log, f"[{_iso(now)}] [NOTIFY] the card's layout is refused "
                     f"-- {exc}")
        return 1
    st = JobStatus(state=a.state, detail=a.detail)
    # THE RUN'S WALL, as its monitor counts it (§ 2.1b): a run of points'
    # start card states it too (§ 4.1c).
    job_started = _job_started()
    wall, _answered, _why = _wall_of(watched, job_started)
    _set_wall(st, wall, job_started, now)
    # THE RUN'S COUNT AND CLOCK, from its index (§ 2.4, § 2.8), which
    # the step sending the event has just written -- the start's, its
    # points before any has ended -- and, where its kind
    # picks, what is to come, composed now (`runpoints.rows_and_queue`).
    try:
        idx = _rp.index_of(watched.directory, watched.names)
        if idx is None:
            raise ValueError("the run's folder holds no index of its "
                             "points")
        index = _rp.read_index(idx)
        rows, _queue = _rp.rows_and_queue(index, watched.directory)
        st.run_words = _rp.count(index, rows)
        clock = _run_clock(rows, now)
    except Exception as exc:                       # noqa: BLE001
        # THE MESSAGE GOES OUT WITHOUT THEM: an index that does not
        # read is said in the log, never the reason a run is silent.
        _append(log, f"[{_iso(now)}] [NOTIFY] the run's index not "
                     f"read: {exc}")
        clock = None
    if clock is not None:
        st.elapsed_s = clock
    _fire(st, a.event, log, where=watched.run_folder)
    try:
        watched.note(a.event, now, reason=a.reason)
    except Exception as exc:                           # noqa: BLE001
        _append(log, f"[{_iso(now)}] [NOTIFY] not recorded: {exc}")
    return 0


#: HOW A BUNDLE'S PYTHON IS STARTED beside a job, by the run script
#: (`runwrap`) and by a point's report step for its kind's own steps
#: (:func:`_kind_step`): ISOLATED (``-I``) -- no ``PYTHONPATH``, no user
#: site-packages, no script directory on the path -- so what its members
#: import is the bundle, first on the path, and the job env's packages,
#: never a molbuilder or a module a person's environment puts in front
#: (`execution/architecture.md` § 3.3, *Each bundle starts isolated*).
BUNDLE_PYTHON_FLAGS = ("-I",)

#: THE BUNDLE'S OTHER VERBS BY NAME, beside :data:`POINT_VERB` and the
#: ending's (`_run_ending.ENDING_VERB`): the deck as its engine reads it,
#: which the run script calls (`runwrap`), and a run's events, which a
#: point's report steps send.
DECK_VERB, NOTIFY_VERB = "deck", "notify"
#: ...and a run script's last call, once its conclusion is written.
CONCLUDED_VERB = "concluded"

#: THE BUNDLE'S VERBS THAT ARE NO MONITOR, verb -> its handler, which
#: :func:`main` hands the rest of the command line: a question or a step the
#: run script asks of the framework's readers.  The bundle's entry prints no
#: load pair for them, and a bundle that does not load answers them 2,
#: *cannot read* (`runwrap._MONITOR_MAIN`, which reads the verbs from here).
BUNDLE_VERBS: Dict[str, Callable[[List[str]], int]] = {
    # HOW A RUN ENDED -- the run script's `_mb_ending` (`_run_ending`).
    _ending.ENDING_VERB: _ending.main,
    # A POINT'S REPORT STEPS, every run of points': its start and end into
    # the run's index, its kind's own steps in their place, and the run's
    # events (`execution/runs-of-points.md` § 3, ops 9-10).
    POINT_VERB: _point_main,
    # A RUN OF POINTS REPORTS AS ONE RUN: its start, milestones, failed
    # parts and finish, sent by its points' report steps through this verb
    # (`execution/runs-of-points.md` § 4.6; `run-reports.md` § 2.4, § 2.9).
    NOTIFY_VERB: _notify_main,
    # THE DECK AS ITS ENGINE READS IT, for its run script's record of what
    # the engine will read (`running-a-job.md` § 1, step 16).
    DECK_VERB: _deck_main,
    # A RUN SCRIPT'S LAST CALL, and ONE OF THE RUN'S PLUGINS alone in its
    # process (`execution/monitor-plugins.md` § 2, § 3).
    CONCLUDED_VERB: _concluded_main,
    _plugins.PLUGIN_VERB: _plugins.main,
}


__all__ = [
    "JobStatus",
    "WatchedRun",
    "run_monitor",
    "register_notifier",
    "clear_notifiers",
    "make_webhook_notifier",
    "make_log_notifier",
    "load_channels",
    "channels_shape_problem",
    "channels_for",
    "NotifyPolicy",
    "webhook_request",
    "channel_kind",
    "NOTIFY_FILENAME",
    "default_notify_path",
    "is_route_segment",
    "NOTIFY_TIMEOUT_S",
    "Notifier",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())


#: ITS NAME BESIDE A JOB (`runwrap.bundle_members`): the bundle's entry
#: imports it by this name (`runwrap._MONITOR_MAIN`), apart from any module
#: of the job's own.
TRAVELS_AS = "mb_monitor"

#: WHAT THIS MODULE NEEDS BESIDE IT in a job's bundle -- the modules it
#: imports there by their bare names (`runwrap.bundle_members`).
TRAVELS_WITH = ("molbuilder.parse.engines._run_ending",
                "molbuilder.calcdirs",
                "molbuilder.monitor_log",
                "molbuilder.config_dir",
                "molbuilder.parse.dirs.job",
                "molbuilder.persist",
                "molbuilder.trajectory_log.keys",
                "molbuilder.report_cards",
                "molbuilder.report_fields",
                "molbuilder.runfiles",
                "molbuilder.run_plugins",
                "molbuilder.runpoints",
                "molbuilder.runrecord",
                "molbuilder.runtime_info",
                "molbuilder.parse.instruments.scf_timing_rows",
                "molbuilder.units",
                "molbuilder.wrapper_log")
