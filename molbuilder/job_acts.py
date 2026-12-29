"""The jobs launched from this machine, and each act on one -- ONE ENTRY
EACH, which the terminal's verb (`molbuilder jobs`, `jobs_cli`) and the Jobs
tab's routes (`web/blueprints/jobs.py`) both ask (`execution/job-system.md`
§ 6.0a): a click and a typed line do the same act and leave the same lines.

* :func:`status` -- the list, each job read as `jobs status` reads it: its
  address, whether it is going and in what words, each member's state, a
  queue job's files; an ended job's address removed, once, here.  Beside
  it, :func:`others`, the account's other jobs on this machine's scheduler
  (`scheduler.md` § 6a, *The account's own jobs*).
* :func:`stop`, :func:`forget` -- shown first (:func:`stop_shown`,
  :func:`forget_shown`), done on the answer's *yes*: the question, its
  answer and what was done written in the calculation's ledger.
* :func:`notify`, :func:`log` -- done on one word.
* :func:`cancel` -- a queue job molbuilder did not launch: its line shown
  (:func:`cancel_shown`), then run; no ledger, the job has no calculation.

Each act answers whether it takes a job (:func:`acts`) -- the same check it
refuses by -- and refuses in its verb's words (:class:`ActRefused`).  A
surface collects what an entry said, and prints or serves it.

A surface's entry (`execution/architecture.md` § 2.1, floor 7): the
addresses are `joblist`'s, the queue's answers `scheduler.queue`'s, each
member's state the status door's (`jobset.runstatus.job_members`), a
job's files the run door's (`parse.dirs.job.scheduler_files`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .identity import jobs_as_typed


class ActRefused(Exception):
    """An act refused, in its verb's words.  ``missing``: no job by that id
    is on file -- the route's 404."""

    def __init__(self, words: str, *, missing: bool = False):
        super().__init__(words)
        self.missing = missing


# --------------------------------------------------------------------- #
#  A job, as every act shows it                                          #
# --------------------------------------------------------------------- #

def shown(job, said: str) -> List[str]:
    """The job, as `status`, `stop`, `forget` and `clean` show it: its id,
    how it went and what it is doing, when it went, and its calculation's
    status line."""
    from .jobset.commands import command
    how = (f"queue job {job.job_id}" if job.how == "queue" else
           f"run here on {job.host}, "
           f"{'waited on' if job.waited_on else 'in the background'}, "
           f"pid {job.pid}")
    seq = (f", a sequence of groups "
           f"{', '.join(str(g['number']) for g in job.sequence['groups'])}"
           if job.sequence else "")
    return [f"{job.id}  {how}{seq} -- {said}",
            f"  launched {job.launched_at}; its calculation:",
            f"  {command('status', base=job.calculation)}"]


def _not_reached_said(got) -> str:
    """What a sequence's group not launched yet says, in the status door's
    answer for its job (`runstatus.job_members`): why its record does not
    read, else that it is not launched yet."""
    return got.unread or "not launched yet"


def _member_lines(got) -> List[str]:
    """The status door's answer for a job (`runstatus.job_members`),
    rendered: each member with its state, then a sequence's groups not
    launched yet."""
    return ([f"    {stage}  {run}  {state}"
             for stage, run, state in got.members]
            + [f"    group {g['number']}  {', '.join(g['stages'])}  "
               f"{_not_reached_said(got)}"
               for g in got.not_reached])


def members(job) -> List[str]:
    """The job's members, each with its state, then a sequence's groups not
    launched yet -- the status door's answer (`runstatus.job_members`),
    rendered."""
    from .jobset.runstatus import job_members
    return _member_lines(job_members(job))


def record(job, verb: str, decision: str, **facts) -> None:
    """A decision of ``verb`` about ``job`` in its calculation's ledger -- in
    a described calculation only: a job's address outlives a folder moved
    or deleted."""
    from .calcdirs import described
    from .jobset.ledger import record as ledger
    if described(job.calculation):
        ledger(job.calculation, verb, decision, job=job.id, **facts)


def _not_on_file(job_id: str) -> str:
    """What an act says of a job no address holds."""
    return (f"no job {job_id} is on file -- `{jobs_as_typed('status')}` "
            f"lists them")


def found(job_id: str):
    """The job ``job_id`` names, or the act refused in the job list's words
    (`job-system.md` § 6.0a) -- ``missing`` where none is on file."""
    from .joblist import JobFileError, find
    try:
        job = find(job_id)
    except JobFileError as exc:
        raise ActRefused(str(exc)) from None
    if job is None:
        raise ActRefused(_not_on_file(job_id), missing=True)
    return job


def _run_folder(job, run: str) -> Path:
    """The folder of ``run``, a member's run on ``job``'s address -- a
    point's its run's (`RunRef.run_folder`)."""
    from .runrecord import RunRef
    return RunRef.read(run).run_folder().path(job.calculation)


def _run_folders(job) -> List[Path]:
    """The folders of the runs on ``job``'s address, each once."""
    folders: List[Path] = []
    for member in (job.members or {}).values():
        run = _run_folder(job, member["run"])
        if run not in folders:
            folders.append(run)
    return folders


def _scheduler_files(job) -> List[Tuple[Path, Path]]:
    """A queue job's own output and error files, ``(out, err)`` pairs, each
    once -- where each member's run's launch record says the scheduler
    writes them (`parse.dirs.job.scheduler_files`), a record that does not
    read passed over (its member's line says it); and a sequence of
    groups' where its own launch record says, so a job that ends before its
    first group adds a run is named too (`jobset.sequence.Record.run_said`,
    `job-system.md` § 6.0a)."""
    from .parse.dirs.job import scheduler_files
    from .runrecord import LaunchRecordError, launch_record
    found: list = []
    for run in _run_folders(job):
        try:
            found.append(scheduler_files(run, launch_record(run)))
        except LaunchRecordError:
            continue
    if job.sequence and job.how == "queue":
        from .jobset.sequence import SequenceError, read_record, record_path
        from .runfiles import GroupNames
        base = job.calculation
        try:
            rec = read_record(record_path(
                base, GroupNames(job.sequence["name"])))
            found.append(scheduler_files(base, rec.run_said(
                job_id=job.job_id, run_dir=base, base=base)))
        except SequenceError:
            pass
    pairs: List[Tuple[Path, Path]] = []
    for got in found:
        if got is not None and got not in pairs:
            pairs.append(got)
    return pairs


def asked(said, verb: str, jobs, question: str, refused: str) -> bool:
    """The answer to ``question`` (`jobset.ask.confirm`'s, in its words),
    written in each of ``jobs``' ledgers under ``verb`` -- a no, and nobody
    to ask, too (`job-system.md` § 6.0, step 5); nobody to ask refuses,
    ``refused`` its words."""
    for job in jobs:
        record(job, verb, "question", about=question, answer=said.words)
    if not said.asked:
        raise ActRefused(
            f"not a terminal, so there is nobody to ask -- {refused}")
    return bool(said)


# --------------------------------------------------------------------- #
#  Whether each act takes a job -- the check it refuses by               #
# --------------------------------------------------------------------- #

def _stop_refused(job, going, saying: str) -> Optional[str]:
    """Why `stop` does not take ``job`` -- ``going`` and ``saying`` its
    answer (`joblist.is_going`) -- or ``None``."""
    if going is None:
        return f"{job.id}: {saying} -- nothing was stopped"
    if going is False:
        return f"{job.id} has ended -- `{jobs_as_typed('status')}` says how"
    if job.waited_on:
        return (f"{job.id} is waited on at its terminal: stop it there, with "
                f"Ctrl-C")
    return None


def _forget_refused(job, going, saying: str) -> Optional[str]:
    """Why `forget` does not take ``job`` -- one molbuilder sees going --
    or ``None``."""
    if going:
        return (f"{job.id} is still going ({saying}) -- "
                f"`{jobs_as_typed('stop', job.id)}` stops it, and its address "
                f"goes once it has ended")
    return None


def _notify_refused(job) -> Optional[str]:
    """Why `notify` does not take ``job`` -- no run of it on its address
    yet -- or ``None``."""
    from .runfiles import NOTIFY_OFF_FILE
    if not _run_folders(job):
        return (f"{job.id}: no run of it is on its address yet -- a sequence "
                f"of groups adds each group's runs as it starts them; say it "
                f"again then, or `touch` {NOTIFY_OFF_FILE} in the run's "
                f"folder")
    return None


def _log_refused(job, pairs) -> Optional[str]:
    """Why `log` does not take ``job`` -- a queue job no launch record of
    which names the scheduler's files (``pairs``) -- or ``None``."""
    if job.how == "queue" and not pairs:
        return (f"{job.id}: no launch record of it that reads names the "
                f"scheduler's files -- `{jobs_as_typed('status')}` says each "
                f"of its runs")
    return None


def acts(job, going, saying: str, pairs, *,
         removed: bool = False) -> Dict[str, Dict[str, Any]]:
    """EACH ACT'S ANSWER whether it takes ``job`` -- ``{act: {takes, why}}``
    for `stop`, `notify`, `log` and `forget`, ``why`` the words it refuses
    in (`job-system.md` § 6.0a): what the list serves beside each job.
    ``removed``, its address removed by the read that asks: no act takes
    it, each refusing it as it refuses a job not on file."""
    gone = _not_on_file(job.id) if removed else None
    why = {"stop": gone or _stop_refused(job, going, saying),
           "notify": gone or _notify_refused(job),
           "log": gone or _log_refused(job, pairs),
           "forget": gone or _forget_refused(job, going, saying)}
    return {act: {"takes": words is None, "why": words}
            for act, words in why.items()}


# --------------------------------------------------------------------- #
#  The list                                                              #
# --------------------------------------------------------------------- #

@dataclass
class Read:
    """One job as `jobs status` read it: its address (``job``), or a file
    that does not read (``unreadable``, its words; ``path``); whether it is
    going and that in words; each member's state in the status door's
    words and its messages' switch; a queue job's files; ``ended``, read
    ended by this look -- shown once, its address removed; each act's
    answer; and ``lines``, what the terminal prints for it."""
    lines: List[str]
    job: Any = None
    unreadable: Optional[str] = None
    path: Optional[Path] = None
    going: Optional[bool] = None
    said: str = ""
    members: List[dict] = field(default_factory=list)
    not_reached: List[dict] = field(default_factory=list)
    files: List[Tuple[Path, Path]] = field(default_factory=list)
    ended: bool = False
    acts: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Its wire form, in the Jobs tab's list (`web-api.md` § 4,
        *Jobs*)."""
        if self.job is None:
            return {"unreadable": self.unreadable,
                    "path": str(self.path) if self.path else None,
                    "lines": list(self.lines)}
        return {"id": self.job.id, "address": self.job.to_dict(),
                "going": self.going, "said": self.said,
                "members": list(self.members),
                "not_reached": list(self.not_reached),
                "files": [{"out": str(o), "err": str(e)}
                          for o, e in self.files],
                "ended": self.ended, "acts": dict(self.acts),
                "lines": list(self.lines)}


def _read(job, here) -> Read:
    """One job read: what it is doing (`joblist.is_going`), then its
    members -- an ended job's look writes its runs' ending
    (`running-a-job.md` § 4.2) -- and its files; its address removed once
    it has ended."""
    from .joblist import forget, is_going
    from .jobset.runstatus import job_members
    from .runrecord import notify_off
    going, said = is_going(job, here)
    got = job_members(job)
    lines = shown(job, said) + _member_lines(got)
    pairs = _scheduler_files(job)
    # ITS OWN FILES, named where `status` lists a job, as `jobs log` finds
    # them.
    for out, err in pairs:
        lines += [f"  its files: {out}", f"             {err}"]
    each = []
    for stage, run, state in got.members:
        folder = _run_folder(job, run)
        each.append({"stage": stage, "run": run, "state": state,
                     "notify_off": (notify_off(folder) if folder.is_dir()
                                    else None)})
    # ENDED: said once, its address removed by this read -- so no act
    # takes it.
    ended = going is False
    if ended:
        lines.append("  ended -- said once; its address is removed")
        forget(job)
    return Read(lines=lines, job=job, going=going, said=said, members=each,
                not_reached=[{"number": g["number"],
                              "stages": list(g["stages"]),
                              "said": _not_reached_said(got)}
                             for g in got.not_reached],
                files=pairs, ended=ended,
                acts=acts(job, going, said, pairs, removed=ended))


#: What `jobs status` says when no job is on file.
NONE_ON_FILE = "no job launched from this machine is on file."


@dataclass
class Listed:
    """`jobs status`'s answer: each job as it read it (``jobs``) -- and
    ``said``, what it says when none is on file, else ``None``; ``lines``,
    what the terminal prints."""
    jobs: List[Read]

    @property
    def said(self) -> Optional[str]:
        return None if self.jobs else NONE_ON_FILE

    @property
    def lines(self) -> List[str]:
        if self.said:
            return [self.said]
        return [line for job in self.jobs for line in job.lines]


def status() -> Listed:
    """EVERY JOB LAUNCHED FROM THIS MACHINE, read fresh -- THE ONE ENTRY
    `molbuilder jobs status` prints and the Jobs tab's list serves
    (`job-system.md` § 6.0a): each job's address and what it is doing, the
    scheduler asked once for all (`joblist.listed_now`); a job that has
    ended shown once, its address removed here; a file that does not read,
    said with its path and kept."""
    from .joblist import Asked, JobFileError, every
    here = Asked()
    out: List[Read] = []
    for job in every():
        if isinstance(job, JobFileError):
            out.append(Read(lines=[f"a job's file that does not read: {job}"],
                            unreadable=str(job), path=job.path))
            continue
        out.append(_read(job, here))
    return Listed(out)


# --------------------------------------------------------------------- #
#  The account's other jobs on this machine's scheduler                  #
# --------------------------------------------------------------------- #

def _this_scheduler():
    """This machine's record's scheduler (`record.machine_scope_path`) --
    ``(scheduler, None)``, ``(None, None)`` where it names no queue, or
    ``(None, words)`` where the record is missing or does not read."""
    from .scheduler.record import (known_machines, machine_scope_path,
                                   read_environment)
    env = read_environment(machine_scope_path())
    if env is None:
        # SAID AS THE MACHINES' LIST SAYS IT, with its way on
        # (`record.known_machines`).
        here = next(m for m in known_machines() if m["kind"] == "local")
        return None, f"this machine's record, {here['path']}: {here['summary']}"
    return (env.scheduler if env.kind.queue else None), None


def others() -> Optional[Dict[str, Any]]:
    """THE ACCOUNT'S OTHER JOBS on this machine's scheduler -- ``{header,
    jobs: [{id, line}], said}``, the scheduler's own header and lines, each
    job one of molbuilder's addresses does not hold on this cluster
    (`scheduler.md` § 6a, *The account's own jobs*); ``said`` in words
    where the list cannot be had.  ``None`` on a machine whose record names
    no queue.  Asked once for all (`joblist.the_accounts_jobs`)."""
    from .joblist import queue_jobs_held, the_accounts_jobs
    scheduler, why = _this_scheduler()
    if why is not None:
        return {"header": None, "jobs": [], "said": why}
    if scheduler is None:
        return None
    mine = the_accounts_jobs(scheduler)
    if mine is None:
        return {"header": None, "jobs": [],
                "said": "the scheduler's list of this account's jobs could "
                        "not be read here"}
    held = queue_jobs_held(scheduler)
    return {"header": mine["header"],
            "jobs": [{"id": j["id"], "line": j["line"]}
                     for j in mine["jobs"] if j["id"] not in held],
            "said": None}


# --------------------------------------------------------------------- #
#  Each act                                                              #
# --------------------------------------------------------------------- #

def _stop_parts(job_id: str):
    """The job ``job_id`` names, what it is doing, and what `stop` shows of
    it -- refused where `stop` does not take it."""
    from .joblist import Asked, is_going
    job = found(job_id)
    going, saying = is_going(job, Asked())
    why = _stop_refused(job, going, saying)
    if why is not None:
        raise ActRefused(why)
    return job, ["about to stop:", *shown(job, saying), *members(job)]


def stop_shown(job_id: str) -> List[str]:
    """What `stop` will stop -- the calculation, its members, the pid or
    the job id -- nothing done or written."""
    return _stop_parts(job_id)[1]


def stop(job_id: str, ask: Callable[[str, str, str], Any]) -> List[str]:
    """STOP THE JOB ``job_id`` NAMES -- a run here left in the background,
    SIGTERM to its process group, which reaches the engine; a queue job,
    its scheduler's cancel -- once ``ask``, handed what it will stop, its
    question and what nobody's answer leaves undone, says yes
    (`jobset.ask.Said`: `confirm`'s at a terminal, `page_yes` on a page).  The question and its answer, a no too, and
    the stop are written in the calculation's ledger; returns what the verb
    says."""
    from .joblist import NotGoing, scheduler_of, signal_here
    job, lines = _stop_parts(job_id)
    question = "stop it?"
    said = ask("\n".join(lines), question, "nothing stopped")
    # THE QUESTION AND ITS ANSWER, written down as a launch writes its own.
    if not asked(said, "jobs stop", [job], question,
                 "nothing was stopped.  Pass --yes to stop it without being "
                 "asked."):
        return ["nothing was stopped."]
    try:
        if job.how == "here":
            # CHECKED AGAIN, NOW: the answer took a person's time.
            signal_here(job)
            how = f"SIGTERM to its process group, {job.pid}"
        else:
            from .joblist import asked_anew
            from .scheduler.queue import cancel as cancel_job
            how = cancel_job(scheduler_of(job), job.job_id)
            # ITS STATE CHANGED: the read after it asks anew.
            asked_anew()
    except NotGoing as exc:
        raise ActRefused(
            f"{exc} -- `{jobs_as_typed('status')}` says how") from None
    except (OSError, RuntimeError) as exc:
        raise ActRefused(f"{job.id} was not stopped: {exc}") from None
    record(job, "jobs stop", "stopped", how=how)
    return [f"stopped: {how} -- `{jobs_as_typed('status')}` says how it "
            f"ended"]


def _forget_parts(job_id: str):
    """The job ``job_id`` names and what `forget` shows of it -- refused
    where it is still going.  ITS MEMBERS READ FIRST, as `status` reads
    them: an ended job's look writes its runs' ending (`running-a-job.md`
    § 4.2)."""
    from .joblist import Asked, is_going
    job = found(job_id)
    going, saying = is_going(job, Asked())
    why = _forget_refused(job, going, saying)
    if why is not None:
        raise ActRefused(why)
    return job, ["about to forget:", *shown(job, saying), *members(job),
                 "  its address only -- its runs and the calculation's "
                 "ledger keep its history"]


def forget_shown(job_id: str) -> List[str]:
    """What `forget` will remove, as `stop` shows a job -- nothing done or
    written."""
    return _forget_parts(job_id)[1]


def forget(job_id: str, ask: Callable[[str, str, str], Any]) -> List[str]:
    """REMOVE THE ADDRESS of the job ``job_id`` names, on the person's word
    that it is over, once ``ask``, handed what it will remove, its question
    and what nobody's answer leaves undone, says yes.
    The question, its answer and the removal are written in the
    calculation's ledger; returns what the verb says."""
    from .joblist import forget as forget_address
    job, lines = _forget_parts(job_id)
    question = "forget it?"
    said = ask("\n".join(lines), question, "nothing forgotten")
    if not asked(said, "jobs forget", [job], question,
                 "nothing was forgotten.  Pass --yes to forget it without "
                 "being asked."):
        return ["nothing was forgotten."]
    forget_address(job)
    record(job, "jobs forget", "forgotten")
    return [f"forgotten: {job.id} -- its address is removed"]


def notify(job_id: str, off: bool) -> List[str]:
    """THE JOB'S MESSAGES TO ITS CHANNELS, ``off`` or on again, while it
    runs: the file `notify-off` set or taken away in each of its runs'
    folders (`runrecord.set_notify_off`, `run-reports.md` § 3.0a), each
    said; a run no longer on disk said and passed over.  The ledger records
    it; returns what the verb says."""
    from .runrecord import set_notify_off
    job = found(job_id)
    why = _notify_refused(job)
    if why is not None:
        raise ActRefused(why)
    switch = "off" if off else "on"
    lines = []
    for run in _run_folders(job):
        if not run.is_dir():
            lines.append(f"not on disk, so not switched: {run}")
            continue
        set_notify_off(run, off)
        lines.append(f"{switch}: {run}")
    record(job, "jobs notify", switch)
    return lines


@dataclass(frozen=True)
class Log:
    """A job's files, as `jobs log` shows them: ``said``, the lines before
    them -- a run here's folders, named -- and ``files``, each ``{path,
    written, lines}``, the lines shown under its path: its last lines, or,
    ``written`` false, that it is not written yet (:data:`NOT_WRITTEN`);
    ``lines``, the whole as the verb prints it."""
    said: List[str]
    files: List[Dict[str, Any]]

    @property
    def lines(self) -> List[str]:
        out = list(self.said)
        for f in self.files:
            out += [f"== {f['path']}", *f["lines"]]
        return out


#: How many of each file's last lines `jobs log` shows, unless told.
LOG_LINES = 30

#: What `jobs log` says of a file the scheduler has not written yet.
NOT_WRITTEN = "not written yet -- the job has not started"


def log(job_id: str, *, lines: int = LOG_LINES,
        only: Optional[str] = None) -> Log:
    """THE SCHEDULER'S OUTPUT AND ERROR FILES of the job ``job_id`` names --
    where its runs' launch records, or its sequence's, say the scheduler
    writes them -- each path and its last ``lines``; ``only`` ``"out"`` or
    ``"err"`` the one.  A run here writes none: its output is in its run's
    folder, named.  Writes nothing."""
    from .runrecord import RunRef
    job = found(job_id)
    if job.how == "here":
        return Log(said=[f"{job.id} ran here on {job.host}: it writes no "
                         f"scheduler files -- its output is in its run's "
                         f"folder:"]
                   + ["  " + str(RunRef.read(member["run"]).path(
                       job.calculation))
                      for member in (job.members or {}).values()],
                   files=[])
    pairs = _scheduler_files(job)
    why = _log_refused(job, pairs)
    if why is not None:
        raise ActRefused(why)
    files = []
    for out, err in pairs:
        for path in [f for f, which in ((out, "out"), (err, "err"))
                     if only in (None, which)]:
            if not path.is_file():
                files.append({"path": str(path), "written": False,
                              "lines": [f"  {NOT_WRITTEN}"]})
                continue
            text = path.read_text(errors="replace").splitlines()
            files.append({"path": str(path), "written": True,
                          "lines": text[-lines:] if lines > 0 else []})
    return Log(said=[], files=files)


def _cancel_parts(job_id: str):
    """This machine's scheduler and the line that cancels ``job_id`` --
    refused where the record names no queue, and for a job one of
    molbuilder's addresses holds, naming its Stop."""
    from .joblist import queue_jobs_held
    from .scheduler.queue import cancel_line
    scheduler, why = _this_scheduler()
    if why is not None:
        raise ActRefused(why)
    if scheduler is None:
        raise ActRefused("this machine's record names no queue, so there "
                         "is no queue job to cancel")
    held = queue_jobs_held(scheduler).get(str(job_id))
    if held is not None:
        raise ActRefused(
            f"job {job_id} is molbuilder's, {held.id}: its Stop stops it "
            f"-- `{jobs_as_typed('stop', held.id)}` -- and writes it in "
            f"its calculation's ledger")
    try:
        return scheduler, cancel_line(scheduler, job_id)
    except RuntimeError as exc:
        raise ActRefused(str(exc)) from None


def cancel_shown(job_id: str) -> List[str]:
    """What `cancel` will run -- the line that cancels queue job
    ``job_id``, the kind's cancel, from where this machine's record says it
    is -- nothing run."""
    return [_cancel_parts(job_id)[1]]


def cancel(job_id: str) -> List[str]:
    """CANCEL A QUEUE JOB MOLBUILDER DID NOT LAUNCH (`scheduler.md` § 6a,
    *The account's own jobs*): its kind's cancel run; returns what it
    says, the line run; refused in the scheduler's own words.  Nothing is
    written in a ledger: the job has no calculation, and nothing asks --
    the page's second click is the act."""
    from .joblist import asked_anew
    from .scheduler.queue import cancel as cancel_job
    scheduler, _line = _cancel_parts(job_id)
    try:
        said = [cancel_job(scheduler, job_id)]
    except RuntimeError as exc:
        raise ActRefused(str(exc)) from None
    # ITS STATE CHANGED: the read after it asks anew.
    asked_anew()
    return said


__all__ = ["ActRefused", "LOG_LINES", "Listed", "Log", "Read", "acts",
           "asked", "cancel", "cancel_shown", "forget", "forget_shown",
           "found", "log", "members", "notify", "others", "record",
           "shown", "status", "stop", "stop_shown"]
