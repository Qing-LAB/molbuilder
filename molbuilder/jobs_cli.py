"""`molbuilder jobs` -- the jobs launched from this machine, kept the way a
running server is (`execution/job-system.md` § 6.0a): `status` reads each
job's address and asks, fresh, what it is doing; `log` shows a queue job's
own files; `notify` switches its messages off or on; `stop` stops one; `forget` and `clean` remove addresses on the
person's word that the jobs are over.

A surface (`execution/architecture.md` § 2, floor 7): the addresses are
`joblist`'s, the queue's answers `scheduler.queue`'s -- asked of the
scheduler the job's calculation's record names -- each member's state and
a sequence's groups not reached the status door's
(`jobset.runstatus.job_members`), a job's files the run door's
(`parse.dirs.job.scheduler_files`); a notify, a stop, a forget and a
clean are written in the calculation's ledger.
"""
from __future__ import annotations

import click

from .identity import jobs_as_typed


@click.group("jobs", short_help="the jobs launched from this machine: "
                                "what each is doing, its files, its "
                                "messages; stop, forget or clean them")
def jobs_group() -> None:
    """The jobs launched from this machine -- a run here or a queue job --
    each kept by its address, the way molbuilder's `serve status` keeps a
    server's.

    \b
        molbuilder jobs status          # every job, what each is doing, its files
        molbuilder jobs log ID          # a queue job's output and error files
        molbuilder jobs notify ID off   # its messages to channels off (or on)
        molbuilder jobs stop ID         # stop one -- shown and asked first
        molbuilder jobs forget ID       # remove one's address, on your word
        molbuilder jobs clean BEFORE    # remove every one launched before it

    The ID is the one `jobs status` gives.

    What a job is doing is read fresh each time: its process, or the
    scheduler, and each member's run as `jobset status` reads it.  A job
    that has ended is shown once, how each member ended, and then dropped --
    its runs and the calculation's ledger keep its history.  A job molbuilder
    cannot ask about is never said ended: `forget` or `clean` removes it, on
    your word that it is over; a job still going never.
    """


def _shown(job, said: str) -> list:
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


def _members(job) -> list:
    """The job's members, each with its state, then a sequence's groups not
    launched yet -- the status door's answer (`runstatus.job_members`),
    rendered."""
    from .jobset.runstatus import job_members
    got = job_members(job)
    return ([f"    {stage}  {run}  {state}"
             for stage, run, state in got.members]
            + [f"    group {g['number']}  {', '.join(g['stages'])}  "
               f"{got.unread or 'not launched yet'}"
               for g in got.not_reached])


def _record(job, verb: str, decision: str, **facts) -> None:
    """A decision of ``verb`` about ``job`` in its calculation's ledger -- in
    a described calculation only: a job's address outlives a folder moved
    or deleted."""
    from .jobset.ledger import record
    from .calcdirs import described
    if described(job.calculation):
        record(job.calculation, verb, decision, job=job.id, **facts)


def _found(job_id: str):
    """The job ``job_id`` names, or the verb refused in the job list's words
    (`job-system.md` § 6.0a)."""
    from .joblist import JobFileError, find
    try:
        job = find(job_id)
    except JobFileError as exc:
        raise click.ClickException(str(exc)) from None
    if job is None:
        raise click.ClickException(
            f"no job {job_id} is on file -- `{jobs_as_typed('status')}` lists "
            f"them")
    return job


def _run_folders(job) -> list:
    """The folders of the runs on ``job``'s address, each once -- a point's
    its run's (`RunRef.run_folder`)."""
    from .runrecord import RunRef
    folders = []
    for member in (job.members or {}).values():
        run = RunRef.read(member["run"]).run_folder().path(job.calculation)
        if run not in folders:
            folders.append(run)
    return folders


def _scheduler_files(job) -> list:
    """A queue job's own output and error files, ``(out, err)`` pairs, each
    once -- where each member's run's launch record says the scheduler
    writes them (`parse.dirs.job.scheduler_files`), a record that does not
    read passed over (its member's line says it); and a sequence of
    groups' where its own launch record says, so a job that ends before its
    first group adds a run is named too (`jobset.sequence.Record.run_said`,
    `job-system.md` § 6.0a)."""
    from .parse.dirs.job import scheduler_files
    from .runrecord import LaunchRecordError, launch_record
    found = []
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
    pairs = []
    for got in found:
        if got is not None and got not in pairs:
            pairs.append(got)
    return pairs


def _asked(said, verb: str, jobs, question: str, refused: str) -> bool:
    """The answer to ``question`` (`jobset.ask.confirm`'s, in its words),
    written in each of ``jobs``' ledgers under ``verb`` -- a no, and nobody
    to ask, too (`job-system.md` § 6.0, step 5); nobody to ask refuses,
    ``refused`` its words."""
    for job in jobs:
        _record(job, verb, "question", about=question, answer=said.words)
    if not said.asked:
        raise click.ClickException(
            f"not a terminal, so there is nobody to ask -- {refused}")
    return bool(said)


@jobs_group.command("status", short_help="every job launched from this "
                                         "machine, what each is doing, and "
                                         "a queue job's files")
def cmd_jobs_status() -> None:
    """Every job's address, and what it is doing now -- its process or the
    scheduler, and each member's run as `jobset status` reads it -- with a
    queue job's own output and error files.  A job that has ended is shown
    once, then its file is removed."""
    from .joblist import Asked, JobFileError, every, forget, is_going
    jobs = every()
    here = Asked()
    if not jobs:
        click.echo("no job launched from this machine is on file.")
        return
    for job in jobs:
        if isinstance(job, JobFileError):
            click.echo(f"a job's file that does not read: {job}")
            continue
        going, said = is_going(job, here)
        for line in _shown(job, said):
            click.echo(line)
        for line in _members(job):
            click.echo(line)
        # ITS OWN FILES, named where `status` lists a job, as `jobs log`
        # finds them.
        for out, err in _scheduler_files(job):
            click.echo(f"  its files: {out}")
            click.echo(f"             {err}")
        if going is False:
            click.echo("  ended -- said once; its address is removed")
            forget(job)


@jobs_group.command("stop", short_help="stop one job -- shown and asked "
                                       "first")
@click.argument("job_id")
@click.option("--yes", "-y", is_flag=True,
              help="Stop it without being asked -- the answer given in "
                   "advance.")
def cmd_jobs_stop(job_id: str, yes: bool) -> None:
    """Stop the job JOB_ID names (molbuilder's `jobs status` lists them): a
    run here left in the background -- SIGTERM to its process group, which
    reaches the engine -- or a queue job, its scheduler's cancel.  Shown and asked
    first; the calculation's ledger records the stop."""
    from .jobset.ask import confirm
    from .joblist import (Asked, NotGoing, is_going, scheduler_of,
                          signal_here)
    job = _found(job_id)
    going, saying = is_going(job, Asked())
    if going is None:
        raise click.ClickException(
            f"{job.id}: {saying} -- nothing was stopped")
    if going is False:
        raise click.ClickException(
            f"{job.id} has ended -- `{jobs_as_typed('status')}` says how")
    if job.waited_on:
        raise click.ClickException(
            f"{job.id} is waited on at its terminal: stop it there, with "
            f"Ctrl-C")
    said = confirm("\n".join(
        ["about to stop:", *_shown(job, saying), *_members(job)]),
        auto_yes=yes, question="stop it?", default=False,
        unanswered="nothing stopped")
    # THE QUESTION AND ITS ANSWER, written down as a launch writes its own.
    if not _asked(said, "jobs stop", [job], "stop it?",
                  "nothing was stopped.  Pass --yes to stop it without "
                  "being asked."):
        click.echo("nothing was stopped.")
        return
    try:
        if job.how == "here":
            # CHECKED AGAIN, NOW: the answer took a person's time.
            signal_here(job)
            how = f"SIGTERM to its process group, {job.pid}"
        else:
            from .scheduler.queue import cancel
            how = cancel(scheduler_of(job), job.job_id)
    except NotGoing as exc:
        raise click.ClickException(
            f"{exc} -- `{jobs_as_typed('status')}` says how") from None
    except (OSError, RuntimeError) as exc:
        raise click.ClickException(f"{job.id} was not stopped: {exc}") \
            from None
    _record(job, "jobs stop", "stopped", how=how)
    click.echo(f"stopped: {how} -- `{jobs_as_typed('status')}` says how it "
               f"ended")


@jobs_group.command("log", short_help="a queue job's own output and error "
                                      "files: where they are, and their "
                                      "last lines")
@click.argument("job_id")
@click.option("--lines", "-n", type=int, default=30, show_default=True,
              help="how many of each file's last lines")
@click.option("--out", "only", flag_value="out",
              help="its output file alone")
@click.option("--err", "only", flag_value="err",
              help="its error file alone")
def cmd_jobs_log(job_id: str, lines: int, only) -> None:
    """The scheduler's output and error files of the job JOB_ID names
    (molbuilder's `jobs status` lists them) -- where its runs' launch
    records, or its sequence's, say the scheduler writes them -- each path,
    then its last lines.  A run here writes none: its output is in its
    run's folder, named."""
    from .runrecord import RunRef
    job = _found(job_id)
    if job.how == "here":
        click.echo(f"{job.id} ran here on {job.host}: it writes no scheduler "
                   f"files -- its output is in its run's folder:")
        for member in (job.members or {}).values():
            click.echo("  " + str(RunRef.read(member["run"]).path(
                job.calculation)))
        return
    pairs = _scheduler_files(job)
    if not pairs:
        raise click.ClickException(
            f"{job.id}: no launch record of it that reads names the "
            f"scheduler's files -- `{jobs_as_typed('status')}` says each of "
            f"its runs")
    for out, err in pairs:
        for path in [f for f, which in ((out, "out"), (err, "err"))
                     if only in (None, which)]:
            click.echo(f"== {path}")
            if not path.is_file():
                click.echo("  not written yet -- the job has not started")
                continue
            text = path.read_text(errors="replace").splitlines()
            for line in text[-lines:] if lines > 0 else []:
                click.echo(line)


@jobs_group.command("forget", short_help="remove one job's address, on your "
                                         "word that it is over -- shown and "
                                         "asked first")
@click.argument("job_id")
@click.option("--yes", "-y", is_flag=True,
              help="Remove it without being asked -- the answer given in "
                   "advance.")
def cmd_jobs_forget(job_id: str, yes: bool) -> None:
    """Remove the address of the job JOB_ID names, on your word that it is
    over -- one `jobs status` cannot ask about stays on the list, and every
    command that reads it, until you do.  Shown and asked first; a job
    still going is refused (`jobs stop` stops it).  Its runs and the
    calculation's ledger keep its history; the ledger records the
    removal."""
    from .jobset.ask import confirm
    from .joblist import Asked, forget, is_going
    job = _found(job_id)
    going, saying = is_going(job, Asked())
    if going:
        raise click.ClickException(
            f"{job.id} is still going ({saying}) -- "
            f"`{jobs_as_typed('stop', job.id)}` stops it, and its address "
            f"goes once it has ended")
    # ITS MEMBERS READ FIRST, as `status` reads them: an ended job's look
    # writes its runs' ending (`running-a-job.md` § 4.2).
    said = confirm("\n".join(
        ["about to forget:", *_shown(job, saying), *_members(job),
         "  its address only -- its runs and the calculation's ledger keep "
         "its history"]),
        auto_yes=yes, question="forget it?", default=False,
        unanswered="nothing forgotten")
    if not _asked(said, "jobs forget", [job], "forget it?",
                  "nothing was forgotten.  Pass --yes to forget it without "
                  "being asked."):
        click.echo("nothing was forgotten.")
        return
    forget(job)
    _record(job, "jobs forget", "forgotten")
    click.echo(f"forgotten: {job.id} -- its address is removed")


def _before(text: str):
    """``text`` -- a date or a date and time, this machine's local time --
    as the moment a job's `launched_at` is compared with
    (`runrecord.stamp_time`)."""
    from datetime import datetime
    try:
        return datetime.fromisoformat(text).astimezone()
    except ValueError:
        raise click.BadParameter(
            f"{text!r} is no date -- a date, 2026-11-01, or a date and time, "
            f"2026-11-01T12:00 (this machine's local time)") from None


@jobs_group.command("clean", short_help="remove the address of every job "
                                        "launched before a date that is not "
                                        "still going -- listed and asked "
                                        "first")
@click.argument("before")
@click.option("--yes", "-y", is_flag=True,
              help="Remove them without being asked -- the answer given in "
                   "advance.")
def cmd_jobs_clean(before: str, yes: bool) -> None:
    """Remove the address of every job launched before BEFORE -- a date,
    2026-11-01, or a date and time, 2026-11-01T12:00, this machine's local
    time -- on your word that each is over: each shown as `forget` shows it,
    then asked once.  A job still going is kept and said; a file that does
    not read is kept and said.  Each removal is `forget`'s: its runs and the
    calculation's ledger keep its history."""
    from .jobset.ask import confirm
    from .joblist import Asked, JobFileError, every, forget, is_going
    from .runrecord import stamp, stamp_time
    cutoff = _before(before)
    here = Asked()
    gone, shown = [], []
    for job in every():
        if isinstance(job, JobFileError):
            click.echo(f"kept -- a job's file that does not read: {job}")
            continue
        if not stamp_time(job.launched_at) < cutoff:
            continue
        going, saying = is_going(job, here)
        if going:
            click.echo(f"kept -- {job.id}, launched {job.launched_at}, is "
                       f"still going: {saying}")
            continue
        # ITS MEMBERS READ FIRST, as `status` and `forget` read them: an
        # ended job's look writes its runs' ending (`running-a-job.md`
        # § 4.2).
        gone.append(job)
        shown += [*_shown(job, saying), *_members(job)]
    if not gone:
        click.echo(f"no job launched before {before} to remove.")
        return
    question = f"forget these {len(gone)}?"
    said = confirm("\n".join(
        [f"about to forget {len(gone)} launched before {before} "
         f"({stamp(cutoff)}) -- their addresses only:", *shown]),
        auto_yes=yes, question=question, default=False,
        unanswered="nothing forgotten")
    if not _asked(said, "jobs clean", gone, question,
                  "nothing was forgotten.  Pass --yes to forget them "
                  "without being asked."):
        click.echo("nothing was forgotten.")
        return
    for job in gone:
        forget(job)
        _record(job, "jobs clean", "forgotten", before=stamp(cutoff))
    click.echo(f"forgotten: {len(gone)} -- their addresses are removed")


@jobs_group.command("notify", short_help="one job's messages to its "
                                         "channels, off or on, while it "
                                         "runs")
@click.argument("job_id")
@click.argument("switch", type=click.Choice(["off", "on"]))
def cmd_jobs_notify(job_id: str, switch: str) -> None:
    """Switch the messages the job JOB_ID names sends to its channels OFF,
    or ON again, while it runs -- the file `notify-off` in each of its runs'
    folders, which `touch` sets too (`run-reports.md` § 3.0a).  Its events
    are still recorded with its runs.  The ledger records it."""
    from .runfiles import NOTIFY_OFF_FILE
    from .runrecord import set_notify_off
    job = _found(job_id)
    runs = _run_folders(job)
    if not runs:
        raise click.ClickException(
            f"{job.id}: no run of it is on its address yet -- a sequence of "
            f"groups adds each group's runs as it starts them; say it again "
            f"then, or `touch` {NOTIFY_OFF_FILE} in the run's folder")
    for run in runs:
        if not run.is_dir():
            click.echo(f"not on disk, so not switched: {run}")
            continue
        set_notify_off(run, switch == "off")
        click.echo(f"{switch}: {run}")
    _record(job, "jobs notify", switch)
