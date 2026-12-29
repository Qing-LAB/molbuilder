"""`molbuilder jobs` -- the jobs launched from this machine, kept the way a
running server is (`execution/job-system.md` § 6.0a): `status` reads each
job's address and asks, fresh, what it is doing; `log` shows a queue job's
own files; `notify` switches its messages off or on; `stop` stops one; `forget` and `clean` remove addresses on the
person's word that the jobs are over.

A surface (`execution/architecture.md` § 2, floor 7): the list and each
act but `clean` are one entry each, which the Jobs tab's routes ask too
(`job_acts`, `job-system.md` § 6.0a) -- this module prints what each says,
and asks its questions at the terminal; `clean`, the terminal's alone, asks
the same entry's parts.  A notify, a stop, a forget and a clean are written
in the calculation's ledger.
"""
from __future__ import annotations

import click

from .job_acts import LOG_LINES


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


def _done(entry, *args, **kwargs):
    """Ask an act's entry (`job_acts`) and print what it says -- its
    refusal the verb's, in its words."""
    from .job_acts import ActRefused
    try:
        lines = entry(*args, **kwargs)
    except ActRefused as exc:
        raise click.ClickException(str(exc)) from None
    for line in lines:
        click.echo(line)


def _confirmed(yes: bool):
    """The question an act's entry asks, put at the terminal
    (`jobset.ask.confirm`, *[y/N]*): handed what the act will do, the
    entry's question and what nobody's answer leaves undone -- ``--yes``
    the answer given in advance."""
    from .jobset.ask import confirm
    return lambda text, question, unanswered: confirm(
        text, auto_yes=yes, question=question, default=False,
        unanswered=unanswered)


@jobs_group.command("status", short_help="every job launched from this "
                                         "machine, what each is doing, and "
                                         "a queue job's files")
def cmd_jobs_status() -> None:
    """Every job's address, and what it is doing now -- its process or the
    scheduler, and each member's run as `jobset status` reads it -- with a
    queue job's own output and error files.  A job that has ended is shown
    once, then its file is removed."""
    from .job_acts import status
    for line in status().lines:
        click.echo(line)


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
    from .job_acts import stop
    _done(stop, job_id, _confirmed(yes))


@jobs_group.command("log", short_help="a queue job's own output and error "
                                      "files: where they are, and their "
                                      "last lines")
@click.argument("job_id")
@click.option("--lines", "-n", type=int, default=LOG_LINES, show_default=True,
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
    from .job_acts import ActRefused, log
    try:
        got = log(job_id, lines=lines, only=only)
    except ActRefused as exc:
        raise click.ClickException(str(exc)) from None
    for line in got.lines:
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
    from .job_acts import forget
    _done(forget, job_id, _confirmed(yes))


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
    from .job_acts import ActRefused, asked, members, record, shown
    from .jobset.ask import confirm
    from .joblist import Asked, JobFileError, every, forget, is_going
    from .runrecord import stamp, stamp_time
    cutoff = _before(before)
    here = Asked()
    gone, said_of = [], []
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
        said_of += [*shown(job, saying), *members(job)]
    if not gone:
        click.echo(f"no job launched before {before} to remove.")
        return
    question = f"forget these {len(gone)}?"
    said = confirm("\n".join(
        [f"about to forget {len(gone)} launched before {before} "
         f"({stamp(cutoff)}) -- their addresses only:", *said_of]),
        auto_yes=yes, question=question, default=False,
        unanswered="nothing forgotten")
    try:
        go = asked(said, "jobs clean", gone, question,
                   "nothing was forgotten.  Pass --yes to forget them "
                   "without being asked.")
    except ActRefused as exc:
        raise click.ClickException(str(exc)) from None
    if not go:
        click.echo("nothing was forgotten.")
        return
    for job in gone:
        forget(job)
        record(job, "jobs clean", "forgotten", before=stamp(cutoff))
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
    from .job_acts import notify
    _done(notify, job_id, switch == "off")
