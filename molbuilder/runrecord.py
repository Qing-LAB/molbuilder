"""A run's own records -- what launch wrote into a run folder, and what the
run itself left saying how it ended: ``run.json`` (`project-layout.md`
§ 1.6.3), the conclusion marker, ``.continued-from``, ``.gathered-from``.
Floor 1 (`execution/architecture.md` § 2.1): plain facts read off one
folder, which know no calculation -- so launch, status, the run record and
the directory readers under `parse/` ask them without reaching the layout.
"""
from __future__ import annotations

import contextlib
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Callable, List, Optional, Tuple

# IT TRAVELS BESIDE EVERY JOB (`runwrap.members`): the monitor
# reports how a run ended with `parse.dirs.job.run_status`, whose state is
# built on :func:`ending` -- so this module is imported two ways, from the
# package or from beside the job, as `wrapper_log` is.
try:                                        # inside molbuilder
    from . import runfiles as _rf
    from .paths import attempt_dir, attempt_index, attempts_in, run_folder_of
    from .persist import FileRefused
except ImportError:                         # beside a job, as the monitor's
    import runfiles as _rf
    from paths import (attempt_dir, attempt_index,  # type: ignore[no-redef]
                       attempts_in, run_folder_of)
    from persist import FileRefused  # type: ignore[no-redef]


def _persist():
    """`persist`, the one JSON reader and writer, imported where a record is
    read or written -- from the package, or beside a job, where the
    monitor's `notify` verb writes the run's notification record
    (:func:`note_notified`), so it travels too
    (`runwrap.members`)."""
    try:                                    # inside molbuilder
        from . import persist
    except ImportError:                     # beside a job, as the monitor's
        import persist
    return persist


#: Written by ``launch`` into the attempt, AFTER the launch succeeds
#: (``project-layout.md`` § 1.6).  Its presence is the only honest answer to
#: *has this been launched?* -- a queued job has produced nothing yet, so
#: "no output" and "not started" are indistinguishable from the directory alone.
RUN_LAUNCH_SCHEMA = "molbuilder/run-launch@1"


class LaunchRecordError(ValueError, FileRefused):
    """A run's record of its launch that is there and does not read -- its
    launch record, neither JSON nor a ``molbuilder/run-launch`` record, or
    a run of points' index (`runpoints.read_index`).  Never *launched* or
    *not launched*: what the launch did cannot be told from it, so every
    reader stops and names the file (`execution/architecture.md` § 3.2)."""


@dataclass(frozen=True)
class RunRef:
    """A RUN OF THIS CALCULATION, AS A RECORD NAMES IT -- the one spelling
    `.continued-from`, `.gathered-from` and `run.json`'s ``continued_from``
    hold (`job-system.md` § 5.4): the run's ``folder`` from the
    calculation's (``01_coarse/run-0``; a point's ``04_device/run-0/v0.2``).
    Written and read one way: ``str(ref)``, and :meth:`read`."""
    folder: PurePosixPath

    def __str__(self) -> str:
        return self.folder.as_posix()

    @classmethod
    def at(cls, base, folder) -> "RunRef":
        """The run in ``folder``, named from the calculation's ``base``."""
        return cls(PurePosixPath(Path(folder).relative_to(base).as_posix()))

    @classmethod
    def read(cls, text: str) -> "RunRef":
        """``text`` as a record holds it."""
        return cls(PurePosixPath(text.strip()))

    def path(self, base) -> Path:
        """The folder its files lie in."""
        return Path(base) / self.folder

    def within(self, other: "RunRef") -> bool:
        """It lies inside ``other``'s folder -- a point of that run."""
        return other.folder in self.folder.parents

    @property
    def stage(self) -> str:
        """The stage folder it lies in, by its token (``01_coarse``) -- the
        first part of a run of this calculation as a record names it, read
        off the record alone, so a run since removed is still named."""
        return self.folder.parts[0]

    def run_folder(self) -> "RunRef":
        """The run it lies in -- itself, or for a point of a run of points
        the run folder above it (`paths.run_folder_of`, the one reading of
        which run a point belongs to)."""
        got = run_folder_of(self.folder)
        return self if got is None else RunRef(PurePosixPath(got.as_posix()))


def continued_from_marker(where) -> Path:
    """Where a point of a run of points records the point it starts from, or
    the point of its own last run it is continued from, in its folder
    (`project-layout.md` § 1.6.3): its ``.continued-from``.  A run's is its
    launch record's ``continued_from`` (:func:`read_continued_from`)."""
    return Path(where) / _rf.CONTINUED_FROM_FILE


def write_continued_from(where, source: RunRef, *, plan=None) -> Path:
    """The point a point starts from, or is continued from, written -- a
    hand-over's record beside the point (`materialize.hand_over`,
    `job-system.md` § 5.4): ``source`` as its :func:`continued_from_marker`, in the text
    :meth:`RunRef.read` reads back, through `persist`, or into ``plan``
    (`jobset.planned.Plan`).  The record's one writer."""
    marker = continued_from_marker(where)
    _persist().write_bytes(marker, (str(source) + "\n").encode("utf-8"),
                           plan=plan)
    return marker


def _record_text(path: Path, what: str, empty: str) -> Optional[str]:
    """A run record's text -- ``None`` when it is not there, told without
    opening it (`execution/monitor-plugins.md` § 7); a
    :class:`LaunchRecordError` naming it when it does not read, or holds
    nothing: ``what`` is what cannot be told without it ("what this run
    continues from"), ``empty`` how a record holding nothing is said
    ("names no run")."""
    if not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise LaunchRecordError(
            f"{path} does not read ({exc}) -- {what} cannot be told.") from None
    if not text.strip():
        raise LaunchRecordError(f"{path} {empty} -- {what} cannot be told.")
    return text


def read_continued_from(where) -> Optional[RunRef]:
    """WHAT THE RUN OR POINT IN ``where`` CONTINUED FROM -- ONE RECORD PER
    FACT (`job-system.md` § 5.4): a run's (a ``run-<n>`` folder,
    `paths.attempt_index`) its launch record's ``continued_from``
    (:func:`launch_record`); a point's, the point it starts from or is
    continued from, its :func:`continued_from_marker`.  ``None`` when it
    continued from no run -- it took the calculation's structure, or what
    it gathered (:func:`no_run_said`) -- or is not launched.  A record that is there and does not
    read -- or names no run -- is a :class:`LaunchRecordError` naming it
    (`checkpointing.md` S3: a record that does not read stops what would
    build on it)."""
    if attempt_index(Path(where).name) is not None:
        said = (launch_record(where) or {}).get("continued_from")
        return RunRef.read(said) if said else None
    text = _record_text(continued_from_marker(where),
                        "what this run continues from", "names no run")
    return None if text is None else RunRef.read(text)


def conclude_line(code, note: str = "", *args: str) -> str:
    """The run script's command that writes its conclusion marker
    (``$_concluded``) -- ``rc=<N> at <date>[; <note>]``, the line
    :func:`read_concluded` reads: ``code`` the exit code, a number or a
    shell word (``"$_engine_exit"``); ``note`` what the job adds, its own
    ``%s`` filled by ``args``, shell words.  ONE spelling for every writer
    of the line, beside its one reader."""
    fmt = "rc=%s at %s" + (f"; {note}" if note else "") + "\\n"
    return " ".join(["printf", f'"{fmt}"', str(code), '"$(date)"',
                     *args]) + ' > "$_concluded"'


def read_concluded(text: Optional[str]) -> Optional[dict]:
    """The conclusion marker's first line, ``rc=<N> at <when>[; <note>]`` as
    the wrapper writes it (`runwrap.py`), as ``{"code": N, "at": when,
    "note": note}`` -- ``at`` and ``note`` only when stated -- or ``None``
    when the text is not one.  The note is what the wrapper adds when the
    job had no python of its env (`parse.dirs.job.NO_ENV_PYTHON`), its
    program or `mpirun` was not its env's own (`NOT_IN_ITS_ENV`), when a
    point's own step, before or after its engine, failed or the bundle of
    such steps cannot run (`FINISH_FAILED`, `FINISH_CANNOT_LOAD`), or when its exit
    trap concluded a failure of the script's own (`STOPPED`).  THE one
    reader of that line.
    """
    head = text.splitlines()[0] if text else ""
    m = re.search(r"\brc=(-?\d+)(?:\s+at\s+(.*?))?(?:;\s*(.*?))?\s*$", head)
    if m is None:
        return None
    return {"code": int(m.group(1)),
            **({"at": m.group(2)} if m.group(2) else {}),
            **({"note": m.group(3)} if m.group(3) else {})}


@dataclass(frozen=True)
class Ending:
    """HOW A RUN ENDED (`execution/architecture.md` § 3.2): the line its
    conclusion said -- molbuilder's marker's first line, ``rc=0 at <date>``;
    ``rc=?`` for an empty one -- or ``None`` when it has not ended on its own (still running, or force-stopped: no file
    tells those two apart); and the exit code that line states."""
    line: Optional[str] = None
    code: Optional[int] = None

    @property
    def concluded(self) -> bool:
        """It ended on its own -- an engine error or a step that failed
        before it included, a signal never."""
        return self.line is not None

    @property
    def ok(self) -> bool:
        """It ended on its own with exit code 0 -- one of the facts the
        status door weighs (`parse.dirs.run_status`); a hand-over builds on
        that door's answer, never on this alone (its completeness,
        `parse.dirs.job.COMPLETENESS`)."""
        return self.code == 0


def ending(where, basename: str) -> Ending:
    """THE door for *did this run end on its own, and with what exit code?*
    (`execution/architecture.md` § 3.2; plan W38 F3) -- asked by status,
    whose state is built on it and every hand-over builds on (its
    completeness, `parse.dirs.job.COMPLETENESS`), by launch's re-launch
    question and the transport citation.

    ``where`` is the run's folder; ``basename`` its stem, ``<label>_<token>``.

    **Molbuilder's own marker first** -- ``<basename>.concluded``, the
    wrapper's last act on its main line, or its exit trap's when the script
    fails on its own first: an engine error, or a step that failed before
    it, concludes; a signal never does; it carries the exit code.  A run
    folder holds one start (`project-layout.md` § 1.6.1), so it holds at
    most one.

    **Nothing else**: a run molbuilder's wrapper did not run is not a run of
    ours, so it never ended on its own here -- the engine's own end mark
    (SIESTA's ``0_NORMAL_EXIT``) says the ENGINE ended, while the job -- a
    step after it, the wrapper's own end -- may not have.
    """
    label, stage = _rf.split_stem(basename)
    marks = _rf.find(Path(where), label, role=_rf.ROLE_CONCLUDED, stage=stage)
    if marks:
        mark = marks[0][0]
        try:
            text = mark.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            # A MARKER THAT IS THERE AND DOES NOT READ: the run concluded --
            # the wrapper wrote it -- with an exit code no one can tell, as
            # an empty one; said, never read as a run still going.
            return Ending(f"rc=? ({mark.name} does not read: {exc})")
        line = (text.splitlines() or [""])[0].strip() or "rc=?"
        said = read_concluded(line)
        return Ending(line, None if said is None else said["code"])
    return Ending()


def launch_record_path(where) -> Path:
    """Where the run in ``where`` records its launch (`project-layout.md`
    § 1.6.3): the run's folder's ``run.json`` -- an attempt's, a trial's."""
    return Path(where) / _rf.LAUNCH_RECORD_FILE


#: The run's notification record's schema (`runfiles.NOTIFIED_RECORD_FILE`).
NOTIFIED_SCHEMA = "molbuilder/run-notified@1"

#: EVERY KEY A LAUNCH RECORD STATES (:func:`write_launch`,
#: :func:`record_ended`) and a notification record (:func:`note_notified`)
#: -- what their readers check a file against, with the writer's key
#: (`persist.WRITTEN_BY`): a key neither knows, a later molbuilder's, said
#: reading and refused acting (`job-contracts.md` § 6.1b).
_LAUNCH_KEYS = ("schema", "mode", "command", "job_id", "launched_at",
                "continued_from", "placed_on", "scheduler", "sequence",
                "ended")
_NOTIFIED_KEYS = ("schema", "sent")


def _launch_family():
    """WHAT THE LAUNCH RECORD'S READER DECLARES OF ITS FILE
    (`job-contracts.md` § 6.1b): one version, and the key a run launched
    before 2.54.0 states, when a run could start more than once."""
    p = _persist()
    return p.Family.of(
        RUN_LAUNCH_SCHEMA, written_by_key=p.WRITTEN_BY,
        retired={"retry_of": "the start it tried again, retired at 2.54.0, "
                             "when a retry stopped writing a record of its "
                             "own; a run is one start since 2.60.0"})


def _notified_family():
    """WHAT THE NOTIFICATION RECORD'S READER DECLARES OF ITS FILE
    (`job-contracts.md` § 6.1b): one version, its writer stated where a
    molbuilder wrote it (beside a job, none)."""
    p = _persist()
    return p.Family.of(NOTIFIED_SCHEMA, written_by_key=p.WRITTEN_BY)


def stamp(moment: Optional[datetime] = None) -> str:
    """THE CLOCK every record of a run is stamped with -- UTC, to the
    second, ``Z``: the launch record's `launched_at`, the ending's
    `asked_at`, a run of points' index (each point's start and end, the
    finish's; `runpoints`), a SIESTA vibration's result (`timestamp`,
    `spectra.vibrational_analysis`), its displacement sweep's and its
    Raman across the stages' (`generated_at`).  One spelling, so two records of
    one run compare -- and the job's own address (`joblist`) and a sequence
    of groups' record (`jobset.sequence`), which a run's is compared with
    (:func:`stamp_time`); a structure sidecar's `created_at` and a parse
    log's lines are stamped by it too.  ``moment``, an aware time, is
    spelled so in place of now -- a cutoff a person typed (`jobs clean`)."""
    return (moment or datetime.now(timezone.utc)).astimezone(
        timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def stamp_time(text) -> Optional[datetime]:
    """A stamp READ BACK -- :func:`stamp`'s spelling, or a record written
    with its offset (``+00:00``) -- as a time two records compare by;
    ``None`` for text that is no time."""
    try:
        return datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None


def notified_path(where) -> Path:
    """Where the run in ``where`` keeps its notification record: beside its
    launch record (`runfiles.NOTIFIED_RECORD_FILE`)."""
    return Path(where) / _rf.NOTIFIED_RECORD_FILE


def notify_off_path(where) -> Path:
    """Where the run in ``where`` keeps its messages switched off: beside
    its notification record (`runfiles.NOTIFY_OFF_FILE`, `run-reports.md`
    § 3.0a)."""
    return Path(where) / _rf.NOTIFY_OFF_FILE


def notify_off(where) -> bool:
    """Whether the run in ``where`` has its messages switched off -- the
    file there, whatever it holds."""
    return notify_off_path(where).exists()


def set_notify_off(where, off: bool) -> Path:
    """The run in ``where``'s messages switched off (the file written
    empty) or on again (the file taken away)."""
    p = notify_off_path(where)
    if off:
        p.touch()
    else:
        p.unlink(missing_ok=True)
    return p


def read_notified(where) -> List[dict]:
    """Every event sent for the run, in order -- ``[{event, at}]``, ``at``
    the epoch second, a failed part's ``reason`` beside it -- or ``[]``
    while none was (`run-reports.md` § 2.5).
    A record that does not read is :class:`LaunchRecordError`, naming it."""
    p = notified_path(where)
    if not p.is_file():
        return []
    return read_notified_file(p)


def read_notified_file(path) -> List[dict]:
    """The notification record at ``path``, read -- the one reader
    (:func:`read_notified` by the run's folder, the registry's parser by
    the file; `run-reports.md` § 2.5); refused as :class:`LaunchRecordError`
    when it does not read as one."""
    p = Path(path)
    persist = _persist()
    try:
        body = persist.read_record(
            p, _notified_family(),
            known=(*_NOTIFIED_KEYS, persist.WRITTEN_BY), needed=())
    except persist.ActingRefused:
        raise
    except (OSError, ValueError) as e:
        # THE FILE NAMED ONCE (`persist.named_once`).
        raise LaunchRecordError(
            f"{persist.named_once(persist.file_label(p), e).rstrip('.')} "
            f"-- it does not read as the run's notification record: what "
            f"the run has said cannot be told from it.") from e
    return [dict(e) for e in body.get("sent") or []]


@contextlib.contextmanager
def turn(folder):
    """ONE WRITER AT A TIME among the programs of one job that add to a file
    in ``folder`` -- a run's notification record and its summary
    (`execution/monitor-plugins.md` § 6) -- by a lock on the folder itself,
    which leaves no file.  They run on one node, which is all it must cover;
    a filesystem that refuses locks gives the turn unlocked."""
    import fcntl
    import os
    fd = os.open(str(folder), os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
        except OSError:
            pass
        yield
    finally:
        os.close(fd)


def note_notified(where, event: str, at: float,
                  reason: Optional[str] = None) -> Path:
    """``event`` sent for the run at ``at`` (the epoch second), appended to
    its notification record -- with ``reason``, a failed part's why, which
    the run does not report twice (`run-reports.md` § 2.9) -- written whole
    through `persist`, so it is whole or absent
    (`execution/architecture.md` § 2.1).  THE RECORD HAS TWO WRITERS -- a
    point's member monitor and its report step's `notify` verb, which can
    speak at the same moment -- so the read and the write are one turn
    (:func:`turn`): an event appended by the one is never lost to the
    other."""
    p = notified_path(where)
    with turn(p.parent):
        sent = read_notified(where)
        entry = {"event": str(event), "at": float(at)}
        if reason is not None:
            entry["reason"] = str(reason)
        sent.append(entry)
        _persist().write_json(p, {"schema": NOTIFIED_SCHEMA,
                                  **_persist().written_by(), "sent": sent})
    return p


def run_output(where, names: "_rf.RunNames", engine: str
               ) -> Optional[Path]:
    """THE OUTPUT OF THE RUN in ``where`` -- ``engine``'s stdout role
    (`runfiles.stdout_roles`) -- or ``None`` where it printed none.  Asked
    beside a job as well as here, where the run door is not: by the steps
    of a run of points (a vibration call's coordinates and facts, a
    transport round's NEGF count) and a charged deck's Makov-Payne script,
    each naming its engine -- and a force-constant call's runs
    (`spectra.siesta_vibration.call_parts`), beside a job and here alike.
    Inside molbuilder a run's output is otherwise the run door's
    (`runs.Run.stdout`)."""
    for role in _rf.stdout_roles(engine):
        out = Path(where) / names.name(role)
        if out.is_file():
            return out
    return None


def write_launch(where: Path, *, mode: str, command: List[str],
                 job_id: Optional[str] = None,
                 continued_from: Optional[RunRef] = None,
                 launched_at: Optional[str] = None,
                 placed_on: Optional[dict] = None,
                 scheduler: Optional[dict] = None,
                 sequence: Optional[str] = None) -> Path:
    """Record the launch of the run in ``where``
    (:func:`launch_record_path`) — ``molbuilder/run-launch@1`` -- through
    `persist`, so it is whole or absent, never half a file
    (`execution/architecture.md` § 2.1: a run's own records are read and
    written through `persist`).

    Written **after** the send succeeds: a refused or failed send records
    nothing, the run stays opened and unlaunched, emptied by whatever fills
    it next (`project-layout.md` § 1.6.3). ``continued_from`` is the run's provenance — *this geometry came
    from ``01_coarse/run-0``* — which is worth recording whether or not
    anything reads it back.

    ``placed_on`` is WHERE IT WAS SENT: the domain name, its partition and
    qos (`scheduler.md` R12 -- the queue half; what it LANDED ON is the
    monitor's ``[MACHINE]`` line, written on the node) -- and the wall and
    memory it was sent with: prep's, the wall the launch's ``--time`` when
    it restates it (`job-system.md` § 6.0).

    ``null`` for a run here, which no queue placed -- written, never left
    out: a reader tells "no queue" from "not recorded" by the key.

    ``scheduler`` is the scheduler the job was sent to and where it writes
    the job's error file, from the run's own folder -- ``{kind, stderr}``,
    ``stderr`` null where the job's id was not read -- the file the run
    door reads for how the scheduler ended the job (`scheduler.md` R16);
    ``null`` for a run here.

    ``sequence`` is the name of the sequence of groups whose job sent the
    run (`job-system.md` § 6.0, *A sequence of groups*) -- its other keys
    then the job's, as the sequence's launch record states them; ``null``
    for a run its launch sent itself.
    """
    p = launch_record_path(where)
    body = {
        "schema": RUN_LAUNCH_SCHEMA,
        **_persist().written_by(),
        "mode": mode,
        "command": list(command),
        "job_id": job_id,
        "launched_at": launched_at or stamp(),
    }
    # EVERY KEY, EVERY TIME, its null stated (`checkpointing.md` S3,
    # `job-contracts.md` § 6.1): ``continued_from`` null -- it started from
    # the structure; ``placed_on`` null -- a run here, which no queue
    # placed; ``scheduler`` null -- a run here, sent to no scheduler.
    body["continued_from"] = (str(continued_from) if continued_from
                              else None)
    body["placed_on"] = dict(placed_on) if placed_on else None
    body["scheduler"] = dict(scheduler) if scheduler else None
    body["sequence"] = sequence
    # ``ended`` null -- nothing has found the job gone with no marker
    # written (its scheduler's answer, a run here's process); :func:
    # `record_ended` fills it, once.
    body["ended"] = None
    return _persist().write_json(p, body)


def record_ended(where, *, asked_on: str, said: str) -> Path:
    """THE ANSWER ABOUT ITS JOB, WRITTEN ONCE (`running-a-job.md` § 4.2,
    *Asked once, written once*; `project-layout.md` § 1.6.3): the launch
    record of the run in ``where`` gets
    ``ended = {asked_on, asked_at, listed: False, said}`` -- a sent job's
    scheduler's answer, ``asked_on`` its cluster and ``said`` its own words
    for a job it lists ended, empty for one it has forgotten
    (`scheduler.queue.listed`); a run here's process gone, ``asked_on`` its
    machine and ``said`` empty.  Written through `persist`, whole, and
    once: a record that holds its answer keeps it.  A run with no record
    cannot be concluded and is refused."""
    body = launch_record(where)
    if body is None:
        raise LaunchRecordError(
            f"{launch_record_path(where)} is not there: a run with no launch "
            f"record cannot be concluded by the answer about its job.")
    if body.get("ended") is not None:
        return launch_record_path(where)
    body["ended"] = {
        "asked_on": asked_on,
        "asked_at": stamp(),
        "listed": False,
        "said": said or "",
    }
    return _persist().write_json(launch_record_path(where), body)


def write_launch_relaid(where, record: dict, *, continued_from,
                        plan) -> Path:
    """A RE-LAID COPY'S LAUNCH RECORD (`engines/transport-reuse.md` § 6, *A
    group copied in*): ``record``, the launch record of the finished run it is
    a copy of, as it lies but its ``continued_from`` -- the run that run
    continued from, where this calculation keeps it, or ``None`` where it keeps
    none (one record per fact, `job-system.md` § 5.4) -- into ``plan``, the
    copy's last act."""
    return _persist().write_json(
        launch_record_path(where),
        {**record, "continued_from": continued_from}, plan=plan)


def launch_record(where) -> Optional[dict]:
    """THE door for *was this run launched?* (`execution/architecture.md`
    § 3.2; plan W38 F2) -- the launch record of the run in ``where``, or
    ``None`` when there is none: asked by status, the Run panel, prep (an
    unlaunched attempt is reused), every launch gate and the transport
    citation.  A run's folder -- an attempt, a trial's -- has one record.

    `project-layout.md` § 1.6: *"Has this been launched? has no honest answer
    from the directory alone"*, so this file is the answer -- and **one that
    does not read** is :class:`LaunchRecordError`, naming the file, never
    an answer.
    """
    if where is None:
        return None
    p = launch_record_path(where)
    if not p.is_file():
        return None
    persist = _persist()
    try:
        # A KEY NO RELEASE WROTE HERE -- a later molbuilder's: said
        # reading, refused acting (`persist.check_keys`).
        return persist.read_record(
            p, _launch_family(), known=(*_LAUNCH_KEYS, persist.WRITTEN_BY),
            needed=())
    except persist.ActingRefused:
        raise
    except (OSError, ValueError) as e:
        # THE FILE NAMED ONCE (`persist.named_once`).
        raise LaunchRecordError(
            f"{persist.named_once(persist.file_label(p), e).rstrip('.')} "
            f"-- it does not read as a launch record: whether this run was "
            f"launched cannot be told from it.  It is written once, at "
            f"launch, and the decision ledger's `launched` line holds what it "
            f"said.") from e


def sent_wall_s(record: Optional[dict]) -> Optional[int]:
    """The wall a launch record says its job was sent with, in seconds --
    ``placed_on.time``, in the record dialect (`scheduler.quantities.
    slurm_time` wrote it), read by that dialect's one reader,
    `scheduler.quantities.parse_walltime`, which travels beside the job with
    this module (`runwrap.members`) -- or ``None`` where it
    states none: a run here, which no queue placed.  A wall that is there
    and does not read is a :class:`LaunchRecordError`, never read as no
    wall."""
    try:                                    # inside molbuilder
        from .scheduler.quantities import parse_walltime
    except ImportError:                     # beside a job, as the monitor's
        from quantities import parse_walltime
    placed = (record or {}).get("placed_on") or {}
    wall = placed.get("time")
    if wall in (None, ""):
        return None
    try:
        return parse_walltime(wall)
    except ValueError:
        raise LaunchRecordError(
            f"the launch record's time limit, {wall!r}, is no time limit -- "
            f"D-HH:MM:SS is the spelling its writer uses -- so the time the "
            f"job has left cannot be counted from it.") from None


# What a run took from which upstream run, one ``<file> <- <run>`` line
# each -- a run's own file, or a point's: written by launch's one
# hand-over (`materialize.hand_over`, :func:`write_gathered_from`) and read
# by status, the transport record and the run record's provenance
# (:func:`read_gathered_from`, `model/parse.md` § 5d.4).


def gathered_from_path(where) -> Path:
    """Where the run in ``where`` records what it gathered
    (`project-layout.md` § 1.6.3): its ``.gathered-from``."""
    return Path(where) / _rf.GATHERED_FROM_FILE


def write_gathered_from(attempt_dir, gathered: "List[Tuple[RunRef, str]]",
                        *, plan=None) -> None:
    """THE ONE WRITER of what a run gathered -- a hand-over's record beside
    the run (`materialize.hand_over`): ``gathered``, ``[(the run it came
    from, filename), ...]`` in the order taken, as the run's
    ``.gathered-from``, through `persist`, or into ``plan``
    (`jobset.planned.Plan`)."""
    data = "".join(f"{fn} <- {src}\n" for src, fn in gathered).encode("utf-8")
    _persist().write_bytes(gathered_from_path(attempt_dir), data, plan=plan)


def read_gathered_from(attempt_dir) -> "List[Tuple[RunRef, str]]":
    """``[(the run it came from, filename), ...]`` -- what this run was
    gathered from, in the order it was taken, as :func:`write_gathered_from`
    wrote it; ``[]`` when it gathered nothing.  A record that is there and
    does not read -- a line not ``<file> <- <run>``, or no line -- is a
    :class:`LaunchRecordError` naming it, as every run record's reader
    says one."""
    p = gathered_from_path(attempt_dir)
    text = _record_text(p, "what this run gathered", "names nothing gathered")
    if text is None:
        return []
    out = []
    for n, line in enumerate(text.splitlines(), start=1):
        name, sep, src = line.partition(" <- ")
        if not (sep and name.strip() and src.strip()):
            raise LaunchRecordError(
                f"{p}: line {n}, {line!r}, does not read as '<file> <- "
                f"<run>' -- what this run gathered cannot be told.")
        out.append((RunRef.read(src), name.strip()))
    return out


# HOW A CONTINUATION IS SAID (`job-system.md` § 5.4, *How a continuation is
# said*): one composer for each sentence, on this floor so every reader --
# `status`, the Run panel's record, the transport record, the steps data
# file -- says it in the same words.

#: A POINT TAKEN OVER, the one word -- a count's (`runpoints.tally`) and a
#: point's relation alike (`job-system.md` § 5.4, *the count*).
TAKEN_OVER = "taken over"

#: What a point came from, each relation its one word.
TAKEN_OVER_FROM, CONTINUED_FROM, STARTED_FROM = (
    f"{TAKEN_OVER} from", "continued from", "started from")

#: WHAT A RUN WILL CONTINUE FROM, before it is open -- *continued from* once
#: it is (`job-system.md` § 5.4).
CONTINUES_FROM = "continues from"

#: A RUN COPIED IN, the one word: what prep copied a run of the finished
#: calculation in as (`engines/transport-reuse.md`) -- said of a run, never of
#: a point (`job-system.md` § 5.4).
COPIED_IN_FROM = "copied in from"


def copied_in_said(source: str) -> str:
    """A RUN COPIED IN, said -- the finished calculation's run it is a copy
    of, tree-relative: *copied in from P/transport/O/04_device/run-0*."""
    return f"{COPIED_IN_FROM} {source}"


def no_run_said(gathered: bool) -> str:
    """A RUN THAT CONTINUES FROM NO RUN, said: what it starts from -- what it
    gathered (a transport rung), else the calculation's structure (a first
    stage, a stage set ``restart: clean``, ``--cold``, a launch again whose
    kind does not resume)."""
    return "no run -- " + ("what it gathered" if gathered
                           else "the calculation's structure")


def own_start_said(gathered: bool) -> str:
    """A POINT WITH NO START OF ITS OWN, said -- it began from what its run
    gathered (a transport rung's), else from what prep wrote
    (`runs-of-points.md` § 1.2; `job-system.md` § 5.4)."""
    return "from what it gathered" if gathered else "from what prep wrote"


def point_source(point, started: Optional[RunRef],
                 taken: Optional[str]) -> Optional[Tuple[str, str]]:
    """WHERE A POINT OF A RUN OF POINTS CAME FROM -- ``(relation, where)``
    or ``None``: ``taken`` (its run index's ``taken_from``), *taken over
    from* that point; else ``started`` (its `.continued-from`), *started
    from* a point of its own run -- ``point``, its :class:`RunRef` -- or
    *continued from* its own last run's point (relaunch *continue*).  Never
    *started from* a point taken over (`job-system.md` § 5.4)."""
    if taken:
        return TAKEN_OVER_FROM, str(taken)
    if started is None:
        return None
    own = point.run_folder()
    return ((STARTED_FROM if started.within(own) else CONTINUED_FROM),
            str(started))


def took_over_said(points, source=None, *,
                   would: Optional[bool] = None) -> str:
    """THE CALLS OR POINTS A LAUNCH TAKES OVER, said -- ``points`` in their
    words, ``source`` the run they come from where the sentence names it:
    *would take over the relaxation, the force constants* before the launch
    (``would``) -- the calls' words, or a phase's in prep's size line -- *took over*
    once sent (``would=False``), *takes over* in the plan's own words
    (``None``: what a walk says it does).  Never *copied* of a call or a
    point (`job-system.md` § 5.4)."""
    verb = ("takes over" if would is None
            else "would take over" if would else "took over")
    return (f"{verb} {', '.join(points)}"
            + (f" from {source}" if source is not None else ""))


def gathered_said(filename: str, source) -> str:
    """AN INPUT A RUNG GATHERED, said -- the file and the run it came from,
    one spelling: ``T.DM from 01_seed/run-0``."""
    return f"{filename} from {source}"


def carried_gather(base, source) -> "List[Tuple[RunRef, str]]":
    """WHAT A RUN CARRIES -- ``[(the run it came from, filename), ...]``:
    ``source``'s own `.gathered-from` (:func:`read_gathered_from`), then, for
    each input it kept from the run before it (warm, so its record does not
    list it), what that run gathered, one hop at a time through the run it
    continued from, its launch record's (:func:`read_continued_from`), each run named from
    ``base``.  A device launched warm still carries the seed's density its
    first launch gathered (`job-system.md` § 5.4).  A point of a run of
    points carries its own record alone.  The one answer the launch takes
    again (`submit._carry_the_gather`) and a reuse compares a finished run
    by (`transport.reuse.takes_over`)."""
    base = Path(base)
    took = list(read_gathered_from(source))
    have = {fn for _src, fn in took}
    seen = {Path(source)}
    here = Path(source)
    while True:
        if attempt_index(here.name) is None:
            break
        prev = read_continued_from(here)
        if prev is None:
            break
        here = prev.path(base)
        if here in seen:
            break
        seen.add(here)
        for src, fn in read_gathered_from(here):
            if fn not in have:
                took.append((src, fn))
                have.add(fn)
    return took


# The finished calculation's run a run is a copy of, tree-relative -- one
# line, written by the prep that copies a group in from the finished
# calculation a transport calculation reuses (`transport.reuse.copy_in`,
# :func:`write_copied_from`) and read by the readers that say *copied in
# from* (:func:`copied_in_said`) and by the way back (:func:`read_copied_from`;
# `engines/transport-reuse.md`).


def copied_from_path(where) -> Path:
    """Where the run -- or the point, or a point's ``shared/`` -- in
    ``where`` records what it is a copy of (`project-layout.md` § 1.6.3):
    its ``.copied-from``."""
    return Path(where) / _rf.COPIED_FROM_FILE


def write_copied_from(run_dir, source: str, *, plan) -> None:
    """THE ONE WRITER of what a run is a copy of: ``source``, the finished
    calculation's run, tree-relative, as the run's ``.copied-from``, into
    ``plan`` (`jobset.planned.Plan`)."""
    plan.bytes(copied_from_path(run_dir), (source + "\n").encode("utf-8"))


def read_copied_from(run_dir) -> Optional[str]:
    """The finished calculation's run ``run_dir`` is a copy of, tree-relative,
    as :func:`write_copied_from` wrote it -- ``None`` for a run made here.
    A record that is there and does not read is a :class:`LaunchRecordError`
    naming it."""
    text = _record_text(copied_from_path(run_dir),
                        "which run this one is a copy of", "names no run")
    return None if text is None else text.strip()


def copied_of(base, folder) -> Optional[str]:
    """WHAT ``folder`` IS A COPY OF -- a run prep copied in from the finished
    calculation its calculation reuses, or a point of one -- tree-relative:
    its own ``.copied-from`` (a run, or a result a re-laid copy put in a
    point's folder), or its run's with the point's place in it (a run
    copied in whole), one hop; ``None`` for one computed in this
    calculation, or taken over by a launch -- its run's index says where
    from (`runpoints.taken_from`) -- (`engines/transport-reuse.md`).  The one
    answer every reader that says *copied in from* asks: `status`, the Results
    tab's ladder and the transport record."""
    base, folder = Path(base).resolve(), Path(folder).resolve()
    said = read_copied_from(folder)
    if said:
        return said
    rel = folder.relative_to(base)
    run = run_folder_of(rel)
    if run is not None and run != rel:
        said = read_copied_from(base / run)
        if said:
            return f"{said}/{rel.relative_to(run).as_posix()}"
    return None


def copied_in(stage_dir) -> Optional[str]:
    """What a stage's FIRST run is a copy of, tree-relative -- its
    ``.copied-from`` (:func:`read_copied_from`) -- or ``None`` for a stage
    whose runs were made here: a stage its calculation's prep COPIED IN from
    the finished calculation it reuses (`engines/transport-reuse.md`), asked by
    the way back -- the state saved before that prep."""
    if stage_dir is None:
        return None
    runs = attempts_in(stage_dir)
    return read_copied_from(attempt_dir(stage_dir, runs[0])) if runs else None


#: WHAT A COPY OF A RUN DOES WITH ONE OF ITS RECORDS (:class:`RunRecordFile`).
COPY_LAST, COPY_ANEW, COPY_RUNS, COPY_CARRIED = "last", "anew", "runs", "carried"


@dataclass(frozen=True)
class RunRecordFile:
    """ONE OF A RUN'S OWN RECORDS (`project-layout.md` § 1.6.3): its name,
    the catalogue's; the one function that forms its path in a run's
    folder; and what a COPY of the run does with it
    (`engines/transport-reuse.md` § 6, *A group copied in*) --

    - :data:`COPY_LAST`: copied, the copy's last act, so a copy cut short
      reads as a run never launched -- as it lies, or, by a copy that lays the
      runs out otherwise, its ``continued_from`` named where this calculation
      keeps that run (:func:`write_launch_relaid`);
    - :data:`COPY_ANEW`: written for the copy, naming what it is a copy of;
    - :data:`COPY_RUNS`: it names runs by their folders -- carried as it lies by a
      copy that keeps the run's folders, and written anew where this
      calculation keeps those runs by one laid out otherwise (a point taken
      over keeps what it was given, `.gathered-from`, and never its
      `.continued-from`: its run's index says where it came from,
      `materialize.take_over`);
    - :data:`COPY_CARRIED`: carried as it lies.

    Who writes and reads each is its catalogue row's (`runfiles.WRITTEN`)."""
    name: str
    path: "Callable[[object], Path]"
    copy: str


#: A RUN'S OWN RECORDS, one row each -- the one list of them a copy of a
#: run asks (`transport.reuse`).  A point taken over is no copy: it leaves
#: its source's launch record and records of where it came from, and keeps
#: what it gathered (`jobset.materialize.take_over`).
RUN_RECORDS = (
    RunRecordFile(_rf.LAUNCH_RECORD_FILE, launch_record_path, COPY_LAST),
    RunRecordFile(_rf.NOTIFIED_RECORD_FILE, notified_path, COPY_CARRIED),
    RunRecordFile(_rf.CONTINUED_FROM_FILE, continued_from_marker, COPY_RUNS),
    RunRecordFile(_rf.GATHERED_FROM_FILE, gathered_from_path, COPY_RUNS),
    RunRecordFile(_rf.COPIED_FROM_FILE, copied_from_path, COPY_ANEW),
)


__all__ = ["RUN_LAUNCH_SCHEMA", "LaunchRecordError", "RunRef", "run_output",
           "conclude_line", "NOTIFIED_SCHEMA", "stamp", "stamp_time",
           "record_ended",
           "continued_from_marker", "write_continued_from", "read_continued_from", "read_concluded", "Ending", "ending", "launch_record_path", "write_launch", "write_launch_relaid", "launch_record", "sent_wall_s", "write_gathered_from", "read_gathered_from", "carried_gather", "TAKEN_OVER", "TAKEN_OVER_FROM", "CONTINUED_FROM", "CONTINUES_FROM", "STARTED_FROM", "COPIED_IN_FROM", "copied_in_said", "no_run_said", "own_start_said", "point_source", "took_over_said", "gathered_said", "write_copied_from", "read_copied_from", "copied_of", "copied_in", "gathered_from_path", "copied_from_path", "notified_path", "read_notified", "read_notified_file", "note_notified", "turn", "notify_off_path", "notify_off", "set_notify_off", "RunRecordFile", "RUN_RECORDS", "COPY_LAST", "COPY_ANEW", "COPY_RUNS", "COPY_CARRIED"]


#: WHAT THIS MODULE NEEDS BESIDE IT in a job's bundle -- the modules it
#: imports there by their bare names (`runwrap.bundle_members`).
TRAVELS_WITH = ("molbuilder.persist",
                "molbuilder.scheduler.quantities",
                "molbuilder.runfiles",
                "molbuilder.paths")
