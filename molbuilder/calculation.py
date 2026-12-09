"""A described calculation, read through one door (`execution/architecture.md`
§ 3.2, rule A16; `project-layout.md` § 2.1).

A DESCRIBED CALCULATION is a template plus ``task.json`` in one folder, with
its job request beside them (``job-request.json``, `execution/job-request.md`),
and its plan (``job-set.json``) once a prep wrote one.  Every verb that works
on a calculation opens it HERE, once, and passes the object down -- prep,
launch, status, summarize, the readiness doors, the Task setup tab's routes.
Each record is read by its owner's door, which takes the folder (`task.of`,
`job_request.of`, `template_file.of`, `JobSet.of`); nothing here forms a
path.  A plan with no
description beside it is no calculation of molbuilder's: the verbs refuse
it, and `launch`'s refusal says a hand-built sweep is launched and read by
hand.

A folder that is not a described calculation is refused as one thing
(:class:`NotACalculation`): from one of a calculation's stage or attempt
folders, naming the root the verbs work on; a description that does not
read is refused in its reader's own words -- but by `launch task` and
`status` in a prepared calculation, which read what prep wrote
(`job-system.md` § 3): there its template or job request missing, or not
reading, is said (:attr:`Calculation.unread`).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Tuple

from .identity import as_typed
from . import job_request as _job_request
from . import task as _task
from . import template_file as _template_file
from .job_request import JobRequest
from .jobset.model import JobSet
from .task import Task
from .template_file import TemplateFile

if TYPE_CHECKING:
    from .jobset.naming import StageHome


class NotACalculation(ValueError):
    """``base`` is not a described calculation: the reason, and where the
    calculation is when ``base`` is one of its folders."""


@dataclass(frozen=True)
class Calculation:
    """The calculation as its verb read it, once."""
    base: Path
    task: Task
    #: Always there for a calculation :func:`open` read; ``None`` only in
    #: `jobset migrate`'s own composition from raw records, of a folder
    #: whose template an older molbuilder never wrote.
    template: Optional[TemplateFile]
    #: The plan, when a prep has written one -- as the given ``plan``
    #: leaves it (`jobset.planned`).
    jobset: Optional[JobSet]
    #: HOW AND WHERE IT RUNS (`execution/job-request.md`), read against the
    #: description -- always there for a calculation :func:`open` read;
    #: ``None`` only in `jobset migrate`'s own composition from raw records,
    #: before it has written one.
    request: Optional[JobRequest] = None
    #: WHAT OF THE DESCRIPTION DID NOT READ, in a prepared calculation
    #: opened as prepared (:func:`open`): the template or the job request
    #: missing, or refused, each in its reader's words -- then ``None``
    #: above.  Its stages launch and are shown as prep wrote them; what
    #: compares them with the description says this instead
    #: (`prepared_with.changes`).  ``()`` otherwise.
    unread: Tuple[str, ...] = ()

    @property
    def label(self) -> str:
        return self.task.label

    @property
    def template_text(self) -> Optional[str]:
        return self.template.text if self.template is not None else None

    def job(self, stage: str):
        """The job ``stage`` is prepared as -- its row in the plan
        (`JobSet.job`, matched as every reader matches a stage's name), or
        ``None``, as it is with no plan.  PREPARED is that row
        (`job-system.md` § 5.0): the one door every reader asks."""
        return self.jobset.job(stage) if self.jobset is not None else None

    def group_of(self, stage: str) -> Optional[int]:
        """THE GROUP ``stage`` IS IN: once prepared, the job prep formed it
        in (`Job.group`) -- what launch sends and `status` shows, never the
        job request again (`job-system.md` § 3); before, the job request's,
        which its prep forms.  ``None`` for neither."""
        job = self.job(stage)
        if job is not None:
            return job.group
        return (self.request.group_of(stage) if self.request is not None
                else None)

    def home(self, stage: str) -> "StageHome":
        """THE STAGE'S HOME -- its number, folder and files' names
        (`naming.StageHome`), the one door every reader holding the
        calculation asks (`project-layout.md` § 4.2): a prepared stage's as
        its plan names it (`naming.prepared_home` -- the folder prep wrote,
        whatever the description holds since, `job-system.md` § 3); any
        other's as the description and the disk number it
        (`naming.stage_home`), which refuses a stage the description does
        not hold."""
        from .jobset.naming import prepared_home, stage_home
        job = self.job(stage)
        if job is not None:
            return prepared_home(self.base, self.jobset, job)
        return stage_home(self.base, self.task, stage)

    def homes(self) -> Tuple["StageHome", ...]:
        """Every stage's home (:meth:`home`): the description's ladder in
        its order, then each stage prepared and since removed from it, as
        its plan names it -- its folder holds its runs still."""
        from .identity import stage_key
        from .jobset.naming import ladder_homes, prepared_home
        jobs = self.jobset.jobs if self.jobset is not None else []
        prepared = {stage_key(j.name): prepared_home(self.base, self.jobset, j)
                    for j in jobs}
        out = [prepared.pop(stage_key(h.name), h)
               for h in ladder_homes(self.base, self.task)]
        return tuple(out + list(prepared.values()))

    def with_plan(self, jobset: Optional[JobSet]) -> "Calculation":
        """The same calculation with ``jobset`` as its plan -- what a prep
        holds while it plans: the plan with its own rows merged in."""
        return dataclasses.replace(self, jobset=jobset)

    def as_planned(self, plan) -> "Calculation":
        """The calculation as a prep's ``plan`` (`jobset.planned.Plan`)
        leaves it: its plan read through the overlay (`JobSet.of(base,
        plan=)`, the one read prep makes of the set it is writing)."""
        return self.with_plan(JobSet.of(self.base, plan=plan))


def register_readers() -> None:
    """THE READERS OF A CALCULATION'S OWN RECORDS, registered into the parse
    registry -- a transport calculation's description (`task_reader`, floor
    2) and a benchmark's plan (`jobset.sweep_reader`, floor 3), each on its
    record's floor and read through its owner's door, which the registry,
    on floor 1, imports none of (`execution/architecture.md` § 2.1).
    Called by each surface as it starts -- the web app
    (`web.app.create_app`) and the command line (`cli.main`) -- so the
    Results tab's folder door finds both.  Idempotent, as the registry is.
    (Each engine's reading of the same calculation is its engine record's
    part, resolved by its door: `deck_record.same_calculation`.)"""
    from .jobset.sweep_reader import JobSetSweepFileParser
    from .parse import register
    from .task_reader import TransportTaskFileParser
    register(TransportTaskFileParser)
    register(JobSetSweepFileParser)


def open(base, *, as_prepared: bool = False) -> Calculation:
    """THE DOOR: the described calculation in ``base``, read once.

    Refused (:class:`NotACalculation`) when ``base`` holds no description
    with its template and its job request -- saying which is missing; from
    inside a calculation, naming its root (`calcdirs.root_of`), since the
    verbs work on the calculation and `molbuilder describe` there would
    describe a new one inside an attempt (W52).  A record that does not read
    is refused in its reader's own words (`ValueError`): those name the file
    and, for a record written before a rule, `jobset migrate`.

    ``as_prepared`` -- `launch task` and `status`, which read what prep
    wrote (`job-system.md` § 3): with a plan on disk, a template or job
    request missing or refused is no refusal -- its words are kept
    (:attr:`Calculation.unread`), the record ``None``.
    """
    calc = _open(base, as_prepared=as_prepared)
    if calc is None:
        raise NotACalculation(refusal(base))
    return calc


def at(path) -> Calculation:
    """THE CALCULATION A PATH NAMES -- its folder, or any file or folder
    below it, as a page names the file it shows: opened at its root
    (`calcdirs.where`) through :func:`open`.  A path that is not there is
    refused (``FileNotFoundError``); one in no calculation -- a result file
    copied out of its run, say -- in :func:`refusal`'s words naming the
    path as given, the one sentence the command line, a script and the
    page print (:class:`NotACalculation`); a calculation whose records do
    not read, as :func:`open` refuses it."""
    from . import calcdirs
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"nothing at {path}")
    folder = p if p.is_dir() else p.parent
    root = calcdirs.where(folder).root
    if root is None:
        raise NotACalculation(refusal(folder, named=path))
    return open(root)


def _open(base, *, as_prepared: bool = False) -> Optional[Calculation]:
    """The calculation, or ``None`` when ``base`` holds no description, no
    template or no job request -- one look at each record; opened
    ``as_prepared`` with a plan on disk, those two missing or refused are
    said instead (:func:`open`)."""
    base = Path(base).resolve()
    task = _task.of(base)
    if task is None:
        return None
    prepared = as_prepared and JobSet.of(base) is not None
    unread = []

    def _record(read, absent: str):
        # A RECORD OF THE DESCRIPTION, by its door: in a prepared
        # calculation opened as prepared, one missing or refused is said.
        try:
            got = read()
        except ValueError as exc:
            if not prepared:
                raise
            unread.append(str(exc))
            return None
        if got is None and prepared:
            unread.append(f"{base} holds no {absent} beside "
                          f"{_task.FILENAME}")
        return got

    template = _record(lambda: _template_file.of(base, task.label),
                       _template_file.template_filename(task.label))
    if template is None and not prepared:
        return None
    request = _record(lambda: _job_request.of(base, task),
                      _job_request.FILENAME)
    if request is None and not prepared:
        return None
    return Calculation(base=base, task=task, template=template,
                       jobset=JobSet.of(base), request=request,
                       unread=tuple(unread))


def refusal(base, *, named=None) -> str:
    """Why ``base`` is not a described calculation, in one sentence -- the
    one spelling every boundary shows: inside a calculation, its root;
    else which of the two records is missing, each asked of its owner's
    door (`task.of`, `job_request.of`), whose refusal of a record that
    does not read is its own; a folder whose own record (`calcdir.json`)
    does not read, in its reader's words (`calcdirs.unread`); else that
    it lies in no calculation, and the way on -- a folder: name a
    calculation's folder, or describe one there; a file: it is read alone,
    by its own reader, or name a calculation's folder or a file in one.
    ``named`` the path as the person gave it, where it is not ``base``
    itself -- a file in it (:func:`at`)."""
    from . import calcdirs
    base = Path(base).resolve()
    root = calcdirs.root_of(base)
    if root is not None and Path(root).resolve() != base:
        return (f"{base} is a folder of the calculation at {root}; the "
                f"verbs work on the calculation -- name that folder (the "
                f"command line's `--bundle`).")
    if calcdirs.described(base):
        if _job_request.of(base, _task.of(base)) is None:
            return (f"{base} holds {_task.FILENAME} but no "
                    f"{_job_request.FILENAME} beside it -- a calculation is "
                    f"described by both; "
                    f"Task setup's Save writes them together.")
        return (f"{base} holds {_task.FILENAME} but no template beside it "
                f"-- a described calculation is the two together"
                f"; run `{as_typed('describe')}` "
                f"in a folder of its own.")
    said = base if named is None else named
    why = calcdirs.unread(base)
    if why is not None:
        return f"{said}: {why}"
    if named is not None and not Path(named).is_dir():
        return (f"{said} lies in no calculation -- no {_task.FILENAME} "
                f"beside it or above it: a file copied out of a calculation "
                f"is read alone, by its own reader; name a calculation's "
                f"folder, or a file in one.")
    return (f"{said} is not a described calculation, and lies in none -- no "
            f"{_task.FILENAME} at it or above it: name a calculation's "
            f"folder, or describe one there (`{as_typed('describe')}`).")
