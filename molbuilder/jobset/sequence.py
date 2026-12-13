"""A SEQUENCE OF GROUPS -- one job that launches each group named, in the
description's order, each when the one before it has finished
(`execution/job-system.md` § 6.0, *A sequence of groups*).

Floor 1 (`execution/architecture.md` § 2.1): the sequence's own launch
record -- written with the launch's plan before its job goes, stamped by the
sender as it goes (:func:`sent`), and read by each group's launch inside the
job, which records its runs as that job's.  Whether a sequence still going
holds a group is the ready door's (`ready.held_by_sequence`, floor 4); the
sequence's request, `group.sequence_request`'s (floor 3); its plan,
`submit._plan_sequence`'s.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from ..persist import WRITTEN_BY, Family, FileRefused

#: Every sequence's launch record, one version, read by key (:data:`FAMILY`).
SEQUENCE_SCHEMA = "molbuilder/sequence-launch@1"
#: WHAT THE RECORD'S READER DECLARES OF IT (`job-contracts.md` § 6.1b): one
#: version, its writer stated since 2.108.0.
FAMILY = Family.of(SEQUENCE_SCHEMA, written_by_key=WRITTEN_BY,
                   written_by_since="2.108.0")


class SequenceError(ValueError):
    """A sequence's launch record that is not there, or does not read
    (:class:`SequenceRecordUnreadable`) -- said with its path."""


class SequenceRecordUnreadable(SequenceError, FileRefused):
    """A sequence's launch record that is there and does not read, said
    with its path: a file its reader cannot read, carrying the mark the two
    edges say (`persist.FileRefused`, `execution/job-contracts.md`
    § 6.1)."""


@dataclass(frozen=True)
class Record:
    """A sequence's launch record (`job-contracts.md`, *Sequence launch
    record*): what each run a group's launch inside its job sends records of
    that job."""
    #: Each group, in order: ``{"number", "stages"}``.
    groups: List[Dict]
    #: ``submit`` -- a queue job -- or ``direct`` -- a walk run here.
    mode: str
    #: The line that sends the job.
    command: List[str]
    #: The queue, wall and memory it is sent with; ``None`` run here.
    placed_on: Optional[Dict]
    #: ``{"kind", "outputs_in"}`` -- the scheduler's kind and the folder its
    #: error file goes to, from the calculation's folder; ``None`` run here.
    scheduler: Optional[Dict]
    #: When it went -- written by the sender the moment it goes; ``None``
    #: in the plan, which decides what the job is, not when.
    launched_at: Optional[str] = None
    #: The scheduler's id, once it gives it; ``None`` until then, and run
    #: here.
    job_id: Optional[str] = None

    def to_dict(self) -> Dict:
        # EVERY KEY, EVERY TIME, its null an answer (`job-contracts.md`) --
        # each of its fields, the one list of them its reader checks a file
        # against (:func:`read_record`).
        from ..persist import written_by
        body = {"groups": [{"number": int(g["number"]),
                            "stages": list(g["stages"])} for g in self.groups],
                "mode": self.mode, "command": list(self.command),
                "placed_on": (dict(self.placed_on) if self.placed_on
                              else None),
                "scheduler": (dict(self.scheduler) if self.scheduler
                              else None),
                "launched_at": self.launched_at, "job_id": self.job_id}
        return {"schema": SEQUENCE_SCHEMA, **written_by(),
                **{f.name: body[f.name] for f in dataclasses.fields(self)}}

    def run_said(self, *, job_id: Optional[str], run_dir, base) -> Dict:
        """What a run a group's launch inside this sequence sends records
        of the job it rides (`runrecord.write_launch`'s keys): the job's
        mode, line, id, placement -- and where its scheduler, the kind this
        record states, writes the job's error file, from the run's own
        folder."""
        from ..scheduler.kinds import kind
        scheduler = (kind(self.scheduler["kind"]).said_of_job(
            job_id, Path(base) / self.scheduler["outputs_in"], run_dir)
                     if self.scheduler is not None else None)
        return {"mode": self.mode, "command": list(self.command),
                "job_id": job_id if self.mode == "submit" else None,
                "placed_on": self.placed_on, "scheduler": scheduler}


def record_path(base, names) -> Path:
    """Where a sequence's launch record lies: its name's, in the
    calculation's `launch/` (`runfiles.GroupNames.of_sequence`,
    `GroupNames.path`)."""
    from ..runfiles import GROUP_LAUNCH_RECORD
    return names.path(base, GROUP_LAUNCH_RECORD)


def write_record(path, rec: Record, *, plan=None) -> Path:
    """The record, whole or absent (`persist.write_json`) -- or into
    ``plan`` (launch's writes, `jobset.planned.Plan`), which writes it when
    it is carried out."""
    from ..persist import write_json
    return write_json(Path(path), rec.to_dict(), plan=plan)


def read_record(path) -> Record:
    """The record at ``path``; :class:`SequenceError` naming it when it is
    not there or does not read."""
    from ..persist import file_label, named_once
    from ..persist import read_record as read_by_key
    path = Path(path)
    if not path.is_file():
        raise SequenceError(f"{path}: no sequence's launch record is there")
    try:
        # BY ITS FAMILY (:data:`FAMILY`), every key :meth:`Record.to_dict`
        # writes -- its fields -- known.
        d = read_by_key(path, FAMILY, needed=(), known=(
            "schema", WRITTEN_BY, *(f.name for f in dataclasses.fields(
                Record))))
        return Record(
            groups=[{"number": int(g["number"]),
                     "stages": [str(s) for s in g["stages"]]}
                    for g in d["groups"]],
            mode=str(d["mode"]), command=[str(c) for c in d["command"]],
            placed_on=d["placed_on"], scheduler=d["scheduler"],
            launched_at=d["launched_at"], job_id=d["job_id"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        # THE FILE NAMED ONCE (`persist.named_once`).
        raise SequenceRecordUnreadable(
            named_once(file_label(path), exc)) from None


def sent(path, *, job_id: Optional[str]) -> Path:
    """The record of a job that went -- when, and the id the scheduler gave
    it (``None`` run here, or an id not read): written by the one sender the
    moment it goes, as a run's launch record is."""
    import dataclasses
    from ..runrecord import stamp
    return write_record(path, dataclasses.replace(
        read_record(path), launched_at=stamp(),
        job_id=str(job_id) if job_id is not None else None))


__all__ = ["Record", "SEQUENCE_SCHEMA", "SequenceError", "read_record",
           "record_path", "sent", "write_record"]
