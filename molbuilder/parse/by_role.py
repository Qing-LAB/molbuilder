"""AN ENGINE'S FILE READ BY ITS ROLE -- the one door a monitor plugin reads an
engine's file through (`execution/monitor-plugins.md` § 4.1; `model/parse.md`
§ 5.5).

MODULE  parse.by_role (standard library and its siblings; it travels beside a
        job with each plugin that asks it, `runwrap.members`)
ROLE    :func:`read_by_role` -- the file of a role in a point's folder, named
        by the file catalogue and read by the reader its row names for
        ``data`` (`runfiles.reads_of`), as typed data or as the reason there
        is none (:class:`Reading`); it raises nothing of a file;
        :func:`not_read` -- a reading that was refused, by what its reader
        raised, and :func:`outcome_of`, which outcome that is
USED-BY `spectra.siesta_vibration` (the run's plugin `spectrum`)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Tuple

# TWO WAYS, because this module travels beside a job.
try:                                        # inside molbuilder
    from .. import runfiles as _rf
    from ..persist import named_once
    from .errors import FileCutShort, FileUnreadable
except ImportError:                         # beside a job, in a bundle
    import runfiles as _rf  # type: ignore[no-redef]
    from persist import named_once  # type: ignore[no-redef]
    from errors import FileCutShort, FileUnreadable  # type: ignore[no-redef]

#: THE SIX OUTCOMES OF A READING, the same for every plugin and every engine.
#: ``mismatch`` is the plugin's to find: the file reads, and does not fit the
#: other points.
OUTCOMES = READ, MISSING, INCOMPLETE, REFUSED, MISMATCH, ERROR = (
    "read", "missing", "incomplete", "refused", "mismatch", "error")


@dataclass(frozen=True)
class Reading:
    """What one file answered: its ``outcome`` (:data:`OUTCOMES`), its name,
    its typed ``data`` where it was read, and why not in ``words``, the file
    named once, where it was not."""
    outcome: str
    file: str
    data: Any = None
    words: str = ""


def read_by_role(folder, names: "_rf.RunNames", role: str) -> Reading:
    """The file of ``role`` in ``folder``, named by ``names``
    (`runfiles.RunNames.name`) and read by its row's ``data`` reader."""
    path = Path(folder) / names.name(role)
    read = _rf.reader(role, "data")
    if read is None:
        raise _rf.RunFileError(
            f"the file catalogue's row {role!r} names no `data` reader")
    if not path.is_file():
        return Reading(MISSING, path.name, words=f"{path.name}: not there")
    try:
        return Reading(READ, path.name, data=read(path))
    except Exception as exc:                            # noqa: BLE001
        return not_read(path.name, exc)


def not_read(file: str, exc: Exception) -> Reading:
    """The reading of ``file`` whose reader raised ``exc``
    (:func:`outcome_of`), the file named once."""
    outcome, words = outcome_of(exc)
    return Reading(outcome, file, words=(named_once(file, exc)
                                         if outcome != ERROR
                                         else f"{file}: {words}"))


def outcome_of(exc: Exception) -> Tuple[str, str]:
    """WHICH OUTCOME ``exc`` IS, and its words: a file cut short, one its
    reader refused, or anything unexpected, its type said."""
    return ((INCOMPLETE, str(exc)) if isinstance(exc, FileCutShort) else
            (REFUSED, str(exc)) if isinstance(exc, FileUnreadable) else
            (ERROR, f"{type(exc).__name__}: {exc}"))


__all__ = ["OUTCOMES", "READ", "MISSING", "INCOMPLETE", "REFUSED",
           "MISMATCH", "ERROR", "Reading", "read_by_role", "not_read",
           "outcome_of"]

#: WHAT THIS MODULE NEEDS BESIDE IT in a job's bundle -- the modules it
#: imports there by their bare names (`runwrap.bundle_members`).
TRAVELS_WITH = ("molbuilder.parse.errors",
                "molbuilder.persist",
                "molbuilder.runfiles",
                "molbuilder.runpoints")
