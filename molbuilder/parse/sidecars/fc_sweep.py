"""A SIESTA vibration's displacement sweep, read back — ``<label>.fc-sweep.json``.

Contract: `model/parse.md` § 5.5 (what a person can open is the REGISTRY's
question); the record's own shape is `spectra/displacement_sweep.py`'s, which
writes it (`engines/vibration.md` § 5.9).

`/api/results/dir` asks the registry what reads each file and offers only what
something reads, so without this reader the sweep's record would sit at the
calculation root unoffered.  It is the transport record's twin
(`sidecars/transport.py`): it claims a file by its role in the catalogue and
reads it by key on parse (`model/parse.md` § 6, :data:`FAMILY`) -- a record
of any version is listed as this parser's and, opened, read key by key, a
key a version before named otherwise read under its name now, a value a
release before computed otherwise said with its way on, `jobset summarize
task` writing it again.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from ..base import FileParser
from ..errors import FileUnreadable
from ..types import SidecarResult
from ...persist import KEPT, RESULT_WRITTEN_BY, Family, KeyChange
from ...runfiles import ROLE_FC_SWEEP, role_of
from ._helpers import build_sidecar_result, read_record
from .transport import WRITTEN_AGAIN


class FcSweepRecordError(FileUnreadable):
    """A ``.fc-sweep.json`` that does not read as one."""


#: The record's schema (`execution/job-contracts.md` § 6.1): each stage's
#: force-constant range named as SIESTA's numbering,
#: ``fc_range_engine_1based`` (`model/overview.md` § 2.2a).
SWEEP_SCHEMA = "molbuilder/fc-displacement-sweep@2"

#: WHAT THE SWEEP'S READER DECLARES OF ITS FILE (`execution/
#: job-contracts.md` § 6.1b), read by the one door, `persist.by_key`: no
#: floor -- every version holds today's keys -- each stage's force-constant
#: range under its name before version 2, the same numbers
#: (``fc_range_1based``, SIESTA's numbering then as now); a degenerate
#: set's modes matched one by one by a release before 2.95.0.
FAMILY = Family.of(
    SWEEP_SCHEMA, written_by_key=RESULT_WRITTEN_BY,
    renamed={"stages[].fc_range_1based": "fc_range_engine_1based"},
    changes=(KeyChange(
        path="modes[].overlap", since="2.95.0",
        held="a degenerate set's modes were matched one by one",
        read=KEPT, then=WRITTEN_AGAIN),))


def _load(path: Path) -> Dict[str, Any]:
    """The record as a dict, or raise — the one reader of this file."""
    return read_record(path, family=FAMILY, refused=FcSweepRecordError,
                       what="a displacement sweep's record")


class FcSweepRecordFileParser(FileParser):
    """Parse a ``<label>.fc-sweep.json`` — the force-constant stages of a
    SIESTA vibration compared: each stage and what it varied, every mode's
    frequency per stage, the force-constant changes, the paths of each
    stage's files.  Returns a :class:`SidecarResult` with
    ``schema = "fc-sweep/v<N>"``, ``N`` the major of the record's own
    ``schema``."""

    name   = "fc-sweep-json"
    label  = f"molbuilder {ROLE_FC_SWEEP} record"
    hint   = (f"a SIESTA vibration's displacement sweep -- "
              f"<label>{ROLE_FC_SWEEP}, written by `jobset summarize task`")
    output = SidecarResult

    @classmethod
    def can_parse(cls, path: Path) -> bool:
        # BY ITS ROLE: its version is the parse's to read.
        return role_of(Path(path).name) == ROLE_FC_SWEEP and Path(path).is_file()

    @classmethod
    def parse(cls, path: Path) -> SidecarResult:
        payload = _load(Path(path))
        return build_sidecar_result(
            payload=payload,
            kind="fc-sweep",
            parser_name=cls.name,
            source=Path(path),
        )


__all__ = ["FcSweepRecordError", "FcSweepRecordFileParser"]
