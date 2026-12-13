"""SIESTA/TranSIESTA transport results, read back — ``<label>.transport.json``.

Contract: `model/parse.md` § 5.5 (what a person can open is the REGISTRY's
question); the record's own shape is `transport/record.py`'s, which writes it.
`/api/results/dir` asks the registry what reads each file.

**IT CLAIMS BY NAME AND READS BY KEY** (`model/parse.md` § 6): a record of
any version is listed as this parser's, and opened it is read key by key
(:data:`FAMILY`, `execution/job-contracts.md` § 6.1b) -- its version said;
one below its floor refused in its reader's words, `jobset summarize task`
writing it again, never listed as no parser's.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from ..base import FileParser
from ..errors import FileUnreadable
from ..types import SidecarResult
from ...identity import as_typed
from ...persist import WRITTEN_BY, Family
from ...runfiles import ROLE_TRANSPORT_RECORD, role_of
from ._helpers import build_sidecar_result, read_record


class TransportRecordError(FileUnreadable):
    """A ``.transport.json`` that does not read as one."""


#: The record's schema (`execution/job-contracts.md` § 6.1).
TRANSPORT_RESULT_SCHEMA = "molbuilder/transport-result@19"
#: THE WAY ON FOR A TRANSPORT RESULT -- one below its floor, and a value a
#: version before computed otherwise: `summarize task` writes it again
#: from the runs' own files -- the record's, the data file's and the
#: displacement sweep's (`execution/job-contracts.md` § 6.1b).
WRITTEN_AGAIN = f"{as_typed('jobset', 'summarize', 'task')} writes it again"

#: WHAT THE RECORD'S READER DECLARES OF IT (`execution/job-contracts.md`
#: § 6.1b), read by the one door, `persist.by_key`: its own floor, version
#: 19 (molbuilder 2.81.0), when its averaged frames' rows moved into its
#: frame set (`frame_set.rows`) and its ``assumptions`` became transport's
#: own -- before 18 (2.76.1) its I-V's notes, printed currents and each
#: point's device facts were laid out otherwise too; dated by its version,
#: since a record states its writer only from 2.108.0.  `jobset summarize
#: task` writes it again from the runs.  A record of 2.81.0-2.86 states
#: the report's words for a junction whose atom order was not recorded,
#: retired at 2.87.0 with every such junction.
_ORDER_WORDS_RETIRED = (
    "the report's words for a composed junction whose atom order was not "
    "recorded, retired at 2.87.0, when every junction molbuilder reads "
    "states its order")
FAMILY = Family.of(
    TRANSPORT_RESULT_SCHEMA, written_by_key=WRITTEN_BY,
    written_by_since="2.108.0", oldest=19, oldest_way=WRITTEN_AGAIN,
    retired={"order_unstated": _ORDER_WORDS_RETIRED,
             "order_way": _ORDER_WORDS_RETIRED})


def _load(path: Path) -> Dict[str, Any]:
    """The record as a dict, or raise — the one reader of this file."""
    return read_record(path, family=FAMILY, refused=TransportRecordError,
                       what="a transport record")


class TransportRecordFileParser(FileParser):
    """Parse a ``<label>.transport.json`` — the transport ladder's result:
    the I-V table, the per-bias points, the stage facts and the provenance
    slot.  Returns a :class:`SidecarResult` with ``schema =
    "transport/v<N>"``, ``N`` the major of the record's own ``schema``.
    """

    name   = "transport-json"
    label  = f"molbuilder {ROLE_TRANSPORT_RECORD} record"
    hint   = (f"a transport ladder's summarised result -- "
              f"<label>{ROLE_TRANSPORT_RECORD}, written by "
              f"`jobset summarize task`")
    output = SidecarResult

    @classmethod
    def can_parse(cls, path: Path) -> bool:
        # BY ITS ROLE: its version is the parse's to read.
        return (role_of(Path(path).name) == ROLE_TRANSPORT_RECORD
                and Path(path).is_file())

    @classmethod
    def parse(cls, path: Path) -> SidecarResult:
        payload = _load(Path(path))
        return build_sidecar_result(
            payload=payload,
            kind="transport",
            parser_name=cls.name,
            source=Path(path),
        )


__all__ = ["TransportRecordError", "TransportRecordFileParser"]
