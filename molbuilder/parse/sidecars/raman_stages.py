"""A SIESTA vibration's Raman across its stages, read back — ``<label>.raman-stages.json``.

Contract: `model/parse.md` § 5.5 (what a person can open is the REGISTRY's
question); the record's own shape is `spectra/raman_stages.py`'s, which
writes it (`engines/vibration.md` § 5.12, part 0.1, item 7; part 0.2, *the
table as a file*).

The sweep record's twin (`sidecars/fc_sweep.py`) in how it claims and reads
its file: by its role in the catalogue, read by key on parse
(`model/parse.md` § 6, :data:`FAMILY`) -- so a script reads the table it
wrote through ``postprocess.parse(path).payload``.  The Results tab never
reads it: it composes the table itself on every load.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from ..base import FileParser
from ..errors import FileUnreadable
from ..types import SidecarResult
from ...persist import WRITTEN_BY, Family
from ...runfiles import ROLE_RAMAN_STAGES, role_of, row_of
from ._helpers import build_sidecar_result, read_record


class RamanStagesRecordError(FileUnreadable):
    """A ``.raman-stages.json`` that does not read as one."""


#: The record's schema (`execution/job-contracts.md` § 6.1).
RAMAN_STAGES_SCHEMA = "molbuilder/raman-stages@1"

#: WHAT THE READER DECLARES OF ITS FILE (`execution/job-contracts.md`
#: § 6.1b), read by the one door, `persist.by_key`: its writer stated under
#: ``written_by``, as the transport record states it; no key renamed or
#: changed since its first version.
FAMILY = Family.of(RAMAN_STAGES_SCHEMA, written_by_key=WRITTEN_BY)


def _load(path: Path) -> Dict[str, Any]:
    """The record as a dict, or raise — the one reader of this file."""
    return read_record(path, family=FAMILY, refused=RamanStagesRecordError)


class RamanStagesRecordFileParser(FileParser):
    """Parse a ``<label>.raman-stages.json`` — a SIESTA vibration's Raman
    across its stages at one laser, as it stood when written: each stage's
    run, width and cutoff, each mode's strength from the stage with the
    finest cutoff that computed it, the table's cut, the stages pending or
    failed.  Returns a :class:`SidecarResult` with ``schema =
    "raman-stages/v<N>"``, ``N`` the major of the record's own ``schema``."""

    name   = "raman-stages-json"
    label  = f"molbuilder {ROLE_RAMAN_STAGES} record"
    hint   = (f"a SIESTA vibration's Raman across its stages -- "
              f"<label>{ROLE_RAMAN_STAGES}, written by "
              f"{row_of(ROLE_RAMAN_STAGES).writer}")
    output = SidecarResult

    @classmethod
    def can_parse(cls, path: Path) -> bool:
        # BY ITS ROLE: its version is the parse's to read.
        return (role_of(Path(path).name) == ROLE_RAMAN_STAGES
                and Path(path).is_file())

    @classmethod
    def parse(cls, path: Path) -> SidecarResult:
        payload = _load(Path(path))
        return build_sidecar_result(
            payload=payload,
            kind="raman-stages",
            parser_name=cls.name,
            source=Path(path),
        )


__all__ = ["RAMAN_STAGES_SCHEMA", "RamanStagesRecordError",
           "RamanStagesRecordFileParser"]
