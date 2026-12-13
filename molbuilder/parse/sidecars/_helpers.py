"""Helpers shared across sidecar FileParser wrappers.

Each wrapper reads its record (:func:`read_record`) and builds a
:class:`SidecarResult`, its envelope and its tag (:func:`build_sidecar_result`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from molbuilder.parse.types import ParseResult, SidecarResult


def read_record(path, *, family, refused, what: str) -> Dict[str, Any]:
    """A record of ours, read for its parser by the one record reader
    (`persist.read_object`: one JSON object) and by key, its ``family``'s
    rows applied (`persist.by_key`, `execution/job-contracts.md` § 6.1b),
    its notes and refusals naming it (`persist.file_label`) -- and handed
    back whole: a later molbuilder's keys there as written, said so --
    else ``refused`` (the parser's error class): a file that is no JSON
    object named here, ``what`` the record in words (*a transport
    record*); one its family refuses in the family's own words, which name
    it."""
    from molbuilder.persist import by_key, file_label, read_object
    label = file_label(path)
    try:
        obj = read_object(path)
    except (OSError, ValueError) as exc:
        raise refused(f"{label} does not read as {what}: {exc}") from exc
    try:
        got = by_key(obj, family, label=label, whole=True)
    except ValueError as exc:
        raise refused(str(exc)) from exc
    return got


def build_sidecar_result(payload: Dict[str, Any], kind: str,
                         parser_name: str, source: Path) -> SidecarResult:
    """Wrap a loaded sidecar dict in the typed SidecarResult, its tag
    ``<kind>/v<version>`` (``"molstruct/v17"``, ``"transport/v19"``) -- the
    discriminator consumers type-narrow by -- the version of the payload
    its reader hands over: its ``molbuilder/<name>@<major>`` schema's
    major, or the integer ``schema_version`` the structure and spectra
    sidecars state (`model/parse.md` § 6).  Source path is resolved to an
    absolute path.
    """
    from molbuilder.persist import schema_major
    stated = payload.get("schema")
    version = (schema_major(stated) if stated
               else str(payload["schema_version"]))
    return SidecarResult(
        **ParseResult.envelope(parser_name, source),
        payload=payload,
        schema=f"{kind}/v{version}",
    )
