"""Helpers shared across sidecar FileParser wrappers.

Each wrapper reads its record (:func:`read_record`) and builds a
:class:`SidecarResult`, its envelope and its tag (:func:`build_sidecar_result`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from molbuilder.parse.types import ParseResult, SidecarResult


def read_record(path, *, family, refused) -> Dict[str, Any]:
    """A record of ours, read for its parser by the one door
    (`persist.read_record`: one JSON object, by key, its ``family``'s rows
    applied, its notes and refusals naming it -- `execution/job-contracts.md`
    § 6.1b) and handed back whole: a later molbuilder's keys there as
    written, said so -- else ``refused`` (the parser's error class), in the
    door's words."""
    from molbuilder.persist import file_label, named_once
    from molbuilder.persist import read_record as read_by_key
    try:
        return read_by_key(path, family, whole=True)
    except OSError as exc:
        raise refused(named_once(file_label(path), exc)) from exc
    except ValueError as exc:
        raise refused(str(exc)) from exc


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
