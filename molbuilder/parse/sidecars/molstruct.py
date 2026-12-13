"""``.molstruct.json`` sidecar FileParser, and the sidecar's reader.

The READ side: :func:`load_record`, the one reader of a sidecar's bytes
(through the one record reader, `persist.object_of`), which the read door
-- ``load``, beside the write side (``dumps``, ``sidecar_path_for``,
``to_dict``, ``apply_to_structure``, ``geometry_hash``) in
:mod:`molbuilder.sidecars.molstruct` -- asks with the file's bytes, and the
registry's FileParser, which asks that door.

The sidecar carries per-atom region + frozen-atom metadata that
rides next to a structure file (``<stem>.molstruct.json``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from molbuilder.parse.base import FileParser
from molbuilder.parse.types import SidecarResult
# The payload's one builder (``to_dict``) and its family (``FAMILY``) live
# in the write-side module, so read and write surfaces stay in lock-step;
# the pair's refusals are `structure_pair`'s.
from molbuilder.sidecars.molstruct import (
    ENVELOPE_KEYS,
    FAMILY,
    carried_keys,
    is_sidecar,
    load,
    to_dict,
)
from molbuilder.persist import by_key, check_keys, file_label, object_of
from molbuilder.structure_pair import MolstructJsonError, MolstructUnreadable

from ._helpers import build_sidecar_result


def load_record(data: bytes, *, source: str = "<sidecar>") -> Dict[str, Any]:
    """Parse + validate a sidecar's **bytes** -- what the read door
    (``sidecars.molstruct.load``) read from the file -- through the one
    record reader (`persist.object_of`: UTF-8 text, one JSON object).  Returns the
    normalised dict, built by the payload's one builder
    (``sidecars.molstruct.to_dict``), so an on-disk sidecar that snuck past
    with hand-edited indices fails loudly here, with the file named, rather
    than at engine-load time.  ``source`` names the origin for error messages
    (the path the read door read).

    Every version is read by key (`sidecars.molstruct.FAMILY`,
    `execution/job-contracts.md` § 6.1b), its version and its keys said; no
    version or one that is no whole number, missing required fields, wrong
    types and out-of-range indices raise :class:`MolstructJsonError`.
    Region overlap (one atom in two regions) is INTENTIONALLY permitted --
    the model is multi-label freeform tagging.  ``regions`` (every label, the
    held ones among them) is permissive (missing == empty); a key added since
    the first version is read where stated (`FAMILY.added`), and the
    structure's metadata fields and ``created_*`` where stated; the rest is
    required.
    """
    try:
        data = object_of(data)
    except ValueError as exc:
        raise MolstructUnreadable(f"sidecar {source}: {exc}") from exc
    # READ BY KEY, every version (`job-contracts.md` § 6.1b): renamed and
    # retired keys and the rows of `sidecars.molstruct.FAMILY`, each said;
    # a version that is none, or no whole number, is no sidecar of ours.
    data, _written = by_key(data, FAMILY, label=file_label(source),
                            error=MolstructUnreadable)
    # A KEY NO SIDECAR CARRIES, said where the payload is still whole --
    # this function reads the keys it NAMES, so a stray one would go
    # unsaid -- and refused to an acting verb.
    check_keys(file_label(source), data, carried_keys(), needed=())
    from molbuilder.structure import ATOM_COLUMNS, FILE_FIELDS

    # The payload through its ONE BUILDER, its envelope as the file states
    # it -- the builder holds every check of the envelope and the fields.
    # This catches malformed user-edited JSON BEFORE any consumer tries to
    # apply the data to a Structure (where the same checks would run but
    # with a less specific error message that doesn't mention which file is
    # at fault).
    # THE ENVELOPE SPREAD from its owner's list (`ENVELOPE_KEYS`), as the
    # fields are from theirs: every key it names reaches the builder, so one
    # the gate above lets through cannot be dropped here.  Its version is
    # the builder's own stamp (the file's was read above); a file naming no
    # author says so.
    envelope = {k: data.get(k) for k in ENVELOPE_KEYS
                if k != "schema_version"}
    envelope["created_by"] = data.get("created_by", "unknown")
    try:
        return to_dict(
            # SPREAD, never listed: every field the Structure names, read by
            # the same tuple the writer spreads (`model/structure.md` § 2.2).
            {k: data.get(k) for k in FILE_FIELDS},
            identity={k: data[k] for k in ATOM_COLUMNS if k in data},
            info=data.get("info"),
            **envelope,
        )
    except MolstructJsonError as exc:
        # THE FILE'S CONTENT its one builder refuses: the file does not read.
        raise MolstructUnreadable(f"sidecar {source}: {exc}") from exc


class MolstructSidecarFileParser(FileParser):
    """Parse a ``<stem>.molstruct.json`` sidecar — the per-atom
    region + frozen_atom metadata that rides next to a structure
    file.  Returns a :class:`SidecarResult` whose ``payload`` is
    the raw schema-validated dict and ``schema`` is the version-
    qualified discriminator (``"molstruct/v<N>"``)."""

    name   = "molstruct-json"
    label  = "molbuilder .molstruct.json sidecar"
    hint   = "files ending in .molstruct.json"
    output = SidecarResult

    @classmethod
    def can_parse(cls, path: Path) -> bool:
        return is_sidecar(path) and path.is_file()

    @classmethod
    def parse(cls, path: Path) -> SidecarResult:
        payload = load(path)
        return build_sidecar_result(
            payload=payload,
            kind="molstruct",
            parser_name=cls.name,
            source=path,
        )


__all__ = ["MolstructJsonError", "MolstructSidecarFileParser"]
