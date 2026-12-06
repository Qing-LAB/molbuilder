"""Parser registry + dispatch.

Per ``docs/model/parse.md`` § 3.  ONE flat list, of FileParsers.

The dispatch functions :func:`detect` and :func:`parse` are the only public
entry points.  Callers MUST NOT import a parser class directly + call
its methods — go through the registry so registration changes
propagate.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Type

from .base import FileParser
from .errors import AmbiguousFormatError, UnknownFormatError
from .types import ParseResult


_FILE_PARSERS:  List[Type[FileParser]] = []


def register(parser: Type[FileParser]) -> None:
    """Add a parser to the registry.

    Module-init time only; not for runtime registration during
    request handling.  Idempotent — re-registration of the same
    class is a no-op.

    Order matters: the dispatcher tries registered parsers in
    insertion order, so more-specific parsers should be registered
    first.  Per-package ``__init__.py`` files own the registration
    order for their parsers.
    """
    if issubclass(parser, FileParser):
        if parser not in _FILE_PARSERS:
            _FILE_PARSERS.append(parser)
        return
    raise TypeError(
        f"register: {parser!r} is not a FileParser subclass"
    )


def directory_refusal(path) -> str:
    """THE ONE SENTENCE for a directory given where one file of a run is
    read -- :func:`detect`'s refusal and the command line's
    (`cli._refuse_a_directory`) -- in a person's words: a run's folder is
    the run door's (`molbuilder.runs.folder_answer`), which the Results tab
    asks.  Named by its resolved name, so ``.`` says the folder it is."""
    return (f"{Path(path).resolve().name!r} is a folder: name the run's file "
            f"inside it; the Results tab opens a run's folder.")


def detect(path: Path) -> Type[FileParser]:
    """Return the ONE parser whose ``can_parse(path)`` is True.

    **Exactly one, not the first.**  ``_detect_one`` collects every
    match and raises :exc:`AmbiguousFormatError` when more than one
    parser claims the path -- registration order confers no
    precedence, and a parser added later cannot quietly shadow one
    added earlier.

    A DIRECTORY is not a file, and is refused by name: a run folder is the
    run door's (`molbuilder.runs.folder_answer`).

    Raises :exc:`UnknownFormatError` when no parser matches, with
    a tailored error message listing every registered parser of
    the appropriate kind.
    """
    path = Path(path)
    if path.is_dir():
        raise UnknownFormatError(directory_refusal(path))
    return _detect_one(path, _FILE_PARSERS, "file")


def _detect_one(path: Path,
                pool: List[Type[FileParser]],
                kind_label: str
                ) -> Type[FileParser]:
    matches: List[Type[FileParser]] = []
    for cls in pool:
        try:
            if cls.can_parse(path):
                matches.append(cls)
        except (OSError, ValueError):
            # A FILE A SNIFFER CANNOT READ -- not there, not text -- is not
            # its kind; a defect in a sniffer is not caught.
            continue
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        names = ", ".join(c.name for c in matches)
        raise AmbiguousFormatError(
            f"Multiple {kind_label} parsers claim "
            f"{os.path.basename(str(path))!r}: {names}.  Check the "
            f"can_parse implementations for overlap."
        )
    # No matches.
    base = os.path.basename(str(path))
    lines = [f"No registered {kind_label} parser knows how to handle {base!r}."]
    if pool:
        lines.append(f"Supported {kind_label} formats:")
        for c in pool:
            hint = f" -- {getattr(c, 'hint', '')}" if getattr(c, "hint", "") else ""
            lines.append(f"  * {c.label}{hint}")
    else:
        lines.append(f"(no {kind_label} parsers registered)")
    # Foot-gun nudges: each registered parser exposes its own
    # ``footgun_hint_for(filename)`` (default returns ``None``),
    # so engine-specific knowledge (".fdf is INPUT not OUTPUT")
    # stays in the engine module per model/parse.md § 7 #7.
    nudges = []
    for c in pool:
        hint_fn = getattr(c, "footgun_hint_for", None)
        if hint_fn is None:
            continue
        try:
            nudge = hint_fn(base)
        except Exception:
            nudge = None
        if nudge:
            nudges.append(nudge)
    if nudges:
        for n in nudges:
            lines.append(f"\nHint: {n}")
    else:
        lines.append(
            "\nHint: point the viewer at one of the file types above."
        )
    raise UnknownFormatError("\n".join(lines))


def parse(path: Path) -> ParseResult:
    """Detect + parse in one call.

    Convenience for code that doesn't need to know the parser
    class.  Equivalent to ``detect(path).parse(path)``.
    """
    return detect(path).parse(Path(path))


# Test helpers --------------------------------------------------------- #


def _registered_file_parsers() -> List[Type[FileParser]]:
    """Snapshot of the registered FileParsers; for tests + audit."""
    return list(_FILE_PARSERS)
