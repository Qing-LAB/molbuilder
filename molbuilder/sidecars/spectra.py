"""``.spectra.json`` sidecar — its writer, its reader and exception classes.

The ONE DOOR for this sidecar: the writer (:func:`write_spectra_payload`)
and the reader (:func:`parse_spectra_json`, the gates of
``engines/vibration.md`` § 6.7) both live here, so a caller needs one import
for both; the registry's FileParser in
:mod:`molbuilder.parse.sidecars.spectra` asks the reader.  The result's two
files are told apart here once (:func:`result_role_of`), which
:func:`read_vibration_result` -- either file into the one typed result -- and
:func:`result_sha256_of` -- the JSON's sha256 from either, a frame set's
provenance -- ask, and the motion toolkit's door to a vibration
(`vibration_frames.vibration_of`) asks too.

This module is the home of the spectra-JSON reader and its exception
classes (``SpectraJsonError`` etc.); the FileParser's module asks the reader.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Union

# THIS MODULE TRAVELS, and imports the standard library, numpy and netCDF4
# (through its data file's writer) and the members its `TRAVELS_WITH` names at
# load: the
# SIESTA vibration's result writer writes the file beside the job through it
# (`runwrap.members`), and the PySCF vibration script does
# (`runwrap.members`) -- the one writer every engine's result goes
# through, where the package is not installed.  The results class is an
# annotation here, nothing more.
if TYPE_CHECKING:
    from ..spectra.results import SpectraResults


# --------------------------------------------------------------------- #
#  Exceptions                                                            #
# --------------------------------------------------------------------- #


# TWO WAYS, because this module travels beside the job in both bundles.
try:                                        # inside molbuilder
    from ..persist import FileRefused
    from ..persist import json_text as _json_text
    from ..persist import named_once as _named_once
    from ..persist import object_of as _object_of
    from ..persist import sha256_of_bytes as _sha256_of_bytes
    from ..persist import write_bytes as _write_bytes
    from ..runfiles import (ROLE_SPECTRA, ROLE_SPECTRA_DATA,
                            compose as _compose, role_of as _role_of,
                            stem_before as _stem_before)
    from ..spectra.datafile import write_spectra_data as _write_spectra_data
    from ..spectra.derived import payload_with_derived as _payload_with_derived
except ImportError:                         # beside a job, in a bundle
    from persist import FileRefused  # type: ignore[no-redef]
    from persist import json_text as _json_text  # type: ignore[no-redef]
    from persist import named_once as _named_once  # type: ignore[no-redef]
    from persist import object_of as _object_of  # type: ignore[no-redef]
    from persist import sha256_of_bytes as _sha256_of_bytes  # type: ignore[no-redef]
    from persist import write_bytes as _write_bytes
    from runfiles import (ROLE_SPECTRA, ROLE_SPECTRA_DATA,  # type: ignore[no-redef]
                          compose as _compose, role_of as _role_of,
                          stem_before as _stem_before)
    from spectra_datafile import write_spectra_data as _write_spectra_data
    from derived import payload_with_derived as _payload_with_derived


class SpectraJsonError(Exception):
    """Base class for spectra-JSON parser failures.  Catch this when
    the caller wants "any parse problem"; catch the specific
    subclasses below when the failure mode matters (live-watch
    poller distinguishes "file not yet written" from "file is wrong
    shape", for instance)."""


class SpectraJsonUnreadable(SpectraJsonError, FileRefused):
    """A RESULT FILE THAT IS THERE AND DOES NOT READ -- not JSON, below its
    floor or of no version (`spectra.results.FAMILY`), a field that does
    not read: a file its reader cannot read, carrying the mark the two edges
    say
    (`persist.FileRefused`, `execution/job-contracts.md` § 6.1).  A file
    not there yet (:class:`SpectraJsonNotFoundError`) is no file's refusal
    and carries none."""


class SpectraJsonNotFoundError(SpectraJsonError, FileNotFoundError):
    """The file does not exist (yet).  Inherits
    :class:`FileNotFoundError` so existing ``except
    FileNotFoundError`` blocks keep working; the dual base lets
    callers also catch via :class:`SpectraJsonError` when they're
    handling all parse problems generically."""


class SpectraJsonMalformedError(SpectraJsonUnreadable):
    """The file exists but isn't valid JSON, isn't a JSON object at
    the top level, contains a non-standard token (``NaN`` /
    ``Infinity``), or can't be decoded as UTF-8."""


class SpectraJsonFieldError(SpectraJsonUnreadable):
    """A required field was missing / had the wrong type at the
    :meth:`SpectraResults.from_dict` reconstitution step.  Wraps
    the underlying ``KeyError`` / ``TypeError`` / ``ValueError``
    with a message that names the field path."""


# --------------------------------------------------------------------- #
#  Write entry-point                                                    #
# --------------------------------------------------------------------- #


def write_spectra_payload(payload: dict,
                          path: Union[str, "os.PathLike[str]"]) -> None:
    """Write the result to ``path`` -- ``<label>.spectra.json`` -- and, from
    the same payload, its data file ``<label>.spectra.nc`` beside it
    (`spectra.datafile.write_spectra_data`; `engines/vibration.md`
    § 6.10, part 5): one source, two files, both through the one atomic writer
    (`persist.write_bytes`).  ``path`` is named as the catalogue names the
    result (`runfiles`: the `.spectra.json` role on the run's label), and
    the data file's name follows from it; another name is refused.

    The wire-format contract every writer follows: :func:`dump_spectra_json`
    with a results object, the SIESTA run's result writer through that, and
    the PySCF
    vibration script -- importing it from ``mb_pyscf.pyz`` -- with the
    payload it builds phase by phase.

    Behaviour:

      * every derived value -- each mode's activity classes, zero-point
        amplitude and displacement, motion shares, largest zero-point move,
        reduced mass and force constant, and the ``modes_thermal`` block --
        is stated by the one derivation (`spectra.derived`), whichever engine
        built the payload;
      * a non-finite scalar anywhere in the payload raises
        :class:`ValueError` BEFORE any bytes hit disk (``engines/vibration.md``
        § 6.8: *no NaN*): what may stand as null is written so by the record
        (the orbital energies, `spectra.results.finite_or_none`), and anything
        else stops the writer;
      * the bytes are the one shape of every JSON file molbuilder writes
        (`persist.json_text`): UTF-8 without a BOM, indented, cm⁻¹ / Å
        verbatim, a trailing newline;
      * atomic, both files: a reader opening either path mid-write sees the
        prior version or the new one, never a half-written file; the data
        file states the sha256 of the JSON bytes written with it.
    """
    p = Path(os.fspath(path))
    role = _role_of(p.name)
    if role != ROLE_SPECTRA:
        raise ValueError(
            f"{p.name}: a vibration result is named <label>{ROLE_SPECTRA} "
            f"(runfiles.WRITTEN), and its data file follows from that name")
    label = _stem_before(p.name, ROLE_SPECTRA)

    # EVERY DERIVED VALUE, stated beside what it comes from by the one
    # derivation (`spectra.derived`, `engines/vibration.md` § 6.6,
    # `engines/vibration-record.md` § 3) -- in this writer, so every engine's
    # file states them alike at every write.
    payload = _payload_with_derived(payload)

    # THE CONTRACT'S REFUSAL (§ 6.8) of a number JSON cannot hold, where
    # every other file writes it null.
    data = _json_text(payload, refuse_non_finite=True).encode("utf-8")
    _write_bytes(p, data)
    _write_spectra_data(payload, p.with_name(_compose(label, ROLE_SPECTRA_DATA)),
                        json_sha256=_sha256_of_bytes(data),
                        label=label)


def dump_spectra_json(results: "SpectraResults",
                      path: Union[str, "os.PathLike[str]"]) -> None:
    """Write ``results`` to ``path`` -- :func:`write_spectra_payload` of its
    ``to_dict()``, so a results object and a payload built field by field
    (the PySCF script's, phase by phase) are written by the one writer."""
    write_spectra_payload(results.to_dict(), path)


# --------------------------------------------------------------------- #
#  Read entry-point                                                      #
#                                                                       #
#  The results class is imported inside each reader, from the package:  #
#  this module travels (what it loads is said at its head), and beside  #
#  a job a result is read by what it states (`stated_result`) alone.    #
# --------------------------------------------------------------------- #


def _validate_dict_to_results(d: Dict[str, Any], where: str, *,
                              label: str = "") -> "SpectraResults":
    """Shared reconstitution + error-wrapping logic -- ``d`` a payload its
    file's door has read by key (`spectra.results.FAMILY`).  ``where`` is a
    short label (path or ``"input dict"``) interpolated into the
    FieldError message so callers can tell which input failed; ``label``
    the file as every note names it (`persist.file_label`)."""
    from ..spectra.results import SpectraResults
    try:
        return SpectraResults.from_dict(d, label=label)
    except KeyError as e:
        raise SpectraJsonFieldError(
            f"{where} is missing required field {e.args[0]!r}"
        ) from e
    except (TypeError, ValueError, AttributeError) as e:
        raise _malformed(where, label, e) from e


def _malformed(where: str, label: str, exc: Exception
               ) -> "SpectraJsonFieldError":
    """A field the result's reader refused, THE FILE NAMED ONCE, by its
    label (`persist.named_once`, `persist.file_label`) -- ``where`` naming
    it for a payload read from no file (``label`` empty)."""
    return SpectraJsonFieldError(
        _named_once(label, exc) if label
        else f"{where} has a malformed field: {exc}")


def parse_spectra_json(
        path: Union[str, "os.PathLike[str]"], *,
        data: Optional[bytes] = None) -> "SpectraResults":
    """Read a ``<job>.spectra.json`` file and return a typed
    :class:`SpectraResults` -- the file's one reader: what it states
    (:func:`stated_result`, whose ``data`` this takes too), its derived
    values and its modes checked against its force constants.  On the host
    alone (`engines/vibration.md` § 6.6).  Raises as it does, and
    :class:`SpectraJsonFieldError` for a field that does not hold."""
    from ..persist import file_label
    p = os.fspath(path)
    return _validate_dict_to_results(stated_result(p, data=data), repr(p),
                                     label=file_label(p))


def stated_result(
        path: Union[str, "os.PathLike[str]"], *,
        data: Optional[bytes] = None) -> Dict[str, Any]:
    """WHAT A ``<job>.spectra.json`` STATES, its fields by their keys,
    nothing computed from them -- what a run's plugins ask of a result
    beside its job.  ``data`` the file's
    bytes where the caller has read them already -- an export, which cites
    the bytes it read by their sha256 -- read instead of the file, ``path``
    naming it in what is said.  Read by key, every version from the floor
    (`spectra.results.FAMILY`, `execution/job-contracts.md` § 6.1b): its
    rows applied and said; one below the floor, or stating no version,
    refused in the family's words, naming the file
    (:class:`SpectraJsonUnreadable`).  Raises
    :class:`SpectraJsonNotFoundError` / :class:`SpectraJsonMalformedError`
    / :class:`SpectraJsonFieldError`
    on the corresponding failure modes."""
    p = os.fspath(path)

    if data is not None:
        raw = data
    elif not os.path.exists(p):
        raise SpectraJsonNotFoundError(
            f"spectra.json not found at {p!r} (engine hasn't "
            f"written its first phase checkpoint yet, or the path "
            f"is wrong)"
        )
    else:
        try:
            with open(p, "rb") as fh:
                raw = fh.read()
        except OSError as e:
            raise SpectraJsonError(f"failed to read {p!r}: {e}") from e

    # THE ONE RECORD READER (`persist.object_of`): one JSON object, its
    # text UTF-8 -- and no number JSON cannot hold: the writer refuses one
    # before the file is written (`engines/vibration.md` § 6.8), and a file
    # that holds one anyway is refused here by name.
    try:
        d = _object_of(raw, refuse_non_finite=True)
    except ValueError as e:
        raise SpectraJsonMalformedError(f"{p!r}: {e}") from e

    # READ BY KEY (`execution/job-contracts.md` § 6.1b), as the data file's
    # door reads its payload (`spectra.datafile.read_spectra_data`).
    try:                                    # inside molbuilder
        from ..persist import ActingRefused, by_key, file_label
        from ..spectra.results import FAMILY
    except ImportError:                     # beside a job, in a bundle
        from persist import (ActingRefused, by_key,  # type: ignore[no-redef]
                             file_label)
        from results import FAMILY  # type: ignore[no-redef]
    label = file_label(p)
    try:
        d = by_key(d, FAMILY, label=label, error=SpectraJsonUnreadable)
    except ActingRefused:
        # AN ACTING VERB'S REFUSAL is said as it is, naming the file.
        raise
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        raise _malformed(repr(p), label, e) from e
    return d


def result_role_of(path: Union[str, "os.PathLike[str]"]) -> Optional[str]:
    """WHICH OF A VIBRATION RESULT'S TWO FILES ``path`` names, by the role
    its name has (`runfiles.WRITTEN`): ``ROLE_SPECTRA``
    (``<label>.spectra.json``), ``ROLE_SPECTRA_DATA`` (its data file
    ``<label>.spectra.nc``), ``None`` for another name -- the one place the
    two are told apart, which :func:`read_vibration_result`,
    :func:`result_sha256_of` and the vibration door ask."""
    role = _role_of(Path(os.fspath(path)).name)
    return role if role in (ROLE_SPECTRA, ROLE_SPECTRA_DATA) else None


#: A VIBRATION RESULT'S TWO FILES IN WORDS (:func:`result_role_of`'s two
#: roles) -- what a name that is neither is refused with here, and what the
#: vibration door names as the result file a vibration is read from
#: (`vibration_frames.TWO_FORMS`).
RESULT_FORMS = (f"<label>{ROLE_SPECTRA}, or its data file "
                f"<label>{ROLE_SPECTRA_DATA}")


def _not_a_result(p: Path) -> "SpectraJsonError":
    return SpectraJsonError(f"{p.name}: a vibration result is {RESULT_FORMS}")


def read_vibration_result(path: Union[str, "os.PathLike[str]"]
                          ) -> "SpectraResults":
    """A vibration result from either of its two files, by the role its name
    has (`runfiles.WRITTEN`): ``<label>.spectra.json`` through
    :func:`parse_spectra_json`, its data file ``<label>.spectra.nc`` through
    the data file's reader (`spectra.datafile.read_spectra_data`) into the
    same typed result -- one answer whichever a person points at
    (`engines/vibration-record.md` § 6).  Another name is refused."""
    p = Path(os.fspath(path))
    role = result_role_of(p)
    if role == ROLE_SPECTRA:
        return parse_spectra_json(p)
    if role == ROLE_SPECTRA_DATA:
        from ..spectra.datafile import read_spectra_data
        if not p.is_file():
            raise SpectraJsonNotFoundError(f"no data file at {str(p)!r}")
        from ..persist import file_label
        return _validate_dict_to_results(read_spectra_data(p), repr(str(p)),
                                         label=f"{file_label(p)}'s result")
    raise _not_a_result(p)


def result_sha256_of(path: Union[str, "os.PathLike[str]"]) -> str:
    """THE RESULT JSON'S SHA256, whichever of its two files ``path`` is
    (`engines/vibration-frames.md` § 1): ``<label>.spectra.json``'s own
    bytes', or the sha256 its data file ``<label>.spectra.nc`` states of the
    JSON written with it (`spectra.datafile.json_sha256_of`) -- one answer
    either way, the frame sets' ``vibration_result_sha256``.  Another name
    is refused, as :func:`read_vibration_result` refuses it."""
    p = Path(os.fspath(path))
    role = result_role_of(p)
    if role == ROLE_SPECTRA:
        if not p.is_file():
            raise SpectraJsonNotFoundError(f"no result at {str(p)!r}")
        return _sha256_of_bytes(p.read_bytes())
    if role == ROLE_SPECTRA_DATA:
        from ..spectra.datafile import json_sha256_of
        if not p.is_file():
            raise SpectraJsonNotFoundError(f"no data file at {str(p)!r}")
        return json_sha256_of(p)
    raise _not_a_result(p)


__all__ = [
    "RESULT_FORMS",
    "result_role_of",
    "result_sha256_of",
    "write_spectra_payload",
    "dump_spectra_json",
    "parse_spectra_json",
    "stated_result",
    "read_vibration_result",
    "SpectraJsonError",
    "SpectraJsonUnreadable",
    "SpectraJsonNotFoundError",
    "SpectraJsonMalformedError",
    "SpectraJsonFieldError",
]


#: WHAT THIS MODULE NEEDS BESIDE IT in a job's bundle -- the modules it
#: imports there by their bare names (`runwrap.bundle_members`).
TRAVELS_WITH = ("molbuilder.persist",
                "molbuilder.runfiles",
                "molbuilder.spectra.datafile",
                "molbuilder.spectra.derived",
                "molbuilder.spectra.results")


#: ITS NAME BESIDE A JOB (`runwrap.bundle_members`): its last name,
#: ``spectra``, is several modules' (validation's, the parsers', the page's
#: route), so it travels under the one it has always had.
TRAVELS_AS = "spectra_sidecar"
