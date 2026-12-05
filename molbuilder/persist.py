"""Versioned-document helpers — the shared ``molbuilder/<name>@<major>``
schema convention + JSON IO (`execution/job-contracts.md` § 6).

The one place the major-version check lives, for every persisted artifact,
and the one mark every reader's refusal of a file carries
(:class:`FileRefused`), which the command line and the web server say at
their edge (`job-contracts.md` § 6.1).

L1: the standard library and `runfiles` (the catalogue's temp name, the
lowest floor), so any layer may use it; it travels beside a job with
`runfiles` (:data:`TRAVELS_WITH`).
"""

from __future__ import annotations

import difflib
import json
import math
import numbers
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, NoReturn, Optional, Sequence


#: What travels beside a job with this module (`execution/architecture.md`
#: § 3.3): the catalogue its temp name is read from.
TRAVELS_WITH = ("molbuilder.runfiles",)


def utc_iso(epoch: float) -> str:
    """An instant to the millisecond: ISO-8601 in UTC, ``Z`` for the zone
    -- how a parse result's ``parsed_at``, a run status's
    ``last_change_at``, the job door's past-wall words and TBtrans's
    ``estimated_at`` spell it (`model/parse.md` § 2).  A run's records are
    stamped by their own clock, to the second (`runrecord.stamp`)."""
    from datetime import datetime, timezone
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat(
        timespec="milliseconds").replace("+00:00", "Z")


def schema_major(schema: str) -> str:
    """The major token of a ``molbuilder/<name>@<major>`` string, or ``""``
    when there is no ``@`` (so a bare/garbage value never matches a real
    major).

    A dotted version keeps only what precedes the first dot, so ``@1.4``
    has major ``1``.  ``job-contracts.md`` § 6.1 states the rule the whole
    convention rests on -- *"checked major-only, tolerating same-major minor
    bumps, rejecting a different major"*.
    """
    s = str(schema or "")
    if "@" not in s:
        return ""
    return s.rsplit("@", 1)[-1].split(".", 1)[0]


def schema_name(schema: str) -> str:
    """The name half of ``molbuilder/<name>@<major>`` -- everything before
    the last ``@``, or ``""`` when there is no ``@`` (so a bare/garbage
    value never matches a real name)."""
    s = str(schema or "")
    if "@" not in s:
        return ""
    return s.rsplit("@", 1)[0]


class FileRefused(Exception):
    """THE ONE MARK OF A FILE MOLBUILDER KEEPS THAT ITS READER CANNOT READ
    -- a version it does not read, or a content -- refused in words: what it
    found, what this molbuilder reads, and the way on, its family's
    (`execution/job-contracts.md` § 6.1).  Every reader's own refusal type
    carries it beside its own base, and the two edges say it -- the command
    line as ``Error: <the words>``, exit 1; the web server as a 400 -- so no
    command and no page dies of a file it cannot read, one added later
    included.

    A MIXIN, never a :class:`ValueError` itself: were it one, a refusal
    whose own type is an ``Exception`` (a parser's, a checkpoint's) would
    newly fall into every ``except ValueError`` a door keeps for its own
    answers, and change what that door says."""


class RecordUnreadable(ValueError, FileRefused):
    """A RECORD THAT DOES NOT READ -- not UTF-8, not JSON, not one object
    (:func:`object_of`), or refused by its reader's kit
    (:meth:`RecordRefusals.refuse`, :func:`check_keys`): a
    :class:`ValueError`, as every reader's refusal of a record was, and
    marked."""


class SchemaMismatch(RecordUnreadable):
    """A file of another schema, or of a major its reader does not read
    (:func:`check_schema`)."""


#: THE WAY ON FOR A FILE A LATER MOLBUILDER WROTE, every family's
#: (`job-contracts.md` § 6.1, *The versions' words*) -- said by
#: :func:`check_schema` and by the two bare-integer versions' readers.
LATER_WAY = "open it with the molbuilder that wrote it"

#: WHAT A FILE NAMING A SCHEMA ITS READER DOES NOT READ, UNDER ANY NAME, IS
#: called (`job-contracts.md` § 6.1, *The versions' words*): the one name
#: :func:`check_schema` says it by -- never a "kind", which is a
#: calculation's, nor a "family", which is the way on's.
ANOTHER_SCHEMA = "a file of another schema"


def written_later(got: str, want) -> bool:
    """Whether ``got`` names an artifact of ``want`` -- one schema, or every
    one its reader reads -- at a major numerically greater than every major
    its reader reads of it: a file a later molbuilder than this one wrote,
    whose way on is that molbuilder (:func:`check_schema`)."""
    wants = [want] if isinstance(want, str) else list(want)
    majors = [schema_major(w) for w in wants
              if schema_name(w) == schema_name(got)]
    try:
        return bool(majors) and all(int(schema_major(got)) > int(m)
                                    for m in majors)
    except ValueError:
        return False


def check_schema(got: str, want, *, label: str = "", error=SchemaMismatch,
                 way: str = "", former: Sequence[str] = ()) -> None:
    """Raise ``error`` (:class:`SchemaMismatch`) unless ``got`` names the
    SAME artifact at the same major as ``want`` -- one schema, or every one
    its reader reads (a data file's reader reads its own version, and an
    older one only where it translates it, `model/datafiles.md` § 3a) -- tolerating same-major minor bumps,
    rejecting a different major.  ``label`` prefixes the message so the
    artifact is obvious; ``way`` is the way on, its family's, said after it
    (a data file written again by its command); ``former``, the names the
    reader's own artifact was written under before it was renamed (a
    data file's reader states them, `stepsdata.FORMER_SCHEMA_NAMES`), each
    of them an older version of the reader's own.  A caller that passes
    ``error`` passes a class carrying :class:`FileRefused`.

    THE VERSIONS' WORDS (`job-contracts.md` § 6.1): each says what it found
    and what this molbuilder reads.  An OLDER major of the same artifact,
    or a file under one of its former names, then says the way on, its
    family's; a LATER major (:func:`written_later`) says a later molbuilder
    than this one wrote it, to be opened with that one; a file of another
    schema (:data:`ANOTHER_SCHEMA`) is named so, and a file naming no
    schema says so -- neither told a way on, which would send a person to
    remake a file the reader does not read, or a newer molbuilder's with an
    older one.

    The single enforcement point for the schema convention, every record's
    and every data file's.  The NAME half is what says which artifact this
    is: comparing majors alone, any ``@1`` artifact would parse as any
    other, and ``task.json`` handed to the Environment reader would sail
    through the gate and fail later."""
    wants = [want] if isinstance(want, str) else list(want)
    if any(schema_name(got) == schema_name(w)
           and schema_major(got) == schema_major(w) for w in wants):
        return
    prefix = f"{label} " if label else ""
    reads = ", ".join(f"{schema_name(w)}@{schema_major(w)}" for w in wants)
    if written_later(got, wants):
        raise error(f"{prefix}schema mismatch: it says {got!r}, written by a "
                    f"later molbuilder than this one -- this molbuilder "
                    f"reads {reads} -- {LATER_WAY}.")
    if not got:
        raise error(f"{prefix}schema mismatch: it names no schema, this "
                    f"molbuilder reads {reads}.")
    own = {schema_name(w) for w in wants} | set(former)
    if schema_name(got) not in own:
        raise error(f"{prefix}schema mismatch: it says {got!r}, "
                    f"{ANOTHER_SCHEMA} -- this molbuilder reads {reads}.")
    # AN OLDER MAJOR: the artifact's own name -- or a name it was written
    # under before -- at a major a molbuilder wrote: a number, neither one
    # read nor a later one (both answered above).
    older = schema_major(got).isdigit()
    raise error(f"{prefix}schema mismatch: it says {got!r}, this molbuilder "
                f"reads {reads}"
                + (f" -- {way}" if way and older else "") + ".")


class RecordRefusals:
    """THE REFUSALS A RECORD'S READER SAYS -- each prefixed with what is
    read (``source``: the file by default, or what a caller sets for one
    read, the body a page sent) and where in it.  One kit, so the
    description's reader and the job request's word a refusal alike."""

    def __init__(self, name: str, default: str) -> None:
        import contextvars
        self.source: "contextvars.ContextVar[str]" = contextvars.ContextVar(
            name, default=default)

    def refuse(self, msg: str, *, where: str = "") -> NoReturn:
        raise RecordUnreadable(
            f"{self.source.get()}{': ' + where if where else ''}: {msg}")

    def as_object(self, value: Any, *, where: str) -> Mapping[str, Any]:
        """A non-object where the record specifies one, refused SAYING so --
        without it the key check iterates a string's characters and reports
        ``unknown key 's'`` for ``"engine": "siesta"``, true and useless to a
        person hand-editing the file."""
        if not isinstance(value, Mapping):
            self.refuse(f"expected an object, got {type(value).__name__}",
                        where=where)
        return value

    def refuse_unknown_keys(self, obj: Mapping[str, Any], allowed, *,
                            where: str, note: str = "") -> None:
        """An unknown key refused, not ignored (:func:`unknown_keys`): an
        ignored key is a record quietly different from the one written.
        ``note`` says where it belongs when it is close to no known key --
        *unknown* is true but useless when the name is a real setting that
        belongs in a different block."""
        said = unknown_keys(obj, allowed, note)
        if said:
            self.refuse(said, where=where)


def unknown_keys(obj, allowed, note: str = "", *,
                 list_known: bool = True) -> Optional[str]:
    """THE ONE REFUSAL OF A RECORD'S UNKNOWN KEYS, in words
    (`execution/job-contracts.md` § 6.1) -- every key of ``obj`` not in
    ``allowed``, as the file holds them, each with the known key it is close
    to, then the keys it may hold -- an unordered set of them sorted, so the
    words are the same each run -- and, when one is close to none, where it
    belongs (``note``); ``None`` when every key is known.  ``list_known``
    false leaves the known keys out, for a vocabulary too long to read in a
    refusal -- a calculation's settings (`template.why_not_items`).  For a
    reader that refuses an unknown key rather than ignoring it: an ignored
    key is a file quietly different from the one written."""
    unknown = [k for k in obj if k not in allowed]
    if not unknown:
        return None
    names = (sorted(map(str, allowed))
             if isinstance(allowed, (set, frozenset)) else
             [str(a) for a in allowed])

    def near(key):
        got = difflib.get_close_matches(str(key), names, n=1, cutoff=0.7)
        return got[0] if got else None

    said = [(k, near(k)) for k in unknown]
    return (f"unknown key{'s' if len(unknown) > 1 else ''} "
            + ", ".join(f"{k!r}" + (f" (did you mean {n!r}?)" if n else "")
                        for k, n in said)
            + (f" -- known keys: {', '.join(names)}" if list_known else "")
            + (note if any(n is None for _, n in said) else ""))


def check_keys(what: str, d, known, *, needed=None) -> None:
    """A record's keys against ``known``, the keys its reader reads: one
    not there is refused naming the known ones, and one of ``needed``
    (every known key, unless said) left out is refused -- a
    :class:`RecordUnreadable` prefixed ``what``: a record that does not
    read, never read past.  Asked by the readers that hold every key they
    read (`jobset.model`, `bench.result`, `spectra.results`)."""
    said = unknown_keys(d, known)
    if said:
        raise RecordUnreadable(f"{what}: {said}")
    gaps = [k for k in (known if needed is None else needed) if k not in d]
    if gaps:
        raise RecordUnreadable(
            f"{what}: no {', '.join(repr(k) for k in gaps)}")


def unread_words(exc: ValueError) -> str:
    """What is wrong with a file :func:`read_json` could not read, for a refusal
    that names it -- one sentence on every surface -- with the way out where
    there is one."""
    if isinstance(exc, UnicodeDecodeError):
        return (f"not UTF-8 text ({exc.reason} at byte {exc.start}) -- save it "
                f"as UTF-8")
    return f"invalid JSON ({exc})"


def read_shipped(loader, module_file: str, path) -> bytes:
    """A DATA FILE SHIPPED WITH A MODULE -- in the package's data folder, or
    beside the module in its bundle (a ``TRAVELS_DATA`` member) -- read
    through the module's ``loader``, which serves a zip member and a plain
    file alike (`run-reports.md` § 4.1c).  A file beside the module is named
    from ``module_file`` as the loader spells it: a zip importer keeps the
    bundle's path as it stood on ``sys.path`` (``./mb_monitor.pyz``), and
    finds no member under a path `Path` has normalised."""
    here = os.path.dirname(module_file)
    path = Path(path)
    return loader.get_data(os.path.join(here, path.name)
                           if path.parent == Path(here) else str(path))


def text_of(data: bytes) -> str:
    """A file's bytes as text -- UTF-8, as the one writer writes it
    (:func:`json_text`); a byte-order mark is read past, since it says nothing
    of what a file holds (`job-contracts.md` § 6.1).  Bytes that are not
    UTF-8 raise :class:`UnicodeDecodeError`, a :class:`ValueError`.  The
    decode of a record's bytes (:func:`read_json`) and of what a prep plan
    holds (`jobset.planned.Plan.read_text`), so a prep reads a file as the
    disk's reader does."""
    return data.decode("utf-8-sig")


def json_of(data: bytes, *, refuse_non_finite: bool = False) -> Any:
    """A JSON document's bytes, parsed (:func:`text_of`); text that is not
    JSON raises :class:`json.JSONDecodeError`, a :class:`ValueError`.
    ``refuse_non_finite`` refuses a number JSON cannot hold -- ``NaN``,
    ``Infinity``, a literal that overflows to one (``1e500``) -- as a
    :class:`ValueError` naming it: a record whose readers downstream (a
    browser, jq) reject one (:func:`json_text` writes none)."""
    if not refuse_non_finite:
        return json.loads(text_of(data))
    return json.loads(text_of(data), parse_constant=_non_finite_refused,
                      parse_float=_finite_float)


def _non_finite_refused(token: str):
    raise ValueError(f"the non-finite number {token!r}, which JSON cannot "
                     f"hold")


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"the number {text!r}, which overflows to "
                         f"{value!r}, which JSON cannot hold")
    return value


def read_json(path) -> Any:
    """Read + parse a JSON file, by :func:`json_of`."""
    return json_of(Path(path).read_bytes())


def object_of(data: bytes, *, schema: Optional[str] = None,
              refuse_non_finite: bool = False) -> dict:
    """A RECORD's bytes: one JSON object (:func:`json_of`) -- any other
    value refused, never a reader's crash on the value it did not expect --
    and, given ``schema``, the artifact it names at that major
    (:func:`check_schema`).  Every way it does not read is a
    :class:`RecordUnreadable` in words -- text that is not UTF-8 or not
    JSON as :func:`unread_words` says it, its schema a
    :class:`SchemaMismatch`; the reader that asked names the file and the
    way out.  The core of :func:`read_object`
    and of a prep plan's (`jobset.planned.Plan.read_object`), so a record
    reads one way from the disk and through a plan.  ``refuse_non_finite``:
    a number JSON cannot hold refused too (:func:`json_of`), as the writer's
    switch of the same name refuses it (:func:`json_text`)."""
    try:
        obj = json_of(data, refuse_non_finite=refuse_non_finite)
    except ValueError as exc:
        raise RecordUnreadable(unread_words(exc)) from exc
    if not isinstance(obj, dict):
        raise RecordUnreadable("not a JSON object")
    if schema is not None:
        check_schema(obj.get("schema"), schema)
    return obj


def read_object(path, *, schema: Optional[str] = None) -> dict:
    """A RECORD FILE, read by :func:`object_of`: one JSON object, of
    ``schema`` when one is named."""
    return object_of(Path(path).read_bytes(), schema=schema)


def stage_bytes(target, data: bytes, *, mode: Optional[int] = None,
                sync: bool = False) -> Path:
    """``data`` written to a UNIQUE temp beside ``target`` -- :func:`write_bytes`'
    first half, and the whole of a writer that puts several files in place
    together (a structure's pair, `workingcopy_structure`): each staged, then
    each renamed.  Its mode is ``mode``, else the target's own, else 0644;
    ``sync`` flushes it to the disk before it is returned -- a filesystem
    that refuses (tmpfs on some kernels) still has the bytes before the
    rename.  The caller renames it into place or removes it."""
    target = Path(target)
    if mode is None:
        try:
            mode = target.stat().st_mode & 0o777
        except OSError:
            mode = 0o644
    try:                                    # inside molbuilder
        from .runfiles import TEMP_JOIN, TEMP_SUFFIX
    except ImportError:                     # beside the job: it travels too
        from runfiles import TEMP_JOIN, TEMP_SUFFIX  # type: ignore[no-redef]
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent),
                                    prefix=target.name + TEMP_JOIN,
                                    suffix=TEMP_SUFFIX)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            if sync:
                handle.flush()
                try:
                    os.fsync(handle.fileno())
                except OSError:
                    pass
        os.chmod(tmp, mode)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    return tmp


def write_bytes(target, data: bytes, *, mode: Optional[int] = None,
                exclusive: bool = False, sync: bool = False,
                plan=None) -> Path:
    """Write via a **unique** temp + ``os.replace`` — the one writer
    (`checkpoint._atomic_write_bytes` delegates here).

    Two properties: a reader never sees a partial file, and **two writers
    never collide**.  A DERIVED temp name (``<target>.tmp``) is the trap `checkpointing.md` § 6
    names: two concurrent writers agree on one temp path, one renames it into
    place, and the other's ``os.replace`` either fails on a file that is no
    longer there or — worse — installs the other writer's half-written bytes.
    A unique name reduces the shared moment to the rename itself, which is
    atomic and where last-writer-wins is the right answer.

    **The temp is staged beside its target, always**, so the one rename
    stays inside one directory: a rename across directories is refused by
    some filesystems molbuilder runs on (Sol's `/scratch` refused the one
    molbuilder made, 2026-10-20).  A crash between write and rename leaves
    the unique temp behind as inert litter beside its target (a derived name
    would also poison the NEXT writer), and a checkpoint saves it as any
    file in the folder (`checkpointing.md` S1).

    ``mkstemp`` creates 0600, which is not what a shared artifact should end
    up as, so BY DEFAULT the mode is the target's own if it already exists and
    0644 if it does not — what an ordinary create under a normal umask gives.

    **``mode`` is how a CREDENTIAL is written** (`configuration.md` § 2.3).
    Pass ``0o600`` and the widening above is skipped: ``mkstemp`` already made
    the file owner-only, so there is no moment at any other mode at all, the
    target is never opened for writing — a crash cannot leave a truncated
    secret — and a symlink planted at the path is REPLACED rather than
    followed.

    **``exclusive`` is for a file that must never be REPLACED** -- it creates
    the name or raises ``FileExistsError``, and the caller reads back what is
    already there.  Last-writer-wins is right for an artifact a person is
    re-saving; it is wrong for the session key, where replacing the file logs
    out everyone signed in.  A parameter rather than a second writer, because a
    second writer is what § 2.3 was written to stop.  The rename becomes
    ``os.link``, which is equally atomic, does not follow a symlink planted at
    the target, and fails rather than clobbers.  It is a LINK, which cannot
    cross a filesystem -- and never has to, the temp being beside its
    target.

    ``sync`` flushes the bytes to the disk before the rename
    (:func:`stage_bytes`) -- a structure's files, which a crash must not
    leave holding nothing.

    ``plan`` -- a `jobset.planned.Plan`: a prep's, or launch's writes --
    takes the bytes instead of the disk: held there, and written by this function when the plan is
    carried out (`job-contracts.md` § 6.1).  ``exclusive`` and ``sync`` are
    the disk's: asked with a plan, which can hold neither, they are refused.
    """
    if plan is not None:
        if exclusive or sync:
            raise TypeError("exclusive and sync are the disk's; a plan "
                            "holds neither")
        return plan.bytes(target, data, mode=mode)
    target = Path(target)
    tmp = stage_bytes(target, data, mode=mode, sync=sync)
    try:
        if exclusive:
            # CREATES the name or fails; never replaces.  `os.replace` below
            # would silently destroy the file this call was told not to touch.
            os.link(str(tmp), str(target))
        else:
            os.replace(tmp, target)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    if exclusive:
        # `os.link` leaves the temp behind under its own name -- it is a
        # second link to the same inode, not a rename.  Unlinking it after the
        # target exists cannot lose the data.
        try:
            tmp.unlink()
        except OSError:
            pass
    return target


def json_safe(obj: Any) -> Any:
    """``obj`` with every number JSON cannot hold -- NaN, an infinity --
    as ``None``: *not stated*.  A reader decodes a Fortran field the engine
    overflowed as NaN so the rest of its row survives
    (`siesta_grammar.fortran_float`); JSON has no NaN, and a strict reader
    -- a browser's ``JSON.parse`` -- refuses the token, so on the way out
    it is the null every JSON reader takes, and a plot draws it as a gap.
    THE ONE RULE: both JSON doors ask it (:func:`json_text` for a file, the
    app's JSON provider for a route), the trajectory's wire form asks it,
    and so does a reader that reasons on an engine's numbers before they
    leave (the transport record).  Numpy's scalars and arrays are numbers
    too (``float32`` is no ``float``), walked without importing numpy."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, numbers.Real) and not isinstance(obj, (bool, int)):
        try:
            return obj if math.isfinite(float(obj)) else None
        except (TypeError, ValueError, OverflowError):
            return obj
    if hasattr(obj, "tolist") and not isinstance(obj, (str, bytes)):
        try:
            return json_safe(obj.tolist())
        except (TypeError, ValueError):
            return obj
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [json_safe(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(json_safe(v) for v in obj)
    return obj


def json_text(obj: Any, *, refuse_non_finite: bool = False) -> str:
    """THE byte shape of every JSON artifact this package writes —
    pretty, 2-space indent, trailing newline, a character beyond ASCII
    written as itself (`Å`, a region label's `α`, never ``\\u00c5``), and
    JSON a browser reads (:func:`json_safe`).  One spelling:
    :func:`write_json` writes it to disk, and a surface that hands the
    text to another writer reads it from here, so the two roads cannot
    produce different bytes.

    A number JSON cannot hold is written ``null`` (:func:`json_safe`) -- or,
    with ``refuse_non_finite``, refused with :class:`ValueError` before any
    text is made, for a format whose contract refuses it (the spectra file,
    the structure sidecar; `job-contracts.md` § 6.1)."""
    def dumped(value):
        return json.dumps(value, indent=2, ensure_ascii=False,
                          allow_nan=False) + "\n"
    # The walk only when it is needed: almost every artifact holds no
    # number JSON cannot hold, and `allow_nan=False` says when one does.
    try:
        return dumped(obj)
    except ValueError:
        if refuse_non_finite:
            raise
        return dumped(json_safe(obj))


def write_json(path, obj: Any, *, mode: Optional[int] = None,
               plan=None) -> Path:
    """Write ``obj`` as pretty JSON (:func:`json_text`), atomically and
    collision-safely via :func:`write_bytes`.  Serialisation happens
    BEFORE the temp file exists, so an unserialisable object fails
    clean — no temp created, the target untouched.  Returns the path.

    ``mode`` is :func:`write_bytes`'s own: how a JSON file that carries a
    credential is written ``0600`` from its first byte (`configuration.md`
    § 2.3, *"privacy is a PARAMETER of the one writer"*).  A parameter the
    rule names has to exist on every door; so does ``plan``, which holds the
    same bytes until the plan is carried out.
    """
    data = json_text(obj).encode("utf-8")
    return write_bytes(path, data, mode=mode, plan=plan)


def sha256_of(path) -> str:
    """The sha256 of the file at ``path``, hex -- the one digest a record
    states of a file it names (a run of points' index: each call's deck
    and coordinates, `engines/vibration.md` § 5.11, part 7), and a checkpoint
    of what it stores.  Read in chunks: the files a checkpoint stores are the
    large ones, and a folder of density matrices would otherwise need as much
    memory as it needs disk."""
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_of_bytes(data: bytes) -> str:
    """:func:`sha256_of` of bytes already read -- the digest of exactly
    what a reader holds."""
    import hashlib
    return hashlib.sha256(data).hexdigest()


__all__ = ["schema_major", "schema_name", "check_schema", "check_keys",
           "LATER_WAY", "ANOTHER_SCHEMA", "written_later", "FileRefused",
           "RecordUnreadable",
           "SchemaMismatch", "RecordRefusals",
           "read_json", "object_of", "read_object", "unread_words",
           "unknown_keys",
           "json_text", "write_json", "stage_bytes", "write_bytes",
           "sha256_of", "sha256_of_bytes"]
