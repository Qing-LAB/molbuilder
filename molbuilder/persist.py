"""Versioned-document helpers — the shared ``molbuilder/<name>@<major>``
schema convention + JSON IO (`execution/job-contracts.md` § 6).

The one place a file's version is read, for every persisted artifact -- and
the reading by key every reader asks, a version a note
(`job-contracts.md` § 6.1b: :class:`Family`, :func:`by_key`, :func:`said`,
:func:`acting`) -- and the one mark every reader's refusal of a file carries
(:class:`FileRefused`), which the command line and the web server say at
their edge (`job-contracts.md` § 6.1).

L1: the standard library and `runfiles` (the catalogue's temp name, the
lowest floor), so any layer may use it; it travels beside a job with
`runfiles` (:data:`TRAVELS_WITH`).
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import difflib
import json
import math
import numbers
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import (Any, Callable, Mapping, NoReturn, Optional, Sequence,
                    Tuple, Union)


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

    A major names a version of the file's keys, each read by key at any
    major (`job-contracts.md` § 6.1b).
    """
    s = str(schema or "")
    if "@" not in s:
        return ""
    return s.rsplit("@", 1)[-1]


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
    -- not what it says, or, to an acting verb, not holding what it needs --
    refused in words: what it found, and the way on
    (`execution/job-contracts.md` § 6.1, § 6.1b).  Every reader's own refusal type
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
    """A file of another schema, or naming none -- and, acting, one a later
    molbuilder wrote (:func:`check_schema`)."""


#: THE WAY ON FOR A FILE A LATER MOLBUILDER WROTE, refused at an acting
#: verb (`job-contracts.md` § 6.1b) -- every family's, said by
#: :func:`check_schema` and :meth:`Family.written`.
LATER_WAY = "open it with the molbuilder that wrote it"

#: WHAT A FILE NAMING A SCHEMA ITS READER DOES NOT READ, UNDER ANY NAME, IS
#: called (`job-contracts.md` § 6.1b): the one name :func:`check_schema`
#: says it by -- never a "kind", which is a calculation's, nor a "family",
#: which is the way on's.
ANOTHER_SCHEMA = "a file of another schema"

#: THE DATA FILES' FLOOR (`job-contracts.md` § 6.1b, *the floor*): one
#: written before this release is not read -- on 2026-11-16 every data
#: file's layout and names took their present form.  A file whose own layout
#: changed at another time declares its own (`Family.oldest`).
FLOOR = "2.72.3"


class ReadNote(UserWarning):
    """A NOTE A READER SAYS OF A FILE IT READ -- its version, a key it does
    not know, a key absent, a key whose meaning changed since
    (`execution/job-contracts.md` § 6.1b): the warning a script or a
    notebook sees where no edge collects the notes (:func:`said`)."""


class ActingRefused(RecordUnreadable):
    """WHAT AN ACTING VERB NEEDS OF A FILE, AND THE FILE DOES NOT HOLD --
    a version a later molbuilder wrote, a needed key missing, a key not
    retired that its reader does not know, a key a row leaves out
    (`execution/job-contracts.md` § 6.1b) -- naming the file, the key and
    the way on.  A :class:`RecordUnreadable`, so the edges say it as every
    file refusal."""


#: THE NOTES OF WHAT IS BEING READ, where an edge collects them
#: (:func:`notes`): one list a request, one a command.
_NOTES: "contextvars.ContextVar[Optional[list]]" = contextvars.ContextVar(
    "molbuilder_read_notes", default=None)
#: THE ACTING VERB READING, BY ITS NAME (:func:`acting`): ``describe``,
#: ``prep``, ``launch``, ``probe`` -- ``""`` where none is: reading, the
#: default.
_ACTING: "contextvars.ContextVar[str]" = contextvars.ContextVar(
    "molbuilder_acting", default="")


def said(words: str) -> None:
    """SAY ONE NOTE OF A FILE READ -- the one way a reader says one
    (`job-contracts.md` § 6.1b): into the notes an edge collects
    (:func:`notes`) -- each once -- or, with none open, as a
    :class:`ReadNote` warning, which a notebook shows under its cell."""
    got = _NOTES.get()
    if got is None:
        import warnings
        warnings.warn(words, ReadNote, stacklevel=2)
    elif words not in got:
        got.append(words)


@contextlib.contextmanager
def notes():
    """COLLECT THE NOTES SAID WHILE IT IS OPEN -- an edge's: the web
    server's, one a request; the command line's, one a command.  Opened
    inside one already open, the same list: the outer edge says them."""
    got = _NOTES.get()
    if got is not None:
        yield got
        return
    token = _NOTES.set([])
    try:
        yield _NOTES.get()
    finally:
        _NOTES.reset(token)


@contextlib.contextmanager
def unsaid(scratch: Path):
    """NOTES OF A SCRATCH COPY NOT SAID -- a folder molbuilder writes for
    itself, to read once and remove (a transport extension's plan alone,
    `transport.describe`): a note said while it is open that names a file
    in ``scratch`` is dropped -- it names a folder the person never sees,
    and the file it was copied from says its own when it is read.  Every
    other note is said as ever."""
    got = _NOTES.get()
    if got is None:
        yield
        return
    before = len(got)
    try:
        yield
    finally:
        got[before:] = [n for n in got[before:] if Path(scratch).name not in n]


@contextlib.contextmanager
def acting(verb: str):
    """THE READING OF AN ACTING VERB, by its name -- ``describe``, ``prep``,
    ``launch``, ``probe`` (`job-contracts.md` § 6.1b): inside it every
    reader refuses what acting needs and the file does not hold
    (:class:`ActingRefused`); outside, reading never refuses over a
    version."""
    token = _ACTING.set(str(verb))
    try:
        yield
    finally:
        _ACTING.reset(token)


@contextlib.contextmanager
def reading():
    """READING INSIDE AN ACTING VERB -- a record the verb only compares or
    replaces (Task setup's Save, the description and plan already on disk):
    read as every door that reads reads it, said, never refused
    (`job-contracts.md` § 6.1b, *Acting*: a key a verb does not use never
    stops it)."""
    with acting(""):
        yield


def is_acting() -> bool:
    """Whether an acting verb is reading (:func:`acting`)."""
    return bool(_ACTING.get())


def acting_verb() -> str:
    """The acting verb reading -- ``""`` where none is (:func:`acting`)."""
    return _ACTING.get()


@dataclass(frozen=True)
class Written:
    """THE VERSION A FILE STATES, against its reader's family
    (`job-contracts.md` § 6.1b): as stated -- ``molbuilder/x@1``, or a
    whole number -- its major, the family's current one."""
    stated: str
    major: Optional[int]
    current: int
    #: The molbuilder that wrote the file, where the family names the key
    #: that states it (:attr:`Family.written_by_key`), else ``None``.
    by: Optional[str] = None
    #: The release since which every file of its family states its writer
    #: (:attr:`Family.written_by_since`): a file stating none was written
    #: before it.
    written_by_since: Optional[str] = None
    #: The record saved with it whose date stands for its own where it
    #: states none (:attr:`Family.dated_by`), a key of :attr:`given`.
    dated_by: Optional[str] = None
    #: What each record saved with it states (:func:`by_key`'s ``given``):
    #: a description's template, as its own :class:`Written`.
    given: Mapping[str, "Written"] = dataclasses.field(default_factory=dict)

    @property
    def older(self) -> bool:
        return self.major is not None and self.major < self.current

    @property
    def later(self) -> bool:
        return self.major is not None and self.major > self.current

    def before(self, version) -> bool:
        """Whether the file was written before ``version`` -- a major, or a
        molbuilder release (``"2.1.0"``) -- dated by its writer; a file
        stating none, by its family's declaration (`job-contracts.md`
        § 6.1b): written before :attr:`written_by_since`, so before every
        release from it on; else as the record saved with it was
        (:attr:`dated_by`).  A file nothing dates is not known to be before
        a release."""
        if not isinstance(version, str):
            return self.major is not None and self.major < version
        if self.by is not None:
            return _release(self.by) < _release(version)
        if (self.written_by_since is not None
                and _release(version) >= _release(self.written_by_since)):
            return True
        record = self.given.get(self.dated_by) if self.dated_by else None
        return record is not None and record.before(version)


#: THE KEY EVERY FILE STATES THE MOLBUILDER THAT WROTE IT UNDER
#: (`job-contracts.md` § 6.1b) -- the vibration result and the data files
#: under the name they already state it by (:data:`RESULT_WRITTEN_BY`).
WRITTEN_BY = "written_by"
#: The key the vibration result and every data file state their writer
#: under, the name they already stated it by.
RESULT_WRITTEN_BY = "molbuilder_version"


def release() -> Optional[str]:
    """THE MOLBUILDER RELEASE WRITING NOW (``"2.108.0"``) -- the package this
    module was loaded from, never imported here (beside a job this module
    travels alone, `TRAVELS_WITH`) -- or ``None`` beside a job, where it
    was loaded from no package: a record written there states none
    (`job-contracts.md` § 6.1b)."""
    import sys
    package = sys.modules.get(__package__) if __package__ else None
    got = getattr(package, "__version__", None)
    return str(got) if got else None


def written_by() -> dict:
    """``{"written_by": <release>}`` for a record's writer to spread in --
    ``{}`` beside a job (:func:`release`)."""
    got = release()
    return {WRITTEN_BY: got} if got else {}


def _release(version: str) -> tuple:
    """``"2.101.0"`` as ``(2, 101, 0)``, to compare releases."""
    return tuple(int(p) for p in str(version).split(".") if p.isdigit())


#: HOW A ROW'S KEY IS READ (:class:`KeyChange`): left out -- said, not
#: read, and refused at an acting verb -- or kept, said.  A value map, or a
#: conversion the family's module supplies, stands in their place.
LEFT_OUT = "left out"
KEPT = "read as it is"


def file_label(path) -> str:
    """WHOSE FILE A NOTE IS (`job-contracts.md` § 6.1b): its path from the
    projects tree it lies in down (`runfiles.tree_above`,
    ``A/spectrum/CO2/01_freq/run-0/CO2.spectra.json``), so the notes of two
    calculations differ and say whose they are; a file outside the tree,
    the folder it lies in and its name."""
    try:                                    # inside molbuilder
        from .runfiles import tree_above
    except ImportError:                     # beside the job: it travels too
        from runfiles import tree_above  # type: ignore[no-redef]
    p = Path(path)
    tree = tree_above(p)
    if tree is not None:
        return p.resolve().relative_to(tree).as_posix()
    return f"{p.parent.name}/{p.name}" if p.parent.name else p.name


def named_once(label: str, exc: Exception) -> str:
    """A reader's refusal of the file ``label`` names (:func:`file_label`),
    THE FILE NAMED once (`job-contracts.md` § 6.1b): its words as they are
    where they name it -- a key check's, a note's prefix -- else after its
    name."""
    words = str(exc)
    return words if words.startswith(label) else f"{label}: {words}"


def _held(value) -> str:
    """A value a file held, as a note says it: JSON's spelling where it has
    one, else its own."""
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return repr(value)


def _held_by(found, value=lambda held: held) -> str:
    """What each place found held (:func:`key_places`), for a note on a key
    not read: ``it held …`` for one, each place by where it is for
    several; ``value`` the value a place's holding stands for."""
    if len(found) == 1:
        holder, key, _where = found[0]
        return f"it held {_held(value(holder[key]))}"
    return "; ".join(f"{where} held {_held(value(holder[key]))}"
                     for holder, key, where in found)


@dataclass(frozen=True)
class Retired:
    """A KEY NO LONGER READ, and what its values decided (`job-contracts.md`
    § 6.1b, *The three answers*): said, not read, with the value it held --
    and, where the value decided the run (one outside :attr:`runs`),
    refused at an acting verb with :attr:`way`."""
    #: Why it went, when, and where that is recorded.
    why: str
    #: The values with which the run is the same without it; ``None``:
    #: every value.
    runs: Optional[Tuple[Any, ...]] = None
    #: Where it holds only for some files: a function of the file.
    when: Optional[Callable[[Mapping[str, Any]], bool]] = None
    #: The way on an acting verb's refusal names: what to state instead.
    way: str = ""
    #: Where the key holds a table, the key of it its value is under (a
    #: template's item, ``value``), or what reads its value from what it
    #: holds (a data file's variable, `ncdata.values_stated`); empty, the
    #: key's own value.
    value_at: Union[str, Callable[[Any], Any]] = ""
    #: THE RELEASE OR VERSION SINCE WHICH NO FILE HOLDS IT, as
    #: :attr:`KeyChange.since` -- a file written since holding it holds a
    #: key its reader does not know; ``None``, every file.
    since: Any = None

    def value(self, held):
        """The value ``held`` -- the key's, or its table's (:attr:`value_at`)."""
        if callable(self.value_at):
            return self.value_at(held)
        if self.value_at and isinstance(held, Mapping):
            return held.get(self.value_at)
        return held

    def decided(self, held) -> bool:
        """Whether the value ``held`` decided the run (:attr:`runs`) -- a
        blank one asks nothing, read as absent (a template's item,
        `engines/template.md` § 3), and decides nothing."""
        value = self.value(held)
        return (self.runs is not None and not _blank(value)
                and value not in self.runs)


def _blank(value) -> bool:
    """A value that holds nothing -- ``null``, or a blank item's ``""``
    (`engines/template.md` § 3: read as absent): a key holding it loses
    nothing when it is not read (`job-contracts.md` § 6.1b, *The words*)."""
    return value is None or (isinstance(value, str) and value == "")


@dataclass(frozen=True)
class KeyChange:
    """ONE KEY WHOSE MEANING CHANGED -- a row of `job-contracts.md`
    § 6.1b's table, declared by its family's module beside its schema, and
    nowhere else."""
    #: Where it is: keys by ``.``; ``[]`` after a key, each item of its
    #: list; ``*``, each value of an object.
    path: str
    #: The version from which it means what it means now: a major, or a
    #: molbuilder release (``"2.1.0"``) by the key its family names
    #: (:meth:`Written.before`); ``None``, every file -- a name no file of
    #: today holds.
    since: Any
    #: What it held before, in words.
    held: str
    #: How it is read: :data:`LEFT_OUT`, :data:`KEPT`, a value map
    #: (``{"failed": "not finished"}``), or a function of the value and
    #: the whole file, supplied by the family's module.
    read: Any
    #: How it is read, in words, where :attr:`read` is a map or a function.
    read_words: str = ""
    #: The command that writes it again, said with it.
    then: str = ""
    #: Where the row holds only for some files: a function of the file.
    when: Optional[Callable[[Mapping[str, Any]], bool]] = None
    #: A row of the key's ABSENCE -- a key an older file left out, its
    #: absence meaning one value (`job-contracts.md` § 6.1b, the four
    #: kinds, *dated*): where its object lacks it, :attr:`read` gives that
    #: value -- the value itself, or a function of ``None`` and the file.
    absent: bool = False


@dataclass(frozen=True)
class Family:
    """WHAT A READER DECLARES OF ITS FILE (`job-contracts.md` § 6.1b): its
    name and current version and how the file states it, the names it was
    written under, its keys renamed and retired, its rows."""
    #: ``molbuilder/<name>`` for a ``schema`` string, or the file's own
    #: name for a whole-number ``schema_version`` (``.molstruct.json``).
    name: str
    current: int
    #: Whether the file states a whole number under ``schema_version``.
    whole_number: bool = False
    former_names: Tuple[str, ...] = ()
    #: A key's path as an older file holds it, to its name now -- the same
    #: meaning, in the same place (``{"modes[].fixed_atom_idxs":
    #: "frozen_atom_idxs"}``).
    renamed: Mapping[str, str] = dataclasses.field(default_factory=dict)
    #: KEYS NO LONGER READ -- a key's path to why, or to a :class:`Retired`
    #: where some of its values decided the run -- said where a file holds
    #: one, with the value it held.
    retired: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    changes: Tuple[KeyChange, ...] = ()
    #: KEYS ADDED SINCE THE FIRST VERSION -- a key's path to the version it
    #: was added at: needed in every file from then on (one missing is a
    #: file that does not read), said missing in an older one.
    added: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    #: WHICH ACTING VERB NEEDS THE KEYS ADDED, and the way on it says when an
    #: older file lacks one -- a verb's name to its words (``{"launch":
    #: "prepare it again"}``); a verb not named acts on an older file without
    #: them.
    acting_way: Mapping[str, str] = dataclasses.field(default_factory=dict)
    #: The key a file states the molbuilder that wrote it under.
    written_by_key: Optional[str] = None
    #: THE RELEASE SINCE WHICH EVERY FILE OF IT STATES ITS WRITER -- a file
    #: stating none was written before it (:meth:`Written.before`).  Never
    #: for a family a job writes beside it, where no release is known.
    written_by_since: Optional[str] = None
    #: THE RECORD SAVED WITH IT whose date stands for a file stating no
    #: writer -- a key of :func:`by_key`'s ``given`` (a description's
    #: ``"template"``).
    dated_by: Optional[str] = None
    #: WHERE THE FILE STATES ITS VERSION AND ITS WRITER: at its top, or in
    #: the object a path names -- a data file's root attributes, ``attrs``.
    stated_in: str = ""
    #: THE FLOOR -- a result or data file written before it is not read
    #: (`job-contracts.md` § 6.1b, *the floor*): a release, where the
    #: file states its writer, else a version; ``None`` for no floor.
    oldest: Any = None
    #: The way on for a file below the floor: the command that writes it
    #: again, or the run again.
    oldest_way: str = ""
    #: WHY THE FLOOR IS WHERE IT IS, as the refusal says it -- the file's
    #: layout and names took their present form there, unless its family
    #: says another reason (the Raman view's, a key added that an export
    #: writes again in a moment).
    oldest_why: str = "when this file took its present layout and names"

    @classmethod
    def of(cls, schema: str, **declared) -> "Family":
        """The family of ``schema`` (``molbuilder/<name>@<major>``), its
        name and current version read off it -- the one home of both --
        with what its reader declares."""
        return cls(name=schema_name(schema), current=int(schema_major(schema)),
                   **declared)

    @property
    def schema(self) -> str:
        """What this molbuilder writes: ``molbuilder/<name>@<current>``,
        or the whole number."""
        return (str(self.current) if self.whole_number
                else f"{self.name}@{self.current}")

    def written(self, obj: Mapping[str, Any], *, label: str = "",
                error=SchemaMismatch, version_said: bool = True,
                whole: bool = False) -> Written:
        """The version ``obj`` states (:class:`Written`), by
        :func:`check_schema` -- refused only for another schema or none,
        and, acting, for a later version; one not the current one said --
        a later one as :func:`by_key`'s ``whole`` says it -- unless
        ``version_said`` is false (a payload that mirrors a file whose
        version was said already)."""
        if self.stated_in:
            obj = obj.get(self.stated_in) or {}
        if self.whole_number:
            got = obj.get("schema_version")
            if isinstance(got, bool) or not isinstance(got, int):
                prefix = f"{label}: " if label else ""
                raise error(
                    f"{prefix}"
                    + ("it names no schema_version" if got is None else
                       f"its schema_version {got!r} is not a whole number")
                    + f", this molbuilder writes version {self.current}.")
            written = Written(stated=f"version {got}", major=got,
                              current=self.current)
            _say_version(written, label, version_said, whole)
        else:
            written = check_schema(str(obj.get("schema") or ""), self.schema,
                                   label=label, error=error,
                                   former=self.former_names,
                                   version_said=version_said, whole=whole)
        return dataclasses.replace(
            written, by=self._by(obj),
            written_by_since=self.written_by_since, dated_by=self.dated_by)

    def _by(self, obj) -> Optional[str]:
        got = obj.get(self.written_by_key) if self.written_by_key else None
        return got if isinstance(got, str) and got else None

    def later(self, obj: Mapping[str, Any]) -> bool:
        """Whether a later molbuilder than this one wrote ``obj`` -- asked
        quietly, nothing said or refused, for the words of a way on: a
        later molbuilder's file is that molbuilder's to open."""
        if self.stated_in:
            obj = obj.get(self.stated_in) or {}
        if self.whole_number:
            got = obj.get("schema_version")
            return (isinstance(got, int) and not isinstance(got, bool)
                    and got > self.current)
        got = str(obj.get("schema") or "")
        major = schema_major(got)
        return (schema_name(got) == self.name and major.isdigit()
                and int(major) > self.current)


def check_schema(got: str, want: str, *, label: str = "",
                 error=SchemaMismatch, former: Sequence[str] = (),
                 version_said: bool = True, whole: bool = False) -> Written:
    """THE VERSION A FILE STATES, and the one check of the schema
    convention for every record and every data file
    (`job-contracts.md` § 6.1b): ``got`` must name the SAME artifact as
    ``want``, the schema its reader writes, or one of the names it was
    written under before (``former``); at any major it is
    answered (:class:`Written`), its version said when it is not the
    current one (:func:`said`).  Refused, as ``error`` (a class carrying
    :class:`FileRefused`): a file of another schema
    (:data:`ANOTHER_SCHEMA`) and one naming none; acting (:func:`acting`),
    one a later molbuilder wrote is :class:`ActingRefused`
    (:data:`LATER_WAY`).
    ``label`` names the file in what is said.

    The NAME half says which artifact this is: comparing majors alone, any
    ``@1`` artifact would parse as any other, and ``task.json`` handed to
    the Environment reader would sail through and fail later."""
    prefix = f"{label}: " if label else ""
    reads = f"{schema_name(want)}@{schema_major(want)}"
    if not got:
        raise error(f"{prefix}it names no schema, this molbuilder reads "
                    f"{reads}.")
    if schema_name(got) not in {schema_name(want), *former}:
        raise error(f"{prefix}it says {got!r}, {ANOTHER_SCHEMA} -- this "
                    f"molbuilder reads {reads}.")
    current = int(schema_major(want))
    major_text = schema_major(got)
    if schema_name(got) in former:
        major = 0   # a name it was written under before: older than all
    else:
        major = int(major_text) if major_text.isdigit() else None
    written = Written(stated=got, major=major, current=current)
    _say_version(written, label, version_said, whole)
    return written


def _say_version(written: Written, label: str,
                 version_said: bool = True, whole: bool = False) -> None:
    """A version that is not the current one: said -- and, acting, a later
    one refused (`job-contracts.md` § 6.1b); not said again where
    ``version_said`` is false.  A later one's keys this molbuilder does not
    know are not read -- and, in a file handed back ``whole`` (a data file,
    `ncdata.read_file`), are there as written, said so."""
    prefix = f"{label}: " if label else ""
    if written.later:
        if is_acting():
            raise ActingRefused(
                f"{prefix}it says {written.stated!r}, written by a later "
                f"molbuilder than this one -- this molbuilder writes version "
                f"{written.current} and cannot act on keys it does not know "
                f"-- {LATER_WAY}.")
        if version_said:
            said(f"{prefix}written by a later molbuilder ({written.stated}): "
                 + ("what this molbuilder does not know is handed back as "
                    "written, read by none of its readers" if whole else
                    "the keys this molbuilder does not know are not read"))
    elif version_said and (written.major is None or written.older):
        said(f"{prefix}written as {written.stated}; this molbuilder writes "
             f"version {written.current}")


def by_key(obj: Mapping[str, Any], family: Family, *, label: str = "",
           error=SchemaMismatch,
           given: Optional[Mapping[str, Written]] = None,
           copy: bool = True,
           version_said: bool = True,
           whole: bool = False) -> dict:
    """THE ONE DOOR OF READING A FILE BY KEY (`job-contracts.md` § 6.1b):
    its version (:meth:`Family.written`) -- ``given``, what each record
    saved with it states, which a row may be dated by -- then a copy with
    every renamed key under its name, each row the file is before read as
    it says, each retired key taken out, and the keys added checked --
    every one said, a key not read with the value it held.  At an acting
    verb, a row left out and a retired key at a value that decided the run
    are refused, naming the way on.  The reader's own key checks
    (:func:`check_keys`, :meth:`RecordRefusals.refuse_unknown_keys`) then
    read what is left.  ``whole``: the file is handed back whole (a data
    file, `ncdata.read_file`) -- a later molbuilder's keys there as written,
    said so."""
    import copy as _copy
    written = dataclasses.replace(
        family.written(obj, label=label, error=error,
                       version_said=version_said, whole=whole),
        given=dict(given or {}))
    if family.oldest is not None and written.before(family.oldest):
        # BELOW THE FLOOR: every key laid out or named otherwise.
        wrote = (f"written by molbuilder {written.by}" if written.by
                 else f"written as {written.stated}")
        raise error(f"{label + ': ' if label else ''}{wrote}, before "
                    f"{_since_words(family.oldest)}, {family.oldest_why} -- "
                    f"it is not read"
                    + (f"; {family.oldest_way}" if family.oldest_way else ""))
    # A COPY, unless the caller hands an object it built for this read alone
    # (``copy=False``: a data file read whole, `ncdata.read_file`).
    out = _copy.deepcopy(dict(obj)) if copy else obj
    prefix = f"{label}: " if label else ""
    for old, new in family.renamed.items():
        moved = [(h, k, w) for h, k, w in key_places(out, old)
                 if new not in h]
        for holder, key, _where in moved:
            holder[new] = holder.pop(key)
        if moved:
            said(f"{prefix}{', '.join(w for _h, _k, w in moved)}: read as "
                 f"{new}, its name now")
    for row in family.changes:
        if row.since is not None and not written.before(row.since):
            continue
        if row.when is not None and not row.when(out):
            continue
        places = (_absent_places(out, row.path) if row.absent
                  else list(key_places(out, row.path)))
        if not places:
            continue
        when = (f"before {_since_words(row.since)}, "
                if row.since is not None else "")
        how = row.read_words or (row.read if isinstance(row.read, str)
                                 else "")
        if row.read == LEFT_OUT:
            how = f"{how} ({_held_by(places)})"
            if is_acting():
                raise ActingRefused(
                    f"{prefix}{_path_words(row.path)}: {when}{row.held} -- "
                    f"what it holds is not known here ({_held_by(places)})"
                    + (f"; {row.then}" if row.then else ""))
        for holder, key, _where in places:
            if row.absent:
                holder[key] = (row.read(None, out) if callable(row.read)
                               else row.read)
            elif row.read == LEFT_OUT:
                holder.pop(key)
            elif isinstance(row.read, Mapping):
                value = holder[key]
                if isinstance(value, str):
                    holder[key] = row.read.get(value, value)
            elif callable(row.read):
                got = row.read(holder[key], out)
                if got is LEFT_OUT:
                    # A CONVERSION THAT PUT THE VALUE ELSEWHERE (a key
                    # moved into another), its own key taken out.
                    holder.pop(key)
                else:
                    holder[key] = got
        said(f"{prefix}{_path_words(row.path)}: {when}{row.held} -- {how}"
             + (f"; {row.then}" if row.then else ""))
    for key, retired in family.retired.items():
        retired = (retired if isinstance(retired, Retired)
                   else Retired(str(retired)))
        if retired.since is not None and not written.before(retired.since):
            continue
        if retired.when is not None and not retired.when(out):
            continue
        found = list(key_places(out, key))
        if not found:
            continue
        # A KEY THAT HELD NOTHING loses nothing: taken out, not said
        # (`job-contracts.md` § 6.1b, *The words*).
        valued = [(h, k, w) for h, k, w in found
                  if not _blank(retired.value(h[k]))]
        held = _held_by(valued, retired.value) if valued else ""
        if is_acting() and any(retired.decided(h[k]) for h, k, _w in valued):
            raise ActingRefused(
                f"{prefix}{_path_words(key)} is not read: {retired.why} -- "
                f"{held}, which decided the run"
                + (f"; {retired.way}" if retired.way else ""))
        for holder, name, _where in found:
            holder.pop(name)
        if valued:
            said(f"{prefix}{_path_words(key)} is not read: {retired.why} -- "
                 f"{held}")
    missing_since: dict = {}
    for path, since in family.added.items():
        parts = _parts(path)
        if not any(parts[-1] not in h
                   for h, _where in _containers(out, parts[:-1])):
            continue
        if not written.before(since):
            raise error(f"{prefix}it states no {_path_words(path)}, which "
                        f"every file since {_since_words(since)} states")
        missing_since.setdefault(_since_words(since), []).append(
            _path_words(path))
    if missing_since:
        words = (prefix + "; ".join(
            f"not stated before {since}: {', '.join(paths)}"
            for since, paths in missing_since.items()))
        way = family.acting_way.get(acting_verb())
        if way:
            raise ActingRefused(f"{words} -- {way}")
        said(words)
    return out


#: THE KEYS OF A DATA FILE'S OUTLINE (`ncdata._shaped`), a tuple
#: path's walk -- named in no note.
_DATA_GROUPS, _DATA_ATTRS = "groups", "attrs"
_PATTERN = frozenset("*?[")


def _place_words(group: str) -> str:
    """A data file's group as its file names it, ``/points/v0.2`` -- a
    pattern's part ``*``."""
    return "/" + "/".join("*" if _PATTERN & set(seg) else seg
                          for seg in str(group).strip("/").split("/") if seg)


def _path_words(path) -> str:
    """A row's path as a person reads it: a data file's -- a tuple through
    its outline (``groups``, ``attrs``, ``variables``) -- as the file names
    the place, ``/runs/continued_from``, ``/settings attribute step_rule``,
    ``attribute schema`` at its root, a pattern's part ``*``
    (``/points/*/taken_from``); else as written."""
    if not isinstance(path, tuple):
        return str(path)
    parts = list(path)
    if parts[:1] == [_DATA_ATTRS]:
        return f"attribute {parts[1]}" if len(parts) > 1 else "/"
    if parts[:1] != [_DATA_GROUPS] or len(parts) < 2:
        return "/".join(p.strip("/") for p in parts)
    where, rest = _place_words(parts[1]), parts[2:]
    if len(rest) < 2:
        return where
    if rest[0] == _DATA_ATTRS:
        return f"{where} attribute {rest[1]}"
    return f"{where.rstrip('/')}/{rest[1]}"


def _since_words(since) -> str:
    return (f"molbuilder {since}" if isinstance(since, str)
            else f"version {since}")


def _parts(path) -> Tuple[str, ...]:
    """A path's parts: a string split at ``.``, or the parts as given -- a
    data file's group, whose name may hold a dot (``/points/f0/v0.10``)."""
    if isinstance(path, tuple):
        return path
    return tuple(path.split(".")) if path else ()


def _matching(h: Mapping[str, Any], part: str):
    """The keys of ``h`` a path's ``part`` names: itself, or, holding ``*``,
    every key it matches (``fnmatch``)."""
    if "*" not in part:
        return [part] if part in h else []
    import fnmatch
    return [k for k in h if fnmatch.fnmatchcase(str(k), part)]


def _containers(obj, path):
    """The objects at ``path`` in ``obj`` (:func:`_parts`), each with where
    it is as a person reads it -- ``[]`` after a key each item of its list,
    named by its ``name`` where it has one, else by its place; ``*`` in a
    part any keys it matches; an empty path the file itself."""
    sep = "/" if isinstance(path, tuple) else "."
    holders = [(obj, "")]
    for part in _parts(path):
        nxt = []
        many = part.endswith("[]")
        name = part[:-2] if many else part
        for h, where in holders:
            for k in _matching(h, name):
                value = h[k]
                at = f"{where}{sep}{k}" if where else str(k).strip("/")
                if many and isinstance(value, list):
                    for i, v in enumerate(value):
                        if isinstance(v, dict):
                            who = v.get("name")
                            nxt.append((v, f"{at}[{who!r}]"
                                        if isinstance(who, str)
                                        else f"{at}[{i}]"))
                elif isinstance(value, dict):
                    nxt.append((value, at))
        holders = nxt
    return holders


def _absent_places(obj, path):
    """Every ``(holder, key, where)`` where ``path``'s object lacks its
    last key (:attr:`KeyChange.absent`)."""
    parts = _parts(path)
    sep = "/" if isinstance(path, tuple) else "."
    return [(h, parts[-1], f"{where}{sep}{parts[-1]}" if where
             else parts[-1])
            for h, where in _containers(obj, parts[:-1])
            if parts[-1] not in h]


def key_places(obj, path):
    """Every ``(holder, key, where)`` at ``path`` in ``obj``
    (:class:`KeyChange`'s path, :func:`_parts`): a key not there, none --
    the one walk of a family's key path, which every reader of one asks."""
    parts = _parts(path)
    if not parts:
        return
    sep = "/" if isinstance(path, tuple) else "."
    for h, where in _containers(obj, parts[:-1]):
        for k in _matching(h, parts[-1]):
            yield h, k, (f"{where}{sep}{k}" if where
                         else str(k).strip("/"))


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
        """A key the reader does not know (:func:`unknown_keys`), said and
        not read -- and, acting (:func:`acting`), refused: a verb that acts
        on a record does not act past a key it cannot read
        (`job-contracts.md` § 6.1b).  ``note`` says where it belongs when
        it is close to no known key -- *unknown* is true but useless when
        the name is a real setting that belongs in a different block."""
        unknown_said(f"{self.source.get()}{': ' + where if where else ''}",
                     unknown_keys(obj, allowed, note))


def unknown_keys(obj, allowed, note: str = "", *,
                 list_known: bool = True) -> Optional[str]:
    """THE ONE SENTENCE FOR A RECORD'S UNKNOWN KEYS -- said reading,
    refused acting (`execution/job-contracts.md` § 6.1b) -- every key of ``obj`` not in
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


def unknown_said(what: str, words: Optional[str], *, way: str = "") -> None:
    """THE ONE ANSWER FOR KEYS A READER DOES NOT KNOW (`job-contracts.md`
    § 6.1b) -- ``words``, :func:`unknown_keys`' sentence, ``None`` when
    every key is known: said and not read; acting (:func:`acting`),
    refused (:class:`ActingRefused`), naming ``way``, the way on, where
    the file has one.  ``what`` names the file and the place in it."""
    if not words:
        return
    if is_acting():
        raise ActingRefused(f"{what}: {words}" + (f" -- {way}" if way else ""))
    said(f"{what}: {words} -- not read")


def check_keys(what: str, d, known, *, needed=None, way: str = "") -> None:
    """A record's keys against ``known``, the keys its reader reads, and
    ``needed`` (every known key, unless said), prefixed ``what``
    (`job-contracts.md` § 6.1b): a key not known is said and not read --
    and, acting (:func:`acting`), refused (:class:`ActingRefused`), naming
    ``way``, the way on, where the record has one; a key
    needed and left out is a record that does not read
    (:class:`RecordUnreadable`).  A key added since the first version is
    no ``needed`` key: its family declares when it was added
    (:attr:`Family.added`), and :func:`by_key` says it missing in an older
    file."""
    unknown_said(what, unknown_keys(d, known), way=way)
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


def object_of(data: bytes, *, refuse_non_finite: bool = False) -> dict:
    """A RECORD's bytes: one JSON object (:func:`json_of`) -- any other
    value refused, never a reader's crash on the value it did not expect;
    its version and keys are its family's (:func:`by_key`).  Every way it
    does not read is a :class:`RecordUnreadable` in words -- text that is
    not UTF-8 or not JSON as :func:`unread_words` says it; the reader that
    asked names the file and the way out.  The core of :func:`read_object`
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
    return obj


def read_object(path) -> dict:
    """A RECORD FILE, read by :func:`object_of`: one JSON object."""
    return object_of(Path(path).read_bytes())


def read_record(path, family: Family, *, known=None, needed=None,
                way: str = "", error=SchemaMismatch,
                whole: bool = False) -> dict:
    """A RECORD FILE READ BY KEY (`job-contracts.md` § 6.1b): one JSON
    object (:func:`read_object`), by the one door (:func:`by_key`) under
    whose file it is (:func:`file_label`) -- ``whole``, a record handed back
    whole (`by_key`) -- and, given ``known``, the keys its reader reads, its
    keys checked (:func:`check_keys`; ``needed`` and ``way`` its own).
    Every way it does not read is a :class:`RecordUnreadable` naming the
    file; the reader that asked names the way on."""
    label = file_label(path)
    try:
        obj = read_object(path)
    except RecordUnreadable as exc:
        raise RecordUnreadable(f"{label}: {exc}") from None
    got = by_key(obj, family, label=label, error=error, whole=whole)
    if known is not None:
        check_keys(label, got, known, needed=needed, way=way)
    return got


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
                exclusive: bool = False,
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

    ``plan`` -- a `jobset.planned.Plan`: a prep's, or launch's writes --
    takes the bytes instead of the disk: held there, and written by this function when the plan is
    carried out (`job-contracts.md` § 6.1).  ``exclusive`` is the disk's:
    asked with a plan, which cannot hold it, it is refused.  A writer that
    flushes its bytes before the rename stages them itself
    (:func:`stage_bytes`, ``sync``).
    """
    if plan is not None:
        if exclusive:
            raise TypeError("exclusive is the disk's; a plan cannot hold it")
        return plan.bytes(target, data, mode=mode)
    target = Path(target)
    tmp = stage_bytes(target, data, mode=mode)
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
    and coordinates, `engines/vibration-siesta-run.md` § 7), and a checkpoint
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
           "LATER_WAY", "ANOTHER_SCHEMA", "FLOOR", "FileRefused",
           "RecordUnreadable", "ActingRefused", "ReadNote",
           "SchemaMismatch", "RecordRefusals",
           "said", "notes", "acting", "reading", "is_acting", "acting_verb",
           "WRITTEN_BY", "RESULT_WRITTEN_BY", "release", "written_by",
           "Written", "Family", "KeyChange", "Retired", "LEFT_OUT", "KEPT",
           "by_key", "key_places", "file_label", "named_once",
           "read_json", "object_of", "read_object", "read_record",
           "unread_words", "unknown_keys", "unknown_said",
           "json_text", "write_json", "stage_bytes", "write_bytes",
           "sha256_of", "sha256_of_bytes"]
