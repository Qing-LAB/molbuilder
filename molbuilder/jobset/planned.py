"""What a prep will write, decided before any of it is.

`job-system.md` § 5.0, rule 3: prep makes its whole plan -- every check,
every value, the text of every file, every folder and what goes into it --
with nothing written; a refusal can only come from there, and writes nothing
but its line in the ledger, so there is nothing to put back.  Then the
folder's state is saved, and then the plan is carried out, which decides
nothing and refuses nothing.

A :class:`Plan` is that list: each file's text or bytes, each copy, each
move and each removal, in the order the steps decided them.  A step that
reads what an earlier step will write reads it through the plan -- the
wrapper the deck's text, the first run the stage's files, the settings gate
the pseudopotentials -- and the plan answers with what it holds, the disk with
the rest (:meth:`Plan.is_file`, :meth:`Plan.read_bytes`, :meth:`Plan.glob`).
"""
from __future__ import annotations

import fnmatch
import hashlib
import os
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Union

# TWO WAYS, because this module travels beside a job in
# ``mb_vibration.pyz`` (`runwrap.members`), where the
# package is not installed.
try:                                       # inside molbuilder
    from ..deck_record import without_stamps
    from ..persist import object_of, text_of, write_bytes
except ImportError:                        # beside a job
    from deck_record import without_stamps
    from persist import object_of, text_of, write_bytes


def _at(path) -> Path:
    """One spelling of a path, for the plan's own bookkeeping: absolute and
    normalised, never resolved -- a link is a file of its own."""
    return Path(os.path.normpath(os.path.abspath(str(path))))


@dataclass(frozen=True)
class _Put:
    path: Path
    data: bytes
    mode: Optional[int]


@dataclass(frozen=True)
class _Copy:
    src: Path
    path: Path
    #: The file on disk its bytes come from, by size and time (:func:`found`),
    #: as it was when the copy was planned -- ``None`` when they are the
    #: plan's own.
    stamp: Optional[str] = None


@dataclass(frozen=True)
class _Move:
    src: Path
    path: Path
    stamp: Optional[str] = None


@dataclass(frozen=True)
class _Remove:
    path: Path


@dataclass(frozen=True)
class _Folder:
    path: Path


@dataclass(frozen=True)
class _Unfolder:
    path: Path


#: What a path holds in the plan: bytes, a file on disk it copies, or
#: ``None`` -- removed.
_Held = Union[bytes, Path, None]


def found(path) -> str:
    """A file as it is now, in words -- ``1234 bytes, written 2026-10-05
    10:00:01.123456789``, or ``absent``.  Two readings agree exactly when
    nothing wrote the file between them: what a plan's copy is stamped with,
    and what `launch` reads in place and compares at its send
    (`job-system.md` § 6.0, step 4)."""
    try:
        st = Path(path).stat()
    except FileNotFoundError:
        return "absent"
    secs, ns = divmod(st.st_mtime_ns, 10 ** 9)
    when = datetime.fromtimestamp(secs).strftime("%Y-%m-%d %H:%M:%S")
    return f"{st.st_size} bytes, written {when}.{ns:09d}"


def named_by(lines) -> str:
    """A PLAN'S NAME, from the lines that say what it is -- hashed, so two
    plans agree exactly when their lines do: a prep's (:meth:`Plan.identity`)
    and a launch's (`submit.LaunchPlan.identity`), which a page names at
    the click that carries it out (`job-system.md` § 5.0; § 6.0, *From the
    Jobs tab*)."""
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _stamp(held: _Held) -> Optional[str]:
    """What a copy or a move takes, when it is a file on disk: its size and
    time (:func:`found`), read when the step is planned -- the moment the
    plan describes, whatever a later step of the same plan does to the
    file."""
    if not isinstance(held, Path):
        return None
    return found(held)


class Plan:
    """Every file a prep will write, in order, held until :meth:`carry_out`."""

    def __init__(self) -> None:
        self._ops: list = []
        self._held: Dict[Path, _Held] = {}

    # -- deciding -----------------------------------------------------------

    def text(self, path, text: str, *, mode: Optional[int] = None) -> Path:
        """``path`` will hold ``text``."""
        return self.bytes(path, text.encode("utf-8"), mode=mode)

    def bytes(self, path, data: bytes, *, mode: Optional[int] = None) -> Path:
        """``path`` will hold ``data``."""
        p = _at(path)
        self._ops.append(_Put(p, bytes(data), mode))
        self._held[p] = bytes(data)
        return p

    def copy(self, src, path) -> Path:
        """``path`` will hold a copy of ``src`` as it is now -- planned or on
        disk."""
        s, p = _at(src), _at(path)
        held = self._held.get(s, s)
        if held is None or (isinstance(held, Path) and not held.is_file()):
            raise FileNotFoundError(f"nothing to copy at {src}")
        self._ops.append(_Copy(s, p, _stamp(held)))
        self._held[p] = held
        return p

    def move(self, src, path) -> Path:
        """``src`` will be moved to ``path``."""
        s, p = _at(src), _at(path)
        held = self._held.get(s, s)
        if held is None or (isinstance(held, Path) and not held.is_file()):
            raise FileNotFoundError(f"nothing to move at {src}")
        self._ops.append(_Move(s, p, _stamp(held)))
        self._held[p] = held
        self._held[s] = None
        return p

    def remove(self, path) -> None:
        """``path`` will be gone."""
        p = _at(path)
        self._ops.append(_Remove(p))
        self._held[p] = None

    def folder(self, path) -> Path:
        """``path`` will be a folder, empty if nothing is put in it."""
        p = _at(path)
        self._ops.append(_Folder(p))
        return p

    def remove_folder(self, path) -> None:
        """``path``, a folder this plan has emptied, will be gone."""
        self._ops.append(_Unfolder(_at(path)))

    # -- the folder as it will be -------------------------------------------

    def decides(self, path) -> bool:
        """Whether this plan writes or removes ``path`` -- as opposed to
        leaving what is on disk there."""
        return _at(path) in self._held

    def is_file(self, path) -> bool:
        p = _at(path)
        if p in self._held:
            return self._held[p] is not None
        return p.is_file()

    def read_bytes(self, path) -> bytes:
        p = _at(path)
        held = self._held.get(p, p)
        if held is None:
            raise FileNotFoundError(f"{path} is removed by this plan")
        return held if isinstance(held, bytes) else held.read_bytes()

    def read_text(self, path) -> str:
        """``path``'s text as the plan will leave it, decoded as the disk's
        is (`persist.text_of`: a byte-order mark read past)."""
        return text_of(self.read_bytes(path))

    def read_object(self, path) -> dict:
        """``path``'s record file as the plan will leave it -- one JSON
        object -- read as the disk's is (`persist.object_of`)."""
        return object_of(self.read_bytes(path))

    def source_of(self, path) -> Optional[Path]:
        """The file on disk that holds ``path``'s bytes now -- the path
        itself, or what it copies or moves -- or ``None`` when its bytes are
        the plan's own (or it is removed)."""
        p = _at(path)
        held = self._held.get(p, p)
        return held if isinstance(held, Path) else None

    def glob(self, folder, pattern: str) -> List[Path]:
        """The files directly in ``folder`` matching ``pattern``, as the
        plan will leave them."""
        f = _at(folder)
        found = {p for p in (f.glob(pattern) if f.is_dir() else ())
                 if p.is_file()}
        for p, held in self._held.items():
            if p.parent == f and fnmatch.fnmatchcase(p.name, pattern):
                if held is None:
                    found.discard(p)
                else:
                    found.add(p)
        return sorted(found)

    def described(self) -> List[str]:
        """Every operation in words, in order: a folder made; a file written,
        by a digest of its bytes with their stamps masked (when and by which
        build it was written -- `deck_record.without_stamps`, the rule two
        decks are compared by) and its mode; a file copied or moved, from
        where, and that file's size and time as they were when the step was
        planned; a file removed.  Two plans of one folder describe the same
        lines exactly when they would write the same thing -- what
        :meth:`identity` names, and what `launch`'s send compares line by
        line (`job-system.md` § 6.0, step 4)."""
        return [_said(op) for op in self._ops]

    def identity(self) -> str:
        """What this plan IS, less the moment it was made -- its
        :meth:`described` lines, hashed: two plans of one folder agree
        exactly when they would write the same thing.  The preview's plan is
        named by it, and Prep refuses a plan that differs (`job-system.md`
        § 5.0)."""
        return named_by(self.described())

    def writes(self) -> List[Path]:
        """Every path this plan leaves holding a file, in the order it was
        first planned, once each -- a file a later step moves on is listed
        where it lands."""
        out: Dict[Path, None] = {}
        for op in self._ops:
            if (isinstance(op, (_Put, _Copy, _Move))
                    and self._held.get(op.path) is not None):
                out[op.path] = None
        return list(out)

    def removes(self) -> List[Path]:
        """Every file on disk this plan leaves gone -- removed, or moved
        away -- in the order it was planned."""
        return [p for p, held in self._held.items()
                if held is None and p.is_file()]

    # -- carrying it out ----------------------------------------------------

    def carry_out(self) -> None:
        """Write the plan, in its order.  Nothing here decides or refuses:
        a write that fails (a full disk) is the only error, :class:`CutShort`
        saying how far it got; each verb says its own way back
        (:meth:`carry_out_or_say`)."""
        done: List[str] = []
        for op in self._ops:
            try:
                _carry(op)
            except OSError as exc:
                raise CutShort(done, _said(op), exc, op.path) from exc
            done.append(_said(op))
        self._ops.clear()

    def carry_out_or_say(self, record, stopped, *, way_back: str) -> None:
        """:meth:`carry_out`, and a write that stops it said in words, never
        a traceback: ``record(decision, **facts)`` writes in the ledger how
        far it got -- each operation carried out before it, and the one that
        failed -- and ``stopped(message)``, the verb's own error, is raised:
        the file the system refused, how many changes were made before it,
        and ``way_back``, the verb's own way back -- the state prep saved.
        The one way prep and launch carry a plan out (`job-system.md`
        § 5.0, checkpoint 6, and § 6.0, step 4)."""
        try:
            self.carry_out()
        except CutShort as exc:
            record("stopped at a write that failed", changes=exc.done,
                   failed=f"{exc.failed}: {exc.cause}")
            raise stopped(
                f"writing {exc.path} failed "
                f"({exc.cause.strerror or exc.cause}) after {len(exc.done)} "
                f"other change(s) to the folder were made; {way_back}"
            ) from None


class CutShort(OSError):
    """A plan's carrying out stopped at a write that failed -- a full disk,
    a folder it may not write: :attr:`done`, each operation carried out
    before it, in :meth:`Plan.described`'s words and order; :attr:`failed`,
    the one that failed, and :attr:`cause`, why.  What the ledger line that
    says how far a write got records (:meth:`Plan.carry_out_or_say`)."""

    def __init__(self, done: List[str], failed: str, cause: OSError,
                 path: Path):
        super().__init__(
            f"{failed} failed ({cause}) -- {len(done)} operation(s) of the "
            f"plan carried out before it")
        self.done, self.failed, self.cause = list(done), failed, cause
        #: The file or folder the failed operation was making -- what the
        #: person's sentence names, the plan's own path, never a temporary
        #: file the system names.
        self.path = path


def _said(op) -> str:
    """One operation of a plan in words (:meth:`Plan.described`)."""
    if isinstance(op, _Folder):
        return f"makes the folder {op.path}"
    if isinstance(op, _Unfolder):
        return f"removes the folder {op.path}"
    if isinstance(op, _Remove):
        return f"removes {op.path}"
    if isinstance(op, _Put):
        digest = hashlib.sha256(without_stamps(op.data)).hexdigest()
        return (f"writes {op.path} (its text {digest[:16]}"
                + ("" if op.mode is None else f", mode {op.mode:o}") + ")")
    return (("copies " if isinstance(op, _Copy) else "moves ")
            + f"{op.src} to {op.path} "
            + (f"({op.stamp})" if op.stamp else "(as this plan holds it)"))


def _carry(op) -> None:
    """One operation of a plan, carried out (:meth:`Plan.carry_out`)."""
    if isinstance(op, _Folder):
        op.path.mkdir(parents=True, exist_ok=True)
        return
    if isinstance(op, _Unfolder):
        if op.path.is_dir():
            op.path.rmdir()
        return
    if isinstance(op, _Remove):
        if op.path.is_symlink() or op.path.is_file():
            op.path.unlink()
        return
    op.path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(op, _Put):
        # THE PACKAGE'S ONE WRITER: a unique temp, renamed into place -- a
        # reader never sees half a file, and a link at the path is
        # replaced, never written through (`persist.write_bytes`).
        write_bytes(op.path, op.data, mode=op.mode)
        return
    # A LINK IS REPLACED, never written through: the file a link points at
    # is someone else's.
    if op.path.is_symlink():
        op.path.unlink()
    if isinstance(op, _Copy):
        shutil.copy2(op.src, op.path)
    else:
        os.replace(op.src, op.path)


def bring(plan: "Plan", names, *, into, from_dir, also=()) -> List[str]:
    """COPY INTO A RUN FOLDER WHAT IT RUNS FROM -- each of ``names`` (a
    file's name, or a path under the calculation) found first in
    ``from_dir`` by its basename, else in each folder of ``also`` by the
    name and then by its basename -- the one copy step every run folder is
    filled by: a stage's run and a run of points' point on this machine
    (`materialize.bring_files`), and a planned call's folder on the node,
    from the run's own copy of its phase's files (`spectra.siesta_vibration`,
    the ``record`` verb; `engines/vibration-siesta-run.md` § 2–3).  COPIED,
    never linked (`project-layout.md` § 1.0: the run directory holds
    everything), and refreshed every time: a reused unlaunched run must see the
    prep's deck, not an earlier one's.  Returns the basenames brought, in
    order."""
    into, from_dir = _at(into), _at(from_dir)
    brought: List[str] = []
    for fname in names:
        bn = os.path.basename(str(fname))
        dst = into / bn
        for src in (from_dir / bn, *(_at(a) / str(fname) for a in also),
                    *(_at(a) / bn for a in also)):
            if plan.is_file(src):
                plan.copy(src, dst)
                brought.append(bn)
                break
    return brought


__all__ = ["Plan", "CutShort", "bring", "found", "named_by"]


#: WHAT THIS MODULE NEEDS BESIDE IT in a job's bundle -- the modules it
#: imports there by their bare names (`runwrap.bundle_members`).
TRAVELS_WITH = ("molbuilder.deck_record",
                "molbuilder.persist")
