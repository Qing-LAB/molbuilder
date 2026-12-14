"""Checkpointing — saving a calculation folder so its state can be brought back.

**Module:** L1 + L2 (the data model and ``Repo``, the class every surface goes
through).  **Callers:** the ``molbuilder checkpoint`` CLI group
(:mod:`molbuilder.cli`) and the HTTP routes in
``molbuilder/web/blueprints/checkpoint.py``; :func:`save_before`, called by
the three acts that write a calculation -- every ``prep`` that writes, a
group's first ``launch`` and Task setup's Save; and ``jobset.commands``,
which only READS a history for the state a way back restores.  Nothing else
saves (`checkpointing.md` § 9).

**Contract:** [`execution/checkpointing.md`](?doc=execution/checkpointing.md) —
the goal, the rules (S/I/A/L) and their status.  The **MANIFEST and archive
formats** are [`execution/job-contracts.md`](?doc=execution/job-contracts.md)
§ 6.1; the **guide** (what to type, what the buttons do) is
[`execution/checkpointing.md`](?doc=execution/checkpointing.md) § 5.

Single user, one repository per calculation, no auto-commit.  Saving and
initialising are the acts that change the folder -- a prep that writes, a
group's first launch (a sequence's job's included), a Save, and the person's
own `checkpoint` verbs -- never a run script's (`checkpointing.md` § 9).

The whole surface is ``Repo``: ``init``, ``save``, ``restore``, ``status``,
``states``, ``tag``.  A **state** is a saved snapshot of the folder, a **tag**
is a name you gave one, and the folder always **stands at** exactly one state.
There is no branch verb -- going back to a state and saving from it is how you
fork (§ 7.1).

Large files do not go into git.  Which files those are is decided by
**measuring** them against a limit in molbuilder's own config (§ 4, S1b), and
they are copied whole into ``.binsnapshots/<digest>/``, where the directory's
name is the sha256 of its own MANIFEST -- so an archive is named by what it
holds rather than by the state that refers to it (§ 3).

Every git invocation goes through :func:`_run_git` -- argv list, ``cwd`` pinned
to the working dir, no shell strings.  Errors raise :class:`CheckpointError`
subclasses with the git stderr verbatim.
"""
from __future__ import annotations

import fnmatch
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from molbuilder.identity import as_typed
from molbuilder.runfiles import find_by_role as _rf_find_by_role
from typing import Dict, List, Optional, Sequence, Tuple

from .calcdirs import calculation_above, described
from .persist import FileRefused, sha256_of, sha256_of_bytes
from .task import FILENAME as _TASK_FILENAME
from .runfiles import (GITIGNORE_FILE, HISTORY_DIR, NAME_CHARS, NAME_TOKEN,
                       SNAPSHOT_DIR)
from .warmfiles import never_carried


# --------------------------------------------------------------------- #
#  Classification -- which store a file goes to                         #
#  Contract: checkpointing.md § 3, S1, S1a, S1b, S1c                    #
# --------------------------------------------------------------------- #

#: Where the archive lives, one directory per distinct content (§ 3) -- the
#: catalogue's name (`runfiles.SNAPSHOT_DIR`, and the ruling beside it).
ARCHIVE_DIR = SNAPSHOT_DIR

#: The two stores, never stored (S1): a store cannot contain itself.  Not a
#: policy about worth -- the one other file no state holds is one no copy of
#: a run folder carries (`warmfiles.never_carried`, S1): an engine's scratch,
#: which its vocabulary names, and a file the catalogue calls transient;
#: anything else excluded here would be a file in no snapshot, S1's losing
#: branch.
#:
#: Derived from :data:`ARCHIVE_DIR` rather than spelling it again: two literals
#: for one directory are two things that can disagree, and the one that would
#: go stale is the exclusion -- leaving the archive walkable by the save that
#: is writing it.
NEVER_STORED = (HISTORY_DIR, ARCHIVE_DIR)

#: The managed region of a calculation's ``.gitignore``.
#:
#: **CHANGING EITHER STRING CORRUPTS FOLDERS THAT ARE ALREADY INITIALISED.**
#: `_rewrite_gitignore` finds the existing block BY these markers, so a
#: folder written with the old pair grows a SECOND block on its next save
#: while the stale one keeps excluding files -- silently, and only in
#: folders that predate the change.  There is no migration: the strings are
#: on disk in every checkpointed calculation.
_GITIGNORE_BEGIN = "# === molbuilder checkpoint BEGIN ==="
_GITIGNORE_END = "# === molbuilder checkpoint END ==="


def classification_for(engine: Optional[str] = None) -> Dict[str, object]:
    """The size limit, the always-large families and the engine's scratch
    for this calculation (§ 4, S1).

    Read from molbuilder's own config, never from the folder being saved
    (S1c) -- a per-folder copy is a file somebody can edit between a save and a
    restore, which is exactly the hazard I2c is about.  There is **no**
    directory argument, and that absence is the rule: a function that accepted
    one would read a scope beside the folder being saved, which is the trap.
    """
    from .runtime_config import get_checkpoint
    from .warmfiles import never_carried_families
    # IN NEITHER STORE (S1): what no copy of a run folder carries -- the
    # shipped vocabularies' scratch and the catalogue's transient files --
    # for any folder; shown here, beside the store a file goes to, and
    # named in the generated `.gitignore`.
    return {**get_checkpoint(engine),
            "in_neither": list(never_carried_families())}


def is_big(path: Path, size_limit: int, always_large=()) -> bool:
    """Does *path* belong in the archive rather than in git?

    **The size decides (S1b).**  ``always_large`` names families that are
    always over the limit, so those skip the ``stat`` -- a hint that can make a
    save faster and can never make it store less (§ 3).  A file matching no
    hint is measured, which is why an unknown engine is merely slower.
    """
    if any(fnmatch.fnmatch(path.name, pat) for pat in always_large):
        return True
    try:
        return path.stat().st_size > size_limit
    except OSError:
        # Unreadable is not "small".  Calling it big sends it to the archive,
        # where :func:`publish_archive` refuses the save and names the file --
        # rather than to git, which would commit whatever it could read.
        return True


def render_gitignore(always_large=(), in_neither=()) -> str:
    """The generated ignore block -- ONE source, and it is the classification.

    S1a: what git skips must be exactly what the archive takes, or a file falls
    between them and is in no snapshot at all.  So this renders **nothing but
    archive patterns** plus the archive directory itself, and what no copy
    of a run folder carries, which no store takes (S1); there is no fixed
    tail, because every
    line in one would be a file excluded by code nobody agreed to.

    The size gate cannot be expressed as a gitignore pattern, so a file that is
    big *by measurement* is kept out of git by the save's pathspec instead of
    by a line here (see :meth:`Repo.save`).
    """
    lines = [
        _GITIGNORE_BEGIN,
        "# Generated by molbuilder -- do not edit.",
        "# Rewritten from the classification on every save; edits are lost.",
        "# See docs/execution/checkpointing.md S1a.",
        "",
        f"{ARCHIVE_DIR}/",
    ]
    lines += sorted(always_large)
    if in_neither:
        # IN NEITHER STORE (S1): git skips it here, the archive by the walk
        # (:func:`walk_files`).
        lines += ["", "# An engine's scratch and molbuilder's temporary "
                  "files -- never stored (S1).", *sorted(in_neither)]
    lines += [_GITIGNORE_END, ""]
    return "\n".join(lines)


def write_gitignore(root: Path, always_large=(), in_neither=()) -> None:
    """Write the generated block, preserving anything outside the markers.

    A user's own entries above or below the markers are theirs and are left
    byte-for-byte; everything between them is regenerated, which is what makes
    a hand edit inside detectable by recomputing rather than by a digest
    (I2b).

    **Written atomically**, like the MANIFEST and for the same reason (S9).
    ``write_text`` truncates and then writes, so a second saver -- or the
    ``git add`` of the save already running -- can read the file in the window
    between the two and find it empty, which is an ignore list that excludes
    nothing. Two savers write identical bytes here, so the race has no wrong
    *content* to reach; it had a wrong *moment*.
    """
    gi = root / GITIGNORE_FILE
    body = render_gitignore(always_large, in_neither)
    if not gi.exists():
        _atomic_write_bytes(gi, body.encode("utf-8"))
        return
    text = gi.read_text(encoding="utf-8")
    b, e = text.find(_GITIGNORE_BEGIN), text.find(_GITIGNORE_END)
    if b != -1 and e > b:
        text = text[:b] + body + text[e + len(_GITIGNORE_END):].lstrip("\n")
    elif text.strip():
        text = text.rstrip("\n") + "\n\n" + body
    else:
        text = body
    _atomic_write_bytes(gi, text.encode("utf-8"))


def gitignore_is_current(root: Path, always_large=(), in_neither=()) -> bool:
    """Does the marked block match what regenerating it would produce (I2b)?

    `.gitignore` records a *derivation*, so the derivation is the check: a
    stored digest could not catch an edit that rode into a save, because the
    save would hash whatever it found and bless it.
    """
    gi = root / GITIGNORE_FILE
    if not gi.is_file():
        return False
    text = gi.read_text(encoding="utf-8")
    b, e = text.find(_GITIGNORE_BEGIN), text.find(_GITIGNORE_END)
    if b == -1 or e <= b:
        return False
    return text[b:e + len(_GITIGNORE_END)] == render_gitignore(
        always_large, in_neither).rstrip("\n")


#: What says "somebody's working directory": what every prepared run carries
#: (`runfiles.prepared_roles`), looked up through `runfiles.find_by_role`.
#: One repository covers one calculation (L1), so a folder holding such
#: directories is only acceptable when the folder itself says they are one
#: calculation's parts -- the refusal names the directories it found and says
#: to put a description at the root, which a real staged calculation has.
from .runfiles import prepared_roles as _prepared_roles  # noqa: E402


# --------------------------------------------------------------------- #
#  Exceptions                                                           #
# --------------------------------------------------------------------- #


class CheckpointError(Exception):
    """Base class for every refusal this module raises."""


class ArchiveUnreadable(CheckpointError, FileRefused):
    """AN ARCHIVE OR A STATE'S RECORD OF ONE THAT DOES NOT READ -- a MANIFEST
    that is not the canonical form, one that does not hash to the name it
    is stored under, a file it lists missing or of other bytes, a state
    naming no archive or one that is gone: a file molbuilder keeps that its
    reader cannot read, carrying the mark the two edges say
    (`persist.FileRefused`, `execution/job-contracts.md` § 6.1) -- a 400 at
    every route that reads it, never a server's fault (the user,
    2026-11-27: "A refusal, like the rest").  Every other refusal here
    keeps its own answer: git missing, a dirty tree, a tag's name."""


class InputError(CheckpointError):
    """A refusal the PERSON resolves with their own input -- a note left
    blank, a tag name taken or not a name, a name to repair, a folder holding
    several calculations, a state that does not exist.  Every other failure
    here is a fault -- git missing, an archive damaged, a copy corrupt -- and
    a surface that cannot tell them apart reports "please fix your input" for
    a broken disk: the command exits 2 for this class and 1 for the rest
    (`checkpointing.md` § 5, *Exit codes*)."""


class GitNotInstalledError(CheckpointError):
    """``git`` is not on PATH."""


class DirtyWorkingTreeError(CheckpointError):
    """Operation refuses to proceed on a dirty working tree."""


class NoSuchRefError(InputError):
    """The given name is neither a state id nor a tag (§ 5)."""


class NestedRepoRefusedError(InputError):
    """Init refused (L1): this folder holds several independent
    calculations, which one history would rewind together, or a history
    below it; or it lies inside a calculation's folder, whose history
    covers it."""


class CalculationNameError(InputError):
    """The calculation's name would have to be repaired to be used (L3): the
    person chooses a name or renames the folder."""


class NotACheckpointFolder(InputError):
    """The folder has no history yet, and `checkpoint init` makes one: the
    command exits 2, the routes that need a history answer 409."""


# --------------------------------------------------------------------- #
#  Data model                                                           #
# --------------------------------------------------------------------- #


def short_id(state_id: str) -> str:
    """A STATE'S ID AS A PERSON READS IT -- its first seven characters, the
    one rule every state's ``short`` and its parent's are cut by."""
    return state_id[:7]


@dataclass(frozen=True)
class State:
    """One saved snapshot of the whole folder (§ 5).

    ``id`` is git's own commit hash: permanent, never reused, and nothing
    assigns or stores it.  ``archive`` is the sha256 of that state's MANIFEST —
    a *name* and a *proof* in one value (I2b), present on every state including
    those that archived nothing.
    """
    id:          str
    note:        str
    parent:      Optional[str]      # the state this one came from
    at:          str                # ISO-8601, with the offset git recorded
    archive:     Optional[str] = None   # Manifest-SHA256; None if damaged
    calculation: Optional[str] = None   # which calculation this belongs to
    tags:        Tuple[str, ...] = ()

    @property
    def short(self) -> str:
        return short_id(self.id)

    @property
    def parent_short(self) -> Optional[str]:
        """The parent's id by the same rule -- ``None`` for the first."""
        return short_id(self.parent) if self.parent else None


@dataclass(frozen=True)
class Tag:
    """A name you gave a state so you could find it again (§ 5, L4).

    Nothing creates one on your behalf; the namespace is yours alone.
    """
    name:  str
    state: str
    note:  str


@dataclass(frozen=True)
class FolderStatus:
    """Where the folder stands, and what is unsaved (§ 5, A5).

    ``standing_at`` is the one state the folder is currently at, and everything
    else is measured **against that state and never against the newest one** —
    which is why going back does not make the whole folder read as modified.
    It is the **State**, not its id: answering "what is unsaved" requires
    reading it anyway.

    The three lists are A5's three shapes, and all three are lost when a
    restore makes the folder equal its target.
    """
    path:        str
    initialized: bool
    standing_at: Optional["State"] = None
    changed:      Tuple[str, ...] = ()
    added:        Tuple[str, ...] = ()
    deleted:      Tuple[str, ...] = ()
    #: the generated block is not what this molbuilder generates -- edited,
    #: or written by a release whose classification differed (I2b)
    ignore_edited: bool = False

    @property
    def clean(self) -> bool:
        return not (self.changed or self.added or self.deleted)

    def unsaved(self) -> Tuple[str, ...]:
        """Everything at risk, in one sorted list — what A5's warning names."""
        return tuple(sorted(set(self.changed) | set(self.added)
                            | set(self.deleted)))


# --------------------------------------------------------------------- #
#  Internals                                                            #
# --------------------------------------------------------------------- #


#: THE GIT SETTINGS EVERY CHECKPOINT CALL SETS (:func:`_run_git`): the
#: person's own would otherwise decide what a save keeps or whether it can
#: be made at all -- which files git ignores, how it converts what it
#: stores, which hooks run, whether a commit or a tag must be signed.
_GIT_SETTINGS = (
    ("core.excludesFile", os.devnull),
    ("core.attributesFile", os.devnull),
    ("core.autocrlf", "false"),
    ("core.hooksPath", os.devnull),
    ("commit.gpgSign", "false"),
    ("tag.gpgSign", "false"),
)


def _run_git(argv: List[str], cwd: str, *,
             check: bool = True,
             stdin: Optional[str] = None) -> subprocess.CompletedProcess:
    """Run ``git argv`` in ``cwd``; return CompletedProcess.

    Sets a molbuilder git identity in the environment so a checkpoint works on
    a machine where the user never ran ``git config --global user.email``.
    ``setdefault``, so a real identity already present is left alone.

    **What a save keeps is never the person's git settings' to decide**: the
    settings that would -- an excludes file (read by default from
    ``~/.config/git/ignore``, no setting naming it), an attributes file,
    line-ending conversion, hooks, signing -- are set for every call
    (:data:`_GIT_SETTINGS`, git's command-scope configuration, which wins
    over the global and system files).  A global ignore holding ``*.log``
    left every small log in no store, never shown unsaved, and a restore
    deleted it; a signing key the web server has no agent for would stop a
    save (`checkpointing.md` § 2.1).  The rest of the
    person's configuration stands -- ``safe.directory`` for a folder another
    owns among it.
    """
    env = os.environ.copy()
    env["GIT_CONFIG_COUNT"] = str(len(_GIT_SETTINGS))
    for i, (key, value) in enumerate(_GIT_SETTINGS):
        env[f"GIT_CONFIG_KEY_{i}"] = key
        env[f"GIT_CONFIG_VALUE_{i}"] = value
    env.setdefault("GIT_AUTHOR_NAME",     "molbuilder")
    env.setdefault("GIT_AUTHOR_EMAIL",
                   f"molbuilder@{os.uname().nodename}")
    env.setdefault("GIT_COMMITTER_NAME",  env["GIT_AUTHOR_NAME"])
    env.setdefault("GIT_COMMITTER_EMAIL", env["GIT_AUTHOR_EMAIL"])
    try:
        return subprocess.run(
            ["git", *argv],
            cwd=cwd,
            env=env,
            input=stdin,
            capture_output=True,
            text=True,
            check=check,
        )
    except FileNotFoundError as e:
        # MOLBUILDER'S ENVIRONMENT BY ITS RECIPE'S NAME (`runwrap.
        # host_env_name`), never a name typed here.
        from .runwrap import host_env_name
        raise GitNotInstalledError(
            "git is not on PATH.  molbuilder requires git ≥ 2.31; "
            "install it with your distro's package manager, or activate "
            f"molbuilder's environment, {host_env_name()} -- every "
            "molbuilder env ships git as a conda_packages entry."
        ) from e
    except subprocess.CalledProcessError as e:
        # Re-raise with stderr surfaced so callers can wrap.
        msg = (e.stderr or e.stdout or str(e)).strip()
        raise CheckpointError(
            f"git {' '.join(argv[:3])}... failed: {msg}"
        ) from e


def _scan_subtree(path: Path) -> Tuple[List[str], List[str]]:
    """One pruned walk returning ``(working_dirs, git_repos)`` beneath
    ``path``, both as relative POSIX-ish paths.

    * ``working_dirs`` -- subdirectories holding a working-dir marker
      (``.fdf`` / ``.py`` / ``.run.sh``), asked by the file's name.
    * ``git_repos`` -- subdirectories that are themselves repositories.  The
      walk does **not** descend into one: what is inside another repository is
      that repository's business.

    Dot-directories are skipped entirely, so a ``.venv/`` beside a run (full
    of ``.py``) does not read as a nested working directory.
    """
    working: List[str] = []
    repos: List[str] = []
    stack: List[Path] = [path]
    while stack:
        try:
            entries = sorted(stack.pop().iterdir())
        except OSError:                       # unreadable dir: not our problem
            continue
        for entry in entries:
            if entry.is_symlink() or not entry.is_dir():
                continue
            if entry.name.startswith("."):    # .git, .binsnapshots, .venv, …
                continue
            rel = str(entry.relative_to(path))
            if (entry / HISTORY_DIR).is_dir():
                repos.append(rel)
                continue                      # never descend into another repo
            try:
                marked = any(
                    _rf_find_by_role(entry, _role)
                    for _role in _prepared_roles())
            except OSError:
                marked = False            # unreadable: not our problem, as above
            if marked:
                working.append(rel)
            stack.append(entry)
    return sorted(working), sorted(repos)


def archive_key(root: Path, path: Path) -> str:
    """A file's key inside an archive: its path relative to the folder root.

    Repo-relative rather than a bare basename, so one archive can hold a `.DM`
    from every stage without them colliding (L2).
    """
    return path.relative_to(root).as_posix()


def state_entries(entries: Dict[str, Tuple[str, int]]
                  ) -> Dict[str, Tuple[str, int]]:
    """A STATE'S ENTRIES -- its MANIFEST's, what no copy carries left out
    (`warmfiles.never_carried`): no entry of any state, one saved before the
    rule too (S1, I2).  Every reader of a MANIFEST asks this -- the verify,
    the restore, the status, the reuse index -- so a state never needs an
    engine's scratch or a temporary file back."""
    return {k: v for k, v in entries.items()
            if not never_carried(Path(k).name)}


#: Where a folder records the scratch families its archives were last
#: cleared of (`git config`, inside `.git/`, never stored) -- so the clearing
#: walks every archive once, and again only when the shipped vocabularies
#: name another family.  Lost, it costs one more walk, and nothing else.
_SCRATCH_CLEARED_KEY = "molbuilder.scratchCleared"


def prune_scratch(root: Path) -> int:
    """An engine's scratch removed from every published archive -- bytes no
    state holds (S1, I1): an archive saved before the families were left out
    kept them.  Read off each archive's MANIFEST, the keys `state_entries`
    leaves out; the MANIFEST and the archive's name stay, so every state is
    still named by what it holds and still verifies.  A staging directory,
    somebody mid-write, is never entered: its name is no sha256, or it has
    no MANIFEST yet.  **It never fails a save**: a file already gone is
    cleared; an archive that does not read, or a file that cannot be
    removed, is passed over, and the walk is done again at the next save.
    Returns the bytes freed."""
    from .warmfiles import is_scratch, scratch_families
    families = " ".join(scratch_families())
    base = root / ARCHIVE_DIR
    if not families or not base.is_dir():
        return 0
    done = _run_git(["config", "--get", _SCRATCH_CLEARED_KEY], cwd=str(root),
                    check=False).stdout.strip()
    if done == families:
        return 0
    freed, whole = 0, True
    try:
        archives = sorted(base.iterdir())
    except OSError:
        return 0
    for adir in archives:
        man = adir / MANIFEST_NAME
        if not (_SHA256_RE.fullmatch(adir.name) and man.is_file()):
            continue
        try:
            keys = parse_manifest(man.read_bytes(), str(adir))
        except (CheckpointError, OSError):
            whole = False                 # said by its own verify, not here
            continue
        for key in keys:
            if not is_scratch(Path(key).name):
                continue
            path = adir / key
            try:
                st = path.lstat()
                if not path.is_file() or path.is_symlink():
                    continue
                path.unlink()
            except FileNotFoundError:
                continue
            except OSError:
                whole = False
                continue
            if st.st_nlink == 1:
                freed += st.st_size
            # ITS FOLDERS, EMPTIED, GO TOO -- up to the archive's own.
            d = path.parent
            while d != adir:
                try:
                    d.rmdir()
                except OSError:
                    break
                d = d.parent
    if whole:
        _run_git(["config", _SCRATCH_CLEARED_KEY, families], cwd=str(root),
                 check=False)
    return freed


def walk_entries(root: Path):
    """Every entry outside the two stores — regular files **and symlinks**.

    The one traversal the two walks below share, and the one a **restore**
    sweeps with: deciding what is a leftover is a question about everything in
    the folder, not only about the things a store holds — an engine's
    scratch among them, which no state holds, so a restore removes it.

    **Pruned, not filtered.**  ``rglob`` descends into every directory and lets
    the caller discard what it collected, which means walking the whole archive
    -- every big file, once per state that ever held it -- to answer a question
    about the working tree.  That cost grows with the length of the history and
    is paid on every directory-enter, so the stores are never entered at all.
    """
    stack: List[Path] = [root]
    while stack:
        try:
            entries = sorted(stack.pop().iterdir())
        except OSError:                       # unreadable dir: not our problem
            continue
        for entry in entries:
            # Any component, not just the top one: a stray `sub/.git` is
            # somebody else's repository and is no more ours to store than our
            # own.  The walk and the key check must exclude the same set, or a
            # file the walk collects is a file the MANIFEST refuses and the
            # save dies on.
            if entry.name in NEVER_STORED:
                continue
            if entry.is_symlink():
                # Yielded, never descended through: a link to an ancestor would
                # make the walk infinite, and what is inside the target is the
                # target's business.  Checked BEFORE `is_dir`/`is_file`, which
                # follow the link and would classify a dangling one as neither.
                yield entry
            elif entry.is_dir():
                stack.append(entry)
            elif entry.is_file():
                yield entry


def walk_files(root: Path):
    """Every regular file that belongs in a store (S1).

    Skips the two stores (:data:`NEVER_STORED`), what no copy of a run
    folder carries (`warmfiles.never_carried` — an engine's scratch and the
    catalogue's transient files, in neither store, S1) and symlinks, and
    nothing else: a walk with a private skip list is a walk that agrees with
    itself about files nobody stores.

    Symlinks are excluded because a link has no content of its own: the real
    file is stored once wherever it lives, and following the link would archive
    that content a *second* time under the link's path.  The link itself is
    still saved -- to git, by :meth:`Repo.save`, which is what makes S1's
    carve-out a carve-out from the **archive** rather than from the snapshot.
    """
    for entry in walk_entries(root):
        if not entry.is_symlink() and not never_carried(entry.name):
            yield entry


def walk_symlinks(root: Path):
    """Every symlink outside the two stores, what no copy carries aside.

    A save needs these by name: an always-large hint matches on a *name*, and a
    name says nothing about a link.  A link called ``job.DM`` is twenty
    bytes of path text that `.gitignore` would send to the store that does not
    take links -- so it would land in neither, and a restore would neither
    bring it back nor remove it (S1).
    """
    for entry in walk_entries(root):
        if entry.is_symlink() and not never_carried(entry.name):
            yield entry


def big_files(root: Path, size_limit: int, always_large=()) -> List[Path]:
    """The files that go to the archive rather than to git (S1, S1b).

    Only one side is ever wanted: git is told about everything else by a
    pathspec that names *these*, so building a second list of the small ones
    was work nobody consumed -- on every save and every directory-enter, over
    every file in the folder.
    """
    return [path for path in walk_files(root)
            if is_big(path, size_limit, always_large)]


# --------------------------------------------------------------------- #
#  MANIFEST + the content-addressed archive                             #
#  Format: job-contracts.md § 6.1.  Naming: checkpointing.md § 3.       #
# --------------------------------------------------------------------- #

#: I2b: a record named so nobody mistakes it for a setting.  Chosen once, here;
#: nothing has to read an older name.
MANIFEST_NAME = "MANIFEST.do_not_edit"

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SIZE_RE   = re.compile(r"^(0|[1-9][0-9]*)$")
_SEP       = "\t"

def _bad(where: str, why: str) -> "ArchiveUnreadable":
    return ArchiveUnreadable(f"malformed MANIFEST in {where}: {why}"
                             f".")


def format_manifest(entries: Sequence[Tuple[str, int, str]]) -> bytes:
    """Render entries as the canonical MANIFEST (job-contracts.md § 6.1).

    One set of files has exactly **one** possible MANIFEST, byte for byte,
    because its sha256 is the archive's directory name (§ 3).  Sorting and the
    single spelling of every field are what make that true, so this refuses to
    emit anything it could not read back.
    """
    seen = set()
    lines = []
    for sha256, size, key in sorted(entries, key=lambda e: e[2]):
        if not _SHA256_RE.fullmatch(sha256):
            raise CheckpointError(
                f"cannot write MANIFEST: {sha256!r} is not 64 lowercase hex "
                f"characters.")
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise CheckpointError(
                f"cannot write MANIFEST: size {size!r} for {key!r} is not a "
                f"non-negative integer.")
        _check_key(key, "cannot write MANIFEST")
        if key in seen:
            raise CheckpointError(
                f"cannot write MANIFEST: {key!r} appears more than once; a key "
                f"names one file.")
        seen.add(key)
        lines.append(f"{sha256}{_SEP}{size}{_SEP}{key}")
    return ("".join(ln + "\n" for ln in lines)).encode("ascii")


def _check_key(key: str, prefix: str, *, error=CheckpointError) -> None:
    """A key must never steer a restore out of the folder (job-contracts § 6.1).
    ``error`` is the refusal's type: a MANIFEST read back refuses its key as
    an archive that does not read (:class:`ArchiveUnreadable`)."""
    if not key:
        raise error(f"{prefix}: an empty key is not a path.")
    if any(ord(c) < 0x20 or ord(c) > 0x7E for c in key):
        raise error(
            f"{prefix}: {key!r} contains non-printable or non-ASCII "
            f"characters.")
    if key.startswith("/") or "\\" in key:
        raise error(
            f"{prefix}: {key!r} must be a repo-relative POSIX path"
            f".")
    for part in key.split("/"):
        if part in ("", ".", ".."):
            raise error(
                f"{prefix}: {key!r} has an empty or dot component, which "
                f"could steer a restore outside the folder"
                f".")
        if part in NEVER_STORED:
            raise error(
                f"{prefix}: {key!r} names a store ({part}), and a restore "
                f"writing there would corrupt the history it is restoring "
                f"from.")


def parse_manifest(raw: bytes, where: str) -> Dict[str, Tuple[str, int]]:
    """Strict reader.  Returns ``{key: (sha256, size)}``.

    Refuses everything that is not exactly the canonical form — no field-count
    fallback, no header, no comments, no BOM tolerance.  A reader that guesses
    is a reader that restores the wrong bytes, and under content addressing a
    reader that tolerates two spellings cannot agree with the writer about the
    archive's name.
    """
    if raw == b"":
        return {}                       # legal: this state archived nothing
    if raw.startswith(b"\xef\xbb\xbf"):
        raise _bad(where, "starts with a UTF-8 BOM; the format is plain ASCII")
    if b"\r" in raw:
        raise _bad(where, "contains CR bytes; line endings are LF only")
    if not raw.endswith(b"\n"):
        raise _bad(where, "missing the final newline")
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError as e:
        raise _bad(where, f"non-ASCII byte at offset {e.start}") from e

    out: Dict[str, Tuple[str, int]] = {}
    keys: List[str] = []
    for idx, line in enumerate(text.split("\n")[:-1], start=1):
        if not line:
            raise _bad(where, f"line {idx} is blank")
        parts = line.split(_SEP)
        if len(parts) != 3:
            raise _bad(where, f"line {idx} has {len(parts)} tab-separated "
                              f"field(s); the format is exactly three")
        sha256, size_s, key = parts
        if not _SHA256_RE.fullmatch(sha256):
            raise _bad(where, f"line {idx}: {sha256!r} is not 64 lowercase "
                              f"hex characters")
        if not _SIZE_RE.fullmatch(size_s):
            raise _bad(where, f"line {idx}: {size_s!r} is not a decimal "
                              f"integer without leading zeros")
        _check_key(key, f"malformed MANIFEST in {where}, line {idx}",
                   error=ArchiveUnreadable)
        if key in out:
            raise _bad(where, f"line {idx}: {key!r} appears more than once")
        out[key] = (sha256, int(size_s))
        keys.append(key)
    if keys != sorted(keys):
        raise _bad(where, "lines are not sorted by key; two writers would "
                          "otherwise produce two different archives")
    return out


def manifest_digest(raw: bytes) -> str:
    """The archive's name: the sha256 of its own MANIFEST (§ 3).

    One value that locates the archive, proves it, and makes it impossible to
    modify without becoming a different archive.
    """
    return sha256_of_bytes(raw)


def archive_dir(root: Path, digest: str) -> Path:
    """``<root>/.binsnapshots/<digest>/`` — named by content, not by state."""
    if not _SHA256_RE.fullmatch(digest):
        raise ArchiveUnreadable(
            f"archive name {digest!r} is not a sha256 digest; an archive is "
            f"named by its MANIFEST's content.")
    return root / ARCHIVE_DIR / digest


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    """Write via a **unique** temp + ``os.replace``.

    Through :func:`molbuilder.persist.write_bytes`, so every persisted
    artifact writes the same way: a reader never sees a partial file, two
    writers never collide (the derived-name trap § 6 names), and the temp is
    staged beside its target, the rename inside one directory.  This name is
    this module's seam — the states tests inject failure through it.
    """
    from .persist import write_bytes
    write_bytes(target, data)


#: How many large files are fingerprinted at once: the hash releases the
#: interpreter while it works, so files hash side by side (measured: one at
#: a time 0.14 GB/s, eight 1.1 GB/s on a CPU without SHA instructions).
_HASH_WORKERS = 8


def sha256_all(paths: Sequence[Path]) -> List[str]:
    """The sha256 of each of ``paths``, in their order -- fingerprinted side
    by side (:data:`_HASH_WORKERS`), each through :func:`sha256_of`.  A file
    that cannot be read raises its own ``OSError``, as one would alone."""
    from concurrent.futures import ThreadPoolExecutor
    if len(paths) < 2:
        return [sha256_of(p) for p in paths]
    pool = ThreadPoolExecutor(min(_HASH_WORKERS, len(paths)))
    try:
        return list(pool.map(sha256_of, paths))
    finally:
        # A FILE THAT DOES NOT READ ends the read: the files not yet begun
        # are never read.
        pool.shutdown(wait=True, cancel_futures=True)


def _refuse_unstorable(root: Path, path: Path) -> str:
    """The archive key for *path*, or a refusal a person can act on.

    ``_check_key`` guards the MANIFEST against a key that could steer a restore
    out of the folder, and its message is written for whoever is reading the
    record.  Reaching it from a save means an ordinary file the user just
    created cannot be archived -- most often a name outside ASCII, which the
    format does not carry -- so the refusal has to say which file and what to
    do about it, rather than cite a format section.
    """
    key = archive_key(root, path)
    try:
        _check_key(key, "cannot archive")
        return key
    except CheckpointError as exc:
        raise CheckpointError(
            f"{path} cannot go into the archive: {exc}\n\n"
            f"This file is stored in `{ARCHIVE_DIR}/` rather than in git, and "
            f"the archive's record (MANIFEST) is plain ASCII.  Either rename "
            f"the file, or adjust `checkpoint.size_limit_bytes` / "
            f"`checkpoint.engines` in molbuilder.json so it goes to git "
            f"instead -- git carries the name unchanged.  Nothing was saved."
        ) from exc


# --------------------------------------------------------------------- #
#  Publishing an archive (A1, I1, § 6)                                  #
# --------------------------------------------------------------------- #


def _existing_by_sha(root: Path, wanted: Sequence[str]) -> Dict[str, Path]:
    """Where each of *wanted* already sits in the archive, if it does.

    Serves the *Disk cost* property (§ 12): identical content is stored once, so
    a second save of an unchanged 2 GB binary costs a directory entry.

    **Bounded, not exhaustive.**  It takes the hashes it is looking for and
    stops as soon as it has them all, because the alternative is parsing every
    MANIFEST of every archive on every save -- work that grows with the length
    of the history rather than with what is being saved, and that is paid even
    when the answer was found in the first directory.
    """
    index: Dict[str, Path] = {}
    outstanding = set(wanted)
    if not outstanding:
        return index
    base = root / ARCHIVE_DIR
    if not base.is_dir():
        return index
    # In name order -- a digest, so no order of time: the walk stops as soon
    # as every wanted content is found.
    for adir in sorted(base.iterdir()):
        if not outstanding:
            break
        man = adir / MANIFEST_NAME
        # A staging directory is not an archive until it is renamed into place;
        # indexing one would offer a half-written file for reuse.
        if not (adir.is_dir() and man.is_file()) or not _SHA256_RE.fullmatch(adir.name):
            continue
        try:
            entries = parse_manifest(man.read_bytes(), str(adir))
        except CheckpointError:
            continue                     # a damaged archive indexes nothing
        for key, (sha256, _size) in state_entries(entries).items():
            if sha256 in outstanding:
                index[sha256] = adir / key
                outstanding.discard(sha256)
    return index


def publish_archive(root: Path, big: Sequence[Path]) -> str:
    """Write the archive for *big* and return its digest (§ 6).

    Hash the source, copy into a private staging directory, **re-hash the
    copy** and compare, write the MANIFEST, then rename into place at the
    digest — *create if absent, never overwrite* (A1).  An archive at a given
    name always holds the same content, so there is nothing to replace and
    nothing to move aside.

    Re-hashing the copy is not belt-and-braces: if the MANIFEST's checksum came
    from the copy alone, a copy corrupted on the way to disk would be
    *self-consistent* and would verify against its own bad checksum forever.

    **New content is therefore read twice and written once, and that is the
    floor.** The source is hashed (its digest names the archive), copied, and
    the copy read back *from disk* -- reading back is the whole point, so
    hashing the buffer on the way past would prove nothing.

    **Content already in the archive is hard-linked instead of copied, and it
    is checked exactly the same way.**  A link avoids the *write*, never the
    read.  Verified *when written* is true;
    unchanged *since* is the assumption I2b exists because it fails, so a
    damaged inode would otherwise be linked into a brand-new archive whose
    MANIFEST disagrees with its own bytes from the moment it is published.
    """
    # The keys are checked BEFORE anything is hashed or copied: a name the
    # record cannot carry should cost a message, not a sweep over every
    # large file in the folder first.
    keys = [_refuse_unstorable(root, src) for src in big]
    try:
        # SIDE BY SIDE (:func:`sha256_all`): every large file is read for
        # its fingerprint on every save, so this is the save's floor.
        entries = [(sha, src.stat().st_size, key) for src, key, sha
                   in zip(big, keys, sha256_all(list(big)))]
    except OSError as exc:
        # S1 exempts nothing it does not name, so a file that cannot be read
        # STOPS the save rather than being quietly left out of it -- a
        # snapshot of most of a folder is not a snapshot of the folder.
        raise CheckpointError(
            f"cannot read {exc.filename or 'a large file'} in order to "
            f"archive it: {exc}.  Every file "
            f"in the folder is stored, so this stops the save rather than "
            f"producing a snapshot missing one file. "
            f"Fix the permissions, or move the file out of the calculation "
            f"folder.") from exc
    raw = format_manifest(entries)
    digest = manifest_digest(raw)
    final = archive_dir(root, digest)
    if (final / MANIFEST_NAME).is_file():
        # ALREADY PUBLISHED -- BUT THE NAME PROVES WHAT IT SHOULD HOLD, NOT
        # THAT IT STILL DOES.
        #
        # Returning on the strength of the name alone would make a save adopt
        # a damaged archive and report success.  I2b allows two outcomes --
        # "it matches, or it is refused".
        #
        # SHALLOW, and that is the considered answer rather than a shortcut.
        # Git commits over a corrupt object store without looking at it:
        # verification lives on the READ, where zlib gives it away for free,
        # and in `fsck`.  Our archive is raw, so the read cannot be free -- but
        # putting a full re-hash HERE would double the commonest save there is
        # (a tweak to an input, gigabytes of density matrices untouched) to
        # catch, one save earlier, damage that `restore` refuses anyway.  What
        # the cheap check still buys is the moment: right now the files that
        # could rebuild this archive are on disk.
        #
        # The way out is cheap and safe *because* the archive is content-
        # addressed: delete the damaged directory and save again, and it is
        # rebuilt byte-identically from the files still in the folder -- which
        # are the very files whose content matched, or this branch would not
        # have been reached.  Repairing it here instead would be molbuilder
        # quietly writing over an archive, which I1 does not allow it to do.
        try:
            verify_archive(root, digest, deep=False)
        except CheckpointError as exc:
            raise ArchiveUnreadable(
                f"the archive this save would reuse is damaged, so the state "
                f"would not be restorable: {exc}\n\n"
                f"Nothing was saved.  The archive is named by its content, so "
                f"removing it and saving again rebuilds it from the files in "
                f"this folder:\n"
                f"    rm -rf {archive_dir(root, digest)}\n"
                f"    {as_typed('checkpoint', 'save', '-m', chr(34) + '…' + chr(34))}"
            ) from exc
        return digest

    # A UNIQUE staging directory per publisher, not `<digest>.tmp`.
    #
    # Content addressing makes the FINAL name safe to race for -- same content,
    # same digest, same bytes -- but it makes the temporary name *collide*,
    # because two publishers of the same content agree about that too.  Sharing
    # it, one `rmtree`s the directory the other is still writing into: the
    # loser sees a vanished file, and the winner can publish a half-copied
    # archive under a name that promises the opposite.
    #
    # So the shared point is reduced to the single `os.replace` below, which is
    # atomic and already handles "somebody else got there first".
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=str(final.parent), prefix=digest + "."))
    index = _existing_by_sha(root, [sha for sha, _size, _key in entries])
    try:
        for sha256, _size, key in entries:
            src = root / key
            dst = tmp / key
            dst.parent.mkdir(parents=True, exist_ok=True)
            reuse = index.get(sha256)
            linked = False
            if reuse is not None and reuse.is_file():
                try:
                    os.link(reuse, dst)
                    linked = True         # no copy: the same inode, reused
                except OSError:
                    pass                  # cross-device or unsupported: copy
            if not linked:
                shutil.copy2(src, dst)
            # CHECKED THE SAME WAY WHETHER IT WAS COPIED OR LINKED.
            #
            # A hard link is the same inode that was verified when it was
            # first written; unchanged *since* is the assumption, and I2b
            # exists precisely because that assumption fails -- bit rot, or
            # somebody tidying a directory.  Reusing a damaged inode would
            # build a new archive whose MANIFEST disagrees with its own bytes
            # from the moment it is published.
            #
            # A link still avoids the write, which is the expensive half; it
            # does not avoid the read.
            if sha256_of(dst) != sha256:
                raise CheckpointError(
                    f"archive copy of {key!r} is corrupt: it does not match "
                    f"the source it was copied from.  Refusing to publish an "
                    f"archive that would verify against its own bad checksum"
                    f".")
            # AND THIS ARCHIVE'S OWN COPIES ARE OFFERED FOR REUSE TOO
            # (*identical content is stored once*, § 12): the index is built
            # from already-PUBLISHED archives, so without this two paths
            # holding the same bytes in the SAME save would each be copied in
            # full -- a stage carrying its predecessor's 2 GB density matrix
            # forward would cost 4 GB of archive, on every save.
            #
            # Added only after the verify, so nothing unchecked is ever offered
            # as a link target.  The MANIFEST is untouched by this: same shas,
            # same sizes, same keys, so the digest is identical and every
            # archive already on disk stays exactly as valid as it was.
            index.setdefault(sha256, dst)
        _atomic_write_bytes(tmp / MANIFEST_NAME, raw)
        try:
            os.replace(tmp, final)
        except OSError:
            if (final / MANIFEST_NAME).is_file():
                shutil.rmtree(tmp, ignore_errors=True)   # someone else won
            else:
                raise
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return digest


def verify_archive(root: Path, digest: str, *, deep: bool = True
                   ) -> Dict[str, Tuple[str, int]]:
    """Check an archive against its MANIFEST, touching nothing (I2).

    Returns the expected map, so a caller can act on what it just verified
    rather than reading the record twice.

    **Two depths, and it is § 7.2's split pointed at the archive** — who pays
    for exactness, and what being wrong costs.

    ``deep=True`` reads every file and compares its sha256.  This is what runs
    before a **restore**, and there it is not optional: unlike git's own
    objects, these are stored raw.  Git objects are zlib-compressed, so reading
    one validates it as a side effect — corrupt one and `git checkout` answers
    *"inflate: data stream error"* and restores nothing.  Ours would hand the
    bytes over, so the check has to be explicit.  This *is* our inflate check,
    not extra caution.

    ``deep=False`` reads the MANIFEST — one small file, whose digest is the
    archive's own name — and then checks existence and size.  It catches a lost
    archive, a truncated file, a deleted entry: the damage that actually
    happens, for a stat each.

    **A save uses the shallow one, and that is deliberate.** Git commits over a
    corrupt object store without looking at it; verification belongs on the
    read and in `fsck`, not on every write.  Re-hashing here would double the
    cost of the commonest save there is — a tweak to an input, with gigabytes
    of density matrices untouched — to catch, one save earlier, damage the
    restore refuses anyway.  What the shallow check still buys is the moment:
    at save time the files that could rebuild the archive are still on disk.
    """
    adir = archive_dir(root, digest)
    man = adir / MANIFEST_NAME
    if not man.is_file():
        raise ArchiveUnreadable(
            f"archive {digest[:12]}… is missing: no {MANIFEST_NAME} at {adir}. "
            f"The state that names it recorded this archive, so it was lost"
            f".")
    raw = man.read_bytes()
    if manifest_digest(raw) != digest:
        raise ArchiveUnreadable(
            f"archive {digest[:12]}…: its {MANIFEST_NAME} does not hash to the "
            f"name it is stored under.  The record was modified"
            f".")
    # A STATE'S ENTRIES ALONE (:func:`state_entries`): an archive saved
    # before the engines' scratch was left out may hold it, or a save may
    # have cleared it -- no state needs it back (S1).
    expected = state_entries(parse_manifest(raw, str(adir)))
    for key, (sha256, size) in expected.items():
        src = adir / key
        if not src.is_file():
            raise ArchiveUnreadable(
                f"archive {digest[:12]}…: {MANIFEST_NAME} lists {key!r} but "
                f"the file is missing; refusing to restore.")
        if src.stat().st_size != size:
            raise ArchiveUnreadable(
                f"archive {digest[:12]}…: {key!r} is {src.stat().st_size} "
                f"bytes, the record says {size}; refusing to restore.")
    if deep:
        keys = sorted(expected)
        try:
            got = sha256_all([adir / key for key in keys])
        except OSError as exc:
            raise ArchiveUnreadable(
                f"archive {digest[:12]}…: {exc.filename or 'a file'} cannot "
                f"be read: {exc}; refusing to restore.") from exc
        for key, sha in zip(keys, got):
            if sha != expected[key][0]:
                raise ArchiveUnreadable(
                    f"archive {digest[:12]}…: {key!r} does not match its "
                    f"recorded sha256; refusing to restore.")
    return expected


# --------------------------------------------------------------------- #
#  The trailer -- one value that is both pointer and proof (I2b)        #
# --------------------------------------------------------------------- #

TRAILER = "Manifest-SHA256"
CALC_TRAILER = "Calculation"
_TRAILERS = (TRAILER, CALC_TRAILER)

def check_calculation_name(name: str) -> str:
    """L3: refuse a name that would have to be repaired to be used -- it is
    written verbatim in every state's message and never rewritten, so a
    name needing repair is refused rather than quietly fixed: silently
    normalising an id would decouple the history's name from the
    folder's."""
    if not NAME_TOKEN.fullmatch(name or ""):
        raise CalculationNameError(
            f"calculation name {name!r} is not [{NAME_CHARS}]+.  It is written "
            f"verbatim into every state and never rewritten, so a name that "
            f"needs repair is refused rather than quietly changed -- fixing it "
            f"silently would decouple this history's name from the folder's"
            f".")
    return name


def message_with_trailers(note: str, digest: str, calculation: str) -> str:
    """A state's message: your note, then what the state is *of* and *holds*.

    Both trailers are appended by the SAVE, never by a note helper: a save may
    carry any note at all, and hanging them off a helper would let every save
    that skipped it ship unanchored and unnamed (I2b, L3).
    """
    return (f"{note.rstrip()}\n\n"
            f"{CALC_TRAILER}: {calculation}\n"
            f"{TRAILER}: {digest}\n")


def _trailer_block(message: str) -> Tuple[List[str], List[str]]:
    """Split a message into ``(note_lines, trailer_lines)``.

    Trailers are the **last** block of ``Key: value`` lines, which is git's own
    convention and not a preference.  Scanning the whole message instead lets a
    note that happens to begin *"Calculation: rerun with a tighter mesh"* be
    eaten as a trailer -- vanishing from the note AND becoming the calculation's
    name.  A note is free text a person wrote; only the tail is ours.
    """
    lines = message.splitlines()
    end = len(lines)
    while end and not lines[end - 1].strip():
        end -= 1                                  # ignore trailing blank lines
    start = end
    while start and any(lines[start - 1].startswith(k + ":") for k in _TRAILERS):
        start -= 1
    if start == end:
        return lines, []
    return lines[:start], lines[start:end]


def _trailer_value(message: str, key: str) -> Optional[str]:
    _note, trailers = _trailer_block(message)
    for line in trailers:
        if line.startswith(key + ":"):
            return line.split(":", 1)[1].strip() or None
    return None


def trailer_of(message: str) -> Optional[str]:
    """The archive digest a state names, or None if it carries no anchor."""
    value = _trailer_value(message, TRAILER)
    return value if value and _SHA256_RE.fullmatch(value) else None


def calculation_of(message: str) -> Optional[str]:
    """Which calculation this state belongs to (L3).

    Why a state carries it at all: a folder can be copied to a cluster or
    opened a year later, and a history whose states say only "stage 2
    converged" cannot say which calculation that was.
    """
    return _trailer_value(message, CALC_TRAILER)


def note_of(message: str) -> str:
    """The note, without the trailers -- what a person reads in a list."""
    note_lines, _trailers = _trailer_block(message)
    return "\n".join(note_lines).strip()


# --------------------------------------------------------------------- #
#  Repo -- the class every surface goes through (§ 15)                  #
# --------------------------------------------------------------------- #

#: One ref per state, so **every state stays reachable forever** whatever else
#: is restored afterwards (A6).  HEAD still says where the folder *stands*, but
#: reachability no longer rides on it -- which is what lets a restore move the
#: folder without leaving the state it moved away from unreferenced.
_STATE_REF = "refs/molbuilder/state/"


class Repo:
    """A calculation folder under checkpointing.

    **Contract:** `execution/checkpointing.md`.  The vocabulary is the
    contract's: a **state** is a saved snapshot of the whole folder, a **tag**
    is a name you gave one, and the folder always **stands at** exactly one
    state (§ 5).  There are no branches and no lines; a fork is what happens
    when you save from a restored state (§ 7.1).
    """

    def __init__(self, path: str) -> None:
        self.path = str(path)
        self.root = Path(path)

    # -- setup ---------------------------------------------------- #

    @property
    def initialized(self) -> bool:
        return (self.root / HISTORY_DIR).is_dir()

    def require_init(self) -> None:
        """Refuse a folder with no history, saying how to give it one -- the
        one sentence the command line and the page both say."""
        if not self.initialized:
            raise NotACheckpointFolder(
                f"{self.path} is not a checkpoint folder; run "
                f"`{as_typed('checkpoint', 'init')}` first.")

    def init(self, engine: Optional[str] = None,
             note: str = "set up",
             calculation: Optional[str] = None) -> Optional["State"]:
        """Make this folder a checkpoint folder and save its first state.

        One repository per calculation (L1).  A folder inside a calculation's
        folder is refused, naming it: that calculation's history covers it.
        A folder whose subdirectories are
        working dirs is accepted only when this folder declares them one
        calculation by carrying its description; without one, several
        independent calculations would share a history and rewind together.
        """
        # A FOLDER INSIDE A CALCULATION'S FOLDER is covered by that
        # calculation's history: a history of its own is refused, naming it
        # (L1; `project-layout.md` § 7, invariant 2a) -- before the repair
        # below, so a folder in it that someone ran `git init` in by hand
        # is not adopted as one.
        outer = calculation_above(self.root)
        if outer is not None:
            raise NestedRepoRefusedError(
                f"{self.path}: cannot init -- it lies inside the calculation "
                f"{outer}, whose history covers it: one history per "
                f"calculation.  Save its state with that calculation's, at "
                f"{outer}; a calculation of its own goes in a folder of its "
                f"own beside it.")
        if self.initialized:
            # Idempotent, and honestly typed: a folder somebody ran `git init`
            # in by hand is "initialised" with no state to stand at, so this is
            # Optional rather than a State that might not be there.
            #
            # THAT FOLDER WOULD OTHERWISE ESCAPE L3.  § 2.0 says people run
            # bare git in these directories, and a folder already
            # `git init`-ed never reaches the name check below.  Setting it
            # here makes `init` the verb
            # that repairs such a folder -- and `--calculation` the way to give
            # it a name its directory cannot spell.
            if not self._configured_calculation():
                _run_git(["config", "molbuilder.calculation",
                          check_calculation_name(calculation or self.root.name)],
                         cwd=self.path)
            self.name_engine(engine)
            return self.standing_at()
        working, inner = _scan_subtree(self.root)
        if inner:
            raise NestedRepoRefusedError(
                f"{self.path}: cannot init -- these subdirectories are already "
                f"checkpoint folders: {inner}.  A history inside a history "
                f"cannot be restored consistently.")
        # A CALCULATION'S ROOT IS WHERE ITS DESCRIPTION IS (`calcdirs.
        # described`): the description is what says the subdirectories are
        # its stages, so they share one history.
        if working and not described(self.root):
            raise NestedRepoRefusedError(
                f"{self.path}: cannot init -- nested working dirs present: "
                f"{working}, and nothing here says they belong to one "
                f"calculation.  Its root should carry the description that "
                f"says so ({_TASK_FILENAME}).")
        name = check_calculation_name(calculation or self.root.name)
        _run_git(["init", "-q"], cwd=self.path)
        _run_git(["config", "molbuilder.calculation", name], cwd=self.path)
        self.name_engine(engine)
        # `.gitignore` is not written here: `save` regenerates it as its first
        # act (I2b), so writing it twice only creates a second place the
        # derivation happens.
        return self.save(note)

    def _engine(self) -> Optional[str]:
        """Which config entry this folder's saves use (§ 4).

        Kept in the repository's own git config -- inside ``.git/``, which is
        never stored (S1) and is not a file anybody edits by hand.  It is
        **not** a second classification: it names which entry to read, while
        the patterns and the size limit stay in molbuilder.json (S1c).

        Losing it is safe by design -- an unnamed engine resolves to
        ``generic``, which measures every file and is "always correct and
        merely measures more"; an engine's scratch is asked of no engine
        (`warmfiles.is_scratch`).  It is persisted so that property costs a
        stat sweep only when nobody said what the engine was, rather than
        always.
        """
        if not self.initialized:
            return None
        out = _run_git(["config", "--get", "molbuilder.engine"],
                       cwd=self.path, check=False).stdout.strip()
        return out or None

    def name_engine(self, engine: Optional[str]) -> None:
        """Record which engine this folder's saves classify by (§ 4) when
        none is recorded -- by :meth:`init`, an initialised folder's
        included: the history's first save, whose caller names the
        calculation's engine (:func:`save_before`), or ``checkpoint init
        --engine``.  Recorded later, it would change the generated
        `.gitignore` and make a state of nothing the person changed.  An
        engine already recorded is the folder's own, and is never
        replaced."""
        if engine and self._engine() is None:
            _run_git(["config", "molbuilder.engine", str(engine)],
                     cwd=self.path)

    def _configured_calculation(self) -> Optional[str]:
        """The name this folder was given, or None if it was never set."""
        out = _run_git(["config", "--get", "molbuilder.calculation"],
                       cwd=self.path, check=False).stdout.strip()
        return out or None

    def calculation(self) -> str:
        """Which calculation this folder's history belongs to (L3).

        Defaults to the folder's own name, which is what a person recognises,
        and is fixed at init: it is written verbatim into every state, so
        changing it later would make one history claim two names.

        **Read-only and unvalidated on purpose.**  ``checkpoint config`` and the
        panel show this on folders that may be in any condition, and a reader
        that raises turns "your name needs fixing" into "this folder cannot be
        looked at".  The refusal L3 asks for belongs where the name is
        *written into a state*, which is :meth:`save`.
        """
        self.require_init()
        return self._configured_calculation() or self.root.name

    def classification(self) -> Dict[str, object]:
        """Which files this folder's saves send to the archive (§ 4, S1c).

        Public: ``checkpoint config`` prints it, and a private name a
        surface reaches past is not a seam, it is a seam being ignored.

        Resolves through :func:`classification_for`, whose name differs from
        this one on purpose: a module function and a method sharing one name
        read like a recursive call to anyone skimming the body.
        """
        return classification_for(self._engine())

    def _manifest_of(self, state: "State") -> Dict[str, Tuple[str, int]]:
        """What *state* held, read off its own record (I2b, I2c).

        **Damage is named, never absorbed.**  An empty record for a state with
        no digest, or a digest whose archive is gone, would make every
        archived file look newly added.  I2b's whole point is that those are two different observations:
        verification matches or it is refused, and there is no third answer.
        """
        if not state.archive:
            raise ArchiveUnreadable(
                f"state {state.short} carries no archive digest, so what it "
                f"held cannot be read.  Every state carries one from the first "
                f"onwards — including states that archived nothing — so this "
                f"is damage rather than a state without big files"
                f".")
        adir = archive_dir(self.root, state.archive)
        man = adir / MANIFEST_NAME
        if not man.is_file():
            raise ArchiveUnreadable(
                f"the archive for state {state.short} is missing: no "
                f"{MANIFEST_NAME} at {adir}.  The state records that archive, "
                f"so it was lost rather than never written, and nothing here "
                f"can be called saved or unsaved until that is resolved.\n\n"
                f"Two ways on, and neither needs git:\n"
                f"    {as_typed('checkpoint', 'save', '-m', chr(34) + '…' + chr(34))}\n"
                f"        records what is on disk now -- and rebuilds THIS "
                f"archive byte-identically if those large files are "
                f"unchanged, since an archive is named by its content;\n"
                f"    molbuilder's `checkpoint restore --force`, another "
                f"state's name after it,\n"
                f"        leaves this state, accepting whatever is here.\n")
        raw = man.read_bytes()
        if manifest_digest(raw) != state.archive:
            raise ArchiveUnreadable(
                f"state {state.short}: its {MANIFEST_NAME} does not hash to "
                f"the name it is stored under.  The record was modified"
                f".")
        return parse_manifest(raw, str(man))

    # -- states ---------------------------------------------------- #

    #: One record per state, one call for any number of them.  ``%D`` carries
    #: the tags pointing at each commit, which is why nothing has to ask git a
    #: second time per state.
    _FORMAT = "%H%x1f%P%x1f%aI%x1f%D%x1f%B%x1e"

    @staticmethod
    def _tags_from_decoration(decoration: str) -> Tuple[str, ...]:
        """The tag names in a ``%D`` decoration.

        ``%D`` also lists HEAD and the per-state ref; neither is a tag, and only
        tags are a user's names for a state (L4).
        """
        names = []
        for part in decoration.split(","):
            part = part.strip()
            if part.startswith("tag:"):
                names.append(part[4:].strip())
        return tuple(sorted(names))

    @classmethod
    def _parse_states(cls, out: str) -> List["State"]:
        states = []
        for record in out.split("\x1e"):
            if not record.strip():
                continue
            sha, parents, at, decoration, message = (
                record.split("\x1f", 4) + [""] * 5)[:5]
            states.append(State(
                id=sha.strip(),
                note=note_of(message),
                parent=parents.split()[0] if parents.strip() else None,
                at=at.strip(),
                archive=trailer_of(message),
                calculation=calculation_of(message),
                tags=cls._tags_from_decoration(decoration)))
        return states

    def _state_from(self, sha: str) -> "State":
        out = _run_git(["show", "-s", "--format=" + self._FORMAT, sha],
                       cwd=self.path).stdout
        found = self._parse_states(out)
        if not found:
            raise NoSuchRefError(f"{sha!r} does not name a state in {self.path}.")
        return found[0]

    def standing_at(self) -> Optional["State"]:
        """The one state the folder is currently at (§ 5).

        Set by `init`, by `save`, and by `restore`.  Everything `status` reports
        is measured against it and never against the newest state, which is why
        going back does not make the whole folder read as modified.
        """
        self.require_init()
        r = _run_git(["rev-parse", "HEAD"], cwd=self.path, check=False)
        sha = r.stdout.strip()
        return self._state_from(sha) if r.returncode == 0 and sha else None

    def states(self, limit: Optional[int] = None) -> List["State"]:
        """Every state, newest first.  Nothing is ever removed (A6).

        Topological order, not date order.  Several states can share a second --
        a scripted sweep saves faster than the clock ticks -- and a tie there
        would print a child above its own parent.  Topology cannot tie: a state
        always follows the state it came from.
        """
        self.require_init()
        argv = ["log", "--topo-order", "--format=" + self._FORMAT,
                "--glob=" + _STATE_REF + "*"]
        if limit is not None:
            argv.insert(1, f"-n{int(limit)}")
        out = _run_git(argv, cwd=self.path, check=False).stdout
        return self._parse_states(out)

    def files_ever_held(self, folder) -> set:
        """Every file any state ever held in ``folder`` -- a folder of this
        calculation, as the calculation names it, never through a link it
        may be -- by its path from ``folder``: what a restore may have taken
        away, which a new entry must not stand in for (a run's number,
        `project-layout.md` § 4.3).  Empty before the first state, and for a
        folder outside the calculation."""
        if not self.initialized:
            return set()
        rel = os.path.relpath(os.path.abspath(folder),
                              os.path.abspath(self.root))
        if rel == os.pardir or rel.startswith(os.pardir + os.sep):
            return set()
        prefix = Path(rel).as_posix() + "/"
        out = _run_git(["log", "--format=", "--name-only",
                        "--glob=" + _STATE_REF + "*", "--", prefix],
                       cwd=self.path, check=False).stdout
        return {line[len(prefix):] for line in out.splitlines()
                if line.startswith(prefix)}

    def resolve(self, name: str) -> str:
        """A state id or a tag -> the state's id.  One kind of argument (§ 5)."""
        self.require_init()
        r = _run_git(["rev-parse", "--verify", "--quiet", f"{name}^{{commit}}"],
                     cwd=self.path, check=False)
        sha = r.stdout.strip()
        if r.returncode != 0 or not sha:
            raise NoSuchRefError(
                f"{name!r} does not name a state or a tag in {self.path}.")
        return sha

    # -- what is unsaved ------------------------------------------- #

    def status(self, deep: bool = False) -> "FolderStatus":
        """Where the folder stands, and what differs from it (§ 5, A5).

        Three shapes -- changed, added, deleted -- covering text and big files
        alike.  **git is not asked about big files at all**: the always-large
        families are gitignored and the rest are kept out of the index by the
        save's pathspec, so git either cannot see them or sees them as
        untracked, and neither answer is the truth.  They are compared against
        the standing state's MANIFEST, which is the record of what that state
        held (I2c).

        **Two depths, and the difference is who pays for exactness.**

        ``deep=False`` (the default) is the *display*: size and timestamp only,
        never content.  It answers the sidebar on every directory-enter and the
        CLI's ``list``, where reading a 2 GB density matrix to draw a badge is a
        cost the answer does not earn.

        **Its blind spot is a same-size file whose mtime is not more than a
        second past the standing state's timestamp**.  The comparison is ``>``, and it has to be: a restore writes archived
        files with ``copy2``, so a legitimately restored file carries an mtime
        far OLDER than the state, and anything stricter would call every
        restored folder unsaved.  The cost of that is that an mtime-preserving
        arrival -- ``cp -p``, ``tar -x``, or the ``rsync`` § 2 recommends for
        moving a folder between machines -- lands under the threshold whatever
        its content.  Being wrong here still costs nothing, because **nothing
        is moving**: it is a sentence on a screen, and every operation that can
        lose something asks with ``deep=True``.

        ``deep=True`` hashes.  It is what runs before an operation that changes
        the folder, where being wrong costs data rather than a sentence, and it
        is what a Refresh control asks for when somebody wants certainty now.
        """
        if not self.initialized:
            return FolderStatus(path=self.path, initialized=False)
        here = self.standing_at()
        cls = self.classification()           # read once; it hits the filesystem
        edited = not gitignore_is_current(self.root, cls["always_large"],
                                          cls["in_neither"])
        changed, added, deleted = set(), set(), set()

        big = big_files(self.root, int(cls["size_limit_bytes"]),
                        cls["always_large"])
        on_disk = {archive_key(self.root, p): p for p in big}

        expected: Dict[str, Tuple[str, int]] = {}
        if here is not None:
            # A STATE SAVED BEFORE THE SCRATCH WAS LEFT OUT may hold some: it
            # is no work of the folder's, saved or not (S1).
            expected = state_entries(self._manifest_of(here))

        def _archives(name: str) -> bool:
            """Is this git talking about a file the archive owns?

            git's view of a big file is noise and must be dropped.  A file that
            is big by *size* rather than by *name* cannot be named in
            `.gitignore`, so git sees it as untracked and would report it as
            added on every status -- including immediately after it was saved.
            The MANIFEST comparison below is the only thing entitled to speak
            about these (I2c).
            """
            return name in on_disk or name in expected

        # `-z`, and that matters for correctness rather than parsing taste.
        # In its default form git C-escapes non-ASCII names and wraps anything
        # containing a space in double quotes, so `my runs/job.DM` arrives as
        # `"my runs/job.DM"`: a string that matches no key, slips past the
        # guard above, and makes a saved big file read unsaved forever.  With
        # -z the records are NUL-separated and never quoted.
        git_says: Dict[str, str] = {}
        fields = _run_git(["status", "--porcelain", "-z", "-uall"],
                          cwd=self.path).stdout.split("\0")
        idx = 0
        while idx < len(fields):
            record = fields[idx]
            idx += 1
            if len(record) < 4:               # the trailing empty field
                continue
            code, name = record[:2], record[3:]
            # WHAT NO COPY CARRIES IS NO WORK OF THE FOLDER'S (S1), whatever
            # git says of it -- an engine's scratch an older save tracked
            # reads "deleted" when a walk empties its folder.
            if never_carried(Path(name).name):
                if code[0] in ("R", "C"):
                    idx += 1
                continue
            if code[0] in ("R", "C"):
                # A rename or copy carries its SOURCE in the next field.  Read
                # as one record it becomes the path `old -> new`, which names
                # nothing on disk and cannot be matched, saved or restored.
                source = fields[idx] if idx < len(fields) else ""
                idx += 1
                if source:
                    git_says[source] = "D "   # the pair is a delete and an add
                git_says[name] = "A "
                continue
            git_says[name] = code

        # Which files the standing state held **in git**.  A5's three shapes ask
        # whether *the state held a file at this path*, and a state holds files
        # in BOTH stores -- so answering from the MANIFEST alone calls a file
        # that crossed the size limit "added", when the state had it all along.
        tracked = set(_tracked(self.path))

        for name, code in git_says.items():
            if _archives(name):
                continue                      # the archive's business, below
            if code == "??" or code[0] == "A":
                added.add(name)
            elif "D" in code:
                deleted.add(name)
            else:
                changed.add(name)

        # I2c: what is unsaved is measured against the standing state's
        # MANIFEST -- the record of what that state HELD -- unioned with what
        # the classification says is big NOW, which is the only way a
        # brand-new big file is noticed.  Iterating the classification alone
        # would report a file as *deleted* the moment it stopped matching an
        # always-large pattern, while it sat untouched on disk.
        # Cheap first, exact only when it has to be.  This runs on every
        # directory-enter in the sidebar (docs/web/projects.md), and a folder
        # holding a 2 GB density matrix must not be read end-to-end to answer
        # "is anything unsaved".  A different SIZE is already an answer; only a
        # same-size file that was touched after the state was saved needs
        # hashing, and an untouched one cannot have changed.
        saved_at = _epoch_of(here.at) if here is not None else None
        for key in set(expected) | set(on_disk):
            path = self.root / key
            if not path.is_file():
                deleted.add(key)
                continue
            want = expected.get(key)
            if want is None:
                # Not in the standing state's archive.  That is only "added" if
                # the state had NO file at this path -- and it may well have had
                # one in git, which is what happens when a file crosses the size
                # limit.  A5's shapes are about the file, not about which store
                # held it.
                if key in tracked:
                    # git tracked it, so the state held it.  Whether it differs
                    # is git's own answer: a modification shows in the porcelain
                    # above, and silence there means the bytes still match what
                    # the state holds.  A file that merely got RECLASSIFIED --
                    # the size limit moved, nothing was touched -- is therefore
                    # not unsaved, and saying it was would be the false alarm
                    # § 7.2 warns trains people to ignore the real one.
                    if key in git_says:
                        changed.add(key)
                else:
                    added.add(key)
                continue
            stat = path.stat()
            if stat.st_size != want[1]:
                changed.add(key)              # a different size is an answer
                continue
            if not deep and saved_at is not None:
                # ONE SECOND of tolerance, and it is resolution rather than
                # slack.  A state's timestamp is whole seconds; a file's is
                # not.  Save a file at 12:00:00.3 and the state records
                # 12:00:00, so a bare `>` calls the file newer than the state
                # that just saved it -- the folder would read unsaved the
                # instant after a save, which is the normal flow and not a
                # corner case.
                #
                # What this cannot see is a same-size file whose mtime is not
                # more than a second past the state -- which includes an mtime
                # OLDER than the state, not merely a rewrite inside the same
                # second.  `>` is deliberate and cannot be tightened: `restore`
                # copies with `copy2`, so a correctly restored file carries the
                # mtime it had when it was archived, and `!=` would report an
                # entire folder unsaved the moment you went back to it.  So an
                # mtime-preserving arrival (`cp -p`, `tar -x`, `rsync -a`)
                # passes here whatever it contains.
                #
                # AND DO NOT COMPARE AGAINST THE ARCHIVE'S OWN COPY INSTEAD.
                # It looks exact and free -- one `copy2` makes both, so the two
                # mtimes agree by construction -- but identical content is
                # stored once (§ 12), so an archive's copy carries the mtime of
                # the FIRST time those bytes were archived, whether the whole
                # directory was reused or the one file hard-linked.  A rerun
                # writing byte-identical output would then read unsaved
                # PERMANENTLY.  § 7.2 records that door and the test is
                # `test_a_rerun_that_writes_identical_bytes_still_reads_clean`.
                #
                # All of it accepted deliberately: nothing moves on a status
                # call, so being wrong costs a sentence and not a byte, and
                # every operation that CAN lose something checks content.
                if stat.st_mtime > saved_at + 1:
                    changed.add(key)
                continue
            # Falls through to the exact comparison when asked for it -- and
            # also when the state's timestamp is unreadable, because "cannot
            # rule it out cheaply" must mean *check*, not *assume changed*.
            if sha256_of(path) != want[0]:
                changed.add(key)

        return FolderStatus(
            path=self.path, initialized=True,
            standing_at=here,
            changed=tuple(sorted(changed - added - deleted)),
            added=tuple(sorted(added)), deleted=tuple(sorted(deleted)),
            ignore_edited=edited)

    # -- save ------------------------------------------------------ #

    def _ignored(self, keys: Sequence[str]) -> set:
        """Which of *keys* git has already been told to skip.

        Asked of git rather than derived, because there are two sources and
        only one of them is ours: the generated block (the always-large
        families) and whatever the user wrote above or below the markers, which
        S1a leaves alone deliberately.  Guessing would mean naming an ignored
        path in a pathspec, which `git add` refuses outright.

        **DO NOT ADD ``--no-index`` HERE.**  It reads like the more careful
        flag and it would reinstate the blob leak.  `check-ignore` consults the
        index by default, so a **tracked** file is reported as *not* ignored --
        which is exactly right, because the question this asks is not "do the
        ignore rules match it" but "would ``git add`` otherwise take it".  git
        stages a tracked file regardless of any pattern.  With ``--no-index`` a
        file that a config change just reclassified would be called ignored,
        dropped from the exclusion list, and re-staged by `add` -- writing its
        blob into `.git/objects`, which is what § 3 forbids.
        """
        if not keys:
            return set()
        result = _run_git(["check-ignore", "-z", "--stdin"], cwd=self.path,
                          check=False, stdin="\0".join(keys))
        return {name for name in result.stdout.split("\0") if name}

    def save(self, note: str) -> Optional["State"]:
        """Save the folder as a new state.  The note is required (L3).

        The new state's parent is **where the folder stood**, then the folder
        stands at the new state.  That is the whole of the branching mechanism
        (§ 7.1): you never declare a fork, you save from where you are.

        Returns ``None`` when nothing changed.
        """
        self.require_init()
        if not (note or "").strip():
            raise InputError(
                "a state needs a note saying what happened and what you were "
                "about to do -- it is the only thing that answers the question "
                "you bring to a history a month later, and it is not "
                "defaulted.")
        # L3's other half, checked HERE because this is where the name is
        # written verbatim into a state.  `init` refuses a name needing repair,
        # but a folder somebody had already `git init`-ed never passes that
        # gate (§ 2.0 says they do).  `calculation()` stays unvalidated so read-only surfaces
        # still work on such a folder; the refusal lands on the write.
        try:
            check_calculation_name(self.calculation())
        except CalculationNameError as exc:
            raise CalculationNameError(
                f"{exc}\n\nThis folder is a git repository that molbuilder did "
                f"not name -- most likely `git init` was run here by hand. "
                f"Give it one -- molbuilder's `checkpoint init "
                f"--calculation`, the name after it -- and nothing else "
                f"changes.  Nothing was saved.") from exc
        cls = self.classification()
        always = cls["always_large"]
        # I2b: `.gitignore` records a DERIVATION, so the derivation is the
        # check -- regenerating it every save is what makes a hand edit
        # harmless rather than a file silently dropped from every store.
        write_gitignore(self.root, always, cls["in_neither"])
        big = big_files(self.root, int(cls["size_limit_bytes"]), always)
        keys = [archive_key(self.root, path) for path in big]

        # WHAT NO COPY CARRIES THAT AN OLDER SAVE TRACKED (a small one
        # went to git: an engine's scratch, a reading's claim) leaves the
        # index FIRST -- the ignore rules do not reach a tracked file, so
        # `add` below would write its new bytes into `.git/objects`.  In
        # neither store (S1); the file itself stays.
        tracked_scratch = [name for name in _tracked(self.path)
                           if never_carried(Path(name).name)]
        _untrack(self.path, tracked_scratch)

        # THE BIG FILES ARE NEVER SHOWN TO `git add`, and that is not an
        # optimisation.  `add` hashes, compresses and WRITES every file it is
        # given: a big file reaching it lands in `.git/objects` and stays
        # there, because the `rm --cached` below only drops the index entry.
        # The blob is then on disk forever, re-created on every save, for a
        # file § 3 says never goes into git.  "Every file is in exactly one
        # store" has to be true of the object database, not just of the index.
        #
        # `:(exclude,literal)` is exact -- no glob, so a path holding `[`, `*`
        # or a space is excluded as itself and nothing else.
        #
        # Only the files git would OTHERWISE TAKE are named.  `git add` refuses
        # a pathspec that names an ignored path -- even to exclude it -- and
        # the always-large families are ignored already, by the block this save
        # just regenerated.  So the exclusions are exactly the files that are
        # big by MEASUREMENT, which is the set that has no other way to be kept
        # out of git (the size gate cannot be a gitignore pattern).
        ignored = self._ignored(keys)          # one call, not one per key
        excludes = [f":(exclude,literal){key}"
                    for key in keys if key not in ignored]
        _run_git(["add", "-A", "--", ".", *excludes], cwd=self.path)

        # A SYMLINK IS NEVER LARGE, so an always-large hint must not reach it.
        #
        # S1b lets a name skip a *measurement* for a family that is always big.
        # A link has no size worth measuring -- it is twenty bytes of path text
        # -- so for a link the hint is simply wrong: `.gitignore` would send
        # a person's `02_tight/run-0/job.DM -> /scratch/job.DM` to the store
        # that does not take links, and it would be in NEITHER store: `add` skips it as
        # ignored, the archive skips it as a link, and a restore neither
        # brings it back (git never had it) nor removes it (`git clean`
        # without `-x` leaves ignored paths alone).
        #
        # `-f` ONLY for links, and that limit is the whole safety of it: forcing
        # a big *file* past the ignore rules is S1's losing branch, a blob in
        # `.git/objects` on every save.
        links = [archive_key(self.root, path)
                 for path in walk_symlinks(self.root)]
        swallowed = sorted(self._ignored(links))
        if swallowed:
            _run_git(["add", "-f", "--", *swallowed], cwd=self.path)
        # S7: a file that was small last save and is big now is still in the
        # index, and the pathspec above cannot remove it -- excluded means
        # untouched.  This is the half that makes a category change complete:
        # a file leaves the store it came from.  (The reverse direction needs
        # nothing: a file that shrank is no longer excluded, so `add` takes it.)
        _untrack(self.path, keys)

        digest = publish_archive(self.root, big)
        here = self.standing_at()
        staged = _run_git(["diff", "--cached", "--name-only"],
                          cwd=self.path, check=False).stdout.strip()
        state = None                      # nothing changed, in either store
        if staged or here is None or here.archive != digest:
            _run_git(["commit", "-q", "--allow-empty", "-m",
                      message_with_trailers(note, digest, self.calculation())],
                     cwd=self.path)
            sha = _run_git(["rev-parse", "HEAD"], cwd=self.path).stdout.strip()
            _run_git(["update-ref", _STATE_REF + sha, sha], cwd=self.path)
            state = self._state_from(sha)
        # THE OLD STATES' SCRATCH GOES TOO (S1, I1): bytes no state holds,
        # cleared once the state is recorded, and never at its cost.
        prune_scratch(self.root)
        return state


    # -- restore ---------------------------------------------------- #

    def restore(self, state: str, force: bool = False) -> "State":
        """Make the folder equal *state* exactly (A5), or refuse (A2, A4).

        ``state`` is a state id or a tag -- the one kind of argument there is.

        Order is the rule.  The two refusals come first because they are about
        the **target** -- an unknown state or an archive that does not verify
        means the operation cannot happen at all, and nobody should be asked to
        accept a loss for an operation that then fails for an unrelated reason.
        The question about unsaved work comes last, immediately before the
        first byte moves.

        A restore is whole or it does not happen (A4): text and big files are
        one state, and returning half of one save and half of another produces
        a folder no save ever held.
        """
        self.require_init()
        sha = self.resolve(state)                     # refusal 1: unknown
        target = self._state_from(sha)
        if not target.archive:
            raise ArchiveUnreadable(
                f"state {target.short} carries no archive digest, so what it "
                f"held cannot be checked.  Refusing to restore from a record "
                f"that cannot be verified.")
        # A STATE'S ENTRIES ALONE -- an engine's scratch is in no state (S1).
        expected = verify_archive(self.root, target.archive)       # refusal 2

        # THE QUESTION, LAST -- AND ONLY WHEN THERE IS A QUESTION TO ASK.
        #
        # `force` IS the answer (§ 5: "--force ... answers yes, for a script"),
        # so asking is pure cost once it is set: every large file would be
        # hashed for a message nobody sees, and `status` reads the standing
        # state's MANIFEST, so a damaged archive of the state you are LEAVING
        # would refuse a restore whose target is intact -- leaving no verb
        # that could move the folder anywhere (§ 2.0).
        #
        # DEEP when it is asked, because this is the moment the folder is about
        # to change: "what will be lost" is answered by content, never by a
        # timestamp.  The cheap read exists for drawing a badge (§ 7.2).
        if not force:
            here = self.status(deep=True)
            if not here.clean:
                raise DirtyWorkingTreeError(
                    "this folder has work that is not saved, and restoring "
                    "will lose it:\n"
                    + _describe(here)
                    + "\n\nSave it first with `"
                    + as_typed("checkpoint", "save", "-m", '"…"')
                    + "`, or pass --force to accept the loss.")

        # --- from here on the folder is being changed --------------- #
        _run_git(["checkout", "--force", "--detach", sha], cwd=self.path)
        _run_git(["clean", "-fdq"], cwd=self.path)

        # Everything the target did not hold is removed -- not a loss, and not
        # warned about (A5): those files are still in the state that holds
        # them, and a .DM the target never held, left in a run folder, is
        # exactly the file a later warm launch takes unasked.
        #
        # What belongs here is decided by TWO RECORDS AND NO CONFIGURATION
        # (I2a): git says which text the target held, the MANIFEST says which
        # big files it held, and anything else is a leftover -- an engine's
        # scratch always, which is no file of any state, a copy git restored
        # from a state saved before the rule included (S1).  Deriving the set
        # from the classification instead would make a restore mean different
        # things before and after a config edit -- and `git clean` alone cannot
        # do it, because a file matching an ignore pattern is invisible to it.
        #
        # `-z` and a NUL split, NOT `.split()`.  Whitespace is not a separator
        # here: `01 coarse/job.fdf` would split into `01` and `coarse/job.fdf`,
        # the real key would match nothing, and the loop below would DELETE a
        # tracked file the target holds -- with nothing to put it back, since
        # only archived files are copied afterwards.  `-z` also
        # stops git quoting a non-ASCII name, which fails the same way.
        tracked = set(_tracked(self.path))
        # `walk_entries`, not `walk_files`: SYMLINKS ARE LEFTOVERS TOO.
        #
        # `git clean` above removes an untracked link, but only when no ignore
        # pattern matches its name -- so a stray `job.DM -> /scratch/job.DM`
        # would survive a restore of a state that never held it, pointing a
        # later run at a file that state never had.  A link the target did not hold is a
        # leftover exactly like a file, and A5 removes leftovers without asking
        # because they are not a loss.  `unlink` on a link removes the LINK; the
        # file it pointed at is somebody else's entry in this same walk.
        emptied: set = set()
        for path in walk_entries(self.root):
            key = archive_key(self.root, path)
            if never_carried(path.name) or (key not in tracked
                                         and key not in expected):
                path.unlink()
                emptied.add(path.parent)
        # A DIRECTORY THE SWEEP EMPTIED GOES TOO (A5).  `git clean` leaves a
        # directory holding only ignored files standing -- it reads the whole
        # directory as ignored -- and a point folder after a run holds
        # exactly those (`*.DM`, `*.TSHS`), a device run's `tsgf/` its
        # leads' files (whose marker keeps that folder where the target
        # holds it).
        # An empty `run-N/` left behind would be counted as an attempt by every reader of the
        # tree, so each emptied directory is removed up to the first one
        # that still holds something.
        for d in sorted(emptied, key=lambda p: len(p.parts), reverse=True):
            while d != self.root and d.is_dir() and not any(d.iterdir()):
                d.rmdir()
                d = d.parent

        adir = archive_dir(self.root, target.archive)
        for key in sorted(expected):
            dst = self.root / key
            dst.parent.mkdir(parents=True, exist_ok=True)
            # REMOVE FIRST -- NEVER WRITE THROUGH WHAT IS ALREADY THERE.
            #
            # `copy2` opens the destination and truncates it *in place*, so it
            # writes through both kinds of link, and each fails differently:
            #
            #   * a HARD LINK shares its inode with another path, so the copy
            #     lands in both.  Restore a state that held `a.DM` and `b.DM`
            #     with different content, over a folder where somebody linked
            #     them together, and the second copy overwrites the first --
            #     one path ends up holding the other's bytes and the restore
            #     reports SUCCESS.  A5 says the folder equals the target
            #     exactly, and it did not.
            #   * a SYMLINK is followed, so the bytes land on whatever it
            #     points at -- possibly outside the folder entirely -- while
            #     the link itself stays where a real file belongs.
            #
            # Unlinking makes every restored file a fresh inode, which is what
            # the target state actually describes: independent paths.  It also
            # turns a directory sitting at an archived path into a loud error
            # rather than `copy2` quietly writing `job.DM/job.DM`.
            #
            # `is_symlink()` first, and `or` rather than `and`: `exists()`
            # follows the link, so a DANGLING symlink reports False and would
            # otherwise be left in the way.
            if dst.is_symlink() or dst.exists():
                dst.unlink()
            shutil.copy2(adir / key, dst)
        return target

    # -- tags ------------------------------------------------------ #

    def tag(self, name: str, note: str, at: Optional[str] = None) -> "Tag":
        """Give a state a name so you can find it again (§ 5, L4)."""
        self.require_init()
        if not (name or "").strip():
            raise InputError("a tag needs a name.")
        if not (note or "").strip():
            raise InputError(
                "a tag needs a note saying why this state is worth returning "
                "to.")
        # THE NAME IS THE PERSON'S, so git's refusals of it are theirs too:
        # asked of git before the tag is written (its answer read, so a git
        # that is missing stays the machine's error) -- a name `git tag`
        # would read as an option among them.
        if name.startswith("-") or _run_git(
                ["check-ref-format", f"refs/tags/{name}"], cwd=self.path,
                check=False).returncode != 0:
            raise InputError(
                f"{name!r} is not a name git takes for a tag -- no spaces, "
                f"no leading '-', and see `git check-ref-format` for the "
                f"rest.")
        if _run_git(["show-ref", "--verify", "--quiet", f"refs/tags/{name}"],
                    cwd=self.path, check=False).returncode == 0:
            raise InputError(
                f"a tag named {name!r} exists already -- choose another "
                f"name.")
        sha = self.resolve(at) if at else self.resolve("HEAD")
        _run_git(["tag", "-a", name, sha, "-m", note], cwd=self.path)
        return Tag(name=name, state=sha, note=note)

    def tags(self) -> List["Tag"]:
        self.require_init()
        # ``*objectname`` is the commit an annotated tag points AT; plain
        # ``objectname`` would be the tag object itself, which is not a state.
        #
        # Space-separated with the free text LAST, not %x00-separated:
        # `for-each-ref` does not interpret %xNN escapes, so a NUL format
        # emits the four literal characters and the whole line parses as one
        # field.  A tag name and a hash cannot contain spaces; a note can, so
        # it goes last and the split is bounded.
        out = _run_git(["for-each-ref",
                        "--format=%(refname:short) %(*objectname) "
                        "%(contents:subject)", "refs/tags"],
                       cwd=self.path, check=False).stdout
        found = []
        for line in out.splitlines():
            if not line.strip():
                continue
            parts = (line.split(" ", 2) + ["", ""])[:3]
            name, state, subject = parts
            found.append(Tag(name=name, state=state or self.resolve(name),
                             note=subject))
        return sorted(found, key=lambda t: t.name)


def _tracked(repo_path: str) -> List[str]:
    """Every file git tracks in the folder at ``repo_path``, as git names it
    -- ``-z``, so a non-ASCII name is never quoted."""
    return [name for name in
            _run_git(["ls-files", "-z"], cwd=repo_path).stdout.split("\0")
            if name]


def _untrack(repo_path: str, keys: Sequence[str]) -> None:
    """``keys`` out of git's index, the files left where they lie -- each
    as itself (`:(literal)`, never a glob), a few hundred to a call, so a
    save of a folder of many large files is a few git calls, not one each."""
    for i in range(0, len(keys), 500):
        _run_git(["rm", "--cached", "-q", "--ignore-unmatch", "--",
                  *(f":(literal){k}" for k in keys[i:i + 500])],
                 cwd=repo_path, check=False)


def _epoch_of(iso: str) -> Optional[float]:
    """An ISO-8601 timestamp as epoch seconds, or None if unreadable.

    Unreadable means "cannot rule the file out cheaply", and the caller then
    hashes -- slower, never wrong.
    """
    try:
        return datetime.fromisoformat(iso).timestamp()
    except (ValueError, TypeError):
        return None


def _describe(status: "FolderStatus") -> str:
    """A5's three shapes, named -- never a count.

    "3 unsaved files" tells nobody anything; `01_coarse/run-0/job.DM` tells
    them the density matrix is what they are about to walk away from.
    """
    parts = []
    for label, names in (("changed", status.changed),
                         ("added", status.added),
                         ("deleted", status.deleted)):
        for name in names:
            parts.append(f"  {label:>7}  {name}")
    return "\n".join(parts)


# --------------------------------------------------------------------- #
#  The state saved before an act changes the folder (§ 9)               #
# --------------------------------------------------------------------- #

@dataclass(frozen=True)
class Kept:
    """The state a folder was left at before an act changed it -- saved now
    (``new``), or the one it already stood at when nothing had changed."""
    state: "State"
    new: bool

    def way_back(self, folder) -> str:
        """The state as the way back from what came after it, the command
        that restores it in its one spelling (`identity.checkpoint_as_typed`)
        -- the words a verb cut short by a write that failed ends with
        (`planned.Plan.carry_out_or_say`)."""
        from .identity import checkpoint_as_typed
        _shown, restore = checkpoint_as_typed(Path(folder).resolve())
        return (f"the folder's state saved before it is the way back: "
                f"`{restore} {self.state.short}`")

    def said(self) -> str:
        """The line both doors show and the ledger records."""
        # THE NOTE FIRST, which leads with its time: a person finds the
        # state by it in the history; its id last, which `checkpoint
        # restore` takes.
        return (f"the folder's state was saved first: {self.state.note} "
                f"({self.state.short})" if self.new else
                f"the folder's state was already saved: {self.state.note} "
                f"({self.state.short}; nothing changed since)")


def save_before(path, what: str, *, engine: Optional[str] = None) -> Kept:
    """**Save the folder's state before** ``what`` **changes it** -- always,
    and said (§ 9; user, 2026-10-03: *"always save through checkpoint, notify
    user, and make sure name of the checkpoint clearly shows timestamp"*).

    The ONE door every act that changes a calculation's folder calls first --
    `prep`, at both its doors, once its checks have passed; Task setup's
    Save, before it writes the description; a group's first launch, before
    it sends.  The note is the time the state was taken, then what the act
    is about to change (``2026-10-03 14:05:12 · before prep task group 2 (medium)``),
    so a state is found by
    when and by what.  A folder with no history gets its first state; one
    whose state is saved and unchanged keeps standing where it stands, and
    that state is returned.  Raises :class:`CheckpointError` when the state
    cannot be saved -- the caller stops: that state is the one a redo
    restores."""
    stamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")
    note = f"{stamp} · before {what}"
    repo = Repo(str(path))
    if not repo.initialized:
        state = repo.init(engine=engine, note=note)
        if state is None:
            raise CheckpointError(f"{path}: its first state was not saved")
        return Kept(state, True)
    # THE SAVE DECIDES, BY CONTENT (§ 7.2: a save checksums every large
    # file) -- never the cheap read, whose blind spot is a same-size file
    # that arrived with an older timestamp: that state is the one a redo
    # restores.
    state = repo.save(note)
    if state is not None:
        return Kept(state, True)
    here = repo.standing_at()
    if here is None:
        raise CheckpointError(f"{path}: where the folder stands cannot be "
                              f"read")
    return Kept(here, False)
