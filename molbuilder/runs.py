"""The run a file belongs to, and its files -- one door.

Contract: `execution/architecture.md` § 3 (`Run`), § 3.2 (*the run a file
belongs to, and its files*; *the description*); `execution/project-layout.md`
§ 1.4a (what a folder is), § 5 (what each file is); `model/parse.md` § 5.1
(the run a folder speaks for); `web/results.md` § 3b (the file card).

Floor 2 (`architecture.md` § 2.1): it reads the description, through its one
door (`task.of`), and composes floor 1's doors -- `calcdirs` for where a
folder is (`calcdirs.where`), `paths` and `identity` for the names a layout
gives its folders, `runfiles` for the names a run gives its files, `runrecord` and
`parse.dirs` for what a run's records and outputs say.  So nothing below it
knows a calculation, which is what `parse/` and `calcdirs` must not
(`architecture.md` § 2.1).  **It answers the one folder it is handed**,
reading only that folder, the folder its run's launch record lies in, the
stage's folder prep wrote its deck in and the description: it opens no
calculation, reads no plan and walks no run of points -- a view over
several runs or points is floor 6's (`jobset.runstatus.views_of`), the point
a folder is floor 4's (`jobset.points.point_of`).  One read reaches past it:
the record history a run's structure starts with (`model/structure.md`
§ 2.2a) is the structure its run started from -- the run its run folder's
launch record says it continued from, through that run's own view (a run of
points, what that run started from), or the pair its calculation is of: its
own, or the junction a citing kind's prep composed.

WHY ONE DOOR.  The label a
run names its files on is the DESCRIPTION's -- a
benchmark trial's is the description's with its point -- and every name is
read back with it, through `runfiles`.
"""
from __future__ import annotations

import functools
import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from molbuilder import calcdirs
from molbuilder import runfiles as _rf
from molbuilder.identity import stage_name
from molbuilder.paths import trial_label

if TYPE_CHECKING:                       # the box's type, for the notes alone
    from molbuilder.deck_record import EngineBox


# --------------------------------------------------------------------- #
#  What a folder is, and the description it belongs to                  #
# --------------------------------------------------------------------- #

@dataclass(frozen=True)
class Place:
    """What a folder is in its calculation (`project-layout.md` § 1.4a):
    ``where`` -- the ground floor's answer (`calcdirs.where`): the
    calculation's root, what the folder is, the stage, run, trial and point
    it sits in -- and the description, ``task``, read once.  A folder no
    calculation claims has neither: it holds no run of ours and is read
    alone.  ``problem`` is a description that does not read, or the
    folder's own record (`calcdir.json`), in its reader's words."""
    where: calcdirs.Where = field(default_factory=calcdirs.Where)
    task: Any = None
    problem: Optional[str] = None

    @property
    def root(self) -> Optional[Path]:
        """The calculation's folder, ``None`` for a folder none claims."""
        return self.where.root

    @property
    def role(self) -> Optional[str]:
        """``container``, ``run``, ``scratch`` or ``shared``
        (`project-layout.md` § 1.4a, `calcdirs.ROLES`): the root of a
        calculation whose description reads is a
        container; below it, the folder's own `calcdir.json` says;
        ``None`` when nothing says."""
        if self.where.what == calcdirs.CALCULATION:
            return None if self.task is None else calcdirs.CONTAINER
        return self.where.role

    @property
    def ours(self) -> bool:
        """The folder belongs to a calculation whose description reads."""
        return self.task is not None


def place_of(directory) -> Place:
    """What ``directory`` is (`project-layout.md` § 1.4a): where it is
    (`calcdirs.where`), with its calculation's description.  **The
    description is read through its one door, `task.of`**
    (`architecture.md` § 3.2, A16)."""
    from molbuilder.task import of as task_of
    at = calcdirs.where(directory)
    if at.root is None:
        # A FOLDER WHOSE OWN RECORD DOES NOT READ is said in its reader's
        # words (`calcdirs.unread`), never as one nothing marks.
        return Place(where=at, problem=calcdirs.unread(directory))
    try:
        task = task_of(at.root)
    except Exception as exc:                               # noqa: BLE001
        return Place(where=at, problem=str(exc))
    return Place(where=at, task=task)


def _position(place: Place) -> Tuple[str, Optional[str], bool]:
    """The label a folder's files are named on, the stage it sits in, and
    whether it is a benchmark trial's -- read off where it is
    (`calcdirs.where`): a stage's files on the rung's label, a trial's
    relabelled with its point (`paths.trial_label`)."""
    from molbuilder.kind_table import rung_label
    at, label = place.where, place.task.label
    if at.stage is not None:
        # A LEAD'S FILES ARE ON ITS OWN STEM (`rung_label`, the one door
        # prep named them by).
        label = rung_label(label, stage_name(at.stage))
    if at.trial is not None:
        label = trial_label(label, at.trial)
    return label, at.stage, at.trial is not None


# --------------------------------------------------------------------- #
#  The run, and its files                                               #
# --------------------------------------------------------------------- #

@dataclass(frozen=True)
class Run:
    """One run of ours: the calculation it belongs to (``place``), the
    ``folder`` its files are in, the ``label`` they are named on, and its
    ``stage`` token.  A run folder holds one start (`project-layout.md`
    § 1.6.1), so its files are one set."""
    place: Place
    folder: Path
    label: str
    stage: str
    #: A benchmark trial's run, its deck rendered into its own folder.
    trial: bool = False

    @property
    def launched_in(self) -> Path:
        """THE FOLDER THIS RUN'S LAUNCH RECORD LIES IN -- its own ``run-<n>``
        folder, which for a point of a run of points is the one above the
        point's folder: where the folder is (`calcdirs.where`, its
        ``run_folder``; every run of ours lies in one, :func:`run_of`).
        What every reader of the run's state and record passes on
        (`rundir.run_state_of`, `record.run_record`; `running-a-job.md`
        § 4.2)."""
        return self.place.where.run_folder

    @property
    def names(self) -> "_rf.RunNames":
        """The names of this run's stage's files -- the one composer every
        writer names them with (`runfiles.RunNames`)."""
        return _rf.RunNames(self.label, self.stage)

    def files(self):
        """``(path, RunFile)`` -- every file of this run's label and stage
        here, read back through `runfiles`, sorted by name."""
        return _rf.find(self.folder, self.label, stage=self.stage)

    def file(self, role: str) -> Optional[Path]:
        """This run's file in ``role``, or ``None``.  THE ONE RULE for which
        of a run's files a role names: the first by name (`runfiles.find`'s
        order).  A run folder holds one start, so a role names one file of
        it -- a templated role a family, taken in its names' order."""
        return next((p for p, rec in self.files() if rec.role == role), None)

    def on_label(self, role: str) -> Optional[Path]:
        """This run's file in ``role`` named on its label alone, with no
        stage token -- as an engine names its own (SIESTA's ``<label>.FC``,
        ``.ORB_INDX``) and a run its result (``<label>.spectra.json``) -- in
        its own folder, or ``None`` -- the first by name, as :meth:`file`."""
        hits = _rf.find_on_label(self.folder, self.label, role)
        return hits[0] if hits else None

    def record_name(self, path) -> str:
        """HOW A RECORD NAMES ``path``, A FILE OF THIS RUN, so it names the
        run (`model/parse.md` § 5b.1): by its place in the projects tree --
        and, for a point taken over, by the point that computed it, read off
        this run's own index alone (`runpoints.point_taken_from`, where it
        lies `runpoints.taken_from_folder`): that point's place, and the
        file's name as that point's stage names it
        (`runfiles.RunNames.restaged`).  So a file of a point taken over --
        a relaxation across a sweep's stages, a transport point a reuse takes
        from a finished calculation -- names the run that computed it, as
        the Run panel does (the user, 2026-12-10: "The run that computed
        it").  A point whose index
        does not read is named by its own place: the name never costs the
        record."""
        from molbuilder.paths import run_folder_of
        from molbuilder.projects import address
        from molbuilder.runpoints import point_taken_from, taken_from_folder
        root = self.place.root
        try:
            taken = (point_taken_from(root, self.folder) if root is not None
                     else None)
        except (OSError, ValueError):
            taken = None
        computed_in = run_folder_of(taken) if taken is not None else None
        if computed_in is None:
            return address(path)
        here = taken_from_folder(root, taken)
        point = address(here) if here is not None else taken
        named = _rf.RunNames(self.label, computed_in.parent.name).restaged(
            Path(path).name, self.names)
        return f"{point}/{named}"

    @property
    def deck(self) -> Optional[Path]:
        """The deck this run read, the one its engine runs
        (`runfiles.deck_roles`) -- in its own folder."""
        return _first_of(self.folder, self.names,
                         _rf.deck_roles(self.place.task.engine))

    @property
    def stdout(self) -> Optional[Path]:
        """The engine's own output of this run -- its stdout role
        (`runfiles.stdout_roles`) -- or ``None``."""
        return _first_of(self.folder, self.names,
                         _rf.stdout_roles(self.place.task.engine))

    @property
    def session_log(self) -> Optional[Path]:
        """The run script's session log (`wrapper_log.log_of_run`) -- the
        run's start -- or ``None`` where it holds none."""
        from molbuilder.wrapper_log import log_of_run
        return log_of_run(self.folder, self.label, self.stage)

    @property
    def prepared(self) -> Path:
        """THE FOLDER PREP WROTE THIS RUN'S FILES IN -- its deck, the
        `.validation.txt` beside it, its run script (`project-layout.md`
        § 5.2), what its deck is compared with (:attr:`current`): the nearest folder of
        the stage, at the run's place with its ``run-<n>`` level taken out,
        that holds the run's deck (`architecture.md` § 3.2).  A stage's
        ``run-<n>/``, the stage's folder; a bias point's
        ``run-<n>/f001/v0/``, the stage's ``f001/v0/``; a call the job
        plans, ``run-<n>/optical/f003/``, its phase's ``optical/``
        (`engines/vibration-siesta-run.md` § 2) -- each composed by the folder
        door (`calcdirs.RunPlace`, `execution/runs-of-points.md` § 2.4), no
        declaration walked; a benchmark trial's deck is rendered into its run,
        ``run-0``, so its run's own folder is it."""
        if self.trial:
            return self.folder
        at = self.place.where
        if at.run_folder is None:
            return self.folder
        place = calcdirs.RunPlace.of(at.run_folder)
        deck = self.deck
        if at.what != calcdirs.POINT or deck is None:
            return place.stage_dir
        level = _prepared_at(place, at.point, deck.name)
        return place.prepared(level) if level else place.stage_dir

    @property
    def _stage_deck(self) -> Optional[Path]:
        """The stage's own deck, the copy prep writes (`project-layout.md`
        § 5.2), in :attr:`prepared` -- the stage's folder, a bias point's
        within it, a trial's run's own."""
        deck = self.deck
        if deck is None:
            return deck
        return self.prepared / deck.name

    @property
    def current(self) -> Optional[bool]:
        """WHETHER THIS RUN'S DECK IS STILL ITS STAGE'S -- the one answer
        the record's ``current`` and :attr:`report` give
        (`web/results.md` § 3a): the same calculation as the deck prep
        wrote (:attr:`_stage_deck`, `deck_record.same_calculation`).  The
        stage's deck is read with the files beside THIS run's deck: what a
        deck reads from a file beside it -- a call's coordinates, which its
        job writes by design (`engines/vibration-siesta-run.md` § 1 and § 4) --
        is the run's, so only what prep fixes is compared.  ``None`` with
        nothing to compare: no deck, none prep wrote, or the run's deck is that
        one file (a benchmark trial's)."""
        deck, prepared = self.deck, self._stage_deck
        if deck is None or prepared is None:
            return None
        return _as_prepared(self.place.task.engine, deck, prepared)

    @property
    def report(self) -> Optional[Path]:
        """Both gates' findings on this run's deck -- validate's on the
        settings, before prep wrote it, and check's on its text, after -- the
        `.validation.txt` prep writes beside it, in :attr:`prepared`
        (`runfiles.WRITTEN`) -- or ``None``: also when prep has written
        another calculation's deck there since this run's (a re-prep,
        :attr:`current`), whose report the file now is
        (:func:`_report_on`)."""
        deck = self.deck
        return (_report_on(self.place.task.engine, self.names, deck,
                           self.prepared) if deck is not None else None)


def _first_of(folder: Path, names: "_rf.RunNames", roles) -> Optional[Path]:
    """THE FIRST OF ``roles`` ``folder`` HOLDS, each named by its rule
    (`runfiles.RunNames.name`): a run's deck, its engine's output."""
    return next((here for role in roles
                 if (here := folder / names.name(role)).is_file()), None)


def _prepared_at(place, point: str, deck_name: str) -> Optional[str]:
    """The place, below the stage's folder, of the folder prep wrote the
    deck ``deck_name`` of ``point`` in -- the nearest at the point's own
    place or above it that holds one: a planned point's, its container's --
    or ``None``: the stage's own folder."""
    levels = Path(point).parts
    for n in range(len(levels), 0, -1):
        level = "/".join(levels[:n])
        if (place.prepared(level) / deck_name).is_file():
            return level
    return None


def _as_prepared(engine: str, deck: Path, prepared: Path) -> Optional[bool]:
    """Whether ``deck``, a run's, is the same calculation as ``prepared``, the
    deck prep wrote it from (`deck_record.same_calculation`) -- that one READ
    BESIDE THE RUN'S: a block it reads from a file beside it is the run's file
    (`engine_table.read_deck`).  ``None`` with nothing to compare: prep's is
    not there, or the run's is that one file (a benchmark trial's)."""
    from molbuilder.deck_record import same_calculation
    from molbuilder.engine_table import read_deck
    if not prepared.is_file() or prepared.resolve() == deck.resolve():
        return None
    return not same_calculation(
        engine, read_deck(engine, deck),
        read_deck(engine, deck,
                  read=lambda p: (prepared if p == deck else p).read_text(
                      encoding="utf-8-sig", errors="replace")))


def _report_on(engine: str, names: "_rf.RunNames", deck: Path,
               prepared: Path) -> Optional[Path]:
    """PREP'S CHECK REPORT ON ``deck``, a run's, in ``prepared``, the folder
    prep wrote it in -- ``None`` where there is none, or where prep has
    written another calculation's deck there since (:func:`_as_prepared`),
    whose report the file now is."""
    said = prepared / names.name(_rf.ROLE_VALIDATION)
    return (said if said.is_file() and _as_prepared(
        engine, deck, prepared / deck.name) is not False else None)


@dataclass(frozen=True)
class PointFiles:
    """What one point's folder holds for a view (:func:`points_files`):
    what it ``opens``, its ``deck``, and prep's check ``report`` of it."""
    opens: Optional[str]
    deck: Optional[Path]
    report: Optional[Path]


def points_files(run, points) -> Dict[str, PointFiles]:
    """WHAT EACH OF A RUN'S ``points`` OPENS, ITS DECK AND ITS CHECK REPORT
    (`web/results.md` § 2.4), by each one's folder below ``run`` -- by the
    rules one folder is asked by (:func:`_opens`, :func:`_first_of`,
    :func:`_report_on`), the run placed once for all of them, and the decks
    compared once for each folder prep wrote
    (`execution/monitor-plugins.md` § 7): the run's own copy of the deck
    there against prep's."""
    place = place_of(run)
    label, stage, _trial = _position(place)
    names, at = _rf.RunNames(label, stage), calcdirs.RunPlace.of(run)
    engine = place.task.engine
    reports: Dict[Optional[str], Optional[Path]] = {}

    def report(rel: str, deck: Path) -> Optional[Path]:
        level = _prepared_at(at, rel, deck.name)
        if level not in reports:
            own = at.point(level) / deck.name if level else deck
            reports[level] = _report_on(
                engine, names, own if own.is_file() else deck,
                at.prepared(level) if level else at.stage_dir)
        return reports[level]
    out = {}
    for rel in points:
        folder = at.point(rel)
        deck = _first_of(folder, names, _rf.deck_roles(engine))
        out[rel] = PointFiles(
            _opens(folder, place)[0], deck,
            report(rel, deck) if deck is not None else None)
    return out


def points_index_of(folder) -> Optional[Path]:
    """A run of points' index, at its root (`runs-of-points.md` § 2.3):
    ``None`` for a folder that is no run of points' root, or whose run
    keeps none."""
    from molbuilder.runpoints import index_of
    place = place_of(folder)
    if not place.ours or not place.where.of_points:
        return None
    label, stage, _trial = _position(place)
    if stage is None:
        return None
    return index_of(folder, _rf.RunNames(label, stage))


def points_listed(folder) -> Optional[List[str]]:
    """A run of points' points -- each its folder below the run -- in the
    listing order, as its index lists them (:func:`points_index_of`,
    `runs-of-points.md` § 1.1, § 2.3); ``None`` where there is no index, or one
    that does not read."""
    from molbuilder.runpoints import read_index
    path = points_index_of(folder)
    if path is None:
        return None
    try:
        index = read_index(path)
    except ValueError:                 # `runrecord.LaunchRecordError`
        return None
    return [str(entry["rel"]) for entry in index.get("points", [])]


def run_of(path) -> Optional[Run]:
    """THE RUN ``path`` BELONGS TO -- a file of a run, or a run's folder --
    or ``None``: a container, a folder no calculation claims, or one whose
    description does not read (`architecture.md` § 3.2).

    The label is the description's (a trial's, `paths.trial_label`); the
    stage is the one the folder's path names (`calcdirs.where`) -- a folder
    stamped a run that lies in no stage's ``run-<n>/`` is no run of ours."""
    p = Path(path)
    folder = p if p.is_dir() else p.parent
    place = place_of(folder)
    if (not place.ours or place.role != calcdirs.RUN
            or place.where.run_folder is None):
        return None
    label, stage, trial = _position(place)
    return Run(place=place, folder=folder, label=label, stage=stage,
               trial=trial)


def on_label_at(folder, role: str) -> Optional[Path]:
    """THE FILE IN ``role`` NAMED ON THE LABEL ALONE, in ``folder`` -- a
    run's own folder (:func:`run_of`, `Run.on_label`), or the root of a run
    of points (a container at a stage's attempt, `calcdirs.where`), where
    the run's own steps write its result (`engines/vibration-siesta-run.md`
    § 2: the spectrum at the run's root); ``None`` for a folder that is
    neither, or one that holds no such file -- the first by name, as
    :meth:`Run.file`.  Where a run's shape puts its file, whether it runs
    once or per point -- never whether the file is fit to read: a reader of
    a run's result asks its state first, through the one function that
    answers both (`continuation.run_result`, `execution/architecture.md`
    § 3.2), which asks this after."""
    folder = Path(folder)
    run = run_of(folder)
    if run is not None:
        return run.on_label(role)
    place = place_of(folder)
    if (not place.ours or place.role != calcdirs.CONTAINER
            or place.where.what != calcdirs.ATTEMPT):
        return None
    label, _stage, _trial = _position(place)
    hits = _rf.find_on_label(folder, label, role)
    return hits[0] if hits else None


# --------------------------------------------------------------------- #
#  What a run declared about its atoms                                  #
# --------------------------------------------------------------------- #

class OrderUnstated(ValueError):
    """A RUN WHOSE ORDER NOTHING STATES, refused by a door that builds from
    it (`model/atom-index.md` § 4.2, I9): its deck's atom-metadata block was
    written before the order record, for a kind that reorders.  The message is
    :attr:`Declared.order_unstated`'s sentence; a door that only shows the run
    says that sentence instead, a notice
    (`workingcopy_structure.ORDER_UNSTATED`)."""


def _reorders(task, stage: Optional[str], kind: Optional[str] = None
              ) -> bool:
    """Whether a stage's decks are written from a sorted copy (I9) -- the
    pair's ``atom_order`` (`kind_table.atom_order`), for ``kind`` where the
    deck is another kind's (the cited relaxation's deck) and the
    calculation's otherwise."""
    from molbuilder.kind_table import atom_order
    return atom_order(kind or task.calculation, task.engine,
                      stage) is not None


@dataclass(frozen=True)
class Declared:
    """What a run of ours declared about its atoms -- its own deck's records
    (`architecture.md` § 3.2): the ``deck`` that says it, its
    ``atom_metadata`` block (labels, held atoms, annotations, the order
    record) and its ``engine_offset`` record (the axis kinds, the cell prep
    placed the atoms in); ``None`` for a record the deck does not carry.
    ``order_unstated``, for a deck written before the order was recorded,
    the sentence every door says of it (I9); ``None`` otherwise."""
    deck: Optional[Path] = None
    atom_metadata: Optional[Dict[str, Any]] = None
    engine_offset: Optional[Dict[str, Any]] = None
    order_unstated: Optional[str] = None

    def atom_metadata_for(self, n_atoms: Optional[int] = None
                          ) -> Optional[Dict[str, Any]]:
        """The atom-metadata block for a structure of ``n_atoms`` -- or
        ``None`` when it says nothing (the block's one predicate,
        ``structure.atom_metadata_has_something``), or was written for
        another atom count: its labels are indices, and would name the
        wrong atoms."""
        from molbuilder.structure import (atom_count_in,
                                          atom_metadata_has_something)
        md = self.atom_metadata
        if not atom_metadata_has_something(md):
            return None
        if n_atoms is not None and atom_count_in(md) != n_atoms:
            return None
        return md

    @property
    def atom_order(self):
        """THE RUN'S ORDER RECORD (`model/atom-index.md` § 4.2, I5): its
        deck's, read through the structure module
        (``structure.order_record_in``) -- ``None`` for a run in the user
        order, or a deck that states none."""
        from molbuilder.structure import order_record_in
        return order_record_in(self.atom_metadata)

    def require_order(self) -> "Declared":
        """This record, refused when nothing states the order its run's atoms
        are in (I9, :attr:`order_unstated`): :class:`OrderUnstated`, the
        sentence every door says.  THE ONE REFUSAL of every door that builds
        from the run (:meth:`RunView.in_user_order`) or would write its file
        as it stands (a bare ``xv2xyz``)."""
        if self.order_unstated:
            raise OrderUnstated(self.order_unstated)
        return self

    def engine_box(self, lattice=None):
        """The box the engine had, for coordinates that came from it
        (`model/structure-periodicity.md` § 6.0), as the records state it
        (``deck_record.engine_box_in``): the cell -- the output's own
        ``lattice``, else the one the deck placed the atoms in -- the axis
        kinds the deck recorded, and the offset prep applied; ``None`` when
        nothing says.  Both
        records are this run's deck's, read in one place, so the box and the
        labels never come from two decks."""
        from .deck_record import engine_box_in
        return engine_box_in(self.engine_offset, lattice)


def declared(run: Run) -> Declared:
    """WHAT ``run`` DECLARED ABOUT ITS ATOMS -- read from its own deck
    (:attr:`Run.deck`) by the readers of molbuilder's blocks, never from a
    file looked for beside an output by its name (`model/parse.md` § 5.3):
    :func:`declared_of_deck` of its deck, for its stage."""
    return declared_of_deck(run.deck, run.place.task, run.stage)


def declared_of_deck(deck: Optional[Path], task, stage: Optional[str], *,
                     kind: Optional[str] = None) -> Declared:
    """WHAT A DECK OF ``task``'s DECLARES ABOUT ITS ATOMS, for ``stage``
    (``None`` at the calculation's root) -- a run's (:func:`declared`), a
    stage's prepared deck, the cited deck at a transport calculation's root
    (`model/atom-index.md` § 5), whose ``kind`` -- a relaxation's -- is the one
    its order is judged by.  No deck, or one that carries neither record,
    declares nothing; a deck that does not read, or a block it carries that
    cannot be read, is refused, :class:`deck_record.DeckRecordUnreadable`
    naming the deck -- read as one that declares nothing, a sorted run would be
    shown unmarked."""
    from molbuilder.deck_record import DeckRecordUnreadable
    if deck is None:
        return Declared()
    from molbuilder.engine_table import read_deck
    try:
        text = read_deck(task.engine, deck)
    except OSError as exc:
        raise DeckRecordUnreadable(f"{deck}: does not read ({exc})") from exc
    from molbuilder.deck_record import (extract_atom_metadata,
                                        extract_engine_offset)
    from molbuilder.structure import order_stated_in
    # A BLOCK THAT CANNOT BE READ IS REFUSED, naming the deck -- read as a
    # deck that records nothing, the run would be shown with no labels and
    # the engine's box guessed, and nothing said.
    try:
        said = Declared(deck=deck,
                        atom_metadata=extract_atom_metadata(text),
                        engine_offset=extract_engine_offset(text))
        order = said.atom_order
    except DeckRecordUnreadable as exc:
        raise DeckRecordUnreadable(f"{deck}: {exc}") from exc
    # A DECK WRITTEN BEFORE THE RULE (I9), for a kind that reorders: known by
    # what its block states, never by the molbuilder that wrote it (the user,
    # 2026-10-15: "feature/format detection") nor by a file found beside it.
    # A block written since states `atom_order` for every structure, null in
    # the user order; a deck with no block wrote no label, so its sort had
    # nothing to move.
    block = said.atom_metadata
    if (order is None and block is not None and not order_stated_in(block)
            and _reorders(task, stage, kind)):
        # THE WAY ON, in the words a text read later says -- the run door
        # does not ask whether the stage was launched (`identity`).
        from molbuilder.identity import way_back_words
        said = Declared(
            deck=deck, atom_metadata=block, engine_offset=said.engine_offset,
            order_unstated=(
                f"{deck.name}'s atom-metadata block states no order record "
                f"-- it was written before the field -- so this run's atoms "
                f"may be in the engine's order, and nothing states it; to "
                f"have it recorded, {way_back_words(None)}"))
    return said


def atom_index_map_of(run: Run):
    """THE ATOM INDEX MAP OF A RUN'S FILES (`model/atom-index.md` § 5.2, F2,
    F3) -- every file of ``run`` that states none, an engine's and an older one
    of molbuilder's, is listed by engine index and answered here, from its deck
    (I5): both columns from the deck's order record, the identity where it
    states none; the engine column alone for a deck of a structure of its own
    (`kind_table.own_structure` -- an electrode cell).  A deck written before
    the order was recorded is refused by name (I9); one that states no atom
    count names it, and a run that keeps no deck says so."""
    return deck_atom_index_map(declared(run), run.place.task, run.stage)


def deck_atom_index_map(said: Declared, task, stage: Optional[str]):
    """THE ATOM INDEX MAP A DECK STATES (`model/atom-index.md` § 5.2, F2, F3)
    -- what ``said`` (:func:`declared_of_deck`) holds, for ``task``'s
    ``stage``: both columns from its order record, the identity where it states
    none; the engine column alone for a stage of a structure of its own.  Its
    run's files, and the deck itself wherever it lies."""
    from molbuilder.structure import atom_count_in
    said = said.require_order()
    record = said.atom_order
    n = atom_count_in(said.atom_metadata)
    if n is None and record is not None:
        n = record.n_atoms
    if n is None and said.deck is None:
        # A RUN KEPT WITHOUT ITS DECK -- a copy of its results alone, as the
        # carried examples are -- states nothing of its atoms.
        raise ValueError("the run keeps no deck, which states its atoms' "
                         "count and order -- so its atoms' indices cannot "
                         "be stated")
    if n is None:
        raise ValueError(f"{said.deck.name} states no atom count -- a deck "
                         f"written before 2.32.0 with no label, no named "
                         f"value and no order record -- so its atoms' "
                         f"indices cannot be stated")
    return replace(stage_atom_map(int(n), record, task.calculation, stage),
                   stated_by=str(said.deck or ""))


def stage_atom_map(n_atoms: int, atom_order, calculation: str,
                   stage: Optional[str]):
    """THE ATOM INDEX MAP OF A STAGE'S FILES (`model/atom-index.md` § 5.2, F2)
    -- the one rule, for ``n_atoms`` atoms whose order record is
    ``atom_order``, in a ``stage`` of a ``calculation``: listed by engine
    index, both columns from the order record, the identity where it is none;
    the engine column alone for a stage of a structure of its own
    (`kind_table.own_structure` -- an electrode cell).  What prep writes from
    the structure, what a deck states (:func:`deck_atom_index_map`), and what a
    composed junction's files are held to."""
    from molbuilder.atom_permutation import AtomIndexMap
    from molbuilder.kind_table import own_structure
    own = own_structure(calculation, stage)
    return (AtomIndexMap.of_own_structure(int(n_atoms), own) if own
            else AtomIndexMap.of_engine_record(atom_order, int(n_atoms)))


@dataclass(frozen=True)
class RunView:
    """What a run says about the structure it ran on -- the one view every
    door that builds a structure from a run builds (`model/parse.md` § 5.3,
    § 5b): the Results tab's load, `xv2xyz --from-run`, the transport
    citation.  ``atom_metadata``, its deck's label block for these atoms
    (:meth:`Declared.atom_metadata_for`); ``engine_box``, the box the engine
    had (:meth:`Declared.engine_box`); ``info``, what the run says about itself
    (`parse.dirs.run_info`: ``calculation``, ``relaxation``) and the record
    history its structure starts with (`structure.info_entering`,
    `model/structure.md` § 2.2a).  Each ``None`` when the run says nothing of
    it."""
    atom_metadata: Optional[Dict[str, Any]] = None
    engine_box: Optional["EngineBox"] = None
    info: Optional[Dict[str, Any]] = None
    #: What the run's deck declared (:func:`declared`), read once for the
    #: view -- its records whole, its order record, and that nothing states
    #: it (I9).
    declared: "Declared" = field(default_factory=lambda: Declared())

    @property
    def order_unstated(self) -> Optional[str]:
        """A deck written before the order was recorded: what every door
        says of it (:attr:`Declared.order_unstated`, I9)."""
        return self.declared.order_unstated

    def in_user_order(self, struct, what: str):
        """``(structure, said)``: ``struct`` -- the run's atoms as a file of
        the run states them, in its engine's order -- with what the run says
        about it (:meth:`onto`), put back in the user order, and the sentence a
        door says of it (``Structure.in_user_order``, naming ``what``).  THE
        ONE WAY a door that builds from a run's file crosses back: the run
        door's geometry (:func:`steps_of`), the codec's read of an editor or
        a builder, ``xv2xyz --from-run``.  A run whose order nothing states
        is refused (:meth:`Declared.require_order`, I9)."""
        self.declared.require_order()
        return self.onto(struct).in_user_order(what)

    def structure(self, elements, positions):
        """One geometry step of the run as a ``Structure``, with what the
        run says about it (:meth:`onto`)."""
        from molbuilder.structure import Structure
        return self.onto(Structure(
            elements=[str(e) for e in elements],
            positions=[[float(v) for v in p] for p in positions]))

    def onto(self, struct):
        """``struct`` -- the run's atoms, in its engine's order, as a file
        of the run states them -- with what the run says about it: the box
        the engine had, through the structure's own door
        (``Structure.in_engine_box``), when the run states a cell; the labels
        and the rest of its deck's ATOM-METADATA block,
        the order record among them (`model/atom-index.md` § 4.2, I5); the
        ``info`` record; and, for a run whose deck states no order (I9), the
        view's mark (``Structure.order_unstated``), so a file written from it
        says so (`model/atom-index.md` § 5.2, F4)."""
        box = self.engine_box
        # The axis kinds the deck recorded, else the cell's own default.
        struct = (struct.in_engine_box(box.cell, box.axis_kind)
                  if box is not None and box.cell is not None
                  else struct.copy())
        if self.atom_metadata:
            struct.apply_atom_metadata(self.atom_metadata)
        if self.info:
            struct.apply_info_dict(self.info)
        if self.order_unstated:
            struct = struct.replace(order_unstated=True)
        return struct


def view_of(run: Optional[Run], *, output=None, traj: Any = None,
            n_atoms: Optional[int] = None, lattice=None,
            said: Optional["Declared"] = None,
            run_state: Optional[str] = None) -> RunView:
    """THE VIEW OF A RUN (:class:`RunView`) -- three sources, one question:
    *what does this run say about the structure it ran on?*  The labels and
    the axis kinds from what its deck declared (:func:`declared`, for a
    structure of ``n_atoms``), the box from ``lattice`` -- its output's -- or
    its deck's record, and what it says about itself from ``run_info`` of
    its deck and ``output``, the file read (``traj`` its parse, so it is not
    parsed again; ``said`` what the deck declared, ``run_state`` how the run
    stands -- the run door's word -- where the caller holds them), with the
    record history its structure starts with (:func:`_info_of`).
    ``run`` ``None`` -- a file no run of ours holds -- is a view of the output
    alone: its lattice and its own record, the engine asked of its folder."""
    said = said if said is not None else (
        declared(run) if run is not None else Declared())
    return RunView(atom_metadata=said.atom_metadata_for(n_atoms),
                   engine_box=said.engine_box(lattice),
                   info=_info_of(run, output=output, traj=traj, said=said,
                                 run_state=run_state),
                   declared=said)


def _info_of(run: Optional[Run], *, output, traj: Any,
             said: "Declared",
             run_state: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """WHAT THE RUN SAYS ABOUT ITSELF, for :func:`view_of`: its records
    (``run_info`` of its deck and ``output``, handed how the run stands --
    the run door's answer (:func:`state_of`), ``run_state`` where the caller
    read it, else asked here before its output is read: the relaxation
    record's ``run_state``, `model/parse.md` § 5b.1)
    with the record history its structure starts with -- the structure
    module's answer (`structure.info_entering`, `model/structure.md`
    § 2.2a) of the structure the run started from (:func:`_start_of`) and
    its launch."""
    from molbuilder.parse.dirs.run_info import run_info
    from molbuilder.projects import address
    from molbuilder.runrecord import launch_record
    from molbuilder.structure import info_entering
    # A RECORD NAMES ITS RUN (`model/parse.md` § 5b.1): a run's file as
    # :meth:`Run.record_name` names it, a file no run of ours holds by its
    # place in the projects tree.  WHICH ENGINE RAN is the run door's
    # (:func:`engine_at`): the run's folder, or the output's where no run of
    # ours holds it.
    # HOW THE RUN STANDS, asked first -- once per answer: the caller's where
    # it read it -- the record's ``run_state``, never its output file's own
    # ending; a file no run of ours holds has none.
    stands = (None if run is None or output is None else
              run_state if run_state is not None else state_of(run).state)
    info = run_info(named=(run.record_name if run is not None else address),
                    deck=said.deck, output=output, traj=traj,
                    engine=(engine_at(run.folder, run.place)
                            if run is not None else
                            engine_at(Path(output).parent)
                            if output is not None else None),
                    run_state=stands)
    if run is None:
        return info
    # WHAT ITS RUN FOLDER STARTED FROM: every point of a run shares it.
    return info_entering(
        info, _start_of(run.launched_in, run.place), address(run.folder),
        (launch_record(run.launched_in) or {}).get("launched_at"))


def structure_path(task, base: Path) -> Optional[Path]:
    """WHERE A CALCULATION'S OWN PAIR LIES -- beside the calculation first,
    at the path its description records second (`stages.md` § 6.3); the
    renamed candidate is the codec's own naming rule
    (`StructureCodec.named`: a .pdb source travels as <stem>.xyz).  ``None`` when it is in neither place, and for
    a calculation of no structure of its own -- a transport calculation,
    which cites its junction."""
    from molbuilder.workingcopy_structure import StructureCodec
    if task.structure is None:
        return None
    src = Path(task.structure.source)
    for candidate in (base / src.name, StructureCodec.named(base / src.name),
                      src):
        if candidate.is_file():
            return candidate
    return None


@functools.lru_cache(maxsize=256)
def _earlier_info(folder: str, output: Optional[str], versions,
                  tree: str) -> str:
    """WHAT A RUN ANOTHER CONTINUED FROM SAYS ABOUT ITSELF (:func:`_info_of`),
    read once while the files it is read from stand as ``versions`` say --
    its output's and its deck's versions (`_run_ending.version_of`) -- and
    the projects tree is ``tree``, as its records name its files by their
    place in the tree (:meth:`Run.record_name`): every point of a run starts
    from what its run started from, so a run of points reads the run before
    it once, not once a point; a file changed, or the tree pointed elsewhere,
    is read again.  As JSON, so no caller holds another's copy."""
    run = run_of(folder)
    return json.dumps(_info_of(run, output=output, traj=None,
                               said=declared(run)) if run is not None
                      else None)


def _start_of(launched_in: Path, place: Place) -> Optional[Dict[str, Any]]:
    """WHAT THE RUN FOLDER ``launched_in`` STARTED FROM, as ``info``: the run
    its launch record says it continued from (`runrecord.read_continued_from`)
    -- a stage's run, as that run's own view says it, so a chain of stages
    carries each in turn; a run of points, what that run started from in turn
    -- or, continuing from none, the pair its calculation is of, read through
    the codec: its own (:func:`structure_path`), or the junction a citing
    kind's prep composed beside its description (`runfiles.JUNCTION_FILE`),
    which carries what the cited pair or run did.  A pair that cannot be read
    gives none: the history decides nothing, and a file that cannot be read
    is a run with nothing to say (``run_info``'s rule)."""
    from molbuilder.parse.engines._run_ending import version_of
    from molbuilder.projects import projects_root
    from molbuilder.runrecord import read_continued_from
    from molbuilder.workingcopy_structure import StructureCodec
    root = place.root
    source = read_continued_from(launched_in)
    if source is not None:
        folder = source.path(root)
        earlier = run_of(folder)
        if earlier is None:
            # A RUN OF POINTS' ROOT holds no run of its own: what it started
            # from is what its points started from.
            return _start_of(folder, place)
        output, _trail = openable(earlier.folder)
        versions = tuple(version_of(p) if p is not None else None
                         for p in (output, earlier.deck))
        return json.loads(_earlier_info(str(earlier.folder), output, versions,
                                        str(projects_root())))
    task = place.task
    path = (structure_path(task, root) if task.structure is not None
            else root / _rf.JUNCTION_FILE)
    if path is None or not path.is_file():
        return None
    try:
        return StructureCodec().load(path).info
    except (OSError, ValueError):
        return None


class RunStepsError(ValueError):
    """A run's output that cannot give its geometry: it does not parse, or
    it holds no geometry step.  The message names the file; the door that
    asked adds its way on."""


@dataclass(frozen=True)
class RunSteps:
    """A run's geometry, IN THE USER ORDER (:func:`steps_of`): the ``first`` and
    ``last`` geometry steps of its output -- where it started and where it
    ended -- each with what the run says about it (its labels, its box, its
    ``info``: the deck's ``calculation``, the output's ``relaxation``, the
    record history),
    restored through the run's own order record; and the ``lattice`` its
    last step had."""
    first: Any
    last: Any
    lattice: Optional[List[List[float]]]


def steps_of(run: Run, output, *, traj: Any = None,
             said: Optional["Declared"] = None,
             run_state: Optional[str] = None) -> RunSteps:
    """THE ONE READ OF A RUN'S GEOMETRY BY A DOOR THAT BUILDS FROM IT
    (`model/atom-index.md` § 4.2, I3-I5, I9): ``output``, the run's file the
    door chose, parsed by the registry; its first and last geometry steps
    through the run's view (:func:`view_of` -- its deck's labels, order record
    and box, the output's own lattice); each crossed back to the user order
    (``Structure.restored``).  Asked by the force-constant prep (`relax`'s
    geometry and its relaxation record), the transport citation (the relaxed
    junction and where it started) and :func:`_steps_table`.  Raises
    :class:`RunStepsError` for an output with no geometry to give,
    :class:`OrderUnstated` for a run whose order nothing states, and
    `deck_record.DeckRecordUnreadable` for a deck block that cannot be read
    (:func:`declared`).  ``traj`` its parse, ``said`` what the deck
    declared and ``run_state`` how the run stands (:func:`view_of`), where
    the caller holds them."""
    output = Path(output)
    traj = traj if traj is not None else _steps_read(output)
    steps = [fr for fr in traj.frames if fr.structure is not None]
    if not steps:
        raise RunStepsError(f"{output.name} holds no geometry step: the run "
                            f"never reached its first geometry")
    first, last = steps[0], steps[-1]
    lattice = last.lattice if last.lattice is not None else traj.lattice
    lattice = (None if lattice is None
               else [[float(v) for v in row] for row in lattice])
    view = view_of(run, output=output, traj=traj,
                   n_atoms=len(last.structure.elements), lattice=lattice,
                   said=said, run_state=run_state)
    return RunSteps(
        lattice=lattice,
        first=view.in_user_order(first.structure, output.name)[0],
        last=view.in_user_order(last.structure, output.name)[0])


def _steps_read(output: Path):
    """``output``, parsed by the registry -- or :class:`RunStepsError`."""
    from molbuilder.parse import detect
    from molbuilder.parse.errors import ParseError
    try:
        return detect(output).parse(str(output))
    except (ParseError, OSError, ValueError) as exc:
        raise RunStepsError(f"{output.name} does not read as the run's "
                            f"output: {exc}") from exc


@dataclass(frozen=True)
class StepsTable:
    """THE STEPS A RUN FINISHED, BY ATOM (:func:`_steps_table`), each row the
    atom ``atom_index_map`` says: **in the user order** -- its ``listed_by`` is
    ``user_index`` -- save a run of a structure of its own (an electrode cell),
    which has no user order and says so in ``said``.  A force-constant call
    continued over runs, read whole (``read_steps``), holds the call's steps,
    ``said`` saying which runs they came from; the rest is the opened run's.

    A step is what the engine finished: the input geometry a progress log opens
    with is none, nor is a step still being computed or one the run stopped
    inside, whose energy is no result (``said`` says so).  A SIESTA relaxation's
    last row is the final geometry it wrote, which states no energy of its own.

    ``positions_ang`` and ``forces_ev_per_ang`` are ``(step, atom, xyz)``: the
    coordinates the engine ran, holding the move ``applied_offset_ang`` states --
    what prep moved the structure it was handed by, which a first rung starts
    from.
    ``energy_ev``, ``max_force_ev_per_ang`` (every atom) and
    ``max_force_free_ev_per_ang`` (the atoms the run moved, what its tolerance
    tests) are ``(step,)``, each force figure the largest Cartesian component
    (`contract.force_figures`).  NaN where a step states none.
    ``final_energy_ev`` is the last energy of those, ``None`` where none is.
    ``relaxation`` is the run's own record of what it did to the geometry -- its
    tolerance, its last figures, ``converged``, which says only that the largest
    force was within that tolerance at the last step stating one, an engine
    testing more than forces and a running run moving on (`contract.relaxation_of`) --
    ``None`` for a run that relaxed nothing.  ``run_state`` is how the run
    stands, the run door's answer (:func:`state_of`, `running-a-job.md`
    § 4.2) -- a point's as its run's rows answer it -- and ``file_ending``
    what its output file says of its end (`model/parse.md` § 2b), one piece
    of that evidence, never read as it.  ``charges_e`` holds each partition
    the run printed (``hirshfeld``, ``voronoi``) as ``(step, atom)``, in the same
    order, and ``stress_voigt_kbar`` its stress as ``(step, component)``,
    ``Voigt[x,y,z,yz,xz,xy]``; ``output_file`` is the file read.  ``elements``
    are the atoms' chemical symbols; ``first`` and ``last`` the first and last geometry as
    ``Structure``s, with the run's labels and box; ``held_atoms`` the atoms the
    run's own output says it holds, by the same index.  ``scf_rows`` are each
    step's SCF rows as the run's reader gives them (`frame.Frame.scf_history`:
    the engine's keys, its columns declared once, `engine_table.scf_columns`),
    ``()`` where it printed none; ``scf_criteria`` what its SCFs had to reach,
    as the run states it (`web/trajectory.md` § 3), ``None`` where it states
    none."""
    atom_index_map: Any
    elements: Tuple[str, ...]
    positions_ang: Any
    forces_ev_per_ang: Any
    energy_ev: Any
    max_force_ev_per_ang: Any
    max_force_free_ev_per_ang: Any
    charges_e: Dict[str, Any]
    stress_voigt_kbar: Any
    final_energy_ev: Optional[float]
    relaxation: Optional[Dict[str, Any]]
    held_atoms: Tuple[int, ...]
    first: Any
    last: Any
    applied_offset_ang: Optional[Tuple[float, ...]]
    run_state: str
    file_ending: str
    scf_converged: Optional[bool]
    said: Tuple[str, ...]
    output_file: str
    scf_rows: Tuple[Tuple[Dict[str, Any], ...], ...]
    scf_criteria: Optional[Dict[str, Any]]


#: What a run's steps say of a step that is not among them, by what it is.
_NOT_A_STEP = (("in_progress",
                "a step is still being computed, and is not among these"),
               ("cut_short",
                "the run stopped inside a step, which is not among these"))


def _steps_table(run: Run, output, join=None) -> StepsTable:
    """THE STEPS ``run`` FINISHED, IN THE USER ORDER (`model/atom-index.md`
    § 5): every finished step of ``output``, a file the run writes its steps
    into (`runfiles.run_output_roles`), each row crossed by the run's one map
    (:func:`deck_atom_index_map`), and the first and last geometry by
    :func:`steps_of`.  ``join``, where the asker passes it, is the view that
    reads a point's steps across the runs they are read across
    (`jobset.runstatus.point_steps`, a floor above this one): ``(output, traj)
    -> (traj, said)``, its sentence added to ``said``.  Raises what
    :func:`steps_of` raises, and :class:`RunStepsError` for a file with no
    finished step or a step that does not hold the deck's atoms."""
    import numpy as np
    from molbuilder.parse.contract import force_figures
    output = Path(output)
    # HOW THE RUN STANDS, asked before its steps are read: the run door's
    # answer, never its output file's own ending (`model/datafiles.md`
    # § 9.5).
    stands = state_of(run).state
    traj = _steps_read(output)
    joined = None
    if join is not None:
        traj, joined = join(output, traj)
    done = [fr for fr in traj.frames
            if not (fr.preview or fr.in_progress or fr.cut_short)]
    if not done:
        stdout = run.stdout
        raise RunStepsError(
            f"{output.name} holds no step its run finished"
            + (f"; its output is {stdout.name}"
               if stdout is not None and stdout != output else ""))
    said = declared(run)
    atoms = deck_atom_index_map(said, run.place.task, run.stage)
    astray = [fr.step_index for fr in done
              if fr.structure.n_atoms != atoms.n_atoms]
    if astray:
        raise RunStepsError(f"{output.name}: step {astray[0]} does not hold "
                            f"the {atoms.n_atoms} atoms of its run's deck")
    geometry = steps_of(run, output, traj=replace(traj, frames=done), said=said,
                        run_state=stands)
    positions = np.array([fr.structure.positions for fr in done], dtype=float)
    forces = np.full(positions.shape, np.nan)
    for k, fr in enumerate(done):
        # A BLOCK THE RUN WAS STILL WRITING states none.
        if fr.forces is not None and len(fr.forces) == atoms.n_atoms:
            forces[k] = fr.forces
    charges = {name: np.full(positions.shape[:2], np.nan)
               for fr in done for name in fr.charges or ()}
    stress = np.full((len(done), 6), np.nan)
    for k, fr in enumerate(done):
        for name, row in (fr.charges or {}).items():
            # A BLOCK THE RUN WAS STILL WRITING states none, as above.
            if len(row) == atoms.n_atoms:
                charges[name][k] = row
        if fr.stress_voigt_kbar:
            stress[k] = fr.stress_voigt_kbar
    info = traj.runtime_info or {}
    held_rows = sorted(int(i) for i in info.get("frozen_atoms") or [])
    held, listed = held_rows, atoms
    if atoms.user is not None:
        held = sorted(atoms.map_to_user_index(held_rows))
        positions, listed = atoms.map_rows_to_user_order(positions, axis=1)
        forces, _ = atoms.map_rows_to_user_order(forces, axis=1)
        charges = {name: atoms.map_rows_to_user_order(rows, axis=1)[0]
                   for name, rows in charges.items()}
    figures = np.array([force_figures(fr, held_rows) for fr in done],
                       dtype=float)
    energy = np.array([fr.energy for fr in done], dtype=float)
    stated = energy[np.isfinite(energy)]
    box = said.engine_box()
    offset = box.applied_offset if box is not None else None
    return StepsTable(
        atom_index_map=listed,
        elements=tuple(geometry.last.chemical_symbols()),
        positions_ang=positions, forces_ev_per_ang=forces, energy_ev=energy,
        max_force_ev_per_ang=figures[:, 0],
        max_force_free_ev_per_ang=figures[:, 1],
        charges_e=charges, stress_voigt_kbar=stress,
        final_energy_ev=float(stated[-1]) if stated.size else None,
        relaxation=(geometry.last.info or {}).get("relaxation"),
        held_atoms=tuple(held), first=geometry.first, last=geometry.last,
        applied_offset_ang=(None if offset is None
                            else tuple(float(v) for v in offset)),
        run_state=stands, file_ending=traj.run_state,
        scf_converged=traj.scf_converged,
        said=tuple(w for w in (
            atoms.said, joined, info.get("forces_not_computed"),
            *(words for flag, words in _NOT_A_STEP
              if any(getattr(fr, flag) for fr in traj.frames))) if w),
        output_file=output.name,
        scf_rows=tuple(tuple(fr.scf_history or ()) for fr in done),
        scf_criteria=info.get("scf_criteria"))


def steps_at(path, *, named: Optional[str] = None,
             join=None) -> StepsTable:
    """THE STEPS A RUN FINISHED, from a path a person names (`postprocess.
    read_steps`, a calculation's steps file): a run's folder, by the file it
    holds to read (:func:`openable`), or its output -- a force-constant call
    continued over runs read whole where the asker passes ``join``
    (:func:`_steps_table`), as `read_steps` does and a steps file, which
    keeps each run's own, does not.  :class:`RunStepsError`
    for a path that is not there or no run of ours holds, a run's folder
    holding none of its output files -- a run not started, or a copy that
    kept its results alone -- a file the run does not write its steps into,
    a run whose result holds none, and what :func:`_steps_table` refuses --
    each naming the path as ``named`` says, the way its asker names it (a
    steps file's run by its folder below the calculation), else as it was
    given."""
    from molbuilder.atom_index import AtomIndexUnknown, atom_index_map
    from molbuilder.parse import detect
    from molbuilder.parse.errors import ParseError
    from molbuilder.parse.types import answers_a_trajectory
    p = Path(path)
    shown = named or p
    if not p.exists():
        raise RunStepsError(f"{shown} is not there")
    run = run_of(calcdirs.read_with(p) if p.is_dir() else p)
    if run is None:
        try:
            atom_index_map(p)               # a folder: it names the runs it holds
        except AtomIndexUnknown as exc:
            raise RunStepsError(str(exc)) from None
        raise RunStepsError(f"{shown} is no run's file: parse() reads it as it "
                            f"stands, read_structure() a structure pair in "
                            f"the user order")
    outputs = _rf.run_output_roles(run.place.task.engine)
    chosen = p if p.is_file() else openable(p)[0]
    if chosen is None or (p.is_dir() and not any(
            rec.role in outputs for _path, rec in run.files())):
        # WHY NO STEPS, for a run not started and a copy of a calculation
        # that kept its results alone alike -- whatever else its folder
        # opens: steps are read from the run's own output, and none is
        # there.
        raise RunStepsError(f"{shown} holds none of its run's output files "
                            f"-- a run's steps are read from its own output")
    chosen = Path(chosen)

    def holds_steps(f: Path) -> bool:
        try:
            return (_rf.role_of(f) in outputs
                    and answers_a_trajectory(detect(f)))
        except ParseError:
            return False
    if p.is_dir() and not holds_steps(chosen):
        # A RUN WHOSE FOLDER OPENS ITS RESULT -- a PySCF vibration's one
        # process, its relaxation's steps in the log beside the result --
        # gives them from its own output that holds steps, in the
        # catalogue's order of a run's outputs: the engine's own account
        # before the progress log prep seeds (`runfiles.result_roles`).
        chosen = next((f for f in map(run.file, _rf.result_roles(None))
                       if f is not None and holds_steps(f)), chosen)
    if not holds_steps(chosen):
        raise RunStepsError(
            f"{p.name} is no file its run writes its steps into: parse() reads "
            f"a file as it stands"
            if p.is_file() else
            f"{shown} holds no run's steps: what it holds to read is "
            f"{chosen.name}")
    return _steps_table(run, chosen, join)


def _saved_pair_row(path) -> Optional["tuple[str, str]"]:
    """``(what, writer)`` for one half of a saved structure pair -- a
    structure file with its sidecar beside it, or that sidecar with its
    structure -- or ``None``.  The pairing is the pairing module's
    (`sidecars.molstruct.paired_sidecar`): a `.xyz` with its sidecar; a
    `.pdb` is read, never written, and holds none."""
    from molbuilder.sidecars.molstruct import (geometry_for, is_sidecar,
                                               paired_sidecar)
    p = Path(path)
    if is_sidecar(p):
        if geometry_for(p) is not None:
            return _rf.SAVED_PAIR_WHAT["sidecar"], _rf.SAVED_PAIR_WRITER
        return None
    if paired_sidecar(p) is not None:
        return _rf.SAVED_PAIR_WHAT["structure"], _rf.SAVED_PAIR_WRITER
    return None


def catalogue_row(path) -> Optional[_rf.Artifact]:
    """THE CATALOGUE ROW A FILE'S ATOMS ARE READ BY -- which index it lists
    them by, and which numbering its own text counts them by (`atom_index`,
    `workingcopy_structure`; `model/atom-index.md` § 5).  In a folder a
    calculation's description names, the file read back with the label its
    files are named on (`runfiles.row_for`, as :func:`about` reads it); where
    no label is known -- a folder no calculation claims, or one whose
    description does not read -- by its name alone
    (`runfiles.row_without_label`).  Not :func:`about`'s question -- whether
    molbuilder wrote the file -- which a folder no calculation claims answers
    no."""
    p = Path(path)
    label = _label_of(p, place_of(p.parent))
    return _rf.row_for(p, label) if label else _rf.row_without_label(p)


def about(path) -> Dict[str, Any]:
    """WHAT A FILE IS -- its row of the catalogue, read back with its run's
    label (`runfiles.row_for`): ``{ours: True, what, writer, when, kind}``
    -- a row's with its wire form's ``name``, ``level``, ``where`` and
    ``only`` (`runfiles.row_words`);
    or ``{ours: False}``, a file molbuilder does not write -- the engine's,
    SLURM's own, a person's -- and every file of a folder no calculation
    claims (`web/results.md` § 3b, `job-contracts.md` § 2.2)."""
    p = Path(path)
    place = place_of(p.parent)
    return _row_about(p, _label_of(p, place), unread=place.problem)


def _labels_at(place: Place) -> List[str]:
    """The labels a folder's files are named on: its run's (:func:`
    _position`) -- and AT THE ROOT, where each rung's prep log lies
    (`prep.Resolved.log_path`), every rung's, a lead's on its own stem
    (`rung_label`, the one rule prep names them by).  None for a folder no
    calculation claims."""
    if not place.ours:
        return []
    label, stage, _trial = _position(place)
    if stage is not None:
        return [label]
    from molbuilder.kind_table import rung_label
    return list(dict.fromkeys([rung_label(label, st.name)
                               for st in place.task.stages] + [label]))


def _label_of(path: Path, place: Place) -> Optional[str]:
    """The label ``path`` is named on, of those its folder's files are
    (:func:`_labels_at`): the first the catalogue reads it back with
    (`runfiles.row_for`), else the folder's run's; ``None`` for a folder no
    calculation claims."""
    if not place.ours:
        return None
    for named in _labels_at(place):
        if _rf.row_for(path, named) is not None:
            return named
    return _position(place)[0]


def _copy_of_its_machine(base):
    """The calculation's copy of its machine's record, through its door
    (`record.calculation_environment`) -- ``None`` when there is none, or
    it does not read here or names no machine: an answer about a run reads
    on without it."""
    from molbuilder.scheduler.record import (UnknownTarget,
                                             calculation_environment)
    try:
        return calculation_environment(base)
    except UnknownTarget:
        return None


def older_run(folder, stage: str) -> Optional[str]:
    """Why a run's folder an older molbuilder named is not read -- its
    files carry the try's number (`runfiles.older_named`) -- in words;
    ``None`` for a run this molbuilder names.  ``stage`` is the run's stage
    token."""
    from molbuilder.runfiles import ONE_START_SINCE, older_named
    older = older_named(folder, stage)
    if not older:
        return None
    return (f"{older[0].name}: its files carry the try's number, as "
            f"molbuilder named them before {ONE_START_SINCE} -- this "
            f"molbuilder reads the files of a run it names; its files are "
            f"there to read by hand")


def concluded(folder, names, *, base, launched_in=None):
    """THE STATE OF A RUN, ASKED ONCE OF ITS JOB AND WRITTEN ONCE
    (`running-a-job.md` § 4.2, *Asked once, written once*) -- the run
    door's answer (`rundir.run_state_of`), and for a run that still reads
    live, where this machine holds its job -- its address on the jobs list
    -- the job asked whether it is still going: a sent job's scheduler, on
    the cluster it was sent to (`joblist.address_of`, `asked_here`: the
    one rule `molbuilder jobs` asks by), whether it still lists the job
    (`joblist.listed_now`, the one answer `molbuilder jobs` hears); a run
    here, its process
    (`joblist.going_of`, the one rule a run of points' walk asks by).  A
    job no longer listed, or listed ended, or a process gone, is written
    into the run's launch record (`runrecord.record_ended`) and the state
    read again, ``failed`` from then on wherever the folder goes.  Asked
    only while the record holds no answer.  A run an older molbuilder named
    is ``unreadable``, saying so (:func:`older_run`).  ``base`` is the
    calculation's folder (the record copy's); ``launched_in`` as
    `run_state_of` takes it, the folder the record lies in settled once
    here for both."""
    from molbuilder.parse.dirs.job import LIVE_STATES, RunStatus
    older = older_run(folder, names.stage)
    if older is not None:
        return RunStatus(state="unreadable", detail=older)
    from molbuilder.parse.dirs.rundir import run_state_of
    from molbuilder.runrecord import LaunchRecordError, launch_record
    where = launched_in if launched_in is not None else folder
    st = run_state_of(folder, names, launched_in=where)
    if st.state not in LIVE_STATES and not st.by_wall:
        return st
    try:
        launch = launch_record(where)
    except LaunchRecordError:
        return st
    if not launch or launch.get("ended"):
        return st
    if launch.get("mode") != "submit":
        # A RUN HERE: its process, asked on the machine that holds it --
        # gone, and no marker written, is a run that will write none.
        from molbuilder.joblist import going_of
        going, job, _said = going_of(base, where)
        if going is not False or job is None:
            return st
        return _ended_written(folder, names, where, asked_on=job.host,
                              said="", what=f"its process on {job.host} "
                                            f"has ended")
    if not launch.get("job_id"):
        return st
    from molbuilder.joblist import address_of, listed_now
    job = address_of(launch["job_id"], base)
    got = listed_now(job) if job is not None else None
    if got is None:
        return st
    going, said = got
    if going:
        if st.by_wall:
            # REQUEUED (a node lost; SLURM's JobRequeue): the job keeps its
            # id and waits again with its first start's files in the
            # folder, past the wall rule's bound -- the scheduler's word
            # outranks the folder's here.  When it starts again its run
            # script refuses: the folder holds a start (`project-layout.md`
            # § 1.6.1).
            return replace(
                st, state="running", by_wall=False,
                detail=f"the scheduler lists it: {said}" if said
                else "the scheduler lists it")
        return st
    return _ended_written(folder, names, where, asked_on=job.cluster,
                          said=said, what=f"the scheduler no longer lists "
                                          f"job {launch['job_id']}")


def _ended_written(folder, names, where, *, asked_on, said, what):
    """The answer about a job written once into its run's launch record
    (`runrecord.record_ended`), and the run's state read again; not
    written -- a full disk, a folder not ours -- it is said on the state
    read again, the run read as its folder says until a look can write it.
    ``what``: the
    answer, in words.  A run that concluded while its job was asked -- its
    marker written as its process went -- is read as it ended, and nothing
    is written."""
    from molbuilder.parse.dirs.job import LIVE_STATES
    from molbuilder.parse.dirs.rundir import run_state_of
    from molbuilder.runrecord import record_ended
    now = run_state_of(folder, names, launched_in=where)
    if now.state not in LIVE_STATES and not now.by_wall:
        return now
    try:
        record_ended(where, asked_on=asked_on, said=said)
    except OSError as exc:
        return replace(now, detail=(
            f"{now.detail} -- {what}, and that could not be written: {exc}"))
    return run_state_of(folder, names, launched_in=where)


def ended_before_a_point(base, run, names) -> bool:
    """Whether a run of points none of whose points started has ended --
    this door asked of the run (:func:`concluded`, `running-a-job.md`
    § 4.2): its job asked where this machine holds it, and the answer
    written into the launch record by this very look, so the run reads
    ended once its address is gone; ``False`` where nothing can tell.  Its
    run's row asks it (`continuation.points_state`), and a point's folder
    read alone (:func:`_as_a_point`)."""
    from molbuilder.parse.dirs.job import LIVE_STATES
    try:
        return concluded(run, names, base=base,
                         launched_in=run).state not in LIVE_STATES
    except (OSError, ValueError):
        return False


def _as_a_point(run: "Run", st):
    """A POINT OF A RUN OF POINTS NEVER STARTED IS *NOT RUN*, never failed
    (`execution/runs-of-points.md` § 1.3: its walk ended without starting
    it -- no start of its own in its folder, whatever its job came to): a
    point's folder (`calcdirs.where`) with no start of its own -- no session
    log, as its state read it (`RunStatus.started`) -- read ``failed`` --
    its run's end, the answer about its job written once
    (:func:`concluded`) -- or ``queued``
    with its walk over as its run's row reads it
    (`continuation.points_state`): no job launched from this machine that
    holds the run going (`joblist.going_of`), and, where the walk started
    no point it walks itself (the run's index, `runpoints.walk_began`), the
    walk ended before a point (:func:`ended_before_a_point`).  Why the walk
    passed it by -- *it builds on <words>, which failed* -- is its run's
    rows' (`continuation.never_reached`) -- or the job's own where its
    pick failed (*the pick failed: …*, `runs-of-points.md` § 1.2, rule 8).
    A point its
    kind's pick LEFT OUT, as the index records it, is *left out*, the
    kind's reason its detail (`runs-of-points.md` § 1.2, *The kind's
    pick*, rules 5 and 9).  ``st`` for any other folder and state, and
    where its run's index does not read."""
    if st.state not in ("failed", "queued"):
        return st
    from molbuilder.runrecord import LaunchRecordError
    if run.place.where.what != calcdirs.POINT or st.started:
        return st
    from molbuilder.runpoints import (LEFT_OUT, NOT_RUN, NOT_STARTED,
                                      PICK_FAILED, entry_of, index_at)
    try:
        index, unread = index_at(run.launched_in, run.names) or {}, False
    except LaunchRecordError:
        index, unread = {}, True
    entry = entry_of(index, str(run.place.where.point)) or {}
    pick_failed = (index.get("pick_ended") or {}).get("how") == PICK_FAILED
    if entry.get("left_out") is not None:
        return replace(st, state=LEFT_OUT,
                       detail=f"{LEFT_OUT} -- {entry['left_out']}")
    if st.state == "queued":
        from molbuilder.joblist import going_of
        from molbuilder.runpoints import walk_began
        base, walked = run.place.root, run.launched_in
        if going_of(base, walked)[0] is True or unread:
            return st
        if (not walk_began(index)
                and not ended_before_a_point(base, walked, run.names)):
            return st
    return replace(st, state=NOT_RUN,
                   detail=(entry.get("not_run") if pick_failed else None)
                   or NOT_STARTED)


def state_of(run: "Run"):
    """:func:`concluded` for a run handle (`run_of`) -- a point's folder
    read alone as its run's rows read it: one its walk ended without
    starting, *not run* (:func:`_as_a_point`)."""
    return _as_a_point(run, concluded(
        run.folder, run.names, base=run.place.root,
        launched_in=run.launched_in))


def record_of(run: "Run", *, status=None, fields=None):
    """THE RUN'S RECORD (`model/parse.md` § 5d) -- the one place a run handle
    (:func:`run_of`) is read with its state (:func:`state_of`, or the one a
    caller already holds) and its calculation's engine, kind and stage deck:
    the Results tab's folder answer and the memory a stage needs
    (`jobset.memory`) ask it alike.  ``fields`` -- the record's paths a
    caller asks for, the rest left unread (`parse.dirs.record.run_record`):
    whether its deck is the stage's now (:attr:`Run.current`, two decks
    read) only where the record's ``deck`` is asked."""
    from molbuilder.parse.dirs.record import run_record
    task = run.place.task
    asks_deck = fields is None or any(f == "deck" or f.startswith("deck.")
                                      for f in fields)
    return run_record(run.folder, names=run.names,
                      status=status if status is not None else state_of(run),
                      engine=task.engine, calculation=task.calculation,
                      current=run.current if asks_deck else None,
                      fields=fields, launched_in=run.launched_in)



def load_of(run: "Run") -> Optional[Dict[str, Any]]:
    """HOW THE RUN'S LOAD WENT OVER ITS TIME -- the Load card's chart
    (`web/results.md` § 3a; `GET /api/results/load`): ``monitored_elapsed_s``,
    each sample's seconds since the monitor's first (`model/parse.md` § 2a,
    P-T1: the monitor's window, not the run's); ``curves``, each column of
    the run's ``util.csv`` (`util_csv.util_csv_series`) as ``{tag, label,
    gpu, values}`` -- ``tag`` its row of the chart table's `run-load`,
    ``gpu`` the device's index or ``None`` for the job's own; and
    ``iterations``, each SCF iteration of its timing file by the one rule
    (`scf_timing_rows.iterations_of`) on the same clock, as
    ``{monitored_elapsed_s, phase, seconds}``.  What the curves are read
    against -- the memory limit, the node's memory, what each percentage is
    a fraction of -- is the record's (`computation.memory`,
    `computation.host.machine`), which the panel already holds.  ``None``
    for a run with no ``util.csv``."""
    from molbuilder import monitor_log as ML
    from molbuilder.parse.dirs.record import timing_file_of
    from molbuilder.parse.instruments.scf_timing_rows import iterations_of
    from molbuilder.parse.instruments.util_csv import util_csv_series
    from molbuilder.runfiles import ROLE_UTIL_CSV
    csv = run.file(ROLE_UTIL_CSV)
    if csv is None:
        return None
    try:
        series = util_csv_series(csv.read_text(encoding="utf-8",
                                               errors="replace"))
    except OSError:
        return None
    epochs, columns = series["wall_clock_s"], series["columns"]
    t0 = epochs[0] if epochs else None

    def since(t: float) -> float:
        return round(t - t0, 3)

    # EACH COLUMN BY ITS CHART-TABLE TAG, in the monitor's own names.
    named = [(ML.CSV_CPU, "load_cpu", "CPU", None),
             (ML.CSV_MEM, "load_memory", "the job's memory", None)]
    gpu = 0
    while ML.CSV_GPU_SM.format(gpu) in columns:
        named += [(ML.CSV_GPU_SM.format(gpu), "load_gpu_compute",
                   f"GPU {gpu} compute", gpu),
                  (ML.CSV_GPU_MEMUTIL.format(gpu), "load_gpu_bandwidth",
                   f"GPU {gpu} memory bandwidth", gpu),
                  (ML.CSV_GPU_VRAM.format(gpu), "load_gpu_memory",
                   f"GPU {gpu} memory", gpu)]
        gpu += 1
    curves = [{"tag": tag, "label": label, "gpu": device,
               "values": columns[column]}
              for column, tag, label, device in named if column in columns]
    iterations = ([{"monitored_elapsed_s": since(t), "phase": phase,
                    "seconds": round(s, 4)}
                   for t, phase, s in iterations_of(timing_file_of(run))]
                  if t0 is not None else [])
    return {"monitored_elapsed_s": [since(t) for t in epochs],
            "curves": curves, "iterations": iterations}


def standing_of(launch, base) -> Optional[Dict[str, Any]]:
    """A QUEUED RUN'S STANDING, as its scheduler states it here
    (`running-a-job.md` § 4.2; `scheduler.queue.standing`): ``{asked_on,
    listed, state, reason, start, priority, say}`` -- ``say`` the one line
    a row shows -- or ``{asked_on: None, say: "ask on <machine>"}`` where
    the scheduler cannot be asked from this server: it is asked only where
    this machine sent the job, by the one rule `molbuilder jobs` asks
    (`joblist.address_of`, `asked_here`); anywhere else the row says where
    to ask.  ``None`` for a run
    with no job id (a run here).  ``launch`` is the run's launch record,
    ``base`` its calculation's folder (the record copy's)."""
    jid = (launch or {}).get("job_id")
    if not jid:
        return None
    from molbuilder.joblist import Asked, address_of, asked_here, asked_lately
    from molbuilder.scheduler.record import LOCAL_TARGET
    job = address_of(jid, base)
    got = asked_lately(job, "standing") if job is not None else None
    if got is None:
        if job is not None:
            # SENT FROM HERE, NOT ASKED: why, in the jobs list's words.
            return {"asked_on": None, "say": asked_here(job, Asked())[1]
                    or "the scheduler cannot be asked here"}
        rec = _copy_of_its_machine(base)
        machine = rec.machine if rec is not None else None
        return {"asked_on": None, "say": (
            f"ask on {machine}" if machine and machine != LOCAL_TARGET
            else "ask on the machine that sent it")}
    asked_on = job.cluster
    if not got.get("listed"):
        return {"asked_on": asked_on, "listed": False,
                "say": "the scheduler here no longer lists it"}
    from molbuilder.scheduler.queue import state_said
    words = [state_said(got["state"], got.get("reason"))]
    if got.get("start"):
        words.append(f"expected to start {got['start']}")
    else:
        words.append("no start estimate yet")
    if got.get("priority"):
        words.append(f"priority {got['priority']}")
    return {"asked_on": asked_on, "listed": True, "state": got["state"],
            "reason": got.get("reason"), "start": got.get("start"),
            "priority": got.get("priority"), "say": " · ".join(words)}


# --------------------------------------------------------------------- #
#  A folder, as a viewer asks about it -- the folder answer             #
# --------------------------------------------------------------------- #

def _row_about(path: Path, label: Optional[str], *,
               unread: Optional[str] = None) -> Dict[str, Any]:
    """:func:`about`'s answer for a file whose folder's label is known -- or,
    with no label, a folder no calculation claims, where a saved structure
    pair is molbuilder's (:func:`_saved_pair_row`).  ``unread``: the folder
    IS a calculation's and its description does not read
    (`place_of`'s ``problem``) -- what the file is cannot be said, and the
    reader's words say why: ``{ours: None, unread}``, never ``ours: False``
    (`web/results.md` § 3b)."""
    if unread:
        return {"ours": None, "unread": unread}
    row = _rf.row_for(path, label) if label else None
    if row is None:
        saved = None if label else _saved_pair_row(path)
        if saved is None:
            return {"ours": False}
        return {"ours": True, "what": saved[0], "writer": saved[1],
                "when": "saved", "kind": "structure"}
    # THE ROW'S ONE FORM ON THE WIRE (`runfiles.row_words`), with who
    # writes it and its kind.
    return {"ours": True, **_rf.row_words(row, path.name),
            "writer": row.writer, "kind": row.kind}


def _openable(folder: Path, label: str, stage: Optional[str],
              calculation: Optional[str], attempts: List[str]
              ) -> Optional[str]:
    """What a viewer opens in a folder of ours: the first role the
    calculation produces (`runfiles.result_roles`) in which the folder's run
    has a file -- the run it speaks for -- that a parser
    claims (`model/parse.md` § 5.2).  A role named on the label alone -- a
    run's result, ``<label>.spectra.json`` -- is found by the one body every
    reader of such a file asks (`runfiles.find_on_label`, :func:`on_label_at`),
    so the viewer and the readers of a stage's result find one file; a
    role's files are walked by name, as :meth:`Run.file` takes them."""
    from molbuilder.parse.dirs.rundir import claimed
    for role in _rf.result_roles(calculation):
        hits = ([p for p, _rec in _rf.find(folder, label, role=role,
                                           stage=stage)]
                if _rf.is_staged(role, "runs._openable")
                else _rf.find_on_label(folder, label, role))
        if not hits:
            continue
        attempts.append(f"*{role} -> {len(hits)} of this run's")
        for cand in hits:
            if claimed(str(cand)):
                attempts.append(f"*{role} -> {cand.name}")
                return str(cand)
            attempts.append(f"*{role} -> {cand.name}: no parser claims it, "
                            f"not offered")
    return None


def _opens_the_report(place: Place) -> bool:
    """Whether ``place`` -- a run of a rung, its points' folders, or a run
    of points' root -- opens its calculation's report: the kind table's
    role ``opens`` (`CalculationKind.opens_report`, `architecture.md`
    § 3.3), a transmission run's.  TBtrans writes no file a viewer reads on
    its own, so its result is the report at the point the folder is
    (`web/results.md` § 0.1, § 2) -- which point, the views'
    (`jobset.points.point_of`, `runstatus.points_view`)."""
    from .kind_table import kind
    at = place.where
    if (at.stage is None or at.trial is not None
            or not (place.role == calcdirs.RUN or at.of_points)):
        return False
    return kind(place.task.calculation).opens_report(stage_name(at.stage))


#: What a folder no calculation claims is said to be (:func:`openable`).
_NOT_MARKED = ("this folder is not marked as part of a calculation, so only "
              "what is in it is shown")

#: What a folder stamped a run that lies in no stage's ``run-<n>/`` is
#: said to be (:func:`openable`).
_NOT_IN_A_RUN = ("this folder says it is a run, but it lies in no run-<n>/ of "
                "a stage: no run of molbuilder's, so only what is in it is "
                "shown")

#: What the engine's scratch of the run above opens -- nothing
#: (`engines/transport.md` § 2a.11).
_SCRATCH_OPENS = ("the engine's scratch of the run above (its leads' surface "
                 "Green's function files, one voltage's pair at a time): "
                 "nothing in it opens")

#: What the page says of a folder with nothing of its own to open, by what the
#: folder is (`web/results.md` § 2).  ``None`` for a role that says nothing.
_PLACE_SAYS = {
    calcdirs.CONTAINER: ("This is a container, not a run \u2014 its results "
                         "are in the run directories below it."),
    calcdirs.RUN: ("This is a run directory, but nothing in it is this "
                   "calculation's result yet."),
    calcdirs.SCRATCH: _SCRATCH_OPENS,
}


def openable(directory) -> Tuple[Optional[str], List[str]]:
    """``(path, trail)`` -- the file a viewer should load in ``directory``,
    the one folder it is handed: the run it speaks for's result in a folder
    of ours -- a transmission run's, its calculation's report
    (:func:`_opens_the_report`, `web/results.md` § 2) -- the calculation's
    product at a container's root, nothing in the engine's scratch, what
    the point it lies in opens for a transmission point's ``shared/``
    (`model/parse.md` § 5.2: read with the point it lies in), and nothing
    in a folder no calculation claims (`model/parse.md` § 5.0)."""
    d = Path(directory)
    place = place_of(d)
    if place.ours and place.role == calcdirs.SHARED:
        return openable(calcdirs.read_with(d))
    return _opens(d, place)


def _opens(d: Path, place: Place) -> Tuple[Optional[str], List[str]]:
    """:func:`openable` for a folder whose place the caller already holds
    -- the folder answer reads it once."""
    from molbuilder.parse.dirs.rundir import openable_in
    if not place.ours:
        # A FOLDER NO CALCULATION CLAIMS holds no run of ours, so nothing
        # in it is claimed: none of its files is opened for the person, who
        # picks one (`model/parse.md` § 5.0) -- said in its description's
        # reader's words where it has one that does not read.
        return None, [place.problem or _NOT_MARKED]
    attempts: List[str] = [f"calculation: {place.task.calculation}"]
    if place.role == calcdirs.SCRATCH:
        attempts.append(_SCRATCH_OPENS)
        return None, attempts
    if place.role == calcdirs.RUN and place.where.run_folder is None:
        # A FOLDER STAMPED A RUN THAT LIES IN NO STAGE'S ``run-<n>/`` is no
        # run of ours (:func:`run_of`) -- said, and read alone
        # (`project-layout.md` § 1.4a: the missing relation is stated).
        attempts.append(_NOT_IN_A_RUN)
        chosen, trail = openable_in(str(d))
        return chosen, attempts + trail
    label, stage, _trial = _position(place)
    if _opens_the_report(place):
        attempts.append("a transmission run's result is its calculation's "
                        "report at its point -- TBtrans writes no file a "
                        "viewer reads on its own")
        return str(calcdirs.description_path(place.root)), attempts
    if place.role == calcdirs.CONTAINER:
        return _container_product(d, place, label, stage, attempts), attempts
    return _openable(d, label, stage, place.task.calculation,
                     attempts), attempts


def _container_product(folder: Path, place: Place, label: str,
                       stage: Optional[str], attempts: List[str]
                       ) -> Optional[str]:
    """What a CONTAINER opens (`web/results.md` § 0.1).  The root of a kind
    whose root opens its description (the kind table's ``root_opens`` -- a
    transport calculation's) opens ``task.json`` -- the report is composed
    on read from the folder (`engines/transport-results.md`), and the
    description is the file that makes it one (`task_reader`);
    ``<label>.transport.json`` is `summarize task`'s copy for the command line.
    A benchmark's folder opens its sweep's ``job-set.json``, the bench
    summary's handle -- the registry claims a job set only as a sweep's
    (`jobset.sweep_reader`), so a ladder's is never opened.  Any other
    container: the first result role the calculation produces that is present
    (`_openable`)."""
    from molbuilder.kind_table import ROOT_OPENS, kind
    from molbuilder.parse.dirs.rundir import claimed
    rec = kind(place.task.calculation)
    if (place.where.what == calcdirs.CALCULATION
            and rec.root_opens == ROOT_OPENS[0]):
        handle = calcdirs.description_path(folder)
        if claimed(str(handle)):
            attempts.append(f"*{_rf.TASK_FILE}: {rec.with_article}'s "
                            f"report, composed on read from this folder")
            return str(handle)
    sweep = calcdirs.plan_path(folder)
    if claimed(str(sweep)):
        attempts.append(f"*{_rf.JOBSET_FILE}: a benchmark's sweep, its "
                        f"trials compared")
        return str(sweep)
    return _openable(folder, label, stage, place.task.calculation, attempts)


def engine_at(directory, place: Optional[Place] = None) -> str:
    """WHICH ENGINE RAN in ``directory`` (`running-a-job.md` § 4.2, *Which
    engine ran*): a folder of a calculation, its description's; a folder
    read on its own, what its files declare, or failing that what they are
    (`parse.contract.engine_of`) -- ``"unknown"`` where neither answers, or
    two declarations disagree.  ``place`` is the folder's, when the caller
    holds it."""
    if place is None:
        place = place_of(directory)
    if place.ours:
        return place.task.engine
    from molbuilder.parse.contract import engine_of
    return engine_of(str(directory))


def file_row(entry, place: Optional[Place] = None) -> Dict[str, Any]:
    """What one file IS, for a viewer: its whole ``path``, its role, label
    and stage read back with the label it is named on (:func:`_label_of`),
    the parser that claims it and what it opens as, its size and time, and
    its catalogue line (`web/results.md` § 3b) -- what :func:`about`
    answers.  ``place`` is its folder's, when the caller holds it."""
    from molbuilder.parse import detect
    from molbuilder.parse.errors import ParseError
    entry = Path(entry)
    if place is None:
        place = place_of(entry.parent)
    # READ BACK WITH ITS LABEL, a declared role or nothing
    # (`job-contracts.md` § 2.2a): a name read without its label is not taken
    # for one of ours -- SIESTA's `fdf.<stamp>.log` is not PySCF's log.
    label = _label_of(entry, place)
    rec = _rf.parse(entry.name, label) if label else None
    if rec is not None and rec.role not in set(_rf.roles()):
        rec = None
    try:
        kind = detect(str(entry))
        parser, opens = kind.name, getattr(
            getattr(kind, "output", None), "__name__", None)
    except (ParseError, OSError, ValueError, LookupError):
        parser, opens = None, None
    st_ = entry.stat()
    return {"name": entry.name, "path": str(entry),
            "role": rec.role if rec is not None else None,
            "label": rec.label if rec is not None else None,
            "stage": rec.stage if rec is not None else None,
            "parser": parser, "opens": opens,
            "size": st_.st_size, "mtime": st_.st_mtime,
            "about": _row_about(entry, label, unread=place.problem)}


def folder_answer(directory) -> Dict[str, Any]:
    """WHAT A FOLDER IS AND HOLDS, for a viewer -- the folder answer the
    Results tab serves (`/api/results/dir`; `model/parse.md` § 5.0,
    `web/results.md` § 2.3): ``place``, ``engine`` (with its words and
    the calculation's noun, ``engine_words`` and ``noun``), ``openable``,
    ``attempts``, ``status`` and ``record``, ``notify_off`` (the switch of
    the messages of the run the folder lies in), and per file its whole path,
    role, label, stage, whether a parser reads it and what it is
    (``files``) -- with ``report``, the same row for the file it opens when
    that lies outside it.  **It answers the one folder** (`architecture.md`
    § 2.1, row 2): the views a folder is read with -- a calculation's
    ladder, a run of points as a reader sees it, the point a folder is --
    are floor 6's (`runstatus.views_of`), served beside it.

    **What the folder IS decides what is asked of it** (`project-layout.md`
    § 1.4a).  A RUN of ours is asked everything: the run's result, its
    state, its record.  A CONTAINER has
    no state and no record, though its calculation's product opens at its
    root.  A folder no calculation claims holds no run of ours: its files
    are listed, the registry says what it can open, and none of them is
    claimed -- none opened, no label read off a deck, no state asked.
    """
    d = Path(directory)
    place = place_of(d)
    engine = engine_at(d, place)
    attempts: List[str] = []
    status = record = None
    if not place.ours:
        # NOTHING CLAIMED, NOTHING OPENED (:func:`openable`) -- a
        # calculation's folder whose description does not read in its
        # reader's words, never *not marked*.
        chosen, trail = _opens(d, place)
        attempts += trail
    else:
        # THE ONE RULE for what a folder opens (:func:`openable`), with the
        # place read once -- a `shared/` folder's, the point's it lies in.
        chosen, trail = (openable(d) if place.role == calcdirs.SHARED
                         else _opens(d, place))
        attempts += trail
        if place.role == calcdirs.RUN:
            run = run_of(d)
            if run is not None:
                # A LAUNCH RECORD THAT DOES NOT READ is the state
                # `unreadable`, its file named (`running-a-job.md` § 4.2);
                # a point never started, *not run* (:func:`concluded`).
                st = state_of(run)
                status = {"state": st.state, "detail": st.detail,
                          "last_change_at": st.last_change_at,
                          "active_source": st.active_source}
                record = record_of(run, status=st)
        elif place.role == calcdirs.SHARED:
            # THE ENERGIES A TRANSMISSION POINT SHARES with a finished
            # calculation's point (`engines/transport-reuse.md`): read with the
            # point they lie in, whose report it opens, and named by what it is
            # a copy of.
            from molbuilder.runrecord import LaunchRecordError, read_copied_from
            try:
                said = read_copied_from(d)
            except LaunchRecordError as exc:
                said = str(exc)
            attempts.append(
                "the energies the point above shares with "
                + (said or "a point it names nowhere")
                + ", copied from it: read with that point, whose report "
                  "opens")
        elif place.role == calcdirs.CONTAINER:
            # A CONTAINER, a run of points' root among them: no state, no
            # record (`model/parse.md` § 5.2) -- its runs, or its points,
            # are the folders below it.
            attempts.append(
                "this directory is a container, not a run -- it has no "
                "run state; its runs are the directories below it")
    files = [file_row(entry, place)
             for entry in sorted(d.iterdir(), key=lambda e: e.name)
             if entry.is_file()]
    # THE HEADING'S WORDS, from the two tables (`web/presenters.md` § 2):
    # the engine's, and the calculation's noun where the folder is one of
    # ours -- none where it names neither, so no page claims one.
    from molbuilder.engine_table import engine as _engine_rec, engines
    from molbuilder.kind_table import kind as _kind
    engine_words = _engine_rec(engine).words if engine in engines() else None
    # A folder of ours read its description, whose kind the table holds.
    noun = _kind(str(place.task.calculation)).noun if place.ours else None
    # THE FILE IT OPENS, WHEN IT LIES OUTSIDE IT -- a transmission run's
    # calculation report (`web/results.md` § 2): its row, so the menu lists
    # it first.
    report = (file_row(Path(chosen))
              if chosen is not None and Path(chosen).parent != d else None)
    # WHERE THE FOLDER IS, whole (`calcdirs.where`): its role, its
    # calculation, what it is, and the stage, run, trial and point it sits in.
    at = place.where
    from molbuilder.runrecord import notify_off
    return {"place": {"role": place.role,
                      "calculation": str(place.root) if place.root else None,
                      "what": at.what, "stage": at.stage, "run": at.run,
                      "trial": at.trial, "point": at.point,
                      # A RUN OF POINTS' ROOT, its points the folders below
                      # it (`calcdirs.Where.of_points`) -- read with its
                      # view (`runstatus.views_of`).
                      "of_points": at.of_points,
                      # WHAT THE PAGE SAYS OF THE FOLDER: its role's
                      # sentence -- or, no role said because the folder's
                      # own record or its description does not read, that
                      # file's words (`place_of`'s ``problem``), never
                      # *not marked* (`job-contracts.md` § 6.1).
                      "says": (_PLACE_SAYS.get(place.role) if place.role
                               else place.problem)},
            "engine": engine,
            "engine_words": engine_words,
            "noun": noun,
            "openable": chosen,
            "report": report,
            "attempts": attempts,
            "status": status,
            "record": record,
            # THE RUN'S MESSAGES OFF (`run-reports.md` § 3.0a): its run
            # folder's switch -- a point's, its run's; none outside a run.
            "notify_off": (notify_off(at.run_folder)
                           if at.run_folder is not None else None),
            "files": files}


__all__ = ["Place", "place_of", "Run", "run_of", "points_index_of",
           "points_listed", "Declared",
           "declared", "declared_of_deck", "deck_atom_index_map",
           "stage_atom_map",
           "OrderUnstated", "atom_index_map_of", "RunView",
           "view_of",
           "RunSteps", "RunStepsError", "steps_at", "steps_of", "about", "file_row",
           "openable", "PointFiles", "points_files", "engine_at", "folder_answer", "concluded", "older_run",
           "ended_before_a_point",
           "state_of",
           "record_of", "on_label_at", "catalogue_row", "structure_path"]
