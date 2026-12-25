"""WHICH INDEX A FILE'S ATOMS ARE LISTED BY -- the one reader of the atom
index map, for any file or run folder (`model/atom-index.md` § 5.4).

MODULE  atom_index (floor 2: it reads a run's deck through the run door)
ROLE    :func:`atom_index_map` -- the map a file states of itself (F1), its
        sidecar's (F4), its deck's, or its run's deck's (F3), with
        ``stated_by`` and ``said``; molbuilder's own doors and a person's
        notebook alike (`molbuilder.postprocess`), and ``molbuilder
        atom-index``; :func:`of_reading` -- the map a reader states of a file
        it read, where nothing may be refused; :func:`parsed` -- a file's
        parse with whose order it is, each structure on its run's order
        record
USED-BY postprocess, cli (``atom-index``), the transport package's PDOS
        from the files (`transport.tbtnc`)

**Never a guess**: a file is answered by what states its atoms' indices --
the file itself, the sidecar beside it, a deck's own block, the deck of the
run that holds it, the catalogue's row for a kind written before the file
said so -- or refused by name (:class:`AtomIndexUnknown`).
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import List, Optional

from .atom_permutation import (FIELD_ENGINE, FIELD_LISTED_BY, FIELD_USER,
                               LISTED_BY_USER, MAP_KEY, AtomIndexError,
                               AtomIndexMap)
# THE FOLDER A FILE IS READ WITH -- a point's `shared/` folder, at any depth,
# the point's (F3).
from .calcdirs import read_with


class AtomIndexUnknown(ValueError):
    """Nothing states a file's atoms' indices -- the message says what was
    looked for, ready to surface."""


#: How many run folders a refusal of a folder names before it stops.
_RUNS_NAMED = 8


def atom_index_map(path) -> AtomIndexMap:
    """THE ATOM INDEX MAP of ``path`` (`model/atom-index.md` § 5.4): a file
    molbuilder wrote (its own fields, F1), a structure pair (its sidecar, F4),
    a deck (its own block), an engine's file or a run folder (its run's deck,
    F3).  A folder that is no run is refused, naming the run folders it holds;
    a lead's file in another rung's run, naming its rung (I6).  An engine's
    input says its own text counts as its engine does (F5)."""
    p = Path(path)
    if p.is_dir():
        return _of_folder(p)
    if not p.is_file():
        raise FileNotFoundError(f"{p} is not there")
    atoms = _stated(p)
    if atoms is None:
        atoms = _of_run(p, p.parent)
    return _counted(p, atoms)


def parsed(path, **kwargs):
    """A FILE'S PARSE WITH WHOSE ORDER IT IS -- ``postprocess.parse``'s
    question, answered here (its words there; `model/atom-index.md` § 5): the
    registry's parse in the file's own order, a parser that keeps its reading
    handed the run's map (:func:`atom_index_map`), and on a reading of a
    structure or of a run's steps the map of that reading (:func:`of_reading`)
    and each structure on its run's order record
    (:func:`_on_the_order_record`)."""
    from .parse import detect
    parser = detect(path)
    if parser.keeps_atom_index_map and "atoms" not in kwargs:
        try:
            kwargs["atoms"] = atom_index_map(path)
        except AtomIndexUnknown:
            pass
    res = parser.parse(Path(path), **kwargs)
    if (res.result_kind == "trajectory"
            or (res.result_kind == "structure" and res.structure is not None)):
        atoms = of_reading(path, res)
        return replace(_on_the_order_record(res, path, atoms),
                       atom_index_map=atoms)
    return res


def _on_the_order_record(res, path, atoms):
    """``res`` with the order record of the file ``path`` on each structure it
    reads (`model/atom-index.md` § 4.2, I5) -- a file listed by engine index,
    the record its run's deck states, of the atoms that record is over; a
    mid-flight placeholder is not.  Nothing else of the run is put on it: this
    is the file's reading.  A pair's reading carries its sidecar's record
    already: every reader of a `.xyz` with its sidecar reads it through the
    codec (`structure-pair`, `pyscf-geom`; `model/parse.md` § 4)."""
    from .atom_permutation import LISTED_BY_ENGINE
    from .runs import declared, run_of
    from .sidecars.molstruct import paired_sidecar
    if atoms.listed_by != LISTED_BY_ENGINE or atoms.user is None:
        return res
    p = Path(path)
    if paired_sidecar(p) is not None:
        return res
    run = run_of(p)
    order = declared(run).atom_order if run is not None else None
    if order is None or order.n_atoms != atoms.n_atoms:
        return res
    if res.result_kind == "structure":
        return replace(res, structure=res.structure.replace(atom_order=order))
    for fr in res.frames:
        if fr.structure.n_atoms == order.n_atoms:
            fr.structure = fr.structure.replace(atom_order=order)
    return res


def of_reading(path, reading) -> AtomIndexMap:
    """THE ATOM INDEX MAP a reader states of a file it read
    (`model/atom-index.md` § 5.2, F3): ``reading`` that file's parse, a
    structure or a run's steps.  The block the reading itself carries (a
    trajectory log's header), read by the map's one reader and checked; else
    what :func:`atom_index_map` answers of ``path`` (its sidecar, its run's
    deck); else -- ``path`` ``None`` the standard input, a file nothing of ours
    answers, a run whose deck states no order (I9) or no atom count, a file
    whose atom count that answer disagrees with -- the engine column the file's
    own rows are, the user's not known, ``atom_index_why`` saying why (F1).  A
    reading with no finished geometry yet has no count to set against."""
    structure = getattr(reading, "structure", None)
    if structure is not None:
        n_atoms, stated = structure.n_atoms, None
    else:
        n_atoms = next((fr.structure.n_atoms for fr in reading.frames
                        if not fr.in_progress), 0)
        stated = (reading.runtime_info or {}).get(MAP_KEY)
    name = "the standard input" if path is None else str(path)
    if stated is not None:
        return replace(map_of_block(stated, name), stated_by=name)
    why = "no run of ours holds this file: nothing states its atoms' user index"
    if path is not None:
        try:
            atoms = atom_index_map(path)
        except (AtomIndexUnknown, AtomIndexError, ValueError) as exc:
            why = str(exc)
        else:
            if not n_atoms or atoms.n_atoms == n_atoms:
                return atoms
            why = (f"{name} holds {n_atoms} atoms and {atoms.stated_by} states "
                   f"the order of {atoms.n_atoms}")
    return AtomIndexMap.of_own_structure(n_atoms, why)


def map_of_block(block, source: str) -> AtomIndexMap:
    """A JSON record's map block (``atom_index_map``), read by the map's one
    reader -- its atom count its columns'."""
    n = len(block.get(FIELD_USER) or block.get(FIELD_ENGINE) or ())
    return AtomIndexMap.from_dict(block, n_atoms=n, source=source)


def _counted(p: Path, atoms: AtomIndexMap) -> AtomIndexMap:
    """``atoms``, with what an engine's input's own text counts by said
    beside it (its catalogue row's ``counted_by``, `runs.catalogue_row`,
    F5) -- the map counts from 0."""
    from .engine_atom_index import convert_to_engine_numbering
    from .runs import catalogue_row
    row = catalogue_row(p)
    engines = row.counted_by if row is not None else ()
    if not engines:
        return atoms
    words = (f"{p.name} is an engine's input: its own text numbers the atoms "
             + " and ".join(f"as {e} counts, from "
                            f"{convert_to_engine_numbering(0, e)}"
                            for e in engines))
    return replace(atoms, said=f"{atoms.said}; {words}" if atoms.said
                   else words)


def _of_folder(folder: Path) -> AtomIndexMap:
    """A run folder's map -- its deck's; a folder that is no run is
    refused, naming the run folders it holds -- a run of points' root, its
    points (`calcdirs.Where.of_points`); a point's ``shared/`` folder is
    the point's."""
    from .calcdirs import where
    from .runs import run_of
    run = run_of(read_with(folder))
    if run is not None:
        return _of_its_run(run)
    runs = _runs_under(folder)
    named = ", ".join(str(r.relative_to(folder)) for r in runs[:_RUNS_NAMED])
    more = (f" and {len(runs) - _RUNS_NAMED} more"
            if len(runs) > _RUNS_NAMED else "")
    if where(folder).of_points:
        # A RUN OF POINTS' ROOT: each point is a run of its own deck.
        raise AtomIndexUnknown(
            f"{folder.resolve().name} is a run of points: each point lists "
            f"its atoms by its own deck -- "
            + (f"name one of its points: {named}{more}" if runs
               else "name a point's folder or a file"))
    raise AtomIndexUnknown(
        f"{folder.resolve().name} is no run's folder: each run lists its atoms by its "
        f"own deck -- "
        + (f"name one of its runs: {named}{more}" if runs
           else "name a run folder or a file"))


def _of_its_run(run) -> AtomIndexMap:
    """A run's map, its deck's (`runs.atom_index_map_of`, F3) -- a run kept
    without its deck, a copy of its results alone as the carried examples
    are, refused as nothing stating its atoms' indices
    (:class:`AtomIndexUnknown`), in the run door's words, the way on its
    result, a file molbuilder wrote, which states its own (F1;
    `runs.openable`, the file a viewer opens in it)."""
    from .runs import atom_index_map_of, openable
    try:
        return atom_index_map_of(run)
    except ValueError as exc:
        if run.deck is not None:
            raise
        result, _trail = openable(run.folder)
        raise AtomIndexUnknown(
            f"{exc}" + (f" -- its result states them: name "
                        f"{Path(result).name}" if result else "")) from exc


def _runs_under(folder: Path) -> List[Path]:
    """The run folders below ``folder`` -- what a refusal of a folder that is
    no run names: below each run of points the walk meets, or the one
    ``folder`` lies in, its points in the listing order its index keeps
    (`runs-of-points.md` § 1.1, § 2.3) -- a folder holding points (a
    vibration's ``optical/``) at its first point's place, each folder's
    place below its run as `calcdirs.where` says it -- else in name order."""
    from .calcdirs import where
    from .runs import points_listed, run_of

    def place(d, order):
        rel = where(d).point
        return next((at for at, r in enumerate(order)
                     if rel is not None
                     and (r == rel or r.startswith(rel + "/"))), len(order))

    # A FOLDER BELOW A RUN OF POINTS' ROOT (a vibration's `optical/`, a
    # transport frame's folder) takes its order from that run's index.
    run_root = where(folder).run_folder
    order = (points_listed(run_root) if run_root is not None
             and Path(run_root).resolve() != Path(folder).resolve() else None)
    found: List[Path] = []
    stack: list = [(folder, order)]
    while stack:
        here, order = stack.pop(0)
        listed = points_listed(here)
        if listed is not None:
            order = listed
        below = sorted(c for c in here.iterdir() if c.is_dir())
        if order is not None:
            below = sorted(below, key=lambda d, order=order: place(d, order))
        for d in below:
            if run_of(d) is not None:
                found.append(d)
            else:
                stack.append((d, order))
    return found


def _of_run(p: Path, folder: Path) -> AtomIndexMap:
    """The map of the run that holds ``p`` -- its deck's (F3): the file's
    own run (`runs.run_of`), a point's ``shared/`` folder the point's.  A lead's file gathered into another rung's run is that lead's
    own (I6), refused naming the electrode run that answers it; a file of a
    run of points' own folder, not a point's, refused naming its points.  A
    file whose catalogue row lists it by user index -- a result written
    before it said so -- is that map listed by user index."""
    from .kind_table import kind, rung_label
    from .runfiles import parse as read_name
    from .runs import catalogue_row, place_of, run_of
    point = read_with(folder)
    run = (run_of(p) if point == folder else None) or run_of(point)
    task = (run.place if run is not None else place_of(point)).task
    if task is not None:
        from .identity import stage_name
        from .kind_table import own_structure
        for stage in kind(task.calculation).leads:
            # A LEAD'S FILE, read back with the lead's own label
            # (`runfiles.parse`, `kind_table.rung_label`) -- never told by
            # how its name begins.
            if (read_name(p.name, rung_label(task.label, stage)) is not None
                    and (run is None or stage_name(run.stage) != stage)):
                raise AtomIndexUnknown(
                    f"{p.name} is the {stage} stage's file, gathered here: "
                    f"its cell is "
                    f"{own_structure(task.calculation, stage)}"
                    f" -- its atoms are "
                    f"answered by {_lead_run_words(p, point, stage)}")
    if run is None:
        raise AtomIndexUnknown(_no_run_words(p, point, task))
    atoms = _of_its_run(run)
    row = catalogue_row(p)
    if row is not None and row.listed_by == LISTED_BY_USER:
        atoms = atoms.as_listed_by_user()
    if run.deck is not None and p.resolve() == run.deck.resolve():
        return atoms
    return replace(atoms, said=atoms.said or (
        f"{p.name} states no atom index map: its run's deck does"))


def _no_run_words(p: Path, folder: Path, task) -> str:
    """Why no run answers ``p``, by where it lies: an engine's scratch, which
    every run recomputes and which lists no atom of the structure (I6) -- a
    lead's surface Green's function, an optical call's imaginary-part
    contributions; a file of a run of points' own folder, not a
    point's -- its points named; a calculation's or a stage's own file --
    the runs that answer named; a file no calculation of ours claims."""
    from .calcdirs import ATTEMPT
    from .runs import place_of
    from .warmfiles import is_scratch
    if task is None:
        return f"{p.name} states no atom index map, and no run of ours holds it"
    if is_scratch(p.name):
        return (f"{p.name} is the engine's scratch, recomputed by every run"
                f" -- it lists no atom of the "
                f"structure")
    runs = _runs_under(folder)
    named = ", ".join(str(r.relative_to(folder)) for r in runs[:_RUNS_NAMED])
    if place_of(folder).where.what == ATTEMPT and runs:
        return (f"{p.name} is its run's own file, not a point's -- each "
                f"point is a run of its own: ask one of them: {named}")
    return (f"{p.name} is no run's file -- its calculation's or its stage's "
            f"own, listing no atom of a run" + (
                f"; a run's file or folder answers: {named}" if runs else ""))


def _lead_run_words(p: Path, folder: Path, stage: str) -> str:
    """The electrode rung's run that answers its own file ``p`` -- the run
    it was gathered from, as the run that holds it records it (its
    ``.gathered-from``, in the point's folder or its run's,
    `runrecord.read_gathered_from`), relative to the calculation; its
    rung's name where no record names it."""
    from .calcdirs import where
    from .runrecord import LaunchRecordError, read_gathered_from
    for here in (folder, where(folder).run_folder):
        if here is None:
            continue
        try:
            got = next((src for src, fn in read_gathered_from(here)
                        if fn == p.name), None)
        except LaunchRecordError:
            got = None
        if got is not None:
            return f"its run folder, {got.run_folder()}"
    return f"the {stage} stage's run"


def _stated(p: Path) -> Optional[AtomIndexMap]:
    """What ``p`` states of itself, by its kind -- ``None`` where it states
    nothing (an engine's file, a file written before the rule, a file in a
    run folder its run's deck answers)."""
    from .runfiles import ROLE_MOLWATCH, deck_roles, role_of
    from .sidecars import molstruct
    from .sidecars.spectra import read_vibration_result, result_role_of
    name = p.name
    if molstruct.is_sidecar(p):
        geometry = molstruct.geometry_for(p)
        return _of_pair(geometry or p, p)
    if molstruct.is_geometry(p):
        # Its sidecar by the pairing rule -- none for a `.pdb`, which holds
        # none (`model/structure.md` § 2.4).
        return _of_pair(p, molstruct.paired_sidecar(p))
    if result_role_of(p) is not None:
        # A VIBRATION RESULT, either of its two files, through its one
        # reader (`sidecars.spectra.read_vibration_result`): read by key,
        # its map an older result states none of worked out by its family's
        # row, its notes said -- the answer every door gives
        # (`job-contracts.md` § 6.1b).  One written before 2.32.0 states no
        # engine index: its run's deck does (F3), as 2.32.0's reader read it
        # -- listed by user index (its catalogue row); where no run of ours
        # answers, the result's own map.
        atoms = read_vibration_result(p).atom_index_map_stated()
        if atoms.engine is None:
            try:
                return _of_run(p, p.parent)
            except ValueError as exc:
                # NO RUN OF OURS ANSWERS -- none holds it, or its deck states
                # nothing of its atoms (a deck before 2.32.0 of a structure
                # with no label): the result's own map, its row's words and
                # why no run answers (F1).
                return replace(atoms, stated_by=str(p), said=(
                    f"{atoms.said}, which no run of ours answers here -- "
                    f"{exc}"))
        return replace(atoms, stated_by=str(p))
    if p.suffix == ".nc":
        return _of_nc(p)
    if p.suffix == ".json":
        return _of_json(p)
    if role_of(name) == ROLE_MOLWATCH:
        return _of_log(p)
    if role_of(name) in deck_roles():
        return _of_deck(p)
    return None


def _of_pair(geometry: Path,
             sidecar: Optional[Path]) -> Optional[AtomIndexMap]:
    """A structure pair's map (F4), as the codec's read answers it
    (`workingcopy_structure.pair_atom_index_map`), stated by its sidecar.
    A geometry file with no sidecar (``sidecar`` ``None``,
    `molstruct.paired_sidecar`) is the user's own, unless a run of ours
    holds it (``None``: its run answers)."""
    from .runs import run_of
    from .sidecars import molstruct
    from .workingcopy_structure import pair_atom_index_map
    if sidecar is None or not sidecar.is_file():
        if run_of(read_with(geometry.parent)) is not None:
            return None
        # THE ONE READ DOOR, as every structure file is read.
        from .workingcopy_structure import StructureCodec
        n = StructureCodec().load(geometry).n_atoms
        return replace(AtomIndexMap.of_user_structure(
            n, "the user's own file: its order is the user order"),
            stated_by=str(geometry))
    # THE PAIR AS THE CODEC'S READ TAKES IT -- one reader: a map against its
    # order record, a geometry changed since its pin, refused here as there
    # (`model/atom-index.md` § 5; `structure-molstruct.md` § 1, § 3).
    from .workingcopy_structure import ORDER_UNSTATED, StructureCodec
    if geometry.is_file() and molstruct.is_geometry(geometry):
        StructureCodec().load(geometry, frames=True, said_out=[],
                              opened=(ORDER_UNSTATED,))
    atoms = pair_atom_index_map(geometry, molstruct.load(sidecar))
    return replace(atoms, stated_by=str(sidecar))


def _of_deck(deck: Path) -> Optional[AtomIndexMap]:
    """A deck's own map -- its ATOM-METADATA block, read by the run door's
    deck reader for the stage it was prepared for (`runs.declared_of_deck`,
    `runs.deck_atom_index_map`): a stage's prepared deck, the cited deck at
    a transport calculation's root.  ``None`` for a deck in a run folder
    (its run answers) or in no calculation of ours.  The cited deck is a
    relaxation's, as it was: its order is judged by a relaxation's sort
    rule, never its citing calculation's."""
    from .runfiles import JUNCTION_CITED_FILE
    from .runs import (OrderUnstated, declared_of_deck, deck_atom_index_map,
                       place_of, run_of)
    if run_of(deck) is not None:
        return None
    place = place_of(deck.parent)
    if not place.ours:
        return None
    from .identity import stage_name
    stage = stage_name(place.where.stage)
    # THE CITED DECK is judged by the kind its citation is a run of -- the
    # citing kind's ``cited_kind`` (the kind table's).
    from .kind_table import kind as _kind
    kind = (_kind(place.task.calculation).description.cited_kind
            if deck.name == JUNCTION_CITED_FILE else None)
    try:
        atoms = deck_atom_index_map(
            declared_of_deck(deck, place.task, stage, kind=kind),
            place.task, stage)
    except OrderUnstated as exc:
        raise AtomIndexUnknown(str(exc)) from exc
    return replace(atoms, stated_by=str(deck))


def _of_nc(p: Path) -> Optional[AtomIndexMap]:
    """A NetCDF file's map, a vibration result's apart (its reader's,
    :func:`_stated`) -- the group of it that states one (the transport data
    file's ``/structure``; a digest's root); ``None`` where none does (an
    engine's ``.TBT.nc``).  A file
    that does not open as NetCDF is refused as every data file is, in the
    one opener's words (`ncdata.opened`): a file that does not read."""
    from .ncdata import groups, opened, read_atom_index_map
    from .persist import RecordUnreadable
    with opened(p, error=RecordUnreadable) as ds:
        # THE FILE'S GROUPS by the one walk (`ncdata.groups`): every group
        # that states a map states the file's one.
        for _path, g in groups(ds):
            if FIELD_LISTED_BY in g.ncattrs():
                return replace(read_atom_index_map(g, source=p.name),
                               stated_by=str(p))
    return None


def _of_json(p: Path) -> Optional[AtomIndexMap]:
    """The map a JSON record that holds atoms states of itself -- its
    ``atom_index_map`` block (`model/atom-index.md` § 5.2, F1: `molbuilder
    runtime-info`'s file, under its catalogue name or an ``--out`` one, a kept
    `watch parse` answer) -- read as every record is (`persist.read_object`);
    ``None`` where it states none, and a file or a stated map that does not
    read refused."""
    from .persist import read_object
    try:
        block = read_object(p).get(MAP_KEY)
    except ValueError as exc:
        raise AtomIndexError(f"{p.name}: {exc}") from exc
    if block is None:
        return None
    return replace(map_of_block(block, p.name), stated_by=str(p))


def _of_log(p: Path) -> Optional[AtomIndexMap]:
    """A trajectory log's map, from its header line (``# atom_index_map:``)
    -- read through the log's one read (`molwatch_reader.read_log`,
    `model/parse.md` § 4a); ``None`` where the log states none, and a stated
    map that does not read refused."""
    from .parse.engines.molwatch_reader import read_log
    try:
        block = read_log(p).finish()["runtime_info"].get(MAP_KEY)
    except ValueError as exc:
        raise AtomIndexError(f"{p.name}: {exc}") from exc
    if block is None:
        return None
    return replace(map_of_block(block, p.name), stated_by=str(p))


__all__ = ["AtomIndexUnknown", "atom_index_map", "map_of_block", "of_reading", "parsed"]
