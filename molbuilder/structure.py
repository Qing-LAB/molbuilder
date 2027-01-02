"""Structure dataclass + readers / writers for XYZ / PDB / PySCF / ASE.

The :class:`Structure` is the lingua franca between builders (peptide,
nucleic) and consumers (file writers, downstream analysis).  Every
builder returns one of these; every output format is just a method on
it.  Adding a new format means adding one method here, not touching the
builders.

Loading a stored structure goes through ``StructureCodec().load(path)``,
which reads the pair; ``from_xyz`` / ``from_pdb`` take a document's text, so
an XYZ or PDB exported by a different tool can be fed straight in without
re-building it from scratch.

TRAVELS beside every PySCF script, in ``mb_pyscf.pyz``
(``runwrap.members``, ``engines/pyscf.md`` § 3): the script saves its
geometries through the codec (``to_xyz``) and a continuing run reads its last
one back (``from_xyz``).  So it imports only the standard library and numpy
at load; a method that reaches further (``to_wire``'s ``cell``, ASE in
``from_xyz``/``from_pdb``/``to_ase``) imports inside itself, and of those the
script calls only ``from_xyz`` -- ASE, which the PySCF env carries.

Transport-relevant attributes (see the three-stage contract in
docs/design.md):

  the held labels (FROZEN_LABEL, FROZEN_FOR_SPECTRUM_LABEL)
      Ordinary labels in ``regions``, read and written through the label
      store's doors like every label.  What they mean -- the atoms a
      calculation holds still -- is one rule, ``held_atoms(for_spectrum=...)``,
      which every emitter asks: SIESTA's ``%block Geometry.Constraints``,
      PySCF's ``$freeze``.

  regions : Dict[str, List[int]]
      Named groups of atom indices for transport-style partition
      (keys are user-facing labels like ``"L-electrode"`` /
      ``"R-electrode"`` / ``"bridge"``; values are 0-based atom
      indices).  A DICT, not a list of lists.  Labels may overlap.

``regions``, the held labels among it, is the load-bearing carrier for
the boundary-conditions axis of the three-stage contract.  Any emitter
that drops it silently (rather than warning) violates the contract.
``Structure.copy()`` / ``.translated()`` MUST carry it through (see the
methods + their tests).
"""

from __future__ import annotations

import copy as _copy
import json as _json
import re as _re

from dataclasses import dataclass, field, fields as _fields
from io import StringIO
from pathlib import Path
from typing import (Any, Dict, Iterable, List, Mapping, Optional, Sequence,
                    Tuple, Union)

import numpy as np


# --------------------------------------------------------------------- #
#  Source-resolver helper                                               #
# --------------------------------------------------------------------- #


def xyz_document(text: str) -> str:
    """An XYZ text from its first line that is not blank -- the line the
    format's own rule judges (`StructureCodec.format_of_text`), so a text
    pasted with blank lines above its atom count reads as the XYZ it was
    judged (`model/structure.md` § 2.3; the person, 2026-12-24).  The one
    place: :meth:`Structure.from_xyz` and the lone file's notice
    (`workingcopy_structure.lone_xyz_said`) read the same lines."""
    lines = text.splitlines(keepends=True)
    start = next((i for i, line in enumerate(lines) if line.strip()),
                 len(lines))
    return "".join(lines[start:])


def _require_text(source: object, fmt: str) -> str:
    """The readers take a DOCUMENT, never a path.

    `model/parse.md` § 7 states the rule these readers follow: a reader
    takes a path or it takes text, never both, and a caller holding a path
    reads the file itself.  The one door for a STORED structure is
    ``StructureCodec().load(path)`` -- which reads the pair.
    """
    not_a_path = (
        f"Structure.from_{fmt}() takes {fmt.upper()} text, not a path. "
        f"To read a file use StructureCodec().load(path), which reads a "
        f".xyz's .molstruct.json sidecar too.")
    if isinstance(source, Path):
        raise TypeError(not_a_path)
    if not isinstance(source, str):
        raise TypeError(
            f"Structure.from_{fmt}() takes {fmt.upper()} text as str, got "
            f"{type(source).__name__}")
    # A `str` PATH is the same mistake in a different type.  A document has
    # line breaks; a one-liner ending in a structure suffix is a filename.
    #
    # Judged by the SHAPE OF THE ARGUMENT, never by touching the disk, so the
    # same string means the same thing here whether or not the file happens
    # to exist.
    if "\n" not in source and source.strip().lower().endswith((".xyz", ".pdb")):
        raise TypeError(not_a_path)
    return source


# ---------------------------------------------------------------------- #
#  Per-atom annotation channels (model/structure-annotations.md)       #
# ---------------------------------------------------------------------- #

_CHANNEL_KINDS = ("tag", "flag", "value")

#: THE spelling of the reserved "held still during relaxation" label
#: (``model/structure-annotations.md`` § 2, ``web/molview.md`` § 6.6).  It is an ORDINARY label: same
#: store (``Structure.regions``), same validation, same serialisation, same
#: filtering, same panel row as ``L-electrode`` or anything a user types.  The
#: only thing that makes it reserved is that something downstream ACTS on it --
#: the SIESTA ``%block Geometry.Constraints`` emitter, the PySCF freeze list --
#: and what it means, "held still", is one rule, :meth:`Structure.held_atoms`,
#: which the emitters ask.
#:
#: One constant because the name is the whole cost of a reserved meaning.  It
#: is the name the label carries on the wire, on disk and in the browser.  A
#: second storage -- a synthesised ``frozen`` flag channel beside the label --
#: would be a SECOND spelling for one fact, and would need an alias at every
#: boundary that touches both.
FROZEN_LABEL = "frozen_atoms"

#: THE SECOND RESERVED LABEL: the atoms a vibration holds BEYOND
#: :data:`FROZEN_LABEL` (`model/structure-annotations.md` § 2,
#: `engines/vibration.md` § 2.3a) -- held by a vibration through
#: :meth:`Structure.held_atoms` ``(for_spectrum=True)``.  Here, in the
#: structure model, not in the kind table: the vibration's steps read it
#: beside the job.
FROZEN_FOR_SPECTRUM_LABEL = "frozen_for_spectrum"

#: The reserved labels that hold atoms still, each with what it does -- the
#: sentence its chip shows a person in MolView's label palette, served beside
#: every structure (`web/molview.md` § 6.6), in this order: the order the
#: palette offers them, each its warning colour by its place.  Their SPELLING
#: is what a calculation acts on, so nothing renames them
#: (`Structure.labels_apart_from`).
_HELD_LABELS = {
    FROZEN_LABEL: "these atoms are held still by every calculation",
    FROZEN_FOR_SPECTRUM_LABEL: (
        f"these atoms are held still by a vibration alone, with "
        f"{FROZEN_LABEL}; a relaxation and a transport calculation leave "
        f"them free"),
}

#: THE KINDS AN AXIS OF A STRUCTURE TAKES (`model/structure-periodicity.md`):
#: repeating, standing in vacuum, and a junction's transport axis -- and
#: what an axis off its transport direction may be, every other kind.
AXIS_KIND_PERIODIC = "periodic"
AXIS_KIND_ISOLATED = "isolated"
AXIS_KIND_TRANSPORT = "transport"
ACROSS_TRANSPORT = (AXIS_KIND_PERIODIC, AXIS_KIND_ISOLATED)
#: What an axis of a structure is.
AXIS_KINDS = (*ACROSS_TRANSPORT, AXIS_KIND_TRANSPORT)

#: THE PAIRING RULE of a periodic axis and a lattice, in the one sentence the
#: box's resolution (:meth:`Structure.resolve_cell`, said as
#: ``cell.unresolvable``) and the Cell page's door (`periodicity_gate`) say.
PERIODIC_NEEDS_A_CELL = ("a periodic axis needs an explicit cell -- a "
                         "derived bounding box is not a lattice")

#: How many decimals of an Angstrom :meth:`Structure.to_xyz` writes each
#: coordinate to -- the precision a geometry file keeps
#: (``model/structure.md`` § 2.3), and what a frame set's checks allow for
#: (``frameset``).
_XYZ_DECIMALS = 6

#: HOW FAR TWO PLACES MAY STAND APART AND STILL BE ONE, in Å -- the rule two
#: geometries are compared by, each atom and each lattice vector
#: (:func:`farthest_apart`): far below any physics, above the rounding of a
#: geometry's text -- six decimals of an Å, at most sqrt(3) * 5e-7, about
#: 8.7e-7 Å per atom (`_XYZ_DECIMALS`).
#: Asked by a recorded junction checked against its composition, by two
#: decks' engine input (`engines/transport.md` § 1.1, § 6.1), by the
#: frame-set writer -- a person's first frame taken as frame 0, a held atom
#: moved -- and its reader, a set's frames made again set against the file's
#: (`engines/vibration-frames.md` § 5), and by a displacement sweep, its
#: stages measured at one geometry (`engines/vibration.md` § 5.9).
SAME_PLACE_ANG = 1e-6


def farthest_apart(a, b) -> Tuple[int, float]:
    """``(i, d)`` of two equal-length lists of 3-vectors in Å -- atoms'
    places, or lattice vectors: the row ``i`` that stands farthest from its
    counterpart, and how far, ``d``; ``(-1, 0.0)`` for two empty lists.  The
    one measure two geometries are compared by, against
    :data:`SAME_PLACE_ANG`."""
    apart = np.linalg.norm(np.asarray(a, dtype=float).reshape(-1, 3)
                           - np.asarray(b, dtype=float).reshape(-1, 3),
                           axis=1)
    if not apart.size:
        return -1, 0.0
    i = int(np.argmax(apart))
    return i, float(apart[i])


#: THE metadata field set -- what :meth:`Structure.metadata_to_dict` writes and
#: :meth:`Structure.apply_metadata_dict` accepts, named once so the two cannot
#: enumerate different sets.  A dict carrying anything else is REFUSED rather
#: than partly applied: a key this does not know is a fact the caller believes
#: it stored, and silently dropping it is how a structure reaches a calculation
#: missing labels nobody noticed were gone.
_METADATA_FIELDS = ("regions", "cell", "engine_offset", "offset_by",
                   "axis_kind", "vacuum", "annotations", "customized",
                   "atom_order", "order_unstated")

#: THE VIEW'S FIELDS, NAMED ONCE (`model/atom-index.md` § 5.2, F4): a fact of
#: the view a structure was loaded into -- it rides to the browser and back
#: (`to_dict`, MolView's `otherMetadata`) so a Save, a Download or a hand-over
#: of that view still knows it, and **a file states it only as its atom index
#: map** (the codec's), never as a field: the sidecar and the deck leave it out
#: (:data:`FILE_FIELDS`).
_VIEW_FIELDS = ("order_unstated",)
#: What a file states of the metadata -- the sidecar's spread.
FILE_FIELDS = tuple(f for f in _METADATA_FIELDS if f not in _VIEW_FIELDS)

#: THE SPLIT A DECK MAKES, NAMED ONCE (`model/atom-index.md` § 4.3;
#: `execution/job-contracts.md` § 3.4): the box -- which the deck states as
#: where its atoms were placed, its ENGINE-OFFSET block (the resolved cell,
#: which holds the vacuum) -- and every other field a file states, which its
#: ATOM-METADATA block carries: the labels, the channels, the named values, the
#: order record.
_BOX_FIELDS = ("cell", "engine_offset", "offset_by", "axis_kind", "vacuum")
ATOM_METADATA_FIELDS = tuple(f for f in FILE_FIELDS
                             if f not in _BOX_FIELDS)


def _atom_indices(indices, n: int, said: str) -> List[int]:
    """Atoms' indices, as a label or a channel states them: each a REAL int,
    in ``[0, n)``, every index outside named at once -- the one bounds check
    (`model/atom-index.md` § 4.4).  `int(raw)` would accept "3" (a string index
    from a JSON round trip that lost its typing), truncate 3.7 to 3 without
    telling anyone, and take True as atom 1."""
    return _atom_permutation().checked_indices(
        list(indices), n, what=f"{said}: atom index")


def _label_indices(name: str, indices, n: int) -> List[int]:
    """A label's atoms as the store keeps them: read by :func:`_atom_indices`,
    then sorted and deduped for stable equality and serialisation.  THE ONE
    READER of a label's list, asked by the store's validator and its one
    writer (:meth:`Structure.set_label`)."""
    return sorted(set(_atom_indices(indices, n,
                                    f"Structure.regions[{name!r}]")))


def _unique_label(label: str, taken: "set") -> str:
    """``"benzene#"`` beside an existing one becomes ``"benzene#2"``: the
    number at the END, after molbuilder's own ``#`` provenance mark, so the
    mark stays right after the text it signs (:meth:`Structure.
    labels_apart_from`)."""
    if label not in taken:
        return label
    n = 2
    while f"{label}{n}" in taken:
        n += 1
    return f"{label}{n}"


def _label_name(name) -> str:
    """A label's NAME, checked: a non-empty string -- THE ONE CHECK, asked by
    the store's validator and its one writer."""
    if not isinstance(name, str) or not name:
        raise ValueError(f"Structure.regions: region label must be a "
                         f"non-empty string; got {name!r}")
    return name


def _held_in(regions: Mapping[str, Any], *, for_spectrum: bool) -> List[int]:
    """THE HELD-ATOMS RULE, once (`model/structure-annotations.md` § 2): the
    atoms a label store holds still for a calculation -- :data:`FROZEN_LABEL`'s,
    and with ``for_spectrum`` :data:`FROZEN_FOR_SPECTRUM_LABEL`'s too --
    ascending, an atom in both once.  Asked by :meth:`Structure.held_atoms` and
    :func:`held_atoms_in`, never by a caller."""
    names = _HELD_LABELS if for_spectrum else (FROZEN_LABEL,)
    return sorted({int(i) for name in names for i in (regions.get(name) or ())})


def labels_in(metadata: Optional[Mapping[str, Any]]) -> Dict[str, List[int]]:
    """THE LABELS A STRUCTURE'S METADATA STATES AS A DICT -- a sidecar's
    payload, a deck's ATOM-METADATA record -- each with its atoms, a copy:
    the same read as :meth:`Structure.labels`, for code that holds the record
    rather than the structure.  A dict that states no label store -- or a
    label anywhere but in it -- states none."""
    regions = (metadata or {}).get("regions")
    return ({str(name): [int(i) for i in atoms]
             for name, atoms in regions.items()}
            if isinstance(regions, Mapping) else {})


def atom_count_in(metadata: Optional[Mapping[str, Any]]) -> Optional[int]:
    """THE ATOM COUNT A STRUCTURE'S METADATA STATES AS A DICT -- a sidecar's
    payload, a deck's ATOM-METADATA record (`model/structure.md` § 0.1):
    ``None`` where it states none.  The one read of it, the module's own
    (:meth:`Structure.apply_atom_metadata`, :func:`order_record_in`, the
    codec's) and every caller's."""
    n = (metadata or {}).get("n_atoms_total")
    return None if n is None else int(n)


def order_stated_in(metadata: Optional[Mapping[str, Any]]) -> bool:
    """WHETHER A STRUCTURE'S METADATA AS A DICT STATES ITS ATOM ORDER AT ALL
    -- ``null``, the user order, counted as stated (`model/atom-index.md`
    § 4.2, I9): a record written before the rule states none, which only the
    run door asks; :func:`order_record_in` answers both ``None``."""
    return metadata is not None and "atom_order" in metadata


def order_record_in(metadata: Optional[Mapping[str, Any]]):
    """THE ORDER RECORD A STRUCTURE'S METADATA STATES AS A DICT -- a deck's
    ATOM-METADATA block, a sidecar's payload (`model/atom-index.md` § 4.2, I5;
    `model/structure.md` § 0.1): its ``atom_order`` read by the record's one
    reader (``atom_permutation.Permutation``) over the record's own atom count
    (:func:`atom_count_in`) -- ``None`` in the user order, or for no record.
    Asked by the run door and by a vibration's steps beside a job."""
    record = (metadata or {}).get("atom_order")
    if record is None:
        return None
    return _atom_permutation().Permutation.from_dict(
        record, source="atom_order", n_atoms=atom_count_in(metadata))


def held_atoms_in(metadata: Optional[Mapping[str, Any]], *,
                  for_spectrum: bool) -> List[int]:
    """THE ATOMS A CALCULATION HOLDS, OF A STRUCTURE'S METADATA AS A DICT: the
    same read as :meth:`Structure.held_atoms`, by the one rule, of the labels
    the record states (:func:`labels_in`) -- for code that holds the record
    rather than the structure (the run script's banner)."""
    return _held_in(labels_in(metadata), for_spectrum=for_spectrum)


#: THE RECORDS A RUN WRITES INTO A STRUCTURE'S ``info`` about the structure
#: it leaves (`model/structure.md` § 2.2a): its stated contract and what it
#: did to the geometry.  The one list -- the run's composer
#: (`parse.dirs.run_info`) writes these keys, a deck's filter leaves them
#: out, and the record history keeps them when they leave.
RUN_INFO_KEYS = ("calculation", "relaxation")

#: WHERE A STRUCTURE KEEPS THE RUN RECORDS IT CARRIED INTO A RUN
#: (`model/structure.md` § 2.2a): one key of ``info``, a list, oldest first,
#: of ``{record, why, left_at, value}`` -- composed by this module alone
#: (:func:`info_entering`); the person may clean it on the Metadata page.
RECORD_HISTORY = "record_history"


def _record_entry(key: str, why: str, left_at: Optional[str], value) -> dict:
    """One entry of the record history: the run record under ``key`` as it
    was, why it left, and when."""
    return {"record": key, "why": why, "left_at": left_at,
            "value": _copy.deepcopy(value)}


def _record_named(key: str, block) -> str:
    """A run record in words -- its key and the file of the run it names
    (its ``source``): *the relaxation record of
    P/optimization/CO2/01_coarse/run-0/CO2_01_coarse.out*."""
    source = block.get("source") if isinstance(block, Mapping) else None
    return f"the {key} record" + (f" of {source}" if source else "")


def info_entering(info: Optional[Mapping[str, Any]],
                  started_from: Optional[Mapping[str, Any]], entered: str,
                  left_at: Optional[str]) -> Optional[Dict[str, Any]]:
    """WHAT A RUN'S STRUCTURE HOLDS IN ``info`` (`model/structure.md`
    § 2.2a): ``info`` -- the records the run writes about itself -- with the
    record history it starts with: that of ``started_from``, the ``info`` of
    the structure the run started from, then each run record that structure
    carried, *left when it entered* ``entered`` (the run, by its place) at
    ``left_at``, the run's launch.  ``None`` when there is nothing to hold.
    Asked by the run door's view (`runs.view_of`), which names no key of it."""
    carried = started_from or {}
    history = [dict(e) for e in (carried.get(RECORD_HISTORY) or [])
               if isinstance(e, Mapping)]
    history += [_record_entry(key, f"left when it entered {entered}", left_at,
                              carried[key])
                for key in RUN_INFO_KEYS if isinstance(carried.get(key), Mapping)]
    out = dict(info or {})
    if history:
        out[RECORD_HISTORY] = history
    return out or None


def atom_metadata_has_something(payload: Optional[Mapping[str, Any]]) -> bool:
    """THE ONE PREDICATE for the ATOM-METADATA block (`job-contracts.md`
    § 3.4; `model/atom-index.md` § 4): it has something to say when any field
    it carries does -- a label, a channel, a named value, an order record
    (:data:`ATOM_METADATA_FIELDS`).  Asked of a block by its reader and the run
    door: every deck writes one since 2.32.0, and one with nothing to say reads
    as a deck that labels nothing."""
    return bool(payload) and any(payload.get(f) for f in ATOM_METADATA_FIELDS)


#: WHOSE A STATED OFFSET IS (`model/structure-periodicity.md` § 6.0): an
#: origin the person assigned on the Cell page, or the engine's own origin of
#: coordinates read back from a run.  Every calculation keeps either (§ 6.0,
#: *Every stated origin is kept*); this records only whose it is.
OFFSET_BY_PERSON, _OFFSET_BY_ENGINE = "person", "engine"
_OFFSET_BY = (OFFSET_BY_PERSON, _OFFSET_BY_ENGINE)

#: What every door that would edit a frame set answers (``model/structure.md``
#: § 2.2e).  A frame set is a data set made by scripts through the frame doors
#: -- ``with_frames``, ``take``, ``set_customized`` -- and never edited: moving
#: atoms in it, adding or removing them, would make its frames disagree.  One
#: sentence, so every door says the same thing.
_FRAME_SET_NOT_EDITED = (
    "a frame set is not edited -- take one frame with frame_at(i), or build "
    "the set again with with_frames")

#: What every door that would edit, reorder or merge a REMAPPED structure
#: answers (``model/atom-index.md`` § 4.4): a structure in an engine's order
#: carries its order record, which holds only for the atom list as it stands,
#: so it is restored to the user order first.  One sentence, so every door says
#: the same thing.
REMAPPED_NOT_EDITED = (
    "the structure is in an engine's order, which its order record states -- "
    "restore it to the user order with restored() first")


def restored_said(what: str, order) -> str:
    """What a door that restored a structure says of it
    (``model/atom-index.md`` § 4): ``what`` -- the file, the added structure --
    and the order it was in, in its words
    (``atom_permutation._SORT_KEY_WORDS``).  One sentence, so every door says
    the same thing."""
    return (f"{what} was in an engine's order ({order.words}); it is put "
            f"back in the user order")


def _atom_permutation():
    """The atom-order module, imported both ways (it travels beside a job
    with this one): its one bounds check (``checked_indices``) -- an atom
    index that is not one of the structure's atoms refused by name, never
    wrapped -- its index maps and the order record's class
    (``Permutation``; `model/atom-index.md` § 4.4)."""
    try:                                        # inside molbuilder
        from . import atom_permutation
    except ImportError:                         # beside a job, in a bundle
        import atom_permutation  # type: ignore
    return atom_permutation


def _persist():
    """The record helpers (`persist`), imported both ways: this module
    travels in the job bundles beside ``persist``."""
    try:                                    # inside molbuilder
        from . import persist
    except ImportError:                     # beside a job
        import persist  # type: ignore[no-redef]
    return persist


def _units():
    """The units table and the unit a name carries (`units`), imported both
    ways: this module travels in the job bundles beside ``units``."""
    try:                                    # inside molbuilder
        from . import units
    except ImportError:                     # beside a job
        import units  # type: ignore[no-redef]
    return units


#: The keys of one ``customized`` row (``model/structure.md`` § 2.2d).
_ROW_KEYS = ("name", "value", "unit", "note")


def _customized_row(raw: Any, where: str, *,
                    made: bool = False) -> Dict[str, Any]:
    """One row, validated and in its one form: ``name`` a non-empty string,
    ``value`` a number, text or true/false, ``unit`` and ``note`` text and
    present only when they say something (a unit's surrounding spaces no
    part of it) -- its unit in one place (`model/structure.md` § 2.2d):
    beside a name that carries the same unit (`units.unit_of_name`; the
    table's spelling or its page look, ``Å``), and beside a text or
    true/false as ``1``, the unit is not kept.  ``made`` -- a row being
    written, at a door that makes one (:func:`made_row`, and
    `Structure.with_frames`' frame rows) -- holds THE RULE: a unit beside a
    name that carries another is refused, a number whose name carries none
    states one, a text or true/false states none.  A row read from a record
    already written is read as it is."""
    if not isinstance(raw, dict):
        raise ValueError(
            f"{where}: a row is an object {{name, value, unit?, note?}}; got "
            f"{type(raw).__name__}")
    _persist().check_keys(where, raw, _ROW_KEYS, needed=())
    name = raw.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError(f"{where}: a row's name is a non-empty string; got "
                         f"{name!r}")
    value = raw.get("value")
    if isinstance(value, (bool, np.bool_)):
        value = bool(value)
    elif isinstance(value, (int, np.integer)):
        value = int(value)
    elif isinstance(value, (float, np.floating)):
        value = float(value)
        if not np.isfinite(value):
            raise ValueError(f"{where} ({name!r}): a value must be finite; "
                             f"got {value!r}")
    elif not isinstance(value, str):
        raise ValueError(
            f"{where} ({name!r}): a value is a number, text or true/false; "
            f"got {type(value).__name__}")
    out: Dict[str, Any] = {"name": name, "value": value}
    for key in ("unit", "note"):
        said = raw.get(key)
        if said is None:
            continue
        if not isinstance(said, str):
            raise ValueError(f"{where} ({name!r}): {key} is text; got "
                             f"{type(said).__name__}")
        if key == "unit":
            said = said.strip()
        if said:
            out[key] = said
    unit = out.pop("unit", None)
    units = _units()
    named = units.unit_of_name(name)
    if isinstance(value, (str, bool)):
        kind = "text" if isinstance(value, str) else "true/false"
        if made and unit not in (None, "1"):
            raise ValueError(
                f"{where} ({name!r}): a {kind} has no unit; got {unit!r} -- "
                f"leave unit blank")
        if unit not in (None, "1"):
            out["unit"] = unit
    elif named is not None:
        # THE NAME'S UNIT in the table's spelling or as a page shows it --
        # `Å` beside `bond_ang`, copied from molbuilder's own card -- is the
        # same unit, said once by the name.
        given = units.unit_spelled(unit)
        same = unit is None or given == named
        if made and not same:
            ending = units.UNIT_IN_NAME[named]
            spelled = units.UNIT_IN_NAME.get(given) if given else None
            # THE RENAME the unit given asks for: its ending in place of the
            # one read (`displacement_ang` in nm, `displacement_nm`) -- after
            # a one-letter ending, often no unit at all (`lattice_a`, the
            # lattice constant a), its ending added (`lattice_a_ang`).
            rename = (None if not spelled
                      else f"{name}_{spelled}" if len(ending) == 1
                      else f"{name[:-len(ending)]}{spelled}")
            raise ValueError(
                f"{where} ({name!r}): the name ends in _{ending}, which says "
                f"its unit is {named!r} ({units.UNITS[named]}); unit says "
                f"{unit!r} -- give the value in {named!r} and leave unit "
                f"blank, or rename the row so its name says what it is"
                + (f" ({rename})" if rename else ""))
        if not same:
            out["unit"] = unit
    elif unit is None:
        if made:
            raise ValueError(
                f"{where} ({name!r}): a number whose name carries no unit "
                f"states its unit in unit -- any spelling ('fs', 'deg'), '1' "
                f"for a count, an index, a fraction or a flag")
    else:
        out["unit"] = unit
    if "note" in out:
        out["note"] = out.pop("note")
    return out


def made_row(name: Any, value: Any, unit: Optional[str] = None,
             note: Optional[str] = None, *,
             where: str = "a named value") -> Dict[str, Any]:
    """A ROW AS A DOOR THAT MAKES ONE WRITES IT (`model/structure.md`
    § 2.2d): in its one form, its unit said in one place -- or refused by
    name, saying the fix (``ValueError``).  THE ONE RULE every maker of a
    row asks: :meth:`Structure.set_customized` -- MolView's Info page at
    *Apply* through it (`/api/structure/row`); `Structure.with_frames`'
    frame rows pass the same validator."""
    return _customized_row({"name": name, "value": value, "unit": unit,
                            "note": note}, where, made=True)


def _unique_names(rows: List[Dict[str, Any]], where: str) -> None:
    seen: set = set()
    for row in rows:
        if row["name"] in seen:
            raise ValueError(f"{where}: {row['name']!r} names two rows; a name "
                             f"is unique within one set")
        seen.add(row["name"])


def _normalise_customized(raw: Any, n_frames: int,
                         where: str = "Structure.customized"
                         ) -> Optional[Dict[str, Any]]:
    """The ``customized`` section in its one form (``model/structure.md``
    § 2.2d): ``None`` when it holds no row at all, otherwise ``{"rows": [...],
    "frames": [...]}`` with EXACTLY ``n_frames`` frame row sets -- every
    per-frame list of a structure has one entry per frame.

    ``frames`` may be left out of ``raw`` (no frame has a row); given, it
    must have one entry per frame.  Names are unique within a set, and a name
    the structure's rows hold may not also be a frame's."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"{where} is an object {{rows, frames}}; got "
                         f"{type(raw).__name__}")
    _persist().check_keys(where, raw, ("rows", "frames"), needed=())
    rows_raw = raw.get("rows")
    rows_raw = [] if rows_raw is None else rows_raw
    if not isinstance(rows_raw, list):
        raise ValueError(f"{where}.rows is a list of rows; got "
                         f"{type(rows_raw).__name__}")
    frames_raw = raw.get("frames")
    if frames_raw is None:
        frames_raw = [[] for _ in range(n_frames)]
    if not isinstance(frames_raw, list) or len(frames_raw) != n_frames:
        got = (len(frames_raw) if isinstance(frames_raw, list)
               else type(frames_raw).__name__)
        raise ValueError(
            f"{where}.frames holds {got} frame row set(s); this structure has "
            f"{n_frames} frame(s), and there is one set per frame")
    rows = [_customized_row(r, f"{where}.rows[{k}]")
            for k, r in enumerate(rows_raw)]
    _unique_names(rows, f"{where}.rows")
    frames: List[List[Dict[str, Any]]] = []
    for f, frame_raw in enumerate(frames_raw):
        if not isinstance(frame_raw, list):
            raise ValueError(f"{where}.frames[{f}] is a list of rows; got "
                             f"{type(frame_raw).__name__}")
        frame_rows = [_customized_row(r, f"{where}.frames[{f}][{k}]")
                      for k, r in enumerate(frame_raw)]
        _unique_names(frame_rows, f"{where}.frames[{f}]")
        frames.append(frame_rows)
    both = sorted({r["name"] for frame_rows in frames for r in frame_rows}
                  & {r["name"] for r in rows})
    if both:
        raise ValueError(
            f"{where}: {both!r} is both a row of the structure and a row of a "
            f"frame; a name is the structure's or the frames', never both")
    if not rows and not any(frames):
        return None
    return {"rows": rows, "frames": frames}

#: The structural keys an extended-XYZ comment line carries.  The title is the
#: free text BEFORE the first of them (:meth:`Structure.from_xyz`).
_EXTXYZ_KEY = _re.compile(r"\b(?:Lattice|Properties|pbc)\s*=")

#: The per-atom IDENTITY columns -- the canonical-dict spellings
#: (``to_dict`` / ``from_dict`` carry them at the TOP level, beside
#: ``metadata``).  Persisted by the sidecar, and only when a column is REAL
#: (see ``identity_to_dict``): an xyz-born structure's synthesized
#: placeholders stay out of the file.
#:
#: ``title`` is NOT one of these.  The geometry file owns it
#: (``model/structure.md`` § 2.2c).
IDENTITY_FIELDS = ("atom_names", "residue_ids", "residue_names",
                   "chain_ids")

#: THE KEYS OF A STRUCTURE'S DICT, as :meth:`Structure.to_dict` writes them
#: -- ``positions``, or ``frames`` in its place for a frame set -- listed for
#: the envelope's check (:meth:`Structure.from_wire`).
_DICT_KEYS = ("title", "elements", "positions", "frames", *IDENTITY_FIELDS,
             "metadata", "info")

#: WHAT A BROWSER'S ENVELOPE CARRIES BESIDE THE DICT (`web/web-api.md` § 1),
#: never read into a structure: ``source_index``, the caller's map back onto a
#: larger structure; ``document``, an outbound one's.
_WIRE_ONLY_KEYS = ("source_index", "document")

#: THE SPECIES LABELS a geometry file has no room for (``model/chemistry.md``
#: § 3; ``structure-molstruct.md`` § 1, v16): a file names each atom by its
#: label's name (:meth:`Structure.chemical_symbols`), so a label that is not
#: its name -- ``Au1`` -- rides the sidecar, only when one is real
#: (:meth:`Structure.identity_to_dict`).  Not a field: the labels ARE
#: ``elements``, and this is the column a sidecar states them in.
SPECIES_LABELS = "species_labels"

#: Every per-atom column a sidecar carries beside the metadata fields: the
#: identity fields, and the species labels.
ATOM_COLUMNS = IDENTITY_FIELDS + (SPECIES_LABELS,)

#: A species label is a name plus an optional trailing index: ``Au1`` is
#: ``Au`` + 1.  The ONLY thing read off a label -- see
#: :func:`split_species_label`.
_TRAILING_INDEX = _re.compile(r"^(.*?)(\d+)$")


def split_species_label(label: str) -> "tuple[str, Optional[int]]":
    """``"Au1"`` -> ``("Au", 1)``; ``"Au"`` -> ``("Au", None)``.

    The one rule for reading a species label (``model/chemistry.md`` § 3): a
    run of digits at the END is an index distinguishing two species of the
    same element, and everything before it is the name.  Nothing else is
    interpreted -- no case folding, no separator stripping -- so ``Au_1`` has
    the name ``Au_`` and is an error rather than a silent success.  Explicit
    beats clever here: a label is a key, and a key that needs guessing is a
    question for the user.

    HERE, beside the structure, because its files name each atom by its
    label's name (:meth:`Structure.chemical_symbols`) and this module travels
    into a PySCF run, which saves its geometries through the codec; the
    element behind a name is ``chemistry.resolve_element``'s.
    """
    raw = str(label).strip()
    m = _TRAILING_INDEX.match(raw)
    if not m:
        return raw, None
    return m.group(1), int(m.group(2))


#: The per-side gap a DERIVED box uses on an isolated axis when the user set no
#: vacuum at all (``model/structure-periodicity.md`` § 6.1).
#:
#: IT IS A DEFAULT GAP, NOT A MINIMUM BOX LENGTH.  3 Å of empty space is 3 Å
#: whether the molecule is 2 Å across or 200, so every isolated axis gets it
#: when nothing was said.  Keying it off the resulting BOX length instead is
#: wrong twice over: a large molecule then gets no gap at all, and a typed
#: 1.0 Å gets overridden.
#:
#: It keeps a cell well-formed; it is NOT a claim of physical adequacy.  A
#: converged isolated-molecule run wants far more, and the validator says so
#: (``cell.vacuum_thin``, by ``cell.VACUUM_MIN_NEUTRAL_ANG`` per side
#: neutral, ``cell.VACUUM_MIN_CHARGED_ANG`` charged).
DEFAULT_ISOLATED_VACUUM = 3.0


def frame_words(frame: int, n_frames: Optional[int] = None) -> str:
    """A frame as a person reads it -- its number, from 1, as the page's frame
    bar says it, of an index ``frame`` counted from 0: ``frame 2 of 3``
    (`model/atom-index.md` § 1, *Frames*).  THE ONE SPELLING
    of a frame in a message; a folder's ``f001`` and a script's ``frame=`` stay
    the index."""
    of = f" of {int(n_frames)}" if n_frames is not None else ""
    return f"frame {int(frame) + 1}{of}"


def atom_words(indices: Union[int, Sequence[int]],
               elements: Union[Sequence[str], Mapping[int, str]] = (), *,
               limit: Optional[int] = None) -> str:
    """Atoms as every message names them -- by their index, counted from 0
    as in code, said as one, each with its element where ``elements`` knows
    it: ``atom index 3 (Au)``; ``atom indices 3 (Au), 4 (Au) and 12 more``
    past ``limit`` (`model/atom-index.md` § 1).  ``elements`` is a structure's
    list, or ``{index: element}`` for atoms named by another order's index.
    THE ONE SPELLING of an atom on this side; only the UI's display numbers
    atoms from 1 (MolView's `toDisplay`)."""
    idx = [int(indices)] if isinstance(indices, (int, np.integer)) else [
        int(i) for i in indices]
    shown = idx if limit is None else idx[:limit]

    def one(i: int) -> str:
        el = (elements.get(i) if isinstance(elements, Mapping)
              else (elements[i] if 0 <= i < len(elements) else None))
        return f"{i} ({el})" if el else str(i)
    more = (f" and {len(idx) - len(shown)} more" if len(shown) < len(idx)
            else "")
    return (f"atom {'index' if len(idx) == 1 else 'indices'} "
            f"{', '.join(one(i) for i in shown)}{more}")


def _vacuum_from_stored(raw) -> Optional[Tuple[float, float, float]]:
    """Read a stored vacuum.  ``None`` means nobody chose one; ``[0,0,0]``
    means somebody chose no gap.  Those are different, and both are honoured.

    THERE IS NO LEGACY BRANCH, deliberately.  Reading an all-zero triple as
    UNSET would cost the ability to express a deliberate zero at all -- the
    third state this function exists to preserve.
    """
    if raw is None:
        return None
    # ITS SHAPE IS CHECKED ONCE, by the structure (`Structure.__post_init__`),
    # which runs on what this returns.
    values = tuple(float(x) for x in raw)
    return values


@dataclass
class AtomChannel:
    """One named per-atom metadata channel (``model/structure-annotations.md`` § 2).

    ``kind``:
      * ``"tag"``  / ``"flag"`` — a *subset* of atoms; ``data`` is a
        sorted ``List[int]`` of member indices.  (Both share this shape;
        ``tag`` = a named region-like set, ``flag`` = a boolean property.)
      * ``"value"`` — a per-atom scalar; ``data`` is ``Dict[int, Any]``
        mapping atom index -> value (sparse; absent atoms have no value).

    ``color`` / ``fdf`` are optional, carried as written: a presentation color
    and a word no deck reads (`structure-annotations.md` § 4b).
    """
    kind: str
    data: Any = None
    color: Optional[str] = None
    fdf: Optional[str] = None

    def __post_init__(self) -> None:
        if self.kind not in _CHANNEL_KINDS:
            raise ValueError(
                f"AtomChannel.kind must be one of {_CHANNEL_KINDS}; "
                f"got {self.kind!r}")
        if self.data is None:
            self.data = {} if self.kind == "value" else []

    def _remapped(self, old_to_new: "dict[int, int]") -> "AtomChannel":
        """Return a copy with atom indices translated through
        ``old_to_new`` (survivors only) -- for structure edits (§ 2.1)."""
        if self.kind == "value":
            data: Any = {old_to_new[i]: v for i, v in self.data.items()
                         if i in old_to_new}
        else:
            data = sorted(old_to_new[i] for i in self.data if i in old_to_new)
        return AtomChannel(self.kind, data, self.color, self.fdf)

    def _union(self, other: "AtomChannel") -> "AtomChannel":
        """Merge another channel of the SAME kind, assuming DISJOINT atom
        indices (as when concatenating structures -- § 2.1).  ``self``'s
        colour/fdf win."""
        if self.kind != other.kind:
            raise ValueError(
                f"cannot union a {self.kind!r} channel with a "
                f"{other.kind!r} channel")
        if self.kind == "value":
            data: Any = {**self.data, **other.data}
        else:
            data = sorted(set(self.data) | set(other.data))
        return AtomChannel(self.kind, data, self.color, self.fdf)

    def copy(self) -> "AtomChannel":
        data = dict(self.data) if self.kind == "value" else list(self.data)
        return AtomChannel(self.kind, data, self.color, self.fdf)

    def to_json(self) -> dict:
        """JSON-friendly form (for the .molstruct.json sidecar, § 3).
        ``value`` data keys become strings (JSON object keys)."""
        if self.kind == "value":
            data: Any = {str(k): v for k, v in self.data.items()}
        else:
            data = list(self.data)
        out = {"kind": self.kind, "data": data}
        if self.color is not None:
            out["color"] = self.color
        if self.fdf is not None:
            out["fdf"] = self.fdf
        return out

    @classmethod
    def _from_json(cls, obj: dict) -> "AtomChannel":
        """Inverse of :meth:`to_json` (value keys back to ints).  A channel
        that is not an object, or states no ``kind``, is refused as a wrong
        ``kind`` is -- a :class:`ValueError` the sidecar reader names its
        file in, never a bare ``KeyError``."""
        if not isinstance(obj, dict):
            raise ValueError(
                f"a channel is an object {{kind, data}}; got "
                f"{type(obj).__name__}")
        kind = obj.get("kind")
        raw = obj.get("data")
        if kind == "value":
            data: Any = {int(k): v for k, v in (raw or {}).items()}
        else:
            data = [int(i) for i in (raw or [])]
        return cls(kind, data, obj.get("color"), obj.get("fdf"))


def _annotations_to_json(ann: "dict[str, AtomChannel]") -> dict:
    """Serialize an annotations map for the sidecar (§ 3)."""
    return {name: ch.to_json() for name, ch in ann.items()}


def _annotations_from_json(obj: Optional[dict]) -> "dict[str, AtomChannel]":
    """Deserialize an annotations map from the sidecar (§ 3).  STRICT: each
    value must be a JSON channel dict.  ``AtomChannel`` objects live only
    in-memory on a Structure; the metadata dict that crosses the API boundary
    (metadata_to_dict / apply_metadata_dict / to_dict) is always JSON.  A
    channel that cannot be read is refused naming it."""
    out: "dict[str, AtomChannel]" = {}
    for name, v in (obj or {}).items():
        try:
            out[name] = AtomChannel._from_json(v)
        except ValueError as exc:
            raise ValueError(f"annotation channel {name!r}: {exc}") from exc
    return out


def _copy_annotations(ann: "dict[str, AtomChannel]") -> "dict[str, AtomChannel]":
    """Deep-copy an annotations map (channels carried verbatim, § 2.1)."""
    return {name: ch.copy() for name, ch in ann.items()}


def _remap_annotations(ann: "dict[str, AtomChannel]",
                      old_to_new: "dict[int, int]") -> "dict[str, AtomChannel]":
    """Remap every channel's atom indices through ``old_to_new``
    (``model/structure-annotations.md`` § 2.1).  Channels that end up empty are dropped."""
    out: "dict[str, AtomChannel]" = {}
    for name, ch in ann.items():
        remapped = ch._remapped(old_to_new)
        if remapped.data:                      # drop channels emptied by the edit
            out[name] = remapped
    return out


def _merge_annotations(base: "dict[str, AtomChannel]",
                      add: "dict[str, AtomChannel]") -> "dict[str, AtomChannel]":
    """Union two annotation maps -- channels sharing a name are merged
    (assuming DISJOINT atom indices, as when concatenating structures,
    § 2.1).  Used by ``Structure.concat``."""
    out = {name: ch.copy() for name, ch in base.items()}
    for name, ch in add.items():
        out[name] = out[name]._union(ch) if name in out else ch.copy()
    return out


def one_line(title: str) -> str:
    """A TITLE ON ONE LINE (`model/structure.md` § 2.2c; the user,
    2026-12-04: "Fold to a space, say so"): each line break -- a newline, a
    carriage return, Unicode's line and paragraph separators, any break
    ``str.splitlines`` reads -- a space, so every file a title is written to
    holds it on one line and reads it back whole."""
    return " ".join(title.splitlines())


def title_folded_said(title: Optional[str]) -> Optional[str]:
    """What a save says of a title :func:`one_line` folds -- ``None`` when
    it is one line already."""
    if not title or one_line(title) == title:
        return None
    return (f"the title's line break became a space: it is written as "
            f"{one_line(title)!r}")


def _pdb_title_records(title: str) -> List[str]:
    """The TITLE records ``title`` takes (PDB 3.3, *TITLE*): its text in
    columns 11-80, seventy characters a record.  A longer title CONTINUES on
    further records, numbered in columns 9-10, each continuation's text from
    column 12 -- broken between words, which `from_pdb` joins with one
    space, so the title reads back as it was written; never cut, and never
    past column 80 (`model/structure.md` § 2.2c); on one line first
    (:func:`one_line`)."""
    title = one_line(title)
    if len(title) <= 70:
        return [f"TITLE     {title:<70s}"]
    import textwrap
    lines = textwrap.wrap(title, width=70, subsequent_indent=" ",
                          break_on_hyphens=False)
    return ([f"TITLE     {lines[0]:<70s}"]
            + [f"TITLE   {k:>2d}{line:<70s}"
               for k, line in enumerate(lines[1:], start=2)])


#: The fields :meth:`Structure.replace` copies itself: per atom, or whole
#: stores with a copy of their own.
_PER_ATOM_FIELDS = frozenset({"elements", "positions", "atom_names",
                              "residue_ids", "residue_names", "chain_ids",
                              "title", "regions", "annotations", "frames"})


@dataclass
class Structure:
    """All-atom 3D structure of a (poly)molecule.

    The arrays are 1:1 by atom index:
        elements[i]    chemical symbol (e.g. "C", "N", "P", "Au")
        positions[i]   xyz in Angstrom
        atom_names[i]  PDB-style atom name ("CA", "N1", "OP1", ...)
        residue_ids[i] residue number this atom belongs to (1-based)
        residue_names[i]   3-letter residue name ("ALA", "DA",  "SEP", ...)
        chain_ids[i]   single-character chain id ("A" by default)

    None of the per-atom optional fields are required to write XYZ --
    they only matter for PDB (which uses them) and the various viewers
    / loaders that consume PDB.

    One attribute carries which atoms are which in a molecular junction:

        regions       atom-index lists keyed by region label
                      (e.g. ``{"L-electrode": [0..11],
                              "R-electrode": [30..41],
                              "bridge":      [12..29]}``).
                      Region membership is NOT mutually exclusive --
                      an atom may carry multiple labels at once
                      (e.g. ``"L-electrode"`` + ``"interface"``).
                      Engines that need a disjoint partition (e.g.
                      TranSIESTA 2-terminal) enforce that as a
                      separate preflight at engine-load time.
                      Empty by default; populated on the Molbuilder
                      tab (the selection panel's labels) + by builders that
                      assemble junctions with explicit electrode
                      regions.

    Some labels are RESERVED -- something downstream acts on the
    name: :data:`_HELD_LABELS`, ``frozen_atoms`` (atoms held still by every
    calculation that holds atoms) and ``frozen_for_spectrum`` (held by a
    vibration alone).  A reserved label is stored, validated, filtered,
    serialised, read and written exactly like any other, through the label
    store's doors below; the only thing it gets of its own is its meaning,
    one rule: :meth:`held_atoms`.  Every other label's meaning is its
    consumer's (a transport calculation's partition, a person's own name).
    """

    elements: List[str]
    positions: np.ndarray                  # (N, 3), Angstrom
    atom_names:    Optional[List[str]] = None
    residue_ids:   Optional[List[int]] = None
    residue_names: Optional[List[str]] = None
    chain_ids:     Optional[List[str]] = None
    title:         str = ""
    # THE label store -- every label, the reserved ones included
    # (FROZEN_LABEL, FROZEN_FOR_SPECTRUM_LABEL).  There is no second store and
    # no door of a label's own: a reserved meaning costs a NAME (its constant)
    # and one rule (`held_atoms`), and every label is read and written through
    # the store's doors (below).  Giving a reserved label its own field instead
    # buys two of everything -- two validators, two remaps on every atom-count
    # change, two keys in the saved file, two spellings on the wire -- and
    # lets the two disagree.
    regions:       Dict[str, List[int]] = field(default_factory=dict)
    # ``cell`` is the (3, 3) matrix whose ROWS are the lattice vectors in
    # Angstrom (ASE convention), or None for a non-periodic molecule.
    # Per-axis periodicity is ``axis_kind`` below; the boolean view is
    # :meth:`pbc`, computed on demand and stored nowhere.
    #
    # THE SOURCE OF TRUTH FOR THE BOX: the transport/SIESTA emitters preserve
    # it verbatim rather than fabricating an orthorhombic vacuum box from atom
    # extents, which would put the atoms and the box in different frames.
    cell:          Optional[np.ndarray]            = None
    # Per-axis periodicity KIND (``model/structure-periodicity.md``) -- THE
    # periodicity field, and the only one.  Values: "periodic" (k-sampled
    # / tileable lattice), "isolated" (vacuum box), "transport"
    # (electrode-matched, semi-infinite).  None -> "periodic" on every axis
    # when a cell is stated, "isolated" otherwise; `transport` is never
    # guessed, a builder states it.
    #
    # The boolean view is :meth:`pbc`, an accessor for the two outside
    # formats that need one.
    axis_kind:     Optional[Tuple[str, str, str]] = None
    # Isolation padding (Å) on isolated axes -- the PER-SIDE vacuum gap.
    # (k-grid is NOT here: it's a reciprocal-space SAMPLING knob, a CALCULATION
    # parameter that lives on SiestaConfig, not the geometry.
    # structure-periodicity.md.)
    vacuum:        Optional[Tuple[float, float, float]] = None
    # THE OFFSET THIS STRUCTURE STATES (Angstrom), or None -- then the rule
    # computes it (`model/structure-periodicity.md` § 6.0, *A stated
    # offset*).  Two things state one: an origin the person assigns, P, stored
    # as -P; and coordinates that came from an engine, which state 0 -- their
    # origin is the engine's, set together with them.  ``cell.to_engine``
    # applies it as it stands, and nothing derives it; the sidecar carries it
    # (``metadata_to_dict``), and ``None`` there means the rule.
    engine_offset: Optional[np.ndarray]            = None
    # WHOSE THE STATED OFFSET IS -- one of ``_OFFSET_BY``, or None: no offset
    # stated, or one whose kind nothing states, kept as the person's
    # (`model/structure-periodicity.md` § 6.0).
    offset_by:     Optional[str]                   = None
    # Extensible per-atom annotations (model/structure-annotations.md).  Holds
    # channels BEYOND the labels (regions -> tag channels, reserved ones
    # included), e.g. future per-atom value channels (charge / spin /
    # basis-override).  The unified read API is ``channels()`` /
    # ``get_channel()``, which present the labels and these together.
    annotations:   Dict[str, AtomChannel] = field(default_factory=dict)
    #: Named values the structure carries (``model/structure.md`` § 2.2d):
    #: the structure's rows, and one row set per frame -- what a frame IS
    #: (a displacement's mode, its weight in an average).  STRUCTURAL, in
    #: _METADATA_FIELDS: the sidecar carries it and an edit of it is an edit.
    #: ``None`` when it holds no row, else ``{"rows": [...], "frames":
    #: [...]}`` with one set per frame (:func:`_normalise_customized`).
    #: Written through :meth:`set_customized` and read through
    #: :meth:`customized_rows`; nothing else names a key of it.
    customized:    Optional[Dict[str, Any]] = None
    #: THE ORDER RECORD of a structure in an engine's order
    #: (``model/atom-index.md`` § 4): ``None`` in the user order, an
    #: ``atom_permutation.Permutation`` otherwise -- the key that made it and
    #: both directions, read by its one reader.  PRESENT MEANS REMAPPED, and
    #: nothing else states it.  Set by ``transport.sort.sort_by``, cleared by
    #: :meth:`restored`; it rides every derived copy that keeps the atoms in
    #: place, and an edit that adds or removes atoms refuses it.
    atom_order:    Optional[Any] = None
    #: A FIELD OF THE VIEW (:data:`_VIEW_FIELDS`; ``model/atom-index.md``
    #: § 5.2, F4): ``True`` for a structure read from a run whose deck states
    #: no order (I9) -- its atoms may be in the engine's order and nothing
    #: says.  Set by the run's view (``runs.RunView.onto``), carried to the
    #: browser and back, and stated by a file only as its map: the codec writes
    #: ``atoms_listed_by`` ``not_stated``.  Every read of a file leaves it
    #: ``False``.
    order_unstated: bool = False
    #: METADATA (model/structure.md § 2.2a) -- what the MolView Metadata
    #: pane shows -- that is NOT part of the structure: no emitter reads
    #: it, it never enters `geometry_hash`, and the read-only gate does
    #: not apply to it.  Those three are why it sits outside
    #: _METADATA_FIELDS, which is the strictly-enumerated STRUCTURAL block
    #: (hash input, gate-controlled, unknown keys refused); `info` is the
    #: open store beside it, with to_dict/from_dict as its door, and it
    #: is in the sidecar from schema 9.
    #:
    #: IT TRAVELS AND A STRIP IS EXPLICIT.  Every seam that derives one
    #: Structure from another carries it -- `_carry_nonatom`, `replace`,
    #: `copy`, `concat`, the ops, the codecs.  A rebuild that simply did
    #: not list the field is a defect: a vanished contract cannot be told
    #: apart from one that was never recorded.
    #:
    #: **IT IS A NAMESPACE OF CLUSTERS, ONE PER SUBSYSTEM.**  A top-level key is a cluster name and its value is
    #: that subsystem's own metadata; nothing else writes inside someone
    #: else's cluster.  `calculation` and `relaxation` are the ones this
    #: project ships (`RUN_INFO_KEYS`) -- the records a finished run leaves
    #: on the pair: its contract and what it did to the geometry -- with
    #: `record_history` (`RECORD_HISTORY`), the run records the structure
    #: carried into a run; any further non-structural metadata goes beside them under its
    #: own name rather than being flattened in with them.
    #:
    #: That shape is the browser's too, where `molview.data.info` offers
    #: `set(key, value)` / `remove(key)`; :meth:`set_info` and
    #: :meth:`apply_info_dict` are the Python half.
    info:          Dict[str, Any] = field(default_factory=dict)
    #: THE FRAMES of a frame set (``model/structure.md`` § 2.2e): shape
    #: ``(F, N, 3)`` when ``F > 1``, and ``positions`` IS ``frames[0]`` -- one
    #: coordinate store, never two copies.  ``None`` for one frame.  Read-only:
    #: a frame set is a data set and is never edited in place; the frame
    #: doors (:meth:`with_frames`, :meth:`take`) make a new one.
    frames:        Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.positions = np.asarray(self.positions, dtype=float).reshape(-1, 3)
        n = len(self.positions)
        if len(self.elements) != n:
            raise ValueError(
                f"elements ({len(self.elements)}) does not match positions ({n})"
            )
        if self.frames is not None:
            frames = np.asarray(self.frames, dtype=float)
            if frames.ndim != 3 or len(frames) == 0 \
                    or frames.shape[1:] != (n, 3):
                raise ValueError(
                    f"Structure.frames is (F, {n}, 3) -- every frame carries "
                    f"the structure's {n} atoms; got shape {frames.shape}")
            if not np.array_equal(frames[0], self.positions):
                raise ValueError(
                    "Structure.positions is frame 0 of Structure.frames -- "
                    "one coordinate store")
            if len(frames) == 1:
                self.frames = None
            else:
                if frames.flags.writeable:
                    frames = frames.copy()
                    frames.flags.writeable = False
                self.frames = frames
                self.positions = frames[0]
        # Default-fill optional metadata so PDB writer never has to special-case
        if self.atom_names    is None: self.atom_names    = list(self.elements)
        if self.residue_ids   is None: self.residue_ids   = [1] * n
        if self.residue_names is None: self.residue_names = ["MOL"] * n
        if self.chain_ids     is None: self.chain_ids     = ["A"] * n
        for name, arr in (
            ("atom_names",    self.atom_names),
            ("residue_ids",   self.residue_ids),
            ("residue_names", self.residue_names),
            ("chain_ids",     self.chain_ids),
        ):
            if len(arr) != n:
                raise ValueError(f"{name} has length {len(arr)}, expected {n}")

        # Normalise the periodic lattice.  A provided cell must be a
        # 3x3 of finite floats.  What a missing ``axis_kind`` defaults to is
        # decided below, off the cell's presence -- "a lattice implies
        # periodicity", isolated without one.
        if self.cell is not None:
            cell = np.asarray(self.cell, dtype=float)
            if cell.shape != (3, 3) or not np.all(np.isfinite(cell)):
                raise ValueError(
                    f"Structure.cell must be a 3x3 matrix of finite "
                    f"floats (lattice vectors as rows, Angstrom); got "
                    f"shape {cell.shape}"
                )
            # READING DOES NOT JUDGE (``model/structure-periodicity.md``
            # § 8.2).  A singular or left-handed box LOADS.  Refusing it here
            # would make a pair whose sidecar holds one impossible to open,
            # and the Cell page is the one place a box can be corrected -- so
            # the only ways out would be hand-editing the `.molstruct.json`
            # outside molbuilder, or deleting it and losing the labels with
            # it.  § 6.1a puts `cell.no_volume` at WARNING on load and error
            # only at generate, and the doors that ACT enforce that already:
            # `periodicity_gate._refuse_on_error` rejects the value you type
            # and `validation.report` refuses to emit.  Every reader that
            # inverts the cell answers `None` rather than raising
            # (`cell._fractional`).
            self.cell = cell
        # ONE PERIODICITY FIELD.  ``axis_kind`` is it, and there is nothing to
        # reconcile: a second boolean field would be redundant by construction,
        # because ``pbc`` is ``axis_kind`` with `transport` and
        # `periodic` both flattened to True, so it never holds a fact
        # ``axis_kind`` does not.
        #
        # The boolean view is :meth:`pbc`, which is an INTEROP
        # accessor and nothing more -- ASE takes booleans.  Nothing inside
        # molbuilder reads it.
        if self.axis_kind is None:
            # A stated cell means a lattice; no cell means a vacuum box.
            # `transport` is never guessed -- a builder says it.
            self.axis_kind = ((AXIS_KIND_PERIODIC,) * 3 if self.cell is not None
                              else (AXIS_KIND_ISOLATED,) * 3)
        else:
            ak = tuple(str(k) for k in self.axis_kind)
            if len(ak) != 3 or any(k not in AXIS_KINDS for k in ak):
                raise ValueError(
                    f"Structure.axis_kind must be exactly 3 of {AXIS_KINDS}; "
                    f"got {self.axis_kind!r}"
                )
            self.axis_kind = ak
        # A stated offset is kept whether or not the structure types a cell:
        # an engine's output states 0 against the cell the ENGINE used, which
        # the next deck is handed as its box.
        if self.engine_offset is not None:
            eo = np.asarray(self.engine_offset, dtype=float).reshape(3)
            if not np.all(np.isfinite(eo)):
                raise ValueError(
                    "Structure.engine_offset must be 3 finite floats (Angstrom)")
            self.engine_offset = eo
        else:
            # No offset stated, so nobody stated one: the record goes with it.
            self.offset_by = None
        if self.offset_by is not None and self.offset_by not in _OFFSET_BY:
            raise ValueError(
                f"Structure.offset_by is one of {', '.join(_OFFSET_BY)}, or "
                f"None; got {self.offset_by!r}")
        # Shape vacuum (per-side gap).  ``None`` MEANS THE STRUCTURE SAYS
        # NOTHING -- the same "unset" its siblings (cell, engine_offset,
        # axis_kind) have always had, and the state the whole regime model
        # needs in order to tell "I want no gap" from "I never said" (see
        # ``model/structure-periodicity.md`` § 6.1).  Defaulting this field to
        # (0, 0, 0) collapses the two states into one value, and no rule can
        # then branch on the difference.
        if self.vacuum is not None:
            self.vacuum = tuple(float(v) for v in self.vacuum)
            if len(self.vacuum) != 3:
                raise ValueError("Structure.vacuum must have exactly 3 entries")

        # Validate the labels and the extra channels.
        self._validate_regions(n)
        self._validate_annotations(n)
        # The named values, one row set per frame.
        self.customized = _normalise_customized(self.customized, self.n_frames)
        # The order record, read by its one reader: two lists that undo each
        # other over these atoms, a named key, never the identity (I2).  Its
        # refusal is a ValueError, as every field's here is.  A record CARRIED
        # from a structure whose atoms were then added or removed is that
        # edit, refused in its one sentence.
        if self.atom_order is not None:
            Permutation = _atom_permutation().Permutation
            if (isinstance(self.atom_order, Permutation)
                    and self.atom_order.n_atoms != n):
                raise ValueError(REMAPPED_NOT_EDITED)
            self.atom_order = Permutation.from_dict(self.atom_order,
                                                    n_atoms=n)
        if not isinstance(self.order_unstated, bool):
            raise ValueError(f"order_unstated is true or false; got "
                             f"{self.order_unstated!r}")
        if self.order_unstated and self.atom_order is not None:
            raise ValueError("a structure carrying its order record states "
                             "its order: order_unstated cannot be true")

    def pbc(self) -> Tuple[bool, bool, bool]:
        """Per-axis periodicity as BOOLEANS — an interop accessor, not state.

        ``periodic`` and ``transport`` are both True; ``isolated`` is False.

        **Nothing inside molbuilder should call this.**  The mapping is onto,
        not one-to-one, so the answer cannot tell a device axis from a bulk
        one — ask :attr:`axis_kind`, which says which it is.  Reading the
        boolean instead is a measured defect, not a hypothetical:
        ``transiesta._lattice_block`` labelled every **transport** axis
        ``periodic`` in the deck it wrote, and its "the transport axis is not
        periodic" warning could never fire, both because a boolean cannot
        express the distinction it was branching on.

        It exists for the one format outside this project that requires the
        boolean form and has no richer one: ASE — ``Atoms(pbc=…)``
        (:meth:`to_ase`).

        Not a stored field: ``axis_kind`` contains this and more, so storing
        the boolean view as well would be two spellings of one fact.
        """
        return tuple(k != AXIS_KIND_ISOLATED for k in self.axis_kind)

    def resolve_cell(self) -> Optional[np.ndarray]:
        """The 3x3 lattice for this structure (structure-periodicity.md § 3).

        An explicit ``self.cell`` (imported / captured at construction / user
        override) wins verbatim.  Otherwise derive per ``axis_kind``:

          * ``isolated``  -> bbox + 2*vacuum (a box; vacuum >= 0)
          * ``transport`` -> bbox (matched device length; vacuum ignored)
          * ``periodic``  -> ERROR -- a periodic axis needs a commensurate
            lattice from construction/import, never a bounding box.

        ``vacuum[i]`` is the **per-side gap** (Angstrom): the box gets ``vacuum``
        of empty space on EACH face of an isolated axis, so the cell length is
        ``bbox[i] + 2*vacuum[i]`` and the molecule sits centred with ``vacuum`` of
        clearance on both sides.  This is the box the
        SIESTA deck states, so the displayed cell is the one the calculation uses.  Where the box sits
        is the engine offset's (``cell.engine_offset``, § 6.0).

        Assumes a block-orthogonal cell (per-axis diagonal); a general triclinic
        cell must arrive explicit.  Returns None for an empty structure.
        """
        if self.cell is not None:
            return self.cell
        if len(self.positions) == 0:
            return None
        extent = self.positions.max(axis=0) - self.positions.min(axis=0)
        out = np.zeros((3, 3), dtype=float)
        for i, kind in enumerate(self.axis_kind):
            if kind == AXIS_KIND_PERIODIC:
                raise ValueError(
                    f"axis {'abc'[i]} is periodic and no cell is stated: "
                    f"{PERIODIC_NEEDS_A_CELL}.")
            # vacuum is the PER-SIDE gap -> 2*vacuum total padding, which is
            # also the distance between the molecule and its periodic image.
            # The EFFECTIVE vacuum supplies the § 6.1 default where the user
            # set nothing, so a flat or linear molecule can never produce a
            # zero-thickness box.
            pad = (2.0 * self.effective_vacuum()[i]
                   if kind == AXIS_KIND_ISOLATED else 0.0)
            out[i, i] = float(extent[i]) + pad
        return out

    def effective_vacuum(self) -> Tuple[float, float, float]:
        """The per-side vacuum the DERIVED box actually uses (§ 6.1).

        TWO STATES, AND ONLY TWO.

          * **The user set a vacuum** → it is used, verbatim, on every axis.
            However small.  They dictate what they want; a thin gap is warned
            about (``cell.vacuum_thin``) and never overridden.
          * **The user set nothing** → each ISOLATED axis gets
            ``DEFAULT_ISOLATED_VACUUM`` per side.  It is a default GAP, not a
            floor on the box length: 3 Å of empty space is 3 Å whether the
            molecule is 2 Å across or 200 Å, so a large molecule gets it too.

        Vacuum is meaningless on a periodic axis (the lattice sets the length)
        and on a transport axis (the device length is matched), so neither gets
        a default.

        The default is a STARTING gap, not a claim of physical adequacy: it
        keeps a derived cell three-dimensional even for a FLAT molecule (water,
        benzene — zero extent along one axis), while a converged
        isolated-molecule calculation wants far more.  The SIESTA validator
        still asks for ``cell.VACUUM_MIN_NEUTRAL_ANG`` per side, and
        ``cell.VACUUM_MIN_CHARGED_ANG`` charged (``cell.vacuum_thin``),
        and says so about the default too.

        This is a RESOLVED value, never written back: ``self.vacuum`` keeps
        exactly what the user typed, or ``None`` when they typed nothing
        (§ 6.1 clause 1).  The gate announces the default on every hand-over
        (``cell.check`` → ``cell.vacuum_defaulted``) so the box is never
        silently different from the number on screen.

        IT IS NOT A FLOOR ON THE BOX.  A rule of the form ``extent + 2·vacuum
        < 3`` asks about the box rather than about what the user wanted: it
        raises a typed 1.0 Å to 3.0 — overriding a stated value — and it
        leaves a large molecule with NO gap at all, because its box is already
        over 3 Å.  Both are the same confusion: a minimum box length is not a
        vacuum."""
        if self.vacuum is not None:
            return tuple(float(v) for v in self.vacuum)
        vac = [(DEFAULT_ISOLATED_VACUUM if k == AXIS_KIND_ISOLATED else 0.0)
               for k in self.axis_kind]
        return (vac[0], vac[1], vac[2])

    def defaulted_vacuum_axes(self) -> List[int]:
        """Axes whose gap is the DEFAULT, because the user set no vacuum.

        The gate turns a non-empty list into a user notice: a number nobody
        chose is about to size the box a calculation runs in, and that must
        never be a surprise.

        Empty whenever a vacuum IS set — whatever was typed is what is used, on
        every axis — and empty for periodic / transport axes, which get no
        default because vacuum does not apply to them.

        Nothing is raised here: there is no stored value to raise, only an
        absent one to fill in."""
        if self.vacuum is not None:
            return []
        eff = self.effective_vacuum()
        return [i for i in range(3) if eff[i] > 0.0]

    # ------------------------------------------------------------------ #
    #  Sidecar-metadata contract -- the ONE get/set                       #
    #  (`model/structure.md` § 2.2)                                     #
    # ------------------------------------------------------------------ #
    # The persisted ``.molstruct.json`` sidecar IS the serialization of this
    # dataclass's metadata.  These TWO methods are the SINGLE place the
    # metadata field set is enumerated: ``metadata_to_dict`` (struct -> dict)
    # and ``apply_metadata_dict`` (dict -> struct).  The sidecar read + write
    # modules and the workspace codec ALL route through them, so the write and
    # read paths physically cannot drift a field.  Add a metadata field = add
    # it to the dataclass + these two methods, and nowhere else.
    #
    # SCOPE = the dataclass's OWN metadata (periodicity + selection tags +
    # annotations).  The JSON envelope (schema_version / n_atoms_total /
    # geometry_hash / created_by / created_at) belongs to the sidecar layer;
    # it sits AROUND this contract, not inside it.

    def metadata_to_dict(self, *, view: bool = True) -> dict:
        """Serialize this structure's metadata to a JSON-friendly dict (the
        sidecar field set).  The fields are already validated by
        ``__post_init__``; this is a pure conversion to JSON types.  Without
        ``view``, the view's fields are left out (:data:`_VIEW_FIELDS`) -- what
        a file that embeds a structure states of it."""
        out = {
            # Every label, reserved ones included -- ONE key, because there is
            # one store.
            "regions":      {k: list(v)
                             for k, v in (self.regions or {}).items()},
            "cell":         self.cell.tolist() if self.cell is not None else None,
            # The STATED offset (§ 6.0), None meaning the rule's.  Never
            # `cell_origin`: that key is retired and no writer emits it again.
            "engine_offset": (self.engine_offset.tolist()
                              if self.engine_offset is not None else None),
            # ...and whose it is -- written only beside an offset.
            "offset_by":    (self.offset_by
                             if self.engine_offset is not None else None),
            "axis_kind":    list(self.axis_kind),
            "vacuum":       ([float(x) for x in self.vacuum]
                             if self.vacuum is not None else None),
            "annotations":  _annotations_to_json(self.annotations),
            # None when no row, else every row and one set per frame (§ 2.2d).
            "customized":   _copy.deepcopy(self.customized),
            # None in the user order, else the order record
            # (`model/atom-index.md` § 4).
            "atom_order":   (self.atom_order.to_dict()
                             if self.atom_order is not None else None),
            # The view's: read from a run whose deck states no order (I9) --
            # a file states it only as its map (:data:`_VIEW_FIELDS`).
            "order_unstated": bool(self.order_unstated),
        }
        return out if view else {k: v for k, v in out.items()
                                 if k not in _VIEW_FIELDS}

    def chemical_symbols(self) -> List[str]:
        """Each atom as a geometry file names it: its species label's name,
        the index split off (:func:`split_species_label`) -- ``Au1`` is
        ``Au`` -- verbatim, never resolved or folded (``model/chemistry.md``
        § 3).  A file has one column for an atom's species and every reader
        takes it as an element symbol, so the writers write this
        (:meth:`to_xyz`, :meth:`to_pdb`, :meth:`to_ase`) and the labels ride
        the sidecar (:data:`SPECIES_LABELS`)."""
        return [split_species_label(el)[0] for el in self.elements]

    def labelled_species(self) -> List[str]:
        """The species labels that are not their element's name (``Au1``),
        sorted -- what a geometry file alone cannot hold, so the pair's
        sidecar carries them and a text written alone says so; ``[]`` when
        every atom is named by its element."""
        return sorted(set(self.elements) - set(self.chemical_symbols()))

    def identity_to_dict(self) -> dict:
        """The identity columns that are REAL -- {} when everything is the
        placeholder ``__post_init__`` synthesizes (names = elements, resid 1,
        residue ``MOL``, chain ``A``, empty title) and every species label is
        the name its file writes (:meth:`chemical_symbols`).  The default
        test lives HERE, beside the synthesis it mirrors, so the two cannot
        drift: a writer that persisted the placeholders would make every
        xyz-born sidecar claim an identity nobody stated.  Column-granular --
        a format that names residues but not chains persists exactly what it
        said."""
        n = len(self.elements)
        out: dict = {}
        # THE SPECIES LABELS the geometry file cannot hold (`Au1`, written
        # `Au`): every atom's, when one is not its name.
        if self.labelled_species():
            out[SPECIES_LABELS] = list(self.elements)
        # NO ``title`` HERE.  It belongs to the geometry file -- it IS the
        # `.xyz` comment line and the PDB TITLE record
        # (``model/structure.md`` § 2.2c).  Persisting it here gives one fact
        # two homes with no authority between them: a hand-edited comment line
        # is then silently overridden by this copy.
        if self.atom_names is not None \
                and list(self.atom_names) != list(self.elements):
            out["atom_names"] = list(self.atom_names)
        if self.residue_ids is not None \
                and list(self.residue_ids) != [1] * n:
            out["residue_ids"] = [int(v) for v in self.residue_ids]
        if self.residue_names is not None \
                and list(self.residue_names) != ["MOL"] * n:
            out["residue_names"] = list(self.residue_names)
        if self.chain_ids is not None \
                and list(self.chain_ids) != ["A"] * n:
            out["chain_ids"] = list(self.chain_ids)
        return out

    def apply_metadata_dict(self, data: Optional[dict]) -> None:
        """Apply a sidecar metadata dict onto this structure IN PLACE, then
        re-run the dataclass's own reconciliation + validation
        (``__post_init__``) so there is ONE validator.

        Full-REPLACE semantics: an absent key resets that field to its default
        (absent cell -> non-periodic; absent regions -> none).  Raises
        ``ValueError`` on any invalid field (bad cell, out-of-range index,
        ...), sourced from the same invariants a freshly constructed
        Structure enforces.

        **An unknown key is REFUSED.**  An unknown key is a fact the person
        believes they stored and this build cannot honour, so saying nothing
        would be a silent loss -- it is named and refused.  A key an older
        file holds that no file holds now is its file's family's, taken out
        and said before this applies it (`sidecars.molstruct.FAMILY`,
        `job-contracts.md` § 6.1b); a deck's block carries today's fields
        alone (:meth:`apply_atom_metadata`)."""
        data = data or {}
        said = _persist().unknown_keys(
            list(data),
            _METADATA_FIELDS,
            note=(".  A key this does not know is a fact you believe you "
                  "stored -- it is refused rather than dropped.  (The "
                  "reserved `frozen_atoms` label lives in `regions` with "
                  "every other label.)"))
        if said:
            raise ValueError(f"Structure.apply_metadata_dict: {said}")
        self.regions      = dict(data.get("regions") or {})
        self.cell         = (np.asarray(data["cell"], dtype=float)
                             if data.get("cell") is not None else None)
        self.engine_offset = (np.asarray(data["engine_offset"], dtype=float)
                              if data.get("engine_offset") is not None
                              else None)
        self.offset_by    = (str(data["offset_by"])
                             if data.get("offset_by") is not None
                             and self.engine_offset is not None else None)
        self.axis_kind    = (tuple(str(k) for k in data["axis_kind"])
                             if data.get("axis_kind") is not None else None)
        self.vacuum       = _vacuum_from_stored(data.get("vacuum"))
        self.annotations  = _annotations_from_json(data.get("annotations"))
        self.customized   = data.get("customized")
        self.atom_order   = data.get("atom_order")
        self.order_unstated = data.get("order_unstated", False)
        # Re-run the dataclass invariants ONCE: cell 3x3 of finite floats, the
        # ``axis_kind`` default and value check (nothing to reconcile: there
        # is one periodicity field), a stated offset of three finite
        # floats, region/frozen/annotation indices in range, and one
        # ``customized`` row set per frame this structure holds.
        self.__post_init__()

    def apply_atom_metadata(self, payload: Mapping[str, Any]) -> bool:
        """THE reader of a deck's ATOM-METADATA payload (`job-contracts.md`
        § 3.4; ``script_emit.emit_atom_metadata`` writes it): every metadata
        field but the box (:data:`ATOM_METADATA_FIELDS`), the order record
        among them, applied in place.  Returns ``False`` when the block
        carries nothing.  A caller holding a whole deck extracts first
        (``deck_record.extract_atom_metadata``) and hands the payload here;
        the run door and the SIESTA vibration's steps both do.

        ONE guard, and it is not about versions: a block whose
        ``n_atoms_total`` disagrees with this structure raises
        ``structure_pair.MolstructPairingError`` -- labels are indexed
        by atom position, so a block written for another structure would
        label the wrong atoms and say nothing.  The same error type as the
        sidecar's identical guard: one name for one condition.

        The block is a PARTIAL: it carries no box, and :meth:`apply_metadata_dict`
        is a full replace, so the block is completed from what this
        structure already holds and the whole goes through the one door.  A
        deck is one frame, and an engine may write several from it: the
        deck's named values are then the structure's rows and the first
        frame's, the steps after it carrying none."""
        try:                                        # inside molbuilder
            from .structure_pair import MolstructPairingError
        except ImportError:                         # beside a job, in a bundle
            from structure_pair import MolstructPairingError
        stated = atom_count_in(payload)
        if stated is not None and self.n_atoms and stated != self.n_atoms:
            raise MolstructPairingError(
                f"these atom labels were written for a structure of {stated} "
                f"atoms and this one has {self.n_atoms}.  Region and "
                f"frozen-atom indices are positions in the atom list, so "
                f"applying them here would label the wrong atoms; re-export "
                f"the labels from the structure they belong to.")
        if not atom_metadata_has_something(payload):
            return False
        carried = {f: payload[f] for f in ATOM_METADATA_FIELDS if f in payload}
        block = dict(self.metadata_to_dict())
        block.update(carried)
        custom, n_frames = block.get("customized"), self.n_frames
        if custom and n_frames > 1 and len(custom.get("frames") or []) == 1:
            block["customized"] = {
                "rows": custom.get("rows") or [],
                "frames": [custom["frames"][0]]
                          + [[] for _ in range(n_frames - 1)]}
        self.apply_metadata_dict(block)
        return True

    # ------------------------------------------------------------------ #
    #  Whole-structure codec -- the ONE (de)serialiser (model/            #
    #  structure.md § 2.1).  ``to_dict``/``from_dict`` carry coordinates  #
    #  + per-atom columns + the full metadata block (delegated to         #
    #  ``metadata_to_dict``/``apply_metadata_dict``) as a single          #
    #  round-trippable dict: ``Structure.from_dict(s.to_dict())`` == s.   #
    #  Outside this class NOBODY assembles or picks apart a structure     #
    #  dict, so no hand-rolled repack can drop a field.  Add a field =    #
    #  add it here + the two metadata methods, nowhere else.              #
    # ------------------------------------------------------------------ #

    def to_dict(self, *, view: bool = True) -> dict:
        """The ONE canonical serialiser: everything needed to reconstruct this
        Structure -- coordinates, per-atom identity columns, AND the full
        metadata field set (nested under ``metadata`` via
        :meth:`metadata_to_dict`).  Loss-free + filesystem-free; the round-trip
        unit the persistence + sidecar + CLI layers store.  Inverse:
        :meth:`from_dict`.  Without ``view``, the view's fields are left out
        -- a result file's embedded structure (`model/atom-index.md` § 5.2,
        F4: a file states the view's mark only as its map).

        A frame set carries ``frames`` IN PLACE OF ``positions`` -- one key or
        the other, never both, because ``positions`` is frame 0
        (``model/structure.md`` § 2.1, § 2.2e)."""
        coordinates = ({"frames": self.frames.tolist()} if self.n_frames > 1
                       else {"positions": self.positions.tolist()})
        return {
            "title":         self.title or "",
            "elements":      list(self.elements),
            **coordinates,
            "atom_names":    list(self.atom_names)    if self.atom_names    else [],
            "residue_ids":   list(self.residue_ids)   if self.residue_ids   else [],
            "residue_names": list(self.residue_names) if self.residue_names else [],
            "chain_ids":     list(self.chain_ids)     if self.chain_ids     else [],
            "metadata":      self.metadata_to_dict(view=view),
            "info":          dict(self.info),
        }

    @classmethod
    def from_wire(cls, envelope: Any) -> "Structure":
        """A STRUCTURE AS A BROWSER SENDS IT -- the envelope ``molview``'s
        ``structureForServer`` writes: the dict :meth:`to_dict` writes, beside
        :data:`_WIRE_ONLY_KEYS` (`web/web-api.md` § 1; `model/structure.md`
        § 0.1).  Its keys and its coordinates checked here -- a key it does not
        know refused rather than dropped (a fact the sender believes it sent),
        ``elements`` required (an empty list a structure with no atoms),
        ``positions`` or a frame set's ``frames`` -- then :meth:`from_dict`.
        The web's one door asks it."""
        if not isinstance(envelope, dict):
            raise ValueError("'structure' must be an object")
        said = _persist().unknown_keys(
            envelope, frozenset(_DICT_KEYS + _WIRE_ONLY_KEYS),
            note=".  Metadata belongs under 'metadata'")
        if said:
            raise ValueError(f"structure: {said}.")
        # AN EMPTY STRUCTURE IS A STRUCTURE: the slab op places from ABSOLUTE
        # coordinates, so it needs no atoms to build onto.  `elements` MISSING
        # is a malformed envelope, and telling it apart from a deliberately
        # empty one is the whole distinction.
        if envelope.get("elements") is None:
            raise ValueError(
                "structure.elements is required (may be an empty list)")
        if not isinstance(envelope["elements"], list):
            raise ValueError("structure.elements must be a list")
        if envelope.get("frames") is not None:
            if not isinstance(envelope["frames"], list):
                raise ValueError(
                    "structure.frames must be a list of frames, each a list "
                    "of [x, y, z]")
        elif not isinstance(envelope.get("positions"), list):
            raise ValueError(
                "structure.positions must be a list of [x, y, z]")
        return cls.from_dict(envelope)

    @classmethod
    def from_dict(cls, data: dict) -> "Structure":
        """The ONE canonical deserialiser -- inverse of :meth:`to_dict`.
        Constructs a Structure from the canonical dict, then applies +
        validates the metadata through the SAME single authority
        (:meth:`apply_metadata_dict` -> ``__post_init__``) a freshly built
        Structure runs.  Outside this class NOBODY picks coordinate / metadata
        keys out of a structure dict."""
        if data is None:
            raise ValueError("Structure.from_dict: data is None")
        has_frames = data.get("frames") is not None
        if has_frames and data.get("positions") is not None:
            raise ValueError(
                "Structure.from_dict: the dict carries both 'positions' and "
                "'frames'; a frame set states 'frames' alone, its frame 0 "
                "being the positions")
        frames = (np.asarray(data["frames"], dtype=float) if has_frames
                  else None)
        if frames is not None and (frames.ndim != 3 or len(frames) == 0):
            raise ValueError(
                f"Structure.from_dict: 'frames' is a list of frames, each a "
                f"list of [x, y, z]; got shape {frames.shape}")
        s = cls(
            elements=list(data["elements"]),
            positions=(frames[0] if frames is not None
                       else np.asarray(data["positions"], dtype=float)),
            frames=frames,
            atom_names=list(data.get("atom_names")    or []) or None,
            residue_ids=list(data.get("residue_ids")   or []) or None,
            residue_names=list(data.get("residue_names") or []) or None,
            chain_ids=list(data.get("chain_ids")     or []) or None,
            title=data.get("title", "") or "",
        )
        # Full-replace + revalidate the metadata block through the ONE codec.
        s.apply_metadata_dict(data.get("metadata"))
        # THROUGH THE SAME DOOR AS EVERY OTHER WRITER: the browser reaches
        # this one -- `_shared.struct_from_body` builds every edited structure
        # through here -- so `info: {"": ...}` posted to any modify route is
        # refused here.  One door, one set of rules, whichever direction the
        # store arrives from.
        if data.get("info") is not None:
            s.apply_info_dict(data.get("info"))
        return s

    def to_wire(self) -> dict:
        """WHAT THE SERVER WORKS OUT ABOUT THIS STRUCTURE that its own dict
        (:meth:`to_dict`) does not carry -- sent beside it in every answer
        that carries a structure (``web/web-api.md`` § 1), so the structure
        crosses once and the derived facts once.  Read-only, never sent
        back, never round-tripped by :meth:`from_dict`:

        * ``resolved_box`` -- the box as it will be used, through the one
          resolver and the one placement rule (``model/structure.md``
          § 2.1, ``structure-periodicity.md`` § 6.0): ``resolved_cell``,
          the cell with the defaults filled in; ``box_corner``, where it is
          drawn; ``resolved_vacuum``, the vacuum each axis gets;
          ``outside``, the box's own findings that atoms lie outside the cell
          or past a face, ``[]`` when every atom is inside
          (``cell.outside_said``) -- a fact of this structure, current with
          it, where a notice is one exchange's.  The raw values a person set
          are the dict's ``metadata``.
        * ``atom_order_said`` -- the order the atoms are in, in words
          (``model/atom-index.md`` § 4; ``web/results.md`` § 4): *in the
          engine's order (held atoms first)* for a structure carrying an order
          record, none in the user order.  The record itself rides the dict's
          ``metadata``.
        * ``box_fields`` -- the keys of the dict's ``metadata`` that make
          its box (:data:`_BOX_FIELDS`), so a browser composing the box and
          writing it back names none of them (``web/molview.md`` § 6.2)."""
        # The ONE resolver (structure-periodicity.md §§ 4, 6), run once, here.
        # A periodic axis without a lattice raises -> no resolved box (None).
        try:
            _rc = self.resolve_cell()
            resolved_cell = _rc.tolist() if _rc is not None else None
        except Exception:  # noqa: BLE001
            resolved_cell = None
        # WHERE THE BOX IS DRAWN: at -engine_offset of these coordinates
        # (`model/structure-periodicity.md` § 6.0) -- the offset the structure
        # states, or the rule's.  Worked out here and never in the browser,
        # which draws the coordinates it holds and moves no atom.
        # A STATED offset is the corner whatever the atoms: an origin the
        # person assigned stays theirs with every atom deleted, and sending no
        # corner would show it as Automatic -- and clear it on the next Apply.
        box_corner = None
        if self.engine_offset is not None:
            box_corner = (-np.asarray(self.engine_offset, dtype=float)).tolist()
        elif resolved_cell is not None and self.n_atoms:
            try:
                from .cell import engine_offset as _engine_offset
                box_corner = (-_engine_offset(self)).tolist()
            except Exception:  # noqa: BLE001
                box_corner = None
        try:
            from .cell import outside_said
            outside = [i.to_json() for i in outside_said(self)]
        except Exception:  # noqa: BLE001
            outside = []
        return {
            "resolved_box": {
                "resolved_cell":   resolved_cell,
                "box_corner":      box_corner,
                "resolved_vacuum": [float(x) for x in self.effective_vacuum()],
                "outside":         outside,
            },
            "atom_order_said": (self.atom_order.said
                                if self.atom_order is not None else None),
            "box_fields": list(_BOX_FIELDS),
        }

    def _validate_regions(self, n: int) -> None:
        """Per-atom index in [0, n); region names are non-empty
        strings.  Indices within each region are sorted + deduped
        in place for stable equality + serialisation.

        Region MEMBERSHIP is NOT mutually exclusive: an atom may
        appear in multiple regions (e.g. ``"L-electrode"`` +
        ``"interface"``).  This is freeform user labelling.

        Engines that need disjoint regions for physics reasons
        (e.g. TranSIESTA 2-terminal: L-electrode / R-electrode /
        bridge must partition the device atoms) enforce that as a
        separate preflight check at engine-load time -- the data
        model itself doesn't constrain it.
        """
        if not isinstance(self.regions, dict):
            raise ValueError(
                f"Structure.regions must be a dict of label -> atom indices; "
                f"got {type(self.regions).__name__}")
        if not self.regions:
            return
        normalised: Dict[str, List[int]] = {}
        for region_name, idxs in self.regions.items():
            _label_name(region_name)
            # A LIST of indices, checked to its depth.  A str is iterable and a
            # dict iterates its keys, so both would "work" here and produce
            # nonsense -- `{"x": "012"}` would become atoms 0, 1, 2.
            if not isinstance(idxs, (list, tuple)):
                raise ValueError(
                    f"Structure.regions[{region_name!r}] must be a list of "
                    f"atom indices; got {type(idxs).__name__}")
            normalised[region_name] = _label_indices(region_name, idxs, n)
        self.regions = normalised

    def _validate_annotations(self, n: int, channels=None) -> None:
        """Extra channels -- the structure's own, or ``channels`` about to
        join them: names must not collide with a label; atom indices must be in
        [0, n).  Normalises tag/flag data to sorted-unique in place."""
        for name, ch in (self.annotations if channels is None
                         else channels).items():
            if name in self.regions:
                raise ValueError(
                    f"Structure.annotations[{name!r}]: {name!r} is already a "
                    f"label; write it with set_label.")
            if not isinstance(ch, AtomChannel):
                raise ValueError(
                    f"Structure.annotations[{name!r}] must be an "
                    f"AtomChannel; got {type(ch).__name__}")
            said = f"Structure.annotations[{name!r}]"
            if ch.kind == "value":
                ch.data = dict(zip(_atom_indices(ch.data, n, said),
                                   ch.data.values()))
            else:
                ch.data = sorted(set(_atom_indices(ch.data, n, said)))

    # ------------------------------------------------------------------ #
    #  Unified annotation channels (model/structure-annotations.md § 2)  #
    # ------------------------------------------------------------------ #

    def channels(self) -> Dict[str, AtomChannel]:
        """The unified per-atom channel registry: every label as a ``tag``
        channel -- reserved ones included, on identical footing -- plus every
        extensible channel in ``self.annotations``.  The one place to read ALL
        per-atom metadata uniformly."""
        out: Dict[str, AtomChannel] = {}
        for label, idxs in self.regions.items():
            out[label] = AtomChannel("tag", list(idxs))
        for name, ch in self.annotations.items():
            out[name] = ch
        return out

    def get_channel(self, name: str) -> Optional[AtomChannel]:
        """One channel by name (built-in or extensible), or ``None``."""
        return self.channels().get(name)

    def set_channel(self, name: str, channel: AtomChannel) -> None:
        """Set an EXTENSIBLE channel (stored in ``annotations``).  A name that
        is already a label belongs to the label store -- write it with
        :meth:`set_label`.
        Validated -- by the one validator, which also refuses a name a label
        has -- against the current atom count before it is set, so a refused
        channel leaves the one it would have replaced."""
        self._validate_annotations(len(self.positions), {name: channel})
        self.annotations[name] = channel

    def replace(self, **changes) -> "Structure":
        """THE door for deriving a modified copy — use instead of
        ``dataclasses.replace``.  A caller who states ``regions`` states the
        WHOLE label store.

        **``dataclasses.replace`` NEVER routes here, on any version.**
        `dataclasses.replace` ends `return obj.__class__(**changes)` and the
        word ``__replace__`` does not appear in the function at all.  What
        3.13 added is `copy.replace`, a DIFFERENT helper, and that one does
        dispatch through the hook -- which is the only reason the alias below
        is worth keeping.  So `dataclasses.replace(struct, ...)` carries the
        aliasing below on every interpreter, and this method is the only
        correct door, with no upgrade that changes it.

        IT IS ``copy()`` PLUS THE CHANGES, and that is the second reason to
        use it.  ``dataclasses.replace`` re-passes the mutable fields BY
        REFERENCE: the derived structure shared ``positions``, ``cell`` and
        the ``info`` dict with its source, so writing to one wrote to the
        other — measured, including through ``info.calculation`` -- and
        enumerating fields to copy them is how fields come to be forgotten
        (§ 2.2a).  Deriving through here copies, so a caller states
        only what CHANGES and nothing it did not name can alias or vanish.

        ON A FRAME SET the coordinates and the atoms change only together with
        the frames (``model/structure.md`` § 2.2e): ``positions`` or
        ``elements`` without ``frames`` is refused, :data:`_FRAME_SET_NOT_EDITED`.
        The frame doors -- :meth:`frame_at`, :meth:`with_frames`, :meth:`take`
        -- pass ``frames``, and ``positions`` follows them as their frame 0.
        """
        if self.n_frames > 1 and "frames" not in changes \
                and ("positions" in changes or "elements" in changes):
            raise ValueError(_FRAME_SET_NOT_EDITED)
        kw = {
            "elements":      list(self.elements),
            "positions":     self.positions.copy(),
            "atom_names":    list(self.atom_names),
            "residue_ids":   list(self.residue_ids),
            "residue_names": list(self.residue_names),
            "chain_ids":     list(self.chain_ids),
            "title":         self.title,
            "regions":       {k: list(v) for k, v in self.regions.items()},
            "annotations":   _copy_annotations(self.annotations),
            # Read-only, so shared rather than copied: nothing writes into it.
            "frames":        self.frames,
            **self._nonatom(),
        }
        if changes.get("frames") is not None and "positions" not in changes:
            kw["positions"] = np.asarray(changes["frames"], dtype=float)[0]
        kw.update(changes)
        return type(self)(**kw)

    #: `copy.replace` (3.13+) dispatches here; `dataclasses.replace` does
    #: NOT, on any version -- it calls `obj.__class__(**changes)` directly.
    #: Inert on 3.12, which has no `copy.replace`.
    __replace__ = replace

    def in_engine_box(self, cell, axis_kind=None) -> "Structure":
        """THIS STRUCTURE IN THE BOX AN ENGINE HAD, for coordinates in the
        engine's frame (`model/structure-periodicity.md` § 6.0): a copy with
        ``cell`` -- an output's own lattice, the one the deck placed the atoms
        in, or the structure's own -- ``axis_kind`` as stated, else the
        cell's own default, and the engine's origin, an ``engine_offset`` of
        ``(0, 0, 0)`` recorded as the engine's (`model/structure.md` § 0.1).
        The one place that rule is spelled, asked by every door that makes
        such coordinates: the run door, the SIESTA run's result writer, the
        ``.XV`` reader, the validators' subject and PySCF's own pairs."""
        return self.replace(cell=cell,
                            axis_kind=(tuple(str(k) for k in axis_kind)
                                       if axis_kind else None),
                            engine_offset=np.zeros(3),
                            offset_by=_OFFSET_BY_ENGINE)

    # ------------------------------------------------------------------ #
    #  THE LABEL STORE'S DOORS -- every read and write of a label         #
    #  (`model/structure-annotations.md` § 2-3)                           #
    # ------------------------------------------------------------------ #
    # A label is a name on a set of atoms, kept in the one store
    # (``regions``).  Outside this module a label is read and written only
    # through these doors, the reserved ones (:data:`_HELD_LABELS`) like any
    # other: their names spelled once, in their constants, their meaning one
    # rule (:meth:`held_atoms`).  Every write leaves each label sorted and
    # deduplicated -- the store's one label reader (:func:`_label_indices`), or
    # the validator a rebuild runs -- so every read is too, and every read
    # hands back a copy, so no reader edits the store through what it read or
    # holds a list the store later changes.

    def label(self, name: str) -> List[int]:
        """THE ATOMS CARRYING THE LABEL ``name``, ascending -- none when the
        structure carries no such label: the store's one read of a label."""
        return list(self.regions.get(name, ()))

    def labels(self) -> Dict[str, List[int]]:
        """EVERY LABEL WITH ITS ATOMS, in the order the store holds them: the
        store's one read whole, for a reader that lists, counts, compares or
        carries the labels."""
        return {name: list(atoms) for name, atoms in self.regions.items()}

    def held_atoms(self, *, for_spectrum: bool) -> List[int]:
        """THE ATOMS A CALCULATION HOLDS STILL -- what the reserved labels mean,
        in one rule (:func:`_held_in`): :data:`FROZEN_LABEL`'s atoms, and with
        ``for_spectrum`` -- a vibration's, its kind's ``holds_for_spectrum`` --
        :data:`FROZEN_FOR_SPECTRUM_LABEL`'s too; ascending, an atom in both
        once.  Every door that holds atoms asks it."""
        return _held_in(self.regions, for_spectrum=for_spectrum)

    def held_labels_words(self) -> str:
        """EACH HELD LABEL'S SHARE, in words -- *1 frozen_atoms, 1
        frozen_for_spectrum* -- a label that holds none left out: the one
        spelling every surface that names them asks (a vibration's checks,
        the spectrum's run summary, `xv2xyz --from-run`)."""
        return ", ".join(f"{len(self.label(name))} {name}"
                         for name in _HELD_LABELS if self.label(name))

    def set_label(self, name: str, indices) -> None:
        """THE ONE WRITER OF A LABEL, in place: ``name`` a non-empty string;
        ``indices`` any list of indices (a numpy array, a set, a range), read
        by the store's one label reader (:func:`_label_indices`).  A refused
        write changes nothing.  An empty one REMOVES the label, so "carries no
        label" and "carries an empty label" cannot both exist."""
        kept = _label_indices(_label_name(name), list(indices), self.n_atoms)
        if kept:
            self.regions[name] = kept
        else:
            self.regions.pop(name, None)

    def relabelled(self, renames: Mapping[str, str]) -> "Structure":
        """A COPY WITH LABELS RENAMED, all at once: ``renames`` each name to
        its new one, every atom keeping its labels -- a swap is two renames
        (``{a: b, b: a}``).  The store's one rename, asked by the merge
        (:meth:`labels_apart_from`) and the electrode swap."""
        return self.replace(regions={renames.get(name, name): list(atoms)
                                     for name, atoms in self.regions.items()})

    def labels_apart_from(self, taken) -> Tuple["Structure", Dict[str, str]]:
        """THIS STRUCTURE'S LABELS KEPT APART FROM ``taken``, the names the
        structure it joins already carries (`model/structure.md` § 2.2b): each
        label ``taken`` holds numbered after molbuilder's ``#`` mark --
        ``benzene#`` beside one becomes ``benzene#2`` -- the held labels kept
        as they are spelled (:data:`_HELD_LABELS`: a calculation acts on that
        spelling, so their atoms join the other's held ones).  The copy, and
        the renames made, for the caller to say."""
        taken = set(taken)
        renames: Dict[str, str] = {}
        for name in self.regions:
            if name in _HELD_LABELS:
                continue
            fresh = _unique_label(name, taken)
            if fresh != name:
                renames[name] = fresh
            taken.add(fresh)
        return (self.relabelled(renames) if renames else self.copy()), renames

    def labels_only(self, names) -> "Structure":
        """A COPY CARRYING ONLY THE LABELS ``names`` of this one's -- every
        other label left out, as a comparison by a calculation's own labels
        asks."""
        names = set(names)
        return self.replace(regions={name: list(atoms)
                                     for name, atoms in self.regions.items()
                                     if name in names})

    # ------------------------------------------------------------------ #
    #  Convenience accessors                                              #
    # ------------------------------------------------------------------ #

    @property
    def n_atoms(self) -> int:
        return len(self.elements)

    @property
    def n_residues(self) -> int:
        return len(set(self.residue_ids)) if self.residue_ids else 0

    # ------------------------------------------------------------------ #
    #  Frames (model/structure.md § 2.2e) -- a frame set is a data set    #
    # ------------------------------------------------------------------ #

    @property
    def n_frames(self) -> int:
        """How many frames this structure holds -- 1 unless it is a set."""
        return 1 if self.frames is None else len(self.frames)

    def _frame_index(self, frame: Any) -> Optional[int]:
        """``None`` (the structure's own rows) or a frame index in range,
        refused naming how many frames there are."""
        if frame is None:
            return None
        if isinstance(frame, (bool, np.bool_)) \
                or not isinstance(frame, (int, np.integer)):
            raise TypeError(f"a frame is an index, 0-based; got "
                            f"{type(frame).__name__}")
        f = int(frame)
        if not 0 <= f < self.n_frames:
            raise ValueError(
                f"frame index {f} is outside this structure's "
                f"{self.n_frames} frame(s): 0 … {self.n_frames - 1}")
        return f

    def frame_at(self, i: int) -> "Structure":
        """Frame ``i`` as a one-frame structure: the shared facts, ``info``,
        the structure's ``customized`` rows, and frame ``i``'s rows as its own
        frame 0 (``model/structure.md`` § 2.2e).

        ONE ORIGIN FOR THE SET (``structure-periodicity.md`` § 6.0, *A frame
        set gets one offset*): frame 0 is as it is, and a later frame states
        frame 0's offset -- the stated one, or the rule's computed on frame 0
        -- so every frame reaches the engine through ``cell.to_engine`` with
        the same one and no electrode atom moves between frames.  The rule's
        offset is the ENGINE'S origin -- the rule's placement of frame 0,
        nobody's choice -- so a frame taken out states ``offset_by:
        "engine"`` as a run's box does (`Structure.in_engine_box`), never the
        unnamed fourth state it stated until 2026-10-19.  Where the
        rule cannot place frame 0 -- no cell to place it in -- there is no
        offset to state, and the door that acts refuses the cell itself."""
        f = self._frame_index(i)
        if self.n_frames == 1:
            return self.copy()
        customized = None
        if self.customized is not None:
            customized = {"rows": _copy.deepcopy(self.customized["rows"]),
                          "frames": [_copy.deepcopy(
                              self.customized["frames"][f])]}
        offset = (None if self.engine_offset is None
                  else np.asarray(self.engine_offset, dtype=float).copy())
        if f > 0 and offset is None:
            from .cell import engine_offset as _engine_offset
            try:
                # `positions` IS frame 0, so the rule placing this structure
                # places frame 0.
                offset = _engine_offset(self)
            except ValueError:
                offset = None
        return self.replace(frames=None, positions=self.frames[f].copy(),
                            customized=customized, engine_offset=offset,
                            **({"offset_by": _OFFSET_BY_ENGINE}
                               if f > 0 and offset is not None
                               and self.engine_offset is None else {}))

    def with_frames(self, coordinates: Any,
                    frame_rows: Optional[Sequence[Sequence[dict]]] = None
                    ) -> "Structure":
        """A frame set of this structure's atoms at ``coordinates`` -- shape
        ``(F, N, 3)``, frame 0 the new ``positions`` -- carrying every shared
        fact, ``info`` and the structure's ``customized`` rows; each frame's
        rows are ``frame_rows[f]``, none when it is left out.  THE door a
        frame set is built through (``model/structure.md`` § 2.2e); one frame
        makes a one-frame structure."""
        frames = np.asarray(coordinates, dtype=float)
        if frames.ndim != 3 or len(frames) == 0 \
                or frames.shape[1:] != (self.n_atoms, 3):
            raise ValueError(
                f"with_frames: the frames are (F, {self.n_atoms}, 3) -- every "
                f"frame this structure's {self.n_atoms} atoms in its order; "
                f"got shape {frames.shape}")
        F = len(frames)
        # EACH FRAME'S ROWS ARE MADE HERE (`model/structure.md` § 2.2d): the
        # rule holds of them; the structure's rows are carried as read.
        sets = ([[] for _ in range(F)] if frame_rows is None
                else [[_customized_row(
                          row, f"with_frames: {frame_words(f, F)}'s row "
                               f"{k + 1}", made=True)
                       for k, row in enumerate(rows)]
                      for f, rows in enumerate(frame_rows)])
        if len(sets) != F:
            raise ValueError(
                f"with_frames: {len(sets)} frame row set(s) for {F} frame(s); "
                f"there is one set per frame")
        customized = {"rows": self.customized_rows(), "frames": sets}
        return self.replace(frames=(frames if F > 1 else None),
                            positions=frames[0].copy(),
                            customized=customized)

    def take(self, order: Sequence[int]) -> "Structure":
        """The atoms reordered: ``order[j]`` is the index of the atom that
        sits at ``j``.  Every per-atom field moves with its atom -- the
        identity columns, the labels, the channels -- and so does every
        frame's coordinates (``model/structure.md`` § 2.2e).  A reorder is
        not an edit; the transport sort goes through here.

        A REMAPPED structure is refused: its order record would hold no
        longer, and its one reorder back is :meth:`restored`."""
        if self.atom_order is not None:
            raise ValueError(REMAPPED_NOT_EDITED)
        return self._reordered(order)

    def without(self, indices: Iterable[int]) -> "Structure":
        """These atoms gone, the rest in their order: every per-atom field
        follows its atom, and a label's or a channel's index falls with its
        atom (``model/structure-annotations.md`` § 2.1).  Naming no atom here
        is a copy.  An atom edit's refusals apply (:meth:`_refuse_atom_edit`).

        It says nothing of the recorded calculation: a person's edit is
        :func:`molbuilder.modify.delete_atoms`, which marks it outdated."""
        gone = {int(i) for i in indices}
        keep = [i for i in range(self.n_atoms) if i not in gone]
        if len(keep) == self.n_atoms:
            return self.copy()
        self._refuse_atom_edit()
        return self._of_atoms(keep)

    def restored(self) -> "Structure":
        """This structure in the user order (``model/atom-index.md`` § 4.3) --
        THE ONE WAY BACK from an engine's order.  Every per-atom field and
        every frame's atoms move back through the order record, and the record
        is cleared; ``info`` and the ``customized`` rows are untouched (nothing
        in them is indexed by atom).  A structure in the user order comes back
        unchanged -- the same object."""
        if self.atom_order is None:
            return self
        return self._reordered(self.atom_order.original_to_sorted,
                               atom_order=None)

    def in_user_order(self, what: str) -> "Tuple[Structure, Optional[str]]":
        """``(structure, said)``: this structure in the user order, and
        the sentence a door says of it -- :func:`restored_said`, naming
        ``what`` and the order in its words -- or ``None`` when it was in
        their order
        already (``model/atom-index.md`` § 4.3).  Every door that crosses back
        and says so asks this: the editors, the write doors, the addition of a
        merge."""
        if self.atom_order is None:
            return self, None
        return self.restored(), restored_said(what, self.atom_order)

    def map_to_user_index(self, indices) -> List[int]:
        """The atoms named by their index in this structure, as indices in
        the user order (``model/atom-index.md`` § 4.3): through the order
        record (``map_to_user_index``) in an engine's order, as they stand in
        the user order, whose order is never recorded (I2).  THE ONE WAY an
        atom of a structure that may be remapped is named in the user order --
        a refusal naming atoms (:meth:`atoms_named`), a geometry held in the
        user order compared atom for atom."""
        return _atom_permutation().map_to_user_index(
            self.atom_order, indices, self.n_atoms)

    def map_from_user_index(self, indices) -> List[int]:
        """The atoms named by their index in the user order, as indices
        in this structure (``model/atom-index.md`` § 4.3) --
        :meth:`map_to_user_index` the other way: through the order record
        (``map_to_engine_index``) in an engine's order, as they stand in the
        user order.  A selection made in the user order asked of data in the
        engine's (the transport report's PDOS)."""
        return _atom_permutation().map_from_user_index(
            self.atom_order, indices, self.n_atoms)

    def atoms_named(self, indices, *, limit: Optional[int] = None) -> str:
        """The atoms named by their index here, as every message names them
        (:func:`atom_words`) -- in the user order, each with its element
        (:meth:`map_to_user_index`), so a deck's sorted copy names the atom the
        person knows: ``atom indices 0 (O), 2 (C)``.  A refusal's index that
        is no atom here is named as it stands -- it has no user index, and
        no element."""
        idx = [int(i) for i in indices]
        atoms = [i for i in idx if 0 <= i < self.n_atoms]
        user = dict(zip(atoms, self.map_to_user_index(atoms)))
        return atom_words([user.get(i, i) for i in idx],
                          {user[i]: self.elements[i] for i in atoms},
                          limit=limit)

    def _reordered(self, order: Sequence[int], **also) -> "Structure":
        """The reorder :meth:`take` and :meth:`restored` share."""
        n = self.n_atoms
        idx = [int(i) for i in order]
        if sorted(idx) != list(range(n)):
            raise ValueError(
                f"take: the order names each of the {n} atoms once; got "
                f"{len(idx)} indices")
        return self._of_atoms(idx, **also)

    def _of_atoms(self, idx: List[int], **also) -> "Structure":
        """This structure's atoms ``idx``, in that order: what a reorder and
        a deletion share.  A label or a channel left with no atom goes."""
        old_to_new = {old: new for new, old in enumerate(idx)}
        regions = {label: [old_to_new[i] for i in members if i in old_to_new]
                   for label, members in self.regions.items()}
        changes: Dict[str, Any] = dict(
            elements=[self.elements[i] for i in idx],
            atom_names=[self.atom_names[i] for i in idx],
            residue_ids=[self.residue_ids[i] for i in idx],
            residue_names=[self.residue_names[i] for i in idx],
            chain_ids=[self.chain_ids[i] for i in idx],
            regions={label: kept for label, kept in regions.items() if kept},
            annotations=_remap_annotations(self.annotations, old_to_new),
        )
        if self.n_frames > 1:
            changes["frames"] = self.frames[:, idx, :]
        else:
            changes["positions"] = self.positions[idx].copy()
        changes.update(also)
        return self.replace(**changes)

    # ------------------------------------------------------------------ #
    #  The `customized` section (model/structure.md § 2.2d)              #
    # ------------------------------------------------------------------ #

    def customized_rows(self, frame: Optional[int] = None
                        ) -> List[Dict[str, Any]]:
        """A copy of the structure's rows (``frame`` omitted) or of frame
        ``frame``'s -- ``[]`` when it has none."""
        f = self._frame_index(frame)
        if self.customized is None:
            return []
        rows = (self.customized["rows"] if f is None
                else self.customized["frames"][f])
        return _copy.deepcopy(rows)

    def set_customized(self, name: str, value: Any, unit: Optional[str] = None,
                       note: Optional[str] = None,
                       frame: Optional[int] = None, *,
                       where: str = "Structure.set_customized") -> None:
        """Write one row, in place: of the structure (``frame`` omitted) or of
        frame ``frame``.  A row of that name in that set is replaced where it
        stands; otherwise the row is added at the end.  EVERY RULE OF A NAMED
        VALUE is asked here, of the row and of the structure it joins (`model/
        structure.md` § 2.2d): its form and its unit (:func:`made_row`), a name
        the structure's or the frames', never both -- refused (``ValueError``)
        in words that start with ``where``, the caller's name for the value."""
        f = self._frame_index(frame)
        row = made_row(name, value, unit, note, where=where)
        section = (_copy.deepcopy(self.customized)
                   or {"rows": [], "frames": [[] for _ in range(self.n_frames)]})
        rows = section["rows"] if f is None else section["frames"][f]
        for k, old in enumerate(rows):
            if old["name"] == name:
                rows[k] = row
                break
        else:
            rows.append(row)
        self.customized = _normalise_customized(section, self.n_frames, where)

    def geometry_lines(self) -> List[str]:
        """One canonical line per atom, in THIS structure's order: the
        element (never the species label -- a run's readers name an atom by
        its element or by its label, and a record must match both:
        :meth:`chemical_symbols`) and the position rounded to a millionth of
        an ångström, negative zero folded into zero (`model/parse.md`
        § 5b.1).

        The rounding is what lets the run's parser (SIESTA prints eight
        decimals) and a pair written by the codec (six) agree on every line;
        the sign fold is what lets a coordinate that crossed the browser's
        JSON, where ``-0`` becomes ``0``, agree too.  A record about atoms
        names them by these lines (`held_atom_keys`), never by an index,
        because a deck's copy may reorder them.
        """
        pos = np.asarray(self.positions, dtype=float).reshape(-1, 3)
        return [f"{str(el)} " + " ".join(f"{round(float(v), _XYZ_DECIMALS) + 0.0:.{_XYZ_DECIMALS}f}"
                                         for v in xyz)
                for el, xyz in zip(self.chemical_symbols(), pos)]

    def geometry_fingerprint(self) -> str:
        """``sha256:`` over the SORTED :meth:`geometry_lines` -- what a
        record about THESE coordinates pins itself to (`model/parse.md`
        § 5b.1), the same whatever order the atoms are listed in: the
        vibration kind's deck is written from a copy sorted held-first, and
        the gate judges that copy.

        Not the sidecar's ``geometry_hash`` (its pin over the atom lines as
        written and the cell, in the file's own order): this is a fact about
        the geometry alone.  Labels, cell and metadata are left out on purpose;
        a rigid shift is NOT folded in: a record is judged against the
        coordinates the person holds (``validate``'s ``design``), never the
        placed copy a deck writes, and a structure saved from a run states
        its engine's origin, so its deck moves nothing (`model/
        structure-periodicity.md` § 6.0).
        """
        import hashlib as _hashlib
        return "sha256:" + _hashlib.sha256(
            "\n".join(sorted(self.geometry_lines())).encode("utf-8")).hexdigest()

    @property
    def formula(self) -> str:
        """The element counts as one string — ``C6H4S2``, elements sorted.

        A **witness**, in `engines/stages.md § 6.3`'s sense: ``task.json``
        records it beside the structure's path so a description opened against
        a structure that has since changed can *say so* rather than silently
        building a different calculation under the same id.  It is also half of
        the run id (`run-identity.md § 2.0a`).

        Sorted alphabetically rather than by Hill convention: this is compared
        for equality and normalised into an identifier, never read as chemistry.
        One property, so the description and ``summary()`` cannot disagree
        about what this structure is.
        """
        from collections import Counter
        return "".join(f"{el}{n}" if n > 1 else el
                       for el, n in sorted(Counter(self.elements).items()))

    def summary(self) -> str:
        return (
            f"<Structure {self.title!r}: "
            f"{self.n_atoms} atoms, {self.n_residues} residues, "
            f"formula {self.formula}>"
        )

    def __repr__(self) -> str:
        return self.summary()

    # ------------------------------------------------------------------ #
    #  Input: XYZ                                                         #
    # ------------------------------------------------------------------ #

    @classmethod
    def from_xyz(cls, text: str, *,
                 title: Optional[str] = None) -> "Structure":
        """Parse a Structure from XYZ TEXT.  Not a path -- see
        :func:`_require_text`; ``StructureCodec().load(path)`` reads files.

        THE PARSE IS ASE'S, NOT OURS (``ase.io.read(..., format="extxyz")``).
        ASE's extended-XYZ reader is a superset reader: it handles the plain
        xmol layout AND the ``Lattice="…" Properties=… pbc="…"`` comment line,
        it canonicalises an external tool's ``FE`` / ``ZN`` to ``Fe`` / ``Zn``,
        and it reads every frame of a multi-frame file.  ASE is a declared
        dependency of this project **for exactly this** (``pyproject.toml``:
        *"XYZ I/O + atomic-number table"*).

        XYZ stores no atom names / residues, so all atoms come back tagged as
        residue 1 ("MOL", chain "A") and atom names default to the element
        symbol.

        EVERY FRAME, AS ONE FRAME SET (``model/structure.md`` § 2.2e, § 2.3):
        a document of several frames is one structure holding them, and its
        frames must BE one -- a frame whose atom count, species or atom order
        differs from frame 0's is refused, naming it.  Which frame a caller
        gets is the codec's choice (``load``), never the reader's.

        THE COMMENT LINE IS NEVER METADATA (``model/structure.md`` § 2.3;
        user, 2026-10-09): no ``Lattice=``, ``pbc=``, ``energy=`` or other key
        is read -- a structure's metadata comes from the sidecar molbuilder
        wrote, a source it knows.  The line gives the title (§ 2.2c) and
        nothing else, so what this returns is atoms and coordinates,
        isolated on every axis.

        :param title: overrides the comment line.
        """
        text = xyz_document(_require_text(text, "xyz"))
        # THE TITLE IS OURS, and it is the one thing read here rather than
        # parsed by ASE.  ASE's extended-XYZ reader treats the comment line as
        # `key=value` pairs, so a human comment -- "water molecule" -- comes
        # back as ``{'water': True, 'molecule': True}`` and the sentence is
        # gone.  The line is taken verbatim for this one field, which is
        # metadata this class owns, not part of reading the structure.
        lines = text.splitlines()
        comment = lines[1].strip() if len(lines) >= 2 else ""
        # ...BUT THE MACHINE HALF OF THAT LINE IS NOT A NAME.  An extended-XYZ
        # comment is `<free text> Lattice="..." Properties=... pbc="..."`,
        # and the header is not a name (``model/structure.md`` § 2.2c) --
        # nor metadata: none of its keys is read (§ 2.3).
        #
        # Only the three STRUCTURAL keys are cut, and only from the first one
        # on.  A sentence is what the paragraph above exists to protect, so
        # "anneal at T=300K" keeps its `=`; `Lattice`/`Properties`/`pbc` are
        # what ASE emits, and nothing else is guessed at.
        _mk = _EXTXYZ_KEY.search(comment)
        if _mk is not None:
            comment = comment[:_mk.start()].strip()

        from ase.io import read as _ase_read
        try:
            images = _ase_read(StringIO(text), index=":", format="extxyz")
        except StopIteration as exc:                    # an empty document
            raise ValueError(
                "XYZ is empty: need an atom count, a comment line and the atoms"
            ) from exc
        except Exception as exc:                        # ASE's own diagnosis
            raise ValueError(f"could not read XYZ: {exc}") from exc
        if not images:
            raise ValueError("XYZ holds no frames")
        first = images[0]
        symbols = list(first.get_chemical_symbols())
        # ONE FRAME SET: the frames are the same atoms in the same order,
        # each named by its index (`frame_words`).
        for k, im in enumerate(images[1:], start=1):
            differs = (
                "atom count" if len(im) != len(first) else
                "species or atom order" if list(im.get_chemical_symbols())
                != symbols else None)
            if differs:
                raise ValueError(
                    f"{frame_words(k, len(images))} differs from "
                    f"the first in its {differs}; the frames of one "
                    f"document are one frame set -- the same atoms in the "
                    f"same order")
        coordinates = np.asarray([im.get_positions() for im in images],
                                 dtype=float)

        return cls(
            elements=symbols,
            positions=coordinates[0],
            frames=(coordinates if len(coordinates) > 1 else None),
            title=(title if title is not None else comment),
        )

    # ------------------------------------------------------------------ #
    #  Input: PDB                                                         #
    # ------------------------------------------------------------------ #

    @classmethod
    def from_pdb(cls, text: str, *,
                 title: Optional[str] = None) -> "Structure":
        """Parse a Structure from PDB TEXT.  Not a path -- see
        :func:`_require_text`; ``StructureCodec().load(path)`` reads files.

        Reads ATOM and HETATM records.  Other record types (HEADER,
        REMARK, CONECT, etc.) are ignored.  Multi-MODEL files: only
        the first MODEL is read; this is what most viewers show by
        default for a relaxation trajectory.

        TER records are honoured as polymer-chain boundaries.  Two
        common situations a naive parser gets wrong:

          * a homemade PDB exporter that omits the chain-id column
            entirely (col 22 blank) and relies on TER alone to mark
            chain boundaries;
          * a file that reuses the same chain-id letter across TERs
            (e.g. all 'A') for what are logically separate polymers.

        We track a segment counter (incremented on each TER) and tag
        every atom with `(chain_letter, segment)`.  After the parse:
          - a chain letter unique to one segment passes through as-is;
          - a chain letter spanning multiple segments is disambiguated
            by appending the segment index, so the resulting chain ids
            are unique;
          - a blank chain-id column ('_' internally) becomes 'A' when
            unambiguous, '_<n>' when it spans multiple TER segments.
        """
        text = _require_text(text, "pdb")

        elements: List[str] = []
        positions: List[List[float]] = []
        atom_names: List[str] = []
        residue_ids: List[int] = []
        residue_names: List[str] = []
        raw_chain_letters: List[str] = []
        atom_segments: List[int] = []

        seen_model = False
        pdb_title = ""
        segment_index = 0
        # Track (chain, residue_id, atom_name) keys we've already
        # emitted so altLoc dedup keeps the FIRST conformation and
        # skips subsequent alternates (see the altLoc comment in
        # the ATOM/HETATM branch below).
        _seen_altloc_keys: set = set()

        for line in text.splitlines():
            rec = line[:6]
            if rec.startswith("TITLE"):
                # PDB TITLE records use cols 11-80 for the actual title
                pdb_title += line[10:].strip() + " "
                continue
            if rec.startswith("MODEL"):
                if seen_model:
                    break          # only first MODEL block
                seen_model = True
                continue
            if rec.startswith("ENDMDL"):
                break
            if rec.startswith("TER"):
                # Polymer-chain boundary: bump segment so reused chain
                # letters across TERs end up in distinct logical chains.
                # Multiple consecutive TERs are harmless -- each just
                # bumps the counter without affecting an empty segment.
                segment_index += 1
                continue
            if not (line.startswith("ATOM  ") or line.startswith("HETATM")):
                continue
            atom_name = line[12:16].strip()
            # altLoc (column 17, 1-indexed = line[16]): indicates one
            # of several crystallographically-resolved conformations
            # for the same atom.  PySCF / SIESTA expect a single
            # well-defined geometry; loading EVERY conformation puts
            # near-coincident atoms in the same Mol, which makes
            # forces explode (1/r² Coulomb at sub-Å distances).
            #
            # Standard practice (ASE, MDAnalysis, PyMOL "PyMOL default
            # group state"): keep the FIRST conformation per
            # (chain, residue_id, atom_name).  We treat blank altLoc
            # as the default ('A' is fine too); only filter when an
            # alternate (B, C, ...) duplicates a key we've already
            # seen.
            altloc = line[16:17] if len(line) > 16 else " "
            res_name  = line[17:20].strip() or "MOL"
            # '_' is our internal placeholder for "chain-id column was
            # blank in the file"; it never appears in well-formed PDBs.
            chain_letter = line[21:22].strip() or "_"
            try:
                res_id = int(line[22:26])
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            altloc_key = (chain_letter, res_id, atom_name)
            if altloc.strip():
                # Has an altLoc indicator -- only accept if we
                # haven't seen this (chain, residue, atom_name) yet.
                if altloc_key in _seen_altloc_keys:
                    continue
                _seen_altloc_keys.add(altloc_key)
            else:
                # Blank altLoc: a "single conformation" line.  Record
                # the key so a LATER alternate doesn't sneak in
                # (unusual file order but possible).
                _seen_altloc_keys.add(altloc_key)
            # DECODING THE FORMAT, not correcting the user.  Uppercase IS
            # the convention for cols 77-78 -- every two-letter element in
            # this repository's PDB corpus is written that way (MG, NA, CL,
            # MN, CD), and PDB Bank's canonical files agree.  So mapping to
            # symbol case here is reading the field, exactly as reading the
            # element out of cols 13-14 below is.
            #
            # This is the boundary rule: a FILE is
            # authoritative and we decode what it says; a label a PERSON
            # types is gated at create/add/modify and never case-corrected
            # (``chemistry.resolve_element``, which does no folding at all).
            # Without the fold, an undecoded ``FE`` reaches the SIESTA
            # emitter as a species that is not iron.
            element = line[76:78].strip().capitalize()
            if not element:
                # Element column 77-78 empty -- fall back to PDB-format
                # column rules + a known-symbols check:
                #
                #  * cols 13-14 hold the element symbol when the first
                #    character is non-blank (typical for two-letter
                #    elements like Zn, Fe, Cl);
                #  * col 14 holds the element when col 13 is blank
                #    (one-letter elements like C, N, O on protein
                #    backbones; "CA" = alpha carbon, not calcium).
                #
                # We try the two-letter form first against the known
                # symbol set (ase.data.atomic_numbers); fall through to
                # the single-letter form if not matched, so "FE", "ZN",
                # "MG", "NA", ... do not degrade to "F", "Z", "M", "N",
                # which are the wrong elements (or invalid symbols).
                #
                # NO FALLBACK: without the table "FE" reads as "F",
                # silently, so a missing ASE (a declared
                # dependency) raises here.  It is the table
                # `chemistry.atomic_number` reads too; this module sits
                # below `chemistry` and asks the table itself.
                #
                # A FOUR-LETTER NAME BEGINNING H FILLS COLS 13-16, so col 13 starts
                # a hydrogen's name, not a two-letter element: tleap names a
                # threonine's hydrogens HG21, HG22, HG23, which are not mercury.
                # A digit in cols 13-14 is the name's (1HG2).
                from ase.data import atomic_numbers as _known
                raw = "".join(c for c in line[12:14] if c.isalpha())
                cand2 = raw[:2].capitalize() if len(raw) >= 2 else ""
                cand1 = raw[:1].upper() if raw else ""
                if len(atom_name) == 4 and atom_name[0] == "H":
                    element = "H"
                elif cand2 and cand2 in _known:
                    element = cand2
                elif cand1:
                    element = cand1
                else:
                    # Last resort: leading alphabetic chars of atom_name.
                    element = "".join(c for c in atom_name if c.isalpha())[:1].upper()
            elements.append(element)
            positions.append([x, y, z])
            atom_names.append(atom_name)
            residue_ids.append(res_id)
            residue_names.append(res_name)
            raw_chain_letters.append(chain_letter)
            atom_segments.append(segment_index)

        if not elements:
            raise ValueError("no ATOM/HETATM records found in PDB input")

        # Disambiguation pass.  A chain letter that appears in only one
        # segment passes through unchanged; a letter that spans multiple
        # segments has the segment index appended so the resulting ids are
        # unique.  Empty chain-id columns ('_' placeholder) map to 'A' in the
        # unambiguous case.
        letter_segments: dict = {}
        for letter, seg in zip(raw_chain_letters, atom_segments):
            letter_segments.setdefault(letter, set()).add(seg)
        needs_disambig = {l for l, segs in letter_segments.items()
                          if len(segs) > 1}

        chain_ids: List[str] = []
        for letter, seg in zip(raw_chain_letters, atom_segments):
            if letter in needs_disambig:
                # e.g. "A0", "A1", or "_0", "_1" for blank columns
                chain_ids.append(f"{letter}{seg}")
            else:
                chain_ids.append("A" if letter == "_" else letter)

        return cls(
            elements=elements,
            positions=np.asarray(positions, dtype=float),
            atom_names=atom_names,
            residue_ids=residue_ids,
            residue_names=residue_names,
            chain_ids=chain_ids,
            title=(title if title is not None else pdb_title.strip()),
        )

    # ------------------------------------------------------------------ #
    #  Output: XYZ                                                        #
    # ------------------------------------------------------------------ #

    def to_xyz(self, *, comment: str = "") -> str:
        """Return XMol .xyz text -- one block per frame the structure holds
        (``model/structure.md`` § 2.2e), each block's comment line the title
        and nothing else (§ 2.3: the comment line is never metadata; the
        cell lives in the sidecar).  TEXT, not a file -- see
        :func:`_require_text` for the read side of the same rule;
        ``StructureCodec().write(struct, path)`` writes files.

        The result drops directly into a SIESTA
        ``%block AtomicCoordinatesAndAtomicSpecies`` once you map symbols
        to species indices, or into any other code that reads .xyz.

        WHY THERE IS NO ``path`` ARGUMENT.  ``from_xyz`` refuses a path and
        points at the codec, because the one door for a STORED structure
        reads the ``.molstruct.json`` beside it; a lone ``.xyz`` written here
        would drop the frozen atoms, the region labels and the explicit cell.
        `model/structure.md` § 2.4 states the rule both halves keep -- *every
        structure-to-bytes translation goes through this codec*.
        """
        title = one_line(comment or self.title or "Built by molbuilder").strip()
        blocks = list(self.frames) if self.n_frames > 1 else [self.positions]
        buf = StringIO()
        for frame in blocks:
            buf.write(f"{self.n_atoms}\n")
            buf.write(title + "\n")
            for el, (x, y, z) in zip(self.chemical_symbols(), frame):
                buf.write(f"{el:<3s} {x: 12.{_XYZ_DECIMALS}f} "
                          f"{y: 12.{_XYZ_DECIMALS}f} {z: 12.{_XYZ_DECIMALS}f}\n")
        return buf.getvalue()

    # ------------------------------------------------------------------ #
    #  Output: PDB                                                        #
    # ------------------------------------------------------------------ #

    def to_pdb(self) -> str:
        """Standard PDB TEXT. Hydrogens included, single MODEL, no CONECT.
        Not a file: molbuilder writes a structure as a ``.xyz`` with its
        sidecar and never a PDB (`model/structure.md` § 2.4); this text is
        for the programs that read one, and :meth:`to_xyz` records why there
        is no ``path`` argument."""
        try:                                    # inside molbuilder
            from .engine_atom_index import pdb_numbering
        except ImportError:                     # beside a job, in a bundle
            from engine_atom_index import pdb_numbering  # type: ignore
        buf = StringIO()
        if self.title:
            for record in _pdb_title_records(self.title):
                buf.write(record + "\n")
        symbols = self.chemical_symbols()
        for i in range(self.n_atoms):
            el   = symbols[i]
            name = self.atom_names[i]
            res  = self.residue_names[i]
            chn  = (self.chain_ids[i] or "A")[:1]    # PDB chain id is 1 char
            rid  = self.residue_ids[i]
            x, y, z = self.positions[i]
            # PDB ATOM record: cols are fixed-width.  Atom-name field has
            # the quirk that 1- and 2-letter element symbols start in
            # column 14, while 3-4-letter names start in column 13.
            atname = name if len(name) >= 4 else f" {name:<3s}"
            # PDB serial column is 5 chars (cols 7-11).  Per spec, beyond
            # 99999 we wrap to "*****" rather than overflow the field.
            serial = pdb_numbering(i)
            serial_str = f"{serial:5d}" if serial <= 99999 else "*****"
            # Residue id is 4 chars (cols 23-26) -- same wrap rule.
            rid_str = f"{rid:4d}" if rid <= 9999 else "****"
            buf.write(
                f"ATOM  {serial_str} {atname:<4s} {res:>3s} {chn}{rid_str}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {el:>2s}\n"
            )
        buf.write("END\n")
        return buf.getvalue()

    # ------------------------------------------------------------------ #
    #  Output: PySCF                                                      #
    # ------------------------------------------------------------------ #

    def to_pyscf(self, *, as_string: bool = False
                 ) -> Union[List[Sequence], str]:
        """Return the molecule in the form ``pyscf.gto.M`` accepts.

        Default is a list of ``(symbol, (x, y, z))`` tuples, which you
        can drop straight into::

            mol = pyscf.gto.M(atom=struct.to_pyscf(), basis="6-31g*")

        Pass ``as_string=True`` to get a multiline string instead, in
        the format PySCF also accepts (one atom per line:
        ``"C  0.0  0.0  0.0"``).
        """
        if as_string:
            return "\n".join(
                f"{el} {x: .8f} {y: .8f} {z: .8f}"
                for el, (x, y, z) in zip(self.elements, self.positions)
            )
        return [
            (el, (float(x), float(y), float(z)))
            for el, (x, y, z) in zip(self.elements, self.positions)
        ]

    # ------------------------------------------------------------------ #
    #  Output: ASE                                                        #
    # ------------------------------------------------------------------ #

    def to_ase(self):
        """Return an :class:`ase.Atoms` instance.

        Raises ImportError if ASE isn't installed.
        """
        try:
            from ase import Atoms
        except ImportError as exc:  # pragma: no cover
            # Every env that reads a structure declares ase, so its absence
            # is the env's to repair -- never a `pip` PATH answers
            # (`ops/installation.md` M6).  Said without a command: this
            # module travels beside a job, where molbuilder's remedy
            # speller is not.
            raise ImportError(
                "to_ase() needs the 'ase' package, which every molbuilder "
                "env that reads a structure declares; this env lacks it -- "
                "molbuilder's `envs doctor` names the repair"
            ) from exc
        # WITH THE BOX, because `pbc` exists precisely as the ASE-interop view
        # of `axis_kind` (§ 1) and this is the one ASE door: atoms alone
        # would describe a crystal as a gas-phase cluster.  `resolve_cell()` rather than
        # the raw field, so a derived box travels too; `None` stays unset.
        # ...AND THE ATOMS WHERE THE ENGINE PUTS THEM IN IT (`cell.engine_offset`):
        # authored coordinates sit at the box's corner, half of them outside.
        resolved = self.resolve_cell()
        from .cell import engine_offset
        return Atoms(symbols=self.chemical_symbols(),
                     positions=(self.positions if resolved is None else
                                self.positions + engine_offset(self)),
                     cell=(None if resolved is None
                           else np.asarray(resolved, dtype=float)),
                     pbc=self.pbc())

    # ------------------------------------------------------------------ #
    #  Combine / translate / center -- handy small utilities              #
    # ------------------------------------------------------------------ #

    def _carry_nonatom(self) -> dict:
        """The NON-PER-ATOM facts an atom edit carries: the lattice, and
        the free store.

        None of these are per-atom, so an add / delete / rigid transform
        carries them verbatim.  Dropping any of them silently reverts a
        periodic or transport cell to isolated defaults -- ``axis_kind`` falls
        back to ``isolated`` on every axis when no cell is carried either, and
        ``vacuum`` to unset.  Deleting a stray atom would then wipe a transport
        cell, and the emitted SIESTA FDF would omit ``LatticeVectors``.

        ``pbc`` is not carried: it is :meth:`pbc`, computed from
        ``axis_kind`` on demand.

        Every op-helper that rebuilds a Structure spreads this so those facts
        survive the edit.

        ``info`` RIDES HERE TOO, and the reason is the opposite of what
        dropping it looks like.  An edit is meant to OUTDATE the recorded
        contract, not erase it: `model/structure.md` § 2.2a splits
        ``structure_modified`` from ``labels_modified`` so a later reader
        is told WHICH kind of edit happened.  Rebuilding without ``info``
        deletes the record the flag marks -- so the flag has nothing to
        mark.  Voiding a calculation is a MARK on the record, and a record
        that is gone cannot carry one.  ``customized`` rides for the same
        reason (``model/structure.md`` § 2.2d).

        Every atom edit that rebuilds a Structure takes its non-atom facts
        from this door, so its refusals stand here (:meth:`_refuse_atom_edit`).
        """
        self._refuse_atom_edit()
        return self._nonatom()

    def _refuse_atom_edit(self) -> None:
        """A FRAME SET IS REFUSED (:data:`_FRAME_SET_NOT_EDITED`), before an
        edit could keep frame 0 and drop the rest; A REMAPPED STRUCTURE TOO
        (:data:`REMAPPED_NOT_EDITED`): its order record holds only for the
        atom list as it stands."""
        if self.n_frames > 1:
            raise ValueError(_FRAME_SET_NOT_EDITED)
        if self.atom_order is not None:
            raise ValueError(REMAPPED_NOT_EDITED)

    def _nonatom(self) -> dict:
        """The non-per-atom facts, copied -- what :meth:`replace` derives with
        and :meth:`_carry_nonatom` hands an atom edit: every field but those
        :meth:`replace` copies itself, so a new field travels unless it says
        otherwise."""
        return {f.name: _copy.deepcopy(getattr(self, f.name))
                for f in _fields(self)
                if f.name not in _PER_ATOM_FIELDS}

    # ------------------------------------------------------------------ #
    #  The `info` namespace -- one cluster per subsystem (§ 2.2a)         #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _json_safe(value, where: str):
        """A cluster must survive the sidecar, so it must be JSON.

        Checked on the way IN, where the caller and the offending value are
        both in hand -- not at save time, several steps away, on a structure
        that has already been edited.  Mirrors the browser's own door, which
        does the same round-trip before accepting a cluster.
        """
        try:
            return _json.loads(_json.dumps(value))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{where}: the value must be JSON-serialisable, because "
                f"`info` is written to the .molstruct.json sidecar -- "
                f"{exc}") from exc

    def set_info(self, key: str, value: Any) -> None:
        """Write ONE cluster of :attr:`info`, in place, leaving the rest alone.

        ``info`` is a namespace: a top-level key names a subsystem and owns
        everything under it (§ 2.2a).  This writes one of them, which is the
        difference that matters -- assigning ``struct.info`` replaces the
        WHOLE store, so a caller recording its own metadata would take the
        recorded calculation contract with it unless it happened to copy that
        across too.

        The browser's half is ``molview.data.info.set``; this is the Python
        half.
        """
        if not isinstance(key, str) or not key:
            raise ValueError(
                "Structure.set_info: the cluster name must be a non-empty "
                "string (it is a top-level key in `info`)")
        safe = self._json_safe(value, f"Structure.set_info({key!r})")
        self.info = dict(self.info or {})
        self.info[key] = safe

    def apply_info_dict(self, data: Optional[dict]) -> None:
        """Replace the WHOLE ``info`` store, in place.

        The in-place sibling of ``replace(info=...)``, and the door the three
        whole-store writers needed: a sidecar load, a caller-stated block,
        and the Results tab's run record each adopt an entire store rather
        than one cluster.

        ``None`` or ``{}`` clears it -- which is what "this pair records
        nothing" means, and is why absence and emptiness are the same here.
        """
        if data is None:
            self.info = {}
            return
        if not isinstance(data, dict):
            raise ValueError(
                f"Structure.apply_info_dict: `info` is an object of "
                f"cluster-name -> value; got {type(data).__name__}")
        bad = [k for k in data if not isinstance(k, str) or not k]
        if bad:
            raise ValueError(
                f"Structure.apply_info_dict: cluster names must be non-empty "
                f"strings; got {bad!r}")
        self.info = self._json_safe(dict(data), "Structure.apply_info_dict")

    def mark_contract_outdated(self) -> None:
        """An edit of the geometry or the cell OUTDATES the recorded
        contract; it does not erase it (`model/structure.md` § 2.2a):

        * **Never invented.** No ``info.calculation`` means nothing was
          recorded, so there is nothing to outdate and no block is created.
        * **Never cleared.** Un-editing is what a retract/restore is for;
          the flag rides the pair like everything else in the store.
        * ``structure_modified`` says the geometry or the cell moved, so the
          mesh cutoff and transverse k-mesh were converged for something
          that is no longer there.  A label's rename, ``labels_modified``,
          is the browser's to set (`model/structure.md` § 2.2a, *Who
          decides it*): labels are edited there.

        Called at the places that ARE edits, not inside `replace()`:
        `transport.sort.sort_by` reorders atoms through the same
        door and is not an edit, so marking there would warn about every
        composed junction.
        """
        block = self.info.get("calculation") if self.info else None
        if isinstance(block, dict) and not block.get("structure_modified"):
            block["structure_modified"] = True

    # ---- the run records a structure carries (§ 2.2a) ------------------ #

    def records_said(self) -> Optional[str]:
        """THE RUN RECORDS THIS STRUCTURE CARRIES, in words, for the save's
        receipt (`web/tabs.md` § 6): each, the ones marked outdated, and how
        many earlier records its record history holds -- or ``None`` when it
        carries none."""
        info = self.info or {}
        carried = [(key, info[key]) for key in RUN_INFO_KEYS
                   if isinstance(info.get(key), Mapping)]
        earlier = len(info.get(RECORD_HISTORY) or [])
        if not carried and not earlier:
            return None
        parts = []
        for key, block in carried:
            marked = [w for w, flag in (("the structure was edited",
                                         "structure_modified"),
                                        ("its labels were changed",
                                         "labels_modified"))
                      if block.get(flag)]
            parts.append(_record_named(key, block)
                         + (f" (outdated: {' and '.join(marked)})"
                            if marked else ""))
        words = ("It carries " + "; ".join(parts) + "."
                 if parts else "It carries no run record.")
        if earlier:
            words += (f" Its record history holds {earlier} earlier "
                      f"record{'' if earlier == 1 else 's'}.")
        return words

    def outdated_since(self, before: Optional["Structure"]) -> Optional[str]:
        """WHAT AN EDIT OUTDATED (`model/structure.md` § 2.2a): the words naming
        the run record this structure marks outdated and ``before`` -- the
        structure the edit was given -- did not, or ``None``.  Asked by the
        one answer every edit leaves through."""
        if before is None:
            return None
        now = (self.info or {}).get("calculation")
        was = (before.info or {}).get("calculation")
        if not (isinstance(now, Mapping) and now.get("structure_modified")):
            return None
        if isinstance(was, Mapping) and was.get("structure_modified"):
            return None
        return (f"This edit outdates {_record_named('calculation', now)}: "
                f"the settings it records were converged for a geometry and "
                f"a cell that are no longer there. Retract takes the edit "
                f"back.")

    def copy(self) -> "Structure":
        """Return a deep-ish copy: all metadata lists are duplicated;
        ``positions`` is copied so the new Structure can be mutated
        without affecting the original.  Used by op helpers that
        return the input unchanged (e.g. ``add_slab`` with
        ``n_layers <= 0`` short-circuits to ``struct.copy()`` rather
        than open-coding the field-by-field rebuild three times).

        ONE implementation, in :meth:`replace`: this is that door with
        nothing changed.  Two copies of the field list is how a field comes
        to be duplicated in one and missing from the other.
        """
        return self.replace()

    def affine(self, linear: Sequence[Sequence[float]],
               translation: Sequence[float]) -> "Structure":
        """Apply one rigid/affine map ``x -> x @ linearᵀ + translation`` to the
        ATOMS, and to nothing else (user, 2026-09-25: *"leave the cell alone,
        moving atoms only moves atoms"*).  THE single transform primitive
        ``translated`` / ``rotate_around_axis`` / ``orient_along_axis`` route
        through.

        The cell's vectors and a stated ``engine_offset`` stay exactly as they
        were -- under Automatic the rule re-centres the box on the moved atoms
        -- because moving atoms is an edit of where they are, not a change of
        frame.  A person who wants the box elsewhere sets it on the
        Cell page, and an atom the move leaves outside the box is named there
        and at the deck (`model/structure-periodicity.md` § 6.0).
        Index-preserving, so every label and the rest of the metadata carry
        verbatim."""
        L = np.asarray(linear, dtype=float).reshape(3, 3)
        t = np.asarray(translation, dtype=float).reshape(3)
        out = self.replace(positions=self.positions @ L.T + t)
        # A RIGID TRANSFORM IS AN EDIT (`molview/model.js` marks every
        # `applyOp` the same way): the atoms the contract was converged on
        # have moved, so the record is outdated -- not erased.
        out.mark_contract_outdated()
        return out

    def translated(self, vec: Sequence[float]) -> "Structure":
        # A rigid translation of the atoms, through the ONE affine primitive;
        # the box stays where it is.
        return self.affine(np.eye(3), np.asarray(vec, dtype=float).reshape(3))

    def centered(self) -> "Structure":
        """Translate so the **atom-coordinate mean** lands at the
        world origin.

        Note the choice of centring: this is the unweighted mean of
        atomic positions, NOT the bounding-box centre and NOT the
        centre of mass.  For asymmetric molecules with a long
        substituent (alkyl chain off a benzenedithiol, etc.) the
        atom-mean will shift toward the heavier side.  When you
        need the **anchor-pair midpoint** at the origin (the typical
        transport-junction convention), use
        ``orient_along_axis(struct, anchors, center='midpoint')``
        instead -- it explicitly anchors on a user-chosen atom pair.
        """
        return self.translated(-self.positions.mean(axis=0))

    @classmethod
    def concat(cls, structures: Sequence["Structure"], *,
               renumber_residues: bool = True,
               title: str = "") -> "Structure":
        """Concatenate several structures into one.

        With ``renumber_residues=True`` (default) residue IDs are made
        globally unique by offsetting each structure's IDs to start
        right after the previous one.
        """
        if not structures:
            return cls(elements=[], positions=np.zeros((0, 3)))
        # A MERGE JOINS ONE-FRAME STRUCTURES (`model/structure.md` § 2.2b):
        # the frames of a set have no counterpart in the other input.
        if any(s.n_frames > 1 for s in structures):
            raise ValueError(_FRAME_SET_NOT_EDITED)
        # ...AND STRUCTURES IN THE USER ORDER: an order record has no
        # counterpart in the other input (`model/atom-index.md` § 4).
        if any(s.atom_order is not None for s in structures):
            raise ValueError(REMAPPED_NOT_EDITED)
        elements: List[str] = []
        atom_names: List[str] = []
        residue_ids: List[int] = []
        residue_names: List[str] = []
        chain_ids: List[str] = []
        positions = []
        # Labels must be re-indexed per-input because each structure's atom
        # indices are 0-based and the concatenation shifts the i-th structure's
        # atoms by the sum of n_atoms across all earlier structures.  The same
        # label across inputs merges into one combined index list -- reserved
        # labels included, by the same rule, because they are the same thing.
        regions: Dict[str, List[int]] = {}
        annotations: Dict[str, AtomChannel] = {}
        atom_offset = 0
        offset = 0
        for s in structures:
            elements.extend(s.elements)
            atom_names.extend(s.atom_names)
            residue_names.extend(s.residue_names)
            chain_ids.extend(s.chain_ids)
            positions.append(s.positions)
            ids = s.residue_ids
            if renumber_residues and ids:
                this_offset = offset - (min(ids) - 1)
                residue_ids.extend(i + this_offset for i in ids)
                offset = max(residue_ids)
            else:
                residue_ids.extend(ids)
            for label, idxs in s.regions.items():
                regions.setdefault(label, []).extend(
                    i + atom_offset for i in idxs
                )
            # Extensible annotation channels re-index the same way (§ 2.1):
            # offset this input's atom indices, then union by channel name.
            if s.annotations:
                off = {i: i + atom_offset for i in range(s.n_atoms)}
                annotations = _merge_annotations(
                    annotations, _remap_annotations(s.annotations, off))
            atom_offset += s.n_atoms
        # WHO SUPPLIES EACH NON-ATOM FIELD -- `model/structure.md` § 2.2b.
        # The cell and a stated offset come from whoever STATES a cell, because a
        # lattice is the one thing a fragment can supply that a cell-less
        # canvas lacks.  `axis_kind`, `vacuum` and `info` come from the first
        # input either way: they are facts OF the canvas, equally true of a
        # structure that states no lattice, so a fragment arriving with a box
        # must not restate them.  Both halves matter and they point opposite
        # ways -- taking the whole block from the cell-carrier replaced a
        # typed 8 A vacuum with (0,0,0) and turned isolated axes crystalline;
        # taking none of it threw away the only lattice in play.
        #
        # The merged box is not made to fit: `concat` cannot infer a lattice,
        # so atoms outside the adopted cell are left for `cell.check` to
        # report as `cell.unfittable`.  That is the stated outcome (§ 2.2b),
        # not a loss to paper over.
        base = next((s for s in structures if s.cell is not None), None)
        first = structures[0]
        lattice = first._carry_nonatom()
        if base is not None and base is not first:
            _box = base._carry_nonatom()
            lattice["cell"] = _box["cell"]
            lattice["engine_offset"] = _box["engine_offset"]
            lattice["offset_by"] = _box["offset_by"]
        # `info` IS NOT THE LATTICE'S.  The recorded contract belongs to the
        # one being appended TO, which is the first, cell or no cell.
        lattice["info"] = (_copy.deepcopy(first.info) if first.info else {})
        return cls(
            elements      = elements,
            positions     = np.vstack(positions),
            atom_names    = atom_names,
            residue_ids   = residue_ids,
            residue_names = residue_names,
            chain_ids     = chain_ids,
            title         = title,
            regions       = regions,
            annotations   = annotations,
            **lattice,
        )


#: WHAT THIS MODULE NEEDS BESIDE IT in a job's bundle -- the modules it
#: imports there by their bare names (`runwrap.bundle_members`).
TRAVELS_WITH = ("molbuilder.atom_permutation",
                "molbuilder.engine_atom_index",
                "molbuilder.persist",
                "molbuilder.structure_pair",
                "molbuilder.units")
