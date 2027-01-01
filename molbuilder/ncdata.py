"""THE DATA-FILE FRAMEWORK -- the variable record, the one writer, the one door
and the tables every NetCDF file molbuilder writes or opens shares
(`model/datafiles.md`; every name each file holds, with what it is, is its
catalogue, § 9 there; each file's science, its chapter's).

MODULE  ncdata (L2 by the index, `architecture.md`; it imports only numpy,
        netCDF4, the units table (`units`) and L1's engine_table, persist,
        atom_permutation and structure, as it travels beside a job)
ROLE    :class:`Var` -- one variable: its dimensions, its kind (given, raw,
        derived, state, coordinate), its units, its words; :data:`AXES` --
        every axis of every data file, one name for one concept, which
        :func:`check_axes` holds every group to (`model/datafiles.md` § 2a);
        :func:`scf_history_vars` / :func:`scf_history_values` -- an SCF
        history, one layout in every file: its count (:func:`scf_cycles_var`,
        the one declaration of a count of SCF rows) and the columns its
        engine declares (§ 3a);
        :func:`check_said`, which holds every variable to the units
        table (§ 2c; its home `units`, molbuilder's one list); :func:`state`
        -- the file's own title, schema, molbuilder version and source
        (§ 2b); :func:`empty` --
        the array a variable starts as, its fill stated; :func:`write_group`
        -- a group's dimensions and variables written from a table of
        :class:`Var`, each with its attributes and its CF ``coordinates``,
        the atom axis given as its atom index map, a group's title with
        them; :func:`in_memory` / :func:`as_bytes` -- the file built in
        memory and handed to the one atomic writer (`persist.write_bytes`)
        once it states itself; :func:`copy_stated` -- a record's facts
        onto a file's grid, each at its record key (:func:`stated`, a
        dotted key a path), a gap inside a value its variable's fill, and
        :func:`put_at_key` its reader's way back; :func:`json_attrs` -- the
        attributes that hold a record, as JSON text, read back by
        :func:`unjson_attrs` and by :func:`read_file`, a file whole;
        :func:`reading` -- the one
        door every NetCDF file molbuilder opens goes through, one access and
        one handle at a time under :data:`NC_LOCK` (:class:`OpenedTwice` a
        file opened again inside its own access); :func:`read_variables` /
        :func:`read_atom_index_map` -- a group's variables and the map of its
        atom axis, read back; :func:`as_tables` -- a data file as long CSV
        tables and a README, every word the file's own; :class:`Exported`
        -- an export's one shape, the data files or their tables
USED-BY a calculation's runs and their steps (`stepsdata`), the transport data file (`transport.datafile`: written and read) and
        the exports (`transport.export`, `spectra.export`,
        `optimization.export`, a chart's `chartdata`, the route
        `web/blueprints/results.py` and `jobset export`); the vibration result's
        data file (`spectra.datafile`), its Raman and optical parts
        (`spectra.raman`, `spectra.optical_data`), beside the job in both bundles
        (`runwrap.members`); a
        TBtrans data file and its digest (`parse.engines.tbtrans_nc`); a
        relaxation's ``.MD.nc`` (`parse.engines.siesta_mdnc`) and SIESTA's
        SCF columns (`parse.engines.siesta_grammar`); the atom index
        map's reader of a data file (`atom_index`); a frame set's weights
        and average in the transport data file (`frame_average`)

**Encoding, so a round trip is exact**: a number's fill is NaN, a text's the
empty string, an integer's its stated fill; a boolean is an ``int8`` with
``flag_values 0 1`` (:func:`flag`); an empty list is a dimension of length
0; a nested dict is JSON text (:func:`json_attr`, read back by
:func:`unjson_attr`).  Imports netCDF4 at load:
a job whose environment lacks it stops here, before the expensive part
(`engines/vibration.md` § 6.10, part 6).
"""
from __future__ import annotations

import contextlib
import json
import threading
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import netCDF4
import numpy as np

try:                                        # inside molbuilder
    from . import engine_table as _engines
except ImportError:                         # beside a job: it travels too
    import engine_table as _engines  # type: ignore[no-redef]

# TWO WAYS, because this module travels beside the job.
try:                                        # inside molbuilder
    from .persist import (RESULT_WRITTEN_BY, SchemaMismatch, by_key,
                          file_label, key_places)
    from .structure import Structure
    from .atom_permutation import (ATOM_INDEX_BASE, FIELD_BASE, FIELD_ENGINE,
                                   FIELD_LISTED_BY, FIELD_USER, FIELD_WHY,
                                   AtomIndexMap)
    from .persist import json_safe
except ImportError:                         # beside a job, in a bundle
    from persist import (RESULT_WRITTEN_BY,  # type: ignore[no-redef]
                         SchemaMismatch, by_key, file_label, key_places)
    from structure import Structure  # type: ignore[no-redef]
    from atom_permutation import (  # type: ignore[no-redef]
        ATOM_INDEX_BASE, FIELD_BASE, FIELD_ENGINE, FIELD_LISTED_BY,
        FIELD_USER, FIELD_WHY, AtomIndexMap)
    from persist import json_safe  # type: ignore[no-redef]

#: THE ATOM AXIS's name -- a dimension of this name is given to the writer as
#: its atom index map, never a count (`model/atom-index.md` § 5.2, F6).
ATOM_AXIS = "atom"


@dataclass(frozen=True)
class Var:
    """One variable of the file: its ``name``, its dimensions, its ``kind``
    (``coordinate``, ``given``, ``raw`` -- as an engine wrote it --,
    ``derived``, ``state``), ``units``, ``long_name``, ``definition`` and,
    for a raw one, ``source`` -- the file it was read from.  A
    ``coordinate`` is a dimension's own values, named as the dimension (a
    NetCDF coordinate variable).  An ``auxiliary`` variable labels the
    points of its one dimension, of the kind its value is (``given``,
    ``raw``) -- each variable over that dimension names it in its CF
    ``coordinates`` attribute, so a NetCDF reader opens it as a
    coordinate (`model/datafiles.md` § 2).  ``fill`` is an integer variable's fill value, where a cell
    can be not stated (a flag of a run that did not run: neither 0 nor 1);
    a number's is NaN, a text's the empty string.  A boolean variable is
    an ``int8`` with ``flag=True``: ``flag_values 0 1`` beside it.  A
    variable whose VALUES are atom indices -- a subset of the atoms, the
    atom each orbital is on -- is ``atom_index=True``: they count by the
    file's atom index map, and its attribute says so
    (`model/atom-index.md` § 5).  A text variable whose every value is a record
    -- a JSON list or object -- is ``json=True``: its attribute ``content``
    says ``json``, and the one reader hands it over as the record
    (`model/datafiles.md` § 3a)."""
    name: str
    dims: Tuple[str, ...]
    kind: str
    units: str
    long_name: str
    definition: str
    source: str = ""
    dtype: Any = "f8"
    auxiliary: bool = False
    fill: Any = None
    flag: bool = False
    atom_index: bool = False
    json: bool = False
    #: The record key the value is written from and read back to, where it
    #: is not the name -- a file's names follow its rules (§ 2a rule 2), a
    #: record's keys its own contract (`model/datafiles.md` § 9); a dotted
    #: key a path through the record's nested blocks (``negf.contour.poles``).
    key: str = ""


#: The map's two columns as variables on the atom axis -- labels of its
#: points, so a NetCDF reader opens them as coordinates.
_MAP_VARS = (
    Var(FIELD_USER, (ATOM_AXIS,), "given", "1", "the atom's user index",
        "its index in the structure the user built or cited, from 0 -- the "
        "structure's own view numbers it user index + 1 "
        "(model/atom-index.md § 5.1)", dtype="i4", auxiliary=True),
    Var(FIELD_ENGINE, (ATOM_AXIS,), "given", "1",
        "the atom's engine index",
        "its index in the order the engine ran -- its deck's, from 0 "
        "(model/atom-index.md § 5.1)", dtype="i4", auxiliary=True),
)


@dataclass(frozen=True)
class Axis:
    """One axis of the data files (`model/datafiles.md` § 2a): its name,
    what its points are, and its coordinate's units -- ``1`` an index, the
    empty string labels -- and, for an axis every file means one way, its
    coordinate whole (:func:`coordinate`): its ``definition`` and, where
    its points are fixed, their ``labels``."""
    name: str
    points: str
    units: str
    definition: str = ""
    labels: Tuple[str, ...] = ()


#: EVERY AXIS OF EVERY DATA FILE, one name for one concept
#: (`model/datafiles.md` § 2a, its rows in its order): the one writer
#: refuses a dimension that is not one of them, and one without its
#: coordinate.  A new axis is a row here and there, in the change that first
#: writes it.
AXES: Dict[str, Axis] = {a.name: a for a in (
    Axis(ATOM_AXIS, "the atoms", "1",
         "the atom's index by the file's atom index map, from 0 -- which "
         "index the file is listed by is its atoms_listed_by; both indices "
         "beside it (model/atom-index.md § 5.1)"),
    Axis("free_atom", "the atoms a vibration moves", "1"),
    # A MATRIX'S COLUMNS OF ITS ROWS' CONCEPT, an axis of their own, named by
    # what they are of (`model/datafiles.md` § 2a rule 1): a variable never
    # runs over one axis twice.
    Axis("force_free_atom", "the atoms a vibration moves, as the atoms a "
         "force acts on -- the force constants' columns", "1"),
    Axis("force_xyz", "a Cartesian component of that force -- the force "
         "constants' columns", "", "x, y, z: the component of the force",
         ("x", "y", "z")),
    Axis("field_xyz", "a Cartesian component of the field a polarizability "
         "answers -- its columns", "", "x, y, z: the component of the field",
         ("x", "y", "z")),
    Axis("device_atom", "the atoms of TranSIESTA's device region", "1"),
    Axis("atom_bound", "each atom's first orbital, and one past the last",
         "1"),
    Axis("device_orbital", "the device region's orbitals", "1"),
    Axis("orbital", "the junction's basis orbitals, the device run's order",
         "1"),
    Axis("xyz", "a Cartesian component", "", "x, y, z",
         ("x", "y", "z")),
    Axis("cell_vector", "the cell's three vectors", "",
         "a, b, c: the cell's rows", ("a", "b", "c")),
    Axis("reciprocal_vector", "the reciprocal cell's three vectors", "",
         "b1, b2, b3: the reciprocal cell's rows, 2 pi times the inverse "
         "cell's columns", ("b1", "b2", "b3")),
    Axis("kpoint", "the k-points a reading averaged over", "1"),
    Axis("frame", "a frame set's frames", "1",
         "the frame's index, counted from 0: one geometry of the file's "
         "sequence of them"),
    Axis("bias_v", "the voltages computed", "V"),
    Axis("iv_bias_v", "the I-V's voltages", "V"),
    Axis("energy_ev", "energy relative to the device's Fermi level, the "
         "zero TBtrans measures from", "eV",
         "E - E_F, E_F the device's Fermi level, which TBtrans subtracts "
         "-- the leads' common Fermi level at 0 V; under a bias V the left "
         "lead's chemical potential sits at +V/2 on this axis and the "
         "right's at -V/2"),
    Axis("spin", "spin channels", "",
         "a spin channel: unpolarized, the one channel of a calculation "
         "that is not spin-polarized, or up and down"),
    Axis("lead", "the two leads", "",
         "a lead of the junction, by the name TranSIESTA and TBtrans give "
         "it"),
    Axis("region", "molbuilder's regions of the junction", ""),
    Axis("eigenchannel", "transmission eigenchannels", "1",
         "counted from 0, as TBtrans orders them"),
    Axis("scf_cycle", "an SCF's rows", "1",
         "an SCF row's index, from 0, in the order the engine printed the "
         "rows; past the SCF's own count, its scf_cycles, the fill"),
    Axis("charge_part", "TranSIESTA's charge columns", ""),
    Axis("mode", "vibrational modes", "1",
         "the mode's 1-based index in the vibration result, ascending "
         "frequency (its index_1based)"),
    Axis("removed", "the rigid motions removed", "1"),
    Axis("mo", "molecular orbitals", "1"),
    Axis("probed_mode", "the modes the electronic-structure probe ran on",
         "1"),
    Axis("window", "an orbital's place in the probe's window", "1"),
    Axis("degenerate_set", "a vibration's sets of modes of one frequency",
         "1"),
    Axis("set_member", "a mode's place in its degenerate set", "1"),
    Axis("node", "the nodes of a probed mode's state the probe computed at",
         "1"),
    Axis("temperature_k", "the thermochemistry's temperatures, and the "
         "modes' own", "K"),
    Axis("fc_step", "a SIESTA force-constant run's steps", "1"),
    Axis("photon_energy_ev", "the light's energy, hbar*omega", "eV"),
    Axis("run", "a calculation's runs", ""),
    Axis("step", "those runs' steps, run by run", "1"),
    Axis("voigt", "a stress tensor's six components", ""),
    Axis("curve", "a chart's curves of one tag", "1"),
    Axis("curve_point", "a curve's points", "1"),
)}


def coordinate(axis: str, *, more: str = "", source: str = "") -> "Var":
    """THE COORDINATE OF AN AXIS MORE THAN ONE FILE RUNS OVER -- the atoms
    by the file's map, a Cartesian component, a cell vector, a frame, an
    energy, a spin channel, a lead, an eigenchannel, a mode, an SCF row --
    made from its row of
    :data:`AXES` (`model/datafiles.md` § 3a): its meaning the row's, once;
    ``more`` what the file adds of where its points come from, and
    ``source`` the file a raw one was read from.  Its type is the row's
    units' (§ 2a): ``1`` an index, the empty string labels, a unit a
    number."""
    row = AXES[axis]
    if not row.definition:
        raise ValueError(f"axis {axis}'s coordinate is its file's own: its "
                         f"row states no definition (model/datafiles.md 3a)")
    return Var(axis, (axis,), "coordinate", row.units, row.points,
               f"{row.definition}; {more}" if more else row.definition,
               source=source,
               dtype=("i4" if row.units == "1" else str if row.units == ""
                      else "f8"))


def scf_cycles_var(over: Tuple[str, ...], *, whose: str, prefix: str = "",
                   key: Optional[str] = None) -> "Var":
    """HOW MANY SCF ROWS ``whose`` SCF HOLDS, at each point of ``over`` --
    one declaration wherever a file counts an SCF's rows, its history beside
    it (:func:`scf_history_vars`) or alone (the optical calls'); ``key`` the
    record key of a file that keeps them."""
    return Var(f"{prefix}scf_cycles", tuple(over), "state", "1",
               f"how many SCF rows {whose} holds",
               "each row its output printed that its reader read -- a row "
               "whose values do not read as numbers is not among them; where "
               "the rows are held, a row past it the fill; -1 where none "
               "ran, 0 being a count",
               dtype="i4", fill=-1, key=key)


def scf_history_vars(columns, over: Tuple[str, ...], *, whose: str,
                     source: str, prefix: str = "") -> Tuple["Var", ...]:
    """AN SCF HISTORY, ONE LAYOUT IN EVERY FILE (`model/datafiles.md` § 3a):
    ``scf_cycles`` -- how many rows ``whose`` SCF holds, at each point of
    ``over`` -- and a variable per column its engine declares over ``over``
    and ``scf_cycle`` (``columns``, the engine table's ``scf_columns``:
    ``(key, name, kind, units, long name, definition, dtype, fill)``),
    ``source`` the output its rows were read from, each column's key the
    record key it is written from; ``prefix`` scopes the names while a
    writer holds several owners' histories in one table before it writes
    each in its own group (the transport file's ``rung_``, ``device_``)."""
    over = tuple(over)
    return (scf_cycles_var(over, whose=whose, prefix=prefix),
            *(Var(f"{prefix}{name}", over + ("scf_cycle",), kind, units,
                  long_name, definition, source=source, dtype=dtype,
                  fill=fill, key=key)
              for (key, name, kind, units, long_name, definition, dtype,
                   fill) in columns))


def scf_history_values(values: Mapping[str, Any], columns, rows,
                       at: Tuple[int, ...], *, prefix: str = "") -> None:
    """One SCF's ``rows`` into the variables :func:`scf_history_vars` made,
    at ``at`` on its ``over``: how many, and each row's value under its
    column's key -- a value the row does not state stays the fill."""
    values[f"{prefix}scf_cycles"][at] = len(rows)
    for c, row in enumerate(rows):
        for (key, name, *_rest) in columns:
            if row.get(key) is not None:
                values[f"{prefix}{name}"][at + (c,)] = row[key]


def axis_values(axis: str, size: int) -> np.ndarray:
    """An axis's coordinate values (:func:`coordinate`): its fixed labels,
    else its points counted from 0."""
    row = AXES[axis]
    if row.labels:
        return np.asarray(row.labels, dtype=object)
    return np.arange(int(size))


#: ONE SPELLING FOR EACH UNIT and each unit as a name spells it
#: (`model/datafiles.md` § 2c) -- molbuilder's one list of units, kept in
#: `units` so a structure's rows read it too: the writer refuses a number in
#: another spelling, and each file states the meanings of the units it uses
#: (``unit_meanings``).
try:                                        # inside molbuilder
    from .units import UNIT_IN_NAME, UNITS, unit_of_name
except ImportError:                         # beside a job, in a bundle
    from units import (UNIT_IN_NAME, UNITS,  # type: ignore[no-redef]
                       unit_of_name)


def check_said(var: Var) -> None:
    """A VARIABLE SAYS WHAT IT IS (`model/datafiles.md` § 2): its long name
    and its definition stated; a raw one where it was read from; a number in
    one of :data:`UNITS`' spellings (``1`` where it has no unit), its name
    ending with that unit as a name spells it (:data:`UNIT_IN_NAME` -- never
    its inverse, ``_per_ev`` for eV); a text with no unit -- else refused,
    naming the variable."""
    if not var.long_name.strip() or not var.definition.strip():
        raise ValueError(
            f"variable {var.name} states no "
            f"{'long_name' if not var.long_name.strip() else 'definition'}: "
            f"every value says what it is (model/datafiles.md 2)")
    if var.kind == "raw" and not var.source.strip():
        raise ValueError(
            f"variable {var.name} is raw and states no source: a raw value "
            f"names where it was read from (model/datafiles.md 2)")
    if var.dtype is str:
        if var.units:
            raise ValueError(
                f"variable {var.name} is text and states the unit "
                f"{var.units!r}: a text has no unit (model/datafiles.md 2c)")
    elif var.units not in UNITS:
        raise ValueError(
            f"variable {var.name} states the unit {var.units!r}, which is "
            f"not a spelling of model/datafiles.md 2c (units.UNITS): one "
            f"spelling for each unit, '1' for none")
    elif UNIT_IN_NAME[var.units] and unit_of_name(var.name) != var.units:
        # THE UNIT A NAME CARRIES, by the one reader of a name's ending
        # (`units.unit_of_name`), a structure's rows' too.
        carried = unit_of_name(var.name)
        raise ValueError(
            f"variable {var.name} states the unit {var.units!r}, and its name "
            + ("ends in no unit" if carried is None else
               f"ends in _{UNIT_IN_NAME[carried]}, {carried!r}")
            + f": a name ends with its unit as model/datafiles.md 2c spells "
              f"it in a name, _{UNIT_IN_NAME[var.units]}")


def check_axes(dims: Mapping[str, Any], variables: Sequence[Var]) -> None:
    """EVERY AXIS A ROW OF :data:`AXES`, WITH ITS COORDINATE
    (`model/datafiles.md` § 2a): each dimension a group creates or its
    variables use is one of them, and has a coordinate of its own name among
    the group's variables, in its axis's units -- else refused, naming the
    section where a new axis is added."""
    used = list(dict.fromkeys([*dims, *(d for v in variables
                                         for d in v.dims)]))
    unknown = [d for d in used if d not in AXES]
    if unknown:
        raise ValueError(
            f"axis {', '.join(unknown)} is not an axis of the data files: "
            f"its row is added to model/datafiles.md § 2a and ncdata.AXES "
            f"first")
    coordinate = {v.name: v for v in variables
                  if v.kind == "coordinate" and v.dims == (v.name,)}
    for d in used:
        if d not in coordinate:
            raise ValueError(
                f"axis {d} has no coordinate of its own name: every axis "
                f"has one, so a reader selects by value "
                f"(model/datafiles.md § 2a, rule 3)")
        if coordinate[d].units != AXES[d].units:
            raise ValueError(
                f"axis {d}'s coordinate states units "
                f"{coordinate[d].units!r}; the axis is in "
                f"{AXES[d].units!r} (model/datafiles.md § 2a)")


#: The fill an integer flag takes where a cell is not stated.
FLAG_FILL = -1

#: ONE NETCDF ACCESS AT A TIME IN THIS PROCESS.  The netCDF-C library is not
#: thread-safe and netCDF4 releases the GIL around its calls, so two threads
#: of one server inside it at once can crash the process (netCDF4 1.7's own
#: warning; measured 2026-10-22: a TBtrans data file read by two request
#: threads while two more opened digests segfaulted in 2 of 3 runs).  Every
#: NetCDF open, read and write molbuilder makes holds it -- a TBtrans data
#: file's, through sisl, one k-point at a time (`parse.engines.tbtrans_nc`);
#: a relaxation's ``.MD.nc`` (`parse.engines.siesta_mdnc`); the transport
#: and vibration data files -- so a long reading lets the page's other
#: requests in between.  Reentrant: a reader asks another.
NC_LOCK = threading.RLock()


def size_of(dim) -> int:
    """A dimension's size as ``dims`` gives it: a count, or -- the atom
    axis -- its atom index map's atom count."""
    return dim.n_atoms if isinstance(dim, AtomIndexMap) else int(dim)


def empty(var: Var, dims: Mapping[str, Any]) -> np.ndarray:
    """The array ``var`` starts as, over ``dims``: every cell its fill."""
    shape = tuple(size_of(dims[d]) for d in var.dims)
    if var.json:
        return np.full(shape, None, dtype=object)
    if var.dtype is str:
        return np.full(shape, "", dtype=object)
    if var.dtype in ("i1", "i2", "i4", "i8"):
        fill = (FLAG_FILL if var.flag and var.fill is None
                else 0 if var.fill is None else var.fill)
        return np.full(shape, fill, dtype=var.dtype)
    return np.full(shape, np.nan)


def flag(value: Optional[bool]) -> int:
    """A boolean as the file states it: 1, 0, or :data:`FLAG_FILL` for
    not stated."""
    return FLAG_FILL if value is None else int(bool(value))


def unflag(value) -> Optional[bool]:
    """:func:`flag` read back."""
    v = int(value)
    return None if v == FLAG_FILL else bool(v)


def number_attr(value) -> float:
    """A nullable number as the file holds it: NaN where the record states
    none."""
    return float("nan") if value is None else float(value)


def unnumber_attr(value) -> Optional[float]:
    """:func:`number_attr` read back."""
    v = float(value)
    return None if np.isnan(v) else v


def json_attr(value) -> str:
    """A nested block as an attribute: its JSON text, a number JSON cannot
    hold the null every reader takes (`persist.json_safe`), every character
    as written."""
    return json.dumps(json_safe(value), ensure_ascii=False, allow_nan=False,
                      sort_keys=False)


def unjson_attr(text) -> Any:
    """:func:`json_attr` read back: the block its JSON text holds, a number
    the writer could not hold ``None``."""
    return json.loads(str(text))


def json_attrs(attrs: Mapping[str, Any], names: Sequence[str]
               ) -> Dict[str, Any]:
    """``attrs`` as a group states them: each of ``names`` -- an attribute
    that holds a record, its file's declared list -- as its JSON text
    (:func:`json_attr`), every other as given; read back by
    :func:`unjson_attrs` -- :func:`read_file`'s too -- given the same
    ``names``."""
    return {k: json_attr(v) if k in names else v for k, v in attrs.items()}


def unjson_attrs(attrs: Mapping[str, Any], names: Sequence[str]
                 ) -> Dict[str, Any]:
    """:func:`json_attrs` read back: each of ``names`` the block its JSON
    text holds (:func:`unjson_attr`), every other as the file holds it."""
    return {k: unjson_attr(v) if k in names else v for k, v in attrs.items()}


def write_group(group, dims: Mapping[str, Any], variables: Sequence[Var],
                values: Mapping[str, np.ndarray], *,
                title: Optional[str] = None) -> None:
    """``dims`` created on ``group`` (a dataset or a group) -- a group of the
    file its ``title``, one sentence of what it holds (`model/datafiles.md`
    § 2b); the root's is the file's own statement's (:func:`state`) -- and every
    variable of ``variables`` written from ``values[name]`` with its
    attributes -- ``kind``, ``units`` (a number's), ``long_name``, ``definition``, its
    ``source`` where raw, ``flag_values`` where a flag, ``atom_index`` where
    its values are atom indices, and the CF ``coordinates`` naming each
    auxiliary coordinate along its dimensions.  Numbers are compressed; the
    fill value is said.

    **The atom axis is given as its atom index map**, never a count
    (`model/atom-index.md` § 5.2, F6): its fields are stated from it --
    ``atoms_listed_by`` and ``atom_index_base`` as the group's attributes, each
    column it knows as a variable on the axis -- and an axis given as a bare
    number is refused, as is a map whose atom count is not the axis's.  **Every
    axis is a row of** :data:`AXES` **with its coordinate**
    (:func:`check_axes`); **every variable says what it is**
    (:func:`check_said`)."""
    if group.parent is None:
        if title is not None:
            raise ValueError("the file's own title is its root statement's "
                             "(ncdata.state, model/datafiles.md 2b)")
    elif not str(title or "").strip():
        raise ValueError("a group states what it holds -- its title "
                         "(model/datafiles.md 2b)")
    else:
        group.setncattr("title", str(title))
    check_axes(dims, variables)
    for var in variables:
        check_said(var)
    # NO VARIABLE SHADOWS AN AXIS ITS GROUP'S ENCLOSING GROUPS DEFINE: a tree
    # reader (xarray's DataTree) hands the inherited axis in its place, the
    # value lost without an error -- one name, one concept
    # (`model/datafiles.md` § 2a, rule 1).
    inherited: set = set()
    above = group.parent
    while above is not None:
        inherited |= set(above.dimensions)
        above = above.parent
    shadowing = [v.name for v in variables
                 if v.name in inherited and v.dims != (v.name,)]
    if shadowing:
        raise ValueError(
            f"variable {', '.join(shadowing)} has the name of an axis an "
            f"enclosing group defines, which a tree reader shows in its "
            f"place: one name, one concept (model/datafiles.md § 2a, rule 1)")
    atoms = dims.get(ATOM_AXIS)
    if atoms is not None and not isinstance(atoms, AtomIndexMap):
        raise ValueError(
            "the atom axis is given as its atom index map, never a count: a "
            "file says which index its atoms are listed by "
            "(model/atom-index.md § 5)")
    if atoms is not None:
        stated = atoms.to_dict()
        group.setncatts({FIELD_LISTED_BY: stated[FIELD_LISTED_BY],
                         FIELD_BASE: np.int32(ATOM_INDEX_BASE),
                         # WHY A COLUMN IS NOT WRITTEN, where one is not (F1).
                         **({FIELD_WHY: stated[FIELD_WHY]}
                            if FIELD_WHY in stated else {})})
        columns = [v for v in _MAP_VARS if v.name in stated]
        variables = tuple(variables) + tuple(columns)
        values = {**values, **{v.name: np.asarray(stated[v.name], dtype="i4")
                               for v in columns}}
    for name, size in dims.items():
        group.createDimension(name, size_of(size))
    auxiliary = [a for a in variables if a.auxiliary]
    for var in variables:
        # THE FILL VALUE, said: NaN for a number, the variable's own for an
        # integer that can be not stated; compressed unless text.
        if var.dtype is str:
            kw: Dict[str, Any] = {}
        else:
            kw = {"zlib": True, "complevel": 4}
            if var.dtype not in ("i1", "i2", "i4", "i8"):
                kw["fill_value"] = np.nan
            elif var.flag and var.fill is None:
                kw["fill_value"] = FLAG_FILL
            elif var.fill is not None:
                kw["fill_value"] = var.fill
        nc = group.createVariable(var.name, var.dtype, var.dims, **kw)
        # THE LABELS OF ITS POINTS, named for a NetCDF reader (CF
        # `coordinates`): every auxiliary coordinate along its dimensions.
        labels = ([] if var.kind == "coordinate" or var.auxiliary else
                  [a.name for a in auxiliary if a.dims[0] in var.dims])
        nc.setncatts({"kind": var.kind,
                      **({} if var.dtype is str else {"units": var.units}),
                      "long_name": var.long_name,
                      "definition": var.definition,
                      **({"source": var.source} if var.source else {}),
                      **({"flag_values": np.array([0, 1], dtype="i1"),
                          "flag_meanings": "no yes"} if var.flag else {}),
                      # ITS VALUES ARE ATOM INDICES, counting by the file's
                      # atom index map (`model/atom-index.md` § 5.1).
                      **({"atom_index": np.int8(1)} if var.atom_index
                         else {}),
                      # A RECORD HELD AS TEXT says so (§ 3a).
                      **({"content": "json"} if var.json else {}),
                      **({"coordinates": " ".join(labels)} if labels
                         else {})})
        data = values[var.name]
        if var.json:
            # A RECORD, written as its JSON text; not stated, the fill --
            # the empty text (§ 3a).  The reader hands it back as it was.
            data = np.asarray(
                ["" if r is None else json_attr(r)
                 for r in np.asarray(data, dtype=object).ravel()],
                dtype=object).reshape(np.shape(data))
        if data.size:
            nc[...] = data


#: The files an access holds open now, in this process -- the door's own
#: check that no file is opened a second time inside one access.
_OPEN: "set" = set()


class OpenedTwice(Exception):
    """A file opened again inside its own access -- a mistake in the code,
    never a file that does not read, so no reader's refusal swallows it."""


@contextlib.contextmanager
def reading(path, *, sile: bool = False, data: Optional[bytes] = None):
    """THE ONE DOOR FOR EVERY NETCDF FILE molbuilder opens
    (`model/datafiles.md` § 4): ``with reading(path) as ds:`` -- the process's
    one lock held (:data:`NC_LOCK`), the file opened read-only -- a
    ``netCDF4.Dataset``, or with ``sile`` a sisl sile, for an engine's own
    file sisl reads (a TBtrans ``.TBT.nc``) -- and closed before the lock is
    released.  **No handle outlives its access**, so molbuilder's process
    never holds two handles on one file: the netCDF-C/HDF5 libraries crash a
    process that opens a file again after a second handle on it read a text
    variable and closed (measured 2026-10-23, netCDF-C 4.10.1, HDF5 2.2.0),
    and a door that never makes a second handle cannot reach it.  A file
    opened again inside its own access is refused by name -- the one
    mistake the door can see.  Nothing is read but what the reader reads;
    a long reading is a series of accesses.  ``data``, the file's bytes
    already in hand, is opened from memory -- the one read a caller hashes
    is the one it reads."""
    if data is not None and sile:
        raise ValueError("a sisl sile is read from its file, not from bytes")
    key = str(Path(path).resolve())
    with NC_LOCK:
        if key in _OPEN:
            raise OpenedTwice(
                f"{Path(path).name} is opened again inside its own access -- "
                f"one handle a file in this process (model/datafiles.md 4)")
        _OPEN.add(key)
        try:
            if sile:
                import sisl
                handle = sisl.get_sile(str(path))
            else:
                handle = (netCDF4.Dataset(Path(path).name, mode="r",
                                          memory=data)
                          if data is not None
                          else netCDF4.Dataset(str(path), mode="r"))
            try:
                yield handle
            finally:
                handle.close()
        finally:
            _OPEN.discard(key)


def in_memory(name: str) -> "netCDF4.Dataset":
    """A NetCDF-4 dataset built in memory, to be handed to the one atomic
    writer as bytes (:func:`as_bytes`)."""
    return netCDF4.Dataset(name, "w", memory=4096, format="NETCDF4")


#: The conventions every data file follows (`model/datafiles.md` § 2c).
CONVENTIONS = "CF-1.8"

#: WHAT A FILE'S ROOT STATES OF ITSELF, beside its title (§ 2b): which file it
#: is, the molbuilder that wrote it, and how its data were made.
ROOT_FACTS = ("schema", RESULT_WRITTEN_BY, "source")


def state(ds, *, title: str, schema: str, molbuilder_version: str,
          engine: Optional[str] = None, engine_version: Optional[str] = None,
          computed_in: Optional[str] = None,
          derived_from: Optional[str] = None) -> None:
    """THE FILE'S OWN FACTS on its root (`model/datafiles.md` § 2b, § 3a):
    its ``title`` -- one sentence of what it holds --, its ``schema``, the
    ``molbuilder_version`` that wrote it, its ``source`` in ONE SENTENCE --
    *derived from* ``derived_from``, and *computed by* the ``engine`` (its
    name, said in the engine table's words, `engine_table.Engine.words`) at
    its ``engine_version`` *in* ``computed_in``, the attribute
    ``engine_version`` beside it -- one or both, a view derived from files
    an engine computed both -- and the ``Conventions`` it follows; one not
    stated is refused, naming it."""
    if not engine and not derived_from:
        raise ValueError("a data file states what computed it or what it "
                         "was derived from (model/datafiles.md 3a)")
    said = [f"derived from {derived_from}"] if derived_from else []
    if engine:
        said.append(" ".join(w for w in (
            "computed by", _engines.engine(engine).words,
            engine_version or "-- its version not stated by its output --",
            f"in {computed_in}" if computed_in else "") if w))
        ds.setncattr("engine_version", str(engine_version or ""))
    source = "; ".join(said)
    facts = {"title": title, "schema": schema,
             RESULT_WRITTEN_BY: molbuilder_version, "source": source}
    missing = [k for k, v in facts.items() if not str(v or "").strip()]
    if missing:
        raise ValueError(f"a data file states its {', '.join(missing)} "
                         f"(model/datafiles.md 2b)")
    ds.setncatts({**{k: str(v) for k, v in facts.items()},
                  "Conventions": CONVENTIONS})


def key_of(var: "Var") -> str:
    """The record key ``var`` is written from: its ``key``, else its name."""
    return var.key or var.name


def stated(record: Mapping, var: "Var") -> Any:
    """The value ``record`` states for ``var`` -- at its record key
    (:func:`key_of`), a dotted key a path through the record's nested blocks
    -- ``None`` where it states none."""
    at: Any = record
    for part in key_of(var).split("."):
        if not isinstance(at, Mapping) or at.get(part) is None:
            return None
        at = at[part]
    return at


def put_at_key(record: Dict[str, Any], var: "Var", value: Any) -> None:
    """``value`` put into ``record`` at ``var``'s record key -- :func:`stated`
    read the other way, a dotted key making the nested blocks it passes
    through: what a reader rebuilding a record from a file's variables asks
    (`model/datafiles.md` § 3a)."""
    *path, last = key_of(var).split(".")
    at = record
    for part in path:
        at = at.setdefault(part, {})
    at[last] = value


def copy_stated(record: Mapping, variables: Sequence["Var"], cell: tuple,
                values: Dict[str, Any]) -> None:
    """A RECORD'S FACTS ONTO A FILE'S GRID (`model/datafiles.md` § 2a rule
    2, § 3): each of ``variables`` given, at ``cell``, the value ``record``
    states at its record key (:func:`stated`) -- a flag 1 or 0 from the
    record's yes or no, a record (``json``) as it is -- one it does not
    state keeping its fill, as each gap inside a value it states does:
    ``None`` at any depth, a number of a row or a row of a table
    (:func:`_put_stated`).  ``values`` start as their fills (:func:`empty`);
    ``cell`` ``()`` is the whole variable.  Which variables a record fills
    is its file's table."""
    for v in variables:
        got = stated(record, v)
        if got is None:
            continue
        if v.flag:
            values[v.name][cell] = int(bool(got))
        elif v.json:
            values[v.name][cell] = got
        else:
            _put_stated(values[v.name], cell, got)


def _put_stated(at: np.ndarray, cell: tuple, value: Any) -> None:
    """``value`` into ``at`` at ``cell``, each gap in it -- ``None`` at any
    depth -- left as the cell's fill: a value holding no gap written whole,
    one holding one part by part, an empty list onto a cell of no points
    nothing."""
    if value is None:
        return
    if isinstance(value, (list, tuple)) and not value and not np.size(at[cell]):
        return              # an empty list onto an axis of no points
    if isinstance(value, (list, tuple)) and _holds_gap(value):
        for i, part in enumerate(value):
            _put_stated(at, cell + (i,), part)
        return
    at[cell] = value


def _holds_gap(value: Sequence) -> bool:
    """Whether ``value`` holds ``None`` at any depth."""
    return any(part is None or (isinstance(part, (list, tuple))
                                and _holds_gap(part)) for part in value)


def groups(group, path: str = ""):
    """``group`` and every group below it, each with its path -- ``""`` the
    root, ``points/v0.2`` below it: the one walk of a file's groups
    (`model/datafiles.md` § 3a)."""
    yield path, group
    for name, g in group.groups.items():
        yield from groups(g, f"{path}/{name}" if path else name)


@contextlib.contextmanager
def opened(path, *, error, data: Optional[bytes] = None):
    """A FILE OPENED AS A DATA FILE through the one door (:func:`reading`,
    § 4; ``data`` its bytes already in hand) -- the ``netCDF4.Dataset`` --
    or ``error``, a class carrying `persist.FileRefused`, where what was
    named is no data file (`model/datafiles.md` § 3a): a folder, said with
    the path as given, so a person sees which; a file that does not open as
    NetCDF -- another format, or one cut short -- naming what the NetCDF
    library found (:func:`_not_netcdf`).  A file that is not there stays
    the system's own error.  The one opener every reader of a data file
    asks, through :func:`checked` and :func:`read_file` where it reads one
    family's file, and alone where any file may state what it asks
    (`atom_index`) or a cache keeps only its own layout (a TBtrans data
    file's digest, `parse.engines.tbtrans_nc`)."""
    if data is None and Path(path).is_dir():
        raise error(f"{path} is a folder, not a data file: name the data "
                    f"file in it")
    with contextlib.ExitStack() as access:
        try:
            ds = access.enter_context(reading(path, data=data))
        except OSError as exc:
            if not _not_netcdf(exc):
                raise
            raise error(f"{Path(path).name} does not open as a NetCDF file "
                        f"({exc.strerror}): it is no data file, or one cut "
                        f"short") from None
        yield ds


@contextlib.contextmanager
def checked(path, *, family, error=SchemaMismatch,
            data: Optional[bytes] = None):
    """A DATA FILE OPENED TO BE READ BY KEY (`model/datafiles.md` § 3a,
    `execution/job-contracts.md` § 6.1b) -- opened (:func:`opened`, which
    refuses what is no data file as ``error``) and read by its ``family``
    through the one door, `persist.by_key`, over its outline
    (:func:`_shaped`): its schema the family's, under its name or one it
    was written under before -- another, or none, ``error`` -- its version
    said where it is not the current one, a file below the family's floor
    refused with its way on, each row it is before read as the row says.
    Hands ``(dataset, read)``: ``read`` the outline as `persist.by_key`
    read it, the root's attributes under ``"attrs"`` and each group's under
    its path; the variables' values are the reader's to read from the
    dataset -- so a row on a checked file reads an attribute, or a group;
    a row on a variable's values is a file read whole (:func:`read_file`).
    A variable the family retires reaches the door with its values alone
    (:func:`_retired_read`), so it is said with the value it held
    (`persist.Retired.value_at`; `execution/job-contracts.md` § 6.1b, *The
    words*) -- nothing else is read."""
    with opened(path, error=error, data=data) as ds:
        outline = _shaped(ds, _attrs_of, lambda g: dict.fromkeys(g.variables))
        _retired_read(ds, outline, family)
        read = by_key(outline, family, label=file_label(path), error=error,
                      copy=False)
        yield ds, read


def _retired_read(ds, outline: Dict[str, Any], family) -> None:
    """THE VARIABLES ``family`` RETIRES, read into ``outline`` -- a
    checked file's (:func:`checked`), every other variable named alone --
    each as :func:`read_variables` hands it, found by the family's own walk
    of its key paths (`persist.key_places`); a retired attribute is in the
    outline already."""
    # EACH GROUP'S VARIABLES, by the table the outline holds them in.
    group_of = {id(outline["groups"][where]["variables"]): g
                for where, g in groups(ds)}
    for key in family.retired:
        for held, name, _where in key_places(outline, key):
            if id(held) in group_of:
                held[name] = _variable(group_of[id(held)], name)


def _attrs_of(group) -> Dict[str, Any]:
    """A group's attributes, as written."""
    return {k: group.getncattr(k) for k in group.ncattrs()}


def _shaped(ds, attrs_of, variables_of) -> Dict[str, Any]:
    """WHAT A FAMILY READS A FILE BY (:func:`checked`, :func:`read_file`)
    -- the one shape, ``{"attrs": the root's, "groups": {path: {"attrs",
    "variables"}}}``: every group by its path (:func:`groups`), the root's
    under ``""``, its attributes as ``attrs_of`` reads them, its variables
    as ``variables_of`` does -- by name alone, their values not read, for
    :func:`checked`; read whole, for :func:`read_file`."""
    return {"attrs": attrs_of(ds),
            "groups": {where: {"attrs": attrs_of(g),
                               "variables": variables_of(g)}
                       for where, g in groups(ds)}}


def _not_netcdf(exc: OSError) -> bool:
    """Whether ``exc``, raised opening a file, is the NetCDF library's own
    finding of what the file holds -- *Unknown file format*, an HDF error
    of a file cut short: its status, a negative number (netCDF-C's
    ``nc_strerror`` codes), where the system's own errors -- a file not
    there, not readable -- carry their positive ``errno``."""
    return isinstance(exc.errno, int) and exc.errno < 0


def read_file(path, *, family, error=SchemaMismatch,
              records: Sequence[str] = (), whole: bool = True
              ) -> Dict[str, Any]:
    """A DATA FILE READ BACK WHOLE, by key (`execution/job-contracts.md`
    § 6.1b): opened (:func:`opened`, ``error`` for what is no data file),
    read whole, then read by its ``family`` through the one door,
    `persist.by_key`, as :func:`checked` reads a file -- its schema, its
    version said, its floor, its rows, its keys added -- once: ``{"attrs":
    the root's, "groups": {path: {"attrs", "variables"}}}`` -- every group
    by its path (:func:`groups`), the root's under ``""``, each variable as
    :func:`read_variables` hands it (records decoded, flags as stored), and
    every attribute that holds a record -- the structure a ``/structure``
    states (``structure_json``), each of ``records`` (the file's own list,
    as it wrote them, :func:`json_attrs`) -- as the block it holds.
    ``whole`` false: a reader that takes from it what it reads, and hands
    back no more -- a later molbuilder's file said so (`persist.by_key`)."""
    held = (STRUCTURE_JSON, *records)
    with opened(path, error=error) as ds:
        got = _shaped(ds, lambda g: unjson_attrs(_attrs_of(g), held),
                      read_variables)
    return by_key(got, family, label=file_label(path), error=error,
                  copy=False, whole=whole)


def _check_stated(ds) -> None:
    """THE FILE STATES ITSELF (`model/datafiles.md` § 2b): its root its
    title and :data:`ROOT_FACTS`, every group its title, and no real number
    kept as an attribute -- a quantity is a variable, its unit and meaning
    said; an attribute is text, a count or a flag.  Then the
    meaning of each unit its variables use, ``unit_meanings``."""
    missing = [k for k in ("title", *ROOT_FACTS) if k not in ds.ncattrs()]
    if missing:
        raise ValueError(f"the file states no {', '.join(missing)} "
                         f"(model/datafiles.md 2b)")
    used: Dict[str, str] = {}
    for path, g in groups(ds):
        where = f"/{path}/" if path else "/"
        if not str(g.getncattr("title") if "title" in g.ncattrs()
                   else "").strip():
            raise ValueError(f"group {where} states no title -- what it "
                             f"holds (model/datafiles.md 2b)")
        for k in g.ncattrs():
            v = np.asarray(g.getncattr(k))
            if v.dtype.kind == "f":
                raise ValueError(
                    f"{where} keeps the number {k} as an attribute: a number "
                    f"with a unit is a variable, its unit and meaning said "
                    f"(model/datafiles.md 2)")
        for var in g.variables.values():
            if "units" in var.ncattrs():
                u = str(var.getncattr("units"))
                used[u] = UNITS[u]
    ds.setncattr("unit_meanings", json_attr(dict(sorted(used.items()))))


def as_bytes(ds: "netCDF4.Dataset") -> bytes:
    """The in-memory dataset closed, as the file's bytes -- once it states
    itself (:func:`_check_stated`); one that does not is closed and
    refused, naming what it lacks."""
    try:
        _check_stated(ds)
    except ValueError:
        ds.close()
        raise
    return bytes(ds.close())


def read_atom_index_map(group, *, source: str) -> Optional[AtomIndexMap]:
    """The atom index map ``group`` states of its atom axis
    (`model/atom-index.md` § 5) -- its attributes and columns, read by the
    map's one reader, checked -- or ``None`` where it states none: a file
    written before the rule, which its reader answers by F3."""
    if FIELD_LISTED_BY not in group.ncattrs():
        return None
    d: Dict[str, Any] = {FIELD_LISTED_BY: str(group.getncattr(FIELD_LISTED_BY))}
    if FIELD_BASE in group.ncattrs():
        d[FIELD_BASE] = int(group.getncattr(FIELD_BASE))
    if FIELD_WHY in group.ncattrs():
        d[FIELD_WHY] = str(group.getncattr(FIELD_WHY))
    for name in (FIELD_USER, FIELD_ENGINE):
        if name in group.variables:
            d[name] = [int(i) for i in np.asarray(group.variables[name][...])]
    return AtomIndexMap.from_dict(d, n_atoms=len(group.dimensions[ATOM_AXIS]),
                                  source=source)


def read_variables(group) -> Dict[str, Dict[str, Any]]:
    """Every variable of ``group`` as ``{name: {"dims", "data", "attrs"}}``
    -- its values as a numpy array (the fill value as written; a record's
    the records it holds, its fill ``None``, § 3a), its attributes but the
    fill value."""
    return {name: _variable(group, name) for name in group.variables}


def _variable(group, name: str) -> Dict[str, Any]:
    """The variable ``name`` of ``group`` as :func:`read_variables` hands
    each."""
    group.set_auto_mask(False)
    v = group.variables[name]
    data = np.asarray(v[...])
    attrs = {k: v.getncattr(k) for k in v.ncattrs() if k != "_FillValue"}
    if attrs.get("content") == "json":
        # A RECORD HELD AS TEXT, handed over as the record -- the fill,
        # the empty string, as None (§ 3a).
        data = _records(data)
    return {"dims": tuple(v.dimensions), "data": data, "attrs": attrs}


def values_stated(variable: Mapping[str, Any]) -> Any:
    """What a variable read back (:func:`read_variables`) states -- its
    values as plain numbers, text or records, in its shape -- or ``None``
    where every value is its fill (a number's NaN, a text's empty string, a
    record's ``None``, § 3a): a variable that stated nothing, as a retired
    one a file held is said (`persist.Retired.value_at`)."""
    data = np.asarray(variable["data"])
    for v in data.ravel().tolist():
        if not (v is None or v == "" or (isinstance(v, float) and v != v)):
            return data.tolist()
    return None


def _records(texts: np.ndarray) -> Any:
    """A JSON-text variable's values as the records they hold, in its shape;
    an empty text -- the fill -- ``None``."""
    flat = [unjson_attr(t) if str(t) else None for t in texts.ravel()]
    if texts.ndim == 0:
        return flat[0]
    out = np.empty(len(flat), dtype=object)
    out[:] = flat
    return out.reshape(texts.shape)


def as_tables(data: bytes, name: str) -> Tuple[Dict[str, str], str]:
    """A DATA FILE AS TABLES -- the NetCDF file ``name`` whose bytes are
    ``data``, laid out for a spreadsheet or a script, every word the file's
    own: **one long table per set of axes** in each group, every variable
    over the same dimensions in it, named by them
    (``frame_bias_v_energy_ev.csv``; a group's under its path,
    ``modes/mode.csv``; ``scalars.csv`` for none); one row per point of those
    axes, each axis a column of its coordinate's values under its own name (a
    dimension with no coordinate, its index), each variable a column named
    with its units (``dos_total_per_ev [1/eV]``), a value not stated -- its fill --
    an empty cell.  And the README: the file's attributes, then table by
    table each column's long name, units, kind, definition and source, and
    where the file's fill is an empty cell.  Returns ``({table's path: its
    CSV text}, the README's text)`` -- any data file molbuilder writes lays
    out the same way."""
    import csv
    import io
    import itertools

    def said(v) -> Dict[str, Any]:
        return {k: v.getncattr(k) for k in v.ncattrs() if k != "_FillValue"}

    def text(values) -> List[str]:
        """A variable's values as cells, in its array's order: the fill and
        NaN empty, a number at full precision."""
        arr = np.ma.asarray(values)
        mask = np.ma.getmaskarray(arr).ravel().tolist()
        flat = np.ma.getdata(arr).ravel().tolist()
        out = []
        for x, m in zip(flat, mask):
            if m or x is None:
                out.append("")
            elif isinstance(x, bytes):
                out.append(x.decode("utf-8", "replace"))
            elif isinstance(x, float):
                out.append("" if x != x else repr(x))
            else:
                out.append(str(x))
        return out

    def attr(v) -> str:
        """An attribute as JSON where it is a number or a list -- a value not
        stated said so -- its text as written otherwise."""
        if isinstance(v, str):
            return v
        v = np.asarray(v).tolist()
        if isinstance(v, float) and v != v:
            return "not stated"
        return json_attr(v)

    def read(group, path: str, enclosing: Dict[str, Any]) -> Dict[str, Any]:
        """A group's attributes, sizes and variables, read into memory --
        a dimension and a coordinate seen from an enclosing group
        (``enclosing``, its parent's read) as the format resolves them, the
        nearest enclosing one's."""
        sizes = {**enclosing["sizes"],
                 **{k: len(d) for k, d in group.dimensions.items()}}
        axes = dict(enclosing["axes"])
        held: Dict[str, Any] = {}
        for var, v in group.variables.items():
            v.set_auto_mask(True)
            fill = (v.getncattr("_FillValue") if "_FillValue" in v.ncattrs()
                    else None)
            entry = (tuple(v.dimensions), v[...], said(v), fill)
            if tuple(v.dimensions) == (var,):
                axes[var] = entry
            else:
                held[var] = entry
        return {"path": path, "sizes": sizes, "axes": axes, "held": held,
                "attrs": {k: group.getncattr(k) for k in group.ncattrs()}}

    # THE FILE READ under the lock every NetCDF access holds, group by group
    # through the one walk (:func:`groups`, a group after its parent); its
    # tables written out of it.
    read_groups: Dict[str, Dict[str, Any]] = {}
    with reading(name, data=data) as ds:
        for path, g in groups(ds):
            read_groups[path] = read(
                g, path, read_groups[path.rpartition("/")[0]] if path
                else {"sizes": {}, "axes": {}})

    def header(var: str, info: Dict[str, Any]) -> str:
        units = str(info.get("units") or "")
        return f"{var} [{units}]" if units not in ("", "1") else var

    tables: Dict[str, str] = {}
    lines = [f"{name}, as tables", "",
             "Every table is long: one row per point of its axes, each axis "
             "a column, each variable a column named with its units; an "
             "empty cell is a value the file does not state.", ""]
    for g in read_groups.values():
        path, sizes, axes, held = g["path"], g["sizes"], g["axes"], g["held"]
        here = f"{path}/" if path else ""
        if g["attrs"]:
            lines.extend([f"THE ATTRIBUTES OF {path or 'THE FILE'}", ""])
            # A TEXT OF SEVERAL LINES -- a record's file -- indented under
            # its name.
            lines.extend(f"  {k}: " + attr(v).replace("\n", "\n    ")
                         for k, v in g["attrs"].items())
            lines.append("")
        by_dims: Dict[Tuple[str, ...], List[str]] = {}
        for var, (dims, *_rest) in held.items():
            by_dims.setdefault(dims, []).append(var)
        for dims, names in by_dims.items():
            table = here + ("_".join(dims) or "scalars") + ".csv"
            axis_cells = [text(axes[d][1]) if d in axes
                          else [str(i) for i in range(sizes[d])]
                          for d in dims]
            columns = [text(held[n][1]) for n in names]
            out = io.StringIO()
            w = csv.writer(out, lineterminator="\n")
            w.writerow(list(dims) + [header(n, held[n][2]) for n in names])
            for k, point in enumerate(itertools.product(*axis_cells)):
                w.writerow(list(point) + [c[k] for c in columns])
            tables[table] = out.getvalue()
            rows = int(np.prod([sizes[d] for d in dims])) if dims else 1
            lines.extend([f"{table} -- over {', '.join(dims) or 'nothing'}, "
                          f"{rows} row{'s' if rows != 1 else ''}"])
            for var in [*dims, *names]:
                _d, _a, info, fill = (axes.get(var) or held.get(var)
                                      or ((), None, {}, None))
                what = "; ".join(
                    f"{k} {info[k]}" for k in ("long_name", "units", "kind",
                                               "definition", "source")
                    if info.get(k) not in (None, ""))
                if fill is not None and not (isinstance(fill, float)
                                             and fill != fill):
                    what += (f"; its fill, {attr(fill)} in the file, an "
                             f"empty cell here")
                lines.append(f"  {header(var, info) if var in held else var}"
                             f": {what or 'an index'}")
            lines.append("")
    return tables, "\n".join(lines) + "\n"


# ---- a structure, one layout in every file (`model/datafiles.md` § 3a) ---- #

#: The attribute of ``/structure`` holding the structure whole.
STRUCTURE_JSON = "structure_json"


def structure_vars(frames: bool = False) -> Tuple[Var, ...]:
    """``/structure`` -- the geometry a file is about, ONE LAYOUT in every
    file (`model/datafiles.md` § 3a): its atom axis by the file's atom index
    map, each atom's element, position, mass and whether it was held, the
    cell and each cell vector's periodicity.  ``frames``: a file whose kind
    runs over frames states each frame's positions (over ``frame``, whose
    coordinate is the file's own)."""
    return (
        coordinate(ATOM_AXIS), coordinate("xyz"), coordinate("cell_vector"),
        Var("element", (ATOM_AXIS,), "given", "", "the atom's element",
            "the chemical symbol, in the file's atom order", dtype=str,
            auxiliary=True),
        Var("position_ang",
            ("frame", ATOM_AXIS, "xyz") if frames else (ATOM_AXIS, "xyz"),
            "given", "angstrom", "the atom's position",
            ("each frame's coordinates" if frames else "the structure's "
             "coordinates") + ", in the file's atom order"),
        Var("mass_amu", (ATOM_AXIS,), "given", "amu", "the atom's mass",
            "the mass the calculation used, as its result or its structure "
            "states it; the fill value where neither does, or where the "
            "calculation uses none (a transport calculation)"),
        Var("held", (ATOM_AXIS,), "given", "1", "whether the atom was held",
            "1 for an atom held -- a vibration's file, both held labels, "
            "frozen_atoms and frozen_for_spectrum; any other file, its "
            "structure's frozen_atoms -- 0 for a free one",
            dtype="i1", flag=True),
        Var("cell_ang", ("cell_vector", "xyz"), "given", "angstrom",
            "the cell", "its three lattice vectors as rows; NaN for none"),
        Var("axis_kind", ("cell_vector",), "given", "",
            "each cell vector's periodicity",
            "periodic, isolated or transport, as the structure states it "
            "(model/structure-periodicity.md)", dtype=str),
    )


def structure_values(structure: Optional[Mapping[str, Any]],
                     atoms: AtomIndexMap, *, masses=None, held=(),
                     frames: Optional[int] = None,
                     for_spectrum: bool = False) -> Dict[str, np.ndarray]:
    """:func:`structure_vars`' values from ``structure`` -- its
    ``Structure.to_dict(view=False)`` -- read through the structure's own door, never a
    hand-walk of the dict: ``masses`` each atom's number (``None`` where it
    states none), or ``None``; ``held`` the held atoms where no structure is
    stated (a result written before one existed); ``frames`` the file's
    frame count where its kind runs over frames -- a frame set's every
    frame, one structure's own one; ``for_spectrum`` a vibration's file, whose
    held atoms are both held labels, any other's ``frozen_atoms`` alone -- the
    structure's one read (``Structure.held_atoms``,
    `model/structure-annotations.md` § 2)."""
    s = Structure.from_dict(structure) if structure is not None else None
    dims = {ATOM_AXIS: atoms.n_atoms, "xyz": 3, "cell_vector": 3,
            **({"frame": frames} if frames is not None else {})}
    values = {v.name: empty(v, dims)
              for v in structure_vars(frames is not None)}
    for axis in (ATOM_AXIS, "xyz", "cell_vector"):
        values[axis][:] = axis_values(axis, dims[axis])
    held = [int(i) for i in held]
    if s is not None:
        if frames is not None and frames > 1 and s.frames is None:
            raise ValueError(f"the file runs over {frames} frames and its "
                             f"structure holds one geometry")
        values["element"][:] = s.chemical_symbols()
        values["position_ang"][:] = np.asarray(
            s.positions if frames is None
            else s.frames if frames > 1 else [s.positions], dtype=float)
        held = s.held_atoms(for_spectrum=for_spectrum)
        if s.cell is not None:
            values["cell_ang"][:] = np.asarray(s.cell, dtype=float)
        values["axis_kind"][:] = [str(k) for k in s.axis_kind]
    values["held"][:] = 0
    for i in held:
        values["held"][i] = 1
    if masses is not None:
        values["mass_amu"][:] = [number_attr(m) for m in masses]
    return values


def structure_attrs(structure: Optional[Mapping[str, Any]]) -> Dict[str, str]:
    """``/structure``'s attribute: ``structure_json``, ``Structure.to_dict(view=False)``
    whole -- its labels among it, never a second encoding of them."""
    return {STRUCTURE_JSON: json_attr(structure)}


def write_structure_group(ds, structure, atoms: AtomIndexMap, *,
                          geometry: str, masses=None, held=(),
                          for_spectrum: bool = False) -> None:
    """``/structure`` written on ``ds`` (:func:`structure_vars`,
    :func:`structure_values`, :func:`structure_attrs`) for a file of one
    geometry, its title saying which (``geometry``); ``for_spectrum`` a
    vibration's (:func:`structure_values`)."""
    g = ds.createGroup("structure")
    write_group(g, {ATOM_AXIS: atoms, "cell_vector": 3, "xyz": 3},
                structure_vars(), structure_values(structure, atoms,
                                                   masses=masses, held=held,
                                                   for_spectrum=for_spectrum),
                title=f"{geometry}: each atom's element, position, mass and "
                      f"whether it was held, and the cell")
    g.setncatts(structure_attrs(structure))


def read_structure_group(group, *, source: str) -> Dict[str, Any]:
    """``/structure`` read back: ``structure`` (the dict, or ``None``),
    ``atoms`` (its atom index map, which every file of one geometry states
    -- :func:`write_structure_group` writes it; one stating none refused,
    naming ``source``), ``held`` (each atom's flag) and ``masses`` (each
    atom's, or ``None`` where the file states not every one)."""
    sv = read_variables(group)
    masses = np.asarray(sv["mass_amu"]["data"], dtype=float)
    atoms = read_atom_index_map(group, source=source)
    if atoms is None:
        raise ValueError(f"{source} states no atom index map")
    return {"structure": unjson_attr(group.getncattr(STRUCTURE_JSON)),
            "atoms": atoms,
            "held": sv["held"]["data"],
            "masses": ([float(m) for m in masses]
                       if masses.size and np.isfinite(masses).all()
                       else None)}


#: THE FORMS AN EXPORT TAKES -- a calculation's data files as they are, or
#: their tables (:func:`as_tables`): a transport calculation's and a
#: vibration's alike (`engines/transport-results.md` § 7, *Export*;
#: `engines/vibration-raman.md` § 2) -- each by its name, with the words the
#: page's button says.
EXPORT_FORMATS = {"netcdf": "NetCDF", "csv": "CSV"}


class ExportError(ValueError):
    """The export is refused -- the message says why, in its owner's words."""


@dataclass(frozen=True)
class Exported:
    """An export: ``name`` -- the one data file's, where the export is that
    file (a transport calculation's ``<label>.transport.nc``), else the
    folder its files lie in -- its ``files``, each path within that folder
    (or the one file's own name) and its bytes, and ``said``: what it holds
    without, and how to get it, a sentence each, or ``()``."""
    name: str
    files: Dict[str, bytes]
    said: Tuple[str, ...] = ()

    @property
    def single(self) -> bool:
        """The export is one data file, :attr:`name` itself."""
        return list(self.files) == [self.name]

    def as_zip(self) -> bytes:
        """The files as one zip, its members under :attr:`name`."""
        import io
        import zipfile
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for rel, data in self.files.items():
                # A NETCDF FILE IS STORED AS IT IS: its arrays are
                # compressed inside it already, so deflating again costs
                # the time of its size and gains nothing.
                z.writestr(f"{self.name}/{rel}", data,
                           compress_type=(zipfile.ZIP_STORED
                                          if rel.endswith(".nc")
                                          else zipfile.ZIP_DEFLATED))
        return out.getvalue()

    def download(self) -> Tuple[bytes, str, str]:
        """``(bytes, name, media type)`` -- a download is one file: the data
        file itself where the export is one, else its files as one zip."""
        if self.single:
            return self.files[self.name], self.name, "application/x-netcdf"
        return self.as_zip(), f"{self.name}.zip", "application/zip"

    def paths_in(self, folder) -> Dict[Path, bytes]:
        """Where each file lies when the export is written into ``folder``:
        the one data file at ``folder/<name>``, else each below
        ``folder/<name>/``."""
        if self.single:
            return {Path(folder) / self.name: self.files[self.name]}
        return {Path(folder) / self.name / rel: data
                for rel, data in self.files.items()}


def export_format(fmt: str) -> str:
    """``fmt`` when it is one of :data:`EXPORT_FORMATS`, else refused
    (:class:`ExportError`) -- asked before anything costly is composed."""
    if fmt not in EXPORT_FORMATS:
        raise ExportError(f"an export is {' or '.join(EXPORT_FORMATS)}, not "
                          f"{fmt!r}")
    return fmt


def export_stem(label: str, what: str) -> str:
    """AN EXPORT'S STEM, ``<label>.<what>`` -- the label a calculation's
    files are named on, and what is exported: the calculation's kind, or a
    chart's name -- which :func:`export_name` and :func:`exported` give each
    format's ending (``<label>.transport-csv``, ``<label>.iv.nc``)."""
    return f"{label}.{what}"


def export_name(stem: str, fmt: str, one_file: Optional[str] = None) -> str:
    """What an export is named, known before it is composed: the one data
    file itself (``one_file``) as NetCDF, else ``<stem>-<fmt>`` -- the
    folder its files lie in."""
    if fmt == "netcdf" and one_file:
        return one_file
    return f"{stem}-{fmt}"


def exported(files: Mapping[str, bytes], fmt: str, *, stem: str,
             one_file: bool = False, said: Sequence[str] = ()) -> Exported:
    """AN EXPORT, IN ITS ONE SHAPE -- a calculation's data files ``files``
    (each name and its bytes) as ``fmt``: NetCDF, the one data file itself
    (``one_file``) or the files in a folder; CSV, each file's tables and
    README (:func:`as_tables`) in a folder -- flat for one file, a folder
    each for several -- and ``said``, what it holds without, a sentence
    each.  Named by :func:`export_name`; a form that is not one of
    :data:`EXPORT_FORMATS` is refused (:func:`export_format`)."""
    export_format(fmt)
    names = list(files)
    name = export_name(stem, fmt, names[0] if one_file else None)
    if fmt == "netcdf":
        return Exported(name, dict(files), tuple(said))
    out: Dict[str, bytes] = {}
    for file_name, data in files.items():
        tables, readme = as_tables(data, file_name)
        where = "" if len(names) == 1 else f"{Path(file_name).stem}/"
        out.update({f"{where}{t}": text.encode("utf-8")
                    for t, text in tables.items()})
        out[f"{where}README.txt"] = readme.encode("utf-8")
    return Exported(name, out, tuple(said))


__all__ = ["Var", "Axis", "AXES", "CONVENTIONS", "ROOT_FACTS",
           "check_axes", "check_said", "state", "ATOM_AXIS", "FLAG_FILL", "NC_LOCK", "as_tables", "empty",
           "read_atom_index_map", "size_of", "flag", "unflag", "number_attr",
           "reading", "opened", "OpenedTwice",
           "unnumber_attr", "json_attr", "unjson_attr", "write_group",
           "in_memory",
           "as_bytes", "read_variables", "values_stated", "EXPORT_FORMATS", "ExportError",
           "coordinate", "axis_values", "scf_cycles_var", "scf_history_vars",
           "scf_history_values", "groups", "checked", "read_file",
           "key_of", "stated", "put_at_key", "copy_stated", "json_attrs",
           "unjson_attrs",
           "STRUCTURE_JSON",
           "structure_vars", "structure_values", "structure_attrs",
           "write_structure_group", "read_structure_group",
           "Exported", "export_format", "export_name", "export_stem",
           "exported"]


#: WHAT THIS MODULE NEEDS BESIDE IT in a job's bundle -- the modules it
#: imports there by their bare names (`runwrap.bundle_members`).
TRAVELS_WITH = ("molbuilder.atom_permutation",
                "molbuilder.engine_table",
                "molbuilder.persist",
                "molbuilder.structure",
                "molbuilder.units")
