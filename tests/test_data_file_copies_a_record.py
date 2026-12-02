"""A record's values reach a data file's grid by one copy (`ncdata.copy_stated`,
`model/datafiles.md` § 3): each variable at its record key, and where the
record states a value with gaps -- ``null`` at any depth inside it -- each
gap the variable's fill, whatever its kind; an empty list onto an axis of no
points writes nothing.

PREVENTS: a result that cannot be written because one part of a value is
missing -- a probe's failed node, its row of orbital energies and its
orbitals' partners ``null``; a window orbital whose partner lies outside the
window; an orbital with no mark (`engines/vibration.md` § 6.11, part 4) -- or a
gap written as a number a reader takes for a value; and a vibration that
removed no whole-body motion (three held atoms not on a line, a held atom in
a cell repeating along two or three axes, `engines/vibration.md` § 1.2),
whose empty list of removed motions the writer copies onto an axis of no
points.  Each row is a variable of the vibration result's own tables
(`spectra.datafile`), so its fill is the file's; the file is built by the
one writer and read back by the one reader (`ncdata.write_group`,
`ncdata.read_variables`).
"""
from __future__ import annotations

import numpy as np
import pytest


def _probe(name: str):
    """A variable of the probe's group (`/modes/electronic_structure`), with
    the axes it runs over -- the file's own table's."""
    from molbuilder.spectra.datafile import _es_vars
    table = {v.name: v for v in _es_vars()}
    var = table[name]
    return var, tuple(table[axis] for axis in var.dims)


def _modes(name: str):
    """A variable of ``/modes``, with the axes it runs over."""
    from molbuilder.spectra.datafile import MODE
    var = MODE[name]
    return var, tuple(MODE[axis] for axis in var.dims)


#: ``(variable and its axes, the axes' sizes, the record it is copied from,
#: the cell, the variable read back)`` -- one probed mode over two nodes and
#: three window orbitals, each with a gap; and no motion removed over two
#: free atoms.
_GAPS = {
    "a whole number": (
        _probe("orbital_match"), {"probed_mode": 1, "node": 2, "window": 3},
        {"orbital_match": [[0, 1, None], None]}, (0,),
        [[[0, 1, -1], [-1, -1, -1]]]),
    "a text": (
        _probe("marks"), {"probed_mode": 1, "window": 3},
        {"marks": ["noise", None, ""]}, (0,),
        [["noise", "", ""]]),
    "a row of numbers": (
        _probe("mo_energy_eh"), {"probed_mode": 1, "node": 2, "window": 3},
        {"mo_energies_eh": [[-0.5, None, 0.1], None]}, (0,),
        [[[-0.5, np.nan, 0.1], [np.nan, np.nan, np.nan]]]),
    "an empty list onto an axis of no points": (
        _modes("removed_motion"), {"removed": 0, "free_atom": 2, "xyz": 3},
        {"removed_motions": {"count": 0, "patterns": []}}, (),
        np.zeros((0, 2, 3))),
}


@pytest.mark.parametrize("case", list(_GAPS))
def test_a_gap_in_a_stated_value_keeps_its_variables_fill(case):
    """`model/datafiles.md` § 3: a gap inside a value the record states keeps
    the variable's fill -- a whole number's stated fill, a text's empty
    text, a number's NaN, a row not stated a row of them -- the rest of the
    value written where it stands; an empty list onto an axis of no points
    is a variable with no row."""
    from molbuilder.ncdata import (NC_LOCK, as_bytes, axis_values,
                                   copy_stated, empty, in_memory,
                                   read_variables, reading, state,
                                   write_group)
    (var, axes), dims, record, cell, expected = _GAPS[case]
    variables = (*axes, var)
    values = {v.name: empty(v, dims) for v in variables}
    for axis in axes:
        values[axis.name][:] = (axis_values(axis.name, dims[axis.name])
                                if axis.dtype is str
                                else np.arange(dims[axis.name]))
    copy_stated(record, (var,), cell, values)
    with NC_LOCK:
        ds = in_memory("gaps.nc")
        write_group(ds.createGroup("g"), dims, variables, values,
                    title="a record with gaps")
        state(ds, title="a record with gaps", schema="test@1",
              molbuilder_version="0", derived_from="the test")
        data = as_bytes(ds)
    with reading("gaps.nc", data=data) as ds:
        got = read_variables(ds["g"])[var.name]["data"]
    if var.dtype is str:
        assert got.tolist() == expected
    else:
        assert np.shape(got) == np.shape(expected), np.shape(got)
        assert np.array_equal(got, np.asarray(expected), equal_nan=True), got
