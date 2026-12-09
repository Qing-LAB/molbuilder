"""The transport example's cells that read a transport calculation you name
(`engines/transport.md` § 1.3, *The script, and the notebook*): which points
they read, and which voltages share a frame -- the cell's own `points_of` and
`frame_of`, on the folder layouts a transport run lays out (§ 2a.10, § 2a.11,
§ 2a.16), every file empty: the two read names, never contents.

THE SILENT FAILURES: a reusing point's `shared/` read as a point of its own;
two frames at 0 V taken as two voltages of one geometry, their difference
printed as the bias; a low-bias calculation, its one point the run itself,
read as no point at all.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

from molbuilder import data_dir

#: THE FILE EACH POINT HOLDS, as the cells ask for it: the device's
#: Hamiltonian under the calculation's label.
_HSX = "L.TS.HSX"

#: (what, the folders under the device's `run-0` holding a point's files,
#: the points read, each frame's points -- as the run's folders name them).
_LAYOUTS = [
    ("voltages", ["v0", "v0.2", "v-0.2"],
     ["v-0.2", "v0", "v0.2"], {".": ["v-0.2", "v0", "v0.2"]}),
    ("frames, one voltage", ["f000", "f001"],
     ["f000", "f001"], {"f000": ["f000"], "f001": ["f001"]}),
    ("frames and voltages", ["f000/v0", "f000/v0.2", "f001/v0", "f001/v0.2"],
     ["f000/v0", "f000/v0.2", "f001/v0", "f001/v0.2"],
     {"f000": ["f000/v0", "f000/v0.2"], "f001": ["f001/v0", "f001/v0.2"]}),
    ("a point reusing another calculation's energies",
     ["v0", "v0.2", "v0.2/shared"],
     ["v0", "v0.2"], {".": ["v0", "v0.2"]}),
    ("a low-bias calculation, the run itself", ["."],
     ["."], {".": ["."]}),
]


def _the_cells_functions(calculation: Path) -> dict:
    """`points_of` and `frame_of` as the shipped notebook defines them, its
    `B` the calculation named."""
    notebook = data_dir() / "examples" / "transport-junction-by-hand.ipynb"
    cell = next("".join(c["source"])
                for c in json.loads(notebook.read_text())["cells"]
                if c["cell_type"] == "code"
                and "def points_of" in "".join(c["source"]))
    defs = [n for n in ast.parse(cell).body if isinstance(n, ast.FunctionDef)]
    names = {"re": re, "Path": Path, "B": calculation}
    exec(compile(ast.Module(body=defs, type_ignores=[]), "the cell", "exec"),
         names)
    return names


@pytest.mark.parametrize("what, folders, points, frames", _LAYOUTS,
                         ids=[layout[0] for layout in _LAYOUTS])
def test_the_cells_read_every_point_and_each_frames_voltages(
        tmp_path, what, folders, points, frames):
    """Every point the run holds is read -- a voltage's folder, a frame's, a
    frame's voltage's, or the run itself -- never a point's `shared/`; and
    the voltages the bias is taken between are one frame's."""
    run = tmp_path / "04_device" / "run-0"
    for folder in folders:
        (run / folder).mkdir(parents=True, exist_ok=True)
        (run / folder / _HSX).write_bytes(b"")
    cell = _the_cells_functions(tmp_path)
    read = cell["points_of"]("04_device", _HSX)
    assert [p.relative_to(run).as_posix() for p in read] == points, what
    grouped: dict = {}
    for point in read:
        grouped.setdefault(cell["frame_of"](point).relative_to(run).as_posix(),
                           []).append(point.relative_to(run).as_posix())
    assert grouped == frames, what
