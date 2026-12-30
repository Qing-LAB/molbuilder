"""MOLBUILDER'S EXAMPLE NOTEBOOKS IN THEIR MARIMO FORM -- each made from its
``.ipynb``, the one source (`execution/job-contracts.md` § 2.5; the person,
2026-12-29: "we should have correct template/example for marimo notebook
too").

The form is marimo's own converter's making of the notebook -- the
conversion `marimo convert` makes -- with one change: a link from one part of
a notebook to another names a Jupyter cell (``#cell-id=<id>``), which marimo
knows nothing of, so the cell it names is given an anchor of that id and the
link points there.

Nothing but the standard library at the module's top: the projects door asks
a form's name on the host env, while the form itself is made where marimo is
installed, the notebook env (`marimo_form`).  Each shipped notebook's form
is written beside it by the examples' tool, run from the repository root in
the host env:

    "${CONDA_PREFIX:?}/bin/python" tools/make_example_runs.py SCRATCH --only forms
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

#: What a marimo form's name ends in, after its notebook's stem:
#: ``vibration-frames.ipynb`` -> ``vibration-frames.marimo.py``.
MARIMO_SUFFIX = ".marimo.py"

#: What a Jupyter notebook's name ends in.
NOTEBOOK_SUFFIX = ".ipynb"

#: A link to another cell of the same notebook, as Jupyter addresses one.
_CELL_LINK = re.compile(r"\(#cell-id=([A-Za-z0-9_-]+)\)")


def marimo_form_name(notebook_name: str) -> str:
    """The name of a notebook's marimo form, beside it."""
    if not notebook_name.endswith(NOTEBOOK_SUFFIX):
        raise ValueError(f"{notebook_name} is no Jupyter notebook "
                         f"(`{NOTEBOOK_SUFFIX}`)")
    return notebook_name[:-len(NOTEBOOK_SUFFIX)] + MARIMO_SUFFIX


def marimo_form_path(notebook: Path) -> Path:
    """Where a notebook's marimo form lies: beside it, by
    :func:`marimo_form_name`."""
    return notebook.with_name(marimo_form_name(notebook.name))


def marimo_form(notebook_json: str) -> str:
    """The marimo form of a notebook, its JSON given: every link to another
    cell pointed at an anchor that cell opens with, then marimo's converter.
    Refused where a link names no markdown cell of the notebook -- the
    anchor goes into a cell's prose."""
    from marimo._convert.converters import MarimoConvert
    notebook = json.loads(notebook_json)
    cells = notebook["cells"]
    linked = set()
    for cell in cells:
        if cell["cell_type"] == "markdown":
            source = "".join(cell["source"])
            linked |= set(_CELL_LINK.findall(source))
            cell["source"] = _CELL_LINK.sub(r"(#\1)", source)
    prose = {cell.get("id"): cell for cell in cells
             if cell["cell_type"] == "markdown"}
    unmet = sorted(linked - set(prose))
    if unmet:
        raise ValueError(f"a link names {', '.join(unmet)}, no markdown cell "
                         f"of this notebook")
    for name in linked:
        prose[name]["source"] = (f'<a id="{name}"></a>\n'
                                 + "".join(prose[name]["source"]))
    return MarimoConvert.from_ipynb(json.dumps(notebook)).to_py()


def write_marimo_form(notebook: Path) -> Path:
    """``notebook``'s marimo form, written beside it (atomically,
    `persist.write_bytes`); its path."""
    from .persist import write_bytes
    form = marimo_form_path(notebook)
    write_bytes(form, marimo_form(notebook.read_text(encoding="utf-8")
                                  ).encode("utf-8"))
    return form


if __name__ == "__main__":
    for named in sys.argv[1:]:
        print(write_marimo_form(Path(named)))
