"""THE EXPORT OF AN OPTIMIZATION -- every step its runs finished, as it stands
when asked, as its data file or as that file's tables
(`engines/optimization-postprocessing.md` § 6).

MODULE  optimization.export (L2; floor 6, observe)
ROLE    :func:`export` -- an optimization's export, which the one
        composition asks for `molbuilder jobset export`, `GET /api/export`
        and a script's `postprocess.export` alike
        (`calculation_export.asked_export`): the data file of its
        runs and their steps composed now from what the runs hold
        (`stepsdata.data_file_bytes`, `model/datafiles.md` § 9.5), and for
        CSV its tables and README
        (`ncdata.as_tables`).  **Nothing is written into the calculation.**
"""
from __future__ import annotations

from ..ncdata import ExportError, Exported

#: What an optimization's data file is named on its label.
DATA_FILE = ".optimization.nc"


def name_of(calc, fmt: str, **_asks) -> str:
    """What an export of ``calc`` as ``fmt`` is named -- the data file itself,
    or its tables' folder -- known before anything is composed, the same
    wherever it was asked; it asks nothing beyond its form (no
    ``export_asks`` in the kind table), the export surface's
    ``name_of(calc, fmt, *, folder, **asks)`` (`kind_table.export_of`)."""
    from ..ncdata import export_name, export_stem
    return export_name(export_stem(calc.task.label, calc.task.calculation),
                       fmt, f"{calc.task.label}{DATA_FILE}")


def export(calc, fmt: str, *, folder=None, spell=str) -> Exported:
    """Every step the optimization ``calc`` (`calculation.open`) has finished,
    as ``fmt`` -- ``netcdf``: the data file, ``{name: bytes}``; ``csv``: its
    tables and ``README.txt`` -- the runs that give no step said, a sentence
    each, and why.
    :class:`ExportError` names what does not read or does not lay out on
    one grid, in its owner's words -- the form is the one composition's to
    read (`calculation_export.asked_export`) and the shape's
    (`ncdata.exported`).  ``folder`` and
    ``spell`` are every export's (`kind_table.EXPORT_KEYWORDS`): this one
    asks nothing beyond its form and composes every run wherever it was
    asked."""
    from ..ncdata import export_stem, exported
    from ..stepsdata import data_file_bytes
    name = f"{calc.task.label}{DATA_FILE}"
    try:
        data, said = data_file_bytes(calc, name)
    except (OSError, ValueError) as exc:
        raise ExportError(str(exc)) from exc
    return exported({name: data}, fmt,
                    stem=export_stem(calc.task.label, calc.task.calculation),
                    one_file=True,
                    said=said)


__all__ = ["DATA_FILE", "export", "name_of"]
