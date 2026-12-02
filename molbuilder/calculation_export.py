"""A CALCULATION'S EXPORT, ASKED ONCE FOR EVERY WAY IT IS REACHED, AND WRITTEN
INTO A FOLDER OUTSIDE IT (`model/datafiles.md` § 5a).

MODULE  calculation_export (floor 6, observe: `execution/architecture.md`
        § 2.1 -- it asks the kind's export, which composes a view over the
        calculation's runs, and writes it outside the calculation, nothing a
        run or a prep reads)
ROLE    :func:`asked_export` -- THE ONE COMPOSITION every way to an export
        takes (`execution/architecture.md` A12): the kind's export and what
        it asks (`kind_table.export_of`, `export_asks_of`), its name, known
        before anything is composed, and its call
        (:meth:`AskedExport.composed`), each with the folder it was asked at
        and the calculation named.  :func:`export_into` -- the one road from
        a calculation to its export on disk: a folder inside the calculation
        refused; the export asked; a file or folder already under its name
        refused; then composed and written (`persist.write_bytes`) --
        :class:`WrittenExport` what was written.
USED-BY `molbuilder jobset export` (`jobset/_cli.export_cmd`) and a person's
        script (`postprocess.export`), by :func:`export_into`; the Results
        tab's Export sends the same composition as one attachment and writes
        nothing (`web/blueprints/results.api_export`).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Tuple


@dataclass(frozen=True)
class AskedExport:
    """A calculation's export as asked, before anything is composed:
    ``module`` its kind's export (`kind_table.export_of`), ``asks`` what
    it asks read by their rows, ``name`` what it is named -- the one data
    file, or the folder its files lie in -- and what its call takes:
    ``calc``, ``fmt``, ``folder`` the folder it was asked at and
    ``spell`` how its caller writes an ask's name."""
    module: Any
    calc: Any
    fmt: str
    folder: Path
    spell: Callable[[str], str]
    asks: Mapping[str, Any]
    name: str

    def composed(self):
        """The export composed now, in its one shape (`ncdata.Exported`):
        the kind's ``export``, each ask a keyword by its name."""
        return self.module.export(self.calc, self.fmt, folder=self.folder,
                                  spell=self.spell, **self.asks)


def asked_export(calc, *, fmt: str, given: Mapping[str, Any],
                 asked_at=None,
                 spell: Callable[[str], str] = str) -> AskedExport:
    """``calc``'s export as ``fmt``, asked at ``asked_at`` -- the path its
    caller named: the calculation's folder (``None``, the default), or any
    file or folder inside it; a file names the folder it lies in, which the
    kind's export takes as ``folder`` (a vibration's, the run it lies in,
    `spectra.export.result_path`) -- each ask ``given`` by its name, as a
    request, a command line or a script holds it, read by its row
    (`kind_table.export_asks_of`), the calculation named by its folder's
    name in what is refused; ``spell`` how the caller writes a name, which
    every refusal and what the export says spell it by.

    Refused by name, nothing composed (``ValueError``; the export's own,
    `ncdata.ExportError`): a kind with no export; a form that is not one;
    a name no export asks, an ask its kind's export does not take, a value
    not its row's type; and what the kind's export refuses as it names
    itself (a vibration's result that is not there)."""
    from .kind_table import export_asks_of, export_of
    from .ncdata import export_format
    kind = calc.task.calculation
    module = export_of(kind)
    export_format(fmt)
    where = Path(calc.base if asked_at is None else asked_at)
    folder = where if where.is_dir() else where.parent
    asks = export_asks_of(kind, given, fmt=fmt, spell=spell,
                          named=Path(calc.base).name)
    return AskedExport(module=module, calc=calc, fmt=fmt, folder=folder,
                       spell=spell, asks=asks,
                       name=module.name_of(calc, fmt, folder=folder, **asks))


@dataclass(frozen=True)
class WrittenExport:
    """An export written into a folder: ``path`` the one data file, where
    the export is that file, else the folder its files lie in; ``files``
    each file written, in the export's order; ``size`` their bytes
    together; ``said`` what it holds without, and how to get it, a sentence
    each, or ``()``."""
    path: Path
    files: Tuple[Path, ...]
    size: int
    said: Tuple[str, ...]

    @property
    def single(self) -> bool:
        """The export is one data file, :attr:`path` itself."""
        return self.files == (self.path,)


def export_into(calc, to, *, fmt: str, given: Mapping[str, Any],
                asked_at=None,
                spell: Callable[[str], str] = str) -> WrittenExport:
    """``calc``'s results as they stand, its kind's export as ``fmt`` asked
    at ``asked_at`` (:func:`asked_export`: the calculation's folder unless
    a file or folder inside it is named), written into the folder ``to``
    -- never into the calculation, whose records it leaves untouched --
    each ask ``given`` by its name, as a command line or a script holds
    it; ``spell`` how the person wrote a name, which every refusal and what
    the export says spell it by (``--to``, ``--laser-nm`` on the command
    line; ``str``, a script's keyword, by default).

    Refused by name, nothing written (``ValueError``; the export's own,
    `ncdata.ExportError`): ``to`` the calculation's folder or one inside
    it; what :func:`asked_export` refuses; what is there already under the
    export's name; what the kind's export refuses.  A write that stops is
    refused saying what it left: nothing, or the part of the export it
    wrote, to be moved aside before exporting again."""
    from .ncdata import ExportError
    from .persist import write_bytes
    base, dest_dir = Path(calc.base).resolve(), Path(to).resolve()
    if dest_dir == base or base in dest_dir.parents:
        raise ExportError(
            f"{to} is inside the calculation -- an export is written "
            f"outside it, its own records untouched; name another folder "
            f"with {spell('to')}")
    # THE EXPORT ASKED, and its name known before anything is composed.
    asked = asked_export(calc, fmt=fmt, given=given, asked_at=asked_at,
                         spell=spell)
    dest = dest_dir / asked.name
    if dest.exists():
        raise ExportError(
            f"{dest} is there already -- move it aside, or name another "
            f"folder with {spell('to')}; nothing was written")
    got = asked.composed()
    files = got.paths_in(dest_dir)
    # WRITTEN OUTSIDE THE CALCULATION: an export changes nothing of it, so
    # its ledger has no line of it.  A group's tables in its own folder.
    written = 0
    try:
        for path, data in files.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            write_bytes(path, data)
            written += 1
    except OSError as exc:
        # WHAT THE WRITE LEFT, said: nothing under the export's name -- ``to``
        # a file, say, where a folder goes -- or a part of the export, which
        # the next export is refused over until it is moved aside.
        raise ExportError(
            f"writing {dest} stopped: {exc} -- "
            + ("nothing was written" if not dest.exists() else
               f"{written} of its {len(files)} files written, so what is "
               f"there is not the whole export; move it aside and export "
               f"again")) from None
    return WrittenExport(path=dest, files=tuple(files),
                         size=sum(len(d) for d in files.values()),
                         said=got.said)


__all__ = ["AskedExport", "WrittenExport", "asked_export", "export_into"]
