"""THE EXPORT OF A VIBRATION RESULT -- its data files as their writers wrote
them, and the Raman view at a laser composed now, as files or as their tables
(`engines/vibration.md` § 5.11, part 10, *The export of a vibration
calculation*).

MODULE  spectra.export (L2; floor 6, observe)
ROLE    :func:`export` -- a vibration calculation's export, which the one
        composition asks for the Results tab's Export (`GET /api/export`),
        `molbuilder jobset export` and a script's `postprocess.export` alike
        (`calculation_export.asked_export`), on the calculation as the
        transport export takes it, in the export's one shape
        (`ncdata.exported`): ``<label>.spectra.nc`` and, on a SIESTA run
        with an optical phase, ``<label>.optical.nc``, each copied as it is
        and read first through its reader; ``<label>.steps.nc``, its runs'
        steps and each step's SCF cycles composed now (`stepsdata`); when a
        laser is named, ``<label>.raman.nc``, the view (`spectra.raman`)
        composed now from the same bytes, its verdicts at the share named.
        :func:`result_path` -- the result an export is of: the one in the
        run the folder it was asked at lies in, else the calculation's
        stage's newest run's.  **Nothing is written into the calculation**,
        and the ledger has no line of it.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

from ..ncdata import ExportError, Exported


#: What a vibration's runs' steps are named on its label, beside its own data
#: files in its export (`model/datafiles.md` § 9.5).
STEPS_FILE = ".steps.nc"

def _stem(calc, result: Path) -> str:
    """An export's stem (`ncdata.export_stem`): the label the result is
    named on, and the calculation's kind."""
    from ..ncdata import export_stem
    from ..runfiles import ROLE_SPECTRA, stem_before
    return export_stem(stem_before(result, ROLE_SPECTRA),
                       calc.task.calculation)


def name_of(calc, fmt: str, *, folder=None, **_asks) -> str:
    """What an export of ``calc`` as ``fmt``, asked at ``folder``, is named
    -- the folder its files lie in (`ncdata.export_name`), on the label the
    result it is of (:func:`result_path`) is named on, known before
    anything is composed; the same whatever is asked (the kind table's
    ``export_asks``) -- the Raman view at a laser is one more file in that
    folder."""
    from ..ncdata import export_name
    return export_name(_stem(calc, result_path(calc, folder)), fmt)


def result_path(calc, folder=None) -> Path:
    """THE VIBRATION RESULT AN EXPORT OF ``calc`` IS OF -- where ``folder``
    lies in a run (the run's own folder, a point's or any folder in it, the
    run the viewer shows or a script names: `calcdirs.where`'s
    ``run_folder``), that run's (`runs.on_label_at`); else -- the
    calculation's folder, a stage's, or none named -- the calculation's,
    its stage's newest run's (`materialize.newest_on_label`).  Refused by
    name: a calculation of another kind or not yet launched; a displacement
    sweep named by no run of it -- its several stages each hold a result;
    and a run with no result yet."""
    from ..calcdirs import where
    from ..jobset.materialize import newest_on_label
    from ..jobset.naming import stage_home
    from ..runfiles import ROLE_SPECTRA
    from ..runs import on_label_at
    task, name = calc.task, Path(calc.base).name
    if task.calculation != "vibration":
        raise ExportError(f"{name} is a {task.calculation} calculation, not "
                          f"a vibration one")
    # A PATH INSIDE A RUN EXPORTS THAT RUN, as the Results tab exports the
    # run it shows -- never another run in its place.
    run = where(Path(folder)).run_folder if folder is not None else None
    if run is not None:
        got = on_label_at(run, ROLE_SPECTRA)
        if got is None:
            raise ExportError(
                f"{name}'s {run.relative_to(calc.base).as_posix()} holds no "
                f"result yet (<label>{ROLE_SPECTRA}) -- its finish writes it")
        return got
    if len(task.stages) != 1:
        raise ExportError(
            f"{name} sweeps the displacement over {len(task.stages)} stages, "
            f"each holding its own result: an export is of one result -- "
            f"name one stage's run: open it in the Results tab, or name its "
            f"folder in a script (postprocess.export)")
    attempt, got = newest_on_label(
        stage_home(calc.base, task, task.stages[0].name).dir, ROLE_SPECTRA)
    if attempt is None:
        raise ExportError(f"{name} has no run yet -- nothing to export")
    if got is None:
        raise ExportError(f"{name}'s run holds no result yet "
                          f"(<label>{ROLE_SPECTRA}) -- its finish writes it")
    return got


def export(calc, fmt: str, *, folder=None, spell=str,
           laser_nm: Optional[float] = None,
           broaden_ev: Optional[float] = None,
           activity_share: Optional[float] = None) -> Exported:
    """The vibration result of ``calc`` (:func:`result_path`: the run
    ``folder`` lies in, else the newest), as ``fmt``: its data files as
    their writers wrote them -- each read once, through its reader -- its
    runs' steps and each step's SCF cycles, ``<label>.steps.nc``
    (`stepsdata.data_file_bytes`), and, when ``laser_nm`` is named, the
    Raman view at it (`spectra.raman.raman_view_of`) from the same bytes,
    each mode's verdict at ``activity_share`` (`activity.read_share`, its
    default when unsaid), as ``<label>.raman.nc``; ``csv``: each file's
    tables and ``README.txt`` in a folder of its own.  ``said``, a
    sentence each, says, on a SIESTA result with optical calls and no
    laser named, that the view is not in it; which runs give no step, and
    why; and, where no run's output holds a step, that the steps file is
    not in it, and why (`stepsdata.data_file_bytes`'s words).
    :class:`ncdata.ExportError` names a form that is not one; a width or a
    share named with no laser -- the Raman view's, at a laser: on a result
    with optical calls, name the laser; on any other, it has no Raman view,
    and, where a share was named, its marks at another share are asked
    elsewhere; a laser or a width not a positive number, a share that is not
    one, a laser named for a result whose Raman is not the optical route,
    the view's own refusals, and a data file that does not read -- in its
    reader's words.  Each ask is named as the door's caller wrote it
    (``spell``: ``laser_nm`` in a script, ``--laser-nm`` on the command
    line)."""
    from ..ncdata import export_format, exported
    from ..runfiles import (ROLE_SPECTRA, ROLE_SPECTRA_DATA, compose,
                            stem_before)
    from ..sidecars.spectra import (SpectraJsonError,
                                    parse_spectra_json)
    from .datafile import read_spectra_data
    from .optical_data import read_optical_data
    from .activity import read_share
    from .raman import (RAMAN_FILE, RamanError, has_optical_route,
                        optical_data_of, raman_data_bytes, raman_view_of,
                        read_ask, require_optical_route)
    export_format(fmt)
    path = result_path(calc, folder)
    # THE LABEL THE RESULT IS NAMED ON, read off its own name: the label its
    # run names its files on (`runs.on_label_at`).
    label = stem_before(path, ROLE_SPECTRA)
    try:
        result = parse_spectra_json(path)
    except SpectraJsonError as exc:
        # THE READER'S WORDS, which name the file once.
        raise ExportError(str(exc)) from exc
    optical = has_optical_route(result)
    # A WIDTH OR A SHARE IS THE RAMAN VIEW'S, AT A LASER (`engines/
    # vibration.md` § 5.11, part 10): named alone, refused in the export's own
    # words -- and where the result has no such view and a share was named,
    # where its marks at another share are asked instead.
    alone = [spell(name) for name, value in (("broaden_ev", broaden_ev),
                                             ("activity_share",
                                              activity_share))
             if value is not None]
    if alone and laser_nm is None:
        named = (f"{' and '.join(alone)} "
                 f"{'is' if len(alone) == 1 else 'are'} the Raman view's, "
                 f"taken at a laser")
        if optical:
            raise ExportError(f"{named} -- name the laser "
                              f"({spell('laser_nm')}) too")
        # NO RAMAN VIEW, in the words of the rule's own door -- and where
        # its marks at another share are asked: the Results tab's box, by
        # the words its row gives it (`kind_table.ExportAsk.box`).
        from ..kind_table import export_asks
        share_box = next(r.box for r in export_asks()
                         if r.name == "activity_share")
        try:
            require_optical_route(result)
        except RamanError as exc:
            raise ExportError(
                f"{named}, and {exc}" + (
                    "" if activity_share is None else
                    f"; its marks at another share are the Results tab's "
                    f"({share_box}) or a script's "
                    f"(engines/vibration-postprocessing.md § 3)")) from None
    asked = None
    if laser_nm is not None:
        try:
            asked = {**read_ask({"laser_nm": laser_nm,
                                 "broaden_ev": broaden_ev}, spell=spell),
                     "activity_share": read_share(activity_share,
                                                  spell=spell)}
        except ValueError as exc:
            raise ExportError(str(exc)) from None
    # THE DATA FILES AS THEIR WRITERS WROTE THEM, each read once: its bytes
    # are what is copied, what its reader reads, and what the view hashes.
    spectra_nc = path.with_name(compose(label, ROLE_SPECTRA_DATA))
    try:
        sources = [spectra_nc] + ([optical_data_of(path, result)]
                                  if optical else [])
    except ValueError as exc:
        raise ExportError(str(exc)) from exc
    files: Dict[str, bytes] = {}
    for source in sources:
        if not source.is_file():
            raise ExportError(f"{path.name}'s data file {source.name} is not "
                              f"beside it")
        try:
            files[source.name] = source.read_bytes()
        except OSError as exc:
            raise ExportError(f"{source.name}: {exc}") from exc
    try:
        read_spectra_data(spectra_nc, data=files[spectra_nc.name])
        if optical and asked is None:
            read_optical_data(sources[1], data=files[sources[1].name])
    except (OSError, ValueError) as exc:
        raise ExportError(str(exc)) from exc
    said = []
    if asked is not None:
        try:
            view = raman_view_of(
                path, result=result, **asked,
                optical_bytes=files[sources[1].name] if optical else None)
        except (ValueError, OSError) as exc:
            raise ExportError(str(exc)) from exc
        name, data = raman_data_bytes(view, label=label)
        files[name] = data
    elif optical:
        said.append(f"the Raman view is not in it: its strengths depend on "
                    f"the laser -- name one ({spell('laser_nm')}) to add "
                    f"{label}{RAMAN_FILE}")
    # ITS RUNS' STEPS AND EACH STEP'S SCF CYCLES -- its relaxation's, its
    # force constants', its optical calls' -- composed now, beside its own
    # data files (`stepsdata`, `model/datafiles.md` § 9.5).
    from ..stepsdata import DataFileError, data_file_bytes
    try:
        files[f"{label}{STEPS_FILE}"], gave = data_file_bytes(
            calc, f"{label}{STEPS_FILE}")
    except DataFileError as exc:
        gave = (str(exc),)
    except (OSError, ValueError) as exc:
        raise ExportError(str(exc)) from exc
    return exported(files, fmt, stem=_stem(calc, path),
                    said=(*said, *gave))


__all__ = ["STEPS_FILE", "export", "name_of", "result_path"]
