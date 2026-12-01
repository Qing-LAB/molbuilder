"""THE EXPORT OF A VIBRATION RESULT -- its data files as their writers wrote
them, and the Raman view at a laser composed now, as files or as their tables
(`engines/vibration.md` § 5.11 § 10, *The export of a vibration
calculation*).

MODULE  spectra.export (L4)
ROLE    :func:`export` -- the one composition the Results tab's Export
        (`GET /api/export`) and `molbuilder jobset export` ask alike,
        on the calculation as the transport export takes it, in the export's
        one shape (`ncdata.exported`): ``<label>.spectra.nc`` and, on a
        SIESTA run with an optical phase, ``<label>.optical.nc``, each copied
        as it is and read first through its reader; ``<label>.steps.nc``,
        its runs' steps and each step's SCF cycles composed now
        (`stepsdata`); when a laser is named, ``<label>.raman.nc``, the
        view (`spectra.raman`) composed now from the same bytes, its
        verdicts at the share named.  :func:`result_path` -- the result an
        export is of:
        the one in the folder the viewer shows, else the calculation's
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


def name_of(calc, fmt: str, **_asks) -> str:
    """What an export of ``calc`` as ``fmt`` is named -- the folder its files
    lie in (`ncdata.export_name`), on the label the result it is of
    (:func:`result_path`) is named on, known before anything is composed;
    the same whatever is asked (the kind table's ``export_asks``) -- the
    Raman view at a laser is one more file in that folder."""
    from ..ncdata import export_name
    return export_name(_stem(calc, result_path(calc)), fmt)


def result_path(calc, folder=None) -> Path:
    """THE VIBRATION RESULT AN EXPORT OF ``calc`` IS OF -- the one in
    ``folder`` where it holds one (a run's own folder, or a run of points'
    root: the run the viewer shows, `runs.on_label_at`), else the
    calculation's, its stage's newest run's (`materialize.newest_on_label`).
    Refused by name: a calculation of another kind or not yet launched, a
    displacement sweep -- its several stages each hold a result -- and a
    run with no result yet."""
    from ..jobset.materialize import newest_on_label
    from ..jobset.naming import stage_home
    from ..runfiles import ROLE_SPECTRA
    from ..runs import on_label_at
    if folder is not None:
        got = on_label_at(Path(folder), ROLE_SPECTRA)
        if got is not None:
            return got
    task, name = calc.task, Path(calc.base).name
    if task.calculation != "vibration":
        raise ExportError(f"{name} is a {task.calculation} calculation, not "
                          f"a vibration one")
    if len(task.stages) != 1:
        raise ExportError(
            f"{name} sweeps the displacement over {len(task.stages)} stages, "
            f"each holding its own result: an export is of one result -- "
            f"export it from the Results tab with one stage's run open")
    attempt, got = newest_on_label(
        stage_home(calc.base, task, task.stages[0].name).dir, ROLE_SPECTRA)
    if attempt is None:
        raise ExportError(f"{name} has no run yet -- nothing to export")
    if got is None:
        raise ExportError(f"{name}'s run holds no result yet "
                          f"(<label>{ROLE_SPECTRA}) -- its finish writes it")
    return got


def export(calc, fmt: str, *, folder=None, laser_nm: Optional[float] = None,
           broaden_ev: Optional[float] = None,
           activity_share: Optional[float] = None) -> Exported:
    """The vibration result of ``calc`` (:func:`result_path`, ``folder`` the
    run the viewer shows), as ``fmt``: its data files as their writers wrote
    them -- each read once, through its reader -- its runs' steps and each
    step's SCF cycles, ``<label>.steps.nc`` (`stepsdata.data_file_bytes`),
    and, when ``laser_nm`` is named, the Raman view at it
    (`spectra.raman.raman_view_of`) from the same bytes, each mode's verdict
    at ``activity_share`` (`activity.read_share`, its default when unsaid),
    as ``<label>.raman.nc``; ``csv``: each file's tables and ``README.txt``
    in a folder of its own.  ``said`` says, on a SIESTA result with optical
    calls and no laser named, that the view is not in it; which runs give
    no step, and why; and, where no run has finished one, that the steps
    file is not in it.
    :class:`ncdata.ExportError` names a form that is not one; a width or a
    share named with no laser -- the Raman view's, at a laser: on a result
    with optical calls, name the laser; on any other, it has no Raman view,
    and its marks at another share are asked elsewhere; a share that is not one, a laser named
    for a result whose Raman is not the optical route, the view's own
    refusals, and a data file that does not read -- in its reader's
    words."""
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
    # vibration.md` § 5.11 § 10): named alone, refused in the export's own
    # words -- and where the result has no such view, where its classes at
    # another share are asked instead.
    alone = [name for name, value in (("broaden_ev", broaden_ev),
                                      ("activity_share", activity_share))
             if value is not None]
    if alone and laser_nm is None:
        named = (f"{' and '.join(alone)} "
                 f"{'is' if len(alone) == 1 else 'are'} the Raman view's, "
                 f"taken at a laser")
        if optical:
            raise ExportError(f"{named} -- name the laser (laser_nm) too")
        # NO RAMAN VIEW, in the words of the rule's own door.
        try:
            require_optical_route(result)
        except RamanError as exc:
            raise ExportError(
                f"{named}, and {exc}" + (
                    "" if activity_share is None else
                    "; its marks at another share are the Results tab's "
                    "(Active above … of the strongest) or a script's "
                    "(engines/vibration-postprocessing.md § 3)")) from None
    asked = None
    if laser_nm is not None:
        try:
            asked = {**read_ask({"laser_nm": laser_nm,
                                 "broaden_ev": broaden_ev}),
                     "activity_share": read_share(activity_share)}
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
    said = ""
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
        said = (f"the Raman view is not in it: its strengths depend on the "
                f"laser -- name one (the page's laser box, `--laser-nm`) to "
                f"add {label}{RAMAN_FILE}")
    # ITS RUNS' STEPS AND EACH STEP'S SCF CYCLES -- its relaxation's, its
    # force constants', its optical calls' -- composed now, beside its own
    # data files (`stepsdata`, `model/datafiles.md` § 9.5).
    from ..stepsdata import DataFileError, data_file_bytes
    try:
        files[f"{label}{STEPS_FILE}"], gave = data_file_bytes(
            calc, f"{label}{STEPS_FILE}")
    except DataFileError as exc:
        gave = f"no {label}{STEPS_FILE}: {exc}"
    except (OSError, ValueError) as exc:
        raise ExportError(str(exc)) from exc
    said = "; ".join(w for w in (said, gave) if w)
    return exported(files, fmt, stem=_stem(calc, path), said=said)


__all__ = ["STEPS_FILE", "export", "name_of", "result_path"]
