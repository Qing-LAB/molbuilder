"""THE EXPORT OF A VIBRATION RESULT -- its data files as their writers wrote
them, and the Raman view at a laser composed now, as files or as their tables
(`engines/vibration-raman.md` § 2, *The export of a vibration calculation*).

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
        :func:`result_path` -- the result an export is of, and which run it
        read: the result file the folder it was asked at names, by the one
        rule every vibration door reads a path by
        (`vibration_frames.result_file_of`) -- a displacement sweep's
        folder, its stages each a run of its own, refused in the export's own
        words, naming the two ways to one of its results.  **Nothing is
        written into the calculation**, and the ledger has no line of it.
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
    return export_name(_stem(calc, Path(result_path(calc, folder).path)),
                       fmt)


def result_path(calc, folder=None):
    """THE VIBRATION RESULT AN EXPORT OF ``calc`` IS OF, AND WHICH RUN IT
    READ -- the result file ``folder`` names (the calculation's folder when
    ``None``), by the one rule every vibration door reads a path by
    (`vibration_frames.result_file_of`, `engines/vibration-raman.md` § 2), its
    answer whole (`vibration_frames.NamedResult`): a run's folder or any folder
    in it, that run's; a stage's folder or the calculation's, the stage's
    newest run's -- ``said`` the sentence naming which run it read, ``()``
    where the run itself was named.  Refused by name
    (:class:`ncdata.ExportError`), in that door's words: a stage with no run; a
    run that holds no result, named with its state; a folder no run of ours
    lies in.  A displacement sweep's own folder -- its stages, each a run of
    its own (`vibration_frames.SeveralResultsRefused`) -- is refused in the
    export's words: the sweep's fact and the two ways to the export of one of
    its results, the Results tab's Export of the run it shows, or a script's
    `postprocess.export` naming that run's folder (the user, 2026-12-02: the
    export command stays a calculation's folder)."""
    from ..vibration_frames import SeveralResultsRefused, result_file_of
    try:
        return result_file_of(Path(calc.base if folder is None else folder))
    except SeveralResultsRefused as exc:
        raise ExportError(
            f"{exc.fact}: an export is of one result -- open one run in the "
            f"Results tab and use its Export, or name that run's folder in "
            f"a script (postprocess.export)") from exc
    except ValueError as exc:
        raise ExportError(str(exc)) from exc


def export(calc, fmt: str, *, folder=None, spell=str,
           laser_nm: Optional[float] = None,
           broaden_ev: Optional[float] = None,
           activity_share: Optional[float] = None) -> Exported:
    """The vibration result of ``calc`` (:func:`result_path`: the run
    ``folder`` names -- a folder in a run, that run; a stage's folder or
    the calculation's, the stage's newest run), as ``fmt``: its data files as
    their writers wrote them -- each read once, through its reader -- its
    runs' steps and each step's SCF cycles, ``<label>.steps.nc``
    (`stepsdata.data_file_bytes`), and, when ``laser_nm`` is named, the
    Raman view at it (`spectra.raman.raman_view_of`) from the same bytes,
    each mode's verdict at ``activity_share`` (`activity.read_share`, its
    default when unsaid), as ``<label>.raman.nc``; ``csv``: each file's
    tables and ``README.txt`` in a folder of its own.  ``said``, a
    sentence each, says which run it read where ``folder`` named no run
    (:func:`result_path`); on a SIESTA result with optical calls and no
    laser named, that the view is not in it; of a calculation with *Refine
    Raman* stages, that it exports one stage's run and where the
    calculation's Raman across its stages is (`raman_stages.refining`,
    its file's name `raman_stages.raman_stages_path`);
    which runs give no step, and why; and, where no run's output holds a
    step, that the steps file is not in it, and why
    (`stepsdata.data_file_bytes`'s words).  The form is
    the export's one composition's to read (`calculation_export.asked_export`)
    and the shape's (`ncdata.exported`).  :class:`ncdata.ExportError`
    names what :func:`result_path` refuses, and -- after it, each led by
    which run was read where the folder named another -- a width or a
    share named with no laser -- the Raman view's, at a laser: on a result
    with optical calls, name the laser; on any other, it has no Raman view,
    and, where a share was named, its marks at another share are asked
    elsewhere; a laser or a width not a positive number, a share that is not
    one, a laser named for a result whose Raman is not the optical route,
    the view's own refusals, and a data file that does not read -- in its
    reader's words.  Each ask is named as the door's caller wrote it
    (``spell``: ``laser_nm`` in a script, ``--laser-nm`` on the command
    line)."""
    from ..ncdata import exported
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
    from ..siesta.vibration_phases import side_states
    run_read = result_path(calc, folder)
    path = Path(run_read.path)
    # EVERY REFUSAL OF THE RUN READ SAYS WHICH RUN IT WAS, first, where
    # the folder named another (`vibration_frames.NamedResult.
    # refusals_name_the_run`; the user, 2026-12-02) -- its result, its
    # data files, the asks it is read against and its Raman view.
    with run_read.refusals_name_the_run():
        # THE LABEL THE RESULT IS NAMED ON, read off its own name: the
        # label its run names its files on (`runs.on_label_at`).
        label = stem_before(path, ROLE_SPECTRA)
        try:
            # THE RESULT'S BYTES, READ ONCE: what the view cites by its sha256.
            result_bytes = path.read_bytes()
            result = parse_spectra_json(path, data=result_bytes)
        except OSError as exc:
            raise ExportError(f"{path.name}: {exc}") from exc
        except SpectraJsonError as exc:
            # THE READER'S WORDS, which name the file once.
            raise ExportError(str(exc)) from exc
        optical = has_optical_route(result)
        # A WIDTH OR A SHARE IS THE RAMAN VIEW'S, AT A LASER (`engines/
        # vibration-raman.md` § 2): named alone, refused in the export's own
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
                require_optical_route(result, run_state=run_read.run_state)
            except RamanError as exc:
                raise ExportError(
                    f"{named}, and {exc}" + (
                        "" if activity_share is None else
                        f"; its marks at another share are the Results tab's "
                        f"({share_box}) or a script's "
                        f"(engines/vibration-postprocessing.md § 3)")
                ) from None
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
            sources = [spectra_nc] + (
                [optical_data_of(path, result,
                                 run_state=run_read.run_state)]
                if optical else [])
        except ValueError as exc:
            raise ExportError(str(exc)) from exc
        files: Dict[str, bytes] = {}
        for source in sources:
            if not source.is_file():
                raise ExportError(f"{path.name}'s data file {source.name} "
                                  f"is not beside it")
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
        # WHICH RUN WAS READ, said first where the folder named none.
        said = list(run_read.said)
        # A CALCULATION WITH REFINE RAMAN STAGES: each stage's run is
        # exported alone, as any run is -- no file of the table across them,
        # which a script reads over the calculation, or its file where it is
        # written (`engines/vibration-raman.md` § 4, items 5 and 7).
        from .raman_stages import raman_stages_path, refining
        refined_by = refining(calc)
        if refined_by:
            said.append(f"this exports one stage's run; the calculation's "
                        f"Raman across its stages -- "
                        f"{calc.task.stages[0].name}'s, refined by "
                        f"{', '.join(refined_by)} -- is "
                        f"postprocess.raman_stages over the calculation, or "
                        f"{raman_stages_path(calc).name} where it is "
                        f"written")
        if asked is not None:
            try:
                # EACH SIDE WITH NO SPECTRUM AS THE RUN'S CALLS ANSWER IT
                # NOW, from the run's one reading -- the file a copy of that
                # answer (`execution/running-a-job.md` § 4.2).
                view = raman_view_of(
                    path, result=result, result_bytes=result_bytes, **asked,
                    optical_bytes=files[sources[1].name] if optical else None,
                    states=side_states(
                        run_read.reading.rows
                        if run_read.reading is not None else ()),
                    run_state=run_read.run_state)
            except (ValueError, OSError) as exc:
                raise ExportError(str(exc)) from exc
            name, data = raman_data_bytes(view, label=label)
            files[name] = data
        elif optical:
            said.append(f"the Raman view is not in it: its strengths depend "
                        f"on the laser -- name one ({spell('laser_nm')}) to "
                        f"add {label}{RAMAN_FILE}")
    # ITS RUNS' STEPS AND EACH STEP'S SCF CYCLES -- its relaxation's, its
    # force constants', its optical calls' -- composed now, beside its own
    # data files (`stepsdata`, `model/datafiles.md` § 9.5): every run of the
    # calculation, not the one read, so its words name no run read.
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
