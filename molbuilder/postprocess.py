"""THE POST-PROCESSING LAYER -- one import for a person's script or notebook
(`model/parse.md` § 3, *One layer*; `model/atom-index.md` § 5). Every call,
kind by kind -- what a calculation leaves, the call that reads it, where it is
shown at length: `engines/reading-results.md` (the Docs tab's *Reading your
results*).

MODULE  postprocess (above the parse package and the run door; gathers what
        is already there, a second reader of nothing)
ROLE    ``parse`` -- an engine's file, a run's file → its result (the
        registry's), in the file's own order, the map on the answer
        (`atom_index.parsed`);
        ``read_steps`` -- a run's steps, in the user order, refused by name
        (``RunStepsError``); ``list_runs`` -- a
        calculation's runs; ``openable`` -- the file a viewer opens in a
        run's folder, its result (`runs.openable`);
        ``read_structure`` -- a structure pair, in the user
        order; ``atom_index_map`` -- which index a file's
        atoms are listed by, and both indices of each, an ``AtomIndexMap``,
        or refused by name where nothing states them (``AtomIndexUnknown``)
        (`atom_index`);
        ``read_transport_data`` / ``read_spectra_data`` /
        ``read_optical_data`` -- the data files a calculation writes, each
        with its atom index map, and ``read_steps_data`` -- an exported
        calculation's runs and their steps -- ``read_raman_data`` -- an exported Raman view;
        ``read_chart_data`` -- what one chart drew, its own Export's file;
        ``export`` -- a calculation's results written into a folder outside
        it, as `molbuilder jobset export` writes them
        (`calculation_export.export_into`); ``infrared_view`` -- a
        vibration's infrared, as the spectrum viewer asks it: a SIESTA
        result's free atoms from their charges, a PySCF result's whole
        system from the dipole change it stored (`spectra.infrared`);
        ``raman_view`` -- a SIESTA vibration's Raman at a laser, from its
        optical calls, its spectra cut lower where asked (`spectra.raman`);
        ``raman_stages`` -- its Raman across its *Refine Raman* stages
        (`spectra.raman_stages`), and ``write_raman_stages`` -- that table
        written now, as the command line and the Results tab write it, the
        file read back by ``parse``; ``read_raman_order``, ``raman_queue``,
        ``next_optical_call`` -- a stage's weights, what is to come of each
        optical call, and the call its pick named last
        (`siesta.vibration_phases`); ``RAMAN_STEPS``, ``raman_step_q``,
        ``raman_step_words`` -- SIESTA's Raman step: its two rules, each
        mode's push by a rule, and the step in its one wording
        (`vibration`); ``activity_classes`` -- each mode's
        marks and class from the rows a result states, at a share
        (`spectra.derived`, the load door's); ``degenerate_set_totals`` --
        each degenerate set's total of a per-mode number, the same in
        every turn of the set (`vibration`); ``is_imaginary``,
        ``largest_move``, ``projected_on_mode`` -- whether a mode is
        imaginary, how far its most-moving atom moves per unit ``Q``, and a
        quantity's change along it from its change with each atom's
        coordinates, the one rule of each (`vibration`); ``pdos`` -- a transport point's PDOS
        of a mixed selection from its data file and digests, summed as the
        report sums (`tbtnc.pdos_from_files`); ``frame_rows`` -- a
        transport calculation's frame set's rows, from its data file
        (`frameset.read`); ``weights_for_set`` -- the weights of a mode's
        own set's rows for a state, a chain or a distribution
        (`vibration_frames.weights_for_set`); ``reaveraged`` -- a mode's own
        set's transport calculation averaged for another state, the motion
        toolkit's weights of its rows (`vibration_frames.weights_for_set`)
        at transport's averaging door (`frame_average.averaged_at`);
        ``averaged_at`` -- that door, a calculation's frames averaged at
        weights a person gives; ``with_weights`` / ``equal_weights`` -- a
        frame set's weights assigned, by the weights' rule (`frameset`;
        `model/structure.md` § 2.2f);
        ``outermost_move`` -- how far a mode's frame set in any state moves
        its atom that moves most (`vibration_frames.outermost_move_of`);
        ``vibration`` -- a vibration to compute with, from its run's folder
        -- or another folder of its calculation, read as the run it names,
        said -- or its result file, its modes, each bound to a chain or a
        distribution (`Mode.bind`), and the molecule's motion and snapshots
        (`vibration.Vibration`; `vibration_frames.vibration_of_run`,
        `SpectraResults.vibration`; `engines/vibration-frames.md`);
        ``write_frame_set`` / ``read_frame_set`` -- the motion toolkit's one
        writer and reader of a frame set (`vibration_frames`); ``Oscillator``,
        ``states``, ``dist``, ``oscillator`` and ``sampling`` -- one
        oscillator of a frequency, a mode's state built in steps, one
        coordinate's distribution, the oscillator's levels and operators,
        and random streams with the statistics of arrays (`oscillator`,
        `oscillator_state`, `distribution`, `sampling`;
        `engines/vibration-frames.md` § 9); ``read_xv`` / ``read_xv_cell`` -- SIESTA's
        own ``.XV``, IN THE ENGINE'S ORDER, as its docstring says; and where
        a calculation is: ``projects_root``, ``project_dir``, ``topic_dir``,
        ``structure_dir``, ``list_projects``, ``list_topics``,
        ``list_structures`` (`projects`)
        -- each name handing its question to the doors that own it, no
        rule of the layer's own, a keyword unsaid left to its owner's
        default (`model/parse.md` § 3)
USED-BY a notebook's kernel, which imports the molbuilder its server runs
        (`web/jupyter.md` § 7), and the post-processing documents' examples

    from molbuilder.postprocess import parse, atom_index_map

It imports with the notebook env's packages alone -- numpy, netCDF4, sisl,
xarray -- and molbuilder's own doors ask the same functions at their own
floors.
"""
from __future__ import annotations

from typing import Any, Dict

from . import distribution as dist
from . import oscillator, sampling
from . import oscillator_state as states
from .atom_index import AtomIndexUnknown, atom_index_map
from .atom_permutation import MAP_KEY, AtomIndexMap
from .frame_average import averaged_at
from .frameset import equal_weights, with_weights
from .oscillator import Oscillator
from .parse.coords import read_xv, read_xv_cell
from .projects import (list_projects, list_structures, list_topics,
                       project_dir, projects_root, structure_dir, topic_dir)
from .runs import RunStepsError
from .spectra.derived import activity_classes
from .vibration import (RAMAN_STEPS, degenerate_set_totals, is_imaginary,
                        largest_move, projected_on_mode, raman_step_q,
                        raman_step_words)


def parse(path, **kwargs):
    """The registry's ``parse`` (`model/parse.md` § 3), **in the file's own
    order**, with what the atom index knows that the registry does not
    (`atom_index.parsed`): whose order that is, ``result.atom_index_map``, on a reading of a structure or of
    a run's steps (a run's ``.out``, its ``.XV``, a trajectory log, a
    geometry), and the same on each ``Structure`` it holds, whose
    ``map_to_user_index`` and ``restored`` then answer for the run's order.  A
    file an engine wrote lists its atoms by engine index, which is not your
    atom's index where the run sorted them: for your atoms, ask
    :func:`read_steps`, or map the rows with ``atom_index_map``.

    A parser whose kept reading states its atoms' indices
    (``keeps_atom_index_map`` -- a TBtrans data file's) is handed the run's map
    (:func:`atom_index_map`), so the reading it keeps states both columns
    (§ 5e); a file no run of ours holds is read with none, its reading saying
    why."""
    from .atom_index import parsed
    return parsed(path, **kwargs)


def read_steps(path):
    """THE STEPS A RUN FINISHED, IN YOUR ATOMS' ORDER (`model/atom-index.md`
    § 5; `runs.StepsTable`), whatever order its engine ran them in: ``path`` a
    run's folder -- an optimization's, a transport seed's or device point's, a
    SIESTA vibration's ``relax`` or ``fc`` call -- or a file of it holding its
    steps.  A force-constant call continued over runs is read whole, as the
    Results tab shows it (`jobset.runstatus.point_steps`): the steps its force
    constants are read from in the runs before, then the run's own, numbered as
    the call's, ``said`` saying which runs they came from -- *steps 0–48 from
    01_freq/run-0/fc; the rest this run's*.

    ::

        steps = read_steps("01_coarse/run-0")
        steps.atom_index_map.listed_by       # 'user_index'
        steps.elements[0]                    # your atom 0's chemical symbol
        steps.positions_ang[-1, 0]           # it, at the last step, in Å
        steps.forces_ev_per_ang[0, 0]        # the force on it at the first, eV/Å
        steps.final_energy_ev                # the last energy the run finished, eV
        steps.relaxation["converged"]        # its largest force within its tolerance
        steps.max_force_free_ev_per_ang      # what that tolerance tests, by step
        steps.held_atoms                     # the atoms it held, by your index
        steps.last                           # the last geometry: labels, box, your order

    NaN where a step states none.  An electrode rung's cell is a structure of
    its own, with no user order: its rows are its own engine index, and
    ``said`` says so.  Refused by name (:class:`RunStepsError`): a path that is
    not there or that no run of ours holds, a file the run does not write its
    steps into -- its ``.XV``, a pair saved beside it, read by :func:`parse` --
    a run whose result holds none -- a transmission point's, a vibration's --
    and a run that has finished no step yet."""
    from .jobset.runstatus import point_steps
    from .runs import steps_at
    return steps_at(path, join=point_steps)


def list_runs(calculation) -> list:
    """EVERY RUN OF A CALCULATION, as folders, stage by stage and each stage's
    starts in turn (`jobset.runstatus.runs_of`) -- a run of points each of its
    points' folders; what :func:`read_steps` and :func:`atom_index_map` are
    asked of.  This is the ladder's order, not the order they ran in: a stage
    can be launched again after a later one.  Refused by name: a folder that
    holds no calculation (`calculation.NotACalculation`)."""
    from .calculation import open as open_calculation
    from .jobset.runstatus import runs_of
    return [folder for _stage, folder in runs_of(open_calculation(calculation))]


def openable(folder):
    """THE FILE A VIEWER OPENS IN A RUN'S FOLDER -- the run door's choice
    (`runs.openable`, `model/parse.md` § 5), as the Results tab opens it:
    ``(path, trail)``, ``path`` the run's result -- a vibration run's
    ``<label>.spectra.json`` -- or ``None`` where there is none, ``trail``
    how it was chosen."""
    from .runs import openable as _openable
    return _openable(folder)


def read_structure(path):
    """A STRUCTURE -- a ``.xyz`` with its ``.molstruct.json``, or a ``.pdb``
    alone -- through the codec's read (`workingcopy_structure.StructureCodec`),
    IN THE USER ORDER: an engine's record (a calculation's
    ``junction.xyz``) put back through its order record, every frame with
    it.  ``(structure, atoms, said)``: ``atoms`` the atom index map OF THE
    STRUCTURE RETURNED -- :func:`atom_index_map` of the path, an engine's
    record's relisted by user index as the structure now is
    (`AtomIndexMap.as_listed_by_user`; `model/atom-index.md` § 5); and what the
    read says -- the order put back, a pair that states no atom order read as
    listed by user index (F4) -- a line each; a pair whose order nothing states
    is refused by name (I9)."""
    from .atom_permutation import LISTED_BY_ENGINE
    from .workingcopy_structure import StructureCodec
    said: list = []
    struct = StructureCodec().load(path, frames=True, in_user_order=True,
                                   said_out=said)
    atoms = atom_index_map(path)
    if atoms.listed_by == LISTED_BY_ENGINE:
        atoms = atoms.as_listed_by_user()
    return struct, atoms, [n.message for n in said]


def read_transport_data(path) -> Dict[str, Any]:
    """A transport calculation's data file, ``<label>.transport.nc``, as
    data (`transport.datafile.read_data_file`: its attributes and every
    group's variables with their words -- ``structure``, ``stages/<stage>``,
    ``points/<point>`` and its ``device``, ``summary``) and
    ``atom_index_map`` -- its atoms listed by
    user index, each atom's engine index beside
    (`engines/transport-results.md`)."""
    from .transport.datafile import read_data_file
    return {**read_data_file(path), MAP_KEY: atom_index_map(path)}


def read_spectra_data(path) -> Dict[str, Any]:
    """A vibration result's data file, ``<label>.spectra.nc``, back as the
    payload its JSON holds (`spectra.datafile.read_spectra_data`) and
    ``atom_index_map`` -- its atoms listed by user index
    (`engines/vibration.md` § 6.10, part 5)."""
    from .spectra.datafile import read_spectra_data as _read
    return {**_read(path), MAP_KEY: atom_index_map(path)}


def read_optical_data(path) -> Dict[str, Any]:
    """A SIESTA vibration's optical calls, ``<label>.optical.nc``, back as
    the payload it was written from (`spectra.optical_data.
    read_optical_data`): each frame's eps2 over the photon energies and
    spin, its mode and side, its Fermi level and a molecule's
    HOMO-LUMO gap per spin channel (``fermi_level_ev``,
    ``homo_lumo_gap_ev``, ``None`` where not recorded), the optical deck's
    settings and text,
    the reference structure -- and ``atom_index_map``, its atoms listed by
    user index (`engines/vibration-siesta-run.md` § 8)."""
    from .spectra.optical_data import read_optical_data as _read
    return {**_read(path), MAP_KEY: atom_index_map(path)}


def read_steps_data(path) -> Dict[str, Any]:
    """A calculation's runs and their steps -- an optimization's data file,
    ``<label>.optimization.nc``, or a vibration's ``<label>.steps.nc``, what
    an export writes -- as data (`stepsdata.read_data_file`: its attributes
    and its groups ``runs``, ``steps``, ``steps/scf``, every variable with its
    words) and ``atom_index_map``, its atoms listed by user index
    (`model/datafiles.md` § 9.5; `engines/optimization-postprocessing.md`
    § 6)."""
    from .stepsdata import read_data_file
    return {**read_data_file(path), MAP_KEY: atom_index_map(path)}


def read_chart_data(path) -> Dict[str, Any]:
    """What one chart drew, ``<label>.<chart>.nc`` -- its own Export's file
    (`model/datafiles.md` § 9.7) -- as data (`chartdata.read_data_file`): its
    attributes, ``chosen`` the record of what was chosen, and every group by
    its path -- a group per kind of curve, a row per curve; the thresholds on
    the root, under ``""``."""
    from .chartdata import read_data_file
    return read_data_file(path)


def read_raman_data(path) -> Dict[str, Any]:
    """An exported Raman view, ``<label>.raman.nc``, back as data
    (`spectra.raman.read_raman_data`): the laser, the widths, the light's
    direction, ``δ``, the Raman step (``step``, ``step_words``), the files
    it was derived from by name and sha256, frame 0's polarizability, each
    mode's row, the cut each verdict was given by with the widest gap
    beside it (``cut``), and whether the strengths hold a band and the
    rule's word for it (``band``, ``None`` while no strength was computed)
    (`engines/vibration-raman.md` § 2)."""
    from .spectra.raman import read_raman_data as _read
    return _read(path)


def raman_view(path, *, laser_nm: float, broaden_ev: "float | None" = None,
               activity_share: "float | None" = None,
               cut_ev: "float | None" = None):
    """THE RAMAN of a SIESTA vibration at a laser, as the spectrum viewer
    asks it (`spectra.raman.raman_view_of`): ``path`` a folder of the
    vibration calculation -- its run's, read as that run, or another, read
    as the run it names, said first in the view's ``said`` and in what that
    run then refuses (`vibration_frames.NamedResult.refusals_name_the_run`)
    -- its ``<label>.spectra.json`` or its data file
    ``<label>.spectra.nc`` in its run, told apart by the motion toolkit's
    one rule (`vibration_frames.result_file_of`), as :func:`vibration`
    tells them, a copy in no run refused, its way on said;
    ``laser_nm`` the laser's wavelength, ``broaden_ev`` the electronic
    broadening -- the run's own when unsaid, never below it;
    ``activity_share`` the share of the strongest real mode's strength each
    mode's verdict is taken at -- read by the one reader
    (`spectra.activity.read_share`), its default when unsaid; ``cut_ev``
    the energy the run's spectra are cut at -- what a lower cutoff would have
    given, read from the run itself -- the whole spectra when unsaid, never
    above the run's own cutoff (`engines/vibration-raman.md` § 3); from the
    optical calls' data file beside the result, both files named with their
    sha256 in ``derived_from``; each side with no spectrum said as the
    run's calls answer it (`engines/vibration-raman.md` § 2)."""
    from dataclasses import replace
    from .siesta.vibration_phases import side_states
    from .spectra.raman import raman_view_of
    from .vibration_frames import result_file_of
    named = result_file_of(path)
    with named.refusals_name_the_run():
        view = raman_view_of(named.path, laser_nm=laser_nm,
                             broaden_ev=broaden_ev,
                             activity_share=activity_share, cut_ev=cut_ev,
                             states=side_states(
                                 named.reading.rows
                                 if named.reading is not None else ()),
                             run_state=named.run_state)
    return replace(view, said=(*named.said, *view.said))


def raman_stages(calculation, *, laser_nm: float,
                 broaden_ev: "float | None" = None,
                 activity_share: "float | None" = None):
    """A SIESTA VIBRATION'S RAMAN ACROSS ITS STAGES, as the Spectra page
    shows it beside a result (`spectra.raman_stages.raman_stages`;
    `engines/vibration-raman.md` § 4, item 5): each stage's run, the run its
    force constants were taken from, its cutoff, a molecule's HOMO-LUMO gap and
    its three cuts; each computed mode's strength at ``laser_nm`` from the
    merged stage with the finest cutoff that computed it, the others beside; a
    stage whose force constants are not the first stage's shown run's listed
    apart, saying why.  ``calculation`` is the calculation's folder, or any
    folder or file inside it -- the calculation it lies in, refused as
    :func:`export` refuses a path (`calculation.at`); ``broaden_ev`` and
    ``activity_share`` as :func:`raman_view` takes them.  ``.to_wire()`` gives
    it as data."""
    from .calculation import at
    from .spectra.raman_stages import raman_stages as _stages
    return _stages(at(calculation), laser_nm=laser_nm,
                   broaden_ev=broaden_ev, activity_share=activity_share)


def write_raman_stages(calculation, *, laser_nm: float,
                       broaden_ev: "float | None" = None,
                       activity_share: "float | None" = None):
    """THE RAMAN ACROSS THE STAGES, WRITTEN NOW -- :func:`raman_stages` of
    the calculation, composed from its runs as they are at this moment,
    written to ``<label>.raman-stages.json`` at its root by the one writer
    the command line and the Results tab write it through
    (`spectra.raman_stages.write_raman_stages`; `engines/vibration-raman.md`
    § 3.1, item 7) -- answering the file's path.  Writing it again is the
    refresh: a script that needs the file current writes it, then reads it,
    ``parse(path).payload``; one that needs the numbers alone asks
    :func:`raman_stages`, which writes nothing.  ``calculation`` and the
    keywords as :func:`raman_stages` takes them; a calculation with no *Refine
    Raman* stage refused (``ValueError``, in its rule's words)."""
    from .calculation import at
    from .spectra.raman_stages import (raman_stages as _stages,
                                       why_no_refinement,
                                       write_raman_stages as _write)
    calc = at(calculation)
    why = why_no_refinement(calc)
    if why is not None:
        raise ValueError(why)
    return _write(calc, _stages(calc, laser_nm=laser_nm,
                                broaden_ev=broaden_ev,
                                activity_share=activity_share))


def raman_queue(stage):
    """WHAT A SIESTA VIBRATION STAGE WILL RUN NEXT -- the one answer
    (`engines/vibration-raman.md` § 3.1, item 5): each optical call of the
    stage's newest launched run, in its listing order, its state as the run's
    rows say it and what is to come of it -- composed from the stage's
    `raman-order` as it is now; for a *Refine Raman* stage not launched yet, or
    launched taking the force constants over and whose job has not planned them
    yet, its calls as they will be planned -- by the one door to a stage's
    points (`continuation.stage_rows`).  Each ``{call, mode, side, words,
    state, turn, weight, weight_from, coming}``: ``turn`` its place in what is
    to come, 0 the next, ``None`` for a call the pick would not run; ``weight``
    its mode's, ``weight_from`` *its line* or *Raman for*; ``coming`` the same
    in words.  ``stage`` is the stage's folder, or any folder or file inside
    it, as :func:`read_raman_order` takes it; a stage the description no longer
    holds refused by name (``ValueError``)."""
    from .calculation import at
    from .jobset.continuation import stage_rows
    from .runpoints import COMING, state_word
    from .siesta.vibration_phases import OPTICAL
    calc = at(stage)
    folder = _stage_folder(stage)
    home = next((h for h in calc.homes() if h.dir.name == folder.name), None)
    if home is None:
        raise ValueError(f"{folder.name} is a stage the calculation's "
                         f"description no longer holds")
    rows = stage_rows(calc, home.name).points
    return [{"call": r.get("call"), "mode": r.get("mode"),
             "side": r.get("side"), "words": r.get("words"),
             "state": state_word(r), "turn": r.get("turn"),
             "weight": r.get("weight"), "weight_from": r.get("weight_from"),
             "coming": r.get(COMING)}
            for r in rows if r.get("phase") == OPTICAL]


def next_optical_call(run):
    """THE OPTICAL CALL A SIESTA VIBRATION'S RUN'S PICK NAMED LAST, as it
    recorded it in the run's index (the pick's step,
    `spectra.siesta_vibration.pick_call`; `engines/vibration-raman.md` § 3) --
    while the run goes, the call running; what runs after it is
    :func:`raman_queue`'s: ``{call, mode, weight}`` -- the call's folder name
    below ``optical/``, its mode (``None`` the equilibrium) and its mode's
    weight then -- or ``None`` when none is left, or the path lies in no run of
    points.  ``run`` is the run's folder, or any folder or file inside it: the
    run it lies in (`calcdirs.where`'s ``run_folder``), its index at its root
    (`runs.points_index_of`).  A path that is not there, or in no calculation,
    is refused as :func:`export` refuses it (`calculation.at`)."""
    from pathlib import Path
    from .calcdirs import where
    from .calculation import at
    from .runpoints import read_index
    from .runs import points_index_of
    from .siesta.vibration_phases import recorded_next
    at(run)
    folder = Path(run) if Path(run).is_dir() else Path(run).parent
    run_folder = where(folder).run_folder
    found = points_index_of(run_folder) if run_folder is not None else None
    return (recorded_next(read_index(found).get("facts"))
            if found is not None else None)


def read_raman_order(stage):
    """THE WEIGHTS A SIESTA VIBRATION STAGE'S ``raman-order`` GIVES ITS
    MODES, as its run reads them before each optical call
    (`siesta.vibration_phases.stage_weights`; `engines/vibration-raman.md`
    § 3.1, item 2): ``(weights, skipped)`` -- ``{mode: weight}``, each mode
    from 1, 0 off, 1 on, above 1 ahead -- and the lines read wrong, each as
    written; ``({}, [])`` with no file, every mode as *Raman for* picks it.
    ``stage`` is the stage's folder, or any folder or file inside it -- a
    run's, a call's: the stage it lies in (`calcdirs.where`'s ``stage``).  A
    path that is not there, or in no calculation, is refused as :func:`export`
    refuses it (`calculation.at`); one in its calculation but in no stage --
    the calculation's own folder -- is refused by name (``ValueError``)."""
    from .calculation import at
    from .siesta.vibration_phases import stage_weights
    at(stage)
    return stage_weights(_stage_folder(stage))


def _stage_folder(stage):
    """THE STAGE FOLDER A PATH LIES IN -- the stage's folder, or any folder
    or file inside it (`calcdirs.where`'s ``stage``) -- the one rule the
    weights' doors read a stage by; one in its calculation but in no stage
    -- the calculation's own folder -- refused by name (``ValueError``)."""
    from pathlib import Path
    from .calcdirs import where
    folder = Path(stage) if Path(stage).is_dir() else Path(stage).parent
    w = where(folder)
    if w.stage is None:
        raise ValueError(f"{stage} lies in no stage of its calculation: name "
                         f"a stage's folder, or a folder or file inside it")
    return w.root / w.stage


def export(calculation, to, *, fmt: str = "netcdf", **asks):
    """A CALCULATION'S RESULTS WRITTEN INTO A FOLDER, the files `molbuilder
    jobset export` and the Results tab's Export make (`model/datafiles.md`
    § 5a): ``calculation`` its folder or any file or folder inside it (the
    calculation it lies in, `calculation.at`) -- a vibration's export is
    of the run the path names (`engines/vibration-raman.md` § 2), a transport's
    or an optimization's of the whole calculation -- ``to`` a folder outside
    it, ``fmt`` ``netcdf`` -- the data files -- or ``csv`` -- their tables;
    ``asks`` what its kind's export asks beyond the form, each by its row's
    name in the kind table (`kind_table.export_asks`, `model/datafiles.md`
    § 5a) -- e.g. a SIESTA vibration's Raman view at ``laser_nm``, a
    transport's ``dos_per_orbital`` -- each unsaid (``None``) left to the
    export's own default.  Nothing is written into the calculation.  Answered,
    and refused by name (``ValueError``) -- a folder inside the calculation,
    what is there already under the export's name, a name no export asks, an
    ask its kind does not take -- by the one road to an export on disk
    (`calculation_export.export_into`), each ask named as this call writes it
    (``laser_nm``): a ``WrittenExport`` -- ``path`` the one data file or the
    folder its files lie in, ``files`` each file written, ``size`` their bytes,
    ``said`` what it holds without, and how to get it, a sentence each.  A path
    that is not there is refused (``FileNotFoundError``); one that lies in no
    calculation -- a result file copied out of its run -- has no export, and is
    read alone, as a record, by its own reader (:func:`read_spectra_data`,
    :func:`parse`): refused in the calculation door's words,
    as the command and the page say it (``NotACalculation``, a ``ValueError``;
    `calculation.at`).

    ::

        w = export(calculation_folder, outside_folder, laser_nm=633.0)
        w.files                    # each file written
        read_raman_data(w.path / "CO2.raman.nc")   # a SIESTA CO2's view"""
    from .calculation import at
    from .calculation_export import export_into
    return export_into(at(calculation), to, fmt=fmt, given=asks,
                       asked_at=calculation)


def _said(**asks) -> Dict[str, Any]:
    """THE KEYWORDS A PERSON SAID -- each one unsaid (``None``) left to the
    door that owns the question, its default there and nowhere else."""
    return {k: v for k, v in asks.items() if v is not None}


def infrared_view(path, *, direction=None, partition=None,
                  activity_share=None):
    """THE INFRARED of a vibration, as the spectrum viewer asks it
    (`spectra.infrared`): ``path`` a folder of the vibration calculation
    -- its run's, read as that run, or another, read as the run it names,
    said first in the view's ``said`` and in what that run then refuses --
    its ``<label>.spectra.json`` or its data file ``<label>.spectra.nc`` in
    its run, told apart by the motion
    toolkit's one rule (`vibration_frames.result_file_of`), as
    :func:`vibration` and :func:`raman_view` tell them, and read through
    the result's own reader
    (`sidecars.spectra.read_vibration_result`); ``direction`` ``x``,
    ``y``, ``z`` or a vector (:data:`spectra.infrared.DEFAULT_DIRECTION`
    when unsaid); on a SIESTA result, the free atoms' -- the
    atoms the vibration moved -- from their charges, by ``partition``,
    ``hirshfeld`` or ``voronoi`` (:data:`spectra.infrared.DEFAULT_PARTITION`
    when unsaid); on a PySCF result, the whole system's, from the dipole
    change it stored, of no partition.  Held or free by the result's own
    held atoms (`engines/vibration.md` § 4.6; `science/vibrational-optical-
    response.md` § 2.3); each mode marked at ``activity_share`` of the
    strongest (`spectra.activity.read_share`, its default when unsaid) --
    the spectrum viewer's own door (`spectra.infrared.infrared_view_of`)."""
    from dataclasses import replace
    from .sidecars.spectra import read_vibration_result
    from .spectra.infrared import infrared_view_of
    from .vibration_frames import result_file_of
    named = result_file_of(path)
    with named.refusals_name_the_run():
        view = infrared_view_of(read_vibration_result(named.path),
                                **_said(direction=direction,
                                        partition=partition,
                                        activity_share=activity_share),
                                run_state=named.run_state)
    return replace(view, said=(*named.said, *view.said))


def pdos(data_file, point, *, atoms=None, labels=None, regions=None,
         orbitals=None) -> Dict[str, Any]:
    """THE PDOS OF A MIXED SELECTION at one point of a transport
    calculation, from its data file ``<label>.transport.nc`` and the
    point's digests beside it (`engines/transport-results.md` § 6, *A PDOS of
    the atoms you choose, from the files*; the user, 2026-11-16: "go with
    option 3, and allow mixed selections").  ``point`` is the point's group
    name (``"v0.2"``, a frame set's ``"f003/v0.2"``); the selection is the
    union of ``atoms`` (user indices), every atom carrying one of ``labels`` as
    the junction writes it (matched as written), and every atom of ``regions``
    (``L-electrode``, ``bridge``, ``R-electrode``) -- an atom named twice
    counted once -- narrowed to ``orbitals`` (``all``, unsaid, or a type of the
    file's ``orbital_type``).  Each digest is read as the reading the file was
    composed from (`tbtrans_nc.kept_at`: the data file's version it states, no
    ``.TBT.nc`` needed) and summed by the report's one sum
    (`tbtnc.summed_pdos`), a point that shares energies joined as the report
    joins it -- so the curve is the report's.  Answered by the transport
    package (`tbtnc.pdos_from_files`).

    Answers ``{point, energy_ev, pdos, units, selection, atoms,
    outside_device, orbitals, digests, said}``; :class:`tbtnc.TbtError`
    names what cannot answer -- a point the file does not hold, an atom,
    label or region that names none, an empty selection, a digest not kept
    when the file was written or not the reading it names."""
    from .transport.tbtnc import pdos_from_files
    return pdos_from_files(data_file, point,
                           **_said(atoms=atoms, labels=labels,
                                   regions=regions, orbitals=orbitals))


def frame_rows(data_file):
    """A TRANSPORT CALCULATION'S FRAME SET'S ROWS, from its data file
    ``<label>.transport.nc`` (`engines/transport-postprocessing.md` § 3.2):
    the composed junction the file carries whole (``/structure``'s
    ``structure_json``) read through the structure's own door
    (`frameset.read`) -- a `frameset.FrameRows`: ``rows.structure`` and
    ``rows.frames`` as written, each row ``{name, value, unit, note}``,
    ``rows.value(name, frame)``, ``rows.weights``; ``None`` for a junction
    that states no rows.  Refused by name: a data file of another schema
    (`transport.datafile.DataFileError`)."""
    from .frameset import read
    from .ncdata import STRUCTURE_JSON
    from .structure import Structure
    from .transport.datafile import STRUCTURE_GROUP, read_data_file
    stated = (read_data_file(data_file)["groups"][STRUCTURE_GROUP]["attrs"]
              .get(STRUCTURE_JSON))
    return read(Structure.from_dict(stated)) if stated else None


def weights_for_set(rows, chain_or_distribution):
    """THE WEIGHTS OF A MODE'S OWN SET'S ROWS FOR A STATE
    (`engines/vibration-frames.md` § 7) -- ``rows`` as :func:`frame_rows`
    reads them, or a set read back carries them (:func:`read_frame_set`'s
    ``rows``), ``chain_or_distribution`` a chain of steps (``states``) or a
    distribution of ``x = Q / Q_zp`` (``dist``) placed on the set's mode, an
    open start taking the set's own ``temperature_k`` row, said: a
    `distribution.PointWeights`.  Answered, and refused by name, by the
    motion toolkit (`vibration_frames.weights_for_set`)."""
    from .vibration_frames import weights_for_set as _weights_for_set
    return _weights_for_set(rows, chain_or_distribution)


def reaveraged(path, chain_or_distribution) -> Dict[str, Any]:
    """A MODE'S OWN SET'S TRANSPORT CALCULATION AVERAGED FOR ANOTHER STATE
    (`engines/vibration-frames.md` § 7; `science/vibrational-averaging.md`
    § 5.4), from its data file ``<label>.transport.nc`` -- two calls joined,
    no rule of this layer's: the motion toolkit's weights of the set's rows
    (:func:`frame_rows`) for ``chain_or_distribution``
    (`vibration_frames.weights_for_set`: an open start the set's own
    ``temperature_k`` row, said), and transport's averaging of the file's
    frames at those weights (`frame_average.averaged_at`).  Nothing is
    computed again and nothing is written.

    Answers ``{bias_v, energy_ev, transmission, conductance_g0,
    conductance_change_percent, weights, said, assumptions}``: at each
    voltage the averaged T(E), G/G0 at E_F and its change in per cent of
    frame 0's -- by the record's own rule at each voltage, NaN where it has
    no value, its reason said -- ``weights`` the `distribution.PointWeights`,
    ``said`` the weights' words then the average's, and ``assumptions``
    transport's own, then the set's own ``assumptions`` row, named for the
    state it was written for -- none for a set that states none.  The
    binding's
    rule and its refusals are the toolkit's (`engines/vibration-frames.md`
    § 2, § 7); a data file of another schema is refused by its door
    (`transport.datafile.DataFileError`)."""
    rows = frame_rows(path)
    weights = weights_for_set(rows, chain_or_distribution)
    got = averaged_at(path, weights.weights)
    # WHAT THE NUMBERS ASSUME, beside them (science § 7, "never dropped"):
    # transport's own, then the set's own row, for the state it was written
    # for, not the one asked.
    own = rows.value("assumptions")
    return {**got, "weights": weights,
            "said": [*weights.said, *got["said"]],
            "assumptions": [*got["assumptions"], *(
                [f"the set's own, for the state it was written for: {own}"]
                if own is not None else [])]}


def outermost_move(path, *, mode: int, chain_or_distribution, nodes=None):
    """THE OUTERMOST MOVE of mode ``mode`` (its number, as the result
    numbers its modes) of a vibration -- its run's own folder, its
    ``<label>.spectra.json`` or its data file (:func:`vibration`) -- bound
    to ``chain_or_distribution`` (an open start at the record's
    temperature), for its ``nodes``-point rule (three when unsaid), in
    Angstrom: the largest atom's move at the outermost frames of the set
    written there; ``None`` for an imaginary mode, which has no state.  The
    path read, and refused, as :func:`vibration` reads it; the move
    answered, and refused by name, by the motion toolkit
    (`vibration_frames.outermost_move_of`) -- a bare number, which cannot
    say which run it read, so a folder that is not a run's own (a call's,
    its stage's, its calculation's) is refused there
    (`vibration_frames.FrameSetError`), naming the run's folder to give,
    and that ``vibration(path).said`` says which run a folder names."""
    from .vibration_frames import outermost_move_of
    return outermost_move_of(vibration(path), mode, chain_or_distribution,
                             nodes=nodes)


def vibration(path):
    """A VIBRATION RESULT'S MODES, as a person computes with them
    (`engines/vibration-record.md` § 6) -- a folder of the vibration
    calculation, read through the run door as the run it names
    (`vibration_frames.vibration_of_run`: a folder in a run that run, a stage's
    folder its newest run, the calculation's its first stage's newest; its run,
    its result's sha256 and frame 0's relaxation record with it, and ``v.said``
    which run was read where the folder was not its own, said first too in what
    that run then refuses), or ``<label>.spectra.json`` or its data file
    ``<label>.spectra.nc`` in its run -- a copy in no run refused, read as a
    record by :func:`read_spectra_data` or :func:`parse` -- read through the
    result's own reader
    (`sidecars.spectra.read_vibration_result`), ``v.result_sha256`` the JSON's
    either way: ``v.modes[6]`` is mode 7, each its frequency and the values the
    record stores of it -- the zero-point amplitude and displacement, the
    largest zero-point move, each free atom's share of the motion (summed by
    element, label or region with ``motion_shares(by=...)``), Gaussian's
    reduced mass and force constant, the spread and mean quanta at the modes'
    temperatures (``thermal``) -- and an atom's move for a coordinate and the
    coordinate back, the mode bound to a chain or a distribution
    (``m.bind(...)``, its distribution in amu½·Å, draws, frames and weights),
    the mode at another frequency (`vibration.Mode`), every atom in the user's
    order; a PySCF mode the probe ran on, its probe (``m.probe``,
    `vibration.Probe`, `engines/vibration-record.md` § 4): the levels at the
    nodes of its thermal state, their average and shift, the slope, the
    coupling, the Huang-Rhys factor, the even part's share, the noise ratio and
    the harmonicity, each orbital's mark, and ``m.probe.at(temperature_k=...)``
    re-weighted for another temperature; and the vibration itself --
    ``v.mode(n)``, ``v.displaced({...})``, ``v.with_frequency_scale(f)``, the
    modes at other masses ``v.with_masses({atom index: mass in amu})`` (an
    isotope: every mode diagonalised again from the force constants the result
    stores; which atoms are not at the result's masses, ``v.masses_given_amu``,
    and the masses in words, ``v.mass_source``), ``v.motion(...)``, the
    molecule's motion and its snapshots (`engines/vibration-frames.md`
    § 1-§ 3); ``v.read_path`` the path read, as given.  A temperature not
    given: the contract's one table, `engines/vibration-frames.md` § 2.  Which
    form a path is, and a path that is neither refused naming both, is the
    motion toolkit's one door (`vibration_frames.vibration_of`)."""
    from .vibration_frames import vibration_of
    return vibration_of(path)


def write_frame_set(path, frames=None, weights=None, *, vibration=None,
                    rows=(), frame_rows=(), frame0_rows=None):
    """A VIBRATION'S FRAME SET WRITTEN AS ONE PAIR (`engines/vibration-
    frames.md` § 5): ``write_frame_set(path, frames)`` for a recipe's
    frames (a mode's own ``Frames``, or ``Snapshots``), or
    ``write_frame_set(path, positions_ang, weights, *, vibration, rows=(),
    frame_rows=(), frame0_rows=None)`` for a person's own -- ``path`` from
    the projects tree's doors (:func:`topic_dir`, :func:`structure_dir`).
    Answered, and refused by name, by the motion toolkit's one writer
    (`vibration_frames.write_frame_set`): a ``Written(path, n_frames,
    said)``."""
    from .vibration_frames import write_frame_set as _write
    return _write(path, frames, weights, vibration=vibration, rows=rows,
                  frame_rows=frame_rows, frame0_rows=frame0_rows)


def read_frame_set(path, *, vibration=None):
    """A VIBRATION'S FRAME SET READ BACK AS WRITTEN (`engines/vibration-
    frames.md` § 5): every frame, frame 0 included, and its rows as written
    (``rows``) -- a mode's ``Frames``, ``Snapshots``, or a person's
    ``FrameSet`` -- its vibration the one given, or the run the set names
    reopened.  Answered, and refused by name, by
    the motion toolkit's one reader (`vibration_frames.read_frame_set`)."""
    from .vibration_frames import read_frame_set as _read
    return _read(path, vibration=vibration)


__all__ = ["AtomIndexMap", "AtomIndexUnknown", "RunStepsError", "atom_index_map",
           "activity_classes", "export", "RAMAN_STEPS", "raman_step_q",
           "raman_step_words", "degenerate_set_totals",
           "is_imaginary", "largest_move", "projected_on_mode",
           "infrared_view", "list_runs", "openable", "parse", "raman_view",
           "next_optical_call", "raman_queue", "raman_stages",
           "write_raman_stages",
           "read_optical_data",
           "read_raman_order",
           "read_steps_data", "read_raman_data", "read_spectra_data", "read_steps",
           "read_chart_data",
           "read_structure", "read_transport_data", "read_xv", "read_xv_cell", "reaveraged",
           "frame_rows", "weights_for_set", "write_frame_set",
           "averaged_at", "with_weights", "equal_weights",
           "read_frame_set",
           "pdos",
           "outermost_move", "projects_root", "project_dir", "topic_dir",
           "structure_dir", "list_projects", "list_topics", "list_structures",
           "vibration", "Oscillator", "states", "dist", "oscillator",
           "sampling"]
